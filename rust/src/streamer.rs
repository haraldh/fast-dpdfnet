//! Single-stream and multi-stream batched streaming runtime (port of `fast_dpdfnet/streamer.py`).

use std::path::Path;
use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::dsp::{vorbis_window, HalfBand2xResampler};
use crate::model::{state_len, NetIo, Network, FREQ_BINS, HIDDEN, NB_DF, NB_ERB};
use crate::onnx::OnnxModel;
use crate::Error;

const HOP: usize = 160;
const N_FFT: usize = 320;
/// Upper bound on `streams × frames` per network pass. Larger passes spill the intermediate feature
/// maps out of L2 and get slower; splitting the time axis does not change the output.
const MAX_PASS_ROWS: usize = 64;

fn frames_per_pass(streams: usize) -> usize {
    (MAX_PASS_ROWS / streams.max(1)).max(1)
}

/// Isolated per-stream recurrent, STFT and resampler state (~150 KB).
#[derive(Debug, Clone)]
pub struct StreamState {
    erb_st: Vec<f32>,
    spec_st: Vec<f32>,
    stft_tail: Vec<f32>,
    ola_tail: Vec<f32>,
    erb_c0_buf: Vec<f32>,
    df_c0_buf: Vec<f32>,
    h_enc: Vec<f32>,
    h_erb: Vec<f32>,
    h_df: Vec<f32>,
    df_convp_buf: Vec<f32>,
    mask_spec_buf: Vec<f32>,
    coefs_buf: Vec<f32>,
    df_spec_buf: Vec<f32>,
    resampler: HalfBand2xResampler,
}

/// DPDFNet-baseline denoiser running natively on the CPU.
///
/// The engine is immutable after loading and `Sync`, so one instance can serve many threads; all
/// mutable per-stream data lives in [`StreamState`].
pub struct FastDpdfNet {
    net: Network,
    erb_init: Vec<f32>,
    spec_init: Vec<f32>,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
}

fn parse_floats(meta: &OnnxModel, key: &str, len: usize) -> Result<Vec<f32>, Error> {
    let raw = meta
        .metadata
        .get(key)
        .ok_or_else(|| Error::Model(format!("missing metadata {key:?}")))?;
    let v: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|e| Error::Model(format!("metadata {key:?}: {e}")))?;
    if v.len() != len {
        return Err(Error::Model(format!(
            "metadata {key:?} has {} values, expected {len}",
            v.len()
        )));
    }
    Ok(v)
}

fn check_rate(sr: u32, what: &str) -> Result<(), Error> {
    if sr == 8000 || sr == 16000 {
        Ok(())
    } else {
        Err(Error::Input(format!(
            "unsupported {what}={sr}; expected 8000 or 16000"
        )))
    }
}

/// numpy `mode="reflect"` index mapping (works for pads longer than the signal).
fn reflect_index(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let p = 2 * (n as isize - 1);
    let m = i.rem_euclid(p);
    if m < n as isize {
        m as usize
    } else {
        (p - m) as usize
    }
}

impl FastDpdfNet {
    /// Load the upstream `dpdfnet_baseline.onnx` (16 kHz) checkpoint.
    pub fn from_onnx_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::from_onnx_model(&OnnxModel::load(path)?)
    }

    pub fn from_onnx_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Self::from_onnx_model(&OnnxModel::parse(bytes)?)
    }

    fn from_onnx_model(m: &OnnxModel) -> Result<Self, Error> {
        let profile = m.metadata.get("profile").map(String::as_str).unwrap_or("");
        if profile != "dpdfnet_16khz" {
            return Err(Error::Model(format!(
                "expected the DPDFNet baseline checkpoint (profile dpdfnet_16khz), got profile {profile:?}"
            )));
        }
        let net = Network::load(m)?;
        let mut planner = RealFftPlanner::<f32>::new();
        Ok(Self {
            net,
            erb_init: parse_floats(m, "erb_norm_init", NB_ERB)?,
            spec_init: parse_floats(m, "spec_norm_init", NB_DF)?,
            window: vorbis_window(N_FFT),
            fft: planner.plan_fft_forward(N_FFT),
            ifft: planner.plan_fft_inverse(N_FFT),
        })
    }

    /// Create a fresh, isolated per-stream state.
    pub fn create_stream(&self) -> StreamState {
        StreamState {
            erb_st: self.erb_init.clone(),
            spec_st: self.spec_init.clone(),
            stft_tail: vec![0.0; HOP],
            ola_tail: vec![0.0; HOP],
            erb_c0_buf: vec![0.0; state_len::ERB_C0],
            df_c0_buf: vec![0.0; state_len::DF_C0],
            h_enc: vec![0.0; HIDDEN],
            h_erb: vec![0.0; 2 * HIDDEN],
            h_df: vec![0.0; 2 * HIDDEN],
            df_convp_buf: vec![0.0; state_len::DF_CONVP],
            mask_spec_buf: vec![0.0; state_len::MASK_SPEC],
            coefs_buf: vec![0.0; state_len::COEFS],
            df_spec_buf: vec![0.0; state_len::DF_SPEC],
            resampler: HalfBand2xResampler::new(),
        }
    }

    /// Process one chunk of one stream. The chunk length must be a multiple of 10 ms.
    pub fn process_chunk(
        &self,
        chunk: &[f32],
        state: &mut StreamState,
        sample_rate: u32,
        output_sample_rate: u32,
    ) -> Result<Vec<f32>, Error> {
        let mut out =
            self.process_batch(&[chunk], &mut [state], sample_rate, output_sample_rate)?;
        Ok(out.pop().expect("one stream"))
    }

    /// Process one equal-length chunk for each of `B` streams in a single batched network pass.
    ///
    /// Streams can join or leave between calls: pass any subset of states in any order.
    pub fn process_batch(
        &self,
        chunks: &[&[f32]],
        states: &mut [&mut StreamState],
        sample_rate: u32,
        output_sample_rate: u32,
    ) -> Result<Vec<Vec<f32>>, Error> {
        check_rate(sample_rate, "sample_rate")?;
        check_rate(output_sample_rate, "output_sample_rate")?;
        if chunks.len() != states.len() {
            return Err(Error::Input(format!(
                "expected {} stream states, got {}",
                chunks.len(),
                states.len()
            )));
        }
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let n = chunks[0].len();
        if chunks.iter().any(|c| c.len() != n) {
            return Err(Error::Input(
                "all chunks in a batch must have the same length".into(),
            ));
        }
        let frame = if sample_rate == 8000 { 80 } else { HOP };
        if !n.is_multiple_of(frame) {
            return Err(Error::Input(format!(
                "{} Hz chunk length ({n}) must be a multiple of {frame} samples (10 ms)",
                sample_rate
            )));
        }

        let pcm16k: Vec<Vec<f32>> = if sample_rate == 8000 {
            chunks
                .iter()
                .zip(states.iter_mut())
                .map(|(c, s)| {
                    let mut up = Vec::with_capacity(2 * c.len());
                    s.resampler.upsample_8k_to_16k(c, &mut up);
                    up
                })
                .collect()
        } else {
            chunks.iter().map(|c| c.to_vec()).collect()
        };

        let total_t = pcm16k[0].len() / HOP;
        let mut out16k: Vec<Vec<f32>> = (0..chunks.len())
            .map(|_| Vec::with_capacity(total_t * HOP))
            .collect();
        let step = frames_per_pass(chunks.len());
        let mut pos = 0;
        while pos < total_t {
            let t = (total_t - pos).min(step);
            let sub: Vec<&[f32]> = pcm16k
                .iter()
                .map(|p| &p[pos * HOP..(pos + t) * HOP])
                .collect();
            for (o, part) in out16k.iter_mut().zip(self.step_16k(&sub, states, t)) {
                o.extend_from_slice(&part);
            }
            pos += t;
        }

        if output_sample_rate == 8000 {
            Ok(out16k
                .iter()
                .zip(states.iter_mut())
                .map(|(o, s)| {
                    let mut dn = Vec::with_capacity(o.len() / 2);
                    s.resampler.downsample_16k_to_8k(o, &mut dn);
                    dn
                })
                .collect())
        } else {
            Ok(out16k)
        }
    }

    /// Denoise a whole recording with exact look-ahead delay compensation (same output alignment
    /// and length as the input).
    pub fn enhance(
        &self,
        audio: &[f32],
        sample_rate: u32,
        output_sample_rate: u32,
    ) -> Result<Vec<f32>, Error> {
        check_rate(sample_rate, "sample_rate")?;
        check_rate(output_sample_rate, "output_sample_rate")?;
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let mut state = self.create_stream();

        let pcm16k: Vec<f32> = if sample_rate == 8000 {
            // Pad trailing samples to capture the half-band filter group delay (7 samples @ 8 kHz).
            let mut pad8k = audio.to_vec();
            pad8k.resize(audio.len() + 16, 0.0);
            let rem = pad8k.len() % 80;
            if rem != 0 {
                pad8k.resize(pad8k.len() + 80 - rem, 0.0);
            }
            let mut up = Vec::with_capacity(2 * pad8k.len());
            state.resampler.upsample_8k_to_16k(&pad8k, &mut up);
            up[14..14 + 2 * audio.len()].to_vec()
        } else {
            audio.to_vec()
        };

        let n = pcm16k.len();
        let n_frames = (n + 640) / HOP;
        for i in 0..HOP {
            state.stft_tail[i] = pcm16k[reflect_index(HOP as isize - i as isize, n)];
        }
        let stream_in: Vec<f32> = (0..n_frames * HOP)
            .map(|j| pcm16k[reflect_index(j as isize, n)])
            .collect();

        let mut clean = Vec::with_capacity(n_frames * HOP);
        let mut pos = 0;
        while pos < n_frames {
            let t = (n_frames - pos).min(frames_per_pass(1));
            let out = self.step_16k(
                &[&stream_in[pos * HOP..(pos + t) * HOP]],
                &mut [&mut state],
                t,
            );
            clean.extend_from_slice(&out[0]);
            pos += t;
        }
        let clean16k = clean[2 * HOP..2 * HOP + n].to_vec();

        if output_sample_rate == 8000 {
            let mut pad_dn = clean16k;
            pad_dn.resize(pad_dn.len() + 32, 0.0);
            if pad_dn.len() % 2 == 1 {
                pad_dn.push(0.0);
            }
            let mut dn = Vec::with_capacity(pad_dn.len() / 2);
            state.resampler.downsample_16k_to_8k(&pad_dn, &mut dn);
            let out_len = if sample_rate == 8000 {
                audio.len()
            } else {
                audio.len() / 2
            };
            Ok(dn[15..15 + out_len].to_vec())
        } else {
            Ok(clean16k)
        }
    }

    /// One network pass over `t` frames (`t * 160` samples per stream at 16 kHz).
    fn step_16k(&self, pcm: &[&[f32]], states: &mut [&mut StreamState], t: usize) -> Vec<Vec<f32>> {
        let nb = pcm.len();
        let fs = FREQ_BINS * 2;
        let mut io = NetIo {
            erb_feat: vec![0.0; nb * t * NB_ERB],
            spec_feat: vec![0.0; nb * 2 * t * NB_DF],
            spec_scaled: vec![0.0; nb * t * fs],
            erb_c0_buf: Vec::with_capacity(nb * state_len::ERB_C0),
            df_c0_buf: Vec::with_capacity(nb * state_len::DF_C0),
            h_enc: vec![0.0; nb * HIDDEN],
            h_erb: vec![0.0; 2 * nb * HIDDEN],
            h_df: vec![0.0; 2 * nb * HIDDEN],
            df_convp_buf: Vec::with_capacity(nb * state_len::DF_CONVP),
            mask_spec_buf: Vec::with_capacity(nb * state_len::MASK_SPEC),
            coefs_buf: Vec::with_capacity(nb * state_len::COEFS),
            df_spec_buf: Vec::with_capacity(nb * state_len::DF_SPEC),
        };

        let mut frame = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut pwr = [0.0f32; FREQ_BINS];
        let mut erb_raw = [0.0f32; NB_ERB];
        let a = 0.98_f32; // == 0.9800000190734863 in f32, as in the reference
        let one_minus_a = 0.02_f32;
        let erb_scale = (10.0f64 / 2.302_585_124_969_482_4f64) as f32;

        for (b, (x, st)) in pcm.iter().zip(states.iter_mut()).enumerate() {
            // ---- STFT + feature normalisation -------------------------------------------
            for tt in 0..t {
                for i in 0..N_FFT {
                    let s = if tt * HOP + i < HOP {
                        st.stft_tail[tt * HOP + i]
                    } else {
                        x[tt * HOP + i - HOP]
                    };
                    frame[i] = s * self.window[i];
                }
                self.fft
                    .process_with_scratch(&mut frame, &mut spectrum, &mut scratch)
                    .expect("fft buffer sizes");
                let sc = &mut io.spec_scaled[(b * t + tt) * fs..][..fs];
                for f in 0..FREQ_BINS {
                    let (re, im) = (spectrum[f].re * 0.003125, spectrum[f].im * 0.003125);
                    sc[2 * f] = re;
                    sc[2 * f + 1] = im;
                    pwr[f] = re * re + im * im;
                }
                erb_raw.fill(0.0);
                for (f, &p) in pwr.iter().enumerate() {
                    let row = &self.net.erb_fb[f * NB_ERB..][..NB_ERB];
                    for k in 0..NB_ERB {
                        erb_raw[k] += p * row[k];
                    }
                }
                let ef = &mut io.erb_feat[(b * t + tt) * NB_ERB..][..NB_ERB];
                for k in 0..NB_ERB {
                    let e = (erb_raw[k] + 1e-10).ln() * erb_scale;
                    st.erb_st[k] = st.erb_st[k] * a + e * one_minus_a;
                    ef[k] = (e - st.erb_st[k]) * 0.025;
                }
                for f in 0..NB_DF {
                    st.spec_st[f] = st.spec_st[f] * a + pwr[f].sqrt() * one_minus_a;
                    let div = 1.0 / (st.spec_st[f] + 1e-12).sqrt();
                    let sf = &mut io.spec_feat[((b * t + tt) * NB_DF + f) * 2..][..2];
                    sf[0] = sc[2 * f] * div;
                    sf[1] = sc[2 * f + 1] * div;
                }
            }
            st.stft_tail.copy_from_slice(&x[x.len() - HOP..]);

            // ---- gather recurrent state -------------------------------------------------
            io.erb_c0_buf.extend_from_slice(&st.erb_c0_buf);
            io.df_c0_buf.extend_from_slice(&st.df_c0_buf);
            io.h_enc[b * HIDDEN..][..HIDDEN].copy_from_slice(&st.h_enc);
            for l in 0..2 {
                io.h_erb[(l * nb + b) * HIDDEN..][..HIDDEN]
                    .copy_from_slice(&st.h_erb[l * HIDDEN..][..HIDDEN]);
                io.h_df[(l * nb + b) * HIDDEN..][..HIDDEN]
                    .copy_from_slice(&st.h_df[l * HIDDEN..][..HIDDEN]);
            }
            io.df_convp_buf.extend_from_slice(&st.df_convp_buf);
            io.mask_spec_buf.extend_from_slice(&st.mask_spec_buf);
            io.coefs_buf.extend_from_slice(&st.coefs_buf);
            io.df_spec_buf.extend_from_slice(&st.df_spec_buf);
        }

        let spec_e = self.net.forward(&mut io, nb, t);

        let mut cspec: Vec<Complex<f32>> = self.ifft.make_input_vec();
        let mut td = self.ifft.make_output_vec();
        let mut iscratch = self.ifft.make_scratch_vec();
        let norm = 1.0 / N_FFT as f32;

        let mut outs = Vec::with_capacity(nb);
        for (b, st) in states.iter_mut().enumerate() {
            // ---- scatter recurrent state ------------------------------------------------
            let take = |v: &[f32], len: usize| v[b * len..][..len].to_vec();
            st.erb_c0_buf = take(&io.erb_c0_buf, state_len::ERB_C0);
            st.df_c0_buf = take(&io.df_c0_buf, state_len::DF_C0);
            st.h_enc.copy_from_slice(&io.h_enc[b * HIDDEN..][..HIDDEN]);
            for l in 0..2 {
                st.h_erb[l * HIDDEN..][..HIDDEN]
                    .copy_from_slice(&io.h_erb[(l * nb + b) * HIDDEN..][..HIDDEN]);
                st.h_df[l * HIDDEN..][..HIDDEN]
                    .copy_from_slice(&io.h_df[(l * nb + b) * HIDDEN..][..HIDDEN]);
            }
            st.df_convp_buf = take(&io.df_convp_buf, state_len::DF_CONVP);
            st.mask_spec_buf = take(&io.mask_spec_buf, state_len::MASK_SPEC);
            st.coefs_buf = take(&io.coefs_buf, state_len::COEFS);
            st.df_spec_buf = take(&io.df_spec_buf, state_len::DF_SPEC);

            // ---- iSTFT + overlap-add ----------------------------------------------------
            let mut out = vec![0.0f32; (t + 1) * HOP];
            out[..HOP].copy_from_slice(&st.ola_tail);
            for tt in 0..t {
                let s = &spec_e[(b * t + tt) * fs..][..fs];
                for f in 0..FREQ_BINS {
                    cspec[f] = Complex::new(s[2 * f], s[2 * f + 1]);
                }
                // irfft ignores the imaginary part of the DC and Nyquist bins.
                cspec[0].im = 0.0;
                cspec[FREQ_BINS - 1].im = 0.0;
                self.ifft
                    .process_with_scratch(&mut cspec, &mut td, &mut iscratch)
                    .expect("ifft buffer sizes");
                let o = &mut out[tt * HOP..][..N_FFT];
                for i in 0..N_FFT {
                    o[i] += td[i] * norm * self.window[i];
                }
            }
            st.ola_tail.copy_from_slice(&out[t * HOP..]);
            out.truncate(t * HOP);
            outs.push(out);
        }
        outs
    }
}

#[cfg(test)]
mod tests {
    use super::reflect_index;

    #[test]
    fn reflect_matches_numpy() {
        // np.pad(np.arange(4), (5, 9), mode="reflect")
        let expected = [1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0];
        let got: Vec<usize> = (-5..13).map(|i| reflect_index(i, 4)).collect();
        assert_eq!(got, expected);
    }
}
