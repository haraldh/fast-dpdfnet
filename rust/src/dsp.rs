//! Vorbis window and streaming 8 kHz <-> 16 kHz half-band FIR resampler.
//!
//! Mirrors `fast_dpdfnet/dsp.py` (same taps, same history lengths, same alignment).

use std::sync::OnceLock;

/// The Vorbis analysis/synthesis window used by DPDFNet.
pub fn vorbis_window(n_fft: usize) -> Vec<f32> {
    (0..n_fft)
        .map(|i| {
            let s = (std::f32::consts::PI * (i as f32 + 0.5) / n_fft as f32).sin();
            (0.5 * std::f32::consts::PI * s * s).sin()
        })
        .collect()
}

/// Zeroth-order modified Bessel function of the first kind (series expansion).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn design_halfband_taps(num_side_lobes: usize) -> Vec<f32> {
    let half = 2 * num_side_lobes as i64 - 1;
    let len = (2 * half + 1) as usize;
    let beta = 7.85;
    let i0_beta = bessel_i0(beta);
    let mut h: Vec<f32> = (0..len)
        .map(|i| {
            let n = i as f64 - half as f64;
            let x = 0.5 * n;
            let sinc = if x == 0.0 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            } * 0.5;
            // numpy.kaiser(M, beta)
            let r = 2.0 * i as f64 / (len - 1) as f64 - 1.0;
            let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
            (sinc * win) as f32
        })
        .collect();
    let s: f32 = h.iter().sum();
    for v in &mut h {
        *v /= s;
    }
    h
}

/// 31-tap Kaiser-windowed half-band lowpass (cutoff = 0.5 Nyquist).
pub fn halfband_31() -> &'static [f32; 31] {
    static TAPS: OnceLock<[f32; 31]> = OnceLock::new();
    TAPS.get_or_init(|| design_halfband_taps(8).try_into().expect("31 taps"))
}

/// Odd-branch polyphase weights for 2x interpolation (16 taps, scaled by 2 for unity gain).
pub fn upsample_odd_taps() -> &'static [f32; 16] {
    static TAPS: OnceLock<[f32; 16]> = OnceLock::new();
    TAPS.get_or_init(|| {
        let h = halfband_31();
        std::array::from_fn(|i| h[2 * i] * 2.0)
    })
}

/// Stateful streaming 8 kHz -> 16 kHz (and 16 kHz -> 8 kHz) half-band resampler for one stream.
#[derive(Debug, Clone)]
pub struct HalfBand2xResampler {
    up_hist: [f32; 15],
    dn_hist: [f32; 30],
}

impl Default for HalfBand2xResampler {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfBand2xResampler {
    pub fn new() -> Self {
        Self {
            up_hist: [0.0; 15],
            dn_hist: [0.0; 30],
        }
    }

    pub fn reset(&mut self) {
        self.up_hist = [0.0; 15];
        self.dn_hist = [0.0; 30];
    }

    /// Upsample N samples at 8 kHz to 2N samples at 16 kHz, appending to `out`.
    pub fn upsample_8k_to_16k(&mut self, x: &[f32], out: &mut Vec<f32>) {
        let n = x.len();
        let mut padded = Vec::with_capacity(n + 15);
        padded.extend_from_slice(&self.up_hist);
        padded.extend_from_slice(x);
        self.up_hist.copy_from_slice(&padded[padded.len() - 15..]);

        let taps = upsample_odd_taps();
        out.reserve(2 * n);
        for i in 0..n {
            out.push(padded[7 + i]);
            let w = &padded[i..i + 16];
            out.push(w.iter().zip(taps).map(|(a, b)| a * b).sum());
        }
    }

    /// Antialiased 2x decimation of 2N samples at 16 kHz to N samples at 8 kHz, appending to `out`.
    pub fn downsample_16k_to_8k(&mut self, x: &[f32], out: &mut Vec<f32>) {
        let n = x.len() / 2;
        let mut padded = Vec::with_capacity(x.len() + 30);
        padded.extend_from_slice(&self.dn_hist);
        padded.extend_from_slice(x);
        self.dn_hist.copy_from_slice(&padded[padded.len() - 30..]);

        let taps = halfband_31();
        out.reserve(n);
        for i in 0..n {
            let w = &padded[2 * i..2 * i + 31];
            out.push(w.iter().zip(taps).map(|(a, b)| a * b).sum());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vorbis_window_symmetric_bounded() {
        let w = vorbis_window(320);
        assert_eq!(w.len(), 320);
        for i in 0..320 {
            assert!((w[i] - w[319 - i]).abs() < 1e-6);
            assert!(w[i] > 0.0);
        }
        let max = w.iter().cloned().fold(f32::MIN, f32::max);
        assert!((max - 1.0).abs() < 1e-5);
    }

    #[test]
    fn halfband_taps() {
        let h = halfband_31();
        assert!((h.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((h[15] - 0.5).abs() < 1e-3);
        for i in 0..31 {
            assert!((h[i] - h[30 - i]).abs() < 1e-7);
        }
        for i in (1..15).step_by(2).chain((17..31).step_by(2)) {
            assert!(h[i].abs() < 1e-6, "tap {i} = {}", h[i]);
        }
        assert!((upsample_odd_taps().iter().sum::<f32>() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn upsample_chunk_invariant_and_dc() {
        let sig: Vec<f32> = (0..100)
            .map(|i| ((i * 7919) % 97) as f32 / 48.0 - 1.0)
            .collect();
        let mut whole = Vec::new();
        HalfBand2xResampler::new().upsample_8k_to_16k(&sig, &mut whole);
        let mut r = HalfBand2xResampler::new();
        let mut parts = Vec::new();
        r.upsample_8k_to_16k(&sig[..37], &mut parts);
        r.upsample_8k_to_16k(&sig[37..], &mut parts);
        assert_eq!(whole.len(), 200);
        for (a, b) in parts.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-6);
        }
        let mut up = Vec::new();
        HalfBand2xResampler::new().upsample_8k_to_16k(&[0.5; 64], &mut up);
        let mean: f32 = up[20..44].iter().sum::<f32>() / 24.0;
        assert!((mean - 0.5).abs() < 0.01);
    }

    #[test]
    fn downsample_halves_and_dc() {
        let mut dn = Vec::new();
        HalfBand2xResampler::new().downsample_16k_to_8k(&[0.5; 128], &mut dn);
        assert_eq!(dn.len(), 64);
        let mean: f32 = dn[10..54].iter().sum::<f32>() / 44.0;
        assert!((mean - 0.5).abs() < 0.01);
    }
}
