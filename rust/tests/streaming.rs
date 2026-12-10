//! Integration tests against the real upstream checkpoint.
//!
//! The model is taken from `$FAST_DPDFNET_TEST_BASELINE_ONNX`, else from the download cache
//! (`fast-dpdfnet benchmark` fills it). Tests are skipped with a notice when neither exists.

use std::path::PathBuf;
use std::sync::OnceLock;

use fast_dpdfnet::{hub, FastDpdfNet};

fn engine() -> Option<&'static FastDpdfNet> {
    static ENGINE: OnceLock<Option<FastDpdfNet>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let path = std::env::var_os("FAST_DPDFNET_TEST_BASELINE_ONNX")
                .map(PathBuf::from)
                .or_else(|| Some(hub::default_cache_dir().join("hf_baseline.onnx")))
                .filter(|p| p.is_file());
            match path {
                Some(p) => Some(FastDpdfNet::from_onnx_file(p).expect("load baseline model")),
                None => {
                    eprintln!(
                        "SKIP: set FAST_DPDFNET_TEST_BASELINE_ONNX to the upstream baseline.onnx"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Deterministic harmonic bursts plus pseudo-random noise.
fn speech_like(n: usize, gain: f32, shift: usize) -> Vec<f32> {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    (0..n + shift)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let noise = ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.08;
            let t = i as f32 / 16000.0;
            let env = if (std::f32::consts::TAU * 0.6 * t).sin() > -0.1 {
                1.0
            } else {
                0.0
            };
            let v: f32 = (1..8)
                .map(|k| (std::f32::consts::TAU * 150.0 * k as f32 * t).sin() / k as f32)
                .sum();
            gain * (0.3 * env * v + noise)
        })
        .skip(shift)
        .collect()
}

fn snr_db(est: &[f32], reference: &[f32]) -> f64 {
    let (mut s, mut e) = (0.0f64, 0.0f64);
    for (&a, &r) in est.iter().zip(reference) {
        s += (r as f64).powi(2);
        e += ((a - r) as f64).powi(2);
    }
    10.0 * (s / (e + 1e-30)).log10()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn run_single(engine: &FastDpdfNet, track: &[f32], chunk_frames: usize) -> Vec<f32> {
    let mut st = engine.create_stream();
    let step = chunk_frames * 160;
    track
        .chunks_exact(step)
        .flat_map(|c| engine.process_chunk(c, &mut st, 16000, 16000).unwrap())
        .collect()
}

#[test]
fn chunk_size_invariance() {
    let Some(engine) = engine() else { return };
    let track = speech_like(160 * 160, 0.5, 0);
    let t1 = run_single(engine, &track, 1);
    for chunk in [4, 10, 20] {
        let tn = run_single(engine, &track, chunk);
        assert!(max_abs_diff(&tn, &t1) < 1e-5, "T={chunk}");
        assert!(snr_db(&tn, &t1) > 105.0, "T={chunk}");
    }
}

#[test]
fn multistream_isolation_with_dynamic_membership() {
    let Some(engine) = engine() else { return };
    let tracks: Vec<Vec<f32>> = (0..4)
        .map(|i| speech_like(160 * 160, 0.4 + 0.15 * i as f32, i * 1200))
        .collect();
    let isolated: Vec<Vec<f32>> = tracks.iter().map(|t| run_single(engine, t, 4)).collect();

    let mut states: Vec<_> = (0..4).map(|_| engine.create_stream()).collect();
    let mut outs = vec![Vec::new(); 4];
    let step = 4 * 160;
    let mut run = |states: &mut [&mut fast_dpdfnet::StreamState], group: &[usize], pos: usize| {
        let chunks: Vec<&[f32]> = group.iter().map(|&b| &tracks[b][pos..pos + step]).collect();
        let res = engine.process_batch(&chunks, states, 16000, 16000).unwrap();
        for (&b, out) in group.iter().zip(res) {
            outs[b].extend(out);
        }
    };
    for (idx, pos) in (0..tracks[0].len()).step_by(step).enumerate() {
        if idx % 2 == 0 {
            // All four streams in one batch.
            run(
                &mut states.get_disjoint_mut([0, 1, 2, 3]).unwrap(),
                &[0, 1, 2, 3],
                pos,
            );
        } else {
            // Two smaller batches, one with streams in reverse order.
            run(&mut states.get_disjoint_mut([0, 2]).unwrap(), &[0, 2], pos);
            run(&mut states.get_disjoint_mut([3, 1]).unwrap(), &[3, 1], pos);
        }
    }
    for b in 0..4 {
        assert!(max_abs_diff(&outs[b], &isolated[b]) < 1e-5, "stream {b}");
        assert!(snr_db(&outs[b], &isolated[b]) > 105.0, "stream {b}");
    }
}

#[test]
fn enhance_8khz_and_resampling_lengths() {
    let Some(engine) = engine() else { return };
    let x16 = speech_like(32000, 0.5, 0);
    let x8: Vec<f32> = x16.iter().step_by(2).copied().collect();

    let out88 = engine.enhance(&x8, 8000, 8000).unwrap();
    let out816 = engine.enhance(&x8, 8000, 16000).unwrap();
    let out1616 = engine.enhance(&x16, 16000, 16000).unwrap();
    let out168 = engine.enhance(&x16, 16000, 8000).unwrap();
    assert_eq!(out88.len(), x8.len());
    assert_eq!(out816.len(), 2 * x8.len());
    assert_eq!(out1616.len(), x16.len());
    assert_eq!(out168.len(), x16.len() / 2);
    for v in [&out88, &out816, &out1616, &out168] {
        assert!(v.iter().all(|s| s.is_finite()));
        assert!(v.iter().any(|&s| s.abs() > 1e-3), "output is silent");
    }

    // Streaming 8 kHz in / 8 kHz out returns exactly one output sample per input sample.
    let mut st = engine.create_stream();
    let out = engine
        .process_chunk(&x8[..800], &mut st, 8000, 8000)
        .unwrap();
    assert_eq!(out.len(), 800);
}

#[test]
fn rejects_invalid_input() {
    let Some(engine) = engine() else { return };
    let mut st = engine.create_stream();
    assert!(engine
        .process_chunk(&[0.0; 100], &mut st, 16000, 16000)
        .is_err());
    assert!(engine
        .process_chunk(&[0.0; 160], &mut st, 44100, 16000)
        .is_err());
    assert!(engine
        .process_chunk(&[0.0; 160], &mut st, 16000, 22050)
        .is_err());
    let (mut a, mut b) = (engine.create_stream(), engine.create_stream());
    assert!(engine
        .process_batch(
            &[&[0.0; 160], &[0.0; 320]],
            &mut [&mut a, &mut b],
            16000,
            16000
        )
        .is_err());
    assert!(engine
        .process_batch(&[&[0.0; 160]], &mut [&mut a, &mut b], 16000, 16000)
        .is_err());
}
