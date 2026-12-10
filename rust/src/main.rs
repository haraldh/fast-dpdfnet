//! `fast-dpdfnet` command-line tool: `enhance`, `benchmark`, `stream-raw`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use fast_dpdfnet::{hub, FastDpdfNet};

const USAGE: &str = "\
Usage:
  fast-dpdfnet enhance <input.wav> <output.wav> [--model PATH|baseline] [--output-sr 8000|16000]
  fast-dpdfnet benchmark [--model PATH|baseline] [--wav FILE] [--duration SECONDS] [--runs N]
  fast-dpdfnet stream-raw <in.f32> <out.f32> [--model PATH|baseline] [--chunk-frames T]

enhance     Denoise a 16-bit PCM WAV (8 kHz or 16 kHz, mono or mixed down).
benchmark   Measure single-thread throughput for several batch/chunk configurations.
stream-raw  Stream raw little-endian f32 16 kHz samples through a fresh stream (for parity checks).

--model defaults to \"baseline\", downloaded to $FAST_DPDFNET_CACHE or ~/.cache/fast-dpdfnet.";

type BoxErr = Box<dyn std::error::Error>;

struct Args {
    positional: Vec<String>,
    model: String,
    output_sr: Option<u32>,
    wav: Option<String>,
    duration: f32,
    runs: usize,
    chunk_frames: usize,
}

fn parse_args(mut it: impl Iterator<Item = String>) -> Result<Args, BoxErr> {
    let mut a = Args {
        positional: Vec::new(),
        model: "baseline".into(),
        output_sr: None,
        wav: None,
        duration: 8.0,
        runs: 5,
        chunk_frames: 10,
    };
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--model" => a.model = val("--model")?,
            "--output-sr" => a.output_sr = Some(val("--output-sr")?.parse()?),
            "--wav" => a.wav = Some(val("--wav")?),
            "--duration" => a.duration = val("--duration")?.parse()?,
            "--runs" => a.runs = val("--runs")?.parse()?,
            "--chunk-frames" => a.chunk_frames = val("--chunk-frames")?.parse()?,
            "-h" | "--help" => return Err(USAGE.into()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n\n{USAGE}").into()),
            _ => a.positional.push(arg),
        }
    }
    Ok(a)
}

fn read_wav(path: &str) -> Result<(Vec<f32>, u32), BoxErr> {
    let mut r = hound::WavReader::open(path)?;
    let spec = r.spec();
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!("{path}: only 16-bit PCM WAV is supported").into());
    }
    let ch = spec.channels as usize;
    let raw: Vec<i16> = r.samples::<i16>().collect::<Result<_, _>>()?;
    let mono = raw
        .chunks_exact(ch)
        .map(|f| f.iter().map(|&s| s as f32 / 32768.0).sum::<f32>() / ch as f32)
        .collect();
    Ok((mono, spec.sample_rate))
}

fn write_wav(path: &str, audio: &[f32], sr: u32) -> Result<(), BoxErr> {
    if let Some(dir) = PathBuf::from(path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    {
        std::fs::create_dir_all(dir)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in audio {
        w.write_sample((s * 32768.0).clamp(-32768.0, 32767.0) as i16)?;
    }
    w.finalize()?;
    Ok(())
}

fn load_engine(model: &str) -> Result<FastDpdfNet, BoxErr> {
    let path = hub::resolve_model(model, None)?;
    Ok(FastDpdfNet::from_onnx_file(path)?)
}

fn cmd_enhance(a: &Args) -> Result<(), BoxErr> {
    let [input, output] = a.positional.as_slice() else {
        return Err(USAGE.into());
    };
    let (audio, sr) = read_wav(input)?;
    let out_sr = a.output_sr.unwrap_or(sr);
    let engine = load_engine(&a.model)?;
    let t0 = Instant::now();
    let clean = engine.enhance(&audio, sr, out_sr)?;
    let dt = t0.elapsed().as_secs_f64();
    let dur = audio.len() as f64 / sr as f64;
    write_wav(output, &clean, out_sr)?;
    println!(
        "Saved {output} | audio={dur:.2}s | wall={:.1}ms (RTF={:.4})",
        dt * 1e3,
        dt / dur
    );
    Ok(())
}

/// Deterministic harmonic speech-like bursts plus white noise (xorshift + Box-Muller).
fn synthetic_noisy_speech_16k(duration_s: f32) -> Vec<f32> {
    let n = (duration_s * 16000.0) as usize;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut uniform = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let tau = std::f64::consts::TAU;
    let mut phase = 0.0f64;
    let mut voice = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / 16000.0;
        let env = if (tau * 0.6 * t).sin() > -0.1 {
            1.0
        } else {
            0.0
        } * (0.5 + 0.5 * (tau * 3.2 * t).sin().powi(2));
        phase += tau * (140.0 + 25.0 * (tau * 1.1 * t).sin()) / 16000.0;
        let v: f64 = (1..10).map(|k| (k as f64 * phase).sin() / k as f64).sum();
        voice.push((v, env));
    }
    let peak = voice.iter().map(|(v, _)| v.abs()).fold(0.0, f64::max);
    voice
        .into_iter()
        .map(|(v, env)| {
            let noise = (-2.0 * uniform().ln()).sqrt() * (tau * uniform()).cos() * 0.04;
            ((v / peak) * 0.45 * env + noise).clamp(-0.99, 0.99) as f32
        })
        .collect()
}

fn cmd_benchmark(a: &Args) -> Result<(), BoxErr> {
    let engine = load_engine(&a.model)?;
    let pcm = match &a.wav {
        Some(w) => {
            let (audio, sr) = read_wav(w)?;
            if sr == 16000 {
                audio
            } else if sr == 8000 {
                let mut up = Vec::new();
                fast_dpdfnet::dsp::HalfBand2xResampler::new().upsample_8k_to_16k(&audio, &mut up);
                up
            } else {
                return Err(format!("benchmark WAV must be 8 or 16 kHz (got {sr})").into());
            }
        }
        None => synthetic_noisy_speech_16k(a.duration),
    };
    let n_frames = (pcm.len() / 1600) * 10;
    let pcm = &pcm[..n_frames * 160];
    let dur = pcm.len() as f64 / 16000.0;
    println!(
        "Input: {dur:.2}s @ 16 kHz ({n_frames} frames), single thread, median of {} runs\n",
        a.runs
    );
    println!(
        "{:<34} | {:>12} | {:>14}",
        "Configuration", "ms / stream", "Throughput"
    );
    println!("{}", "-".repeat(66));

    for (b, t) in [(1usize, 1usize), (1, 4), (1, 10), (8, 4), (8, 10), (32, 10)] {
        let n_sub = (n_frames / t) * t;
        let step = t * 160;
        let run = || -> Result<f64, BoxErr> {
            let mut states: Vec<_> = (0..b).map(|_| engine.create_stream()).collect();
            let t0 = Instant::now();
            for pos in (0..n_sub * 160).step_by(step) {
                let chunk = &pcm[pos..pos + step];
                let chunks = vec![chunk; b];
                let mut refs: Vec<_> = states.iter_mut().collect();
                std::hint::black_box(engine.process_batch(&chunks, &mut refs, 16000, 16000)?);
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / b as f64 * (n_frames as f64 / n_sub as f64))
        };
        run()?; // warm-up
        let mut times = (0..a.runs).map(|_| run()).collect::<Result<Vec<_>, _>>()?;
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        println!(
            "{:<34} | {:>12.1} | {:>10.1}x RT",
            format!("rust (batch={b}, {}ms chunks)", t * 10),
            med,
            dur * 1e3 / med
        );
    }
    Ok(())
}

fn cmd_stream_raw(a: &Args) -> Result<(), BoxErr> {
    let [input, output] = a.positional.as_slice() else {
        return Err(USAGE.into());
    };
    let bytes = std::fs::read(input)?;
    let pcm: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let engine = load_engine(&a.model)?;
    let step = a.chunk_frames * 160;
    let n = (pcm.len() / step) * step;
    let mut st = engine.create_stream();
    let mut out = Vec::with_capacity(n);
    for chunk in pcm[..n].chunks_exact(step) {
        out.extend(engine.process_chunk(chunk, &mut st, 16000, 16000)?);
    }
    std::fs::write(
        output,
        out.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    Ok(())
}

fn main() -> ExitCode {
    let mut it = std::env::args().skip(1);
    let Some(cmd) = it.next() else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    let result = parse_args(it).and_then(|a| match cmd.as_str() {
        "enhance" => cmd_enhance(&a),
        "benchmark" => cmd_benchmark(&a),
        "stream-raw" => cmd_stream_raw(&a),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command {other:?}\n\n{USAGE}").into()),
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
