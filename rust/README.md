# fast-dpdfnet (Rust)

Native Rust runtime for [Ceva-IP/DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) baseline speech enhancement. It needs no ONNX Runtime, no Python and no export step. It reads the weights straight out of the upstream `baseline.onnx` and runs the network with its own SIMD kernels.

It has the same features as the Python `FastDPDFNet` runtime:

- offline `enhance()` with look-ahead delay compensation
- streaming `process_chunk()` with chunks of any multiple of 10 ms
- batched `process_batch()`, where streams can join or leave between calls
- 8 kHz and 16 kHz input and output, using the same half-band resampler

## Usage

```bash
cargo build --release

# Downloads the upstream checkpoint to ~/.cache/fast-dpdfnet on first use
./target/release/fast-dpdfnet enhance noisy.wav clean.wav
./target/release/fast-dpdfnet benchmark
```

```rust
use fast_dpdfnet::FastDpdfNet;

let engine = FastDpdfNet::from_onnx_file("baseline.onnx")?;
let mut a = engine.create_stream();
let mut b = engine.create_stream();
// Two 40 ms chunks at 8 kHz in, 16 kHz out, one network pass.
let out = engine.process_batch(&[&chunk_a, &chunk_b], &mut [&mut a, &mut b], 8000, 16000)?;
```

`FastDpdfNet` is `Sync`. Share one engine between threads and give each stream its own `StreamState`.

## Accuracy

Each check compares one output against a reference on the same input:

| Rust output | Reference | Result |
|---|---|---|
| 8 s stream, 10/40/100 ms chunks | upstream ONNX model, frame by frame in ONNX Runtime | 112 dB SNR, max abs error 2.3e-6 |
| `enhance()` on `docs/audio/scenario1_voices_1_noisy.wav`, 16 k / 8 k / 8→16 k | Python `FastDPDFNet.enhance()` | at most 1–2 LSB difference in the 16-bit output |

The Python test suite treats more than 105 dB SNR as identical.

## Speed

Single thread pinned to one core of an AMD Ryzen AI MAX+ 395 (Zen 5, AVX-512). Input is the same 8 s signal for both. Values are milliseconds of CPU per stream (median of three alternating rounds); lower is better.

| Configuration | Python + ONNX Runtime | Rust | Speedup |
|---|---:|---:|---:|
| upstream model, T=1 (reference) | 179 | — | — |
| batch=1, 10 ms chunks | 225 | 77 | 2.9× |
| batch=1, 40 ms chunks | 102 | 49 | 2.1× |
| batch=1, 100 ms chunks | 85 | 46 | 1.8× |
| batch=8, 40 ms chunks | 63 | 33 | 1.9× |
| batch=8, 100 ms chunks | 50 | 37 | 1.4× |
| batch=32, 100 ms chunks | 50 | 44 | 1.1× |

The Python INT8 model at batch=8 takes 43 ms, still slower than Rust in FP32.

The gains come from four places:
- GRU and linear weights are packed once at load time. Single-row products keep independent accumulator registers, so they don't wait on FMA latency.
- Feature maps are channels-last, so every 1x1 and time-axis convolution is one matrix product, with no transposes.
- Gate nonlinearities are vectorized.
- There is no per-call Python or ONNX Runtime overhead.

At batch=1, reading the 4 MB of recurrent weights per frame from L3 sets the limit.

## Scope and limits

- Only the 16 kHz `baseline` checkpoint (`profile=dpdfnet_16khz`). The DPRNN variants (`dpdfnet2/4/8`) are a different network.
- FP32 only, no INT8 path.
- Kernels are selected at runtime: AVX-512, then AVX2+FMA, then portable code. Set `FAST_DPDFNET_ISA=avx2` or `generic` to force a lower tier. Other architectures use the portable kernels. They are correct but have not been tuned or benchmarked.
- Integration tests need the model. Set `FAST_DPDFNET_TEST_BASELINE_ONNX`, or run `fast-dpdfnet benchmark` once to fill the cache. Without it they are skipped.
- `enhance(x, 16000, 8000)` returns `len(x) / 2` samples. Python returns one more sample in that case.
