# fast-dpdfnet

**Cut CPU usage by up to 82%–84% (5.6×–6.4× faster) and model size by 67% (`8.4 MB → 2.8 MB`) for [Ceva-IP/DPDFNet](https://github.com/ceva-ip/DPDFNet) real-time speech enhancement — with identical audio quality.**

---

## Native Rust Runtime (`rust/`)

[`rust/`](rust/) is a self-contained Rust crate that loads the upstream `baseline.onnx` directly. It needs no ONNX Runtime, no Python and no export step. It runs the network with its own AVX-512 / AVX2 kernels, selected at runtime. Its output matches the upstream model to `112 dB` SNR, and `enhance()` matches the Python runtime to within 1–2 LSB of the 16-bit output.

| Configuration | Python `fast-dpdfnet` (`FP32`) | Rust (`FP32`) | Rust Speedup |
| :--- | ---: | ---: | ---: |
| `batch=1`, `10ms` chunks | `36×` real-time | **`104×` real-time** | **`2.9×`** |
| `batch=1`, `40ms` chunks | `78×` real-time | **`164×` real-time** | **`2.1×`** |
| `batch=1`, `100ms` chunks | `94×` real-time | **`173×` real-time** | **`1.8×`** |
| `batch=8`, `40ms` chunks | `128×` real-time | **`240×` real-time** | **`1.9×`** |
| `batch=8`, `100ms` chunks | `161×` real-time | **`219×` real-time** | **`1.4×`** |
| `batch=32`, `100ms` chunks | `159×` real-time | **`181×` real-time** | **`1.1×`** |

> *Both runtimes ran on the same core of an AMD Ryzen AI MAX+ 395 (Zen 5, single thread, pinned) with the same 8 s input. Values are medians of three alternating rounds; numbers are not comparable with the EPYC benchmarks below. The upstream baseline ran at `45×` real-time on this machine. The Python `INT8` model reaches `185×` real-time at `batch=8`, still below Rust `FP32`. Run `cargo run --release -- benchmark` in `rust/` to measure your own machine. See [`rust/README.md`](rust/README.md) for usage and limits.*

---

## The Crux

[DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) is one of the best open-source causal denoisers available — unlike basic stationary-noise filters (like RNNoise), it removes **competing background voices** (crowded rooms, cafés, offices) as well as street traffic and horns.

However, the official ONNX checkpoints were exported for embedded DSP chips with hardcoded `batch=1`, `10ms` single-frame inputs. On server and desktop CPUs, that forces the processor to reload `8.4 MB` of weights from memory 100 times every second across hundreds of tiny unmerged operations.

`fast-dpdfnet` optimizes the ONNX graph offline and runs inference across short chunks (`40ms–100ms`) and batched audio streams so weights stay hot in CPU cache and SIMD registers:

- **Up to `68%` lower CPU (`3.1×` faster)** for a single real-time audio stream (`batch=1`, `FP32`).
- **Up to `82%` lower CPU (`5.6×` faster)** when batching concurrent audio streams (`batch=8`, `FP32`) — with **100% identical audio output**.
- **Up to `84%` lower CPU (`6.4×` faster)** and **`67%` smaller model size (`8.4 MB → 2.8 MB`)** with optional per-channel `INT8` weight compression.
- **Minimal runtime footprint:** Production inference needs **only `numpy` + `onnxruntime`** (`~150 KB` state per active stream; no PyTorch or SciPy required).

---

## Benchmarks (1 CPU Core)

- **Drop-in ONNX:** Same input/output tensor signature as upstream — swap the `.onnx` file directly inside `sherpa-onnx` or your existing pipeline with zero code changes.
- **`fast-dpdfnet` (`batch=1` / `batch=8`):** Uses the `FastDPDFNet` streaming runtime (`100ms` audio chunks) for 1 stream or multiple concurrent streams.

| Configuration | Model Size | CPU Saved | Throughput (`1 Core`, x86) | Speedup | WB-PESQ ↑ | STOI ↑ | SI-SNR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Noisy Input (Unprocessed)* | — | — | — | — | *1.28* | *0.830* | *0.63 dB* |
| **Upstream Baseline** | `8.4 MB` | — | `10×` real-time | `1.0×` | `2.87` | `0.914` | `13.84 dB` |
| **Drop-in ONNX (`FP32`)** | `8.3 MB` | `-22%` | `13×` real-time | `1.3×` | **`2.87`** | **`0.914`** | **`13.84 dB`** |
| **Drop-in ONNX (`INT8`)** | **`2.8 MB`** | `-37%` | `16×` real-time | `1.6×` | `2.85` | `0.914` | `13.84 dB` |
| **`fast-dpdfnet` (`batch=1`, `FP32`)** | `8.2 MB` | **`-68%`** | `31×` real-time | **`3.1×`** | **`2.87`** | **`0.914`** | **`13.84 dB`** |
| **`fast-dpdfnet` (`batch=8`, `FP32`)** | **`8.2 MB`** | **`-82%`** | **`57×` real-time** | **`5.6×`** | **`2.87`** | **`0.914`** | **`13.84 dB`** |
| **`fast-dpdfnet` (`batch=8`, `INT8`)** | **`2.9 MB`** | **`-84%`** | **`63×` real-time** | **`6.4×`** | `2.85` | `0.914` | `13.84 dB` |

**Column guide:**
- **`CPU Saved` / `Speedup`:** Reduction in CPU time per stream compared to the upstream ONNX checkpoint.
- **`Throughput`:** Seconds of audio processed per 1 second on a single CPU thread (`57× real-time` ≈ `57` concurrent live streams per core; Apple Silicon M-series reaches **`149×` real-time**).
- **`WB-PESQ` (`-0.5` – `4.5`):** ITU-T wideband perceptual voice quality score modeling how natural and clean speech sounds to human listeners.
- **`STOI` (`0.0` – `1.0`):** Speech intelligibility score measuring how clearly spoken words remain understandable (`1.0` = 100%).
- **`SI-SNR` (`dB`):** Scale-invariant signal-to-noise ratio in decibels measuring clean speech energy relative to leftover noise and distortion.

> *Evaluated on 1 thread of an AMD EPYC-Rome x86-64 CPU and across all 9 noise scenes (`0 / 5 / 10 dB` SNR) from [Ceva-IP/DPDFNet_EvalSet](https://huggingface.co/datasets/Ceva-IP/DPDFNet_EvalSet). Run `fast-dpdfnet benchmark` to measure your own machine.*

---

## Audio Samples

<p align="center">
  <img src="docs/audio/spectrogram_comparison.png" width="100%" alt="Spectrogram comparison across Noisy Input, Upstream Baseline, fast-dpdfnet FP32, and fast-dpdfnet INT8" />
</p>

### 1. Competing Background Voices

<sub>Loud background chatter during speaker pauses (`4.5s–6.75s`, `7.5s–8.9s`)</sub>

**Noisy Input**

https://github.com/user-attachments/assets/5898a009-9d11-435e-b06a-68174fa77997

**Upstream Baseline**

https://github.com/user-attachments/assets/c806ec85-012b-4545-9a0c-3815971cdb58

**`fast-dpdfnet` FP32 (`-82%` CPU)**

https://github.com/user-attachments/assets/9d6db9e4-9115-4a26-bc5e-9cf79ecd747d

**`fast-dpdfnet` INT8 (`2.8 MB`)**

https://github.com/user-attachments/assets/f8b37877-0db6-4015-b6e2-c56b7205527e

### 2. Heavy Traffic + Dual-Tone Horns

<sub>Continuous street engine rumble + loud horns at `5.0s` and `7.8s`</sub>

**Noisy Input**

https://github.com/user-attachments/assets/85c91d02-f24c-4f50-84f4-898d56447429

**Upstream Baseline**

https://github.com/user-attachments/assets/06d180ca-8222-460b-93e7-0ea8e62fedf0

**`fast-dpdfnet` FP32 (`-82%` CPU)**

https://github.com/user-attachments/assets/1cdd547a-b007-4fff-937f-73b5135df9c4

**`fast-dpdfnet` INT8 (`2.8 MB`)**

https://github.com/user-attachments/assets/100dbe91-11b5-4758-a4f9-60d67565c84e

<details>
<summary>Download the original WAV files</summary>

| Scenario | Noisy Input | Upstream Baseline | `fast-dpdfnet` (`FP32`, `-82%` CPU) | `fast-dpdfnet` (`INT8`, `2.8 MB`) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Competing Background Voices**<br/><sub>Loud background chatter during speaker pauses (`4.5s–6.75s`, `7.5s–8.9s`)</sub> | [▶ Listen](docs/audio/scenario1_voices_1_noisy.wav) | [▶ Listen](docs/audio/scenario1_voices_2_upstream.wav) | [▶ Listen](docs/audio/scenario1_voices_3_fast_fp32.wav) | [▶ Listen](docs/audio/scenario1_voices_4_fast_int8.wav) |
| **2. Heavy Traffic + Dual-Tone Horns**<br/><sub>Continuous street engine rumble + loud horns at `5.0s` and `7.8s`</sub> | [▶ Listen](docs/audio/scenario2_traffic_horns_1_noisy.wav) | [▶ Listen](docs/audio/scenario2_traffic_horns_2_upstream.wav) | [▶ Listen](docs/audio/scenario2_traffic_horns_3_fast_fp32.wav) | [▶ Listen](docs/audio/scenario2_traffic_horns_4_fast_int8.wav) |

</details>

---

## Installation

```bash
# Minimal production inference runtime (ONLY numpy + onnxruntime)
pip install .

# Include model optimizer/exporter dependencies (adds onnx + torch)
pip install ".[convert]"
```

---

## Quickstart

### 1. CLI: Optimize, Denoise & Benchmark

```bash
# Downloads the upstream model automatically and exports all optimized .onnx variants
fast-dpdfnet optimize --model baseline --output-dir ./models

# Denoise any 8 kHz or 16 kHz 16-bit PCM WAV file
fast-dpdfnet enhance noisy.wav clean.wav

# Benchmark CPU savings on your machine
fast-dpdfnet benchmark
```

*(Note: `fast-dpdfnet optimize --mode t1 --model dpdfnet4` also produces drop-in optimized `.onnx` files for `dpdfnet2`, `dpdfnet4`, `dpdfnet8`, and `dpdfnet2_8khz`.)*

### 2. Python API: Single Stream & Batched Streams

Each stream keeps its own isolated `StreamState` (~`150 KB`), so streams can start or stop independently at any moment while sharing batched CPU passes:

```python
import numpy as np
from fast_dpdfnet import FastDPDFNet

engine = FastDPDFNet("./models/dpdfnet_baseline_bt_fp32.onnx", intra_op_threads=1)

# Single stream (batch=1): 100ms of 16 kHz float32 audio (1,600 samples)
state = engine.create_stream()
clean_chunk = engine.process_chunk(np.zeros(1600, dtype=np.float32), state, sample_rate=16000)

# Batched streams (e.g. 2 concurrent 8 kHz streams, 40ms = 320 samples each)
streams = [engine.create_stream(), engine.create_stream()]
pcm_8k_batch = np.zeros((2, 320), dtype=np.float32)
clean_16k_batch = engine.process_batch(
    pcm_8k_batch,
    states=streams,
    sample_rate=8000,
    output_sample_rate=16000,
)
```

### 3. Drop-In Usage With `sherpa-onnx`

Pass `models/dpdfnet_baseline_t1_fp32.onnx` (or `*_t1_qint8.onnx`) directly into `sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig` — all metadata and tensor names match upstream `DPDFNet` with zero code changes.

---

## Used By

<table>
  <tr>
    <td align="center" width="220">
      <a href="https://heybehalf.com">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/logos/behalf-app-icon-mint.svg" />
          <img src="docs/logos/behalf-app-icon-dark.svg" width="56" height="56" alt="Behalf logo" />
        </picture>
        <br />
        <strong>Behalf</strong>
      </a>
      <br />
      <sub>AI voice proxy for live call screening &amp; triage</sub>
    </td>
    <td align="center" width="220">
      <br />
      <strong>Your Company / App Here</strong>
      <br />
      <sub>Using <code>fast-dpdfnet</code>? Open a PR to add your logo &amp; link!</sub>
    </td>
  </tr>
</table>

---

## Attribution & License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [MODIFICATIONS.md](MODIFICATIONS.md).

Pretrained weights and the underlying DPDFNet architecture are by **Ceva, Inc.** ([ceva-ip/DPDFNet](https://github.com/ceva-ip/DPDFNet), building on [DeepFilterNet2](https://github.com/Rikorose/DeepFilterNet)):

```bibtex
@article{rika2025dpdfnet,
  title  = {DPDFNet: Boosting DeepFilterNet2 via Dual-Path RNN},
  author = {Rika, Daniel and Sapir, Nino and Gus, Ido},
  year   = {2025}
}
```
