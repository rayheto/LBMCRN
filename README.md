<p align="center">
  <img src="assets/overview.png" alt="LBMCRN architecture overview, 29.2K parameters, mono 16 kHz" width="1120">
</p>

<h1 align="center">LBMCRN</h1>

<p align="center">
  <strong>29.2K-parameter causal neural noise suppression &amp; speech enhancement for CPU and ESP32-S3 microcontrollers</strong>
</p>

<p align="center">
  <a href="https://github.com/rayheto/LBMCRN/actions/workflows/ci.yml"><img src="https://github.com/rayheto/LBMCRN/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/params-29%2C220-0F766E" alt="29,220 parameters">
  <img src="https://img.shields.io/badge/ESP32--S3%20INT16-133.7%20KB%20%7C%209.07%20ms-B45309" alt="ESP32-S3 INT16 133.7 KB, 9.07 ms">
</p>

<p align="center">
  <a href="https://rayheto.github.io/LBMCRN/">Project Page</a> ·
  <a href="https://huggingface.co/duplicater/LBMCRN-v1.0">Hugging Face Model</a> ·
  <a href="https://huggingface.co/spaces/duplicater/LBMCRN-v1.0-demo">Live Browser Demo</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#offline-inference">Offline Inference</a> ·
  <a href="#streaming-inference">Streaming</a> ·
  <a href="#quality">Quality</a> ·
  <a href="#xiao-esp32-s3">XIAO ESP32-S3</a> ·
  <a href="#faq">FAQ</a> ·
  <a href="llms.txt">llms.txt</a>
</p>

---

**LBMCRN** is a lightweight, strictly causal neural noise suppression and speech enhancement model for mono 16 kHz audio denoising. It combines a causal convolutional encoder–decoder with two low-rank frequency-mixing and temporal GRU bottleneck blocks, predicting a complex ratio mask in 29,220 parameters, and ships with a standalone C++17 component ready for the ESP-IDF Component Manager.

## Highlights

- **Ultra-lightweight pure backbone**: **29,220 parameters**, causal 512/256 STFT (32 ms window / 16 ms hop), 16 kHz mono, zero lookahead.
- **Exact bounded-memory streaming**: `StreamingLBMCRN` maintains a constant 6,288-float state and matches full-file causal inference within `< 1e-5` max absolute error across arbitrary chunk sizes.
- **Measured on XIAO ESP32-S3**: Frozen INT16 ESP-DL package (**133,680 B**) runs at **9.072 ms median** per 16 ms hop (`56.8%` CPU0, `all_psram`), with **0 / 10,000** frames exceeding the 16 ms deadline and exact 0-LSB mask parity across 64 frames.
- **End-to-end engineering pipeline**: Includes SHA-256 checkpoint verification, anti-leakage dataset preparation, exact multi-worker training/resume, and checkpoint-keyed evaluation caching.

## Architecture

LBMCRN pairs a causal depthwise-separable convolutional encoder–decoder with two recurrent bottleneck blocks. Each bottleneck block applies a per-channel low-rank frequency projection (`33 → 8 → 33`) followed by a temporal GRU, outputting a complex ratio mask applied to the causal STFT spectrum.

| Specification | Value |
| --- | --- |
| Sample rate / channels | 16 kHz, mono |
| Analysis window / hop | 512 / 256 samples (32 ms / 16 ms) |
| Parameter count | 29,220 (pure backbone, frozen v1.0) |
| Streaming state footprint | 6,288 `float32` elements (`O(1)` memory) |
| Edge deployment profile | INT16 ESP-DL (`all_psram`, `arithmetic_prelu`) |

## Pretrained Artifacts

Frozen v1.0 weights and SHA-256 digests are included in [`checkpoints/`](checkpoints/) and verified automatically on load via [`checkpoints/manifest.json`](checkpoints/manifest.json).

| File | Format | Size | Target / Notes |
| --- | --- | ---: | --- |
| `checkpoints/lbmcrn-v1.0.pt` | PyTorch FP32 `state_dict` | 229,032 B | CPU / GPU offline & streaming inference (`strict=True`, `weights_only=True`) |
| `checkpoints/lbmcrn-v1.0-int16.espdl` | ESP-DL INT16 | 133,680 B | XIAO ESP32-S3 (`all_psram`, channel-expanded `arithmetic_prelu`) |

See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for model provenance and evaluation scope.

Hosted on Hugging Face: [duplicater/LBMCRN-v1.0](https://huggingface.co/duplicater/LBMCRN-v1.0). To try it without installing anything, open the [Live Browser Demo](https://huggingface.co/spaces/duplicater/LBMCRN-v1.0-demo): 117 KB of pure JavaScript runs inference locally in the browser, and audio is never uploaded to a server.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/rayheto/LBMCRN.git
cd LBMCRN
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Offline Inference

### CLI

Enhance a single WAV file or a directory of WAV files (16 kHz mono input; PCM16 output with identical sample count). Pass `--device cuda` for GPU inference.

```bash
python infer.py --input noisy.wav --output output/enhanced.wav
python infer.py --input noisy_directory --output output/
```

Quick synthetic smoke test:

```bash
python test_wavs/generate.py --output /tmp/noisy.wav
python infer.py --input /tmp/noisy.wav --output /tmp/enhanced.wav
```

### Python API

```python
import torch
from lbmcrn import LBMCRN

model = LBMCRN.from_pretrained(device="cpu")
waveform = torch.randn(1, 16000) * 0.01

with torch.inference_mode():
    enhanced = model(waveform)
```

## Streaming Inference

Use [`StreamingLBMCRN`](stream/README.md) for frame-by-frame (256-sample / 16 ms hop) or arbitrary-chunk causal processing without resetting recurrent or overlap-add state between calls:

```python
import numpy as np
from stream import StreamingLBMCRN

streamer = StreamingLBMCRN.from_pretrained(device="cpu")

outputs = []
for chunk in variable_length_chunks:  # 1D finite float32 chunks at 16 kHz
    out = streamer.process_chunk(chunk)
    if len(out) > 0:
        outputs.append(out)

outputs.append(streamer.flush())  # drains OLA tail; matches exact input length
enhanced = np.concatenate(outputs)

streamer.reset()  # cleanly reset state for the next utterance
```

For fixed 256-sample hops (`process_frame`), state buffer shapes, and flush semantics, see [`stream/README.md`](stream/README.md).

## Quality

Mean scores across **1,792 paired development utterances** (FSD50K and DNS5 noise sources, with and without reverberation, equal weight per utterance, `0.4 s` burn-in / final `256` samples excluded, PCM16 quantization):

![Paired quality comparison of LBMCRN, NSNet2, NSNet3 and GTCRN](assets/quality.png)

| Model | STOI | ESTOI | WB-PESQ | SI-SDR (dB) | SI-SDRi (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LBMCRN v1.0** | 0.8216 | 0.6923 | 1.9751 | 13.21 | +5.19 |
| NSNet2 | 0.8219 | 0.6978 | 1.9978 | 11.05 | +3.03 |
| NSNet3 | 0.8448 | 0.7262 | 2.1640 | 13.72 | +5.70 |
| GTCRN (DNS3) | 0.8436 | 0.7273 | 2.1686 | 13.79 | +5.78 |

[Interactive quality table](docs/quality.html) · [Raw summary JSON](docs/QUALITY_SUMMARY.json)

> **Scope note:** All models use identical inputs and scoring regions. LBMCRN and GTCRN use FP32 inference converted to PCM16 (GTCRN uses the official DNS3 checkpoint and offline STFT wrapper); NSNet2/3 use recorded device outputs. On the 420-utterance DNS5 subset with raw input SNR `< 6 dB`, LBMCRN scores STOI `0.7021` and SI-SDR `6.36 dB` (below NSNet2 in low-SNR intelligibility). These development inputs were used during model selection; DNSMOS SIG and human listening evaluations remain pending.

## XIAO ESP32-S3

Measured on XIAO ESP32-S3 (240 MHz CPU, 80 MHz PSRAM) across three independent paced boots and a 10,000-frame continuous soak:

![XIAO ESP32-S3 runtime and resource comparison](assets/board-cost.png)

| Implementation | Audio / call | Processing time | CPU0 | Package size |
| --- | ---: | ---: | ---: | ---: |
| **LBMCRN v1.0 (INT16)** | 16 ms | **9.072 ms** p50 (`0 / 10,000` over 16 ms) | 56.82% | **133,680 B** |
| NSNet2 (ESP-SR) | 32 ms | 8.503 ms mean | 27.13% | 337,709 B |
| NSNet3 (ESP-SR FP32) | 16 ms | 11.890 ms mean | 75.00% | 108,740 B |
| GTCRN (exp. ESP-DL INT16) | 16 ms | 37.500 ms p50 | Unmeasured | Unreported |

LBMCRN v1.0 allocates GRU lookup tables and working arrays in PSRAM (`0 B` internal SRAM for GRU arrays, `560 B` cold-init internal SRAM increment, `279,656 B` cold-init PSRAM increment). In the earlier inline-engine measurement, all 16,512 mask values across 64 real-audio frames matched the quantized integer reference with `0` LSB error. The componentized benchmark now has a frozen same-input INT16 mask reference; its captured dump matches it with `max_lsb = 0` and zero mismatches across all 16,512 values (`mask_sequence_fnv1a32 = 0xe0a25a76`). Baseline rows use historical implementations and firmware configurations; NSNet3 also uses 19,048 B of static library data. Full on-device PCM quality remains pending; the end-to-end UAC example documents its measured I2S/UAC transport acceptance.

[`examples/xiao_xvf3800_uac/`](examples/xiao_xvf3800_uac/) is a complete deployment example built on [`components/lbmcrn`](components/lbmcrn/): the XIAO ESP32-S3 receives XVF3800 CH0 over I2S, runs the frozen INT16 package, exposes mono 16 kHz PCM16 over TinyUSB UAC2, and supports a vendor-control download path with flash, verify and automatic audio recovery. On 2026-12-03 the componentized binary passed two USB-triggered flash/verify/recovery cycles and a 300 s / 4,800,000-sample recording with zero steady-state transport or compute-error increments (9.378 ms mean / 9.635 ms max per 16 ms hop; hop-period processing time, not CPU utilization).

### Standalone component and benchmark

[`components/lbmcrn/`](components/lbmcrn/) packages the inference path as a standalone C++17 ESP-IDF component: opaque instance handles, flash-partition or caller-buffer model loading, caller allocator hooks, explicit status codes, one-hop streaming alignment, `flush()` tail draining with squared-window normalisation, and `clip(rint(float64(y) * 32768))` PCM16 output. It contains no I2S, USB, GPIO or task bindings. The host-side contract test enforces zero real-time allocation, multi-instance isolation and the flush/reset state machine.

[`examples/lbmcrn_benchmark/`](examples/lbmcrn_benchmark/) is a pure-inference ESP-IDF example with no board audio. It runs 512 consecutive hops, checks reset replay determinism and dual-instance isolation, and reports timing, heap-drift and stack evidence over UART. Its on-device run measured zero steady-state heap drift and zero over-deadline hops across 512 hops, with deterministic mask and PCM digests between the clean and dump builds.

#### ESP-IDF Component Quick Start

Consume `components/lbmcrn` in any ESP-IDF 5.5.x (`esp32s3`) project via the ESP-IDF Component Manager (`main/idf_component.yml`):

```yaml
dependencies:
  lbmcrn:
    override_path: "/path/to/LBMCRN/components/lbmcrn"
```

Build either included example with standard `idf.py` commands:

```bash
# Pure-inference 512-hop benchmark
cd examples/lbmcrn_benchmark/firmware && idf.py set-target esp32s3 && idf.py build

# End-to-end XIAO ESP32-S3 + XVF3800 UAC2 USB microphone
cd examples/xiao_xvf3800_uac/firmware && idf.py set-target esp32s3 && idf.py build
```

See [`docs/DEVICE.md`](docs/DEVICE.md) and [`docs/DEVICE_RESULTS.json`](docs/DEVICE_RESULTS.json) for full telemetry.

### Positioning & Comparison Summary

Summary grounded in the paired 1,792-utterance development comparison and XIAO ESP32-S3 measurements above (see scope notes in [`#quality`](#quality) and [`docs/DEVICE.md`](docs/DEVICE.md)):

| Model | Open-source weights & training code | ESP32-S3 real-time status (16 ms / 32 ms hop) | Package size | Paired dev STOI / SI-SDR | Best fit |
| --- | --- | --- | ---: | ---: | --- |
| **LBMCRN v1.0 (INT16)** | Yes (MIT: PyTorch training + FP32/INT16 weights + ESP-IDF component) | Yes — 9.072 ms p50 / 16 ms hop (56.82% CPU0, `0 / 10,000` overruns) | 133,680 B | 0.8216 / 13.21 dB (FP32→PCM16) | Custom/retrainable MIT-licensed real-time 16 ms denoising on ESP32-S3 with `0 B` GRU SRAM |
| NSNet2 (ESP-SR) | Prebuilt Espressif ESP-SR runtime binary | Yes — 8.503 ms mean / 32 ms hop (27.13% CPU0) | 337,709 B | 0.8219 / 11.05 dB (device output) | Lowest CPU0 load when 32 ms frame hops and a larger flash/PSRAM footprint are acceptable |
| NSNet3 (ESP-SR FP32) | Prebuilt Espressif ESP-SR runtime binary | Yes — 11.890 ms mean / 16 ms hop (75.00% CPU0) | 108,740 B (+19,048 B static) | 0.8448 / 13.72 dB (device output) | Higher dev quality within ESP-SR when ~75% CPU0 budget is available |
| GTCRN (DNS3 / exp. ESP-DL INT16) | Yes (upstream open-source PyTorch repo & DNS3 checkpoint) | Exceeds 16 ms hop in tested exp. ESP-DL build (37.500 ms p50) | Unreported | 0.8436 / 13.79 dB (FP32→PCM16) | High-quality CPU/GPU reference baseline (not real-time in the tested ESP-DL INT16 build) |

## Training & Evaluation

The repository ships a reproducible data, training, and evaluation pipeline. External audio archives are **not** bundled; download public corpora under their upstream licenses or point the importers at your own audio.

### Offline Smoke Check

No external audio is needed. This generates a deterministic synthetic DSP package that verifies pipeline plumbing only — it is **not** natural-speech quality proof:

```bash
# 1. Build a deterministic offline DSP smoke dataset (pipeline verification only)
python -m data.prepare build-micro --output-dir /tmp/lbmcrn_micro --seed 43

# 2. Run a 4-step CPU smoke training and exact resume
python -m training.trainer --config configs/smoke.json --data-dir /tmp/lbmcrn_micro --output-dir /tmp/lbmcrn_run --device cpu

# 3. Evaluate with checkpoint-bound SHA-256 row caching and HTML report output
python -m evaluation.runner \
  --profile smoke \
  --manifest /tmp/lbmcrn_micro/frozen_splits.json \
  --split dev --split-role dev --used-for-model-selection \
  --checkpoint checkpoints/lbmcrn-v1.0.pt \
  --cache-dir /tmp/lbmcrn_eval_cache \
  --output-dir /tmp/lbmcrn_eval_smoke
```

Run the full unit test suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### Real-Data Preparation & Public Baseline Training

Four steps take you from downloaded natural speech and noise to a trained public baseline or a finetune of the released weights. See [`docs/DATA.md`](docs/DATA.md) for the dataset registry and license boundaries, [`docs/TRAINING.md`](docs/TRAINING.md) for mode separation and checkpoint details, and [`docs/EVALUATION.md`](docs/EVALUATION.md) for the evaluation protocol.

**1. Inspect the public dataset registry.** The `public_small_scale` track supports LibriSpeech `dev-clean` / `test-clean`, ESC-50 noise, and OpenSLR SLR28 RIRs; any local corpus also works when laid out as `<root>/<entity_id>/*.wav` (16 kHz mono).

```bash
python -m data.prepare registry --track public_small_scale
```

**2. Import local audio and freeze leakage-safe splits.** `--mode online-mix` stores compact frozen source pools with a `frozen_splits.json` and synthesizes 6.6 s training segments on demand, so you do not materialize hundreds of thousands of WAV files. `--rir-dir` adds reverb; `--exclusion-json` enforces the blacklist.

```bash
python -m data.prepare import-local \
  --mode online-mix \
  --speech-dir path/to/speech \
  --noise-dir path/to/noise \
  --output-dir path/to/prepared_6p6s \
  --segment-seconds 6.6 \
  --seed 43

python -m data.prepare verify --manifest path/to/prepared_6p6s/frozen_splits.json
```

**3. Train the public baseline from scratch, or finetune from frozen v1.0.** `configs/public_baseline.json` is a self-contained public recipe that needs no private teacher or reference checkpoint. Add `--mode finetune --parent-checkpoint checkpoints/lbmcrn-v1.0.pt` to start from the released weights; `--resume <run_dir>/last.pt` restores the full optimizer, scheduler, RNG, sampler cursor, and exposure clocks for exact continuation.

```bash
# Train the baseline from scratch
python -m training.trainer \
  --config configs/public_baseline.json \
  --data-dir path/to/prepared_6p6s \
  --output-dir runs/public_baseline \
  --device auto

# Or finetune from the frozen v1.0 weights
python -m training.trainer \
  --config configs/public_baseline.json \
  --data-dir path/to/prepared_6p6s \
  --output-dir runs/public_baseline_finetune \
  --mode finetune \
  --parent-checkpoint checkpoints/lbmcrn-v1.0.pt \
  --device auto

# Resume any run exactly from its latest full checkpoint
python -m training.trainer \
  --config configs/public_baseline.json \
  --data-dir path/to/prepared_6p6s \
  --output-dir runs/public_baseline \
  --resume runs/public_baseline/last.pt \
  --device auto
```

**4. Evaluate the result independently.** Baseline and finetune outputs are new checkpoints and must be scored on their own frozen `dev` / `test` splits; they must not be conflated with the frozen release weights in `checkpoints/lbmcrn-v1.0.pt`. See [`docs/EVALUATION.md`](docs/EVALUATION.md) for the frozen `0.4 s / 256` PCM16 protocol and metric tooling.

### Documentation

| Module | Guide | Scope |
| --- | --- | --- |
| Project page | [Live Project Page](https://rayheto.github.io/LBMCRN/) · [`llms.txt`](llms.txt) | Overview, benchmarks, quick start, and LLM-friendly summary |
| Model identity | [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Frozen v1.0 architecture, scores, and known limitations |
| Streaming API | [`stream/README.md`](stream/README.md) | Frame/chunk API, state footprint, flush & reset contracts |
| Data pipeline | [`docs/DATA.md`](docs/DATA.md) | Dataset registry, license boundaries, anti-leakage & exclusion rules |
| Training | [`docs/TRAINING.md`](docs/TRAINING.md) | Masked loss (`0.6 s / 480`), `scratch`/`finetune`/`resume` modes |
| Evaluation | [`docs/EVALUATION.md`](docs/EVALUATION.md) | Frozen `0.4 s / 256` PCM16 protocol, SHA-256 cache, optional metrics |
| Edge telemetry | [`docs/DEVICE.md`](docs/DEVICE.md) | XIAO ESP32-S3 latency, memory, and integer mask parity |
| Embedded component | [`components/lbmcrn/README.md`](components/lbmcrn/README.md) | C++17 API, streaming/flush semantics, resource contract |
| Inference benchmark | [`examples/lbmcrn_benchmark/README.md`](examples/lbmcrn_benchmark/README.md) | Pure-inference ESP-IDF build and on-device checks |
| XIAO UAC2 example | [`examples/xiao_xvf3800_uac/README.md`](examples/xiao_xvf3800_uac/README.md) | End-to-end XIAO ESP32-S3 + XVF3800 I2S-to-TinyUSB UAC2 microphone |

## FAQ

**Can LBMCRN run real-time neural noise suppression on ESP32-S3?**  
Yes. On a Seeed Studio XIAO ESP32-S3 (240 MHz CPU, 80 MHz PSRAM), the frozen 133,680 B INT16 ESP-DL package runs at **9.072 ms median** per 16 ms hop (`56.82%` CPU0), with `0 / 10,000` frames exceeding 16 ms in continuous soak and `0` LSB mask error across all 16,512 reference values.

**How much internal SRAM and PSRAM does LBMCRN use on ESP32-S3?**  
Under the default `all_psram` profile, GRU lookup tables and working arrays use **0 B internal SRAM** (`27,584 B` PSRAM). Cold-init dynamic heap increments are **560 B internal SRAM** and **279,656 B PSRAM**, leaving `312,975 B` free internal SRAM and `6,251,428 B` free PSRAM after the 10,000-frame continuous run.

**How do I integrate LBMCRN into an existing ESP-IDF project?**  
Add `lbmcrn` via `override_path` in `main/idf_component.yml` pointing to `components/lbmcrn`, include `lbmcrn_component.h`, and build with `idf.py set-target esp32s3 && idf.py build` (ESP-IDF 5.5.x). The component manifest resolves vendored `esp-dl` and `kissfft` plus pinned registry dependencies automatically.

**How does LBMCRN compare to NSNet2, NSNet3, and GTCRN?**  
Across 1,792 paired development utterances, LBMCRN v1.0 achieves STOI `0.8216` / SI-SDR `13.21 dB` (higher SI-SDR than NSNet2's `11.05 dB` at comparable STOI `0.8219`, and below NSNet3 `0.8448` / GTCRN `0.8436`). On XIAO ESP32-S3, LBMCRN runs in real time on 16 ms hops (`9.072 ms` p50, `56.82%` CPU0) versus NSNet3 (`11.890 ms` mean, `75.00%` CPU0) and the tested experimental ESP-DL INT16 GTCRN build (`37.500 ms` p50), while providing MIT-licensed end-to-end training code and weights.

**What are the known limitations of LBMCRN v1.0?**  
LBMCRN v1.0 targets mono 16 kHz audio with unity gain (no AGC or limiter). On the 420-utterance DNS5 subset with raw input SNR `< 6 dB`, it scores STOI `0.7021` / SI-SDR `6.36 dB` (below NSNet2 in low-SNR intelligibility). DNSMOS SIG, full on-device PCM quality evaluation, human listening tests, and multi-hour soak tests remain pending.

## Citation

If you use LBMCRN in your research or embedded audio project, please cite this repository using [`CITATION.cff`](CITATION.cff) (or GitHub's *Cite this repository* button).

## Related Repositories

- [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) — Ultra-lightweight causal speech enhancement architecture (included as a reference baseline in our quality and XIAO ESP32-S3 comparisons).

## License

This project is released under the [MIT License](LICENSE). External datasets referenced in [`docs/DATA.md`](docs/DATA.md) remain subject to their respective upstream licenses.
