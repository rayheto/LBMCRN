# LBMCRN v1.0 — Speech Recognition (WER) Benchmark

**Independent evaluation of frozen LBMCRN v1.0 (29,220 parameters, 16 kHz causal) across full SNR (-5 to +20 dB), 5 noise categories, and 3 ASR architectures.**

## Key Takeaways

- **Pure enhancement (`α = 1.0`) degrades ASR accuracy across all tested engines** (`+4.64` to `+4.96 pp` overall WER) despite improving acoustic SI-SDR (`+2.22 dB`), because single-channel spectral masking increases phonetic substitutions (`+32.8%` to `+46.5%`).
- **Wet/dry residual mixing (`y = α · enhanced + (1 − α) · noisy`) unlocks a zero-retraining win–win operating point** across all three ASR architectures (`α ∈ {0.3, 0.5, 0.7}`), simultaneously improving both SI-SDR and WER.
- **Recommended operating points**: **`α = 0.5`** for general ASR front-ends (`Whisper base.en`: **`-3.68 pp / +10.15% WERR`**; `Zipformer-20M`: **`-1.02 pp / +3.52% WERR`**, net-positive at all 6 SNRs) and **`α = 0.7`** for Kaldi/Vosk (`Vosk Small`: **`-1.09 pp / +2.97% WERR`**, mean **SI-SDRi `+2.25 dB`**).

---

## Executive Scorecard

| ASR Engine | Architecture | Optimal `α` | Noisy WER | Pure LBMCRN (`α=1.0`) | Optimal Mix WER | ΔWER (pp) | Relative WERR | Mean SI-SDRi | Clean WER (Orig → Mix) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Whisper `base.en`** | Encoder–Decoder (74M, int8) | `0.5` | 36.22% | 41.09% (`+4.87`) | **32.54%** | **-3.68** | **+10.15%** | +1.76 dB | 3.90% → 4.08% |
| **Zipformer-20M** | Streaming RNN-T (20M, int8) | `0.5` | 29.04% | 33.68% (`+4.64`) | **28.01%** | **-1.02** | **+3.52%** | +1.76 dB | 9.93% → 8.51% |
| **Vosk Small** | Kaldi TDNN-F (~40 MB) | `0.7` | 36.60% | 41.55% (`+4.96`) | **35.51%** | **-1.09** | **+2.97%** | **+2.25 dB** | 9.22% → 9.40% |

---

## Overall WER Comparison

![Overall Word Error Rate by ASR Engine](../assets/asr-wer-overview.png)

---

## Acoustic Gain vs. ASR Accuracy Frontier

![Acoustic Gain vs. ASR Accuracy Frontier](../assets/asr-wer-frontier.png)

Blending back 30%–50% of the dry noisy input preserves LBMCRN's missed-speech deletion recovery while suppressing the sharp substitution spike that occurs between `α = 0.7` and `α = 1.0`. Notably, `α = 0.7` yields higher overall mean SI-SDRi (`+2.25 dB`) than `α = 1.0` (`+2.22 dB`) by avoiding high-SNR distortion at `+15/+20 dB`.

### Wet/Dry Mix Sweep (`α ∈ {0.0, 0.3, 0.5, 0.7, 1.0}`)

| ASR Engine | `α` | WER | ΔWER (pp) | WERR (%) | `Δ(S+D)` (pp) | Sub / Del / Ins | Mean SI-SDRi |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Whisper `base.en`** | `0.0` | 36.22% | 0.00 | 0.00% | 0.00 | 2,418 / 355 / 3,355 | +0.00 dB |
| | `0.3` | 34.18% | -2.03 | +5.61% | -0.14 | 2,449 / 300 / 3,035 | +1.14 dB |
| | **`0.5`** | **32.54%** | **-3.68** | **+10.15%** | **-0.17** | 2,429 / 316 / 2,761 | +1.76 dB |
| | `0.7` | 35.66% | -0.56 | +1.55% | +0.24 | 2,516 / 297 / 3,220 | +2.25 dB |
| | `1.0` | 41.09% | +4.87 | -13.45% | +4.98 | 3,211 / 405 / 3,336 | +2.22 dB |
| **Zipformer-20M** | `0.0` | 29.04% | 0.00 | 0.00% | 0.00 | 1,749 / 2,963 / 201 | +0.00 dB |
| | `0.3` | 28.21% | -0.83 | +2.85% | -0.92 | 1,801 / 2,756 / 216 | +1.14 dB |
| | **`0.5`** | **28.01%** | **-1.02** | **+3.52%** | **-1.19** | 1,769 / 2,741 / 230 | +1.76 dB |
| | `0.7` | 28.19% | -0.85 | +2.91% | -1.02 | 1,868 / 2,672 / 230 | +2.25 dB |
| | `1.0` | 33.68% | +4.64 | -15.98% | +3.88 | 2,563 / 2,805 / 330 | +2.22 dB |
| **Vosk Small** | `0.0` | 36.60% | 0.00 | 0.00% | 0.00 | 3,702 / 1,846 / 644 | +0.00 dB |
| | `0.3` | 35.81% | -0.79 | +2.15% | -0.92 | 3,856 / 1,537 / 666 | +1.14 dB |
| | `0.5` | 35.71% | -0.89 | +2.42% | -1.42 | 3,942 / 1,366 / 734 | +1.76 dB |
| | **`0.7`** | **35.51%** | **-1.09** | **+2.97%** | **-1.82** | 4,025 / 1,215 / 768 | **+2.25 dB** |
| | `1.0` | 41.55% | +4.96 | -13.55% | +2.95 | 5,057 / 990 / 984 | +2.22 dB |

---

## Breakdown by Input SNR & Noise Category

![WER Improvement Breakdown at Optimal Wet/Dry Mix](../assets/asr-wer-breakdown.png)

### By Input SNR (WER Reduction in pp, Positive = Better)

| Input SNR | Whisper `base.en` (`α=0.5`) | Zipformer-20M (`α=0.5`) | Vosk Small (`α=0.7`) | Mean SI-SDRi (`α=0.5 / 0.7`) |
| ---: | ---: | ---: | ---: | :---: |
| `-5 dB` | **+13.30 pp** (`135.5 → 122.2%`) | **+0.99 pp** (`63.9 → 62.9%`) | **+2.38 pp** (`74.8 → 72.4%`) | `+2.48 / +3.94 dB` |
| `0 dB` | **+9.50 pp** (`48.9 → 39.4%`) | **+1.45 pp** (`44.6 → 43.2%`) | **+2.41 pp** (`57.5 → 55.1%`) | `+2.74 / +3.99 dB` |
| `+5 dB` | -0.11 pp (`14.6 → 14.7%`) | **+2.16 pp** (`24.5 → 22.3%`) | **+0.60 pp** (`37.6 → 37.0%`) | `+2.55 / +3.41 dB` |
| `+10 dB` | -1.06 pp (`7.6 → 8.7%`) | **+0.71 pp** (`17.5 → 16.8%`) | **+1.63 pp** (`23.1 → 21.4%`) | `+2.03 / +2.42 dB` |
| `+15 dB` | -0.04 pp (`5.6 → 5.6%`) | **+0.43 pp** (`12.6 → 12.1%`) | -0.25 pp (`15.1 → 15.4%`) | `+1.07 / +0.86 dB` |
| `+20 dB` | **+0.46 pp** (`5.2 → 4.8%`) | **+0.39 pp** (`11.2 → 10.8%`) | -0.25 pp (`11.6 → 11.8%`) | `-0.31 / -1.12 dB` |

---

## Methodology & Usage

| Parameter | Specification |
| --- | --- |
| **Speech enhancement model** | Frozen `LBMCRN v1.0` (`checkpoints/lbmcrn-v1.0.pt`, 29,220 params, 16 kHz mono, causal 512/256 STFT) |
| **Speech corpus** | LibriSpeech `test-clean` (seed `43`, 30 utterances across 30 speakers, 211.6 s, 564 words/condition, 16,920 noisy words total) |
| **Noise categories** | `stationary_pink` (1/f), `babble` (6 disjoint speakers), `urban_traffic`, `indoor_office`, `nature_weather` (ESC-50 resampled to 16 kHz) |
| **Quantization & SI-SDR** | Exact PCM16 `rint` quantization; SI-SDR measured with `0.4 s` (6,400 samples) burn-in and final `256` samples excluded |
| **Decoding settings** | Deterministic decoding (`beam_size=5`, `temperature=0.0`, `vad_filter=False` for Whisper); unified `jiwer` English normalization |
| **Raw benchmark telemetry** | [`docs/ASR_WER_SUMMARY.json`](ASR_WER_SUMMARY.json) |

### Recommended Front-End Integration

```python
# Zero-retraining wet/dry residual mixing for downstream ASR pipelines
asr_input = alpha * enhanced + (1.0 - alpha) * noisy  # alpha = 0.5 (general) or 0.7 (Kaldi/Vosk)
```
