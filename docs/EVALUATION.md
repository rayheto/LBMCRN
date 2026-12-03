# LBMCRN Evaluation Protocol & CLI Guide

This document describes the evaluation layer (`evaluation/metrics.py`, `evaluation/cache.py`, `evaluation/runner.py`) for LBMCRN v1.0 (29,220-parameter, 16 kHz mono causal speech enhancement backbone).

## 1. Frozen Scoring Protocol (`lbmcrn-eval-v1:0.4s-256-pcm16-rint`)

All paired evaluations use a single fixed protocol so scores are directly comparable across checkpoints and runs:

1. **Exact PCM16 quantization** (no truncation):
   ```python
   np.clip(np.rint(np.asarray(y, dtype=np.float64) * 32768.0), -32768, 32767).astype(np.int16)
   ```
   Quantized waveforms are scaled back to `float64` (`pcm16 / 32768.0`) before metric calculation.
2. **Exact scoring window (`0.4 s / 256`)**:
   - Excludes the first **6,400 samples** (`0.4 s` at 16 kHz) as causal burn-in.
   - Excludes the final **256 samples** at the tail.
   - Waveforms shorter than `6,657` samples (`6400 + 256 + 1`) are rejected as failures rather than silently padded.
3. **Separate SI-SDR and SI-SDRi**:
   - `si_sdr_db`: zero-mean Scale-Invariant SDR of the enhanced signal against the clean reference on the scoring window.
   - `si_sdri_db`: `si_sdr_db - in_si_sdr_db` (exact improvement over the noisy input).
4. **SNR Measurement & 1 dB Binning**:
   - Input SNR (`raw_snr_db`) is measured from the active scoring-region clean and noise energies: `10 * log10((||c||^2 + 1e-12) / (||n||^2 + 1e-12))`.
   - 1 dB bins use `bin_1db = math.floor(raw_snr_db + 0.5)`.
   - Low-SNR (`< 6 dB`) filtering strictly uses the **unrounded raw SNR** (`raw_snr_db < 6.0`). For example, an utterance at `5.6 dB` falls into 1 dB bin `6` while still being counted in the raw `< 6.0 dB` subset.
5. **Aggregation Transparency**:
   - Reports separate **utterance-equal** summaries (`utterance_equal_summary`) and **macro-scenario** summaries (`macro_scenario_summary`), plus `by_scenario`, `by_snr_1db` (with per-bin `n` and missing-metric counts), and `speech_noisy_reverb_summary`.
   - Each metric is reported on its own native scale; composite percentages or ad-hoc blended quality scores are rejected by `validate_eval_report()`.

## 2. Checkpoint-Bound Row Cache (`evaluation/cache.py`)

Per-utterance caching (`EvalRowCache`) persists JSONL records keyed strictly by:

```text
cache_key = sha256(f"{checkpoint_sha256}|{input_sha256}|{protocol_version}|{impl_version}")
```

- `checkpoint_sha256` must be a full 64-character lowercase hexadecimal SHA-256 digest of the `.pt` checkpoint file. Empty or truncated digests are rejected with `ValueError`.
- `input_sha256` hashes the utterance identifier, scenario, and raw bytes of both noisy and clean waveforms.
- Switching checkpoints on identical audio inputs is guaranteed to miss the cache and recompute scores, eliminating stale cross-checkpoint score reuse.

Checkpoint loading accepts both release state-dict wrappers and full `m2-checkpoint-v1` training outputs. The restricted `weights_only=True` unpickler is tried first; because exact-resume checkpoints also store optimizer/scheduler/RNG state (including a NumPy RNG array), a local checkpoint that fails the restricted unpickler is re-read in trusted full-pickle mode. Only evaluate checkpoint files you trust.

## 3. Evaluation Profiles & Split Honesty

| Profile | Purpose | May satisfy `require_full=True`? |
| --- | --- | --- |
| `smoke` | Fast pipeline, checkpoint loading, numerical, and protocol verification on a small manifest or single WAV | No |
| `quick` | Fast subset evaluation across scenarios and SNR bins (with optional shared cache) | No |
| `full` | Complete frozen evaluation set with 1 dB SNR breakdown and baseline comparison | Yes |

Split provenance is explicitly tracked via `--split-role {dev,independent_test}` and `--used-for-model-selection`:
- Any evaluation set with `--used-for-model-selection` (`used_for_model_selection=True`) cannot be labeled `split_role="independent_test"`.

## 4. Optional Metric Dependencies

Core evaluation (`SI-SDR`, `SI-SDRi`, input SNR, 1 dB binning, noise attenuation, CSV/JSON/HTML reporting) runs with the minimal repository dependencies (`numpy`, `soundfile`, `torch`).

Optional perceptual metrics are enabled automatically when installed:
- **STOI / ESTOI**: `pip install pystoi`
- **16 kHz Wideband PESQ**: `pip install pesq`
- **DNSMOS (SIG / BAK / OVRL)**: optional external DNSMOS package

When an optional package is not installed:
- Its status is recorded explicitly as `"skipped"` with `null` (`None`) values in JSON and empty cells in CSV—never fabricated as `0.0`.
- DNSMOS is always tagged `"is_human_mos": false`; automated proxy scores never represent human listening acceptance.

## 5. Frozen 1,792-Utterance Development Baseline

`load_frozen_1792_baseline()` reads `docs/QUALITY_SUMMARY.json` (`n = 1792`, FSD50K + DNS5 noise streams, `noisy` + `reverb`, `0.4 s` burn-in, final `256` samples excluded, PCM16, utterance-equal mean):

| Model | STOI | ESTOI | WB-PESQ | SI-SDR (dB) | SI-SDRi (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LBMCRN v1.0 | 0.821649 | 0.692274 | 1.975109 | 13.205440 | 5.194488 |
| NSNet2 | 0.821927 | 0.697753 | 1.997763 | 11.045789 | 3.034837 |
| NSNet3 | 0.844785 | 0.726228 | 2.164028 | 13.715572 | 5.704621 |
| GTCRN (DNS3) | 0.843581 | 0.727332 | 2.168551 | 13.794277 | 5.783326 |

**Low-SNR subset note:** The DNS5 subset with measured raw input SNR `< 6.0 dB` (`n = 420`, documented in `docs/MODEL_CARD.md`) scores STOI `0.70210`, ESTOI `0.50279`, WB-PESQ `1.41280`, and SI-SDR `6.35562 dB`. This subset score is reported separately and is distinct from the 1,792-utterance overall SI-SDR (`13.20544 dB`).

## 6. CLI Quickstart

### Build an Offline Smoke Manifest and Run `smoke` / `quick` Evaluation

```bash
python -m data.prepare build-micro --output-dir /tmp/lbmcrn_micro --seed 43

python -m evaluation.runner \
  --profile smoke \
  --manifest /tmp/lbmcrn_micro/frozen_splits.json \
  --split dev \
  --split-role dev \
  --used-for-model-selection \
  --checkpoint checkpoints/lbmcrn-v1.0.pt \
  --cache-dir /tmp/lbmcrn_eval_cache \
  --output-dir /tmp/lbmcrn_eval_smoke \
  --include-baseline-comparison
```

Output artifacts written to `--output-dir`:
- `rows.csv`: per-utterance metrics, raw SNR, 1 dB bin, input/checkpoint SHA-256, and cache hit status.
- `summary_report.json`: validated summary with protocol metadata, utterance-equal & macro-scenario tables, 1 dB SNR bins, missing/failure counts, optional-metric status, cache statistics, and frozen baseline reference.
- `report.html`: standalone interactive HTML report (filterable by scenario and raw SNR range, with no external CDN assets).

### Batch Checkpoint Comparison (`--compare`)

Evaluate multiple checkpoints on the exact same paired inputs with a shared SHA-256 cache:

```bash
python -m evaluation.runner \
  --profile quick \
  --manifest /tmp/lbmcrn_micro/frozen_splits.json \
  --split dev \
  --compare \
  --checkpoint checkpoints/lbmcrn-v1.0.pt \
  --checkpoint path/to/candidate.pt \
  --cache-dir /tmp/lbmcrn_eval_cache \
  --output-dir /tmp/lbmcrn_eval_compare \
  --include-baseline-comparison
```

Generates per-checkpoint reports under `checkpoints/<label>/` plus top-level `comparison_summary.json`, `comparison_rows.csv`, and `report.html`.

### Single-WAV Quick Check

```bash
python -m evaluation.runner \
  --profile smoke \
  --input-wav /tmp/lbmcrn_micro/audio/dev/dev_noisy_00_mix.wav \
  --checkpoint checkpoints/lbmcrn-v1.0.pt \
  --output-dir /tmp/lbmcrn_eval_single
```

Add `--clean-wav path/to/clean.wav` to compute paired SNR / SI-SDR / SI-SDRi on a single file, or pass `--noisy-dir` and `--clean-dir` to evaluate paired directories directly.
