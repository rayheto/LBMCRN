# LBMCRN Data Pipeline & License Boundaries

This document describes the M1 data engineering layer (`data/registry.json`, `data/registry.py`, `data/prepare.py`): dataset provenance and license boundaries, anti-leakage and exclusion enforcement, deterministic scenario mixing, CLI workflows, and data-volume reporting rules.

## 1. Dual-Track Data Architecture

The registry (`data/registry.json`) explicitly separates two runnable tracks plus an offline DSP smoke generator:

1. **Public Small-Scale Runnable Path (`track: public_small_scale`)**
   - Uses clear-license, publicly downloadable corpora (LibriSpeech `dev-clean` / `test-clean`, ESC-50, OpenSLR SLR28 RIRs) to run real natural-speech ingestion, mixing, training, and evaluation.
   - Tagged with `audio_origin: public_natural_speech` (and `public_natural_noise` / `public_natural_rir`).
2. **Offline Deterministic DSP Smoke Package (`track: public_small_scale_smoke`)**
   - Generated offline in `< 1 s` via `python -m data.prepare build-micro` with fixed seeds and byte-identical `frozen_splits.json` digests across re-runs.
   - Explicitly tagged `audio_origin: synthetic_dsp_smoke` and `natural_speech_quality_proof: false`. Synthetic DSP signals verify pipeline plumbing, determinism, and anti-leakage contracts only; they are **never** natural speech quality proof.
3. **Research-Scale Path (`track: research_scale`)**
   - Audits the exact historical training corpora from the P300 speech, noise, and RIR indices (`speech.jsonl`, `noise.jsonl`, `rir.jsonl`, `splits.json`) with verified SHA-256 digests, clip counts, hours, licenses, and redistribution constraints.
   - External audio archives are **not** bundled in this repository; users must download or import them locally under their respective upstream terms.

## 2. Audited Dataset & License / Redistribution Table

### Public Small-Scale Path

| ID | Role | Origin | License | Redistributable | Auth / Manual Agreement | Approx. Scale | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `librispeech_dev_clean` | speech | `public_natural_speech` | CC-BY-4.0 | Yes | No / No | ~5.4 h | Public download / local import ([OpenSLR SLR12](https://www.openslr.org/resources/12/dev-clean.tar.gz)) |
| `librispeech_test_clean` | speech | `public_natural_speech` | CC-BY-4.0 | Yes | No / No | ~5.4 h | Public download / local import ([OpenSLR SLR12](https://www.openslr.org/resources/12/test-clean.tar.gz)) |
| `esc50_noise` | noise | `public_natural_noise` | CC-BY-NC-3.0 (audio) / MIT (metadata) | No (NC audio) | No / No | ~2.78 h | Public download / local import ([ESC-50 commit 33c8ce9](https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip)) |
| `openslr_slr28_rirs` | rir | `public_natural_rir` | Apache-2.0 | Yes | No / No | — | Public download / local import ([OpenSLR SLR28](https://www.openslr.org/resources/28/rirs_noises.zip)) |
| `synthetic_dsp_micro_*` | speech / noise / rir | `synthetic_dsp_smoke` | Apache-2.0 (generated locally) | Yes | No / No | Micro smoke | Available offline via `build-micro` |

### Research-Scale Path (Audited Historical Index)

Audited index digests recorded in `data/registry.json`:
- `splits.json`: `d421cfc1a710a3c3e71da3dd0ed7511e52b3e941d8cf26f54e26cd9a448d8e2d` (`schema_version=3`, `pool=P300`, `contains_evaluation_rows=false`; 208 train speakers, 39,565 train noise sessions, 23 train room families)
- `speech.jsonl`: `e66ffe66b368623038501ef118f9a7798e790ba65ad4e551284f9f557626e1a8` (79,645 utterances, 77.418 h)
- `noise.jsonl`: `7fd3364b44b999c23c69481c2eefcf4d54adc2089c05b5972b316511fac13875` (45,669 clips, 268.853 h)
- `rir.jsonl`: `438834c911bcf8df814196d4a8642809b49c61de1831ed729803697f1edb9e00` (230 synthetic RIRs, 0.0162 h)

| ID | Role | Clips | Hours | License & Redistribution Boundary | Manual Agreement | Status |
| --- | --- | ---: | ---: | --- | --- | --- |
| `aishell3` | speech (`zh`, 142 spk) | 52,834 | 52.271 | Apache-2.0 ([OpenSLR SLR93](https://www.openslr.org/93/)) | No | External download / local import |
| `vctk` | speech (`en`, 66 spk) | 26,811 | 25.147 | CC-BY-4.0 ([Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3443)) | No | External download / local import |
| `dns5_audioset` | noise (26,716 sess) | 26,716 | 74.211 | DNS Challenge release terms; source rights retained, **non-redistributable** ([Microsoft DNS](https://github.com/microsoft/DNS-Challenge)) | Yes | External download / local import |
| `fsd50k` | noise (8,724 sess) | 9,030 | 14.923 | Mixed per-clip CC (`CC-BY-3.0`, `CC0-1.0`, `CC-BY-NC-3.0`, `Sampling+-1.0`); **non-redistributable** ([Zenodo 4060432](https://zenodo.org/records/4060432)) | Yes | External download / local import |
| `us8k` | noise (1,041 sess) | 6,868 | 6.848 | CC-BY-4.0 / Freesound per-clip attribution; non-commercial research notice ([UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html)) | Yes | External download / local import |
| `ia_aporee` | noise (2,127 sess) | 2,127 | 140.376 | Mixed per-clip CC (`CC-BY-SA-3.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-NC-ND-3.0`); **non-redistributable** ([Internet Archive](https://archive.org/details/radio-aporee-maps)) | Yes | External download / local import |
| `bbc_sfx` | noise (728 sess) | 728 | 19.526 | BBC RemArc (**personal, educational, or research use only; non-commercial, non-redistributable**) ([BBC Sound Effects](https://sound-effects.bbcrewind.co.uk/)) | Yes | Manual download & local import |
| `demand` | noise (7 sess) | 112 | 9.333 | CC-BY-SA-3.0 / CC-BY-4.0 ([Zenodo 1227121](https://zenodo.org/records/1227121)) | No | External download / local import |
| `musan` | noise (71 sess) | 71 | 3.494 | MUSAN per-recording terms (check per-file LICENSE) ([OpenSLR SLR17](https://www.openslr.org/17/)) | No | External download / local import |
| `derived_babble` | noise (17 sess) | 17 | 0.142 | Derived locally from train-only speech (AISHELL-3 + VCTK) | No | Generated from train speech |
| `synthetic_room_rirs_230` | rir (23 families) | 230 | 0.0162 | Synthetic historical RIR set (archive not publicly distributed) | No | **Missing public archive** — import OpenSLR SLR28 or regenerate locally |

> **Honest availability note:** The research-scale audio files and the 230 historical synthetic RIR binaries are not hosted in this repository. Any external audio export or sample clip bundling must verify per-clip license eligibility first (especially excluding `BBC RemArc`, `CC-BY-NC`, `CC-BY-NC-ND`, `Sampling+`, and non-redistributable DNS clips).

## 3. Anti-Leakage & `EXCLUSION.json` Protocol

`data/prepare.py` enforces four layers of leakage protection:

1. **Historical `EXCLUSION.json` Contract**
   - Verified SHA-256: `57c93f7659cc73fa55a0ce0bd6ca058e8841e589f4621e6c0ae8f607d167dc15`
   - Audited counts: **1,398 utterances** (870 VCTK + 528 AISHELL-3) and **1,296 noise recordings** (723 FSD50K, 470 AudioSet, 77 Aporee, 11 BBC, 9 MIMII_DG, 2 DEMAND, 2 MIMII, 2 MUSAN).
   - Enforcement checks **both clip IDs AND `file_sha256` / `content_sha256`**, so renaming a blacklisted file does not bypass exclusion.
2. **Entity-Level Split Isolation**
   - `train`, `dev`, and `test` splits must have strictly disjoint `speaker_id`, `noise_id`, `rir_id`, `file_sha256`, and `content_sha256` values.
   - Duplicate waveforms (`content_sha256`) are deduplicated prior to split partitioning.
3. **Relative-Path Only Indices**
   - All paths written to `data/registry.json`, `frozen_splits.json`, `dev_manifest.json`, `test_manifest.json`, and `import_report.json` are strictly relative paths. Input locations are passed via CLI flags, `--config`, or `LBMCRN_DATA_ROOT`.
4. **Immutable Frozen `dev`/`test` Manifests**
   - `FrozenSplitWriter` writes canonical JSON (`sort_keys=True`) and refuses (`PermissionError`) to overwrite an existing frozen manifest if the digest changes.

## 4. Audio Hygiene & Deterministic Scenarios

Every ingested clip and generated mix WAV is validated by `validate_audio_clip`:
- Non-empty, readable 16 kHz mono WAV/FLAC
- Finite samples (`NaN` / `Inf` rejected)
- Peak amplitude `< 0.999` (clipped audio rejected)
- RMS `> 1e-5` (dead/silent audio rejected; explicit zero-speech targets are allowed only for `noise_only` clean reference files)

Every split generates reproducible mixes across all **5 required scenarios** with explicit seed, SNR, mix gain, target definition, and valid region metadata:
- `noisy`: dry speech + SNR-scaled noise
- `reverb`: RIR-convolved speech + SNR-scaled noise (dry-aligned speech target)
- `clean`: uncorrupted speech pass-through
- `noise_only`: noise-only input with zero-silence target
- `pause_onset`: `> 3.0 s` leading silence (`3.2 s` default) before speech onset in background noise

## 5. CLI Quickstart

All commands below run with Python 3.10+ (`numpy`, `soundfile`, stdlib):

### Inspect & Validate the Dataset Registry

```bash
python -m data.prepare registry
python -m data.prepare registry --track public_small_scale
```

### Build the Offline Deterministic Micro-Package (`synthetic_dsp_smoke`)

```bash
python -m data.prepare build-micro --output-dir /tmp/lbmcrn_micro --seed 43
python -m data.prepare verify --manifest /tmp/lbmcrn_micro/frozen_splits.json
```

Running `build-micro` twice in two separate directories with `--seed 43` produces byte-identical `frozen_splits.json` files and identical SHA-256 digests.

### Import Local Speech / Noise / RIR Directories (`import-local`)

Organize audio as `<root>/<entity_id>/*.wav` (16 kHz mono PCM16 WAV or FLAC):

```bash
python -m data.prepare import-local \
  --speech-dir path/to/speech \
  --noise-dir path/to/noise \
  --rir-dir path/to/rir \
  --exclusion-json path/to/EXCLUSION.json \
  --output-dir path/to/prepared_dataset \
  --seed 43
```

You can also set `LBMCRN_DATA_ROOT` or pass `--config config.json` to keep all CLI paths relative (explicit CLI flags override `--config`, while omitted flags inherit `--config` values).

### Online Deterministic Mixing (`import-local --mode online-mix`)

For long-segment training such as `configs/public_baseline.json` (`seq_len = 105600`, 6.6 s) without materializing hundreds of thousands of WAV files on disk, use `--mode online-mix` (or `--online-mix`):

```bash
python -m data.prepare import-local \
  --mode online-mix \
  --speech-dir path/to/speech \
  --noise-dir path/to/noise \
  --output-dir path/to/prepared_online_6p6s \
  --segment-seconds 6.6 \
  --train-mixes 400000 \
  --dev-mixes 64 \
  --test-mixes 64 \
  --seed 43

python -m data.prepare verify --manifest path/to/prepared_online_6p6s/frozen_splits.json
```

Online-mix manifests store compact frozen source pools (`speech`, `noise`, optional `rir`) via relative symlinks under `sources/` plus deterministic mixing parameters (`mix_mode: "online_deterministic"`). Each sample is synthesized deterministically from `SHA-256(seed, split, sample_index)` at full `segment_seconds` (no right-side zero-padding) with `pause_onset` leading silence `> 3.0 s` (`3.2 s` default), making `num_workers=0`, `num_workers>0`, and cross-process resume bit-for-bit identical.

## 6. Data-Volume Reporting Convention

Training data scale is reported relative to the **S-M P300/B4 seed17** baseline using two strictly distinct denominators enforced by `data.registry.validate_data_volume_report`:

| Metric | B4 Denominator | 10% Equivalent | Notes |
| --- | ---: | ---: | --- |
| Training read-in hours (with repeats) | `1103.065 h` | `110.3065 h` | Total audio read into training batches |
| Effective supervision exposure hours | `600.002 h` | `60.0002 h` | Unmasked supervised audio (state whether supervision mask matches) |

- Read-in and effective supervision denominators are **never interchangeable**.
- Always report four distinct quantities when summarizing a run: new source hours, deduplicated coverage hours, training read-in hours (with % of `1103.065 h`), and effective supervision hours (with % of `600.002 h`).
