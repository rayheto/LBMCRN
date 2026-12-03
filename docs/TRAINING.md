# LBMCRN Training & Exact Resume Guide

This document describes the training, finetuning, and exact multi-worker resume workflow for the pure-backbone **LBMCRN** model (`NS3STNet("S-M")`, 29,220 parameters, 16 kHz mono, causal 512/256 STFT).

## 1. Quickstart: Verified CPU Smoke & Resume

All commands below run with Python 3.10+ (`torch`, `numpy`, `soundfile`). First build the offline deterministic micro-package (`synthetic_dsp_smoke`), then run a 4-step smoke run and resume it to 6 steps:

```bash
# 1. Generate a deterministic micro-package (offline DSP smoke only; not natural-speech quality proof)
python -m data.prepare build-micro --output-dir /tmp/lbmcrn_micro --seed 43

# 2. Run 4-step CPU smoke training from scratch
python -m training.trainer \
  --config configs/smoke.json \
  --data-dir /tmp/lbmcrn_micro \
  --output-dir /tmp/lbmcrn_smoke_run \
  --device cpu

# 3. Resume cleanly from last.pt to step 6
python -m training.trainer \
  --config configs/smoke.json \
  --data-dir /tmp/lbmcrn_micro \
  --output-dir /tmp/lbmcrn_smoke_run \
  --resume /tmp/lbmcrn_smoke_run/last.pt \
  --total-steps 6 \
  --device cpu
```

Artifacts written to `--output-dir`:
- `last.pt` — latest full resumable checkpoint (weights, optimizer, scheduler, RNGs, sampler cursor, clocks, provenance).
- `best.pt` — best validation masked-loss checkpoint (never overwritten unless `dev_masked_loss` strictly improves).
- `train_log.jsonl` — append-only structured event log (`run_start`, `train_step`, `validation`, `run_end`).
- `summary.json` — machine-readable run summary with full provenance, exposure clocks, active-unit counts, and SHA-256 digests.

## 2. Training Configurations

| Config | Mode | Seq Length | Mask (Burn-in / Tail) | Batch | Peak LR (Cosine) | Grad Clip | Weight Decay | Intended Use |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `configs/smoke.json` | `scratch` | 0.8 s (12,800) | 0.6 s (9,600) / 480 | 2 | `2e-4` -> `2e-6` | `1.0` | `1e-5` | Fast CPU / single-GPU pipeline verification |
| `configs/public_baseline.json` | `scratch` | 6.6 s (105,600) | 0.6 s (9,600) / 480 | 8 | `2e-4` -> `2e-6` (500-step warmup) | `1.0` | `1e-5` | Public baseline training on natural speech (`data.prepare import-local --mode online-mix --segment-seconds 6.6`) |

> **Baseline vs. Release Weights:** `configs/public_baseline.json` defines a clean, self-contained public baseline recipe that does not rely on private teacher or reference checkpoints. Its outputs must be evaluated independently and must not be conflated with the frozen release weights in `checkpoints/lbmcrn-v1.0.pt`.

## 3. Strict Mode Separation (`scratch` / `finetune` / `resume`)

`training/trainer.py` enforces hard validation rules between the three execution modes:

1. **`scratch`**
   - Initializes a fresh `NS3STNet("S-M")` backbone (with small Gaussian initialization on the low-rank band-mixing projections so every parameter receives gradients from step 1).
   - Rejects `--parent-checkpoint` or `--resume` with `ValueError` so a pretrained finetune can never be mislabeled as training from scratch.
2. **`finetune`**
   - Loads model weights read-only from `--parent-checkpoint` (for example `checkpoints/lbmcrn-v1.0.pt`) and verifies its 64-character SHA-256 digest before recording `parent_checkpoint_sha256`.
   - Enforces explicit reset of `{"optimizer", "scheduler", "step", "exposure_clock"}` (`step = 0`, `readin_hours = 0.0`, `eff_sup_hours = 0.0`). Rejects stale clocks or incomplete reset declarations.
   - Refuses to write any output inside the frozen `checkpoints/` directory.
   - Example:
     ```bash
     python -m training.trainer \
       --config configs/smoke.json \
       --data-dir /tmp/lbmcrn_micro \
       --output-dir /tmp/lbmcrn_finetune_run \
       --mode finetune \
       --parent-checkpoint checkpoints/lbmcrn-v1.0.pt \
       --device cpu
     ```
3. **`resume`**
   - Restores full training state from `--resume <run_dir>/last.pt`: model weights, optimizer state, LR scheduler state, optional AMP `GradScaler`, Python/NumPy/PyTorch/CUDA RNG states, `step`, `sampler_cursor`, `readin_hours`, `eff_sup_hours`, `best_metric`, and `step_logs`.
   - Fails closed with `ValueError` if required RNG state is missing or if the checkpoint mask contract does not match `(9600, 480)`.
   - Uses a prefix-invariant deterministic sample index stream (`build_deterministic_order`) with `ResumableOrderSampler` and deterministic `seed_worker` so continuous `N`-step runs and `K`-step -> save -> new subprocess -> resume `N`-step runs match on sampled IDs, LR, step losses, optimizer state, and final weight SHA-256 (under fixed deterministic environment settings).

## 4. Loss Mask Contract, Supervision Guard & TBPTT Isolation

- **Training Mask Contract (`training/losses.py`)**:
  - Training strictly excludes the first **0.6 s (`9600` samples)** as causal burn-in and the final **`480` samples** as tail exclusion.
  - `validate_train_mask()` rejects any other window (including evaluation windows) with `ValueError`.
- **Active-Unit Accounting & Empty-Gradient Guard**:
  - Every call to `compute_masked_loss()` computes a masked time-domain + uncentered STFT loss plus a dedicated low-SNR (`< 6 dB`) term and returns `active_units` (`total_units`, `low_snr_active_units`, `valid_samples_per_item`, `active_samples`, `low_snr_active_samples`). A low-SNR sample is counted toward `low_snr_active_units` only when its clean target inside the active masked region `[burn_in, T - tail)` has non-trivial speech energy (`RMS > 1e-5`).
  - `verify_supervision_activity()` raises `ValueError` if `low_snr_active_units == 0` across a training window, preventing silent runs where low-SNR supervision never fires.
- **Segment-Length Fail-Closed Guard**:
  - `PairedAudioDataset` rejects manifests whose clip/segment length is materially shorter than `seq_len` (zero-padding fraction `> 25%`), preventing accidental training on mostly zero-padded windows (e.g., 1.5 s clips with 6.6 s `seq_len`).
- **Gradient Clipping**:
  - Global gradient norm is clipped to `grad_clip` (`1.0` default) on every step; both `pre_clip_grad_norm` and `post_clip_grad_norm` are logged to `train_log.jsonl`.
- **TBPTT Cross-Recording State Isolation**:
  - `advance_tbptt_state()` detaches recurrent GRU state across contiguous segments sharing the same `recording_id` and strictly zero-resets state (`model.init_state(...)`) whenever `recording_id` changes.
  - `verify_tbptt_isolation()` verifies both the detach invariant (`requires_grad == False`) and zero cross-recording leakage.

## 5. Exposure-Clock Accounting

Every step logs two distinct clocks that must never be swapped:

- **`readin_hours`**: total audio waveform hours read into the model:
  $$\text{readin\_hours} = \sum \frac{B \times L_{\text{seq}}}{16000 \times 3600}$$
- **`eff_sup_hours`**: effective supervised hours after excluding the `9600`-sample burn-in and `480`-sample tail:
  $$\text{eff\_sup\_hours} = \sum \frac{B \times (L_{\text{seq}} - 9600 - 480)}{16000 \times 3600}$$

When comparing against the B4 reference volume denominators (`1103.065 h` read-in vs. `600.002 h` effective supervision), always pair `readin_hours` with `1103.065 h` and `eff_sup_hours` with `600.002 h`.

## 6. Checkpoint Schema (`m2-checkpoint-v1`)

| Field | Type / Description |
| --- | --- |
| `schema_version` | `"m2-checkpoint-v1"` |
| `mode` | `"scratch"`, `"finetune"`, or `"resume"` |
| `config` / `config_sha256` | Resolved configuration dict and its canonical SHA-256 digest |
| `parent_checkpoint_sha256` | Verified 64-char SHA-256 of read-only parent weights (`null` for `scratch`) |
| `dataset_manifest_sha256` | SHA-256 digest of `frozen_splits.json` |
| `loss_mask` | `{"burn_in_samples": 9600, "tail_exclude_samples": 480}` |
| `model` / `optimizer` / `scheduler` | PyTorch `state_dict()` payloads |
| `scaler` | Optional AMP `GradScaler.state_dict()` (`null` when disabled) |
| `py_rng` / `np_rng` / `torch_rng` / `cuda_rng` | Exact RNG states captured immediately after the training step loop |
| `step` / `sampler_cursor` | Completed optimizer steps and exact index cursor into the deterministic sample order |
| `readin_hours` / `eff_sup_hours` | Cumulative read-in and effective-supervision exposure clocks |
| `best_metric` / `best_metric_name` | Best validation masked loss (`"dev_masked_loss"`) used strictly for `best.pt` selection |
| `step_logs` | Per-step history of `sample_ids`, `lr`, `loss`, `grad_norm`, `active_units`, and clocks |
| `versions` / `git_head` | Python, PyTorch, NumPy, SoundFile versions and repository commit hash |

> **Quality Claim Boundary:** Lower training or `dev_masked_loss` does not establish speech quality improvement. Formal quality comparisons require full STOI, ESTOI, 16 kHz WB-PESQ, SI-SDR, and SI-SDRi evaluation on frozen test splits.
