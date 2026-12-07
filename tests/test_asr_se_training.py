"""Tier 2/3 ASR-SE training pipeline tests (pure CPU, no downloads).

Covers additive online-mix component exposure, differentiable AB-SDR parity with the
BSSEval decomposition, alpha monotonicity, scene-aware ASRSELoss routing, frozen SSL
feature distillation, and an end-to-end finetune smoke test.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.prepare import (  # noqa: E402
    EXPECTED_SAMPLE_RATE,
    REQUIRED_SCENARIOS,
    build_deterministic_micro_package,
    import_local_dataset,
    synthesize_online_sample,
)
from evaluation.metrics import compute_orthogonal_decomposition  # noqa: E402
from lbmcrn import LBMCRN  # noqa: E402
from training.asr_perceptual import FrozenSSLFeatureLoss  # noqa: E402
from training.losses import (  # noqa: E402
    ASRSELoss,
    TRAIN_BURN_IN_SAMPLES,
    TRAIN_TAIL_EXCLUDE,
    compute_ab_sdr_loss,
)
from training.trainer import train, validate_training_config  # noqa: E402

COMPONENT_KEYS = (
    "mix",
    "clean",
    "noise",
    "rev_speech",
    "early_rev_speech",
    "late_rev_speech",
)
AB_SCENARIOS = ("noisy", "pause_onset", "reverb")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_source_corpus(
    root: Path, *, rir_length: int = 400
) -> tuple[Path, Path, Path]:
    """Create a compact 16 kHz speech/noise/RIR source tree with 6 entities per role."""
    sr = EXPECTED_SAMPLE_RATE
    speech_dir = root / "speech"
    noise_dir = root / "noise"
    rir_dir = root / "rir"

    n_sp = int(round(1.5 * sr))
    t_sp = np.arange(n_sp, dtype=np.float32) / float(sr)
    for i in range(6):
        speaker = f"spk_{i:02d}"
        for j in range(2):
            f0 = 150.0 + 30.0 * i + 11.0 * j
            wav = (
                0.18 * np.sin(2.0 * np.pi * f0 * t_sp)
                + 0.05 * np.sin(2.0 * np.pi * 2.3 * f0 * t_sp)
            ).astype(np.float32)
            path = speech_dir / speaker / f"{speaker}_{j:02d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, wav, sr, subtype="PCM_16")

    n_no = int(round(2.0 * sr))
    for i in range(6):
        noise_id = f"noi_{i:02d}"
        rng = np.random.default_rng(1000 + i)
        wav = np.clip(rng.normal(0.0, 0.04, n_no), -0.4, 0.4).astype(np.float32)
        if i == 0:
            wav[: n_no // 2] = 0.0
        path = noise_dir / noise_id / f"{noise_id}_00.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav, sr, subtype="PCM_16")

    for i in range(6):
        room = f"room_{i:02d}"
        n_rir = int(rir_length)
        impulse_t = np.arange(n_rir, dtype=np.float32)
        if n_rir <= 400:
            impulse = np.exp(-impulse_t / float(50.0 + 20.0 * i))
        else:
            # Long RIR: direct peak at 40 and a clearly non-zero decay tail well past
            # peak_idx + 800 (50 ms), plus a secondary reflection at 1500.
            impulse = np.exp(-impulse_t / (700.0 + 50.0 * i))
            impulse[40] += 1.0
            if n_rir > 1500:
                impulse[1500] += 0.20 + 0.05 * i
        impulse = (impulse / float(np.max(np.abs(impulse))) * 0.5).astype(np.float32)
        path = rir_dir / room / f"{room}_00.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, impulse, sr, subtype="PCM_16")

    return speech_dir, noise_dir, rir_dir


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _scene_batch(
    scenario: str,
    *,
    length: int = 12800,
    snr_db: float = 3.0,
    seed: int = 11,
) -> tuple[dict, torch.Tensor]:
    """Build one synthetic scene batch plus a prediction with a deliberate artifact."""
    rng = np.random.default_rng(seed)
    clean = torch.tensor(rng.normal(0.0, 0.1, length), dtype=torch.float32)[None]
    noise = torch.tensor(rng.normal(0.0, 0.02, length), dtype=torch.float32)[None]
    rev = 0.9 * clean
    early = 0.8 * clean
    late = 0.1 * clean
    artifact = torch.tensor(rng.normal(0.0, 0.05, length), dtype=torch.float32)[None]
    if scenario == "noise_only":
        clean = torch.zeros_like(clean)
        rev = torch.zeros_like(clean)
        early = torch.zeros_like(clean)
        late = torch.zeros_like(clean)
        mix = noise.clone()
        pred = 0.5 * noise + artifact
    elif scenario == "clean":
        mix = clean.clone()
        pred = clean + artifact
    elif scenario == "reverb":
        mix = rev + noise
        pred = rev + noise + artifact
    else:
        mix = clean + noise
        pred = clean + noise + artifact
    batch = {
        "mix": mix,
        "clean": clean,
        "noise": noise,
        "rev_speech": rev,
        "early_rev_speech": early,
        "late_rev_speech": late,
        "scenario": [scenario],
        "snr_db": [snr_db],
    }
    return batch, pred.clone().requires_grad_(True)


class TestAdditiveComponentExposure(unittest.TestCase):
    def test_online_mix_components_are_exactly_additive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            speech_dir, noise_dir, rir_dir = _make_source_corpus(td_path / "raw")
            data_dir = td_path / "prep"
            manifest, _ = import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                rir_dir=rir_dir,
                output_dir=data_dir,
                seed=43,
                mode="online-mix",
                segment_seconds=6.6,
                pause_prefix_seconds=3.2,
                train_mixes=8,
                dev_mixes=2,
                test_mixes=2,
            )
            seen: set[str] = set()
            for idx in range(len(REQUIRED_SCENARIOS)):
                sample = synthesize_online_sample(manifest, data_dir, "train", idx)
                scenario = sample["scenario"]
                seen.add(scenario)
                self.assertEqual(scenario, REQUIRED_SCENARIOS[idx])
                for key in COMPONENT_KEYS:
                    self.assertIn(key, sample)
                    self.assertEqual(sample[key].dtype, np.float32, key)
                    self.assertEqual(sample[key].shape, sample["mix"].shape, key)

                mix = sample["mix"].astype(np.float64)
                clean = sample["clean"].astype(np.float64)
                noise = sample["noise"].astype(np.float64)
                rev = sample["rev_speech"].astype(np.float64)
                early = sample["early_rev_speech"].astype(np.float64)
                late = sample["late_rev_speech"].astype(np.float64)

                if scenario in ("noisy", "pause_onset"):
                    self.assertLess(_max_abs_diff(mix, clean + noise), 1e-5)
                elif scenario == "reverb":
                    self.assertLess(_max_abs_diff(mix, rev + noise), 1e-5)
                    self.assertLess(_max_abs_diff(rev, early + late), 1e-5)
                elif scenario == "clean":
                    self.assertEqual(float(np.max(np.abs(noise))), 0.0)
                    self.assertLess(_max_abs_diff(rev, clean), 1e-6)
                    self.assertLess(_max_abs_diff(early, clean), 1e-6)
                    self.assertEqual(float(np.max(np.abs(late))), 0.0)
                else:  # noise_only
                    self.assertLess(_max_abs_diff(noise, mix), 1e-6)
                    self.assertEqual(float(np.max(np.abs(rev))), 0.0)
                    self.assertEqual(float(np.max(np.abs(early))), 0.0)
                    self.assertEqual(float(np.max(np.abs(late))), 0.0)
            self.assertEqual(seen, set(REQUIRED_SCENARIOS))

    def test_long_rir_late_reflections_stay_time_aligned(self) -> None:
        """A 250 ms RIR with energy after peak+800 must not shift the late component."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            speech_dir, noise_dir, rir_dir = _make_source_corpus(
                td_path / "raw", rir_length=4000
            )
            data_dir = td_path / "prep_long"
            manifest, _ = import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                rir_dir=rir_dir,
                output_dir=data_dir,
                seed=43,
                mode="online-mix",
                segment_seconds=6.6,
                pause_prefix_seconds=3.2,
                train_mixes=8,
                dev_mixes=2,
                test_mixes=2,
            )
            sample = synthesize_online_sample(manifest, data_dir, "train", 1)
            self.assertEqual(sample["scenario"], "reverb")

            early = sample["early_rev_speech"].astype(np.float64)
            late = sample["late_rev_speech"].astype(np.float64)
            rev = sample["rev_speech"].astype(np.float64)
            noise = sample["noise"].astype(np.float64)
            mix = sample["mix"].astype(np.float64)

            late_rms = float(np.sqrt(np.mean(late**2)))
            self.assertGreater(
                late_rms, 1e-4, "long-RIR late reflections were unexpectedly silent"
            )
            self.assertLess(_max_abs_diff(early + late, rev), 1e-5)
            self.assertLess(_max_abs_diff(rev + noise, mix), 1e-5)


class TestABSDRLoss(unittest.TestCase):
    def test_matches_bsseval_decomposition_when_alpha_is_one(self) -> None:
        rng = np.random.default_rng(2024)
        samples = 4096
        clean = rng.normal(0.0, 0.2, samples)
        noise = rng.normal(0.0, 0.05, samples)
        interference = rng.normal(0.0, 0.08, samples)
        estimate = rng.normal(0.0, 0.3, samples)

        for filter_length in (1, 2):
            for use_interference in (False, True):
                with self.subTest(
                    filter_length=filter_length, interference=use_interference
                ):
                    interf = interference if use_interference else None
                    expected = compute_orthogonal_decomposition(
                        estimate,
                        clean,
                        noise_ref=noise,
                        interf_ref=interf,
                        filter_length=filter_length,
                        eps=0.0,
                    )["sdr_db"]
                    self.assertIsNotNone(expected)
                    actual = compute_ab_sdr_loss(
                        torch.tensor(estimate, dtype=torch.float64)[None],
                        torch.tensor(clean, dtype=torch.float64)[None],
                        torch.tensor(noise, dtype=torch.float64)[None],
                        interf=(
                            torch.tensor(interference, dtype=torch.float64)[None]
                            if use_interference
                            else None
                        ),
                        alpha=1.0,
                        filter_length=filter_length,
                        eps=0.0,
                        apply_train_mask=False,
                    )
                    self.assertLess(abs(float(actual.item()) + float(expected)), 1e-6)

    def test_filter_length_contract(self) -> None:
        tensor = torch.zeros(1, 2048, dtype=torch.float32)
        for bad in (0, 3, 512):
            with self.assertRaises(ValueError):
                compute_ab_sdr_loss(
                    tensor,
                    tensor,
                    tensor,
                    filter_length=bad,
                    apply_train_mask=False,
                )

    def test_alpha_monotonically_penalises_artifacts_only(self) -> None:
        rng = np.random.default_rng(7)
        samples = 4096
        target = torch.tensor(rng.normal(0.0, 0.2, samples), dtype=torch.float64)[None]
        noise = torch.tensor(rng.normal(0.0, 0.05, samples), dtype=torch.float64)[None]
        artifact = torch.tensor(
            rng.normal(0.0, 0.05, samples), dtype=torch.float64
        )[None]

        def value(
            pred: torch.Tensor, alpha: float, filter_length: int = 2, eps: float = 1e-8
        ) -> float:
            return float(
                compute_ab_sdr_loss(
                    pred,
                    target,
                    noise,
                    alpha=alpha,
                    filter_length=filter_length,
                    eps=eps,
                    apply_train_mask=False,
                ).item()
            )

        artifact_pred = target + noise + artifact
        low, mid, high = (value(artifact_pred, a) for a in (1.0, 2.0, 3.0))
        self.assertLess(low, mid)
        self.assertLess(mid, high)
        self.assertGreater(mid - low, 1e-3)
        self.assertGreater(high - mid, 1e-3)

        # A prediction living exactly in the target+noise subspace has zero artifact
        # residual, so alpha must not change the loss.
        clean_pred = target + noise
        independent = [
            value(clean_pred, a, filter_length=1, eps=0.0) for a in (1.0, 2.0, 3.0)
        ]
        self.assertLess(max(independent) - min(independent), 1e-6)

    def test_alpha_squared_matches_analytic_orthogonal_energy(self) -> None:
        """Eq. (18) scales the artifact vector, so its energy term is alpha**2."""
        rng = np.random.default_rng(99)
        samples = 4096
        orthonormal, _ = np.linalg.qr(rng.normal(size=(samples, 3)))
        target = orthonormal[:, 0] * 0.3
        noise = orthonormal[:, 1] * 0.05
        artifact = orthonormal[:, 2] * 0.08
        pred = target + noise + artifact
        alpha = 2.0
        eps = 1e-8

        expected = -10.0 * math.log10(
            (float(np.dot(target, target)) + eps)
            / (
                float(np.dot(noise, noise))
                + alpha * alpha * float(np.dot(artifact, artifact))
                + eps
            )
        )
        actual = float(
            compute_ab_sdr_loss(
                torch.tensor(pred, dtype=torch.float64)[None],
                torch.tensor(target, dtype=torch.float64)[None],
                torch.tensor(noise, dtype=torch.float64)[None],
                alpha=alpha,
                filter_length=1,
                eps=eps,
                apply_train_mask=False,
            ).item()
        )
        self.assertLess(abs(actual - expected), 1e-5)

    def test_train_mask_slicing_contract(self) -> None:
        with self.assertRaises(ValueError):
            compute_ab_sdr_loss(
                torch.zeros(1, 4096),
                torch.zeros(1, 4096),
                torch.zeros(1, 4096),
                apply_train_mask=True,
            )


class TestASRSELoss(unittest.TestCase):
    def test_all_scenarios_produce_finite_loss_and_gradients(self) -> None:
        for scenario in REQUIRED_SCENARIOS:
            modes = ("rev_speech", "early_50ms") if scenario == "reverb" else ("rev_speech",)
            for mode in modes:
                with self.subTest(scenario=scenario, mode=mode):
                    criterion = ASRSELoss({"reverb_target_mode": mode})
                    batch, pred = _scene_batch(scenario)
                    loss, stats = criterion(pred, batch)
                    self.assertTrue(torch.isfinite(loss))
                    self.assertGreaterEqual(int(stats["total_units"]), 1)
                    loss.backward()
                    self.assertIsNotNone(pred.grad)
                    self.assertTrue(torch.isfinite(pred.grad).all())
                    for key in (
                        "ab_sdr",
                        "scale",
                        "fbank",
                        "clean_id",
                        "noise_only",
                    ):
                        self.assertTrue(math.isfinite(float(stats[key])), key)
                    if scenario in AB_SCENARIOS:
                        self.assertEqual(int(stats["low_snr_active_units"]), 1)
                    else:
                        self.assertEqual(int(stats["low_snr_active_units"]), 0)

    def test_low_snr_alpha_increases_artifact_penalty(self) -> None:
        for scenario in AB_SCENARIOS:
            with self.subTest(scenario=scenario):
                criterion = ASRSELoss()
                batch_low, pred_low = _scene_batch(scenario, snr_db=2.0)
                batch_high, pred_high = _scene_batch(scenario, snr_db=18.0)
                loss_low, _ = criterion(pred_low, batch_low)
                loss_high, _ = criterion(pred_high, batch_high)
                self.assertTrue(torch.isfinite(loss_low) and torch.isfinite(loss_high))
                self.assertGreater(
                    float(loss_low.detach()), float(loss_high.detach())
                )

    def test_clean_and_noise_only_skip_ab_sdr(self) -> None:
        criterion = ASRSELoss()
        for scenario in ("clean", "noise_only"):
            batch, pred = _scene_batch(scenario)
            _, stats = criterion(pred, batch)
            self.assertEqual(float(stats["ab_sdr"]), 0.0)
            self.assertTrue(math.isfinite(float(stats["total"])))

    def test_invalid_reverb_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ASRSELoss({"reverb_target_mode": "full_rir"})


class TestFrozenSSLFeatureLoss(unittest.TestCase):
    def test_mock_teacher_is_frozen_and_only_updates_enhancer(self) -> None:
        torch.manual_seed(3)
        model = LBMCRN()
        teacher = FrozenSSLFeatureLoss(
            backend="mock", layers=[1, 2, 3], cosine_weight=0.1
        )
        # Force trainer-style train() and verify it can never unfreeze the teacher.
        teacher.train(True)
        self.assertFalse(teacher.training)
        for param in teacher.parameters():
            self.assertFalse(param.requires_grad)

        before = {
            name: param.detach().clone()
            for name, param in teacher.named_parameters()
        }
        mix = torch.randn(2, 12800) * 0.05
        reference = torch.randn(2, 12800) * 0.05
        pred = model(mix)
        loss = teacher(pred, reference, ["noisy", "reverb"])
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach().item()), 0.0)
        loss.backward()
        for param in teacher.parameters():
            self.assertIsNone(param.grad)
        enhancer_grad = sum(
            float(param.grad.abs().sum())
            for param in model.parameters()
            if param.grad is not None
        )
        self.assertGreater(enhancer_grad, 0.0)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer.step()
        for name, param in teacher.named_parameters():
            self.assertTrue(torch.equal(param.detach(), before[name]), name)

    def test_noise_only_batch_returns_zero_without_error(self) -> None:
        teacher = FrozenSSLFeatureLoss(backend="mock", layers=[1, 2])
        pred = (torch.randn(2, 12800) * 0.05).requires_grad_(True)
        reference = torch.randn(2, 12800) * 0.05
        loss = teacher(pred, reference, ["noise_only", "noise_only"])
        self.assertEqual(float(loss.detach().item()), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(pred.grad, torch.zeros_like(pred)))


class TestASRFineTuneSmoke(unittest.TestCase):
    def test_two_step_finetune_with_asr_se_and_mock_ssl(self) -> None:
        frozen_pt = REPO_ROOT / "checkpoints" / "lbmcrn-v1.0.pt"
        frozen_sha = _sha256_file(frozen_pt)

        # The shipped recipe must validate (no model download occurs here).
        shipped = json.loads(
            (REPO_ROOT / "configs" / "lbmcrn_asr_finetune.json").read_text(
                encoding="utf-8"
            )
        )
        resolved = validate_training_config(shipped)
        self.assertEqual(resolved["loss_mode"], "asr_se")
        self.assertEqual(resolved["asr_se"]["reverb_target_mode"], "rev_speech")
        self.assertEqual(resolved["perceptual_ssl"]["backend"], "wavlm_base_plus")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            data_dir = td_path / "micro"
            build_deterministic_micro_package(data_dir, seed=43)
            cfg = {
                "schema_version": "m2-train-config-v1",
                "mode": "finetune",
                "seed": 17,
                "deterministic": True,
                "seq_len": 12800,
                "sample_rate": 16000,
                "burn_in_samples": TRAIN_BURN_IN_SAMPLES,
                "tail_exclude_samples": TRAIN_TAIL_EXCLUDE,
                "batch_size": 2,
                "total_steps": 2,
                "lr": 1e-4,
                "lr_min": 2e-6,
                "warmup_steps": 0,
                "scheduler_t_max": 10,
                "weight_decay": 1e-5,
                "grad_clip": 1.0,
                "input_jitter_std": 0.0,
                "num_workers": 0,
                "use_amp": False,
                "eval_every": 2,
                "parent_checkpoint": str(frozen_pt),
                "parent_checkpoint_sha256": frozen_sha,
                "reset_items": ["optimizer", "scheduler", "step", "exposure_clock"],
                "loss_mode": "asr_se",
                "reverb_target_mode": "rev_speech",
                "ab_sdr_filter_length": 2,
                "dev_sar_filter_length": 8,
                "perceptual_ssl": {
                    "backend": "mock",
                    "layers": [1, 2],
                    "cosine_weight": 0.1,
                    "weight": 0.5,
                },
            }
            out_dir = td_path / "run"
            summary = train(cfg, data_dir=data_dir, output_dir=out_dir, device="cpu")

            self.assertEqual(summary["mode"], "finetune")
            self.assertEqual(summary["step"], 2)
            self.assertEqual(summary["config"]["loss_mode"], "asr_se")
            self.assertGreater(summary["param_delta"], 0.0)
            self.assertEqual(_sha256_file(frozen_pt), frozen_sha)

            metrics = summary["last_dev_metrics"]
            for key in (
                "dev_si_sdr_db",
                "dev_sdr_db",
                "dev_snr_db",
                "dev_sar_db",
                "dev_output_rms_ratio",
            ):
                self.assertIn(key, metrics)
                self.assertTrue(math.isfinite(float(metrics[key])), key)
            self.assertEqual(
                int(summary["active_units"]["low_snr_active_units"]) > 0, True
            )

            events = [
                json.loads(line)
                for line in (out_dir / "train_log.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            validations = [event for event in events if event["event"] == "validation"]
            self.assertTrue(validations)
            for key in (
                "dev_si_sdr_db",
                "dev_sdr_db",
                "dev_snr_db",
                "dev_sar_db",
                "dev_output_rms_ratio",
            ):
                self.assertIn(key, validations[-1])
            for record in summary["step_logs"]:
                self.assertTrue(math.isfinite(record["loss"]))


if __name__ == "__main__":
    unittest.main()