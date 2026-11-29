"""Comprehensive M2 training, exact multi-worker resume, mode, mask, grad-clip & TBPTT tests."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from _backbone import NS3STNet  # noqa: E402
from data.prepare import build_deterministic_micro_package  # noqa: E402
from training.dataset import (  # noqa: E402
    PairedAudioDataset,
    ResumableOrderSampler,
    build_deterministic_order,
    seed_worker,
)
from training.losses import (  # noqa: E402
    TRAIN_BURN_IN_SAMPLES,
    TRAIN_TAIL_EXCLUDE,
    compute_masked_loss,
    validate_train_mask,
    verify_supervision_activity,
)
from training.trainer import (  # noqa: E402
    REQUIRED_FINETUNE_RESETS,
    advance_tbptt_state,
    train,
    validate_training_config,
    verify_tbptt_isolation,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_smoke_config(total_steps: int = 4, num_workers: int = 2) -> dict:
    return {
        "schema_version": "m2-train-config-v1",
        "mode": "scratch",
        "seed": 17,
        "deterministic": True,
        "seq_len": 12800,
        "sample_rate": 16000,
        "burn_in_samples": TRAIN_BURN_IN_SAMPLES,
        "tail_exclude_samples": TRAIN_TAIL_EXCLUDE,
        "batch_size": 2,
        "total_steps": total_steps,
        "lr": 2e-4,
        "lr_min": 2e-6,
        "warmup_steps": 0,
        "scheduler_t_max": 10,
        "weight_decay": 1e-5,
        "grad_clip": 1.0,
        "low_snr_weight": 0.5,
        "stft_weight": 0.25,
        "input_jitter_std": 0.005,
        "num_workers": num_workers,
        "use_amp": False,
        "eval_every": 4,
    }


class TestM2TrainingEngine(unittest.TestCase):
    def test_dataset_and_resumable_sampler_prefix_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "micro"
            build_deterministic_micro_package(data_dir, seed=43)

            ds = PairedAudioDataset(data_dir, split="train", seq_len=12800)
            self.assertEqual(len(ds), 5)
            item = ds[0]
            self.assertEqual(tuple(item["mix"].shape), (12800,))
            self.assertEqual(tuple(item["clean"].shape), (12800,))
            self.assertTrue(bool(item["recording_id"]))

            order_short = build_deterministic_order(len(ds), total_samples=4, seed=17)
            order_long = build_deterministic_order(len(ds), total_samples=12, seed=17)
            self.assertEqual(order_short, order_long[:4])

            sampler = ResumableOrderSampler(order_long, start_index=4)
            gen = torch.Generator()
            gen.manual_seed(17)
            loader = DataLoader(
                ds,
                batch_size=2,
                sampler=sampler,
                num_workers=2,
                worker_init_fn=seed_worker,
                generator=gen,
            )
            batches = list(loader)
            self.assertEqual(len(batches), 4)
            self.assertEqual(batches[0]["id"][0], ds[order_long[4]]["id"])

    def test_continuous_vs_cross_process_multiworker_resume_exact_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "micro"
            build_deterministic_micro_package(data_dir, seed=43)

            cfg_n4 = _base_smoke_config(total_steps=4, num_workers=2)
            cfg_k2 = _base_smoke_config(total_steps=2, num_workers=2)
            cfg_path = tdp / "cfg_n4.json"
            cfg_path.write_text(json.dumps(cfg_n4, indent=2), encoding="utf-8")

            # Continuous N=4 steps with DataLoader(num_workers=2)
            cont_dir = tdp / "cont_n4"
            cont = train(cfg_n4, data_dir=data_dir, output_dir=cont_dir)
            self.assertGreater(cont["param_delta"], 1e-5)

            # Split: K=2 steps -> save -> NEW subprocess -> resume to N=4 steps
            split_k2_dir = tdp / "split_k2"
            train(cfg_k2, data_dir=data_dir, output_dir=split_k2_dir)

            resumed_dir = tdp / "split_resumed"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "training.trainer",
                    "--config",
                    str(cfg_path),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(resumed_dir),
                    "--mode",
                    "resume",
                    "--resume",
                    str(split_k2_dir / "last.pt"),
                    "--total-steps",
                    "4",
                    "--num-workers",
                    "2",
                    "--device",
                    "cpu",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads((resumed_dir / "summary.json").read_text(encoding="utf-8"))

            self.assertEqual(cont["step"], res["step"])
            self.assertEqual(cont["sampler_cursor"], res["sampler_cursor"])
            self.assertEqual(cont["readin_hours"], res["readin_hours"])
            self.assertEqual(cont["eff_sup_hours"], res["eff_sup_hours"])
            self.assertEqual(len(cont["step_logs"]), len(res["step_logs"]))
            for a, b in zip(cont["step_logs"], res["step_logs"]):
                self.assertEqual(a["step"], b["step"])
                self.assertEqual(a["sample_ids"], b["sample_ids"])
                self.assertTrue(
                    math.isclose(a["lr"], b["lr"], rel_tol=0.0, abs_tol=1e-12),
                    f"LR drift at step {a['step']}: {a['lr']} != {b['lr']}",
                )
                self.assertTrue(
                    math.isclose(a["loss"], b["loss"], rel_tol=0.0, abs_tol=1e-6),
                    f"Loss drift at step {a['step']}: {a['loss']} != {b['loss']}",
                )

            # Compare optimizer state tensors
            cont_ckpt = torch.load(cont_dir / "last.pt", map_location="cpu", weights_only=False)
            res_ckpt = torch.load(resumed_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(
                cont_ckpt["optimizer"]["param_groups"],
                res_ckpt["optimizer"]["param_groups"],
            )
            self.assertEqual(
                set(cont_ckpt["optimizer"]["state"].keys()),
                set(res_ckpt["optimizer"]["state"].keys()),
            )
            for pid, st_a in cont_ckpt["optimizer"]["state"].items():
                st_b = res_ckpt["optimizer"]["state"][pid]
                self.assertEqual(set(st_a.keys()), set(st_b.keys()))
                for k, v_a in st_a.items():
                    v_b = st_b[k]
                    if isinstance(v_a, torch.Tensor):
                        self.assertTrue(
                            torch.allclose(v_a, v_b, rtol=0.0, atol=1e-6),
                            f"Optimizer state mismatch for param {pid} key {k}",
                        )
                    else:
                        self.assertEqual(v_a, v_b)

            # Exact final weight SHA-256 parity
            self.assertEqual(cont["weight_sha256"], res["weight_sha256"])

    def test_negative_resume_dropped_rng_causes_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "micro"
            build_deterministic_micro_package(data_dir, seed=43)

            cfg_n4 = _base_smoke_config(total_steps=4, num_workers=2)
            cfg_k2 = _base_smoke_config(total_steps=2, num_workers=2)

            cont = train(cfg_n4, data_dir=data_dir, output_dir=tdp / "cont")
            train(cfg_k2, data_dir=data_dir, output_dir=tdp / "k2")

            # Resume with RNG restoration disabled -> must measurably diverge
            bad_cfg = dict(cfg_n4)
            bad_cfg["mode"] = "resume"
            bad_cfg["resume_checkpoint"] = str(tdp / "k2" / "last.pt")
            bad = train(
                bad_cfg,
                data_dir=data_dir,
                output_dir=tdp / "bad_resume",
                restore_rng=False,
            )
            self.assertNotEqual(cont["weight_sha256"], bad["weight_sha256"])
            max_loss_diff = max(
                abs(a["loss"] - b["loss"])
                for a, b in zip(cont["step_logs"], bad["step_logs"])
            )
            self.assertGreater(max_loss_diff, 1e-6)

            # Corrupting a checkpoint by removing torch_rng must fail closed under normal resume
            corrupt_ckpt = torch.load(tdp / "k2" / "last.pt", map_location="cpu", weights_only=False)
            del corrupt_ckpt["torch_rng"]
            corrupt_path = tdp / "k2_missing_rng.pt"
            torch.save(corrupt_ckpt, corrupt_path)
            corrupt_cfg = dict(cfg_n4)
            corrupt_cfg["mode"] = "resume"
            corrupt_cfg["resume_checkpoint"] = str(corrupt_path)
            with self.assertRaisesRegex(ValueError, "RNG"):
                train(corrupt_cfg, data_dir=data_dir, output_dir=tdp / "corrupt_out")

    def test_supervision_activity_and_empty_low_snr_guard(self) -> None:
        torch.manual_seed(0)
        pred = torch.randn(2, 12800, requires_grad=True)
        target = torch.randn(2, 12800)

        loss, active = compute_masked_loss(pred, target, [2.5, 10.0])
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(active["total_units"], 2)
        self.assertEqual(active["low_snr_active_units"], 1)
        summary = verify_supervision_activity([{"active_units": active}])
        self.assertEqual(summary["low_snr_active_units"], 1)

        # High-SNR / NaN only batch -> low_snr_active_units == 0 -> guard must raise
        _, zero_active = compute_masked_loss(pred, target, [12.0, float("nan")])
        self.assertEqual(zero_active["total_units"], 2)
        self.assertEqual(zero_active["low_snr_active_units"], 0)
        with self.assertRaises((ValueError, AssertionError)):
            verify_supervision_activity(
                [{"active_units": zero_active}, {"active_units": zero_active}]
            )

    def test_train_mask_contract_enforced(self) -> None:
        validate_train_mask(TRAIN_BURN_IN_SAMPLES, TRAIN_TAIL_EXCLUDE)
        self.assertEqual(TRAIN_BURN_IN_SAMPLES, 9600)
        self.assertEqual(TRAIN_TAIL_EXCLUDE, 480)

        # Eval window values 6400 or 256 must raise ValueError
        with self.assertRaises(ValueError):
            validate_train_mask(6400, 480)
        with self.assertRaises(ValueError):
            validate_train_mask(9600, 256)
        with self.assertRaises(ValueError):
            validate_train_mask(6400, 256)

        pred = torch.zeros(2, 12800)
        tgt = torch.zeros(2, 12800)
        with self.assertRaises(ValueError):
            compute_masked_loss(pred, tgt, [2.0, 3.0], burn_in_samples=6400, tail_exclude_samples=256)
        with self.assertRaises(ValueError):
            compute_masked_loss(torch.zeros(2, 10100), torch.zeros(2, 10100), [2.0, 3.0])

        bad_cfg = _base_smoke_config()
        bad_cfg["burn_in_samples"] = 6400
        bad_cfg["tail_exclude_samples"] = 256
        with self.assertRaises(ValueError):
            validate_training_config(bad_cfg)

    def test_mode_separation_scratch_and_real_finetune(self) -> None:
        frozen_pt = REPO_ROOT / "checkpoints" / "lbmcrn-v1.0.pt"
        frozen_sha_before = _sha256_file(frozen_pt)

        # 1. scratch with parent_checkpoint must raise ValueError
        bad_scratch = _base_smoke_config()
        bad_scratch["mode"] = "scratch"
        bad_scratch["parent_checkpoint"] = str(frozen_pt)
        with self.assertRaisesRegex(ValueError, "scratch"):
            validate_training_config(bad_scratch)

        # 2. finetune missing reset declaration must raise ValueError
        bad_ft_reset = _base_smoke_config()
        bad_ft_reset["mode"] = "finetune"
        bad_ft_reset["parent_checkpoint"] = str(frozen_pt)
        bad_ft_reset["reset_items"] = ["optimizer", "scheduler"]
        with self.assertRaisesRegex(ValueError, "reset"):
            validate_training_config(bad_ft_reset)

        # 3. finetune with stale step / exposure clock must raise ValueError
        bad_ft_clock = _base_smoke_config()
        bad_ft_clock["mode"] = "finetune"
        bad_ft_clock["parent_checkpoint"] = str(frozen_pt)
        bad_ft_clock["reset_items"] = sorted(REQUIRED_FINETUNE_RESETS)
        bad_ft_clock["initial_step"] = 42
        with self.assertRaisesRegex(ValueError, "stale|reset"):
            validate_training_config(bad_ft_clock)

        # 4. Real finetune from frozen v1.0 (read-only) updates weights & resets clocks
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "micro"
            build_deterministic_micro_package(data_dir, seed=43)

            ft_cfg = _base_smoke_config(total_steps=2, num_workers=0)
            ft_cfg["mode"] = "finetune"
            ft_cfg["parent_checkpoint"] = str(frozen_pt)
            ft_cfg["reset_items"] = sorted(REQUIRED_FINETUNE_RESETS)
            ft_cfg["eval_every"] = 2

            ft_out = tdp / "ft_run"
            ft_summary = train(ft_cfg, data_dir=data_dir, output_dir=ft_out)

            self.assertEqual(ft_summary["mode"], "finetune")
            self.assertEqual(ft_summary["parent_checkpoint_sha256"], frozen_sha_before)
            self.assertEqual(ft_summary["step"], 2)
            self.assertEqual(ft_summary["step_logs"][0]["step"], 1)
            self.assertGreater(ft_summary["param_delta"], 1e-6)
            self.assertGreater(ft_summary["readin_hours"], 0.0)
            self.assertLess(ft_summary["readin_hours"], 0.01)
            self.assertEqual(_sha256_file(frozen_pt), frozen_sha_before)

    def test_gradient_clipping_spiked_target(self) -> None:
        torch.manual_seed(0)
        model = NS3STNet("S-M")
        with torch.no_grad():
            for blk in model.bottleneck:
                torch.nn.init.normal_(blk.mix.w1, mean=0.0, std=0.1)
                torch.nn.init.normal_(blk.mix.w2, mean=0.0, std=0.1)

        mix = torch.randn(2, 12800) * 0.5
        spiked_target = torch.randn(2, 12800) * 200.0
        spec = model.dsp.analysis(mix)
        enh, _ = model(spec)
        pred = model.dsp.render(enh, length=12800)
        loss, _ = compute_masked_loss(pred, spiked_target, [2.0, 3.0])
        loss.backward()

        pre_norm = float(
            torch.sqrt(
                sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None)
            ).item()
        )
        self.assertGreater(pre_norm, 5.0)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        post_norm = float(
            torch.sqrt(
                sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None)
            ).item()
        )
        self.assertLessEqual(post_norm, 1.0 + 1e-4)

    def test_tbptt_cross_recording_state_isolation(self) -> None:
        model = NS3STNet("S-M")
        # Create a live state connected to an autograd graph
        live_state = [
            (torch.ones_like(s) * 0.5).requires_grad_(True) * 1.0
            for s in model.init_state(1)
        ]
        self.assertTrue(all(s.requires_grad for s in live_state))

        # Same recording -> preserved values, detached from autograd
        same_next = advance_tbptt_state(live_state, "rec_001", "rec_001", model, batch_size=1)
        verify_tbptt_isolation("rec_001", "rec_001", same_next)
        for prev_s, next_s in zip(live_state, same_next):
            self.assertFalse(next_s.requires_grad)
            self.assertTrue(torch.equal(prev_s.detach(), next_s))

        # Different recording -> strictly zero-reset
        diff_next = advance_tbptt_state(live_state, "rec_001", "rec_002", model, batch_size=1)
        verify_tbptt_isolation("rec_001", "rec_002", diff_next)
        for next_s in diff_next:
            self.assertFalse(next_s.requires_grad)
            self.assertEqual(float(next_s.abs().max().item()), 0.0)

        # Leaked non-zero state across recordings must be rejected
        detached_non_zero = [s.detach() for s in live_state]
        with self.assertRaisesRegex(ValueError, "Cross-recording state leak"):
            verify_tbptt_isolation("rec_001", "rec_002", detached_non_zero)

    def test_end_to_end_cli_smoke_and_resume(self) -> None:
        frozen_pt = REPO_ROOT / "checkpoints" / "lbmcrn-v1.0.pt"
        frozen_sha_before = _sha256_file(frozen_pt)

        # Also validate public baseline config schema without launching it
        baseline_cfg = json.loads(
            (REPO_ROOT / "configs" / "public_baseline.json").read_text(encoding="utf-8")
        )
        validate_training_config(baseline_cfg)
        self.assertEqual(baseline_cfg["seq_len"], 105600)
        self.assertEqual(baseline_cfg["batch_size"], 8)
        self.assertEqual(baseline_cfg["burn_in_samples"], 9600)
        self.assertEqual(baseline_cfg["tail_exclude_samples"], 480)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "micro"
            out_dir = tdp / "smoke_out"
            build_deterministic_micro_package(data_dir, seed=43)

            # Run CLI smoke (4 steps)
            proc1 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "training.trainer",
                    "--config",
                    str(REPO_ROOT / "configs" / "smoke.json"),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc1.returncode, 0, proc1.stderr)

            for fname in ("last.pt", "best.pt", "train_log.jsonl", "summary.json"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing output artifact: {fname}")

            summary1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary1["mode"], "scratch")
            self.assertEqual(summary1["step"], 4)
            self.assertEqual(len(summary1["config_sha256"]), 64)
            self.assertEqual(len(summary1["dataset_manifest_sha256"]), 64)
            self.assertEqual(
                summary1["loss_mask"],
                {"burn_in_samples": 9600, "tail_exclude_samples": 480},
            )
            self.assertGreater(summary1["param_delta"], 1e-5)
            self.assertGreater(summary1["readin_hours"], 0.0)
            self.assertGreater(summary1["eff_sup_hours"], 0.0)
            self.assertGreater(summary1["active_units"]["low_snr_active_units"], 0)
            for row in summary1["step_logs"]:
                self.assertTrue(math.isfinite(row["loss"]))
                self.assertTrue(math.isfinite(row["grad_norm"]))
                self.assertLessEqual(row["post_clip_grad_norm"], 1.0 + 1e-4)

            log_lines = [
                json.loads(line)
                for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            events = [e["event"] for e in log_lines]
            self.assertIn("run_start", events)
            self.assertIn("train_step", events)
            self.assertIn("run_end", events)

            # Verify historical best.pt is preserved when validation does not improve
            best_pt_path = out_dir / "best.pt"
            seeded_best = torch.load(best_pt_path, map_location="cpu", weights_only=False)
            seeded_best["best_metric"] = 1e-9
            torch.save(seeded_best, best_pt_path)
            seeded_best_sha = _sha256_file(best_pt_path)

            # Resume via CLI to 6 steps
            proc2 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "training.trainer",
                    "--config",
                    str(REPO_ROOT / "configs" / "smoke.json"),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(out_dir),
                    "--resume",
                    str(out_dir / "last.pt"),
                    "--total-steps",
                    "6",
                    "--device",
                    "cpu",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)

            summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary2["mode"], "resume")
            self.assertEqual(summary2["step"], 6)
            self.assertGreater(summary2["readin_hours"], summary1["readin_hours"])
            self.assertGreater(summary2["eff_sup_hours"], summary1["eff_sup_hours"])
            self.assertEqual(len(summary2["step_logs"]), 6)
            self.assertFalse(summary2["best_updated"])
            self.assertEqual(_sha256_file(best_pt_path), seeded_best_sha)

            # Verify frozen v1.0 checkpoint untouched
            self.assertEqual(_sha256_file(frozen_pt), frozen_sha_before)


if __name__ == "__main__":
    unittest.main()
