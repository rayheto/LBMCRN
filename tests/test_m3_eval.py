"""Comprehensive M3 fast & full evaluation protocol, cache isolation, and CLI tests."""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.prepare import build_deterministic_micro_package  # noqa: E402
from evaluation.cache import EvalRowCache, make_cache_key, sha256_file  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    EVAL_BURN_IN_SAMPLES,
    EVAL_TAIL_SAMPLES,
    PROTOCOL_VERSION,
    SAMPLE_RATE,
    bin_snr_1db,
    compute_optional_dnsmos,
    compute_optional_estoi,
    compute_optional_stoi,
    compute_optional_wb_pesq,
    compute_si_sdr_db,
    compute_snr_db,
    evaluate_waveform_pair,
    load_frozen_1792_baseline,
    pcm16_to_float64,
    quantize_pcm16_exact,
    scoring_region,
    validate_eval_report,
)
from evaluation.runner import (  # noqa: E402
    compare_checkpoints,
    load_checkpoint_model,
    run_evaluation,
)

FROZEN_CKPT = REPO_ROOT / "checkpoints" / "lbmcrn-v1.0.pt"


def _make_perturbed_checkpoint(src_ckpt: Path, dst_ckpt: Path, scale: float = 0.08) -> str:
    """Create a perturbed temporary checkpoint with a guaranteed distinct SHA-256."""
    state = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    perturbed_model = {}
    for k, v in state["model"].items():
        if torch.is_floating_point(v):
            perturbed_model[k] = (v * (1.0 + scale) + 0.015).to(v.dtype)
        else:
            perturbed_model[k] = v.clone()
    torch.save({"model": perturbed_model}, dst_ckpt)
    return sha256_file(dst_ckpt)


def _write_paired_case(
    root: Path,
    item_id: str,
    *,
    snr_db: float,
    scenario: str = "noisy",
    seed: int = 43,
    duration_s: float = 1.6,
) -> dict[str, object]:
    """Generate a deterministic paired noisy/clean WAV pair at an exact target SNR."""
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    clean = 0.16 * np.sin(2.0 * np.pi * 240.0 * t) + 0.07 * np.sin(2.0 * np.pi * 680.0 * t)
    rng = np.random.default_rng(seed)
    raw_noise = rng.normal(0.0, 1.0, n)

    c_slice = scoring_region(clean)
    n_slice = scoring_region(raw_noise)
    c_energy = float(np.dot(c_slice, c_slice))
    n_energy = float(np.dot(n_slice, n_slice))
    scale = math.sqrt((c_energy / (10.0 ** (snr_db / 10.0))) / n_energy)
    noisy = clean + raw_noise * scale

    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean))), 1e-12)
    if peak > 0.85:
        gain = 0.85 / peak
        noisy = noisy * gain
        clean = clean * gain

    mix_rel = f"audio/{item_id}_mix.wav"
    clean_rel = f"audio/{item_id}_clean.wav"
    (root / "audio").mkdir(parents=True, exist_ok=True)
    sf.write(root / mix_rel, noisy.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    sf.write(root / clean_rel, clean.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")

    return {
        "id": item_id,
        "scenario": scenario,
        "snr_db": snr_db,
        "mix_relpath": mix_rel,
        "clean_relpath": clean_rel,
    }


class TestM3EvalEngine(unittest.TestCase):
    def test_eval_loads_full_training_checkpoint_with_rng_state(self) -> None:
        """Evaluation must load M2 checkpoints that carry NumPy RNG state, not just state_dicts."""
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "last.pt"
            release = torch.load(FROZEN_CKPT, map_location="cpu", weights_only=True)
            state_dict = release["model"]
            # Mimic the trainer checkpoint schema: model + optimizer-like payload +
            # Python/NumPy/Torch RNG state. The NumPy RNG tuple contains an ndarray,
            # which weights_only=True rejects but evaluation must still handle.
            payload = {
                "schema_version": "m2-checkpoint-v1",
                "model": state_dict,
                "optimizer": {"state": {}, "param_groups": []},
                "scheduler": {"last_epoch": 2},
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": None,
                "step": 2,
                "sampler_cursor": 4,
                "readin_hours": 1e-4,
                "eff_sup_hours": 1e-5,
                "best_metric": 0.1,
                "step_logs": [],
            }
            torch.save(payload, ckpt_path)

            model, ckpt_sha = load_checkpoint_model(ckpt_path, device="cpu")
            self.assertEqual(ckpt_sha, sha256_file(ckpt_path))
            loaded = model.backbone.state_dict()
            self.assertEqual(set(loaded), set(state_dict))
            for key, tensor in state_dict.items():
                self.assertTrue(
                    torch.equal(loaded[key], tensor),
                    f"evaluation checkpoint load changed parameter {key!r}",
                )
            self.assertFalse(model.training)

    def test_checkpoint_switch_anti_stale_cache_counterexample(self) -> None:
        """Core anti-stale-cache proof: switching checkpoints on identical input MUST miss cache."""
        valid_input_sha = "a" * 64
        # make_cache_key must reject empty, short, and non-hex checkpoint SHA-256
        for bad_sha in ("", "abc123", "z" * 64, "a" * 63, "a" * 65):
            with self.assertRaises(ValueError):
                make_cache_key(bad_sha, valid_input_sha)
            with self.assertRaises(ValueError):
                make_cache_key(valid_input_sha, bad_sha)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "pair"
            cache_dir = tdp / "cache"
            item = _write_paired_case(data_dir, "utt_cache_01", snr_db=4.0, seed=43)
            manifest_path = data_dir / "manifest.json"
            manifest_path.write_text(json.dumps({"items": [item]}), encoding="utf-8")

            ckpt_a = FROZEN_CKPT
            ckpt_a_sha = sha256_file(ckpt_a)
            ckpt_b = tdp / "perturbed_b.pt"
            ckpt_b_sha = _make_perturbed_checkpoint(ckpt_a, ckpt_b, scale=0.12)
            self.assertNotEqual(ckpt_a_sha, ckpt_b_sha)

            # Run 1: Checkpoint A populates cache -> cache miss
            rpt_a1 = run_evaluation(
                manifest_path=manifest_path,
                checkpoint_path=ckpt_a,
                profile="smoke",
                cache_dir=cache_dir,
                output_dir=tdp / "out_a1",
                device="cpu",
            )
            self.assertGreater(rpt_a1["cache_stats"]["cache_misses"], 0)
            self.assertEqual(rpt_a1["cache_stats"]["cache_hits"], 0)
            self.assertEqual(rpt_a1["checkpoint_sha256"], ckpt_a_sha)
            row_a1 = rpt_a1["rows"][0]
            self.assertFalse(row_a1["cache_hit"])

            # Run 2: Checkpoint A again on EXACT SAME input -> cache HIT, identical scores
            rpt_a2 = run_evaluation(
                manifest_path=manifest_path,
                checkpoint_path=ckpt_a,
                profile="smoke",
                cache_dir=cache_dir,
                output_dir=tdp / "out_a2",
                device="cpu",
            )
            self.assertGreater(rpt_a2["cache_stats"]["cache_hits"], 0)
            self.assertEqual(rpt_a2["cache_stats"]["cache_misses"], 0)
            row_a2 = rpt_a2["rows"][0]
            self.assertTrue(row_a2["cache_hit"])
            self.assertEqual(row_a2["cache_key"], row_a1["cache_key"])
            self.assertEqual(rpt_a2["si_sdr_db"], rpt_a1["si_sdr_db"])
            self.assertEqual(rpt_a2["si_sdri_db"], rpt_a1["si_sdri_db"])

            # Run 3: Switch to Checkpoint B on EXACT SAME input -> MUST MISS & produce different score!
            rpt_b1 = run_evaluation(
                manifest_path=manifest_path,
                checkpoint_path=ckpt_b,
                profile="smoke",
                cache_dir=cache_dir,
                output_dir=tdp / "out_b1",
                device="cpu",
            )
            self.assertGreater(rpt_b1["cache_stats"]["cache_misses"], 0)
            self.assertEqual(rpt_b1["cache_stats"]["cache_hits"], 0)
            self.assertEqual(rpt_b1["checkpoint_sha256"], ckpt_b_sha)
            row_b1 = rpt_b1["rows"][0]
            self.assertFalse(row_b1["cache_hit"])
            self.assertNotEqual(row_b1["cache_key"], row_a1["cache_key"])
            self.assertGreater(abs(rpt_b1["si_sdr_db"] - rpt_a1["si_sdr_db"]), 1e-3)

            # Direct EvalRowCache isolation check
            cache = EvalRowCache(cache_dir)
            hit_a = cache.get(checkpoint_sha256=ckpt_a_sha, input_sha256=row_a1["input_sha256"])
            hit_b = cache.get(checkpoint_sha256=ckpt_b_sha, input_sha256=row_a1["input_sha256"])
            self.assertIsNotNone(hit_a)
            self.assertIsNotNone(hit_b)
            assert hit_a is not None and hit_b is not None
            self.assertNotAlmostEqual(hit_a["si_sdr_db"], hit_b["si_sdr_db"], places=3)

    def test_exact_pcm16_04s_256_and_snr_protocol(self) -> None:
        """Verify exact PCM16 rint quantization, 0.4s/256 slice, 1dB binning, and raw SNR<6 filtering."""
        # Exact PCM16 formula vs naive truncation on boundary values
        y = np.array([0.7 / 32768.0, -0.7 / 32768.0, 1.5, -1.5, 1.0, -1.0, 0.0], dtype=np.float64)
        exact = quantize_pcm16_exact(y)
        expected = np.clip(np.rint(y * 32768.0), -32768, 32767).astype(np.int16)
        np.testing.assert_array_equal(exact, expected)
        self.assertEqual(int(exact[0]), 1)
        self.assertEqual(int(exact[1]), -1)
        self.assertEqual(int(exact[2]), 32767)
        self.assertEqual(int(exact[3]), -32768)
        self.assertEqual(int(exact[4]), 32767)

        # Must differ from naive truncation on +/- 0.7/32768 and overflow 1.5
        naive_trunc = (y[:2] * 32768.0).astype(np.int16)
        self.assertNotEqual(int(exact[0]), int(naive_trunc[0]))
        self.assertNotEqual(int(exact[1]), int(naive_trunc[1]))

        # Exact 0.4 s (6400) burn-in and 256 tail exclusion
        self.assertEqual(EVAL_BURN_IN_SAMPLES, 6400)
        self.assertEqual(EVAL_TAIL_SAMPLES, 256)
        wave = np.arange(10000, dtype=np.float32)
        sl = scoring_region(wave)
        self.assertEqual(len(sl), 10000 - 6400 - 256)
        self.assertEqual(int(sl[0]), 6400)
        self.assertEqual(int(sl[-1]), 10000 - 256 - 1)

        with self.assertRaises(ValueError):
            scoring_region(np.zeros(6400 + 256, dtype=np.float32))
        with self.assertRaises(ValueError):
            scoring_region(np.zeros(1000, dtype=np.float32))

        # 1 dB SNR binning uses floor(snr + 0.5)
        self.assertEqual(bin_snr_1db(5.6), 6)
        self.assertEqual(bin_snr_1db(5.5), 6)
        self.assertEqual(bin_snr_1db(5.49), 5)
        self.assertEqual(bin_snr_1db(-0.5), 0)
        self.assertEqual(bin_snr_1db(-0.51), -1)

        # Low-SNR < 6.0 subset strictly filters on RAW unrounded SNR (5.6 dB INCLUDED even though bin is 6!)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            item_lt6 = _write_paired_case(tdp, "u_5p6", snr_db=5.6, seed=101)
            item_gt6 = _write_paired_case(tdp, "u_6p2", snr_db=6.2, seed=102)
            manifest_path = tdp / "snr_manifest.json"
            manifest_path.write_text(
                json.dumps({"items": [item_lt6, item_gt6]}),
                encoding="utf-8",
            )
            rpt = run_evaluation(
                manifest_path=manifest_path,
                checkpoint_path=FROZEN_CKPT,
                profile="quick",
                output_dir=tdp / "out",
                device="cpu",
            )
            r_5p6 = next(r for r in rpt["rows"] if r["id"] == "u_5p6")
            r_6p2 = next(r for r in rpt["rows"] if r["id"] == "u_6p2")
            self.assertLess(r_5p6["raw_snr_db"], 6.0)
            self.assertEqual(r_5p6["bin_1db"], 6)
            self.assertGreaterEqual(r_6p2["raw_snr_db"], 6.0)
            self.assertEqual(r_6p2["bin_1db"], 6)
            self.assertEqual(rpt["low_snr_lt6_count"], 1)

            # SI-SDR and SI-SDRi reported separately and mathematically consistent
            for row in rpt["rows"]:
                self.assertAlmostEqual(
                    row["si_sdri_db"],
                    row["si_sdr_db"] - row["in_si_sdr_db"],
                    places=9,
                )
            self.assertAlmostEqual(
                rpt["si_sdr_db"],
                float(np.mean([r["si_sdr_db"] for r in rpt["rows"]])),
                places=9,
            )
            self.assertAlmostEqual(
                rpt["si_sdri_db"],
                float(np.mean([r["si_sdri_db"] for r in rpt["rows"]])),
                places=9,
            )

            # Validator rejects report that used rounded bin_1db < 6 instead of raw SNR < 6.0
            bad_rounded = copy.deepcopy(rpt)
            bad_rounded["low_snr_lt6_count"] = 0
            with self.assertRaises(ValueError):
                validate_eval_report(bad_rounded)

        # Direct math check on evaluate_waveform_pair
        t = np.arange(24000, dtype=np.float32) / float(SAMPLE_RATE)
        clean = (0.15 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
        noise = np.random.default_rng(7).normal(0.0, 0.04, len(t)).astype(np.float32)
        noisy = (clean + noise).astype(np.float32)
        enh = (clean + 0.25 * noise).astype(np.float32)
        pair_metrics = evaluate_waveform_pair(noisy, clean, enh)
        pcm_c = scoring_region(pcm16_to_float64(quantize_pcm16_exact(clean)))
        pcm_n = scoring_region(pcm16_to_float64(quantize_pcm16_exact(noisy)))
        pcm_e = scoring_region(pcm16_to_float64(quantize_pcm16_exact(enh)))
        expected_snr = compute_snr_db(pcm_c, pcm_n - pcm_c)
        expected_in = compute_si_sdr_db(pcm_n, pcm_c)
        expected_out = compute_si_sdr_db(pcm_e, pcm_c)
        self.assertAlmostEqual(pair_metrics["raw_snr_db"], expected_snr, places=9)
        self.assertAlmostEqual(pair_metrics["in_si_sdr_db"], expected_in, places=9)
        self.assertAlmostEqual(pair_metrics["si_sdr_db"], expected_out, places=9)
        self.assertAlmostEqual(pair_metrics["si_sdri_db"], expected_out - expected_in, places=9)

    def test_frozen_1792_baseline_alignment(self) -> None:
        """Verify alignment with docs/QUALITY_SUMMARY.json and low-SNR 420-utterance subset."""
        base = load_frozen_1792_baseline()
        self.assertEqual(base["n"], 1792)
        self.assertIn("0.4 s", base["scoring"])
        self.assertIn("256", base["scoring"])
        self.assertIn("PCM16", base["scoring"])

        lbm = base["models"]["LBMCRN v1.0"]
        self.assertTrue(math.isclose(lbm["stoi"], 0.821649, abs_tol=1e-5))
        self.assertTrue(math.isclose(lbm["estoi"], 0.692274, abs_tol=1e-5))
        self.assertTrue(math.isclose(lbm["wb_pesq"], 1.975109, abs_tol=1e-5))
        self.assertTrue(math.isclose(lbm["si_sdr_db"], 13.205440, abs_tol=1e-4))
        self.assertTrue(math.isclose(lbm["si_sdri_db"], 5.194488, abs_tol=1e-4))

        for ref_model in ("NSNet2", "NSNet3", "GTCRN (DNS3)"):
            self.assertIn(ref_model, base["models"])
            for k in ("stoi", "estoi", "wb_pesq", "si_sdr_db", "si_sdri_db"):
                self.assertIsInstance(base["models"][ref_model][k], float)

        # Low-SNR 420-utterance subset (6.35562 dB) is distinct from overall 13.20544 dB
        low = base["low_snr_lt6_subset"]
        self.assertEqual(low["n"], 420)
        self.assertTrue(math.isclose(low["si_sdr_db"], 6.35562, abs_tol=1e-4))
        self.assertNotAlmostEqual(low["si_sdr_db"], lbm["si_sdr_db"], places=2)

    def test_profile_dnsmos_split_honesty_and_forbidden_naturalness_guards(self) -> None:
        """Verify profile enforcement, skipped optional metrics, split honesty, and naturalness ban."""
        valid_report = {
            "profile": "quick",
            "split_role": "dev",
            "used_for_model_selection": True,
            "checkpoint_sha256": "1" * 64,
            "protocol_version": PROTOCOL_VERSION,
            "n_samples": 2,
            "rows": [
                {"id": "u1", "raw_snr_db": 5.6, "bin_1db": 6},
                {"id": "u2", "raw_snr_db": 6.4, "bin_1db": 6},
            ],
            "low_snr_lt6_count": 1,
            "si_sdr_db": 10.5,
            "si_sdri_db": 4.2,
            "dnsmos": {
                "status": "skipped",
                "reason": "optional_dependency_missing:dnsmos",
                "is_human_mos": False,
                "sig": None,
                "bak": None,
                "ovrl": None,
            },
        }
        validate_eval_report(valid_report, require_full=False)

        # quick / smoke cannot pass require_full=True
        with self.assertRaises(ValueError):
            validate_eval_report(valid_report, require_full=True)
        smoke_rpt = copy.deepcopy(valid_report)
        smoke_rpt["profile"] = "smoke"
        with self.assertRaises(ValueError):
            validate_eval_report(smoke_rpt, require_full=True)
        full_rpt = copy.deepcopy(valid_report)
        full_rpt["profile"] = "full"
        validate_eval_report(full_rpt, require_full=True)

        # Optional metric wrappers skip gracefully when packages are not installed
        dummy = np.zeros(16000, dtype=np.float64)
        stoi_val, stoi_reason = compute_optional_stoi(dummy, dummy)
        estoi_val, estoi_reason = compute_optional_estoi(dummy, dummy)
        pesq_val, pesq_reason = compute_optional_wb_pesq(dummy, dummy)
        dnsmos_res = compute_optional_dnsmos(dummy)
        if importlib.util.find_spec("pystoi") is None:
            self.assertIsNone(stoi_val)
            self.assertIsNotNone(stoi_reason)
            self.assertIsNone(estoi_val)
            self.assertIsNotNone(estoi_reason)
        if importlib.util.find_spec("pesq") is None:
            self.assertIsNone(pesq_val)
            self.assertIsNotNone(pesq_reason)
        if importlib.util.find_spec("dnsmos") is None:
            self.assertEqual(dnsmos_res["status"], "skipped")
            self.assertIsNone(dnsmos_res["sig"])
            self.assertIsNone(dnsmos_res["bak"])
            self.assertIsNone(dnsmos_res["ovrl"])
            self.assertFalse(dnsmos_res["is_human_mos"])

        # Missing DNSMOS filled with 0.0 must be rejected
        bad_dnsmos = copy.deepcopy(valid_report)
        bad_dnsmos["dnsmos"] = {
            "status": "skipped",
            "is_human_mos": False,
            "sig": 0.0,
            "bak": 0.0,
            "ovrl": 0.0,
        }
        with self.assertRaises(ValueError):
            validate_eval_report(bad_dnsmos)

        # DNSMOS labeled as human MOS must be rejected
        bad_human_mos = copy.deepcopy(valid_report)
        bad_human_mos["dnsmos"]["is_human_mos"] = True
        with self.assertRaises(ValueError):
            validate_eval_report(bad_human_mos)

        # Dev selection set mislabeled as independent_test must be rejected
        bad_split = copy.deepcopy(valid_report)
        bad_split["split_role"] = "independent_test"
        bad_split["used_for_model_selection"] = True
        with self.assertRaises(ValueError):
            validate_eval_report(bad_split)

        # Forbidden composite naturalness metrics must be rejected
        for forbidden_key in (
            "naturalness" + "_pct",
            "naturalness" + "_score",
            "自然度" + "百分比",
            "自然度" + "得分",
        ):
            bad_nat = copy.deepcopy(valid_report)
            bad_nat[forbidden_key] = 81.5
            with self.assertRaises(ValueError):
                validate_eval_report(bad_nat)

    def test_end_to_end_cli_smoke_quick_and_batch_compare(self) -> None:
        """End-to-end CLI test on M1 micro-package manifest (smoke, quick, and --compare)."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            micro_dir = tdp / "micro"
            build_deterministic_micro_package(micro_dir, seed=43)
            manifest = micro_dir / "frozen_splits.json"
            cache_dir = tdp / "shared_cache"

            # 1. Smoke profile via CLI
            smoke_out = tdp / "smoke_out"
            proc_smoke = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.runner",
                    "--profile",
                    "smoke",
                    "--manifest",
                    str(manifest),
                    "--split",
                    "dev",
                    "--split-role",
                    "dev",
                    "--used-for-model-selection",
                    "--checkpoint",
                    str(FROZEN_CKPT),
                    "--cache-dir",
                    str(cache_dir),
                    "--output-dir",
                    str(smoke_out),
                    "--include-baseline-comparison",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("LBMCRN Evaluation Summary", proc_smoke.stdout)

            rows_csv = smoke_out / "rows.csv"
            summary_json = smoke_out / "summary_report.json"
            report_html = smoke_out / "report.html"
            self.assertTrue(rows_csv.exists())
            self.assertTrue(summary_json.exists())
            self.assertTrue(report_html.exists())

            report = json.loads(summary_json.read_text(encoding="utf-8"))
            validate_eval_report(report, require_full=False)

            self.assertEqual(report["profile"], "smoke")
            self.assertEqual(report["protocol_version"], PROTOCOL_VERSION)
            self.assertEqual(len(report["checkpoint_sha256"]), 64)
            self.assertGreaterEqual(report["elapsed_s"], 0.0)
            self.assertEqual(report["n_samples"], 5)
            self.assertEqual(report["n_failed"], 0)
            self.assertIn("by_snr_1db", report)
            self.assertTrue(len(report["by_snr_1db"]) >= 1)
            for b in report["by_snr_1db"]:
                self.assertIn("bin_1db", b)
                self.assertIn("n", b)
                self.assertGreater(b["n"], 0)
            self.assertIn("missing_metric_counts", report)
            self.assertIn("macro_scenario_summary", report)
            self.assertIn("utterance_equal_summary", report)
            self.assertIn("baseline_1792_reference", report)
            self.assertEqual(report["baseline_1792_reference"]["n"], 1792)

            with rows_csv.open("r", encoding="utf-8", newline="") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 5)

            html_txt = report_html.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html_txt)
            self.assertIn(report["checkpoint_sha256"][:12], html_txt)
            self.assertIn("LBMCRN v1.0", html_txt)

            # 2. Quick profile via CLI re-using cache -> cache hits!
            quick_out = tdp / "quick_out"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.runner",
                    "--profile",
                    "quick",
                    "--manifest",
                    str(manifest),
                    "--split",
                    "dev",
                    "--split-role",
                    "dev",
                    "--checkpoint",
                    str(FROZEN_CKPT),
                    "--cache-dir",
                    str(cache_dir),
                    "--output-dir",
                    str(quick_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            quick_rpt = json.loads((quick_out / "summary_report.json").read_text(encoding="utf-8"))
            validate_eval_report(quick_rpt, require_full=False)
            self.assertEqual(quick_rpt["profile"], "quick")
            self.assertEqual(quick_rpt["cache_stats"]["cache_hits"], 5)
            self.assertEqual(quick_rpt["cache_stats"]["cache_misses"], 0)

            # 3. Batch checkpoint comparison mode (--compare) with perturbed checkpoint B
            ckpt_b = tdp / "ckpt_b.pt"
            ckpt_b_sha = _make_perturbed_checkpoint(FROZEN_CKPT, ckpt_b, scale=0.10)
            cmp_out = tdp / "compare_out"
            proc_cmp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.runner",
                    "--profile",
                    "quick",
                    "--manifest",
                    str(manifest),
                    "--split",
                    "dev",
                    "--compare",
                    "--checkpoint",
                    str(FROZEN_CKPT),
                    "--checkpoint",
                    str(ckpt_b),
                    "--cache-dir",
                    str(cache_dir),
                    "--output-dir",
                    str(cmp_out),
                    "--include-baseline-comparison",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Checkpoint Comparison", proc_cmp.stdout)
            self.assertTrue((cmp_out / "comparison_summary.json").exists())
            self.assertTrue((cmp_out / "comparison_rows.csv").exists())
            self.assertTrue((cmp_out / "report.html").exists())

            cmp_data = json.loads((cmp_out / "comparison_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cmp_data["checkpoints"]), 2)
            self.assertNotEqual(
                cmp_data["checkpoints"][0]["checkpoint_sha256"],
                cmp_data["checkpoints"][1]["checkpoint_sha256"],
            )
            self.assertEqual(cmp_data["checkpoints"][1]["checkpoint_sha256"], ckpt_b_sha)
            # First checkpoint hits cache; second checkpoint MUST miss cache!
            self.assertEqual(cmp_data["checkpoints"][0]["cache_stats"]["cache_hits"], 5)
            self.assertEqual(cmp_data["checkpoints"][1]["cache_stats"]["cache_misses"], 5)
            self.assertGreater(
                abs(
                    cmp_data["checkpoints"][0]["si_sdr_db"]
                    - cmp_data["checkpoints"][1]["si_sdr_db"]
                ),
                1e-3,
            )

            # Library compare_checkpoints also works cleanly
            lib_cmp = compare_checkpoints(
                manifest_path=manifest,
                checkpoint_paths=[FROZEN_CKPT, ckpt_b],
                profile="smoke",
                split="dev",
                cache_dir=cache_dir,
                output_dir=tdp / "lib_cmp",
                device="cpu",
            )
            self.assertEqual(len(lib_cmp["checkpoints"]), 2)
            self.assertEqual(lib_cmp["checkpoints"][1]["cache_stats"]["cache_hits"], 5)

            # 4. Single WAV quick check (--input-wav)
            single_wav = micro_dir / "audio" / "dev" / "dev_noisy_00_mix.wav"
            single_out = tdp / "single_out"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.runner",
                    "--profile",
                    "smoke",
                    "--input-wav",
                    str(single_wav),
                    "--checkpoint",
                    str(FROZEN_CKPT),
                    "--output-dir",
                    str(single_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            single_rpt = json.loads((single_out / "summary_report.json").read_text(encoding="utf-8"))
            validate_eval_report(single_rpt, require_full=False)
            self.assertEqual(single_rpt["n_samples"], 1)

    def test_optional_metric_ok_and_non_finite_paths(self) -> None:
        """Exercise optional pystoi/pesq/dnsmos ok, non-finite, and error branches via mocks."""
        from evaluation.metrics import (
            compute_optional_dnsmos,
            compute_optional_estoi,
            compute_optional_stoi,
            compute_optional_wb_pesq,
        )

        ref = np.ones(1600, dtype=np.float32) * 0.1
        est = np.ones(1600, dtype=np.float32) * 0.1

        fake_pystoi = types.SimpleNamespace(
            stoi=lambda r, e, sr, extended=False: 0.75 if extended else 0.85
        )
        fake_pesq = types.SimpleNamespace(pesq=lambda sr, r, e, mode: 2.34)
        fake_dnsmos = types.SimpleNamespace(
            score=lambda e, sr: {"SIG": 3.4, "BAK": 3.9, "OVRL": 3.1}
        )
        with mock.patch.dict(
            sys.modules,
            {"pystoi": fake_pystoi, "pesq": fake_pesq, "dnsmos": fake_dnsmos},
        ):
            self.assertEqual(compute_optional_stoi(ref, est), (0.85, None))
            self.assertEqual(compute_optional_estoi(ref, est), (0.75, None))
            self.assertEqual(compute_optional_wb_pesq(ref, est), (2.34, None))
            dm = compute_optional_dnsmos(est)
            self.assertEqual(dm["status"], "ok")
            self.assertFalse(dm["is_human_mos"])
            self.assertAlmostEqual(dm["sig"], 3.4)
            self.assertAlmostEqual(dm["bak"], 3.9)
            self.assertAlmostEqual(dm["ovrl"], 3.1)

        # Non-finite values must be rejected/skipped (never 0.0)
        nan_pystoi = types.SimpleNamespace(stoi=lambda r, e, sr, extended=False: float("nan"))
        nan_pesq = types.SimpleNamespace(pesq=lambda sr, r, e, mode: float("inf"))
        nan_dnsmos = types.SimpleNamespace(
            score=lambda e, sr: {"SIG": float("nan"), "BAK": 3.0, "OVRL": 3.0}
        )
        with mock.patch.dict(
            sys.modules,
            {"pystoi": nan_pystoi, "pesq": nan_pesq, "dnsmos": nan_dnsmos},
        ):
            self.assertEqual(compute_optional_stoi(ref, est), (None, "non_finite_stoi"))
            self.assertEqual(compute_optional_estoi(ref, est), (None, "non_finite_estoi"))
            self.assertEqual(compute_optional_wb_pesq(ref, est), (None, "non_finite_wb_pesq"))
            dm_nan = compute_optional_dnsmos(est)
            self.assertEqual(dm_nan["status"], "skipped")
            self.assertIsNone(dm_nan["sig"])

    def test_failure_tracking_and_paired_dir_mode(self) -> None:
        """Short/corrupt clips are recorded in failures (never 0.0) and paired-dir mode works."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            noisy_dir = tdp / "noisy"
            clean_dir = tdp / "clean"
            noisy_dir.mkdir()
            clean_dir.mkdir()

            # Valid 1.6 s pair
            t = np.arange(25600, dtype=np.float32) / float(SAMPLE_RATE)
            clean = (0.14 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            noisy = (clean + np.random.default_rng(11).normal(0.0, 0.03, len(t))).astype(np.float32)
            sf.write(noisy_dir / "good.wav", noisy, SAMPLE_RATE, subtype="PCM_16")
            sf.write(clean_dir / "good.wav", clean, SAMPLE_RATE, subtype="PCM_16")

            # Too-short clip (1000 samples < 6400 + 256) -> must be recorded as failure
            short = (0.1 * np.sin(np.linspace(0.0, 10.0, 1000))).astype(np.float32)
            sf.write(noisy_dir / "too_short.wav", short, SAMPLE_RATE, subtype="PCM_16")
            sf.write(clean_dir / "too_short.wav", short, SAMPLE_RATE, subtype="PCM_16")

            rpt = run_evaluation(
                noisy_dir=noisy_dir,
                clean_dir=clean_dir,
                checkpoint_path=FROZEN_CKPT,
                profile="smoke",
                output_dir=tdp / "out",
                device="cpu",
            )
            validate_eval_report(rpt, require_full=False)
            self.assertEqual(rpt["n_total"], 2)
            self.assertEqual(rpt["n_samples"], 1)
            self.assertEqual(rpt["n_failed"], 1)
            self.assertEqual(rpt["failures"][0]["id"], "too_short")
            self.assertIn("too short", rpt["failures"][0]["error"].lower())


if __name__ == "__main__":
    unittest.main()
