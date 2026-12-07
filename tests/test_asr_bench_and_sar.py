"""Tests for BSSEval SAR decomposition and the bilingual ASR benchmark harness."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.metrics import (  # noqa: E402
    SAMPLE_RATE,
    compute_orthogonal_decomposition,
)
from evaluation.asr_bench import (  # noqa: E402
    SCHEMA_VERSION,
    BaseEnhancer,
    MockEnhancer,
    normalize_chinese,
    normalize_english,
    paired_bootstrap_delta,
    run_benchmark,
    score_transcript,
    snr_bucket,
)


def _energy(signal: np.ndarray) -> float:
    return float(np.dot(signal, signal))


def _db(numerator: float, denominator: float) -> float | None:
    if numerator <= 0.0 or denominator <= 0.0:
        return None
    return float(10.0 * math.log10(numerator / denominator))


def _dense_projection(estimate: np.ndarray, references: list[np.ndarray], filter_length: int) -> np.ndarray:
    """Explicit zero-padded causal FIR least-squares projection (test oracle)."""
    samples = estimate.shape[0]
    padded = samples + filter_length - 1
    columns: list[np.ndarray] = []
    for reference in references:
        for delay in range(filter_length):
            column = np.zeros(padded, dtype=np.float64)
            column[delay : delay + samples] = reference
            columns.append(column)
    basis = np.stack(columns, axis=1)
    target = np.zeros(padded, dtype=np.float64)
    target[:samples] = estimate
    taps, _residuals, _rank, _singular = np.linalg.lstsq(basis, target, rcond=None)
    return (basis @ taps)[:samples]


def _dense_decomposition(
    estimate: np.ndarray,
    clean: np.ndarray,
    interference: np.ndarray | None,
    noise: np.ndarray | None,
    filter_length: int,
) -> dict[str, float | None]:
    has_interference = interference is not None and _energy(interference) > 0.0
    has_noise = noise is not None and _energy(noise) > 0.0

    target = _dense_projection(estimate, [clean], filter_length)
    response = estimate - target
    sdr_db = _db(_energy(target), _energy(response))

    if has_interference:
        target_plus_interference = _dense_projection(estimate, [clean, interference], filter_length)
        interference_component = target_plus_interference - target
        sir_db = _db(_energy(target), _energy(interference_component))
    else:
        target_plus_interference = target
        interference_component = np.zeros_like(target)
        sir_db = None

    if has_noise:
        references = [clean]
        if has_interference:
            references.append(interference)
        references.append(noise)
        projected_all = _dense_projection(estimate, references, filter_length)
        noise_component = projected_all - target_plus_interference
        artifact = estimate - projected_all
        snr_db = _db(_energy(target_plus_interference), _energy(noise_component))
        sar_db = _db(_energy(projected_all), _energy(artifact))
    else:
        artifact = estimate - target_plus_interference
        snr_db = None
        sar_db = _db(_energy(target_plus_interference), _energy(artifact))

    return {"sdr_db": sdr_db, "sir_db": sir_db, "snr_db": snr_db, "sar_db": sar_db}


class _DryHalfEnhancer(BaseEnhancer):
    """Non-observation-adding enhancer used to check the offline output-addition fallback."""

    name = "dry-half"

    def enhance(self, noisy: np.ndarray, *, sample_rate: int = SAMPLE_RATE, observation_adding: float | None = None) -> np.ndarray:
        return 0.5 * np.asarray(noisy, dtype=np.float64)


class TestBSSEvalDecomposition(unittest.TestCase):
    def test_matches_explicit_dense_projection(self) -> None:
        rng = np.random.default_rng(2024)
        for filter_length in (1, 2, 16):
            samples = 48
            estimate = rng.normal(size=samples)
            clean = rng.normal(size=samples)
            interference = rng.normal(size=samples)
            noise = rng.normal(size=samples)
            scenarios = [
                ({}, None, None),
                ({"noise_ref": noise}, None, noise),
                ({"interf_ref": interference}, interference, None),
                ({"noise_ref": noise, "interf_ref": interference}, interference, noise),
            ]
            for kwargs, use_interference, use_noise in scenarios:
                with self.subTest(filter_length=filter_length, kwargs=tuple(sorted(kwargs))):
                    fast = compute_orthogonal_decomposition(
                        estimate,
                        clean,
                        filter_length=filter_length,
                        eps=0.0,
                        **kwargs,
                    )
                    dense = _dense_decomposition(
                        estimate,
                        clean,
                        use_interference,
                        use_noise,
                        filter_length,
                    )
                    for metric in ("sdr_db", "sir_db", "snr_db", "sar_db"):
                        expected = dense[metric]
                        actual = fast[metric]
                        if expected is None:
                            self.assertIsNone(actual, f"{metric} should be None")
                        else:
                            self.assertIsNotNone(actual, f"{metric} should not be None")
                            self.assertAlmostEqual(actual, expected, delta=1e-8, msg=metric)

    def test_filter_length_512_is_fast_on_six_seconds(self) -> None:
        rng = np.random.default_rng(7)
        samples = 6 * SAMPLE_RATE
        time_axis = np.arange(samples, dtype=np.float64) / SAMPLE_RATE
        clean = 0.2 * np.sin(2.0 * np.pi * 180.0 * time_axis)
        noise = 0.02 * rng.normal(size=samples)
        estimate = clean + noise + 0.001 * rng.normal(size=samples)

        started = time.perf_counter()
        result = compute_orthogonal_decomposition(
            estimate,
            clean,
            noise_ref=noise,
            filter_length=512,
        )
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0, f"filter_length=512 took {elapsed:.3f}s")
        self.assertIsNone(result["sir_db"])
        for metric in ("sdr_db", "snr_db", "sar_db"):
            self.assertIsNotNone(result[metric])
            self.assertTrue(math.isfinite(float(result[metric])))

    def test_analytical_orthogonal_components(self) -> None:
        rng = np.random.default_rng(99)
        basis, _ = np.linalg.qr(rng.normal(size=(64, 4)))
        clean = 0.5 * basis[:, 0]
        interference = 0.2 * basis[:, 1]
        noise = 0.1 * basis[:, 2]
        artifact = 0.03 * basis[:, 3]

        estimate = clean + 0.7 * interference + 2.0 * noise + 3.0 * artifact
        result = compute_orthogonal_decomposition(
            estimate,
            clean,
            noise_ref=noise,
            interf_ref=interference,
            filter_length=1,
        )
        target = clean
        interference_target = 0.7 * interference
        noise_target = 2.0 * noise
        artifact_target = 3.0 * artifact
        expected = {
            "sdr_db": _db(
                _energy(target),
                _energy(interference_target + noise_target + artifact_target),
            ),
            "sir_db": _db(_energy(target), _energy(interference_target)),
            "snr_db": _db(_energy(target + interference_target), _energy(noise_target)),
            "sar_db": _db(
                _energy(target + interference_target + noise_target),
                _energy(artifact_target),
            ),
        }
        for metric, value in expected.items():
            self.assertIsNotNone(value)
            self.assertAlmostEqual(float(result[metric]), float(value), delta=1e-8, msg=metric)

    def test_output_addition_strictly_increases_sar(self) -> None:
        """Paper 1 Proposition 1: output addition raises SAR when <s_hat, y> > 0."""
        rng = np.random.default_rng(1234)
        basis, _ = np.linalg.qr(rng.normal(size=(96, 3)))
        clean = 0.4 * basis[:, 0]
        noise = 0.08 * basis[:, 1]
        artifact = 0.02 * basis[:, 2]
        estimate = clean + artifact
        noisy = clean + noise
        self.assertGreater(float(np.dot(estimate, noisy)), 0.0)

        sar_before = compute_orthogonal_decomposition(
            estimate,
            clean,
            noise_ref=noise,
            filter_length=1,
        )["sar_db"]
        self.assertIsNotNone(sar_before)
        for omega in (0.25, 0.5, 0.75):
            # Eq. (17): omega weights the observed signal, not the estimate.
            mixed = (1.0 - omega) * estimate + omega * noisy
            sar_after = compute_orthogonal_decomposition(
                mixed,
                clean,
                noise_ref=noise,
                filter_length=1,
            )["sar_db"]
            self.assertIsNotNone(sar_after)
            self.assertGreater(float(sar_after), float(sar_before), msg=f"omega={omega}")
        # omega == 0 is the boundary: observation adding is a no-op, SAR is unchanged.
        boundary = compute_orthogonal_decomposition(
            estimate,
            clean,
            noise_ref=noise,
            filter_length=1,
        )["sar_db"]
        self.assertAlmostEqual(float(boundary), float(sar_before), delta=1e-12)

    def test_edge_cases_return_no_nan(self) -> None:
        rng = np.random.default_rng(5)
        samples = 128
        clean = rng.normal(size=samples)
        noise = rng.normal(size=samples)
        interference = rng.normal(size=samples)
        estimate = clean + noise

        noise_only = compute_orthogonal_decomposition(estimate, np.zeros(samples), noise_ref=noise)
        self.assertEqual(noise_only, {"sdr_db": None, "sir_db": None, "snr_db": None, "sar_db": None})

        clean_only = compute_orthogonal_decomposition(estimate, clean, filter_length=8)
        self.assertIsNotNone(clean_only["sdr_db"])
        self.assertIsNotNone(clean_only["sar_db"])
        self.assertAlmostEqual(clean_only["sdr_db"], clean_only["sar_db"], delta=1e-12)
        self.assertIsNone(clean_only["snr_db"])
        self.assertIsNone(clean_only["sir_db"])

        zero_noise = compute_orthogonal_decomposition(
            estimate, clean, noise_ref=np.zeros(samples), filter_length=8
        )
        self.assertIsNone(zero_noise["sir_db"])
        self.assertIsNone(zero_noise["snr_db"])
        self.assertIsNotNone(zero_noise["sdr_db"])

        noise_case = compute_orthogonal_decomposition(estimate, clean, noise_ref=noise, filter_length=8)
        self.assertIsNone(noise_case["sir_db"])
        self.assertIsNotNone(noise_case["snr_db"])
        self.assertIsNotNone(noise_case["sar_db"])

        full_case = compute_orthogonal_decomposition(
            estimate,
            clean,
            noise_ref=noise,
            interf_ref=interference,
            filter_length=8,
        )
        for metric in ("sdr_db", "sir_db", "snr_db", "sar_db"):
            self.assertIsNotNone(full_case[metric], metric)
            self.assertFalse(math.isnan(float(full_case[metric])), metric)

        zero_interference = compute_orthogonal_decomposition(
            estimate,
            clean,
            noise_ref=noise,
            interf_ref=np.zeros(samples),
            filter_length=8,
        )
        self.assertIsNone(zero_interference["sir_db"])

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            compute_orthogonal_decomposition(np.zeros((2, 2)), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            compute_orthogonal_decomposition(np.zeros(0), np.zeros(0))
        with self.assertRaises(ValueError):
            compute_orthogonal_decomposition(np.zeros(8), np.zeros(8), filter_length=0)
        with self.assertRaises(ValueError):
            compute_orthogonal_decomposition(np.zeros(8), np.zeros(4))


class TestTextScoring(unittest.TestCase):
    def test_english_normalization_and_exact_counts(self) -> None:
        self.assertEqual(normalize_english("Hello, WORLD!  It's fine."), ["hello", "world", "its", "fine"])
        identical = score_transcript("en", "The quick, brown fox!", "the QUICK brown fox")
        self.assertEqual(identical["wer"], 0.0)
        self.assertEqual(identical["ref_words"], 4)

        substitution = score_transcript("en", "a b c d", "a x c d")
        self.assertEqual((substitution["substitutions"], substitution["deletions"], substitution["insertions"]), (1, 0, 0))
        self.assertEqual(substitution["wer"], 0.25)

        deletion = score_transcript("en", "a b c d", "a c d")
        self.assertEqual((deletion["substitutions"], deletion["deletions"], deletion["insertions"]), (0, 1, 0))
        self.assertEqual(deletion["wer"], 0.25)

        insertion = score_transcript("en", "a b c d", "a b x c d")
        self.assertEqual((insertion["substitutions"], insertion["deletions"], insertion["insertions"]), (0, 0, 1))
        self.assertEqual(insertion["wer"], 0.25)

        empty_hypothesis = score_transcript("en", "a b", "")
        self.assertEqual((empty_hypothesis["deletions"], empty_hypothesis["ref_words"]), (2, 2))
        self.assertEqual(empty_hypothesis["wer"], 1.0)

        punctuation = score_transcript("en", "hello---world", "HELLO WORLD!")
        self.assertEqual(punctuation["wer"], 2.0)
        self.assertEqual(normalize_english("hello---world"), ["helloworld"])
        self.assertEqual(score_transcript("en", "hello---world", "helloworld!")["wer"], 0.0)

    def test_chinese_normalization_and_exact_counts(self) -> None:
        self.assertEqual(normalize_chinese("你好，世界 2024！AI2024版"), ["你", "好", "世", "界", "2024", "ai2024", "版"])
        identical = score_transcript("zh", "你好，世界！", "你好世界")
        self.assertEqual(identical["cer"], 0.0)
        self.assertEqual(identical["ref_chars"], 4)

        deletion = score_transcript("zh", "今天天气很好", "今天天气")
        self.assertEqual((deletion["substitutions"], deletion["deletions"], deletion["insertions"]), (0, 2, 0))
        self.assertEqual(deletion["ref_chars"], 6)
        self.assertAlmostEqual(float(deletion["cer"]), 2.0 / 6.0, delta=1e-12)

        mixed = score_transcript("zh", "AI2024版很好", "ai2024版本很好")
        self.assertEqual(mixed["insertions"], 1)
        self.assertEqual(mixed["ref_chars"], 4)
        self.assertEqual(mixed["cer"], 0.25)

        ascii_boundary = score_transcript("zh", "abc def", "abcdef")
        self.assertEqual(ascii_boundary["substitutions"], 1)
        self.assertEqual(ascii_boundary["deletions"], 1)
        self.assertEqual(ascii_boundary["cer"], 1.0)


class TestBootstrap(unittest.TestCase):
    def test_identical_candidate_and_baseline(self) -> None:
        result = paired_bootstrap_delta([1, 2, 3], [10, 10, 10], [1, 2, 3], [10, 10, 10], n_resamples=200, seed=1)
        self.assertEqual(result["delta"], 0.0)
        self.assertEqual(result["p_value"], 1.0)
        self.assertEqual(result["ci95_low"], 0.0)
        self.assertEqual(result["ci95_high"], 0.0)

    def test_significant_improvement_and_determinism(self) -> None:
        errors = [1, 1, 1, 1, 1, 1, 1, 1]
        baseline = [2, 2, 2, 2, 2, 2, 2, 2]
        tokens = [10] * 8
        first = paired_bootstrap_delta(errors, tokens, baseline, tokens, n_resamples=500, seed=17)
        second = paired_bootstrap_delta(errors, tokens, baseline, tokens, n_resamples=500, seed=17)
        self.assertEqual(first, second)
        self.assertAlmostEqual(float(first["delta"]), -0.1, delta=1e-12)
        self.assertLess(float(first["p_value"]), 0.05)
        self.assertLess(float(first["ci95_high"]), 0.0)

    def test_insufficient_samples_and_validation(self) -> None:
        single = paired_bootstrap_delta([1], [10], [2], [10], n_resamples=100)
        self.assertIsNone(single["p_value"])
        self.assertIsNone(single["ci95_low"])
        with self.assertRaises(ValueError):
            paired_bootstrap_delta([1, 2], [10], [1, 2], [10, 10])
        self.assertEqual(snr_bucket(12.3), "10-15dB")
        self.assertEqual(snr_bucket(-0.1), "<0dB")
        self.assertEqual(snr_bucket(None), "unknown")


class TestObservationAddingEnhancers(unittest.TestCase):
    def test_raw_reference_skips_enhancement_and_oa_fallback_is_equivalent(self) -> None:
        rng = np.random.default_rng(3)
        noisy = 0.1 * rng.normal(size=256)
        mock = MockEnhancer()
        raw = mock.apply(noisy, 1.0)
        np.testing.assert_array_equal(raw, noisy)
        self.assertEqual(mock.dry_calls, 0)
        self.assertEqual(mock.oa_calls, 0)

        pure = mock.apply(noisy, 0.0)
        self.assertTrue(np.allclose(pure, 0.5 * noisy, atol=1e-15))
        self.assertEqual(mock.dry_calls, 1)
        self.assertEqual(mock.oa_calls, 0)

        mixed = mock.apply(noisy, 0.7)
        fallback = _DryHalfEnhancer().apply(noisy, 0.7)
        self.assertTrue(np.allclose(mixed, fallback, atol=1e-15))
        self.assertEqual(mock.oa_calls, 1)

        with self.assertRaises(ValueError):
            mock.apply(noisy, 1.5)


class TestASRBenchCLI(unittest.TestCase):
    @staticmethod
    def _write_case(root: Path, item_id: str, language: str) -> dict[str, object]:
        samples = 16000
        time_axis = np.arange(samples, dtype=np.float64) / SAMPLE_RATE
        clean = 0.15 * np.sin(2.0 * np.pi * 220.0 * time_axis)
        noise = 0.02 * np.random.default_rng(sum(ord(char) for char in item_id)).normal(size=samples)
        noisy = clean + noise
        clean_path = root / f"{item_id}_clean.wav"
        noise_path = root / f"{item_id}_noise.wav"
        noisy_path = root / f"{item_id}_noisy.wav"
        sf.write(clean_path, clean, SAMPLE_RATE, subtype="PCM_16")
        sf.write(noise_path, noise, SAMPLE_RATE, subtype="PCM_16")
        sf.write(noisy_path, noisy, SAMPLE_RATE, subtype="PCM_16")
        return {
            "id": item_id,
            "language": language,
            "noisy_path": noisy_path.name,
            "clean_path": clean_path.name,
            "noise_path": noise_path.name,
            "reference_text": (
                "the quick brown fox jumps over the lazy dog"
                if language == "en"
                else "今天天气很好我们一起去公园散步"
            ),
            "snr_db": 8.0 if language == "en" else 4.0,
            "noise_type": "white",
            "reverb": language == "zh",
            "is_clean_control": False,
        }

    def test_end_to_end_with_mock_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = [
                self._write_case(root, "en1", "en"),
                self._write_case(root, "en2", "en"),
                self._write_case(root, "zh1", "zh"),
            ]
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            json_out = root / "report.json"
            markdown_out = root / "report.md"
            command = [
                sys.executable,
                "-m",
                "evaluation.asr_bench",
                "--manifest",
                str(manifest),
                "--engine",
                "mock",
                "--observation-adding",
                "0.0",
                "0.5",
                "1.0",
                "--enhancer",
                "mock",
                "--n-resamples",
                "50",
                "--output",
                str(json_out),
                "--markdown",
                str(markdown_out),
            ]
            completed = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=180,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(json_out.is_file())
            self.assertTrue(markdown_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], SCHEMA_VERSION)
            self.assertEqual(report["engines"], ["mock"])
            self.assertEqual(report["observation_adding_values"], [0.0, 0.5, 1.0])
            self.assertEqual(len(report["records"]), 3 * 3)
            self.assertTrue(report["groups"])

            group_metrics = {group["language"] for group in report["groups"]}
            self.assertEqual(group_metrics, {"en", "zh"})
            for group in report["groups"]:
                key = "wer" if group["language"] == "en" else "cer"
                self.assertIn(key, group)
                self.assertIn("werr_vs_noisy" if group["language"] == "en" else "cerr_vs_noisy", group)
                for acoustic in ("si_sdr_db", "si_sdri_db", "sdr_db", "snr_db", "sar_db"):
                    self.assertIn(acoustic, group)

            record = next(rec for rec in report["records"] if rec["observation_adding"] == 1.0)
            self.assertIsNotNone(record["acoustic"]["si_sdr_db"])
            self.assertIsNotNone(record["acoustic"]["sdr_db"])
            self.assertIsNone(record["acoustic"]["sir_db"])

            markdown = markdown_out.read_text(encoding="utf-8")
            self.assertIn("# Bilingual ASR Benchmark Report", markdown)
            self.assertIn("| engine | lang | observation_adding |", markdown)

    def test_observation_adding_requires_raw_noisy_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            row = self._write_case(root, "en1", "en")
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            command = [
                sys.executable,
                "-m",
                "evaluation.asr_bench",
                "--manifest",
                str(manifest),
                "--engine",
                "mock",
                "--observation-adding",
                "0.0",
                "0.5",
            ]
            completed = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("must include 1.0", completed.stderr + completed.stdout)

    def test_run_benchmark_accepts_clean_controls_without_references(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            row = self._write_case(root, "en1", "en")
            row.pop("clean_path")
            row.pop("noise_path")
            row["is_clean_control"] = True
            row["snr_db"] = None
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            report = run_benchmark(
                manifest,
                engines=["mock"],
                observation_addings=[0.0, 1.0],
                enhancer="mock",
                n_resamples=10,
            )
            self.assertEqual(len(report["records"]), 2)
            self.assertTrue(all(rec["acoustic"]["si_sdr_db"] is None for rec in report["records"]))
            self.assertEqual({group["snr_bucket"] for group in report["groups"]}, {"unknown"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()