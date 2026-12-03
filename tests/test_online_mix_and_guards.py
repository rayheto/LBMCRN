"""Tests for online deterministic mixing and M1-M2 fail-closed/hygiene guards."""
from __future__ import annotations

import copy
import json
import math
import subprocess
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
    is_online_mix_manifest,
    synthesize_online_sample,
    validate_online_mix_manifest,
)
from evaluation.cache import EvalRowCache  # noqa: E402
from evaluation.metrics import IMPL_VERSION, PROTOCOL_VERSION  # noqa: E402
from evaluation.runner import run_evaluation  # noqa: E402
from training.dataset import PairedAudioDataset  # noqa: E402
from training.losses import (  # noqa: E402
    TRAIN_BURN_IN_SAMPLES,
    TRAIN_TAIL_EXCLUDE,
    compute_masked_loss,
)
from training.trainer import train  # noqa: E402


def _make_source_corpus(root: Path) -> tuple[Path, Path, Path]:
    """Create a compact 16 kHz mono speech/noise/RIR source tree with 6 entities per role."""
    sr = EXPECTED_SAMPLE_RATE
    speech_dir = root / "speech"
    noise_dir = root / "noise"
    rir_dir = root / "rir"

    # Short 1.5 s speech clips to test full 6.6 s assembly without zero-padding.
    n_sp = int(round(1.5 * sr))
    t_sp = np.arange(n_sp, dtype=np.float32) / float(sr)
    for i in range(6):
        spk = f"spk_{i:02d}"
        for j in range(2):
            f0 = 150.0 + 30.0 * i + 11.0 * j
            wav = (
                0.18 * np.sin(2.0 * np.pi * f0 * t_sp)
                + 0.05 * np.sin(2.0 * np.pi * 2.3 * f0 * t_sp)
            ).astype(np.float32)
            p = speech_dir / spk / f"{spk}_{j:02d}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, wav, sr, subtype="PCM_16")

    # Noise clips (2.0 s), including one with a silent leading half to test active-crop retry.
    n_no = int(round(2.0 * sr))
    for i in range(6):
        nid = f"noi_{i:02d}"
        rng = np.random.default_rng(1000 + i)
        wav = np.clip(rng.normal(0.0, 0.04, n_no), -0.4, 0.4).astype(np.float32)
        if i == 0:
            wav[: n_no // 2] = 0.0
        p = noise_dir / nid / f"{nid}_00.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, wav, sr, subtype="PCM_16")

    for i in range(6):
        rid = f"room_{i:02d}"
        ir = np.exp(-np.arange(400, dtype=np.float32) / float(50.0 + 20.0 * i))
        ir = (ir / float(np.max(np.abs(ir))) * 0.5).astype(np.float32)
        p = rir_dir / rid / f"{rid}_00.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, ir, sr, subtype="PCM_16")

    return speech_dir, noise_dir, rir_dir


def _online_train_cfg(
    *,
    seq_len: int = 105600,
    total_steps: int = 4,
    num_workers: int = 0,
) -> dict:
    return {
        "schema_version": "m2-train-config-v1",
        "mode": "scratch",
        "seed": 43,
        "deterministic": True,
        "seq_len": seq_len,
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
        "input_jitter_std": 0.0,
        "num_workers": num_workers,
        "use_amp": False,
        "eval_every": total_steps,
    }


class TestOnlineMixAndGuards(unittest.TestCase):
    def test_online_mix_determinism_leakage_verify_and_tiny_footprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            speech_dir, noise_dir, rir_dir = _make_source_corpus(tdp / "raw")
            out1 = tdp / "prep_a"
            out2 = tdp / "prep_b"

            m1, sha1 = import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                rir_dir=rir_dir,
                output_dir=out1,
                seed=43,
                mode="online-mix",
                segment_seconds=6.6,
                train_mixes=1000,
                dev_mixes=16,
                test_mixes=16,
            )
            m2, sha2 = import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                rir_dir=rir_dir,
                output_dir=out2,
                seed=43,
                mode="online-mix",
                segment_seconds=6.6,
                train_mixes=1000,
                dev_mixes=16,
                test_mixes=16,
            )

            self.assertTrue(is_online_mix_manifest(m1))
            self.assertEqual(sha1, sha2)
            self.assertEqual(
                (out1 / "frozen_splits.json").read_bytes(),
                (out2 / "frozen_splits.json").read_bytes(),
            )
            self.assertEqual(
                (out1 / "dev_manifest.json").read_bytes(),
                (out2 / "dev_manifest.json").read_bytes(),
            )
            self.assertEqual(
                (out1 / "test_manifest.json").read_bytes(),
                (out2 / "test_manifest.json").read_bytes(),
            )

            # Tiny footprint: zero materialized WAVs created inside output_dir
            materialized_wavs = [
                p for p in out1.iterdir() if p.is_file() and p.suffix.lower() in (".wav", ".flac")
            ]
            self.assertEqual(materialized_wavs, [])
            self.assertFalse((out1 / "audio").exists())
            self.assertLess((out1 / "frozen_splits.json").stat().st_size, 64 * 1024)

            # CLI verify passes
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data.prepare",
                    "verify",
                    "--manifest",
                    str(out1 / "frozen_splits.json"),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            verify_out = json.loads(proc.stdout)
            self.assertEqual(verify_out["status"], "ok")
            self.assertEqual(verify_out["mix_mode"], "online_deterministic")
            self.assertEqual(verify_out["counts"], {"train": 1000, "dev": 16, "test": 16})

            # Cross-split leakage must be rejected by validate_online_mix_manifest
            leaked = copy.deepcopy(m1)
            leaked["source_pools"]["dev"]["speech"].append(
                copy.deepcopy(leaked["source_pools"]["train"]["speech"][0])
            )
            with self.assertRaisesRegex(ValueError, "Data leakage detected"):
                validate_online_mix_manifest(leaked, base_dir=out1)

    def test_online_6p6s_full_active_duration_and_pause_onset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            speech_dir, noise_dir, _ = _make_source_corpus(tdp / "raw")
            out = tdp / "prep"

            manifest, _ = import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                output_dir=out,
                seed=43,
                mode="online-mix",
                segment_seconds=6.6,
                pause_prefix_seconds=3.2,
                train_mixes=32,
                dev_mixes=8,
                test_mixes=8,
            )

            expected_len = int(round(6.6 * EXPECTED_SAMPLE_RATE))
            self.assertEqual(expected_len, 105600)

            seen_scenarios: set[str] = set()
            for idx in range(len(REQUIRED_SCENARIOS)):
                s1 = synthesize_online_sample(manifest, out, "train", idx)
                s2 = synthesize_online_sample(manifest, out, "train", idx)
                self.assertEqual(s1["id"], s2["id"])
                self.assertEqual(s1["scenario"], s2["scenario"])
                np.testing.assert_array_equal(s1["mix"], s2["mix"])
                np.testing.assert_array_equal(s1["clean"], s2["clean"])

                mix = s1["mix"]
                clean = s1["clean"]
                self.assertEqual(mix.shape, (expected_len,))
                self.assertEqual(clean.shape, (expected_len,))
                self.assertLess(float(np.max(np.abs(mix))), 0.999)
                self.assertLess(float(np.max(np.abs(clean))), 0.999)

                scen = s1["scenario"]
                seen_scenarios.add(scen)
                if scen in ("noisy", "reverb", "clean"):
                    # Tail half (3.3 s..6.6 s) must have active speech, not zero-padding!
                    tail_rms = float(np.sqrt(np.mean(clean[expected_len // 2 :] ** 2)))
                    self.assertGreater(tail_rms, 1e-3, f"Zero-padded tail in {scen}")
                elif scen == "noise_only":
                    self.assertEqual(float(np.max(np.abs(clean))), 0.0)
                    tail_mix_rms = float(np.sqrt(np.mean(mix[expected_len // 2 :] ** 2)))
                    self.assertGreater(tail_mix_rms, 1e-4)
                elif scen == "pause_onset":
                    prefix_n = int(round(3.2 * EXPECTED_SAMPLE_RATE))
                    self.assertGreater(s1["pause_prefix_seconds"], 3.0)
                    # Leading 3.2 s clean speech is strictly silent
                    self.assertLess(float(np.max(np.abs(clean[:prefix_n]))), 1e-6)
                    # Active speech fills the remaining 3.4 s
                    tail_clean_rms = float(np.sqrt(np.mean(clean[prefix_n:] ** 2)))
                    self.assertGreater(tail_clean_rms, 1e-3)
                    # Leading noise region is non-silent
                    prefix_mix_rms = float(np.sqrt(np.mean(mix[:prefix_n] ** 2)))
                    self.assertGreater(prefix_mix_rms, 1e-4)

            self.assertEqual(seen_scenarios, set(REQUIRED_SCENARIOS))

    def test_online_mix_cross_process_resume_parity_num_workers_0_and_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            speech_dir, noise_dir, _ = _make_source_corpus(tdp / "raw")
            data_dir = tdp / "prep_online"
            import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                output_dir=data_dir,
                seed=43,
                mode="online-mix",
                segment_seconds=3.6,
                pause_prefix_seconds=3.2,
                train_mixes=32,
                dev_mixes=6,
                test_mixes=6,
            )

            seq_len = int(round(3.6 * EXPECTED_SAMPLE_RATE))
            weight_shas: dict[int, str] = {}
            for nw in (0, 2):
                cfg_n4 = _online_train_cfg(seq_len=seq_len, total_steps=4, num_workers=nw)
                cfg_k2 = _online_train_cfg(seq_len=seq_len, total_steps=2, num_workers=nw)
                cfg_path = tdp / f"cfg_nw{nw}.json"
                cfg_path.write_text(json.dumps(cfg_n4, indent=2), encoding="utf-8")

                cont_dir = tdp / f"cont_nw{nw}"
                cont = train(cfg_n4, data_dir=data_dir, output_dir=cont_dir, device="cpu")
                self.assertGreater(cont["param_delta"], 1e-5)

                k2_dir = tdp / f"k2_nw{nw}"
                train(cfg_k2, data_dir=data_dir, output_dir=k2_dir, device="cpu")

                res_dir = tdp / f"res_nw{nw}"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "training.trainer",
                        "--config",
                        str(cfg_path),
                        "--data-dir",
                        str(data_dir),
                        "--output-dir",
                        str(res_dir),
                        "--mode",
                        "resume",
                        "--resume",
                        str(k2_dir / "last.pt"),
                        "--total-steps",
                        "4",
                        "--num-workers",
                        str(nw),
                        "--device",
                        "cpu",
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                res = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(cont["weight_sha256"], res["weight_sha256"])
                self.assertEqual(cont["sampler_cursor"], res["sampler_cursor"])
                for a, b in zip(cont["step_logs"], res["step_logs"]):
                    self.assertEqual(a["sample_ids"], b["sample_ids"])
                    self.assertTrue(math.isclose(a["loss"], b["loss"], rel_tol=0.0, abs_tol=1e-6))
                weight_shas[nw] = cont["weight_sha256"]

            # num_workers=0 and num_workers=2 must also match bit-for-bit!
            self.assertEqual(weight_shas[0], weight_shas[2])

    def test_eval_runner_on_online_mix_manifest_and_checkpoint_cache_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            speech_dir, noise_dir, _ = _make_source_corpus(tdp / "raw")
            data_dir = tdp / "prep_online"
            import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                output_dir=data_dir,
                seed=43,
                mode="online-mix",
                segment_seconds=3.6,
                pause_prefix_seconds=3.2,
                train_mixes=16,
                dev_mixes=5,
                test_mixes=5,
            )

            # Produce a real trained checkpoint to test against release checkpoint
            seq_len = int(round(3.6 * EXPECTED_SAMPLE_RATE))
            run_dir = tdp / "run"
            train(
                _online_train_cfg(seq_len=seq_len, total_steps=2, num_workers=0),
                data_dir=data_dir,
                output_dir=run_dir,
                device="cpu",
            )
            ckpt_a = run_dir / "last.pt"
            ckpt_b = REPO_ROOT / "checkpoints" / "lbmcrn-v1.0.pt"
            cache_dir = tdp / "eval_cache"
            cache = EvalRowCache(
                cache_dir, protocol_version=PROTOCOL_VERSION, impl_version=IMPL_VERSION
            )

            # 1st run: all misses on frozen_splits.json
            r1 = run_evaluation(
                checkpoint_path=ckpt_a,
                profile="quick",
                manifest_path=data_dir / "frozen_splits.json",
                split="dev",
                split_role="dev",
                cache=cache,
                output_dir=tdp / "eval_1",
            )
            self.assertEqual(r1["n_samples"], 5)
            self.assertEqual(r1["n_failed"], 0)
            self.assertEqual(r1["cache_stats"]["cache_misses"], 5)
            self.assertEqual(r1["cache_stats"]["cache_hits"], 0)

            # 2nd run: dev_manifest.json with same checkpoint -> all cache hits!
            r2 = run_evaluation(
                checkpoint_path=ckpt_a,
                profile="quick",
                manifest_path=data_dir / "dev_manifest.json",
                split="dev",
                split_role="dev",
                cache=cache,
                output_dir=tdp / "eval_2",
            )
            self.assertEqual(r2["cache_stats"]["cache_hits"], 5)
            self.assertEqual(r2["cache_stats"]["cache_misses"], 0)
            self.assertEqual(r1["si_sdr_db"], r2["si_sdr_db"])

            # 3rd run: switch checkpoint -> all cache misses!
            r3 = run_evaluation(
                checkpoint_path=ckpt_b,
                profile="quick",
                manifest_path=data_dir / "frozen_splits.json",
                split="dev",
                split_role="dev",
                cache=cache,
                output_dir=tdp / "eval_3",
            )
            self.assertEqual(r3["cache_stats"]["cache_misses"], 5)
            self.assertEqual(r3["cache_stats"]["cache_hits"], 0)

    def test_fail_closed_seq_len_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            micro_dir = tdp / "micro"
            build_deterministic_micro_package(micro_dir, seed=43)

            # 1.5 s clips with 0.8 s seq_len (configs/smoke.json) -> allowed
            ds_ok = PairedAudioDataset(micro_dir, split="train", seq_len=12800)
            self.assertEqual(len(ds_ok), 5)

            # 1.5 s clips with 6.6 s seq_len (77.3% zero-padding) -> fail closed
            with self.assertRaisesRegex(ValueError, "Segment length mismatch"):
                PairedAudioDataset(micro_dir, split="train", seq_len=105600)

            # Online-mix 4.0 s segments with 6.6 s seq_len (39.4% zero-padding) -> fail closed
            speech_dir, noise_dir, _ = _make_source_corpus(tdp / "raw")
            online_dir = tdp / "online_4s"
            import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                output_dir=online_dir,
                seed=43,
                mode="online-mix",
                segment_seconds=4.0,
                train_mixes=8,
                dev_mixes=4,
                test_mixes=4,
            )
            with self.assertRaisesRegex(ValueError, "Segment length mismatch"):
                PairedAudioDataset(online_dir, split="train", seq_len=105600)

    def test_low_snr_zero_target_crop_not_counted(self) -> None:
        torch.manual_seed(0)
        pred = torch.randn(2, 12800, requires_grad=True)
        # Item 0 has all-zero clean target (e.g. pause_onset silence crop); item 1 has speech
        target = torch.zeros(2, 12800)
        target[1] = 0.1 * torch.randn(12800)

        # Both have low SNR metadata (< 6 dB), but only item 1 has non-trivial clean speech RMS
        loss, active = compute_masked_loss(pred, target, [2.0, 2.0])
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(active["total_units"], 2)
        self.assertEqual(active["low_snr_active_units"], 1)

        # All-zero targets across entire batch -> low_snr_active_units MUST be 0
        all_zero_target = torch.zeros(2, 12800)
        _, active_zero = compute_masked_loss(pred, all_zero_target, [1.5, 3.0])
        self.assertEqual(active_zero["low_snr_active_units"], 0)

    def test_prepare_cli_config_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            speech_dir, noise_dir, _ = _make_source_corpus(tdp / "raw")
            out_cfg = tdp / "out_from_cfg"
            out_override = tdp / "out_from_cli_override"
            cfg_path = tdp / "prep_cfg.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "speech_dir": str(speech_dir),
                        "noise_dir": str(noise_dir),
                        "output_dir": str(out_cfg),
                        "mode": "online-mix",
                        "seed": 99,
                        "audio_origin": "public_natural_speech",
                        "pause_prefix_seconds": 3.5,
                        "segment_seconds": 5.0,
                        "train_mixes": 12,
                        "dev_mixes": 6,
                        "test_mixes": 6,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Omitted CLI flags must inherit --config values (NOT argparse defaults!)
            subprocess.run(
                [sys.executable, "-m", "data.prepare", "import-local", "--config", str(cfg_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            m_cfg = json.loads((out_cfg / "frozen_splits.json").read_text(encoding="utf-8"))
            self.assertEqual(m_cfg["mix_mode"], "online_deterministic")
            self.assertEqual(m_cfg["seed"], 99)
            self.assertEqual(m_cfg["online_mix_spec"]["pause_prefix_seconds"], 3.5)
            self.assertEqual(m_cfg["online_mix_spec"]["segment_seconds"], 5.0)
            self.assertEqual(m_cfg["online_mix_spec"]["split_num_mixes"]["train"], 12)

            # Explicit CLI flags must override --config values
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data.prepare",
                    "import-local",
                    "--config",
                    str(cfg_path),
                    "--output-dir",
                    str(out_override),
                    "--seed",
                    "77",
                    "--pause-prefix-seconds",
                    "3.3",
                    "--segment-seconds",
                    "6.6",
                    "--train-mixes",
                    "20",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            m_ov = json.loads((out_override / "frozen_splits.json").read_text(encoding="utf-8"))
            self.assertEqual(m_ov["seed"], 77)
            self.assertEqual(m_ov["online_mix_spec"]["pause_prefix_seconds"], 3.3)
            self.assertEqual(m_ov["online_mix_spec"]["segment_seconds"], 6.6)
            self.assertEqual(m_ov["online_mix_spec"]["split_num_mixes"]["train"], 20)


if __name__ == "__main__":
    unittest.main()
