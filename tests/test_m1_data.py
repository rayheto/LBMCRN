"""Comprehensive M1 data registry, hygiene, anti-leakage, determinism, and download tests."""
from __future__ import annotations

import copy
import hashlib
import http.server
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.prepare import (  # noqa: E402
    EXPECTED_SAMPLE_RATE,
    REQUIRED_SCENARIOS,
    FrozenSplitWriter,
    build_deterministic_micro_package,
    download_and_verify,
    import_local_dataset,
    load_exclusion_list,
    validate_audio_clip,
    validate_splits_and_exclusion,
)
from data.registry import (  # noqa: E402
    B4_EFF_SUPERVISION_HOURS,
    B4_READIN_HOURS,
    HISTORICAL_EXCLUSION_SHA256,
    build_data_volume_report,
    get_dataset,
    list_datasets,
    load_registry,
    validate_data_volume_report,
    validate_registry,
)


def _write_tone_wav(
    path: Path,
    freq_hz: float,
    *,
    duration_s: float = 1.6,
    sr: int = EXPECTED_SAMPLE_RATE,
    amplitude: float = 0.18,
    phase: float = 0.0,
) -> Path:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wav = (amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, sr, subtype="PCM_16")
    return path


def _write_noise_wav(
    path: Path,
    seed: int,
    *,
    duration_s: float = 1.6,
    sr: int = EXPECTED_SAMPLE_RATE,
    std: float = 0.04,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sr))
    wav = np.clip(rng.normal(0.0, std, n), -0.4, 0.4).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, sr, subtype="PCM_16")
    return path


def _write_rir_wav(
    path: Path,
    decay: float,
    *,
    length: int = 400,
    sr: int = EXPECTED_SAMPLE_RATE,
) -> Path:
    ir = np.exp(-np.arange(length, dtype=np.float32) / float(decay))
    ir = (ir / float(np.max(np.abs(ir))) * 0.5).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, ir, sr, subtype="PCM_16")
    return path


class _RangeHTTPHandler(http.server.BaseHTTPRequestHandler):
    payload: bytes = b""

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/archive.bin":
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s = rng.split("=", 1)[1].split("-", 1)[0]
            start = int(start_s)
            body = self.payload[start:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}"
            )
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            self.wfile.write(self.payload)

    def log_message(self, format: str, *args: object) -> None:
        return


class TestM1DataPipeline(unittest.TestCase):
    def test_registry_schema_and_tracks(self) -> None:
        reg = load_registry()
        validate_registry(reg)
        self.assertEqual(
            reg["exclusion_contract"]["historical_sha256"],
            HISTORICAL_EXCLUSION_SHA256,
        )
        public_ds = list_datasets(track="public_small_scale", registry=reg)
        smoke_ds = list_datasets(track="public_small_scale_smoke", registry=reg)
        research_ds = list_datasets(track="research_scale", registry=reg)
        self.assertGreaterEqual(len(public_ds), 3)
        self.assertGreaterEqual(len(smoke_ds), 3)
        self.assertGreaterEqual(len(research_ds), 10)
        for ds in smoke_ds:
            self.assertEqual(ds["audio_origin"], "synthetic_dsp_smoke")
        self.assertEqual(get_dataset("aishell3", reg)["role"], "speech")
        self.assertEqual(get_dataset("dns5_audioset", reg)["role"], "noise")

    def test_registry_rejects_private_and_absolute_paths(self) -> None:
        reg = load_registry()

        bad_abs = copy.deepcopy(reg)
        bad_abs["datasets"][0]["relative_root"] = "/" + "home" + "/alice/datasets/speech"
        with self.assertRaisesRegex(ValueError, "Absolute path forbidden"):
            validate_registry(bad_abs)

        bad_private_note = copy.deepcopy(reg)
        bad_private_note["datasets"][0]["notes"] = "stored at " + "/" + "data" + "/private_corpus"
        with self.assertRaisesRegex(ValueError, "Private path"):
            validate_registry(bad_private_note)

        bad_role = copy.deepcopy(reg)
        bad_role["datasets"][0]["role"] = "music"
        with self.assertRaisesRegex(ValueError, "Invalid role"):
            validate_registry(bad_role)

        bad_missing = copy.deepcopy(reg)
        del bad_missing["datasets"][0]["license"]
        with self.assertRaisesRegex(ValueError, "missing field license"):
            validate_registry(bad_missing)

    def test_build_micro_deterministic_and_all_five_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dir1 = tdp / "run1"
            dir2 = tdp / "run2"

            m1, sha1 = build_deterministic_micro_package(dir1, seed=43)
            m2, sha2 = build_deterministic_micro_package(dir2, seed=43)

            self.assertEqual(sha1, sha2)
            self.assertEqual(
                (dir1 / "frozen_splits.json").read_bytes(),
                (dir2 / "frozen_splits.json").read_bytes(),
            )
            self.assertEqual(m1["audio_origin"], "synthetic_dsp_smoke")
            self.assertFalse(m1["natural_speech_quality_proof"])
            self.assertEqual(m2["audio_origin"], "synthetic_dsp_smoke")

            for split in ("train", "dev", "test"):
                scenarios = [row["scenario"] for row in m1["splits"][split]]
                self.assertEqual(tuple(scenarios), REQUIRED_SCENARIOS)
                pause_rows = [r for r in m1["splits"][split] if r["scenario"] == "pause_onset"]
                self.assertEqual(len(pause_rows), 1)
                pr = pause_rows[0]
                self.assertGreater(pr["pause_prefix_seconds"], 3.0)
                clean_wav, sr = sf.read(dir1 / pr["clean_relpath"], dtype="float32")
                self.assertEqual(sr, EXPECTED_SAMPLE_RATE)
                prefix_samples = int(round(3.0 * sr))
                self.assertLess(float(np.max(np.abs(clean_wav[:prefix_samples]))), 1e-4)
                self.assertGreater(float(np.max(np.abs(clean_wav[prefix_samples:]))), 0.01)

            # Frozen manifest must refuse mutated overwrite
            mutated = copy.deepcopy(m1)
            mutated["seed"] = 99
            with self.assertRaises(PermissionError):
                FrozenSplitWriter(dir1 / "frozen_splits.json").write(mutated)

    def test_import_local_end_to_end_and_exclusion_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            speech_dir = tdp / "raw_speech"
            noise_dir = tdp / "raw_noise"
            rir_dir = tdp / "raw_rir"
            out_dir = tdp / "prepared"

            # 4 speakers (one excluded by ID, one duplicate content file)
            _write_tone_wav(speech_dir / "spkA" / "spkA_001.wav", 180.0)
            _write_tone_wav(speech_dir / "spkB" / "spkB_001.wav", 220.0)
            _write_tone_wav(speech_dir / "spkC" / "spkC_001.wav", 260.0)
            # Duplicate of spkA under another speaker folder -> deduplicated
            _write_tone_wav(speech_dir / "spkD" / "spkD_dup.wav", 180.0)
            # Excluded speaker clip (will be referenced by ID and content SHA)
            excl_wav = _write_tone_wav(speech_dir / "spkX" / "banned_utt_01.wav", 310.0)
            excl_stats = validate_audio_clip(excl_wav)
            # Renamed copy of the excluded audio -> must also be blocked by content_sha256!
            _write_tone_wav(speech_dir / "spkY" / "renamed_banned.wav", 310.0)

            for idx, nid in enumerate(("noiA", "noiB", "noiC")):
                _write_noise_wav(noise_dir / nid / f"{nid}_01.wav", seed=100 + idx)

            for idx, rid in enumerate(("roomA", "roomB", "roomC")):
                _write_rir_wav(rir_dir / rid / f"{rid}_01.wav", decay=60.0 + 25.0 * idx)

            excl_path = tdp / "EXCLUSION.json"
            excl_path.write_text(
                json.dumps(
                    {
                        "utterances": ["banned_utt_01"],
                        "noise_recordings": [],
                        "content_sha256s": [excl_stats["content_sha256"]],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            manifest, digest = import_local_dataset(
                speech_dir=speech_dir,
                noise_dir=noise_dir,
                rir_dir=rir_dir,
                output_dir=out_dir,
                exclusion_path=excl_path,
                seed=43,
                audio_origin="public_natural_speech",
            )
            self.assertEqual(len(digest), 64)
            self.assertEqual(manifest["audio_origin"], "public_natural_speech")
            self.assertTrue(manifest["natural_speech_quality_proof"])

            # Verify excluded clips never entered any split
            all_rows = [
                row for split_rows in manifest["splits"].values() for row in split_rows
            ]
            for row in all_rows:
                self.assertNotEqual(row.get("source_speech_id"), "banned_utt_01")
                self.assertNotEqual(row.get("source_speech_id"), "renamed_banned")
                self.assertNotEqual(
                    row.get("speech_content_sha256"), excl_stats["content_sha256"]
                )

            report = json.loads((out_dir / "import_report.json").read_text(encoding="utf-8"))
            rej_reasons = [r["reason"] for r in report["rejected"]["speech"]]
            self.assertTrue(any("excluded:clip_id:banned_utt_01" in r for r in rej_reasons))
            self.assertTrue(any("excluded:content_sha256:" in r for r in rej_reasons))
            self.assertTrue(any("duplicate_content_of:" in r for r in rej_reasons))

            # CLI verify must succeed
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data.prepare",
                    "verify",
                    "--manifest",
                    str(out_dir / "frozen_splits.json"),
                    "--exclusion-json",
                    str(excl_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            ver_out = json.loads(proc.stdout)
            self.assertEqual(ver_out["status"], "ok")

    def test_anti_leakage_hard_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m1, _ = build_deterministic_micro_package(Path(td) / "micro", seed=43)
            excl_ids = {"blacklisted_utt_99"}
            excl_shas = {"f" * 64}

            # 1. Same speaker_id in train & test -> MUST raise
            bad_spk = copy.deepcopy(m1["splits"])
            bad_spk["test"][0]["speaker_id"] = bad_spk["train"][0]["speaker_id"]
            with self.assertRaisesRegex(ValueError, "Data leakage detected: speaker_id"):
                validate_splits_and_exclusion(
                    bad_spk, excl_ids, HISTORICAL_EXCLUSION_SHA256, excl_shas
                )

            # 2. Same noise_id in train & dev -> MUST raise
            bad_noi = copy.deepcopy(m1["splits"])
            bad_noi["dev"][0]["noise_id"] = bad_noi["train"][0]["noise_id"]
            with self.assertRaisesRegex(ValueError, "Data leakage detected: noise_id"):
                validate_splits_and_exclusion(
                    bad_noi, excl_ids, HISTORICAL_EXCLUSION_SHA256, excl_shas
                )

            # 3. Same rir_id in dev & test -> MUST raise
            bad_rir = copy.deepcopy(m1["splits"])
            dev_reverb = next(r for r in bad_rir["dev"] if r["scenario"] == "reverb")
            test_reverb = next(r for r in bad_rir["test"] if r["scenario"] == "reverb")
            test_reverb["rir_id"] = dev_reverb["rir_id"]
            with self.assertRaisesRegex(ValueError, "Data leakage detected: rir_id"):
                validate_splits_and_exclusion(
                    bad_rir, excl_ids, HISTORICAL_EXCLUSION_SHA256, excl_shas
                )

            # 4. Duplicate content_sha256 under different filenames/IDs across splits -> MUST raise
            bad_dup = copy.deepcopy(m1["splits"])
            bad_dup["test"][0]["id"] = "different_name_clip"
            bad_dup["test"][0]["content_sha256"] = bad_dup["train"][0]["content_sha256"]
            with self.assertRaisesRegex(ValueError, "Data leakage detected: content_sha256"):
                validate_splits_and_exclusion(
                    bad_dup, excl_ids, HISTORICAL_EXCLUSION_SHA256, excl_shas
                )

            # 5. Blacklisted clip by original ID -> MUST raise
            bad_excl_id = copy.deepcopy(m1["splits"])
            bad_excl_id["train"][0]["id"] = "blacklisted_utt_99"
            with self.assertRaisesRegex(ValueError, "Exclusion violation"):
                validate_splits_and_exclusion(
                    bad_excl_id, excl_ids, HISTORICAL_EXCLUSION_SHA256, excl_shas
                )

            # 6. Blacklisted clip renamed to innocent ID matching content_sha256 -> MUST raise
            bad_excl_sha = copy.deepcopy(m1["splits"])
            bad_excl_sha["train"][0]["id"] = "innocent_renamed_clip"
            bad_excl_sha["train"][0]["content_sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "Exclusion SHA violation"):
                validate_splits_and_exclusion(
                    bad_excl_sha, excl_ids, HISTORICAL_EXCLUSION_SHA256, excl_shas
                )

    def test_audio_hygiene_negative_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Clipped
            p_clip = tdp / "clipped.wav"
            sf.write(p_clip, np.ones(1600, dtype=np.float32), 16000, subtype="PCM_16")
            with self.assertRaisesRegex(ValueError, "Clipped audio"):
                validate_audio_clip(p_clip)

            # Silent
            p_sil = tdp / "silent.wav"
            sf.write(p_sil, np.zeros(1600, dtype=np.float32), 16000, subtype="PCM_16")
            with self.assertRaisesRegex(ValueError, "Dead/silent audio"):
                validate_audio_clip(p_sil)

            # Wrong sample rate (8 kHz)
            p_8k = tdp / "sr8k.wav"
            sf.write(
                p_8k,
                (0.2 * np.sin(np.linspace(0, 10, 800))).astype(np.float32),
                8000,
                subtype="PCM_16",
            )
            with self.assertRaisesRegex(ValueError, "Invalid sample rate"):
                validate_audio_clip(p_8k)

            # Stereo
            p_st = tdp / "stereo.wav"
            sf.write(p_st, np.ones((1600, 2), dtype=np.float32) * 0.1, 16000, subtype="PCM_16")
            with self.assertRaisesRegex(ValueError, "Expected mono"):
                validate_audio_clip(p_st)

            # Empty file
            p_empty = tdp / "empty.wav"
            p_empty.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Empty or missing"):
                validate_audio_clip(p_empty)

            # NaN waveform (float32 WAV)
            p_nan = tdp / "nan.wav"
            arr_nan = np.full(1600, 0.1, dtype=np.float32)
            arr_nan[100] = np.nan
            sf.write(p_nan, arr_nan, 16000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                validate_audio_clip(p_nan)

    def test_b4_volume_denominator_guard(self) -> None:
        report = build_data_volume_report(
            readin_hours=55.088,
            effective_supervision_hours=30.01575684,
            new_source_hours=0.0,
            deduplicated_coverage_hours=50.0,
            clip_count=30048,
        )
        validate_data_volume_report(report)
        self.assertAlmostEqual(report["readin_pct_of_b4"], 4.9941, places=3)
        self.assertAlmostEqual(report["effective_supervision_pct_of_b4"], 5.0026, places=3)

        # Swap denominator on effective supervision % -> MUST raise
        swapped = dict(report)
        swapped["effective_supervision_pct_of_b4"] = round(
            100.0 * 30.01575684 / B4_READIN_HOURS, 4
        )
        with self.assertRaisesRegex(ValueError, "denominator swap"):
            validate_data_volume_report(swapped)

        # Swap denominator constants themselves -> MUST raise
        wrong_denom = dict(report)
        wrong_denom["readin_denominator_hours"] = B4_EFF_SUPERVISION_HOURS
        with self.assertRaisesRegex(ValueError, "Wrong read-in denominator"):
            validate_data_volume_report(wrong_denom)

    def test_resumable_download_and_verify(self) -> None:
        payload = b"LBMCRN_M1_DOWNLOAD_PAYLOAD_" * 500
        expected_sha = hashlib.sha256(payload).hexdigest()

        class Handler(_RangeHTTPHandler):
            pass

        Handler.payload = payload
        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                dest = tdp / "dl" / "archive.bin"
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Pre-seed partial file to exercise Range resume
                part = dest.with_name(dest.name + ".part")
                part.write_bytes(payload[:1000])

                out = download_and_verify(
                    f"http://127.0.0.1:{port}/archive.bin",
                    dest,
                    expected_sha256=expected_sha,
                )
                self.assertEqual(out, dest)
                self.assertEqual(dest.read_bytes(), payload)
                self.assertFalse(part.exists())

                # Wrong SHA must fail loudly without creating dest
                bad_dest = tdp / "bad_sha" / "archive.bin"
                with self.assertRaisesRegex(ValueError, "SHA-256 verification failed"):
                    download_and_verify(
                        f"http://127.0.0.1:{port}/archive.bin",
                        bad_dest,
                        expected_sha256="0" * 64,
                    )
                self.assertFalse(bad_dest.exists())

                # 404 must fail loudly without creating fake empty target directory
                missing_dest = tdp / "never_created" / "missing.bin"
                with self.assertRaisesRegex(RuntimeError, "Download failed"):
                    download_and_verify(
                        f"http://127.0.0.1:{port}/does_not_exist.bin",
                        missing_dest,
                    )
                self.assertFalse(missing_dest.exists())
                self.assertFalse(missing_dest.parent.exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_load_exclusion_list_historical_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "EXCLUSION.json"
            p.write_text(
                json.dumps(
                    {
                        "utterances": ["vctk:p225_001"],
                        "noise_recordings": ["fsd50k:12345"],
                        "counts": {"utterances": 1, "noise_recordings": 1},
                    }
                ),
                encoding="utf-8",
            )
            excl = load_exclusion_list(p)
            self.assertEqual(len(excl.exclusion_sha256), 64)
            self.assertIn("vctk:p225_001", excl.excluded_ids)
            self.assertIn("fsd50k:12345", excl.excluded_ids)


if __name__ == "__main__":
    unittest.main()
