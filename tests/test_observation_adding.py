"""Regression tests for complex-mask-domain Observation Adding."""
from __future__ import annotations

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

from _backbone_base import BandMap, N_BANDS, NBINS  # noqa: E402
from lbmcrn import LBMCRN  # noqa: E402
from stream import HOP_SAMPLES, SAMPLE_RATE, StreamingLBMCRN  # noqa: E402


def _make_signal(n_samples: int = 16000, seed: int = 43) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)
    speech_like = env * (
        0.12 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 540.0 * t + 0.7)
        + 0.05 * np.sin(2.0 * np.pi * 1350.0 * t + 1.3)
        + 0.03 * np.sin(2.0 * np.pi * 2700.0 * t + 2.1)
    )
    noise = np.random.default_rng(seed).normal(0.0, 0.04, n_samples)
    return (speech_like + noise).astype(np.float32)


def _run_streaming(
    model: LBMCRN, wav: np.ndarray, observation_adding: float | None = None
) -> np.ndarray:
    streamer = (
        StreamingLBMCRN(model)
        if observation_adding is None
        else StreamingLBMCRN(model, observation_adding=observation_adding)
    )
    parts: list[np.ndarray] = []
    pos = 0
    while pos + HOP_SAMPLES <= len(wav):
        out = streamer.process_frame(wav[pos : pos + HOP_SAMPLES])
        if out is not None:
            parts.append(out)
        pos += HOP_SAMPLES
    if pos < len(wav):
        parts.append(streamer.process_chunk(wav[pos:]))
    parts.append(streamer.flush())
    return np.concatenate(parts)


class TestObservationAdding(unittest.TestCase):
    model: LBMCRN

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        cls.model = LBMCRN.from_pretrained(device="cpu")

    def test_bandmap_bs_preserves_unity(self) -> None:
        bandmap = BandMap()
        ones_129 = torch.ones(1, 1, N_BANDS, dtype=torch.float32)
        expanded = bandmap.bs(ones_129)
        self.assertEqual(tuple(expanded.shape), (1, 1, NBINS))
        max_abs_diff = float((expanded - 1.0).abs().max())
        self.assertLess(max_abs_diff, 1e-6, f"BandMap.bs(1) drift: {max_abs_diff:.3e}")

    def test_observation_adding_0_bit_identical_offline_and_streaming(self) -> None:
        wav = _make_signal(8192 + 123, seed=11)
        wav_t = torch.from_numpy(wav)

        with torch.inference_mode():
            out_default = self.model(wav_t)
            out_explicit = self.model(wav_t, observation_adding=0.0)
        out_enhance = self.model.enhance(wav_t, observation_adding=0.0)
        self.assertTrue(torch.equal(out_default, out_explicit))
        self.assertTrue(torch.equal(out_default, out_enhance))

        stream_default = _run_streaming(self.model, wav, observation_adding=None)
        stream_explicit = _run_streaming(self.model, wav, observation_adding=0.0)
        self.assertTrue(np.array_equal(stream_default, stream_explicit))

    def test_observation_adding_1_reconstructs_input_offline_and_streaming(self) -> None:
        wav = _make_signal(16000, seed=21)
        wav_t = torch.from_numpy(wav)

        out_offline = self.model.enhance(wav_t, observation_adding=1.0)[0].cpu().numpy()
        diff_offline = float(np.max(np.abs(out_offline - wav)))
        self.assertLess(diff_offline, 1e-5, f"Offline observation_adding=1.0 diff={diff_offline:.3e}")

        out_stream = _run_streaming(self.model, wav, observation_adding=1.0)
        self.assertEqual(out_stream.shape, wav.shape)
        diff_stream = float(np.max(np.abs(out_stream - wav)))
        self.assertLess(diff_stream, 1e-5, f"Streaming observation_adding=1.0 diff={diff_stream:.3e}")

    def test_mask_domain_oa_matches_time_domain_oa_offline_and_streaming(self) -> None:
        wav = _make_signal(16000, seed=31)
        wav_t = torch.from_numpy(wav)

        enh_offline = self.model.enhance(wav_t, observation_adding=0.0)[0].cpu().numpy()
        enh_stream = _run_streaming(self.model, wav, observation_adding=0.0)

        for omega in (0.3, 0.5, 0.7):
            with self.subTest(observation_adding=omega):
                target_offline = (1.0 - omega) * enh_offline + omega * wav
                actual_offline = self.model.enhance(wav_t, observation_adding=omega)[0].cpu().numpy()
                diff_offline = float(np.max(np.abs(actual_offline - target_offline)))
                self.assertLess(
                    diff_offline,
                    1e-5,
                    f"Offline OA parity observation_adding={omega}: max_abs_diff={diff_offline:.3e}",
                )

                target_stream = (1.0 - omega) * enh_stream + omega * wav
                actual_stream = _run_streaming(self.model, wav, observation_adding=omega)
                diff_stream = float(np.max(np.abs(actual_stream - target_stream)))
                self.assertLess(
                    diff_stream,
                    1e-5,
                    f"Streaming OA parity observation_adding={omega}: max_abs_diff={diff_stream:.3e}",
                )

                cross_diff = float(np.max(np.abs(actual_offline - actual_stream)))
                self.assertLess(
                    cross_diff,
                    1e-5,
                    f"Offline vs streaming observation_adding={omega}: max_abs_diff={cross_diff:.3e}",
                )

    def test_streaming_set_observation_adding_and_zero_extra_state(self) -> None:
        wav = _make_signal(4096, seed=41)
        s_default = StreamingLBMCRN(self.model)
        s_oa = StreamingLBMCRN(self.model, observation_adding=0.4)
        self.assertEqual(s_default.state_num_elements(), s_oa.state_num_elements())
        self.assertEqual(s_oa.observation_adding, 0.4)

        s_oa.set_observation_adding(0.6)
        self.assertEqual(s_oa.observation_adding, 0.6)
        s_oa.reset()
        self.assertEqual(s_oa.observation_adding, 0.6)

        out = np.concatenate([s_oa.process_chunk(wav), s_oa.flush()])
        ref = self.model.enhance(torch.from_numpy(wav), observation_adding=0.6)[0].cpu().numpy()
        self.assertLess(float(np.max(np.abs(out - ref))), 1e-5)

    def test_deployment_real_twins_observation_adding_parity(self) -> None:
        wav = _make_signal(4096, seed=51)
        with torch.inference_mode():
            spec = self.model.backbone.dsp.analysis(torch.from_numpy(wav)[None])
            mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-12)
            feat = torch.stack(
                [torch.log1p(mag), spec.real / mag.clamp(min=1e-6), spec.imag / mag.clamp(min=1e-6)],
                dim=1,
            )
            bands = self.model.backbone.bandmap.bm(feat)
            mask, _ = self.model.backbone.forward_mask(bands)
            for omega in (0.0, 0.5, 1.0):
                enh_c, _ = self.model.backbone(spec, observation_adding=omega)
                re_o, im_o, _ = self.model.backbone.forward_real(
                    spec.real, spec.imag, observation_adding=omega
                )
                m_re, m_im, _ = self.model.backbone.apply_mask_real(
                    mask, spec.real, spec.imag, observation_adding=omega
                )
                self.assertLess(float((enh_c - torch.complex(re_o, im_o)).abs().max()), 1e-4)
                self.assertLess(
                    float((torch.complex(re_o, im_o) - torch.complex(m_re, m_im)).abs().max()),
                    1e-5,
                )

    def test_invalid_observation_adding_raises_value_error(self) -> None:
        wav_t = torch.zeros(512, dtype=torch.float32)
        streamer = StreamingLBMCRN(self.model)
        bad_values = [-0.01, -1.0, 1.01, 2.0, float("nan"), float("inf"), float("-inf"), True, False]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.model(wav_t, observation_adding=bad)
                with self.assertRaises(ValueError):
                    self.model.enhance(wav_t, observation_adding=bad)
                with self.assertRaises(ValueError):
                    StreamingLBMCRN(self.model, observation_adding=bad)
                with self.assertRaises(ValueError):
                    streamer.set_observation_adding(bad)

    def test_cli_observation_adding_e2e_and_validation(self) -> None:
        wav = _make_signal(4096, seed=61)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "in.wav"
            out_half = tdp / "out_05.wav"
            sf.write(inp, wav, SAMPLE_RATE, subtype="PCM_16")
            inp_pcm16, _ = sf.read(inp, dtype="float32")

            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "infer.py"),
                    "--input", str(inp),
                    "--output", str(out_half),
                    "--observation-adding", "0.5",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            cli_out, sr = sf.read(out_half, dtype="float32")
            self.assertEqual(sr, SAMPLE_RATE)
            ref = self.model.enhance(torch.from_numpy(inp_pcm16), observation_adding=0.5)[0].cpu().numpy()
            # PCM_16 quantization adds up to 1/32768 (~3.05e-5)
            self.assertLess(float(np.max(np.abs(cli_out - ref))), 1e-4)

            for bad_arg in ("-0.1", "1.5", "nan", "inf"):
                res = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "infer.py"),
                        "--input", str(inp),
                        "--output", str(tdp / "bad.wav"),
                        "--observation-adding", bad_arg,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0, f"CLI accepted --observation-adding {bad_arg}")


if __name__ == "__main__":
    unittest.main()
