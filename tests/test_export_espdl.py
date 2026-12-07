"""Tests for the standalone single-frame ONNX + ESP-DL export pipeline.

The PyTorch-side assertions run unconditionally in CI (torch, numpy and
soundfile are always installed). Assertions that need the optional ``onnx``,
``onnxruntime`` or ``esp_ppq`` packages are gated with ``unittest.skipUnless``.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _backbone_base import features_from_spec  # noqa: E402
from stream.streamer import StreamingLBMCRN  # noqa: E402

eo = importlib.import_module("tools.export_espdl.export_onnx")
qe = importlib.import_module("tools.export_espdl.quantize_espdl")

CHECKPOINT = ROOT / "checkpoints" / "lbmcrn-v1.0.pt"

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
HAS_ESP_PPQ = importlib.util.find_spec("esp_ppq") is not None


def _scalar_prelu_modules(module) -> list[tuple[str, torch.nn.Module]]:
    return [
        (name, sub)
        for name, sub in module.named_modules()
        if isinstance(sub, torch.nn.PReLU) and sub.weight.numel() == 1
    ]


def _seeded_inputs(backbone, seed: int = 17):
    rng = np.random.default_rng(seed)
    bands = torch.from_numpy(rng.normal(0.0, 0.5, (1, 3, 1, eo.N_BANDS)).astype(np.float32))
    states = [
        torch.from_numpy(rng.normal(0.0, 0.05, shape).astype(np.float32))
        for shape in eo.expected_state_shapes(backbone)
    ]
    return (bands, *states)


def _build_model_with_wrapper():
    model = eo.load_lbmcrn(CHECKPOINT)
    wrapper = eo.SingleFrameExport(model.backbone).eval()
    eo.expand_scalar_prelu(wrapper, eo.zero_export_inputs(wrapper))
    return model, wrapper


class ExportContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.wrapper = _build_model_with_wrapper()

    def test_checkpoint_is_isomorphic(self):
        model = eo.load_lbmcrn(CHECKPOINT)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, eo.DEFAULT_PARAMETERS)
        self.assertEqual(model.backbone.candidate, "S-M")
        self.assertEqual(model.backbone.head_name, "CRM")
        self.assertEqual(
            eo.expected_state_shapes(model.backbone),
            ((1, 1056), (1, 2112), (1, 792), (1, 792)),
        )

    def test_port_contract_shapes(self):
        with torch.no_grad():
            outputs = self.wrapper(*eo.zero_export_inputs(self.wrapper))
        self.assertEqual(len(outputs), 5)
        shapes = [tuple(t.shape) for t in outputs]
        self.assertEqual(shapes[0], eo.MASK_SHAPE)
        self.assertEqual(shapes[1], (1, 1056))
        self.assertEqual(shapes[2], (1, 2112))
        self.assertEqual(shapes[3], (1, 792))
        self.assertEqual(shapes[4], (1, 792))
        self.assertEqual(eo.INPUT_NAMES, ("bands", "state0", "state1", "state2", "state3"))
        self.assertEqual(
            eo.OUTPUT_NAMES,
            ("mask", "state_out0", "state_out1", "state_out2", "state_out3"),
        )

    def test_scalar_prelu_expansion_is_exact(self):
        model = eo.load_lbmcrn(CHECKPOINT)
        wrapper = eo.SingleFrameExport(model.backbone).eval()
        scalar_before = _scalar_prelu_modules(wrapper)
        self.assertEqual(len(scalar_before), 2)

        inputs = _seeded_inputs(model.backbone)
        with torch.no_grad():
            before = wrapper(*inputs)

        records = eo.expand_scalar_prelu(wrapper, eo.zero_export_inputs(wrapper))
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["channels"], 16)
            self.assertEqual(record["expanded_shape"], [16, 1, 1])
        self.assertEqual(_scalar_prelu_modules(wrapper), [])
        expanded = [
            sub for _, sub in wrapper.named_modules()
            if isinstance(sub, torch.nn.PReLU)
        ]
        self.assertTrue(expanded)
        self.assertTrue(all(sub.weight.numel() == 16 for sub in expanded))

        with torch.no_grad():
            after = wrapper(*inputs)
        for lhs, rhs in zip(before, after):
            self.assertLess(float((lhs - rhs).abs().max()), 1e-7)

    def test_full_sequence_mask_and_state_parity(self):
        torch.manual_seed(5)
        length = 19
        bands = torch.randn(1, 3, length, eo.N_BANDS) * 0.5
        with torch.no_grad():
            reference_mask, reference_state = self.model.backbone.forward_mask(bands)

        states = [
            torch.zeros(*shape, dtype=torch.float32)
            for shape in eo.expected_state_shapes(self.model.backbone)
        ]
        max_mask_diff = 0.0
        with torch.no_grad():
            for frame in range(length):
                outputs = self.wrapper(bands[:, :, frame:frame + 1, :], *states)
                step_mask = outputs[0].permute(0, 2, 3, 1)  # [1, 1, 129, 2]
                max_mask_diff = max(
                    max_mask_diff,
                    float((step_mask[0, 0] - reference_mask[0, frame]).abs().max()),
                )
                states = list(outputs[1:])

        self.assertLess(max_mask_diff, 1e-5)
        for index in range(len(reference_state)):
            self.assertLess(
                float((states[index + 2] - reference_state[index]).abs().max()), 1e-5
            )

    def test_wrapper_matches_streaming_lbmcrn_frame_by_frame(self):
        rng = np.random.default_rng(11)
        hops = rng.normal(0.0, 0.08, (14, eo.HOP)).astype(np.float32)
        stream = StreamingLBMCRN(self.model)
        stream.reset()

        expected = self._wrapper_driven_stream(hops)
        max_diff = 0.0
        for hop, want in zip(hops, expected):
            got = stream.process_frame(hop)
            if want is None:
                self.assertIsNone(got)
                continue
            self.assertIsNotNone(got)
            max_diff = max(max_diff, float(np.max(np.abs(got - want))))
        self.assertLess(max_diff, 1e-5)

    @torch.no_grad()
    def _wrapper_driven_stream(self, hops: np.ndarray) -> list[np.ndarray | None]:
        """Mirror StreamingLBMCRN's DSP/OLA but drive the network via the wrapper."""
        backbone = self.model.backbone
        window = backbone.dsp.window.detach().float()
        window_sq = (window * window).clone()
        zero_hop = torch.zeros(eo.HOP, dtype=torch.float32)
        analysis = torch.zeros(eo.N_FFT, dtype=torch.float32)
        state = [
            torch.zeros(*shape, dtype=torch.float32)
            for shape in eo.expected_state_shapes(backbone)
        ]
        ola_y = torch.zeros(eo.N_FFT, dtype=torch.float32)
        ola_w = torch.zeros(eo.N_FFT, dtype=torch.float32)
        frames = 0
        emitted: list[np.ndarray | None] = []

        def step(frame_512: torch.Tensor) -> torch.Tensor:
            nonlocal state, ola_y, ola_w, frames
            spec = torch.fft.rfft(frame_512 * window, n=eo.N_FFT).view(1, 1, eo.N_BINS)
            bands = backbone.bandmap.bm(features_from_spec(spec))
            outputs = self.wrapper(bands, *state)
            state = list(outputs[1:])
            real = backbone.bandmap.bs(outputs[0][:, 0])
            imag = backbone.bandmap.bs(outputs[0][:, 1])
            enhanced = torch.complex(
                spec.real * real - spec.imag * imag,
                spec.real * imag + spec.imag * real,
            )
            frame = torch.fft.irfft(enhanced[0, 0], n=eo.N_FFT) * window
            ola_y = ola_y + frame
            ola_w = ola_w + window_sq
            out = ola_y[:eo.HOP] / ola_w[:eo.HOP].clamp(min=1e-8)
            ola_y = torch.cat([ola_y[eo.HOP:], zero_hop])
            ola_w = torch.cat([ola_w[eo.HOP:], zero_hop])
            frames += 1
            return out

        step(analysis)  # burn-in on 512 zeros, same as StreamingLBMCRN
        for hop in hops:
            analysis = torch.cat([analysis[eo.HOP:], torch.from_numpy(hop)])
            out = step(analysis)
            emitted.append(None if frames <= 2 else out.detach().numpy())
        return emitted

    def test_calibration_from_npz(self):
        shapes = eo.expected_state_shapes(self.model.backbone)
        payload = {
            "bands": np.random.default_rng(3).normal(
                0.0, 0.2, (4, 3, 1, eo.N_BANDS)
            ).astype(np.float32),
            "state0": np.zeros((4, *shapes[0]), dtype=np.float32),
            "state1": np.zeros((4, *shapes[1]), dtype=np.float32),
            "state2": np.zeros((4, *shapes[2]), dtype=np.float32),
            "state3": np.zeros((4, *shapes[3]), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calib.npz"
            np.savez(path, **payload)
            rows = qe.build_calibration_from_npz(path, self.wrapper)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(tuple(row["bands"].shape), (1, 3, 1, eo.N_BANDS))
            for name, shape in zip(eo.STATE_IN_NAMES, shapes):
                self.assertEqual(tuple(row[name].shape), shape)

    def test_calibration_from_wav_dir(self):
        import soundfile as sf

        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "utt.wav"
            sf.write(str(path), audio, 16000, subtype="PCM_16")
            rows = qe.build_calibration_from_wav_dir(
                tmp, self.wrapper, max_samples=6, frames_per_utt=4, max_utterances=2
            )
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertEqual(tuple(row["bands"].shape), (1, 3, 1, eo.N_BANDS))
            self.assertTrue(torch.isfinite(row["bands"]).all())


@unittest.skipUnless(HAS_ONNX, "onnx is not installed")
class OnnxExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.wrapper = _build_model_with_wrapper()
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.onnx_path = Path(cls.tmpdir.name) / "model.onnx"
        cls.report = eo.export_onnx(cls.wrapper, cls.onnx_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_graph_has_no_pad_and_exact_ports(self):
        self.assertEqual(self.report["pad_nodes"], [])
        self.assertEqual(self.report["unsupported_group_convs"], [])
        self.assertEqual(len(self.report["group_conv_rewrites"]), 1)
        self.assertEqual(self.report["input_names"], list(eo.INPUT_NAMES))
        self.assertEqual(self.report["output_names"], list(eo.OUTPUT_NAMES))
        self.assertEqual(self.report["state_ports"], 4)
        self.assertEqual(
            self.report["state_shapes"],
            [[1, 1056], [1, 2112], [1, 792], [1, 792]],
        )

    def test_prelu_alphas_are_channel_expanded(self):
        self.assertGreaterEqual(len(self.report["prelu_alpha_shapes"]), 2)
        for shape in self.report["prelu_alpha_shapes"]:
            self.assertEqual(shape, [16, 1, 1])

    def test_mask_output_shape(self):
        # Shape inference records the static exporter output shape.
        if self.report["mask_shape"]:
            self.assertEqual(self.report["mask_shape"], [1, 2, 1, 129])

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_onnxruntime_parity(self):
        parity = eo.verify_ort_parity(self.onnx_path, self.wrapper)
        self.assertLess(parity["mask_max_abs_diff"], 1e-5)
        self.assertLess(parity["state_max_abs_diff"], 1e-5)


@unittest.skipUnless(HAS_ONNX and HAS_ORT, "onnx/onnxruntime are not installed")
class OnnxRuntimeOnlyTests(unittest.TestCase):
    def test_ort_parity_on_fresh_export(self):
        torch.set_num_threads(1)
        _, wrapper = _build_model_with_wrapper()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            eo.export_onnx(wrapper, path)
            parity = eo.verify_ort_parity(path, wrapper, seed=23)
        self.assertLess(parity["mask_max_abs_diff"], 1e-5)
        self.assertLess(parity["state_max_abs_diff"], 1e-5)


@unittest.skipUnless(HAS_ESP_PPQ, "esp_ppq is not installed")
class EspPpqExportTests(unittest.TestCase):
    def test_quantize_smoke(self):
        torch.set_num_threads(1)
        model, wrapper = _build_model_with_wrapper()
        shapes = eo.expected_state_shapes(model.backbone)
        bands = torch.zeros(1, 3, 1, eo.N_BANDS)
        rows = [
            {
                "bands": bands.clone(),
                **{
                    name: torch.zeros(*shape)
                    for name, shape in zip(eo.STATE_IN_NAMES, shapes)
                },
            }
            for _ in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            onnx_path = tmpdir / "model.onnx"
            eo.export_onnx(wrapper, onnx_path)
            espdl_path = tmpdir / "model.espdl"
            report = qe.quantize_espdl(onnx_path, espdl_path, rows)
            self.assertTrue(espdl_path.exists())
            self.assertEqual(report["bytes"], espdl_path.stat().st_size)
            self.assertGreater(report["bytes"], 0)


if __name__ == "__main__":
    unittest.main()