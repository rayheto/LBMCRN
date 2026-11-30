"""Unit tests for infer.py CLI clipping warning and PCM16 output integrity."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


class TestInferCliClippingGuard(unittest.TestCase):
    def test_loud_input_emits_clipping_warning_or_stays_bounded(self) -> None:
        """Verify infer.py handles near-full-scale audio cleanly and warns if peak > 1.0."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            loud = tdp / "loud.wav"
            out = tdp / "enhanced.wav"
            t = np.arange(16000, dtype=np.float32) / 16000.0
            sig = np.clip(0.98 * np.sin(2 * np.pi * 440.0 * t), -0.99, 0.99).astype(np.float32)
            sf.write(loud, sig, 16000, subtype="PCM_16")
            res = subprocess.run(
                [sys.executable, str(ROOT / "infer.py"), "--input", str(loud), "--output", str(out)],
                cwd=str(ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(out.exists())
            wav, sr = sf.read(out, dtype="float32")
            self.assertEqual(sr, 16000)
            self.assertEqual(wav.shape, (16000,))
            self.assertTrue(np.isfinite(wav).all())
            # Also directly verify warning branch triggers when model output exceeds 1.0
            probe_code = (
                "import sys, tempfile\n"
                "from pathlib import Path\n"
                "import numpy as np, soundfile as sf, torch\n"
                "import infer\n"
                "class DummyModel:\n"
                "    def __call__(self, x): return torch.full((1, x.shape[-1]), 1.25, dtype=torch.float32)\n"
                "infer.LBMCRN.from_pretrained = classmethod(lambda cls, *a, **k: DummyModel())\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    p = Path(d) / 'in.wav'; o = Path(d) / 'out.wav'\n"
                "    sf.write(p, np.zeros(1600, dtype=np.float32), 16000, subtype='PCM_16')\n"
                "    sys.argv = ['infer.py', '--input', str(p), '--output', str(o)]\n"
                "    infer.main()\n"
            )
            warn_res = subprocess.run(
                [sys.executable, "-c", probe_code],
                cwd=str(ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("exceeds 1.0 and will clip in PCM_16", warn_res.stderr)
            self.assertEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
