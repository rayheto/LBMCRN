"""Host-side safety checks for the XIAO ESP32-S3 UAC example.

No hardware or USB writes are performed. Tests that need optional host
packages (pyserial or esptool) skip with a clear reason so the repository's
minimal Python environment and CI remain independent of the USB tooling.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "xiao_xvf3800_uac"
DEVICE_PATH = EXAMPLE / "host" / "device.py"
REQUIREMENTS_PATH = EXAMPLE / "host" / "requirements.txt"
WRAPPER_PATH = EXAMPLE / "host" / "device.sh"

_spec = importlib.util.spec_from_file_location("xiao_uac_device", DEVICE_PATH)
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)


def _module_available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_SERIAL = _module_available("serial")
HAS_ESPTOOL = _module_available("esptool")
HAS_USB = _module_available("usb")
HAS_UV = shutil.which("uv") is not None

needs_serial = unittest.skipUnless(HAS_SERIAL, "pyserial is not installed")
needs_esptool = unittest.skipUnless(HAS_ESPTOOL, "esptool is not installed")

MAC = "b8:1f:3f:d7:ae:bc"
STATUS = dict(
    firmware="xvf16-uac-r5",
    device_id=MAC,
    download_protocol=1,
    stage=3,
    processed_frames=1,
)


class Target:
    def __init__(self, status):
        self.status, self.writes = status, []

    def ctrl_transfer(self, *args, **kwargs):
        if args[0] == 0xC0:
            return json.dumps(self.status).encode()
        self.writes.append((args, kwargs))
        return 0


class DownloadTests(unittest.TestCase):
    def test_old_firmware_is_not_rebooted(self):
        target = Target(dict(firmware="xvf16-uac-r3"))
        with self.assertRaisesRegex(RuntimeError, "left running"):
            d.request_download(target, target.status, 1)
        self.assertEqual(target.writes, [])

    def test_unknown_protocol_is_not_rebooted(self):
        target = Target(dict(STATUS, download_protocol=2))
        with self.assertRaises(RuntimeError):
            d.request_download(target, target.status, 1)
        self.assertEqual(target.writes, [])

    @needs_serial
    def test_request_has_exact_protocol_fields(self):
        target = Target(STATUS)
        with patch.object(d, "wait_port", return_value="/dev/test") as wait:
            self.assertEqual(d.request_download(target, STATUS, 2), "/dev/test")
        self.assertEqual(target.writes[0][0], (0x40, 0x54, 0xB007, 1, None))
        wait.assert_called_once_with(MAC, 2)

    def test_multiple_microphones_require_selection(self):
        targets = [Target(STATUS), Target(dict(STATUS, device_id="00:11:22:33:44:55"))]
        with patch.object(d, "usb_devices", return_value=targets):
            with self.assertRaisesRegex(RuntimeError, "Multiple"):
                d.device()
            self.assertIs(d.device("B81F3FD7AEBC")[0], targets[0])
        self.assertFalse(any(t.writes for t in targets))

    def test_unreadable_second_device_prevents_implicit_selection(self):
        class Unreadable:
            def ctrl_transfer(self, *args, **kwargs):
                raise RuntimeError("permission denied")

        with patch.object(d, "usb_devices", return_value=[Target(STATUS), Unreadable()]):
            with self.assertRaisesRegex(RuntimeError, "unique board"):
                d.device()
            self.assertEqual(d.device(MAC)[1]["device_id"], MAC)

    def test_missing_selected_board_does_not_fall_back(self):
        with patch.object(d, "usb_devices", return_value=[Target(STATUS)]):
            with self.assertRaises(RuntimeError):
                d.device("00:11:22:33:44:55")

    @needs_serial
    def test_download_port_requires_vendor_product_and_serial(self):
        from serial.tools import list_ports

        def port(vid, pid, serial, name):
            return SimpleNamespace(vid=vid, pid=pid, serial_number=serial, device=name)

        ports = [
            port(0x303A, 0x1001, "001122334455", "wrong-board"),
            port(0x303A, 0x8000, MAC, "audio"),
            port(0x303A, 0x1001, MAC.upper(), "correct"),
        ]
        with patch.object(list_ports, "comports", return_value=ports):
            self.assertEqual(d.matching_port(MAC), "correct")

    def test_invalid_image_is_rejected_before_any_device_access(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "bad.bin"
            image.write_bytes(b"not an ESP image")
            with patch.object(d, "device") as discover:
                with self.assertRaises(ValueError):
                    d.flash_firmware(image, None, 1)
                discover.assert_not_called()

    def test_app_size_cannot_reach_model_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "large.bin"
            with image.open("wb") as output:
                output.write(b"\xe9")
                output.truncate(d.APP_CAPACITY + 1)
            with self.assertRaises(ValueError):
                d.validate_image(image)

    def test_unexpected_running_firmware_is_not_reported_as_success(self):
        with patch.object(d, "device", return_value=(None, dict(STATUS, firmware="old"))):
            with self.assertRaisesRegex(RuntimeError, "differs"):
                d.wait_running(MAC, 1, "xvf16-uac-r5")

    def test_maintenance_only_boot_is_not_audio_success(self):
        with patch.object(d, "device", return_value=(None, dict(STATUS, stage=94))):
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                d.wait_running(MAC, 1)

    def test_unsupported_esptool_is_rejected_before_device_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "app.bin"
            path.write_bytes(b"\xe9" + b"\0" * 63)
            with patch.object(d.importlib.util, "find_spec", return_value=object()), \
                 patch.object(d.importlib.metadata, "version", return_value="4.6.0"), \
                 patch.object(d, "device") as discover:
                with self.assertRaisesRegex(RuntimeError, "tested esptool"):
                    d.flash_firmware(path, None, 1)
                discover.assert_not_called()

    @needs_esptool
    def test_corrupt_digest_is_rejected_before_board_access(self):
        from esptool.bin_image import ESP32S3FirmwareImage, ImageSegment

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "app.bin"
            image = ESP32S3FirmwareImage()
            image.chip_id = image.ROM_LOADER.IMAGE_CHIP_ID
            image.segments = [ImageSegment(0x3C000020, b"\x32\x54\xcd\xab" + b"\0" * 252)]
            image.save(str(path))
            d.validate_firmware_format(path)
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            with patch.object(d, "device") as discover:
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    d.flash_firmware(path, None, 1)
                discover.assert_not_called()

    @needs_esptool
    def test_flash_verifies_only_app_and_waits_for_same_board(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "app.bin"
            image.write_bytes(b"\xe9" + b"\0" * 63)
            target = Target(STATUS)
            with patch.object(d, "validate_firmware_format"), \
                 patch.object(d, "device", return_value=(target, STATUS)), \
                 patch.object(d, "request_download", return_value="/dev/test"), \
                 patch.object(d, "wait_running", return_value=STATUS) as running, \
                 patch.object(d.importlib.util, "find_spec", return_value=object()), \
                 patch.object(d.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="verified", stderr="")) as execute:
                report = d.flash_firmware(image, MAC, 2, "xvf16-uac-r5")
            cmd = execute.call_args.args[0]
            self.assertEqual(cmd[-2:], ["0x10000", str(image.resolve())])
            self.assertIn("--verify", cmd)
            self.assertNotIn("--erase-all", cmd)
            running.assert_called_once_with(MAC, 2, "xvf16-uac-r5")
            self.assertEqual(report["after"], STATUS)

    def test_cli_preserves_failure_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "result.json"
            with patch.object(d.sys, "argv", ["device.py", "flash", "--image", "app.bin", "--log", str(log)]), \
                 patch.object(d, "flash_firmware", side_effect=RuntimeError("USB timed out")):
                with self.assertRaises(SystemExit) as stop:
                    d.main()
            self.assertEqual(stop.exception.code, 1)
            self.assertEqual(json.loads(log.read_text()), {"success": False, "error": "USB timed out"})

    def test_existing_evidence_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "result.json"
            log.write_text("original evidence")
            with patch.object(d.sys, "argv", ["device.py", "flash", "--image", "app.bin", "--log", str(log)]), \
                 patch.object(d, "flash_firmware") as flash:
                with self.assertRaises(SystemExit):
                    d.main()
                flash.assert_not_called()
            self.assertEqual(log.read_text(), "original evidence")

    @needs_esptool
    def test_flash_failure_does_not_claim_audio_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "app.bin"
            image.write_bytes(b"\xe9" + b"\0" * 63)
            with patch.object(d, "validate_firmware_format"), \
                 patch.object(d, "device", return_value=(Target(STATUS), STATUS)), \
                 patch.object(d, "request_download", return_value="/dev/test"), \
                 patch.object(d, "wait_running") as running, \
                 patch.object(d.importlib.util, "find_spec", return_value=object()), \
                 patch.object(d.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="lost connection")):
                with self.assertRaisesRegex(RuntimeError, "esptool failed"):
                    d.flash_firmware(image, MAC, 2)
                running.assert_not_called()


class IsolatedRunnerTests(unittest.TestCase):
    def test_wrapper_pins_isolated_dependencies(self):
        wrapper = WRAPPER_PATH.read_text()
        requirements = REQUIREMENTS_PATH.read_text().splitlines()
        self.assertIn("uv run --no-project", wrapper)
        self.assertIn("--with-requirements", wrapper)
        self.assertIn("pyusb==1.3.1", requirements)
        self.assertIn("esptool==4.12.0", requirements)

    @unittest.skipUnless(HAS_UV, "uv is not installed")
    def test_isolated_wrapper_runs_help(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ)
            env["UV_CACHE_DIR"] = str(Path(directory) / "cache")
            env["UV_PYTHON_INSTALL_DIR"] = str(Path(directory) / "python")
            result = subprocess.run(
                ["bash", str(WRAPPER_PATH), "--help"],
                capture_output=True,
                text=True,
                timeout=600,
                env=env,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("flash", result.stdout)


if __name__ == "__main__":
    unittest.main()