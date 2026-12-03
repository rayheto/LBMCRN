"""Inspect LBMCRN audio, enter ROM download, or flash and verify an application."""
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

VID, AUDIO_PID, ROM_PID = 0x303A, 0x8000, 0x1001
DOWNLOAD_REQUEST, DOWNLOAD_MAGIC, DOWNLOAD_PROTOCOL = 0x54, 0xB007, 1
APP_ADDRESS, APP_CAPACITY = 0x10000, 0x600000


def normalize_serial(value):
    return (value or '').replace(':', '').replace('-', '').lower()


def usb_devices():
    import usb.core
    return list(usb.core.find(find_all=True, idVendor=VID, idProduct=AUDIO_PID))


def read_stats(target):
    return json.loads(bytes(target.ctrl_transfer(0xC0, 0x51, 0, 0, 1800, timeout=2000)))


def device(serial=None):
    matches, errors = [], []
    for target in usb_devices():
        try:
            status = read_stats(target)
        except Exception as error:
            errors.append(str(error))
            continue
        if serial is None or normalize_serial(status.get('device_id')) == normalize_serial(serial):
            matches.append((target, status))
    if len(matches) > 1:
        raise RuntimeError('Multiple microphones found; select the board with --serial MAC')
    if serial is None and matches and errors:
        raise RuntimeError('Cannot establish a unique board while another device is unreadable; use --serial MAC')
    if not matches:
        detail = '; '.join(errors)
        raise RuntimeError('Matching LBMCRN microphone unavailable' + (': '+detail if detail else ''))
    return matches[0]


def matching_port(serial):
    from serial.tools import list_ports
    matches = [p.device for p in list_ports.comports()
               if p.vid == VID and p.pid == ROM_PID
               and normalize_serial(p.serial_number) == normalize_serial(serial)]
    if len(matches) > 1:
        raise RuntimeError('Multiple download ports report the same board identity')
    return matches[0] if matches else None


def wait_port(serial, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        port = matching_port(serial)
        if port:
            return port
        time.sleep(0.1)
    raise RuntimeError('Timed out waiting for hardware USB Serial/JTAG download port for '+serial)


def request_download(target, status, timeout):
    if status.get('download_protocol') != DOWNLOAD_PROTOCOL or not status.get('device_id'):
        raise RuntimeError('This firmware has no validated download protocol; device left running')
    # Resolve host dependencies before asking the device to leave audio mode.
    from serial.tools import list_ports  # noqa: F401
    target.ctrl_transfer(0x40, DOWNLOAD_REQUEST, DOWNLOAD_MAGIC,
                         DOWNLOAD_PROTOCOL, None, timeout=2000)
    # Firmware performs the PHY handoff. No host bus reset or startup race.
    return wait_port(status['device_id'], timeout)


def wait_running(serial, timeout, expect_firmware=None):
    deadline = time.monotonic() + timeout
    last_error = 'device absent'
    while time.monotonic() < deadline:
        try:
            target, status = device(serial)
        except RuntimeError as error:
            last_error = str(error)
        else:
            if status.get('stage', 0) >= 90:
                raise RuntimeError('USB maintenance is alive, but audio initialization failed: '+json.dumps(status))
            if status.get('stage') == 3 and status.get('processed_frames', 0) > 0:
                if expect_firmware and status.get('firmware') != expect_firmware:
                    raise RuntimeError('Firmware identity differs from expected: '+json.dumps(status))
                return status
            last_error = 'audio startup stage '+str(status.get('stage'))
        time.sleep(0.1)
    raise RuntimeError('Audio did not return for '+serial+': '+last_error)


def validate_image(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    if len(data) < 32 or data[0] != 0xE9 or len(data) > APP_CAPACITY:
        raise ValueError('Expected an ESP application image fitting the factory app partition')
    return path, hashlib.sha256(data).hexdigest()


def validate_firmware_format(path):
    from esptool.bin_image import LoadFirmwareImage
    image = LoadFirmwareImage('esp32s3', str(path))
    if image.chip_id != image.ROM_LOADER.IMAGE_CHIP_ID:
        raise ValueError('Image is not built for ESP32-S3')
    if image.calculate_checksum() != image.checksum:
        raise ValueError('Firmware image checksum mismatch')
    if image.append_digest and image.calc_digest != image.stored_digest:
        raise ValueError('Firmware image SHA256 mismatch')
    if not image.segments or image.segments[0].data[:4] != b'\x32\x54\xcd\xab':
        raise ValueError('Expected an application image with ESP app descriptor')


def flash_firmware(image, serial, timeout, expect_firmware=None):
    # Check the input and esptool BEFORE transitioning a working board to ROM.
    image, digest = validate_image(image)
    if importlib.util.find_spec('esptool') is None:
        raise RuntimeError('Install esptool in this Python environment before flashing')
    version = tuple(int(v) for v in importlib.metadata.version('esptool').split('.')[:2])
    if version < (4, 12) or version[0] != 4:
        raise RuntimeError('Use tested esptool >=4.12,<5; it clears the S3 forced-download flag on exit')
    validate_firmware_format(image)
    target, before = device(serial)
    port = request_download(target, before, timeout)
    command = [sys.executable, '-m', 'esptool', '--chip', 'esp32s3', '--port', port,
               '-b', '921600', '--before', 'usb_reset', '--after', 'hard_reset',
               'write_flash', '--no-progress', '--verify', hex(APP_ADDRESS), str(image)]
    result = subprocess.run(command, text=True, capture_output=True, timeout=max(120, timeout*10))
    if result.returncode:
        raise RuntimeError('esptool failed; board may remain in download mode:\n'+result.stdout+result.stderr)
    after = wait_running(before['device_id'], timeout, expect_firmware)
    return {'success': True, 'image': str(image), 'image_sha256': digest, 'port': port,
            'before': before, 'after': after, 'esptool': result.stdout+result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', help='Board MAC identity, required if several microphones are connected')
    parser.add_argument('--timeout', type=float, default=15)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('stats', 'bypass-on', 'bypass-off', 'bootloader'):
        sub.add_parser(name)
    flash = sub.add_parser('flash')
    flash.add_argument('--image', type=Path, required=True)
    flash.add_argument('--expect-firmware')
    flash.add_argument('--log', type=Path, help='Save before/after states and esptool verification output')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    log_created = False
    try:
        if args.command == 'flash':
            if args.log:
                args.log.parent.mkdir(parents=True, exist_ok=True)
                # Prove the requested evidence path is writable before rebooting.
                with args.log.open('x') as output:
                    output.write('{}\n')
                log_created = True
            report = flash_firmware(args.image, args.serial, args.timeout, args.expect_firmware)
            if args.log:
                args.log.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report, indent=2))
        else:
            target, status = device(args.serial)
            if args.command == 'stats':
                print(json.dumps(status, indent=2))
            elif args.command == 'bootloader':
                print(request_download(target, status, args.timeout))
            else:
                bypass = int(args.command == 'bypass-on')
                target.ctrl_transfer(0x40, 0x52, bypass, 0, None, timeout=2000)
                actual = read_stats(target)
                if actual.get('bypass') != bypass:
                    raise RuntimeError('Bypass acknowledgement disagrees with requested value')
                print(json.dumps(actual, indent=2))
    except Exception as error:
        if log_created:
            args.log.write_text(json.dumps({'success': False, 'error': str(error)}, indent=2)+'\n')
        parser.exit(1, str(error)+'\n')


if __name__ == '__main__':
    main()
