# XIAO ESP32-S3 + XVF3800 CH0 USB microphone

This example runs the frozen LBMCRN v1.0 INT16 model on a Seeed Studio XIAO
ESP32-S3. The XVF3800 supplies a 16 kHz I2S stream; the XIAO takes the first
(left) slot, enhances it with LBMCRN, and exposes mono 16 kHz PCM16 audio over
TinyUSB UAC2. A vendor control request can hand the USB PHY back to the
hardware Serial/JTAG controller, enter the ESP32-S3 ROM downloader, flash and
verify a new application, and return to audio processing without a button or
cable change.

The firmware identity reported by the device is `xvf16-uac-r5`. The example
keeps the accepted r5 build switches: `release` mode, `all_psram` GRU profile
(shared lookup tables and GRU work arrays in PSRAM), shared GRU lookup tables,
arithmetic PReLU, and the frozen 512/256 STFT window.

The firmware now consumes the standalone
[`components/lbmcrn`](../../components/lbmcrn) component instead of the inline
engine. Output alignment follows `stream/streamer.py`: the first 256-sample hop
is a causal warm-up with no valid output, the following hops emit 256 samples
each, and PCM16 conversion uses `clip(rint(float64(y) * 32768), -32768, 32767)`.
The componentized build has its own on-device acceptance in
[Verification and acceptance](#verification-and-acceptance); the historical
inline-engine r5 numbers are kept in a separate subsection.

## Hardware and wiring

- Seeed Studio XIAO ESP32-S3 (240 MHz CPU, 80 MHz octal PSRAM, 16 MiB flash).
- XVF3800 running the official `respeaker_44mm_i2s_c16k2ch_v1.0.0.bin` 16 kHz
  I2S firmware.
- The XIAO is the I2S slave. BCLK is GPIO8, WS GPIO7 and DIN GPIO43.
- XVF3800 control I2C uses SDA GPIO5, SCL GPIO6 and address `0x2c`.
- The firmware measures WS and BCLK before choosing 16-bit or 32-bit stereo
  slots. In the accepted configuration the slots are 32-bit and CH0 PCM16 is
  obtained by shifting the left word right by 16 bits, preserving the input
  level.

The USB audio device enumerates as VID:PID `303a:8000`, product
`LBMCRN XVF3800 CH0`, one mono 16 kHz PCM16 input. In download mode the same
board enumerates as `303a:1001` with the board MAC as its serial number.

## Signal path

Input queuing, model processing and USB transmission are independent tasks.
Inference continues when the host is not recording. USB output is the enhanced
signal by default; the `bypass` vendor command switches the output to raw CH0
while inference keeps running.

The network uses a 512-point STFT and 256-sample hops. A 16 ms hop is a frame
period, not a measured acoustic end-to-end latency. The component returns no
valid samples for the first hop (causal warm-up); the audio task writes one
silent hop to keep the USB stream paced and excludes that hop from the
steady-state over-deadline counter.

## Repository layout

```text
examples/xiao_xvf3800_uac/
  build.sh                  thin idf.py build wrapper
  firmware/
    CMakeLists.txt          standard ESP-IDF project file (PROJECT_VER=xvf16-uac-r5)
    partitions.csv          app at 0x10000, models at 0x610000
    sdkconfig.defaults      minimal ESP-IDF 5.5.5 project defaults
    main/                   firmware sources, Kconfig.projbuild, and component manifest
    components/usb_device_uac/  Espressif UAC 1.3.2 plus the r5 patches
  host/
    device.py               stats, bypass, bootloader and flash/verify tool
    device.sh               isolated uv runner for device.py
    requirements.txt        pyusb 1.3.1 and esptool 4.12.0
```

The shared dependencies are at the repository root:

```text
components/esp-dl/          ESP-DL 3.3.14 with the r5 kernels/placement switches
components/kissfft/         vendored KISS FFT 131.1.0 (BSD-3-Clause)
components/lbmcrn/          standalone LBMCRN inference component (with Kconfig & idf_component.yml)
```

`firmware/main/idf_component.yml` consumes `components/lbmcrn` via the ESP-IDF
Component Manager (`override_path: "../../../../components/lbmcrn"`) and pins
`espressif/tinyusb` (`0.19.0~3`). `components/lbmcrn/idf_component.yml`
transitively resolves `esp-dl`, `kissfft`, and the pinned ESP-DL registry
dependencies (`espressif/dl_fft`, `espressif/esp_new_jpeg`,
`espressif/cmake_utilities`). The board-specific `usb_device_uac` component
remains under `firmware/components/`.

The unit tests for the host tool live at
[`tests/test_xiao_xvf3800_uac_device.py`](../../tests/test_xiao_xvf3800_uac_device.py).

## Build

Use ESP-IDF 5.5.x (the accepted build used 5.5.5). Source `export.sh`, then run
standard ESP-IDF commands from `examples/xiao_xvf3800_uac/firmware`:

```sh
cd examples/xiao_xvf3800_uac/firmware
idf.py set-target esp32s3
idf.py build
```

This produces `examples/xiao_xvf3800_uac/firmware/build/lbmcrn_xvf16_uac.bin`
with the frozen `xvf16-uac-r5` recipe out of the box (no extra `-D` flags
needed).

A thin wrapper script is also available from the repository root (defaults to
`examples/xiao_xvf3800_uac/build`, overridable via `LBMCRN_BUILD_DIR`):

```sh
bash examples/xiao_xvf3800_uac/build.sh set-target esp32s3
bash examples/xiao_xvf3800_uac/build.sh build
```

### Kconfig menus

Project and component options can be inspected or adjusted via
`idf.py menuconfig`:

- **LBMCRN Audio Denoiser** (`components/lbmcrn/Kconfig`): GRU memory placement
  profile (`all_psram` default), r5 kernel optimizations, diagnostic build mode,
  and analysis window source.
- **LBMCRN XIAO XVF3800 UAC Configuration** (`firmware/main/Kconfig.projbuild`):
  XIAO ESP32-S3 I2S GPIOs (BCLK=8, WS=7, DIN=43), XVF3800 control I2C GPIOs
  (SDA=5, SCL=6, address `0x2c`), and model partition label (`models`).
- **USB Device UAC Configuration** (`firmware/components/usb_device_uac/Kconfig`):
  USB VID/PID, descriptor strings, 16 kHz mono mic rate, and TinyUSB/UAC task
  priorities and core affinity.

On the first build the ESP-IDF Component Manager materializes `espressif/tinyusb`
(`0.19.0~3`), `espressif/dl_fft` (`0.8.0`), `espressif/esp_new_jpeg` (`1.0.2`),
and `espressif/cmake_utilities` (`1.4.1`) into `firmware/managed_components/`;
generated `managed_components/`, `sdkconfig`, `sdkconfig.old`,
`dependencies.lock`, and `build/` are ignored by git.

The build writes the application to `build/lbmcrn_xvf16_uac.bin`. The earlier
inline-engine r5 image was 1,130,112 bytes with SHA-256
`aa85bd6aafbb88641023bd3acea07aac82b69a36c3b5b04bbeb6597fce09999f`.
The componentized build in this tree is 1,124,016 bytes (`0x1126B0`) with a
different SHA-256. The application descriptor still reports
`xvf16-uac-r5` for host-tool compatibility, but this binary is not the accepted
r5 image and its hardware numbers have not been re-measured.

## Model and partition layout

The firmware loads the model from the `models` data partition by label; no file
system is involved. The partition table is:

| Partition | Type | Offset | Size |
| --- | --- | ---: | ---: |
| `factory` app | app | `0x10000` | `0x600000` |
| `models` | data | `0x610000` | `0x1f0000` |

The model must be the repository artifact
[`checkpoints/lbmcrn-v1.0-int16.espdl`](../../checkpoints/lbmcrn-v1.0-int16.espdl):
133,680 bytes, SHA-256
`9b425160c2125002b79528fc846c9b934488a4292d4953ac4409b8c6eee1cfc9`.
It is the pure-backbone INT16 package with `all_psram` placement and arithmetic
PReLU.

### First provisioning

A board that does not yet contain the r5 partition table must be programmed
once with the bootloader, partition table, application and model. Put the board
in ROM download mode, replace `<PORT>` with its serial port, and run:

```sh
python -m esptool --chip esp32s3 -p <PORT> -b 921600 write_flash \
  0x0      examples/xiao_xvf3800_uac/build/bootloader/bootloader.bin \
  0x8000   examples/xiao_xvf3800_uac/build/partition_table/partition-table.bin \
  0x10000  examples/xiao_xvf3800_uac/build/lbmcrn_xvf16_uac.bin \
  0x610000 checkpoints/lbmcrn-v1.0-int16.espdl
```

Normal r5 upgrades only rewrite the application at `0x10000` and leave the
partition table and model untouched. The host `flash` command below implements
that path.

## Host recording

Select **LBMCRN XVF3800 CH0** in the host recorder. On Linux:

```sh
arecord -D hw:CH0,0 -f S16_LE -r 16000 -c 1 -d 30 enhanced.wav
```

The device name depends on the local sound server and ALSA configuration; use
`arecord -l` to find the card. The vendor control and flashing tool needs
Python 3.10 or later and the pinned packages:

```sh
python -m pip install -r examples/xiao_xvf3800_uac/host/requirements.txt
python examples/xiao_xvf3800_uac/host/device.py stats
python examples/xiao_xvf3800_uac/host/device.py bypass-on
python examples/xiao_xvf3800_uac/host/device.py bypass-off
```

If `uv` is installed, the same commands run in an isolated environment with the
pinned packages and without sourcing ESP-IDF:

```sh
bash examples/xiao_xvf3800_uac/host/device.sh stats
```

`stats` reports measured clocks, channel routes, frame counters, input drops,
compute timing, USB buffer counters, free heap and bypass state. Use counter
differences during an established recording when checking transport stability:
the overflow counter is conditioned on a recent USB callback and can count
queue discard at capture close.

### Application update

With the microphone running, request an application update with a fresh log
path for each run:

```sh
python examples/xiao_xvf3800_uac/host/device.py --serial <BOARD_MAC> flash \
  --image examples/xiao_xvf3800_uac/build/lbmcrn_xvf16_uac.bin \
  --expect-firmware xvf16-uac-r5 \
  --log /tmp/lbmcrn-flash-result.json
```

The helper checks the image before touching the board: ESP32-S3 chip type,
application descriptor, image checksum, appended SHA-256, size against the
factory app partition, and the installed esptool version. It requires
`303a:1001` plus the exact board MAC on the download port, uses
`--before usb_reset`, writes and verifies only `0x10000`, then waits for the
same MAC to return at stage 3 with processed audio frames. `--serial` can be
omitted only when exactly one microphone is connected. `bootloader` alone
leaves the board in ROM waiting for a programmer; `flash` performs the complete
return to audio. Existing log files are never overwritten.

## Maintenance protocol and recovery

The download request is a vendor OUT control transfer with exactly
`bmRequestType=0x40`, `bRequest=0x54`, `wValue=0xb007`, `wIndex=1` and
`wLength=0`. The firmware schedules a reboot only after TinyUSB reports
`CONTROL_STAGE_ACK`; wrong fields stall the request without rebooting. `stats`
advertises `download_protocol=1` and the unique `device_id` (base MAC). Older
firmware without this protocol is rejected by the host before a download
command is sent.

The maintenance task waits for model startup, I2S receive and processing tasks
to quiesce, disables I2S, stops the UAC tasks and releases the OTG PHY. It
resets and gates OTG, restores the hardware Serial/JTAG pad routing, forces a
host-visible disconnect interval and reconnects as `303a:1001`. It then sets the
ROM download flag and restarts. Normal updates do not rely on a host bus reset
or on catching a startup window.

USB control starts before model loading and keeps a 1.5 s maintenance window.
A reset during model initialization leaves an RTC guard; the next software boot
keeps USB control alive at stage 94 instead of repeating the model-startup
failure. A cold power-up retries normal initialization. If task quiescence does
not complete within five seconds, the firmware keeps USB control available at
stage 96 instead of handing over an active audio pipeline.

| Stage | Meaning |
| ---: | --- |
| 1 | Model/component initialisation started |
| 2 | Waiting for a valid I2S WS/BCLK rate |
| 3 | Audio running |
| 90 | Component creation or application buffer allocation failed |
| 91 | I2S receive buffer allocation failed |
| 92 | Unsupported I2S slot width |
| 93 | I2S channel start failed |
| 94 | Previous model-startup reset guard is active |
| 95 | `lbmcrn::process_256()` returned an error |
| 96 | Maintenance quiescence timed out |

The controller handoff follows the ESP32-S3 approach used by Arduino-ESP32
3.3.5 (`usb_switch_to_cdc_jtag()`), adapted to ESP-IDF 5.5.5 without depending
on Arduino. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Verification and acceptance

The host tool has 17 safety unit tests covering image validation, protocol
matching, board selection, esptool version checks, failure evidence and
recovery reporting, plus two checks of the isolated `uv` runner. They run
without hardware:

```sh
python tests/test_xiao_xvf3800_uac_device.py -v
```

Tests that need optional host packages skip with a clear reason when
`pyserial`/`esptool` are absent, so the repository CI remains independent of
the USB tooling. To run every test with the isolated pinned environment:

```sh
uv run --no-project --with-requirements examples/xiao_xvf3800_uac/host/requirements.txt \
  --python 3.12 python tests/test_xiao_xvf3800_uac_device.py -v
```

### Componentized build (current tree)

- `python3 -m unittest tests/test_cpp_component.py -v`: 3/3 passing, including
  the `-O2` zero-real-time-allocation build and the ASan/UBSan build.
- Clean ESP-IDF 5.5.5 build of this example with the top-level `components/`
  layout: zero errors, application 1,124,016 B (`0x1126B0`), same partition
  table.
- Two consecutive USB-triggered download/flash/verify/audio-recovery cycles
  passed against this binary. After each cycle the board returned at stage 3
  with `processed_frames > 0`, `bypass = 0`, zero `over_hop`, and mean/max
  compute of 9.156/9.157 ms and 9.176/9.177 ms respectively.
- `bypass-on` reported `bypass = 1`; `bypass-off` returned `bypass = 0`
  (stage 3 throughout).
- A 300 s / 4,800,000-sample `arecord` capture completed with exit code 0,
  zero xrun markers, zero clipped samples (peak 5,195, RMS 196.68). Over the
  t≈5 s to t≈295 s steady window, the increments in `rx_errors`,
  `dma_overruns`, `input_drops`, `over_hop`, `usb_underflows` and
  `usb_overflows` were all zero; 18,585 frames were processed. Steady compute
  was 9.378 ms mean and 9.635 ms maximum per 16 ms hop; free heap was
  267,091 B internal and 7,029,720 B PSRAM at both snapshots. The final
  snapshot was stage 3, `bypass = 0`.
- The 9.378/9.635 ms figures are per-hop processing times over the 16 ms hop
  period, not CPU utilization; the hop period is not an acoustic end-to-end
  latency. Free-heap values are snapshots, not model memory increments.
- This is a **2-cycle** USB regression plus one 300 s capture, not the
  historical 10-cycle r5 acceptance. The component also changes output
  alignment (one-hop startup) and PCM16 rounding, so the historical numbers
  below do not apply to this binary.

### Historical r5 acceptance (previous inline-engine binary)

The earlier accepted r5 run on the board used for this example completed ten
consecutive USB-triggered download/flash/verify/audio-state cycles. The last
nine cycles each added a 2 s / 32,000-sample recording with zero I2S errors,
DMA overruns, input drops, model over-deadline frames or USB underflows; each
cycle took about 16.21–16.26 s including the recording, which is not a pure
flash time. A final 300 s / 4,800,000-sample recording passed with zero
steady-state transport or compute errors and no clipping. These are acceptance
results for that board and firmware, not a guarantee for every host or cable.

Frame-period accounting from the accepted run: the model averaged 9.225 ms per
16 ms hop (maximum 9.594 ms), i.e. about 57.66% of the frame period. This is a
processing-duty estimate, not an independent CPU-utilization measurement, and
the 16 ms hop is not an acoustic end-to-end latency. The reported free heap is
a snapshot, not a model memory increment.

Not covered by the acceptance run: Windows or macOS hosts, deliberate
bad-model crash injection, power loss during flashing, and multi-hour recording
with the maintenance path active.

## Licenses

The example code is covered by the repository MIT license. Vendored and pinned
third-party components keep their own licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).