# Third-party notices for the XIAO ESP32-S3 + XVF3800 UAC example

This example is distributed with the repository's MIT license. It uses the
following third-party components. Versions are pinned in
`firmware/main/idf_component.yml`, or vendored under `components/` at the repository root (board-specific `usb_device_uac` stays under `firmware/components/`).

| Component | Version | License | Source |
| --- | --- | --- | --- |
| ESP-IDF | 5.5.5 | Apache-2.0 | https://github.com/espressif/esp-idf |
| ESP-DL | 3.3.14 + r5 patches | MIT | https://components.espressif.com/components/espressif/esp-dl |
| TinyUSB (Espressif port) | 0.19.0~3 | MIT | https://github.com/espressif/tinyusb |
| dl_fft | 0.8.0 | MIT | https://components.espressif.com/components/espressif/dl_fft |
| esp_new_jpeg | 1.0.2 | ESPRESSIF MIT | https://components.espressif.com/components/espressif/esp_new_jpeg |
| cmake_utilities | 1.4.1 | Apache-2.0 | https://components.espressif.com/components/espressif/cmake_utilities |
| usb_device_uac | 1.3.2 + local patch | Apache-2.0 | https://github.com/espressif/esp-iot-solution/tree/master/components/usb/usb_device_uac |
| KISS FFT | 131.1.0 | BSD-3-Clause | https://github.com/mborgerding/kissfft |
| Arduino-ESP32 (handoff reference) | 3.3.5 | LGPL-2.1 | https://github.com/espressif/arduino-esp32 |

## Notes

- **ESP-DL 3.3.14** is vendored under
  `components/esp-dl/` and keeps its upstream MIT `LICENSE`. The
  upstream package hash is
  `3608ac32875cb7fa93805fba2372619bde3d8a02cee47c622cf5e91a1308fe92`
  and the `esp-dl` commit recorded by the upstream manifest is
  `5acd1c9992af4afb0fa80c221a676982b11381b8`. The vendored copy carries the r5
  kernel and RAM-placement switches used by this firmware: shared/PSRAM GRU
  lookup tables, batched GRU matmuls, grouped MatMul/GEMV paths, unpacked
  time-FC weights, fast integer quantisation/transpose/concat paths, and the
  allocation audit. Only the `esp32s3` prebuilt `fbs_model` archive is kept;
  this example targets ESP32-S3.
- **TinyUSB 0.19.0~3** is the Espressif port recorded at commit
  `ab4a1817907ed865b10a712b5e03e5e0a9902df5`.
- **dl_fft 0.8.0** is recorded at commit
  `1ab1e264d4270bfad6a45760ea19273dca0cedfc`.
- **esp_new_jpeg 1.0.2** is recorded at commit
  `daee964980d14d7fcf9da10821827399ef600577` and carries the ESPRESSIF MIT
  license.
- **cmake_utilities 1.4.1** is recorded at commit
  `da53cfaa90b63085ef21f721f7593b5e2747d448`.
- **usb_device_uac 1.3.2** is vendored under
  `firmware/components/usb_device_uac/` with its Apache-2.0 `license.txt`. The
  local r5 changes are: add `uac_device_release_for_download()` and retain the
  TinyUSB task handle so the maintenance task can suspend the UAC tasks and
  release the OTG PHY before the ROM downloader takes over; use the base MAC as
  the string-descriptor serial number; remove the input-terminal read-back
  control bit from the UAC2 descriptor; propagate `usb_new_phy()` failure; and
  add manifest metadata. The UAC data path is otherwise upstream 1.3.2.
- **KISS FFT 131.1.0** is vendored under `components/kissfft/` at
  upstream commit `8f47a67f595a6641c566087bf5277034be64f24d`. The C sources and
  headers are unchanged; only `CMakeLists.txt` and `UPSTREAM.md` are added. The
  BSD-3-Clause text is in `COPYING` and `LICENSES/BSD-3-Clause`.
- **Arduino-ESP32 3.3.5** is a reference for the USB controller handoff
  sequence (`usb_switch_to_cdc_jtag()` in
  `cores/esp32/esp32-hal-tinyusb.c`). The implementation in
  `firmware/main/usb_download.hpp` is adapted to ESP-IDF 5.5.5; Arduino is not a
  build dependency and no Arduino runtime is linked. Arduino-ESP32 is
  LGPL-2.1; retain its copyright and license terms if the adapted handoff is
  redistributed separately.