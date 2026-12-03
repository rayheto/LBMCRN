#pragma once

#include "driver/gpio.h"
#include "esp_private/periph_ctrl.h"
#include "esp_rom_sys.h"
#include "esp32s3/rom/usb/chip_usb_dw_wrapper.h"
#include "hal/clk_gate_ll.h"
#include "hal/usb_serial_jtag_ll.h"
#include "soc/rtc_cntl_reg.h"
#include "soc/usb_serial_jtag_reg.h"

// ESP-IDF 5.5 / ESP32-S3 adaptation of the controller handoff used by
// Espressif's Arduino core usb_switch_to_cdc_jtag(), version 3.3.5:
// https://github.com/espressif/arduino-esp32/blob/3.3.5/cores/esp32/esp32-hal-tinyusb.c
// UAC descriptors differ from ROM descriptors: do not request USB persistence.
[[noreturn]] inline void enter_usb_rom_download() {
    ESP_ERROR_CHECK(uac_device_release_for_download());
    PERIPH_RCC_ATOMIC() {
        periph_ll_reset(PERIPH_USB_MODULE);
        periph_ll_disable_clk_set_rst(PERIPH_USB_MODULE);
        usb_serial_jtag_ll_enable_bus_clock(true);
        usb_serial_jtag_ll_reset_register();
    }

    // Disconnect both old owners of the pads, then give the host a real SE0
    // interval. Merely leaving TinyUSB's soft-disconnect set strands ROM USB.
    CLEAR_PERI_REG_MASK(RTC_CNTL_USB_CONF_REG,
        RTC_CNTL_SW_HW_USB_PHY_SEL | RTC_CNTL_SW_USB_PHY_SEL | RTC_CNTL_USB_PAD_ENABLE);
    usb_serial_jtag_ll_phy_enable_external(false);
    usb_serial_jtag_ll_phy_enable_pad(false);
    gpio_config_t pins{};
    pins.pin_bit_mask = (1ULL << GPIO_NUM_19) | (1ULL << GPIO_NUM_20);
    pins.mode = GPIO_MODE_OUTPUT_OD;
    ESP_ERROR_CHECK(gpio_set_level(GPIO_NUM_19, 0));
    ESP_ERROR_CHECK(gpio_set_level(GPIO_NUM_20, 0));
    ESP_ERROR_CHECK(gpio_config(&pins));
    vTaskDelay(pdMS_TO_TICKS(250));

    usb_serial_jtag_pull_override_vals_t defaults{};
    defaults.dp_pu = 1;
    usb_serial_jtag_ll_phy_enable_pull_override(&defaults);
    usb_serial_jtag_ll_phy_disable_pull_override();
    usb_serial_jtag_ll_disable_intr_mask(USB_SERIAL_JTAG_LL_INTR_MASK);
    usb_serial_jtag_ll_clr_intsts_mask(USB_SERIAL_JTAG_LL_INTR_MASK);
    usb_serial_jtag_ll_ena_intr_mask(USB_SERIAL_JTAG_INTR_BUS_RESET);
    chip_usb_set_persist_flags(0);
    REG_SET_BIT(RTC_CNTL_OPTION1_REG, RTC_CNTL_FORCE_DOWNLOAD_BOOT);
    usb_serial_jtag_ll_phy_enable_pad(true);

    // Hardware CDC/JTAG enumerates without an application USB task. Poll its
    // reset flag instead of installing another interrupt driver just to reboot.
    const int64_t deadline = esp_timer_get_time() + 1000000;
    while (!(usb_serial_jtag_ll_get_intsts_mask() & USB_SERIAL_JTAG_INTR_BUS_RESET)
           && esp_timer_get_time() < deadline) {
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    usb_serial_jtag_ll_disable_intr_mask(USB_SERIAL_JTAG_LL_INTR_MASK);
    esp_rom_install_channel_putc(1, nullptr);
    esp_rom_install_channel_putc(2, nullptr);
    esp_restart();
}
