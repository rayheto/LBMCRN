idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES
        lbmcrn
        esp_timer
        esp_psram
        esp_driver_i2s
        esp_driver_i2c
        esp_driver_pcnt
        esp_driver_gpio
        esp_hw_support
        spi_flash
        usb_device_uac
        espressif__tinyusb
)
