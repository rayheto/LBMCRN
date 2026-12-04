#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>

#include "sdkconfig.h"
#include "driver/i2s_std.h"
#include "driver/i2c_master.h"
#include "driver/pulse_cnt.h"
#include "esp_heap_caps.h"
#include "esp_attr.h"
#include "esp_mac.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "hal/usb_serial_jtag_ll.h"
#include "soc/rtc_cntl_reg.h"
#include "soc/soc.h"
#include "tusb.h"
#include "usb_device_uac.h"
#include "lbmcrn_component.h"
#include "usb_download.hpp"

namespace {
constexpr int SAMPLE_RATE = 16000;
constexpr int AUDIO_HOP = 256;
constexpr int FRAME_COUNT = 8;
constexpr int USB_RING_SAMPLES = 2048;
constexpr gpio_num_t BCLK = static_cast<gpio_num_t>(CONFIG_LBMCRN_XIAO_I2S_BCLK_GPIO);
constexpr gpio_num_t WS = static_cast<gpio_num_t>(CONFIG_LBMCRN_XIAO_I2S_WS_GPIO);
constexpr gpio_num_t DIN = static_cast<gpio_num_t>(CONFIG_LBMCRN_XIAO_I2S_DIN_GPIO);

struct AudioFrame {
    int16_t pcm[AUDIO_HOP];
};
struct Telemetry {
    std::atomic<unsigned> stage{0};
    std::atomic<unsigned> rx_frames{0}, processed_frames{0}, over_hop{0};
    std::atomic<unsigned> rx_errors{0}, dma_overruns{0}, input_drops{0};
    std::atomic<unsigned> usb_samples{0}, usb_underflows{0}, usb_overflows{0};
    std::atomic<unsigned> compute_max_us{0};
    std::atomic<unsigned> input_peak{0}, output_peak{0}, input_rms{0}, output_rms{0};
    std::atomic<unsigned> bclk_hz{0}, ws_hz{0}, slot_bits{0};
    std::atomic<unsigned> last_usb_ms{0}, bypass{0}, reboot_requested{0};
    int version[3] = {-1, -1, -1};
    int left[2] = {-1, -1}, right[2] = {-1, -1};
};
Telemetry stats;
std::atomic<bool> stopping{false}, startup_idle{false}, rx_idle{true}, process_idle{true};
RTC_NOINIT_ATTR uint32_t model_boot_guard;
constexpr uint32_t MODEL_BOOT_MAGIC = 0x4c424d35;
constexpr uint16_t DOWNLOAD_MAGIC = 0xb007, DOWNLOAD_PROTOCOL = 1;
char device_id[18]{};
lbmcrn::Instance *engine = nullptr;
AudioFrame *frames = nullptr;
QueueHandle_t free_frames = nullptr, input_frames = nullptr;
i2s_chan_handle_t rx_channel = nullptr;
int16_t *usb_ring = nullptr;
size_t ring_read = 0, ring_count = 0;
portMUX_TYPE ring_lock = portMUX_INITIALIZER_UNLOCKED;
portMUX_TYPE compute_lock = portMUX_INITIALIZER_UNLOCKED;
uint64_t compute_total_us = 0;
unsigned compute_frames = 0;
unsigned boot_ms = 0;

void update_max(std::atomic<unsigned> &value, unsigned supplied) {
    unsigned prior = value.load();
    while (supplied > prior && !value.compare_exchange_weak(prior, supplied)) {}
}

bool xvf_read(i2c_master_dev_handle_t device, uint8_t resource, uint8_t command,
              uint8_t *data, size_t count) {
    uint8_t request[] = {resource, uint8_t(command | 0x80), uint8_t(count + 1)};
    uint8_t reply[17]{};
    for (int attempt = 0; attempt < 10; ++attempt) {
        if (i2c_master_transmit(device, request, sizeof(request), 100) != ESP_OK) return false;
        vTaskDelay(pdMS_TO_TICKS(2));
        if (i2c_master_receive(device, reply, count + 1, 100) != ESP_OK) return false;
        if (reply[0] == 0) {
            std::memcpy(data, reply + 1, count);
            return true;
        }
        if (reply[0] != 64) return false;
        vTaskDelay(pdMS_TO_TICKS(5));
    }
    return false;
}

void identify_xvf() {
    i2c_master_bus_config_t config{};
    config.i2c_port = I2C_NUM_0;
    config.sda_io_num = static_cast<gpio_num_t>(CONFIG_LBMCRN_XIAO_I2C_SDA_GPIO);
    config.scl_io_num = static_cast<gpio_num_t>(CONFIG_LBMCRN_XIAO_I2C_SCL_GPIO);
    config.clk_source = I2C_CLK_SRC_DEFAULT;
    config.glitch_ignore_cnt = 7;
    config.flags.enable_internal_pullup = true;
    i2c_master_bus_handle_t bus = nullptr;
    if (i2c_new_master_bus(&config, &bus) != ESP_OK) return;
    i2c_device_config_t device_config{};
    device_config.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    device_config.device_address = CONFIG_LBMCRN_XIAO_I2C_ADDR;
    device_config.scl_speed_hz = 100000;
    i2c_master_dev_handle_t device = nullptr;
    if (i2c_master_bus_add_device(bus, &device_config, &device) == ESP_OK) {
        uint8_t buffer[3]{};
        if (xvf_read(device, 48, 0, buffer, 3)) {
            for (int i = 0; i < 3; ++i) stats.version[i] = buffer[i];
        }
        if (xvf_read(device, 35, 15, buffer, 2)) {
            stats.left[0] = buffer[0]; stats.left[1] = buffer[1];
        }
        if (xvf_read(device, 35, 19, buffer, 2)) {
            stats.right[0] = buffer[0]; stats.right[1] = buffer[1];
        }
        i2c_master_bus_rm_device(device);
    }
    i2c_del_master_bus(bus);
}

unsigned count_clock(gpio_num_t pin) {
    pcnt_unit_config_t config{};
    config.low_limit = -30000;
    config.high_limit = 30000;
    config.flags.accum_count = true;
    pcnt_unit_handle_t unit = nullptr;
    if (pcnt_new_unit(&config, &unit) != ESP_OK) return 0;
    pcnt_chan_config_t channel_config{};
    channel_config.edge_gpio_num = pin;
    channel_config.level_gpio_num = -1;
    pcnt_channel_handle_t channel = nullptr;
    ESP_ERROR_CHECK(pcnt_new_channel(unit, &channel_config, &channel));
    ESP_ERROR_CHECK(pcnt_channel_set_edge_action(channel, PCNT_CHANNEL_EDGE_ACTION_INCREASE,
                                                PCNT_CHANNEL_EDGE_ACTION_HOLD));
    ESP_ERROR_CHECK(pcnt_unit_add_watch_point(unit, 30000));
    ESP_ERROR_CHECK(pcnt_unit_add_watch_point(unit, -30000));
    ESP_ERROR_CHECK(pcnt_unit_enable(unit));
    ESP_ERROR_CHECK(pcnt_unit_clear_count(unit));
    int64_t start = esp_timer_get_time();
    ESP_ERROR_CHECK(pcnt_unit_start(unit));
    vTaskDelay(pdMS_TO_TICKS(100));
    ESP_ERROR_CHECK(pcnt_unit_stop(unit));
    int64_t elapsed = esp_timer_get_time() - start;
    int count = 0;
    ESP_ERROR_CHECK(pcnt_unit_get_count(unit, &count));
    ESP_ERROR_CHECK(pcnt_unit_disable(unit));
    ESP_ERROR_CHECK(pcnt_del_channel(channel));
    ESP_ERROR_CHECK(pcnt_del_unit(unit));
    return unsigned(int64_t(count) * 1000000 / elapsed);
}

bool IRAM_ATTR rx_overrun(i2s_chan_handle_t, i2s_event_data_t *, void *) {
    stats.dma_overruns.fetch_add(1);
    return false;
}

bool start_i2s(int slot_bits) {
    i2s_chan_config_t channel_config = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_SLAVE);
    channel_config.dma_desc_num = 6;
    channel_config.dma_frame_num = AUDIO_HOP;
    if (i2s_new_channel(&channel_config, nullptr, &rx_channel) != ESP_OK) return false;
    i2s_std_config_t config{};
    config.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE);
    config.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
        slot_bits == 32 ? I2S_DATA_BIT_WIDTH_32BIT : I2S_DATA_BIT_WIDTH_16BIT,
        I2S_SLOT_MODE_STEREO);
    config.gpio_cfg.mclk = I2S_GPIO_UNUSED;
    config.gpio_cfg.bclk = BCLK;
    config.gpio_cfg.ws = WS;
    config.gpio_cfg.dout = I2S_GPIO_UNUSED;
    config.gpio_cfg.din = DIN;
    if (i2s_channel_init_std_mode(rx_channel, &config) != ESP_OK) return false;
    i2s_event_callbacks_t callbacks{};
    callbacks.on_recv_q_ovf = rx_overrun;
    if (i2s_channel_register_event_callback(rx_channel, &callbacks, nullptr) != ESP_OK) return false;
    return i2s_channel_enable(rx_channel) == ESP_OK;
}

void receive_audio(void *) {
    int32_t *buffer = static_cast<int32_t *>(heap_caps_malloc(
        AUDIO_HOP * 2 * sizeof(int32_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!buffer) { stats.stage = 91; rx_idle = true; vTaskDelete(nullptr); return; }
    const size_t bytes_needed = AUDIO_HOP * 2 * (stats.slot_bits.load() / 8);
    while (!stopping) {
        size_t received = 0;
        while (received < bytes_needed && !stopping) {
            size_t bytes = 0;
            esp_err_t error = i2s_channel_read(rx_channel,
                reinterpret_cast<uint8_t *>(buffer) + received,
                bytes_needed - received, &bytes, 100);
            received += bytes;
            if (error != ESP_OK && received < bytes_needed) ++stats.rx_errors;
        }
        if (stopping) break;
        ++stats.rx_frames;
        unsigned frame = 0;
        if (xQueueReceive(free_frames, &frame, 0) != pdTRUE) {
            ++stats.input_drops;
            continue;
        }
        // CH0 is the first/left I2S slot. Preserve the original signal level.
        if (stats.slot_bits == 32) {
            for (int i = 0; i < AUDIO_HOP; ++i) frames[frame].pcm[i] = int16_t(buffer[2 * i] >> 16);
        } else {
            const int16_t *samples = reinterpret_cast<const int16_t *>(buffer);
            for (int i = 0; i < AUDIO_HOP; ++i) frames[frame].pcm[i] = samples[2 * i];
        }
        if (xQueueSend(input_frames, &frame, 0) != pdTRUE) {
            ++stats.input_drops;
            xQueueSend(free_frames, &frame, 0);
        }
    }
    heap_caps_free(buffer);
    rx_idle = true;
    vTaskDelete(nullptr);
}

void ring_write(const int16_t *samples, size_t count) {
    portENTER_CRITICAL(&ring_lock);
    if (ring_count + count > USB_RING_SAMPLES) {
        size_t discard = ring_count + count - USB_RING_SAMPLES;
        ring_read = (ring_read + discard) % USB_RING_SAMPLES;
        ring_count -= discard;
        unsigned now = unsigned(esp_timer_get_time() / 1000);
        if (now - stats.last_usb_ms.load() < 100) ++stats.usb_overflows;
    }
    for (size_t i = 0; i < count; ++i) {
        usb_ring[(ring_read + ring_count) % USB_RING_SAMPLES] = samples[i];
        ++ring_count;
    }
    portEXIT_CRITICAL(&ring_lock);
}

void process_audio(void *) {
    int16_t output[AUDIO_HOP];
    while (!stopping) {
        unsigned frame = 0;
        if (xQueueReceive(input_frames, &frame, pdMS_TO_TICKS(50)) != pdTRUE) continue;
        const int16_t *input = frames[frame].pcm;
        int64_t start = esp_timer_get_time();
        size_t out_samples = 0;
        const lbmcrn::Status status = lbmcrn::process_256(engine, input, output, &out_samples);
        unsigned elapsed = unsigned(esp_timer_get_time() - start);
        if (status != lbmcrn::Status::kOk) {
            stats.stage = 95;
            std::memset(output, 0, sizeof(output));
            out_samples = 0;
        }
        // The component's first hop is the one-hop causal warm-up and emits
        // no audio. Keep the USB stream paced with one silent hop; the hop is
        // excluded from the steady-state mean/max/over-deadline counters.
        const bool startup_hop = (out_samples == 0);
        if (startup_hop) {
            std::memset(output, 0, sizeof(output));
        } else {
            portENTER_CRITICAL(&compute_lock);
            compute_total_us += elapsed;
            ++compute_frames;
            portEXIT_CRITICAL(&compute_lock);
            update_max(stats.compute_max_us, elapsed);
            if (elapsed > 16000) ++stats.over_hop;
        }
        uint64_t input_energy = 0, output_energy = 0;
        unsigned input_peak = 0, output_peak = 0;
        for (int i = 0; i < AUDIO_HOP; ++i) {
            input_energy += int64_t(input[i]) * input[i];
            output_energy += int64_t(output[i]) * output[i];
            input_peak = std::max(input_peak, unsigned(std::abs(int(input[i]))));
            output_peak = std::max(output_peak, unsigned(std::abs(int(output[i]))));
        }
        stats.input_rms = unsigned(std::sqrt(double(input_energy) / AUDIO_HOP));
        stats.output_rms = unsigned(std::sqrt(double(output_energy) / AUDIO_HOP));
        update_max(stats.input_peak, input_peak);
        update_max(stats.output_peak, output_peak);
        ring_write(stats.bypass ? input : output, AUDIO_HOP);
        ++stats.processed_frames;
        xQueueSend(free_frames, &frame, portMAX_DELAY);
    }
    process_idle = true;
    vTaskDelete(nullptr);
}

esp_err_t read_usb_audio(uint8_t *buffer, size_t bytes, size_t *bytes_read, void *) {
    if (stats.processed_frames.load() == 0 || stopping) {
        std::memset(buffer, 0, bytes);
        *bytes_read = bytes;
        return ESP_OK;
    }
    const size_t requested = bytes / sizeof(int16_t);
    auto *output = reinterpret_cast<int16_t *>(buffer);
    unsigned now = unsigned(esp_timer_get_time() / 1000);
    bool new_capture = now - stats.last_usb_ms.load() > 100;
    stats.last_usb_ms = now;
    portENTER_CRITICAL(&ring_lock);
    if (new_capture && ring_count > 512) {
        ring_read = (ring_read + ring_count - 512) % USB_RING_SAMPLES;
        ring_count = 512;
    }
    size_t available = std::min(requested, ring_count);
    for (size_t i = 0; i < available; ++i) output[i] = usb_ring[(ring_read + i) % USB_RING_SAMPLES];
    ring_read = (ring_read + available) % USB_RING_SAMPLES;
    ring_count -= available;
    portEXIT_CRITICAL(&ring_lock);
    if (available < requested) {
        std::memset(output + available, 0, (requested - available) * sizeof(int16_t));
        if (stats.processed_frames > 10) ++stats.usb_underflows;
    }
    stats.usb_samples.fetch_add(requested);
    *bytes_read = bytes;
    return ESP_OK;
}

void supervisor(void *) {
    while (true) {
        if (stats.reboot_requested.exchange(0)) {
            stats.stage = 10;
            stopping = true;
            const int64_t deadline = esp_timer_get_time() + 5000000;
            while (!(startup_idle && rx_idle && process_idle)
                   && esp_timer_get_time() < deadline) vTaskDelay(pdMS_TO_TICKS(10));
            if (!(startup_idle && rx_idle && process_idle)) {
                stats.stage = 96;  // USB control stays available; no unsafe PHY handoff.
                continue;
            }
            if (rx_channel) i2s_channel_disable(rx_channel);
            model_boot_guard = 0; // Intentional maintenance is not a model-startup crash.
            stats.stage = 11;
            enter_usb_rom_download();
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}
} // namespace

extern "C" bool tud_vendor_control_xfer_cb(uint8_t rhport, uint8_t stage,
                                          tusb_control_request_t const *request) {
    static char reply[1800];
    if (request->bRequest == 0x54) {
        if (request->bmRequestType != 0x40 || request->wValue != DOWNLOAD_MAGIC ||
            request->wIndex != DOWNLOAD_PROTOCOL || request->wLength != 0) return false;
        if (stage == CONTROL_STAGE_ACK) stats.reboot_requested = 1;
        return stage == CONTROL_STAGE_SETUP ? tud_control_status(rhport, request) : true;
    }
    if (stage != CONTROL_STAGE_SETUP) return true;
    if (request->bRequest == 0x51 && request->bmRequestType_bit.direction) {
        size_t queued;
        portENTER_CRITICAL(&ring_lock);
        queued = ring_count;
        portEXIT_CRITICAL(&ring_lock);
        unsigned processed = stats.processed_frames.load();
        portENTER_CRITICAL(&compute_lock);
        uint64_t total_us = compute_total_us;
        unsigned compute_count = compute_frames;
        portEXIT_CRITICAL(&compute_lock);
        int length = snprintf(reply, sizeof(reply),
            "{\"firmware\":\"xvf16-uac-r5\",\"device_id\":\"%s\",\"download_protocol\":1,\"stage\":%u,\"uptime_ms\":%u,\"sample_rate\":16000,\"channel\":0,"
            "\"bclk_hz\":%u,\"ws_hz\":%u,\"slot_bits\":%u,"
            "\"version\":[%d,%d,%d],\"route_ch0\":[%d,%d],\"route_ch1\":[%d,%d],"
            "\"rx_frames\":%u,\"processed_frames\":%u,\"rx_errors\":%u,\"dma_overruns\":%u,\"input_drops\":%u,"
            "\"over_hop\":%u,\"mean_compute_us\":%u,\"max_compute_us\":%u,"
            "\"usb_samples\":%u,\"usb_underflows\":%u,\"usb_overflows\":%u,\"queued_samples\":%u,"
            "\"input_peak\":%u,\"output_peak\":%u,\"input_rms\":%u,\"output_rms\":%u,"
            "\"free_internal\":%u,\"free_psram\":%u,\"bypass\":%u}",
            device_id, stats.stage.load(), unsigned(esp_timer_get_time()/1000)-boot_ms,
            stats.bclk_hz.load(), stats.ws_hz.load(), stats.slot_bits.load(),
            stats.version[0],stats.version[1],stats.version[2],
            stats.left[0],stats.left[1],stats.right[0],stats.right[1],
            stats.rx_frames.load(),processed,stats.rx_errors.load(),stats.dma_overruns.load(),stats.input_drops.load(),
            stats.over_hop.load(),compute_count?unsigned(total_us/compute_count):0,stats.compute_max_us.load(),
            stats.usb_samples.load(),stats.usb_underflows.load(),stats.usb_overflows.load(),unsigned(queued),
            stats.input_peak.load(),stats.output_peak.load(),stats.input_rms.load(),stats.output_rms.load(),
            unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT)),
            unsigned(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),stats.bypass.load());
        return tud_control_xfer(rhport, request, reply, std::min(int(sizeof(reply)-1),length));
    }
    if (request->bRequest == 0x52 && !request->bmRequestType_bit.direction) {
        if (request->wValue > 1) return false;
        stats.bypass = request->wValue;
        return tud_control_status(rhport,request);
    }
    return false;
}

void initialize_audio() {
    printf("LBM_BOOT model init\n");fflush(stdout);
    stats.stage = 1;
    lbmcrn::Config config;
    config.model_source = lbmcrn::ModelSource::kFlashPartition;
    config.partition_label = CONFIG_LBMCRN_XIAO_MODEL_PARTITION;
    config.param_copy = true;
    config.runtime_mode = lbmcrn::RuntimeMode::kSingleCore;
    if (lbmcrn::create_and_init(&engine, config) != lbmcrn::Status::kOk) {
        stats.stage = 90;
        return;
    }
    if (stopping) {
        lbmcrn::destroy(engine);
        engine = nullptr;
        return;
    }
    printf("LBM_BOOT model loaded\n");fflush(stdout);
    frames = static_cast<AudioFrame *>(heap_caps_calloc(FRAME_COUNT,sizeof(AudioFrame),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
    usb_ring = static_cast<int16_t *>(heap_caps_calloc(USB_RING_SAMPLES,sizeof(int16_t),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
    if (!frames || !usb_ring) { stats.stage = 90; return; }
    free_frames=xQueueCreate(FRAME_COUNT,sizeof(unsigned));
    input_frames=xQueueCreate(FRAME_COUNT,sizeof(unsigned));
    if (!free_frames || !input_frames) { stats.stage = 90; return; }
    for (unsigned i=0;i<FRAME_COUNT;++i) xQueueSend(free_frames,&i,0);
    printf("LBM_BOOT model ready\n");fflush(stdout);
    identify_xvf();
    printf("LBM_BOOT xvf version %d %d %d\n",stats.version[0],stats.version[1],stats.version[2]);fflush(stdout);
    stats.stage = 2;
    while (!stopping) {
        stats.ws_hz = count_clock(WS);
        stats.bclk_hz = count_clock(BCLK);
        if (stats.ws_hz > 15000 && stats.ws_hz < 17000) break;
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    if (stopping) return;
    unsigned bits = unsigned(std::lround(double(stats.bclk_hz.load()) / stats.ws_hz.load() / 2));
    if (bits != 16 && bits != 32) {stats.stage=92; return;}
    stats.slot_bits=bits;
    if (!start_i2s(bits)) {stats.stage=93; return;}
    stats.stage=3;
    process_idle = false;
    rx_idle = false;
    if (xTaskCreatePinnedToCore(process_audio,"lbmcrn",8192,nullptr,8,nullptr,0) != pdPASS) abort();
    if (xTaskCreatePinnedToCore(receive_audio,"i2s_rx",4096,nullptr,9,nullptr,1) != pdPASS) abort();
}

extern "C" void app_main() {
    boot_ms = unsigned(esp_timer_get_time()/1000);
    uint8_t mac[6]{};
    ESP_ERROR_CHECK(esp_efuse_mac_get_default(mac));
    snprintf(device_id, sizeof(device_id), "%02x:%02x:%02x:%02x:%02x:%02x",
        mac[0],mac[1],mac[2],mac[3],mac[4],mac[5]);
    uac_device_config_t usb{};
    usb.input_cb=read_usb_audio;
    printf("LBM_BOOT init UAC\n");fflush(stdout);
    // Let the host observe removal of the ROM USB Serial/JTAG device before
    // handing the shared PHY to TinyUSB with a different descriptor set.
    usb_serial_jtag_ll_phy_enable_pad(false);
    vTaskDelay(pdMS_TO_TICKS(250));
    ESP_ERROR_CHECK(uac_device_init(&usb));
    // ROM download can itself use USB OTG (303a:0009). Detach this controller
    // too, so its cached ROM descriptors cannot survive into the application.
    tud_disconnect();
    vTaskDelay(pdMS_TO_TICKS(250));
    tud_connect();
    if (xTaskCreatePinnedToCore(supervisor,"supervisor",4096,nullptr,3,nullptr,1) != pdPASS) abort();

    // The maintenance endpoint is available before any model allocation/load.
    vTaskDelay(pdMS_TO_TICKS(1500));
    const esp_reset_reason_t reason = esp_reset_reason();
    if (reason == ESP_RST_POWERON || reason == ESP_RST_BROWNOUT || reason == ESP_RST_EXT)
        model_boot_guard = 0;
    if (model_boot_guard == MODEL_BOOT_MAGIC) {
        stats.stage = 94; // A model-startup reset: keep minimal USB maintenance alive.
    } else if (!stopping) {
        model_boot_guard = MODEL_BOOT_MAGIC;
        initialize_audio();
        if (stats.stage == 3) model_boot_guard = 0;
    }
    startup_idle = true;
}
