// Causal 512/256 STFT + 257->129 band map + ESP-DL mask graph.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <new>

#include "dl_model_base.hpp"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "kiss_fftr.h"
#include "window_ref.h"
#ifdef CAP2_BUILD_TIMING
#include "dl_cap2_profile.hpp"
#include "fbs_model.hpp"
#include "sdkconfig.h"
#include "esp_cpu.h"
#endif

static int arena_bytes=0;
static bool param_copy=true;
static dl::runtime_mode_t run_mode=dl::RUNTIME_MODE_SINGLE_CORE;

namespace {
constexpr int FFT = 512, HOP = 256, BINS = 257, BANDS = 129, LOW = 65, HIGH = 64;
constexpr uint32_t MAGIC = 0x32435041;  // "APC2"

#ifdef CAP2_BUILD_TIMING
// Per-stage accounting for the timing build. Fused stages are marked:
//   A05 holds the merged magnitude/log/phase loop (A05-A07),
//   A14 holds the merged mask-expand + complex multiply loop (A14-A15),
//   A18 holds the merged scale/window/overlap/output loop (A18-A20).
//   A00/A21/A22 live outside process_hop and are reported as not-applicable
//   for the offline serial timing probe.
constexpr int kAStages = 23;
volatile uint32_t g_a_cycles[kAStages];
volatile uint32_t g_a_calls[kAStages];
static uint32_t s_a_t0;
inline uint32_t a_now() { return (uint32_t)esp_cpu_get_cycle_count(); }
inline void a_mark(int stage) {
    uint32_t t = a_now();
    g_a_cycles[stage] += t - s_a_t0;
    ++g_a_calls[stage];
    s_a_t0 = t;
}
inline void a_reset() {
    for (int i = 0; i < kAStages; ++i) { g_a_cycles[i] = 0; g_a_calls[i] = 0; }
    s_a_t0 = a_now();
}
#define A_T0() (s_a_t0 = a_now())
#define A_MARK(i) a_mark(i)
#else
#define A_T0()
#define A_MARK(i)
#endif

struct Stats {
    uint32_t frames;
    uint32_t over_hop;
    uint32_t max_us;
    uint32_t p50_us, p95_us, p99_us;
    uint64_t compute_us;
    int64_t init_us;
    uint32_t internal_free, psram_free;
    uint32_t ctrl_p99_us, ctrl_max_us;
};

struct Cap2 {
    kiss_fftr_cfg fwd = nullptr, inv = nullptr;
    float window[FFT], prev[HOP], overlap[HOP];
    float hi[HIGH][192];
    uint8_t band_begin[HIGH], band_end[HIGH];
    uint8_t expand_begin[192], expand_end[192];
    float feat[3][BANDS];
    float mask[BANDS][2];
    kiss_fft_cpx spec[BINS], filtered[BINS];
    float timebuf[FFT];
    dl::Model *model = nullptr;
    std::vector<std::string> state_ports;
    volatile bool running = false;
    bool bypass = false;
    bool zero_state = false;
    volatile uint32_t ctrl_max = 0, ctrl_count = 0;
    uint32_t ctrl_hist[4096];

#ifdef CAP2_BUILD_CAPTURE
    // Whole-run integer-code dump: per-frame input codes and mask codes.
    bool codes_on = false;
    bool states_on = false;
    int band_exp = 0, mask_exp = 0;
    std::vector<int16_t> codes_bands, codes_mask, states_buf;
    size_t state_off = 0;

    // Detailed single-frame stage snapshot. Vectors live in PSRAM with Cap2.
    int det_target = -1;
    int frame_no = 0;
    bool det_valid = false;
    int det_frame = -1;
    int16_t det_in[HOP];
    float det_prev[HOP], det_x[HOP], det_win[FFT], det_windowed[FFT];
    float det_spec_re[BINS], det_spec_im[BINS];
    float det_high[3][192];
    float det_feat_low[3][LOW];
    float det_feat[3][BANDS];
    int16_t det_band_codes[3 * BANDS];
    int det_band_exp = 0;
    std::vector<int16_t> det_state_in, det_state_out;
    std::vector<int32_t> det_state_in_len, det_state_out_len;
    std::vector<int32_t> det_state_in_exp, det_state_out_exp;
    int16_t det_mask_codes[2 * BANDS];
    int det_mask_exp = 0;
    float det_mask_deq[2][BANDS];
    float det_expand_re[BINS], det_expand_im[BINS];
    float det_filtered_re[BINS], det_filtered_im[BINS];
    float det_irfft[FFT];
    float det_overlap_before[HOP], det_overlap_after[HOP];
    float det_y[HOP];
    int16_t det_out_pcm[HOP];
#endif

    void erb_init() {
#ifdef CAP2_WINDOW_COMPUTED
        constexpr double pi = 3.14159265358979323846;
        // Legacy device computation (double cosine, cast to float). Kept for A/B.
        for (int i = 0; i < FFT; ++i)
            window[i] = (float)std::sqrt(0.5 - 0.5 * std::cos(2 * pi * i / FFT));
#else
        // Frozen reference window: same float32 coefficients as the PyTorch
        // quantised pipeline (torch.hann_window(512).pow(0.5)).
        for (int i = 0; i < FFT; ++i) window[i] = kWindowRef[i];
#endif
        auto hz2erb = [](double hz) { return 21.4 * std::log10(0.00437 * hz + 1); };
        auto erb2hz = [](double e) { return (std::pow(10.0, e / 21.4) - 1) / 0.00437; };
        double low_lim = (double)LOW / FFT * 16000.0;
        double el = hz2erb(low_lim), eh = hz2erb(8000.0);
        int bins[HIGH];
        for (int i = 0; i < HIGH; ++i) {
            double e = el + (eh - el) * i / (HIGH - 1);
            bins[i] = (int)std::lround(erb2hz(e) / 16000.0 * FFT);
        }
        for (int b = 0; b < HIGH; ++b) for (int j = 0; j < 192; ++j) hi[b][j] = 0.f;
        for (int j = bins[0]; j < bins[1]; ++j)
            hi[0][j - LOW] = (bins[1] - j + 1e-12) / (bins[1] - bins[0] + 1e-12);
        for (int b = 0; b < HIGH - 2; ++b) {
            for (int j = bins[b]; j < bins[b + 1]; ++j)
                hi[b + 1][j - LOW] = (j - bins[b] + 1e-12) / (bins[b + 1] - bins[b] + 1e-12);
            for (int j = bins[b + 1]; j < bins[b + 2]; ++j)
                hi[b + 1][j - LOW] = (bins[b + 2] - j + 1e-12) / (bins[b + 2] - bins[b + 1] + 1e-12);
        }
        for (int j = bins[HIGH - 2]; j <= bins[HIGH - 1]; ++j)
            hi[HIGH - 1][j - LOW] = 1.f - hi[HIGH - 2][j - LOW];
        for (int b=0;b<HIGH;++b) {
            int lo=192,up=0;
            for(int j=0;j<192;++j) if(hi[b][j]!=0) {lo=std::min(lo,j);up=j+1;}
            band_begin[b]=lo;band_end[b]=up;
        }
        for (int j=0;j<192;++j) {
            int lo=HIGH,up=0;
            for(int b=0;b<HIGH;++b) if(hi[b][j]!=0) {lo=std::min(lo,b);up=b+1;}
            expand_begin[j]=lo;expand_end[j]=up;
        }
    }

    uint64_t network_us=0, carry_us=0;
    std::vector<std::vector<uint8_t>> state_snap;
    bool init() {
        reset();
        if (!fwd) fwd = kiss_fftr_alloc(FFT, 0, nullptr, nullptr);
        if (!inv) inv = kiss_fftr_alloc(FFT, 1, nullptr, nullptr);
        erb_init();
        int64_t t0 = esp_timer_get_time();
        if (model) delete model;
        state_ports.clear(); state_snap.clear();
        model = new dl::Model("models", fbs::MODEL_LOCATION_IN_FLASH_PARTITION,
                              arena_bytes, dl::MEMORY_MANAGER_GREEDY, nullptr, param_copy);
        init_us = esp_timer_get_time() - t0;
        if (!model) return false;
        auto &in = model->get_inputs();
        auto &out = model->get_outputs();
        for (int i = 0;; ++i) {
            std::string a = "state" + std::to_string(i);
            std::string b = "state_out" + std::to_string(i);
            if (in.count(a) && out.count(b)) state_ports.push_back(a);
            else break;
        }
        if (!in.count("bands") || !out.count("mask") || state_ports.size()!=4) return false;
        state_snap.resize(state_ports.size());
        for (size_t j=0;j<state_ports.size();++j)
            state_snap[j].resize(out["state_out"+std::to_string(j)]->get_bytes());
        clear_states();
        bands_shape = in["bands"]->get_shape();
        mask_shape = out["mask"]->get_shape();
        return true;
    }
    std::vector<int> bands_shape, mask_shape;
    int64_t init_us = 0;

    void clear_states() {
        auto &in = model->get_inputs();
        for (auto &name : state_ports)
            std::memset(in[name]->data, 0, in[name]->get_bytes());
    }

    void carry_states() {
        auto &inp = model->get_inputs();
        auto &outp = model->get_outputs();
        const int n = (int)state_ports.size();
        auto &snap = state_snap;
        int ex[4];
        for (int i = 0; i < n; ++i) {
            auto *src = outp["state_out" + std::to_string(i)];
            ex[i] = src->get_exponent();
            if(src->data==inp[state_ports[i]]->data && ex[i]==inp[state_ports[i]]->get_exponent()) continue;
            snap[i].assign((uint8_t *)src->data,
                           (uint8_t *)src->data + src->get_bytes());
        }
        for (int i = 0; i < n; ++i) {
            auto *dst = inp[state_ports[i]];
            auto *src = outp["state_out" + std::to_string(i)];
            if(src->data==dst->data && ex[i]==dst->get_exponent()) continue;
            const int sh = ex[i] - dst->get_exponent();
            if (sh == 0) {
                std::memcpy(dst->data, snap[i].data(), dst->get_bytes());
                continue;
            }
            if (dst->get_dtype() == dl::DATA_TYPE_INT16) {
                auto *d = dst->get_element_ptr<int16_t>();
                const int16_t *sp = (const int16_t *)snap[i].data();
                for (int j = 0; j < dst->get_size(); ++j) {
                    int32_t v = sh >= 0 ? ((int32_t)sp[j] * (1 << sh))
                                        : (((int32_t)sp[j] + (1 << (-sh - 1))) >> (-sh));
                    if (v > 32767) v = 32767;
                    if (v < -32768) v = -32768;
                    d[j] = (int16_t)v;
                }
            } else if (dst->get_dtype() == dl::DATA_TYPE_INT8) {
                auto *d = dst->get_element_ptr<int8_t>();
                const int8_t *sp = (const int8_t *)snap[i].data();
                for (int j = 0; j < dst->get_size(); ++j) {
                    int32_t v = sh >= 0 ? ((int32_t)sp[j] * (1 << sh))
                                        : (((int32_t)sp[j] + (1 << (-sh - 1))) >> (-sh));
                    if (v > 127) v = 127;
                    if (v < -128) v = -128;
                    d[j] = (int8_t)v;
                }
            } else {
                dst->assign(outp["state_out" + std::to_string(i)]);
            }
        }
    }

    void reset() {
        std::fill(prev, prev + HOP, 0.f);
        std::fill(overlap, overlap + HOP, 0.f);
#ifdef CAP2_BUILD_CAPTURE
        frame_no = 0;
        det_valid = false;
        det_frame = -1;
#endif
    }

#ifdef CAP2_BUILD_CAPTURE
    void send_constants() {
        uint32_t h[4] = {0x54534343u, 1u, (uint32_t)FFT, (uint32_t)HIGH};
        send_all("CST_BEGIN\n", 10);
        send_all(h, sizeof(h));
        send_all(window, sizeof(window));
        send_all(band_begin, sizeof(band_begin));
        send_all(band_end, sizeof(band_end));
        send_all(expand_begin, sizeof(expand_begin));
        send_all(expand_end, sizeof(expand_end));
        send_all(hi, sizeof(hi));
        send_all("CST_END\n", 8);
    }

    void send_det() {
        const int ns = (int)state_ports.size();
        uint32_t h[8] = {0x54454443u, 1u, (uint32_t)(det_valid ? 1 : 0), (uint32_t)det_frame,
                         (uint32_t)ns, (uint32_t)det_band_exp, (uint32_t)det_mask_exp, (uint32_t)BINS};
        send_all("DET_BEGIN\n", 10);
        send_all(h, sizeof(h));
        for (int j = 0; j < ns; ++j) {
            uint32_t l[2] = {(uint32_t)det_state_in_len[j], (uint32_t)det_state_in_exp[j]};
            send_all(l, sizeof(l));
        }
        for (int j = 0; j < ns; ++j) {
            uint32_t l[2] = {(uint32_t)det_state_out_len[j], (uint32_t)det_state_out_exp[j]};
            send_all(l, sizeof(l));
        }
        send_all(det_in, sizeof(det_in));
        send_all(det_prev, sizeof(det_prev));
        send_all(det_x, sizeof(det_x));
        send_all(det_win, sizeof(det_win));
        send_all(det_windowed, sizeof(det_windowed));
        send_all(det_spec_re, sizeof(det_spec_re));
        send_all(det_spec_im, sizeof(det_spec_im));
        send_all(det_high, sizeof(det_high));
        send_all(det_feat_low, sizeof(det_feat_low));
        send_all(det_feat, sizeof(det_feat));
        send_all(det_band_codes, sizeof(det_band_codes));
        if (!det_state_in.empty()) send_all(det_state_in.data(), det_state_in.size() * 2);
        send_all(det_mask_codes, sizeof(det_mask_codes));
        if (!det_state_out.empty()) send_all(det_state_out.data(), det_state_out.size() * 2);
        send_all(det_mask_deq, sizeof(det_mask_deq));
        send_all(det_expand_re, sizeof(det_expand_re));
        send_all(det_expand_im, sizeof(det_expand_im));
        send_all(det_filtered_re, sizeof(det_filtered_re));
        send_all(det_filtered_im, sizeof(det_filtered_im));
        send_all(det_irfft, sizeof(det_irfft));
        send_all(det_overlap_before, sizeof(det_overlap_before));
        send_all(det_overlap_after, sizeof(det_overlap_after));
        send_all(det_y, sizeof(det_y));
        send_all(det_out_pcm, sizeof(det_out_pcm));
        send_all("DET_END\n", 8);
    }
#endif

    void write_quant(dl::TensorBase *t, const float *x, int n, bool nhwc_bands) {
        (void)nhwc_bands;
        const int e = t->get_exponent();
        const float inv = std::ldexp(1.f, -e);  // exact for power-of-two scales
        if (t->get_dtype() == dl::DATA_TYPE_INT16) {
            auto *q = t->get_element_ptr<int16_t>();
#ifdef CAP2_FAST_QUANT
            // x * 2^-e is bit-identical to x / 2^e (exact reciprocal).
            // floor.s replaces the libm floor call; same rounding as floor(v).
            for (int i = 0; i < n; ++i) {
                float v = std::max(-32768.f, std::min(32767.f, x[i] * inv + 0.5f));
                int iv;
                __asm__("floor.s %0, %1, 0" : "=a"(iv) : "f"(v));
                q[i] = (int16_t)iv;
            }
#else
            const float s = std::ldexp(1.f, e);
            for (int i = 0; i < n; ++i)
                q[i] = (int16_t)std::max(-32768.f, std::min(32767.f, std::floor(x[i] / s + 0.5f)));
#endif
        } else if (t->get_dtype() == dl::DATA_TYPE_INT8) {
            auto *q = t->get_element_ptr<int8_t>();
            const float s = std::ldexp(1.f, e);
            for (int i = 0; i < n; ++i)
                q[i] = (int8_t)std::max(-128.f, std::min(127.f, std::floor(x[i] / s + 0.5f)));
        } else {
            auto *q = t->get_element_ptr<float>();
            for (int i = 0; i < n; ++i) q[i] = x[i];
        }
    }

    void process_hop(const int16_t *in, int16_t *out) {
        A_T0();
        float x[HOP];
        for (int i = 0; i < HOP; ++i) x[i] = in[i] / 32768.f;
        A_MARK(1);
#ifdef CAP2_BUILD_CAPTURE
        bool cap = (det_target >= 0 && frame_no == det_target);
        if (cap) {
            det_valid = true;
            det_frame = frame_no;
            std::memcpy(det_in, in, sizeof(det_in));
            std::memcpy(det_prev, prev, sizeof(det_prev));
            std::memcpy(det_x, x, sizeof(det_x));
            std::memcpy(det_win, window, sizeof(det_win));
        }
#endif
        for (int i = 0; i < HOP; ++i) {
            timebuf[i] = prev[i] * window[i];
            timebuf[i + HOP] = x[i] * window[i + HOP];
        }
        A_MARK(2);
#ifdef CAP2_BUILD_CAPTURE
        if (cap) std::memcpy(det_windowed, timebuf, sizeof(det_windowed));
#endif
        std::copy(x, x + HOP, prev);
        A_MARK(3);
        kiss_fftr(fwd, timebuf, spec);
        A_MARK(4);
#ifdef CAP2_BUILD_CAPTURE
        if (cap) {
            for (int f = 0; f < BINS; ++f) { det_spec_re[f] = spec[f].r; det_spec_im[f] = spec[f].i; }
        }
#endif
        for (int f = 0; f < LOW; ++f) {
            float re = spec[f].r, im = spec[f].i;
            float mag = std::sqrt(re * re + im * im);
            feat[0][f] = std::log1p(mag);
            feat[1][f] = re / std::max(mag, 1e-6f);
            feat[2][f] = im / std::max(mag, 1e-6f);
        }
        // Training computes log magnitude / normalized phase per FFT bin,
        // then ERB-averages each feature. These nonlinear operations must
        // precede band mapping; averaging complex bins first is different.
        float high_feat[3][192];
        for (int j=0;j<192;++j) {
            float re=spec[LOW+j].r,im=spec[LOW+j].i;
            float mag=std::sqrt(re*re+im*im);
            high_feat[0][j]=std::log1p(mag);
            high_feat[1][j]=re/std::max(mag,1e-6f);
            high_feat[2][j]=im/std::max(mag,1e-6f);
        }
        A_MARK(5);  // merged A05-A07
#ifdef CAP2_BUILD_CAPTURE
        if (cap) {
            std::memcpy(det_high, high_feat, sizeof(det_high));
            for (int c = 0; c < 3; ++c)
                std::memcpy(det_feat_low[c], feat[c], LOW * sizeof(float));
        }
#endif
        for (int b = 0; b < HIGH; ++b) {
            float magfeat = 0, re = 0, im = 0;
            for (int j = band_begin[b]; j < band_end[b]; ++j) {
                float w = hi[b][j];
                if (w == 0.f) continue;
                magfeat += w * high_feat[0][j];
                re += w * high_feat[1][j];
                im += w * high_feat[2][j];
            }
            feat[0][LOW + b] = magfeat;
            feat[1][LOW + b] = re;
            feat[2][LOW + b] = im;
        }
        A_MARK(8);
#ifdef CAP2_BUILD_CAPTURE
        if (cap) std::memcpy(det_feat, feat, sizeof(det_feat));
#endif
        if (bypass) {
            for (int f = 0; f < BINS; ++f) filtered[f] = spec[f];
            filtered[0].i = filtered[BINS - 1].i = 0.f;
            kiss_fftri(inv, filtered, timebuf);
            const float invn = 1.f / FFT;
            for (int i = 0; i < HOP; ++i) {
                float y = timebuf[i] * invn * window[i] + overlap[i];
                overlap[i] = timebuf[i + HOP] * invn * window[i + HOP];
                out[i] = (int16_t)std::max(-32768.f, std::min(32767.f, std::round(y * 32768.f)));
            }
            return;
        }
        if (zero_state) clear_states();
        auto &inp = model->get_inputs();
        bool nhwc = bands_shape.size() == 4 && bands_shape[3] == 3;
        float flat[3 * BANDS];
        if (nhwc) {
            for (int f = 0; f < BANDS; ++f) for (int c = 0; c < 3; ++c)
                flat[f * 3 + c] = feat[c][f];
        } else {
            for (int c = 0; c < 3; ++c) for (int f = 0; f < BANDS; ++f)
                flat[c * BANDS + f] = feat[c][f];
        }
        A_MARK(9);
        write_quant(inp["bands"], flat, 3 * BANDS, nhwc);
        A_MARK(10);
#ifdef CAP2_BUILD_CAPTURE
        if (cap || codes_on) {
            auto *bt = inp["bands"];
            det_band_exp = bt->get_exponent();
            int16_t cb[3 * BANDS];
            if (bt->get_dtype() == dl::DATA_TYPE_INT16) {
                const int16_t *q = bt->get_element_ptr<int16_t>();
                for (int c = 0; c < 3; ++c)
                    for (int f = 0; f < BANDS; ++f)
                        cb[c * BANDS + f] = nhwc ? q[f * 3 + c] : q[c * BANDS + f];
            } else {
                std::memset(cb, 0, sizeof(cb));
            }
            if (cap) std::memcpy(det_band_codes, cb, sizeof(cb));
            if (codes_on) codes_bands.insert(codes_bands.end(), cb, cb + 3 * BANDS);
        }
        if (cap) {
            const int ns = (int)state_ports.size();
            det_state_in.clear(); det_state_in_len.assign(ns, 0); det_state_in_exp.assign(ns, 0);
            for (int j = 0; j < ns; ++j) {
                auto *t = inp[state_ports[j]];
                det_state_in_len[j] = t->get_bytes();
                det_state_in_exp[j] = t->get_exponent();
                const int off = (int)det_state_in.size();
                det_state_in.resize(off + t->get_bytes() / 2);
                std::memcpy(det_state_in.data() + off, t->data, t->get_bytes());
            }
        }
#endif
        int64_t nt=esp_timer_get_time();
        model->run(run_mode);
        A_MARK(11);
        network_us+=esp_timer_get_time()-nt;
        auto &outp = model->get_outputs();
#ifdef CAP2_BUILD_CAPTURE
        if (cap) {
            auto *mt = outp["mask"];
            det_mask_exp = mt->get_exponent();
            const int mb = mt->get_bytes();
            if (mb == (int)sizeof(det_mask_codes) && mt->get_dtype() == dl::DATA_TYPE_INT16)
                std::memcpy(det_mask_codes, mt->data, mb);
            else
                std::memset(det_mask_codes, 0, sizeof(det_mask_codes));
            const int ns = (int)state_ports.size();
            det_state_out.clear(); det_state_out_len.assign(ns, 0); det_state_out_exp.assign(ns, 0);
            for (int j = 0; j < ns; ++j) {
                auto *t = outp["state_out" + std::to_string(j)];
                det_state_out_len[j] = t->get_bytes();
                det_state_out_exp[j] = t->get_exponent();
                const int off = (int)det_state_out.size();
                det_state_out.resize(off + t->get_bytes() / 2);
                std::memcpy(det_state_out.data() + off, t->data, t->get_bytes());
            }
        }
        if (states_on) {
            for (auto &nm : state_ports) {
                auto *st = outp["state_out" + nm.substr(5)];
                if (state_off + (size_t)st->get_bytes() / 2 <= states_buf.size()) {
                    std::memcpy(states_buf.data() + state_off, st->data, st->get_bytes());
                    state_off += st->get_bytes() / 2;
                }
            }
        }
#endif
        {
            auto *t = outp["mask"];
            const float ms = std::ldexp(1.f, t->get_exponent());
            bool mask_nchw = mask_shape.size() == 4 && mask_shape[1] == 2;
            if (t->get_dtype() == dl::DATA_TYPE_INT16) {
                const int16_t *mq = t->get_element_ptr<int16_t>();
                for (int f = 0; f < BANDS; ++f) {
                    if (mask_nchw) { mask[f][0] = mq[f] * ms; mask[f][1] = mq[BANDS + f] * ms; }
                    else { mask[f][0] = mq[2 * f] * ms; mask[f][1] = mq[2 * f + 1] * ms; }
                }
            } else if (t->get_dtype() == dl::DATA_TYPE_INT8) {
                const int8_t *mq = t->get_element_ptr<int8_t>();
                for (int f = 0; f < BANDS; ++f) {
                    if (mask_nchw) { mask[f][0] = mq[f] * ms; mask[f][1] = mq[BANDS + f] * ms; }
                    else { mask[f][0] = mq[2 * f] * ms; mask[f][1] = mq[2 * f + 1] * ms; }
                }
            } else {
                const float *mq = t->get_element_ptr<float>();
                for (int f = 0; f < BANDS; ++f) {
                    if (mask_nchw) { mask[f][0] = mq[f]; mask[f][1] = mq[BANDS + f]; }
                    else { mask[f][0] = mq[2 * f]; mask[f][1] = mq[2 * f + 1]; }
                }
            }
        }
#ifdef CAP2_BUILD_CAPTURE
        if (cap) {
            for (int f = 0; f < BANDS; ++f) {
                det_mask_deq[0][f] = mask[f][0];
                det_mask_deq[1][f] = mask[f][1];
            }
        }
        if (cap || codes_on) {
            int16_t cm[2 * BANDS];
            auto *mt = outp["mask"];
            bool mn = mask_shape.size() == 4 && mask_shape[1] == 2;
            if (mt->get_dtype() == dl::DATA_TYPE_INT16) {
                const int16_t *q = mt->get_element_ptr<int16_t>();
                for (int f = 0; f < BANDS; ++f) {
                    cm[f] = mn ? q[f] : q[2 * f];
                    cm[BANDS + f] = mn ? q[BANDS + f] : q[2 * f + 1];
                }
            } else {
                std::memset(cm, 0, sizeof(cm));
            }
            det_mask_exp = mt->get_exponent();
            if (cap) std::memcpy(det_mask_codes, cm, sizeof(cm));
            if (codes_on) codes_mask.insert(codes_mask.end(), cm, cm + 2 * BANDS);
        }
#endif
        A_MARK(12);
        int64_t ct=esp_timer_get_time();
        carry_states();
        carry_us+=esp_timer_get_time()-ct;
        A_MARK(13);
        // expand mask 129 -> 257, apply
        for (int f = 0; f < LOW; ++f) {
            float mr = mask[f][0], mi = mask[f][1];
#ifdef CAP2_BUILD_CAPTURE
            if (cap) { det_expand_re[f] = mr; det_expand_im[f] = mi; }
#endif
            filtered[f].r = spec[f].r * mr - spec[f].i * mi;
            filtered[f].i = spec[f].r * mi + spec[f].i * mr;
        }
        for (int j = 0; j < 192; ++j) {
            float mr = 0, mi = 0;
            for (int b = expand_begin[j]; b < expand_end[j]; ++b) {
                float w = hi[b][j];
                if (w == 0.f) continue;
                mr += w * mask[LOW + b][0];
                mi += w * mask[LOW + b][1];
            }
            int f = LOW + j;
#ifdef CAP2_BUILD_CAPTURE
            if (cap) { det_expand_re[f] = mr; det_expand_im[f] = mi; }
#endif
            filtered[f].r = spec[f].r * mr - spec[f].i * mi;
            filtered[f].i = spec[f].r * mi + spec[f].i * mr;
        }
        A_MARK(14);  // merged A14-A15
        filtered[0].i = filtered[BINS - 1].i = 0.f;
        A_MARK(16);
#ifdef CAP2_BUILD_CAPTURE
        if (cap) {
            for (int f = 0; f < BINS; ++f) {
                det_filtered_re[f] = filtered[f].r;
                det_filtered_im[f] = filtered[f].i;
            }
            std::memcpy(det_overlap_before, overlap, sizeof(det_overlap_before));
        }
#endif
        kiss_fftri(inv, filtered, timebuf);
        A_MARK(17);
#ifdef CAP2_BUILD_CAPTURE
        if (cap) std::memcpy(det_irfft, timebuf, sizeof(det_irfft));
#endif
        const float invn = 1.f / FFT;
        for (int i = 0; i < HOP; ++i) {
            float y = timebuf[i] * invn * window[i] + overlap[i];
            overlap[i] = timebuf[i + HOP] * invn * window[i + HOP];
            out[i] = (int16_t)std::max(-32768.f, std::min(32767.f, std::round(y * 32768.f)));
#ifdef CAP2_BUILD_CAPTURE
            if (cap) { det_y[i] = y; det_out_pcm[i] = out[i]; det_overlap_after[i] = overlap[i]; }
#endif
        }
        A_MARK(18);  // merged A18-A20
#ifdef CAP2_BUILD_CAPTURE
        ++frame_no;
#endif
    }
};


} // namespace
