#pragma once

#include "dl_base_dotprod.hpp"
#include "dl_base_matmul.hpp"
#include "dl_base_shape.hpp"
#include "dl_cap2_mem_audit.hpp"
#include "dl_math.hpp"
#include "dl_module_base.hpp"
#include <cmath>
#ifdef CAP2_GRU_DIAG
#define GRU_SIG(x) ((float)(x))
#define GRU_TANH(x) ((float)(x))
#else
#define GRU_SIG(x) m_sigmoid_lut->get(x)
#define GRU_TANH(x) m_tanh_lut->get(x)
#endif

#ifndef CAP2_GRU_TILE
#define CAP2_GRU_TILE 8
#endif
#ifdef CAP2_GRU_BATCH
constexpr int kGruTile = CAP2_GRU_TILE;
constexpr int kGruNT = kGruTile < 8 ? 8 : kGruTile;  // native kernel needs N>=8
#endif

#include <cstdio>
#include <cstdlib>

#ifdef CAP2_BUILD_TIMING
#include "dl_cap2_profile.hpp"
#define CAP2_GRU_T0() uint32_t _cap2_t0 = dl::cap2::now()
#define CAP2_GRU_STEP(step)                       \
    do {                                          \
        uint32_t _cap2_t1 = dl::cap2::now();      \
        dl::cap2::gru_step((step), _cap2_t1 - _cap2_t0); \
        _cap2_t0 = _cap2_t1;                      \
    } while (0)
#else
#define CAP2_GRU_T0()
#define CAP2_GRU_STEP(step)
#endif

namespace dl {
namespace module {

#ifdef CAP2_GRU_SHARED_LUT
// Both deployed GRUs (and both models) use gate_exponent -9 with identical
// sigmoid/tanh tables.  Share one reference-counted instance instead of
// holding two identical 20 KB tables in internal RAM.
struct SharedGruLUT {
    math::SigmoidLUT *sig = nullptr;
    math::TanhLUT *tanh = nullptr;
    int sig_exp = 0, tanh_exp = 0, refs = 0;
};
inline SharedGruLUT &shared_gru_lut()
{
    static SharedGruLUT lut;
    return lut;
}
#endif

class GRU : public Module {
public:
    int m_hidden_size;          ///< Number of neurons in the hidden layer
    int m_direction_num;        ///< Specify if the RNN is forward, reverse, or bidirectional
    int m_layout;               ///< The shape format of inputs X, initial_h and outputs Y, Y_h
    bool m_first_step;          ///< First step of the RNN
    int m_gate_exponent;        ///< Exponent for gate calculations
    TensorBase *m_input_cache;  ///< Input cache tensor
    TensorBase *m_hidden_cache; ///< Hidden cache tensor
    TensorBase *m_h_prev;       ///< Previous hidden state tensor
    float *m_gates;
    math::SigmoidLUT *m_sigmoid_lut; ///< Sigmoid lookup table for quantized operations
    math::TanhLUT *m_tanh_lut;       ///< Tanh lookup table for quantized operations
#ifdef CAP2_GRU_SHARED_LUT
    bool m_sig_shared = false;
    bool m_tanh_shared = false;
#endif
#ifdef CAP2_GRU_BATCH
    int16_t *m_batch_xt = nullptr;  ///< transposed input tile [input_size][8]
    int16_t *m_batch_ht = nullptr;  ///< transposed hidden tile [hidden][8]
    int16_t *m_batch_wx = nullptr;  ///< W*x tile [3*hidden][8]
    int16_t *m_batch_rh = nullptr;  ///< R*h tile [3*hidden][8]
#endif
#ifdef CAP2_MEM_AUDIT
    char m_audit_name[96] = {0};  ///< stable copy of the node name for allocation logs
#endif

    GRU(const char *name = NULL,
        int hidden_size = 0,
        int direction_num = 1,
        int layout = 0,
        int gate_exponent = -8,
        module_inplace_t inplace = MODULE_NON_INPLACE,
        quant_type_t quant_type = QUANT_TYPE_NONE) :
        Module(name, inplace, quant_type),
        m_hidden_size(hidden_size),
        m_direction_num(direction_num),
        m_layout(layout),
        m_gate_exponent(gate_exponent)
    {
        m_first_step = true;
        m_input_cache = nullptr;
        m_hidden_cache = nullptr;
        m_h_prev = nullptr;
        m_gates = nullptr;
        m_sigmoid_lut = nullptr;
        m_tanh_lut = nullptr;
#ifdef CAP2_MEM_AUDIT
        snprintf(m_audit_name, sizeof(m_audit_name), "%s", name ? name : "gru");
#endif

        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT) {
            // GRU RAM-placement profile.  The shared activation tables and the
            // hot work arrays are placed independently so B (tables only) and C
            // (tables + work arrays) are one source with two build switches.
#ifdef CAP2_GRU_LUT_PSRAM
            uint32_t lut_caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
#elif defined(CAP2_GRU_INTERNAL)
            uint32_t lut_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
#else
            uint32_t lut_caps = MALLOC_CAP_DEFAULT;
#endif
#ifdef CAP2_GRU_HOT_PSRAM
            uint32_t hot_caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
#elif defined(CAP2_GRU_INTERNAL)
            uint32_t hot_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
#else
            uint32_t hot_caps = MALLOC_CAP_DEFAULT;
#endif
#ifdef CAP2_GRU_SHARED_LUT
            auto &reg = shared_gru_lut();
            if (reg.sig == nullptr || reg.sig_exp == m_gate_exponent) {
                if (reg.sig == nullptr) {
                    reg.sig = new math::SigmoidLUT(m_gate_exponent, -6.3, 6.3, lut_caps);
                    reg.sig_exp = m_gate_exponent;
                }
                m_sigmoid_lut = reg.sig;
                m_sig_shared = true;
            } else {
                m_sigmoid_lut = new math::SigmoidLUT(m_gate_exponent, -6.3, 6.3, lut_caps);
            }
            if (reg.tanh == nullptr || reg.tanh_exp == m_gate_exponent) {
                if (reg.tanh == nullptr) {
                    reg.tanh = new math::TanhLUT(m_gate_exponent, -3.5, 3.5, lut_caps);
                    reg.tanh_exp = m_gate_exponent;
                }
                m_tanh_lut = reg.tanh;
                m_tanh_shared = true;
            } else {
                m_tanh_lut = new math::TanhLUT(m_gate_exponent, -3.5, 3.5, lut_caps);
            }
            if (m_sig_shared || m_tanh_shared) ++reg.refs;
#else
            m_sigmoid_lut = new math::SigmoidLUT(m_gate_exponent, -6.3, 6.3, lut_caps); // +-6.3 is the boundary for sigmoid
            m_tanh_lut = new math::TanhLUT(m_gate_exponent, -3.5, 3.5, lut_caps);       // +-3.5 is the boundary for tanh
#endif
            m_gates = (float *)tool::malloc_aligned(3 * hidden_size * sizeof(float), hot_caps);
#ifdef CAP2_MEM_AUDIT
            {
                const char *node = m_audit_name[0] ? m_audit_name : "gru";
                bool ext = false;
#ifdef CAP2_GRU_LUT_PSRAM
                ext = true;
#endif
                if (m_sigmoid_lut) {
                    cap2mem::require(m_sigmoid_lut->table(), "sigmoid_lut", m_sigmoid_lut->table_bytes(), ext);
                    cap2mem::report(node, "sigmoid_lut", m_sigmoid_lut->table(),
                                    m_sigmoid_lut->table_bytes(), lut_caps, m_gate_exponent,
                                    m_sig_shared ? 1 : 0);
                }
                if (m_tanh_lut) {
                    cap2mem::require(m_tanh_lut->table(), "tanh_lut", m_tanh_lut->table_bytes(), ext);
                    cap2mem::report(node, "tanh_lut", m_tanh_lut->table(),
                                    m_tanh_lut->table_bytes(), lut_caps, m_gate_exponent,
                                    m_tanh_shared ? 1 : 0);
                }
                ext = false;
#ifdef CAP2_GRU_HOT_PSRAM
                ext = true;
#endif
                cap2mem::require(m_gates, "gates", 3 * hidden_size * sizeof(float), ext);
                cap2mem::report(node, "gates", m_gates, 3 * hidden_size * sizeof(float), hot_caps,
                                m_gate_exponent, -1);
            }
#endif
#ifdef CAP2_GRU_LUT_PSRAM
            // One-time read of the external tables while the model is built.
            // Measurement: this alone did NOT remove the first streamed frame's
            // 16.6 ms transient (later model/parameter streaming evicts the
            // lines again), so the timing protocol also excludes one warm-up
            // run.  Kept as a cheap init-time preload; no value, index rule or
            // per-frame path changes.
            {
                volatile float sink = 0.f;
                const float *st = m_sigmoid_lut->table();
                size_t sn = m_sigmoid_lut->table_bytes() / sizeof(float);
                for (size_t i = 0; i < sn; i += 16) sink += st[i];
                const float *tt = m_tanh_lut->table();
                size_t tn = m_tanh_lut->table_bytes() / sizeof(float);
                for (size_t i = 0; i < tn; i += 16) sink += tt[i];
                (void)sink;
            }
#endif
        }
    }

    ~GRU()
    {
        if (m_input_cache != nullptr) {
            delete m_input_cache;
            m_input_cache = nullptr;
        }
        if (m_hidden_cache != nullptr) {
            delete m_hidden_cache;
            m_hidden_cache = nullptr;
        }
        if (m_h_prev != nullptr) {
            delete m_h_prev;
            m_h_prev = nullptr;
        }
#ifdef CAP2_GRU_SHARED_LUT
        if (m_sigmoid_lut != nullptr && !m_sig_shared) {
            delete m_sigmoid_lut;
        }
        if (m_tanh_lut != nullptr && !m_tanh_shared) {
            delete m_tanh_lut;
        }
        auto &reg = shared_gru_lut();
        if (reg.refs > 0 && (m_sig_shared || m_tanh_shared)) {
            --reg.refs;
            if (reg.refs == 0) {
                delete reg.sig; reg.sig = nullptr;
                delete reg.tanh; reg.tanh = nullptr;
            }
        }
#else
        if (m_sigmoid_lut != nullptr) {
            delete m_sigmoid_lut;
        }
        if (m_tanh_lut != nullptr) {
            delete m_tanh_lut;
        }
#endif
        if (m_gates) {
            free(m_gates);
        }
#ifdef CAP2_GRU_BATCH
        if (m_batch_xt) { free(m_batch_xt); m_batch_xt = nullptr; }
        if (m_batch_ht) { free(m_batch_ht); m_batch_ht = nullptr; }
        if (m_batch_wx) { free(m_batch_wx); m_batch_wx = nullptr; }
        if (m_batch_rh) { free(m_batch_rh); m_batch_rh = nullptr; }
#endif
    }

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override
    {
        std::vector<std::vector<int>> output_shapes;

        if (input_shapes.size() < 3) {
            ESP_LOGE("GRU", "GRU requires at least 3 inputs: X, W, R");
            return output_shapes;
        }

        std::vector<int> x_shape = input_shapes[0];
        int seq_length = (m_layout == 0) ? x_shape[0] : x_shape[1];
        int batch_size = (m_layout == 0) ? x_shape[1] : x_shape[0];

        std::vector<int> y_shape;
        y_shape = {seq_length, m_direction_num, batch_size, m_hidden_size};
        output_shapes.push_back(y_shape);

        std::vector<int> y_h_shape;
        y_h_shape = {m_direction_num, batch_size, m_hidden_size};
        output_shapes.push_back(y_h_shape);
        return output_shapes;
    }

    void forward(ModelContext *context, runtime_mode_t mode) override
    {
        if (quant_type == QUANT_TYPE_SYMM_8BIT) {
            forward_template<int8_t>(context, mode);
        } else if (quant_type == QUANT_TYPE_SYMM_16BIT) {
            forward_template<int16_t>(context, mode);
        } else {
            forward_float(context, mode);
        }
    }

    template <typename T>
    void forward_template(ModelContext *context, runtime_mode_t mode)
    {
        // Get input tensors
        TensorBase *input_x = context->get_tensor(m_inputs_index[0]); // X
        TensorBase *input_w = context->get_tensor(m_inputs_index[1]); // W
        TensorBase *input_r = context->get_tensor(m_inputs_index[2]); // R
        TensorBase *input_b = nullptr;                                // B
        TensorBase *initial_h = nullptr;                              // initial_h
        if (m_inputs_index.size() > 3) {
            input_b = context->get_tensor(m_inputs_index[3]);
        }
        if (m_inputs_index.size() > 5) {
            initial_h = context->get_tensor(m_inputs_index[5]);
        }

        // Get output tensors
        TensorBase *output_y = context->get_tensor(m_outputs_index[0]); // Y
        TensorBase *output_h = context->get_tensor(m_outputs_index[1]); // Y_h

        // Extract dimensions
        std::vector<int> x_shape = input_x->get_shape();
        int seq_length = (m_layout == 0) ? x_shape[0] : x_shape[1];
        int input_size = x_shape[2];

        if (m_first_step) {
            m_first_step = false;
#ifdef CAP2_GRU_HOT_PSRAM
            uint32_t hot = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
#elif defined(CAP2_GRU_INTERNAL)
            uint32_t hot = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
#else
            uint32_t hot = MALLOC_CAP_DEFAULT;
#endif
            m_input_cache = new TensorBase({3 * m_hidden_size}, nullptr, m_gate_exponent, DATA_TYPE_INT16, true, hot);
            m_hidden_cache = new TensorBase({3 * m_hidden_size}, nullptr, m_gate_exponent, DATA_TYPE_INT16, true, hot);
            m_h_prev = new TensorBase({m_hidden_size}, nullptr, output_h->get_exponent(), output_h->get_dtype(), true, hot);
#ifdef CAP2_GRU_BATCH
            int hs = 3 * m_hidden_size * kGruNT;
            m_batch_wx = (int16_t *)tool::malloc_aligned(hs * 2, hot);
            m_batch_rh = (int16_t *)tool::malloc_aligned(hs * 2, hot);
            m_batch_xt = (int16_t *)tool::malloc_aligned(input_size * kGruNT * 2, hot);
            m_batch_ht = (int16_t *)tool::malloc_aligned(m_hidden_size * kGruNT * 2, hot);
#endif
#ifdef CAP2_MEM_AUDIT
            {
                const char *node = m_audit_name[0] ? m_audit_name : "gru";
                bool ext = false;
#ifdef CAP2_GRU_HOT_PSRAM
                ext = true;
#endif
                size_t bytes = 3 * m_hidden_size * sizeof(int16_t);
                cap2mem::require(m_input_cache->get_element_ptr<int16_t>(), "input_cache", bytes, ext);
                cap2mem::require(m_hidden_cache->get_element_ptr<int16_t>(), "hidden_cache", bytes, ext);
                cap2mem::require(m_h_prev->get_element_ptr<int16_t>(), "h_prev",
                                 m_hidden_size * sizeof(int16_t), ext);
                cap2mem::report(node, "input_cache", m_input_cache->get_element_ptr<int16_t>(), bytes,
                                hot, m_gate_exponent, -1);
                cap2mem::report(node, "hidden_cache", m_hidden_cache->get_element_ptr<int16_t>(), bytes,
                                hot, m_gate_exponent, -1);
                cap2mem::report(node, "h_prev", m_h_prev->get_element_ptr<int16_t>(),
                                m_hidden_size * sizeof(int16_t), hot, m_gate_exponent, -1);
#ifdef CAP2_GRU_BATCH
                size_t wx = (size_t)hs * 2, xt = (size_t)input_size * kGruNT * 2;
                size_t ht = (size_t)m_hidden_size * kGruNT * 2;
                cap2mem::require(m_batch_wx, "batch_wx", wx, ext);
                cap2mem::require(m_batch_rh, "batch_rh", wx, ext);
                cap2mem::require(m_batch_xt, "batch_xt", xt, ext);
                cap2mem::require(m_batch_ht, "batch_ht", ht, ext);
                cap2mem::report(node, "batch_wx", m_batch_wx, wx, hot, m_gate_exponent, -1);
                cap2mem::report(node, "batch_rh", m_batch_rh, wx, hot, m_gate_exponent, -1);
                cap2mem::report(node, "batch_xt", m_batch_xt, xt, hot, m_gate_exponent, -1);
                cap2mem::report(node, "batch_ht", m_batch_ht, ht, hot, m_gate_exponent, -1);
#endif
            }
#endif

            // Validate input dimensions
            std::vector<int> w_shape = input_w->get_shape();
            std::vector<int> r_shape = input_r->get_shape();

            if (w_shape.size() != 3 || w_shape[0] != m_direction_num || w_shape[1] != 3 * m_hidden_size ||
                w_shape[2] != input_size) {
                ESP_LOGE("GRU", "Invalid W tensor shape");
                return;
            }

            if (r_shape.size() != 3 || r_shape[0] != m_direction_num || r_shape[1] != 3 * m_hidden_size ||
                r_shape[2] != m_hidden_size) {
                ESP_LOGE("GRU", "Invalid R tensor shape");
                return;
            }
        }

        // Process sequence, currently only support batch_size = 1 and forward direction
        T *x_items = input_x->get_element_ptr<T>();
        T *w_items = input_w->get_element_ptr<T>();
        T *r_items = input_r->get_element_ptr<T>();
        T *h_prev_items = m_h_prev->get_element_ptr<T>();
        T *initial_h_items = nullptr;
        int16_t *wb_items = nullptr;
        int16_t *rb_items = nullptr;
        if (input_b) {
            wb_items = input_b->get_element_ptr<int16_t>();
            rb_items = wb_items + 3 * m_hidden_size;
        }
        if (initial_h) {
            initial_h_items = initial_h->get_element_ptr<T>();
            memcpy(h_prev_items, initial_h_items, m_hidden_size * sizeof(T));
        } else {
            memset(h_prev_items, 0, m_hidden_size * sizeof(T));
        }

        T *y_items = output_y->get_element_ptr<T>();
        T *h_items = output_h->get_element_ptr<T>();
        int16_t *input_cache_items = m_input_cache->get_element_ptr<int16_t>();
        int16_t *hidden_cache_items = m_hidden_cache->get_element_ptr<int16_t>();

        float *z_gate = m_gates;
        float *r_gate = m_gates + m_hidden_size;
        float *n_gate = m_gates + 2 * m_hidden_size;
        float rescale = DL_RESCALE(output_y->get_exponent());
        int w_shift = m_gate_exponent - (input_x->exponent + input_w->exponent);
        int r_shift = m_gate_exponent - (m_h_prev->exponent + input_r->exponent);

        // This model has 33 independent subband streams in ONNX's batch axis.
        // Upstream only executes batch 1; do not reinterpret it as time.
        const int batch_size = m_layout == 0 ? x_shape[1] : x_shape[0];
        if (batch_size > 1) {
            assert(m_direction_num == 1 && m_layout == 0);
#ifdef CAP2_GRU_BATCH
            if (sizeof(T) == 2 && seq_length == 1 && m_batch_xt && m_batch_ht && m_batch_wx && m_batch_rh) {
                forward_batched_i16((const int16_t *)x_items, (const int16_t *)w_items,
                                    (const int16_t *)r_items, wb_items, rb_items,
                                    initial_h_items ? (const int16_t *)initial_h_items : nullptr,
                                    (int16_t *)y_items, (int16_t *)h_items,
                                    input_size, batch_size, w_shift, r_shift, rescale);
                (void)h_prev_items;
                return;
            }
#endif
            for (int batch=0;batch<batch_size;++batch) {
                CAP2_GRU_T0();
                if(initial_h_items) memcpy(h_prev_items,initial_h_items+batch*m_hidden_size,m_hidden_size*sizeof(T));
                else memset(h_prev_items,0,m_hidden_size*sizeof(T));
                CAP2_GRU_STEP(0);
                for(int seq=0;seq<seq_length;++seq) {
                    T* bx=x_items+(seq*batch_size+batch)*input_size;
                    T* by=y_items+(seq*batch_size+batch)*m_hidden_size;
                    base::mat_vec_dotprod(w_items,bx,input_cache_items,3*m_hidden_size,input_size,w_shift);
                    CAP2_GRU_STEP(1);
                    base::mat_vec_dotprod(r_items,h_prev_items,hidden_cache_items,3*m_hidden_size,m_hidden_size,r_shift);
                    CAP2_GRU_STEP(2);
                    if(input_b) for(int i=0;i<3*m_hidden_size;++i) {
                        input_cache_items[i]+=wb_items[i]; hidden_cache_items[i]+=rb_items[i];
                    }
                    CAP2_GRU_STEP(3);
                    for(int i=0;i<2*m_hidden_size;++i)
                        m_gates[i]=GRU_SIG(input_cache_items[i]+hidden_cache_items[i]);
                    CAP2_GRU_STEP(4);
                    for(int i=0;i<m_hidden_size;++i) {
                        const int offset=2*m_hidden_size;
                        int index=(int)__builtin_floorf(__builtin_fmaf(r_gate[i], (float)hidden_cache_items[offset+i], (float)input_cache_items[offset+i]+0.5f));
                        n_gate[i]=GRU_TANH(index);
                    }
                    CAP2_GRU_STEP(5);
                    for(int i=0;i<m_hidden_size;++i) {
                        float part=__builtin_fmaf(z_gate[i], (float)h_prev_items[i], 0.5f);
                        float raw=__builtin_fmaf(1-z_gate[i], n_gate[i]*rescale, part);
                        tool::truncate(h_prev_items[i], (int)__builtin_floorf(raw));
                        by[i]=h_prev_items[i];
                    }
                    CAP2_GRU_STEP(6);
#ifdef CAP2_BUILD_TIMING
                    _cap2_t0 = dl::cap2::now();
#endif
                }
                memcpy(h_items+batch*m_hidden_size,h_prev_items,m_hidden_size*sizeof(T));
                CAP2_GRU_STEP(7);
            }
            return;
        }

        for (int di = 0; di < m_direction_num; di++) {
            if (di == 1) {
                x_items = x_items - input_size;
                y_items = y_items - m_hidden_size;
                w_items += 3 * m_hidden_size * input_size;
                r_items += 3 * m_hidden_size * m_hidden_size;
                if (input_b) {
                    wb_items = wb_items + 6 * m_hidden_size;
                    rb_items = wb_items + 3 * m_hidden_size;
                }
                if (initial_h_items) {
                    memcpy(h_prev_items, initial_h_items + m_hidden_size, m_hidden_size * sizeof(T));
                } else {
                    memset(h_prev_items, 0, m_hidden_size * sizeof(T));
                }
            }

            for (int seq = 0; seq < seq_length; seq++) {
                // W * x_t
                base::mat_vec_dotprod(w_items, x_items, input_cache_items, 3 * m_hidden_size, input_size, w_shift);
                // R * h_prev
                base::mat_vec_dotprod(
                    r_items, h_prev_items, hidden_cache_items, 3 * m_hidden_size, m_hidden_size, r_shift);

                // add bias
                if (input_b) {
                    for (int i = 0; i < 3 * m_hidden_size; i++) {
                        input_cache_items[i] += wb_items[i];
                        hidden_cache_items[i] += rb_items[i];
                    }
                }

                // Compute gates
                for (int i = 0; i < m_hidden_size * 2; i++) {
                    int index = input_cache_items[i] + hidden_cache_items[i];
                    m_gates[i] = GRU_SIG(index);
                }

                int offset = 2 * m_hidden_size;
                for (int i = 0; i < m_hidden_size; i++) {
                    int index = tool::round(input_cache_items[i + offset] + r_gate[i] * hidden_cache_items[i + offset]);
                    n_gate[i] = GRU_TANH(index);
                }

                for (int i = 0; i < m_hidden_size; i++) {
                    float temp = (1 - z_gate[i]) * n_gate[i] * rescale;
                    temp += z_gate[i] * h_prev_items[i];
                    tool::truncate(h_prev_items[i], tool::round(temp));
                    y_items[i] = h_prev_items[i];
                }

                // Get input and output pointer for next time step
                if (di == 0) {
                    x_items += input_size;
                    y_items += m_hidden_size * m_direction_num;
                } else {
                    x_items -= input_size;
                    y_items -= m_hidden_size * m_direction_num;
                }
            }
            memcpy(h_items, h_prev_items, m_hidden_size * sizeof(T));
            h_items += m_hidden_size;
        }
    }

#ifdef CAP2_GRU_BATCH
    // Batched int16 path: the 33 independent subband streams share W and R.
    // Eight bands are processed per native KN matmul tile, which reproduces the
    // per-row dotprod arithmetic (same integer accumulation, shift and
    // round-half-up) while removing thousands of single-dot calls per frame.
    void forward_batched_i16(const int16_t *x, const int16_t *w, const int16_t *r,
                             const int16_t *wb, const int16_t *rb, const int16_t *init_h,
                             int16_t *y, int16_t *h_out, int input_size, int batch_size,
                             int w_shift, int r_shift, float rescale)
    {
        const int H = m_hidden_size;
        const int rows = 3 * H;
        float *z_gate = m_gates;
        float *r_gate = m_gates + H;
        float *n_gate = m_gates + 2 * H;
        for (int b0 = 0; b0 < batch_size; b0 += kGruTile) {
            CAP2_GRU_T0();
            const int nb = (batch_size - b0) < kGruTile ? (batch_size - b0) : kGruTile;
            for (int j = 0; j < kGruNT; ++j) {
                const int b = b0 + j;
                if (b < batch_size) {
                    const int16_t *bx = x + b * input_size;
                    for (int k = 0; k < input_size; ++k) m_batch_xt[k * kGruNT + j] = bx[k];
                    if (init_h) {
                        const int16_t *bh = init_h + b * H;
                        for (int k = 0; k < H; ++k) m_batch_ht[k * kGruNT + j] = bh[k];
                    } else {
                        for (int k = 0; k < H; ++k) m_batch_ht[k * kGruNT + j] = 0;
                    }
                } else {
                    for (int k = 0; k < input_size; ++k) m_batch_xt[k * kGruNT + j] = 0;
                    for (int k = 0; k < H; ++k) m_batch_ht[k * kGruNT + j] = 0;
                }
            }
            base::MatMulArgs<int16_t> aw;
            aw.a = w; aw.b = m_batch_xt; aw.c = m_batch_wx;
            aw.m = rows; aw.n = kGruNT; aw.k = input_size;
            aw.a_stride = input_size; aw.b_stride = kGruNT; aw.c_stride = kGruNT;
            aw.row_start = 0; aw.row_end = rows;
            aw.mac_shift = w_shift; aw.activation = Linear;
            base::matmul<int16_t>(aw);
            CAP2_GRU_STEP(1);
            base::MatMulArgs<int16_t> ar;
            ar.a = r; ar.b = m_batch_ht; ar.c = m_batch_rh;
            ar.m = rows; ar.n = kGruNT; ar.k = H;
            ar.a_stride = H; ar.b_stride = kGruNT; ar.c_stride = kGruNT;
            ar.row_start = 0; ar.row_end = rows;
            ar.mac_shift = r_shift; ar.activation = Linear;
            base::matmul<int16_t>(ar);
            CAP2_GRU_STEP(2);

            const int offset = 2 * H;
            for (int j = 0; j < nb; ++j) {
                const int b = b0 + j;
#ifdef CAP2_GRU_FUSE_GATES
                // Bias is added into the int16 value exactly as before, but the
                // intermediate caches are no longer written back and reloaded.
                for (int i = 0; i < 2 * H; ++i) {
                    int a = (int16_t)((int)m_batch_wx[i * kGruNT + j] + (wb ? wb[i] : 0));
                    int b = (int16_t)((int)m_batch_rh[i * kGruNT + j] + (rb ? rb[i] : 0));
                    m_gates[i] = GRU_SIG(a + b);
                }
                CAP2_GRU_STEP(3);
                CAP2_GRU_STEP(4);
                for (int i = 0; i < H; ++i) {
                    int a = (int16_t)((int)m_batch_wx[(offset + i) * kGruNT + j] + (wb ? wb[offset + i] : 0));
                    int b = (int16_t)((int)m_batch_rh[(offset + i) * kGruNT + j] + (rb ? rb[offset + i] : 0));
                    int index = (int)__builtin_floorf(__builtin_fmaf(r_gate[i], (float)b, (float)a + 0.5f));
                    n_gate[i] = GRU_TANH(index);
                }
                CAP2_GRU_STEP(5);
#else
                if (wb) {
                    for (int i = 0; i < rows; ++i) {
                        m_batch_wx[i * kGruNT + j] += wb[i];
                        m_batch_rh[i * kGruNT + j] += rb[i];
                    }
                }
                CAP2_GRU_STEP(3);
                for (int i = 0; i < 2 * H; ++i)
                    m_gates[i] = GRU_SIG((int)m_batch_wx[i * kGruNT + j] + (int)m_batch_rh[i * kGruNT + j]);
                CAP2_GRU_STEP(4);
                for (int i = 0; i < H; ++i) {
                    int index = (int)__builtin_floorf(__builtin_fmaf(
                        r_gate[i], (float)m_batch_rh[(offset + i) * kGruNT + j],
                        (float)m_batch_wx[(offset + i) * kGruNT + j] + 0.5f));
                    n_gate[i] = GRU_TANH(index);
                }
                CAP2_GRU_STEP(5);
#endif
                for (int i = 0; i < H; ++i) {
                    float hp = (float)m_batch_ht[i * kGruNT + j];
                    float part = __builtin_fmaf(z_gate[i], hp, 0.5f);
                    float raw = __builtin_fmaf(1 - z_gate[i], n_gate[i] * rescale, part);
                    int16_t nv;
                    tool::truncate(nv, (int)__builtin_floorf(raw));
                    y[b * H + i] = nv;
                    h_out[b * H + i] = nv;
                }
                CAP2_GRU_STEP(6);
            }
        }
    }
#endif

    void forward_float(ModelContext *context, runtime_mode_t mode)
    {
        // Get input tensors
        TensorBase *input_x = context->get_tensor(m_inputs_index[0]); // X
        TensorBase *input_w = context->get_tensor(m_inputs_index[1]); // W
        TensorBase *input_r = context->get_tensor(m_inputs_index[2]); // R
        TensorBase *input_b = nullptr;                                // B
        TensorBase *initial_h = nullptr;                              // initial_h
        if (m_inputs_index.size() > 3) {
            input_b = context->get_tensor(m_inputs_index[3]);
        }
        if (m_inputs_index.size() > 5) {
            initial_h = context->get_tensor(m_inputs_index[5]);
        }

        // Get output tensors
        TensorBase *output_y = context->get_tensor(m_outputs_index[0]); // Y
        TensorBase *output_h = context->get_tensor(m_outputs_index[1]); // Y_h

        // Extract dimensions and New variables
        std::vector<int> x_shape = input_x->get_shape();
        int seq_length = (m_layout == 0) ? x_shape[0] : x_shape[1];
        int input_size = x_shape[2];
        if (m_first_step) {
            m_first_step = false;
            m_input_cache = new TensorBase({3 * m_hidden_size}, nullptr);
            m_hidden_cache = new TensorBase({3 * m_hidden_size}, nullptr);
            m_h_prev = new TensorBase({m_hidden_size}, nullptr);

            // Validate input dimensions
            std::vector<int> w_shape = input_w->get_shape();
            std::vector<int> r_shape = input_r->get_shape();

            if (w_shape.size() != 3 || w_shape[0] != m_direction_num || w_shape[1] != 3 * m_hidden_size ||
                w_shape[2] != input_size) {
                ESP_LOGE("GRU", "Invalid W tensor shape");
                return;
            }

            if (r_shape.size() != 3 || r_shape[0] != m_direction_num || r_shape[1] != 3 * m_hidden_size ||
                r_shape[2] != m_hidden_size) {
                ESP_LOGE("GRU", "Invalid R tensor shape");
                return;
            }
        }

        // Process sequence, currently only support batch_size = 1
        float *x_items = input_x->get_element_ptr<float>();
        float *w_items = input_w->get_element_ptr<float>();
        float *r_items = input_r->get_element_ptr<float>();
        float *wb_items = nullptr;
        float *rb_items = nullptr;
        float *initial_h_items = nullptr;
        float *h_prev_items = m_h_prev->get_element_ptr<float>();
        if (input_b) {
            wb_items = input_b->get_element_ptr<float>();
            rb_items = wb_items + 3 * m_hidden_size;
        }
        if (initial_h) {
            initial_h_items = initial_h->get_element_ptr<float>();
            memcpy(h_prev_items, initial_h_items, m_hidden_size * sizeof(float));
        } else {
            memset(h_prev_items, 0, m_hidden_size * sizeof(float));
        }

        float *y_items = output_y->get_element_ptr<float>();
        float *h_items = output_h->get_element_ptr<float>();

        float *input_cache_items = m_input_cache->get_element_ptr<float>();
        float *hidden_cache_items = m_hidden_cache->get_element_ptr<float>();

        float *z_gate = input_cache_items;
        float *r_gate = input_cache_items + m_hidden_size;
        float *n_gate = input_cache_items + 2 * m_hidden_size;

        for (int di = 0; di < m_direction_num; di++) {
            if (di == 1) {
                x_items = x_items - input_size;
                y_items = y_items - m_hidden_size;
                w_items += 3 * m_hidden_size * input_size;
                r_items += 3 * m_hidden_size * m_hidden_size;
                if (input_b) {
                    wb_items = input_b->get_element_ptr<float>() + 6 * m_hidden_size;
                    rb_items = wb_items + 3 * m_hidden_size;
                }
                if (initial_h_items) {
                    memcpy(h_prev_items, initial_h_items + m_hidden_size, m_hidden_size * sizeof(float));
                } else {
                    memset(h_prev_items, 0, m_hidden_size * sizeof(float));
                }
            }
            for (int seq = 0; seq < seq_length; seq++) {
                // W * x_t + bias
                // R * h_t + bias
                base::mat_vec_dotprod(w_items, x_items, input_cache_items, 3 * m_hidden_size, input_size, 0);
                base::mat_vec_dotprod(r_items, h_prev_items, hidden_cache_items, 3 * m_hidden_size, m_hidden_size, 0);

                if (input_b) {
                    for (int i = 0; i < 3 * m_hidden_size; i++) {
                        input_cache_items[i] += wb_items[i];
                        hidden_cache_items[i] += rb_items[i];
                    }
                }

                // Compute gates
                for (int i = 0; i < m_hidden_size * 2; i++) {
                    input_cache_items[i] = math::sigmoid(input_cache_items[i] + hidden_cache_items[i]);
                }

                int offset = 2 * m_hidden_size;
                for (int i = 0; i < m_hidden_size; i++) {
                    n_gate[i] = math::tanh(n_gate[i] + r_gate[i] * hidden_cache_items[i + offset]);
                }

                for (int i = 0; i < m_hidden_size; i++) {
                    h_prev_items[i] = (1 - z_gate[i]) * n_gate[i] + z_gate[i] * h_prev_items[i];
                    y_items[i] = h_prev_items[i];
                }

                // Get input and output pointer for next time step
                if (di == 0) {
                    x_items += input_size;
                    y_items += m_hidden_size * m_direction_num;
                } else {
                    x_items -= input_size;
                    y_items -= m_hidden_size * m_direction_num;
                }
            }
            memcpy(h_items, h_prev_items, m_hidden_size * sizeof(float));
            h_items += m_hidden_size;
        }
    }

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        Module *op = nullptr;
        quant_type_t quant_type;
        fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

        int hidden_size = 0;
        std::string direction = "forward";
        int layout = 0;
        int linear_before_reset = 0;
        int gate_exponent = -8;

        fbs_model->get_operation_attribute(node_name, "hidden_size", hidden_size);
        fbs_model->get_operation_attribute(node_name, "direction", direction);
        fbs_model->get_operation_attribute(node_name, "layout", layout);
        fbs_model->get_operation_attribute(node_name, "linear_before_reset", linear_before_reset);
        fbs_model->get_operation_attribute(node_name, "gate_exponent", gate_exponent);

        if (linear_before_reset == 0) {
            ESP_LOGE("GRU", "linear_before_reset must be 1. The GRU implementation is allgned with PyTorch.");
            return op;
        }
        int direction_num = (direction == "bidirectional") ? 2 : 1;

        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT ||
            quant_type == QUANT_TYPE_FLOAT32) {
            op = new GRU(
                node_name.c_str(), hidden_size, direction_num, layout, gate_exponent, MODULE_NON_INPLACE, quant_type);
        }
        return op;
    }

    void reset() override
    {
        if (m_input_cache != nullptr) {
            m_input_cache->memset(0);
        }
        if (m_hidden_cache != nullptr) {
            m_hidden_cache->memset(0);
        }
        if (m_h_prev != nullptr) {
            m_h_prev->memset(0);
        }
    }

    void print() override
    {
        ESP_LOGI("GRU",
                 "hidden_size: %d, direction: %s, layout: %d, gate exponent:%d, quant_type: %s",
                 m_hidden_size,
                 (m_direction_num == 2) ? "bidirectional" : "forward",
                 m_layout,
                 m_gate_exponent,
                 quant_type_to_string(quant_type));
    }
};

} // namespace module
} // namespace dl
