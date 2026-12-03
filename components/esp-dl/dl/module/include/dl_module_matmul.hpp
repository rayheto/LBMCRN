#pragma once

#include "dl_base_conv2d.hpp"
#include "dl_base_conv_args.hpp"
#include "dl_base_conv_select.hpp"
#include "dl_base_depthwise_conv2d.hpp"
#include "dl_base_matmul.hpp"
#include "dl_module_base.hpp"
#include <typeinfo>
#include <cstdlib>
#include <cstring>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace dl {
namespace module {

/**
 * @brief Activation(MatMul(input0, input1)).
 *
 */
class MatMul : public Module {
private:
    activation_type_t
        m_activation; /*!< activation of MatMul, if you don't specify anything, no activation is applied */
    bool m_input1_native_kn;
    bool m_running_native_kernel;
#ifdef CAP2_TIMEFC_UNPACK
    int16_t *m_fc_w = nullptr;   // unpacked (N/8)HWC8 -> [K,N]
    int m_fc_k = 0, m_fc_n = 0;
    const void *m_fc_src = nullptr;
#endif
#ifdef CAP2_MIX_GEMV
    int16_t *m_gemv_w = nullptr;   // zero-padded row copy (PSRAM)
    int m_gemv_kp = 0, m_gemv_m = 0, m_gemv_c = 0;
    const void *m_gemv_src = nullptr;
    int16_t *m_gemv_wt = nullptr;  // transposed [C,K,Np] for the KN variant
    int m_gemv_np = 0;
#endif
    dl_kernel_erased_t m_fn[3] = {};

public:
    /**
     * @brief Construct a new MatMul object.
     *
     * @param activation      activation of MatMul, if you don't specify anything, no activation is applied
     * @param name            name of module
     */
    MatMul(activation_type_t activation = Linear,
           const char *name = nullptr,
           quant_type_t quant_type = QUANT_TYPE_NONE,
           bool input1_native_kn = false) :
        Module(name, MODULE_NON_INPLACE, quant_type),
        m_activation(activation),
        m_input1_native_kn(input1_native_kn),
        m_running_native_kernel(false)
    {
    }

    /**
     * @brief Destroy the MatMul object.
     *
     */
    ~MatMul()
    {
#ifdef CAP2_MIX_GEMV
        if (m_gemv_w) { free(m_gemv_w); m_gemv_w = nullptr; }
        if (m_gemv_wt) { free(m_gemv_wt); m_gemv_wt = nullptr; }
#endif
#ifdef CAP2_TIMEFC_UNPACK
        if (m_fc_w) { free(m_fc_w); m_fc_w = nullptr; }
#endif
    }

    /**
     * @brief Calculate the output shape
     *
     * @param input_shapes The shape of inputs
     *
     * @return output shapes
     */
    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes)
    {
        // refer to https://pytorch.org/docs/stable/generated/torch.matmul.html#torch-matmul
        std::vector<int> output_shape;
        if (input_shapes[0].size() == 1 && input_shapes[1].size() == 1) {
            assert(input_shapes[0][0] == input_shapes[1][0]);
            output_shape.push_back(1);

        } else if (input_shapes[0].size() == 2 && input_shapes[1].size() == 2) {
            assert(input_shapes[0][1] == input_shapes[1][0]);
            output_shape = {input_shapes[0][0], input_shapes[1][1]};

        } else if (input_shapes[0].size() == 1 && input_shapes[1].size() == 2) {
            assert(input_shapes[0][0] == input_shapes[1][0]);
            output_shape = {input_shapes[1][1]};

        } else if (input_shapes[0].size() == 2 && input_shapes[1].size() == 1) {
            assert(input_shapes[0][1] == input_shapes[1][0]);
            output_shape = {input_shapes[0][0]};

        } else if (input_shapes[0].size() == 1 && input_shapes[1].size() > 2) {
            assert(input_shapes[0][0] == input_shapes[1][input_shapes[1].size() - 2]);
            output_shape.assign(input_shapes[1].begin(), input_shapes[1].begin() + input_shapes[1].size() - 2);
            output_shape.push_back(input_shapes[1][input_shapes[1].size() - 1]);

        } else if (input_shapes[0].size() > 2 && input_shapes[1].size() == 1) {
            assert(input_shapes[0].back() == input_shapes[1][0]);
            output_shape.assign(input_shapes[0].begin(), input_shapes[0].begin() + input_shapes[0].size() - 1);

        } else if (std::max(input_shapes[0].size(), input_shapes[1].size()) == 3) {
            assert(input_shapes[0].back() == input_shapes[1][input_shapes[1].size() - 2]);
            int input0_batch = input_shapes[0].size() == 2 ? 1 : input_shapes[0][0];
            int input1_batch = input_shapes[1].size() == 2 ? 1 : input_shapes[1][0];
            assert(input0_batch == 1 || input1_batch == 1 || input0_batch == input1_batch);
            output_shape = {std::max(input0_batch, input1_batch),
                            input_shapes[0][input_shapes[0].size() - 2],
                            input_shapes[1].back()};

        } else if (std::max(input_shapes[0].size(), input_shapes[1].size()) == 4) {
            assert(input_shapes[0].back() == input_shapes[1][input_shapes[1].size() - 2]);
            int input0_batch0 = input_shapes[0].size() == 2 ? 1 : input_shapes[0].size() == 3 ? 1 : input_shapes[0][0];
            int input1_batch0 = input_shapes[1].size() == 2 ? 1 : input_shapes[1].size() == 3 ? 1 : input_shapes[1][0];
            assert(input0_batch0 == 1 || input1_batch0 == 1 || input0_batch0 == input1_batch0);

            int input0_batch1 = input_shapes[0].size() == 2 ? 1
                : input_shapes[0].size() == 3               ? input_shapes[0][0]
                                                            : input_shapes[0][1];
            int input1_batch1 = input_shapes[1].size() == 2 ? 1
                : input_shapes[1].size() == 3               ? input_shapes[1][0]
                                                            : input_shapes[1][1];
            assert(input0_batch1 == 1 || input1_batch1 == 1 || input0_batch1 == input1_batch1);

            output_shape = {std::max(input0_batch0, input1_batch0),
                            std::max(input0_batch1, input1_batch1),
                            input_shapes[0][input_shapes[0].size() - 2],
                            input_shapes[1].back()};

        } else {
            ESP_LOGE("MatMul",
                     "Impossible matmul, input0 dims: %d, input1 dims: %d",
                     input_shapes[0].size(),
                     input_shapes[1].size());
        }
        std::vector<std::vector<int>> output_shapes(1, output_shape);
        return output_shapes;
    }

    void forward_args(void *args)
    {
        if (m_running_native_kernel) {
            if (quant_type == QUANT_TYPE_SYMM_8BIT) {
                base::matmul<int8_t>(*static_cast<base::MatMulArgs<int8_t> *>(args));
            } else if (quant_type == QUANT_TYPE_SYMM_16BIT) {
                base::matmul<int16_t>(*static_cast<base::MatMulArgs<int16_t> *>(args));
            }
            return;
        }

        base::conv2d(args, quant_type, m_fn[0], m_fn[1], m_fn[2]);
    }

    void run_conv_args(base::ConvOpArgs &m_args)
    {
        int task_size = m_args.size();
        if (task_size < 1 || !base::dl_conv_ensure_kernels(m_fn, m_args.get_args(0), 0, quant_type, "MatMul")) {
            return;
        }
        if (task_size == 1) {
            forward_args((void *)&m_args.get_args(0));
        } else if (task_size == 2) {
            module_forward_dual_core(this, (void *)&m_args.get_args(0), (void *)&m_args.get_args(1));
        } else {
            ESP_LOGE("MatMul", "Only support task size is 1 or 2, currently task size is %d", task_size);
        }
    }

    template <typename T>
    void run_native_matrix(
        const T *input0, const T *input1, T *output, int m, int n, int k, int mac_shift, runtime_mode_t mode)
    {
        base::MatMulArgs<T> args;
        args.a = input0;
        args.b = input1;
        args.c = output;
        args.m = m;
        args.n = n;
        args.k = k;
        args.a_stride = k;
        args.b_stride = n;
        args.c_stride = n;
        args.row_start = 0;
        args.row_end = m;
        args.mac_shift = mac_shift;
        args.activation = m_activation;

        const bool use_dual_core =
            m > 1 && (mode == RUNTIME_MODE_MULTI_CORE || (mode == RUNTIME_MODE_AUTO && m >= 100 && n >= 50));
        if (!use_dual_core) {
            base::matmul<T>(args);
            return;
        }

        base::MatMulArgs<T> args_bottom = args;
        args.row_end = m / 2;
        args_bottom.row_start = args.row_end;
        module_forward_dual_core(this, static_cast<void *>(&args), static_cast<void *>(&args_bottom));
    }

#ifdef CAP2_MIX_GEMV
#if CAP2_MIX_GEMV >= 2
    // One native KN matmul per channel with the weight transposed to [K,Np]
    // (Np = M padded to 8).  Lanes run over output rows; accumulation and
    // rounding come from the same base::matmul kernel used elsewhere.
    bool run_grouped_kn_i16(const int16_t *w, const int16_t *x, int16_t *y,
                            int C, int M, int K, int mac_shift)
    {
        if (K <= 0 || mac_shift < 0) return false;
        const int Np = (M + 7) & ~7;
        if (m_gemv_src != (const void *)w || m_gemv_np != Np || m_gemv_m != M) {
            if (m_gemv_wt) { free(m_gemv_wt); m_gemv_wt = nullptr; }
            const size_t bytes = (size_t)C * K * Np * sizeof(int16_t);
            m_gemv_wt = (int16_t *)tool::malloc_aligned(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            if (!m_gemv_wt) return false;
            memset(m_gemv_wt, 0, bytes);
            for (int c = 0; c < C; ++c)
                for (int m = 0; m < M; ++m)
                    for (int k = 0; k < K; ++k)
                        m_gemv_wt[((size_t)c * K + k) * Np + m] = w[((size_t)c * M + m) * K + k];
            m_gemv_src = (const void *)w; m_gemv_np = Np; m_gemv_m = M; m_gemv_kp = K;
        }
        int16_t out[Np];
        for (int c = 0; c < C; ++c) {
            base::MatMulArgs<int16_t> a;
            a.a = x + (size_t)c * K;
            a.b = m_gemv_wt + (size_t)c * K * Np;
            a.c = out;
            a.m = 1; a.n = Np; a.k = K;
            a.a_stride = K; a.b_stride = Np; a.c_stride = Np;
            a.row_start = 0; a.row_end = 1;
            a.mac_shift = mac_shift; a.activation = Linear;
            base::matmul<int16_t>(a);
            memcpy(y + (size_t)c * M, out, M * sizeof(int16_t));
        }
        return true;
    }
#endif

    // Rows are zero-padded to Kp (multiple of 8) once, then each output is the
    // existing base::dotprod kernel; integer accumulation and rounding match
    // the scalar matmul_c path, only the loop order and padding change.
    bool run_grouped_gemv_i16(const int16_t *w, const int16_t *x, int16_t *y,
                              int C, int M, int K, int mac_shift)
    {
        if (K <= 0 || K > 64 || mac_shift < 0) return false;
        const int Kp = (K + 7) & ~7;
        if (m_gemv_src != (const void *)w || m_gemv_kp != Kp) {
            if (m_gemv_w) { free(m_gemv_w); m_gemv_w = nullptr; }
            const size_t bytes = (size_t)C * M * Kp * sizeof(int16_t);
            m_gemv_w = (int16_t *)tool::malloc_aligned(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            if (!m_gemv_w) return false;
            for (int c = 0; c < C; ++c)
                for (int m = 0; m < M; ++m) {
                    int16_t *dst = m_gemv_w + ((size_t)c * M + m) * Kp;
                    const int16_t *src = w + ((size_t)c * M + m) * K;
                    memcpy(dst, src, K * sizeof(int16_t));
                    memset(dst + K, 0, (Kp - K) * sizeof(int16_t));
                }
            m_gemv_src = (const void *)w; m_gemv_kp = Kp; m_gemv_m = M; m_gemv_c = C;
        }
        int16_t xpad[64];
        for (int c = 0; c < C; ++c) {
            const int16_t *xc = x + (size_t)c * K;
            memcpy(xpad, xc, K * sizeof(int16_t));
            memset(xpad + K, 0, (Kp - K) * sizeof(int16_t));
            for (int m = 0; m < M; ++m)
                base::dotprod(m_gemv_w + ((size_t)c * M + m) * Kp, xpad,
                              y + (size_t)c * M + m, Kp, mac_shift);
        }
        return true;
    }
#endif

    template <typename T>
    void forward_native_template(ModelContext *context, runtime_mode_t mode)
    {
        TensorBase *input0 = context->get_tensor(m_inputs_index[0]);
        TensorBase *input1 = context->get_tensor(m_inputs_index[1]);
        TensorBase *output = context->get_tensor(m_outputs_index[0]);
        const std::vector<int> &input0_shape = input0->get_shape();
        const std::vector<int> &input1_shape = input1->get_shape();

        assert(m_activation == Linear || m_activation == ReLU);
        assert(input0_shape.size() >= 1 && input0_shape.size() <= 4);
        assert(input1_shape.size() >= 1 && input1_shape.size() <= 4);

        const bool input0_vector = input0_shape.size() == 1;
        const bool input1_vector = input1_shape.size() == 1;
        const int m = input0_vector ? 1 : input0_shape[input0_shape.size() - 2];
        const int k = input0_shape.back();
        const int input1_k = input1_vector ? input1_shape[0] : input1_shape[input1_shape.size() - 2];
        const int n = input1_vector ? 1 : input1_shape.back();
        assert(k == input1_k);

        const int input0_batch_rank = input0_vector ? 0 : input0_shape.size() - 2;
        const int input1_batch_rank = input1_vector ? 0 : input1_shape.size() - 2;
        const int batch_rank = std::max(input0_batch_rank, input1_batch_rank);
        std::vector<int> output_batch_shape(batch_rank, 1);
        std::vector<int> input0_batch_shape(batch_rank, 1);
        std::vector<int> input1_batch_shape(batch_rank, 1);

        for (int i = 0; i < input0_batch_rank; ++i) {
            input0_batch_shape[batch_rank - input0_batch_rank + i] = input0_shape[i];
        }
        for (int i = 0; i < input1_batch_rank; ++i) {
            input1_batch_shape[batch_rank - input1_batch_rank + i] = input1_shape[i];
        }

        int batch_count = 1;
        for (int i = 0; i < batch_rank; ++i) {
            const int input0_batch = input0_batch_shape[i];
            const int input1_batch = input1_batch_shape[i];
            assert(input0_batch == 1 || input1_batch == 1 || input0_batch == input1_batch);
            output_batch_shape[i] = std::max(input0_batch, input1_batch);
            batch_count *= output_batch_shape[i];
        }

        const T *input0_data = static_cast<const T *>(input0->get_element_ptr());
        const T *input1_data = static_cast<const T *>(input1->get_element_ptr());
        T *output_data = static_cast<T *>(output->get_element_ptr());
        const int mac_shift = output->exponent - input0->exponent - input1->exponent;
#ifdef CAP2_MIX_GEMV
        if (sizeof(T) == 2 && input0_shape.size() == 3 && input1_shape.size() == 4 &&
            input1_shape[0] == 1 && input1_shape[3] == 1 &&
            input0_shape[0] == input1_shape[1] && input0_shape[2] == input1_shape[2] &&
            input1_shape[1] > 1 && m_activation == Linear) {
#if CAP2_MIX_GEMV >= 2
            if (run_grouped_kn_i16((const int16_t *)input0_data, (const int16_t *)input1_data,
                                   (int16_t *)output_data, (int)input0_shape[0],
                                   (int)input0_shape[1], (int)input0_shape[2], mac_shift)) {
#else
            if (run_grouped_gemv_i16((const int16_t *)input0_data, (const int16_t *)input1_data,
                                     (int16_t *)output_data, (int)input0_shape[0],
                                     (int)input0_shape[1], (int)input0_shape[2], mac_shift)) {
#endif
                m_running_native_kernel = false;
                return;
            }
        }
#endif

        m_running_native_kernel = true;
        for (int batch = 0; batch < batch_count; ++batch) {
            int remainder = batch;
            int input0_batch_index = 0;
            int input1_batch_index = 0;
            int input0_batch_stride = 1;
            int input1_batch_stride = 1;
            for (int i = batch_rank - 1; i >= 0; --i) {
                const int coordinate = remainder % output_batch_shape[i];
                remainder /= output_batch_shape[i];
                input0_batch_index += (input0_batch_shape[i] == 1 ? 0 : coordinate) * input0_batch_stride;
                input1_batch_index += (input1_batch_shape[i] == 1 ? 0 : coordinate) * input1_batch_stride;
                input0_batch_stride *= input0_batch_shape[i];
                input1_batch_stride *= input1_batch_shape[i];
            }

            run_native_matrix(input0_data + input0_batch_index * m * k,
                              input1_data + input1_batch_index * k * n,
                              output_data + batch * m * n,
                              m,
                              n,
                              k,
                              mac_shift,
                              mode);
        }
        m_running_native_kernel = false;
    }

#ifdef CAP2_TIMEFC_UNPACK
    // time_fc weights are serialised as (N/8)HWC8: block n/8, then C(=K), then 8
    // columns.  Unpack once to plain [K,N], then use the native GEMM with the
    // same integer accumulation and rounding as the reference.
    bool run_timefc_gemm_i16(TensorBase *input0, TensorBase *input1, TensorBase *output)
    {
        auto &s0 = input0->get_shape();
        auto &s1 = input1->get_shape();
        if (s0.size() < 2 || s1.size() != 2) return false;
        const int k = s0.back();
        const int n = s1[1];
        if (s1[0] != k || n < 8 || (n % 8) != 0) return false;
        const int m = input0->get_size() / k;
        const int16_t *src = static_cast<const int16_t *>(input1->get_element_ptr());
        if (m_fc_src != (const void *)src || m_fc_k != k || m_fc_n != n) {
            if (m_fc_w) { free(m_fc_w); m_fc_w = nullptr; }
            m_fc_w = (int16_t *)tool::malloc_aligned((size_t)k * n * sizeof(int16_t),
                                                     MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            if (!m_fc_w) return false;
            for (int nn = 0; nn < n; ++nn)
                for (int kk = 0; kk < k; ++kk)
                    m_fc_w[kk * n + nn] = src[(size_t)(nn / 8) * k * 8 + (size_t)kk * 8 + (nn % 8)];
            m_fc_src = (const void *)src; m_fc_k = k; m_fc_n = n;
        }
        base::MatMulArgs<int16_t> a;
        a.a = static_cast<const int16_t *>(input0->get_element_ptr());
        a.b = m_fc_w;
        a.c = static_cast<int16_t *>(output->get_element_ptr());
        a.m = m; a.n = n; a.k = k;
        a.a_stride = k; a.b_stride = n; a.c_stride = n;
        a.row_start = 0; a.row_end = m;
        a.mac_shift = output->exponent - input0->exponent - input1->exponent;
        a.activation = (m_activation == ReLU) ? ReLU : Linear;
        base::matmul<int16_t>(a);
        m_running_native_kernel = false;
        return true;
    }
#endif

    void forward_as_conv(ModelContext *context, runtime_mode_t mode)
    {
        std::vector<int> padding(4, 0);
        TensorBase *input0 = context->get_tensor(m_inputs_index[0]);
        TensorBase *input1 = context->get_tensor(m_inputs_index[1]);
        TensorBase *output = context->get_tensor(m_outputs_index[0]);
        std::vector<int> origin_input0_shape = input0->get_shape();
        std::vector<int> origin_input1_shape = input1->get_shape();
        std::vector<int> origin_output_shape = output->get_shape();
#ifdef CAP2_TIMEFC_UNPACK
        if (quant_type == QUANT_TYPE_SYMM_16BIT && run_timefc_gemm_i16(input0, input1, output)) return;
#endif

        // input: MK -> NHWC; filter: KN -> HWIO; output: MN -> NHWC
        if (origin_input1_shape.size() <= 2) {
            // A shared rank-1/2 weight: every leading dim of input0 folds into M, so the
            // whole batch is one Conv that reuses the filter and splits rows across cores.
            const int k = origin_input0_shape.back();
            const int m = input0->get_size() / k;
            const int n = origin_input1_shape.size() == 1 ? 1 : origin_input1_shape.back();
            input0->set_shape({1, 1, m, k});
            input1->set_shape({1, 1, k, n});
            output->set_shape({1, 1, m, n});

            base::ConvOpArgs m_args(output,
                                    input0,
                                    padding,
                                    input1 /*filter*/,
                                    {1, 1} /*strides*/,
                                    {1, 1} /*dilations*/,
                                    1 /*group*/,
                                    nullptr /*bias*/,
                                    m_activation,
                                    nullptr,
                                    mode,
                                    quant_type); // do not support PReLU and Leaky RelU
            run_conv_args(m_args);

        } else {
            // batched matrix multiply
            size_t input0_dtype_bytes = input0->get_dtype_bytes();
            void *input0_element = input0->get_element_ptr();
            size_t input1_dtype_bytes = input1->get_dtype_bytes();
            void *input1_element = input1->get_element_ptr();
            size_t output_dtype_bytes = output->get_dtype_bytes();
            void *output_element = output->get_element_ptr();

            if (origin_input0_shape.size() == 1 && origin_input1_shape.size() > 2) {
                int input1_batch_size = 1;
                for (int i = 0; i < origin_input1_shape.size() - 2; i++) {
                    input1_batch_size *= origin_input1_shape[i];
                }

                int c = origin_input1_shape[origin_input1_shape.size() - 2];
                int n = origin_input1_shape.back();
                int align = quant_type == QUANT_TYPE_SYMM_8BIT ? 16 : 8;
                bool is_align = (c * n % align) == 0;
                input1->set_shape({input1_batch_size, c, n});

                // input: NHWC
                input0->set_shape({1, 1, 1, origin_input0_shape.back()});
                // output: NHWC
                output->set_shape({input1_batch_size, origin_output_shape.back()});

                TensorBase input1_tmp({1, 1, c, n} /*shape*/,
                                      input1_element /*element*/,
                                      input1->exponent /*exponent*/,
                                      input1->dtype /*dtype*/,
                                      is_align ? false : true /*deep*/,
                                      input1->caps /*caps*/);

                for (int i = 0; i < input1_batch_size; i++) {
                    // filter: HWIO
                    if (!is_align) {
                        input1_tmp.assign({1, 1, c, n} /*shape*/,
                                          static_cast<char *>(input1_element) +
                                              input1_dtype_bytes * input1->get_element_index({i, 0, 0}) /*element*/,
                                          input1->exponent /*exponent*/,
                                          input1->dtype /*dtype*/);
                    } else {
                        input1_tmp.set_element_ptr(static_cast<char *>(input1_element) +
                                                   input1_dtype_bytes * input1->get_element_index({i, 0, 0}));
                    }

                    // output: NHWC
                    TensorBase output_tmp({1, 1, 1, origin_output_shape.back()} /*shape*/,
                                          static_cast<char *>(output_element) +
                                              output_dtype_bytes * output->get_element_index({i, 0}) /*element*/,
                                          output->exponent /*exponent*/,
                                          output->dtype /*dtype*/,
                                          false /*deep*/,
                                          output->caps /*caps*/);

                    base::ConvOpArgs m_args(&output_tmp,
                                            input0,
                                            padding,
                                            &input1_tmp /*filter*/,
                                            {1, 1} /*strides*/,
                                            {1, 1} /*dilations*/,
                                            1 /*group*/,
                                            nullptr /*bias*/,
                                            m_activation,
                                            nullptr,
                                            mode,
                                            quant_type); // do not support PReLU and Leaky RelU
                    run_conv_args(m_args);
                }

            } else if (std::max(origin_input0_shape.size(), origin_input1_shape.size()) == 3) {
                int input0_batch = origin_input0_shape.size() == 2 ? 1 : origin_input0_shape[0];
                int input1_batch = origin_input1_shape.size() == 2 ? 1 : origin_input1_shape[0];

                int c = origin_input1_shape[origin_input1_shape.size() - 2];
                int n = origin_input1_shape.back();
                int align = quant_type == QUANT_TYPE_SYMM_8BIT ? 16 : 8;
                bool is_align = (c * n % align) == 0;
                input0->set_shape(
                    {input0_batch, origin_input0_shape[origin_input0_shape.size() - 2], origin_input0_shape.back()});
                input1->set_shape({input1_batch, c, n});
                int max_batch = std::max(input0_batch, input1_batch);

                TensorBase input1_tmp({1, 1, c, n} /*shape*/,
                                      input1_element /*element*/,
                                      input1->exponent /*exponent*/,
                                      input1->dtype /*dtype*/,
                                      is_align ? false : true /*deep*/,
                                      input1->caps /*caps*/);

                for (int i = 0; i < max_batch; i++) {
                    // input: NHWC
                    int input0_i = input0_batch == 1 ? 0 : i;
                    TensorBase input0_tmp({1,
                                           1,
                                           origin_input0_shape[origin_input0_shape.size() - 2],
                                           origin_input0_shape.back()} /*shape*/,
                                          static_cast<char *>(input0_element) +
                                              input0_dtype_bytes *
                                                  input0->get_element_index({input0_i, 0, 0}) /*element*/,
                                          input0->exponent /*exponent*/,
                                          input0->dtype /*dtype*/,
                                          false /*deep*/,
                                          input0->caps /*caps*/);

                    // filter: HWIO
                    int input1_i = input1_batch == 1 ? 0 : i;
                    if (!is_align) {
                        input1_tmp.assign({1, 1, c, n} /*shape*/,
                                          static_cast<char *>(input1_element) +
                                              input1_dtype_bytes *
                                                  input1->get_element_index({input1_i, 0, 0}) /*element*/,
                                          input1->exponent /*exponent*/,
                                          input1->dtype /*dtype*/);
                    } else {
                        input1_tmp.set_element_ptr(static_cast<char *>(input1_element) +
                                                   input1_dtype_bytes * input1->get_element_index({input1_i, 0, 0}));
                    }

                    // output: NHWC
                    TensorBase output_tmp({1,
                                           1,
                                           origin_output_shape[origin_output_shape.size() - 2],
                                           origin_output_shape.back()} /*shape*/,
                                          static_cast<char *>(output_element) +
                                              output_dtype_bytes * output->get_element_index({i, 0, 0}) /*element*/,
                                          output->exponent /*exponent*/,
                                          output->dtype /*dtype*/,
                                          false /*deep*/,
                                          output->caps /*caps*/);

                    base::ConvOpArgs m_args(&output_tmp,
                                            &input0_tmp,
                                            padding,
                                            &input1_tmp /*filter*/,
                                            {1, 1} /*strides*/,
                                            {1, 1} /*dilations*/,
                                            1 /*group*/,
                                            nullptr /*bias*/,
                                            m_activation,
                                            nullptr,
                                            mode,
                                            quant_type); // do not support PReLU and Leaky RelU
                    run_conv_args(m_args);
                }

            } else if (std::max(origin_input0_shape.size(), origin_input1_shape.size()) == 4) {
                int input0_batch0 = origin_input0_shape.size() == 2 ? 1
                    : origin_input0_shape.size() == 3               ? 1
                                                                    : origin_input0_shape[0];
                int input1_batch0 = origin_input1_shape.size() == 2 ? 1
                    : origin_input1_shape.size() == 3               ? 1
                                                                    : origin_input1_shape[0];
                int input0_batch1 = origin_input0_shape.size() == 2 ? 1
                    : origin_input0_shape.size() == 3               ? origin_input0_shape[0]
                                                                    : origin_input0_shape[1];
                int input1_batch1 = origin_input1_shape.size() == 2 ? 1
                    : origin_input1_shape.size() == 3               ? origin_input1_shape[0]
                                                                    : origin_input1_shape[1];

                int c = origin_input1_shape[origin_input1_shape.size() - 2];
                int n = origin_input1_shape.back();
                int align = quant_type == QUANT_TYPE_SYMM_8BIT ? 16 : 8;
                bool is_align = (c * n % align) == 0;
                input0->set_shape({input0_batch0,
                                   input0_batch1,
                                   origin_input0_shape[origin_input0_shape.size() - 2],
                                   origin_input0_shape.back()});
                input1->set_shape({input1_batch0, input1_batch1, c, n});
                int max_batch0 = std::max(input0_batch0, input1_batch0);
                int max_batch1 = std::max(input0_batch1, input1_batch1);

                TensorBase input1_tmp({1, 1, c, n} /*shape*/,
                                      input1_element /*element*/,
                                      input1->exponent /*exponent*/,
                                      input1->dtype /*dtype*/,
                                      is_align ? false : true /*deep*/,
                                      input1->caps /*caps*/);

                for (int i = 0; i < max_batch0; i++) {
                    int input0_i = input0_batch0 == 1 ? 0 : i;
                    int input1_i = input1_batch0 == 1 ? 0 : i;

                    for (int j = 0; j < max_batch1; j++) {
                        int input0_j = input0_batch1 == 1 ? 0 : j;
                        int input1_j = input1_batch1 == 1 ? 0 : j;

                        // input: NHWC
                        TensorBase input0_tmp({1,
                                               1,
                                               origin_input0_shape[origin_input0_shape.size() - 2],
                                               origin_input0_shape.back()} /*shape*/,
                                              static_cast<char *>(input0_element) +
                                                  input0_dtype_bytes *
                                                      input0->get_element_index({input0_i, input0_j, 0, 0}) /*element*/,
                                              input0->exponent /*exponent*/,
                                              input0->dtype /*dtype*/,
                                              false /*deep*/,
                                              input0->caps /*caps*/);

                        // filter: HWIO
                        if (!is_align) {
                            input1_tmp.assign({1, 1, c, n} /*shape*/,
                                              static_cast<char *>(input1_element) +
                                                  input1_dtype_bytes *
                                                      input1->get_element_index({input1_i, input1_j, 0, 0}) /*element*/,
                                              input1->exponent /*exponent*/,
                                              input1->dtype /*dtype*/);
                        } else {
                            input1_tmp.set_element_ptr(static_cast<char *>(input1_element) +
                                                       input1_dtype_bytes *
                                                           input1->get_element_index({input1_i, input1_j, 0, 0}));
                        }

                        // output: NHWC
                        TensorBase output_tmp({1,
                                               1,
                                               origin_output_shape[origin_output_shape.size() - 2],
                                               origin_output_shape.back()} /*shape*/,
                                              static_cast<char *>(output_element) +
                                                  output_dtype_bytes *
                                                      output->get_element_index({i, j, 0, 0}) /*element*/,
                                              output->exponent /*exponent*/,
                                              output->dtype /*dtype*/,
                                              false /*deep*/,
                                              output->caps /*caps*/);

                        base::ConvOpArgs m_args(&output_tmp,
                                                &input0_tmp,
                                                padding,
                                                &input1_tmp /*filter*/,
                                                {1, 1} /*strides*/,
                                                {1, 1} /*dilations*/,
                                                1 /*group*/,
                                                nullptr /*bias*/,
                                                m_activation,
                                                nullptr,
                                                mode,
                                                quant_type); // do not support PReLU and Leaky RelU
                        run_conv_args(m_args);
                    }
                }

            } else {
                ESP_LOGE("MatMul",
                         "Impossible matmul, input0 dims: %d, input1 dims: %d",
                         origin_input0_shape.size(),
                         origin_input1_shape.size());
            }
        }

        input0->set_shape(origin_input0_shape);
        input1->set_shape(origin_input1_shape);
        output->set_shape(origin_output_shape);
    }

#ifdef CAP2_MATMUL_GEMM
    // Fold [..., M, K] x [K, N] into one native GEMM when the weight is rank 2.
    // Same integer accumulation, shift and round-half-up as the conv path.
    bool forward_gemm_i16(ModelContext *context)
    {
        TensorBase *input0 = context->get_tensor(m_inputs_index[0]);
        TensorBase *input1 = context->get_tensor(m_inputs_index[1]);
        TensorBase *output = context->get_tensor(m_outputs_index[0]);
        auto &s0 = input0->get_shape();
        auto &s1 = input1->get_shape();
        if (s0.size() < 2 || s1.size() != 2) return false;
        const int k = s0.back();
        if (s1[0] != k) return false;
        const int m = input0->get_size() / k;
        const int n = s1[1];
        if (n < 8 || (n % 8) != 0) return false;
        base::MatMulArgs<int16_t> a;
        a.a = static_cast<const int16_t *>(input0->get_element_ptr());
        a.b = static_cast<const int16_t *>(input1->get_element_ptr());
        a.c = static_cast<int16_t *>(output->get_element_ptr());
        a.m = m; a.n = n; a.k = k;
        a.a_stride = k; a.b_stride = n; a.c_stride = n;
        a.row_start = 0; a.row_end = m;
        a.mac_shift = output->exponent - input0->exponent - input1->exponent;
        a.activation = (m_activation == ReLU) ? ReLU : Linear;
        base::matmul<int16_t>(a);
        m_running_native_kernel = false;
        return true;
    }
#endif

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO)
    {
        if (m_input1_native_kn && quant_type == QUANT_TYPE_SYMM_8BIT) {
            forward_native_template<int8_t>(context, mode);
            return;
        }
        if (m_input1_native_kn && quant_type == QUANT_TYPE_SYMM_16BIT) {
            forward_native_template<int16_t>(context, mode);
            return;
        }
#ifdef CAP2_MATMUL_GEMM
        if (!m_input1_native_kn && quant_type == QUANT_TYPE_SYMM_16BIT && forward_gemm_i16(context)) return;
#endif
        forward_as_conv(context, mode);
    }

    /**
     * @brief deserialize MatMul module instance by node serialization information
     */
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        Module *matmul_op = nullptr;

        activation_type_t activation_type;
        quant_type_t quant_type = QUANT_TYPE_NONE;
        std::string quant_type_str;
        std::string input1_layout = "packed";
        fbs_model->get_operation_attribute(node_name, "activation", activation_type);
        // Prebuilt fbs_model only maps S8/S16/F32. Read the raw string first so
        // W8A16 is not lost if the library treats it as unknown.
        if (fbs_model->get_operation_attribute(node_name, "quant_type", quant_type_str) == ESP_OK &&
            quant_type_str == "W8A16") {
            quant_type = QUANT_TYPE_SYMM_W8A16;
        } else {
            fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);
        }
        fbs_model->get_operation_attribute(node_name, "input1_layout", input1_layout);

        // Create module
        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT ||
            quant_type == QUANT_TYPE_SYMM_W8A16) {
            matmul_op = new MatMul(activation_type, node_name.c_str(), quant_type, input1_layout == "native_kn");
        }

        return matmul_op;
    }

    void print()
    {
        ESP_LOGI("MatMul",
                 "activation: %s, "
                 "quant_type: %s, "
                 "input1_layout: %s.",
                 activation_type_to_string(m_activation),
                 quant_type_to_string(quant_type),
                 m_input1_native_kn ? "native_kn" : "packed");
    }
};
} // namespace module
} // namespace dl
