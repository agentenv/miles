// Pure C++17 implementation of sparse AdamW with AVX-512 and portable fallbacks.
// All code, comments, and identifiers are strictly in English.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <thread>
#include <algorithm>

#if defined(__x86_64__) && defined(__AVX512F__)
#include <immintrin.h>
#define HAVE_AVX512 1
#else
#define HAVE_AVX512 0
#endif

namespace {

inline uint16_t float_to_bfloat16_scalar(float val) {
    uint32_t x;
    std::memcpy(&x, &val, sizeof(x));
    uint32_t lsb = (x >> 16) & 1U;
    uint32_t rounding_bias = 0x7FFFU + lsb;
    x += rounding_bias;
    return static_cast<uint16_t>(x >> 16);
}

void update_slot_scalar(
    float* param_ptr,
    float* exp_avg_ptr,
    float* exp_avg_sq_ptr,
    const float* grad_ptr,
    uint16_t* bf16_out_ptr,
    int64_t slot_dim,
    float step_size,
    float sqrt_bc2,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float eps
) {
    for (int64_t d = 0; d < slot_dim; ++d) {
        float g = grad_ptr[d];
        float m = beta1 * exp_avg_ptr[d] + one_minus_beta1 * g;
        float v = beta2 * exp_avg_sq_ptr[d] + one_minus_beta2 * (g * g);
        exp_avg_ptr[d] = m;
        exp_avg_sq_ptr[d] = v;

        float denom = (std::sqrt(v) / sqrt_bc2) + eps;
        float p = param_ptr[d] - step_size * (m / denom);
        param_ptr[d] = p;

        if (bf16_out_ptr != nullptr) {
            bf16_out_ptr[d] = float_to_bfloat16_scalar(p);
        }
    }
}

#if HAVE_AVX512
void update_slot_avx512(
    float* param_ptr,
    float* exp_avg_ptr,
    float* exp_avg_sq_ptr,
    const float* grad_ptr,
    uint16_t* bf16_out_ptr,
    int64_t slot_dim,
    float step_size,
    float sqrt_bc2,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float eps
) {
    const __m512 v_beta1 = _mm512_set1_ps(beta1);
    const __m512 v_one_minus_beta1 = _mm512_set1_ps(one_minus_beta1);
    const __m512 v_beta2 = _mm512_set1_ps(beta2);
    const __m512 v_one_minus_beta2 = _mm512_set1_ps(one_minus_beta2);
    const __m512 v_step_size = _mm512_set1_ps(step_size);
    const __m512 v_sqrt_bc2 = _mm512_set1_ps(sqrt_bc2);
    const __m512 v_eps = _mm512_set1_ps(eps);

    int64_t d = 0;
    for (; d + 16 <= slot_dim; d += 16) {
        __m512 g = _mm512_loadu_ps(grad_ptr + d);
        __m512 m_old = _mm512_loadu_ps(exp_avg_ptr + d);
        __m512 m = _mm512_add_ps(_mm512_mul_ps(v_beta1, m_old), _mm512_mul_ps(v_one_minus_beta1, g));
        _mm512_storeu_ps(exp_avg_ptr + d, m);

        __m512 v_old = _mm512_loadu_ps(exp_avg_sq_ptr + d);
        __m512 g2 = _mm512_mul_ps(g, g);
        __m512 v = _mm512_add_ps(_mm512_mul_ps(v_beta2, v_old), _mm512_mul_ps(v_one_minus_beta2, g2));
        _mm512_storeu_ps(exp_avg_sq_ptr + d, v);

        __m512 denom = _mm512_add_ps(_mm512_div_ps(_mm512_sqrt_ps(v), v_sqrt_bc2), v_eps);
        __m512 update = _mm512_mul_ps(v_step_size, _mm512_div_ps(m, denom));

        __m512 p_old = _mm512_loadu_ps(param_ptr + d);
        __m512 p = _mm512_sub_ps(p_old, update);
        _mm512_storeu_ps(param_ptr + d, p);

        if (bf16_out_ptr != nullptr) {
            alignas(64) float p_arr[16];
            _mm512_store_ps(p_arr, p);
            for (int k = 0; k < 16; ++k) {
                bf16_out_ptr[d + k] = float_to_bfloat16_scalar(p_arr[k]);
            }
        }
    }

    if (d < slot_dim) {
        update_slot_scalar(
            param_ptr + d,
            exp_avg_ptr + d,
            exp_avg_sq_ptr + d,
            grad_ptr + d,
            bf16_out_ptr != nullptr ? bf16_out_ptr + d : nullptr,
            slot_dim - d,
            step_size,
            sqrt_bc2,
            beta1,
            one_minus_beta1,
            beta2,
            one_minus_beta2,
            eps
        );
    }
}
#endif

} // anonymous namespace

extern "C" {

int is_avx512_compiled() {
    return HAVE_AVX512;
}

int sparse_adamw_update(
    float* param,
    float* exp_avg,
    float* exp_avg_sq,
    uint32_t* step_s,
    const float* grad,
    const int64_t* active_slot_ids,
    int64_t num_active_slots,
    int64_t slot_dim,
    float lr,
    float beta1,
    float beta2,
    float eps,
    uint16_t* bf16_out,
    int num_threads
) {
    if (num_active_slots <= 0 || slot_dim <= 0) {
        return 0;
    }

    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    }
    num_threads = static_cast<int>(std::min<int64_t>(num_threads, num_active_slots));

    const float one_minus_beta1 = 1.0f - beta1;
    const float one_minus_beta2 = 1.0f - beta2;

    auto worker = [&](int64_t start_idx, int64_t end_idx) {
        for (int64_t i = start_idx; i < end_idx; ++i) {
            int64_t slot_idx = active_slot_ids[i];
            uint32_t s = step_s[slot_idx] + 1U;
            step_s[slot_idx] = s;

            float bc1 = 1.0f - std::pow(beta1, static_cast<float>(s));
            float bc2 = 1.0f - std::pow(beta2, static_cast<float>(s));
            float step_size = lr / bc1;
            float sqrt_bc2 = std::sqrt(bc2);

            float* p_ptr = param + slot_idx * slot_dim;
            float* m_ptr = exp_avg + slot_idx * slot_dim;
            float* v_ptr = exp_avg_sq + slot_idx * slot_dim;
            const float* g_ptr = grad + i * slot_dim;
            uint16_t* b_ptr = (bf16_out != nullptr) ? (bf16_out + i * slot_dim) : nullptr;

#if HAVE_AVX512
            update_slot_avx512(
                p_ptr, m_ptr, v_ptr, g_ptr, b_ptr,
                slot_dim, step_size, sqrt_bc2,
                beta1, one_minus_beta1, beta2, one_minus_beta2, eps
            );
#else
            update_slot_scalar(
                p_ptr, m_ptr, v_ptr, g_ptr, b_ptr,
                slot_dim, step_size, sqrt_bc2,
                beta1, one_minus_beta1, beta2, one_minus_beta2, eps
            );
#endif
        }
    };

    if (num_threads == 1) {
        worker(0, num_active_slots);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        int64_t chunk = (num_active_slots + num_threads - 1) / num_threads;
        for (int t = 0; t < num_threads; ++t) {
            int64_t start_idx = t * chunk;
            int64_t end_idx = std::min(start_idx + chunk, num_active_slots);
            if (start_idx < end_idx) {
                threads.emplace_back(worker, start_idx, end_idx);
            }
        }
        for (auto& th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    return 0;
}

int zero_moments_c(
    float* exp_avg,
    float* exp_avg_sq,
    uint32_t* step_s,
    int64_t num_slots,
    int64_t slot_dim,
    int reset_steps,
    int num_threads
) {
    if (num_slots <= 0 || slot_dim <= 0) {
        return 0;
    }

    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    }
    num_threads = static_cast<int>(std::min<int64_t>(num_threads, num_slots));

    auto worker = [&](int64_t start_slot, int64_t end_slot) {
        int64_t num_elements = (end_slot - start_slot) * slot_dim;
        std::memset(exp_avg + start_slot * slot_dim, 0, num_elements * sizeof(float));
        std::memset(exp_avg_sq + start_slot * slot_dim, 0, num_elements * sizeof(float));
        if (reset_steps && step_s != nullptr) {
            std::memset(step_s + start_slot, 0, (end_slot - start_slot) * sizeof(uint32_t));
        }
    };

    if (num_threads == 1) {
        worker(0, num_slots);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        int64_t chunk = (num_slots + num_threads - 1) / num_threads;
        for (int t = 0; t < num_threads; ++t) {
            int64_t start_idx = t * chunk;
            int64_t end_idx = std::min(start_idx + chunk, num_slots);
            if (start_idx < end_idx) {
                threads.emplace_back(worker, start_idx, end_idx);
            }
        }
        for (auto& th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    return 0;
}

} // extern "C"
