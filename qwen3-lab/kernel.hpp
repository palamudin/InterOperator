#pragma once
// Batch-one Q8 matrix-vector kernels for AMD Zen 3 / AVX2.
#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <omp.h>
namespace io {
constexpr int D = 1024, FF = 3072, HEAD = 128, KV = 8, Q = 16, LAYERS = 28, VOCAB = 151936;
struct alignas(64) Panel {
    uint16_t scale[32];
    int8_t group[8][32][4];
};
static_assert(sizeof(Panel) == 1088);
struct alignas(64) X {
    int8_t data[FF];
    float scale[FF / 32];
};

inline void quantize(const float *p, X &x, int n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / 32; b++, p += 32) {
        __m256 v[4], peak = _mm256_setzero_ps();
        for (int j = 0; j < 4; j++) {
            v[j] = _mm256_loadu_ps(p + 8 * j);
            peak = _mm256_max_ps(peak, _mm256_andnot_ps(sign, v[j]));
        }
        auto m = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        const float hi = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        x.scale[b] = _cvtsh_ss(_cvtss_sh(hi / 127.0f, 0));
        const auto inv = _mm256_set1_ps(hi == 0.0f ? 0.0f : 127.0f / hi);
        __m256i z[4];
        for (int j = 0; j < 4; j++)
            z[j] = _mm256_cvtps_epi32(_mm256_mul_ps(v[j], inv));
        auto bytes =
            _mm256_packs_epi16(_mm256_packs_epi32(z[0], z[1]), _mm256_packs_epi32(z[2], z[3]));
        bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_store_si256(reinterpret_cast<__m256i *>(x.data + b * 32), bytes);
    }
}

inline void hint(const void *p) {
    _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0);
}
inline void prefetch_lines(const void *p, int lines) {
    for (int i = 0; i < lines; i++)
        hint(static_cast<const char *>(p) + 64 * i);
}

// One output tile contains 32 rows. Each SIMD lane is a distinct output
// neuron, keeping the block sum integral until all 32 input codes contribute.
template <bool Prefetch>
inline __attribute__((always_inline)) void step(const Panel &p, const Panel *next, const int8_t *x,
                                                float d, __m256 (&y)[4]) {
    __m256i sum[4] = {};
    if constexpr (Prefetch)
        hint(next->scale);
#pragma GCC unroll 4
    for (int j = 0; j < 8; j++) {
        if constexpr (Prefetch) {
            hint(&next->group[j][0][0]);
            hint(&next->group[j][16][0]);
        }
        int32_t word;
        std::memcpy(&word, x + 4 * j, sizeof(word));
        const auto sx = _mm256_set1_epi32(word);
        const auto ax = _mm256_abs_epi8(sx);
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
            const auto w = _mm256_load_si256((const __m256i *)&p.group[j][8 * k][0]);
            const auto signed_w = _mm256_sign_epi8(w, sx);
            const auto pairs = _mm256_maddubs_epi16(ax, signed_w);
            const auto part = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            sum[k] = _mm256_add_epi32(sum[k], part);
        }
    }
    for (int k = 0; k < 4; k++) {
        const auto s = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p.scale + k * 8)));
        const auto scale = _mm256_mul_ps(s, _mm256_set1_ps(d));
        y[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[k]), scale, y[k]);
    }
}

inline void scalar(const Panel *w, int blocks, int tiles, const X &x, float *out,
                   bool add = false) {
    for (int t = 0; t < tiles; t++)
        for (int r = 0; r < 32; r++) {
            float y = add ? out[32 * t + r] : 0;
            for (int b = 0; b < blocks; b++) {
                const auto &p = w[t * blocks + b];
                int dot = 0;
                for (int j = 0; j < 32; j++)
                    dot += p.group[j / 4][r][j % 4] * x.data[b * 32 + j];
                y = std::fma(float(dot), _cvtsh_ss(p.scale[r]) * x.scale[b], y);
            }
            out[32 * t + r] = y;
        }
}

// All pointers passed to this function refer to panels in one packed
// allocation. The final lookahead either ends at the shard boundary or
// continues into the assigned shard of the next matrix.
template <bool Prefetch>
__attribute__((noinline)) void rows(const Panel *w, int blocks, int tiles, const X &x, float *out,
                                    int lead, const Panel *next, bool add) {
    const Panel *limit = w + tiles * blocks;
    for (int t = 0; t < tiles; t++) {
        __m256 acc[4] = {};
        if (add)
            for (int k = 0; k < 4; k++)
                acc[k] = _mm256_loadu_ps(out + 32 * t + 8 * k);
        for (int b = 0; b < blocks; b++, w++) {
            if constexpr (Prefetch) {
                const Panel *target = w + lead;
                // Stop at the boundary by pointing trailing hints back to
                // the current panel. Both paths issue the same hint count.
                if (target >= limit)
                    target = next ? next + (target - limit) : w;
                step<true>(*w, target, x.data + b * 32, x.scale[b], acc);
            } else {
                step<false>(*w, nullptr, x.data + b * 32, x.scale[b], acc);
            }
        }
        for (int k = 0; k < 4; k++)
            _mm256_storeu_ps(out + 32 * t + 8 * k, acc[k]);
    }
}
struct Options {
    int lead_bytes, add;
    const Panel *next;
};
static_assert(offsetof(Options, next) == 8 && offsetof(X, scale) == 3072);
using Kernel = void(const Panel *, const X *, float *, int, int, const Options *);
extern "C" {
extern Kernel panel_plain, panel_t0, panel_t1, panel_nta, panel_scale;
}
using PairKernel = void(const Panel *, const X **, float **, int, int, int);
extern "C" {
extern PairKernel pair_reload, pair_share, pair_plain;
}
struct Matrix {
    const Panel *data;
    int cols, count;
    int tiles() const {
        return count / 32;
    }
    int blocks() const {
        return cols / 32;
    }
    const Panel *begin(int tid, int nt) const {
        return data + (tiles() * tid / nt) * blocks();
    }
    void part(const X &x, float *out, int lead, const Matrix *next, int tid, int nt, bool add,
              Kernel *kernel) const {
        int start = tiles() * tid / nt, end = tiles() * (tid + 1) / nt;
        const auto *first = data + start * blocks();
        if (kernel) {
            const Options options{int(lead * sizeof(Panel)), int(add),
                                  next ? next->begin(tid, nt) : nullptr};
            kernel(first, &x, out + start * 32, blocks(), end - start, &options);
            return;
        }
        if (lead)
            rows<true>(first, blocks(), end - start, x, out + start * 32, lead,
                       next ? next->begin(tid, nt) : nullptr, add);
        else
            rows<false>(first, blocks(), end - start, x, out + start * 32, 0, nullptr, add);
    }
    void run(const X &x, float *out, int lead, const Matrix *next, int nt, bool add = false,
             Kernel *kernel = nullptr) const {
        if (nt == 1)
            return part(x, out, lead, next, 0, 1, add, kernel);
#pragma omp parallel num_threads(nt)
        {
            part(x, out, lead, next, omp_get_thread_num(), omp_get_num_threads(), add, kernel);
        }
    }
};
} // namespace io
