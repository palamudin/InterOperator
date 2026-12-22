#pragma once
#include "kernel.hpp"
#include <array>
#include <map>
#include <cstdio>
#include <vector>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace io {
constexpr size_t SZ = 633495616 + 65536;
constexpr int MAXCTX = 4096;
struct Weights {
    void *base;
    explicit Weights(const char *file) {
        int fd = open(file, O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("cannot open the packed model");
        struct stat st{};
        if (fstat(fd, &st) || st.st_size != off_t(SZ)) {
            close(fd);
            throw std::runtime_error("use pack.py to prepare this model first");
        }
        base = mmap(nullptr, SZ, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED)
            throw std::runtime_error("model mapping failed");
        if (std::memcmp(base, "INTEROP-Q3-Q8-v1", 16)) {
            munmap(base, SZ);
            throw std::runtime_error("bad packed model header");
        }
    }
    Weights(const Weights &) = delete;
    Weights &operator=(const Weights &) = delete;
    ~Weights() {
        munmap(base, SZ);
    }
};
struct Layer {
    const float *att, *qn, *kn, *ff;
    Matrix qkv, proj, gate_up, down;
    std::map<int, std::vector<Panel>> tiles;
    // Offline permutation. Each stripe contains matching gate, up and down
    // panels. Numeric weights and the summation order within each output stay fixed.
    void stripe(int width) {
        if (!width || tiles.count(width))
            return;
        if (width % 32 || FF % width)
            throw std::runtime_error("invalid FFN stripe width");
        auto &buf = tiles[width];
        buf.reserve(3 * FF * D / 1024 + 32);
        int depth = width / 32;
        for (int b = 0; b < FF / 32; b += depth) {
            for (int base : {0, FF / 32}) {
                auto *start = gate_up.data + (b + base) * (D / 32);
                buf.insert(buf.end(), start, start + depth * (D / 32));
            }
            for (int out = 0; out < D / 32; out++) {
                auto *start = down.data + out * (FF / 32) + b;
                buf.insert(buf.end(), start, start + depth);
            }
        }
        buf.resize(buf.size() + 32);
    }
};
struct Model {
    Weights file;
    const float *final_norm;
    Layer layer[LAYERS];
    Matrix head;
    explicit Model(const char *fn) : file(fn) {
        auto *data = static_cast<const char *>(file.base) + 64;
        auto norm = [&](int n) {
            auto *p = reinterpret_cast<const float *>(data);
            data += n * 4;
            return p;
        };
        auto mat = [&](int n, int k) {
            auto *p = reinterpret_cast<const Panel *>(data);
            data += size_t(n / 32) * (k / 32) * sizeof(Panel);
            return Matrix{p, k, n};
        };
        final_norm = norm(D);
        for (auto &l : layer) {
            l.att = norm(D);
            l.qn = norm(HEAD);
            l.kn = norm(HEAD);
            l.ff = norm(D);
        }
        for (auto &l : layer) {
            l.qkv = mat(4 * D, D);
            l.proj = mat(D, 2 * D);
            l.gate_up = mat(2 * FF, D);
            l.down = mat(D, FF);
        }
        head = mat(VOCAB, D);
        if (data != static_cast<const char *>(file.base) + SZ - 65536)
            throw std::runtime_error("layout error");
    }
    void embed(int id, float *dst) const {
        if (id < 0 || id >= VOCAB)
            throw std::runtime_error("bad token");
        const auto *p = head.data + id / 32 * (D / 32);
        const int r = id % 32;
        for (int b = 0; b < D / 32; b++) {
            float scale = _cvtsh_ss(p[b].scale[r]);
            for (int j = 0; j < 32; j++)
                dst[32 * b + j] = scale * p[b].group[j / 4][r][j % 4];
        }
    }
};

inline void normalize(float *out, const float *in, const float *weight, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += double(in[i]) * in[i];
    const float inv = 1.0f / std::sqrt(float(sum / n) + 1.0e-6f);
    for (int i = 0; i < n; i++)
        out[i] = (in[i] * inv) * weight[i];
}
inline float sum8(__m256 z) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(z), _mm256_extractf128_ps(z, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}
inline float dot128(const float *a, const float *b) {
    __m256 z[4] = {};
    for (int i = 0; i < HEAD; i += 32)
        for (int k = 0; k < 4; k++)
            z[k] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + k * 8), _mm256_loadu_ps(b + i + k * 8),
                                   z[k]);
    return sum8(_mm256_add_ps(_mm256_add_ps(z[0], z[1]), _mm256_add_ps(z[2], z[3])));
}
inline void rotate(float *p, const float *c, const float *s) {
    for (int i = 0; i < HEAD / 2; i++) {
        float a = p[i], b = p[i + HEAD / 2];
        p[i] = a * c[i] - b * s[i];
        p[i + HEAD / 2] = a * s[i] + b * c[i];
    }
}
struct Plan {
    const char *label;
    int lead = 0;        // ordinary lookahead in panels
    bool carry = false;  // retarget trailing hints to the next operator
    int start_lines = 0; // additional down-weight lines during activation
    bool all = false;    // also cross attention and layer boundaries
    int stripe = 0;      // hidden features per producer / consumer pair
    Kernel *kernel = nullptr;
};

struct alignas(64) Work {
    float tmp[D], qkv[4 * D], context[2 * D], proj[D], gate_up[2 * FF], h[FF];
    X input, part;
    void striped(const Layer &l, const Plan &pl, int nt) {
        // One D-wide row of 32x32 panels contains D/1024 panels per neuron.
        static_assert(D == 32 * 32);
        const int k = pl.stripe;
        const Panel *cursor = l.tiles.at(k).data();
        for (int i = 0; i < FF; i += k) {
            Matrix pair{cursor, D, 2 * k};
            Matrix down{cursor + 2 * k, k, D};
            Matrix following{cursor + 3 * k, D, 2 * k};
            pair.run(input, gate_up, pl.lead, pl.carry ? &down : nullptr, nt, false, pl.kernel);
            for (int j = 0; j < k; j++) {
                const float a = gate_up[j];
                h[j] = a / (1.f + std::exp(-a)) * gate_up[k + j];
            }
            quantize(h, part, k);
            down.run(part, proj, pl.lead, pl.carry && i + k < FF ? &following : nullptr, nt, i != 0,
                     pl.kernel);
            cursor += 3 * k;
        }
    }
    void ffn(const Layer &l, float *state, const Plan &pl, int nt, const Matrix *next) {
        normalize(tmp, state, l.ff, D);
        quantize(tmp, input, D);
        if (pl.stripe) {
            striped(l, pl, nt);
            for (int i = 0; i < D; i++)
                state[i] += proj[i];
            return;
        }
        l.gate_up.run(input, gate_up, pl.lead, pl.carry ? &l.down : nullptr, nt, false, pl.kernel);
        if (pl.start_lines) {
            for (int j = 0; j < nt; j++)
                prefetch_lines(l.down.begin(j, nt), pl.start_lines);
        }
        for (int i = 0; i < FF; i++) {
            const float a = gate_up[i];
            h[i] = a / (1.f + std::exp(-a)) * gate_up[i + FF];
        }
        quantize(h, input, FF);
        l.down.run(input, proj, pl.lead, pl.all ? next : nullptr, nt, false, pl.kernel);
        for (int i = 0; i < D; i++)
            state[i] += proj[i];
    }
};

struct Decoder {
    const Model &m;
    const int capacity;
    std::vector<float> keys, values, scores, cs, sn, logits;
    alignas(64) float state[D];
    Work w;
    static int validate(int n) {
        if (n < 1 || n > MAXCTX)
            throw std::runtime_error("context must be in 1..4096");
        return n;
    }
    explicit Decoder(const Model &model, int n)
        : m(model), capacity(validate(n)), keys(size_t(n) * D * LAYERS), values(keys.size()),
          scores(Q * n), cs(n * HEAD / 2), sn(cs.size()), logits(VOCAB) {
        for (int pos = 0; pos < n; pos++)
            for (int i = 0; i < HEAD / 2; i++) {
                float theta = pos * std::pow(1000000.f, -2.f * i / HEAD);
                cs[pos * HEAD / 2 + i] = std::cos(theta);
                sn[pos * HEAD / 2 + i] = std::sin(theta);
            }
    }
    // A worker can own a whole KV group and its associated query heads.
    void attention(int il, int pos, int nt, Work &w, int first = 0, int last = KV) {
        const auto &l = m.layer[il];
        const auto off = size_t(il) * D * capacity;
        auto *k = keys.data() + off;
        auto *v = values.data() + off;
        auto *q = w.qkv;
        const float *c = cs.data() + pos * HEAD / 2, *s = sn.data() + pos * HEAD / 2;
        for (int j = first; j < last; j++) {
            auto *dst = k + pos * D + j * HEAD;
            normalize(dst, q + 2 * D + j * HEAD, l.kn, HEAD);
            rotate(dst, c, s);
        }
        std::memcpy(v + pos * D + first * HEAD, q + 3 * D + first * HEAD,
                    size_t(last - first) * HEAD * sizeof(float));
        auto one = [&](int j) {
            float *query = q + j * HEAD;
            normalize(query, query, l.qn, HEAD);
            rotate(query, c, s);
            float *scores_j = scores.data() + j * capacity;
            float peak = -INFINITY;
            const int head = (j / (Q / KV)) * HEAD;
            for (int t = 0; t <= pos; t++) {
                float a = dot128(query, k + t * D + head) / std::sqrt(float(HEAD));
                scores_j[t] = a;
                peak = std::max(peak, a);
            }
            float norm = 0;
            for (int t = 0; t <= pos; t++) {
                scores_j[t] = std::exp(scores_j[t] - peak);
                norm += scores_j[t];
            }
            float *out = w.context + j * HEAD;
            std::fill(out, out + HEAD, 0.f);
            for (int t = 0; t <= pos; t++) {
                auto coef = _mm256_set1_ps(scores_j[t] / norm);
                const auto *value = v + t * D + head;
                for (int i = 0; i < HEAD; i += 8)
                    _mm256_storeu_ps(out + i, _mm256_fmadd_ps(coef, _mm256_loadu_ps(value + i),
                                                              _mm256_loadu_ps(out + i)));
            }
        };
        if (nt > 1 && pos >= 32) {
#pragma omp parallel for num_threads(nt) schedule(static)
            for (int j = first * (Q / KV); j < last * (Q / KV); j++)
                one(j);
        } else
            for (int j = first * (Q / KV); j < last * (Q / KV); j++)
                one(j);
    }
    int forward(int token, int pos, const Plan &pl, int nt, float *capture = nullptr,
                bool project = true) {
        if (pos < 0 || pos >= capacity)
            throw std::runtime_error("position out of bounds");
        m.embed(token, state);
        for (int il = 0; il < LAYERS; il++) {
            const auto &l = m.layer[il];
            normalize(w.tmp, state, l.att, D);
            quantize(w.tmp, w.input, D);
            l.qkv.run(w.input, w.qkv, pl.lead, pl.all ? &l.proj : nullptr, nt, false, pl.kernel);
            attention(il, pos, nt, w);
            quantize(w.context, w.input, 2 * D);
            l.proj.run(w.input, w.proj, pl.lead, pl.all ? &l.gate_up : nullptr, nt, false,
                       pl.kernel);
            for (int i = 0; i < D; i++)
                state[i] += w.proj[i];
            if (capture)
                std::memcpy(capture + il * D, state, D * 4);
            w.ffn(l, state, pl, nt, il + 1 == LAYERS ? &m.head : &m.layer[il + 1].qkv);
        }
        if (!project)
            return -1;
        normalize(w.tmp, state, m.final_norm, D);
        quantize(w.tmp, w.input, D);
        m.head.run(w.input, logits.data(), pl.lead, nullptr, nt, false, pl.kernel);
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};
} // namespace io
