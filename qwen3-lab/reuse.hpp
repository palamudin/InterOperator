#pragma once
#include "model.hpp"
#include <string>
namespace io {
enum class Order { serial, matrix, tile, once, panel, single, reload, share, nohint };
inline const char *name(Order m) {
    switch (m) {
    case Order::reload:
        return "reload";
    case Order::share:
        return "share";
    case Order::nohint:
        return "nohint";
    case Order::serial:
        return "serial";
    case Order::matrix:
        return "matrix";
    case Order::tile:
        return "tile";
    case Order::once:
        return "once";
    case Order::panel:
        return "panel";
    case Order::single:
        return "single";
    }
    throw std::logic_error("bad order");
}
// A window of consecutive, known tokens in a single sequence. Attention still
// processes positions from left to right. All other operations are per row.
struct Slot {
    alignas(64) float state[D];
    Work w;
    std::vector<float> logits;
    int best = -1;
    Slot() : logits(VOCAB) {}
};
struct Window {
    Decoder &d;
    std::vector<Slot> slots;
    Plan pl{"a4", 4, false, 0, false, 0, panel_t0};
    explicit Window(Decoder &dec, int n) : d(dec), slots(n) {}
    static void by_panel(Matrix m, int n, const X **x, float **y) {
        int nb = m.blocks(), nt = m.tiles();
        for (int t = 0; t < nt; t++) {
            for (int b = 0; b < nb; b++) {
                const auto *p = m.data + t * nb + b;
                const auto *next = p + 4;
                if (next >= m.data + nb * nt)
                    next = p;
                for (int r = 0; r < n; r++) {
                    __m256 acc[4] = {};
                    if (b)
                        for (int j = 0; j < 4; j++)
                            acc[j] = _mm256_loadu_ps(y[r] + t * 32 + j * 8);
                    const auto *v = x[r]->data + b * 32;
                    if (r == 0)
                        step<true>(*p, next, v, x[r]->scale[b], acc);
                    else
                        step<false>(*p, nullptr, v, x[r]->scale[b], acc);
                    for (int j = 0; j < 4; j++)
                        _mm256_storeu_ps(y[r] + t * 32 + j * 8, acc[j]);
                }
            }
        }
    }
    void project(Matrix m, int n, float **out, Order mode) {
        const X *x[8];
        for (int r = 0; r < n; r++)
            x[r] = &slots[r].w.input;
        if (mode == Order::share || mode == Order::reload || mode == Order::nohint) {
            if (n % 2)
                throw std::invalid_argument("paired kernels need an even width");
            for (int r = 0; r < n; r++)
                std::fill_n(out[r], m.count, 0.0f);
            PairKernel *kernel = mode == Order::reload   ? pair_reload
                                 : mode == Order::nohint ? pair_plain
                                                         : pair_share;
            kernel(m.data, x, out, n, m.blocks(), m.tiles());
            return;
        }
        if (mode == Order::matrix) {
            for (int r = 0; r < n; r++)
                m.run(*x[r], out[r], 4, nullptr, 1, false, panel_t0);
            return;
        }
        if (mode == Order::panel)
            return by_panel(m, n, x, out);
        const int blocks = m.blocks();
        // Reuse a 34, 68 or 102 KiB slice across tokens. 'once' avoids
        // prefetching a second time for a tile that has just been used.
        for (int t = 0; t < m.tiles(); t++) {
            const Panel *row = m.data + t * blocks;
            const Options opt{4 * int(sizeof(Panel)), 0,
                              t + 1 < m.tiles() ? row + blocks : nullptr};
            for (int r = 0; r < n; r++) {
                auto kernel = (r && mode == Order::once) ? panel_plain : panel_t0;
                kernel(row, x[r], out[r] + 32 * t, blocks, 1, &opt);
            }
        }
    }
    // A prompt needs the K/V cache for every position, and only the final
    // position needs a vocabulary projection. Leave that last token to decode.
    void prime(const std::vector<int> &ids, int width) {
        if (ids.empty() || ids.size() > size_t(d.capacity) || width < 1 ||
            width > int(slots.size()))
            throw std::runtime_error("invalid prefill");
        for (int i = 0; i < int(ids.size()) - 1; i += width) {
            int n = std::min(width, int(ids.size()) - 1 - i);
            auto order = n == 1 ? Order::serial : n == 2 ? Order::tile : Order::panel;
            forward(ids.data() + i, n, i, order, false, false);
        }
    }
    void forward(const int *ids, int n, int pos, Order mode, bool copy_serial = false,
                 bool project_output = true) {
        if (n < 1 || n > 8 || n > int(slots.size()) || pos < 0 || pos + n > d.capacity)
            throw std::runtime_error("bad window");
        if (mode == Order::single) {
            // Same panel dot products, but process one token through every
            // operator before moving on to the next token.
            for (int r = 0; r < n; r++) {
                if (r)
                    std::swap(slots[0].logits, slots[r].logits);
                const int saved = slots[0].best;
                forward(ids + r, 1, pos + r, Order::panel, false, project_output);
                if (r) {
                    slots[r].best = slots[0].best;
                    slots[0].best = saved;
                    std::swap(slots[0].logits, slots[r].logits);
                }
            }
            return;
        }
        if (mode == Order::serial) {
            for (int r = 0; r < n; r++) {
                slots[r].best = d.forward(ids[r], pos + r, pl, 1, nullptr, project_output);
                if (copy_serial && project_output)
                    slots[r].logits = d.logits;
            }
            return;
        }
        float *out[8];
        for (int r = 0; r < n; r++)
            d.m.embed(ids[r], slots[r].state);
        for (int il = 0; il < LAYERS; il++) {
            const auto &l = d.m.layer[il];
            for (int r = 0; r < n; r++) {
                auto &w = slots[r].w;
                normalize(w.tmp, slots[r].state, l.att, D);
                quantize(w.tmp, w.input, D);
                out[r] = w.qkv;
            }
            project(l.qkv, n, out, mode);
            for (int r = 0; r < n; r++) {
                auto &w = slots[r].w;
                d.attention(il, pos + r, 1, w);
                quantize(w.context, w.input, 2 * D);
                out[r] = w.proj;
            }
            project(l.proj, n, out, mode);
            for (int r = 0; r < n; r++) {
                auto &w = slots[r].w;
                auto *s = slots[r].state;
                for (int i = 0; i < D; i++)
                    s[i] += w.proj[i];
                normalize(w.tmp, s, l.ff, D);
                quantize(w.tmp, w.input, D);
                out[r] = w.gate_up;
            }
            project(l.gate_up, n, out, mode);
            for (int r = 0; r < n; r++) {
                auto &w = slots[r].w;
                for (int i = 0; i < FF; i++) {
                    const float a = w.gate_up[i];
                    w.h[i] = a / (1.f + std::exp(-a)) * w.gate_up[i + FF];
                }
                quantize(w.h, w.input, FF);
                out[r] = w.proj;
            }
            project(l.down, n, out, mode);
            for (int r = 0; r < n; r++) {
                for (int i = 0; i < D; i++)
                    slots[r].state[i] += slots[r].w.proj[i];
            }
        }
        if (!project_output)
            return;
        for (int r = 0; r < n; r++) {
            auto &w = slots[r].w;
            normalize(w.tmp, slots[r].state, d.m.final_norm, D);
            quantize(w.tmp, w.input, D);
            out[r] = slots[r].logits.data();
        }
        project(d.m.head, n, out, mode);
        for (int r = 0; r < n; r++) {
            slots[r].best = int(std::max_element(out[r], out[r] + VOCAB) - out[r]);
        }
    }
};
} // namespace io
