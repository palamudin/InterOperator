#pragma once
#include "model.hpp"

namespace io {
// One OpenMP region per token. Each worker follows a GQA group from Q/K/V
// projection through attention, and an FFN channel from gate/up through SiLU.
// Only the four dense dependencies below require a team-wide barrier.
// All fast paths here use the same a4 assembly dot products as the control.
inline int grouped_forward(Decoder &d, int token, int pos, int nt) {
    if (pos < 0 || pos >= d.capacity || nt < 1 || nt > KV)
        throw std::runtime_error("invalid group schedule");
    d.m.embed(token, d.state);
    const Options opts{4 * int(sizeof(Panel)), 0, nullptr};
#pragma omp parallel num_threads(nt)
    {
        const int workers = omp_get_num_threads(), id = omp_get_thread_num();
        const int first = KV * id / workers, last = KV * (id + 1) / workers;
        const int start = D / 32 * id / workers * 32, end = D / 32 * (id + 1) / workers * 32;
        const int f0 = FF / 32 * id / workers * 32, f1 = FF / 32 * (id + 1) / workers * 32;
        auto &w = d.w;
        // Repeating small reductions locally trades arithmetic for fewer
        // waits. No worker writes another worker's normalization buffer.
        alignas(64) float tmp[D];
        X x;
        auto project = [&](Matrix m, float *out, int lo, int hi) {
            const Panel *p = m.data + lo / 32 * m.blocks();
            panel_t0(p, &x, out + lo, m.blocks(), (hi - lo) / 32, &opts);
        };
        for (int il = 0; il < LAYERS; il++) {
            const auto &l = d.m.layer[il];
            normalize(tmp, d.state, l.att, D);
            quantize(tmp, x, D);
            constexpr int per = HEAD * (Q / KV);
            project(l.qkv, w.qkv, first * per, last * per);
            project(l.qkv, w.qkv, 2 * D + first * HEAD, 2 * D + last * HEAD);
            project(l.qkv, w.qkv, 3 * D + first * HEAD, 3 * D + last * HEAD);
            d.attention(il, pos, 1, w, first, last);

            // Every output-projection row reads all attention heads.
#pragma omp barrier
            quantize(w.context, x, 2 * D);
            project(l.proj, w.proj, start, end);
            for (int i = start; i < end; i++)
                d.state[i] += w.proj[i];

            // FFN normalization reads the full updated state.
#pragma omp barrier
            normalize(tmp, d.state, l.ff, D);
            quantize(tmp, x, D);
            project(l.gate_up, w.gate_up, f0, f1);
            project(l.gate_up, w.gate_up, FF + f0, FF + f1);
            for (int i = f0; i < f1; i++) {
                const float a = w.gate_up[i];
                w.h[i] = a / (1.f + std::exp(-a)) * w.gate_up[i + FF];
            }

            // All gate products feed every down-projection row.
#pragma omp barrier
            quantize(w.h, x, FF);
            project(l.down, w.proj, start, end);
            for (int i = start; i < end; i++)
                d.state[i] += w.proj[i];

            // The next layer requires the entire residual.
#pragma omp barrier
        }
        normalize(tmp, d.state, d.m.final_norm, D);
        quantize(tmp, x, D);
        d.m.head.part(x, d.logits.data(), 4, nullptr, id, workers, false, panel_t0);
    }
    return int(std::max_element(d.logits.begin(), d.logits.end()) - d.logits.begin());
}
} // namespace io
