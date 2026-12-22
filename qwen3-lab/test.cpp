#include "kernel.hpp"
#include <cstdio>
#include <array>
#include <vector>
#include <random>
using namespace io;
// Give paired input lanes different data, odd output offsets and guard words.
// The raw assembly adds into existing rows. Zero is the inference path.
int check_pairs(const Panel *weights, int tiles) {
    std::array<X, 8> x;
    std::array<const X *, 8> inputs{};
    std::array<std::vector<float>, 8> y, ref;
    std::array<float *, 8> out{};
    std::vector<float> v(FF);
    constexpr float guard = -1234.25f;
    int checked = 0;
    for (int cols : {32, 128, D, 2 * D, FF}) {
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < cols; j++) {
                int q = ((j * 71 + i * 29) % 255) - 127;
                v[j] = i == 0 ? 0.0f : i == 1 ? ((j % 2) ? 127.0f : -127.0f) : q * float(i);
            }
            quantize(v.data(), x[i], cols);
            inputs[i] = &x[i];
            ref[i].assign(tiles * 32 + 2, guard);
            y[i].resize(tiles * 32 + 2);
            out[i] = y[i].data() + 1;
        }
        for (int n : {2, 4, 6, 8})
            for (bool add : {false, true}) {
                float start = add ? 1.25f : 0.0f;
                for (int i = 0; i < n; i++) {
                    std::fill_n(ref[i].data() + 1, tiles * 32, start);
                    scalar(weights, cols / 32, tiles, x[i], ref[i].data() + 1, true);
                }
                for (auto kernel : {pair_reload, pair_share, pair_plain}) {
                    for (int i = 0; i < n; i++) {
                        std::fill_n(out[i], tiles * 32, start);
                        y[i].front() = y[i].back() = guard;
                    }
                    kernel(weights, inputs.data(), out.data(), n, cols / 32, tiles);
                    for (int i = 0; i < n; i++) {
                        if (std::memcmp(y[i].data(), ref[i].data(), ref[i].size() * sizeof(float)))
                            throw std::runtime_error("paired matrix mismatch");
                    }
                    checked++;
                }
            }
    }
    return checked;
}
int main() {
    std::mt19937 rng(402);
    const int tiles = 13;
    std::vector<Panel> w(tiles * (FF / 32) + 64);
    for (auto &p : w) {
        for (auto &s : p.scale)
            s = _cvtss_sh(float(rng() % 16384 + 1) / 16384, 0);
        for (auto &g : p.group)
            for (auto &v : g)
                for (auto &q : v)
                    q = int(rng() % 255) - 127;
    }
    std::vector<float> in(FF), expected(tiles * 32), output(tiles * 32);
    int tried = 0;
    for (int k : {32, 128, D, 2 * D, FF}) {
        for (int mode = 0; mode < 4; mode++) {
            for (int i = 0; i < k; i++)
                in[i] = mode == 0   ? 0.0f
                        : mode == 1 ? float((i % 2) * 254 - 127)
                        : mode == 2 ? float((i * 53) % 255 - 127)
                                    : float(int(rng() % 32768) - 16384) / 1023.0f;
            X x;
            quantize(in.data(), x, k);
            for (int b = 0; b < k / 32; b++) {
                float peak = 0;
                for (int j = 0; j < 32; j++)
                    peak = std::max(peak, std::abs(in[b * 32 + j]));
                if (x.scale[b] != _cvtsh_ss(_cvtss_sh(peak / 127, 0)))
                    return 1;
                for (int j = 0; j < 32; j++) {
                    const int ref =
                        int(std::nearbyint(in[b * 32 + j] * (peak == 0 ? 0 : 127.0f / peak)));
                    if (x.data[b * 32 + j] != ref)
                        return 2;
                }
            }
            Matrix m{w.data(), k, tiles * 32};
            for (bool add : {false, true}) {
                for (size_t i = 0; i < expected.size(); i++)
                    expected[i] = float(i + 1) * 0.25f;
                scalar(w.data(), k / 32, tiles, x, expected.data(), add);
                for (int lead : {0, 1, 2, 4, 8, 16, 32})
                    for (int cross : {0, 1})
                        for (int nt : {1, 2, 3, 4}) {
                            const std::array<Kernel *, 6> kernels = {
                                nullptr, panel_plain, panel_t0, panel_t1, panel_nta, panel_scale};
                            for (auto kernel : kernels) {
                                for (size_t i = 0; i < output.size(); i++)
                                    output[i] = add ? float(i + 1) * 0.25f : NAN;
                                m.run(x, output.data(), lead, cross ? &m : nullptr, nt, add,
                                      kernel);
                                if (std::memcmp(output.data(), expected.data(),
                                                expected.size() * sizeof(float))) {
                                    std::fprintf(stderr,
                                                 "Bad output with k=%d, mode=%d, lead=%d, nt=%d, "
                                                 "cross=%d, add=%d\n",
                                                 k, mode, lead, nt, cross, int(add));
                                    return 3;
                                }
                                tried++;
                            }
                        }
            }
        }
    }
    std::printf("%d matrix checks passed (%zu row comparisons)\n", tried, tried * output.size());
    std::printf("%d paired matrix checks passed\n", check_pairs(w.data(), tiles));
    return 0;
}
