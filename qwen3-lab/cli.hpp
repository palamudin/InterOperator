#pragma once
#include "model.hpp"
#include <cinttypes>
#include <charconv>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <time.h>

namespace io {
inline int number(std::string_view value) {
    int n;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc() || parsed.ptr != end)
        throw std::runtime_error("invalid integer");
    return n;
}

inline uint64_t now() {
    timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t))
        throw std::runtime_error("clock failed");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

inline std::vector<int> tokens(const char *file, bool allow_breaks = false) {
    std::ifstream f(file);
    if (!f)
        throw std::runtime_error("cannot open token IDs");
    std::vector<int> ids;
    int length = 0;
    for (std::string word; f >> word;) {
        int id = number(word);
        if (id < (allow_breaks ? -1 : 0) || id >= VOCAB)
            throw std::runtime_error("invalid ID");
        length = id == -1 ? 0 : length + 1;
        if (length > MAXCTX)
            throw std::runtime_error("sequence too long");
        ids.push_back(id);
    }
    if (ids.empty() || ids.back() == -1 || !f.eof())
        throw std::runtime_error("invalid token file");
    return ids;
}

// In preflight checks, make a missing store visible even when an earlier plan
// populated the same positions. Keep only the genuine, shared prompt prefix.
inline void invalidate_suffix(Decoder &d, int start) {
    if (start < 0 || start > d.capacity)
        throw std::runtime_error("invalid prefix");
    for (int il = 0; il < LAYERS; il++) {
        auto offset = size_t(il * d.capacity + start) * D;
        auto count = size_t(d.capacity - start) * D;
        std::fill_n(d.keys.data() + offset, count, NAN);
        std::fill_n(d.values.data() + offset, count, NAN);
    }
    std::fill(d.logits.begin(), d.logits.end(), NAN);
}

inline int sample(int t) {
    // Fixed token stream for replay. The same IDs and positions go to each plan.
    constexpr int text[] = {12522, 5193, 264,   882, 11,  1052, 572,   264, 2613,
                            12305, 879,  12163, 304, 264, 2613, 14126, 13};
    return text[t % std::size(text)];
}
inline bool stop(int id) {
    return id == 151645 || id == 151643;
}
} // namespace io
