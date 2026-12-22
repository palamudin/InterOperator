#include "reuse.hpp"
#include "cli.hpp"
using namespace io;
namespace {
void check(Window &w, const int *ids, int n, int prefix, const std::vector<Order> &plans) {
    w.forward(ids, n, prefix, Order::serial, true);
    std::vector<std::vector<float>> ref;
    for (int r = 0; r < n; r++)
        ref.push_back(w.slots[r].logits);
    for (auto p : plans) {
        invalidate_suffix(w.d, prefix);
        for (auto &s : w.slots)
            std::fill(s.logits.begin(), s.logits.end(), NAN);
        w.forward(ids, n, prefix, p, true);
        for (int r = 0; r < n; r++) {
            if (std::memcmp(ref[r].data(), w.slots[r].logits.data(), VOCAB * sizeof(float)))
                throw std::runtime_error(std::string("logit mismatch in ") + name(p));
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    if (argc < 6)
        throw std::runtime_error("usage: reuse MODEL WIDTH ROUNDS PREFIX SEED [serial matrix tile "
                                 "once panel single reload share nohint ...]");
    const int n = number(argv[2]), rounds = number(argv[3]), prefix = number(argv[4]),
              seed = number(argv[5]);
    if (n < 1 || n > 8 || prefix < 0 || prefix > MAXCTX - n || rounds < 1 || rounds > 1000)
        throw std::runtime_error("bad reuse arguments");
    std::vector<Order> known = {Order::serial, Order::matrix, Order::tile,
                                Order::once,   Order::panel,  Order::single};
    if (n % 2 == 0)
        known.insert(known.end(), {Order::reload, Order::share, Order::nohint});
    std::vector<Order> modes;
    for (int i = 6; i < argc; i++) {
        auto it = std::find_if(known.begin(), known.end(),
                               [&](auto p) { return std::string(argv[i]) == name(p); });
        if (it == known.end())
            throw std::runtime_error("unknown order");
        if (std::find(modes.begin(), modes.end(), *it) != modes.end())
            throw std::runtime_error("duplicate order");
        modes.push_back(*it);
    }
    if (modes.empty())
        modes = known;
    const Model m(argv[1]);
    Decoder d(m, prefix + n);
    Window w(d, n);
    std::mt19937 rng(seed);
    std::vector<int> ids(prefix + n);
    for (int i = 0; i < prefix + n; i++)
        ids[i] = sample(i);
    for (int i = 0; i < prefix; i++)
        d.forward(ids[i], i, w.pl, 1, nullptr, false);
    check(w, ids.data() + prefix, n, prefix, modes);
    std::fprintf(
        stderr, "Compared %d full score vectors against serial evaluation for each schedule.\n", n);
    std::puts("work,threads,seed,prefix,steps,round,order,plan,elapsed_ns,ns_per_step");
    for (int r = 1; r <= rounds; r++) {
        std::shuffle(modes.begin(), modes.end(), rng);
        int order = 0;
        for (auto mode : modes) {
            const auto start = now();
            w.forward(ids.data() + prefix, n, prefix, mode);
            const auto elapsed = now() - start;
            std::printf("known,1,%d,%d,%d,%d,%d,%s,%" PRIu64 ",%.3f\n", seed, prefix, n, r, order,
                        name(mode), elapsed, double(elapsed) / n);
            order++;
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
