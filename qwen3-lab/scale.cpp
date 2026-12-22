// Wall time measures latency. Process CPU time also counts worker time.
// Each file compares one fixed team size to serial execution on the team lead.
#include "cli.hpp"
#include "team.hpp"
#include <sched.h>
using namespace io;
namespace {
uint64_t cpu_time() {
    timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts))
        throw std::runtime_error("cannot read CPU clock");
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
} // namespace
int main(int argc, char **argv) try {
    const bool compare = argc == 8 && std::string_view(argv[7]) == "chain";
    if (argc != 7 && !compare)
        throw std::runtime_error("usage: scale MODEL WORKERS ROUNDS STEPS PREFIX SEED [chain]");
    int threads = number(argv[2]), rounds = number(argv[3]), steps = number(argv[4]);
    int prefix = number(argv[5]), seed = number(argv[6]);
    if (threads < 2 || threads > 8 || rounds < 1 || rounds > 1000 || steps < 1 || steps > MAXCTX ||
        prefix < 1 || prefix > MAXCTX - steps)
        throw std::runtime_error("bad scaling parameters");
    omp_set_dynamic(0);
    std::vector<int> cpus(threads, -1);
#pragma omp parallel num_threads(threads)
    {
        cpus[omp_get_thread_num()] = sched_getcpu();
    }
    for (int i = 0; i < threads; i++) {
        if (cpus[i] < 0)
            throw std::runtime_error("OpenMP team was not created");
        std::fprintf(stderr, "Thread %d started on vCPU %d\n", i, cpus[i]);
    }
    const Model m(argv[1]);
    const Plan plan{"a4", 4, false, 0, false, 0, panel_t0};
    Decoder d(m, prefix + steps);
    for (int i = 0; i < prefix; i++)
        d.forward(sample(i), i, plan, 1, nullptr, false);
    std::vector<std::vector<float>> scores;
    std::vector<int> expected(steps), actual(steps);
    for (int i = 0; i < steps; i++) {
        int pos = prefix + i;
        expected[i] = d.forward(sample(pos), pos, plan, 1);
        scores.emplace_back(d.logits);
    }
    // Negative entries use the same team size and one region per token.
    std::vector<int> modes{1, threads};
    if (compare)
        modes.push_back(-threads);
    auto forward = [&](int pos, int mode) {
        return mode < 0 ? grouped_forward(d, sample(pos), pos, -mode)
                        : d.forward(sample(pos), pos, plan, mode);
    };
    const auto keys = d.keys, values = d.values;
    for (int mode : modes) {
        if (mode == 1)
            continue;
        invalidate_suffix(d, prefix);
        for (int i = 0; i < steps; i++) {
            auto id = forward(prefix + i, mode);
            if (id != expected[i] ||
                std::memcmp(scores[i].data(), d.logits.data(), VOCAB * sizeof(float)))
                throw std::runtime_error("parallel path changed scores");
        }
        if (std::memcmp(keys.data(), d.keys.data(), keys.size() * sizeof(float)) ||
            std::memcmp(values.data(), d.values.data(), values.size() * sizeof(float)))
            throw std::runtime_error("parallel path changed the KV cache");
    }
    std::mt19937 rng(seed);
    std::puts("work,threads,seed,prefix,steps,round,order,plan,elapsed_ns,ns_per_step,cpu_ns");
    for (int r = 1; r <= rounds; r++) {
        std::shuffle(modes.begin(), modes.end(), rng);
        int order = 0;
        for (int nt : modes) {
            auto cpu0 = cpu_time();
            auto start = now();
            for (int i = 0; i < steps; i++) {
                int pos = prefix + i;
                actual[i] = forward(pos, nt);
            }
            auto elapsed = now() - start;
            auto cpu = cpu_time() - cpu0;
            if (actual != expected)
                throw std::runtime_error("timed result changed");
            std::printf("scale,%d,%d,%d,%d,%d,%d,%s%d,%" PRIu64 ",%.3f,%" PRIu64 "\n", std::abs(nt),
                        seed, prefix, steps, r, order++, nt < 0 ? "chain" : "t", std::abs(nt),
                        elapsed, double(elapsed) / steps, cpu);
        }
        std::fflush(stdout);
    }
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
