#include "cli.hpp"
using namespace io;
namespace {
const Plan plans[] = {{"plain"},
                      {"p1", 1},
                      {"p2", 2},
                      {"p4", 4},
                      {"p8", 8},
                      {"p16", 16},
                      {"p32", 32},
                      {"carry2", 2, true},
                      {"carry4", 4, true},
                      {"carry8", 8, true},
                      {"carry16", 16, true},
                      {"all2", 2, true, 0, true},
                      {"all4", 4, true, 0, true},
                      {"all8", 8, true, 0, true},
                      {"all16", 16, true, 0, true},
                      {"only32", 0, false, 32},
                      {"only256", 0, false, 256},
                      {"early32", 2, false, 32},
                      {"early128", 2, false, 128},
                      {"early512", 2, false, 512},
                      {"early4x128", 4, false, 128},
                      {"early8x128", 8, false, 128},
#define STRIPE(K)                                                                                  \
    {"s" #K, 0, false, 0, false, K}, {"s" #K "p", 4, false, 0, false, K}, {                        \
        "s" #K "x", 4, true, 0, false, K                                                           \
    }
                      STRIPE(32),
                      STRIPE(64),
                      STRIPE(128),
                      STRIPE(256),
                      STRIPE(512),
                      STRIPE(1024),
                      STRIPE(3072),
                      {"a0", 0, false, 0, false, 0, panel_plain},
                      {"a1", 1, false, 0, false, 0, panel_t0},
                      {"a2", 2, false, 0, false, 0, panel_t0},
                      {"a4", 4, false, 0, false, 0, panel_t0},
                      {"a8", 8, false, 0, false, 0, panel_t0},
                      {"a16", 16, false, 0, false, 0, panel_t0},
                      {"a4x", 4, true, 0, false, 0, panel_t0},
                      {"a4all", 4, true, 0, true, 0, panel_t0},
                      {"a4t1", 4, false, 0, false, 0, panel_t1},
                      {"a4nta", 4, false, 0, false, 0, panel_nta},
                      {"a4scale", 4, false, 0, false, 0, panel_scale},
                      {"a4s32", 4, true, 0, false, 32, panel_t0},
                      {"a4s128", 4, true, 0, false, 128, panel_t0},
                      {"a4s512", 4, true, 0, false, 512, panel_t0}

#undef STRIPE
};
const Plan &lookup(const std::string &name) {
    for (auto &p : plans)
        if (name == p.label)
            return p;
    throw std::runtime_error("unknown schedule: " + name);
}
void dump(const Model &m, const char *file, const char *results, const Plan &p, int nt) {
    auto ids = tokens(file, true);
    Decoder d(m, std::min(int(ids.size()), MAXCTX));
    std::ofstream f(results, std::ios::binary);
    int pos = 0;
    for (int token : ids) {
        if (token == -1) {
            pos = 0;
            continue;
        }
        int pred = d.forward(token, pos, p, nt);
        f.write(reinterpret_cast<const char *>(d.logits.data()), VOCAB * sizeof(float));
        if (!f)
            throw std::runtime_error("logit write failed");
        std::printf("%d %d %d\n", pos, token, pred);
        ++pos;
    }
    f.close();
    if (!f)
        throw std::runtime_error("logit close failed");
}
void generate(const Model &m, const char *file, int count, const Plan &p, int nt) {
    auto ids = tokens(file);
    if (count < 1 || count > MAXCTX || ids.size() + count > MAXCTX)
        throw std::runtime_error("bad length");
    Decoder d(m, int(ids.size()) + count);
    int pos = 0;
    for (size_t i = 0; i + 1 < ids.size(); i++)
        d.forward(ids[i], pos++, p, nt, nullptr, false);
    int id = ids.back();
    for (int j = 0; j < count; j++) {
        id = d.forward(id, pos++, p, nt);
        std::printf("%d\n", id);
        std::fflush(stdout);
        if (stop(id))
            break;
    }
}
void bench(const Model &m, bool ffn, int nt, int rounds, int count, int prefix, int seed,
           std::vector<Plan> choices) {
    if (rounds < 1 || rounds > 1000 || count < 1 || count > MAXCTX || prefix < 1 ||
        prefix > MAXCTX || prefix + count > MAXCTX)
        throw std::runtime_error("invalid test parameters");
    std::mt19937 rng(seed);
    Decoder d(m, prefix + count);
    std::vector<float> captured(LAYERS * D), states(captured.size());
    for (int i = 0; i < prefix; i++)
        d.forward(sample(i), i, lookup("p2"), nt, i + 1 == prefix ? captured.data() : nullptr,
                  false);
    std::vector<float> reference;
    std::vector<int> predicted(count), ref_ids;
    std::puts("work,threads,seed,prefix,steps,round,order,plan,elapsed_ns,ns_per_step");
    for (int r = 0; r <= rounds; r++) {
        std::shuffle(choices.begin(), choices.end(), rng);
        int order = 0;
        for (const auto &pl : choices) {
            const auto start = now();
            if (ffn) {
                for (int t = 0; t < count; t++) {
                    std::memcpy(states.data(), captured.data(), states.size() * sizeof(float));
                    for (int l = 0; l < LAYERS; l++)
                        d.w.ffn(m.layer[l], states.data() + l * D, pl, nt, nullptr);
                }
            } else {
                for (int t = 0; t < count; t++) {
                    int pos = prefix + t;
                    predicted[t] = d.forward(sample(pos), pos, pl, nt);
                }
            }
            const auto elapsed = now() - start;
            const auto &result = ffn ? states : d.logits;
            if (reference.empty()) {
                for (float v : result)
                    if (!std::isfinite(v))
                        throw std::runtime_error("invalid output");
                reference = result;
                ref_ids = predicted;
            }
            if (predicted != ref_ids ||
                std::memcmp(reference.data(), result.data(), result.size() * 4))
                throw std::runtime_error("schedule changed output");
            if (r)
                std::printf("%s,%d,%d,%d,%d,%d,%d,%s,%" PRIu64 ",%.3f\n", ffn ? "ffn" : "decode",
                            nt, seed, prefix, count, r, order, pl.label, elapsed,
                            double(elapsed) / count);
            order++;
        }
        std::fflush(stdout);
    }
}
} // namespace
int main(int argc, char **argv) try {
    if (argc < 7)
        throw std::runtime_error(
            "usage: run MODEL dump THREADS PLAN IDS OUTPUT.f32\n"
            "       run MODEL generate THREADS PLAN IDS STEPS\n"
            "       run MODEL ffn|decode THREADS ROUNDS STEPS PREFIX SEED PLAN...");
    int nt = number(argv[3]);
    if (nt < 1 || nt > 8)
        throw std::runtime_error("use 1 to 8 threads");
    omp_set_dynamic(0);
    omp_set_num_threads(nt);
    Model model(argv[1]);
    std::string op = argv[2];
    if (op == "dump" || op == "generate") {
        for (auto &l : model.layer)
            l.stripe(lookup(argv[4]).stripe);
    }
    if (op == "dump" && argc == 7)
        dump(model, argv[5], argv[6], lookup(argv[4]), nt);
    else if (op == "generate" && argc == 7)
        generate(model, argv[5], number(argv[6]), lookup(argv[4]), nt);
    else if ((op == "ffn" || op == "decode") && argc >= 9) {
        std::vector<Plan> choices;
        for (int i = 8; i < argc; i++) {
            const auto plan = lookup(argv[i]);
            if (std::any_of(choices.begin(), choices.end(),
                            [&](auto &c) { return c.label == plan.label; }))
                throw std::runtime_error("duplicate schedule");
            choices.push_back(plan);
        }
        for (auto &pl : choices)
            for (auto &l : model.layer)
                l.stripe(pl.stripe);
        bench(model, op == "ffn", nt, number(argv[4]), number(argv[5]), number(argv[6]),
              number(argv[7]), choices);
    } else
        throw std::runtime_error("bad operation or argument count");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
