// Greedy prompt lookup. A rejected draft never contributes to a subsequent
// attention computation. New positions overwrite the discarded KV suffix.
#include "reuse.hpp"
#include "cli.hpp"
using namespace io;
namespace {
int propose(const std::vector<int> &history, int *ids, int width) {
    const int n = history.size();
    ids[0] = history.back();
    if (width <= 1)
        return 1;
    // Longest matching suffix, preferring the most recent match. At least
    // two tokens must match. Copy only tokens already present in history.
    for (int len = std::min(n - 1, 16); len >= 2; len--) {
        for (int i = n - len - 1; i >= 0; i--) {
            if (history[i] != history[n - len] ||
                !std::equal(history.begin() + i, history.begin() + i + len, history.end() - len))
                continue;
            const int period = n - len - i;
            int count = 1;
            while (count < width) {
                int val = history[i + len + (count - 1) % period];
                ids[count++] = val;
                if (stop(val))
                    break;
            }
            return count;
        }
    }
    return 1;
}
struct Outcome {
    std::vector<int> sequence;
    int passes = 0, lookups = 0, drafted = 0, accepted = 0;
};
using Scores = std::vector<std::vector<float>>;
Outcome generate(Window &w, const std::vector<int> &prompt, int steps, int width,
                 Scores *record = nullptr, const Scores *check = nullptr, bool emit = false) {
    Outcome result;
    auto &history = result.sequence;
    history = prompt;
    history.reserve(prompt.size() + steps);
    int produced = 0;
    while (produced < steps) {
        int ids[8];
        const int n = propose(history, ids, std::min(steps - produced, width));
        const int pos = int(history.size()) - 1;
        if (n == 1)
            w.forward(ids, n, pos, Order::serial);
        else
            w.forward(ids, n, pos, n == 2 ? Order::tile : Order::panel);
        ++result.passes;
        result.drafted += n - 1;
        result.lookups += n > 1;
        for (int j = 0; j < n; j++) {
            const auto &scores = n == 1 ? w.d.logits : w.slots[j].logits;
            if (record)
                record->push_back(scores);
            if (check &&
                (produced >= int(check->size()) ||
                 std::memcmp(check->at(produced).data(), scores.data(), VOCAB * sizeof(float))))
                throw std::runtime_error("different scores after lookup at step " +
                                         std::to_string(produced));
            int token = w.slots[j].best;
            history.push_back(token);
            if (emit) {
                std::printf("%d\n", token);
                std::fflush(stdout);
            }
            ++produced;
            bool accepted = j + 1 < n && token == ids[j + 1];
            result.accepted += accepted;
            if (stop(token))
                return result;
            if (!accepted)
                break;
        }
    }
    return result;
}
} // namespace
int main(int argc, char **argv) try {
    if (argc == 7 && std::string_view(argv[4]) == "--generate") {
        const auto prompt = tokens(argv[2]);
        const int steps = number(argv[3]), prefill = number(argv[5]), width = number(argv[6]);
        if (steps < 1 || steps > MAXCTX || prompt.size() + steps > MAXCTX || width < 1 || width > 8)
            throw std::runtime_error("invalid generation parameters");
        const Model m(argv[1]);
        Decoder d(m, int(prompt.size()) + steps);
        Window w(d, 8);
        w.prime(prompt, prefill);
        generate(w, prompt, steps, width, nullptr, nullptr, true);
        return 0;
    }
    if (argc < 8)
        throw std::runtime_error(
            "usage: speculate MODEL PROMPT.ids MAX_NEW ROUNDS SEED WIDTH WIDTH...\n"
            "       speculate MODEL PROMPT.ids MAX_NEW --generate PREFILL_WIDTH DRAFT_WIDTH");
    const int steps = number(argv[3]), rounds = number(argv[4]), seed = number(argv[5]);
    std::vector<int> widths;
    for (int i = 6; i < argc; i++) {
        int n = number(argv[i]);
        if (n < 1 || n > 8 || std::find(widths.begin(), widths.end(), n) != widths.end())
            throw std::runtime_error("widths must be unique values from 1 through 8");
        widths.push_back(n);
    }
    const auto prompt = tokens(argv[2]);
    if (steps < 1 || steps > 512 || prompt.size() + steps > MAXCTX || rounds < 1 || rounds > 1000)
        throw std::runtime_error("invalid prompt or benchmark parameters");
    const Model m(argv[1]);
    Decoder d(m, int(prompt.size()) + steps);
    Window w(d, 8);
    std::mt19937 rng(seed);
    w.prime(prompt, 1);
    Scores ref;
    const auto baseline = generate(w, prompt, steps, 1, &ref);
    std::fprintf(stderr, "Greedy output IDs:");
    for (size_t i = prompt.size(); i < baseline.sequence.size(); i++)
        std::fprintf(stderr, " %d", baseline.sequence[i]);
    std::fprintf(stderr, "\n");
    for (int width : widths)
        if (width != 1) {
            invalidate_suffix(d, int(prompt.size()) - 1);
            for (auto &s : w.slots)
                std::fill(s.logits.begin(), s.logits.end(), NAN);
            auto test = generate(w, prompt, steps, width, nullptr, &ref);
            if (test.sequence != baseline.sequence)
                throw std::runtime_error("changed greedy output");
            std::fprintf(
                stderr,
                "Width %d confirmed %zu logit vectors. %d passes, %d accepted, %d drafted.\n",
                width, ref.size(), test.passes, test.accepted, test.drafted);
        }
    std::puts("work,threads,seed,prefix,steps,round,order,plan,elapsed_ns,ns_per_step,passes,"
              "lookups,drafted,accepted");
    for (int r = 1; r <= rounds; r++) {
        std::shuffle(widths.begin(), widths.end(), rng);
        int order = 0;
        for (int width : widths) {
            const auto start = now();
            auto result = generate(w, prompt, steps, width);
            const auto elapsed = now() - start;
            if (result.sequence != baseline.sequence)
                throw std::runtime_error("timed output mismatch");
            std::printf("greedy,1,%d,%zu,%zu,%d,%d,w%d,%" PRIu64 ",%.3f,%d,%d,%d,%d\n", seed,
                        prompt.size(), ref.size(), r, order, width, elapsed,
                        double(elapsed) / ref.size(), result.passes, result.lookups, result.drafted,
                        result.accepted);
            order++;
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
