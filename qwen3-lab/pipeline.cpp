// Measure the time to first greedy choice for a real prompt, or score a
// preselected continuation one token at a time. No model loading in the timer.
#include "cli.hpp"
#include "reuse.hpp"
#ifdef WITH_LLAMA
#include "llama.h"
#endif

using namespace io;
namespace {
#ifdef WITH_LLAMA
// This is a throughput control. Use oracle.cpp for the stricter F32 KV
// numerical comparison. The speed control leaves CPU packing and KV defaults on.
struct Reference {
    llama_model *model;
    llama_context *ctx;
    llama_batch_ext *batch;
    Reference(const char *libs, const char *gguf, int count) {
        ggml_backend_load_all_from_path(libs);
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(gguf, mp);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != VOCAB)
            throw std::runtime_error("bad reference model");
        auto cp = llama_context_default_params();
        cp.n_ctx = std::max(256, count);
        cp.n_batch = cp.n_ubatch = std::max(256, count);
        cp.n_threads = cp.n_threads_batch = 1;
        ctx = llama_init_from_model(model, cp);
        if (!ctx)
            throw std::runtime_error("bad reference context");
        batch = llama_batch_ext_init(ctx);
        if (!batch)
            throw std::runtime_error("bad reference batch");
    }
    ~Reference() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
    void clear(int start) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, start, -1))
            throw std::runtime_error("cannot discard reference suffix");
    }
    int feed(const int *ids, int n, int pos) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) {
            int at = llama_batch_ext_add_token(batch, 0, ids[i]);
            int p = pos + i;
            if (at < 0 || !llama_batch_ext_set_pos(batch, at, &p) ||
                !llama_batch_ext_set_output_logits(batch, at, i + 1 == n))
                throw std::runtime_error("reference rejected a token");
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            throw std::runtime_error("reference forward failed");
        const auto *scores = llama_get_logits_ith(ctx, -1);
        if (!scores)
            throw std::runtime_error("missing reference scores");
        return int(std::max_element(scores, scores + VOCAB) - scores);
    }
};
#endif

bool same(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}
} // namespace
int main(int argc, char **argv) try {
#ifdef WITH_LLAMA
    if (argc != 8)
        throw std::runtime_error(
            "usage: pipeline-ref MODEL PROMPT.ids ROUNDS SEED CONTINUATION LIBDIR MODEL.gguf");
#else
    if (argc != 6)
        throw std::runtime_error("usage: pipeline MODEL PROMPT.ids ROUNDS SEED CONTINUATION");
#endif
    const auto ids = tokens(argv[2]);
    const int rounds = number(argv[3]), seed = number(argv[4]), steps = number(argv[5]);
    const int n = int(ids.size());
    if (rounds < 1 || rounds > 1000 || steps < 0 || steps > MAXCTX - n)
        throw std::runtime_error("bad pipeline parameters");
#ifndef WITH_LLAMA
    if (steps)
        throw std::runtime_error("use pipeline-ref to compare single-step decoding");
#endif
    const Model model(argv[1]);
    Decoder d(model, n + steps);
    Window w(d, 8);
    std::mt19937 rng(seed);
    std::vector<int> modes = {1, 4, 8};
    std::vector<int> continuation(steps), expected(steps ? steps : 1), actual(expected.size());
    w.prime(ids, 1);
    int first = d.forward(ids.back(), n - 1, w.pl, 1);
    if (steps) {
        // Supply the same stream to both engines even at a near-tie. Both
        // score every vocabulary entry and compute an argmax on every step.
        modes = {1};
        for (int i = 0; i < steps; i++) {
            continuation[i] = i ? expected[i - 1] : first;
            expected[i] = d.forward(continuation[i], n + i, w.pl, 1);
        }
    } else {
        expected[0] = first;
        auto keys = d.keys, values = d.values, logits = d.logits;
        for (int width : modes) {
            invalidate_suffix(d, 0);
            w.prime(ids, width);
            int pred = d.forward(ids.back(), n - 1, w.pl, 1);
            if (pred != first || !same(keys, d.keys) || !same(values, d.values) ||
                !same(logits, d.logits))
                throw std::runtime_error("prefill changed KV or scores");
        }
        std::fprintf(stderr,
                     "Compared the full prompt KV cache and first-token logits. Top ID %d.\n",
                     first);
    }
#ifdef WITH_LLAMA
    Reference ref(argv[6], argv[7], n + steps);
    modes.push_back(0);
    std::vector<int> external(expected.size());
    if (steps) {
        ref.feed(ids.data(), n, 0);
        for (int i = 0; i < steps; i++)
            external[i] = ref.feed(&continuation[i], 1, n + i);
    } else
        external[0] = ref.feed(ids.data(), n, 0);
    int matches = 0;
    for (size_t j = 0; j < expected.size(); j++)
        matches += expected[j] == external[j];
    std::fprintf(stderr, "Top IDs agree with llama.cpp at %d/%zu positions.\n", matches,
                 expected.size());
#endif
    int count = steps ? steps : n;
    std::puts("work,threads,seed,prefix,steps,round,order,plan,elapsed_ns,ns_per_step");
    for (int r = 1; r <= rounds; r++) {
        std::shuffle(modes.begin(), modes.end(), rng);
        int order = 0;
        for (int width : modes) {
            const std::vector<int> *target = &expected;
#ifdef WITH_LLAMA
            if (!width) {
                ref.clear(steps ? n : 0);
                target = &external;
            }
#endif
            auto start = now();
#ifdef WITH_LLAMA
            if (!width) {
                if (!steps)
                    actual[0] = ref.feed(ids.data(), n, 0);
                else
                    for (int i = 0; i < steps; i++)
                        actual[i] = ref.feed(&continuation[i], 1, n + i);
            } else
#endif
            {
                if (!steps) {
                    w.prime(ids, width);
                    actual[0] = d.forward(ids.back(), n - 1, w.pl, 1);
                } else {
                    for (int i = 0; i < steps; i++)
                        actual[i] = d.forward(continuation[i], n + i, w.pl, 1);
                }
            }
            const auto elapsed = now() - start;
            if (actual != *target)
                throw std::runtime_error("timed result changed");
            const char *label = width == 0   ? "llama"
                                : width == 1 ? "serial"
                                : width == 4 ? "group4"
                                             : "group8";
            std::printf("%s,1,%d,%d,%d,%d,%d,%s,%" PRIu64 ",%.3f\n", steps ? "stream" : "prefill",
                        seed, steps ? n : 0, count, r, order++, label, elapsed,
                        double(elapsed) / count);
        }
        std::fflush(stdout);
    }
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
