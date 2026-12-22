// Optional reference driver for the llama.cpp b13093 C API. All weights stay on CPU.
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: oracle LIBDIR MODEL.gguf TOKEN_IDS OUTPUT.f32\n");
        return 2;
    }
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(argv[2], mp);
    if (!model)
        return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (nv != 151936)
        return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 1;
    FILE *input = std::fopen(argv[3], "r"), *out = std::fopen(argv[4], "wb");
    if (!input || !out)
        return 2;
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch)
        return 1;
    int token, pos = 0;
    while (std::fscanf(input, "%d", &token) == 1) {
        if (token == -1) {
            llama_memory_clear(llama_get_memory(ctx), false);
            pos = 0;
            continue;
        }
        if (token < 0 || token >= nv || pos >= 4096)
            return 2;
        llama_batch_ext_clear(batch);
        int i = llama_batch_ext_add_token(batch, 0, token);
        if (i < 0 || !llama_batch_ext_set_pos(batch, i, &pos) ||
            !llama_batch_ext_set_output_logits(batch, i, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            return 3;
        const float *logits = llama_get_logits_ith(ctx, 0);
        if (!logits || std::fwrite(logits, sizeof(float), nv, out) != size_t(nv))
            return 4;
        std::printf("%d %d %td\n", pos, token, std::max_element(logits, logits + nv) - logits);
        ++pos;
    }
    std::fclose(input);
    if (std::fclose(out))
        return 4;
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
