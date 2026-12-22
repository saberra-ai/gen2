#include "llama.h"

#include <cassert>
#include <cstdio>

int main(int argc, char ** argv) {
    assert(argc == 2);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 99;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto * model = llama_model_load_from_file(argv[1], params);
    assert(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.no_perf = false;
    auto * ctx = llama_init_from_model(model, cp);
    assert(ctx);

    llama_token tokens[64];
    const char prompt[] = "Write a short description of the moon.";
    int count = llama_tokenize(llama_model_get_vocab(model), prompt, sizeof(prompt) - 1, tokens, 64, true, false);
    assert(count > 1);
    auto * batch = llama_batch_ext_init(ctx);
    auto * sampler = llama_sampler_init_greedy();
    llama_pos pos = 0;
    for (int step = 0; step < 8; ++step) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i, ++pos) {
            assert(llama_batch_ext_add_token(batch, 0, tokens[i]) == i);
            assert(llama_batch_ext_set_pos(batch, i, &pos));
        }
        assert(llama_batch_ext_set_output_logits(batch, count - 1, true));
        assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        tokens[0] = llama_sampler_sample(sampler, ctx, -1);
        assert(tokens[0] >= 0);
        printf("%d\n", tokens[0]);
        count = 1;
    }
    fprintf(stderr, "graphs reused %d\n", llama_perf_context(ctx).n_reused);
    llama_sampler_free(sampler);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
