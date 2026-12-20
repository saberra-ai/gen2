#include "ggml-alloc.h"
#include "ggml-metal.h"
#include <array>
#include <cstdio>
#include <cstdlib>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "failed %s\n", what);
        std::exit(1);
    }
}

static bool stop_second(void * data) {
    return ++*static_cast<int *>(data) == 2;
}

static float first(ggml_tensor * t) {
    float x;
    ggml_backend_tensor_get(t, &x, 0, sizeof(x));
    return x;
}

int main() {
    auto reg = ggml_backend_metal_reg();
    auto set_abort = reinterpret_cast<ggml_backend_set_abort_callback_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback"));
    require(set_abort, "Metal abort callback registration");
    auto backend = ggml_backend_metal_init();
    require(backend, "Metal backend");
    auto ctx = ggml_init({4 << 20, nullptr, true});
    require(ctx, "graph arena");
    auto graph = ggml_new_graph(ctx);
    std::array<float, 128> values;
    values.fill(1);
    auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, values.size());
    auto output = input;
    for (int i = 0; i < 241; ++i) {
        output = ggml_neg(ctx, output);
    }
    ggml_build_forward_expand(graph, output);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer, "graph storage");
    int polls = 0;
    ggml_backend_buffer_clear(buffer, 0);
    ggml_backend_tensor_set(input, values.data(), 0, sizeof(values));
    set_abort(backend, stop_second, &polls);
    auto result = ggml_backend_graph_compute(backend, graph);
    set_abort(backend, nullptr, nullptr);
    require(result == GGML_STATUS_ABORTED && polls == 2, "abort between sections");
    auto completed = first(ggml_graph_node(graph, 0));
    auto skipped = first(output);
    require(completed == -1 && skipped == 0, "only part of the graph ran");
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "retry");
    require(polls == 2 && first(output) == -1, "retry without callback");
    std::printf("aborted polls=%d first=%g last=%g retry=%g\n", polls, completed, skipped, first(output));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
