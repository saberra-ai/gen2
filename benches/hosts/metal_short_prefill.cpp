#include "ggml-alloc.h"
#include "ggml-metal.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "failed %s\n", what);
        std::exit(1);
    }
}

static void check(ggml_backend_t backend, ggml_type type, int k, int m) {
    auto ctx = ggml_init({4 << 20, nullptr, true});
    require(ctx, "graph arena");
    auto graph = ggml_new_graph(ctx);
    auto weights = ggml_new_tensor_2d(ctx, type, k, m);
    auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 64);
    auto reference = ggml_mul_mat(ctx, weights, input);
    ggml_build_forward_expand(graph, reference);

    std::vector<ggml_tensor *> products;
    for (int n = 32; n <= 49; ++n) {
        auto prefix = ggml_view_2d(ctx, input, k, n, input->nb[1], 0);
        auto product = ggml_mul_mat(ctx, weights, prefix);
        ggml_build_forward_expand(graph, product);
        products.push_back(product);
    }

    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer, "graph storage");
    std::mt19937 rng(7462);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> source(k * m);
    for (auto & value : source) value = sample(rng);
    std::vector<unsigned char> packed(ggml_nbytes(weights));
    auto bytes = ggml_quantize_chunk(type, source.data(), packed.data(), 0, m, k, nullptr);
    require(bytes == packed.size(), "packed weights");
    ggml_backend_tensor_set(weights, packed.data(), 0, bytes);
    source.resize(64 * k);
    for (auto & value : source) value = sample(rng);
    ggml_backend_tensor_set(input, source.data(), 0, ggml_nbytes(input));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "matrix products");

    std::vector<float> expected(64 * m);
    ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
    require(std::abs(expected[0]) > 0, "nonzero reference");
    for (auto product : products) {
        std::vector<float> values(ggml_nelements(product));
        ggml_backend_tensor_get(product, values.data(), 0, ggml_nbytes(product));
        for (size_t i = 0; i < values.size(); ++i) {
            if (!std::isfinite(values[i]) || values[i] != expected[i]) {
                std::fprintf(stderr, "%s K=%d M=%d N=%lld at %zu got %g expected %g\n",
                    ggml_type_name(type), k, m, (long long)product->ne[1], i, values[i], expected[i]);
                std::exit(1);
            }
        }
    }
    std::printf("%s K=%d M=%d matches 64-column reference for widths 32 through 49\n",
                ggml_type_name(type), k, m);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

static void observe(ggml_log_level, const char * message, void * data) {
    auto & loaded = *static_cast<std::atomic<unsigned> *>(data);
    if (std::strstr(message, "loaded kernel_mul_mm_gen2_q4_K_f32")) loaded |= 1;
    if (std::strstr(message, "loaded kernel_mul_mm_gen2_q6_K_f32")) loaded |= 2;
    std::fputs(message, stderr);
}

int main(int argc, char ** argv) {
    const bool control = argc == 2 && std::strcmp(argv[1], "--control") == 0;
    require(argc == 1 || control, "usage: metal_short_prefill [--control]");
    std::atomic<unsigned> loaded{0};
    ggml_log_set(observe, &loaded);
    auto backend = ggml_backend_metal_init();
    require(backend, "Metal device");
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        check(backend, type, 256, 64);
        check(backend, type, 768, 96);
        check(backend, type, 3072, 256);
    }
    ggml_quantize_free();
    ggml_backend_free(backend);
    ggml_log_set(nullptr, nullptr);
    require(loaded == (control ? 0u : 3u), "expected Metal pipelines");
}
