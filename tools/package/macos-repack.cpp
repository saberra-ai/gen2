#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// ggml-cpu exports the specializations but has no public declaration.
namespace ggml::cpu::repack {
template <typename Block, int64_t Interleave, int64_t Columns>
int repack(ggml_tensor *, const void *, size_t);
}

template <typename Block, int64_t Interleave>
static void dump(ggml_type type, int blocks, int rows, int planes) {
    constexpr size_t guard = 64;
    constexpr uint8_t sentinel = 0xa5;
    const size_t bytes = sizeof(Block) * blocks * rows * planes;
    std::vector<uint8_t> input(bytes + 2 * guard, sentinel);
    std::vector<uint8_t> output(bytes + 2 * guard, sentinel);
    std::mt19937 rng(42);
    for (size_t i = 0; i < bytes; ++i) {
        input[guard + i] = static_cast<uint8_t>(rng());
    }
    const auto original = input;

    ggml_tensor t{};
    t.type = type;
    t.ne[0] = blocks * QK_K;
    t.ne[1] = rows;
    t.ne[2] = planes;
    t.ne[3] = 1;
    t.nb[0] = sizeof(Block);
    t.nb[1] = sizeof(Block) * blocks;
    t.nb[2] = t.nb[1] * rows;
    t.nb[3] = bytes;
    t.data = output.data() + guard;

    const int status = ggml::cpu::repack::repack<Block, Interleave, 8>(&t, input.data() + guard, bytes);
    const auto intact = [](uint8_t b) { return b == sentinel; };
    if (status != 0 || input != original ||
        !std::all_of(output.begin(), output.begin() + guard, intact) ||
        !std::all_of(output.end() - guard, output.end(), intact) ||
        std::fwrite(t.data, 1, bytes, stdout) != bytes) {
        std::fprintf(stderr, "%s interleave %lld failed at %d blocks, %d rows, %d planes (status %d)\n",
                     ggml_type_name(type), Interleave, blocks, rows, planes, status);
        std::exit(1);
    }
}

template <typename Block>
static void check(ggml_type type) {
    for (int blocks : {1, 2, 3, 8, 12, 16, 43}) {
        for (int rows : {8, 16, 24, 128}) {
            const int planes = rows == 24 ? 3 : 1;
            dump<Block, 4>(type, blocks, rows, planes);
            dump<Block, 8>(type, blocks, rows, planes);
        }
    }
}

int main() {
    check<block_q4_K>(GGML_TYPE_Q4_K);
    check<block_q5_K>(GGML_TYPE_Q5_K);
    check<block_q6_K>(GGML_TYPE_Q6_K);
    return std::fflush(stdout) == 0 ? 0 : 1;
}
