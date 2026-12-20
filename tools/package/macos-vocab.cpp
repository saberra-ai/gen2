#include "macos-vocab.h"
#include "gguf.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>

static kern_return_t read_byte(mach_vm_address_t address) {
    char byte;
    mach_vm_size_t copied = 0;
    return mach_vm_read_overwrite(mach_task_self(), address, 1,
                                  reinterpret_cast<mach_vm_address_t>(&byte), &copied);
}

static void test_release() {
    using allocator = gen2_vocab::allocator<uint64_t>;
    const size_t boundary = allocator::threshold / sizeof(uint64_t);
    for (size_t n : {boundary - 1, boundary, boundary + 1}) {
        mach_vm_address_t address;
        {
            gen2_vocab::table<uint64_t> contents(n, 42);
            address = reinterpret_cast<mach_vm_address_t>(contents.data());
            assert(read_byte(address) == KERN_SUCCESS);
            assert(contents.back() == 42);
        }
        if (n >= boundary) {
            assert(read_byte(address) == KERN_INVALID_ADDRESS);
            assert(read_byte(address + n * sizeof(uint64_t) - 1) == KERN_INVALID_ADDRESS);
        }
    }
    try {
        allocator{}.allocate(std::numeric_limits<size_t>::max());
        assert(false);
    } catch (const std::bad_array_new_length &) {
    }
}

static void test_array(size_t n) {
    const char * values[] = {"", "a", "a token that cannot fit in an inline string", "東京"};
    std::vector<const char *> tokens(n);
    for (size_t i = 0; i < n; ++i) {
        tokens[i] = values[i % 4];
    }
    auto * original = gguf_init_empty();
    gguf_set_arr_str(original, "tokens", tokens.data(), tokens.size());
    auto * copy = gguf_init_empty();
    gguf_set_kv(copy, original);
    gguf_free(original);
    std::vector<uint8_t> bytes(gguf_get_meta_size(copy));
    gguf_get_meta_data(copy, bytes.data());
    gguf_free(copy);

    const gguf_init_params params = {true, nullptr};
    auto * restored = gguf_init_from_buffer(bytes.data(), bytes.size(), params);
    assert(restored);
    const auto key = gguf_find_key(restored, "tokens");
    assert(key >= 0 && gguf_get_arr_n(restored, key) == n);
    for (size_t i = 0; i < n; ++i) {
        assert(strcmp(gguf_get_arr_str(restored, key, i), tokens[i]) == 0);
    }
    gguf_free(restored);
    assert(!gguf_init_from_buffer(bytes.data(), bytes.size() / 2, params));
}

int main() {
    test_release();
    test_array(7);
    test_array(131072);
    puts("Vocabulary array release and GGUF round trips passed");
}
