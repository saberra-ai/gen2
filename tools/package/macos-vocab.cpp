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

static void test_index_blocks() {
    using buckets = gen2_vocab::index_allocator<void *>;
    const size_t count = gen2_vocab::allocator<char>::threshold / sizeof(void *);
    for (size_t n : {count, count + 1}) {
        mach_vm_address_t address;
        {
            gen2_vocab::index_storage storage;
            buckets alloc(storage);
            auto ** data = alloc.allocate(n);
            data[0] = data[n - 1] = nullptr;
            address = reinterpret_cast<mach_vm_address_t>(data);
            alloc.deallocate(data, n);
            assert(read_byte(address) == KERN_SUCCESS);
        }
        assert(read_byte(address) == KERN_INVALID_ADDRESS);
        assert(read_byte(address + n * sizeof(void *) - 1) == KERN_INVALID_ADDRESS);
    }
    gen2_vocab::index_storage storage;
    gen2_vocab::index_allocator<char>{storage}.allocate(1);
    auto * aligned = buckets(storage).allocate(1);
    assert(reinterpret_cast<uintptr_t>(aligned) % alignof(void *) == 0);
    try {
        buckets(storage).allocate(std::numeric_limits<size_t>::max());
        assert(false);
    } catch (const std::bad_array_new_length &) {
    }
}

static void test_indexes() {
    using merge = std::pair<std::string, std::string>;
    struct pair_hash {
        size_t operator()(const merge & key) const {
            return std::hash<std::string>{}(key.first) ^ (std::hash<std::string>{}(key.second) << 1);
        }
    };
    mach_vm_address_t first, last;
    {
        gen2_vocab::index_storage storage;
        gen2_vocab::index<std::string, int> tokens{storage};
        gen2_vocab::index<merge, int, pair_hash> ranks{storage};
        constexpr int count = 131072;
        tokens.reserve(count);
        ranks.reserve(count);
        auto key = [](int i) { return "a key longer than an inline string " + std::to_string(i); };
        for (int i = 0; i < count; ++i) {
            tokens[key(i)] = i;
            ranks.emplace(merge{key(i), "suffix"}, i);
        }
        first = reinterpret_cast<mach_vm_address_t>(&tokens.at(key(0)));
        last = reinterpret_cast<mach_vm_address_t>(&ranks.at({key(count - 1), "suffix"}));
        assert(read_byte(first) == KERN_SUCCESS && read_byte(last) == KERN_SUCCESS);
        for (const auto & entry : ranks) {
            assert(tokens.at(entry.first.first) == entry.second);
        }
    }
    assert(read_byte(first) == KERN_INVALID_ADDRESS);
    assert(read_byte(last) == KERN_INVALID_ADDRESS);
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
    test_index_blocks();
    test_indexes();
    test_array(7);
    test_array(131072);
    puts("Vocabulary index and array release and GGUF round trips passed");
}
