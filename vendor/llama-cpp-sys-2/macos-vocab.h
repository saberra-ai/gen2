#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gen2_vocab {

// Darwin malloc can retain multi-megabyte arrays after model eviction.
// Vector passes the same capacity to allocate and deallocate.
template<class T>
struct allocator {
    using value_type = T;
    static_assert(alignof(T) <= alignof(std::max_align_t));
    static constexpr std::size_t threshold = 2 * 1024 * 1024;

    allocator() = default;
    template<class U> allocator(const allocator<U> &) noexcept {}

    T * allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        const auto bytes = n * sizeof(T);
        if (bytes < threshold) {
            return std::allocator<T>{}.allocate(n);
        }
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) {
            throw std::bad_alloc();
        }
        return static_cast<T *>(p);
    }

    void deallocate(T * p, std::size_t n) noexcept {
        const auto bytes = n * sizeof(T);
        if (bytes < threshold) {
            std::allocator<T>{}.deallocate(p, n);
        } else {
            munmap(p, bytes);
        }
    }

    template<class U> bool operator==(const allocator<U> &) const noexcept { return true; }
    template<class U> bool operator!=(const allocator<U> &) const noexcept { return false; }
};

template<class T>
using table = std::vector<T, allocator<T>>;

template<class T>
using input = std::conditional_t<std::is_same_v<T, std::string>, table<T>, std::vector<T>>;

// The two lookup tables grow during vocabulary loading and stay read-only
// until eviction. Their nodes share the vocabulary's lifetime. A mapping
// keeps hundreds of thousands of short-lived nodes out of Darwin malloc.
class index_storage {
    struct release {
        std::size_t bytes;
        void operator()(char * data) const noexcept {
            allocator<char>{}.deallocate(data, bytes);
        }
    };
    using block = std::unique_ptr<char, release>;

    std::vector<block> blocks;
    char * next = nullptr;
    std::size_t left = 0;

public:
    index_storage() = default;
    index_storage(const index_storage &) = delete;
    index_storage & operator=(const index_storage &) = delete;

    void * take(std::size_t bytes, std::size_t alignment) {
        void * p = next;
        if (!left || !std::align(alignment, bytes, p, left)) {
            const auto size = std::max(allocator<char>::threshold, bytes);
            block fresh(allocator<char>{}.allocate(size), release{size});
            p = fresh.get();
            blocks.push_back(std::move(fresh));
            left = size;
        }
        next = static_cast<char *>(p) + bytes;
        left -= bytes;
        return p;
    }
};

template<class T>
struct index_allocator {
    using value_type = T;
    index_storage * storage;

    index_allocator(index_storage & pool) noexcept : storage(&pool) {}
    template<class U>
    index_allocator(const index_allocator<U> & other) noexcept : storage(other.storage) {}

    T * allocate(std::size_t n) {
        static_assert(alignof(T) <= alignof(std::max_align_t));
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T *>(storage->take(n * sizeof(T), alignof(T)));
    }

    void deallocate(T *, std::size_t) noexcept {}

    template<class U> bool operator==(const index_allocator<U> & other) const noexcept {
        return storage == other.storage;
    }
    template<class U> bool operator!=(const index_allocator<U> & other) const noexcept {
        return storage != other.storage;
    }
};

template<class K, class V, class Hash = std::hash<K>>
using index = std::unordered_map<K, V, Hash, std::equal_to<K>, index_allocator<std::pair<const K, V>>>;

}
