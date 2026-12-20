#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <sys/mman.h>
#include <type_traits>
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

}
