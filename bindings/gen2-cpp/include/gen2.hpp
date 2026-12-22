#pragma once
#include <gen2.h>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gen2 {
struct error : std::runtime_error {
    int code;
    error(int status, const std::string& detail)
        : std::runtime_error(detail), code(status) {}
};

struct event {
    bool done;
    std::string json;
};

class session {
    uint64_t handle_;

    static const char* input(const std::string& value) {
        if (value.find('\0') != std::string::npos)
            throw std::invalid_argument("embedded NUL");
        return value.c_str();
    }

    [[noreturn]] static void fail(int code) {
        if (code < 0) {
            auto r = gen2_v1_error(nullptr, 0);
            if (r.code == GEN2_SHORT) {
                std::vector<char> message(r.value);
                if (gen2_v1_error(message.data(), message.size()).code == GEN2_OK)
                    throw error(code, message.data());
            }
        }
        throw error(code, "Gen2 status " + std::to_string(code));
    }

    static uint64_t checked(gen2_result r) {
        if (r.code != GEN2_OK) fail(r.code);
        return r.value;
    }

    using reader = gen2_result (*)(uint64_t, char*, size_t);

    std::string read(reader fn, int& code) const {
        std::vector<char> buf(256);
        for (;;) {
            auto r = fn(handle_, buf.data(), buf.size());
            if (r.code == GEN2_SHORT) {
                buf.resize(r.value);
                continue;
            }
            code = r.code;
            if (code == GEN2_OK || code == GEN2_EVENT || code == GEN2_DONE)
                return {buf.data(), static_cast<size_t>(r.value - 1)};
            if (code == GEN2_PENDING && fn == gen2_v1_poll) {
                auto wait = gen2_v1_wait(handle_, 250);
                if (wait.code == GEN2_OK || wait.code == GEN2_PENDING) continue;
                fail(wait.code);
            }
            fail(code);
        }
    }

    std::string json(reader fn) const {
        int code;
        return read(fn, code);
    }

    explicit session(uint64_t handle) noexcept : handle_(handle) {}

public:
    static session open(const std::string& model, uint64_t budget_mb, uint32_t context,
                        bool catalog = false) {
        if (gen2_abi_version() != 1 || gen2_v1_schema_version() != 1)
            throw std::runtime_error("Gen2 requires ABI and schema v1");
        auto fn = catalog ? gen2_v1_open_catalog : gen2_v1_open;
        return session(checked(fn(input(model), budget_mb, context)));
    }

    static session open_projector(const std::string& model, const std::string& projector,
                                  uint64_t budget_mb, uint32_t context) {
        if (gen2_abi_version() != 1 || gen2_v1_schema_version() != 1)
            throw std::runtime_error("Gen2 requires ABI and schema v1");
        return session(checked(gen2_v1_open_projector(input(model), input(projector), budget_mb, context)));
    }

    session(const session&) = delete;
    session& operator=(const session&) = delete;
    session(session&& other) noexcept : handle_(std::exchange(other.handle_, 0)) {}
    session& operator=(session&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = std::exchange(other.handle_, 0);
        }
        return *this;
    }
    ~session() { close(); }

    void close() noexcept {
        if (handle_) gen2_v1_close(std::exchange(handle_, 0));
    }
    std::string explain() const { return json(gen2_v1_explain); }
    void load() { checked(gen2_v1_load(handle_)); }
    session new_session() const { return session(checked(gen2_v1_new_session(handle_))); }
    std::string load_report() const { return json(gen2_v1_load_report); }
    void signals(gen2_host_signals sample) { checked(gen2_v1_signals(handle_, sample)); }
    void prepare_message(const std::string& prompt) {
        checked(gen2_v1_prepare_message(handle_, input(prompt)));
    }
    void prepare_opening() { checked(gen2_v1_prepare_opening(handle_)); }
    std::string preparation() const { return json(gen2_v1_preparation); }
    void withdraw() { checked(gen2_v1_withdraw(handle_)); }
    bool start(const std::string& prompt, uint32_t tokens) {
        return checked(gen2_v1_start(handle_, input(prompt), tokens)) != 0;
    }
    bool start_greedy(const std::string& prompt, uint32_t tokens, uint32_t lookup_us = 0) {
        return checked(gen2_v1_start_greedy(handle_, input(prompt), tokens, lookup_us)) != 0;
    }
    void start_media(uint32_t tokens, uint32_t mode, std::optional<std::string> prompt = {},
                     std::optional<std::string> image = {}, const std::vector<float>& pcm = {}) {
        checked(gen2_v1_start_media(handle_, prompt ? input(*prompt) : nullptr,
            image ? input(*image) : nullptr, pcm.empty() ? nullptr : pcm.data(), pcm.size(), mode, tokens));
    }
    uint64_t invocation() const { return checked(gen2_v1_invocation(handle_)); }
    void cancel(uint64_t token) const { checked(gen2_v1_cancel_invocation(handle_, token)); }
    event next() {
        int code;
        auto data = read(gen2_v1_poll, code);
        return {code == GEN2_DONE, std::move(data)};
    }
    std::string report() const { return json(gen2_v1_report); }
    std::string explain_analyze() const { return json(gen2_v1_explain_analyze); }
};
} // namespace gen2
