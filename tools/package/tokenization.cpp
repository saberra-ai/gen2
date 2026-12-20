#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void fail(const char * message) {
    fprintf(stderr, "%s\n", message);
    exit(1);
}

static void write_bytes(const void * data, size_t size) {
    if (fwrite(data, 1, size, stdout) != size) {
        fail("Cannot write tokenization data");
    }
}

// Preserve native widths (including size_t text lengths) for macOS reference hashes.
template<typename T>
static void emit(T value) {
    write_bytes(&value, sizeof(value));
}

static void dump(const llama_vocab * vocab) {
    const auto n = llama_vocab_n_tokens(vocab);
    emit(n);
    std::vector<char> piece(1);
    for (llama_token id = 0; id < n; ++id) {
        emit(id);
        const char * text = llama_vocab_get_text(vocab, id);
        const size_t len = strlen(text);
        emit(len);
        write_bytes(text, len);
        emit(llama_vocab_get_score(vocab, id));
        emit(llama_vocab_get_attr(vocab, id));
        emit(llama_vocab_is_eog(vocab, id));
        emit(llama_vocab_is_control(vocab, id));
        for (bool render : {false, true}) {
            auto count = llama_token_to_piece(vocab, id, piece.data(), static_cast<int32_t>(piece.size()), 0, render);
            if (count < 0 && count != INT32_MIN) {
                piece.resize(-count);
                count = llama_token_to_piece(vocab, id, piece.data(), static_cast<int32_t>(piece.size()), 0, render);
            }
            if (count < 0) {
                fail("Cannot render token");
            }
            emit(count);
            write_bytes(piece.data(), count);
        }
    }

    // Concatenate 73 vocabulary entries per sample, including the final partial group.
    std::string sample;
    for (llama_token id = 0; id < n; ++id) {
        sample += llama_vocab_get_text(vocab, id);
        if ((id + 1) % 73 != 0 && id + 1 < n) {
            continue;
        }
        if (sample.size() > INT32_MAX - 256) {
            fail("Tokenization sample exceeds the native size limit");
        }
        std::vector<llama_token> tokens(sample.size() + 256);
        for (bool special : {true, false}) {
            const int count = llama_tokenize(vocab, sample.data(), static_cast<int32_t>(sample.size()),
                                             tokens.data(), static_cast<int32_t>(tokens.size()), false, special);
            if (count < 0) {
                fail("Cannot tokenize sample");
            }
            emit(count);
            write_bytes(tokens.data(), sizeof(llama_token) * count);
        }
        sample.clear();
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fail("Expected one model path");
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        fprintf(stderr, "Cannot load vocabulary from %s\n", argv[1]);
        return 1;
    }
    dump(llama_model_get_vocab(model));
    llama_model_free(model);
    llama_backend_free();
    if (fflush(stdout) != 0) {
        fail("Cannot flush tokenization data");
    }
}
