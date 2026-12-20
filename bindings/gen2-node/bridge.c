#include <dlfcn.h>
#include <node_api.h>
#include <stdlib.h>
#include <string.h>

#include "gen2.h"

#define V1_FUNCTIONS(F) \
    F(open) F(open_catalog) F(explain) F(load) F(load_report) F(signals) \
    F(report) F(explain_analyze) F(start) F(poll) F(cancel) F(close) F(error)
#define V1_OPTIONAL(F) F(start_greedy) F(prepare_message) F(prepare_opening) F(preparation) F(withdraw)

typedef struct {
    void *library;
    uint64_t handle;
#define FIELD(name) __typeof__(&gen2_v1_##name) name;
    V1_FUNCTIONS(FIELD)
    V1_OPTIONAL(FIELD)
#undef FIELD
} bridge;

static napi_value fail(napi_env env, int32_t code, const char *message) {
    napi_value text, error, number;
    if (napi_create_string_utf8(env, message, NAPI_AUTO_LENGTH, &text) != napi_ok ||
        napi_create_error(env, NULL, text, &error) != napi_ok ||
        napi_create_int32(env, code, &number) != napi_ok ||
        napi_set_named_property(env, error, "code", number) != napi_ok ||
        napi_throw(env, error) != napi_ok)
        napi_throw_error(env, NULL, "Failed to create Gen2 exception");
    return NULL;
}

static napi_value failure(napi_env env, bridge *b, int32_t code) {
    if (code == GEN2_IDLE) return fail(env, code, "Gen2 is idle");
    if (code == GEN2_BUSY) return fail(env, code, "Gen2 is busy");
    if (code < 0) {
        gen2_result size = b->error(NULL, 0);
        if (size.code == GEN2_SHORT && size.value && size.value <= SIZE_MAX) {
            char *message = malloc(size.value);
            if (message && b->error(message, size.value).code == GEN2_OK) {
                fail(env, code, message);
                free(message);
                return NULL;
            }
            free(message);
        }
    }
    return fail(env, code, "Gen2 call failed");
}

static napi_value checked(napi_env env, bridge *b, gen2_result result) {
    if (result.code != GEN2_OK) return failure(env, b, result.code);
    napi_value value;
    if (napi_get_undefined(env, &value) != napi_ok)
        return fail(env, GEN2_ERROR, "Cannot return undefined");
    return value;
}

static bridge *arguments(napi_env env, napi_callback_info info, size_t count,
                         napi_value *args, bool require_open) {
    size_t argc = count;
    void *data;
    if (napi_get_cb_info(env, info, &argc, args, NULL, &data) != napi_ok || argc != count) {
        fail(env, GEN2_INVALID, "Invalid argument count");
        return NULL;
    }
    bridge *b = data;
    if (require_open && !b->library) {
        fail(env, GEN2_STALE, "Gen2 conversation is closed");
        return NULL;
    }
    return b;
}

static bool integer(napi_env env, napi_value arg, uint64_t min, uint64_t max, uint64_t *out) {
    double n;
    if (napi_get_value_double(env, arg, &n) != napi_ok ||
        !(n >= min && n <= max) || (uint64_t)n != n) return false;
    *out = (uint64_t)n;
    return true;
}

static char *string(napi_env env, napi_value arg) {
    size_t size, written;
    if (napi_get_value_string_utf8(env, arg, NULL, 0, &size) != napi_ok || !size ||
        size == SIZE_MAX) {
        fail(env, GEN2_INVALID, "Expected a nonempty string");
        return NULL;
    }
    char *text = malloc(size + 1);
    if (!text) {
        fail(env, GEN2_RESOURCE, "Cannot allocate string");
        return NULL;
    }
    if (napi_get_value_string_utf8(env, arg, text, size + 1, &written) != napi_ok ||
        written != size || memchr(text, 0, size)) {
        free(text);
        fail(env, GEN2_INVALID, "Expected a string without NUL");
        return NULL;
    }
    return text;
}

static const char *resolve(bridge *b, void *library) {
    __typeof__(&gen2_abi_version) version = dlsym(library, "gen2_abi_version");
    if (!version || version() != 1) return "Expected Gen2 ABI v1";
#define LOAD(name) \
    b->name = dlsym(library, "gen2_v1_" #name); \
    if (!b->name) return "Missing gen2_v1_" #name;
    V1_FUNCTIONS(LOAD)
#undef LOAD
#define OPTIONAL(name) b->name = dlsym(library, "gen2_v1_" #name);
    V1_OPTIONAL(OPTIONAL)
#undef OPTIONAL
    return NULL;
}

// Rust thread-local destructors can run after the Node environment is gone.
static void release(void *library) {
#ifdef RTLD_NODELETE
    dlclose(library);
#else
    (void)library;
#endif
}

static napi_value open_chat(napi_env env, napi_callback_info info) {
    napi_value args[5];
    bridge *b = arguments(env, info, 5, args, false);
    if (!b) return NULL;
    if (b->library) return fail(env, GEN2_BUSY, "Gen2 conversation is already open");
    bool catalog;
    uint64_t budget, context;
    if (napi_get_value_bool(env, args[2], &catalog) != napi_ok ||
        !integer(env, args[3], 1, 9007199254740991ULL, &budget) ||
        !integer(env, args[4], 1, UINT32_MAX, &context))
        return fail(env, GEN2_INVALID, "Expected a catalog flag, positive budget and context");

    char *path = string(env, args[0]);
    if (!path) return NULL;
    if (path[0] != '/') {
        free(path);
        return fail(env, GEN2_INVALID, "Expected an absolute library path");
    }
    char *source = string(env, args[1]);
    if (!source) {
        free(path);
        return NULL;
    }
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
    flags |= RTLD_NODELETE;
#endif
    void *library = dlopen(path, flags);
    free(path);
    if (!library) {
        free(source);
        return fail(env, GEN2_ERROR, dlerror());
    }
    const char *error = resolve(b, library);
    if (error) {
        free(source);
        dlclose(library);
        return fail(env, GEN2_ERROR, error);
    }
    gen2_result result = (catalog ? b->open_catalog : b->open)(source, budget, context);
    free(source);
    if (result.code == GEN2_OK) {
        b->library = library;
        b->handle = result.value;
    }
    napi_value value = checked(env, b, result);
    if (result.code != GEN2_OK) release(library);
    return value;
}

static napi_value close_chat(napi_env env, napi_callback_info info) {
    bridge *b = arguments(env, info, 0, NULL, false);
    if (!b) return NULL;
    if (!b->library) return checked(env, b, (gen2_result){GEN2_OK, 0});
    void *library = b->library;
    b->library = NULL;
    napi_value value = checked(env, b, b->close(b->handle));
    release(library);
    return value;
}

static void cleanup(void *data) {
    bridge *b = data;
    if (b->library) {
        b->close(b->handle);
        release(b->library);
    }
    free(b);
}

static napi_value load(napi_env env, napi_callback_info info) {
    bridge *b = arguments(env, info, 0, NULL, true);
    return b ? checked(env, b, b->load(b->handle)) : NULL;
}

typedef enum { PREPARE, START, START_GREEDY } submission;

static napi_value submit(napi_env env, napi_callback_info info, submission mode) {
    napi_value args[3];
    size_t count = mode == PREPARE ? 1 : mode == START ? 2 : 3;
    bridge *b = arguments(env, info, count, args, true);
    if (!b) return NULL;
    if (mode == PREPARE && !b->prepare_message)
        return fail(env, GEN2_ERROR, "This Gen2 library lacks message preparation");
    uint64_t tokens = 0, lookup_block_us = 0;
    if (mode != PREPARE && !integer(env, args[1], 1, UINT32_MAX, &tokens))
        return fail(env, GEN2_INVALID, "Expected a positive 32-bit token count");
    if (mode == START_GREEDY) {
        if (!b->start_greedy)
            return fail(env, GEN2_ERROR, "This Gen2 library lacks greedy streaming");
        if (!integer(env, args[2], 0, UINT32_MAX, &lookup_block_us))
            return fail(env, GEN2_INVALID, "Invalid lookup block limit");
    }
    char *prompt = string(env, args[0]);
    if (!prompt) return NULL;
    gen2_result result;
    if (mode == PREPARE) result = b->prepare_message(b->handle, prompt);
    else if (mode == START_GREEDY) result = b->start_greedy(b->handle, prompt, tokens, lookup_block_us);
    else result = b->start(b->handle, prompt, tokens);
    free(prompt);
    return checked(env, b, result);
}

static napi_value start(napi_env env, napi_callback_info info) {
    return submit(env, info, START);
}

static napi_value start_greedy(napi_env env, napi_callback_info info) {
    return submit(env, info, START_GREEDY);
}

static napi_value prepare_message(napi_env env, napi_callback_info info) {
    return submit(env, info, PREPARE);
}

static napi_value prepare_opening(napi_env env, napi_callback_info info) {
    bridge *b = arguments(env, info, 0, NULL, true);
    if (!b) return NULL;
    if (!b->prepare_opening)
        return fail(env, GEN2_ERROR, "This Gen2 library lacks opening preparation");
    return checked(env, b, b->prepare_opening(b->handle));
}

static napi_value signals(napi_env env, napi_callback_info info) {
    napi_value args[5];
    bridge *b = arguments(env, info, 5, args, true);
    if (!b) return NULL;
    uint64_t memory, thermal;
    bool power, foreground, paused;
    if (!integer(env, args[0], 0, GEN2_MEMORY_EMERGENCY, &memory) ||
        !integer(env, args[1], 0, GEN2_THERMAL_CRITICAL, &thermal) ||
        napi_get_value_bool(env, args[2], &power) != napi_ok ||
        napi_get_value_bool(env, args[3], &foreground) != napi_ok ||
        napi_get_value_bool(env, args[4], &paused) != napi_ok)
        return fail(env, GEN2_INVALID, "Invalid host signals");
    gen2_host_signals sample = {memory, thermal, power, foreground, paused};
    return checked(env, b, b->signals(b->handle, sample));
}

static napi_value stop(napi_env env, napi_callback_info info, bool hint) {
    bridge *b = arguments(env, info, 0, NULL, true);
    if (!b) return NULL;
    if (hint && !b->withdraw)
        return fail(env, GEN2_ERROR, "This Gen2 library lacks message preparation");
    gen2_result result = (hint ? b->withdraw : b->cancel)(b->handle);
    if (result.code != GEN2_OK && result.code != GEN2_IDLE) return failure(env, b, result.code);
    napi_value value;
    if (napi_get_boolean(env, result.code == GEN2_OK, &value) != napi_ok)
        return fail(env, GEN2_ERROR, "Cannot return cancellation result");
    return value;
}

static napi_value cancel(napi_env env, napi_callback_info info) {
    return stop(env, info, false);
}

static napi_value withdraw(napi_env env, napi_callback_info info) {
    return stop(env, info, true);
}

static napi_value read_json(napi_env env, bridge *b, __typeof__(&gen2_v1_poll) read) {
    if (!read) return fail(env, GEN2_ERROR, "This Gen2 library lacks message preparation");
    bool poll = read == b->poll;
    gen2_result result = read(b->handle, NULL, 0);
    napi_value value;
    if (result.code == GEN2_PENDING || (!poll && result.code == GEN2_IDLE)) {
        if (napi_get_null(env, &value) != napi_ok)
            return fail(env, GEN2_ERROR, "Cannot return null");
        return value;
    }
    if (result.code != GEN2_SHORT) return failure(env, b, result.code);
    if (!result.value || result.value > SIZE_MAX)
        return fail(env, GEN2_RESOURCE, "Invalid Gen2 output size");
    size_t cap = result.value;
    char *buffer = malloc(cap);
    if (!buffer) return fail(env, GEN2_RESOURCE, "Cannot allocate Gen2 output");
    result = read(b->handle, buffer, cap);
    if (poll ? (result.code != GEN2_EVENT && result.code != GEN2_DONE) : result.code != GEN2_OK) {
        free(buffer);
        return failure(env, b, result.code);
    }
    if (!result.value || result.value > cap || buffer[result.value - 1] ||
        napi_create_string_utf8(env, buffer, result.value - 1, &value) != napi_ok)
        value = fail(env, GEN2_ERROR, "Invalid Gen2 output");
    free(buffer);
    return value;
}

#define READER(name) \
    static napi_value name(napi_env env, napi_callback_info info) { \
        bridge *b = arguments(env, info, 0, NULL, true); \
        return b ? read_json(env, b, b->name) : NULL; \
    }
READER(explain)
READER(load_report)
READER(report)
READER(explain_analyze)
READER(preparation)
READER(poll)

NAPI_MODULE_INIT() {
    bridge *b = calloc(1, sizeof(*b));
    if (!b) return fail(env, GEN2_RESOURCE, "Cannot allocate Gen2 state");
    if (napi_add_env_cleanup_hook(env, cleanup, b) != napi_ok) {
        free(b);
        return fail(env, GEN2_ERROR, "Cannot register Gen2 cleanup");
    }
#define METHOD(key, callback) {.utf8name = key, .method = callback, .data = b}
    napi_property_descriptor methods[] = {
        METHOD("open", open_chat), METHOD("close", close_chat),
        METHOD("explain", explain), METHOD("load", load), METHOD("loadReport", load_report),
        METHOD("signals", signals), METHOD("report", report),
        METHOD("explainAnalyze", explain_analyze), METHOD("start", start),
        METHOD("startGreedy", start_greedy),
        METHOD("prepareMessage", prepare_message), METHOD("prepareOpening", prepare_opening),
        METHOD("preparation", preparation),
        METHOD("withdraw", withdraw),
        METHOD("poll", poll), METHOD("cancel", cancel),
    };
    if (napi_define_properties(env, exports, sizeof(methods) / sizeof(*methods), methods) != napi_ok)
        return fail(env, GEN2_ERROR, "Cannot export Gen2 functions");
    return exports;
}
