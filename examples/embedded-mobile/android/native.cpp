#include <jni.h>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include "gen2.h"

#define HOST(name) Java_ai_saberra_gen2_text_Native_##name

static void fail(JNIEnv *env, const char *message) {
    if (env->ExceptionCheck()) return;
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls) env->ThrowNew(cls, message);
}

static std::unique_ptr<char[]> text(JNIEnv *env, jbyteArray input) {
    const auto n = input ? env->GetArrayLength(input) : 0;
    if (!n) { fail(env, "Empty input"); return {}; }
    std::unique_ptr<char[]> data(new (std::nothrow) char[size_t(n) + 1]);
    if (!data) { fail(env, "Input allocation failed"); return {}; }
    env->GetByteArrayRegion(input, 0, n, reinterpret_cast<jbyte *>(data.get()));
    if (env->ExceptionCheck()) return {};
    if (std::memchr(data.get(), 0, n)) { fail(env, "Embedded NUL"); return {}; }
    data[n] = 0;
    return data;
}

extern "C" JNIEXPORT jlong JNICALL HOST(open)(JNIEnv *env, jclass, jbyteArray bytes) {
    auto path = text(env, bytes);
    if (!path) return 0;
    auto result = gen2_v1_open(path.get(), 2048, 2048);
    if (result.code != GEN2_OK) fail(env, "Could not open local model");
    return static_cast<jlong>(result.value);
}

extern "C" JNIEXPORT jlong JNICALL HOST(openCatalog)(JNIEnv *env, jclass, jbyteArray bytes) {
    auto json = text(env, bytes);
    if (!json) return 0;
    auto result = gen2_v1_open_catalog(json.get(), 2048, 2048);
    if (result.code != GEN2_OK) fail(env, "Could not open local catalog");
    return static_cast<jlong>(result.value);
}

extern "C" JNIEXPORT void JNICALL HOST(load)(JNIEnv *env, jclass, jlong id) {
    if (gen2_v1_load(id).code != GEN2_OK) fail(env, "Could not load model. Check the plan and device budget.");
}

extern "C" JNIEXPORT void JNICALL HOST(start)(JNIEnv *env, jclass, jlong id, jbyteArray bytes) {
    auto prompt = text(env, bytes);
    if (prompt && gen2_v1_start(id, prompt.get(), 128).code != GEN2_OK)
        fail(env, "Could not start turn");
}

extern "C" JNIEXPORT void JNICALL HOST(cancel)(JNIEnv *env, jclass, jlong id) {
    if (gen2_v1_cancel(id).code < 0) fail(env, "Could not cancel turn");
}

extern "C" JNIEXPORT void JNICALL HOST(close)(JNIEnv *env, jclass, jlong id) {
    if (gen2_v1_close(id).code != GEN2_OK) fail(env, "Could not close session");
}

extern "C" JNIEXPORT void JNICALL HOST(signals)(JNIEnv *env, jclass, jlong id,
        jint memory, jint thermal, jboolean saving, jboolean foreground) {
    gen2_host_signals sample{uint32_t(memory), uint32_t(thermal), saving, foreground, !foreground};
    auto result = gen2_v1_signals(id, sample);
    for (int attempt = 0; attempt < 3 && result.code == GEN2_BUSY; ++attempt)
        result = gen2_v1_signals(id, sample);
    if (result.code != GEN2_OK) fail(env, "Device observation not applied");
}

extern "C" JNIEXPORT jbyteArray JNICALL HOST(receive)(JNIEnv *env, jclass, jlong id, jint op) {
    constexpr decltype(&gen2_v1_report) readers[] = {
        gen2_v1_explain, gen2_v1_poll, gen2_v1_report, gen2_v1_explain_analyze, gen2_v1_load_report
    };
    if (op < 0 || static_cast<size_t>(op) >= std::size(readers)) {
        fail(env, "Invalid operation");
        return nullptr;
    }
    auto read = readers[op];
    auto query = read(id, nullptr, 0);
    if (query.code == GEN2_PENDING) return nullptr;
    if (query.code != GEN2_SHORT || !query.value || query.value > 4194304) {
        fail(env, "No valid runtime response");
        return nullptr;
    }
    std::unique_ptr<char[]> data(new (std::nothrow) char[query.value]);
    if (!data) { fail(env, "Response allocation failed"); return nullptr; }
    auto result = read(id, data.get(), query.value);
    if ((result.code != GEN2_OK && result.code != GEN2_EVENT && result.code != GEN2_DONE)
            || result.value != query.value) {
        fail(env, "Response changed during read");
        return nullptr;
    }
    auto n = static_cast<jsize>(result.value - 1);
    auto output = env->NewByteArray(n);
    if (output) env->SetByteArrayRegion(output, 0, n, reinterpret_cast<const jbyte *>(data.get()));
    return output;
}
