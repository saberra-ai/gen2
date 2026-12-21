#define _POSIX_C_SOURCE 200809L
#include "gen2.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t open_model(const char *path) {
    gen2_result r = gen2_v1_open(path, 4096, 2048);
    assert(r.code == GEN2_OK && r.value);
    return r.value;
}

static void *fail_alloc(size_t n) {
    assert(n > 0);
    return NULL;
}

static gen2_result read_event(uint64_t model, size_t size, void *(*allocate)(size_t)) {
    char *out = (char *)allocate(size);
    gen2_result r = gen2_v1_poll(model, out, out ? size : 0);
    if (r.code == GEN2_EVENT) assert(strstr(out, "text"));
    free(out);
    return r;
}

struct race_args {
    uint64_t handle;
    int signal_ready;
};

static void *race(void *arg) {
    struct race_args *args = (struct race_args *)arg;
    uint64_t h = args->handle;
    assert(gen2_v1_cancel(h).code >= 0);
    assert(write(args->signal_ready, "!", 1) == 1);
    char buf[512];
    for (;;) {
        gen2_result r = gen2_v1_wait(h, 250);
        if (r.code == GEN2_STALE) break;
        assert(r.code == GEN2_IDLE || r.code == GEN2_PENDING || r.code == GEN2_OK);
        r = gen2_v1_poll(h, buf, sizeof buf);
        if (r.code == GEN2_STALE) break;
        assert(r.code == GEN2_IDLE || r.code == GEN2_PENDING ||
               r.code == GEN2_SHORT || r.code == GEN2_EVENT || r.code == GEN2_DONE);
        r = gen2_v1_cancel(h);
        assert(r.code == GEN2_OK || r.code == GEN2_IDLE || r.code == GEN2_STALE);
    }
    return NULL;
}

static void wait_for_context_error(uint64_t model) {
    gen2_result session = gen2_v1_new_session(model);
    assert(session.code == GEN2_OK);
    uint64_t h = session.value;
    char prompt[16385];
    for (size_t i = 0; i < sizeof prompt - 1; ++i) prompt[i] = i % 2 ? 'x' : ' ';
    prompt[sizeof prompt - 1] = '\0';
    assert(gen2_v1_start(h, prompt, 4).code == GEN2_OK);
    assert(gen2_v1_wait(h, 5000).code == GEN2_OK);
    assert(gen2_v1_wait(h, 0).code == GEN2_OK);
    gen2_result r;
    do {
        r = gen2_v1_poll(h, NULL, 0);
    } while (r.code == GEN2_PENDING);
    assert(r.code == GEN2_ERROR);
    char details[512];
    assert(gen2_v1_error_details(details, sizeof details).code == GEN2_OK);
    assert(strstr(details, "\"failure_kind\":\"invalid_request\""));
    assert(strstr(details, "\"failure_code\":\"context_overflow\""));
    assert(gen2_v1_wait(h, 0).code == GEN2_IDLE);
    assert(gen2_v1_close(h).code == GEN2_OK);
}

static void shutdown_race(uint64_t h) {
    pthread_t t;
    int ready[2];
    assert(pipe(ready) == 0);
    struct race_args args = {h, ready[1]};
    assert(!pthread_create(&t, NULL, race, &args));
    char signal;
    assert(read(ready[0], &signal, 1) == 1);
    close(ready[0]);
    close(ready[1]);
    assert(gen2_v1_close(h).code == GEN2_OK);
    assert(!pthread_join(t, NULL));
    assert(gen2_v1_close(h).code == GEN2_STALE);
}

static void catalog_contract(void) {
    const char *bad[] = {
        "{\"version\":2,\"models\":[{\"id\":\"a\",\"path\":\"x\"}]}",
        "{\"version\":null,\"models\":[{\"id\":\"a\",\"path\":\"x\"}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"cold_costs\":null}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"cold_costs\":[1,2]}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"cold_costs\":{}}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"cold_costs\":{\"first_visible_us\":1,\"per_token_us\":2,\"per_token_us\":3}}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"cold_costs\":{\"first_visible_us\":1,\"per_token_us\":2,\"energy_microjoules\":null}}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"cold_costs\":{\"first_visible_ms\":1,\"per_token_us\":2}}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"expected_output_tokens\":4294967296}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"completion_target_ms\":1,\"completion_target_ms\":2}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"first_visible_target_ms\":-1}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"completion_target_ms\":null}",
        NULL, "", "{}", "{\"models\":[]}", "{\"models\":[],\"models\":[]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"private\",\"extra\":1}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\\u0000y\"}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"sha256\":\"123\"}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"quality_by_context\":["
        "{\"context\":2048,\"score\":50,\"score\":90}]}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\",\"quality_by_context\":["
        "{\"context\":2048,\"score\":50}],\"quality_by_context\":[{\"context\":1024,\"score\":90}]}]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"fallback\":[\"unapproved\"]}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"min_qualty\":90}",
        "{\"models\":[{\"id\":\"a\",\"path\":\"x\"}],\"fallback\":[{\"reduce_context\":"
        "{\"prompt_tokens\":4294967295,\"output_tokens\":2}}]}"
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++)
        assert(gen2_v1_open_catalog(bad[i], 2048, 2048).code == GEN2_INVALID);
    const char *timed = "{\"version\":1,\"models\":[{\"id\":\"a\",\"path\":\"/missing/private.gguf\","
        "\"cold_costs\":{\"first_visible_us\":20000,\"per_token_us\":5000,\"energy_microjoules\":1500}}],"
        "\"expected_output_tokens\":10,\"first_visible_target_ms\":15,\"completion_target_ms\":100}";
    gen2_result handle = gen2_v1_open_catalog(timed, 2048, 2048);
    assert(handle.code == GEN2_OK);
    gen2_result size = gen2_v1_explain(handle.value, NULL, 0);
    char preview[16384];
    assert(size.code == GEN2_SHORT && size.value <= sizeof preview);
    assert(gen2_v1_explain(handle.value, preview, size.value).code == GEN2_OK);
    assert(strstr(preview, "\"selected\":null") && !strstr(preview, "private.gguf"));
    assert(strstr(preview, "\"expected_output_tokens\":10"));
    assert(strstr(preview, "\"first_visible_target\":{\"secs\":0,\"nanos\":15000000}"));
    assert(strstr(preview, "\"completion\":{\"target\":{\"secs\":0,\"nanos\":100000000}"));
    assert(strstr(preview, "\"estimates\":{}"));
    assert(gen2_v1_close(handle.value).code == GEN2_OK);
    const char *workload = "{\"workload_id\":\"45d1d352-623c-46ab-a26d-adae50e5701c\","
        "\"models\":[{\"id\":\"a\",\"path\":\"private.gguf\",\"quality\":100}]}";
    gen2_result scoped = gen2_v1_open_catalog(workload, 2048, 2048);
    assert(scoped.code == GEN2_OK);
    assert(gen2_v1_explain(scoped.value, preview, sizeof preview).code == GEN2_OK);
    assert(strstr(preview, "\"Workload\":\"45d1d352-623c-46ab-a26d-adae50e5701c\""));
    assert(strstr(preview, "\"selected\":null") && strstr(preview, "MissingEvidence"));
    assert(gen2_v1_close(scoped.value).code == GEN2_OK);
    const char *json = "{\"models\":[{\"id\":\"small\",\"path\":\"/missing/first.gguf\",\"quality\":70},"
        "{\"id\":\"large\",\"path\":\"/missing/second.gguf\",\"quality\":95}],"
        "\"min_quality\":80,\"fallback\":[\"smaller_model\",\"cpu\"]}";
    assert(gen2_v1_open_catalog(json, 0, 2048).code == GEN2_INVALID);
    assert(gen2_v1_open_catalog(json, 2048, 0).code == GEN2_INVALID);
    gen2_result opened = gen2_v1_open_catalog(json, 2048, 2048);
    assert(opened.code == GEN2_OK);
    char buf[16384];
    assert(gen2_v1_explain(opened.value, buf, sizeof buf).code == GEN2_OK);
    assert(strstr(buf, "\"selected\":null") && strstr(buf, "BelowQualityFloor"));
    assert(strstr(buf, "\"small\"") && strstr(buf, "\"large\"") && !strstr(buf, "/missing/"));
    assert(gen2_v1_load(opened.value).code == GEN2_ERROR);
    assert(gen2_v1_load_report(opened.value, buf, sizeof buf).code == GEN2_OK);
    assert(strstr(buf, "\"attempt\":1") && !strstr(buf, "\"attempt\":2"));
    assert(gen2_v1_close(opened.value).code == GEN2_OK);
}

int main(int argc, char **argv) {
    alarm(180);
    assert(gen2_abi_version() == 1);
    assert(gen2_v1_schema_version() == 1);
    const uint64_t extensions = GEN2_FEATURE_NEW_SESSION | GEN2_FEATURE_WAIT |
        GEN2_FEATURE_GREEDY | GEN2_FEATURE_INVOCATION | GEN2_FEATURE_ERROR_DETAILS;
    assert((gen2_v1_features() & extensions) == extensions);
    assert(gen2_v1_error_details(NULL, 0).code == GEN2_IDLE);
    catalog_contract();
    assert(gen2_v1_open(NULL, 1, 1).code == GEN2_INVALID);
    assert(gen2_v1_open("\xff", 1, 1).code == GEN2_INVALID);
    uint64_t h = open_model("/nonexistent/absent.gguf");
    char buf[16384];
    gen2_host_signals host = { GEN2_MEMORY_NORMAL, GEN2_THERMAL_NOMINAL, 0, 1, 0 };
    assert(gen2_v1_report(h, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_explain_analyze(h, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_explain_analyze(h, NULL, 1).code == GEN2_INVALID);
    assert(gen2_v1_load_report(h, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_load_report(h, NULL, 1).code == GEN2_INVALID);
    host.paused = 2;
    assert(gen2_v1_signals(h, host).code == GEN2_INVALID);
    host.paused = 0;
    assert(gen2_v1_signals(h, host).code == GEN2_OK);
    assert(gen2_v1_explain(h, NULL, 1).code == GEN2_INVALID);
    gen2_result r = gen2_v1_explain(h, NULL, 0);
    assert(r.code == GEN2_SHORT && r.value <= sizeof buf);
    buf[0] = '!';
    assert(gen2_v1_explain(h, buf, r.value - 1).code == GEN2_SHORT && buf[0] == '!');
    assert(gen2_v1_explain(h, buf, r.value).code == GEN2_OK);
    assert(strstr(buf, "\"candidates\"") && strstr(buf, "installed"));
    assert(gen2_v1_load(h).code == GEN2_ERROR);
    assert(gen2_v1_error(buf, sizeof buf).code == GEN2_OK && *buf);
    r = gen2_v1_error_details(NULL, 0);
    assert(r.code == GEN2_SHORT && r.value > 1 && r.value <= sizeof buf);
    buf[0] = '!';
    assert(gen2_v1_error_details(buf, r.value - 1).code == GEN2_SHORT && buf[0] == '!');
    assert(gen2_v1_error_details(buf, r.value).code == GEN2_OK);
    assert(strstr(buf, "\"version\":1") && strstr(buf, "\"status\":-3"));
    assert(strstr(buf, "\"failure_kind\":\"load_failed\"") && !strstr(buf, "absent.gguf"));
    r = gen2_v1_load_report(h, NULL, 0);
    assert(r.code == GEN2_SHORT && r.value > 1 && r.value <= sizeof buf);
    buf[0] = '!';
    assert(gen2_v1_load_report(h, buf, r.value - 1).code == GEN2_SHORT && buf[0] == '!');
    assert(gen2_v1_load_report(h, buf, r.value).code == GEN2_OK);
    assert(strstr(buf, "\"version\":1") && strstr(buf, "\"id\":1,"));
    assert(strstr(buf, "\"failure_code\":\"") && !strstr(buf, "absent.gguf"));
    assert(gen2_v1_load(h).code == GEN2_ERROR);
    assert(gen2_v1_load_report(h, buf, sizeof buf).code == GEN2_OK && strstr(buf, "\"id\":2,"));
    assert(gen2_v1_start(h, "hello", 8).code == GEN2_IDLE);
    assert(gen2_v1_start_greedy(h, "hello", 8, 0).code == GEN2_IDLE);
    assert(gen2_v1_prepare_message(h, "hello").code == GEN2_IDLE);
    assert(gen2_v1_prepare_opening(h).code == GEN2_IDLE);
    assert(gen2_v1_preparation(h, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_withdraw(h).code == GEN2_IDLE);
    shutdown_race(h);
    assert(gen2_v1_prepare_message(h, "hello").code == GEN2_STALE);
    assert(gen2_v1_prepare_opening(h).code == GEN2_STALE);
    assert(gen2_v1_preparation(h, NULL, 0).code == GEN2_STALE);
    assert(gen2_v1_wait(h, 0).code == GEN2_STALE);
    assert(gen2_v1_invocation(h).code == GEN2_STALE);
    assert(gen2_v1_cancel_invocation(h, 1).code == GEN2_STALE);
    assert(gen2_v1_withdraw(h).code == GEN2_STALE);
    assert(gen2_v1_load_report(h, NULL, 0).code == GEN2_STALE);
    if (argc == 2) {
        gen2_result limited = gen2_v1_open(argv[1], 1, 2048);
        assert(limited.code == GEN2_OK);
        assert(gen2_v1_load(limited.value).code == GEN2_ERROR);
        assert(gen2_v1_error_details(buf, sizeof buf).code == GEN2_OK);
        assert(strstr(buf, "\"failure_kind\":\"resource_limit\"") && strstr(buf, "MemoryLimit"));
        assert(strstr(buf, "\"failure_code\":\"resource_limit\"") && !strstr(buf, argv[1]));
        assert(gen2_v1_close(limited.value).code == GEN2_OK);
        uint64_t blocked = open_model(argv[1]);
        host.memory = GEN2_MEMORY_SEVERE;
        assert(gen2_v1_signals(blocked, host).code == GEN2_OK);
        assert(gen2_v1_explain(blocked, buf, sizeof buf).code == GEN2_OK);
        assert(strstr(buf, "MemoryPressure"));
        assert(gen2_v1_load(blocked).code == GEN2_ERROR);
        assert(gen2_v1_load_report(blocked, buf, sizeof buf).code == GEN2_OK);
        assert(strstr(buf, "MemoryPressure") && strstr(buf, "\"status\":\"Denied\""));
        assert(gen2_v1_close(blocked).code == GEN2_OK);
        host.memory = GEN2_MEMORY_NORMAL;
        uint64_t model = open_model(argv[1]);
        assert(model != h && gen2_v1_cancel(h).code == GEN2_STALE);
        assert(gen2_v1_report(h, NULL, 0).code == GEN2_STALE);
        assert(gen2_v1_explain_analyze(h, NULL, 0).code == GEN2_STALE);
        assert(gen2_v1_signals(h, host).code == GEN2_STALE);
        assert(gen2_v1_load(model).code == GEN2_OK);
        char load[16384];
        assert(gen2_v1_load_report(model, load, sizeof load).code == GEN2_OK);
        assert(strstr(load, "\"failure_code\":null") && strstr(load, "\"commits\":[{"));
        assert(!strstr(load, argv[1]));
        assert(gen2_v1_load(model).code == GEN2_OK);
        assert(gen2_v1_start_greedy(model, NULL, 8, 0).code == GEN2_INVALID);
        assert(gen2_v1_start_greedy(model, "hello", 0, 0).code == GEN2_INVALID);
        const char *lookup = getenv("GEN2_TEST_LOOKUP");
        if (lookup && !strcmp(lookup, "0")) {
            assert(gen2_v1_start_greedy(model, "hello", 8, 16000).code == GEN2_INVALID);
            assert(gen2_v1_poll(model, NULL, 0).code == GEN2_IDLE);
        }
        wait_for_context_error(model);
        assert(gen2_v1_wait(model, 0).code == GEN2_IDLE);
        uint64_t previous = 0;
        char previous_id[64] = {0};
        for (int turn = 0; turn < 2; ++turn) {
            assert(gen2_v1_start(model, "Say hello", 16).code == GEN2_OK);
            assert(gen2_v1_load_report(model, buf, sizeof buf).code == GEN2_OK);
            assert(!strcmp(load, buf));
            assert(gen2_v1_report(model, NULL, 0).code == GEN2_PENDING);
            assert(gen2_v1_explain_analyze(model, NULL, 0).code == GEN2_PENDING);
            assert(gen2_v1_start(model, "busy", 8).code == GEN2_BUSY);
            assert(gen2_v1_start_greedy(model, "busy", 8, 0).code == GEN2_BUSY);
            assert(gen2_v1_prepare_message(model, "busy").code == GEN2_BUSY);
            assert(gen2_v1_prepare_opening(model).code == GEN2_BUSY);
            gen2_result token = gen2_v1_invocation(model);
            assert(token.code == GEN2_OK && token.value && token.value != previous);
            assert(gen2_v1_cancel_invocation(model, previous).code == GEN2_IDLE);
            if (turn) {
                assert(gen2_v1_cancel_invocation(model, token.value).code == GEN2_OK);
                assert(gen2_v1_cancel_invocation(model, token.value).code == GEN2_OK);
            }
            previous = token.value;
            int events = 0;
            for (;;) {
                r = gen2_v1_poll(model, NULL, 0);
                if (r.code == GEN2_PENDING) {
                    gen2_result ready = gen2_v1_wait(model, 50);
                    assert(ready.code == GEN2_OK || ready.code == GEN2_PENDING);
                    continue;
                }
                assert(r.code == GEN2_SHORT && r.value <= sizeof buf);
                assert(gen2_v1_wait(model, 0).code == GEN2_OK);
                assert(gen2_v1_wait(model, 50).code == GEN2_OK);
                gen2_result retry = read_event(model, r.value, fail_alloc);
                assert(retry.code == GEN2_SHORT && retry.value == r.value);
                r = gen2_v1_poll(model, buf, retry.value);
                if (r.code == GEN2_DONE) {
                    assert(strstr(buf, turn ? "cancelled" : "finish"));
                    r = gen2_v1_report(model, NULL, 0);
                    assert(r.code == GEN2_SHORT && r.value <= sizeof buf);
                    assert(gen2_v1_report(model, buf, r.value).code == GEN2_OK);
                    assert(strstr(buf, "request_id") && strstr(buf, "outcome"));
                    assert(!strstr(buf, "Say hello"));
                    char repeated[sizeof buf];
                    assert(gen2_v1_report(model, repeated, sizeof repeated).code == GEN2_OK);
                    assert(strcmp(buf, repeated) == 0);
                    const char *id = strstr(buf, "\"request_id\":");
                    assert(id);
                    id += strlen("\"request_id\":");
                    size_t digits = strspn(id, "0123456789");
                    assert(digits > 0 && digits < sizeof previous_id);
                    if (turn) {
                        assert(strstr(buf, "Cancelled"));
                        assert(digits != strlen(previous_id) || strncmp(id, previous_id, digits));
                    }
                    memcpy(previous_id, id, digits);
                    previous_id[digits] = 0;
                    r = gen2_v1_explain_analyze(model, NULL, 0);
                    assert(r.code == GEN2_SHORT && r.value > strlen(buf));
                    char *analysis = (char *)malloc(r.value);
                    assert(analysis);
                    analysis[0] = '!';
                    gen2_result short_read = gen2_v1_explain_analyze(model, analysis, r.value - 1);
                    assert(short_read.code == GEN2_SHORT && short_read.value == r.value);
                    assert(analysis[0] == '!');
                    assert(gen2_v1_explain_analyze(model, analysis, r.value).code == GEN2_OK);
                    assert(strstr(analysis, buf));
                    assert(strstr(analysis, "\"commits\":[{") && strstr(analysis, "installed"));
                    assert(!strstr(analysis, argv[1]) && !strstr(analysis, "Say hello"));
                    free(analysis);
                    assert(gen2_v1_explain_analyze(model, NULL, 0).code == GEN2_SHORT);
                    break;
                }
                assert(r.code == GEN2_EVENT && strstr(buf, "text"));
                ++events;
            }
            assert(turn || events);
            assert(gen2_v1_poll(model, NULL, 0).code == GEN2_IDLE);
            assert(gen2_v1_invocation(model).code == GEN2_IDLE);
            assert(gen2_v1_cancel_invocation(model, previous).code == GEN2_IDLE);
        }
        assert(gen2_v1_prepare_message(model, "Count to 100").code == GEN2_OK);
        uint32_t limit = lookup && !strcmp(lookup, "1") ? 16000 : 0;
        r = gen2_v1_start_greedy(model, "Count to 100", 512, limit);
        assert(r.code == GEN2_OK && r.value == 1);
        shutdown_race(model);
    }
    puts("ABI v1 passed");
}
