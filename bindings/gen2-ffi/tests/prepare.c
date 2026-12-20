#define _POSIX_C_SOURCE 200809L
#include "gen2.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static char buf[32768];

static void tick(void) {
    struct timespec wait = {0, 1000000};
    nanosleep(&wait, NULL);
}

static void receipt(uint64_t h, const char *status) {
    gen2_result r;
    do {
        r = gen2_v1_preparation(h, NULL, 0);
        if (r.code == GEN2_PENDING) tick();
    } while (r.code == GEN2_PENDING);
    assert(r.code == GEN2_SHORT && r.value > 1 && r.value <= sizeof buf);
    buf[0] = '!';
    assert(gen2_v1_preparation(h, buf, r.value - 1).code == GEN2_SHORT && buf[0] == '!');
    assert(gen2_v1_preparation(h, buf, r.value).code == GEN2_OK);
    assert(strstr(buf, status) && !strstr(buf, "private"));
    assert(gen2_v1_preparation(h, NULL, 0).value == r.value);
    puts(buf);
}

static void answer(uint64_t h, const char *text, uint64_t handed, int exact) {
    gen2_result start = gen2_v1_start(h, text, 8);
    assert(start.code == GEN2_OK && start.value == handed);
    assert(gen2_v1_preparation(h, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_withdraw(h).code == GEN2_IDLE);
    int events = 0;
    for (;;) {
        gen2_result r = gen2_v1_poll(h, buf, sizeof buf);
        if (r.code == GEN2_DONE) break;
        if (r.code == GEN2_PENDING) tick();
        else {
            assert(r.code == GEN2_EVENT);
            ++events;
        }
    }
    assert(events && gen2_v1_report(h, buf, sizeof buf).code == GEN2_OK);
    assert(!strstr(buf, "private"));
    if (exact >= 0) assert(!!strstr(buf, "PreparedMessage") == exact);
    puts(buf);
}

int main(int argc, char **argv) {
    alarm(180);
    assert(argc == 2);
    gen2_result opened = gen2_v1_open(argv[1], 4096, 2048);
    assert(opened.code == GEN2_OK);
    uint64_t h = opened.value;
    const char *draft = "A private question. Name a blue fruit.";
    assert(gen2_v1_new_session(h).code == GEN2_IDLE);
    assert(gen2_v1_load(h).code == GEN2_OK);
    assert(gen2_v1_prepare_message(h, NULL).code == GEN2_INVALID);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    receipt(h, "Ineligible");
    assert(gen2_v1_report(h, NULL, 0).code == GEN2_IDLE);
    answer(h, "Name a red fruit.", 1, 0);
    char previous[sizeof buf];
    strcpy(previous, buf);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_BUSY);
    assert(gen2_v1_prepare_opening(h).code == GEN2_BUSY);
    assert(gen2_v1_cancel(h).code == GEN2_IDLE);
    receipt(h, "Prepared");
    assert(gen2_v1_report(h, buf, sizeof buf).code == GEN2_OK && !strcmp(previous, buf));
    assert(gen2_v1_start(h, draft, 0).code == GEN2_INVALID);
    receipt(h, "Prepared");
    answer(h, draft, 1, 1);
    assert(gen2_v1_prepare_opening(h).code == GEN2_OK);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_BUSY);
    receipt(h, "Prepared");
    answer(h, "Name a yellow fruit.", 1, 0);
    assert(strstr(buf, "WarmAppend"));
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    receipt(h, "Prepared");
    answer(h, "A private question. Name a pink fruit.", 1, 0);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    receipt(h, "Prepared");
    assert(gen2_v1_withdraw(h).code == GEN2_OK);
    assert(gen2_v1_withdraw(h).code == GEN2_IDLE);
    answer(h, draft, 0, 0);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    answer(h, draft, 1, -1);
    gen2_host_signals power = { GEN2_MEMORY_NORMAL, GEN2_THERMAL_NOMINAL, 1, 1, 0 };
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    receipt(h, "Prepared");
    assert(gen2_v1_signals(h, power).code == GEN2_OK);
    answer(h, draft, 1, 0);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    receipt(h, "HostBusy");
    assert(gen2_v1_withdraw(h).code == GEN2_OK);
    power.power_saving = 0;
    assert(gen2_v1_signals(h, power).code == GEN2_OK);
    assert(gen2_v1_prepare_message(h, draft).code == GEN2_OK);
    gen2_result next = gen2_v1_new_session(h);
    assert(next.code == GEN2_OK && next.value != h);
    assert(gen2_v1_preparation(next.value, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_report(next.value, NULL, 0).code == GEN2_IDLE);
    assert(gen2_v1_close(h).code == GEN2_OK);
    assert(gen2_v1_new_session(h).code == GEN2_STALE);
    answer(next.value, draft, 0, 0);
    assert(gen2_v1_close(next.value).code == GEN2_OK);
    puts("Preparation passed");
}
