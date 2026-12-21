#include "gen2.h"
#include <assert.h>
#include <stdio.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    char buf[32768];
    gen2_result handle = gen2_v1_open(argv[1], 1, 2048);
    assert(handle.code == GEN2_OK);
    assert(gen2_v1_load(handle.value).code == GEN2_ERROR);
    assert(gen2_v1_error_details(buf, sizeof buf).code == GEN2_OK);
    puts(buf);
    assert(gen2_v1_close(handle.value).code == GEN2_OK);

    handle = gen2_v1_open(argv[1], 4096, 2048);
    assert(handle.code == GEN2_OK);
    uint64_t h = handle.value;
    assert(gen2_v1_explain(h, buf, sizeof buf).code == GEN2_OK);
    puts(buf);
    assert(gen2_v1_load(h).code == GEN2_OK);
    assert(gen2_v1_start_greedy(h, "List the first ten prime numbers.", 4, 0).code == GEN2_OK);
    for (;;) {
        assert(gen2_v1_wait(h, 30000).code == GEN2_OK);
        gen2_result r = gen2_v1_poll(h, buf, sizeof buf);
        if (r.code == GEN2_DONE) break;
        assert(r.code == GEN2_EVENT || r.code == GEN2_PENDING);
    }
    assert(gen2_v1_report(h, buf, sizeof buf).code == GEN2_OK);
    puts(buf);
    assert(gen2_v1_close(h).code == GEN2_OK);
    return 0;
}
