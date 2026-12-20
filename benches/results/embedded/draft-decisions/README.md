# Resident draft decision cost

On one shared M4 Pro, retaining a forecast between updates reduced p95 time to apply the whole-reply profile and preview a turn from 3,958 to 167 ns. The first preview after another observation took 4,042 ns at p95. The planner chose the same draft in every case. No model ran.

| Evidence | Cost source | Median ns | p95 ns | Median added ns |
|---|---|---:|---:|---:|
| [Before](before/1.csv) | Supplied | 83 | 125 | 0 |
| Before | Fixed length | 2,792 | 3,000 | 2,709 |
| Before | Whole reply | 3,708 | 3,958 | 3,624 |
| [Retained](retained/1.csv) | Supplied | 83 | 125 | 0 |
| Retained | Fixed length | 125 | 167 | 42 |
| Retained | Whole reply | 125 | 167 | 42 |
| [Updated](updated/1.csv) | Supplied | 83 | 125 | 0 |
| Updated | Fixed length | 2,917 | 3,208 | 2,834 |
| Updated | Whole reply | 3,792 | 4,042 | 3,708 |

Each row pools 900 measurements from three processes. The last column subtracts the supplied-cost time within each group before taking the median. Differences as small as 42 ns are near the timer resolution on this host. Treat these figures as decision overhead. They do not predict generation speed or total runtime overhead.

## What ran

The [release test](../../../../src/planner/report.rs) builds two profiles from the same 60 synthetic pairs. Each trial produces four tokens, with the same prompt length, equal energy and first-visible times, and completion times of 100 µs ordinary and 70 µs drafted. The supplied arm takes the corresponding linear costs. All three arms must choose DFlash2 and reproduce the specified times. A scripted backend checks that the planner never submits a generation.

Each group starts with a fresh session and a staged prompt for each method. The clock starts just before applying the policy and stops after `explain_draft()`. It excludes building the base turn, generating trials and recording each pair. Each process rotates the first method and discards 60 warmup groups. The updated case records another pair before each group, so the timed method must rebuild its forecast. CSV columns are supplied, fixed length and whole reply, in nanoseconds.

The [launch log](launches.txt) records binary digests, load, power, software versions and the order of the nine launches. Both resource pilots were running. The first binary was built at `f69aab4b`. The second stores a single forecast per profile until another pair is recorded or the profile resets. The runtime still checks identity, residency, power, pressure, the current cap and latency limits. The three-process order rotates across before, retained and updated.

## Replay and reproduce

Run `python3 -B benches/draft_decisions.py` from the repository root to replay every CSV, including the per-launch medians, nearest-rank p95s and paired changes. To collect new measurements, set `out` to an empty absolute directory. Build the baseline at `f69aab4b` and the other two cases from the current code. Use the corresponding checkout for each invocation of this function.

```sh
run_decision() {
    mkdir -p "$out/$1"
    (
        unset GEN2_DRAFT_REFRESH
        if [ "$1" = updated ]; then export GEN2_DRAFT_REFRESH=1; fi
        GEN2_DRAFT_DECISIONS="$out/$1/$2.csv" \
            cargo test --offline --locked --release --lib -- --ignored --exact \
            planning::report::resident_tests::resident_decision_cost --test-threads=1
    )
}
```

Call `run_decision before 1`, `run_decision retained 1` and `run_decision updated 1`. Start run 2 with retained and run 3 with updated, rotating the other two cases in order. Finally run `python3 -B benches/draft_decisions.py "$out"`.
