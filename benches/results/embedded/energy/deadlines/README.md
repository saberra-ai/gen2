# Choosing a model for a completion target

The same validated extraction can run on either approved model. The host in this experiment prefers Llama 3.2 3B Instruct when both models meet the target. A shorter target lets the planner choose Qwen3 0.6B when Llama's measured p95 is too high. Both models use Q4_K_M weights, four CPU threads and an already loaded handle.

The distinction between a forecast and a deadline matters. With one copy-prompt profile Llama had a 523 ms training p95. Gen2 therefore kept Llama for the 600 ms target. On the packing-list task only six of the next 30 requests met that target. The next experiment kept the 600 ms and 1,500 ms targets and used a separate profile for the packing-list template.

## Results

Each row uses two targets on the same 30 products. The first model indicates which arm ran first at the start of training. Training p95 is the time the planner compared, in milliseconds. The final columns measure the application from planning through validation. The numerator counts completions at or below the target.

| Training format | First model | Llama p95 | Qwen p95 | Target | Selected | Caller p95 | On time |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| [Copy](llama-first.json) | Llama | 638.112 | 115.123 | 1,500 | [Llama](requests-llama.json) | 824.835 | 30/30 |
| [Copy](llama-first.json) | Llama | 638.112 | 115.123 | 600 | [Qwen](requests-llama.json) | 127.167 | 30/30 |
| [Copy](qwen-first.json) | Qwen | 522.867 | 110.523 | 1,500 | [Llama](requests-qwen.json) | 730.487 | 30/30 |
| [Copy](qwen-first.json) | Qwen | 522.867 | 110.523 | 600 | [Llama](requests-qwen.json) | 712.052 | 6/30 |
| [Packing list](packing/qwen-first.json) | Qwen | 764.147 | 135.984 | 1,500 | [Llama](packing/requests-qwen.json) | 865.209 | 30/30 |
| [Packing list](packing/qwen-first.json) | Qwen | 764.147 | 135.984 | 600 | [Qwen](packing/requests-qwen.json) | 168.331 | 30/30 |
| [Packing list](packing/llama-first.json) | Llama | 666.539 | 121.206 | 1,500 | [Llama](packing/requests-llama.json) | 730.742 | 30/30 |
| [Packing list](packing/llama-first.json) | Llama | 666.539 | 121.206 | 600 | [Qwen](packing/requests-llama.json) | 133.943 | 30/30 |

All 240 answers matched the required JSON and the product in the prompt. At 600 ms, the two copy profiles met the target on 36 of 60 requests. The two matched profiles met it on 60 of 60.

The schema required a string field named `value` from a ten-item list. It permitted other fields. Of the 150 Llama answers, 30 contained only the requested value, 105 added `count` and 15 added `quantity`. All 90 Qwen answers contained only the value. Each extra field contained the count 3 given in the prompt. The replay independently validates the generated JSON against the schema and checks the exact product. A one-field contract would accept 120 of these 240 responses.

The planner uses the complete p95 of 60 successes per configuration, with setup, queueing, first text, remaining generation and validation. Each recorded arm includes a resident commit. Application timings also include planning, handle lookup, preparation and the host's answer check. The two clocks differ. The four routing launches used the same 30 items, so the matched-template runs are follow-up measurements on a known test set.

## What the experiment controls

1. Each training process verified the pinned files, loaded both CPU models and screened ten examples per model. Both scored 100 out of 100. In the raw training archives, equal quality makes Qwen the static choice. The calibration review in those archives compares Qwen against Llama.
2. Each training process collected 60 pairs. It alternated which model ran first and recorded time, energy and memory. Ten receipt pairs stayed out of training. The [collector](../../../../../tests/calibration_matrix/energy.rs) and [replay](../../../../../tests/calibration_matrix/deadlines.rs) use distinct workload fingerprints for copy and packing-list training. The copy experiment deliberately transfers its profile to another input format to test a bad workload assumption. The app supplies the workload label. Gen2 cannot infer a template change inside the host's prompt.
3. A fresh process restored the training table and verified both resident keys. Its synthetic application policy assigned scores of 90 to Llama and 89 to Qwen with a floor of 80. These numbers exercise a preference. The accuracy screen found no difference. For this policy the control is Llama. Qwen must qualify against it in both 30-pair windows on latency and process energy. Neither the scores nor either time target change between formats.
4. Each request used `completion_target` before `calibrate_verified_pair`, a fresh session, a ten-choice JSON schema, greedy decoding, reasoning off, ten expected output tokens and a generation limit of 64. Order alternated across prompts and reversed across process pairs. The test compared the plan with the loaded model ID and the estimates retained by EXPLAIN ANALYZE. It required a natural stop and the exact product. The replay checks the stored JSON independently.
5. The host was a shared 64 GiB Apple M4 Pro on macOS 26.3 with three concurrent CPU reliability runs. All processes used release builds with rustc 1.98.0. The copy runs preceded an internal ranking cleanup and the addition of the separate packing-list profile. The final code replays both sets. These measurements cannot qualify other hosts, general extraction accuracy or a hard deadline.

## Limit the output fields

For an app that only needs the product, [deny unknown fields](../../../../../docs/embedded-runtime.md#limit-the-fields-in-a-structured-reply) in the response type. On the same resident Llama model, each 30-request run generated 295 tokens with the closed schema and 459 with the open schema. Closing the object saved about 36% of the output tokens. It improved p95 by 138 ms and 129 ms. The remaining wait still exceeded 600 ms at p95.

| First schema in launch | Schema | Exactly one field | Median ms | p95 ms | At most 600 ms | Mean process J |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Open](schema-open.json) | Open | 6/30 | 721.755 | 800.364 | 3/30 | 14.53 |
| Open | Closed | 30/30 | 606.842 | 662.126 | 11/30 | 12.54 |
| [Closed](schema-closed.json) | Open | 6/30 | 730.634 | 786.219 | 3/30 | 14.06 |
| Closed | Closed | 30/30 | 615.528 | 656.975 | 11/30 | 12.19 |

In each launch the closed schema finished faster on 28 of 30 inputs. Median paired savings were 109.8 and 112.9 ms. The order alternated within each launch. Both arms received one unscored warmup before measurement. Every answer passed its own schema and returned the exact product.

The comparison used the same 30 packing lists, ten allowed values per group, greedy sampling, reasoning off, a 64-token limit and fresh sessions. The app built the schemas and loaded the model before timing. The clock includes turn preparation, generation, validation and checking the product. It excludes catalog selection and model loading. Energy counts come from the macOS process meter. Model selection and the schema comparison are separate experiments. These savings depend on which extra fields a model would otherwise emit.

## Reproduce

Set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the pinned Qwen and Llama GGUFs respectively. The collector opens new files exclusively. Set `out` to a fresh output directory. Use the same Apple silicon machine for each capture and its matching request run.

```sh
set -eu
mkdir -p "$out/packing"
for mode in copy packing; do
    if [ "$mode" = copy ]; then
        collect=paired_process_energy
        dir="$out"
        set -- llama qwen
    else
        collect=paired_packing_energy
        dir="$out/packing"
        set -- qwen llama
    fi
    for id in "$@"; do
        profile="$dir/$id-first.json"
        GEN2_ENERGY_FIRST="$id" GEN2_ENERGY_OUTPUT="$profile" \
          cargo test --release --locked --offline --features validation \
          --test calibration_matrix "$collect" -- --ignored --test-threads=1
        GEN2_PLACEMENT_SOURCE="$profile" GEN2_ENERGY_OUTPUT="$dir/requests-$id.json" \
          cargo test --release --locked --offline --features validation \
          --test calibration_matrix execute_completion_targets -- --ignored --test-threads=1
    done
done
for first in open closed; do
    GEN2_SCHEMA_FIRST="$first" GEN2_ENERGY_OUTPUT="$out/schema-$first.json" \
      cargo test --release --locked --offline --features validation \
      --test calibration_matrix compare_product_schemas -- --ignored --test-threads=1
done
```

Replay the checked-in training and routing records without the models.

```sh
cargo test --locked --offline --features validation --test calibration_matrix replay_
```
