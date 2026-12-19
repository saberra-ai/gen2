# A living village in Godot as an optional example

This example illustrates how a game developer could use [Gen2](embedded-inference-roadmap.md#architecture) through an optional Godot adapter. The example has its own milestones and performance targets. Gen2 can ship independently.

The proposed open-source village runs offline. The player can talk to any of 100 residents. Each has a personality, relationships, and a history that survives a save and restart. A single local model serves the village. A live overlay shows how inference affects the game.

**The question to answer** is how many conversations a 16 GB MacBook can sustain at 60 FPS with 4 GB reserved for inference. Publish the measured limit, including the first failing case. Population, queued requests, and actively decoding sessions are different counts.

## What the player experiences

The player tries to buy a sword. A suspicious merchant wants proof that the player returned a missing shipment. A courier remembers the delivery. A rival spreads a conflicting rumor. The player can question either resident, bargain with the merchant, walk away, or return after saving.

1. Give all 100 residents an authored identity, motives, speaking style, home, schedule, and initial relationships. Give the merchant, rival, and courier conflicting incentives. Support free text with every resident.
2. Store world facts separately from NPC beliefs. A gossip event carries its source, recipients, time, and confidence. Only nearby eligible characters receive it. NPCs may lie or repeat a false claim. The game records what each character heard.
3. Have the game select a bounded view of the NPC's beliefs, recent encounters, and current world state. Pass it alongside the player's message. Gen2 manages the conversation history and its inference state. Keep unrelated characters' private histories out of the input.
4. Let dialogue propose a trade, refusal, rumor, or relationship change. Ask for a separate strict command when a state change is needed. Validate it against current inventory, currency, reachability, relationship rules, and player consent. Commit once or explain the refusal in character.
5. Trigger combat during a conversation. Background work should yield. When the player returns, the merchant remembers completed events. A cancelled offer must never transfer an item.

Provide a reproducible scripted route alongside free play. The route drives the same host events, prompts, and validation path as a player. Test world-state assertions independently of the exact phrasing the model chooses.

## Host API

Keep gameplay concepts in the optional `gen2-godot` adapter. Map a character to an opaque session key, its persona to system instructions, and the save slot to a storage namespace. Translate the frame target into deadlines and pressure signals. Use the general `Runtime`, `Session`, and `Turn` APIs through `gen2-ffi`.

This Rust sketch illustrates a proposed adapter for a smaller 2 GiB profile. The village benchmark uses the larger budget defined below.

```rust
let runtime = gen2::Runtime::builder()
	.catalog(approved_local_models)
	.resident_memory_budget_mb(2048)
	.build()?;

let village = VillageAdapter::new(runtime)
	.gpu_budget_percent(15)
	.target_fps(60);

let merchant = village.character("merchant_42")
	.persona("A suspicious medieval merchant")
	.persistent(true)
	.open()?;

let reply = merchant.respond("How much for the sword?").start()?;
```

Configure the save namespace and persistence provider on the host before opening a named session. Return a cancellable request handle immediately. Keep loading, native calls, disk writes, and waits off the render thread. Poll a bounded event queue each frame. Coalesce text deltas if the game falls behind. Reserve delivery capacity for terminal events.

| Host signal | Gen2 decision | Observable evidence |
|---|---|---|
| Player approaches | Consider prewarming the eligible session using idle resources. | Plan reason, time saved, and wasted prewarm work |
| Player speaks | Promote useful preparation, revalidate the current revision, and prioritize the visible reply. | Queue delay and visible first-token time |
| Player walks away | Cancel generation and obsolete preparation. Release the slot. | Cancellation to release and dropped stale events |
| Combat begins | Suspend optional work at a safe boundary or cancel it if suspension is unavailable. | Background compute after the signal and frame recovery |
| GPU load rises | Reduce batch size or defer work. Apply the host's foreground policy if pressure persists. | Effective batch size, measured device time where supported, and missed frames |
| Player returns | Restore valid cached state or rebuild from committed messages. | Reuse reason, restore cost, and history checks |
| Hardware cannot fit the preferred model | Select a smaller approved model meeting the same capability and quality requirements before starting the run. | Rejected alternatives and selected configuration |
| Save or reload | Capture a consistent session revision with the world. Invalidate work from the previous save generation. | Save size, load latency, and no duplicate actions |

Keep the GPU budget advisory unless the backend can measure and enforce it. If device time is measurable, a 15% target means 150 ms of attributed inference GPU time per rolling second. Label estimates and missing data. With shared queues, use frame feedback to throttle work and report the limit of attribution. Never infer a device utilization guarantee from CPU submission time.

### Prewarm without inventing player input

Start by preparing the known prompt prefix. Projected proximity does not reveal the player's next question. For predictable optional work, such as an NPC greeting, allow an unpublished draft keyed by actor, session revision, world revision, and intent. Discard on mismatch, changed permissions, deadline, or pressure. Never publish it or alter a save until the matching event occurs. Compare against prewarming disabled and charge all discarded work.

### Save a world without saving native state

Use one weight allocation, a measured number of active contexts, and a bounded cache. Idle actors retain serializable session state without owning a native context. Only share immutable input prefixes proven identical within an authorized namespace.

Base saved conversations on the existing `Session` serialization in `src/api/session.rs`. Store a format version, world and actor keys, committed history, pending interaction status, and world revision. Keep native handles and KV blobs out of the required save format. A game save must reload with an empty cache.

Fence new commits while capturing a consistent revision, then serialize off-thread. Atomically publish the save after validation. Reject stale worker results using the world generation and request ID. Test a save during generation, a corrupted cache, an interrupted write, a different approved model on restart, two independent saves, and an offline return after several hours.

### Validate commands before changing world state

Define a small typed command set, starting with `OfferTrade`, `ShareRumor`, and `NoAction`. Bind eligible item and recipient IDs through `RequestSchema<T>` on the qualified strict text backend. Use `full_context()` and an explicit output reservation. Keep strict command generation separate from warm dialogue and speculation. Measure its extra latency and scratch memory.

Only accept a completed, validated command. Resolve prices with integer arithmetic and verify that the proposal is still legal at the current world revision. Have the host supply the transaction ID and deduplicate it across retries and reloads. A text promise has no authority. Test invented IDs, negative prices, insufficient funds, conflicting offers, cancellation, duplicate delivery, and replay after loading a save.

## Build sequence

| Increment | Depends on the [core roadmap](embedded-inference-roadmap.md#delivery-order) | Demonstration and exit test |
|---|---|---|
| V0. Establish the control | M0 | Build the village, deterministic route, and overlay with inference disabled. Confirm the renderer alone meets the frame target. Record a replay trace for the adapter tests. |
| V1. Talk to the merchant | M0, M1, first M7 C ABI slice | Connect one real model. Verify streaming, cancellation, strict trade validation, report retrieval, and plugin shutdown. |
| V2. Populate the village | M2, M4 | Spawn 100 distinct residents on one loaded model. Verify gossip boundaries, relationships, save and restore, and refusal on an incompatible catalog. |
| V3. Protect frame time | M3, M5 | Send movement, departure, combat, and pressure events. Compare unthrottled, fixed, and adaptive runs. Measure the first missed deadline and its cause. |
| V4. Publish the limit | M6, M7 host packaging | Run the capacity sweep, repeat with 500 logical actors, and release the project, fixtures, and results. |

Estimate each increment after V0 establishes rendering headroom and V1 measures the real binding cost. Keep the replay, scene assets, and engine dependencies with the example.

## Measurement protocol

### Freeze the reference machine and workload

Use a 16 GB MacBook. Record exact chip, OS, power source, thermal state, screen refresh, rendering settings, resolution, Godot build, runtime and native revisions, and artifact digest. Fix the camera path, event timing, random seed, history length distribution, and generated-token limits. Disable network access during measured runs.

Interpret the 4 GB headline budget conservatively as 4,000,000,000 bytes. With the current whole-MiB setter, use 3814 MiB. Count weights, contexts, KV, native scratch, queues, resident session data, and transient copies. Report measured process footprint and the renderer-only baseline alongside managed charges. Never add overlapping unified memory measurements together. Publish a separate 4096 MiB run if comparing a 4 GiB configuration.

Choose one approved model that fits with the required command support. Pin it for the concurrency sweep, including every control with inference enabled. Log actual model loads and resident model identities. Do not improve a failing result by silently reducing output length, switching weights, or dropping work.

### Measure capacity under a frame deadline

1. Run the same route with rendering only, then with idle model residency, fixed inference settings, and adaptive inference. Alternate run order. Include cold entry, warm return, conversation bursts, combat, save, and reload.
2. With 100 residents, request 1, 2, 4, 8, and progressively more simultaneous interactions until the first failure or the population limit. Keep the offered load steady by replacing finished jobs. Include one player-visible conversation and scripted nearby NPC conversations. Track submitted, queued, active, and completed work separately.
3. Test every intermediate count around the boundary. Repeat each level three times for ten minutes after warmup. Repeat the highest passing count for one hour to expose thermal drift. If no level qualifies, publish that outcome and the limiting metric.
4. Repeat the same test with 500 logical actors and the same visible scene complexity. Separately test rendering a denser crowd. Report the incremental bytes per idle actor and the time to reopen an evicted session.
5. Compare the planner's prediction with actual frame pressure, latency, and resource use. Replay with prewarming off. Record how often an advertised improvement helps a player interaction.

Use these proposed pass criteria for the first sweep. Publish the criteria before running it. Keep these gameplay limits separate from the single-session Gen2 1.0 targets.

| Signal | Proposed qualification |
|---|---|
| Frame pacing | Target 60 FPS. Measure CPU and GPU frame work against 16.67 ms. Require p95 frame work within that budget and at most one percentage point more missed presentations than the renderer-only control. Report p99, worst frame, and stalls over 33.3 ms. |
| Dialogue | Target p95 first visible text below 500 ms under load and at least 10 visible tokens per second per active speaker. Count a queued dialogue's wait from submission. Report command latency separately. |
| Stability | Require no sustained queue growth, no rejected required conversations, no duplicated game effects, and zero managed budget violations. Every uncancelled interaction must finish. |
| State | Require correct save and restore, isolated private histories, and exactly one shared set of model weights during the measured route. |

Report the highest offered concurrency passing every repeat, the observed number decoding at once, and the first failed constraint. A large waiting queue does not establish simultaneous generation capacity.

### Make performance visible

Display current and p95 frame time, missed frames, inference memory against budget, model and backend, queued and decoding sessions, visible latency, tokens per second, and cancellations. Include a compact last-decision view, such as "Greeting deferred because the last three frames exceeded budget." Link it to the recorded plan ID. Measure overlay overhead with the same route.

## Open-source deliverables

Release the Godot project, original or redistributable assets, NPC definitions, binding source, save schema, scripted route, benchmark runner, report format, and build instructions. Include an offline setup guide and an artifact manifest with license and integrity information. Only bundle weights with redistribution rights. Verify a clean checkout on a second machine and publish raw measurements, failed cases, and an example plan alongside the demo.
