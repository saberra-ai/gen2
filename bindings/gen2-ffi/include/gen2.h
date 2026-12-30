#ifndef GEN2_V1_H
#define GEN2_V1_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Each handle owns an independent mutable session.
 * Calls on different handles can run concurrently. Calls on one handle
 * serialize except while wait sleeps. Assign one consumer per handle. Another thread
 * may cancel or close. Use cancel_invocation for delayed cancellation.
 * No callbacks. Keep the library loaded until all calls return.
 *
 * Strings are NUL-terminated UTF-8, borrowed for one call. Supply exclusive
 * writable storage of cap bytes, or NULL with cap zero for a size query.
 * value gives the required bytes including NUL on SHORT and output success.
 * SHORT writes nothing and preserves the event. No library pointers escape.
 */
typedef struct { int32_t code; uint64_t value; } gen2_result;
enum {
    GEN2_OK = 0, GEN2_PENDING = 1, GEN2_EVENT = 2, GEN2_DONE = 3,
    GEN2_SHORT = 4, GEN2_IDLE = 5, GEN2_BUSY = 6,
    GEN2_INVALID = -1, GEN2_STALE = -2, GEN2_ERROR = -3,
    GEN2_PANIC = -4, GEN2_RESOURCE = -5
};
uint32_t gen2_abi_version(void);
/* Resolve features dynamically on older v1 libraries. When present, check
 * schema_version == 1 before opening and test bits before resolving optional
 * symbols. Ignore unknown bits. Without features, probe legacy symbols only. */
enum {
    GEN2_FEATURE_WAIT = 1 << 0, GEN2_FEATURE_NEW_SESSION = 1 << 1,
    GEN2_FEATURE_GREEDY = 1 << 2, GEN2_FEATURE_PREPARE_MESSAGE = 1 << 3,
    GEN2_FEATURE_PREPARE_OPENING = 1 << 4, GEN2_FEATURE_INVOCATION = 1 << 5,
    GEN2_FEATURE_ERROR_DETAILS = 1 << 6, GEN2_FEATURE_PROMPT_LOOKUP = 1 << 7,
    GEN2_FEATURE_MEDIA = 1 << 8, GEN2_FEATURE_CLOUD = 1 << 9
};
uint64_t gen2_v1_features(void);
/* Optional CLOUD extension. Connect returns a loaded remote handle. Local handles accept only
 * standalone prompts with explicit allow_prompt_on_capacity. Both arguments are JSON, see
 * docs/cloud.md. Use poll/wait/cancel/close as for local sessions. */
gen2_result gen2_v1_connect(const char *config);
gen2_result gen2_v1_start_cloud(uint64_t handle, const char *request, uint32_t tokens);
uint32_t gen2_v1_schema_version(void);
/* Open returns the handle in value. Open, explain, load and close can
 * block. Explain returns planner JSON. Load uses that frozen selection. */
gen2_result gen2_v1_open(const char *gguf, uint64_t budget_mb, uint32_t context);
/* Trusted local catalog JSON, borrowed for this call. See README.md for
 * the schema and opt-in retry rules. Opening can hash approved files. */
/* GEN2_FEATURE_MEDIA. Both files are local and charged to the same budget. */
gen2_result gen2_v1_open_projector(const char *gguf, const char *projector, uint64_t budget_mb, uint32_t context);
/* Mode 0 answers a prompt with optional local image and/or mono 16 kHz PCM.
 * Mode 1 transcribes PCM alone. Mode 2 synthesizes prompt text alone.
 * Pass NULL for unused fields and 0 for absent PCM. Supply 320 to 3072000
 * aligned finite float samples in [-1,1]. All input is copied during the call.
 * Poll as usual. Speech events carry speech (float array) and sample_rate. */
enum { GEN2_MEDIA_ANSWER = 0, GEN2_MEDIA_TRANSCRIBE = 1, GEN2_MEDIA_SPEAK = 2 };
gen2_result gen2_v1_start_media(uint64_t handle, const char *prompt, const char *image,
                                const float *pcm, size_t samples, uint32_t mode, uint32_t tokens);
gen2_result gen2_v1_open_catalog(const char *json, uint64_t budget_mb, uint32_t context);
gen2_result gen2_v1_explain(uint64_t handle, char *out, size_t cap);
gen2_result gen2_v1_load(uint64_t handle);
/* OK returns a new handle with empty history on the same loaded model.
 * IDLE before load. Host signals, budget and load report are shared.
 * Close each handle independently, in any order. */
gen2_result gen2_v1_new_session(uint64_t handle);
/* Latest load attempt as JSON, including failures. IDLE before load.
 * A retry replaces it. Loading an already loaded model preserves it. */
gen2_result gen2_v1_load_report(uint64_t handle, char *out, size_t cap);
/* Submit a full current observation. Boolean fields accept 0 or 1.
 * UNKNOWN clears a reading. Elevated memory pressure can remain in
 * effect for five seconds during recovery. A BUSY result means the
 * observation was not applied. Retry with the current state. */
enum { GEN2_MEMORY_UNKNOWN, GEN2_MEMORY_NORMAL, GEN2_MEMORY_CONSTRAINED,
       GEN2_MEMORY_SEVERE, GEN2_MEMORY_EMERGENCY };
enum { GEN2_THERMAL_UNKNOWN, GEN2_THERMAL_NOMINAL, GEN2_THERMAL_FAIR,
       GEN2_THERMAL_SERIOUS, GEN2_THERMAL_CRITICAL };
typedef struct {
    uint32_t memory, thermal, power_saving, foreground, paused;
} gen2_host_signals;
gen2_result gen2_v1_signals(uint64_t handle, gen2_host_signals sample);
/* Content-free JSON for the most recently started turn. PENDING until
 * drained. IDLE if no report is available. Reads do not consume it. */
gen2_result gen2_v1_report(uint64_t handle, char *out, size_t cap);
/* Same availability as report. Returns the full execution analysis.
 * SHORT pins this snapshot until a successful read, next start or close.
 * Later reads may include newly available controller timings. */
gen2_result gen2_v1_explain_analyze(uint64_t handle, char *out, size_t cap);
/* Queue one authorized complete message on an idle conversation. No
 * sampling or history change. OK accepts a hint, BUSY means a hint or
 * turn is already active. IDLE before load. Start can proceed immediately
 * and takes the hint on success. Submit the actual prompt even if edited.
 * Preparation returns content-free JSON, PENDING or IDLE. Withdraw
 * discards the hint and returns IDLE if there is none. */
gen2_result gen2_v1_prepare_message(uint64_t handle, const char *prompt);
/* Prepare only the next user turn's template opening before input is
 * known. Shares the one hint slot, receipt and withdrawal operation. */
gen2_result gen2_v1_prepare_opening(uint64_t handle);
gen2_result gen2_v1_preparation(uint64_t handle, char *out, size_t cap);
gen2_result gen2_v1_withdraw(uint64_t handle);
/* Start returns after worker setup. On success value is 1 if a hint was
 * handed to the turn, otherwise 0. Only the report establishes reuse.
 * Poll never waits for inference.
 * EVENT carries {"text":"..."}. DONE carries {"finish":"..."}.
 * Drain until DONE or negative failure before starting another turn.
 * IDLE means no turn, or start before load. Cancel requests a cooperative
 * stop. Already queued text remains available. Completion can win the race. */
gen2_result gen2_v1_start(uint64_t handle, const char *prompt, uint32_t tokens);
/* Greedy for this turn only. Zero disables lookup. A positive soft block
 * budget in microseconds requires the llama-prompt-lookup build feature. */
gen2_result gen2_v1_start_greedy(uint64_t handle, const char *prompt, uint32_t tokens,
                                  uint32_t lookup_block_us);
gen2_result gen2_v1_poll(uint64_t handle, char *out, size_t cap);
/* Optional v1 extension. Wait off the UI thread without consuming an event.
 * OK means retry poll (including for worker failure), PENDING means timeout.
 * Zero checks immediately. IDLE means no active turn, STALE a closed handle.
 * Cancel and close remain available during wait. */
gen2_result gen2_v1_wait(uint64_t handle, uint32_t timeout_ms);
/* Legacy cancel targets the current turn. Synchronize it with subsequent starts. */
gen2_result gen2_v1_cancel(uint64_t handle);
/* GEN2_FEATURE_INVOCATION. After either start, the sole consumer can capture
 * the nonzero token in value before polling. Pass this token to a canceller.
 * IDLE means no active turn or token mismatch. STALE means a closed handle. */
gen2_result gen2_v1_invocation(uint64_t handle);
gen2_result gen2_v1_cancel_invocation(uint64_t handle, uint64_t token);
/* Close invalidates the handle, requests cancellation and joins the worker. */
gen2_result gen2_v1_close(uint64_t handle);
/* Last negative status message on the calling thread. */
gen2_result gen2_v1_error(char *out, size_t cap);
/* GEN2_FEATURE_ERROR_DETAILS. Last negative status on this thread as JSON
 * with version, status, failure_kind, nullable failure_code and reasons.
 * IDLE before the first error. Neither error reader consumes the record. */
gen2_result gen2_v1_error_details(char *out, size_t cap);
#ifdef __cplusplus
}
#endif
#endif
