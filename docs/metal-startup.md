# Prepare Metal on macOS

Gen2 can reuse a Metal binary archive across processes. The archive holds
specialized compute pipelines. Metal still needs the shader library first.
On Apple silicon macOS release builds, Gen2 probes for the Xcode Metal
compiler and linker. If available, the build embeds the compiled library
alongside source for fallback. This avoids runtime source compilation
on supported devices. The measured release library grew by 20.4 MiB.
[Pin the build mode](../tools/package/README.md#optional-metal-precompilation)
to require precompilation or save binary size. A binary archive and a
precompiled library cover different work. See the [router measurements](plans/matrix-verification.md#metal-library-selection).

## Capture a workload

Run the command below on the target device, as the account that runs the app.
Use a repeatable inference command that loads a model, generates text, and
releases the native context before exit. The script runs it twice. For
example, use the [LFM3 test executable](startup-tracing.md#run-the-probe)
and fixture directory.

```sh
export GEN2_METAL_CACHE_DIR="$HOME/Library/Caches/gen2/metal"
tools/package/prepare_metal.sh "$GEN2_METAL_CACHE_DIR" "$BIN" \
    --exact lfm3_text --ignored --nocapture --test-threads=1
```

The script creates a private directory and sets `GEN2_METAL_PREPARE=1`
for the first run. Gen2 saves the archive at context teardown by renaming
a temporary file. Run one installer per directory at a time. A concurrent
installer can replace the other installer's additions.

The second run requires a pipeline hit with Metal's
`MTLPipelineOptionFailOnBinaryArchiveMiss`. A hit proves reuse for that
pipeline. It does not imply that all workloads hit or that launch got faster.

Keep `GEN2_METAL_CACHE_DIR` set in the app to enable read access. Use an
absolute path to a directory owned by the app user with mode 0700. Leave
`GEN2_METAL_PREPARE` unset. Gen2 skips the archive by default. The archive key
includes the native revision, build options, GPU registry ID, macOS version,
and Metal capabilities. Metal checks each requested pipeline. Missing
pipelines and unreadable archives fall back to ordinary compilation.
Rerun preparation to rebuild a damaged archive.

## Diagnose a launch

Set `GEN2_METAL_TRACE=1` before launching the app. Read stderr for
`GEN2_METAL library`, `GEN2_METAL archive`, and `GEN2_METAL pipeline`.
Library times cover native library creation. Pipeline times start after
function specialization. Capture times include archive insertion.

On macOS with mapped vocabulary support, set `GEN2_PREFETCH_LAYERS=N`
to request mapped pages for tensors in transformer blocks 0 through N minus
one. Gen2 skips lazy tensors and merges page ranges per file. Set 0 to skip
the initial prefetch hint. Omit the variable for llama.cpp's default policy.
The OS decides which pages to read. The trace reports selected tensor counts.

## Check native behavior

Pass the Apple sys crate build output directory to the test. It compares
eight greedy token IDs against a run with graph reuse disabled, checks
graph reuse and archive hits, then repeats with a damaged archive and
prefetch disabled.

```sh
tools/package/test_metal_archive.sh "$out" "$GEN2_LFM3_FIXTURES/LFM3-1.7B-Q4_K_M.gguf"
```
