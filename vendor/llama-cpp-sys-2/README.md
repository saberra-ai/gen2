# gen2-llama-cpp-sys-2

Native llama.cpp bindings for Gen2. This fork of llama-cpp-sys-2 0.1.156
builds the source included in the package. It requires a C++ toolchain,
CMake and libclang. Use the matching `gen2-llama-cpp-2` wrapper. Cargo
permits only one provider of the native `llama` library per dependency graph.

## Apple builds

With CMake 3.19 or newer, [apple.cmake](apple.cmake) derives selected
sources in the build directory. The pinned checkout stays unchanged. Review
the replacements when updating llama.cpp. A missing source fragment fails
configuration. Older CMake versions retain the upstream implementations.

Embedded Metal builds register devices at startup and compile the shared
kernel library on first use. External metallibs keep the upstream discovery
path because their contents can change device capabilities.

On Apple silicon macOS, release builds automatically embed precompiled
Metal shaders when CMake 3.19+ and compatible Xcode Metal tools are
available. This adds about 20 MiB in the measured release build. Gen2
loads the library on macOS 14+ when BF16 is enabled and Metal tensor
kernels are disabled. Other devices and failed binary loads use the
embedded sources. Set `GEN2_PRECOMPILE_METAL=0` to save space or
`GEN2_PRECOMPILE_METAL=1` to require a Metal 3.1 compiler and linker.
Unpinned native package consumers use the variant in the archive.

On macOS, [macos-vocab.h](macos-vocab.h) uses private anonymous mappings
for allocations of at least 2 MiB in GGUF string arrays and llama.cpp token
and piece tables. Releasing the vector returns its mapping to the OS.
Smaller vectors use the standard allocator. The two vocabulary indexes for
token IDs and BPE merge ranks share a separate set of mapped blocks. Each
block holds at least 2 MiB. The indexes reserve buckets and insert nodes
during loading. Erasing a node does not return space to the block. Destroying
the vocabulary releases all blocks after both maps destroy their elements.

Individual string payloads and the host allocator are unchanged. GGUF
transfers the string array from the reader into the metadata record. The
underlying model file keeps its existing mapping policy.

When Clang builds the macOS CPU backend with repacking enabled, the
CMake hook also generates `gen2-repack.cpp`. It inlines the Q4_K and Q6_K
eight-row packing helpers at their fixed four- and eight-byte call sites.
The upstream packing algorithm, dispatch and tensor layouts stay unchanged.
This optimization affects CPU weights at load time.

On Apple silicon the same hook derives `gen2-arm-repack.cpp`. The Q6_K
8×4 and 8×8 prompt kernels round each product before adding it, matching
the single-row kernel. Q4_K 8×8 now accumulates integer dot products over
one superblock and applies the scale after the bias correction in both
paths. These changes keep [tested prompt partitions](../../benches/results/embedded/README.md#arm-prompt-batch-parity)
consistent within each build. Gen2 keeps snapshot and calibration keys
separate for I8MM (8×8), DOTPROD without I8MM (8×4) and builds without
either extension. Recheck approved outputs when upgrading, particularly
on builds with I8MM.

Local macOS exports require deferred embedded Metal, mapped vocabulary
storage, fixed-width CPU repacking and the ARM arithmetic changes.
Regenerate packages when these build inputs change.
