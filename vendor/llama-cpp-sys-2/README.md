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

On macOS, [macos-vocab.h](macos-vocab.h) uses private anonymous mappings
for allocations of at least 2 MiB in GGUF string arrays and llama.cpp token
and piece tables. Releasing the vector returns its mapping to the OS.
Smaller allocations use the standard allocator. Individual string payloads
and the host allocator are unchanged. GGUF transfers the string array from
the reader into the metadata record. The underlying model file keeps its
existing mapping policy.

Local macOS exports require both deferred embedded Metal and the mapped
vocabulary build. Regenerate packages after updating either build input.
