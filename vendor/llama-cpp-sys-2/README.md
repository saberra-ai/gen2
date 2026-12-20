# gen2-llama-cpp-sys-2

Native llama.cpp bindings for Gen2. This fork of llama-cpp-sys-2 0.1.156
builds the source included in the package. It requires a C++ toolchain,
CMake and libclang. Use the matching `gen2-llama-cpp-2` wrapper. Cargo
permits only one provider of the native `llama` library per dependency graph.

## Apple builds

With embedded Metal and CMake 3.19 or newer, Gen2 registers devices at
startup and compiles the shared kernel library when the first Metal context
needs it. The build derives one Objective-C source in CMake's output tree
from the pinned revision. The source checkout stays unchanged. Review
`lazy-metal.cmake` against device initialization, context retry and teardown
when changing that revision. A mismatched source fragment fails configuration.

Older CMake versions retain eager registration. External metallibs also keep
the upstream discovery path because their contents can change device
capabilities. Local native exports require the embedded, deferred build.
