# gen2-llama-cpp-sys-2

Native llama.cpp bindings for Gen2. This fork of llama-cpp-sys-2 0.1.156
builds the source included in the package. It requires a C++ toolchain,
CMake and libclang. Use the matching `gen2-llama-cpp-2` wrapper. Cargo
permits only one provider of the native `llama` library per dependency graph.
