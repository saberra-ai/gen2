# llama.cpp dependency pin

The two binding packages fork llama-cpp-rs 0.1.156. See
`../THIRD_PARTY_NOTICES` and `LICENSE-MIT.llama-cpp-rs` for attribution.
The native source is an unmodified Git submodule at v1.2.0, commit
`7b923e60af99239b876f33c192b736623ab573cf`.

Local binding changes: dependency paths; DFlash2 initialization; target/draft
destruction order; common_batch, common_json and MTMD helper API adaptation;
state, vocabulary and model entry points for llama.cpp 1.2.0. MTMD links
the vendor-hash and vendor-wuffs archives.

Initialize with `git submodule update --init --recursive`. See
`../docs/plans/dflash2-inprocess.md` for configuration and qualification.
The package names are `gen2-llama-cpp-2` and `gen2-llama-cpp-sys-2`.
The runtime aliases them to preserve Rust imports. Change the submodule,
`llama-cpp-sys-2/native-revision`, both package versions and all exact
requirements together. Rebuild the benchmark reference and rerun the
[parity measurements](../benches/results/README.md) on a native update.

See [local native packages and external consumers](../tools/package/README.md).
