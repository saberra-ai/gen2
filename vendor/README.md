# llama.cpp dependency pin

The two binding packages are copied from crates.io 0.1.156. See
`../THIRD_PARTY_NOTICES` and `LICENSE-MIT.llama-cpp-rs` for attribution.
The native source is an unmodified Git submodule at
`8642541b255bfb5dc39cd351a178be09013a55d6`.

Local binding changes: dependency paths; DFlash2 initialization; target/draft
destruction order; common_batch, common_json and MTMD helper API adaptation;
linking the native vendor-hash archive required by MTMD.

Initialize with `git submodule update --init --recursive`. See
`../docs/plans/dflash2-inprocess.md` for configuration and qualification.
This is a workspace-native experiment. Cargo registry publication must not
silently substitute the unpatched 0.1.156 packages for these path dependencies.

See [local native packages and external consumers](../tools/package/README.md).
