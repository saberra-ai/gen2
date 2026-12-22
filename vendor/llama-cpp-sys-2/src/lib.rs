//! See [llama-cpp-2](https://crates.io/crates/llama-cpp-2) for a documented and safe API.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(unpredictable_function_pointer_comparisons)]
// This crate contains only bindgen output. Its Linux bitfield helpers
// inherit pointer arithmetic and documentation from the generator.
#![allow(
    clippy::manual_div_ceil,
    clippy::missing_safety_doc,
    clippy::ptr_offset_with_cast
)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
