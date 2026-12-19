//! Process-wide lifetimes of Gen2 owners, enabled by `resource-audit`.
//! Take snapshots at quiescent boundaries in an isolated test process.
//! Counts describe Rust owners, including wrappers for loaded llama.cpp
//! models and ready contexts. They cannot detect backend-internal leaks.

use parking_lot::Mutex;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Counts {
    pub created: u64,
    pub released: u64,
}

static OWNERS: Mutex<BTreeMap<&'static str, Counts>> = Mutex::new(BTreeMap::new());

/// Cumulative counts since process start. Unobserved owner types are absent.
pub fn snapshot() -> BTreeMap<&'static str, Counts> {
    OWNERS.lock().clone()
}

#[derive(Debug)]
pub(crate) struct Owner(&'static str);

impl Owner {
    pub(crate) fn new(kind: &'static str) -> Self {
        OWNERS.lock().entry(kind).or_default().created += 1;
        Self(kind)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        OWNERS.lock().get_mut(self.0).unwrap().released += 1;
    }
}
