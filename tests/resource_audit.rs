#![cfg(feature = "resource-audit")]

use gen2::{Runtime, advanced::ownership::snapshot};

#[test]
fn only_the_last_runtime_owner_releases_the_runtime() {
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(64)
        .build()
        .unwrap();
    let handle = runtime.clone();
    let reservation = runtime.reserve_working_memory(1).unwrap();
    assert!(runtime.reserve_working_memory(64).is_err());
    drop(runtime);
    drop(handle);
    let held = snapshot();
    for name in ["runtimes", "reservations"] {
        assert_eq!(held[name].created, 1);
        assert_eq!(held[name].released, 0);
    }
    drop(reservation);
    for counts in snapshot().values() {
        assert_eq!(counts.created, counts.released);
    }
}
