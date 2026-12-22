use gen2::{
    Runtime,
    model::RequestCapabilities,
    planning::{Costs, LocalVariant, Power, RouteEstimate, RouteSnapshot},
};
use std::{path::PathBuf, time::Duration};

fn offer(id: &str, backend: &str, startup: u64) -> LocalVariant {
    LocalVariant {
        id: id.to_owned(),
        backend: backend.to_owned(),
        required_mb: 1,
        supported: RequestCapabilities::empty(),
        startup: Duration::from_millis(startup),
        warm: Costs {
            first_visible: Duration::from_millis(10),
            per_token: Duration::from_millis(3),
            energy_microjoules: None,
        },
    }
}

#[test]
fn replay_recomputes_rank_without_accessing_a_runtime_or_files() {
    let base = RouteEstimate {
        id: "fast".into(),
        backend: "mlx".into(),
        supported: true,
        resident: false,
        additional_mb: 1024,
        transition: Duration::from_millis(40),
        first_visible: Duration::from_millis(20),
        per_token: Duration::from_millis(1),
        energy_microjoules: Some(120),
    };
    let other = RouteEstimate {
        id: "lean".into(),
        backend: "llamacpp".into(),
        resident: true,
        additional_mb: 0,
        transition: Duration::ZERO,
        per_token: Duration::from_millis(10),
        energy_microjoules: Some(40),
        ..base.clone()
    };
    let snapshot = RouteSnapshot {
        version: 1,
        available_mb: 2048,
        saving: false,
        expected_tokens: 2,
        candidates: vec![base, other],
    };
    let bytes = serde_json::to_vec(&snapshot).unwrap();
    let mut replay: RouteSnapshot = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(replay.ranked()[0].id, "lean");
    replay.expected_tokens = 100;
    assert_eq!(replay.ranked()[0].id, "fast");
    replay.saving = true;
    assert_eq!(replay.ranked()[0].id, "lean");
    replay.saving = false;
    replay.available_mb = 100;
    assert_eq!(replay.ranked().len(), 1);
    replay.candidates[1].supported = false;
    assert!(replay.ranked().is_empty());
    replay.version = 99;
    assert!(replay.ranked().is_empty());
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and optionally GEN2_MLX_MODEL"]
fn explain_load_generate_and_learn_without_explicit_recording() {
    let local = PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let runtime = Runtime::new().unwrap();
    let mut router = runtime.local_router();
    assert!(router.register(&local, offer("wrong", "mlx", 0)).is_err());
    router
        .register(&local, offer("gguf", "llamacpp", 10))
        .unwrap();
    if let Some(path) = std::env::var_os("GEN2_MLX_MODEL") {
        router
            .register(PathBuf::from(path), offer("mlx", "mlx", 1000))
            .unwrap();
    }
    let preview = router
        .explain(RequestCapabilities::empty(), 8, Power::Balanced)
        .unwrap();
    assert_eq!(preview.ranked()[0].id, "gguf");
    assert!(runtime.residency().resident().is_empty());
    let reply = router
        .generate(
            "Write three sentences about music. /no_think",
            8,
            24,
            Power::Balanced,
        )
        .unwrap();
    assert_eq!(reply.selected, "gguf");
    assert!(reply.setup > Duration::ZERO && reply.response.usage().completion_tokens > 0);
    eprintln!(
        "startup {:?}, wall {:?}, energy per generated token {:?} microjoules",
        reply.setup,
        reply.elapsed,
        reply.microjoules_per_token()
    );
    let second = router
        .explain(RequestCapabilities::empty(), 8, Power::Balanced)
        .unwrap();
    let entry = second.candidates.iter().find(|v| v.id == "gguf").unwrap();
    assert!(entry.resident);
    assert_eq!(entry.transition, Duration::ZERO);
    assert_eq!(entry.additional_mb, 0);
    // Never transfer first-run pipeline compilation to the warm estimate.
    assert_eq!(entry.first_visible, Duration::from_millis(10));
    let second = router
        .generate("Name two birds. /no_think", 8, 16, Power::Balanced)
        .unwrap();
    assert_eq!(second.setup, Duration::ZERO);
    assert!(second.response.usage().completion_tokens > 0);
}

#[cfg(feature = "backend-mlx")]
#[test]
#[ignore = "requires a GGUF and an MLX model"]
fn mlx_wins_a_cold_cross_engine_choice() {
    let runtime = Runtime::new().unwrap();
    let mut routes = runtime.local_router();
    routes
        .register(
            std::env::var_os("PIO_TEST_MODEL").unwrap(),
            offer("gguf", "llamacpp", 2000),
        )
        .unwrap();
    routes
        .register(
            std::env::var_os("GEN2_MLX_MODEL").unwrap(),
            offer("mlx", "mlx", 10),
        )
        .unwrap();
    let reply = routes
        .generate("Name three fruits. /no_think", 12, 32, Power::Balanced)
        .unwrap();
    assert_eq!(reply.snapshot.ranked().len(), 2);
    assert_eq!(reply.selected, "mlx");
    assert!(reply.failed_loads.is_empty());
    assert!(reply.response.usage().completion_tokens > 0);
    eprintln!("MLX startup {:?}, wall {:?}", reply.setup, reply.elapsed);
}

#[test]
#[ignore = "sustained real-device workload, requires PIO_TEST_MODEL"]
fn sustained_device_policy() {
    use gen2::planning::Thermal;
    use std::time::Instant;
    let runtime = Runtime::new().unwrap();
    let _monitor = runtime.monitor_device(true).unwrap();
    let mut routes = runtime.local_router();
    routes
        .register(
            std::env::var_os("PIO_TEST_MODEL").unwrap(),
            offer("local", "llamacpp", 200),
        )
        .unwrap();
    let seconds = std::env::var("GEN2_SUSTAINED_SECONDS")
        .unwrap_or_else(|_| "180".to_owned())
        .parse::<u64>()
        .unwrap();
    let start = Instant::now();
    let mut count = 0u64;
    let mut tokens = 0u64;
    let mut next = 0;
    while start.elapsed().as_secs() < seconds {
        let sample = runtime.metrics().unwrap();
        if start.elapsed().as_secs() >= next {
            eprintln!(
                "elapsed={} turns={count} tokens={tokens} host={:?} resident_bytes={:?}",
                start.elapsed().as_secs(),
                sample.host,
                sample.memory.resident_bytes
            );
            next += 10;
        }
        if sample.device.thermal >= Some(Thermal::Serious) || !sample.host.allows_local_start() {
            assert!(
                !runtime.host_state().allows_background()
                    || sample.device.thermal >= Some(Thermal::Serious)
            );
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }
        let reply = routes
            .generate(
                "List the numbers one through one hundred. /no_think",
                32,
                32,
                Power::Balanced,
            )
            .unwrap();
        tokens += u64::from(reply.response.usage().completion_tokens);
        count += 1;
    }
    eprintln!(
        "elapsed={} turns={count} tokens={tokens}",
        start.elapsed().as_secs()
    );
    assert!(count > 1 && tokens > 0);
    routes.evict("local").unwrap();
    assert_eq!(runtime.metrics().unwrap().admission.total_mb, Some(0));
}
