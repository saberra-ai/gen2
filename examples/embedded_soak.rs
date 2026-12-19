use gen2::{Runtime, Session, event::Event, model::ThinkingMode, output::FinishReason};
use serde_json::json;
use std::{
    process::Command,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn host() -> Result<(u64, u64, usize, usize)> {
    let pid = std::process::id().to_string();
    let ps = |args: &[&str]| -> Result<String> {
        let output = Command::new("ps").args(args).arg(&pid).output()?;
        if !output.status.success() {
            return Err("ps failed".into());
        }
        Ok(String::from_utf8(output.stdout)?)
    };
    let rss = ps(&["-o", "rss=", "-p"])?.trim().parse()?;
    let threads = if cfg!(target_os = "macos") {
        ps(&["-M", "-p"])?.lines().count().saturating_sub(1)
    } else {
        std::fs::read_dir("/proc/self/task")?.count()
    };
    let descriptors = std::fs::read_dir("/dev/fd")?.count();
    #[cfg(unix)]
    let peak = {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage initializes the output struct on success.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: checked the return code above.
        let value = unsafe { usage.assume_init() }.ru_maxrss as u64;
        if cfg!(target_os = "macos") {
            value / 1024
        } else {
            value
        }
    };
    #[cfg(not(unix))]
    let peak = 0u64;
    Ok((rss, peak, descriptors, threads))
}

fn owners() -> serde_json::Value {
    #[cfg(feature = "resource-audit")]
    {
        json!(gen2::advanced::ownership::snapshot())
    }
    #[cfg(not(feature = "resource-audit"))]
    {
        serde_json::Value::Null
    }
}

fn main() -> Result<()> {
    let seconds: u64 = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "0".into())
        .parse()?;
    let path = std::env::var("PIO_TEST_MODEL")?;
    let run_id = uuid::Uuid::new_v4();
    if cfg!(feature = "resource-audit") {
        exercise(&path, run_id, 0, true)?;
    }
    exercise(&path, run_id, seconds, false)
}

fn exercise(path: &str, run_id: uuid::Uuid, seconds: u64, warmup: bool) -> Result<()> {
    let runtime = Runtime::builder().resident_memory_budget_mb(4096).build()?;
    let budget = runtime.memory_snapshot().budgets.inference_resident_mb;
    let charge = || -> Result<u64> {
        let ledger = runtime.inspect_local_admission(path)?.ledger;
        let total = ledger.total_mb.ok_or("charge overflow")?;
        assert_eq!(total, runtime.stats().estimated_resident_mb);
        assert!(total <= budget);
        Ok(total)
    };
    assert_eq!(charge()?, 0);
    let model = runtime.load(path)?;
    let start = Instant::now();
    for cycle in 1u64.. {
        runtime.preload(&model)?;
        let resident = charge()?;
        assert!(resident > 0);
        let work = runtime.reserve_working_memory(1)?;
        let peak = charge()?;
        assert_eq!(peak, resident + 1);
        let mut session = Session::new();
        let mut stream = model
            .turn(&mut session)
            .user("Count from 1 to 500, one number per line.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(400)
            .stream()?;
        assert!(matches!(
            stream.next().ok_or("empty stream")??,
            Event::TextDelta(_)
        ));
        std::thread::sleep(Duration::from_millis(25));
        stream.canceller().cancel();
        let mut terminal = false;
        for event in stream.by_ref() {
            assert!(!terminal, "event after terminal");
            if let Event::Finished(reason) = event? {
                assert_eq!(reason, FinishReason::Cancelled);
                terminal = true;
            }
        }
        assert!(terminal);
        let partial = stream.finish()?;
        assert_eq!(*partial.finish_reason(), FinishReason::Cancelled);
        session.remove_message(partial.message_id().ok_or("missing partial reply")?)?;
        let reply = model
            .turn(&mut session)
            .user("Reply with hello.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(12)
            .run()?;
        assert!(!reply.text().trim().is_empty());
        drop(session);
        drop(work);
        assert_eq!(charge()?, resident);
        runtime.evict(&model)?;
        assert_eq!(charge()?, 0);
        runtime.preload(&model)?;
        assert_eq!(charge()?, resident);
        let restored = model
            .generate("Say hello.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(12)
            .text()?;
        assert!(!restored.trim().is_empty());
        runtime.evict(&model)?;
        let probe = runtime.reserve_working_memory(1)?;
        assert!(runtime.reserve_working_memory(budget).is_err());
        assert_eq!(charge()?, 1);
        drop(probe);
        let idle = charge()?;
        let stats = runtime.stats();
        assert_eq!(idle, 0);
        assert_eq!(stats.resident_models, 0);
        assert_eq!(stats.active_sessions, 0);
        assert_eq!(stats.working_memory_reserved_mb, 0);
        let kv_bytes = runtime.kv_cache_stats().memory_bytes;
        assert_eq!(kv_bytes, 0);
        if warmup {
            break;
        }
        let (rss, high, descriptors, threads) = host()?;
        let elapsed = start.elapsed();
        println!(
            "{}",
            json!({
                "run_id":run_id, "owners":owners(), "kv_bytes":kv_bytes,
                "cycle":cycle, "elapsed_ms":elapsed.as_millis(), "cancelled":cycle,
                "recovered":cycle, "refused":cycle, "reloaded":cycle, "rss_kib":rss,
                "peak_rss_kib":high, "descriptors":descriptors, "threads":threads,
                "idle_mb":idle, "active_sessions":stats.active_sessions,
                "resident_models":stats.resident_models, "working_mb":stats.working_memory_reserved_mb,
                "peak_charge_mb":peak, "budget_mb":budget
            })
        );
        if cycle >= 2 && elapsed >= Duration::from_secs(seconds) {
            break;
        }
    }
    drop(model);
    drop(runtime);
    #[cfg(feature = "resource-audit")]
    std::thread::sleep(Duration::from_secs(5));
    let (rss, high, descriptors, threads) = host()?;
    let phase = if warmup { "baseline" } else { "teardown" };
    println!(
        "{}",
        json!({"run_id":run_id, "owners":owners(), (phase):true, "rss_kib":rss, "peak_rss_kib":high,
                          "descriptors":descriptors, "threads":threads})
    );
    Ok(())
}
