#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Model, Runtime, Session,
    advanced::runtime::{KvCachePolicy, KvMiss, KvReuse},
    model::ThinkingMode,
    session::{SessionStore, SessionStoreLimits},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const PROFILES: [(usize, u64); 2] = [(100, 1), (500, 7 * 86400)];
const NEXT: &str = "What is the code word? Reply with the word alone.";

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    histories: String,
    answer: String,
    snapshot_bytes: u64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    model: String,
    native: String,
    profiles: Vec<Checkpoint>,
    closed: SystemTime,
}

fn open(
    root: &Path,
    count: usize,
    seconds: u64,
    memory: u64,
    path: &Path,
) -> (SessionStore, Runtime, Model) {
    let namespace = format!("profile-{count}");
    let store = SessionStore::open(
        root,
        &namespace,
        SessionStoreLimits {
            max_hot_sessions: 3,
            ..Default::default()
        },
    )
    .unwrap();
    let policy = KvCachePolicy::memory(namespace, memory)
        .with_disk(root, 128 << 20)
        .with_retention(Duration::from_secs(seconds));
    let runtime = Runtime::builder()
        .kv_cache(policy)
        .max_active_sessions(1)
        .execution_history(4)
        .build()
        .unwrap();
    let model = runtime
        .load_with(path)
        .context(2048)
        .gpu_layers(0)
        .load()
        .unwrap();
    (store, runtime, model)
}

fn respond(model: &Model, session: &mut Session, input: &str) -> String {
    let answer = model
        .turn(session)
        .input(input)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(16)
        .run()
        .unwrap()
        .text();
    assert!(!answer.is_empty());
    answer
}

fn digest(store: &SessionStore, count: usize) -> String {
    let mut sha = Sha256::new();
    for i in 0..count {
        let entry = store.session(&i.to_string()).unwrap();
        let history = serde_json::to_vec(entry.session()).unwrap();
        sha.update((history.len() as u64).to_le_bytes());
        sha.update(history);
        assert!(store.hot_len() <= 3);
    }
    hex::encode(sha.finalize())
}

fn seed(root: &Path, path: &Path, count: usize, retention: u64) -> Checkpoint {
    let (store, runtime, model) = open(root, count, retention, 128 << 20, path);
    let word = if count == 100 { "river" } else { "forest" };
    let mut active = store.session("0").unwrap();
    respond(
        &model,
        active.session_mut(),
        &format!("The code word is {word}. Say OK."),
    );
    active.save().unwrap();
    let stats = runtime.kv_cache_stats();
    assert_eq!(stats.saves, 1);
    assert_eq!(stats.misses, 0);
    let snapshot_bytes = stats.memory_bytes;
    assert!(snapshot_bytes > 0);
    let mut control = active.session().fork();
    drop(active);
    for i in 1..count {
        let mut entry = store.session(&i.to_string()).unwrap();
        entry
            .session_mut()
            .push_user(format!("history {count}/{i}"));
        entry.save().unwrap();
        assert!(store.hot_len() <= 3);
    }
    runtime.disable_kv_cache();
    let answer = respond(&model, &mut control, NEXT);
    assert!(answer.to_lowercase().contains(word), "{answer}");
    Checkpoint {
        histories: digest(&store, count),
        answer,
        snapshot_bytes,
    }
}

fn resume(root: &Path, path: &Path, count: usize, retention: u64, checkpoint: &Checkpoint) {
    let (store, runtime, model) = open(root, count, retention, checkpoint.snapshot_bytes, path);
    assert_eq!(store.hot_len(), 0);
    assert_eq!(digest(&store, count), checkpoint.histories);
    let mut active = store.session("0").unwrap();
    let revision = active.session().revision();
    assert_eq!(
        respond(&model, active.session_mut(), NEXT),
        checkpoint.answer
    );
    let reuse = runtime.execution_reports()[0].kv_reuse.unwrap();
    if retention == 1 {
        assert_eq!(reuse, KvReuse::Miss(KvMiss::Expired));
    } else {
        assert!(
            matches!(reuse, KvReuse::ExactRestore(n) if n > 0),
            "{reuse:?}"
        );
    }
    assert!(active.session().revision() > revision);
    active.save().unwrap();
    let saved = serde_json::to_vec(active.session()).unwrap();
    drop((active, model, runtime));
    drop(store);
    let reopened =
        SessionStore::open(root, &format!("profile-{count}"), Default::default()).unwrap();
    assert_eq!(
        serde_json::to_vec(reopened.session("0").unwrap().session()).unwrap(),
        saved
    );
    println!(
        "histories={count} hot_limit=3 native_sessions=1 reuse={reuse:?} reply_matched=true saved=true"
    );
}

#[test]
#[ignore = "requires PIO_TEST_MODEL, GEN2_IDLE_ROOT and GEN2_IDLE_PHASE in separate launches"]
fn native_idle_resume() {
    let root = PathBuf::from(std::env::var_os("GEN2_IDLE_ROOT").unwrap());
    let path = PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let phase = std::env::var("GEN2_IDLE_PHASE").unwrap();
    let marker = root.join("idle.json");
    let native = include_str!("../vendor/llama-cpp-sys-2/native-revision").trim();
    let mut hash = Sha256::new();
    let mut file = File::open(&path).unwrap();
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let model = hex::encode(hash.finalize());
    match phase.as_str() {
        "seed" => {
            fs::create_dir(&root).unwrap();
            let profiles = PROFILES
                .into_iter()
                .map(|(n, ttl)| seed(&root, &path, n, ttl))
                .collect();
            let trial = Trial {
                model,
                native: native.into(),
                profiles,
                closed: SystemTime::now(),
            };
            serde_json::to_writer(File::create_new(marker).unwrap(), &trial).unwrap();
            println!(
                "closed={:?} model={} native={native}",
                trial.closed, trial.model
            );
        }
        "smoke" | "resume" => {
            let trial: Trial = serde_json::from_reader(File::open(marker).unwrap()).unwrap();
            assert_eq!(
                (trial.model.as_str(), trial.native.as_str()),
                (model.as_str(), native)
            );
            let elapsed = trial.closed.elapsed().unwrap().as_secs();
            println!("phase={phase} elapsed_s={elapsed} model={model} native={native}");
            assert!(elapsed >= if phase == "resume" { 7200 } else { 2 });
            assert_eq!(trial.profiles.len(), PROFILES.len());
            for ((count, ttl), checkpoint) in PROFILES.into_iter().zip(&trial.profiles) {
                resume(&root, &path, count, ttl, checkpoint);
            }
        }
        _ => panic!("expected seed, smoke or resume"),
    }
}
