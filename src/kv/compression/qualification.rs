use super::{KvCompression, KvCompressionDecision, unpack};
use crate::kv::{KvCachePolicy, KvReuse, codec};
use crate::model::ThinkingMode;
use crate::{Model, Runtime, Session, planning::PrewarmStatus};
use bytes::Bytes;
use serde::Serialize;
use std::{fs, path::Path, time::Instant};

const MIB: u64 = 1024 * 1024;
const CACHE: u64 = 256 * MIB;
const PROBE: KvCompression = KvCompression {
    codec_us_per_mib: 1,
    storage_us_per_mib: 100_000,
    estimated_savings_percent: 1,
};

#[derive(Serialize)]
struct Pair {
    raw_io_us: u64,
    encode_us: u64,
    packed_io_us: u64,
    decode_us: u64,
}

fn exchange(path: &Path, bytes: &[u8]) -> (Bytes, u64) {
    let start = Instant::now();
    codec::write_to_path(path, bytes).unwrap();
    let read = codec::read_limited(path, bytes.len() as u64).unwrap();
    let elapsed = start.elapsed().as_micros() as u64;
    assert_eq!(&read[..], bytes);
    (read, elapsed)
}

fn measure(path: &Path, raw: &[u8], packed_len: u64, raw_first: bool) -> Pair {
    let mut raw_io_us = 0;
    if raw_first {
        raw_io_us = exchange(path, raw).1;
    }
    let (report, encoded) = PROBE.pack(raw, CACHE - raw.len() as u64);
    assert_eq!(report.encoded_bytes, Some(packed_len));
    let encoded = encoded.unwrap();
    let (read, packed_io_us) = exchange(path, &encoded);
    drop(encoded);
    let start = Instant::now();
    let decoded = unpack(read, |peak| peak == raw.len() as u64 + packed_len).unwrap();
    let decode_us = start.elapsed().as_micros() as u64;
    assert_eq!(&decoded[..], raw);
    drop(decoded);
    if !raw_first {
        raw_io_us = exchange(path, raw).1;
    }
    Pair {
        raw_io_us,
        encode_us: report.encode_time.as_micros() as u64,
        packed_io_us,
        decode_us,
    }
}

fn costs(pairs: &[Pair], raw: u64, packed: u64) -> KvCompression {
    let per_mib = |project: fn(&Pair) -> u64| {
        let mut values: Vec<_> = pairs.iter().map(project).collect();
        values.sort_unstable();
        let middle = values.len() / 2;
        ((values[middle - 1] + values[middle]) * MIB).div_ceil(2 * raw)
    };
    KvCompression {
        codec_us_per_mib: per_mib(|p| p.encode_us + p.decode_us),
        storage_us_per_mib: per_mib(|p| p.raw_io_us),
        estimated_savings_percent: ((raw - packed) * 100 / raw) as u8,
    }
}

fn run(model: &Model, chat: &mut Session, input: &str) -> String {
    let response = model
        .turn(chat)
        .input(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(16)
        .run()
        .unwrap();
    assert!(!response.text().is_empty());
    response.text()
}

#[test]
#[ignore = "requires a qualified PIO_TEST_MODEL and a new GEN2_COMPRESSION_OUTPUT file"]
fn native_snapshot_compression() {
    let path = std::path::PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let output = std::env::var_os("GEN2_COMPRESSION_OUTPUT").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let open = |budget| {
        let policy = KvCachePolicy::memory("fixture", budget)
            .with_disk(dir.path(), CACHE)
            .with_compression(PROBE);
        let runtime = Runtime::builder()
            .kv_cache(policy)
            .max_active_sessions(1)
            .execution_history(2)
            .build()
            .unwrap();
        assert_eq!(runtime.working_memory_reserved_mb(), budget.div_ceil(MIB));
        let model = runtime
            .load_with(&path)
            .context(2048)
            .gpu_layers(0)
            .load()
            .unwrap();
        assert_eq!(
            runtime.admission_ledger().unwrap().working_reserved_mb,
            budget.div_ceil(MIB)
        );
        (runtime, model)
    };
    let (writer, model) = open(CACHE);
    let mut session = Session::new();
    let prompt = format!(
        "{}The code word is river. Say OK.",
        "This is a quiet room. ".repeat(75)
    );
    run(&model, &mut session, &prompt);
    let session_bytes = serde_json::to_vec(&session).unwrap();
    let stats = writer.kv_cache_stats();
    let encoding = stats.last_compression.unwrap();
    assert_eq!(
        encoding.decision,
        KvCompressionDecision::UseCompressed,
        "{encoding:?}"
    );
    let raw = encoding.original_bytes;
    let packed = encoding.encoded_bytes.unwrap();
    assert_eq!(stats.compressed_bytes_saved, raw - packed);
    assert_eq!(stats.memory_bytes, raw);
    assert_eq!(encoding.available_scratch_bytes, CACHE - raw);
    let files: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .flat_map(|dir| fs::read_dir(dir.unwrap().path()).unwrap())
        .map(|file| file.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "piokv"))
        .collect();
    let [file] = files.as_slice() else {
        panic!("expected one snapshot")
    };
    let blob = codec::read_limited(file, packed).unwrap();
    assert_eq!(blob.len() as u64, packed);
    let next = "What is the code word?";
    let expected = run(&model, &mut session, next);
    let retained = writer.kv_cache_stats().tokens_skipped as usize;
    assert!(retained > 0);
    assert_eq!(
        writer.execution_reports()[1].kv_reuse,
        Some(KvReuse::WarmAppend(retained))
    );
    drop((model, writer));

    codec::write_to_path(file, &blob).unwrap();
    let peak = raw + packed;
    let decoded = unpack(blob, |bytes| bytes == peak).unwrap();
    let scratch = dir.path().join("trial");
    let pairs: Vec<_> = (0..8)
        .map(|i| measure(&scratch, &decoded, packed, i % 2 == 0))
        .collect();
    let measured = costs(&pairs, raw, packed);
    let preview = measured.explain(raw, CACHE - raw);
    let (actual, _) = measured.pack(&decoded, CACHE - raw);
    if preview.decision == KvCompressionDecision::PredictedCost {
        assert_eq!(actual, preview);
    }
    drop(decoded);

    let mut restored = serde_json::from_slice(&session_bytes).unwrap();
    let (tight, model) = open(peak - 1);
    assert_eq!(
        model.prewarm(&restored).prepare().status,
        PrewarmStatus::Budget
    );
    assert_eq!(tight.kv_cache_stats().memory_bytes, 0);
    assert_eq!(fs::metadata(file).unwrap().len(), packed);
    let mut fallback = serde_json::from_slice(&session_bytes).unwrap();
    let rebuilt = run(&model, &mut fallback, next);
    assert_eq!(rebuilt, expected);
    let fallback_reuse = tight.execution_reports()[0].kv_reuse;
    assert_eq!(tight.kv_cache_stats().exact_restores, 0);
    assert_eq!(
        fallback_reuse,
        Some(KvReuse::Miss(crate::kv::KvMiss::Budget))
    );
    drop((model, tight));

    let (reader, model) = open(peak);
    let hint = model.prewarm(&restored);
    let receipt = hint.prepare();
    assert_eq!(receipt.status, PrewarmStatus::Prepared);
    assert_eq!(receipt.bytes, raw);
    assert_eq!(reader.kv_cache_stats().memory_bytes, raw);
    let prepared_charge_mb = reader.admission_ledger().unwrap().working_reserved_mb;
    assert_eq!(prepared_charge_mb, peak.div_ceil(MIB));
    fs::remove_file(file).unwrap();
    assert_eq!(run(&model, &mut restored, next), expected);
    assert_eq!(
        reader.execution_reports()[0].kv_reuse,
        Some(KvReuse::ExactRestore(retained))
    );
    drop(hint);
    reader.disable_kv_cache();
    assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
    let released_charge_mb = reader.admission_ledger().unwrap().working_reserved_mb;
    assert_eq!(released_charge_mb, 0);
    let record = serde_json::json!({
        "version": 1, "artifact": hex::encode(crate::planning::artifact_digest(&path).unwrap()),
        "native": include_str!("../../../vendor/llama-cpp-sys-2/native-revision").trim(),
        "context": model.info().context_window, "offload": model.info().offload,
        "encoding": encoding, "pairs": pairs,
        "codec_us_per_mib": measured.codec_us_per_mib,
        "storage_us_per_mib": measured.storage_us_per_mib,
        "estimated_savings_percent": measured.estimated_savings_percent,
        "decision": actual.decision, "restore_peak_bytes": peak,
        "prepared_charge_mb": prepared_charge_mb, "released_charge_mb": released_charge_mb,
        "prepare_us": receipt.elapsed_us, "tokens_skipped": retained,
        "fallback_reuse": fallback_reuse, "fallback_matched": rebuilt == expected,
        "reply_matched": true, "denied_one_byte_short": true,
    });
    serde_json::to_writer_pretty(fs::File::create_new(output).unwrap(), &record).unwrap();
}
