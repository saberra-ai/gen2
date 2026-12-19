use bytes::Bytes;
use lz4_flex::block;
use std::time::{Duration, Instant};

const MAGIC: &[u8; 8] = b"G2LZ4V1\0";
const HEADER: usize = MAGIC.len() + 8;
// lz4_flex 0.13.1 uses at most 4096 u32 entries for compress_into.
const DICTIONARY: u64 = 4096 * 4;

/// Measured round-trip costs for one MiB of uncompressed snapshots.
/// Codec time includes both encoding and decoding. Storage time includes
/// writing and reading. Zero or invalid estimates disable compression.
#[derive(Clone, Copy, Debug)]
pub struct KvCompression {
    pub codec_us_per_mib: u64,
    pub storage_us_per_mib: u64,
    pub estimated_savings_percent: u8,
}

/// The disk representation decision, independent of filesystem success.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum KvCompressionDecision {
    UnsupportedSize,
    PredictedCost,
    InsufficientMemory,
    TryEncoding,
    EncodingFailed,
    KeepOriginal,
    UseCompressed,
}

/// A preview has no encoded length or elapsed time. The final report
/// includes the cost of attempts that produced no useful savings.
#[derive(Debug, Clone, Copy, serde::Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct KvCompressionReport {
    pub decision: KvCompressionDecision,
    pub original_bytes: u64,
    pub available_scratch_bytes: u64,
    /// Upper bound for the output buffer, frame and codec dictionary.
    pub scratch_bytes: Option<u64>,
    pub encoded_bytes: Option<u64>,
    pub encode_time: Duration,
}

impl KvCompression {
    fn profitable(self, saved: u64, original: u64) -> bool {
        self.codec_us_per_mib != 0
            && (self.storage_us_per_mib as u128) * (saved as u128)
                > (self.codec_us_per_mib as u128) * (original as u128)
    }

    /// Check the estimated benefit and peak without touching snapshot data.
    /// Available scratch excludes the source, other entries and active reads.
    pub fn explain(self, original_bytes: u64, available_scratch_bytes: u64) -> KvCompressionReport {
        use KvCompressionDecision::*;
        let scratch_bytes = (1..=i32::MAX as u64)
            .contains(&original_bytes)
            .then(|| output_capacity(original_bytes as usize) as u64 + DICTIONARY);
        let decision = match scratch_bytes {
            None => UnsupportedSize,
            Some(_)
                if !(1..=99).contains(&self.estimated_savings_percent)
                    || !self.profitable(self.estimated_savings_percent.into(), 100) =>
            {
                PredictedCost
            }
            Some(needed) if needed > available_scratch_bytes => InsufficientMemory,
            Some(_) => TryEncoding,
        };
        KvCompressionReport {
            decision,
            original_bytes,
            available_scratch_bytes,
            scratch_bytes,
            encoded_bytes: None,
            encode_time: Duration::ZERO,
        }
    }

    pub(super) fn pack(
        self,
        bytes: &[u8],
        available: u64,
    ) -> (KvCompressionReport, Option<Vec<u8>>) {
        use KvCompressionDecision::*;
        let mut report = self.explain(bytes.len() as u64, available);
        if report.decision != TryEncoding {
            return (report, None);
        }
        let start = Instant::now();
        let packed = encode(bytes);
        report.encode_time = start.elapsed();
        let Some(out) = packed else {
            report.decision = EncodingFailed;
            return (report, None);
        };
        report.encoded_bytes = Some(out.len() as u64);
        let saved = bytes.len().saturating_sub(out.len());
        if !self.profitable(saved as u64, bytes.len() as u64) {
            report.decision = KeepOriginal;
            return (report, None);
        }
        report.decision = UseCompressed;
        (report, Some(out))
    }
}

fn output_capacity(len: usize) -> usize {
    HEADER + block::get_maximum_output_size(len)
}

fn encode(bytes: &[u8]) -> Option<Vec<u8>> {
    let size = output_capacity(bytes.len());
    let mut out = Vec::new();
    out.try_reserve_exact(size).ok()?;
    out.resize(size, 0);
    out[..8].copy_from_slice(MAGIC);
    out[8..HEADER].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    let used = block::compress_into(bytes, &mut out[HEADER..]).ok()?;
    out.truncate(HEADER + used);
    Some(out)
}

pub(super) fn unpack(
    bytes: Bytes,
    mut admit: impl FnMut(u64) -> bool,
) -> Result<Bytes, super::KvMiss> {
    use super::KvMiss::{Budget, Corrupt};
    if !bytes.starts_with(MAGIC) {
        return Ok(bytes);
    }
    let field = bytes.get(8..HEADER).ok_or(Corrupt)?;
    let n = u64::from_le_bytes(field.try_into().map_err(|_| Corrupt)?);
    if n <= bytes.len() as u64 || n > i32::MAX as u64 {
        return Err(Corrupt);
    }
    if !admit(n + bytes.len() as u64) {
        return Err(Budget);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n as usize).map_err(|_| Budget)?;
    out.resize(n as usize, 0);
    let written = block::decompress_into(&bytes[HEADER..], &mut out).map_err(|_| Corrupt)?;
    if written != out.len() {
        return Err(Corrupt);
    }
    Ok(Bytes::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_native_compression_decisions() {
        use serde_json::Value;
        let fixtures: Value =
            serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json"))
                .unwrap();
        for (model, record, medians_us) in [
            (
                "qwen3-0.6b",
                include_str!("../../benches/results/embedded/qwen-compression.json"),
                (30355.5, 33264.5, 2873.5),
            ),
            (
                "llama-3.2-3b-instruct",
                include_str!("../../benches/results/embedded/llama-compression.json"),
                (40488.5, 44581.0, 4406.0),
            ),
        ] {
            let run: Value = serde_json::from_str(record).unwrap();
            assert_eq!(run["artifact"].as_str().unwrap(), fixtures[model]["sha256"]);
            assert_eq!(run["native"], "8642541b255bfb5dc39cd351a178be09013a55d6");
            assert_eq!(run["version"], 1);
            assert_eq!(run["offload"]["layers"], 0);
            assert_eq!(run["context"], 2048);
            let encoding = &run["encoding"];
            let raw = encoding["original_bytes"].as_u64().unwrap();
            let packed = encoding["encoded_bytes"].as_u64().unwrap();
            assert!(packed > 0 && packed < raw);
            assert_eq!(run["restore_peak_bytes"], raw + packed);
            assert_eq!(run["prepared_charge_mb"], (raw + packed).div_ceil(1 << 20));
            assert_eq!(run["released_charge_mb"], 0);
            assert_eq!(run["fallback_reuse"]["Miss"], "Budget");
            assert_eq!(run["denied_one_byte_short"], true);
            assert_eq!(run["fallback_matched"], true);
            assert_eq!(run["reply_matched"], true);
            assert!(run["tokens_skipped"].as_u64().unwrap() > 0);

            let pairs = run["pairs"].as_array().unwrap();
            assert_eq!(pairs.len(), 8);
            let median = |mut values: Vec<i64>| {
                values.sort_unstable();
                (values[3] + values[4]) as f64 / 2.0
            };
            let mut plain = Vec::new();
            let mut codec = Vec::new();
            let mut compressed = Vec::new();
            let mut differences = Vec::new();
            for pair in pairs {
                let elapsed = |key: &str| pair[key].as_i64().filter(|&us| us > 0).unwrap();
                let time = elapsed("raw_io_us");
                let overhead = elapsed("encode_us") + elapsed("decode_us");
                let total = overhead + elapsed("packed_io_us");
                plain.push(time);
                codec.push(overhead);
                compressed.push(total);
                differences.push(total - time);
            }
            assert_eq!(differences.iter().filter(|&&d| d < 0).count(), 1);
            let observed = (median(plain), median(compressed), median(differences));
            assert_eq!(observed, medians_us);
            let per_mib = |us: f64| (us * 1048576.0 / raw as f64).ceil() as u64;
            let costs = KvCompression {
                codec_us_per_mib: per_mib(median(codec)),
                storage_us_per_mib: per_mib(observed.0),
                estimated_savings_percent: ((raw - packed) * 100 / raw) as u8,
            };
            assert_eq!(run["codec_us_per_mib"], costs.codec_us_per_mib);
            assert_eq!(run["storage_us_per_mib"], costs.storage_us_per_mib);
            assert_eq!(
                run["estimated_savings_percent"],
                costs.estimated_savings_percent
            );
            let preview = costs.explain(raw, (256 << 20) - raw);
            assert_eq!(preview.decision, KvCompressionDecision::PredictedCost);
            assert_eq!(run["decision"], serde_json::json!(preview.decision));
            assert_eq!(encoding["scratch_bytes"], preview.scratch_bytes.unwrap());
            assert_eq!(
                encoding["available_scratch_bytes"],
                preview.available_scratch_bytes
            );
        }
    }

    #[test]
    fn skip_unprofitable_or_unbudgeted_copies() {
        let data = vec![0u8; 4096];
        let mut costs = KvCompression {
            codec_us_per_mib: 10,
            storage_us_per_mib: 25,
            estimated_savings_percent: 40,
        };
        assert_eq!(
            costs.pack(&data, u64::MAX).0.decision,
            KvCompressionDecision::PredictedCost
        );
        costs.estimated_savings_percent = 41;
        assert_eq!(
            costs.pack(&data, DICTIONARY).0.decision,
            KvCompressionDecision::InsufficientMemory
        );
        let (report, compressed) = costs.pack(&data, u64::MAX);
        assert_eq!(report.decision, KvCompressionDecision::UseCompressed);
        assert_eq!(report.encoded_bytes, Some(compressed.unwrap().len() as u64));
        let noise: Vec<u8> = (0..=255).collect();
        let (report, compressed) = costs.pack(&noise, u64::MAX);
        assert_eq!(report.decision, KvCompressionDecision::KeepOriginal);
        assert!(report.encoded_bytes.unwrap() >= noise.len() as u64);
        assert!(compressed.is_none());
    }
}

#[cfg(all(test, feature = "backend-llamacpp"))]
mod qualification;
