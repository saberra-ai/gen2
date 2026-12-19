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
        let scratch_bytes = (1..=i32::MAX as u64).contains(&original_bytes).then(|| {
            block::get_maximum_output_size(original_bytes as usize) as u64
                + HEADER as u64
                + DICTIONARY
        });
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
