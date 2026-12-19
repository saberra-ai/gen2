use bytes::Bytes;
use lz4_flex::block;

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

impl KvCompression {
    fn profitable(self, saved: u64, original: u64) -> bool {
        self.codec_us_per_mib != 0
            && (self.storage_us_per_mib as u128) * (saved as u128)
                > (self.codec_us_per_mib as u128) * (original as u128)
    }

    pub(super) fn pack(self, bytes: &[u8], available: u64) -> Option<Vec<u8>> {
        if !(1..=99).contains(&self.estimated_savings_percent)
            || !self.profitable(self.estimated_savings_percent.into(), 100)
            || bytes.len() > i32::MAX as usize
        {
            return None;
        }
        let size = HEADER.checked_add(block::get_maximum_output_size(bytes.len()))?;
        if (size as u64).checked_add(DICTIONARY)? > available {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).ok()?;
        out.resize(size, 0);
        out[..8].copy_from_slice(MAGIC);
        out[8..HEADER].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        let used = block::compress_into(bytes, &mut out[HEADER..]).ok()?;
        out.truncate(HEADER + used);
        let saved = bytes.len().checked_sub(out.len())?;
        self.profitable(saved as u64, bytes.len() as u64)
            .then_some(out)
    }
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
        assert!(costs.pack(&data, u64::MAX).is_none());
        costs.estimated_savings_percent = 41;
        assert!(costs.pack(&data, DICTIONARY).is_none());
        assert!(costs.pack(&data, u64::MAX).is_some());
        let noise: Vec<u8> = (0..=255).collect();
        assert!(costs.pack(&noise, u64::MAX).is_none());
    }
}
