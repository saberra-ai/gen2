const SLICE_US: u128 = crate::planning::PREFILL_TARGET_US as u128;

pub(super) fn next_limit(count: usize, elapsed_us: u128, capacity: usize) -> usize {
    let scaled = count as u128 * SLICE_US;
    let estimate = if elapsed_us < SLICE_US {
        scaled.div_ceil(elapsed_us)
    } else {
        scaled / elapsed_us
    } as usize;
    estimate.clamp((count / 2).max(1), (count * 2).min(capacity))
}

#[cfg(test)]
mod tests {
    use super::next_limit;

    #[test]
    fn recovers_from_a_slow_probe_even_with_fixed_launch_cost() {
        let mut limit = 8;
        for _ in 0..3 {
            limit = next_limit(limit, 40_000, 512);
        }
        assert_eq!(limit, 1);
        for _ in 0..4 {
            limit = next_limit(limit, 11_000, 512);
        }
        assert!(limit > 4);
    }

    #[test]
    fn respects_the_batch_capacity_and_slew_limits() {
        assert_eq!(next_limit(1, 1, 1), 1);
        assert_eq!(next_limit(8, 1, 512), 16);
        assert_eq!(next_limit(8, 1, 9), 9);
        assert_eq!(next_limit(8, 16000, 512), 8);
        assert_eq!(next_limit(8, 16001, 512), 7);
        assert_eq!(next_limit(8, 100000, 512), 4);
        assert_eq!(next_limit(1, u128::MAX, 512), 1);
    }
}
