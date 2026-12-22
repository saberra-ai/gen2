use crate::planning::{PROBE_TOKENS, PrefillPolicy, SchedulePlan};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Batch {
    Fixed,
    Responsive(Option<NonZeroUsize>),
    Interruptible(NonZeroUsize),
    Thermal(NonZeroUsize),
    Bounded(usize),
    GraphCheckpoints,
}

impl Batch {
    pub(super) fn scheduled(plan: SchedulePlan) -> Self {
        match (plan.prefill_policy, plan.adaptive_prefill_limit) {
            (PrefillPolicy::GraphCheckpoints, None) => Self::GraphCheckpoints,
            (PrefillPolicy::FirstText, None) => Self::Bounded(plan.first_text_batch),
            (PrefillPolicy::Throughput, None) => Self::Bounded(512),
            (PrefillPolicy::Interruptible, Some(n)) => Self::Interruptible(n),
            (_, Some(limit)) if plan.host.thermal >= Some(crate::planning::Thermal::Serious) => {
                let cap = if plan.host.thermal == Some(crate::planning::Thermal::Critical) {
                    NonZeroUsize::MIN
                } else {
                    NonZeroUsize::new(PROBE_TOKENS / 2).unwrap()
                };
                Self::Thermal(limit.min(cap))
            }
            (_, limit) => Self::Responsive(limit),
        }
    }

    pub(super) fn resolve(self, aligned: bool, supports_first_text: bool) -> Self {
        match self {
            _ if aligned => Self::Fixed,
            Self::Bounded(_) if !supports_first_text => Self::Responsive(None),
            _ => self,
        }
    }

    pub(super) fn limit(self, capacity: usize, responsive: usize) -> usize {
        match self {
            Self::Fixed | Self::GraphCheckpoints => responsive,
            Self::Bounded(limit) => capacity.min(limit),
            Self::Interruptible(n) | Self::Thermal(n) => responsive.min(n.get()),
            Self::Responsive(limit) => limit.map_or(responsive, |n| responsive.min(n.get())),
        }
    }

    pub(super) fn after_step(
        self,
        count: usize,
        elapsed: u128,
        capacity: usize,
        metal: bool,
    ) -> usize {
        match self {
            Self::Fixed => capacity,
            Self::Bounded(_) => PROBE_TOKENS.min(capacity),
            Self::Responsive(_)
            | Self::Thermal(_)
            | Self::Interruptible(_)
            | Self::GraphCheckpoints => {
                let next = next_limit(count, elapsed, capacity);
                // Interruptible already opts into sub-probe batches. Let a slow
                // Metal step shrink below four tokens, just as it does on CPU.
                if metal && !matches!(self, Self::Interruptible(_)) {
                    next.max(PROBE_TOKENS.min(capacity))
                } else {
                    next
                }
            }
        }
    }
}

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
    use super::{Batch, next_limit};
    use crate::planning::{HostState, PROBE_TOKENS, PrefillPolicy};

    #[test]
    fn thermal_limits_follow_host_samples_without_changing_aligned_capture() {
        use crate::planning::Thermal;
        for (thermal, limit) in [
            (Thermal::Fair, 8),
            (Thermal::Serious, 4),
            (Thermal::Critical, 1),
            (Thermal::Nominal, 32),
        ] {
            let batch = Batch::scheduled(
                HostState {
                    thermal: Some(thermal),
                    ..Default::default()
                }
                .schedule(),
            );
            assert_eq!(batch.limit(512, 32), limit);
            assert_eq!(batch.resolve(true, true), Batch::Fixed);
        }
    }

    #[test]
    fn interruptible_limits_warm_batches_even_when_other_work_arrives() {
        let plan = HostState::default()
            .schedule()
            .for_prefill(PrefillPolicy::Interruptible, crate::Priority::Background);
        let batch = Batch::scheduled(plan);
        for metal in [false, true] {
            let adaptive = batch.resolve(false, metal);
            assert_eq!(adaptive.limit(512, 42), 4);
            assert_eq!(adaptive.limit(512, 2), 2);
            let next = adaptive.after_step(4, 1, 512, metal);
            assert_eq!(adaptive.limit(512, next), 4);
            let slow = adaptive.after_step(4, 48_000, 512, metal);
            assert_eq!(adaptive.limit(512, slow), 2);
            let slower = adaptive.after_step(slow, 40_000, 512, metal);
            assert_eq!(adaptive.limit(512, slower), 1);
            let recovered = adaptive.after_step(slower, 4_000, 512, metal);
            assert_eq!(adaptive.limit(512, recovered), 2);
            assert_eq!(batch.resolve(true, metal).limit(512, 42), 42);
        }
    }

    #[test]
    fn throughput_caps_native_work_and_resets_before_a_responsive_step() {
        let plan = HostState::default()
            .schedule()
            .for_prefill(PrefillPolicy::Throughput, crate::Priority::Foreground);
        let request = Batch::scheduled(plan);
        let fast = request.resolve(false, true);
        assert_eq!(fast.limit(2048, 8), 512);
        assert_eq!(fast.limit(127, 8), 127);
        assert_eq!(request.resolve(false, false).limit(512, 8), 8);
        assert_eq!(request.resolve(true, true), Batch::Fixed);
        assert_eq!(fast.after_step(512, 260_000, 512, true), PROBE_TOKENS);
    }

    #[test]
    fn first_text_is_bounded_and_resets_the_responsive_probe() {
        let plan = HostState::default()
            .schedule()
            .for_prefill(PrefillPolicy::FirstText, crate::Priority::Foreground);
        let request = Batch::scheduled(plan);
        assert_eq!(request.resolve(true, true).limit(512, 32), 32);
        assert_eq!(request.resolve(false, false).limit(512, 8), 8);
        let fast = request.resolve(false, true);
        assert_eq!(fast.limit(512, 8), 64);
        assert_eq!(fast.limit(27, 8), 27);
        let next = fast.after_step(64, 1, 512, true);
        assert_eq!(fast.limit(512, next), 64);
        assert_eq!(Batch::Responsive(None).limit(512, next), PROBE_TOKENS);
    }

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
