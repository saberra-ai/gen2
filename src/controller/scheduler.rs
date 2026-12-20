/// Stateless scheduling policy functions for the inference controller.
///
/// These are pure functions over [`ScheduleView`] — a backend-independent
/// snapshot of the scheduling-relevant fields. The controller owns all mutable
/// data; the scheduler just makes decisions. This separation keeps policy
/// testable and the controller loop focused on mechanism.
use std::collections::HashMap;
use std::time::Instant;

/// Backend-independent snapshot of the fields a scheduling decision needs.
///
/// Created from `ChatRuntime` in the controller; testable without any backend.
#[derive(Debug)]
pub(super) struct ScheduleView {
    pub ephemeral: bool,
    pub background: bool,
    pub finished: bool,
    pub idle: bool,
    pub discarded: bool,
    pub paused: bool,
    pub runnable: bool,
    pub last_used: Instant,
}

impl super::ChatRuntime {
    pub(super) fn one_shot(&self) -> bool {
        self.slot
            .as_ref()
            .is_some_and(crate::planning::Slot::one_shot)
    }

    /// Snapshot the scheduling-relevant fields.
    pub(super) fn schedule_view(&self) -> ScheduleView {
        ScheduleView {
            ephemeral: self.workload.is_system_task()
                || self.one_shot()
                || matches!(
                    self.state,
                    super::ChatRunState::Completed(super::CompletionReason::ReceiverDropped)
                ),
            background: !matches!(self.workload, super::WorkloadKind::PrimaryChat)
                && !self.cancel.load(std::sync::atomic::Ordering::Acquire),
            finished: self.state.is_terminal(),
            paused: self.state.is_paused(),
            runnable: self.state.is_runnable(),
            idle: self.state.is_terminal() || matches!(self.state, super::ChatRunState::Idle),
            discarded: self
                .session_owner
                .as_ref()
                .is_some_and(|owner| owner.strong_count() == 0),
            last_used: self.last_used,
        }
    }
}

/// Build a schedule-view map from the live chats. Cheap — copies a few bools
/// and an `Instant` per chat, no Arc clones.
pub(super) fn views(chats: &HashMap<String, super::ChatRuntime>) -> HashMap<String, ScheduleView> {
    chats
        .iter()
        .map(|(k, c)| (k.clone(), c.schedule_view()))
        .collect()
}

pub(super) fn pick_eviction_target(views: &HashMap<String, ScheduleView>) -> Option<String> {
    views
        .iter()
        .filter(|(_, v)| v.idle)
        .min_by_key(|(k, v)| (!v.discarded, v.last_used, *k))
        .map(|(k, _)| k.clone())
}

pub(super) const BACKGROUND_AGE: std::time::Duration = std::time::Duration::from_millis(64);

fn rank<'a>(
    now: Instant,
    promotion_available: bool,
    id: &'a str,
    view: &ScheduleView,
) -> (bool, Instant, &'a str) {
    let aged = promotion_available && now.duration_since(view.last_used) >= BACKGROUND_AGE;
    (view.background && !aged, view.last_used, id)
}

pub(super) fn tick_order(
    views: &HashMap<String, ScheduleView>,
    now: Instant,
    last_background_start: Option<Instant>,
) -> Vec<String> {
    let promotion_available =
        last_background_start.is_none_or(|at| now.duration_since(at) >= BACKGROUND_AGE);
    let mut entries: Vec<_> = views
        .iter()
        .filter(|(_, view)| view.runnable && !view.finished && !view.paused)
        .collect();
    entries.sort_unstable_by_key(|(id, view)| rank(now, promotion_available, id, view));
    entries.into_iter().map(|(id, _)| id.clone()).collect()
}

/// Whether a chat should be auto-cleaned from the map.
pub(super) fn should_cleanup(view: &ScheduleView) -> bool {
    view.finished && view.ephemeral
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn view(
        ephemeral: bool,
        paused: bool,
        finished: bool,
        runnable: bool,
        age_ms: u64,
    ) -> ScheduleView {
        ScheduleView {
            ephemeral,
            background: ephemeral,
            finished,
            idle: finished,
            discarded: false,
            paused,
            runnable,
            last_used: Instant::now() - Duration::from_millis(age_ms),
        }
    }

    // ── Eviction ───────────────────────────────────────────────────────

    #[test]
    fn eviction_empty_map() {
        let m: HashMap<String, ScheduleView> = HashMap::new();
        assert!(pick_eviction_target(&m).is_none());
    }

    #[test]
    fn eviction_skips_active_chats() {
        let mut m = HashMap::new();
        m.insert("a".into(), view(false, false, false, true, 100));
        assert_eq!(pick_eviction_target(&m), None);
    }

    #[test]
    fn eviction_picks_oldest() {
        let mut m = HashMap::new();
        m.insert("new".into(), view(false, false, true, false, 10));
        m.insert("old".into(), view(false, false, true, false, 1000));
        m.insert("mid".into(), view(false, false, true, false, 500));
        assert_eq!(pick_eviction_target(&m), Some("old".into()));
    }

    // ── Tick order ─────────────────────────────────────────────────────

    #[test]
    fn a_waiting_background_job_ages_into_foreground_service() {
        let old = view(true, false, false, true, 150);
        let recent = view(true, false, false, true, 5);
        let primary = view(false, false, false, true, 0);
        let now = Instant::now();
        assert!(rank(now, true, "old", &old) < rank(now, true, "primary", &primary));
        assert!(rank(now, true, "primary", &primary) < rank(now, true, "recent", &recent));
        assert!(rank(now, true, "a", &primary) < rank(now, true, "b", &primary));
    }

    #[test]
    fn background_peers_share_the_promotion_interval() {
        let start = Instant::now();
        let ms = Duration::from_millis;
        let peer = |at| ScheduleView {
            last_used: at,
            ..view(true, false, false, true, 0)
        };
        let mut m = HashMap::from([
            ("a".into(), peer(start)),
            ("b".into(), peer(start)),
            (
                "p".into(),
                ScheduleView {
                    background: false,
                    ..peer(start + ms(60))
                },
            ),
        ]);
        assert_eq!(tick_order(&m, start + ms(63), None)[0], "p");
        let first = start + ms(64);
        assert_eq!(tick_order(&m, first, None)[0], "a");
        m.get_mut("a").unwrap().last_used = first + ms(18);
        assert_eq!(tick_order(&m, first + ms(63), Some(first))[0], "p");
        assert_eq!(tick_order(&m, first + ms(64), Some(first))[0], "b");
        m.remove("p");
        assert_eq!(tick_order(&m, first + ms(18), Some(first))[0], "b");
    }

    #[test]
    fn tick_order_empty() {
        let m: HashMap<String, ScheduleView> = HashMap::new();
        assert!(tick_order(&m, Instant::now(), None).is_empty());
    }

    #[test]
    fn tick_order_filters_paused_finished_no_puller() {
        let mut m = HashMap::new();
        m.insert("paused".into(), view(false, true, false, true, 0));
        m.insert("finished".into(), view(false, false, true, true, 0));
        m.insert("no_puller".into(), view(false, false, false, false, 0));
        assert!(tick_order(&m, Instant::now(), None).is_empty());
    }

    #[test]
    fn tick_order_primary_before_ephemeral() {
        let mut m = HashMap::new();
        m.insert("eph1".into(), view(true, false, false, true, 0));
        m.insert("primary".into(), view(false, false, false, true, 0));
        m.insert("eph2".into(), view(true, false, false, true, 0));
        let order = tick_order(&m, Instant::now(), None);
        // Primary must come first
        assert_eq!(order[0], "primary");
        // Ephemerals after
        assert_eq!(order.len(), 3);
        assert!(order[1..].iter().all(|k| k.starts_with("eph")));
    }

    #[test]
    fn tick_order_multiple_primaries_before_ephemerals() {
        let mut m = HashMap::new();
        m.insert("e1".into(), view(true, false, false, true, 0));
        m.insert("p1".into(), view(false, false, false, true, 0));
        m.insert("p2".into(), view(false, false, false, true, 0));
        m.insert("e2".into(), view(true, false, false, true, 0));
        let order = tick_order(&m, Instant::now(), None);
        assert_eq!(order.len(), 4);
        let primaries: Vec<_> = order.iter().take(2).collect();
        assert!(primaries.iter().all(|k| k.starts_with("p")));
        let ephemerals: Vec<_> = order.iter().skip(2).collect();
        assert!(ephemerals.iter().all(|k| k.starts_with("e")));
    }

    #[test]
    fn tick_order_all_ephemeral() {
        let mut m = HashMap::new();
        m.insert("e1".into(), view(true, false, false, true, 0));
        m.insert("e2".into(), view(true, false, false, true, 0));
        let order = tick_order(&m, Instant::now(), None);
        assert_eq!(order.len(), 2);
    }

    #[test]
    fn tick_order_all_primary() {
        let mut m = HashMap::new();
        m.insert("p1".into(), view(false, false, false, true, 0));
        m.insert("p2".into(), view(false, false, false, true, 0));
        let order = tick_order(&m, Instant::now(), None);
        assert_eq!(order.len(), 2);
    }

    // ── Cleanup ────────────────────────────────────────────────────────

    #[test]
    fn cleanup_ephemeral_finished() {
        assert!(should_cleanup(&view(true, false, true, false, 0)));
    }

    #[test]
    fn cleanup_primary_finished_no_cleanup() {
        assert!(!should_cleanup(&view(false, false, true, false, 0)));
    }

    #[test]
    fn cleanup_ephemeral_running_no_cleanup() {
        assert!(!should_cleanup(&view(true, false, false, true, 0)));
    }

    #[test]
    fn cleanup_primary_running_no_cleanup() {
        assert!(!should_cleanup(&view(false, false, false, true, 0)));
    }
}
