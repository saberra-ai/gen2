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
    pub paused: bool,
    pub runnable: bool,
    pub last_used: Instant,
}

impl super::ChatRuntime {
    /// Snapshot the scheduling-relevant fields.
    pub(super) fn schedule_view(&self) -> ScheduleView {
        ScheduleView {
            ephemeral: self.workload.is_system_task(),
            background: !matches!(self.workload, super::WorkloadKind::PrimaryChat),
            finished: self.state.is_terminal(),
            paused: self.state.is_paused(),
            runnable: self.state.is_runnable(),
            idle: self.state.is_terminal() || matches!(self.state, super::ChatRunState::Idle),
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

/// Pick the eviction target: the chat with the oldest `last_used` timestamp.
///
pub(super) fn pick_eviction_target(views: &HashMap<String, ScheduleView>) -> Option<String> {
    views
        .iter()
        .filter(|(_, v)| v.idle)
        .min_by_key(|(k, v)| (v.last_used, *k))
        .map(|(k, _)| k.clone())
}

const BACKGROUND_AGE: std::time::Duration = std::time::Duration::from_millis(64);

fn rank<'a>(now: Instant, id: &'a str, view: &ScheduleView) -> (bool, Instant, &'a str) {
    let aged = now.duration_since(view.last_used) >= BACKGROUND_AGE;
    (view.background && !aged, view.last_used, id)
}

pub(super) fn tick_order(views: &HashMap<String, ScheduleView>) -> Vec<String> {
    let now = Instant::now();
    let mut entries: Vec<_> = views
        .iter()
        .filter(|(_, view)| view.runnable && !view.finished && !view.paused)
        .collect();
    entries.sort_unstable_by_key(|(id, view)| rank(now, id, view));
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
        assert!(rank(now, "old", &old) < rank(now, "primary", &primary));
        assert!(rank(now, "primary", &primary) < rank(now, "recent", &recent));
        assert!(rank(now, "a", &primary) < rank(now, "b", &primary));
    }

    #[test]
    fn tick_order_empty() {
        let m: HashMap<String, ScheduleView> = HashMap::new();
        assert!(tick_order(&m).is_empty());
    }

    #[test]
    fn tick_order_filters_paused_finished_no_puller() {
        let mut m = HashMap::new();
        m.insert("paused".into(), view(false, true, false, true, 0));
        m.insert("finished".into(), view(false, false, true, true, 0));
        m.insert("no_puller".into(), view(false, false, false, false, 0));
        assert!(tick_order(&m).is_empty());
    }

    #[test]
    fn tick_order_primary_before_ephemeral() {
        let mut m = HashMap::new();
        m.insert("eph1".into(), view(true, false, false, true, 0));
        m.insert("primary".into(), view(false, false, false, true, 0));
        m.insert("eph2".into(), view(true, false, false, true, 0));
        let order = tick_order(&m);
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
        let order = tick_order(&m);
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
        let order = tick_order(&m);
        assert_eq!(order.len(), 2);
    }

    #[test]
    fn tick_order_all_primary() {
        let mut m = HashMap::new();
        m.insert("p1".into(), view(false, false, false, true, 0));
        m.insert("p2".into(), view(false, false, false, true, 0));
        let order = tick_order(&m);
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
