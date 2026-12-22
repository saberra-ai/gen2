use super::{Priority, scheduler::BACKGROUND_AGE};
use crate::planning::GpuPermitStats;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

const HOST_HANDOFF: Duration = Duration::from_micros(64);

#[derive(Default, Debug)]
pub(crate) struct Device(Mutex<State>);

#[derive(Default, Debug)]
struct State {
    stats: GpuPermitStats,
    waiters: VecDeque<Waiter>,
}

#[derive(Debug)]
struct Waiter {
    thread: Thread,
    priority: Priority,
    retrieval: bool,
    since: Instant,
    resume_at: Option<Instant>,
}

impl Device {
    pub(super) fn acquire_image(
        self: &Arc<Self>,
        cancel: &crate::image::ImageCanceller,
    ) -> Result<Permit, crate::image::ImageError> {
        let mut client = Client::new(self.clone());
        while !cancel.is_cancelled() {
            if let Some(permit) = client.try_acquire(Priority::Background) {
                return Ok(permit);
            }
            thread::park_timeout(client.wait_timeout(Duration::from_millis(10)));
        }
        Err(crate::image::ImageError::Cancelled)
    }

    #[cfg(any(feature = "backend-llamacpp", test))]
    pub(crate) fn acquire_utility(self: &Arc<Self>) -> Permit {
        let mut client = Client::new(self.clone());
        client.retrieval = true;
        loop {
            if let Some(permit) = client.try_acquire(Priority::Background) {
                return permit;
            }
            thread::park_timeout(client.wait_timeout(BACKGROUND_AGE));
        }
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(super) fn try_prepare_context(self: &Arc<Self>) -> crate::Result<Permit> {
        Client::new(self.clone())
            .try_acquire(Priority::Background)
            .ok_or(crate::Error::Busy)
    }

    pub(crate) fn stats(&self) -> GpuPermitStats {
        let state = self.0.lock().unwrap();
        GpuPermitStats {
            waiters: state.waiters.len(),
            ..state.stats
        }
    }
}

impl State {
    fn next(&self, now: Instant) -> Option<usize> {
        self.waiters
            .iter()
            .position(|waiter| {
                waiter.priority == Priority::Foreground
                    || now.duration_since(waiter.since) >= BACKGROUND_AGE
            })
            .or_else(|| (!self.waiters.is_empty()).then_some(0))
    }

    fn wake_next(&self) {
        if !self.stats.busy
            && let Some(index) = self.next(Instant::now())
        {
            self.waiters[index].thread.unpark();
        }
    }
}

pub(super) struct Client {
    device: Arc<Device>,
    thread: Thread,
    waiting: bool,
    retrieval: bool,
    retry_at: Option<Instant>,
}

impl Client {
    pub fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            thread: thread::current(),
            waiting: false,
            retrieval: false,
            retry_at: None,
        }
    }

    pub fn try_acquire(&mut self, priority: Priority) -> Option<Permit> {
        self.acquire_at(priority, Instant::now)
    }

    fn acquire_at(&mut self, priority: Priority, now: impl FnOnce() -> Instant) -> Option<Permit> {
        let mut state = self.device.0.lock().unwrap();
        let started = now();
        self.retry_at = None;
        let mut waited_since = None;
        if state.stats.busy || !state.waiters.is_empty() {
            let index = if self.waiting {
                let index = self.index(&state);
                state.waiters[index].priority = priority;
                index
            } else {
                state.waiters.push_back(Waiter {
                    thread: self.thread.clone(),
                    priority,
                    retrieval: self.retrieval,
                    since: started,
                    resume_at: None,
                });
                state.waiters.len() - 1
            };
            if state.stats.busy || state.next(started) != Some(index) {
                self.waiting = true;
                state.stats.peak_waiters = state.stats.peak_waiters.max(state.waiters.len());
                state.wake_next();
                return None;
            }
            if priority == Priority::Background
                && let Some(deadline) = state.waiters[index].resume_at
                && started < deadline
            {
                self.waiting = true;
                self.retry_at = Some(deadline);
                drop(state);
                tracing::debug!(target: "gen2::scheduler", remaining_us = deadline.duration_since(started).as_micros() as u64, "waiting for foreground handoff");
                return None;
            }
            let waiter = state.waiters.remove(index).unwrap();
            waited_since = self.waiting.then_some(waiter.since);
            self.waiting = false;
        }
        let stats = &mut state.stats;
        stats.busy = true;
        stats.grants += 1;
        stats.retrieval_grants += u64::from(self.retrieval);
        let wait_us = waited_since.map_or(0, |since| {
            let delay = started.duration_since(since).as_micros() as u64;
            stats.contended_grants += 1;
            stats.wait_us = stats.wait_us.saturating_add(delay);
            stats.max_wait_us = stats.max_wait_us.max(delay);
            delay
        });
        drop(state);
        Some(Permit {
            device: self.device.clone(),
            wait_us,
            started,
            foreground: priority == Priority::Foreground,
            foreground_completion: None,
        })
    }

    pub fn wait_timeout(&self, idle: Duration) -> Duration {
        self.retry_at.map_or(idle, |deadline| {
            idle.min(deadline.saturating_duration_since(Instant::now()))
        })
    }

    fn index(&self, state: &State) -> usize {
        state
            .waiters
            .iter()
            .position(|waiter| waiter.thread.id() == self.thread.id())
            .unwrap()
    }

    pub fn withdraw(&mut self) {
        if self.waiting {
            let mut state = self.device.0.lock().unwrap();
            let index = self.index(&state);
            let since = state.waiters.remove(index).unwrap().since;
            self.waiting = false;
            state.stats.withdrawals += 1;
            state.stats.withdrawn_wait_us = state
                .stats
                .withdrawn_wait_us
                .saturating_add(since.elapsed().as_micros() as u64);
            state.wake_next();
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.withdraw();
    }
}

pub(crate) struct Permit {
    device: Arc<Device>,
    wait_us: u64,
    started: Instant,
    foreground: bool,
    pub foreground_completion: Option<Instant>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut state = self.device.0.lock().unwrap();
        let now = Instant::now();
        let duration_us = now.duration_since(self.started).as_micros() as u64;
        if self.foreground && self.foreground_completion.is_none() {
            for waiter in state.waiters.iter_mut().filter(|w| w.retrieval) {
                waiter.resume_at = Some((now + HOST_HANDOFF).min(waiter.since + BACKGROUND_AGE));
            }
        }
        if let Some(completion) = self.foreground_completion {
            for waiter in &mut state.waiters {
                if waiter.priority == Priority::Background {
                    waiter.resume_at.get_or_insert(
                        (completion + HOST_HANDOFF).min(waiter.since + BACKGROUND_AGE),
                    );
                }
            }
        }
        state.stats.busy = false;
        state.stats.held_us = state.stats.held_us.saturating_add(duration_us);
        state.stats.max_held_us = state.stats.max_held_us.max(duration_us);
        state.wake_next();
        drop(state);
        tracing::debug!(target: "gen2::scheduler", foreground_eos = self.foreground_completion.is_some(), permit_wait_us = self.wait_us, permit_duration_us = duration_us, "compute permit released");
    }
}

#[test]
fn repeated_permit_polls_count_one_wait_and_separate_abandonment_from_service() {
    let device = Arc::new(Device::default());
    let mut owner = Client::new(device.clone());
    let active = owner.try_acquire(Priority::Foreground).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut peer = Client::new(device.clone());
            for _ in 0..5 {
                assert!(peer.try_acquire(Priority::Foreground).is_none());
            }
            let stats = device.stats();
            assert!(stats.busy);
            assert_eq!((stats.grants, stats.waiters, stats.peak_waiters), (1, 1, 1));
            peer.withdraw();
            peer.withdraw();
            let stats = device.stats();
            assert_eq!(
                (stats.withdrawals, stats.waiters, stats.contended_grants),
                (1, 0, 0)
            );
            assert!(peer.try_acquire(Priority::Foreground).is_none());
            drop(active);
            let next = peer.try_acquire(Priority::Foreground).unwrap();
            assert_eq!(device.stats().contended_grants, 1);
            drop(next);
        });
    });
    let done = device.stats();
    assert_eq!(done.grants, 2);
    assert_eq!(done.withdrawals, 1);
    assert_eq!(done.waiters, 0);
    assert!(!done.busy);
    assert_eq!(done.wait_us, done.max_wait_us);
    assert!(done.held_us >= done.max_held_us);
}

#[cfg(test)]
mod tests {
    use super::Priority::{Background, Foreground};
    use super::*;

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn preparation_never_leaves_a_gpu_waiter() {
        let device = Arc::new(Device::default());
        let guard = Client::new(device.clone())
            .try_acquire(Priority::Foreground)
            .unwrap();
        assert!(matches!(
            device.try_prepare_context(),
            Err(crate::Error::Busy)
        ));
        assert_eq!(device.stats().waiters, 0);
        drop(guard);
        let preparation = device.try_prepare_context().unwrap();
        assert!(device.stats().busy);
        drop(preparation);
        assert!(!device.stats().busy);
    }

    fn client_with_distinct_thread_id(device: &Arc<Device>) -> Client {
        let device = device.clone();
        thread::spawn(move || Client::new(device)).join().unwrap()
    }

    #[test]
    fn a_foreground_continuation_can_pass_waiting_retrieval_until_it_ages() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut worker = client_with_distinct_thread_id(&device);
        worker.retrieval = true;
        let start = Instant::now();
        let active = owner.acquire_at(Foreground, || start).unwrap();
        assert!(worker.acquire_at(Background, || start).is_none());
        drop(active);
        assert!(worker.acquire_at(Background, || start).is_none());
        assert!(worker.retry_at.unwrap() <= start + BACKGROUND_AGE);
        drop(owner.acquire_at(Foreground, || start).unwrap());
        let limit = start + BACKGROUND_AGE;
        assert!(owner.acquire_at(Foreground, || limit).is_none());
        drop(worker.acquire_at(Background, || limit).unwrap());
        drop(owner.acquire_at(Foreground, || limit).unwrap());
        assert_eq!(device.stats().retrieval_grants, 1);
        assert_eq!(device.stats().waiters, 0);
    }

    #[test]
    fn a_dedicated_worker_parks_away_from_the_controller_and_releases_the_device() {
        let device = Arc::new(Device::default());
        let mut controller = Client::new(device.clone());
        let active = controller.try_acquire(Foreground).unwrap();
        let worker = device.clone();
        let waiting = thread::spawn(move || drop(worker.acquire_utility()));
        let start = Instant::now();
        while device.stats().waiters == 0 {
            assert!(start.elapsed() < Duration::from_secs(5));
            thread::yield_now();
        }
        assert_eq!(device.stats().retrieval_grants, 0);
        drop(active);
        waiting.join().unwrap();
        let stats = device.stats();
        assert_eq!((stats.retrieval_grants, stats.contended_grants), (1, 1));
        assert!(!stats.busy && stats.waiters == 0);
        assert!(controller.try_acquire(Foreground).is_some());
    }

    #[test]
    fn foreground_completion_defers_queued_background_once_and_allows_primary() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut peer = client_with_distinct_thread_id(&device);
        let start = Instant::now();
        let mut active = owner.acquire_at(Foreground, || start).unwrap();
        assert!(peer.acquire_at(Background, || start).is_none());
        active.foreground_completion = Some(start);
        drop(active);
        let midway = start + HOST_HANDOFF / 2;
        assert!(peer.acquire_at(Background, || midway).is_none());
        assert!(!device.stats().busy);
        let mut next = owner.acquire_at(Foreground, || midway).unwrap();
        next.foreground_completion = Some(midway);
        drop(next);
        let served = peer
            .acquire_at(Background, || start + HOST_HANDOFF)
            .unwrap();
        drop(served);
        assert_eq!(device.stats().contended_grants, 1);
    }

    #[test]
    fn completion_keeps_the_original_background_age_limit() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut peer = client_with_distinct_thread_id(&device);
        let start = Instant::now();
        let mut active = owner.acquire_at(Foreground, || start).unwrap();
        assert!(peer.acquire_at(Background, || start).is_none());
        let aged = start + BACKGROUND_AGE;
        active.foreground_completion = Some(aged - HOST_HANDOFF / 2);
        drop(active);
        assert!(owner.acquire_at(Foreground, || aged).is_none());
        assert!(peer.acquire_at(Background, || aged).is_some());
    }

    #[test]
    fn host_handoff_only_delays_existing_background_waiters() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut peer = client_with_distinct_thread_id(&device);
        let now = Instant::now();
        let mut active = owner.acquire_at(Foreground, || now).unwrap();
        active.foreground_completion = Some(now);
        drop(active);
        drop(peer.acquire_at(Background, || now).unwrap());

        let mut active = owner.acquire_at(Foreground, || now).unwrap();
        assert!(peer.acquire_at(Background, || now).is_none());
        active.foreground_completion = Some(now);
        drop(active);
        assert!(peer.acquire_at(Background, || now).is_none());
        assert!(peer.wait_timeout(Duration::from_secs(1)) <= HOST_HANDOFF);
        drop(peer.acquire_at(Foreground, || now).unwrap());
        assert_eq!(
            peer.wait_timeout(Duration::from_secs(1)),
            Duration::from_secs(1)
        );
    }

    #[test]
    fn withdrawing_during_handoff_leaves_no_reservation() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut peer = client_with_distinct_thread_id(&device);
        let now = Instant::now();
        let mut active = owner.acquire_at(Foreground, || now).unwrap();
        assert!(peer.acquire_at(Background, || now).is_none());
        active.foreground_completion = Some(now);
        drop(active);
        assert!(peer.acquire_at(Background, || now).is_none());
        peer.withdraw();
        let stats = device.stats();
        assert!(!stats.busy);
        assert_eq!((stats.withdrawals, stats.waiters, stats.grants), (1, 0, 1));
        assert!(peer.acquire_at(Background, || now).is_some());
    }

    #[test]
    fn foreground_reacquires_until_background_reaches_its_original_age_limit() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut background = client_with_distinct_thread_id(&device);
        let start = Instant::now();
        let before = start + BACKGROUND_AGE - Duration::from_nanos(1);
        let active = owner.acquire_at(Foreground, || start).unwrap();
        assert!(background.acquire_at(Background, || start).is_none());
        drop(active);
        let again = owner.acquire_at(Foreground, || before).unwrap();
        let stats = device.stats();
        assert_eq!(
            (stats.waiters, stats.peak_waiters, stats.contended_grants),
            (1, 1, 0)
        );
        assert!(background.acquire_at(Background, || before).is_none());
        drop(again);
        let aged = start + BACKGROUND_AGE;
        assert!(owner.acquire_at(Foreground, || aged).is_none());
        let served = background.acquire_at(Background, || aged).unwrap();
        assert_eq!(device.stats().wait_us, BACKGROUND_AGE.as_micros() as u64);
        drop(served);
        assert!(owner.acquire_at(Foreground, || aged).is_some());
    }

    #[test]
    fn refreshed_priorities_preserve_fifo_and_withdrawal_releases_the_next_waiter() {
        for priority in [Foreground, Background] {
            let device = Arc::new(Device::default());
            let mut owner = Client::new(device.clone());
            let mut first = client_with_distinct_thread_id(&device);
            let mut second = client_with_distinct_thread_id(&device);
            let now = Instant::now();
            let active = owner.acquire_at(Foreground, || now).unwrap();
            assert!(first.acquire_at(Background, || now).is_none());
            assert!(second.acquire_at(priority, || now).is_none());
            assert!(first.acquire_at(priority, || now).is_none());
            drop(active);
            assert!(second.acquire_at(priority, || now).is_none());
            first.withdraw();
            assert!(second.acquire_at(priority, || now).is_some());
            assert_eq!(device.stats().waiters, 0);
        }
    }

    #[test]
    fn demoted_waiter_yields_an_idle_device_to_the_remaining_foreground() {
        let device = Arc::new(Device::default());
        let mut owner = Client::new(device.clone());
        let mut first = client_with_distinct_thread_id(&device);
        let now = Instant::now();
        let active = owner.acquire_at(Foreground, || now).unwrap();
        assert!(first.acquire_at(Foreground, || now).is_none());
        thread::scope(|scope| {
            let (queued, ready) = std::sync::mpsc::channel();
            let (acquired, done) = std::sync::mpsc::channel();
            let shared = device.clone();
            scope.spawn(move || {
                let mut second = Client::new(shared);
                assert!(second.acquire_at(Foreground, || now).is_none());
                queued.send(()).unwrap();
                thread::park_timeout(Duration::from_secs(5));
                acquired
                    .send(second.acquire_at(Foreground, || now).is_some())
                    .unwrap();
            });
            ready.recv().unwrap();
            drop(active);
            assert!(first.acquire_at(Background, || now).is_none());
            assert!(done.recv_timeout(Duration::from_secs(2)).unwrap());
        });
        assert!(first.acquire_at(Background, || now).is_some());
    }
}
