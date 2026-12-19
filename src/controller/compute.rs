use crate::planning::GpuPermitStats;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};
use std::time::Instant;

#[derive(Default, Debug)]
pub(super) struct Device(Mutex<State>);

#[derive(Default, Debug)]
struct State {
    stats: GpuPermitStats,
    waiters: VecDeque<Thread>,
}

impl Device {
    pub(super) fn stats(&self) -> GpuPermitStats {
        let state = self.0.lock().unwrap();
        GpuPermitStats {
            waiters: state.waiters.len(),
            ..state.stats
        }
    }
}

impl State {
    fn wake_next(&self) {
        if !self.stats.busy
            && let Some(thread) = self.waiters.front()
        {
            thread.unpark();
        }
    }
}

pub(super) struct Client {
    device: Arc<Device>,
    thread: Thread,
    waiting: Option<Instant>,
}

impl Client {
    pub fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            thread: thread::current(),
            waiting: None,
        }
    }

    pub fn try_acquire(&mut self) -> Option<Permit> {
        let mut state = self.device.0.lock().unwrap();
        if state.stats.busy
            || state
                .waiters
                .front()
                .is_some_and(|thread| thread.id() != self.thread.id())
        {
            if self.waiting.is_none() {
                self.waiting = Some(Instant::now());
                state.waiters.push_back(self.thread.clone());
                state.stats.peak_waiters = state.stats.peak_waiters.max(state.waiters.len());
            }
            return None;
        }
        state.waiters.pop_front();
        let started = Instant::now();
        let stats = &mut state.stats;
        stats.busy = true;
        stats.grants += 1;
        let wait_us = self.waiting.take().map_or(0, |since| {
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
        })
    }

    pub fn withdraw(&mut self) {
        if let Some(since) = self.waiting.take() {
            let mut state = self.device.0.lock().unwrap();
            state
                .waiters
                .retain(|thread| thread.id() != self.thread.id());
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

pub(super) struct Permit {
    device: Arc<Device>,
    wait_us: u64,
    started: Instant,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut state = self.device.0.lock().unwrap();
        let duration_us = self.started.elapsed().as_micros() as u64;
        state.stats.busy = false;
        state.stats.held_us = state.stats.held_us.saturating_add(duration_us);
        state.stats.max_held_us = state.stats.max_held_us.max(duration_us);
        state.wake_next();
        drop(state);
        tracing::debug!(target: "gen2::scheduler", permit_wait_us = self.wait_us, permit_duration_us = duration_us, "compute permit released");
    }
}

#[test]
fn repeated_permit_polls_count_one_wait_and_separate_abandonment_from_service() {
    let device = Arc::new(Device::default());
    let mut owner = Client::new(device.clone());
    let active = owner.try_acquire().unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut peer = Client::new(device.clone());
            for _ in 0..5 {
                assert!(peer.try_acquire().is_none());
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
            assert!(peer.try_acquire().is_none());
            drop(active);
            let next = peer.try_acquire().unwrap();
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
