use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};
use std::time::Instant;

#[derive(Default, Debug)]
pub(super) struct Device(Mutex<State>);

#[derive(Default, Debug)]
struct State {
    busy: bool,
    waiters: VecDeque<Thread>,
}

impl State {
    fn wake_next(&self) {
        if !self.busy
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
        if state.busy
            || state
                .waiters
                .front()
                .is_some_and(|thread| thread.id() != self.thread.id())
        {
            if self.waiting.is_none() {
                self.waiting = Some(Instant::now());
                state.waiters.push_back(self.thread.clone());
            }
            return None;
        }
        state.waiters.pop_front();
        state.busy = true;
        drop(state);
        Some(Permit {
            device: self.device.clone(),
            wait_us: self
                .waiting
                .take()
                .map_or(0, |t| t.elapsed().as_micros() as u64),
            started: Instant::now(),
        })
    }

    pub fn withdraw(&mut self) {
        if self.waiting.take().is_some() {
            let mut state = self.device.0.lock().unwrap();
            state
                .waiters
                .retain(|thread| thread.id() != self.thread.id());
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
        let duration_us = self.started.elapsed().as_micros() as u64;
        let mut state = self.device.0.lock().unwrap();
        state.busy = false;
        state.wake_next();
        drop(state);
        tracing::debug!(target: "gen2::scheduler", permit_wait_us = self.wait_us, permit_duration_us = duration_us, "compute permit released");
    }
}
