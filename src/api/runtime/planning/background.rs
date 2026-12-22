use super::{DegradationPolicy, Error, Model, Request, Result};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

/// Revocable preparation of one approved model. Dropping the handle requests
/// cancellation without waiting for a native load already in progress.
#[must_use]
pub struct ModelPrewarm {
    cancel: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<Model>>>,
}

impl ModelPrewarm {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Wait on a worker, never the application's rendering or audio thread.
    pub fn wait(mut self) -> Result<Model> {
        self.worker
            .take()
            .expect("owned worker")
            .join()
            .map_err(|_| Error::Load("model prewarm worker panicked".into()))?
    }
}

impl Drop for ModelPrewarm {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.cancel();
        }
    }
}

impl Request {
    /// Load the selected weights off-thread without evicting a resident or
    /// changing models on failure. The deadline limits admission. A completed
    /// load can remain resident after cancellation and serve another waiter.
    pub fn prewarm_model(self, start_before: Instant) -> Result<ModelPrewarm> {
        if start_before <= Instant::now() {
            return Err(Error::DeadlineExceeded);
        }
        if !self.runtime.host_schedule().prewarm_allowed {
            return Err(Error::Busy);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let policy = DegradationPolicy::new([])
            .start_before(start_before)
            .cancel_when(cancel.clone());
        let worker = thread::Builder::new()
            .name("gen2-prewarm".into())
            .spawn(move || {
                policy.check()?;
                self.plan()?;
                if !self.runtime.host_schedule().prewarm_allowed {
                    return Err(Error::Busy);
                }
                let model = self.load_with_policy(&policy).result?;
                policy.check_cancelled()?;
                Ok(model)
            })
            .map_err(|error| Error::Load(format!("model prewarm: {error}")))?;
        Ok(ModelPrewarm {
            cancel,
            worker: Some(worker),
        })
    }
}
