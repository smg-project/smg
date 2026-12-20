//! Reconciles discovered gRPC workers' cache-event signals and KV-index lanes in place behind a
//! spec reload without emitting per-worker membership epochs.

use std::{convert::Infallible, future, sync::Arc, time::Duration};

use tokio::{sync::watch, time};
use tracing::info;

use crate::{
    store::MemoryStore,
    worker_host::{Members, Objects},
};

pub(super) struct EventSignals {
    objects: Arc<Objects<Members>>,
    store: Arc<MemoryStore>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Passed {
    moved: usize,
}

impl EventSignals {
    pub(super) fn new(objects: &Arc<Objects<Members>>, store: &Arc<MemoryStore>) -> Self {
        Self {
            objects: Arc::clone(objects),
            store: Arc::clone(store),
        }
    }

    /// Run one pass at a time; drop with the provider to cancel a wait.
    pub(super) async fn run(
        &self,
        mut entered: watch::Receiver<u64>,
        pause: Duration,
    ) -> Infallible {
        loop {
            // Mark the generation seen first so a change during the pass triggers another wake.
            let generation = *entered.borrow_and_update();
            self.passed(generation, true);
            tokio::select! {
                biased;
                () = told(&mut entered) => continue,
                () = time::sleep(pause) => {}
            }
            self.passed(generation, false);
            told(&mut entered).await;
        }
    }

    fn passed(&self, generation: u64, once_more: bool) {
        let passed = self.pass();
        if passed.moved > 0 {
            info!(
                generation,
                moved = passed.moved,
                once_more,
                "found workers' rows state their cache-event signal again under the spec in force"
            );
        }
    }

    fn pass(&self) -> Passed {
        Passed {
            moved: self.objects.restate_event_signals(&self.store),
        }
    }
}

async fn told(entered: &mut watch::Receiver<u64>) {
    if entered.changed().await.is_err() {
        future::pending::<()>().await;
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/event_signal/tests.rs"]
mod tests;
