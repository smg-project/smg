//! The load reports of the replica's workers while it leads.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::RwLock;
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::Worker,
    kv_events::PushedLoadSink,
    load::{
        monitor::{OverloadWriter, WorkerMonitor},
        state::LoadReceiver,
    },
};
use tokio::sync::watch;

use super::WorkerObjects;
use crate::{
    service::controller::metrics::LoadTotals,
    store::{LeadWord, MemoryStore},
    worker_host::{monitor_with_writer, KvFeed, Lead, Members, Objects},
};

struct Verdicts {
    holder: Arc<Objects<Members>>,
    store: Arc<MemoryStore>,
    lead: Arc<dyn Lead>,
}

impl OverloadWriter for Verdicts {
    fn version(&self) -> Option<(u64, u64)> {
        let term = self.lead.term()?;
        Some((
            term,
            self.store.with_snapshot(|world| world.spec().generation()),
        ))
    }

    fn write(&self, worker: &Arc<dyn Worker>, overloaded: bool, version: (u64, u64)) -> bool {
        let word = LeadWord {
            term: Some(version.0),
            leads: &|| self.version() == Some(version),
        };
        self.holder
            .judge_overload(&self.store, word, worker, Some(overloaded))
    }
}

pub(crate) struct LoadMonitor {
    monitor: Arc<WorkerMonitor<Members>>,
    workers: Arc<WorkerObjects>,
    lead: Arc<dyn Lead>,
    pushed: Arc<PushedRecords>,
}

/// Records are handed on under a shared hold of `runs`; [`LoadMonitor::run`] sets it after the
/// monitor's start and clears it before the stop under the exclusive hold.
pub(crate) struct PushedRecords {
    monitor: Arc<WorkerMonitor<Members>>,
    runs: RwLock<bool>,
}

impl PushedLoadSink for PushedRecords {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
    ) {
        let runs = self.runs.read();
        if *runs {
            self.monitor
                .apply_pushed_load(worker, dp_rank, record, received_at);
        }
    }

    fn push_load_sent_by(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        received_at: Instant,
        sent_by: Instant,
    ) {
        let runs = self.runs.read();
        if *runs {
            self.monitor
                .apply_pushed_load_sent_by(worker, dp_rank, record, received_at, sent_by);
        }
    }

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        let runs = self.runs.read();
        if *runs {
            self.monitor.reset_pushed_verification(worker);
        }
    }

    fn stream_ended(&self, worker: &Arc<dyn Worker>, last: Instant) {
        let runs = self.runs.read();
        if *runs {
            self.monitor.end_pushed_stream(worker, last);
        }
    }

    fn stream_retired(&self, worker: &Arc<dyn Worker>) {
        let runs = self.runs.read();
        if *runs {
            self.monitor.retire_pushed_loads(worker);
        }
    }

    fn stream_retired_if(&self, worker: &Arc<dyn Worker>, expected_seq: Option<u64>) {
        let runs = self.runs.read();
        if *runs {
            self.monitor.retire_pushed_loads_if(worker, expected_seq);
        }
    }
}

impl LoadMonitor {
    /// It is built stopped: [`Self::run`] starts it.
    pub(crate) fn new(workers: &Arc<WorkerObjects>, every: Duration, lead: Arc<dyn Lead>) -> Self {
        let writer = Verdicts {
            holder: workers.holder(),
            store: workers.store(),
            lead: Arc::clone(&lead),
        };
        let monitor = monitor_with_writer(&workers.holder(), every, Some(Box::new(writer)));
        Self {
            pushed: Arc::new(PushedRecords {
                monitor: Arc::clone(&monitor),
                runs: RwLock::new(false),
            }),
            monitor,
            workers: Arc::clone(workers),
            lead,
        }
    }

    /// The feed holds the sink and `loads_wanted` weakly, and starts and stops nothing.
    pub(crate) fn fed_by(&self, feed: &KvFeed<Members>) {
        feed.set_load_sink(&self.pushed);
        feed.set_loads_wanted(&self.monitor);
    }

    pub(crate) fn loads(&self) -> LoadReceiver {
        self.monitor.subscribe()
    }

    pub(crate) fn counts(&self) -> impl Fn() -> LoadTotals + Send + Sync + 'static {
        let monitor = Arc::clone(&self.monitor);
        let registry = Arc::clone(self.workers.holder().registry());
        move || LoadTotals {
            polls: monitor.poll_totals(),
            overload_flips: registry.overload_edges(),
            ..LoadTotals::default()
        }
    }

    /// The task ends only at `stop`; a task dropped ahead of its stop stops nothing, and its
    /// monitor runs on until dropped. A change straight from one term to the next
    /// leaves the monitor running.
    pub(crate) async fn run(
        &self,
        mut stop: watch::Receiver<bool>,
        mut led: watch::Receiver<Option<u64>>,
    ) {
        let stopped = async {
            let _ = stop.wait_for(|stop| *stop).await;
        };
        tokio::pin!(stopped);
        loop {
            let leads = tokio::select! {
                biased;
                () = &mut stopped => return,
                told = led.wait_for(Option::is_some) => told.is_ok(),
            };
            if !leads {
                break;
            }
            let holder = self.workers.holder();
            let store = self.workers.store();
            let mut starting = true;
            let told = loop {
                holder.reset_overload(&store, Some(self.lead.as_ref()));
                if starting {
                    self.monitor.start_event_loop();
                    *self.pushed.runs.write() = true;
                    starting = false;
                }
                let changed = tokio::select! {
                    biased;
                    () = &mut stopped => break None,
                    changed = led.changed() => changed,
                };
                if changed.is_err() {
                    break Some(false);
                }
                if led.borrow_and_update().is_none() {
                    break Some(true);
                }
            };
            // Ahead of the stop: a record that came behind it would file a
            // report and start a task the stop no longer ends.
            *self.pushed.runs.write() = false;
            self.monitor.stop().await;
            holder.reset_overload(&store, None);
            match told {
                None => return,
                Some(true) => {}
                Some(false) => break,
            }
        }
        stopped.await;
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/worker_objects/load_monitor/tests.rs"]
mod tests;
