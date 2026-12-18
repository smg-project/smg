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

/// The load reports of the replica's workers while it leads: the worker
/// crate's own load monitor over the holder's registry. It is one for the
/// replica's life, started at each take of the lead and stopped at each
/// loss of it.
///
/// While the replica leads the monitor polls every `Ready` object the
/// replica dials and publishes the reports as one snapshot. It takes the
/// load records on the workers' streams as polls ([`PushedRecords`]): a
/// worker's cache-event stream carries them, and a gRPC worker that is not
/// indexed streams them alone ([`Self::fed_by`]). The object takes each
/// verdict at once. The log carries a raise at once and a clear after
/// two clear readings. A row that one gateway alone reaches is asked for
/// no load and has no stream for its load records.
///
/// The serve runs this task, and every deciding thread holds the monitor's
/// channel from the bind. A single request's decision is given the newest
/// snapshot on it, where its document reads reports and keeps none.
pub(crate) struct LoadMonitor {
    monitor: Arc<WorkerMonitor<Members>>,
    workers: Arc<WorkerObjects>,
    lead: Arc<dyn Lead>,
    /// Where the load records on the workers' streams go: the serve's feed
    /// of those streams takes it ([`Self::fed_by`]).
    pushed: Arc<PushedRecords>,
}

/// Where the load records on the workers' streams go: the replica's load
/// monitor while this replica leads, and nowhere while it leads none.
///
/// The streams stand on every replica, and the worker crate's monitor takes
/// a pushed record whether it runs or not. So the replica's word is kept
/// here. A record that comes while the monitor runs is handed on, and the
/// monitor takes it as a poll. A record that comes while it is stopped is
/// dropped: a standby files no report, writes no verdict and starts no task
/// of the monitor's for it.
///
/// A stream's task hands a record on under a shared hold of the word.
/// [`LoadMonitor::run`] turns the word under the exclusive hold: it sets
/// it behind the monitor's start and clears it ahead of the monitor's
/// stop, so no record lands behind a stop. Nothing else takes either
/// hold, and no decision does.
pub(crate) struct PushedRecords {
    monitor: Arc<WorkerMonitor<Members>>,
    /// Whether the monitor runs.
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

    fn stream_connected(&self, worker: &Arc<dyn Worker>) {
        let runs = self.runs.read();
        if *runs {
            self.monitor.reset_pushed_verification(worker);
        }
    }
}

impl LoadMonitor {
    /// The monitor of `workers`, which polls each worker once an `every`
    /// while this replica leads. It is built stopped: [`Self::run`] starts
    /// it.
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

    /// Hands `feed`, the serve's feed of the workers' streams, the monitor's
    /// two parts in one act, ahead of the feed's first stream.
    ///
    /// The first is the sink of the load records on those streams
    /// ([`PushedRecords`]): one for the replica's life, as the monitor is.
    /// The second is the monitor's word of whose loads are wanted
    /// ([`WorkerMonitor::loads_wanted`]): those of every worker the replica
    /// dials. By it the feed opens a stream for the load records alone of a
    /// gRPC worker that is not indexed. The answer does not follow the
    /// role, so a standby opens that stream too, and [`PushedRecords`]
    /// drops its records.
    ///
    /// The feed holds both weakly, and it starts and stops nothing: the
    /// monitor's start and stop stay with [`Self::run`].
    pub(crate) fn fed_by(&self, feed: &KvFeed<Members>) {
        feed.set_load_sink(&self.pushed);
        feed.set_loads_wanted(&self.monitor);
    }

    /// The monitor's channel, for the reader of its snapshots: one channel
    /// for the replica's life. The monitor publishes on it under every
    /// lead, and publishes it empty at each lead's end.
    pub(crate) fn loads(&self) -> LoadReceiver {
        self.monitor.subscribe()
    }

    /// The reader of what the monitor's polls did and of how often an
    /// overload verdict of a worker changed, for the metrics render. It
    /// reads the worker crate's own counts at each call. The counts are the
    /// replica's and include flags changed on losing or taking the lead.
    /// The probes' count is the prober's, and the serve joins it.
    pub(crate) fn counts(&self) -> impl Fn() -> LoadTotals + Send + Sync + 'static {
        let monitor = Arc::clone(&self.monitor);
        let registry = Arc::clone(self.workers.holder().registry());
        move || LoadTotals {
            polls: monitor.poll_totals(),
            overload_flips: registry.overload_edges(),
            ..LoadTotals::default()
        }
    }

    /// Runs the load monitor while this replica leads and stops it while it
    /// leads none, until `stop` reads true. `led` is the role's word: the
    /// term this replica leads, if it leads one. The monitor runs for the
    /// whole lead, whatever the documents say: a decision over the objects
    /// reads the monitor's verdicts off them under every policy.
    ///
    /// At the word's first term the task starts the monitor
    /// ([`WorkerMonitor::start_event_loop`]) and then lets the streams'
    /// load records in ([`PushedRecords`]). At the word that nobody leads
    /// here it shuts them out, then stops the monitor and waits for the
    /// stop's end ([`WorkerMonitor::stop`]). Every task of the monitor
    /// that stands has ended then, a poll in flight with its task. The
    /// snapshot is published empty. The monitor keeps no stream records,
    /// no rank of a report and no publish that waited for its window. No
    /// object stays marked as a worker whose stream pushes. The next lead
    /// starts each worker from no report. So a replica that does not lead
    /// polls no engine for its load, and the next lead's start comes behind
    /// the last poll. This task alone starts and stops the monitor, each in
    /// its turn.
    ///
    /// One loop is not awaited: that of a group which a registration, a
    /// removal or a change of its interval ended just ahead of the stop. A
    /// tick past its fetch can still publish a report behind the stop.
    /// Each term restores eligible vetoes. A start empties the snapshot.
    /// A word that goes straight from one term to the next leaves the
    /// monitor running.
    ///
    /// The task ends at the stop alone, behind the same stop of its
    /// monitor. Once the word's teller is gone nothing leads here: the
    /// monitor is stopped the same way and the task waits for the stop. A
    /// task that is dropped ahead of its stop stops nothing: its monitor
    /// runs on until it is dropped.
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
            // No word: its teller is gone.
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
                // A short spell following can pass between reads of the role.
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
