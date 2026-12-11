//! The health probes of the replica's workers while it leads, and the
//! replica's count of them.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    health::{
        manager::{WorkerManager, WorkerManagerConfig},
        port::{HealthSink, ProbeAnswer},
    },
    jobs::WorkerJobs,
    registry::{WorkerId as ObjectId, WorkerRegistry},
    settings::UnhealthyRemovalScope,
    worker::{ConnectionMode, HealthCheckConfig, WorkerStatus as ObjectStatus, WorkerType},
};
use tokio::sync::watch;

use super::{ElectedLead, WorkerObjects};
use crate::{
    service::{
        controller::{metrics::ProbeTotals, replication::standby::Lag},
        elector::Fence,
    },
    worker_host::{HealthAdapter, Lead, Members},
};

/// The probes that completed on this replica, by the worker type of the
/// object probed and by result.
///
/// The worker crate's health loop counts each probe on the recorder of its
/// process, and a controller installs none. So the prober counts each
/// outcome its loops say, and the admin listener renders the count on the
/// controller's own recorder, under the worker crate's name for it.
#[derive(Debug, Default)]
struct ProbeCounts {
    /// In the order of [`ProbeTotals::TYPES`], then failed and passed.
    counts: [[AtomicU64; 2]; 4],
}

impl ProbeCounts {
    fn count(&self, worker_type: WorkerType, passed: bool) {
        self.counts[ProbeTotals::slot(worker_type)][usize::from(passed)]
            .fetch_add(1, Ordering::Relaxed);
    }

    fn totals(&self) -> ProbeTotals {
        ProbeTotals {
            counts: self.counts.each_ref().map(|results| {
                results
                    .each_ref()
                    .map(|count| count.load(Ordering::Relaxed))
            }),
        }
    }
}

/// A term's sink behind the count. Each outcome the loop says is counted
/// under the type of the object it names, then handed on unchanged.
///
/// The worker crate counts an outcome ahead of its sink's answer, so one
/// that comes back behind its term's end counts here too. The loop names
/// an object by its id alone: an outcome of an object that left the
/// registry since its probe started has no type to read, and is not
/// counted.
struct Counted {
    sink: Arc<HealthAdapter<Members>>,
    registry: Arc<WorkerRegistry<Members>>,
    counts: Arc<ProbeCounts>,
}

impl HealthSink for Counted {
    fn probe_outcome(
        &self,
        worker_id: &ObjectId,
        passed: bool,
        revision: u64,
        launched: ObjectStatus,
    ) -> ProbeAnswer {
        if let Some(worker) = self.registry.get(worker_id) {
            self.counts.count(*worker.worker_type(), passed);
        }
        self.sink
            .probe_outcome(worker_id, passed, revision, launched)
    }

    fn connected(
        &self,
        worker_id: &ObjectId,
        revision: u64,
    ) -> Option<(ObjectStatus, ObjectStatus)> {
        self.sink.connected(worker_id, revision)
    }

    fn liveness_moved(&self, worker_id: &ObjectId, revision: u64) {
        self.sink.liveness_moved(worker_id, revision);
    }
}

/// The probes of the replica's workers while it leads: the worker crate's
/// health loop over the holder's registry. Each outcome moves the
/// worker's object, and the health adapter tells the store the status
/// that stands, under the term this replica leads.
///
/// The loop probes what the holder holds. The registry tells it of each
/// object laid, replaced and ended, and nothing here reads a row. An object
/// carries its row's health policy: the row sets its own interval, timeout
/// and thresholds, and a row whose policy turns probes off is not probed.
/// A probe removes no row: a row leaves by its maker.
///
/// A row keeps its probe times across a change of leader. A term's loop
/// arms each row that carries a verdict by the row's own grid
/// ([`first_due`]), which every replica holds, and probes at once a row
/// whose point found no loop.
///
/// The loop asks the replica's discovery queue for a label refresh where a
/// worker comes into service ([`Self::asking`]). It asks for no removal:
/// the configuration turns those off.
pub(crate) struct Prober {
    workers: Arc<WorkerObjects>,
    fence: Arc<Fence>,
    /// The standby's lag: when this replica last heard a leader.
    lag: Arc<Lag>,
    config: WorkerManagerConfig,
    /// The probes that completed here, through every term.
    counts: Arc<ProbeCounts>,
    /// The queue of the replica's discovery, where it has one: each
    /// term's loop asks it for a label refresh.
    jobs: Option<Arc<dyn WorkerJobs>>,
}

impl Prober {
    /// The probes of `workers` under `fence`. None runs before
    /// [`Self::run`]. `lag` is the lag this replica's standby writes: a
    /// term's loop reads in it when a leader was last heard.
    pub(crate) fn new(workers: Arc<WorkerObjects>, fence: Arc<Fence>, lag: Arc<Lag>) -> Self {
        Self {
            workers,
            fence,
            lag,
            config: WorkerManagerConfig {
                // Every object carries its row's interval, so no object
                // reads this one.
                default_check_interval_secs: HealthCheckConfig::default().check_interval_secs,
                remove_unhealthy: UnhealthyRemovalScope::Disabled,
            },
            counts: Arc::default(),
            jobs: None,
        }
    }

    /// The prober whose loops ask `jobs`, the queue of the replica's
    /// discovery, for a label refresh where a worker comes into service.
    /// A worker that answers its probes again may be another engine
    /// process at its address, and the queue has the worker's source
    /// register it again. A replica with no discovery found no worker, and
    /// its loops ask nothing.
    #[must_use]
    #[cfg_attr(
        not(feature = "discovery"),
        expect(dead_code, reason = "the queue of a discovery alone is asked")
    )]
    pub(crate) fn asking(mut self, jobs: Arc<dyn WorkerJobs>) -> Self {
        self.jobs = Some(jobs);
        self
    }

    /// The reader of the probes that completed on this replica, for the
    /// metrics render: by worker type and result, read at each call. The
    /// count is the replica's: it grows through every term the replica
    /// leads and stands still while it leads none.
    pub(crate) fn counts(&self) -> impl Fn() -> ProbeTotals + Send + Sync + 'static {
        let counts = Arc::clone(&self.counts);
        move || counts.totals()
    }

    /// Runs one loop a term this replica leads and none while it leads
    /// none, until `stop` reads true. `led` is the role's word: the term
    /// this replica leads, if it leads one.
    ///
    /// A term is one value of the word, so a take under another term is
    /// another word however soon it follows a release. The loop of a term
    /// that ended is told to end, and its end is awaited before the next
    /// starts: two loops never run at once.
    ///
    /// An outcome that comes back behind its term's end moves nothing.
    /// The term's adapter asks the lead ([`ElectedLead`]) before it hands
    /// the outcome on and again under the object's lock, and the store
    /// asks it once more behind its own lock. A move the store takes no
    /// word of is taken back in the tell's own turn of the object's lock:
    /// the object takes the status its row holds.
    ///
    /// The task ends at the stop alone. Once the word's teller is gone
    /// nothing leads here: the loop ends and the task waits for the stop.
    pub(crate) async fn run(
        &self,
        mut stop: watch::Receiver<bool>,
        mut led: watch::Receiver<Option<u64>>,
    ) {
        let lead: Arc<dyn Lead> = Arc::new(ElectedLead::new(Arc::clone(&self.fence), led.clone()));
        let stopped = async {
            let _ = stop.wait_for(|stop| *stop).await;
        };
        tokio::pin!(stopped);
        // When this replica's last loop ended: it served every row's grid
        // until then.
        let mut ended = None;
        loop {
            let term = tokio::select! {
                biased;
                () = &mut stopped => return,
                told = led.wait_for(Option::is_some) => told.ok().and_then(|term| *term),
            };
            // No term: the word's teller is gone.
            let Some(term) = term else { break };
            let mut probes = self.start(Arc::clone(&lead), term, ended);
            // `None` at the stop, else whether the word still has its
            // teller.
            let told = tokio::select! {
                biased;
                () = &mut stopped => None,
                told = led.wait_for(|led| *led != Some(term)) => Some(told.is_ok()),
            };
            probes.shutdown().await;
            ended = Some(clock());
            match told {
                None => return,
                Some(true) => {}
                Some(false) => break,
            }
        }
        stopped.await;
    }

    /// Starts the loop of `term`: the worker crate's health loop over the
    /// holder's registry, with the term's adapter as its sink, behind the
    /// count. The loop reads the registry as it stands and probes at once
    /// each object that has no verdict yet.
    ///
    /// An object that carries a verdict is armed by its row's grid
    /// ([`first_due`]). The grid was served until the later of two
    /// instants: when this replica last heard a leader ([`Lag::heard`]),
    /// and `ended`, when its own last loop ended. A replica that holds
    /// neither knows of no loop before this one, and arms each such object
    /// one interval out, as a start that states no time does. So does an
    /// object the holder holds no row for.
    ///
    /// The loop starts with each KV worker marked as owed a read of its
    /// engine's id ([`owe_engine_ids`]).
    fn start(&self, lead: Arc<dyn Lead>, term: u64, ended: Option<Instant>) -> WorkerManager {
        let sink = self.counted(lead, term);
        let holder = self.workers.holder();
        let registry = Arc::clone(holder.registry());
        owe_engine_ids(&registry);
        let (now, served) = (clock(), self.lag.heard().max(ended));
        let due = |object: &ObjectId| {
            let row = holder.remainder(object)?;
            let worker = holder.registry().get(object)?;
            let interval = worker.metadata().health_config.check_interval_secs;
            first_due(now, served?, row.admitted_at, Duration::from_secs(interval))
        };
        let jobs = self.jobs.clone();
        WorkerManager::start_with_sink_due(registry, sink, self.config.clone(), jobs, due)
    }

    /// The sink of `term`'s loop: the term's adapter behind the count.
    fn counted(&self, lead: Arc<dyn Lead>, term: u64) -> Arc<Counted> {
        Arc::new(Counted {
            sink: self.adapter(lead, term),
            registry: Arc::clone(self.workers.holder().registry()),
            counts: Arc::clone(&self.counts),
        })
    }

    /// The health adapter of `term`: what writes an outcome judged under
    /// the term onto its row.
    fn adapter(&self, lead: Arc<dyn Lead>, term: u64) -> Arc<HealthAdapter<Members>> {
        Arc::new(HealthAdapter::new(
            self.workers.holder(),
            self.workers.store(),
            lead,
            term,
        ))
    }
}

/// The runtime's clock as the host's instant: the clock the worker crate's
/// loop arms its probes on.
fn clock() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// Marks each KV worker of `registry` as owed a read of its engine's KV
/// transfer id: a prefill or a decode worker on gRPC that names a KV
/// connector, the kind whose id the worker crate's health loop reads. A
/// term's loop starts with it. The three tests copy the ones that loop
/// puts ahead of its read: a change of them there is owed here.
///
/// While this replica stood by it laid each object from its row and read
/// no engine, and the mark of a read its last leader still owed is on no
/// wire. An engine that came back as another process reports another id,
/// so a change of leader inside that window would keep the earlier id on
/// every replica until the worker's next outage. Marked, a ready worker's
/// next probe that passes reads its engine once, and the tell behind it
/// writes the row again where the id moved. A take costs that one read of
/// each such worker.
fn owe_engine_ids(registry: &WorkerRegistry<Members>) {
    for worker in registry.get_all() {
        let spec = &worker.metadata().spec;
        let pairs = matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Decode);
        let over_grpc = spec.connection_mode == ConnectionMode::Grpc;
        if pairs && over_grpc && spec.kv_connector.is_some() {
            worker.set_kv_engine_id_confirmed(false);
        }
    }
}

/// How long from `now` a row's first probe waits under a term's new loop,
/// by the row's own grid: the instants a whole number of intervals behind
/// `admitted`. A row is probed at once where it is admitted, and each probe
/// that starts arms the next one interval later, so its leader's probes
/// fell on those instants. Every replica holds a row's admitted instant and
/// its interval: the grid crosses a change of leader with nothing told.
///
/// `served` is the last instant a loop is known to have served the grid. A
/// row whose last point fell behind it was probed by no loop there, and is
/// due at once. Every other row waits for its next point, less than one
/// interval away. `None` for an interval of nothing, which no object
/// counts.
///
/// The grid is not the leader's schedule to the instant. A loop arms each
/// probe from the pass that launched the last, so each probe's delay
/// carries into the next: a term drifts off the grid for as long as it
/// lasts. A probe at once starts a leader's count from its own instant,
/// which no other replica holds: a row laid again in place, a row made up
/// at a take, a probe brought forward. So a row whose leader left between
/// its point and its late probe is taken as served: it waits for its next
/// point, and close to two intervals pass between its probes.
fn first_due(
    now: Instant,
    served: Instant,
    admitted: Instant,
    interval: Duration,
) -> Option<Duration> {
    let age = now.saturating_duration_since(admitted).as_nanos();
    // How far behind the row's last point the clock stands.
    let past = age.checked_rem(interval.as_nanos())?;
    let past = Duration::from_nanos(u64::try_from(past).ok()?);
    let unserved = past <= now.saturating_duration_since(served);
    Some(if unserved {
        Duration::ZERO
    } else {
        interval - past
    })
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/worker_objects/prober/tests.rs"]
mod tests;
