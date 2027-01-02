use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    connection::http_client::LazyHttpClient,
    health::{
        manager::{WorkerManager, WorkerManagerConfig},
        port::{HealthSink, ProbeAnswer},
    },
    identity::basic::{NIXL_CONNECTOR, NIXL_PULL_CONNECTOR, NIXL_PUSH_CONNECTOR},
    jobs::WorkerJobs,
    registry::{WorkerId as ObjectId, WorkerRegistry},
    settings::UnhealthyRemovalScope,
    worker::{
        ConnectionMode, HealthCheckConfig, RuntimeType, WorkerStatus as ObjectStatus, WorkerType,
    },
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

/// The worker crate counts each probe on its process's recorder, and a controller installs none, so
/// the prober counts each outcome itself.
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

/// The worker crate counts an outcome ahead of its sink's answer, so one behind its term's end
/// counts too; an object that left the registry since its probe started is not counted.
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

    fn hold_for_kv_refresh(&self, worker_id: &ObjectId, revision: u64) -> Option<ProbeAnswer> {
        if let Some(worker) = self.registry.get(worker_id) {
            self.counts.count(*worker.worker_type(), true);
        }
        self.sink.hold_for_kv_refresh(worker_id, revision)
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

    fn http2_probe_client(&self, worker_id: &ObjectId) -> Option<Arc<LazyHttpClient>> {
        self.sink.http2_probe_client(worker_id)
    }
}

pub(crate) struct Prober {
    workers: Arc<WorkerObjects>,
    fence: Arc<Fence>,
    lag: Arc<Lag>,
    config: WorkerManagerConfig,
    counts: Arc<ProbeCounts>,
    jobs: Option<Arc<dyn WorkerJobs>>,
}

impl Prober {
    pub(crate) fn new(workers: Arc<WorkerObjects>, fence: Arc<Fence>, lag: Arc<Lag>) -> Self {
        Self {
            workers,
            fence,
            lag,
            config: WorkerManagerConfig {
                // Every object carries its row's interval, so no object reads this one.
                default_check_interval_secs: HealthCheckConfig::default().check_interval_secs,
                remove_unhealthy: UnhealthyRemovalScope::Disabled,
            },
            counts: Arc::default(),
            jobs: None,
        }
    }

    #[must_use]
    #[cfg_attr(
        not(feature = "discovery"),
        expect(dead_code, reason = "the queue of a discovery alone is asked")
    )]
    pub(crate) fn asking(mut self, jobs: Arc<dyn WorkerJobs>) -> Self {
        self.jobs = Some(jobs);
        self
    }

    pub(crate) fn counts(&self) -> impl Fn() -> ProbeTotals + Send + Sync + 'static {
        let counts = Arc::clone(&self.counts);
        move || counts.totals()
    }

    /// The ended term's loop is shut down and awaited first, so two loops never run at once; an
    /// outcome that comes back after its term's end moves nothing.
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
        let mut ended = None;
        loop {
            let term = tokio::select! {
                biased;
                () = &mut stopped => return,
                told = led.wait_for(Option::is_some) => told.ok().and_then(|term| *term),
            };
            let Some(term) = term else { break };
            let mut probes = self.start(Arc::clone(&lead), term, ended);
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

    fn counted(&self, lead: Arc<dyn Lead>, term: u64) -> Arc<Counted> {
        Arc::new(Counted {
            sink: self.adapter(lead, term),
            registry: Arc::clone(self.workers.holder().registry()),
            counts: Arc::clone(&self.counts),
        })
    }

    fn adapter(&self, lead: Arc<dyn Lead>, term: u64) -> Arc<HealthAdapter<Members>> {
        Arc::new(HealthAdapter::new(
            self.workers.holder(),
            self.workers.store(),
            lead,
            term,
        ))
    }
}

/// The clock the worker crate's loop arms its probes on.
fn clock() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// The three checks copy those the worker crate's health loop puts ahead of the engine-id read
/// and must change with them; a leader's owed read is not replicated.
fn owe_engine_ids(registry: &WorkerRegistry<Members>) {
    for worker in registry.get_all() {
        let spec = &worker.metadata().spec;
        let pairs = matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Decode);
        let over_grpc = spec.connection_mode == ConnectionMode::Grpc;
        if pairs && over_grpc && spec.kv_connector.is_some() {
            worker.set_kv_engine_id_confirmed(false);
            // A restored row carries its status but not the previous leader's reason for
            // withdrawing it. A failed read cannot clear a possible NIXL metadata hold.
            if matches!(
                worker.status(),
                ObjectStatus::NotReady | ObjectStatus::Failed
            ) && spec.runtime_type == RuntimeType::Vllm
                && matches!(
                    spec.kv_connector.as_deref(),
                    Some(NIXL_CONNECTOR | NIXL_PULL_CONNECTOR | NIXL_PUSH_CONNECTOR)
                )
            {
                if let Some(state) = worker.runtime_state() {
                    state.require_kv_refresh();
                }
            }
        }
    }
}

/// Due at once if the last whole interval after `admitted` ended at or after `served`, else at the
/// next one's end; `None` for a zero interval.
fn first_due(
    now: Instant,
    served: Instant,
    admitted: Instant,
    interval: Duration,
) -> Option<Duration> {
    let age = now.saturating_duration_since(admitted).as_nanos();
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
