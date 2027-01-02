use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        atomic::{fence, AtomicBool, Ordering},
        Arc, OnceLock,
    },
};

use parking_lot::Mutex;
use smg_grand_central::{
    document::{AppliedSpec, OverloadSwitch, PolicySpec},
    engine::{PolicyLabelHost, PolicyLabels},
};
use smg_worker::identity::basic::WorkerType::{Decode, Encode, Prefill};
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

use crate::{policies::LentTrees, routers::common::snapshot::WorkerRegistry};

type Pd = Option<&'static str>;
type RespecOut = Result<(PolicySpec, AppliedSpec, Option<String>), String>;
pub(crate) type SyncSnap = (u64, Option<(u64, u64, String)>);
/// `labels` maps exact model IDs to policy preset names; the last argument is the generation.
pub(crate) type Respec = Box<dyn Fn(&BTreeMap<String, String>, Pd, u64) -> RespecOut + Send + Sync>;

pub(crate) type Labels = PolicyLabels<Host>;

#[derive(Default)]
struct PdState {
    applied: Pd,
    built: Pd,
    limited: bool,
    built_limited: bool,
    warning: Option<String>,
}

#[derive(Default)]
struct SyncState {
    applied: u64,
    reconciled: u64,
    running: bool,
    panic_seq: u64,
}

/// Coalesces PD stream sync into one runner. `claim` and `finish` share `state`, so each claim
/// spawns or joins a runner covering its target (now or chained). A panic fails waiters up to the
/// attempted generation and chains if newer work is pending; an abort stops and fails all.
pub(crate) struct StreamSync {
    state: Mutex<SyncState>,
    tx: watch::Sender<SyncSnap>,
}

impl StreamSync {
    pub(crate) fn claim(&self) -> Option<(u64, u64, watch::Receiver<SyncSnap>, bool)> {
        let mut st = self.state.lock();
        (st.applied > st.reconciled).then(|| {
            let spawn = !std::mem::replace(&mut st.running, true);
            (st.applied, st.panic_seq, self.tx.subscribe(), spawn)
        })
    }

    pub(crate) fn finish(&self, attempted: Option<u64>, err: Option<String>) -> Option<u64> {
        let mut st = self.state.lock();
        let failed = attempted.unwrap_or(st.applied);
        let panic = err.map(|msg| {
            error!(generation = failed, panic = %msg, "PD stream reconciliation failed");
            st.panic_seq = st.panic_seq.saturating_add(1);
            (st.panic_seq, failed, msg)
        });
        if let (None, Some(g)) = (&panic, attempted) {
            st.reconciled = st.reconciled.max(g);
        }
        let next = attempted.is_some_and(|g| st.applied > g);
        st.running = next;
        let _ = self.tx.send((st.reconciled, panic));
        next.then_some(st.applied)
    }
}

struct Maker {
    respec: Respec,
    workers: Arc<WorkerRegistry>,
    trees: Arc<OnceLock<Arc<LentTrees>>>,
    keep_sent: Arc<AtomicBool>,
    pd: Mutex<PdState>,
    stream_sync: StreamSync,
}

#[derive(Default)]
pub(crate) struct Host(OnceLock<Maker>);

impl Host {
    pub(crate) fn pd_changed(&self) -> bool {
        matches!(self.0.get(), Some(m) if pd_runtime(&m.workers) != m.pd.lock().applied)
    }

    pub(crate) fn stream_sync(&self) -> Option<&StreamSync> {
        self.0.get().map(|m| &m.stream_sync)
    }

    pub(crate) fn init_limits(&self, spec: &AppliedSpec) {
        if let Some(m) = self.0.get() {
            m.pd.lock().limited = spec.overload_switch() != OverloadSwitch::Off;
        }
    }

    /// A second installation leaves the first in place.
    pub(crate) fn set_respec(
        &self,
        respec: Respec,
        workers: Arc<WorkerRegistry>,
        trees: Arc<OnceLock<Arc<LentTrees>>>,
        keep_sent: Arc<AtomicBool>,
    ) {
        let maker = Maker {
            respec,
            workers,
            trees,
            keep_sent,
            pd: Mutex::default(),
            stream_sync: StreamSync {
                state: Mutex::default(),
                tx: watch::channel((0, None)).0,
            },
        };
        if self.0.set(maker).is_err() {
            warn!("a maker of policy specs is already set: the second one is not taken");
        }
    }
}

fn pd_runtime(w: &WorkerRegistry) -> Pd {
    let lists = [Encode, Prefill, Decode].map(|r| w.get_by_type(r));
    let mut rts = lists.iter().flat_map(|l| l.iter());
    let first = rts.next()?.metadata().spec.runtime_type;
    let mixed = rts.any(|w| w.metadata().spec.runtime_type != first);
    Some(if mixed { "mixed" } else { first.as_str() })
}

impl PolicyLabelHost for Host {
    /// A refused build leaves the active spec in force and logs one warning with the reason.
    fn respec(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        added: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)> {
        let Some(maker) = self.0.get() else {
            debug!("No maker of policy specs is set: a worker's policy label is not applied");
            return None;
        };
        let pd = pd_runtime(&maker.workers);
        let refused = match (maker.respec)(labels, pd, generation) {
            Ok((doc, spec, warn)) => {
                let mut st = maker.pd.lock();
                let limited = spec.overload_switch() != OverloadSwitch::Off;
                (st.built, st.built_limited, st.warning) = (pd, limited, warn.filter(|_| !limited));
                return Some((doc, spec));
            }
            Err(refused) => refused,
        };
        match added {
            Some((model, preset)) => {
                let cut = cut_mark(model);
                warn!(
                    "Worker label policy = {preset} of model {model:.64}{cut} is not \
                     applied, and the policy spec in force stays: {refused}"
                );
            }
            None => warn!(
                "The policy spec is not built again after a worker change, and \
                 the spec in force stays: {refused}"
            ),
        }
        None
    }

    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec> {
        let m = self.0.get()?;
        #[cfg(test)]
        tests::run_before_apply();
        trees_under(&m.trees, &m.workers, document, spec, &m.keep_sent)
    }

    fn unchanged(&self) {
        if let Some(m) = self.0.get() {
            let mut st = m.pd.lock();
            (st.applied, st.warning) = (st.built, None);
        }
    }

    fn applied(&self, generation: u64, labels: usize) {
        let mut pd = None;
        if let Some(m) = self.0.get() {
            let mut st = m.pd.lock();
            let warn = st.warning.take().filter(|_| st.limited);
            (st.applied, pd, st.limited) = (st.built, st.built, st.built_limited);
            drop(st);
            if let Some(w) = warn {
                warn!("Grand Central: {w}");
            }
            m.workers.publish_again();
            let mut s = m.stream_sync.state.lock();
            s.applied = s.applied.max(generation);
        }
        info!(
            generation,
            labels,
            pd_runtime = pd.unwrap_or("none"),
            "A policy spec is in force for the current workers and labels"
        );
    }

    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display) {
        if let Some(maker) = self.0.get() {
            maker.pd.lock().warning = None;
            trees_back(&maker.trees, followed);
        }
        warn!("A policy spec built for a worker's policy label is not applied: {refusal}");
    }
}

/// Before applying `spec`, pass its `document` here; if the engine refuses, pass the result to
/// [`trees_back`], and on success call `WorkerRegistry::publish_again`, then
/// `EngineHost::read_spec_again`.
pub(crate) fn trees_under(
    trees: &OnceLock<Arc<LentTrees>>,
    workers: &WorkerRegistry,
    document: PolicySpec,
    spec: &AppliedSpec,
    keep_sent: &AtomicBool,
) -> Option<PolicySpec> {
    let reads = spec.needs().sent_prefixes;
    let out = LentTrees::under(trees, document, reads, spec.block_size(), workers);
    fence(Ordering::SeqCst);
    let _ = keep_sent
        .load(Ordering::SeqCst)
        .then(|| trees.get().map(|t| t.keep_sent()));
    out
}

pub(crate) fn trees_back(trees: &OnceLock<Arc<LentTrees>>, followed: Option<PolicySpec>) {
    if let (Some(document), Some(owner)) = (followed, trees.get()) {
        owner.follow(document);
    }
}

/// Pair with `{model:.64}` in logs to mark truncation of worker-supplied IDs of arbitrary length.
pub(crate) fn cut_mark(model: &str) -> &'static str {
    if model.chars().nth(64).is_some() {
        "..."
    } else {
        ""
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine_host/labels/tests.rs"]
pub(crate) mod tests;
