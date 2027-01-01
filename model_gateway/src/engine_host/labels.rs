use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use parking_lot::Mutex;
use smg_grand_central::{
    document::{AppliedSpec, OverloadSwitch, PolicySpec},
    engine::{PolicyLabelHost, PolicyLabels},
};
use smg_worker::identity::basic::WorkerType::{Decode, Encode, Prefill};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{debug, info, warn};

use crate::{policies::LentTrees, routers::common::snapshot::WorkerRegistry};

type Pd = Option<&'static str>;
type RespecOut = Result<(PolicySpec, AppliedSpec, Option<String>), String>;
pub(crate) type StreamSync = ([AtomicU64; 2], AsyncMutex<()>);
/// `labels` maps exact model IDs to policy preset names; the last argument is the generation.
pub(crate) type Respec = Box<dyn Fn(&BTreeMap<String, String>, Pd, u64) -> RespecOut + Send + Sync>;

pub(crate) type Labels = PolicyLabels<Host>;

struct Maker {
    respec: Respec,
    workers: Arc<WorkerRegistry>,
    trees: Arc<OnceLock<Arc<LentTrees>>>,
    keep_sent: Arc<AtomicBool>,
    pd: Mutex<(Pd, Pd, bool, Option<String>)>,
    stream_sync: StreamSync,
}

#[derive(Default)]
pub(crate) struct Host(OnceLock<Maker>);

impl Host {
    pub(crate) fn pd_changed(&self) -> bool {
        matches!(self.0.get(), Some(m) if pd_runtime(&m.workers) != m.pd.lock().0)
    }

    pub(crate) fn stream_sync(&self) -> Option<&StreamSync> {
        self.0.get().map(|m| &m.stream_sync)
    }

    pub(crate) fn init_limits(&self, spec: &AppliedSpec) {
        if let Some(m) = self.0.get() {
            m.pd.lock().2 = spec.overload_switch() != OverloadSwitch::Off;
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
            pd: Mutex::new((None, None, false, None)),
            stream_sync: Default::default(),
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
                let off = spec.overload_switch() == OverloadSwitch::Off;
                (st.1, st.3) = (pd, warn.filter(|_| off));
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
                "The policy spec is not built again behind a model's last worker, and \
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
            st.0 = st.1;
        }
    }

    fn applied(&self, generation: u64, labels: usize) {
        if let Some(maker) = self.0.get() {
            let mut st = maker.pd.lock();
            let (warn, had) = (st.3.take(), st.2);
            (st.0, st.2) = (st.1, warn.is_none());
            drop(st);
            if let Some(w) = warn.filter(|_| had) {
                warn!("Grand Central: {w}");
            }
            maker.stream_sync.0[0].fetch_max(generation, Ordering::Release);
            maker.workers.publish_again();
        }
        info!(
            generation,
            labels, "A policy spec is in force with the policies the workers' labels name"
        );
    }

    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display) {
        if let Some(maker) = self.0.get() {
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
