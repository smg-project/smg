//! Retirable `smg_worker_selection_total` series and bounded per-thread handle cache.
//!
//! Holding `policies` read-locked during counter registration and write-locked during
//! retirement prevents a racing write from recreating a retiring series.

use std::{
    any::Any,
    cell::RefCell,
    collections::{hash_map::Entry, HashMap, HashSet},
    fmt::Write as _,
    sync::{
        atomic::{AtomicU64, AtomicU8, Ordering},
        Arc, OnceLock, Weak,
    },
};

use metrics::{
    counter, Counter, Gauge, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
};
use metrics_exporter_prometheus::formatting::{
    sanitize_label_key, sanitize_label_value, write_help_line, write_type_line,
};
use metrics_util::registry::{AtomicStorage, Registry};
use parking_lot::{Mutex, RwLock};
use smg_external_router::metrics::{
    handles::{is_sentinel, ByLabels, MAX_KEPT_PER_MAP},
    intern_model_label, metrics_labels,
};
use smg_grand_central::{document::AppliedSpec, engine::InProcess, store::StaleGeneration};

pub(crate) const WORKER_SELECTION_METRIC: &str = "smg_worker_selection_total";
const CONTROLLER_POLICY: &str = "controller";
const UNSETTLED: u8 = 0;
const WITH_EXPORTER: u8 = 1;
const IN_STORE: u8 = 2;
type Witness = Weak<dyn Any + Send + Sync>;
type SelectionLabels = (&'static str, &'static str, &'static str);

static SELECTION_POLICY_GENERATION: AtomicU64 = AtomicU64::new(0);
static INSTALLED: OnceLock<Arc<SelectionSeries>> = OnceLock::new();

pub(crate) fn install(series: Arc<SelectionSeries>) {
    let _ = INSTALLED.set(series);
}

pub(crate) fn keep_selections() -> bool {
    INSTALLED
        .get()
        .is_some_and(|series| series.keep_selections())
}

#[cfg(test)]
pub(crate) fn installed_or_default() -> &'static Arc<SelectionSeries> {
    INSTALLED.get_or_init(|| {
        let series = SelectionSeries::new();
        let _ = series.keep_selections();
        Arc::new(series)
    })
}

pub(crate) fn render_into(out: &mut String) {
    if let Some(series) = INSTALLED.get() {
        series.render_into(out);
    }
}

pub(crate) fn run_upkeep() {
    if let Some(series) = INSTALLED.get() {
        series.run_upkeep();
    }
}

/// Per-thread handle cache, intentionally capped thread-wide across all
/// `(worker_type, connection_mode, policy, model)` entries so a many-profile spec stays bounded.
#[derive(Default)]
struct SelectionCache {
    generation: u64,
    by_labels: ByLabels<SelectionLabels, Counter>,
    entries: usize,
}

impl SelectionCache {
    #[inline]
    fn record(&mut self, labels: SelectionLabels, model_id: &str, cap: usize) {
        self.record_at(
            SELECTION_POLICY_GENERATION.load(Ordering::Acquire),
            labels,
            model_id,
            cap,
        );
    }

    #[inline]
    fn record_at(&mut self, generation: u64, labels: SelectionLabels, model_id: &str, cap: usize) {
        if self.generation != generation {
            self.clear_stale(generation);
        }
        if let Some(by_model) = self.by_labels.get(&labels) {
            let hit = if by_model.len() == 1 {
                by_model
                    .iter()
                    .next()
                    .filter(|(k, _)| &***k == model_id)
                    .map(|(_, v)| v)
            } else {
                by_model.get(model_id)
            };
            if let Some(count) = hit {
                count.increment(1);
                return;
            }
        }
        self.record_miss(labels, model_id, cap);
    }

    #[cold]
    #[inline(never)]
    fn clear_stale(&mut self, generation: u64) {
        self.by_labels.clear();
        self.entries = 0;
        self.generation = generation;
    }

    #[cold]
    #[inline(never)]
    fn record_miss(&mut self, labels: SelectionLabels, model_id: &str, cap: usize) {
        let model = intern_model_label(model_id);
        let count = count_selection(labels, Arc::clone(&model));
        count.increment(1);
        if self.entries < cap
            && !is_sentinel(&model)
            && self
                .by_labels
                .entry(labels)
                .or_default()
                .insert(model, count)
                .is_none()
        {
            self.entries += 1;
        }
    }
}

#[cold]
#[inline(never)]
fn count_selection(labels: SelectionLabels, model: Arc<str>) -> Counter {
    counter!(
        WORKER_SELECTION_METRIC,
        "worker_type" => labels.0,
        "connection_mode" => labels.1,
        "model" => model,
        "policy" => labels.2
    )
}

thread_local! {
    static WORKER_SELECTIONS: RefCell<SelectionCache> = RefCell::new(SelectionCache::default());
}

#[inline]
pub(crate) fn record_selection(labels: SelectionLabels, model_id: &str, keep: bool) {
    if !keep {
        count_selection(labels, intern_model_label(model_id)).increment(1);
        return;
    }
    WORKER_SELECTIONS.with_borrow_mut(|cache| cache.record(labels, model_id, MAX_KEPT_PER_MAP));
}

#[cfg(test)]
pub(crate) fn record_capped(labels: SelectionLabels, model_id: &str, cap: usize) {
    WORKER_SELECTIONS.with_borrow_mut(|cache| cache.record_at(0, labels, model_id, cap));
}

#[cfg(test)]
pub(crate) fn reset_thread_cache() {
    WORKER_SELECTIONS.with_borrow_mut(|cache| {
        cache.clear_stale(SELECTION_POLICY_GENERATION.load(Ordering::Acquire));
    });
}

#[cfg(test)]
pub(crate) fn thread_cache_len() -> usize {
    WORKER_SELECTIONS.with_borrow(|cache| cache.entries)
}

/// Tracks each active profile label's live spec witnesses so reloads retain older generations'
/// witnesses and coordinate reactivation with spec publication.
#[derive(Default)]
pub(crate) struct SpecPolicyTracker {
    active: Mutex<HashMap<&'static str, Vec<Witness>>>,
}

impl SpecPolicyTracker {
    pub(crate) fn sync(&self, engine: &InProcess) {
        let mut active = self.active.lock();
        Self::commit_spec(&mut active, engine, &[]);
    }

    pub(crate) fn apply(
        &self,
        engine: &InProcess,
        spec: AppliedSpec,
    ) -> Result<(), StaleGeneration> {
        self.apply_with(engine, spec, |engine, spec| engine.apply(spec))
    }

    pub(crate) fn apply_with<F>(
        &self,
        engine: &InProcess,
        spec: AppliedSpec,
        apply_fn: F,
    ) -> Result<(), StaleGeneration>
    where
        F: FnOnce(&InProcess, AppliedSpec) -> Result<(), StaleGeneration>,
    {
        let mut active = self.active.lock();
        let (offered, reactivated) = if spec.generation() > engine.spec().generation() {
            let offered = InProcess::labels_of(&spec);
            let reactivated = INSTALLED
                .get()
                .map(|series| series.reactivate(&offered))
                .unwrap_or_default();
            (offered, reactivated)
        } else {
            (Box::default(), Vec::new())
        };
        let result = apply_fn(engine, spec);
        if result.is_err() {
            if !reactivated.is_empty() {
                if let Some(series) = INSTALLED.get() {
                    let live = engine.spec().profile_labels();
                    let restore: Vec<(&str, Vec<Witness>)> = reactivated
                        .into_iter()
                        .filter(|label| !live.contains(label))
                        .map(|label| (label, Vec::new()))
                        .collect();
                    series.sync(&[], &restore);
                }
            }
            return result;
        }
        Self::commit_spec(&mut active, engine, &offered);
        Ok(())
    }

    fn commit_spec(
        active: &mut HashMap<&'static str, Vec<Witness>>,
        engine: &InProcess,
        offered: &[&'static str],
    ) {
        let spec = engine.spec();
        let current = spec.profile_labels();
        let witness = spec.live_witness();
        for witnesses in active.values_mut() {
            witnesses.retain(|w| w.strong_count() > 0);
        }
        let mut activated = Vec::new();
        for &label in &current {
            match active.entry(label) {
                Entry::Occupied(mut entry) => push_witness(entry.get_mut(), Weak::clone(&witness)),
                Entry::Vacant(entry) => {
                    entry.insert(vec![Weak::clone(&witness)]);
                    activated.push(label);
                }
            }
        }
        let removed: Vec<&'static str> = active
            .keys()
            .copied()
            .filter(|label| !current.contains(label))
            .collect();
        let mut retired: Vec<(&str, Vec<Witness>)> = removed
            .into_iter()
            .filter_map(|label| active.remove(label).map(|w| (label, w)))
            .collect();
        for &label in offered {
            if !current.contains(&label) && !retired.iter().any(|(seen, _)| *seen == label) {
                retired.push((label, Vec::new()));
            }
        }
        if activated.is_empty() && retired.is_empty() {
            return;
        }
        if let Some(series) = INSTALLED.get() {
            series.sync(&activated, &retired);
        } else {
            SELECTION_POLICY_GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }
}

fn push_witness(list: &mut Vec<Witness>, witness: Witness) {
    if !list.iter().any(|existing| Weak::ptr_eq(existing, &witness)) {
        list.push(witness);
    }
}

#[derive(Default)]
struct PolicyState {
    retired: bool,
    writers: Vec<Witness>,
}

pub(crate) struct SelectionSeries {
    policies: RwLock<HashMap<String, PolicyState>>,
    registry: Registry<Key, AtomicStorage>,
    description: RwLock<Option<SharedString>>,
    mode: AtomicU8,
}

impl SelectionSeries {
    pub(crate) fn new() -> Self {
        Self {
            policies: RwLock::new(HashMap::new()),
            registry: Registry::atomic(),
            description: RwLock::new(None),
            mode: AtomicU8::new(UNSETTLED),
        }
    }

    pub(crate) fn keep_selections(&self) -> bool {
        let settled =
            self.mode
                .compare_exchange(UNSETTLED, IN_STORE, Ordering::AcqRel, Ordering::Acquire);
        settled.is_ok() || settled == Err(IN_STORE)
    }

    fn keeps_selections(&self) -> bool {
        match self.mode.load(Ordering::Acquire) {
            IN_STORE => true,
            WITH_EXPORTER => false,
            _ => {
                let settled = self.mode.compare_exchange(
                    UNSETTLED,
                    WITH_EXPORTER,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                settled == Err(IN_STORE)
            }
        }
    }

    fn counter(&self, key: &Key) -> Counter {
        let policies = self.policies.read();
        if is_retirable_key(key)
            && label_value(key, "policy")
                .is_some_and(|p| policies.get(p).is_some_and(|s| s.retired))
        {
            return Counter::noop();
        }
        self.registry
            .get_or_create_counter(key, |counter| Counter::from_arc(Arc::clone(counter)))
    }

    fn reactivate(&self, names: &[&'static str]) -> Vec<&'static str> {
        if names.is_empty() || self.mode.load(Ordering::Acquire) == WITH_EXPORTER {
            return Vec::new();
        }
        let mut policies = self.policies.write();
        let mut reactivated = Vec::new();
        for &name in names {
            if let Some(state) = policies.get_mut(name) {
                if state.retired {
                    state.retired = false;
                    reactivated.push(name);
                }
            }
        }
        drop(policies);
        if !reactivated.is_empty() {
            SELECTION_POLICY_GENERATION.fetch_add(1, Ordering::AcqRel);
        }
        reactivated
    }

    pub(crate) fn sync(&self, activate: &[&str], retire: &[(&str, Vec<Witness>)]) {
        if activate.is_empty() && retire.is_empty() {
            return;
        }
        if self.mode.load(Ordering::Acquire) == WITH_EXPORTER {
            SELECTION_POLICY_GENERATION.fetch_add(1, Ordering::AcqRel);
            return;
        }
        let mut policies = self.policies.write();
        for &name in activate {
            if let Some(state) = policies.get_mut(name) {
                state.retired = false;
                state.writers.retain(|w| w.strong_count() > 0);
                if state.writers.is_empty() {
                    policies.remove(name);
                }
            }
        }
        let retire_set: HashSet<&str> = retire
            .iter()
            .map(|(name, _)| *name)
            .filter(|name| *name != CONTROLLER_POLICY)
            .collect();
        if !retire_set.is_empty() {
            self.registry.retain_counters(|key, _| {
                !(is_retirable_key(key)
                    && label_value(key, "policy").is_some_and(|p| retire_set.contains(p)))
            });
            for (name, witnesses) in retire.iter().filter(|(n, _)| *n != CONTROLLER_POLICY) {
                let mut live = witnesses
                    .iter()
                    .filter(|w| w.strong_count() > 0)
                    .cloned()
                    .peekable();
                if live.peek().is_some() {
                    let state = policies.entry((*name).to_owned()).or_default();
                    state.retired = true;
                    state.writers.retain(|w| w.strong_count() > 0);
                    for witness in live {
                        push_witness(&mut state.writers, witness);
                    }
                } else if let Some(state) = policies.get_mut(*name) {
                    state.writers.retain(|w| w.strong_count() > 0);
                    if state.writers.is_empty() {
                        policies.remove(*name);
                    } else {
                        state.retired = true;
                    }
                }
            }
        }
        drop(policies);
        SELECTION_POLICY_GENERATION.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn run_upkeep(&self) {
        let mut forgot = false;
        self.policies.write().retain(|_, state| {
            state.writers.retain(|w| w.strong_count() > 0);
            let keep = !state.writers.is_empty();
            forgot |= !keep && state.retired;
            keep
        });
        if forgot {
            SELECTION_POLICY_GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[cfg(test)]
    pub(crate) fn retired_len(&self) -> usize {
        self.policies.read().values().filter(|s| s.retired).count()
    }

    pub(crate) fn render_into(&self, out: &mut String) {
        self.run_upkeep();
        let mut series = Vec::new();
        self.registry.visit_counters(|key, counter| {
            series.push((label_text(key), counter.load(Ordering::Acquire)));
        });
        if series.is_empty() {
            return;
        }
        series.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some(description) = self.description.read().as_ref() {
            write_help_line(out, WORKER_SELECTION_METRIC, None, None, description);
        }
        write_type_line(out, WORKER_SELECTION_METRIC, None, None, "counter");
        for (labels, value) in &series {
            let _ = writeln!(out, "{WORKER_SELECTION_METRIC}{{{labels}}} {value}");
        }
        out.push('\n');
    }
}

pub(crate) struct SelectionSeriesRecorder<R> {
    pub(crate) inner: R,
    pub(crate) series: Arc<SelectionSeries>,
}

impl<R: Recorder> Recorder for SelectionSeriesRecorder<R> {
    fn describe_counter(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        if key.as_str() == WORKER_SELECTION_METRIC {
            self.series
                .description
                .write()
                .get_or_insert_with(|| description.clone());
        }
        self.inner.describe_counter(key, unit, description);
    }
    fn describe_gauge(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.inner.describe_gauge(key, unit, description);
    }
    fn describe_histogram(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.inner.describe_histogram(key, unit, description);
    }
    fn register_counter(&self, key: &Key, metadata: &Metadata<'_>) -> Counter {
        if key.name() == WORKER_SELECTION_METRIC && self.series.keeps_selections() {
            self.series.counter(key)
        } else {
            self.inner.register_counter(key, metadata)
        }
    }
    fn register_gauge(&self, key: &Key, metadata: &Metadata<'_>) -> Gauge {
        self.inner.register_gauge(key, metadata)
    }
    fn register_histogram(&self, key: &Key, metadata: &Metadata<'_>) -> Histogram {
        self.inner.register_histogram(key, metadata)
    }
}

fn label_value<'a>(key: &'a Key, name: &str) -> Option<&'a str> {
    key.labels().find(|l| l.key() == name).map(|l| l.value())
}

fn is_retirable_key(key: &Key) -> bool {
    label_value(key, "worker_type") != Some(metrics_labels::WORKER_ENCODE)
}

fn label_text(key: &Key) -> String {
    let mut text = String::new();
    for label in key.labels() {
        if !text.is_empty() {
            text.push(',');
        }
        let _ = write!(
            text,
            "{}=\"{}\"",
            sanitize_label_key(label.key()),
            sanitize_label_value(label.value())
        );
    }
    text
}
