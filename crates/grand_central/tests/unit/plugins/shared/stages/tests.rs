use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc, Mutex,
};

use super::{BoundPlugin, Fallback, Loaded, PluginFilter, PluginPicker, PluginScorer, Stage};
#[cfg(feature = "in-process")]
use crate::plugins::shared::config::HeaderSet;
use crate::{
    document::spec::{Needs, PolicySpec},
    engine::{
        decision::{Decision, Pick, Target, Targets},
        framework::{DecisionScope, Engine, Picker, Scorer, TieBand},
        view::{Candidate, Health, LoadRow, Phase, PoolFacts, RequestFacts, WorkerId},
    },
    plugins::shared::config::Failure,
    stages::{
        lifecycle::{Forwarding, Lifecycle},
        registry::StageRegistry,
    },
    tracking::lease::{
        EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal,
        TransportClass,
    },
};

#[derive(Debug, Default)]
struct Quiet(Option<TieBand>);

impl DecisionScope for Quiet {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {}
}

impl BoundPlugin for Quiet {
    fn name(&self) -> &'static str {
        "quiet"
    }

    fn failure(&self) -> Failure {
        Failure::Open
    }

    fn needs(&self) -> Needs {
        Needs::default()
    }

    fn observes(&self) -> EventSet {
        EventSet::NONE
    }

    fn plugin_id(&self) -> usize {
        std::ptr::from_ref(self).cast::<()>() as usize
    }

    fn take_observer(&self) -> bool {
        false
    }

    fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
        Err(Fallback)
    }

    fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
        Err(Fallback)
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[u32], out: &mut [f32]) -> Result<TieBand, Fallback> {
        let band = self.0.ok_or(Fallback)?;
        out.fill(0.5);
        Ok(band)
    }

    fn pick(&self, _: &RequestFacts<'_>, _: &[u32], _: &[f32]) -> Result<u32, Fallback> {
        Err(Fallback)
    }

    fn observe_issued(&self, _: &Lease, _: &Decision) {}

    fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}

    fn observe_completed(&self, _: &Lease, _: &Outcome) {}

    fn observe_released(&self, _: &Lease, _: ReleaseReason) {}

    fn observe_membership(&self, _: &Membership<'_>) {}

    fn observe_signal(&self, _: &Signal<'_>) {}
}

#[derive(Debug, Default)]
struct Told {
    name: Option<&'static str>,
    observes: EventSet,
    sized_events: Option<EventSet>,
    needs: Needs,
    observer_taken: AtomicBool,
    told: [AtomicU32; 6],
    bound: Mutex<Vec<Stage>>,
}

impl Told {
    fn listing(observes: EventSet) -> Arc<Self> {
        Self::listing_with(observes, Needs::default())
    }

    fn listing_with(observes: EventSet, needs: Needs) -> Arc<Self> {
        Arc::new(Self {
            observes,
            needs,
            ..Self::default()
        })
    }

    fn at(kind: EventKind) -> usize {
        let at = EventKind::ALL.iter().position(|known| *known == kind);
        at.expect("a kind of the six")
    }

    fn note(&self, kind: EventKind) {
        self.told[Self::at(kind)].fetch_add(1, Ordering::Relaxed);
    }

    fn told(&self) -> [u32; 6] {
        std::array::from_fn(|at| self.told[at].load(Ordering::Relaxed))
    }

    fn signals(&self) -> u32 {
        let (told, at) = (self.told(), Self::at(EventKind::Signal));
        assert_eq!(told.iter().sum::<u32>(), told[at], "signals alone");
        told[at]
    }

    fn bound(&self) -> Vec<Stage> {
        self.bound.lock().expect("the list").clone()
    }
}

impl DecisionScope for Told {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {}
}

impl BoundPlugin for Told {
    fn name(&self) -> &'static str {
        self.name.unwrap_or("told")
    }

    fn failure(&self) -> Failure {
        Failure::Open
    }

    fn needs(&self) -> Needs {
        self.needs
    }

    fn observes(&self) -> EventSet {
        self.observes
    }

    fn sized_lease_events(&self) -> EventSet {
        self.sized_events.unwrap_or(EventSet::LEASE)
    }

    fn plugin_id(&self) -> usize {
        std::ptr::from_ref(self).cast::<()>() as usize
    }

    fn take_observer(&self) -> bool {
        !self.observer_taken.swap(true, Ordering::Relaxed)
    }

    fn bound_to(&self, stage: Stage) {
        self.bound.lock().expect("the list").push(stage);
    }

    fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
        Err(Fallback)
    }

    fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
        Err(Fallback)
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[u32], _: &mut [f32]) -> Result<TieBand, Fallback> {
        Err(Fallback)
    }

    fn pick(&self, _: &RequestFacts<'_>, _: &[u32], _: &[f32]) -> Result<u32, Fallback> {
        Err(Fallback)
    }

    fn observe_issued(&self, _: &Lease, _: &Decision) {
        self.note(EventKind::Issued);
    }

    fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        self.note(EventKind::Dispatched);
    }

    fn observe_completed(&self, _: &Lease, _: &Outcome) {
        self.note(EventKind::Completed);
    }

    fn observe_released(&self, _: &Lease, _: ReleaseReason) {
        self.note(EventKind::Released);
    }

    fn observe_membership(&self, _: &Membership<'_>) {
        self.note(EventKind::Membership);
    }

    fn observe_signal(&self, _: &Signal<'_>) {
        self.note(EventKind::Signal);
    }
}

#[derive(Debug)]
struct Kept(Arc<AtomicU32>);

impl Kept {
    const BAND: TieBand = TieBand(0.625);

    fn count(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

impl Lifecycle for Kept {
    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        self.count();
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        self.count();
    }

    fn on_completed(&self, _: &Lease, _: &Outcome) {
        self.count();
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        self.count();
    }

    fn on_membership(&self, _: &Membership<'_>) {
        self.count();
    }

    fn on_signal(&self, _: &Signal<'_>) {
        self.count();
    }

    fn needs_lifecycle(&self) -> bool {
        true
    }
}

impl Scorer for Kept {
    fn name(&self) -> &'static str {
        "kept"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        Self::BAND
    }
}

#[derive(Debug, Default)]
struct Signals {
    keeps: AtomicBool,
    fails: AtomicBool,
    asked: AtomicU32,
    loads: AtomicU32,
    others: AtomicU32,
    behind: Mutex<Vec<u32>>,
    ranks: Mutex<Vec<u16>>,
}

impl Signals {
    fn keeping(keeps: bool) -> Arc<Self> {
        let keeps = AtomicBool::new(keeps);
        Arc::new(Self {
            keeps,
            ..Self::default()
        })
    }

    fn turn(&self, keeps: bool) {
        self.keeps.store(keeps, Ordering::Relaxed);
    }

    fn asked(&self) -> u32 {
        self.asked.load(Ordering::Relaxed)
    }

    fn told(&self) -> (u32, u32) {
        let read = |count: &AtomicU32| count.load(Ordering::Relaxed);
        (read(&self.loads), read(&self.others))
    }

    fn behind(&self) -> Vec<u32> {
        self.behind.lock().expect("the record").clone()
    }

    fn ranks(&self) -> Vec<u16> {
        self.ranks.lock().expect("the record").clone()
    }
}

#[derive(Debug)]
struct Reports {
    plugin: Arc<Told>,
    signals: Arc<Signals>,
}

impl Lifecycle for Reports {
    fn on_signal(&self, signal: &Signal<'_>) {
        let told = match signal {
            Signal::Load { dp_rank, .. } => {
                let mut ranks = self.signals.ranks.lock().expect("the record");
                ranks.push(*dp_rank);
                &self.signals.loads
            }
            _ => &self.signals.others,
        };
        told.fetch_add(1, Ordering::Relaxed);
        let heard = self.plugin.signals();
        self.signals.behind.lock().expect("the record").push(heard);
    }

    fn keeps_loads(&self) -> bool {
        self.signals.asked.fetch_add(1, Ordering::Relaxed);
        let fails = self.signals.fails.load(Ordering::Relaxed);
        assert!(!fails, "a fallback whose answer fails");
        self.signals.keeps.load(Ordering::Relaxed)
    }
}

impl Scorer for Reports {
    fn name(&self) -> &'static str {
        "reports"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

impl Picker for Reports {
    fn name(&self) -> &'static str {
        "reports"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }
}

type Staged = (Box<dyn Lifecycle>, Arc<Told>, Arc<Signals>);

fn role(as_picker: bool) -> &'static str {
    if as_picker {
        "a picker"
    } else {
        "a scorer"
    }
}

fn staged(as_picker: bool, plugin: &Arc<Told>, fallback: Option<Reports>) -> Box<dyn Lifecycle> {
    let bound = Arc::clone(plugin);
    if as_picker {
        let fallback = fallback.map(|stage| -> Box<dyn Picker> { Box::new(stage) });
        Box::new(PluginPicker::new(bound, fallback))
    } else {
        let fallback = fallback.map(|stage| -> Box<dyn Scorer> { Box::new(stage) });
        Box::new(PluginScorer::new(bound, fallback))
    }
}

/// `None` omits the fallback. With `forwards` false, claim the lifecycle first to model an
/// earlier adapter made through the same binder.
fn over(forwards: bool, keeps: Option<bool>) -> [Staged; 2] {
    let plugin = || {
        let plugin = Told::listing(EventSet::of([EventKind::Signal]));
        assert!(forwards || plugin.take_observer(), "the first claim");
        plugin
    };
    let (scored, picked) = (plugin(), plugin());
    let record = || Signals::keeping(keeps == Some(true));
    let (first, second) = (record(), record());
    let fallback = |plugin: &Arc<Told>, signals: &Arc<Signals>| {
        let (plugin, signals) = (Arc::clone(plugin), Arc::clone(signals));
        keeps.map(|_| Reports { plugin, signals })
    };
    let scorer = staged(false, &scored, fallback(&scored, &first));
    let picker = staged(true, &picked, fallback(&picked, &second));
    [(scorer, scored, first), (picker, picked, second)]
}

type Made = Arc<Mutex<Vec<(Arc<Told>, Arc<Signals>)>>>;

/// The registry's name check and the build each create a new plugin and fallback. Only the
/// engine's stage receives signals, so the totals can include both pairs.
fn engine_over(as_picker: bool, keeps: bool) -> (Engine, Made) {
    let made = Made::default();
    let log = Arc::clone(&made);
    let fresh = move || {
        let plugin = Told::listing(EventSet::of([EventKind::Signal]));
        let signals = Signals::keeping(keeps);
        let pair = (Arc::clone(&plugin), Arc::clone(&signals));
        log.lock().expect("the log").push(pair);
        let fallback = Reports {
            plugin: Arc::clone(&plugin),
            signals,
        };
        (plugin, fallback)
    };
    let mut catalog = StageRegistry::builtin();
    let stages = if as_picker {
        let picker = move || -> Box<dyn Picker> {
            let (plugin, fallback) = fresh();
            Box::new(PluginPicker::new(plugin, Some(Box::new(fallback))))
        };
        let free = catalog.picker("told", picker);
        free.expect("a free name, the stage's own");
        r#""score":["prefix-affinity"],"pick":"told""#
    } else {
        let scorer = move || -> Box<dyn Scorer> {
            let (plugin, fallback) = fresh();
            Box::new(PluginScorer::new(plugin, Some(Box::new(fallback))))
        };
        let free = catalog.scorer("told", scorer);
        free.expect("a free name, the stage's own");
        r#""score":["told"],"pick":"best""#
    };
    let document = format!(r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{{stages}}}}}}}"#);
    let document: PolicySpec = serde_json::from_str(&document).expect("a well-formed document");
    let engine = document.validate_in(&catalog, &[]);
    (engine.expect("a document of this build"), made)
}

fn plugins_heard(made: &Made) -> u32 {
    let made = made.lock().expect("the log");
    made.iter().map(|(plugin, _)| plugin.signals()).sum()
}

fn fallbacks_told(made: &Made) -> (u32, u32) {
    let made = made.lock().expect("the log");
    let told = made.iter().map(|(_, signals)| signals.told());
    told.fold((0, 0), |(loads, others), (load, other)| {
        (loads + load, others + other)
    })
}

fn tell(stage: &dyn Lifecycle) {
    let lease = Lease::default();
    stage.on_decision_issued(&lease, &Decision::Pick(Pick::default()));
    stage.on_dispatched(&lease, &Target::default(), Side::Single, 0);
    stage.on_completed(
        &lease,
        &Outcome {
            side: Side::Single,
            served: WorkerId(1),
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            tokens_in: 0,
            tokens_out: 0,
            duration_micros: 0,
            tokens_cached: 0,
        },
    );
    stage.on_released(&lease, ReleaseReason::ClientGone);
    stage.on_membership(&Membership::Added(WorkerId(1)));
    stage.on_signal(&Signal::Health {
        worker: WorkerId(1),
        health: Health::default(),
    });
}

#[test]
fn a_profile_that_holds_a_plugins_stage_is_named_no_rows() {
    let named = |catalog: &StageRegistry, stages: &str| {
        let document: PolicySpec = serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{{stages},"pick":{{"best":{{"sample":16}}}}}}}}}}"#
        ))
        .expect("a well-formed document");
        let engine = document
            .validate_in(catalog, &[])
            .expect("a document of this build");
        (
            engine.sample_for("m", Phase::Single),
            engine.affinity_rows_cap("m", Phase::Single),
        )
    };
    let stock = StageRegistry::builtin();
    assert_eq!(named(&stock, r#""score":["prefix-affinity"]"#), (16, 16));
    // Use separate registries because the filter and scorer share a name.
    let mut filtering = StageRegistry::builtin();
    filtering
        .filter("quiet", || {
            Box::new(PluginFilter::new(Arc::new(Quiet::default()), None))
        })
        .expect("a free name, the stage's own");
    let filtered = r#""filter":["quiet"],"score":["prefix-affinity"]"#;
    assert_eq!(named(&filtering, filtered), (0, 0));
    let mut scoring = StageRegistry::builtin();
    scoring
        .scorer("quiet", || {
            Box::new(PluginScorer::new(Arc::new(Quiet::default()), None))
        })
        .expect("a free name, the stage's own");
    let scored = r#""score":["prefix-affinity","quiet"]"#;
    assert_eq!(named(&scoring, scored), (0, 0));
}

#[test]
fn a_plugins_stage_of_each_kind_is_taken_as_one_that_may_refuse_by_reports() {
    use crate::engine::framework::Filter;

    assert!(PluginFilter::new(Arc::new(Quiet::default()), None).refuses_by_reports());
    assert!(PluginScorer::new(Arc::new(Quiet::default()), None).refuses_by_reports());
    assert!(PluginPicker::new(Arc::new(Quiet::default()), None).refuses_by_reports());
}

#[test]
fn a_plugins_scorer_says_no_gate_of_its_own() {
    use crate::{
        document::spec::PrefixAffinityParams,
        policies::cache_aware::{Gates, PrefixAffinity},
    };

    let bare = PluginScorer::new(Arc::new(Quiet::default()), None);
    assert!(!bare.balances_load_against_affinity());
    let params = PrefixAffinityParams::default();
    let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), None, None));
    let fallback: Box<dyn Scorer> = Box::new(stage);
    assert!(fallback.balances_load_against_affinity());
    let behind = PluginScorer::new(Arc::new(Quiet::default()), Some(fallback));
    assert!(behind.needs().affinity);
    assert!(!behind.balances_load_against_affinity());
    assert!(!behind.reads_session_pins());

    let affinity = PluginScorer::new(
        Arc::new(Quiet::default()),
        Some(Box::new(crate::stages::SessionAffinity)),
    );
    assert!(affinity.reads_session_pins());
    assert!(affinity.orders_by_its_rows());
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        assert!(affinity.orders_by_its_rows_at(phase), "{phase:?}");
    }
}

#[test]
fn a_plugins_scorer_forwards_orders_by_its_rows_from_its_fallback() {
    use crate::{
        document::spec::BucketParams,
        policies::bucket::Bucket,
        stages::{LeastRequests, ResidentWork},
    };

    let bare = PluginScorer::new(Arc::new(Quiet::default()), None);
    assert!(!bare.orders_by_its_rows());
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        assert!(!bare.orders_by_its_rows_at(phase), "{phase:?}");
    }

    let least_requests =
        PluginScorer::new(Arc::new(Quiet::default()), Some(Box::new(LeastRequests)));
    assert!(!least_requests.orders_by_its_rows());
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        assert!(!least_requests.orders_by_its_rows_at(phase), "{phase:?}");
    }

    let resident = PluginScorer::new(
        Arc::new(Quiet::default()),
        Some(Box::new(ResidentWork::new(0))),
    );
    assert!(resident.orders_by_its_rows());
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        assert!(resident.orders_by_its_rows_at(phase), "{phase:?}");
    }

    let bucket = PluginScorer::new(
        Arc::new(Quiet::default()),
        Some(Box::new(Bucket::new(&BucketParams::default()))),
    );
    assert!(bucket.orders_by_its_rows());
    assert!(bucket.orders_by_its_rows_at(Phase::Prefill));
    for phase in [Phase::Single, Phase::Decode, Phase::Encode] {
        assert!(bucket.orders_at(phase), "primary still orders {phase:?}");
        assert!(!bucket.orders_by_its_rows_at(phase), "{phase:?}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_plugins_scorer_limits_bucket_fallback_row_hold_to_prefill() {
    use std::cell::Cell;

    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    use crate::{
        document::{spec::BucketParams, AppliedSpec},
        engine::{
            framework::HeldAhead,
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            records::worker_id,
            PlaceRequest,
        },
        policies::bucket::Bucket,
    };

    #[derive(Debug)]
    struct PreferSecond;

    impl DecisionScope for PreferSecond {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl BoundPlugin for PreferSecond {
        fn name(&self) -> &'static str {
            "prefer-second"
        }
        fn failure(&self) -> Failure {
            Failure::Open
        }
        fn needs(&self) -> Needs {
            Needs::default()
        }
        fn observes(&self) -> EventSet {
            EventSet::NONE
        }
        fn plugin_id(&self) -> usize {
            std::ptr::from_ref(self).cast::<()>() as usize
        }
        fn take_observer(&self) -> bool {
            false
        }
        fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
            Err(Fallback)
        }
        fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
            Err(Fallback)
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            kept: &[u32],
            out: &mut [f32],
        ) -> Result<TieBand, Fallback> {
            for (slot, &pos) in out.iter_mut().zip(kept) {
                *slot = if pos == 1 { 1.0 } else { 0.0 };
            }
            Ok(TieBand::NORMALIZED)
        }
        fn pick(&self, _: &RequestFacts<'_>, _: &[u32], _: &[f32]) -> Result<u32, Fallback> {
            Err(Fallback)
        }
        fn observe_issued(&self, _: &Lease, _: &Decision) {}
        fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}
        fn observe_completed(&self, _: &Lease, _: &Outcome) {}
        fn observe_released(&self, _: &Lease, _: ReleaseReason) {}
        fn observe_membership(&self, _: &Membership<'_>) {}
        fn observe_signal(&self, _: &Signal<'_>) {}
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("prefer-second", || {
            Box::new(PluginScorer::new(
                Arc::new(PreferSecond),
                Some(Box::new(Bucket::new(&BucketParams::default()))),
            ))
        })
        .expect("custom plugin scorer registers");

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "plain": {
                "filter": ["healthy", "not-tried"],
                "score": ["least-requests"],
                "pick": "best"
            },
            "plugin": {
                "filter": ["healthy", "not-tried"],
                "score": ["prefer-second"],
                "pick": "best"
            }
        },
        "bindings": [
            { "match": { "model": "single-*" }, "profile": "plugin" },
            {
                "match": { "model": "prefill-*" },
                "plan": "pd-pair",
                "profile": { "prefill": "plugin", "decode": "plain" }
            },
            {
                "match": { "model": "decode-*" },
                "plan": "pd-pair",
                "profile": { "prefill": "plain", "decode": "plugin" }
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");

    assert_eq!(
        spec.engine().turns_for("single-a", Phase::Single),
        HeldAhead::No,
        "Bucket fallback must not force single-request admission scan"
    );
    assert!(
        spec.engine().pair_held_for("prefill-a"),
        "Bucket fallback must still hold prefill side"
    );
    assert!(
        !spec.engine().pair_held_for("decode-a"),
        "Bucket fallback must not hold decode side"
    );

    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let workers: Arc<[Arc<dyn Worker>]> = (0..3)
        .map(|i| ready_worker(&format!("http://worker-{i}:8000"), "single-a"))
        .collect();
    let members = PublishedList::new(Arc::clone(&workers));
    let asked = Cell::new(0usize);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of("single-a", WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&request).expect("placed").id();
    assert_eq!(
        placed,
        worker_id(workers[1].as_ref()),
        "primary plugin still scores single requests"
    );
    assert_eq!(
        asked.get(),
        1,
        "single request checks admits only on picked target"
    );
}

#[cfg(feature = "in-process")]
#[tokio::test(start_paused = true)]
async fn a_plugins_scorer_holds_ruled_single_requests_for_row_dependent_fallback() {
    use std::{cell::RefCell, collections::HashMap, time::Duration};

    use smg_worker::{
        identity::basic::Worker,
        load::state::{one_rank_load, TestFeed},
        test_support::ready_worker,
    };

    use crate::{
        document::AppliedSpec,
        engine::{
            framework::HeldAhead,
            in_process::{lists::PublishedList, InProcess, WorkerLists},
            records::worker_id,
            PlaceRequest,
        },
        stages::ResidentWork,
    };

    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("quiet", || {
            Box::new(PluginScorer::new(
                Arc::new(Quiet::default()),
                Some(Box::new(ResidentWork::new(0))),
            ))
        })
        .expect("custom plugin scorer registers");

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "plugin": {
                "filter": ["healthy", "not-tried"],
                "score": ["quiet"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "single-*" }, "profile": "plugin" }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");

    assert_eq!(
        spec.engine().turns_for("single-a", Phase::Single),
        HeldAhead::Yes(false),
        "ResidentWork fallback must hold ruled single requests ahead of scoring"
    );

    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let workers: Arc<[Arc<dyn Worker>]> = (0..3)
        .map(|i| ready_worker(&format!("http://worker-{i}:8000"), "single-a"))
        .collect();
    let listed: Vec<WorkerId> = workers.iter().map(|w| worker_id(w.as_ref())).collect();

    // Counting refused worker 2's 0 resident tokens would set worker 1's uncounted fallback floor
    // to 0 and select worker 1 over worker 0.
    let reports: HashMap<_, _> = [(0, 90_000), (2, 0)]
        .into_iter()
        .map(|(at, resident)| {
            let url = format!("http://worker-{at}:8000");
            let mut report = one_rank_load(0, 0.1, 1_000.0);
            report.loads[0].num_resident_tokens = Some(resident);
            (url, report)
        })
        .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    tokio::time::sleep(Duration::from_millis(1)).await;
    workers[1].increment_load();

    let narrowed: Arc<[Arc<dyn Worker>]> = workers[..2].iter().cloned().collect();
    let prefiltered = PublishedList::new(narrowed);
    let alone = engine
        .place(&PlaceRequest::of(
            "single-a",
            WorkerLists::Single(prefiltered.lent()),
        ))
        .expect("prefiltered placed")
        .id();

    let members = PublishedList::new(Arc::clone(&workers));
    let refused = listed[2];
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        id != refused
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of("single-a", WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&request).expect("ruled placed").id();
    task.abort();

    assert_eq!(alone, listed[0], "prefiltered pool selects worker 0");
    assert_eq!(
        placed, alone,
        "ruled placement must match prefiltered pool and exclude refused worker 2"
    );
    assert_eq!(
        *asked.borrow(),
        [&listed[..], &[placed]].concat(),
        "admits runs over the whole list ahead of scoring, then the pick"
    );
}

#[test]
fn the_scorer_adapter_returns_the_band_its_plugin_answered() {
    let facts = RequestFacts::default();
    let candidates = [Candidate::default()];
    let kept = [0];
    let mut out = [0.0];
    let band = TieBand(0.3125);
    let scorer = PluginScorer::new(Arc::new(Quiet(Some(band))), None);
    assert_eq!(scorer.score(&facts, &candidates, &kept, &mut out), band);

    let fallback = Box::new(Kept(Arc::default()));
    let scorer = PluginScorer::new(Arc::new(Quiet::default()), Some(fallback));
    assert_eq!(
        scorer.score(&facts, &candidates, &kept, &mut out),
        Kept::BAND
    );
}

#[test]
fn an_adapter_hands_the_kinds_the_row_lists_and_no_other() {
    let alone = EventKind::EVERY.map(|kind| EventSet::of([kind]));
    let two = EventSet::of([EventKind::Completed, EventKind::Signal]);
    for listed in [EventSet::NONE, EventSet::ALL, two]
        .into_iter()
        .chain(alone)
    {
        let wanted = EventKind::EVERY.map(|kind| u32::from(listed.contains(kind)));
        let scored = Told::listing(listed);
        tell(&PluginScorer::new(Arc::clone(&scored), None));
        assert_eq!(scored.told(), wanted, "the scorer, {listed:?}");
        let picked = Told::listing(listed);
        tell(&PluginPicker::new(Arc::clone(&picked), None));
        assert_eq!(picked.told(), wanted, "the picker, {listed:?}");
    }
}

/// The controller omits the first worker only for a pair's decode restored after prefill ended.
#[test]
fn an_issue_whose_pick_names_no_first_worker_is_forwarded_to_no_plugin() {
    let issued = |first: u64| {
        let mut targets = Targets::new();
        for id in [first, 9] {
            targets.push(Target {
                id: WorkerId(id),
                ..Target::default()
            });
        }
        Decision::Pick(Pick {
            targets,
            ..Pick::default()
        })
    };
    let lease = Lease {
        side: Side::Decode,
        ..Lease::default()
    };
    for as_picker in [false, true] {
        let heard = Told::listing(EventSet::ALL);
        let stage = staged(as_picker, &heard, None);
        stage.on_decision_issued(&lease, &issued(0));
        assert_eq!(heard.told(), [0; 6], "{}", role(as_picker));
        stage.on_decision_issued(&lease, &issued(7));
        stage.on_dispatched(&lease, &Target::default(), Side::Decode, 0);
        assert_eq!(heard.told(), [1, 1, 0, 0, 0, 0], "{}", role(as_picker));
    }
}

#[test]
fn a_plugin_that_hears_needs_the_lifecycle_whichever_adapter_forwards() {
    let hearing = Told::listing(EventSet::of([EventKind::Released]));
    let first = PluginScorer::new(Arc::clone(&hearing), None);
    let second = PluginPicker::new(Arc::clone(&hearing), None);
    tell(&second);
    assert_eq!(
        hearing.told(),
        [0; 6],
        "the second adapter forwards nothing"
    );
    tell(&first);
    assert_eq!(hearing.told(), [0, 0, 0, 1, 0, 0]);
    assert!(first.needs_lifecycle() && second.needs_lifecycle());

    let unlisted = Told::listing(EventSet::NONE);
    assert!(!PluginScorer::new(Arc::clone(&unlisted), None).needs_lifecycle());
    assert!(!PluginPicker::new(Arc::clone(&unlisted), None).needs_lifecycle());
    let kept: Box<dyn Scorer> = Box::new(Kept(Arc::default()));
    assert!(PluginScorer::new(unlisted, Some(kept)).needs_lifecycle());
}

#[test]
fn a_fallback_is_told_every_event_whatever_the_row_lists() {
    for listed in [
        EventSet::NONE,
        EventSet::of([EventKind::Issued]),
        EventSet::ALL,
    ] {
        let calls = Arc::new(AtomicU32::new(0));
        let fallback: Box<dyn Scorer> = Box::new(Kept(Arc::clone(&calls)));
        tell(&PluginScorer::new(Told::listing(listed), Some(fallback)));
        assert_eq!(calls.load(Ordering::Relaxed), 6, "{listed:?}");
    }
}

#[test]
fn a_stage_that_forwards_answers_its_part_that_hears_on_for_the_plugin() {
    for as_picker in [false, true] {
        let role = role(as_picker);
        let hearing = Told::listing(EventSet::ALL);
        let record = Signals::keeping(false);
        let fallback = || Reports {
            plugin: Arc::clone(&hearing),
            signals: Arc::clone(&record),
        };
        let first = staged(as_picker, &hearing, Some(fallback()));
        let part = first.lasting_part().expect("the stage forwards");
        tell(part);
        assert_eq!(hearing.told(), [1; 6], "{role}: each kind once");
        assert_eq!(record.told(), (0, 0), "{role}: its fallback is told none");

        let second = staged(as_picker, &hearing, Some(fallback()));
        assert!(second.lasting_part().is_none(), "{role}: the second made");
        let unlisted = Told::listing(EventSet::NONE);
        let quiet = staged(as_picker, &unlisted, None);
        assert!(
            quiet.lasting_part().is_none(),
            "{role}: a row that lists none"
        );
    }
}

#[test]
fn a_document_naming_a_plugin_that_hears_is_built_by_every_host() {
    let catalog_of = |listed: EventSet| {
        let plugin = Told::listing(listed);
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer("told", move || {
                Box::new(PluginScorer::new(Arc::clone(&plugin), None))
            })
            .expect("a free name, the stage's own");
        catalog
    };
    let document = || -> PolicySpec {
        serde_json::from_str(
            r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["told"],"pick":"best"}}}"#,
        )
        .expect("a well-formed document")
    };
    let hearing = EventSet::of([EventKind::Signal]);

    let served = document()
        .validate_in(&catalog_of(hearing), &[])
        .expect("every host makes the calls");
    assert!(served.needs_lifecycle());
    let unheard = document()
        .validate_in(&catalog_of(EventSet::NONE), &[])
        .expect("a plugin that hears nothing needs no call");
    assert!(!unheard.needs_lifecycle());
}

struct Loads(Arc<Told>);

impl Loaded for Loads {
    type Bound = Told;

    fn name(&self) -> &'static str {
        "told"
    }

    fn observes(&self) -> EventSet {
        self.0.observes
    }

    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<Told>> {
        let plugin = Arc::clone(&self.0);
        Box::new(move || Arc::clone(&plugin))
    }
}

#[cfg(feature = "in-process")]
struct LoadsExposed(Arc<Told>, HeaderSet);

#[cfg(feature = "in-process")]
impl Loaded for LoadsExposed {
    type Bound = Told;

    fn name(&self) -> &'static str {
        "told"
    }

    fn observes(&self) -> EventSet {
        self.0.observes
    }

    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<Told>> {
        let plugin = Arc::clone(&self.0);
        Box::new(move || Arc::clone(&plugin))
    }

    fn exposed_headers(&self) -> HeaderSet {
        self.1
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_plugin_suppresses_the_priority_header_warning_only_when_it_exposes_that_header_position() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::admission::edges::tests::logged, InProcess},
    };

    let warned = |said: &str| {
        said.lines()
            .filter(|line| line.contains("has no effect on priority"))
            .count()
    };
    let run = |headers: &str, exposed: HeaderSet| {
        let mut catalog = StageRegistry::builtin();
        let loaded = Arc::new(LoadsExposed(Told::listing(EventSet::NONE), exposed));
        catalog.plugin(&loaded).expect("a free name");
        let written = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "view":{{"headers":[{headers}]}},
                "plugins":{{"told":{{}}}},
                "profiles":{{"p":{{"score":["told"],"pick":"best"}}}}}}"#
        );
        let document: PolicySpec = serde_json::from_str(&written).expect("well-formed document");
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
        logged(|| InProcess::warn_of_start(&spec))
    };

    let default_exposure = run(r#""x-smg-priority""#, HeaderSet::NONE);
    assert_eq!(
        warned(&default_exposure),
        1,
        "default plugin exposure must still warn: {default_exposure}"
    );
    let wrong_position = run(r#""x-session-id","x-smg-priority""#, HeaderSet::of([0]));
    assert_eq!(
        warned(&wrong_position),
        1,
        "exposing index 0 must still warn for index 1: {wrong_position}"
    );
    assert!(wrong_position.contains("path=view.headers[1]"));
    let matching_position = run(r#""x-session-id","x-smg-priority""#, HeaderSet::of([1]));
    assert_eq!(
        warned(&matching_position),
        0,
        "exposing index 1 suppresses the warning: {matching_position}"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_catalog_shows_a_plugin_of_no_kind_it_reads_by_its_name_alone() {
    let mut catalog = StageRegistry::builtin();
    assert_eq!(catalog.plugins_shown().count(), 0, "the stock catalog");
    let loaded = Arc::new(Loads(Told::listing(EventSet::NONE)));
    catalog.plugin(&loaded).expect("a free name");
    let shown: Vec<_> = catalog.plugins_shown().collect();
    assert_eq!(shown, [("told", None)]);
}

#[cfg(feature = "in-process")]
#[test]
fn a_plugin_reads_the_band_of_an_admission_with_a_load_limit() {
    let mut catalog = StageRegistry::builtin();
    let loaded = Arc::new(Loads(Told::listing(EventSet::NONE)));
    catalog.plugin(&loaded).expect("a free name");
    let limited = r#","admissions":{"load":{
        "load_limits":{"single":[{"limit":8,"metrics":[{"name":"load.queued"}]}]}}}"#;
    for (more, admission, cuts) in [("", "", false), (limited, r#","admission":"load""#, true)] {
        let written = format!(
            r#"{{"apiVersion":"smg.policy/v1","plugins":{{"told":{{}}}},
                "profiles":{{"p":{{"score":["told"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"{admission}}}]{more}}}"#
        );
        let document: PolicySpec = serde_json::from_str(&written).expect("a well-formed document");
        let engine = document.validate_in(&catalog, &[]);
        assert_eq!(
            engine.expect("the document validates").cuts_bands(),
            cuts,
            "{written}"
        );
    }
}

/// Only a kept profile's plugins go along to the copies' document. One that hears events and is a
/// filter there is refused as in any document, since nothing would tell it.
#[cfg(feature = "in-process")]
#[test]
fn the_copies_document_holds_the_plugins_that_a_copy_is_placed_by() {
    let told = r#"{ "score": ["told"], "pick": "best" }"#;
    let plain = r#"{ "pick": "random" }"#;
    let filter = r#"{ "filter": ["told"], "pick": "random" }"#;
    let hearing = EventSet::of([EventKind::Signal]);
    let compared = r#""compare": "next","#;
    for (live, next, first, more, listed, held, validates) in [
        (plain, told, "next", "", EventSet::NONE, false, true),
        (plain, told, "live", compared, EventSet::NONE, false, true),
        (told, plain, "next", "", hearing, true, true),
        (filter, told, "next", "", EventSet::NONE, true, true),
        (filter, told, "next", "", hearing, true, false),
    ] {
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        let loaded = Arc::new(Loads(Told::listing(listed)));
        catalog.plugin(&loaded).expect("a free name");
        let written = format!(
            r#"{{ "apiVersion": "smg.policy/v1", "plugins": {{ "told": {{}} }},
                "view": {{ "labels": ["lane=live", "lane=trial"] }},
                "profiles": {{ "live": {live}, "next": {next} }},
                "bindings": [
                    {{ "match": {{ "model": "small-*" }}, "labels": ["lane=live"], "profile": "{first}" }},
                    {{ "labels": ["lane=live"], "profile": "live", {more} "shadow": {{ "labels": ["lane=trial"] }} }}
                ] }}"#
        );
        let document: PolicySpec = serde_json::from_str(&written).expect("a well-formed document");
        let whole = document.validate_in(&catalog, &[]);
        assert!(whole.is_ok(), "{:?}: {written}", whole.err());
        let copies = document.for_copies().expect("a binding has a shadow");
        let read = copies.validate_in(&catalog, &[]);
        assert_eq!(read.is_ok(), validates, "{:?}: {written}", read.err());
        assert_eq!(copies.plugins.contains_key("told"), held, "{written}");
    }
}

#[test]
fn a_plugin_named_in_the_block_meets_the_checks_a_registered_adapter_meets() {
    let catalog_of = |listed: EventSet| {
        let mut catalog = StageRegistry::builtin();
        let loaded = Arc::new(Loads(Told::listing(listed)));
        catalog.plugin(&loaded).expect("a free name");
        catalog
    };
    let read =
        |text: &str| -> PolicySpec { serde_json::from_str(text).expect("a well-formed document") };
    let scored = r#"{"apiVersion":"smg.policy/v1","plugins":{"told":{}},"profiles":{"p":{"score":["told"],"pick":"best"}}}"#;
    let hearing = EventSet::of([EventKind::Signal]);

    let served = read(scored)
        .validate_in(&catalog_of(hearing), &[])
        .expect("every host makes the calls");
    assert!(served.needs_lifecycle());
    let unheard = read(scored)
        .validate_in(&catalog_of(EventSet::NONE), &[])
        .expect("a plugin that hears nothing needs no call");
    assert!(!unheard.needs_lifecycle());

    let shadowed = |binding: &str| {
        let profiles = r#"{"live":{"pick":"best"},"p":{"score":["told"],"pick":"best"}}"#;
        let document = format!(
            r#"{{"apiVersion":"smg.policy/v1","plugins":{{"told":{{}}}},"profiles":{profiles},"bindings":[{binding}]}}"#
        );
        read(&document).validate_in(&catalog_of(EventSet::NONE), &[])
    };
    let single = shadowed(r#"{"profile":"live","compare":"p"}"#);
    assert!(single.is_ok(), "{:?}", single.err());
    let side = shadowed(
        r#"{"plan":"pd-pair","profile":{"prefill":"live","decode":"live"},
            "compare":{"decode":"p"}}"#,
    );
    let side = side.expect("a side's shadow may name a plugin");
    let shown = [Phase::Prefill, Phase::Decode].map(|phase| side.reads_for("m", phase).1);
    assert_eq!(shown, [false, true]);
}

#[test]
fn a_plugins_stage_keeps_reports_where_its_fallback_does() {
    let report = Signal::load(WorkerId(1), 0, LoadRow::default(), 0);
    for forwards in [true, false] {
        for (keeps, answer) in [(Some(true), true), (Some(false), false), (None, false)] {
            for (stage, _, _) in over(forwards, keeps) {
                assert_eq!(stage.keeps_loads(), answer, "{keeps:?}, {forwards}");
            }
        }
    }
    let no_signal = [EventSet::NONE, EventSet::of([EventKind::Dispatched])];
    for as_picker in [false, true] {
        for listed in no_signal {
            let unlisted = Told::listing(listed);
            let record = Signals::keeping(true);
            let fallback = Reports {
                plugin: Arc::clone(&unlisted),
                signals: Arc::clone(&record),
            };
            let stage = staged(as_picker, &unlisted, Some(fallback));
            assert!(stage.keeps_loads(), "{listed:?}, {}", role(as_picker));
            assert_eq!(record.asked(), 1, "{listed:?}, {}", role(as_picker));
            stage.on_signal(&report);
            assert_eq!((record.told(), unlisted.signals()), ((1, 0), 0));
            assert_eq!(record.asked(), 1, "no question at the report");
        }
        let (idle, _) = engine_over(as_picker, false);
        assert!(!idle.keeps_loads(), "{}", role(as_picker));
        let (engine, made) = engine_over(as_picker, true);
        assert!(engine.keeps_loads(), "{}", role(as_picker));
        assert_eq!(fallbacks_told(&made), (0, 0), "a build tells nothing");
        #[cfg(feature = "in-process")]
        {
            engine.tell_loads(|tell| tell(&report));
            assert_eq!(fallbacks_told(&made), (1, 0), "{}", role(as_picker));
            assert_eq!(plugins_heard(&made), 0, "{}", role(as_picker));
        }
    }
}

#[test]
fn a_plugin_hears_no_load_report_through_a_stage_whose_fallback_keeps_reports() {
    let health = Signal::health(WorkerId(1), Health::default());
    let veto = Signal::gateway_veto(WorkerId(1), 0);
    let report = Signal::load(WorkerId(1), 0, LoadRow::default(), 0);
    let of_a_rank = Signal::load(WorkerId(1), 1, LoadRow::default(), 0);
    for forwards in [true, false] {
        let heard = |signals: u32| if forwards { signals } else { 0 };
        for (stage, plugin, fallback) in over(forwards, Some(true)) {
            stage.on_signal(&health);
            assert_eq!(plugin.signals(), heard(1), "the health");
            stage.on_signal(&report);
            stage.on_signal(&of_a_rank);
            assert_eq!(plugin.signals(), heard(1), "no load report");
            stage.on_signal(&veto);
            assert_eq!(plugin.signals(), heard(2), "the veto");
            assert_eq!(fallback.told(), (2, 2));
            assert_eq!(fallback.behind(), [1, 1, 1, 2].map(heard));
            assert_eq!(fallback.ranks(), [0, 1], "each report's own rank");
        }
    }
    for as_picker in [false, true] {
        let (engine, made) = engine_over(as_picker, true);
        engine.on_signal(&report);
        assert_eq!(plugins_heard(&made), 0, "{}", role(as_picker));
        engine.on_signal(&health);
        assert_eq!(plugins_heard(&made), 1, "{}", role(as_picker));
        assert_eq!(fallbacks_told(&made), (1, 1), "{}", role(as_picker));
    }
}

#[test]
fn a_plugin_hears_a_load_report_through_a_stage_whose_fallback_keeps_none() {
    let report = Signal::load(WorkerId(1), 0, LoadRow::default(), 0);
    let of_a_rank = Signal::load(WorkerId(1), 1, LoadRow::default(), 0);
    for forwards in [true, false] {
        let heard = |reports: u32| if forwards { reports } else { 0 };
        for keeps in [Some(false), None] {
            for (stage, plugin, fallback) in over(forwards, keeps) {
                stage.on_signal(&report);
                stage.on_signal(&of_a_rank);
                assert_eq!(plugin.signals(), heard(2), "{keeps:?}, {forwards}");
                let (told, behind, ranks) = match keeps {
                    Some(_) => (2, vec![heard(1), heard(2)], vec![0, 1]),
                    None => (0, vec![], vec![]),
                };
                assert_eq!(fallback.told(), (told, 0), "{keeps:?}, {forwards}");
                assert_eq!(fallback.behind(), behind, "{keeps:?}, {forwards}");
                assert_eq!(fallback.ranks(), ranks, "{keeps:?}, {forwards}");
            }
        }
    }
    for as_picker in [false, true] {
        let (engine, made) = engine_over(as_picker, false);
        engine.on_signal(&report);
        assert_eq!(plugins_heard(&made), 1, "{}", role(as_picker));
        assert_eq!(fallbacks_told(&made), (1, 0), "{}", role(as_picker));
    }
}

#[test]
fn a_plugins_stage_keeps_its_fallbacks_first_answer() {
    let report = Signal::load(WorkerId(1), 0, LoadRow::default(), 0);
    for first in [true, false] {
        for (stage, plugin, fallback) in over(true, Some(first)) {
            fallback.turn(!first);
            assert_eq!(stage.keeps_loads(), first);
            stage.on_signal(&report);
            assert_eq!(plugin.signals(), u32::from(!first), "first: {first}");
            assert_eq!(fallback.told(), (1, 0));
            assert_eq!(fallback.asked(), 1, "asked where the stage was made");
        }
        for as_picker in [false, true] {
            let (engine, made) = engine_over(as_picker, first);
            for (_, fallback) in made.lock().expect("the log").iter() {
                fallback.turn(!first);
            }
            assert_eq!(engine.keeps_loads(), first, "{}", role(as_picker));
            #[cfg(feature = "in-process")]
            {
                engine.tell_loads(|tell| tell(&report));
                assert_eq!(plugins_heard(&made), 0, "{}", role(as_picker));
                assert_eq!(fallbacks_told(&made), (u32::from(first), 0));
            }
            let made = made.lock().expect("the log");
            let once = made.iter().all(|(_, fallback)| fallback.asked() == 1);
            assert!(once, "{}", role(as_picker));
        }
    }
}

#[test]
fn a_fallback_whose_answer_panics_leaves_the_lifecycle_unclaimed() {
    // The registry runs the factory to check a free name. A panic must leave that name free.
    use std::panic::{catch_unwind, AssertUnwindSafe};
    for as_picker in [false, true] {
        let plugin = Told::listing(EventSet::of([EventKind::Signal]));
        let record = Arc::new(Signals {
            fails: AtomicBool::new(true),
            ..Signals::default()
        });
        let fallback = Reports {
            plugin: Arc::clone(&plugin),
            signals: Arc::clone(&record),
        };
        let made = catch_unwind(AssertUnwindSafe(|| {
            staged(as_picker, &plugin, Some(fallback))
        }));
        assert!(made.is_err(), "the answer fails, {}", role(as_picker));
        assert_eq!(record.asked(), 1, "{}", role(as_picker));
        assert!(plugin.bound().is_empty(), "{}", role(as_picker));
        let next = staged(!as_picker, &plugin, None);
        let stage = if as_picker { Stage::Score } else { Stage::Pick };
        assert_eq!(plugin.bound(), [stage], "the stage made next");
        next.on_signal(&Signal::health(WorkerId(1), Health::default()));
        assert_eq!(plugin.signals(), 1, "the stage made next forwards");
    }
    let factory = |fails: bool| {
        move || -> Box<dyn Scorer> {
            let plugin = Told::listing(EventSet::NONE);
            let signals = Arc::new(Signals {
                fails: AtomicBool::new(fails),
                ..Signals::default()
            });
            let fallback = Reports {
                plugin: Arc::clone(&plugin),
                signals,
            };
            Box::new(PluginScorer::new(plugin, Some(Box::new(fallback))))
        }
    };
    let mut catalog = StageRegistry::builtin();
    let admitted = catch_unwind(AssertUnwindSafe(|| {
        catalog.scorer("told", factory(true)).is_ok()
    }));
    assert!(admitted.is_err(), "the name check runs the factory");
    let free = catalog.scorer("told", factory(false));
    assert!(free.is_ok(), "the name stays free");
}

#[test]
fn shared_plugin_sizes_prefill_sends_regardless_of_profile_order() {
    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);
    let signal = EventSet::of([EventKind::Signal]);

    let shared = Told::listing_with(issued, sized);
    let first = PluginScorer::new(Arc::clone(&shared), None);
    let second = PluginPicker::new(Arc::clone(&shared), None);
    assert_eq!(first.hears(), issued);
    assert_eq!(second.hears(), EventSet::NONE);
    assert!(first.sizes_leases());
    assert!(second.sizes_leases());
    assert!(!PluginScorer::new(Told::listing(issued), None).sizes_leases());

    let via_plugin = |observes: EventSet, needs: Needs, json: &str| {
        let mut catalog = StageRegistry::builtin();
        let loaded = Arc::new(Loads(Told::listing_with(observes, needs)));
        catalog.plugin(&loaded).expect("a free name");
        let document: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
        document
            .validate_in(&catalog, &[])
            .expect("spec validates")
            .sizes_prefill_sends()
    };

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let scorer_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"told":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "{decode}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        assert!(
            via_plugin(issued, sized, &scorer_json),
            "shared plugin scorer ({prefill}, {decode}) must size prefill sends"
        );
        assert!(
            !via_plugin(signal, sized, &scorer_json),
            "signal-only plugin scorer ({prefill}, {decode}) must not size prefill sends"
        );
        assert!(
            !via_plugin(issued, Needs::default(), &scorer_json),
            "unsized plugin scorer ({prefill}, {decode}) must not size prefill sends"
        );
    }

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let picker_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"told":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy"],"pick":"told"}},
                    "{decode}":{{"filter":["healthy"],"pick":"told"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        assert!(
            via_plugin(issued, sized, &picker_json),
            "shared plugin picker ({prefill}, {decode}) must size prefill sends"
        );
        assert!(
            !via_plugin(signal, sized, &picker_json),
            "signal-only plugin picker ({prefill}, {decode}) must not size prefill sends"
        );

        let filter_and_scorer_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"told":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        assert!(
            via_plugin(issued, sized, &filter_and_scorer_json),
            "shared plugin filter+scorer ({prefill}, {decode}) must size prefill sends"
        );
        assert!(
            !via_plugin(signal, sized, &filter_and_scorer_json),
            "signal-only plugin filter+scorer ({prefill}, {decode}) must not size prefill sends"
        );

        // Direct PluginScorer / PluginPicker registration sharing one BoundPlugin across profiles.
        let direct_scorer_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "{decode}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer_with("told", {
                let shared = Arc::clone(&shared);
                move |_| Ok(Box::new(PluginScorer::new(Arc::clone(&shared), None)))
            })
            .expect("a free name");
        let document: PolicySpec =
            serde_json::from_str(&direct_scorer_json).expect("valid policy spec");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "direct shared PluginScorer ({prefill}, {decode}) must size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(
            shared.told()[Told::at(EventKind::Issued)],
            1,
            "direct shared PluginScorer ({prefill}, {decode}) must keep one live Issued forwarder"
        );

        let direct_picker_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy"],"pick":"told"}},
                    "{decode}":{{"filter":["healthy"],"pick":"told"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker_with("told", {
                let shared = Arc::clone(&shared);
                move |_| Ok(Box::new(PluginPicker::new(Arc::clone(&shared), None)))
            })
            .expect("a free name");
        let document: PolicySpec =
            serde_json::from_str(&direct_picker_json).expect("valid policy spec");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "direct shared PluginPicker ({prefill}, {decode}) must size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(
            shared.told()[Told::at(EventKind::Issued)],
            1,
            "direct shared PluginPicker ({prefill}, {decode}) must keep one live Issued forwarder"
        );
    }

    let decode_only_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plugins":{"told":{}},
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "a_decode":{"filter":["healthy"],"score":["told"],"pick":"best"},
            "z_prefill":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"z_prefill","decode":"a_decode"}},
            {"match":{"model":"*"},"profile":"z_prefill"}
        ]}"#;
    assert!(
        !via_plugin(issued, sized, decode_only_json),
        "decode-only plugin must not size prefill sends"
    );
}

#[test]
fn unsized_plugin_with_prefix_affinity_fallback_does_not_size_prefill_sends() {
    use crate::{
        document::spec::PrefixAffinityParams,
        policies::cache_aware::{Gates, PrefixAffinity},
    };

    let issued = EventSet::of([EventKind::Issued]);
    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };

    #[derive(Debug)]
    struct SizedLeaseFallback;
    impl Lifecycle for SizedLeaseFallback {
        fn needs_lifecycle(&self) -> bool {
            true
        }
    }
    impl Scorer for SizedLeaseFallback {
        fn name(&self) -> &'static str {
            "sized-lease-fallback"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs {
                prompt_size: true,
                ..Needs::default()
            }
        }
    }

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "{decode}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");

        let unsized_plugin = Told::listing_with(issued, Needs::default());
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer_with("told", {
                let shared = Arc::clone(&unsized_plugin);
                move |_| {
                    let fallback =
                        PrefixAffinity::new(&PrefixAffinityParams::default(), Gates::default());
                    Ok(Box::new(PluginScorer::new(
                        Arc::clone(&shared),
                        Some(Box::new(fallback)),
                    )))
                }
            })
            .expect("a free name");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            !engine.sizes_prefill_sends(),
            "unsized Issued plugin with PrefixAffinity fallback ({prefill}, {decode}) must not size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(unsized_plugin.told()[Told::at(EventKind::Issued)], 1);

        let unsized_with_lease_fallback = Told::listing_with(issued, Needs::default());
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer_with("told", {
                let shared = Arc::clone(&unsized_with_lease_fallback);
                move |_| {
                    Ok(Box::new(PluginScorer::new(
                        Arc::clone(&shared),
                        Some(Box::new(SizedLeaseFallback)),
                    )))
                }
            })
            .expect("a free name");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "unsized plugin with sized lease-listening fallback ({prefill}, {decode}) must size prefill sends"
        );

        let sized_plugin = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer_with("told", {
                let shared = Arc::clone(&sized_plugin);
                move |_| {
                    let fallback =
                        PrefixAffinity::new(&PrefixAffinityParams::default(), Gates::default());
                    Ok(Box::new(PluginScorer::new(
                        Arc::clone(&shared),
                        Some(Box::new(fallback)),
                    )))
                }
            })
            .expect("a free name");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "sized Issued plugin with PrefixAffinity fallback ({prefill}, {decode}) must size prefill sends"
        );
    }
}

#[test]
fn direct_filter_only_plugin_does_not_size_prefill_sends() {
    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let filter_only_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"pick":"round-robin"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter("told", {
                let shared = Arc::clone(&shared);
                move || Box::new(PluginFilter::new(Arc::clone(&shared), None))
            })
            .expect("a free name");
        let document: PolicySpec =
            serde_json::from_str(&filter_only_json).expect("valid policy spec");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            !engine.sizes_prefill_sends(),
            "direct filter-only plugin ({prefill}, {decode}) must not size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(shared.told()[Told::at(EventKind::Issued)], 0);

        let filter_and_other_scorer_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["other"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let filter_plugin = Told::listing_with(issued, sized);
        let other_plugin = Arc::new(Told {
            name: Some("other"),
            observes: issued,
            needs: sized,
            ..Told::default()
        });
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("told", {
                let filter_plugin = Arc::clone(&filter_plugin);
                move |_| {
                    Ok(Box::new(PluginFilter::new(
                        Arc::clone(&filter_plugin),
                        None,
                    )))
                }
            })
            .expect("a free name");
        catalog
            .scorer_with("other", {
                let other_plugin = Arc::clone(&other_plugin);
                move |_| Ok(Box::new(PluginScorer::new(Arc::clone(&other_plugin), None)))
            })
            .expect("a free name");
        let document: PolicySpec =
            serde_json::from_str(&filter_and_other_scorer_json).expect("valid policy spec");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            !engine.sizes_prefill_sends(),
            "direct filter with a different plugin's scorer ({prefill}, {decode}) must not size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(filter_plugin.told()[Told::at(EventKind::Issued)], 0);
        assert_eq!(other_plugin.told()[Told::at(EventKind::Issued)], 1);

        let filter_and_scorer_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"told":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["told"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        let loaded = Arc::new(Loads(Arc::clone(&shared)));
        catalog.plugin(&loaded).expect("a free name");
        let document: PolicySpec =
            serde_json::from_str(&filter_and_scorer_json).expect("valid policy spec");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "filter + scorer for the same plugin ({prefill}, {decode}) must size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);

        let filter_and_picker_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"told":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"pick":"told"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        let loaded = Arc::new(Loads(Arc::clone(&shared)));
        catalog.plugin(&loaded).expect("a free name");
        let document: PolicySpec =
            serde_json::from_str(&filter_and_picker_json).expect("valid policy spec");
        let engine = document.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "filter + picker for the same plugin ({prefill}, {decode}) must size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);
    }
}

#[test]
fn wrapped_plugin_stage_sizes_prefill_sends() {
    #[derive(Debug)]
    struct WrappedScorer {
        name: &'static str,
        inner: PluginScorer<Told>,
        hears_override: Option<EventSet>,
        direct_part: bool,
    }

    impl Lifecycle for WrappedScorer {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            self.hears_override.unwrap_or_else(|| self.inner.hears())
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            if self.direct_part {
                Some(&self.inner)
            } else {
                self.inner.lasting_part()
            }
        }
    }

    impl Scorer for WrappedScorer {
        fn name(&self) -> &'static str {
            self.name
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    #[derive(Debug)]
    struct WrappedPicker(PluginPicker<Told>);

    impl Lifecycle for WrappedPicker {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }
    }

    impl Picker for WrappedPicker {
        fn name(&self) -> &'static str {
            "wrapped-picker"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.0.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    #[derive(Debug)]
    struct SelfLastingScorer;

    impl Lifecycle for SelfLastingScorer {
        fn needs_lifecycle(&self) -> bool {
            true
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            Some(self)
        }
    }

    impl Scorer for SelfLastingScorer {
        fn name(&self) -> &'static str {
            "self-lasting"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out[..kept.len()].fill(0.5);
            TieBand::NORMALIZED
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        for (direct_part, label) in [
            (false, "delegated lasting_part"),
            (true, "direct inner lasting_part"),
        ] {
            let shared = Told::listing_with(issued, sized);
            let mut catalog = StageRegistry::builtin();
            catalog
                .filter_with("told", {
                    let shared = Arc::clone(&shared);
                    move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
                })
                .expect("a free name");
            catalog
                .scorer_with("wrapped-scorer", {
                    let shared = Arc::clone(&shared);
                    move |_| {
                        Ok(Box::new(WrappedScorer {
                            name: "wrapped-scorer",
                            inner: PluginScorer::new(Arc::clone(&shared), None),
                            hears_override: None,
                            direct_part,
                        }))
                    }
                })
                .expect("a free name");
            let json = format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                        "{decode}":{{"filter":["healthy"],"score":["wrapped-scorer"],"pick":"best"}},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            );
            let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
            let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
            assert!(
                engine.sizes_prefill_sends(),
                "wrapped PluginScorer ({label}, {prefill}, {decode}) must size prefill sends"
            );
            engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
            assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);
        }

        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("told", {
                let shared = Arc::clone(&shared);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
            })
            .expect("a free name");
        catalog
            .picker_with("wrapped-picker", {
                let shared = Arc::clone(&shared);
                move |_| {
                    Ok(Box::new(WrappedPicker(PluginPicker::new(
                        Arc::clone(&shared),
                        None,
                    ))))
                }
            })
            .expect("a free name");
        let picker_json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"pick":"wrapped-picker"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&picker_json).expect("valid policy spec");
        let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "wrapped PluginPicker ({prefill}, {decode}) must size prefill sends"
        );
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);
    }

    let shared = Told::listing_with(issued, sized);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("told", {
            let shared = Arc::clone(&shared);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("signal-only", {
            let shared = Arc::clone(&shared);
            move |_| {
                Ok(Box::new(WrappedScorer {
                    name: "signal-only",
                    inner: PluginScorer::new(Arc::clone(&shared), None),
                    hears_override: Some(EventSet::of([EventKind::Signal])),
                    direct_part: false,
                }))
            }
        })
        .expect("a free name");
    catalog
        .scorer_with("self-lasting", |_| Ok(Box::new(SelfLastingScorer)))
        .expect("a free name");
    let non_lease_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
            "z_decode":{"filter":["healthy"],"score":["signal-only","self-lasting"],"pick":"best"},
            "plain":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
            {"match":{"model":"*"},"profile":"plain"}
        ]}"#;
    let doc: PolicySpec = serde_json::from_str(non_lease_json).expect("valid policy spec");
    let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
    assert!(
        !engine.sizes_prefill_sends(),
        "wrapper suppressing lease events in hears() must not size prefill sends"
    );
    engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(shared.told()[Told::at(EventKind::Issued)], 0);
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_profile_when_forwarded_plugin_set_changes() {
    use crate::document::AppliedSpec;

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);
    let cached_a = Arc::new(Told {
        name: Some("plugin_a"),
        observes: issued,
        needs: sized,
        ..Told::default()
    });
    let b_issued = Arc::new(AtomicU32::new(0));
    let b_id = Arc::as_ptr(&b_issued) as usize;

    #[derive(Debug)]
    struct FreshB {
        id: usize,
        observer_taken: AtomicBool,
        issued: Arc<AtomicU32>,
    }

    impl DecisionScope for FreshB {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl BoundPlugin for FreshB {
        fn name(&self) -> &'static str {
            "plugin_b"
        }
        fn failure(&self) -> Failure {
            Failure::Open
        }
        fn needs(&self) -> Needs {
            Needs::default()
        }
        fn observes(&self) -> EventSet {
            EventSet::of([EventKind::Issued])
        }
        fn plugin_id(&self) -> usize {
            self.id
        }
        fn take_observer(&self) -> bool {
            !self.observer_taken.swap(true, Ordering::Relaxed)
        }
        fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
            Err(Fallback)
        }
        fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
            Err(Fallback)
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[u32],
            _: &mut [f32],
        ) -> Result<TieBand, Fallback> {
            Err(Fallback)
        }
        fn pick(&self, _: &RequestFacts<'_>, _: &[u32], _: &[f32]) -> Result<u32, Fallback> {
            Err(Fallback)
        }
        fn observe_issued(&self, _: &Lease, _: &Decision) {
            self.issued.fetch_add(1, Ordering::Relaxed);
        }
        fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}
        fn observe_completed(&self, _: &Lease, _: &Outcome) {}
        fn observe_released(&self, _: &Lease, _: ReleaseReason) {}
        fn observe_membership(&self, _: &Membership<'_>) {}
        fn observe_signal(&self, _: &Signal<'_>) {}
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("plugin_a", {
            let cached_a = Arc::clone(&cached_a);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&cached_a), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("plugin_b", {
            let cached_a = Arc::clone(&cached_a);
            let b_issued = Arc::clone(&b_issued);
            move |_| {
                let fresh_b = Arc::new(FreshB {
                    id: b_id,
                    observer_taken: AtomicBool::new(false),
                    issued: Arc::clone(&b_issued),
                });
                let fallback = Box::new(PluginScorer::new(Arc::clone(&cached_a), None));
                Ok(Box::new(PluginScorer::new(fresh_b, Some(fallback))))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","plugin_a"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["plugin_b"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };
    let decode_profile = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "z_decode")
            .cloned()
            .expect("decode profile present")
    };

    let standing = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
    assert!(standing.engine().sizes_prefill_sends(), "gen 1 sizes");
    standing
        .engine()
        .on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(cached_a.told()[Told::at(EventKind::Issued)], 1);
    assert_eq!(b_issued.load(Ordering::Relaxed), 1);

    let mut next = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2 validates");
    assert!(!next.engine().sizes_prefill_sends(), "gen 2 unsized");
    next.keep_from(&standing);
    assert!(
        !Arc::ptr_eq(&decode_profile(&next), &decode_profile(&standing)),
        "decode profile must not be retained when forwarded plugin IDs drop plugin_a"
    );
    assert!(!next.engine().sizes_prefill_sends());
    next.engine()
        .on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(
        cached_a.told()[Told::at(EventKind::Issued)],
        1,
        "gen 2 must not deliver Issued to plugin_a after prefill sizing turned off"
    );
    assert_eq!(b_issued.load(Ordering::Relaxed), 2);

    let mut third = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3 validates");
    third.keep_from(&next);
    assert!(
        Arc::ptr_eq(&decode_profile(&third), &decode_profile(&next)),
        "unchanged forwarded plugin IDs still reuse decode profile"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn quiet_stage_replacing_plugin_fallback_does_not_carry_in_flight_leases() {
    use crate::{document::AppliedSpec, engine::framework::Issuing};

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let lease_events = EventSet::of([
        EventKind::Issued,
        EventKind::Dispatched,
        EventKind::Released,
    ]);
    let plugin_a = Arc::new(Told {
        name: Some("plugin_a"),
        observes: lease_events,
        needs: sized,
        ..Told::default()
    });
    let plugin_b = Arc::new(Told {
        name: Some("plugin_b"),
        observes: lease_events,
        needs: sized,
        ..Told::default()
    });
    let use_b = Arc::new(AtomicBool::new(false));

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("plugin_a", {
            let plugin_a = Arc::clone(&plugin_a);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_a), None)))
        })
        .expect("a free name");
    catalog
        .filter_with("plugin_b", {
            let plugin_b = Arc::clone(&plugin_b);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_b), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("quiet", {
            let plugin_a = Arc::clone(&plugin_a);
            let plugin_b = Arc::clone(&plugin_b);
            let use_b = Arc::clone(&use_b);
            move |_| {
                let fallback: Box<dyn Scorer> = if use_b.load(Ordering::Relaxed) {
                    Box::new(PluginScorer::new(Arc::clone(&plugin_b), None))
                } else {
                    Box::new(PluginScorer::new(Arc::clone(&plugin_a), None))
                };
                Ok(Box::new(PluginScorer::new(
                    Arc::new(Quiet::default()),
                    Some(fallback),
                )))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64, filter: &str| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","{filter}"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["quiet"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };

    let standing =
        AppliedSpec::validate_in(&doc_of(1, "plugin_a"), &catalog, &[]).expect("gen 1 validates");
    assert!(
        standing.engine().sizes_prefill_sends(),
        "gen 1 must size prefill sends via fallback A"
    );
    let lease1 = Lease {
        generation: 1,
        ..Lease::default()
    };
    standing
        .engine()
        .on_decision_issued(&lease1, &Decision::Pick(Pick::default()));
    assert_eq!(plugin_a.told()[Told::at(EventKind::Issued)], 1);

    use_b.store(true, Ordering::Relaxed);
    let mut next =
        AppliedSpec::validate_in(&doc_of(2, "plugin_b"), &catalog, &[]).expect("gen 2 validates");
    assert!(
        next.engine().sizes_prefill_sends(),
        "gen 2 must size prefill sends via fallback B"
    );
    next.keep_from(&standing);

    let stood = next.engine().stood_by(1);
    stood.dispatched_stages(&lease1, &Target::default(), Side::Single, 0);
    stood.released_stages(&lease1, ReleaseReason::ClientGone);
    assert_eq!(
        plugin_b.told()[Told::at(EventKind::Dispatched)],
        0,
        "replacement fallback B must not receive A's in-flight Dispatched"
    );
    assert_eq!(
        plugin_b.told()[Told::at(EventKind::Released)],
        0,
        "replacement fallback B must not receive A's in-flight Released"
    );

    let lease2 = Lease {
        generation: 2,
        ..Lease::default()
    };
    next.engine()
        .on_decision_issued(&lease2, &Decision::Pick(Pick::default()));
    assert_eq!(plugin_b.told()[Told::at(EventKind::Issued)], 1);

    let quiet = Arc::new(Quiet::default());
    let scorer = PluginScorer::new(
        Arc::clone(&quiet),
        Some(Box::new(PluginScorer::new(
            Told::listing(EventSet::LEASE),
            None,
        ))),
    );
    assert!(
        scorer.lasting_part().is_none(),
        "quiet PluginScorer must not expose fallback as lasting_part"
    );
    let picker = PluginPicker::new(
        quiet,
        Some(Box::new(PluginPicker::new(
            Told::listing(EventSet::LEASE),
            None,
        ))),
    );
    assert!(
        picker.lasting_part().is_none(),
        "quiet PluginPicker must not expose fallback as lasting_part"
    );
}

#[test]
fn disjoint_wrapper_and_plugin_lease_events_do_not_size_prefill_sends() {
    #[derive(Debug)]
    struct MaskScorer {
        name: &'static str,
        inner: Box<dyn Scorer>,
        hears: EventSet,
        direct_part: bool,
    }

    impl Lifecycle for MaskScorer {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.inner.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            self.hears
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            if self.direct_part {
                Some(&*self.inner)
            } else {
                self.inner.lasting_part()
            }
        }
    }

    impl Scorer for MaskScorer {
        fn name(&self) -> &'static str {
            self.name
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    #[derive(Debug)]
    struct MaskPicker {
        inner: PluginPicker<Told>,
        hears: EventSet,
    }

    impl Lifecycle for MaskPicker {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.inner.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            self.hears
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.inner.lasting_part()
        }
    }

    impl Picker for MaskPicker {
        fn name(&self) -> &'static str {
            "mask-picker"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.inner.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);
    let dispatched = EventSet::of([EventKind::Dispatched]);
    let both = EventSet::of([EventKind::Issued, EventKind::Dispatched]);

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        for (direct_part, label) in [
            (false, "delegated lasting_part"),
            (true, "direct inner lasting_part"),
        ] {
            let shared = Told::listing_with(issued, sized);
            let mut catalog = StageRegistry::builtin();
            catalog
                .filter_with("told", {
                    let shared = Arc::clone(&shared);
                    move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
                })
                .expect("a free name");
            catalog
                .scorer_with("mask-scorer", {
                    let shared = Arc::clone(&shared);
                    move |_| {
                        Ok(Box::new(MaskScorer {
                            name: "mask-scorer",
                            inner: Box::new(PluginScorer::new(Arc::clone(&shared), None)),
                            hears: dispatched,
                            direct_part,
                        }))
                    }
                })
                .expect("a free name");
            let json = format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "{prefill}":{{"filter":["healthy","told"],"pick":"round-robin"}},
                        "{decode}":{{"filter":["healthy"],"score":["mask-scorer"],"pick":"best"}},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            );
            let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
            let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
            assert!(
                !engine.sizes_prefill_sends(),
                "Dispatched-only wrapper over Issued-only plugin ({label}, {prefill}, {decode}) must not size prefill sends"
            );
            engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
            engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 0);
            assert_eq!(shared.told(), [0; 6]);
        }
    }

    let shared = Told::listing_with(issued, sized);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("told", {
            let shared = Arc::clone(&shared);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
        })
        .expect("a free name");
    catalog
        .picker_with("mask-picker", {
            let shared = Arc::clone(&shared);
            move |_| {
                Ok(Box::new(MaskPicker {
                    inner: PluginPicker::new(Arc::clone(&shared), None),
                    hears: dispatched,
                }))
            }
        })
        .expect("a free name");
    let picker_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
            "z_decode":{"filter":["healthy"],"pick":"mask-picker"},
            "plain":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
            {"match":{"model":"*"},"profile":"plain"}
        ]}"#;
    let doc: PolicySpec = serde_json::from_str(picker_json).expect("valid policy spec");
    assert!(
        !doc.validate_in(&catalog, &[])
            .expect("spec validates")
            .sizes_prefill_sends(),
        "Dispatched-only wrapper over Issued-only picker must not size prefill sends"
    );

    let shared = Told::listing_with(issued, sized);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("told", {
            let shared = Arc::clone(&shared);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("nested", {
            let shared = Arc::clone(&shared);
            move |_| {
                let inner = Box::new(MaskScorer {
                    name: "inner",
                    inner: Box::new(PluginScorer::new(Arc::clone(&shared), None)),
                    hears: dispatched,
                    direct_part: false,
                });
                Ok(Box::new(MaskScorer {
                    name: "nested",
                    inner,
                    hears: both,
                    direct_part: true,
                }))
            }
        })
        .expect("a free name");
    let nested_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
            "z_decode":{"filter":["healthy"],"score":["nested"],"pick":"best"},
            "plain":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
            {"match":{"model":"*"},"profile":"plain"}
        ]}"#;
    let doc: PolicySpec = serde_json::from_str(nested_json).expect("valid policy spec");
    let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
    engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(
        shared.told()[Told::at(EventKind::Issued)],
        1,
        "outer Issued registration with unconditional inner forwarding delivers Issued to plugin"
    );
    assert!(
        engine.sizes_prefill_sends(),
        "nested wrapper forwarding Issued unconditionally must size prefill sends alongside delivery"
    );

    let shared = Told::listing_with(issued, sized);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("told", {
            let shared = Arc::clone(&shared);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("nested", {
            let shared = Arc::clone(&shared);
            move |_| {
                let inner = Box::new(MaskScorer {
                    name: "inner",
                    inner: Box::new(PluginScorer::new(Arc::clone(&shared), None)),
                    hears: both,
                    direct_part: false,
                });
                Ok(Box::new(MaskScorer {
                    name: "nested",
                    inner,
                    hears: dispatched,
                    direct_part: true,
                }))
            }
        })
        .expect("a free name");
    let doc: PolicySpec = serde_json::from_str(nested_json).expect("valid policy spec");
    let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
    assert!(
        !engine.sizes_prefill_sends(),
        "outer Dispatched-only wrapper over wider inner wrapper must not size prefill sends"
    );
    engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 0);
    assert_eq!(shared.told(), [0; 6]);

    for (wrapper_hears, plugin_observes, label) in [
        (
            dispatched,
            dispatched,
            "Dispatched wrapper + Dispatched plugin",
        ),
        (both, issued, "Issued|Dispatched wrapper + Issued plugin"),
    ] {
        let shared = Told::listing_with(plugin_observes, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("told", {
                let shared = Arc::clone(&shared);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
            })
            .expect("a free name");
        catalog
            .scorer_with("mask-scorer", {
                let shared = Arc::clone(&shared);
                move |_| {
                    Ok(Box::new(MaskScorer {
                        name: "mask-scorer",
                        inner: Box::new(PluginScorer::new(Arc::clone(&shared), None)),
                        hears: wrapper_hears,
                        direct_part: false,
                    }))
                }
            })
            .expect("a free name");
        let overlap_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{
                "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
                "z_decode":{"filter":["healthy"],"score":["mask-scorer"],"pick":"best"},
                "plain":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
                {"match":{"model":"*"},"profile":"plain"}
            ]}"#;
        let doc: PolicySpec = serde_json::from_str(overlap_json).expect("valid policy spec");
        assert!(
            doc.validate_in(&catalog, &[])
                .expect("spec validates")
                .sizes_prefill_sends(),
            "{label} must still size prefill sends"
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn reload_replaces_unsized_dispatched_fallback_without_sizing_prefill_sends() {
    use crate::document::AppliedSpec;

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let dispatched = EventSet::of([EventKind::Dispatched]);
    let issued = EventSet::of([EventKind::Issued]);

    for is_picker in [false, true] {
        let plugin_a = Arc::new(Told {
            name: Some("plugin_a"),
            observes: dispatched,
            sized_events: Some(issued),
            needs: sized,
            ..Told::default()
        });
        let plugin_b = Arc::new(Told {
            name: Some("plugin_b"),
            observes: dispatched,
            sized_events: Some(issued),
            needs: sized,
            ..Told::default()
        });
        let use_b = Arc::new(AtomicBool::new(false));
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("plugin_a", {
                let plugin_a = Arc::clone(&plugin_a);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_a), None)))
            })
            .expect("a free name");
        catalog
            .filter_with("plugin_b", {
                let plugin_b = Arc::clone(&plugin_b);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_b), None)))
            })
            .expect("a free name");
        if is_picker {
            catalog
                .picker_with("quiet", {
                    let plugin_a = Arc::clone(&plugin_a);
                    let plugin_b = Arc::clone(&plugin_b);
                    let use_b = Arc::clone(&use_b);
                    move |_| {
                        let fallback: Box<dyn Picker> = if use_b.load(Ordering::Relaxed) {
                            Box::new(PluginPicker::new(Arc::clone(&plugin_b), None))
                        } else {
                            Box::new(PluginPicker::new(Arc::clone(&plugin_a), None))
                        };
                        Ok(Box::new(PluginPicker::new(
                            Arc::new(Quiet::default()),
                            Some(fallback),
                        )))
                    }
                })
                .expect("a free name");
        } else {
            catalog
                .scorer_with("quiet", {
                    let plugin_a = Arc::clone(&plugin_a);
                    let plugin_b = Arc::clone(&plugin_b);
                    let use_b = Arc::clone(&use_b);
                    move |_| {
                        let fallback: Box<dyn Scorer> = if use_b.load(Ordering::Relaxed) {
                            Box::new(PluginScorer::new(Arc::clone(&plugin_b), None))
                        } else {
                            Box::new(PluginScorer::new(Arc::clone(&plugin_a), None))
                        };
                        Ok(Box::new(PluginScorer::new(
                            Arc::new(Quiet::default()),
                            Some(fallback),
                        )))
                    }
                })
                .expect("a free name");
        }

        let decode_stage = if is_picker {
            r#""filter":["healthy"],"pick":"quiet""#
        } else {
            r#""filter":["healthy"],"score":["quiet"],"pick":"best""#
        };
        let doc_of = |generation: u64, filter: &str| -> PolicySpec {
            serde_json::from_str(&format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "a_prefill":{{"filter":["healthy","{filter}"],"pick":"round-robin"}},
                        "z_decode":{{{decode_stage}}},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            ))
            .expect("valid policy spec")
        };

        let standing =
            AppliedSpec::validate_in(&doc_of(1, "plugin_a"), &catalog, &[]).expect("gen 1");
        assert!(
            !standing.engine().sizes_prefill_sends(),
            "Dispatched-only gRPC-like fallback A must not size prefill sends (picker={is_picker})"
        );
        standing.engine().on_dispatched(
            &Lease {
                generation: 1,
                ..Lease::default()
            },
            &Target::default(),
            Side::Single,
            0,
        );
        assert_eq!(plugin_a.told()[Told::at(EventKind::Dispatched)], 1);
        assert_eq!(plugin_b.told()[Told::at(EventKind::Dispatched)], 0);

        use_b.store(true, Ordering::Relaxed);
        let mut next =
            AppliedSpec::validate_in(&doc_of(2, "plugin_b"), &catalog, &[]).expect("gen 2");
        assert!(
            !next.engine().sizes_prefill_sends(),
            "Dispatched-only gRPC-like fallback B must not size prefill sends (picker={is_picker})"
        );
        next.keep_from(&standing);
        next.engine().on_dispatched(
            &Lease {
                generation: 2,
                ..Lease::default()
            },
            &Target::default(),
            Side::Single,
            0,
        );
        assert_eq!(
            plugin_a.told()[Told::at(EventKind::Dispatched)],
            1,
            "gen 2 must not retain replaced fallback A (picker={is_picker})"
        );
        assert_eq!(
            plugin_b.told()[Told::at(EventKind::Dispatched)],
            1,
            "gen 2 dispatches must reach replacement fallback B (picker={is_picker})"
        );
    }
}

#[test]
fn wrapped_quiet_stage_with_fallback_sizes_prefill_sends() {
    #[derive(Debug)]
    struct QuietWrapScorer {
        inner: PluginScorer<Quiet>,
        direct: bool,
    }

    impl Lifecycle for QuietWrapScorer {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.inner.on_dispatched(lease, target, side, since_micros);
        }

        fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
            self.inner.on_released(lease, reason);
        }

        fn hears(&self) -> EventSet {
            self.inner.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.inner.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.direct {
                to.stage(&self.inner, EventSet::ALL);
            } else {
                self.inner.forwards_to(to);
            }
        }
    }

    impl Scorer for QuietWrapScorer {
        fn name(&self) -> &'static str {
            "quiet-wrap-scorer"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    #[derive(Debug)]
    struct QuietWrapPicker {
        inner: PluginPicker<Quiet>,
        direct: bool,
    }

    impl Lifecycle for QuietWrapPicker {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            self.inner.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.inner.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.direct {
                to.stage(&self.inner, EventSet::ALL);
            } else {
                self.inner.forwards_to(to);
            }
        }
    }

    impl Picker for QuietWrapPicker {
        fn name(&self) -> &'static str {
            "quiet-wrap-picker"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.inner.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);
    for direct in [true, false] {
        for is_picker in [false, true] {
            let shared = Told::listing_with(issued, sized);
            let mut catalog = StageRegistry::builtin();
            catalog
                .filter_with("told", {
                    let shared = Arc::clone(&shared);
                    move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
                })
                .expect("a free name");
            if is_picker {
                catalog
                    .picker_with("quiet-wrap-picker", {
                        let shared = Arc::clone(&shared);
                        move |_| {
                            let fallback = Box::new(PluginPicker::new(Arc::clone(&shared), None));
                            let wrapped = QuietWrapPicker {
                                inner: PluginPicker::new(
                                    Arc::new(Quiet::default()),
                                    Some(fallback),
                                ),
                                direct,
                            };
                            assert!(wrapped.lasting_part().is_none());
                            Ok(Box::new(wrapped))
                        }
                    })
                    .expect("a free name");
            } else {
                catalog
                    .scorer_with("quiet-wrap-scorer", {
                        let shared = Arc::clone(&shared);
                        move |_| {
                            let fallback = Box::new(PluginScorer::new(Arc::clone(&shared), None));
                            let wrapped = QuietWrapScorer {
                                inner: PluginScorer::new(
                                    Arc::new(Quiet::default()),
                                    Some(fallback),
                                ),
                                direct,
                            };
                            assert!(wrapped.lasting_part().is_none());
                            Ok(Box::new(wrapped))
                        }
                    })
                    .expect("a free name");
            }
            let decode_stage = if is_picker {
                r#""filter":["healthy"],"pick":"quiet-wrap-picker""#
            } else {
                r#""filter":["healthy"],"score":["quiet-wrap-scorer"],"pick":"best""#
            };
            let json = format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "a_prefill":{{"filter":["healthy","told"],"pick":"round-robin"}},
                        "z_decode":{{{decode_stage}}},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            );
            let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
            let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
            engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
            assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);
            assert!(
                engine.sizes_prefill_sends(),
                "wrapper over quiet plugin stage with Issued fallback must size prefill sends (direct={direct}, picker={is_picker})"
            );
        }
    }

    #[cfg(feature = "in-process")]
    {
        use crate::{document::AppliedSpec, engine::framework::Issuing};

        let lease_events = EventSet::of([
            EventKind::Issued,
            EventKind::Dispatched,
            EventKind::Released,
        ]);
        let plugin_a = Arc::new(Told {
            name: Some("plugin_a"),
            observes: lease_events,
            needs: sized,
            ..Told::default()
        });
        let plugin_b = Arc::new(Told {
            name: Some("plugin_b"),
            observes: lease_events,
            needs: sized,
            ..Told::default()
        });
        let use_b = Arc::new(AtomicBool::new(false));
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("plugin_a", {
                let plugin_a = Arc::clone(&plugin_a);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_a), None)))
            })
            .expect("a free name");
        catalog
            .filter_with("plugin_b", {
                let plugin_b = Arc::clone(&plugin_b);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_b), None)))
            })
            .expect("a free name");
        catalog
            .scorer_with("quiet-wrap-scorer", {
                let plugin_a = Arc::clone(&plugin_a);
                let plugin_b = Arc::clone(&plugin_b);
                let use_b = Arc::clone(&use_b);
                move |_| {
                    let fallback: Box<dyn Scorer> = if use_b.load(Ordering::Relaxed) {
                        Box::new(PluginScorer::new(Arc::clone(&plugin_b), None))
                    } else {
                        Box::new(PluginScorer::new(Arc::clone(&plugin_a), None))
                    };
                    Ok(Box::new(QuietWrapScorer {
                        inner: PluginScorer::new(Arc::new(Quiet::default()), Some(fallback)),
                        direct: true,
                    }))
                }
            })
            .expect("a free name");
        let doc_of = |generation: u64, filter: &str| -> PolicySpec {
            serde_json::from_str(&format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "a_prefill":{{"filter":["healthy","{filter}"],"pick":"round-robin"}},
                        "z_decode":{{"filter":["healthy"],"score":["quiet-wrap-scorer"],"pick":"best"}},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            ))
            .expect("valid policy spec")
        };
        let standing =
            AppliedSpec::validate_in(&doc_of(1, "plugin_a"), &catalog, &[]).expect("gen 1");
        assert!(standing.engine().sizes_prefill_sends());
        use_b.store(true, Ordering::Relaxed);
        let mut next =
            AppliedSpec::validate_in(&doc_of(2, "plugin_b"), &catalog, &[]).expect("gen 2");
        assert!(next.engine().sizes_prefill_sends());
        next.keep_from(&standing);
        let lease1 = Lease {
            generation: 1,
            ..Lease::default()
        };
        let stood = next.engine().stood_by(1);
        stood.dispatched_stages(&lease1, &Target::default(), Side::Single, 0);
        stood.released_stages(&lease1, ReleaseReason::ClientGone);
        assert_eq!(plugin_b.told()[Told::at(EventKind::Dispatched)], 0);
        assert_eq!(plugin_b.told()[Told::at(EventKind::Released)], 0);
        next.engine().on_decision_issued(
            &Lease {
                generation: 2,
                ..Lease::default()
            },
            &Decision::Pick(Pick::default()),
        );
        assert_eq!(plugin_b.told()[Told::at(EventKind::Issued)], 1);
    }
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_profile_when_wrapper_stops_filtering_forwarded_events() {
    use crate::document::AppliedSpec;

    #[derive(Debug)]
    struct DispatchedWrapScorer(PluginScorer<Told>);

    impl Lifecycle for DispatchedWrapScorer {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.0.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(
                &self.0,
                EventSet::of([EventKind::Issued, EventKind::Dispatched]),
            );
        }
    }

    impl Scorer for DispatchedWrapScorer {
        fn name(&self) -> &'static str {
            "dispatched-wrap-scorer"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    #[derive(Debug)]
    struct DispatchedWrapPicker(PluginPicker<Told>);

    impl Lifecycle for DispatchedWrapPicker {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.0.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(
                &self.0,
                EventSet::of([EventKind::Issued, EventKind::Dispatched]),
            );
        }
    }

    impl Picker for DispatchedWrapPicker {
        fn name(&self) -> &'static str {
            "dispatched-wrap-picker"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.0.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let released = EventSet::of([EventKind::Released]);
    let dispatched_and_released = EventSet::of([EventKind::Dispatched, EventKind::Released]);

    for (b_observes, gen1_sizes) in [(released, false), (dispatched_and_released, true)] {
        for is_picker in [false, true] {
            let plugin_a = Arc::new(Told {
                name: Some("plugin_a"),
                observes: dispatched_and_released,
                ..Told::default()
            });
            let plugin_b = Arc::new(Told {
                name: Some("plugin_b"),
                observes: b_observes,
                needs: sized,
                ..Told::default()
            });
            let bare = Arc::new(AtomicBool::new(false));
            let mut catalog = StageRegistry::builtin();
            catalog
                .filter_with("plugin_b", {
                    let plugin_b = Arc::clone(&plugin_b);
                    move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&plugin_b), None)))
                })
                .expect("a free name");
            if is_picker {
                catalog
                    .picker_with("plugin_a", {
                        let plugin_a = Arc::clone(&plugin_a);
                        let plugin_b = Arc::clone(&plugin_b);
                        let bare = Arc::clone(&bare);
                        move |_| {
                            let inner = PluginPicker::new(Arc::clone(&plugin_b), None);
                            let fallback: Box<dyn Picker> = if bare.load(Ordering::Relaxed) {
                                Box::new(inner)
                            } else {
                                Box::new(DispatchedWrapPicker(inner))
                            };
                            Ok(Box::new(PluginPicker::new(
                                Arc::clone(&plugin_a),
                                Some(fallback),
                            )))
                        }
                    })
                    .expect("a free name");
            } else {
                catalog
                    .scorer_with("plugin_a", {
                        let plugin_a = Arc::clone(&plugin_a);
                        let plugin_b = Arc::clone(&plugin_b);
                        let bare = Arc::clone(&bare);
                        move |_| {
                            let inner = PluginScorer::new(Arc::clone(&plugin_b), None);
                            let fallback: Box<dyn Scorer> = if bare.load(Ordering::Relaxed) {
                                Box::new(inner)
                            } else {
                                Box::new(DispatchedWrapScorer(inner))
                            };
                            Ok(Box::new(PluginScorer::new(
                                Arc::clone(&plugin_a),
                                Some(fallback),
                            )))
                        }
                    })
                    .expect("a free name");
            }
            let decode_stage = if is_picker {
                r#""filter":["healthy"],"pick":"plugin_a""#
            } else {
                r#""filter":["healthy"],"score":["plugin_a"],"pick":"best""#
            };
            let doc_of = |generation: u64| -> PolicySpec {
                serde_json::from_str(&format!(
                    r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                        "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                        "profiles":{{
                            "a_prefill":{{"filter":["healthy","plugin_b"],"pick":"round-robin"}},
                            "z_decode":{{{decode_stage}}},
                            "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                        }},
                        "bindings":[
                            {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                            {{"match":{{"model":"*"}},"profile":"plain"}}
                        ]}}"#
                ))
                .expect("valid policy spec")
            };

            let standing = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1");
            standing.engine().on_released(
                &Lease {
                    generation: 1,
                    ..Lease::default()
                },
                ReleaseReason::ClientGone,
            );
            assert_eq!(plugin_a.told()[Told::at(EventKind::Released)], 1);
            assert_eq!(plugin_b.told()[Told::at(EventKind::Released)], 0);

            bare.store(true, Ordering::Relaxed);
            plugin_a.observer_taken.store(false, Ordering::Relaxed);
            plugin_b.observer_taken.store(false, Ordering::Relaxed);
            let mut next = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2");
            next.keep_from(&standing);
            next.engine().on_released(
                &Lease {
                    generation: 2,
                    ..Lease::default()
                },
                ReleaseReason::ClientGone,
            );
            assert_eq!(plugin_a.told()[Told::at(EventKind::Released)], 2);
            assert_eq!(
                plugin_b.told()[Told::at(EventKind::Released)],
                1,
                "gen 2 must rebuild profile so bare fallback receives Released (picker={is_picker}, b_observes={b_observes:?})"
            );
            assert_eq!(
                standing.engine().sizes_prefill_sends(),
                gen1_sizes,
                "gen 1 sizing must match forwarded events (picker={is_picker}, b_observes={b_observes:?})"
            );
            assert!(next.engine().sizes_prefill_sends());

            bare.store(false, Ordering::Relaxed);
            plugin_a.observer_taken.store(false, Ordering::Relaxed);
            plugin_b.observer_taken.store(false, Ordering::Relaxed);
            let mut gen3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3");
            assert_eq!(gen3.engine().sizes_prefill_sends(), gen1_sizes);
            gen3.keep_from(&next);
            gen3.engine().on_released(
                &Lease {
                    generation: 3,
                    ..Lease::default()
                },
                ReleaseReason::ClientGone,
            );
            assert_eq!(plugin_a.told()[Told::at(EventKind::Released)], 3);
            assert_eq!(
                plugin_b.told()[Told::at(EventKind::Released)],
                1,
                "gen 3 must rebuild profile when wrapper replaces bare fallback (picker={is_picker}, b_observes={b_observes:?})"
            );
        }
    }
}

#[test]
fn deep_plugin_fallback_chain_sizes_prefill_sends_and_guards_host_cycles() {
    use std::sync::OnceLock;

    const NESTED: usize = 20;

    #[derive(Debug)]
    struct SelfLoopScorer;

    impl Lifecycle for SelfLoopScorer {
        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(self, EventSet::ALL);
        }
    }

    impl Scorer for SelfLoopScorer {
        fn name(&self) -> &'static str {
            "self-loop"
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            _kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    #[derive(Debug)]
    struct CycleThroughPlugin(Arc<OnceLock<Box<dyn Scorer>>>);

    impl Lifecycle for CycleThroughPlugin {
        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if let Some(target) = self.0.get() {
                to.stage(target.as_ref(), EventSet::ALL);
            }
        }
    }

    impl Scorer for CycleThroughPlugin {
        fn name(&self) -> &'static str {
            "cycle-through-plugin"
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            _kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);

    for is_picker in [false, true] {
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("told", {
                let shared = Arc::clone(&shared);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
            })
            .expect("a free name");
        if is_picker {
            catalog
                .picker_with("quiet", {
                    let shared = Arc::clone(&shared);
                    move |_| {
                        let mut chain: Box<dyn Picker> =
                            Box::new(PluginPicker::new(Arc::clone(&shared), None));
                        for _ in 0..NESTED {
                            chain = Box::new(PluginPicker::new(
                                Arc::new(Quiet::default()),
                                Some(chain),
                            ));
                        }
                        Ok(chain)
                    }
                })
                .expect("a free name");
        } else {
            catalog
                .scorer_with("quiet", {
                    let shared = Arc::clone(&shared);
                    move |_| {
                        let mut chain: Box<dyn Scorer> =
                            Box::new(PluginScorer::new(Arc::clone(&shared), None));
                        for _ in 0..NESTED {
                            chain = Box::new(PluginScorer::new(
                                Arc::new(Quiet::default()),
                                Some(chain),
                            ));
                        }
                        Ok(chain)
                    }
                })
                .expect("a free name");
        }
        let decode_stage = if is_picker {
            r#""filter":["healthy"],"pick":"quiet""#
        } else {
            r#""filter":["healthy"],"score":["quiet"],"pick":"best""#
        };
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","told"],"pick":"round-robin"}},
                    "z_decode":{{{decode_stage}}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
        let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);
        assert!(
            engine.sizes_prefill_sends(),
            "observer behind {NESTED} nested plugin fallbacks must size prefill sends (picker={is_picker})"
        );
    }

    #[derive(Debug)]
    struct HostWrapScorer(Box<dyn Scorer>);

    impl Lifecycle for HostWrapScorer {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(self.0.as_ref(), EventSet::ALL);
        }
    }

    impl Scorer for HostWrapScorer {
        fn name(&self) -> &'static str {
            "host-wrap"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    for host_hops in [16, 17, 32] {
        let shared = Told::listing_with(issued, sized);
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("told", {
                let shared = Arc::clone(&shared);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
            })
            .expect("a free name");
        catalog
            .scorer_with("host-wrap", {
                let shared = Arc::clone(&shared);
                move |_| {
                    let mut chain: Box<dyn Scorer> =
                        Box::new(PluginScorer::new(Arc::clone(&shared), None));
                    for _ in 0..NESTED {
                        chain =
                            Box::new(PluginScorer::new(Arc::new(Quiet::default()), Some(chain)));
                    }
                    for _ in 0..host_hops {
                        chain = Box::new(HostWrapScorer(chain));
                    }
                    Ok(chain)
                }
            })
            .expect("a free name");
        let json = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{
                "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
                "z_decode":{"filter":["healthy"],"score":["host-wrap"],"pick":"best"},
                "plain":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
                {"match":{"model":"*"},"profile":"plain"}
            ]}"#;
        let doc: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
        let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(
            shared.told()[Told::at(EventKind::Issued)],
            1,
            "observer behind {host_hops} host hops over {NESTED} plugin fallbacks must hear Issued"
        );
        assert!(
            engine.sizes_prefill_sends(),
            "observer behind {host_hops} host hops over {NESTED} plugin fallbacks must size prefill sends"
        );
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("self-loop", |_| Ok(Box::new(SelfLoopScorer)))
        .expect("a free name");
    catalog
        .scorer_with("cycle-through-plugin", |_| {
            let slot: Arc<OnceLock<Box<dyn Scorer>>> = Arc::new(OnceLock::new());
            let inner: Box<dyn Scorer> = Box::new(PluginScorer::new(
                Arc::new(Quiet::default()),
                Some(Box::new(CycleThroughPlugin(Arc::clone(&slot)))),
            ));
            let _ = slot.set(inner);
            Ok(Box::new(CycleThroughPlugin(slot)))
        })
        .expect("a free name");
    for scorer in ["self-loop", "cycle-through-plugin"] {
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"score":["{scorer}"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
        let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
        assert!(!engine.sizes_prefill_sends());
    }
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_profile_when_membership_or_signal_fallback_changes() {
    use crate::document::AppliedSpec;

    #[derive(Debug)]
    struct NonLeaseWrapScorer {
        inner: PluginScorer<Told>,
        event: EventKind,
    }

    impl Lifecycle for NonLeaseWrapScorer {
        fn on_membership(&self, change: &Membership<'_>) {
            if self.event == EventKind::Membership {
                self.inner.on_membership(change);
            }
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            if self.event == EventKind::Signal {
                self.inner.on_signal(signal);
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::NONE
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.inner, EventSet::of([self.event]));
        }
    }

    impl Scorer for NonLeaseWrapScorer {
        fn name(&self) -> &'static str {
            "non-lease-wrap-scorer"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    #[derive(Debug)]
    struct NonLeaseWrapPicker {
        inner: PluginPicker<Told>,
        event: EventKind,
    }

    impl Lifecycle for NonLeaseWrapPicker {
        fn on_membership(&self, change: &Membership<'_>) {
            if self.event == EventKind::Membership {
                self.inner.on_membership(change);
            }
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            if self.event == EventKind::Signal {
                self.inner.on_signal(signal);
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::NONE
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.inner, EventSet::of([self.event]));
        }
    }

    impl Picker for NonLeaseWrapPicker {
        fn name(&self) -> &'static str {
            "non-lease-wrap-picker"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.inner.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };

    for is_picker in [false, true] {
        for event in [EventKind::Membership, EventKind::Signal] {
            for outer_issued in [true, false] {
                let outer_observes = if outer_issued {
                    EventSet::of([EventKind::Issued])
                } else {
                    EventSet::NONE
                };
                let plugin_a = Arc::new(Told {
                    name: Some("plugin_a"),
                    observes: outer_observes,
                    ..Told::default()
                });
                let plugin_b = Told::listing_with(EventSet::of([EventKind::Issued, event]), sized);
                let plugin_c = Told::listing_with(EventSet::of([EventKind::Issued, event]), sized);
                let use_c = Arc::new(AtomicBool::new(false));

                let mut catalog = StageRegistry::builtin();
                catalog
                    .filter_with("told", {
                        let plugin_b = Arc::clone(&plugin_b);
                        let plugin_c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&plugin_c)
                            } else {
                                Arc::clone(&plugin_b)
                            };
                            Ok(Box::new(PluginFilter::new(p, None)))
                        }
                    })
                    .expect("a free name");
                if is_picker {
                    catalog
                        .picker_with("plugin_a", {
                            let plugin_a = Arc::clone(&plugin_a);
                            let plugin_b = Arc::clone(&plugin_b);
                            let plugin_c = Arc::clone(&plugin_c);
                            let use_c = Arc::clone(&use_c);
                            move |_| {
                                let p = if use_c.load(Ordering::Relaxed) {
                                    Arc::clone(&plugin_c)
                                } else {
                                    Arc::clone(&plugin_b)
                                };
                                let fallback: Box<dyn Picker> = Box::new(NonLeaseWrapPicker {
                                    inner: PluginPicker::new(p, None),
                                    event,
                                });
                                Ok(Box::new(PluginPicker::new(
                                    Arc::clone(&plugin_a),
                                    Some(fallback),
                                )))
                            }
                        })
                        .expect("a free name");
                } else {
                    catalog
                        .scorer_with("plugin_a", {
                            let plugin_a = Arc::clone(&plugin_a);
                            let plugin_b = Arc::clone(&plugin_b);
                            let plugin_c = Arc::clone(&plugin_c);
                            let use_c = Arc::clone(&use_c);
                            move |_| {
                                let p = if use_c.load(Ordering::Relaxed) {
                                    Arc::clone(&plugin_c)
                                } else {
                                    Arc::clone(&plugin_b)
                                };
                                let fallback: Box<dyn Scorer> = Box::new(NonLeaseWrapScorer {
                                    inner: PluginScorer::new(p, None),
                                    event,
                                });
                                Ok(Box::new(PluginScorer::new(
                                    Arc::clone(&plugin_a),
                                    Some(fallback),
                                )))
                            }
                        })
                        .expect("a free name");
                }

                let decode_stage = if is_picker {
                    r#""filter":["healthy"],"pick":"plugin_a""#
                } else {
                    r#""filter":["healthy"],"score":["plugin_a"],"pick":"best""#
                };
                let doc_of = |generation: u64| -> PolicySpec {
                    serde_json::from_str(&format!(
                        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                            "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                            "profiles":{{
                                "a_prefill":{{"filter":["healthy","told"],"pick":"round-robin"}},
                                "z_decode":{{{decode_stage}}},
                                "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                            }},
                            "bindings":[
                                {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                                {{"match":{{"model":"*"}},"profile":"plain"}}
                            ]}}"#
                    ))
                    .expect("valid policy spec")
                };
                let deliver = |engine: &Engine| match event {
                    EventKind::Membership => {
                        engine.on_membership(&Membership::Added(WorkerId(1)));
                    }
                    _ => {
                        engine.on_signal(&Signal::Health {
                            worker: WorkerId(1),
                            health: Health::default(),
                        });
                    }
                };

                let standing = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1");
                assert!(
                    !standing.engine().sizes_prefill_sends(),
                    "non-lease wrapper must not enable prefill sizing (picker={is_picker}, event={event:?}, outer_issued={outer_issued})"
                );
                deliver(standing.engine());
                assert_eq!(plugin_b.told()[Told::at(event)], 1);
                assert_eq!(plugin_c.told()[Told::at(event)], 0);

                use_c.store(true, Ordering::Relaxed);
                plugin_a.observer_taken.store(false, Ordering::Relaxed);
                plugin_c.observer_taken.store(false, Ordering::Relaxed);
                let mut next = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2");
                assert!(!next.engine().sizes_prefill_sends());
                next.keep_from(&standing);
                deliver(next.engine());
                assert_eq!(
                    plugin_b.told()[Told::at(event)],
                    1,
                    "gen 2 must stop delivering {event:?} to replaced plugin B (picker={is_picker}, outer_issued={outer_issued})"
                );
                assert_eq!(
                    plugin_c.told()[Told::at(event)],
                    1,
                    "gen 2 must rebuild profile so replacement plugin C receives {event:?} (picker={is_picker}, outer_issued={outer_issued})"
                );

                plugin_a.observer_taken.store(false, Ordering::Relaxed);
                plugin_c.observer_taken.store(false, Ordering::Relaxed);
                let mut gen3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3");
                gen3.keep_from(&next);
                deliver(gen3.engine());
                assert_eq!(plugin_b.told()[Told::at(event)], 1);
                assert_eq!(plugin_c.told()[Told::at(event)], 2);
            }
        }
    }
}

#[test]
fn branching_host_cycle_and_diamond_validate_in_linear_visits() {
    use std::sync::{atomic::AtomicUsize, OnceLock};

    #[derive(Debug)]
    struct BranchingScorerCycle {
        slot: Arc<OnceLock<Vec<Box<dyn Scorer>>>>,
        visits: Arc<AtomicUsize>,
    }

    impl Lifecycle for BranchingScorerCycle {
        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            let n = self.visits.fetch_add(1, Ordering::Relaxed) + 1;
            assert!(
                n <= 64,
                "branching scorer cycle must not expand exponentially (visits={n})"
            );
            if let Some(children) = self.slot.get() {
                for child in children {
                    to.stage(child.as_ref(), EventSet::ALL);
                }
            }
        }
    }

    impl Scorer for BranchingScorerCycle {
        fn name(&self) -> &'static str {
            "branching-scorer-cycle"
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            _kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    #[derive(Debug)]
    struct BranchingPickerCycle {
        slot: Arc<OnceLock<Vec<Box<dyn Picker>>>>,
        visits: Arc<AtomicUsize>,
    }

    impl Lifecycle for BranchingPickerCycle {
        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            let n = self.visits.fetch_add(1, Ordering::Relaxed) + 1;
            assert!(
                n <= 64,
                "branching picker cycle must not expand exponentially (visits={n})"
            );
            if let Some(children) = self.slot.get() {
                for child in children {
                    to.stage(child.as_ref(), EventSet::ALL);
                }
            }
        }
    }

    impl Picker for BranchingPickerCycle {
        fn name(&self) -> &'static str {
            "branching-picker-cycle"
        }

        fn pick(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            _kept: &[u32],
            _scores: &[f32],
            _band: TieBand,
            _out: &mut Targets,
        ) {
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);

    for is_picker in [false, true] {
        let plugins: Vec<Arc<Told>> = (0..4).map(|_| Told::listing_with(issued, sized)).collect();
        let visits = Arc::new(AtomicUsize::new(0));
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("told", {
                let last = Arc::clone(&plugins[3]);
                move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&last), None)))
            })
            .expect("a free name");
        if is_picker {
            catalog
                .picker_with("branching-picker-cycle", {
                    let plugins = plugins.clone();
                    let visits = Arc::clone(&visits);
                    move |_| {
                        let slot: Arc<OnceLock<Vec<Box<dyn Picker>>>> = Arc::new(OnceLock::new());
                        let children: Vec<Box<dyn Picker>> = plugins
                            .iter()
                            .map(|p| {
                                Box::new(PluginPicker::new(
                                    Arc::clone(p),
                                    Some(Box::new(BranchingPickerCycle {
                                        slot: Arc::clone(&slot),
                                        visits: Arc::clone(&visits),
                                    })),
                                )) as Box<dyn Picker>
                            })
                            .collect();
                        let _ = slot.set(children);
                        Ok(Box::new(BranchingPickerCycle {
                            slot,
                            visits: Arc::clone(&visits),
                        }))
                    }
                })
                .expect("a free name");
        } else {
            catalog
                .scorer_with("branching-scorer-cycle", {
                    let plugins = plugins.clone();
                    let visits = Arc::clone(&visits);
                    move |_| {
                        let slot: Arc<OnceLock<Vec<Box<dyn Scorer>>>> = Arc::new(OnceLock::new());
                        let children: Vec<Box<dyn Scorer>> = plugins
                            .iter()
                            .map(|p| {
                                Box::new(PluginScorer::new(
                                    Arc::clone(p),
                                    Some(Box::new(BranchingScorerCycle {
                                        slot: Arc::clone(&slot),
                                        visits: Arc::clone(&visits),
                                    })),
                                )) as Box<dyn Scorer>
                            })
                            .collect();
                        let _ = slot.set(children);
                        Ok(Box::new(BranchingScorerCycle {
                            slot,
                            visits: Arc::clone(&visits),
                        }))
                    }
                })
                .expect("a free name");
        }
        let decode_stage = if is_picker {
            r#""filter":["healthy"],"pick":"branching-picker-cycle""#
        } else {
            r#""filter":["healthy"],"score":["branching-scorer-cycle"],"pick":"best""#
        };
        let doc_of = |generation: u64| -> PolicySpec {
            serde_json::from_str(&format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "a_prefill":{{"filter":["healthy","told"],"pick":"round-robin"}},
                        "z_decode":{{{decode_stage}}},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            ))
            .expect("valid policy spec")
        };
        let engine = doc_of(1)
            .validate_in(&catalog, &[])
            .expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "4-child branching cycle must still discover all children for prefill sizing (picker={is_picker})"
        );
        assert!(
            visits.load(Ordering::Relaxed) <= 10,
            "4-child branching cycle must validate in linear visits (got {}, picker={is_picker})",
            visits.load(Ordering::Relaxed)
        );
        #[cfg(feature = "in-process")]
        {
            use crate::document::AppliedSpec;
            visits.store(0, Ordering::Relaxed);
            for p in &plugins {
                p.observer_taken.store(false, Ordering::Relaxed);
            }
            let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1");
            for p in &plugins {
                p.observer_taken.store(false, Ordering::Relaxed);
            }
            let mut gen2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2");
            gen2.keep_from(&gen1);
            assert!(
                visits.load(Ordering::Relaxed) <= 25,
                "4-child branching cycle reload must stay linear (got {}, picker={is_picker})",
                visits.load(Ordering::Relaxed)
            );
        }
    }

    #[derive(Debug)]
    struct SplitMaskDiamond(PluginScorer<Told>);

    impl Lifecycle for SplitMaskDiamond {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued, EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::of([EventKind::Dispatched]));
            to.stage(&self.0, EventSet::of([EventKind::Issued]));
        }
    }

    impl Scorer for SplitMaskDiamond {
        fn name(&self) -> &'static str {
            "split-mask-diamond"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let shared = Arc::new(Told {
        observes: EventSet::of([EventKind::Issued, EventKind::Dispatched]),
        sized_events: Some(issued),
        needs: sized,
        ..Told::default()
    });
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("told", {
            let shared = Arc::clone(&shared);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("split-mask-diamond", {
            let shared = Arc::clone(&shared);
            move |_| {
                Ok(Box::new(SplitMaskDiamond(PluginScorer::new(
                    Arc::clone(&shared),
                    None,
                ))))
            }
        })
        .expect("a free name");
    let json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
            "z_decode":{"filter":["healthy"],"score":["split-mask-diamond"],"pick":"best"},
            "plain":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
            {"match":{"model":"*"},"profile":"plain"}
        ]}"#;
    let doc: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
    let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
    engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(shared.told()[Told::at(EventKind::Issued)], 1);
    assert!(
        engine.sizes_prefill_sends(),
        "earlier Dispatched visit must not suppress later Issued visit on same node"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_profile_when_filter_or_quiet_plugin_binding_changes() {
    use std::sync::atomic::AtomicUsize;

    use crate::{
        document::AppliedSpec,
        engine::{
            framework::{Filter, Scratch},
            view::Constraints,
        },
    };

    #[derive(Debug)]
    struct TrackedPlugin {
        name: &'static str,
        calls: AtomicUsize,
    }

    impl DecisionScope for TrackedPlugin {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl BoundPlugin for TrackedPlugin {
        fn name(&self) -> &'static str {
            self.name
        }
        fn failure(&self) -> Failure {
            Failure::Open
        }
        fn needs(&self) -> Needs {
            Needs::default()
        }
        fn observes(&self) -> EventSet {
            EventSet::NONE
        }
        fn plugin_id(&self) -> usize {
            std::ptr::from_ref(self).cast::<()>() as usize
        }
        fn take_observer(&self) -> bool {
            false
        }
        fn bound_to(&self, _: Stage) {}
        fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[u32],
            out: &mut [f32],
        ) -> Result<TieBand, Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            out.fill(1.0);
            Ok(TieBand::NORMALIZED)
        }
        fn pick(&self, _: &RequestFacts<'_>, kept: &[u32], _: &[f32]) -> Result<u32, Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(kept[0])
        }
        fn observe_issued(&self, _: &Lease, _: &Decision) {}
        fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}
        fn observe_completed(&self, _: &Lease, _: &Outcome) {}
        fn observe_released(&self, _: &Lease, _: ReleaseReason) {}
        fn observe_membership(&self, _: &Membership<'_>) {}
        fn observe_signal(&self, _: &Signal<'_>) {}
    }

    let candidates = [Candidate {
        id: WorkerId(1),
        position: 0,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    }];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pool = PoolFacts::default();
    let cx = Constraints::default();
    let run_once = |engine: &Engine| {
        let mut scratch = Scratch::default();
        assert!(matches!(
            engine.decide(&facts, &pool, &candidates, &cx, &mut scratch),
            Decision::Pick(_)
        ));
    };

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Filter,
        FilterFallback,
        QuietScorer,
        QuietPicker,
    }

    for kind in [
        Kind::Filter,
        Kind::FilterFallback,
        Kind::QuietScorer,
        Kind::QuietPicker,
    ] {
        let outer = Arc::new(Told {
            name: Some("shared"),
            ..Told::default()
        });
        let plugin_b = Arc::new(TrackedPlugin {
            name: "shared",
            calls: AtomicUsize::new(0),
        });
        let plugin_c = Arc::new(TrackedPlugin {
            name: "shared",
            calls: AtomicUsize::new(0),
        });
        let use_c = Arc::new(AtomicBool::new(false));
        let mut catalog = StageRegistry::builtin();
        match kind {
            Kind::Filter => {
                catalog
                    .filter_with("shared", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            Ok(Box::new(PluginFilter::new(p, None)))
                        }
                    })
                    .expect("a free name");
            }
            Kind::FilterFallback => {
                catalog
                    .filter_with("shared", {
                        let outer = Arc::clone(&outer);
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            let fb: Box<dyn Filter> = Box::new(PluginFilter::new(p, None));
                            Ok(Box::new(PluginFilter::new(Arc::clone(&outer), Some(fb))))
                        }
                    })
                    .expect("a free name");
            }
            Kind::QuietScorer => {
                catalog
                    .scorer_with("shared", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            Ok(Box::new(PluginScorer::new(p, None)))
                        }
                    })
                    .expect("a free name");
            }
            Kind::QuietPicker => {
                catalog
                    .picker_with("shared", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            Ok(Box::new(PluginPicker::new(p, None)))
                        }
                    })
                    .expect("a free name");
            }
        }
        let profile = match kind {
            Kind::Filter | Kind::FilterFallback => {
                r#"{"filter":["healthy","shared"],"pick":"round-robin"}"#
            }
            Kind::QuietScorer => r#"{"filter":["healthy"],"score":["shared"],"pick":"best"}"#,
            Kind::QuietPicker => r#"{"filter":["healthy"],"pick":"shared"}"#,
        };
        let doc_of = |generation: u64| -> PolicySpec {
            serde_json::from_str(&format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "profiles":{{"p":{profile}}},
                    "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
            ))
            .expect("valid policy spec")
        };

        let profile = |spec: &AppliedSpec| {
            spec.engine()
                .profiles()
                .iter()
                .find(|p| p.name == "p")
                .cloned()
                .expect("profile p")
        };

        let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1");
        run_once(gen1.engine());
        assert_eq!(
            plugin_b.calls.load(Ordering::Relaxed),
            1,
            "{kind:?} gen 1 B"
        );
        assert_eq!(
            plugin_c.calls.load(Ordering::Relaxed),
            0,
            "{kind:?} gen 1 C"
        );

        use_c.store(true, Ordering::Relaxed);
        let mut gen2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2");
        gen2.keep_from(&gen1);
        assert!(
            !Arc::ptr_eq(&profile(&gen2), &profile(&gen1)),
            "{kind:?}: a changed plugin rebuilds the profile"
        );
        run_once(gen2.engine());
        assert_eq!(
            plugin_b.calls.load(Ordering::Relaxed),
            1,
            "{kind:?}: gen 2 must not keep replaced plugin B"
        );
        assert_eq!(
            plugin_c.calls.load(Ordering::Relaxed),
            1,
            "{kind:?}: gen 2 must switch to replacement plugin C"
        );

        let mut gen3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3");
        gen3.keep_from(&gen2);
        assert!(
            Arc::ptr_eq(&profile(&gen3), &profile(&gen2)),
            "{kind:?}: an unchanged plugin keeps the profile"
        );
        run_once(gen3.engine());
        assert_eq!(
            plugin_c.calls.load(Ordering::Relaxed),
            2,
            "{kind:?} gen 3 C"
        );
    }
}

#[test]
fn owned_relays_of_same_type_discover_all_targets() {
    #[derive(Debug)]
    struct OwnedRelay(PluginScorer<Told>);

    impl Lifecycle for OwnedRelay {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::ALL);
        }
    }

    #[derive(Debug)]
    struct MultiRelayHost {
        first: OwnedRelay,
        second: OwnedRelay,
    }

    impl Lifecycle for MultiRelayHost {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.first.on_decision_issued(lease, decision);
            self.second.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.first, EventSet::of([EventKind::Issued]));
            to.stage(&self.second, EventSet::of([EventKind::Issued]));
        }
    }

    impl Scorer for MultiRelayHost {
        fn name(&self) -> &'static str {
            "multi-relay-host"
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            _kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let sized = Needs {
        prompt_size: true,
        ..Needs::default()
    };
    let issued = EventSet::of([EventKind::Issued]);
    let plugin_a = Told::listing_with(issued, Needs::default());
    let plugin_b = Told::listing_with(issued, sized);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("told", {
            let b = Arc::clone(&plugin_b);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&b), None)))
        })
        .expect("a free name");
    catalog
        .scorer_with("multi-relay-host", {
            let a = Arc::clone(&plugin_a);
            let b = Arc::clone(&plugin_b);
            move |_| {
                Ok(Box::new(MultiRelayHost {
                    first: OwnedRelay(PluginScorer::new(Arc::clone(&a), None)),
                    second: OwnedRelay(PluginScorer::new(Arc::clone(&b), None)),
                }))
            }
        })
        .expect("a free name");
    let json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
            "a_prefill":{"filter":["healthy","told"],"pick":"round-robin"},
            "z_decode":{"filter":["healthy"],"score":["multi-relay-host"],"pick":"best"},
            "plain":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
            {"match":{"model":"*"},"profile":"plain"}
        ]}"#;
    let doc: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
    let engine = doc.validate_in(&catalog, &[]).expect("spec validates");
    engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(plugin_a.told()[Told::at(EventKind::Issued)], 1);
    assert_eq!(plugin_b.told()[Told::at(EventKind::Issued)], 1);
    assert!(
        engine.sizes_prefill_sends(),
        "second owned relay target B receives Issued and must size prefill sends"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_wrapped_quiet_stage_visited_with_empty_mask() {
    use std::sync::{atomic::AtomicUsize, OnceLock};

    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
    };

    #[derive(Debug)]
    struct QuietPlugin {
        name: &'static str,
        calls: AtomicUsize,
        fail_score: bool,
    }

    impl DecisionScope for QuietPlugin {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl BoundPlugin for QuietPlugin {
        fn name(&self) -> &'static str {
            self.name
        }
        fn failure(&self) -> Failure {
            Failure::Open
        }
        fn needs(&self) -> Needs {
            Needs::default()
        }
        fn observes(&self) -> EventSet {
            EventSet::NONE
        }
        fn plugin_id(&self) -> usize {
            std::ptr::from_ref(self).cast::<()>() as usize
        }
        fn take_observer(&self) -> bool {
            false
        }
        fn bound_to(&self, _: Stage) {}
        fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[u32],
            out: &mut [f32],
        ) -> Result<TieBand, Fallback> {
            if self.fail_score {
                return Err(Fallback);
            }
            self.calls.fetch_add(1, Ordering::Relaxed);
            out.fill(1.0);
            Ok(TieBand::NORMALIZED)
        }
        fn pick(&self, _: &RequestFacts<'_>, kept: &[u32], _: &[f32]) -> Result<u32, Fallback> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(kept[0])
        }
        fn observe_issued(&self, _: &Lease, _: &Decision) {}
        fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}
        fn observe_completed(&self, _: &Lease, _: &Outcome) {}
        fn observe_released(&self, _: &Lease, _: ReleaseReason) {}
        fn observe_membership(&self, _: &Membership<'_>) {}
        fn observe_signal(&self, _: &Signal<'_>) {}
    }

    #[derive(Debug)]
    struct LeaseMaskScorer(PluginScorer<QuietPlugin>);

    impl Lifecycle for LeaseMaskScorer {
        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::LEASE);
        }
    }

    impl Scorer for LeaseMaskScorer {
        fn name(&self) -> &'static str {
            "wrapped_quiet"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    #[derive(Debug)]
    struct LeaseMaskPicker(PluginPicker<QuietPlugin>);

    impl Lifecycle for LeaseMaskPicker {
        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::LEASE);
        }
    }

    impl Picker for LeaseMaskPicker {
        fn name(&self) -> &'static str {
            "wrapped_quiet"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.0.pick(facts, candidates, kept, scores, band, out);
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    #[derive(Debug)]
    struct EmptyMaskCycle {
        inner: PluginScorer<QuietPlugin>,
        next: OnceLock<Arc<Self>>,
    }

    impl Lifecycle for EmptyMaskCycle {
        fn hears(&self) -> EventSet {
            EventSet::NONE
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.inner, EventSet::LEASE);
            if let Some(next) = self.next.get() {
                to.stage(next.as_ref(), EventSet::LEASE);
            }
        }
    }

    impl Scorer for EmptyMaskCycle {
        fn name(&self) -> &'static str {
            "wrapped_quiet"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }
    }

    #[derive(Debug)]
    struct ArcScorer(Arc<EmptyMaskCycle>);

    impl Lifecycle for ArcScorer {
        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(self.0.as_ref(), EventSet::LEASE);
        }
    }

    impl Scorer for ArcScorer {
        fn name(&self) -> &'static str {
            "wrapped_quiet"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Scorer,
        Picker,
        ScorerFallback,
        Cycle,
    }

    let candidates = [Candidate {
        id: WorkerId(1),
        position: 0,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    }];
    let pool = PoolFacts::default();
    let cx = Constraints::default();
    let run_both = |engine: &Engine| {
        let mut scratch = Scratch::default();
        for phase in [Phase::Prefill, Phase::Decode] {
            let phase_facts = RequestFacts {
                model: "m",
                phase,
                ..RequestFacts::default()
            };
            assert!(matches!(
                engine.decide(&phase_facts, &pool, &candidates, &cx, &mut scratch),
                Decision::Pick(_)
            ));
        }
    };
    let profile = |spec: &AppliedSpec, name: &str| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == name)
            .cloned()
            .expect("profile")
    };

    for kind in [
        Kind::Scorer,
        Kind::Picker,
        Kind::ScorerFallback,
        Kind::Cycle,
    ] {
        let plugin_b = Arc::new(QuietPlugin {
            name: "shared_filter",
            calls: AtomicUsize::new(0),
            fail_score: false,
        });
        let plugin_c = Arc::new(QuietPlugin {
            name: "shared_filter",
            calls: AtomicUsize::new(0),
            fail_score: false,
        });
        let outer_quiet = Arc::new(QuietPlugin {
            name: "outer_quiet",
            calls: AtomicUsize::new(0),
            fail_score: true,
        });
        let use_c = Arc::new(AtomicBool::new(false));
        let mut catalog = StageRegistry::builtin();
        catalog
            .filter_with("shared_filter", {
                let b = Arc::clone(&plugin_b);
                let c = Arc::clone(&plugin_c);
                let use_c = Arc::clone(&use_c);
                move |_| {
                    let p = if use_c.load(Ordering::Relaxed) {
                        Arc::clone(&c)
                    } else {
                        Arc::clone(&b)
                    };
                    Ok(Box::new(PluginFilter::new(p, None)))
                }
            })
            .expect("a free name");
        match kind {
            Kind::Scorer => {
                catalog
                    .scorer_with("wrapped_quiet", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            Ok(Box::new(LeaseMaskScorer(PluginScorer::new(p, None))))
                        }
                    })
                    .expect("a free name");
            }
            Kind::Picker => {
                catalog
                    .picker_with("wrapped_quiet", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            Ok(Box::new(LeaseMaskPicker(PluginPicker::new(p, None))))
                        }
                    })
                    .expect("a free name");
            }
            Kind::ScorerFallback => {
                catalog
                    .scorer_with("wrapped_quiet", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let outer = Arc::clone(&outer_quiet);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            let fallback: Box<dyn Scorer> = Box::new(PluginScorer::new(p, None));
                            Ok(Box::new(LeaseMaskScorer(PluginScorer::new(
                                Arc::clone(&outer),
                                Some(fallback),
                            ))))
                        }
                    })
                    .expect("a free name");
            }
            Kind::Cycle => {
                catalog
                    .scorer_with("wrapped_quiet", {
                        let b = Arc::clone(&plugin_b);
                        let c = Arc::clone(&plugin_c);
                        let use_c = Arc::clone(&use_c);
                        move |_| {
                            let p = if use_c.load(Ordering::Relaxed) {
                                Arc::clone(&c)
                            } else {
                                Arc::clone(&b)
                            };
                            let node = Arc::new(EmptyMaskCycle {
                                inner: PluginScorer::new(p, None),
                                next: OnceLock::new(),
                            });
                            let _ = node.next.set(Arc::clone(&node));
                            Ok(Box::new(ArcScorer(node)))
                        }
                    })
                    .expect("a free name");
            }
        }

        let decode = match kind {
            Kind::Picker => r#"{"filter":["healthy"],"pick":"wrapped_quiet"}"#,
            Kind::Scorer | Kind::ScorerFallback | Kind::Cycle => {
                r#"{"filter":["healthy"],"score":["wrapped_quiet"],"pick":"best"}"#
            }
        };
        let doc_of = |generation: u64| -> PolicySpec {
            serde_json::from_str(&format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{
                        "a_prefill":{{"filter":["healthy","shared_filter"],"pick":"round-robin"}},
                        "z_decode":{decode},
                        "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                    }},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                        {{"match":{{"model":"*"}},"profile":"plain"}}
                    ]}}"#
            ))
            .expect("valid policy spec")
        };

        let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1");
        assert!(!gen1.engine().sizes_prefill_sends());
        run_both(gen1.engine());
        assert_eq!(
            plugin_b.calls.load(Ordering::Relaxed),
            2,
            "{kind:?} gen 1 B"
        );
        assert_eq!(
            plugin_c.calls.load(Ordering::Relaxed),
            0,
            "{kind:?} gen 1 C"
        );

        use_c.store(true, Ordering::Relaxed);
        let mut gen2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2");
        gen2.keep_from(&gen1);
        assert!(
            !Arc::ptr_eq(&profile(&gen2, "a_prefill"), &profile(&gen1, "a_prefill")),
            "{kind:?}: prefill profile must rebuild on B->C swap"
        );
        assert!(
            !Arc::ptr_eq(&profile(&gen2, "z_decode"), &profile(&gen1, "z_decode")),
            "{kind:?}: wrapped quiet decode profile must rebuild on B->C swap"
        );
        run_both(gen2.engine());
        assert_eq!(
            plugin_b.calls.load(Ordering::Relaxed),
            2,
            "{kind:?}: gen 2 must not keep replaced plugin B on decode"
        );
        assert_eq!(
            plugin_c.calls.load(Ordering::Relaxed),
            2,
            "{kind:?}: gen 2 must switch both prefill and decode to C"
        );

        let mut gen3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3");
        gen3.keep_from(&gen2);
        assert!(
            Arc::ptr_eq(&profile(&gen3, "a_prefill"), &profile(&gen2, "a_prefill")),
            "{kind:?}: unchanged prefill profile must be kept"
        );
        assert!(
            Arc::ptr_eq(&profile(&gen3, "z_decode"), &profile(&gen2, "z_decode")),
            "{kind:?}: unchanged wrapped quiet decode profile must be kept"
        );
        assert!(!gen3.engine().sizes_prefill_sends());
    }
}

#[cfg(feature = "in-process")]
#[test]
fn per_build_plugin_filter_preserves_profile_overrides_and_rebuilds_on_reload() {
    use std::sync::atomic::AtomicUsize;

    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    use crate::{
        document::AppliedSpec,
        engine::{InProcess, PlaceRequest, PublishedList, WorkerLists},
    };

    #[derive(Debug)]
    struct FreshFilter(AtomicUsize);

    impl DecisionScope for FreshFilter {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl BoundPlugin for FreshFilter {
        fn name(&self) -> &'static str {
            "fresh_filter"
        }
        fn failure(&self) -> Failure {
            Failure::Open
        }
        fn needs(&self) -> Needs {
            Needs::default()
        }
        fn observes(&self) -> EventSet {
            EventSet::NONE
        }
        fn plugin_id(&self) -> usize {
            std::ptr::from_ref(self).cast::<()>() as usize
        }
        fn take_observer(&self) -> bool {
            false
        }
        fn bound_to(&self, _: Stage) {}
        fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[u32],
            out: &mut [f32],
        ) -> Result<TieBand, Fallback> {
            out.fill(0.0);
            Ok(TieBand::NORMALIZED)
        }
        fn pick(&self, _: &RequestFacts<'_>, kept: &[u32], _: &[f32]) -> Result<u32, Fallback> {
            Ok(kept[0])
        }
        fn observe_issued(&self, _: &Lease, _: &Decision) {}
        fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}
        fn observe_completed(&self, _: &Lease, _: &Outcome) {}
        fn observe_released(&self, _: &Lease, _: ReleaseReason) {}
        fn observe_membership(&self, _: &Membership<'_>) {}
        fn observe_signal(&self, _: &Signal<'_>) {}
    }

    let built: Arc<Mutex<Vec<Arc<FreshFilter>>>> = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin().naming_profiles();
    catalog
        .filter_with("fresh_filter", {
            let built = Arc::clone(&built);
            move |_| {
                let plugin = Arc::new(FreshFilter(AtomicUsize::new(0)));
                built.lock().expect("lock").push(Arc::clone(&plugin));
                Ok(Box::new(PluginFilter::new(plugin, None)))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{
                    "filtered":{{"filter":["healthy","fresh_filter"],"pick":"round-robin"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}},
                    "alt":{{"filter":["healthy"],"pick":"passthrough"}}
                }},
                "bindings":[{{"match":{{"model":"*"}},"profile":"plain","override":"allowed"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let mut inspected = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("validates");
    let named = inspected.take_named();
    let names: Vec<&str> = named.iter().map(|entry| entry.name.as_ref()).collect();
    assert_eq!(
        names,
        ["alt", "filtered", "plain"],
        "per-build filter must not cause take_named to discard override variants"
    );
    for entry in &named {
        if let Some(variant) = &entry.spec {
            assert!(
                variant
                    .engine()
                    .profiles()
                    .iter()
                    .zip(inspected.engine().profiles())
                    .all(|(kept, own)| Arc::ptr_eq(kept, own)),
                "override {} must share base generation profiles",
                entry.name
            );
        }
    }

    let gen1_start = built.lock().expect("lock").len();
    let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1");
    let gen1_base = Arc::clone(&built.lock().expect("lock")[gen1_start]);
    let host: &'static InProcess = Box::leak(Box::new(InProcess::new(gen1)));
    let workers: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://single-{at}:8000"), "m"))
        .collect();
    let list = PublishedList::new(workers);
    let req = PlaceRequest::of("m", WorkerLists::Single(list.lent()));

    let placed_alt = host
        .place_overriding(&req, b"alt")
        .expect("unrelated per-build filter must not break override alt");
    assert_eq!(placed_alt.profile, "alt");
    drop(placed_alt);

    let placed_filtered = host
        .place_overriding(&req, b"filtered")
        .expect("override filtered must succeed");
    assert_eq!(placed_filtered.profile, "filtered");
    drop(placed_filtered);
    assert_eq!(
        gen1_base.0.load(Ordering::Relaxed),
        1,
        "gen 1 override must run gen 1 base filter instance"
    );

    let gen2_start = built.lock().expect("lock").len();
    let gen2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2");
    let gen2_base = Arc::clone(&built.lock().expect("lock")[gen2_start]);
    host.apply(gen2).expect("gen 2 applies");

    let placed_alt_2 = host
        .place_overriding(&req, b"alt")
        .expect("override alt must stay alive after reload");
    assert_eq!(placed_alt_2.profile, "alt");
    drop(placed_alt_2);

    let placed_filtered_2 = host
        .place_overriding(&req, b"filtered")
        .expect("override filtered must stay alive after reload");
    assert_eq!(placed_filtered_2.profile, "filtered");
    drop(placed_filtered_2);
    assert_eq!(
        gen1_base.0.load(Ordering::Relaxed),
        1,
        "cross-generation reload must not keep gen 1 filter instance"
    );
    assert_eq!(
        gen2_base.0.load(Ordering::Relaxed),
        1,
        "cross-generation reload must run gen 2 base filter instance"
    );

    let shared = Arc::new(FreshFilter(AtomicUsize::new(0)));
    let mut shared_catalog = StageRegistry::builtin().naming_profiles();
    shared_catalog
        .filter_with("fresh_filter", {
            let shared = Arc::clone(&shared);
            move |_| Ok(Box::new(PluginFilter::new(Arc::clone(&shared), None)))
        })
        .expect("a free name");
    let s1 = AppliedSpec::validate_in(&doc_of(1), &shared_catalog, &[]).expect("s1");
    let mut s2 = AppliedSpec::validate_in(&doc_of(2), &shared_catalog, &[]).expect("s2");
    s2.keep_from(&s1);
    let p_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "filtered")
            .cloned()
            .expect("filtered")
    };
    assert!(
        Arc::ptr_eq(&p_of(&s2), &p_of(&s1)),
        "unchanged shared filter still keeps profile across reload"
    );
    assert_eq!(
        s2.take_named().len(),
        3,
        "unchanged shared filter keeps all override variants"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_when_wrapper_widens_forwarding_to_quiet_scorer_with_resident_work_fallback() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
        stages::ResidentWork,
    };

    #[derive(Debug)]
    struct WideningWrapper {
        inner: PluginScorer<Quiet>,
        forwarded: EventSet,
    }

    impl Lifecycle for WideningWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            if self.forwarded.contains(EventKind::Issued) {
                self.inner.on_decision_issued(lease, decision);
            }
        }

        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            if self.forwarded.contains(EventKind::Dispatched) {
                self.inner
                    .on_dispatched(lease, target, side, since_decision_micros);
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.inner, self.forwarded);
        }
    }

    impl Scorer for WideningWrapper {
        fn name(&self) -> &'static str {
            "widening-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    let quiet = Arc::new(Quiet::default());
    let widened = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("widening-wrapper", {
            let quiet = Arc::clone(&quiet);
            let widened = Arc::clone(&widened);
            move |_| {
                let forwarded = if widened.load(Ordering::Relaxed) {
                    EventSet::LEASE
                } else {
                    EventSet::of([EventKind::Issued])
                };
                Ok(Box::new(WideningWrapper {
                    inner: PluginScorer::new(
                        Arc::clone(&quiet),
                        Some(Box::new(ResidentWork::new(1_000))),
                    ),
                    forwarded,
                }))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["widening-wrapper"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let candidate_of = |pos: u32, id: u64, resident_tokens: u32| -> Candidate {
        Candidate {
            position: pos,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            load_sampled_at_micros: 1_000,
            load: Some(LoadRow {
                running: 1,
                resident_tokens,
                resident_counted: true,
                ..LoadRow::default()
            }),
            ..Candidate::default()
        }
    };
    let candidates = [candidate_of(0, 100, 2_000), candidate_of(1, 101, 4_000)];
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        model: "m",
        seed: 1,
        ..RequestFacts::default()
    };
    let pick_first = |engine: &Engine| -> Option<WorkerId> {
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.id))
    };
    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let dispatch = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    let target0 = Target {
        id: WorkerId(100),
        ..Target::default()
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
    assert_eq!(pick_first(gen1.engine()), Some(WorkerId(100)));
    gen1.engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(
        pick_first(gen1.engine()),
        Some(WorkerId(100)),
        "gen 1 wrapper suppresses Dispatched to ResidentWork fallback"
    );

    widened.store(true, Ordering::Relaxed);
    let mut gen2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2 validates");
    gen2.keep_from(&gen1);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1)),
        "widening forwarding from Issued to LEASE under Dispatched hears() must rebuild profile"
    );
    assert_eq!(pick_first(gen2.engine()), Some(WorkerId(100)));
    gen2.engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(
        pick_first(gen2.engine()),
        Some(WorkerId(101)),
        "rebuilt gen 2 wrapper must forward Dispatched so ResidentWork records dispatch credits"
    );

    let mut gen3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3 validates");
    gen3.keep_from(&gen2);
    assert!(
        Arc::ptr_eq(&profile_of(&gen3), &profile_of(&gen2)),
        "unchanged widened forwarding must keep profile on subsequent reload"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_reuses_profile_across_split_mask_diamond_visit_orders() {
    use crate::document::AppliedSpec;

    #[derive(Debug)]
    struct OrderedDiamond {
        inner: PluginScorer<Told>,
        hears: EventSet,
        first: EventSet,
        second: EventSet,
    }

    impl Lifecycle for OrderedDiamond {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            self.inner
                .on_dispatched(lease, target, side, since_decision_micros);
        }

        fn hears(&self) -> EventSet {
            self.hears
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.inner, self.first);
            to.stage(&self.inner, self.second);
        }
    }

    impl Scorer for OrderedDiamond {
        fn name(&self) -> &'static str {
            "ordered-diamond"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    let issued = EventSet::of([EventKind::Issued]);
    let dispatched = EventSet::of([EventKind::Dispatched]);
    let both = EventSet::of([EventKind::Issued, EventKind::Dispatched]);

    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["ordered-diamond","bucket"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    for parent_hears in [issued, both] {
        let shared = Told::listing(both);
        let reverse = Arc::new(AtomicBool::new(false));
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer_with("ordered-diamond", {
                let shared = Arc::clone(&shared);
                let reverse = Arc::clone(&reverse);
                move |_| {
                    let (first, second) = if reverse.load(Ordering::Relaxed) {
                        (issued, dispatched)
                    } else {
                        (dispatched, issued)
                    };
                    Ok(Box::new(OrderedDiamond {
                        inner: PluginScorer::new(Arc::clone(&shared), None),
                        hears: parent_hears,
                        first,
                        second,
                    }))
                }
            })
            .expect("a free name");

        shared.observer_taken.store(false, Ordering::Relaxed);
        let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
        reverse.store(true, Ordering::Relaxed);
        shared.observer_taken.store(false, Ordering::Relaxed);
        let mut gen2 =
            AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2 validates");
        gen2.keep_from(&gen1);
        assert!(
            Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1)),
            "hears={parent_hears:?}: split-mask diamond visiting Issued then Dispatched must reuse Dispatched-then-Issued profile"
        );

        reverse.store(false, Ordering::Relaxed);
        shared.observer_taken.store(false, Ordering::Relaxed);
        let mut gen3 =
            AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3 validates");
        gen3.keep_from(&gen2);
        assert!(
            Arc::ptr_eq(&profile_of(&gen3), &profile_of(&gen2)),
            "hears={parent_hears:?}: split-mask diamond visiting Dispatched then Issued must reuse Issued-then-Dispatched profile"
        );
    }

    let plugin_b = Told::listing(EventSet::NONE);
    let plugin_c = Told::listing(EventSet::NONE);
    let use_c = Arc::new(AtomicBool::new(false));
    let mut empty_catalog = StageRegistry::builtin();
    empty_catalog
        .scorer_with("ordered-diamond", {
            let plugin_b = Arc::clone(&plugin_b);
            let plugin_c = Arc::clone(&plugin_c);
            let use_c = Arc::clone(&use_c);
            move |_| {
                let target = if use_c.load(Ordering::Relaxed) {
                    Arc::clone(&plugin_c)
                } else {
                    Arc::clone(&plugin_b)
                };
                Ok(Box::new(OrderedDiamond {
                    inner: PluginScorer::new(target, None),
                    hears: issued,
                    first: dispatched,
                    second: dispatched,
                }))
            }
        })
        .expect("a free name");

    let e1 = AppliedSpec::validate_in(&doc_of(1), &empty_catalog, &[]).expect("e1 validates");
    let mut e2 = AppliedSpec::validate_in(&doc_of(2), &empty_catalog, &[]).expect("e2 validates");
    e2.keep_from(&e1);
    assert!(
        Arc::ptr_eq(&profile_of(&e2), &profile_of(&e1)),
        "genuinely empty binding with same plugin must reuse profile"
    );
    use_c.store(true, Ordering::Relaxed);
    let mut e3 = AppliedSpec::validate_in(&doc_of(3), &empty_catalog, &[]).expect("e3 validates");
    e3.keep_from(&e2);
    assert!(
        !Arc::ptr_eq(&profile_of(&e3), &profile_of(&e2)),
        "genuinely empty binding swapping plugin B -> C must still rebuild profile"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_when_wrapper_switches_dispatched_from_lasting_part_to_full_adapter() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
        stages::ResidentWork,
    };

    #[derive(Debug)]
    struct SplitToFullWrapper {
        inner: PluginScorer<Told>,
        full_dispatched: bool,
        lasting_first: bool,
    }

    impl Lifecycle for SplitToFullWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            if self.full_dispatched {
                self.inner
                    .on_dispatched(lease, target, side, since_decision_micros);
            } else if let Some(part) = self.inner.lasting_part() {
                part.on_dispatched(lease, target, side, since_decision_micros);
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued, EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.full_dispatched {
                to.stage(
                    &self.inner,
                    EventSet::of([EventKind::Issued, EventKind::Dispatched]),
                );
            } else if self.lasting_first {
                if let Some(part) = self.inner.lasting_part() {
                    to.stage(part, EventSet::of([EventKind::Dispatched]));
                }
                to.stage(&self.inner, EventSet::of([EventKind::Issued]));
            } else {
                to.stage(&self.inner, EventSet::of([EventKind::Issued]));
                if let Some(part) = self.inner.lasting_part() {
                    to.stage(part, EventSet::of([EventKind::Dispatched]));
                }
            }
        }
    }

    impl Scorer for SplitToFullWrapper {
        fn name(&self) -> &'static str {
            "split-to-full-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }
    }

    let both = EventSet::of([EventKind::Issued, EventKind::Dispatched]);
    let shared = Told::listing(both);
    let full_dispatched = Arc::new(AtomicBool::new(false));
    let lasting_first = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("split-to-full-wrapper", {
            let shared = Arc::clone(&shared);
            let full_dispatched = Arc::clone(&full_dispatched);
            let lasting_first = Arc::clone(&lasting_first);
            move |_| {
                Ok(Box::new(SplitToFullWrapper {
                    inner: PluginScorer::new(
                        Arc::clone(&shared),
                        Some(Box::new(ResidentWork::new(1_000))),
                    ),
                    full_dispatched: full_dispatched.load(Ordering::Relaxed),
                    lasting_first: lasting_first.load(Ordering::Relaxed),
                }))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["split-to-full-wrapper"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let candidate_of = |pos: u32, id: u64, resident_tokens: u32| -> Candidate {
        Candidate {
            position: pos,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            load_sampled_at_micros: 1_000,
            load: Some(LoadRow {
                running: 1,
                resident_tokens,
                resident_counted: true,
                ..LoadRow::default()
            }),
            ..Candidate::default()
        }
    };
    let candidates = [candidate_of(0, 100, 2_000), candidate_of(1, 101, 4_000)];
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        model: "m",
        seed: 1,
        ..RequestFacts::default()
    };
    let pick_first = |engine: &Engine| -> Option<WorkerId> {
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.id))
    };
    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let dispatch = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    let target0 = Target {
        id: WorkerId(100),
        ..Target::default()
    };

    shared.observer_taken.store(false, Ordering::Relaxed);
    let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
    assert_eq!(pick_first(gen1.engine()), Some(WorkerId(100)));
    gen1.engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(shared.told()[Told::at(EventKind::Dispatched)], 1);
    assert_eq!(
        pick_first(gen1.engine()),
        Some(WorkerId(100)),
        "gen 1 wrapper sends Dispatched through lasting_part() only, skipping ResidentWork"
    );

    lasting_first.store(true, Ordering::Relaxed);
    shared.observer_taken.store(false, Ordering::Relaxed);
    let mut gen1b = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 1b validates");
    gen1b.keep_from(&gen1);
    assert!(
        Arc::ptr_eq(&profile_of(&gen1b), &profile_of(&gen1)),
        "reversing split visit order between full adapter and lasting_part() keeps profile"
    );

    full_dispatched.store(true, Ordering::Relaxed);
    shared.observer_taken.store(false, Ordering::Relaxed);
    let mut gen2 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 2 validates");
    gen2.keep_from(&gen1b);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1b)),
        "switching Dispatched from lasting_part() to full PluginScorer must rebuild profile"
    );
    assert_eq!(pick_first(gen2.engine()), Some(WorkerId(100)));
    gen2.engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(shared.told()[Told::at(EventKind::Dispatched)], 2);
    assert_eq!(
        pick_first(gen2.engine()),
        Some(WorkerId(101)),
        "rebuilt gen 2 wrapper must forward Dispatched through full PluginScorer so ResidentWork records credits"
    );

    shared.observer_taken.store(false, Ordering::Relaxed);
    let mut gen3 = AppliedSpec::validate_in(&doc_of(4), &catalog, &[]).expect("gen 3 validates");
    gen3.keep_from(&gen2);
    assert!(
        Arc::ptr_eq(&profile_of(&gen3), &profile_of(&gen2)),
        "unchanged full-adapter forwarding must keep profile on subsequent reload"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_reuses_profile_across_reversed_sibling_adapter_enumeration_order() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
        stages::ResidentWork,
        tracking::lease::LeaseId,
    };

    #[derive(Debug)]
    struct SiblingWrapper {
        siblings: Vec<(PluginScorer<Quiet>, EventSet)>,
        reverse: bool,
    }

    impl Lifecycle for SiblingWrapper {
        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued, EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.reverse {
                for (adapter, events) in self.siblings.iter().rev() {
                    to.stage(adapter, *events);
                }
            } else {
                for (adapter, events) in &self.siblings {
                    to.stage(adapter, *events);
                }
            }
        }
    }

    impl Scorer for SiblingWrapper {
        fn name(&self) -> &'static str {
            "sibling-wrapper"
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            _kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let issued = EventSet::of([EventKind::Issued]);
    let dispatched = EventSet::of([EventKind::Dispatched]);
    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["sibling-wrapper","bucket"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let quiet = Arc::new(Quiet::default());
    let mode = Arc::new(AtomicU32::new(0));
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("sibling-wrapper", {
            let quiet = Arc::clone(&quiet);
            let mode = Arc::clone(&mode);
            move |_| {
                let (siblings, reverse) = match mode.load(Ordering::Relaxed) {
                    0 => (
                        vec![
                            (PluginScorer::new(Arc::clone(&quiet), None), issued),
                            (PluginScorer::new(Arc::clone(&quiet), None), dispatched),
                        ],
                        false,
                    ),
                    1 => (
                        vec![
                            (PluginScorer::new(Arc::clone(&quiet), None), issued),
                            (PluginScorer::new(Arc::clone(&quiet), None), dispatched),
                        ],
                        true,
                    ),
                    2 => (
                        vec![(PluginScorer::new(Arc::clone(&quiet), None), issued)],
                        false,
                    ),
                    3 => (
                        vec![
                            (
                                PluginScorer::new(
                                    Arc::clone(&quiet),
                                    Some(Box::new(ResidentWork::new(1_000))),
                                ),
                                issued,
                            ),
                            (PluginScorer::new(Arc::clone(&quiet), None), dispatched),
                        ],
                        false,
                    ),
                    4 => (
                        vec![
                            (
                                PluginScorer::new(
                                    Arc::clone(&quiet),
                                    Some(Box::new(ResidentWork::new(1_000))),
                                ),
                                issued,
                            ),
                            (PluginScorer::new(Arc::clone(&quiet), None), dispatched),
                        ],
                        true,
                    ),
                    _ => (
                        vec![
                            (
                                PluginScorer::new(
                                    Arc::clone(&quiet),
                                    Some(Box::new(ResidentWork::new(1_000))),
                                ),
                                dispatched,
                            ),
                            (PluginScorer::new(Arc::clone(&quiet), None), issued),
                        ],
                        false,
                    ),
                };
                Ok(Box::new(SiblingWrapper { siblings, reverse }))
            }
        })
        .expect("a free name");

    let candidate_of = |pos: u32, id: u64| -> Candidate {
        Candidate {
            position: pos,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        }
    };
    let candidates = [candidate_of(0, 100), candidate_of(1, 101)];
    let pool_facts = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        now_micros: 1_000,
        seed: 1,
        ..RequestFacts::default()
    };
    let pick_first = |engine: &Engine| -> Option<WorkerId> {
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.id))
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
    let first_decision = gen1.engine().decide(
        &facts,
        &pool_facts,
        &candidates,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let first_worker = first_decision
        .pick()
        .and_then(|p| p.targets.first().map(|t| t.id))
        .expect("a picked worker");
    let other_worker = candidates
        .iter()
        .find(|c| c.id != first_worker)
        .expect("the other candidate")
        .id;
    let booked = Lease {
        id: LeaseId(7),
        tokens: 500,
        issued_micros: 1_000,
        ..Lease::default()
    };
    gen1.engine().on_decision_issued(&booked, &first_decision);
    assert_eq!(
        pick_first(gen1.engine()),
        Some(other_worker),
        "gen 1 sibling Bucket booking must spill next prefill to the other worker"
    );

    mode.store(1, Ordering::Relaxed);
    let mut gen2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2 validates");
    gen2.keep_from(&gen1);
    assert!(
        Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1)),
        "reversing forwards_to enumeration order of equivalent quiet sibling adapters must keep profile"
    );
    assert_eq!(
        pick_first(gen2.engine()),
        Some(other_worker),
        "reused profile must preserve sibling Bucket bookings across reversed sibling enumeration"
    );

    mode.store(2, Ordering::Relaxed);
    let mut gen3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 3 validates");
    gen3.keep_from(&gen2);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen3), &profile_of(&gen2)),
        "changing sibling adapter multiplicity must still rebuild profile"
    );

    mode.store(3, Ordering::Relaxed);
    let gen4 = AppliedSpec::validate_in(&doc_of(4), &catalog, &[]).expect("gen 4 validates");
    mode.store(4, Ordering::Relaxed);
    let mut gen5 = AppliedSpec::validate_in(&doc_of(5), &catalog, &[]).expect("gen 5 validates");
    gen5.keep_from(&gen4);
    assert!(
        Arc::ptr_eq(&profile_of(&gen5), &profile_of(&gen4)),
        "reversing sibling enumeration with a native fallback role still keeps profile"
    );

    mode.store(5, Ordering::Relaxed);
    let mut gen6 = AppliedSpec::validate_in(&doc_of(6), &catalog, &[]).expect("gen 6 validates");
    gen6.keep_from(&gen5);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen6), &profile_of(&gen5)),
        "swapping masks between fallback-bearing and fallback-free siblings must rebuild profile"
    );

    #[derive(Debug)]
    struct ChainWrapper(PluginScorer<Quiet>);

    impl Lifecycle for ChainWrapper {
        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::of([EventKind::Issued]));
        }
    }

    impl Scorer for ChainWrapper {
        fn name(&self) -> &'static str {
            "chain-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }
    }

    let plugin_a = Arc::new(Quiet::default());
    let plugin_b = Arc::new(Quiet::default());
    let swap_chain = Arc::new(AtomicBool::new(false));
    let mut chain_catalog = StageRegistry::builtin();
    chain_catalog
        .scorer_with("chain-wrapper", {
            let plugin_a = Arc::clone(&plugin_a);
            let plugin_b = Arc::clone(&plugin_b);
            let swap_chain = Arc::clone(&swap_chain);
            move |_| {
                let (primary, fallback) = if swap_chain.load(Ordering::Relaxed) {
                    (Arc::clone(&plugin_b), Arc::clone(&plugin_a))
                } else {
                    (Arc::clone(&plugin_a), Arc::clone(&plugin_b))
                };
                Ok(Box::new(ChainWrapper(PluginScorer::new(
                    primary,
                    Some(Box::new(PluginScorer::new(fallback, None))),
                ))))
            }
        })
        .expect("a free name");
    let chain_doc = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["chain-wrapper"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };
    let c1 = AppliedSpec::validate_in(&chain_doc(1), &chain_catalog, &[]).expect("c1 validates");
    swap_chain.store(true, Ordering::Relaxed);
    let mut c2 =
        AppliedSpec::validate_in(&chain_doc(2), &chain_catalog, &[]).expect("c2 validates");
    c2.keep_from(&c1);
    assert!(
        !Arc::ptr_eq(&profile_of(&c2), &profile_of(&c1)),
        "swapping primary and fallback plugin roles (A->B vs B->A) must rebuild profile"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_queries_plugin_fallback_keeps_loads_only_once() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
        stages::Best,
        tracking::lease::LeaseId,
    };

    #[derive(Debug)]
    struct BestReports(Reports);

    impl Lifecycle for BestReports {
        fn on_signal(&self, signal: &Signal<'_>) {
            self.0.on_signal(signal);
        }

        fn keeps_loads(&self) -> bool {
            self.0.keeps_loads()
        }
    }

    impl Scorer for BestReports {
        fn name(&self) -> &'static str {
            "best-reports"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }
    }

    impl Picker for BestReports {
        fn name(&self) -> &'static str {
            "best-reports"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            Best.pick(facts, candidates, kept, scores, band, out);
        }
    }

    let candidate_of = |pos: u32, id: u64| -> Candidate {
        Candidate {
            position: pos,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        }
    };
    let candidates = [candidate_of(0, 100), candidate_of(1, 101)];
    let pool_facts = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        now_micros: 1_000,
        seed: 1,
        ..RequestFacts::default()
    };
    let pick_first = |engine: &Engine| -> Option<WorkerId> {
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.id))
    };
    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };

    for as_picker in [false, true] {
        for first in [true, false] {
            let plugin = Told::listing(EventSet::of([EventKind::Signal]));
            let made: Arc<Mutex<Vec<Arc<Signals>>>> = Arc::new(Mutex::new(Vec::new()));
            let mut catalog = StageRegistry::builtin();
            if as_picker {
                catalog
                    .picker_with("told", {
                        let plugin = Arc::clone(&plugin);
                        let made = Arc::clone(&made);
                        move |_| {
                            let signals = Signals::keeping(first);
                            made.lock().expect("log").push(Arc::clone(&signals));
                            let fallback = BestReports(Reports {
                                plugin: Arc::clone(&plugin),
                                signals,
                            });
                            Ok(Box::new(PluginPicker::new(
                                Arc::clone(&plugin),
                                Some(Box::new(fallback)),
                            )))
                        }
                    })
                    .expect("a free name");
            } else {
                catalog
                    .scorer_with("told", {
                        let plugin = Arc::clone(&plugin);
                        let made = Arc::clone(&made);
                        move |_| {
                            let signals = Signals::keeping(first);
                            made.lock().expect("log").push(Arc::clone(&signals));
                            let fallback = BestReports(Reports {
                                plugin: Arc::clone(&plugin),
                                signals,
                            });
                            Ok(Box::new(PluginScorer::new(
                                Arc::clone(&plugin),
                                Some(Box::new(fallback)),
                            )))
                        }
                    })
                    .expect("a free name");
            }
            let doc_of = |generation: u64| -> PolicySpec {
                let profile = if as_picker {
                    r#"{"filter":["healthy"],"score":["bucket"],"pick":"told"}"#
                } else {
                    r#"{"filter":["healthy"],"score":["told","bucket"],"pick":"best"}"#
                };
                serde_json::from_str(&format!(
                    r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                        "profiles":{{"p":{profile}}},
                        "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
                ))
                .expect("valid policy spec")
            };

            plugin.observer_taken.store(false, Ordering::Relaxed);
            let gen1 =
                AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
            let first_decision = gen1.engine().decide(
                &facts,
                &pool_facts,
                &candidates,
                &Constraints::default(),
                &mut Scratch::new(),
            );
            let first_worker = first_decision
                .pick()
                .and_then(|p| p.targets.first().map(|t| t.id))
                .expect("a picked worker");
            let other_worker = candidates
                .iter()
                .find(|c| c.id != first_worker)
                .expect("the other candidate")
                .id;
            let booked = Lease {
                id: LeaseId(9),
                tokens: 500,
                issued_micros: 1_000,
                ..Lease::default()
            };
            gen1.engine().on_decision_issued(&booked, &first_decision);
            assert_eq!(pick_first(gen1.engine()), Some(other_worker));

            let standing_signals = {
                let log = made.lock().expect("log");
                assert_eq!(log.len(), 1);
                assert_eq!(log[0].asked(), 1, "gen 1 fallback asked once");
                Arc::clone(&log[0])
            };
            standing_signals.turn(!first);

            plugin.observer_taken.store(false, Ordering::Relaxed);
            let mut gen2 =
                AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 2 validates");
            gen2.keep_from(&gen1);
            assert!(
                Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1)),
                "flipping standing fallback keeps_loads() must not rebuild profile ({}, first: {first})",
                role(as_picker)
            );
            assert_eq!(
                pick_first(gen2.engine()),
                Some(other_worker),
                "kept profile must preserve sibling Bucket bookings ({}, first: {first})",
                role(as_picker)
            );
            let log = made.lock().expect("log");
            assert_eq!(log.len(), 2);
            assert_eq!(
                log[0].asked(),
                1,
                "standing fallback keeps_loads() must not be re-read on reload ({}, first: {first})",
                role(as_picker)
            );
            assert_eq!(
                log[1].asked(),
                1,
                "incoming fallback keeps_loads() must be queried only once ({}, first: {first})",
                role(as_picker)
            );
            let report = Signal::load(WorkerId(100), 0, LoadRow::default(), 0);
            gen2.engine().tell_loads(|tell| tell(&report));
            assert_eq!(
                plugin.signals(),
                0,
                "cached keeps_loads() must govern load delivery after reload ({}, first: {first})",
                role(as_picker)
            );
            assert_eq!(
                log[0].told(),
                (u32::from(first), 0),
                "kept fallback must receive load report iff cached answer was true ({}, first: {first})",
                role(as_picker)
            );
            assert_eq!(log[0].asked(), 1);
        }
    }

    #[derive(Debug)]
    struct FixedKeepWrapper(PluginScorer<Told>);

    impl Lifecycle for FixedKeepWrapper {
        fn on_signal(&self, signal: &Signal<'_>) {
            self.0.on_signal(signal);
        }

        fn keeps_loads(&self) -> bool {
            true
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::ALL);
        }
    }

    impl Scorer for FixedKeepWrapper {
        fn name(&self) -> &'static str {
            "fixed-keep-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }
    }

    let plugin = Told::listing(EventSet::of([EventKind::Signal]));
    let next_keeps = Arc::new(AtomicBool::new(true));
    let made: Arc<Mutex<Vec<Arc<Signals>>>> = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("fixed-keep-wrapper", {
            let plugin = Arc::clone(&plugin);
            let next_keeps = Arc::clone(&next_keeps);
            let made = Arc::clone(&made);
            move |_| {
                let signals = Signals::keeping(next_keeps.load(Ordering::Relaxed));
                made.lock().expect("log").push(Arc::clone(&signals));
                let fallback = BestReports(Reports {
                    plugin: Arc::clone(&plugin),
                    signals,
                });
                Ok(Box::new(FixedKeepWrapper(PluginScorer::new(
                    Arc::clone(&plugin),
                    Some(Box::new(fallback)),
                ))))
            }
        })
        .expect("a free name");
    let wrap_doc = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["fixed-keep-wrapper"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };
    plugin.observer_taken.store(false, Ordering::Relaxed);
    let w1 = AppliedSpec::validate_in(&wrap_doc(1), &catalog, &[]).expect("w1 validates");
    made.lock().expect("log")[0].turn(false);
    plugin.observer_taken.store(false, Ordering::Relaxed);
    let mut w2 = AppliedSpec::validate_in(&wrap_doc(2), &catalog, &[]).expect("w2 validates");
    w2.keep_from(&w1);
    assert!(
        Arc::ptr_eq(&profile_of(&w2), &profile_of(&w1)),
        "flipping standing wrapped fallback keeps_loads() must keep profile"
    );
    next_keeps.store(false, Ordering::Relaxed);
    plugin.observer_taken.store(false, Ordering::Relaxed);
    let mut w3 = AppliedSpec::validate_in(&wrap_doc(3), &catalog, &[]).expect("w3 validates");
    w3.keep_from(&w2);
    assert!(
        !Arc::ptr_eq(&profile_of(&w3), &profile_of(&w2)),
        "changing incoming wrapped adapter cached keeps_loads() must rebuild profile"
    );
    let log = made.lock().expect("log");
    assert!(
        log.iter().all(|s| s.asked() == 1),
        "each wrapped fallback keeps_loads() must be queried only once"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_when_distinct_slot_siblings_swap_forwarded_masks() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
        stages::ResidentWork,
    };

    #[derive(Debug)]
    struct SlottedSiblingWrapper {
        siblings: [(PluginScorer<Quiet>, EventSet); 2],
        reverse: bool,
    }

    impl Lifecycle for SlottedSiblingWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            for (stage, mask) in &self.siblings {
                if mask.contains(EventKind::Issued) {
                    stage.on_decision_issued(lease, decision);
                }
            }
        }

        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            for (stage, mask) in &self.siblings {
                if mask.contains(EventKind::Dispatched) {
                    stage.on_dispatched(lease, target, side, since_decision_micros);
                }
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued, EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            let order: [usize; 2] = if self.reverse { [1, 0] } else { [0, 1] };
            for slot in order {
                to.slot(slot, &self.siblings[slot].0, self.siblings[slot].1);
            }
        }
    }

    impl Scorer for SlottedSiblingWrapper {
        fn name(&self) -> &'static str {
            "slotted-sibling-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.siblings[0].0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.siblings[0].0.needs()
        }
    }

    let issued = EventSet::of([EventKind::Issued]);
    let dispatched = EventSet::of([EventKind::Dispatched]);
    let quiet = Arc::new(Quiet::default());
    let mode = Arc::new(AtomicU32::new(0));
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("slotted-sibling-wrapper", {
            let quiet = Arc::clone(&quiet);
            let mode = Arc::clone(&mode);
            move |_| {
                let (masks, reverse) = match mode.load(Ordering::Relaxed) {
                    0 => ([issued, dispatched], false),
                    1 => ([issued, dispatched], true),
                    _ => ([dispatched, issued], false),
                };
                let siblings = [
                    (
                        PluginScorer::new(
                            Arc::clone(&quiet),
                            Some(Box::new(ResidentWork::new(1_000))),
                        ),
                        masks[0],
                    ),
                    (
                        PluginScorer::new(
                            Arc::clone(&quiet),
                            Some(Box::new(ResidentWork::new(1_000))),
                        ),
                        masks[1],
                    ),
                ];
                Ok(Box::new(SlottedSiblingWrapper { siblings, reverse }))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["slotted-sibling-wrapper"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };
    let candidate_of = |pos: u32, id: u64, resident_tokens: u32| -> Candidate {
        Candidate {
            position: pos,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            load_sampled_at_micros: 1_000,
            load: Some(LoadRow {
                running: 1,
                resident_tokens,
                resident_counted: true,
                ..LoadRow::default()
            }),
            ..Candidate::default()
        }
    };
    let candidates = [candidate_of(0, 100, 2_000), candidate_of(1, 101, 4_000)];
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        model: "m",
        seed: 1,
        ..RequestFacts::default()
    };
    let pick_first = |engine: &Engine| -> Option<WorkerId> {
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.id))
    };
    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let dispatch = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    let target0 = Target {
        id: WorkerId(100),
        ..Target::default()
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
    assert_eq!(pick_first(gen1.engine()), Some(WorkerId(100)));
    gen1.engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(
        pick_first(gen1.engine()),
        Some(WorkerId(100)),
        "gen 1 sends Dispatched only to auxiliary sibling 1, leaving scoring sibling 0 uncredited"
    );

    mode.store(1, Ordering::Relaxed);
    let mut gen1b = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 1b validates");
    gen1b.keep_from(&gen1);
    assert!(
        Arc::ptr_eq(&profile_of(&gen1b), &profile_of(&gen1)),
        "reversing traversal order of unchanged slotted siblings must keep profile"
    );

    mode.store(2, Ordering::Relaxed);
    let mut gen2 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 2 validates");
    gen2.keep_from(&gen1b);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1b)),
        "swapping (Issued, Dispatched) to (Dispatched, Issued) across distinct-slot siblings must rebuild profile"
    );
    assert_eq!(pick_first(gen2.engine()), Some(WorkerId(100)));
    gen2.engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(
        pick_first(gen2.engine()),
        Some(WorkerId(101)),
        "rebuilt gen 2 scoring sibling must receive Dispatched credits on its ResidentWork fallback"
    );

    mode.store(0, Ordering::Relaxed);
    let mut gen3 = AppliedSpec::validate_in(&doc_of(4), &catalog, &[]).expect("gen 3 validates");
    gen3.keep_from(&gen2);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen3), &profile_of(&gen2)),
        "swapping (Dispatched, Issued) back to (Issued, Dispatched) across distinct-slot siblings must rebuild profile"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_fixed_keep_wrapper_when_wrapped_or_delegated_adapter_keeps_loads_changes() {
    use crate::document::AppliedSpec;

    #[derive(Debug)]
    struct FixedKeepScorer {
        inner: PluginScorer<Told>,
        delegate: bool,
    }

    impl Lifecycle for FixedKeepScorer {
        fn on_signal(&self, signal: &Signal<'_>) {
            self.inner.on_signal(signal);
        }

        fn keeps_loads(&self) -> bool {
            true
        }

        fn hears(&self) -> EventSet {
            self.inner.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.inner.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.delegate {
                self.inner.forwards_to(to);
            } else {
                to.stage(&self.inner, EventSet::ALL);
            }
        }
    }

    impl Scorer for FixedKeepScorer {
        fn name(&self) -> &'static str {
            "fixed-keep-scorer"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }
    }

    #[derive(Debug)]
    struct FixedKeepPicker {
        inner: PluginPicker<Told>,
        delegate: bool,
    }

    impl Lifecycle for FixedKeepPicker {
        fn on_signal(&self, signal: &Signal<'_>) {
            self.inner.on_signal(signal);
        }

        fn keeps_loads(&self) -> bool {
            true
        }

        fn hears(&self) -> EventSet {
            self.inner.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.inner.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.delegate {
                self.inner.forwards_to(to);
            } else {
                to.stage(&self.inner, EventSet::ALL);
            }
        }
    }

    impl Picker for FixedKeepPicker {
        fn name(&self) -> &'static str {
            "fixed-keep-picker"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            self.inner.pick(facts, candidates, kept, scores, band, out);
        }
    }

    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let report = Signal::load(WorkerId(100), 0, LoadRow::default(), 0);

    for as_picker in [false, true] {
        for delegate in [false, true] {
            let plugin = Told::listing(EventSet::of([EventKind::Signal]));
            let next_keeps = Arc::new(AtomicBool::new(true));
            let made: Arc<Mutex<Vec<Arc<Signals>>>> = Arc::new(Mutex::new(Vec::new()));
            let mut catalog = StageRegistry::builtin();
            if as_picker {
                catalog
                    .picker_with("fixed-keep-picker", {
                        let plugin = Arc::clone(&plugin);
                        let next_keeps = Arc::clone(&next_keeps);
                        let made = Arc::clone(&made);
                        move |_| {
                            let signals = Signals::keeping(next_keeps.load(Ordering::Relaxed));
                            made.lock().expect("log").push(Arc::clone(&signals));
                            let fallback = Reports {
                                plugin: Arc::clone(&plugin),
                                signals,
                            };
                            Ok(Box::new(FixedKeepPicker {
                                inner: PluginPicker::new(
                                    Arc::clone(&plugin),
                                    Some(Box::new(fallback)),
                                ),
                                delegate,
                            }))
                        }
                    })
                    .expect("a free name");
            } else {
                catalog
                    .scorer_with("fixed-keep-scorer", {
                        let plugin = Arc::clone(&plugin);
                        let next_keeps = Arc::clone(&next_keeps);
                        let made = Arc::clone(&made);
                        move |_| {
                            let signals = Signals::keeping(next_keeps.load(Ordering::Relaxed));
                            made.lock().expect("log").push(Arc::clone(&signals));
                            let fallback = Reports {
                                plugin: Arc::clone(&plugin),
                                signals,
                            };
                            Ok(Box::new(FixedKeepScorer {
                                inner: PluginScorer::new(
                                    Arc::clone(&plugin),
                                    Some(Box::new(fallback)),
                                ),
                                delegate,
                            }))
                        }
                    })
                    .expect("a free name");
            }
            let doc_of = |generation: u64| -> PolicySpec {
                let profile = if as_picker {
                    r#"{"filter":["healthy"],"pick":"fixed-keep-picker"}"#
                } else {
                    r#"{"filter":["healthy"],"score":["fixed-keep-scorer"],"pick":"best"}"#
                };
                serde_json::from_str(&format!(
                    r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                        "profiles":{{"p":{profile}}},
                        "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
                ))
                .expect("valid policy spec")
            };

            plugin.observer_taken.store(false, Ordering::Relaxed);
            let w1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("w1 validates");
            w1.engine().tell_loads(|tell| tell(&report));
            assert_eq!(plugin.signals(), 0);

            made.lock().expect("log")[0].turn(false);
            plugin.observer_taken.store(false, Ordering::Relaxed);
            let mut w2 = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("w2 validates");
            w2.keep_from(&w1);
            assert!(
                Arc::ptr_eq(&profile_of(&w2), &profile_of(&w1)),
                "flipping standing fallback keeps_loads() must keep profile ({}, delegate: {delegate})",
                role(as_picker)
            );
            w2.engine().tell_loads(|tell| tell(&report));
            assert_eq!(plugin.signals(), 0);

            next_keeps.store(false, Ordering::Relaxed);
            plugin.observer_taken.store(false, Ordering::Relaxed);
            let mut w3 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("w3 validates");
            w3.keep_from(&w2);
            assert!(
                !Arc::ptr_eq(&profile_of(&w3), &profile_of(&w2)),
                "true-to-false cached keeps_loads() change must rebuild profile ({}, delegate: {delegate})",
                role(as_picker)
            );
            w3.engine().tell_loads(|tell| tell(&report));
            assert_eq!(
                plugin.signals(),
                1,
                "rebuilt adapter with keeps=false must deliver Signal::Load to plugin ({}, delegate: {delegate})",
                role(as_picker)
            );

            next_keeps.store(true, Ordering::Relaxed);
            plugin.observer_taken.store(false, Ordering::Relaxed);
            let mut w4 = AppliedSpec::validate_in(&doc_of(4), &catalog, &[]).expect("w4 validates");
            w4.keep_from(&w3);
            assert!(
                !Arc::ptr_eq(&profile_of(&w4), &profile_of(&w3)),
                "false-to-true cached keeps_loads() change must rebuild profile ({}, delegate: {delegate})",
                role(as_picker)
            );
            w4.engine().tell_loads(|tell| tell(&report));
            assert_eq!(
                plugin.signals(),
                1,
                "rebuilt adapter with keeps=true must suppress Signal::Load to plugin ({}, delegate: {delegate})",
                role(as_picker)
            );

            let log = made.lock().expect("log");
            assert!(
                log.iter().all(|s| s.asked() == 1),
                "each fallback keeps_loads() must be queried only once ({}, delegate: {delegate})",
                role(as_picker)
            );
            assert_eq!(log[0].told(), (2, 0));
            assert_eq!(log[2].told(), (1, 0));
            assert_eq!(log[3].told(), (1, 0));
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn reload_rebuilds_when_distinct_slots_change_which_roles_share_a_scorer() {
    use crate::{
        document::AppliedSpec,
        engine::{framework::Scratch, view::Constraints},
        stages::ResidentWork,
    };

    #[derive(Debug)]
    struct Relay {
        target: Arc<ResidentWork>,
    }

    impl Lifecycle for Relay {
        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            self.target
                .on_dispatched(lease, target, side, since_decision_micros);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(self.target.as_ref(), EventSet::of([EventKind::Dispatched]));
        }
    }

    #[derive(Debug)]
    struct ThreeSlotWrapper {
        a: Arc<ResidentWork>,
        b: Arc<ResidentWork>,
        prefill_to_a: bool,
        decode: Relay,
        reverse: bool,
    }

    impl Lifecycle for ThreeSlotWrapper {
        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            match side {
                Side::Single => {
                    self.a
                        .on_dispatched(lease, target, side, since_decision_micros);
                }
                Side::Prefill => {
                    let dst = if self.prefill_to_a { &self.a } else { &self.b };
                    dst.on_dispatched(lease, target, side, since_decision_micros);
                }
                Side::Decode => {
                    self.decode
                        .on_dispatched(lease, target, side, since_decision_micros);
                }
                Side::Encode => {}
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            let dispatched = EventSet::of([EventKind::Dispatched]);
            let prefill: &dyn Lifecycle = if self.prefill_to_a {
                self.a.as_ref()
            } else {
                self.b.as_ref()
            };
            let slots: [(usize, &dyn Lifecycle); 3] =
                [(0, self.a.as_ref()), (1, prefill), (2, &self.decode)];
            let order: [usize; 3] = if self.reverse { [2, 1, 0] } else { [0, 1, 2] };
            for idx in order {
                let (slot, child) = slots[idx];
                to.slot(slot, child, dispatched);
            }
        }
    }

    impl Scorer for ThreeSlotWrapper {
        fn name(&self) -> &'static str {
            "three-slot-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.a.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.a.needs()
        }
    }

    let mode = Arc::new(AtomicU32::new(0));
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("three-slot-wrapper", {
            let mode = Arc::clone(&mode);
            move |_| {
                let a = Arc::new(ResidentWork::new(1_000));
                let b = Arc::new(ResidentWork::new(1_000));
                let (prefill_to_a, decode_to_a, reverse) = match mode.load(Ordering::Relaxed) {
                    0 => (false, false, false),
                    1 => (false, false, true),
                    2 => (true, false, false),
                    3 => (true, false, true),
                    _ => (false, true, false),
                };
                let decode = Relay {
                    target: if decode_to_a {
                        Arc::clone(&a)
                    } else {
                        Arc::clone(&b)
                    },
                };
                Ok(Box::new(ThreeSlotWrapper {
                    a,
                    b,
                    prefill_to_a,
                    decode,
                    reverse,
                }))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["three-slot-wrapper"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };
    let candidate_of = |pos: u32, id: u64, resident_tokens: u32| -> Candidate {
        Candidate {
            position: pos,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            load_sampled_at_micros: 1_000,
            load: Some(LoadRow {
                running: 1,
                resident_tokens,
                resident_counted: true,
                ..LoadRow::default()
            }),
            ..Candidate::default()
        }
    };
    let candidates = [candidate_of(0, 100, 2_000), candidate_of(1, 101, 4_000)];
    let pool_facts = PoolFacts {
        pool_size: candidates.len() as u32,
        generation: 1,
        ..PoolFacts::default()
    };
    let facts = RequestFacts {
        model: "m",
        seed: 1,
        ..RequestFacts::default()
    };
    let pick_first = |engine: &Engine| -> Option<WorkerId> {
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        decision
            .pick()
            .and_then(|p| p.targets.first().map(|t| t.id))
    };
    let profile_of = |spec: &AppliedSpec| {
        spec.engine()
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let dispatch = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    let target0 = Target {
        id: WorkerId(100),
        ..Target::default()
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &catalog, &[]).expect("gen 1 validates");
    assert_eq!(pick_first(gen1.engine()), Some(WorkerId(100)));
    gen1.engine()
        .on_dispatched(&dispatch, &target0, Side::Prefill, 0);
    gen1.engine()
        .on_dispatched(&dispatch, &target0, Side::Decode, 0);
    assert_eq!(
        pick_first(gen1.engine()),
        Some(WorkerId(100)),
        "gen 1 (A, B, relay->B) sends prefill and decode dispatches to B, leaving scoring A uncredited"
    );

    mode.store(1, Ordering::Relaxed);
    let mut gen1b = AppliedSpec::validate_in(&doc_of(2), &catalog, &[]).expect("gen 1b validates");
    gen1b.keep_from(&gen1);
    assert!(
        Arc::ptr_eq(&profile_of(&gen1b), &profile_of(&gen1)),
        "reversing slot traversal order of unchanged (A, B, relay->B) must keep profile"
    );

    mode.store(2, Ordering::Relaxed);
    let mut gen2 = AppliedSpec::validate_in(&doc_of(3), &catalog, &[]).expect("gen 2 validates");
    gen2.keep_from(&gen1b);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen2), &profile_of(&gen1b)),
        "changing (A, B, relay->B) to (A, A, relay->B) must rebuild profile"
    );
    assert_eq!(pick_first(gen2.engine()), Some(WorkerId(100)));
    gen2.engine()
        .on_dispatched(&dispatch, &target0, Side::Prefill, 0);
    assert_eq!(
        pick_first(gen2.engine()),
        Some(WorkerId(101)),
        "rebuilt gen 2 (A, A, relay->B) must credit scoring instance A on prefill dispatches"
    );

    mode.store(3, Ordering::Relaxed);
    let mut gen2b = AppliedSpec::validate_in(&doc_of(4), &catalog, &[]).expect("gen 2b validates");
    gen2b.keep_from(&gen2);
    assert!(
        Arc::ptr_eq(&profile_of(&gen2b), &profile_of(&gen2)),
        "reversing slot traversal order of unchanged (A, A, relay->B) must keep profile"
    );

    mode.store(0, Ordering::Relaxed);
    let mut gen3 = AppliedSpec::validate_in(&doc_of(5), &catalog, &[]).expect("gen 3 validates");
    gen3.keep_from(&gen2b);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen3), &profile_of(&gen2b)),
        "changing (A, A, relay->B) back to (A, B, relay->B) must rebuild profile"
    );
    gen3.engine()
        .on_dispatched(&dispatch, &target0, Side::Prefill, 0);
    assert_eq!(
        pick_first(gen3.engine()),
        Some(WorkerId(100)),
        "rebuilt gen 3 (A, B, relay->B) must send prefill dispatches back to B"
    );

    mode.store(4, Ordering::Relaxed);
    let mut gen4 = AppliedSpec::validate_in(&doc_of(6), &catalog, &[]).expect("gen 4 validates");
    gen4.keep_from(&gen3);
    assert!(
        !Arc::ptr_eq(&profile_of(&gen4), &profile_of(&gen3)),
        "changing (A, B, relay->B) to (A, B, relay->A) must rebuild profile"
    );
    assert_eq!(pick_first(gen4.engine()), Some(WorkerId(100)));
    gen4.engine()
        .on_dispatched(&dispatch, &target0, Side::Decode, 0);
    assert_eq!(
        pick_first(gen4.engine()),
        Some(WorkerId(101)),
        "rebuilt gen 4 (A, B, relay->A) must credit scoring instance A on decode dispatches"
    );
}
