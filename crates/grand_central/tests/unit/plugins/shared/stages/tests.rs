use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc, Mutex,
};

use super::{BoundPlugin, Fallback, Loaded, PluginFilter, PluginPicker, PluginScorer, Stage};
use crate::{
    document::spec::{Needs, PolicySpec},
    engine::{
        decision::{Decision, Pick, Target, Targets},
        framework::{DecisionScope, Engine, Picker, Scorer, TieBand},
        view::{Candidate, Health, LoadRow, Phase, PoolFacts, RequestFacts, WorkerId},
    },
    plugins::shared::config::Failure,
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    tracking::lease::{
        EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal,
        TransportClass,
    },
};

/// A plugin that declares nothing and can answer scores alone.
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

/// A bound plugin that answers no stage, counts the events it is told,
/// by kind, and lists the stages its adapters say they bind it as.
#[derive(Debug, Default)]
struct Told {
    observes: EventSet,
    observer_taken: AtomicBool,
    told: [AtomicU32; 6],
    bound: Mutex<Vec<Stage>>,
}

impl Told {
    fn listing(observes: EventSet) -> Arc<Self> {
        Arc::new(Self {
            observes,
            ..Self::default()
        })
    }

    /// The place of `kind` in [`EventKind::ALL`].
    fn at(kind: EventKind) -> usize {
        let at = EventKind::ALL.iter().position(|known| *known == kind);
        at.expect("a kind of the six")
    }

    fn note(&self, kind: EventKind) {
        self.told[Self::at(kind)].fetch_add(1, Ordering::Relaxed);
    }

    /// How often each kind was told, in the order of [`EventKind::ALL`].
    fn told(&self) -> [u32; 6] {
        std::array::from_fn(|at| self.told[at].load(Ordering::Relaxed))
    }

    /// How often a signal was told, where no other kind was.
    fn signals(&self) -> u32 {
        let (told, at) = (self.told(), Self::at(EventKind::Signal));
        assert_eq!(told.iter().sum::<u32>(), told[at], "signals alone");
        told[at]
    }

    /// The stages its adapters said they bind it as, in the order said.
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
        "told"
    }

    fn failure(&self) -> Failure {
        Failure::Open
    }

    fn needs(&self) -> Needs {
        Needs::default()
    }

    fn observes(&self) -> EventSet {
        self.observes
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

/// A fallback scorer whose state the lifecycle's calls keep: it counts
/// them.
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

/// A fallback's record: whether it says it keeps reports, which a case
/// may turn, and how often it was asked; the load reports and the other
/// signals it was told, each counted; how many signals its stage's
/// plugin had heard by each; and the rank of each load report. A record
/// that fails has that answer panic.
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
    /// The record of a fallback that says `keeps`.
    fn keeping(keeps: bool) -> Arc<Self> {
        let keeps = AtomicBool::new(keeps);
        Arc::new(Self {
            keeps,
            ..Self::default()
        })
    }

    /// The fallback says `keeps` from here on.
    fn turn(&self, keeps: bool) {
        self.keeps.store(keeps, Ordering::Relaxed);
    }

    /// How often the fallback was asked whether it keeps reports.
    fn asked(&self) -> u32 {
        self.asked.load(Ordering::Relaxed)
    }

    /// The load reports told, then the other signals.
    fn told(&self) -> (u32, u32) {
        let read = |count: &AtomicU32| count.load(Ordering::Relaxed);
        (read(&self.loads), read(&self.others))
    }

    /// How many signals the stage's plugin had heard by each signal the
    /// fallback was told, in the order told.
    fn behind(&self) -> Vec<u32> {
        self.behind.lock().expect("the record").clone()
    }

    /// The rank of each load report the fallback was told, in the order
    /// told.
    fn ranks(&self) -> Vec<u16> {
        self.ranks.lock().expect("the record").clone()
    }
}

/// A fallback stage, a scorer or a picker, that counts the signals it is
/// told, notes what its stage's plugin had heard by each and the rank of
/// each load report, and says it keeps reports as its record does.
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

/// A plugin's stage beside its plugin, whose row lists signals, and
/// beside its fallback's record.
type Staged = (Box<dyn Lifecycle>, Arc<Told>, Arc<Signals>);

/// The kind of a plugin's stage, as a failed assert names it.
fn role(as_picker: bool) -> &'static str {
    if as_picker {
        "a picker"
    } else {
        "a scorer"
    }
}

/// A plugin's picker over `fallback`, or its scorer.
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

/// A plugin's scorer and a plugin's picker, each over a fallback of its
/// own by `keeps`: one that keeps reports, one that keeps none, or no
/// fallback at all. Each has a plugin of its own. A stage forwards for
/// its plugin where `forwards` says so: where not, the lifecycle is
/// claimed ahead of it, as an adapter made earlier through the plugin's
/// binder claims it.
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

/// What the factories of one catalog made, in the order made: each
/// plugin beside what its stage's fallback was told.
type Made = Arc<Mutex<Vec<(Arc<Told>, Arc<Signals>)>>>;

/// An engine of one profile whose scorer is a plugin's stage, or whose
/// picker is one, over a fallback that keeps reports or keeps none. The
/// plugin's row lists signals. The registry asks a factory for a stage to
/// read its name, and a build asks it again: each call makes a plugin and
/// a fallback of their own, and the engine's are among them.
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

/// The signals the plugins of `made` heard, summed: a stage the engine
/// does not hold is told nothing.
fn plugins_heard(made: &Made) -> u32 {
    let made = made.lock().expect("the log");
    made.iter().map(|(plugin, _)| plugin.signals()).sum()
}

/// The load reports and the other signals the fallbacks of `made` were
/// told, each summed.
fn fallbacks_told(made: &Made) -> (u32, u32) {
    let made = made.lock().expect("the log");
    let told = made.iter().map(|(_, signals)| signals.told());
    told.fold((0, 0), |(loads, others), (load, other)| {
        (loads + load, others + other)
    })
}

/// Every lifecycle call once, in the order of [`EventKind::ALL`].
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

/// A host names a decision's rows in the affinity column's place only
/// for a profile whose every stage answers row by row, and a plugin's
/// stage does not. A profile that holds one, as a filter or as a scorer
/// beside the affinity stage, is named no rows: its plugin reads the
/// column whole. A profile of row-wise stages that reads the column and
/// takes no sample is named every holder.
#[test]
fn a_profile_that_holds_a_plugins_stage_is_named_no_rows() {
    // The sample of the profile that decides, and the cap a host names
    // its rows under.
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
    // A catalog holds a name once, whatever the stage's kind: one a
    // shape.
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

/// A plugin's rule is its own, and its stage of each kind says
/// nothing of what it may refuse by: the trait's own answer stands,
/// that it may refuse by a report of leases, and the host of its
/// decision applies what its gateways reported first.
#[test]
fn a_plugins_stage_of_each_kind_is_taken_as_one_that_may_refuse_by_reports() {
    use crate::engine::framework::Filter;

    assert!(PluginFilter::new(Arc::new(Quiet::default()), None).refuses_by_reports());
    assert!(PluginScorer::new(Arc::new(Quiet::default()), None).refuses_by_reports());
    assert!(PluginPicker::new(Arc::new(Quiet::default()), None).refuses_by_reports());
}

/// A plugin's scorer says nothing of a gate of its own: the trait's own
/// answer stands, that it weighs no load against affinity. So a guest
/// lifts the overload veto for no profile, whatever it is fed: its
/// adapter answers no behind a fallback that reads the affinity column
/// and says the word of itself too.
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
}

/// The scorer's adapter returns the band its plugin answered, and its
/// fallback's band where it takes the fallback.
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

/// The forwarding adapter hands the plugin the kinds its row lists and
/// no other, each once: none for a row that lists nothing, every kind
/// for one that lists them all, and each kind alone its own call.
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

/// An issue whose pick names no worker for its first target is forwarded
/// to no plugin, by a scorer's adapter or a picker's. A controller lends
/// such a pick with one issue alone: that of a pair's decode side it
/// restored under a prefill that had ended. A pick that names its first
/// target is forwarded, and so is the dispatch of either.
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

/// Of the scorers and pickers made through one binder one forwards, the
/// first made, and every scorer and picker of a plugin that hears says it
/// needs the lifecycle's calls, the forwarding one or not. A plugin that
/// hears nothing leaves that word to its fallback.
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

/// A fallback is told every event, whatever the plugin's row lists.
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

/// A plugin outlives the stage that forwards to it, and that stage
/// answers the part that forwards as what hears on
/// ([`Lifecycle::lasting_part`]). Told every event, the part hands the plugin
/// each kind its row lists and the stage's fallback none. A stage that
/// forwards nothing answers no part: the second made through the binder,
/// and one whose plugin's row lists nothing.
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

/// A document that names a hearing plugin's scorer is built by every
/// host, one whose leases are on file among them: each makes the calls,
/// and the engine built says it needs them. One whose plugin hears
/// nothing needs none.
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

/// A loaded plugin as a catalog takes it, over [`Told`]: each place of a
/// build binds the one plugin.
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

/// A catalog keeps each plugin its host hands it for an operator's read
/// of it, and the stock catalog holds none. The read tries this crate's
/// kinds: a plugin of another kind, as the double of these cases is, is
/// shown by its name with nothing read, and the controller's snapshot
/// tells it by that name alone.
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

/// A plugin that a document names in its `plugins` block meets the checks
/// that a host's own adapter meets. Every host builds a hearing plugin's
/// scorer, one whose leases are on file among them, and the engine built
/// says it needs the lifecycle's calls. One whose plugin hears nothing
/// needs none. A shadow profile may name a plugin, under a binding of one
/// profile and on a side of a pair: that side's phase then says its rows
/// are shown.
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

    // The plugin's profile as the shadow of another, under a binding of
    // one profile and then on a side of a pair.
    let shadowed = |binding: &str| {
        let profiles = r#"{"live":{"pick":"best"},"p":{"score":["told"],"pick":"best"}}"#;
        let document = format!(
            r#"{{"apiVersion":"smg.policy/v1","plugins":{{"told":{{}}}},"profiles":{profiles},"bindings":[{binding}]}}"#
        );
        read(&document).validate_in(&catalog_of(EventSet::NONE), &[])
    };
    let single = shadowed(r#"{"profile":"live","shadow":"p"}"#);
    assert!(single.is_ok(), "{:?}", single.err());
    let side = shadowed(
        r#"{"plan":"pd-pair","profile":{"prefill":"live","decode":"live"},
            "shadow":{"decode":"p"}}"#,
    );
    let side = side.expect("a side's shadow may name a plugin");
    // The plugin is shown the decodes: a host writes that side's rows.
    let shown = [Phase::Prefill, Phase::Decode].map(|phase| side.reads_for("m", phase).1);
    assert_eq!(shown, [false, true]);
}

/// A plugin's scorer and a plugin's picker answer whether they keep
/// reports as their fallback does, and no where they have none, whether
/// or not the stage forwards for its plugin, and whatever the plugin's
/// row lists. The engine lists a profile's stage by that answer. So an
/// engine whose plugin's stage stands over a fallback that keeps reports
/// keeps them, and a report told to its keepers reaches that fallback and
/// not the plugin, though the plugin's row lists signals.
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
        // A plugin whose row lists no event, and one whose row lists
        // events and no signal: its stage asks its fallback once and keeps
        // reports for it all the same, and a report told to it is the
        // fallback's. The stage asks no more where it is told the report.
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
        // The engine over worker lists tells its keepers a report.
        #[cfg(feature = "in-process")]
        {
            engine.tell_loads(|tell| tell(&report));
            assert_eq!(fallbacks_told(&made), (1, 0), "{}", role(as_picker));
            assert_eq!(plugins_heard(&made), 0, "{}", role(as_picker));
        }
    }
}

/// A plugin whose row lists signals hears each signal the stage that
/// forwards for it is told, but one: a load report told to a stage whose
/// fallback keeps reports is the fallback's alone, of whichever rank. The
/// fallback hears every signal, each behind the plugin's call where the
/// stage makes one, and each report under its own rank. A stage that
/// forwards nothing tells its fallback the same four. Under an engine
/// whose one plugin's stage stands over such a fallback, a host that
/// tells every stage a load report through the engine's own call reaches
/// that fallback, and not the plugin.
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
            // What the plugin had heard by each of the fallback's four.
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

/// A plugin's stage whose fallback keeps no report hands on a load report
/// of either rank as it hands on any signal, and so does one with no
/// fallback: to its plugin where its row lists signals and the stage
/// forwards for it, ahead of its fallback, and to its fallback alone
/// where it forwards nothing. Under an engine whose one plugin's stage
/// stands over such a fallback and forwards signals for its plugin, a
/// host that tells every stage a load report through the engine's own
/// call reaches the plugin.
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
                // What its fallback was told, what the plugin had heard
                // by each, and each report's rank: nothing with no
                // fallback.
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

/// A plugin's stage reads its fallback's answer once, where the stage is
/// made, and asks it no more. A fallback whose answer turns later is
/// listed by its first answer. A load report told to its stage reaches
/// the fallback either way, and the plugin, where its stage forwards
/// signals for it, by that first answer alone. So a report told to an
/// engine's keepers reaches no plugin, whatever its fallback says by
/// then.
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
            // The engine over worker lists tells its keepers a report.
            #[cfg(feature = "in-process")]
            {
                engine.tell_loads(|tell| tell(&report));
                assert_eq!(plugins_heard(&made), 0, "{}", role(as_picker));
                assert_eq!(fallbacks_told(&made), (u32::from(first), 0));
            }
            // Each stage a factory made asked its fallback once.
            let made = made.lock().expect("the log");
            let once = made.iter().all(|(_, fallback)| fallback.asked() == 1);
            assert!(once, "{}", role(as_picker));
        }
    }
}

/// A plugin's scorer and its picker each ask their fallback ahead of what
/// they tell the plugin where they are made. So a fallback whose answer
/// panics has its plugin told no stage and leaves the lifecycle unclaimed:
/// the stage made next through the binder, of the other kind, says its
/// stage and forwards. A plain registration under a free name runs its
/// factory for the name check, so the panic passes through it too, and
/// the name stays free.
#[test]
fn a_fallback_whose_answer_panics_leaves_the_lifecycle_unclaimed() {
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
    // A scorer's factory whose fallback's answer panics, or answers.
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
