use std::{cell::RefCell, collections::BTreeSet, sync::Arc, thread, time::Duration};

use kv_index::{request_prefix_hashes, ChainBlockMap, ChainIndex, ContentHash, StoredBlock};
use parking_lot::Mutex;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::state::{one_rank_load, TestFeed},
    test_support::no_health_check,
    worker::{ConnectionMode, WorkerLoadResponse, WorkerSpec, WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, Assignment, PolicySpec, Recovery, RulePlaced},
    engine::{
        decision::{Pair, Pick, PlacedBy, Target, Targets},
        decision_engine::{Decides, DecisionEngine, HeldDecode, RequestMaker},
        demands::DemandFacts,
        framework::{Filter, Picker, TieBand},
        in_process::{lists::PublishedList, LendsLists, WorkerLists},
        prompt_hashes::{HashSeeds, PromptHashes},
        records::worker_id,
        sticky_sessions::{Claim, DecodeVerdict, SessionRule, SessionVerdict},
        view::{FixedFacts, Identity, WireModes},
    },
    policies::consistent_hashing::tests::InOrder,
    stages::{Best, HasCapacity, StageRegistry},
    store::GatewayId,
    tracking::{
        lease::{Dispatch, EventKind, EventSet, Outcome, ReleaseReason, Said, TransportClass},
        DecisionGuard,
    },
};

mod canary;
mod drawn;
mod side_shadows;
mod vetoed;

mod affinity;
mod binding_rest;
mod by_request;
mod decode_again;
mod kept_rows;
mod labels;
mod leases;
mod open_sides;
mod selection;
mod trees;

const MODEL: &str = "model-a";

/// One word a stage heard of a lease: what was said, the side, the
/// worker the lease books, the index it names, its session, its issue
/// instant, and the worker the word names beside the lease (the pick's
/// first target at an issue, the target at a dispatch, the worker that
/// served at a completion).
type Word = (&'static str, Side, u64, u8, Session, u64, u64);

thread_local! {
    /// The prompt size each word a stage heard on this thread stated,
    /// beside the word and its side.
    static SIZES: RefCell<Vec<(&'static str, Side, u32)>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// The side of each word a stage heard on this thread, and what
    /// its lease stated of its request's text: its characters, its
    /// bytes and the size made of them ([`Lease::prompt_size`]).
    static LENGTHS: RefCell<Vec<(Side, [u32; 3])>> = const { RefCell::new(Vec::new()) };
}

/// A picker that picks as [`Best`] and keeps every word it hears.
#[derive(Debug)]
struct Hears(Arc<Mutex<Vec<Word>>>);

impl Hears {
    fn heard(&self, word: &'static str, lease: &Lease, named: u64) {
        self.0.lock().push((
            word,
            lease.side,
            lease.booked.0,
            lease.target_index,
            lease.session,
            lease.issued_micros,
            named,
        ));
        SIZES.with_borrow_mut(|sizes| sizes.push((word, lease.side, lease.tokens)));
        let stated = [lease.chars, lease.bytes, lease.prompt_size()];
        LENGTHS.with_borrow_mut(|lengths| lengths.push((lease.side, stated)));
    }
}

impl Lifecycle for Hears {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        let first = decision.pick().and_then(|pick| pick.targets.first());
        self.heard("issued", lease, first.map_or(0, |first| first.id.0));
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        self.heard("dispatched", lease, target.id.0);
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        self.heard("completed", lease, outcome.served.0);
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.heard("released", lease, 0);
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        rows: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Best.pick(facts, rows, kept, scores, band, out);
    }
}

/// The stock pair document over round robin on both sides, its decode
/// side picking through a stage that keeps what it hears: the document
/// as applied, and the words.
fn hearing() -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    hearing_with(None)
}

/// A picker of a case's own: its name in the catalog and the stage it
/// makes.
type OwnPicker = (&'static str, fn() -> Box<dyn Picker>);

/// [`hearing`], its prefill side picking through `prefill` where a case
/// names one, which is added to the catalog.
fn hearing_with(prefill: Option<OwnPicker>) -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    hearing_under(3, prefill)
}

/// [`hearing_with`] under the generation `number`.
fn hearing_under(number: u64, prefill: Option<OwnPicker>) -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("hears", move || Box::new(Hears(Arc::clone(&kept))))
        .expect("a free picker name");
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    document.generation = number;
    let decode = document.profiles.get_mut("decode");
    decode.expect("the decode profile").pick = "hears".into();
    if let Some((name, stage)) = prefill {
        catalog.picker(name, stage).expect("a free picker name");
        let side = document.profiles.get_mut("prefill");
        side.expect("the prefill profile").pick = name.into();
    }
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    (spec.expect("a valid document"), heard)
}

/// The host's admission as two tests of a place: the prefills', then
/// the decodes'.
#[derive(Debug)]
struct Gates(fn(usize) -> bool, fn(usize) -> bool);

impl PairAdmission for Gates {
    fn has_capacity(&self, prefill: usize) -> bool {
        (self.0)(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        (self.1)(decode)
    }
}

/// Every prefill has capacity and every decode a room.
const OPEN: Gates = Gates(|_| true, |_| true);

/// A ready record of `role` at `position` of its list.
fn row(position: u32, id: u64, role: Role) -> Candidate {
    Candidate::ready(position, WorkerId(id), role)
}

/// Prefills 1.., and decodes 101.., each in its list's order.
fn lists(prefills: u64, decodes: u64) -> (Vec<Candidate>, Vec<Candidate>) {
    let prefills = (0..prefills).map(|at| row(at as u32, at + 1, Role::Prefill));
    let decodes = (0..decodes).map(|at| row(at as u32, at + 101, Role::Decode));
    (prefills.collect(), decodes.collect())
}

fn facts() -> RequestFacts<'static> {
    RequestFacts {
        model: MODEL,
        phase: Phase::Prefill,
        prompt_tokens: 40,
        now_micros: 7_000,
        seed: 11,
        ..RequestFacts::default()
    }
}

/// A session key, so each side's session is one a case can tell.
fn keyed() -> RequestFacts<'static> {
    RequestFacts {
        session_key: Identity {
            hash: 77,
            plain: None,
        },
        ..facts()
    }
}

fn pool(rows: &[Candidate]) -> PoolFacts<'static> {
    PoolFacts {
        pool_size: rows.len() as u32,
        generation: 3,
        ..PoolFacts::default()
    }
}

fn pools<'a>(
    prefills: &'a [Candidate],
    decodes: &'a [Candidate],
    classes: &'a PartnerClasses,
) -> PairPools<'a> {
    PairPools {
        table: classes.table(),
        ..PairPools::of(prefills, decodes)
    }
}

/// The pair `decision` picks first: its prefill and its decode.
fn picked(decision: &Decision) -> (u64, u64) {
    let pick = decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    (first.id.0, first.pair.expect("a pair").decode_id.0)
}

/// Every worker pairs with every worker.
fn every(prefills: usize, decodes: u32) -> PartnerClasses {
    let all: Vec<u32> = (0..decodes).collect();
    PartnerClasses::number(decodes as usize, (0..prefills).map(|_| all.as_slice()))
}

/// What a host states beside one side's list where it holds the side
/// to `places` and no veto of its own stands on a place.
fn unvetoed(places: Option<&[u32]>) -> Beside<'_> {
    Beside {
        places,
        stalled: &[],
        held: &[],
        unmet: None,
    }
}

/// A pair's first decision over the two lists' records, each side as a
/// host states it beside its list. Each side's own constraints are
/// stated ahead of the decision where either side states a place or a
/// mask, as the pass states them, and the decision reads them
/// ([`decide_records`]). The decision's room is made here, and a road
/// that left it unwritten fails the case.
fn decide_stated(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    (cx, [prefills, decodes]): (&Constraints<'_>, [Beside<'_>; 2]),
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    scratch: &mut Scratch,
) -> Decision {
    let stated = !(prefills.states_nothing() && decodes.states_nothing());
    let own = stated.then(|| [prefills.of(cx), decodes.of(cx)]);
    let sides = match &own {
        Some([prefills, decodes]) => [prefills, decodes],
        None => [cx, cx],
    };
    let unmet = [prefills.unmet, decodes.unmet];
    let mut decision = undecided();
    decide_records(
        engine,
        facts,
        (cx, sides),
        unmet,
        pool,
        pools,
        scratch,
        &mut decision,
    );
    assert!(written(&decision), "{UNWRITTEN_ROOM}");
    decision
}

/// The decode asked again over the two lists' records, the decodes as a
/// host states them beside their list. Their own constraints are stated
/// ahead of the call where they state a place or a mask, as the pass
/// states them, and the call reads them ([`decide_decode_records`]).
fn decode_stated(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    (cx, decodes): (&Constraints<'_>, Beside<'_>),
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    held: Held<'_>,
    scratch: &mut Scratch,
) -> Decision {
    let own = (!decodes.states_nothing()).then(|| decodes.of(cx));
    let side = (cx, own.as_ref().unwrap_or(cx), decodes.unmet);
    decide_decode_records(engine, facts, side, pool, pools, held, scratch)
}

/// The pair decided now over the two lists' records.
fn decide_over(
    spec: &AppliedSpec,
    facts: &RequestFacts<'_>,
    prefills: &[Candidate],
    decodes: &[Candidate],
    classes: &PartnerClasses,
) -> Decision {
    let free = Constraints::default();
    decide_stated(
        spec.engine(),
        facts,
        (&free, [unvetoed(None); 2]),
        &pool(prefills),
        pools(prefills, decodes, classes),
        &mut Scratch::default(),
    )
}

/// One prefill and its decodes, the pick over them, and the words the
/// document's stages hear.
struct Decided {
    spec: AppliedSpec,
    heard: Arc<Mutex<Vec<Word>>>,
    decision: Decision,
}

impl Decided {
    /// The words heard since the last call.
    fn words(&self) -> Vec<Word> {
        std::mem::take(&mut *self.heard.lock())
    }
}

/// A pair decided over one prefill (worker 1) and `decodes` decodes
/// (workers 101..), every pair open.
fn decided(decodes: u64) -> Decided {
    let (spec, heard) = hearing();
    let (mut prefills, mut rows) = lists(1, decodes);
    let classes = every(1, decodes as u32);
    stamp(&mut prefills, &mut rows, &classes, &OPEN);
    let decision = decide_over(&spec, &facts(), &prefills, &rows, &classes);
    Decided {
        spec,
        heard,
        decision,
    }
}

/// A ready worker of `worker_type` at `url`.
fn worker(url: String, worker_type: WorkerType) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type,
        ..WorkerSpec::new(url)
    })
    .health_config(no_health_check())
    .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// A held target that names its prefill alone: no decode of a first
/// decision is handed with it.
fn prefill_alone(prefill: WorkerId) -> Target {
    Target {
        id: prefill,
        ..Target::default()
    }
}

/// A host's two lists of ready workers as it publishes them, each with
/// its cell, under the engine of the stock pair document.
struct Host {
    engine: InProcess,
    heard: Arc<Mutex<Vec<Word>>>,
    prefills: Arc<[Arc<dyn Worker>]>,
    decodes: Arc<[Arc<dyn Worker>]>,
    lists: [PublishedList; 2],
    /// The instant the host stamps its decisions with, where a case
    /// states one; the clock's own at each decision where it states none.
    stamped: Mutex<Option<Instant>>,
}

/// A pair's request stated ahead, with the lists its host hands for it
/// and its snapshot of the workers' reports, where it lends one.
struct Asks<'a>(Request<'a>, PairLists<'a>, Option<Arc<LoadSnapshot>>);

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.2.as_ref()
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Pair(self.1)
    }
}

impl Host {
    fn of(prefills: usize, decodes: usize) -> Self {
        Self::under(hearing(), prefills, decodes)
    }

    /// [`Self::of`] under the document `spec`, with the words its
    /// stages keep.
    fn under(
        (spec, heard): (AppliedSpec, Arc<Mutex<Vec<Word>>>),
        prefills: usize,
        decodes: usize,
    ) -> Self {
        let side = |name: &str, worker_type, count| -> Arc<[Arc<dyn Worker>]> {
            let url = |at: usize| format!("grpc://{name}-{at}:9000");
            (0..count).map(|at| worker(url(at), worker_type)).collect()
        };
        let prefills = side("prefill", WorkerType::Prefill, prefills);
        let decodes = side("decode", WorkerType::Decode, decodes);
        Self::over((spec, heard), prefills, decodes)
    }

    /// [`Self::under`] over the two lists as their host built them.
    fn over(
        (spec, heard): (AppliedSpec, Arc<Mutex<Vec<Word>>>),
        prefills: Arc<[Arc<dyn Worker>]>,
        decodes: Arc<[Arc<dyn Worker>]>,
    ) -> Self {
        let engine = InProcess::new(spec);
        let lists = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
        Self {
            engine,
            heard,
            prefills,
            decodes,
            lists,
            stamped: Mutex::new(None),
        }
    }

    /// [`Self::of`] under a document whose profiles list no filter: a
    /// valid document that weighs no worker's health.
    fn unfiltered(prefills: usize, decodes: usize) -> Self {
        let mut host = Self::of(prefills, decodes);
        let mut document =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
        document.generation = 3;
        for profile in document.profiles.values_mut() {
            profile.filter.clear();
        }
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        // The lists stand: each cell makes the new engine's value at
        // its first ask.
        host.engine = InProcess::new(spec);
        host
    }

    /// The host's keyed request for a pair over its lists, every pair
    /// open, its decode sent `later` or with its prefill.
    fn asks<'a>(&'a self, classes: &'a PartnerClasses, later: bool) -> Asks<'a> {
        let [prefill, decode] = &self.lists;
        let lists = PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes,
            admission: &OPEN,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let constraints = Constraints {
            decode_later: later,
            ..Constraints::default()
        };
        let request = Request {
            id: b"",
            facts: keyed(),
            constraints,
        };
        Asks(request, lists, None)
    }

    /// What the stages heard since the last call: each word, its side
    /// and the worker its lease books.
    fn words(&self) -> Vec<(&'static str, Side, WorkerId, u64)> {
        let heard = std::mem::take(&mut *self.heard.lock());
        let word = |word: Word| (word.0, word.1, WorkerId(word.2), word.5);
        heard.into_iter().map(word).collect()
    }

    /// One decision over the lists as they stand now, every pair open,
    /// drawing by `seed`: the pair's first, or the decode's again
    /// behind the `held` prefill, with no decode handed.
    fn decide(&self, admission: &dyn PairAdmission, seed: u64, held: Option<WorkerId>) -> Decision {
        let held = held.map(prefill_alone);
        self.decide_held(admission, seed, held.as_ref())
    }

    /// [`Self::decide`] behind the `held` target: its prefill, and the
    /// decode it names.
    fn decide_held(
        &self,
        admission: &dyn PairAdmission,
        seed: u64,
        held: Option<&Target>,
    ) -> Decision {
        self.decide_excluding(admission, seed, held, &[])
    }

    /// [`Self::decide_held`] for a request whose host names `excluded`,
    /// the workers it just failed to reach.
    fn decide_excluding(
        &self,
        admission: &dyn PairAdmission,
        seed: u64,
        held: Option<&Target>,
        excluded: &[WorkerId],
    ) -> Decision {
        let constraints = Constraints {
            excluded,
            ..Constraints::default()
        };
        self.decide_among(admission, seed, held, constraints, [None, None])
    }

    /// [`Self::decide_held`] for a request that states `constraints`
    /// and that its host holds to `places`: those of the prefill list
    /// and those of the decode list it may take.
    fn decide_among(
        &self,
        admission: &dyn PairAdmission,
        seed: u64,
        held: Option<&Target>,
        constraints: Constraints<'_>,
        places: [Option<&[u32]>; 2],
    ) -> Decision {
        let unmasked = [[&[][..]; 2]; 2];
        self.decide_vetoed(admission, (seed, held), constraints, places, unmasked)
    }

    /// [`Self::decide_among`] for a host whose standing vetoes mask
    /// `vetoes`: for the prefill list and then for the decode list,
    /// the places masked and those of them a hold stands on.
    fn decide_vetoed(
        &self,
        admission: &dyn PairAdmission,
        (seed, held): (u64, Option<&Target>),
        constraints: Constraints<'_>,
        places: [Option<&[u32]>; 2],
        vetoes: [[&[u32]; 2]; 2],
    ) -> Decision {
        let stated = RequestFacts { seed, ..facts() };
        self.decide_stated(admission, (stated, held), constraints, places, vetoes)
    }

    /// [`Self::decide_vetoed`] for a request that states `stated` whole:
    /// a retry names there the workers it tried.
    fn decide_stated(
        &self,
        admission: &dyn PairAdmission,
        (stated, held): (RequestFacts<'_>, Option<&Target>),
        constraints: Constraints<'_>,
        places: [Option<&[u32]>; 2],
        vetoes: [[&[u32]; 2]; 2],
    ) -> Decision {
        let [prefill, decode] = &self.lists;
        let classes = every(self.prefills.len(), self.decodes.len() as u32);
        let [[prefill_stalled, prefill_held], [decode_stalled, decode_held]] = vetoes;
        let lists = PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes: &classes,
            admission,
            prefill_places: places[0],
            decode_places: places[1],
            prefill_stalled,
            prefill_held,
            decode_stalled,
            decode_held,
        };
        let mut request = Request {
            id: b"",
            facts: stated,
            constraints,
        };
        let now = (*self.stamped.lock()).unwrap_or_else(Instant::now);
        let engine = &self.engine;
        let decision = lists.decide(engine, None, now, &mut request, held);
        assert_eq!(request.facts.now_micros, engine.clock().micros(now));
        decision
    }

    /// The places of the pair `decision` picks first, in the prefill
    /// list and in the decode list. Each names its worker's own id.
    fn picked(&self, decision: &Decision) -> (usize, usize) {
        let pick = decision.pick().expect("a pick");
        let first = pick.targets.first().expect("a target");
        let pair = first.pair.expect("a pair");
        let (prefill, decode) = (first.position as usize, pair.decode_position as usize);
        assert_eq!(worker_id(self.prefills[prefill].as_ref()), first.id);
        assert_eq!(worker_id(self.decodes[decode].as_ref()), pair.decode_id);
        (prefill, decode)
    }

    /// [`Self::asks`] drawing by `seed`, with the snapshot of the
    /// workers' reports its host lends for the call.
    fn asks_by<'a>(
        &'a self,
        classes: &'a PartnerClasses,
        (seed, later): (u64, bool),
        loads: Option<Arc<LoadSnapshot>>,
    ) -> Asks<'a> {
        let mut stated = self.asks(classes, later);
        stated.0.facts = RequestFacts { seed, ..facts() };
        stated.2 = loads;
        stated
    }

    /// The places of the pair `stated` is first decided to, by the
    /// engine's entry for a whole decision.
    fn first(&self, stated: &Asks<'_>) -> (usize, usize) {
        let decided = self
            .engine
            .decide_under(GatewayId::LOCAL, stated, Instant::now());
        let (outcome, _) = decided
            .expect("an answer")
            .whole()
            .expect("a whole decision");
        self.picked(&outcome.decision)
    }
}

/// [`Host::of`] whose host says what each worker states for a request's
/// demands: `stated` answers for a side, the prefills' `0`, and a place
/// of that side's list.
fn stating(prefills: usize, decodes: usize, stated: impl Fn(usize, usize) -> FixedFacts) -> Host {
    let mut host = Host::of(prefills, decodes);
    let said = |side: usize, list: &Arc<[Arc<dyn Worker>]>| {
        let mut places = 0..;
        PublishedList::with_facts(Arc::clone(list), |_| {
            stated(side, places.next().expect("a place"))
        })
    };
    host.lists = [said(0, &host.prefills), said(1, &host.decodes)];
    host
}

/// A pair's constraints that state `demands` and nothing else.
fn demanding(demands: Demands) -> Constraints<'static> {
    Constraints {
        demands,
        ..Constraints::default()
    }
}

/// What a decision that sheds is shed for, and under which stage.
fn shed_of(decision: &Decision) -> (ShedReason, &'static str) {
    match decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("not shed: {other:?}"),
    }
}

/// The side a decision that sheds names.
fn side_of(decision: &Decision) -> Option<PairSide> {
    match decision {
        Decision::Shed(shed) => shed.side,
        other => panic!("not shed: {other:?}"),
    }
}

/// The stock presets of a pair as a document in force, round robin for
/// its prefills and `decode` for its decodes, with the list its stages'
/// words would be kept in.
fn presets(decode: &str) -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let document = PolicySpec::pair_presets("round_robin", decode);
    let mut document = document.expect("the pair presets");
    document.generation = 3;
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    (spec, Arc::default())
}

/// The first target a decision names.
fn first_target(decision: &Decision) -> Target {
    let first = decision.pick().and_then(|pick| pick.targets.first());
    *first.expect("a target")
}

fn dispatched(side: Side, index: u8) -> Said {
    let dispatch = Dispatch {
        target_index: index,
        side,
        since_decision_micros: 12,
    };
    Said::Dispatched(dispatch, Instant::now())
}

fn outcome(side: Side, served: WorkerId) -> Outcome {
    Outcome {
        side,
        served,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

/// The pick's target at `index`.
fn target_at(decision: &Decision, index: usize) -> Target {
    let pick = decision.pick().expect("a pick");
    *pick.targets.as_slice().get(index).expect("a target")
}

/// A pair's first pick issued as a first decision issues it
/// ([`first_sides`], [`tell_first`]), with no engine above the stages
/// and so no catch.
fn issue(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    id: LeaseId,
    later: bool,
) -> Option<(Lease, Session)> {
    let (lease, decode, session) = first_sides(facts, decision, id)?;
    let told = first_told(decision, later);
    tell_first(engine, &lease, &decode, decision, told);
    Some((lease, session))
}

/// The whole decision the leasing entry answers a host's request.
fn leased(host: &Host, maker: &impl LendsLists, now: Instant) -> DecideOutcome {
    let decided = host.engine.decide_under(GatewayId::LOCAL, maker, now);
    decided.expect("an answer").whole().expect("no place").0
}

/// The targets a decision names, in their order: none for a shed.
fn named(decision: &Decision) -> &[Target] {
    decision.pick().map_or(&[], |pick| pick.targets.as_slice())
}

/// What a decision that picks nothing is shed for, and under which
/// stage's name.
fn shed_for(decision: &Decision) -> (ShedReason, &'static str) {
    match decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("not shed: {other:?}"),
    }
}

/// The reports of four prefills and four decodes: every worker of a side
/// waits on a long queue but the one at the place named for its side.
fn reports(prefill: usize, decode: usize) -> Vec<(String, WorkerLoadResponse)> {
    let side = |side: &'static str, idle: usize| {
        (0..4).map(move |at| {
            let queued = if at == idle { 0 } else { 90_000 };
            let url = format!("grpc://{side}-{at}:9000");
            (url, one_rank_load(queued, 0.1, 1_000.0))
        })
    };
    let both = side("prefill", prefill).chain(side("decode", decode));
    both.collect()
}

/// A snapshot of those reports, as a request gives one.
fn queues(prefill: usize, decode: usize) -> Arc<LoadSnapshot> {
    LoadSnapshot::from_loads_for_test(reports(prefill, decode))
}

/// One side's list engine after engine, one engine a number of
/// `shape`: that many ranks of one data-parallel engine in their
/// order, or a worker that registered no rank for a `1`. Beside it,
/// each worker's engine by its place in the list.
fn ranked(
    name: &str,
    worker_type: WorkerType,
    shape: &[usize],
) -> (Arc<[Arc<dyn Worker>]>, Vec<usize>) {
    let (mut list, mut engine_of) = (Vec::new(), Vec::new());
    for (engine, &size) in shape.iter().enumerate() {
        for rank in 0..size {
            let built = <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type,
                ..WorkerSpec::new(format!("grpc://{name}-{engine}:9000"))
            });
            let built = match size {
                1 => built,
                _ => built.dp_config(rank, size),
            };
            let worker = built.health_config(no_health_check()).build();
            worker.set_status(WorkerStatus::Ready);
            list.push(Arc::new(worker) as Arc<dyn Worker>);
            engine_of.push(engine);
        }
    }
    (list.into(), engine_of)
}

/// A host of four prefills and four decodes under the stock policies
/// `prefill` and `decode` of a pair's two sides.
fn host_under(prefill: &str, decode: &str) -> Host {
    let document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
    host_of(document, 4, 4)
}

/// A host of `prefills` and `decodes` workers under `document`.
fn host_of(mut document: PolicySpec, prefills: usize, decodes: usize) -> Host {
    document.generation = 3;
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    Host::under((spec, Arc::default()), prefills, decodes)
}

/// A prompt of four whole blocks as its host hashes it, its tokens
/// counted from `first`.
fn prompt(host: &Host, first: u32) -> PromptHashes {
    let tokens: Vec<u32> = (first..first + 64).collect();
    let spec = host.engine.spec();
    let seeds = HashSeeds::PLAIN;
    let hashes = PromptHashes::under_document(&spec, Some(16), Some(&tokens), None, seeds);
    let mut read = RequestFacts::default();
    hashes.write_to(&mut read);
    assert_eq!(read.block_hashes.len(), 4, "four hashed blocks");
    hashes
}

mod refused_places {
    use super::*;
    use crate::{
        engine::{decision::Survivors, records::RECORDS_WRITTEN, refused_places::RefusedSet},
        Draw,
    };

    const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

    /// A host that refuses the places `full` names and keeps the sets `held` names.
    #[derive(Debug)]
    struct Kept {
        full: [Vec<bool>; 2],
        held: [RefusedSet; 2],
    }

    type Pattern<'a> = &'a dyn Fn(usize) -> bool;

    impl Kept {
        fn new(sizes: [usize; 2], full: [Pattern<'_>; 2], held: [Pattern<'_>; 2]) -> Self {
            let set = |places: usize, held: Pattern<'_>| {
                let set = RefusedSet::new(places);
                (0..places).filter(|&at| held(at)).for_each(|at| {
                    set.refuse(at);
                });
                set
            };
            Self {
                full: [0, 1].map(|side| (0..sizes[side]).map(full[side]).collect()),
                held: [0, 1].map(|side| set(sizes[side], held[side])),
            }
        }

        fn exact(sizes: [usize; 2], full: [Pattern<'_>; 2]) -> Self {
            Self::new(sizes, full, full)
        }

        fn admits(&self, side: usize, place: usize) -> bool {
            !self.full[side][place]
        }
    }

    impl PairAdmission for Kept {
        fn has_capacity(&self, prefill: usize) -> bool {
            self.admits(0, prefill)
        }

        fn has_room(&self, decode: usize) -> bool {
            self.admits(1, decode)
        }

        fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
            let [prefills, decodes] = &self.held;
            (Some(prefills), Some(decodes))
        }
    }

    fn with_gates(mut spec: PolicySpec, filters: [bool; 2]) -> PolicySpec {
        for (side, gate, enabled) in [
            ("prefill", "has-capacity", filters[0]),
            ("decode", "has-room", filters[1]),
        ] {
            let profile = spec.profiles.get_mut(side).expect("side");
            profile.filter.retain(|f| enabled || f.name() != gate);
        }
        spec
    }

    fn pair_spec(filters: [bool; 2]) -> PolicySpec {
        let spec = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
        with_gates(spec, filters)
    }

    fn both_pickers(filters: [bool; 2]) -> [(&'static str, PolicySpec); 2] {
        let score = pair_spec(filters);
        let mut count = score.clone();
        for profile in count.profiles.values_mut() {
            profile.pick = "power-of-two-count-first".into();
            profile.filter.retain(|f| f.name() != "not-tried");
        }
        [("score", score), ("count first", count)]
    }

    fn drawing(prefills: usize, decodes: usize, loaded: bool) -> Host {
        let host = host_of(pair_spec([true; 2]), prefills, decodes);
        if loaded {
            for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
                for _ in 0..at % 3 {
                    worker.increment_load();
                }
            }
        }
        host
    }

    /// The draw, its writes and the whole pass, starting beyond the previous refusal pause.
    fn both_roads(
        host: &Host,
        kept: &Kept,
        [seed, whole_seed]: [u64; 2],
    ) -> (Decision, u32, Decision) {
        {
            let mut stamped = host.stamped.lock();
            *stamped = Some(stamped.unwrap_or_else(Instant::now) + Duration::from_secs(1));
        }
        let every_prefill: Vec<u32> = (0..host.prefills.len() as u32).collect();
        let decide = |seed, places| {
            let cx = Constraints::default();
            host.decide_vetoed(kept, (seed, None), cx, places, UNMASKED)
        };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let drawn = decide(seed, [None, None]);
        let written = RECORDS_WRITTEN.with(Cell::get);
        (
            drawn,
            written,
            decide(whole_seed, [Some(&every_prefill), None]),
        )
    }

    fn check_exact(host: &Host, kept: &Kept, open: [usize; 2], seed: u64, case: &str) {
        let fallback = open.contains(&0);
        let whole_seed = if fallback {
            seed ^ REFUSED_DRAW_STREAM
        } else {
            seed
        };
        let (mut drawn, written, mut whole) = both_roads(host, kept, [seed, whole_seed]);
        let prefills = host.prefills.len();
        if fallback {
            assert!(written as usize > prefills + host.decodes.len(), "{case}");
            assert_eq!(whole.trace().seed, whole_seed, "{case}");
            match &mut whole {
                Decision::Pick(pick) => pick.trace.seed = seed,
                Decision::Shed(shed) => shed.trace.seed = seed,
                Decision::Queue(queue) => queue.trace.seed = seed,
            }
        } else {
            let [left, right] = open.map(|places| places.min(2));
            assert_eq!(written as usize, left + right, "{case}");
            if open[0] < prefills {
                let Decision::Pick(pick) = &mut drawn else {
                    panic!("{case}: expected a pair");
                };
                assert_eq!(pick.trace.survivors, Survivors::NOT_COUNTED, "{case}");
                pick.trace.survivors = whole.trace().survivors;
            }
        }
        assert_eq!(drawn, whole, "{case}");
    }

    #[test]
    fn a_set_for_a_different_list_size_cannot_narrow_the_draw() {
        let host = drawing(8, 8, false);
        for side in 0..2 {
            for (size, refused) in [(7, 1), (9, 1), (70, 1), (9, 9)] {
                let mut kept = Kept::exact([8, 8], [&|_| false, &|_| false]);
                kept.held[side] = RefusedSet::new(size);
                for at in size - refused..size {
                    kept.held[side].refuse(at);
                }
                for seed in 0..16 {
                    let case =
                        format!("side {side}, set of {size}, {refused} refused, seed {seed}");
                    check_exact(&host, &kept, [8, 8], seed, &case);
                }
            }
        }
    }

    #[test]
    fn each_set_narrows_only_the_side_that_tests_its_gate() {
        for filters in [[false, false], [false, true], [true, false], [true, true]] {
            let hosts = both_pickers(filters).map(|(name, spec)| (name, host_of(spec, 8, 8)));
            for left in [0, 4, 7, 8] {
                for right in [0, 4, 7, 8] {
                    let kept = Kept::exact([8, 8], [&|at| at < left, &|at| at < right]);
                    let open = [
                        if filters[0] { 8 - left } else { 8 },
                        if filters[1] { 8 - right } else { 8 },
                    ];
                    for (name, host) in &hosts {
                        for seed in 0..16 {
                            let case = format!(
                                "{name}, filters {filters:?}, full {left}/{right}, seed {seed}"
                            );
                            check_exact(host, &kept, open, seed, &case);
                        }
                    }
                }
            }
        }
    }

    #[derive(Debug)]
    struct DrainsOnRead<'a> {
        worker: &'a dyn Worker,
        refused: Option<&'a dyn RefusedPlaces>,
        reads: Cell<u32>,
    }

    impl PairAdmission for DrainsOnRead<'_> {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }

        fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
            self.reads.set(self.reads.get() + 1);
            self.worker.set_status(WorkerStatus::Draining);
            (None, self.refused)
        }
    }

    #[test]
    fn only_an_eligible_pick_of_two_asks_for_the_sets() {
        const SINGLE: &[usize] = &[1; 8];
        const SHORT: &[usize] = &[1; 4];
        const RANKS: &[usize] = &[2; 4];
        for (preset, ranks, filters, reads) in [
            ("passthrough", [RANKS, RANKS], [true; 2], 0),
            ("passthrough", [SINGLE, SINGLE], [true; 2], 0),
            ("random", [SINGLE, SINGLE], [true; 2], 0),
            ("least_load", [SINGLE, SINGLE], [true; 2], 0),
            ("power_of_two", [SHORT, SINGLE], [true; 2], 0),
            ("power_of_two", [SINGLE, SHORT], [true; 2], 0),
            ("power_of_two", [RANKS, SINGLE], [true; 2], 0),
            ("power_of_two", [SINGLE, RANKS], [true; 2], 0),
            ("power_of_two", [SINGLE, SINGLE], [false; 2], 0),
            ("power_of_two", [SINGLE, SINGLE], [false, true], 1),
            ("power_of_two", [SINGLE, SINGLE], [true, false], 1),
            ("power_of_two", [SINGLE, SINGLE], [true; 2], 1),
        ] {
            // Another binding permits draws even when this request's binding does not.
            let document = with_gates(binding_rest::beside(preset, "power_of_two"), filters);
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            let (prefills, _) = ranked("prefill", WorkerType::Prefill, ranks[0]);
            let (decodes, _) = ranked("decode", WorkerType::Decode, ranks[1]);
            let host = Host::over((spec, Arc::default()), prefills, decodes);
            let first = host.picked(&host.decide(&OPEN, 0, None)).0;
            let admission = DrainsOnRead {
                worker: host.prefills[first].as_ref(),
                refused: None,
                reads: Cell::new(0),
            };
            let picked = host.picked(&host.decide(&admission, 0, None)).0;
            let case = format!("{preset}, ranks {ranks:?}, filters {filters:?}");
            assert_eq!(
                host.prefills[picked].status(),
                WorkerStatus::Ready,
                "{case}"
            );
            assert_eq!(admission.reads.get(), reads, "{case}");
            assert_eq!(picked == first, reads == 0, "{case}");
        }
    }

    #[test]
    fn the_whole_pass_sees_a_worker_drained_during_a_set_read() {
        let all = RefusedSet::new(8);
        for at in 0..8 {
            all.refuse(at);
        }
        for ready in [true, false] {
            let host = drawing(8, 8, false);
            if !ready {
                host.decodes[7].set_status(WorkerStatus::Draining);
            }
            let first = host.picked(&host.decide(&OPEN, 0, None)).0;
            let admission = DrainsOnRead {
                worker: host.prefills[first].as_ref(),
                refused: Some(&all),
                reads: Cell::new(0),
            };
            let picked = host.picked(&host.decide(&admission, 0, None)).0;
            assert_eq!(admission.reads.get(), u32::from(ready));
            assert_eq!(host.prefills[picked].status(), WorkerStatus::Ready);
        }
    }

    #[derive(Debug)]
    struct Closing<'a> {
        side: Side,
        places: RefusedSet,
        open: [usize; 2],
        update_set: bool,
        drain: Option<&'a dyn Worker>,
    }

    impl PairAdmission for Closing<'_> {
        fn has_capacity(&self, prefill: usize) -> bool {
            if self.update_set {
                let side = usize::from(self.side == Side::Decode);
                self.places.refuse(self.open[side]);
            }
            prefill < self.open[0]
        }

        fn has_room(&self, decode: usize) -> bool {
            if let Some(worker) = self.drain {
                worker.set_status(WorkerStatus::Draining);
            }
            decode < self.open[1]
        }

        fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
            let set: &dyn RefusedPlaces = &self.places;
            (
                (self.side == Side::Prefill).then_some(set),
                (self.side == Side::Decode).then_some(set),
            )
        }
    }

    #[test]
    fn a_gate_the_profile_ignores_cannot_change_the_stream_when_a_worker_drains() {
        for (side, filters) in [
            (Side::Prefill, [false, true]),
            (Side::Decode, [true, false]),
        ] {
            let host = host_of(pair_spec(filters), 16, 16);
            let admission = Closing {
                side,
                places: RefusedSet::new(16),
                open: filters.map(|enabled| if enabled { 16 } else { 0 }),
                update_set: false,
                drain: Some(host.prefills[15].as_ref()),
            };
            RECORDS_WRITTEN.with(|written| written.set(0));
            let fallback = host.decide(&admission, 0, None);
            assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4 + 32, "{side:?}");
            let whole = host.decide(&admission, 0, None);
            assert_eq!(fallback, whole, "{side:?}");
        }
    }

    #[test]
    fn a_lost_rank_or_live_refusal_can_retry_on_either_side() {
        // The first prefill check closes place 2 before the second prefill or the first decode.
        for (side, size, seed, leads) in [
            (Side::Prefill, 16, 40, [1, 1]),
            (Side::Prefill, 16, 11, [0, 0]),
            (Side::Prefill, 8, 11, [0, 0]),
            (Side::Prefill, 16, 1436, [1, 1]),
            (Side::Decode, 16, 3, [1, 1]),
            (Side::Decode, 8, 14, [0, 1]),
        ] {
            // A closed prefill gate that no filter reads must not suspend the next draw.
            let prefill = side == Side::Prefill;
            for update_set in [false, true] {
                for (name, spec) in both_pickers([prefill, true]) {
                    let host = host_of(spec, size, size);
                    *host.stamped.lock() = Some(Instant::now());
                    let admission = Closing {
                        side,
                        places: RefusedSet::new(size),
                        open: if prefill { [2, size] } else { [0, 2] },
                        update_set,
                        drain: None,
                    };
                    for at in 3..size {
                        admission.places.refuse(at);
                    }
                    RECORDS_WRITTEN.with(|written| written.set(0));
                    let drawn = host.decide(&admission, seed, None);
                    let case = format!(
                        "{name}, {side:?}, size {size}, seed {seed}, update set {update_set}"
                    );
                    let written = if update_set { 4 } else { 5 };
                    assert_eq!(RECORDS_WRITTEN.with(Cell::get) as usize, written, "{case}");
                    let (prefill, decode) = host.picked(&drawn);
                    let chosen = if side == Side::Prefill {
                        prefill
                    } else {
                        decode
                    };
                    assert_eq!(chosen, leads[usize::from(update_set)], "{case}");
                    assert_eq!(drawn.trace().seed, seed, "{case}");
                    RECORDS_WRITTEN.with(|written| written.set(0));
                    assert!(host.decide(&OPEN, seed, None).pick().is_some());
                    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4, "{case}");
                }
            }
        }
    }

    #[test]
    fn a_hint_that_loses_its_only_rank_uses_the_ordinary_draw() {
        for size in [8, 16, 1025] {
            for (name, spec) in both_pickers([true; 2]) {
                let host = host_of(spec, size, size);
                let admission = Closing {
                    side: Side::Decode,
                    places: RefusedSet::new(size),
                    open: [size, size - 1],
                    update_set: true,
                    drain: None,
                };
                for at in 0..size - 1 {
                    admission.places.refuse(at);
                }
                RECORDS_WRITTEN.with(|written| written.set(0));
                let decision = host.decide(&admission, 1, None);
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4, "{name}, size {size}");
                let pick = decision.pick().expect("a pair by live gates");
                assert_eq!(pick.targets.as_slice().len(), 2);
                for target in pick.targets.as_slice() {
                    let decode = target.pair.expect("a decode").decode_position as usize;
                    assert!(decode < size - 1, "{name}, size {size}, decode {decode}");
                }
            }
        }
    }

    #[test]
    fn losing_a_rank_between_draws_keeps_tied_prefills_equally_likely() {
        const SEEDS: u64 = 8_192;
        const OPEN_PREFILLS: usize = 4;
        let expected = SEEDS as f64 / OPEN_PREFILLS as f64;
        let tolerance = 5.0 * (expected * (1.0 - 1.0 / OPEN_PREFILLS as f64)).sqrt();
        for (name, spec) in both_pickers([true; 2]) {
            let host = host_of(spec, 16, 16);
            let admission = Closing {
                side: Side::Prefill,
                places: RefusedSet::new(16),
                open: [OPEN_PREFILLS, 16],
                update_set: true,
                drain: None,
            };
            for at in OPEN_PREFILLS..16 {
                admission.places.refuse(at);
            }
            let classes = every(16, 16);
            let Asks(mut request, mut lists, _) = host.asks(&classes, false);
            lists.admission = &admission;
            let now = Instant::now();
            let mut wins = [0_u32; OPEN_PREFILLS];
            RECORDS_WRITTEN.with(|written| written.set(0));
            for seed in 0..SEEDS {
                // The first gate check closes the fifth place after the draw reads the count.
                assert!(admission.places.open(OPEN_PREFILLS));
                request.facts = RequestFacts { seed, ..facts() };
                let decision = lists.decide(&host.engine, None, now, &mut request, None);
                wins[host.picked(&decision).0] += 1;
            }
            let written = u64::from(RECORDS_WRITTEN.with(Cell::get));
            assert!(
                (4 * SEEDS..=5 * SEEDS).contains(&written),
                "{name}: {written}"
            );
            for count in wins {
                assert!(
                    (f64::from(count) - expected).abs() <= tolerance,
                    "{name}: {wins:?}"
                );
            }
        }
    }

    #[test]
    fn a_pair_that_recovers_a_decode_rank_keeps_the_next_draw_enabled() {
        // Seed 14 first asks prefill 14, then draws the decode rank that call closes.
        for (capacity, open, written) in [(false, 14, 4), (true, 16, 4), (true, 14, 5)] {
            for (name, spec) in both_pickers([capacity, true]) {
                let host = host_of(spec, 16, 8);
                *host.stamped.lock() = Some(Instant::now());
                let admission = Closing {
                    side: Side::Decode,
                    places: RefusedSet::new(8),
                    open: [open, 2],
                    update_set: true,
                    drain: None,
                };
                for at in 3..8 {
                    admission.places.refuse(at);
                }
                let case = format!("{name}, has-capacity {capacity}, {open} open");
                RECORDS_WRITTEN.with(|written| written.set(0));
                let drawn = host.decide(&admission, 14, None);
                assert_eq!(host.picked(&drawn).1, 1, "{case}");
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), written, "{case}");
                RECORDS_WRITTEN.with(|written| written.set(0));
                assert!(host.decide(&OPEN, 14, None).pick().is_some());
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4, "{case}");
            }
        }
    }

    #[test]
    fn an_older_refusal_cannot_shorten_the_pause_from_a_newer_one() {
        struct Earlier<'a> {
            host: &'a Host,
            later: Instant,
        }

        impl fmt::Debug for Earlier<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct("Earlier")
                    .field("later", &self.later)
                    .finish_non_exhaustive()
            }
        }

        impl PairAdmission for Earlier<'_> {
            fn has_capacity(&self, _: usize) -> bool {
                false
            }

            fn has_room(&self, _: usize) -> bool {
                true
            }

            fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
                // Finish the later request while the earlier one is inside the host.
                *self.host.stamped.lock() = Some(self.later);
                let full = Gates(|_| false, |_| true);
                assert!(self.host.decide(&full, 1, None).pick().is_none());
                (None, None)
            }
        }

        let host = drawing(8, 8, false);
        let start = Instant::now();
        *host.stamped.lock() = Some(start);
        let earlier = Earlier {
            host: &host,
            later: start + Duration::from_millis(50),
        };
        assert!(host.decide(&earlier, 0, None).pick().is_none());
        for (millis, expected) in [(100, 16), (149, 16), (150, 4)] {
            *host.stamped.lock() = Some(start + Duration::from_millis(millis));
            RECORDS_WRITTEN.with(|written| written.set(0));
            assert!(host.decide(&OPEN, 0, None).pick().is_some());
            assert_eq!(RECORDS_WRITTEN.with(Cell::get), expected, "{millis} ms");
        }
    }

    #[test]
    fn draining_after_a_retry_changes_the_stream_without_pausing_the_next_draw() {
        // Seed 11 retries. The original stream picks prefill 1, the fallback picks 0.
        for update_set in [false, true] {
            let host = drawing(16, 16, false);
            *host.stamped.lock() = Some(Instant::now());
            let admission = Closing {
                side: Side::Prefill,
                places: RefusedSet::new(16),
                open: [2, 16],
                update_set,
                drain: Some(host.prefills[15].as_ref()),
            };
            for at in 3..16 {
                admission.places.refuse(at);
            }
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision = host.decide(&admission, 11, None);
            assert_eq!(host.picked(&decision).0, 0, "update set {update_set}");
            assert_eq!(decision.trace().seed, 11);
            assert_eq!(
                RECORDS_WRITTEN.with(Cell::get),
                if update_set { 36 } else { 37 }
            );
            host.prefills[15].set_status(WorkerStatus::Ready);
            RECORDS_WRITTEN.with(|written| written.set(0));
            assert!(host.decide(&OPEN, 11, None).pick().is_some());
            assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4);
        }
    }

    fn patterns(places: usize, seed: u64) -> Vec<(String, Vec<bool>)> {
        let mut draw = Draw::new(seed);
        let mut random = |share: usize| (0..places).map(|_| draw.below(10) < share).collect();
        let by = |name: &str, refused: &dyn Fn(usize) -> bool| {
            (
                name.to_owned(),
                (0..places).map(refused).collect::<Vec<_>>(),
            )
        };
        let mut patterns = vec![
            by("none", &|_| false),
            by("the first", &|at| at == 0),
            by("the last", &|at| at + 1 == places),
            by("every other", &|at| at.is_multiple_of(2)),
            by("the first half", &|at| at < places / 2),
            by("all but the first", &|at| at != 0),
            by("all but the last", &|at| at + 1 != places),
            by("all but 63", &|at| at != 63.min(places - 1)),
            by("all but 64", &|at| at != 64.min(places - 1)),
            by("all", &|_| true),
        ];
        patterns.push(("a third".to_owned(), random(3)));
        patterns.push(("nine in ten".to_owned(), random(9)));
        patterns
    }

    #[test]
    fn a_pick_of_two_over_an_exact_set_is_decided_as_the_whole_pass_decides_it() {
        let sizes = [8, 15, 16, 17, 63, 64, 65, 127, 128, 129, 192, 513, 1025];
        for (case, decodes) in sizes.into_iter().enumerate() {
            let host = drawing(16, decodes, case % 2 == 1);
            let prefill_patterns = patterns(16, case as u64);
            for (at, (name, full)) in patterns(decodes, case as u64).into_iter().enumerate() {
                let (prefill_name, prefill_full) = &prefill_patterns[at % prefill_patterns.len()];
                let kept = Kept::exact([16, decodes], [&|at| prefill_full[at], &|at| full[at]]);
                let open = [prefill_full, &full].map(|full| full.iter().filter(|&&f| !f).count());
                for seed in 0..48 {
                    let case = format!(
                        "{decodes} decodes, {name} beside prefills {prefill_name}, seed {seed}"
                    );
                    check_exact(&host, &kept, open, seed, &case);
                }
            }
        }
    }

    #[test]
    fn a_pick_of_two_over_a_set_spreads_its_picks_level_over_the_open_places() {
        const SEEDS: u64 = 16_000;
        let odd = |at: usize| at % 2 == 1;
        for places in [8, 16, 64, 512] {
            let host = drawing(places, places, false);
            let classes = every(places, places as u32);
            let kept = Kept::exact([places; 2], [&odd, &odd]);
            let Asks(mut request, mut lists, _) = host.asks(&classes, false);
            lists.admission = &kept;
            let now = Instant::now();
            let mut picks = [vec![0_u32; places], vec![0_u32; places]];
            let mut lower_first = 0_u64;
            RECORDS_WRITTEN.with(|written| written.set(0));
            for seed in 0..SEEDS {
                request.facts = RequestFacts { seed, ..facts() };
                let decision = lists.decide(&host.engine, None, now, &mut request, None);
                let pick = decision.pick().expect("a pick");
                let [first, second] = pick.targets.as_slice() else {
                    panic!("expected two targets at {places} places, seed {seed}");
                };
                let decode = first.pair.expect("a pair").decode_position;
                picks[0][first.position as usize] += 1;
                picks[1][decode as usize] += 1;
                lower_first +=
                    u64::from(decode < second.pair.expect("an alternate").decode_position);
            }
            assert_eq!(u64::from(RECORDS_WRITTEN.with(Cell::get)), 4 * SEEDS);
            let probability = 2.0 / places as f64;
            let expected = SEEDS as f64 * probability;
            let tolerance = 5.0 * (expected * (1.0 - probability)).sqrt();
            for (side, counts) in ["prefill", "decode"].into_iter().zip(picks) {
                for (place, picked) in counts.into_iter().enumerate() {
                    let case = format!("{side} {place} of {places} picked {picked} of {SEEDS}");
                    if odd(place) {
                        assert_eq!(picked, 0, "{case}");
                    } else {
                        assert!((f64::from(picked) - expected).abs() <= tolerance, "{case}");
                    }
                }
            }
            let share = lower_first as f64 / SEEDS as f64;
            assert!(
                (share - 0.5).abs() < 0.012,
                "{places} places, share {share:.4}"
            );
        }
    }

    #[test]
    fn a_stale_partial_hint_on_either_small_side_leaves_pair_draws_enabled() {
        for (name, spec) in both_pickers([true; 2]) {
            for (side, sizes, seed) in [(0, [8, 512], 1), (1, [512, 8], 25)] {
                let host = host_of(spec.clone(), sizes[0], sizes[1]);
                *host.stamped.lock() = Some(Instant::now());
                let open = |_: usize| false;
                let mut full: [Pattern<'_>; 2] = [&open; 2];
                let mut held = full;
                full[side] = &|at| at == 2;
                held[side] = &|at| at == 7;
                let admission = Kept::new(sizes, full, held);
                let case = format!("{name}, side {side}");

                RECORDS_WRITTEN.with(|count| count.set(0));
                let drawn = host.decide(&admission, seed, None);
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), 5, "{case}");
                let (prefill, decode) = host.picked(&drawn);
                assert_ne!([prefill, decode][side], 2, "{case}");

                RECORDS_WRITTEN.with(|count| count.set(0));
                assert!(host.decide(&OPEN, seed, None).pick().is_some(), "{case}");
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4, "{case}");
            }
        }
    }

    #[test]
    fn exhausted_hints_and_live_draws_share_one_refusal_budget() {
        for (name, spec) in both_pickers([true; 2]) {
            for (size, side, seed, hinted, refused, drawn_rows, paused) in [
                (64, 0, 0, 1, (|at| at == 0) as fn(usize) -> bool, 3, false),
                (64, 1, 0, 1, |at| at == 0, 3, false),
                (64, 0, 0, 2, |at| at == 0, 3, false),
                (64, 1, 0, 2, |at| at == 0, 3, false),
                (16, 0, 37, 2, |at| at != 5 && at != 13, 4, false),
                (16, 0, 1436, 2, |at| at == 1, 3, false),
                (16, 0, 1406, 7, |at| at < 7, 9, false),
                (16, 0, 1406, 7, |at| at < 7 || at == 13, 8, true),
                (16, 0, 21494, 0, |at| matches!(at, 7 | 13), 4, false),
                (16, 0, 21494, 16, |at| matches!(at, 7 | 13), 4, false),
                (16, 1, 1819, 0, |at| matches!(at, 2 | 4 | 6), 3, false),
                (16, 1, 1819, 16, |at| matches!(at, 2 | 4 | 6), 3, false),
            ] {
                let host = host_of(spec.clone(), size, size);
                *host.stamped.lock() = Some(Instant::now());
                let open = |_: usize| false;
                let outside_hint = |at: usize| at >= hinted;
                let mut full: [Pattern<'_>; 2] = [&open; 2];
                let mut held: [Pattern<'_>; 2] = [&open; 2];
                full[side] = &refused;
                held[side] = &outside_hint;
                let admission = Kept::new([size; 2], full, held);
                let case = format!("{name}, side {side}, {hinted} of {size} hinted, seed {seed}");
                let whole_rows = 2 * size as u32;
                let written = drawn_rows + if paused { whole_rows } else { 2 };
                let next = if paused { whole_rows } else { 4 };

                RECORDS_WRITTEN.with(|count| count.set(0));
                let drawn = host.decide(&admission, seed, None);
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), written, "{case}");
                let pick = drawn.pick().expect("a pair by live gates");
                assert_eq!(pick.targets.as_slice().len(), 2, "{case}");
                for target in pick.targets.as_slice() {
                    let at = if side == 0 {
                        target.position
                    } else {
                        target.pair.expect("a decode").decode_position
                    };
                    assert!(!refused(at as usize), "{case}");
                }

                RECORDS_WRITTEN.with(|count| count.set(0));
                assert!(host.decide(&OPEN, seed, None).pick().is_some(), "{case}");
                assert_eq!(RECORDS_WRITTEN.with(Cell::get), next, "{case}");
            }
        }
    }

    #[test]
    fn a_set_that_lags_its_host_hands_out_no_place_the_host_refuses() {
        const PLACES: usize = 64;
        let host = drawing(PLACES, PLACES, true);
        let full = |at: usize| at.is_multiple_of(2);
        let lagging: [(&str, Pattern<'_>); 2] = [
            ("holds full places open", &|at| at.is_multiple_of(4)),
            ("holds open places refused", &|at| {
                at.is_multiple_of(2) || at < 8
            }),
        ];
        for (name, held) in lagging {
            let kept = Kept::new([PLACES, PLACES], [&|_| false, &full], [&|_| false, held]);
            let mut decided = 0;
            for seed in 0..512 {
                let (drawn, written, _) = both_roads(&host, &kept, [seed; 2]);
                decided += u32::from(written < 2 * PLACES as u32);
                let pick = drawn.pick().expect("a pick");
                for target in pick.targets.iter() {
                    let decode = target.pair.expect("a pair").decode_position as usize;
                    assert!(
                        kept.admits(1, decode),
                        "{name}, seed {seed}: decode {decode}"
                    );
                    let undrawn = held(decode) && written < 2 * PLACES as u32;
                    assert!(!undrawn, "{name}, seed {seed}: decode {decode} drawn");
                }
            }
            assert!(decided > 400, "{name}: {decided} of 512 by the draws");
        }
    }

    #[test]
    fn a_fully_refused_hint_still_lets_either_open_side_draw() {
        const PLACES: usize = 64;
        let open = |_: usize| false;
        let refused = |_: usize| true;
        let hints: [[Pattern<'_>; 2]; 3] = [[&refused, &open], [&open, &refused], [&refused; 2]];
        for (_, spec) in both_pickers([true; 2]) {
            let host = host_of(spec, PLACES, PLACES);
            for held in hints {
                let kept = Kept::new([PLACES; 2], [&open; 2], held);
                for seed in 0..16 {
                    check_exact(&host, &kept, [PLACES; 2], seed, "gates reopened");
                }
            }
        }
    }

    #[test]
    fn a_fully_refused_hint_with_one_live_decode_draws_before_the_whole_pass() {
        const PLACES: usize = 64;
        let host = drawing(PLACES, PLACES, false);
        let kept = Kept::new(
            [PLACES, PLACES],
            [&|_| false, &|at| at != 5],
            [&|_| false, &|_| true],
        );
        for seed in 0..64 {
            let (drawn, written, whole) = both_roads(&host, &kept, [seed; 2]);
            assert!(
                written > 2 * PLACES as u32,
                "seed {seed}, wrote {written} rows"
            );
            assert_eq!(host.picked(&drawn).1, 5, "seed {seed}");
            assert_eq!(host.picked(&whole).1, 5, "seed {seed}");
            assert_eq!(drawn.trace().seed, seed);
        }
    }
}
