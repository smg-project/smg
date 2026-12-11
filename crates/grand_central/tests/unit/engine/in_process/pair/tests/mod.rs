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
mod refused_places;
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
