use std::{cell::Cell, thread, time::Duration};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    test_support::no_health_check,
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, DecodePick, PolicySpec},
    engine::{
        decision::{Decision, Target, Targets},
        decision_engine::{Decides, DecisionEngine, Request, RequestMaker},
        framework::{Picker, TieBand},
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        records::worker_id,
        view::{Candidate, Constraints, Phase, RequestFacts, WorkerId},
        PairAdmission, PairLists, PartnerClasses,
    },
    stages::{pickers::push_drawn, registry::StageRegistry, Lifecycle},
    store::GatewayId,
    tracking::lease::{EventKind, EventSet, Lease, TransportClass},
};

const MODEL: &str = "model-a";

/// A heard word, its lease side, and its end span in microseconds.
type Word = (&'static str, Side, u32);

thread_local! {
    /// Defaults to all lease events. `without_an_end` overrides this for the next hosts.
    static TAKES: Cell<EventSet> = const { Cell::new(EventSet::LEASE) };
}

const NO_END: EventSet = EventSet::NONE
    .with(EventKind::Issued)
    .with(EventKind::Dispatched)
    .with(EventKind::Released);

/// Runs `case` with the stage of each host it makes taking no end: a side then keeps its placement
/// by itself.
fn without_an_end(case: impl FnOnce()) {
    TAKES.set(NO_END);
    case();
    TAKES.set(EventSet::LEASE);
}

fn takes_ends() -> bool {
    TAKES.get().contains(EventKind::Completed)
}

/// What a stage hears of the words `said`: each of them where it takes every word, each but the
/// ends where it takes no end. The engine tells a stage no word it does not name.
fn heard_of<'a, W: Copy + 'a>(
    said: impl IntoIterator<Item = &'a W>,
    word: impl Fn(&W) -> &'static str,
) -> Vec<W> {
    let hears = |said: &&W| takes_ends() || word(said) != "ended";
    said.into_iter().filter(hears).copied().collect()
}

/// Filters the expected words through [`heard_of`] so the cases can run with either subscription.
#[derive(Debug)]
struct Heard(Vec<(&'static str, Side)>);

impl Heard {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

impl PartialEq<[(&'static str, Side)]> for Heard {
    fn eq(&self, said: &[(&'static str, Side)]) -> bool {
        self.0 == heard_of(said, |word| word.0)
    }
}

impl<const N: usize> PartialEq<[(&'static str, Side); N]> for Heard {
    fn eq(&self, said: &[(&'static str, Side); N]) -> bool {
        *self == said[..]
    }
}

impl PartialEq<Vec<(&'static str, Side)>> for Heard {
    fn eq(&self, said: &Vec<(&'static str, Side)>) -> bool {
        *self == said[..]
    }
}

/// Picks in filter order and records lease words and outcomes. Releases must be `Abandoned`.
#[derive(Debug)]
struct Hears {
    takes: EventSet,
    words: Arc<Mutex<Vec<Word>>>,
    ends: Arc<Mutex<Vec<Outcome>>>,
}

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        self.takes
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.words.lock().push(("issued", lease.side, 0));
    }

    fn on_dispatched(&self, lease: &Lease, _: &Target, _: Side, _: u32) {
        self.words.lock().push(("sent", lease.side, 0));
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        let span = outcome.duration_micros;
        self.words.lock().push(("ended", lease.side, span));
        self.ends.lock().push(*outcome);
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        assert_eq!(reason, ReleaseReason::Abandoned);
        self.words.lock().push(("released", lease.side, 0));
    }
}

impl Picker for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

struct Asks<'a>(Request<'a>, WorkerLists<'a>);

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.1
    }
}

fn placed(
    engine: &'static InProcess,
    workers: &[Arc<dyn Worker>; 2],
    lists: WorkerLists<'_>,
    later: bool,
) -> Placement<'static> {
    let pair = matches!(lists, WorkerLists::Pair(_));
    let facts = RequestFacts {
        model: MODEL,
        phase: if pair { Phase::Prefill } else { Phase::Single },
        ..RequestFacts::default()
    };
    let constraints = Constraints {
        decode_later: later,
        ..Constraints::default()
    };
    let request = Request {
        id: b"",
        facts,
        constraints,
    };
    let now = Instant::now();
    let asks = Asks(request, lists);
    let [worker, decode] = workers;
    let worker = Arc::clone(worker);
    let decode = pair.then(|| Arc::clone(decode));
    let decided = engine.decide_under(GatewayId::LOCAL, &asks, now);
    let (decided, said_later) = decided
        .expect("an answer")
        .whole()
        .expect("a whole decision");
    assert_eq!(said_later, later);
    Placement::taken(
        engine.loaded(),
        &decided,
        later,
        now,
        0,
        worker,
        decode,
        |_| Default::default(),
        |_| (),
    )
    .expect("a placement")
    .kept()
}

fn worker(name: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type,
        ..WorkerSpec::new(format!("grpc://{name}:9000"))
    })
    .health_config(no_health_check())
    .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// Fixture with a lifetime engine, a [`Hears`] picker, and a published list for each side.
struct Host {
    engine: &'static InProcess,
    heard: Arc<Mutex<Vec<Word>>>,
    ends: Arc<Mutex<Vec<Outcome>>>,
    workers: [Arc<dyn Worker>; 2],
    lists: [PublishedList; 2],
}

impl Host {
    fn under(mut document: PolicySpec, profile: &str) -> Self {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let ends = Arc::new(Mutex::new(Vec::new()));
        let takes = TAKES.get();
        let (words, outcomes) = (Arc::clone(&heard), Arc::clone(&ends));
        let mut stages = StageRegistry::builtin();
        let added = stages.picker("hears", move || {
            Box::new(Hears {
                takes,
                words: Arc::clone(&words),
                ends: Arc::clone(&outcomes),
            })
        });
        added.expect("a free name");
        document.generation = 1;
        let picks = document.profiles.get_mut(profile);
        picks.expect("the preset's profile").pick = "hears".into();
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let engine = InProcess::new(spec.expect("the stages hold the picker"));
        let engine: &'static InProcess = Box::leak(Box::new(engine));
        let workers = [
            worker("prefill", WorkerType::Prefill),
            worker("decode", WorkerType::Decode),
        ];
        let lists = workers
            .each_ref()
            .map(|worker| PublishedList::new(Arc::from([Arc::clone(worker)])));
        Self {
            engine,
            heard,
            ends,
            workers,
            lists,
        }
    }

    fn of_pairs() -> Self {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        Self::under(document.expect("the pair presets"), "decode")
    }

    fn of_later_pairs() -> Self {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = document.expect("the pair presets");
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        Self::under(document, "decode")
    }

    /// The picker takes lease events to ensure each single request is leased.
    fn of_singles() -> Self {
        let document = PolicySpec::preset("round_robin");
        Self::under(document.expect("a built-in preset"), "round_robin")
    }

    fn lists<'a>(&'a self, classes: &'a PartnerClasses) -> WorkerLists<'a> {
        let [prefill, decode] = &self.lists;
        WorkerLists::Pair(PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        })
    }

    fn pair(&self, later: bool) -> (PlacementSide, PlacementSide) {
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let lists = self.lists(&classes);
        let placement = placed(self.engine, &self.workers, lists, later);
        assert!(placement.owes_events());
        let (prefill, decode) = placement.sides();
        (prefill, decode.expect("a pair's decode side"))
    }

    fn single(&self) -> PlacementSide {
        let lists = WorkerLists::Single(self.lists[0].lent());
        let placement = placed(self.engine, &self.workers, lists, false);
        assert!(placement.owes_events());
        let (side, none) = placement.sides();
        assert!(none.is_none(), "a single request has one side");
        side
    }

    /// The outcomes of the ends the stage heard since the last read, in order: a case that reports
    /// one reads them ahead of `words`.
    fn ends(&self) -> Vec<Outcome> {
        std::mem::take(&mut *self.ends.lock())
    }

    fn no_outcome(&self) {
        for end in self.ends() {
            let plain = (TransportClass::Cancelled, 0);
            assert_eq!((end.class, end.status), plain);
        }
    }

    /// What the stage heard since the last call, each word with its side. Fails if a word went
    /// unheard, a decision faulted, or an end said an outcome its case did not read (`ends`).
    fn words(&self) -> Heard {
        assert_eq!((self.engine.faults(), self.engine.unheard()), (0, 0));
        self.no_outcome();
        let heard = std::mem::take(&mut *self.heard.lock());
        let words = heard.into_iter().map(|(word, side, _)| (word, side));
        Heard(words.collect())
    }

    /// The prefill's end is the last word heard since the last call, behind `ahead`, within
    /// `longest` microseconds. A stage that takes no end hears none: `ahead` is all it heard.
    fn prefills_end(&self, ahead: &[(&'static str, Side)], longest: u128) {
        if !takes_ends() {
            assert_eq!(self.words(), *ahead);
            return;
        }
        self.no_outcome();
        let heard = std::mem::take(&mut *self.heard.lock());
        let [before @ .., ("ended", P, span)] = heard.as_slice() else {
            panic!("the prefill's end is heard last: {heard:?}");
        };
        let before: Vec<_> = before.iter().map(|&(word, side, _)| (word, side)).collect();
        assert_eq!(before, ahead);
        assert!(u128::from(*span) <= longest, "{span} over {longest}");
    }
}

fn owes(side: &PlacementSide) -> bool {
    match &side.kept {
        Kept::Own(of) => of.owes(),
        Kept::Told(told) => told.lock().of.owes(),
    }
}

fn decode_held(side: &PlacementSide) -> Option<String> {
    let held = |of: &Of| match of {
        Of::Shared(pair) => {
            let pair = pair.lock();
            let decode = pair.placement.decode.as_deref();
            decode.map(|decode| decode.url().to_owned())
        }
        Of::Whole(_) => None,
    };
    match &side.kept {
        Kept::Own(of) => held(of),
        Kept::Told(told) => held(&told.lock().of),
    }
}

const P: Side = Side::Prefill;
const D: Side = Side::Decode;

#[test]
fn each_side_of_a_pair_says_its_dispatch_and_its_end_at_its_drop() {
    let host = Host::of_pairs();
    let issued = [("issued", P), ("issued", D)];
    let (mut prefill, mut decode) = host.pair(false);
    assert_eq!(host.words(), issued);
    prefill.sent();
    decode.sent();
    // A second word of a side says nothing.
    prefill.sent();
    assert_eq!(host.words(), [("sent", P), ("sent", D)]);
    drop(prefill);
    assert_eq!(host.words(), [("ended", P)]);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);

    let (mut prefill, mut decode) = host.pair(false);
    decode.sent();
    prefill.sent();
    drop(decode);
    drop(prefill);
    let told = [("sent", D), ("sent", P), ("ended", D), ("ended", P)];
    assert_eq!(host.words(), [&issued[..], &told[..]].concat());
}

#[test]
fn a_side_dropped_unsent_is_released_by_name() {
    let host = Host::of_pairs();
    let (mut prefill, decode) = host.pair(false);
    host.words();
    drop(decode);
    assert_eq!(host.words(), [("released", D)]);
    prefill.sent();
    drop(prefill);
    assert_eq!(host.words(), [("sent", P), ("ended", P)]);

    let (prefill, mut decode) = host.pair(false);
    host.words();
    drop(prefill);
    assert_eq!(host.words(), [("released", P)]);
    decode.sent();
    drop(decode);
    assert_eq!(host.words(), [("sent", D), ("ended", D)]);

    let (prefill, decode) = host.pair(false);
    host.words();
    drop(prefill);
    drop(decode);
    assert_eq!(host.words(), [("released", P), ("released", D)]);
}

/// A prefill side dropped behind its send, while the decode stands chosen, holds its end for the
/// decode side's word and names the span to its own drop. A host that sends the decode first is
/// heard in order: decode issue and dispatch, prefill end, decode end.
#[test]
fn a_prefill_side_dropped_first_holds_its_end_for_the_decodes_word() {
    let host = Host::of_pairs();
    let in_order = {
        let (mut prefill, mut decode) = host.pair(true);
        prefill.sent();
        decode.sent();
        drop(prefill);
        drop(decode);
        host.words()
    };
    let told = [("issued", P), ("sent", P), ("issued", D), ("sent", D)];
    let ended = [("ended", P), ("ended", D)];
    assert_eq!(in_order, [&told[..], &ended[..]].concat());

    let (mut prefill, mut decode) = host.pair(true);
    let start = Instant::now();
    prefill.sent();
    drop(prefill);
    let dropped = Instant::now();
    assert_eq!(host.words(), told[..2], "the end waits");
    thread::sleep(Duration::from_millis(20));
    decode.sent();
    let longest = dropped.duration_since(start).as_micros();
    host.prefills_end(&told[2..], longest);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);
}

/// A decode dropped never sent says nothing (a chosen decode was booked nowhere) and ends the pair
/// behind a prefill's held end, with the span to the prefill's drop; let go first, it leaves that
/// end to the prefill's drop. A prefill never sent holds its release the same way.
#[test]
fn a_decode_side_dropped_unsent_ends_the_pair_behind_a_held_prefill() {
    let host = Host::of_pairs();
    let (mut prefill, decode) = host.pair(true);
    let start = Instant::now();
    prefill.sent();
    drop(prefill);
    let dropped = Instant::now();
    assert_eq!(host.words(), [("issued", P), ("sent", P)]);
    thread::sleep(Duration::from_millis(20));
    drop(decode);
    let longest = dropped.duration_since(start).as_micros();
    host.prefills_end(&[], longest);

    let (mut prefill, decode) = host.pair(true);
    prefill.sent();
    drop(decode);
    assert_eq!(host.words(), [("issued", P), ("sent", P)]);
    drop(prefill);
    assert_eq!(host.words(), [("ended", P)]);

    let (prefill, decode) = host.pair(true);
    drop(prefill);
    assert_eq!(host.words(), [("issued", P)], "the release waits");
    assert!(owes(&decode), "the chosen decode stays with its side");
    drop(decode);
    assert_eq!(host.words(), [("released", P)]);
}

/// Releasing an unsent prefill early would give up the still-chosen decode.
#[test]
fn a_prefill_side_dropped_unsent_holds_its_release_for_the_decodes_word() {
    let host = Host::of_pairs();
    let (prefill, mut decode) = host.pair(true);
    drop(prefill);
    assert_eq!(host.words(), [("issued", P)], "the release waits");
    decode.sent();
    let told = [("issued", D), ("sent", D), ("released", P)];
    assert_eq!(host.words(), told);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);
}

fn later(lists: WorkerLists<'_>) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, lists)
    }
}

fn sides_of(host: &Host, request: &PlaceRequest<'_>) -> (PlacementSide, PlacementSide) {
    let placement = host.engine.place(request).expect("a placement");
    let (prefill, decode) = placement.kept().sides();
    (prefill, decode.expect("a pair's decode side"))
}

/// A decode side asks its decode again once the prefill went out: the stage hears the decode's
/// issue at the call, its dispatch at its send. A prefill let go ahead of the call holds its end
/// for it, said behind the decode's issue with the span to its drop; one kept ends at its drop.
#[test]
fn a_decode_side_asks_its_decode_again_behind_its_prefills_send() {
    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (mut prefill, mut decode) = sides_of(&host, &request);
    prefill.sent();
    assert_eq!(host.words(), [("issued", P), ("sent", P)]);
    let taken = decode.decode_again(&request).expect("a decode");
    assert_eq!(taken.url(), host.workers[1].url());
    assert_eq!(host.words(), [("issued", D)]);
    drop(prefill);
    assert_eq!(host.words(), [("ended", P)]);
    decode.sent();
    drop(decode);
    assert_eq!(host.words(), [("sent", D), ("ended", D)]);

    let (mut prefill, mut decode) = sides_of(&host, &request);
    let start = Instant::now();
    prefill.sent();
    drop(prefill);
    let dropped = Instant::now();
    assert_eq!(host.words(), [("issued", P), ("sent", P)], "the end waits");
    thread::sleep(Duration::from_millis(20));
    decode.decode_again(&request).expect("a decode");
    let longest = dropped.duration_since(start).as_micros();
    host.prefills_end(&[("issued", D)], longest);
    decode.sent();
    drop(decode);
    assert_eq!(host.words(), [("sent", D), ("ended", D)]);
}

/// A shed leaves the original placement intact, so its decode dispatch still flushes the held end.
#[test]
fn a_second_ask_that_takes_no_decode_leaves_a_held_end_waiting() {
    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (mut prefill, mut decode) = sides_of(&host, &request);
    prefill.sent();
    drop(prefill);
    assert_eq!(host.words(), [("issued", P), ("sent", P)]);

    // Exclude every decode in the partner classes to force the second decision to shed.
    let alone = PartnerClasses::number(1, [&[0_u32; 0][..]]);
    let answer = decode.decode_again(&later(host.lists(&alone))).err();
    assert!(matches!(answer, Some(Unplaced::Shed { .. })), "{answer:?}");
    assert!(host.words().is_empty(), "the held end still waits");
    decode.sent();
    assert_eq!(host.words(), [("issued", D), ("sent", D), ("ended", P)]);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);
}

/// A decode asked again behind a prefill that never went out is refused by name, with nothing said:
/// the ask comes once the prefill's send was said. The prefill's held release still waits, and is
/// said behind the first decision's decode dispatch.
#[test]
fn a_refused_second_ask_leaves_an_unsent_prefills_release_waiting() {
    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (prefill, mut decode) = sides_of(&host, &request);
    drop(prefill);
    assert_eq!(host.words(), [("issued", P)], "the release waits");

    let refused = DecisionRefused::Decode(DecodeRefused::PrefillNotHeld);
    let answer = decode.decode_again(&request).err();
    assert_eq!(answer, Some(Unplaced::Refused(refused)));
    assert!(host.words().is_empty(), "the held release still waits");
    decode.sent();
    let told = [("issued", D), ("sent", D), ("released", P)];
    assert_eq!(host.words(), told);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);
}

/// The side answers the decode its second decision took, not the one that stood chosen: by that
/// call the host's decode list holds another worker alone. The placement holds that decode too.
#[test]
fn a_decode_side_answers_the_decode_its_second_decision_took() {
    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (mut prefill, mut decode) = sides_of(&host, &request);
    prefill.sent();
    assert_eq!(host.words(), [("issued", P), ("sent", P)]);

    let other = worker("decode-b", WorkerType::Decode);
    let moved = PublishedList::new(Arc::from([Arc::clone(&other)]));
    let WorkerLists::Pair(lists) = host.lists(&classes) else {
        panic!("a pair's lists");
    };
    let lists = PairLists {
        decode: moved.lent(),
        ..lists
    };
    let taken = decode.decode_again(&later(WorkerLists::Pair(lists)));
    assert_eq!(taken.expect("a decode").url(), other.url());
    assert_eq!(decode_held(&decode).as_deref(), Some(other.url()));
    assert_eq!(host.words(), [("issued", D)]);
}

#[test]
fn a_side_that_is_no_pairs_decode_side_is_refused_a_second_ask_by_name() {
    let refused = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (mut prefill, decode) = sides_of(&host, &request);
    prefill.sent();
    host.words();
    assert_eq!(prefill.decode_again(&request).err(), Some(refused));
    assert!(host.words().is_empty());
    drop((prefill, decode));
    host.words();

    let singles = Host::of_singles();
    let mut single = singles.single();
    single.sent();
    singles.words();
    assert_eq!(single.decode_again(&request).err(), Some(refused));
    assert!(singles.words().is_empty());
}

/// A side says whether its pair's decode stands chosen, the same on either side: true from the
/// first decision across the prefill's send, false from the call that took a decode or the decode's
/// send, and false for a pair booked whole or a single. The read says nothing to a stage.
#[test]
fn a_side_says_whether_its_pairs_decode_stands_chosen() {
    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (mut prefill, mut decode) = sides_of(&host, &request);
    assert!(prefill.decode_chosen() && decode.decode_chosen());
    prefill.sent();
    host.words();
    assert!(prefill.decode_chosen() && decode.decode_chosen());
    assert!(host.words().is_empty(), "the read says nothing");
    decode.decode_again(&request).expect("a decode");
    assert!(!prefill.decode_chosen() && !decode.decode_chosen());
    drop((prefill, decode));
    host.words();

    let (mut prefill, mut decode) = sides_of(&host, &request);
    prefill.sent();
    decode.sent();
    assert!(!prefill.decode_chosen() && !decode.decode_chosen());
    drop((prefill, decode));
    host.words();

    let (prefill, decode) = Host::of_pairs().pair(false);
    assert!(!prefill.decode_chosen() && !decode.decode_chosen());

    let singles = Host::of_singles();
    let single = singles.single();
    assert!(!single.decode_chosen());
}

#[test]
fn a_single_requests_one_side_says_its_placements_words() {
    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    drop(side);
    let single = Side::Single;
    let told = [("issued", single), ("sent", single), ("ended", single)];
    assert_eq!(host.words(), told);
    drop(host.single());
    assert_eq!(host.words(), [("issued", single), ("released", single)]);

    let plain = PolicySpec::preset("round_robin").expect("a built-in preset");
    let spec = AppliedSpec::validate(&plain).expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&host.workers[0])]);
    let members = PublishedList::new(list);
    let placement = placed(
        engine,
        &host.workers,
        WorkerLists::Single(members.lent()),
        false,
    );
    assert!(!placement.owes_events());
    let (mut side, none) = placement.sides();
    assert!(none.is_none());
    side.sent();
    drop(side);
    assert!(host.words().is_empty());
}

/// A side answers the label of the profile that picked it, as the call that placed the request
/// wrote it: the first profile for the prefill, the binding's decode profile for the decode, or the
/// first for both where no call wrote one. A single's side answers its placement's label.
#[test]
fn a_side_answers_the_label_of_the_profile_that_picked_it() {
    let host = Host::of_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = PlaceRequest::of(MODEL, host.lists(&classes));
    let placement = host.engine.place(&request).expect("a placement");
    let labels = (placement.profile, placement.decode_profile);
    assert_eq!(labels, ("prefill", Some("decode")));
    let (prefill, decode) = placement.kept().sides();
    let decode = decode.expect("a pair's decode side");
    assert_eq!((prefill.profile(), decode.profile()), ("prefill", "decode"));

    let (prefill, decode) = host.pair(false);
    assert_eq!(
        (prefill.profile(), decode.profile()),
        ("prefill", "prefill")
    );

    let host = Host::of_singles();
    assert_eq!(host.single().profile(), "round_robin");
}

#[test]
fn a_sides_label_stands_where_no_stage_takes_an_end() {
    without_an_end(a_side_answers_the_label_of_the_profile_that_picked_it);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "names a decode worker where it is a pair's, and nowhere else")]
fn a_pairs_placement_with_its_decode_taken_out_stops_a_debug_build() {
    let host = Host::of_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let lists = host.lists(&classes);
    let mut placement = placed(host.engine, &host.workers, lists, false);
    drop(placement.decode.take());
    drop(placement.sides());
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "names a decode worker where it is a pair's, and nowhere else")]
fn a_single_requests_placement_with_a_decode_written_in_stops_a_debug_build() {
    let host = Host::of_singles();
    let lists = WorkerLists::Single(host.lists[0].lent());
    let mut placement = placed(host.engine, &host.workers, lists, false);
    placement.decode = Some(Arc::clone(&host.workers[1]));
    drop(placement.sides());
}

/// A pair of which nothing is owed holds no lease (its document takes no lease events, its request
/// states no later decode), yet its placement answers two sides: a placement is a pair's where it
/// names a decode worker. Each side keeps its own worker's placement and tells nothing.
#[test]
fn a_pair_that_holds_no_lease_answers_two_sides_that_tell_nothing() {
    TAKES.set(EventSet::NONE);
    let host = Host::of_pairs();
    TAKES.set(EventSet::LEASE);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let placement = placed(host.engine, &host.workers, host.lists(&classes), false);
    assert!(!placement.owes_events(), "no stage takes a word of it");
    assert!(placement.decode.is_some(), "it names its decode worker");
    let (mut prefill, decode) = placement.sides();
    let mut decode = decode.expect("a pair's decode side");
    for side in [&mut prefill, &mut decode] {
        let alone = matches!(side.kept, Kept::Own(Of::Whole(_)));
        assert!(alone, "nothing is shared, and no handle is told");
        assert!(!owes(side) && !side.decode_chosen());
        side.sent();
        let end = side.side_end();
        assert!(end.is_empty());
        end.reported(read(200, TransportClass::Ok));
    }
    let request = later(host.lists(&classes));
    let refused = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    assert_eq!(decode.decode_again(&request).err(), Some(refused));
    drop((prefill, decode));
    let request = PlaceRequest::of(MODEL, host.lists(&classes));
    let placement = host.engine.place(&request).expect("a placement");
    assert!(!placement.owes_events());
    let (prefill, decode) = placement.kept().sides();
    let decode = decode.expect("a pair's decode side");
    assert_eq!((prefill.profile(), decode.profile()), ("prefill", "decode"));
    drop((prefill, decode));
    assert!(host.words().is_empty(), "nobody is told");
}

#[test]
fn a_pairs_two_sides_speak_from_two_threads() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<PlacementSide>();

    let host = Host::of_pairs();
    for round in 0..64 {
        let (mut prefill, mut decode) = host.pair(round % 2 == 0);
        let first = thread::spawn(move || prefill.sent());
        let second = thread::spawn(move || decode.sent());
        first.join().expect("the prefill's thread");
        second.join().expect("the decode's thread");
        let words = host.words();
        let of = |side| words.0.iter().filter(move |word| word.1 == side);
        for side in [P, D] {
            let told: Vec<_> = of(side).map(|word| word.0).collect();
            let said = heard_of(&["issued", "sent", "ended"], |word| *word);
            assert_eq!(told, said, "{side:?}: {words:?}");
        }
    }
}

/// Run the same event-order checks with each side owning its placement and no listeners for ends.
#[test]
fn a_pairs_words_stand_where_no_stage_takes_an_end() {
    let cases: [fn(); 10] = [
        each_side_of_a_pair_says_its_dispatch_and_its_end_at_its_drop,
        a_side_dropped_unsent_is_released_by_name,
        a_prefill_side_dropped_first_holds_its_end_for_the_decodes_word,
        a_decode_side_dropped_unsent_ends_the_pair_behind_a_held_prefill,
        a_prefill_side_dropped_unsent_holds_its_release_for_the_decodes_word,
        a_decode_side_asks_its_decode_again_behind_its_prefills_send,
        a_second_ask_that_takes_no_decode_leaves_a_held_end_waiting,
        a_refused_second_ask_leaves_an_unsent_prefills_release_waiting,
        a_side_says_whether_its_pairs_decode_stands_chosen,
        a_pairs_two_sides_speak_from_two_threads,
    ];
    for case in cases {
        without_an_end(case);
    }
    without_an_end(|| {
        let (prefill, decode) = Host::of_pairs().pair(false);
        let own = |side: &PlacementSide| matches!(side.kept, Kept::Own(_));
        assert!(own(&prefill) && own(&decode));
    });
    let (prefill, decode) = Host::of_pairs().pair(false);
    let told = |side: &PlacementSide| matches!(side.kept, Kept::Told(_));
    assert!(told(&prefill) && told(&decode), "the cases above share it");
}

/// An outcome as an answer's reader states it, naming a side, a served worker and a span that are
/// not the side's: the side writes all three over.
fn read(status: u16, class: TransportClass) -> Outcome {
    Outcome {
        side: Side::Encode,
        served: WorkerId(9),
        ttft_micros: 11,
        tokens_in: 12,
        tokens_out: 13,
        duration_micros: 7,
        ..Outcome::reported(status, class)
    }
}

fn one_end(host: &Host) -> Outcome {
    let ends = host.ends();
    let [end] = ends[..] else {
        panic!("one end is heard: {ends:?}");
    };
    end
}

/// A side ends with the outcome a handle on its end reported, said once when the side and handle
/// are both gone, under the side's own name and worker, spanning its dispatch to the report. A
/// streamed answer's reader reports while the side is kept, a whole answer's behind its drop.
#[test]
fn a_side_ends_with_the_outcome_its_handle_reported() {
    let host = Host::of_singles();
    let single = Side::Single;
    let served = worker_id(host.workers[0].as_ref());
    let sent = [("issued", single), ("sent", single)];

    let mut side = host.single();
    let end = side.side_end();
    assert!(!end.is_empty());
    let start = Instant::now();
    side.sent();
    thread::sleep(Duration::from_millis(20));
    end.reported(read(200, TransportClass::Ok));
    let reported = Instant::now();
    thread::sleep(Duration::from_millis(20));
    drop(side);
    assert_eq!(host.words(), sent, "the end waits for the handle");
    drop(end);
    let heard = one_end(&host);
    let span = heard.duration_micros;
    let longest = reported.duration_since(start).as_micros();
    assert!(span >= 20_000, "{span}: the span from the dispatch");
    assert!(u128::from(span) <= longest, "{span} over {longest}");
    let stated = Outcome {
        side: single,
        served,
        duration_micros: span,
        ..read(200, TransportClass::Ok)
    };
    assert_eq!(heard, stated);
    assert_eq!(host.words(), [("ended", single)]);

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    drop(side);
    end.reported(read(503, TransportClass::ServerError));
    assert_eq!(host.words(), sent, "the end waits for the handle");
    drop(end);
    let heard = one_end(&host);
    assert_eq!(
        (heard.status, heard.class),
        (503, TransportClass::ServerError)
    );
    assert_eq!(host.words(), [("ended", single)]);

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.reported(read(404, TransportClass::ClientError));
    drop(end);
    assert_eq!(host.words(), sent, "the end waits for the side");
    drop(side);
    assert_eq!(one_end(&host).status, 404);
    assert_eq!(host.words(), [("ended", single)]);
}

/// A clone keeps the end alive, and dropping a silent handle preserves the reported outcome.
#[test]
fn the_last_report_of_a_sides_handles_stands() {
    let host = Host::of_singles();
    let single = Side::Single;
    let mut side = host.single();
    side.sent();
    let first = side.side_end();
    let second = first.clone();
    let silent = side.side_end();
    first.reported(read(502, TransportClass::ServerError));
    second.reported(read(200, TransportClass::Ok));
    drop(side);
    drop(first);
    drop(silent);
    assert_eq!(host.words(), [("issued", single), ("sent", single)]);
    drop(second);
    assert_eq!(one_end(&host).status, 200);
    assert_eq!(host.words(), [("ended", single)]);
}

/// A later report wins unless it is a success following a failure.
#[test]
fn a_reported_failure_stands_against_a_later_good_report() {
    const GOOD: TransportClass = TransportClass::Ok;
    const SERVER: TransportClass = TransportClass::ServerError;
    let rows: [(&[(u16, TransportClass)], u16); 4] = [
        (&[(503, SERVER), (200, GOOD)], 503),
        (&[(200, GOOD), (503, SERVER), (200, GOOD)], 503),
        (&[(503, SERVER), (504, TransportClass::Timeout)], 504),
        (&[(200, GOOD), (204, GOOD)], 204),
    ];
    for (reports, stands) in rows {
        let host = Host::of_singles();
        let mut side = host.single();
        side.sent();
        let first = side.side_end();
        let second = first.clone();
        for (turn, &(status, class)) in reports.iter().enumerate() {
            let end = if turn % 2 == 0 { &first } else { &second };
            end.reported_unless_failed(read(status, class));
        }
        drop((side, first, second));
        assert_eq!(one_end(&host).status, stands, "{reports:?}");
    }
}

/// Like a placement's own end, an implicit dispatch gives the reported outcome a zero span.
#[test]
fn an_outcome_reported_of_an_unsent_side_says_its_send_first() {
    let host = Host::of_singles();
    let single = Side::Single;
    let side = host.single();
    let end = side.side_end();
    end.reported(read(502, TransportClass::ConnectFailed));
    drop(side);
    drop(end);
    let heard = one_end(&host);
    assert_eq!((heard.status, heard.duration_micros), (502, 0));
    let told = [("issued", single), ("sent", single), ("ended", single)];
    assert_eq!(host.words(), told);
}

/// A handle dropped with no report leaves a side's words as with no handle, said where the last
/// handle goes: a cancelled end spanning to the side's drop, or a release if it never went out.
#[test]
fn a_handle_dropped_with_no_report_leaves_a_dropped_sides_words() {
    let host = Host::of_singles();
    let single = Side::Single;
    let mut side = host.single();
    let start = Instant::now();
    side.sent();
    let end = side.side_end();
    let twin = end.clone();
    drop(side);
    let dropped = Instant::now();
    drop(end);
    let sent = [("issued", single), ("sent", single)];
    assert_eq!(host.words(), sent, "a handle is left");
    thread::sleep(Duration::from_millis(20));
    drop(twin);
    let heard = one_end(&host);
    let plain = Outcome {
        side: single,
        served: worker_id(host.workers[0].as_ref()),
        duration_micros: heard.duration_micros,
        ..Outcome::reported(0, TransportClass::Cancelled)
    };
    assert_eq!(heard, plain);
    let longest = dropped.duration_since(start).as_micros();
    let span = u128::from(heard.duration_micros);
    assert!(span <= longest, "{span} over {longest}");
    assert_eq!(host.words(), [("ended", single)]);

    let side = host.single();
    let end = side.side_end();
    drop(side);
    assert_eq!(host.words(), [("issued", single)], "a handle is left");
    drop(end);
    assert_eq!(host.words(), [("released", single)]);
}

/// A prefill's end with a handle left keeps the pair's order: where the handle goes while the
/// decode stands chosen, the end is held for the decode's word with the span to the prefill's drop;
/// where the decode's word comes first, it is said where the handle goes.
#[test]
fn a_prefills_end_with_a_handle_left_keeps_the_pairs_order() {
    let host = Host::of_pairs();
    let told = [("issued", P), ("sent", P), ("issued", D), ("sent", D)];

    let (mut prefill, mut decode) = host.pair(true);
    let start = Instant::now();
    prefill.sent();
    let end = prefill.side_end();
    drop(prefill);
    let dropped = Instant::now();
    thread::sleep(Duration::from_millis(20));
    drop(end);
    assert_eq!(host.words(), told[..2], "the end waits");
    decode.sent();
    let longest = dropped.duration_since(start).as_micros();
    host.prefills_end(&told[2..], longest);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);

    let (mut prefill, mut decode) = host.pair(true);
    prefill.sent();
    let end = prefill.side_end();
    drop(prefill);
    decode.sent();
    assert_eq!(host.words(), told, "a handle is left");
    drop(end);
    assert_eq!(host.words(), [("ended", P)]);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);
}

#[test]
fn each_side_of_a_pair_ends_with_its_own_handles_report() {
    let host = Host::of_pairs();
    let ids = host.workers.each_ref().map(|worker| worker_id(&**worker));
    let (mut prefill, mut decode) = host.pair(false);
    prefill.sent();
    thread::sleep(Duration::from_millis(20));
    let start = Instant::now();
    decode.sent();
    let (of_prefill, of_decode) = (prefill.side_end(), decode.side_end());
    drop((prefill, decode));
    let told = [("issued", P), ("issued", D), ("sent", P), ("sent", D)];
    assert_eq!(host.words(), told, "each end waits for its handle");
    of_decode.reported(read(200, TransportClass::Ok));
    of_prefill.reported(read(500, TransportClass::ServerError));
    let longest = start.elapsed().as_micros();
    drop(of_decode);
    drop(of_prefill);
    let ends = host.ends();
    let spans = ends.iter().map(|end| u128::from(end.duration_micros));
    let [of_decodes, of_prefills] = spans.collect::<Vec<_>>()[..] else {
        panic!("two ends are heard: {ends:?}");
    };
    assert!(of_decodes <= longest, "{of_decodes} over {longest}");
    assert!(
        of_prefills >= 20_000,
        "{of_prefills}: the prefill's own span"
    );
    let spanless = |end| Outcome {
        duration_micros: 7,
        ..end
    };
    let heard: Vec<_> = ends.into_iter().map(spanless).collect();
    let stated = [
        Outcome {
            side: D,
            served: ids[1],
            ..read(200, TransportClass::Ok)
        },
        Outcome {
            side: P,
            served: ids[0],
            ..read(500, TransportClass::ServerError)
        },
    ];
    assert_eq!(heard, stated);
    assert_eq!(host.words(), [("ended", D), ("ended", P)]);
}

/// A prefill's end a handle reported is held for the decode's word and said with its outcome and
/// report-time span: at the decode's dispatch, or at the drop of a decode never sent.
#[test]
fn a_reported_prefills_end_is_held_for_the_decodes_word() {
    let host = Host::of_pairs();
    let told = [("issued", P), ("sent", P), ("issued", D), ("sent", D)];

    let (mut prefill, mut decode) = host.pair(true);
    let start = Instant::now();
    prefill.sent();
    let end = prefill.side_end();
    end.reported(read(200, TransportClass::Ok));
    let reported = Instant::now();
    drop(prefill);
    drop(end);
    assert_eq!(host.words(), told[..2], "the end waits");
    thread::sleep(Duration::from_millis(20));
    decode.sent();
    let heard = one_end(&host);
    assert_eq!((heard.side, heard.status), (P, 200));
    let longest = reported.duration_since(start).as_micros();
    let span = u128::from(heard.duration_micros);
    assert!(span <= longest, "{span} over {longest}");
    let behind = [("issued", D), ("sent", D), ("ended", P)];
    assert_eq!(host.words(), behind);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);

    let (mut prefill, decode) = host.pair(true);
    prefill.sent();
    let end = prefill.side_end();
    end.reported(read(200, TransportClass::Ok));
    drop((prefill, end));
    assert_eq!(host.words(), told[..2], "the end waits");
    drop(decode);
    let heard = one_end(&host);
    assert_eq!((heard.side, heard.status), (P, 200));
    assert_eq!(host.words(), [("ended", P)]);
}

/// A prefill reported with no send, while its decode stands chosen, keeps the pair whole: its send
/// is said first and its end held for the decode side's word, as a sent prefill's is. The decode
/// still goes out under its lease.
#[test]
fn a_prefill_reported_with_no_send_leaves_its_chosen_decode() {
    let host = Host::of_pairs();
    let (prefill, mut decode) = host.pair(true);
    let end = prefill.side_end();
    end.reported(read(502, TransportClass::ConnectFailed));
    drop((prefill, end));
    let sent = [("issued", P), ("sent", P)];
    assert_eq!(host.words(), sent, "the send is said, and the end waits");
    assert!(owes(&decode), "the chosen decode stays");
    decode.sent();
    let heard = one_end(&host);
    let stated = (P, 502, TransportClass::ConnectFailed, 0);
    let told = (heard.side, heard.status, heard.class, heard.duration_micros);
    assert_eq!(told, stated);
    let behind = [("issued", D), ("sent", D), ("ended", P)];
    assert_eq!(host.words(), behind);
    drop(decode);
    assert_eq!(host.words(), [("ended", D)]);

    let host = Host::of_later_pairs();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = later(host.lists(&classes));
    let (prefill, mut decode) = sides_of(&host, &request);
    let end = prefill.side_end();
    end.reported(read(200, TransportClass::Ok));
    drop((prefill, end));
    assert_eq!(host.words(), sent, "the send is said, and the end waits");
    decode.decode_again(&request).expect("a decode");
    assert_eq!(one_end(&host).status, 200);
    assert_eq!(host.words(), [("issued", D), ("ended", P)]);
    decode.sent();
    drop(decode);
    assert_eq!(host.words(), [("sent", D), ("ended", D)]);
}

/// Where no stage takes an end a side keeps its placement by itself: its handle is empty and a
/// report through it says nothing. A side of a placement that holds no lease hands out an empty
/// handle under any document, and the default handle is empty.
#[test]
fn a_handle_is_empty_where_no_stage_takes_an_end() {
    assert!(SideEnd::default().is_empty());
    without_an_end(|| {
        let host = Host::of_singles();
        let single = Side::Single;
        let mut side = host.single();
        assert!(matches!(side.kept, Kept::Own(_)));
        let end = side.side_end();
        assert!(end.is_empty());
        side.sent();
        end.reported(read(200, TransportClass::Ok));
        drop(side);
        drop(end);
        assert_eq!(host.words(), [("issued", single), ("sent", single)]);
        drop(host.single());
        let released = [("issued", single), ("released", single)];
        assert_eq!(host.words(), released);

        let (prefill, decode) = Host::of_pairs().pair(false);
        assert!(prefill.side_end().is_empty() && decode.side_end().is_empty());
    });

    let host = Host::of_singles();
    let alone = Placement::alone(Arc::clone(&host.workers[0]), "round_robin");
    let (side, none) = alone.sides();
    assert!(none.is_none() && side.side_end().is_empty());
}

/// The placement's deciding document governs sharing across a change of end listeners.
#[test]
fn a_split_asks_the_document_its_placement_was_decided_under() {
    // Use separate stage registries so the new document cannot reuse the old picker.
    let under = |generation: u64, takes: EventSet| {
        let mut stages = StageRegistry::builtin();
        let added = stages.picker("hears", move || {
            Box::new(Hears {
                takes,
                words: Arc::default(),
                ends: Arc::default(),
            })
        });
        added.expect("a free name");
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = generation;
        let profile = document.profiles.get_mut("round_robin");
        profile.expect("the preset's profile").pick = "hears".into();
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        spec.expect("the stages hold the picker")
    };
    let workers = [
        worker("prefill", WorkerType::Prefill),
        worker("decode", WorkerType::Decode),
    ];
    let list = PublishedList::new(Arc::from([Arc::clone(&workers[0])]));
    let cases = [
        (EventSet::LEASE, NO_END, true),
        (NO_END, EventSet::LEASE, false),
    ];
    for (first, next, shared) in cases {
        let engine = InProcess::new(under(1, first));
        let engine: &'static InProcess = Box::leak(Box::new(engine));
        let lists = WorkerLists::Single(list.lent());
        let placement = placed(engine, &workers, lists, false);
        assert!(placement.owes_events());
        let applied = engine.apply(under(2, next));
        applied.expect("a number above the standing one");
        let (side, none) = placement.sides();
        assert!(none.is_none(), "a single request has one side");
        let told = matches!(side.kept, Kept::Told(_));
        assert_eq!(
            told, shared,
            "the document that decided takes an end: {shared}"
        );
        assert_eq!(side.side_end().is_empty(), !shared);
    }
}

#[test]
fn a_sides_handles_report_from_two_threads() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<SideEnd>();

    let host = Host::of_singles();
    for round in 0..64_u16 {
        let mut side = host.single();
        side.sent();
        let (first, second) = (side.side_end(), side.side_end());
        let reports = [(first, 200 + round), (second, 300 + round)].map(|(end, status)| {
            thread::spawn(move || end.reported(read(status, TransportClass::Ok)))
        });
        drop(side);
        for report in reports {
            report.join().expect("a reporting thread");
        }
        let status = one_end(&host).status;
        assert!([200 + round, 300 + round].contains(&status), "{status}");
        assert_eq!(host.words().len(), 3, "round {round}");
    }
}

/// A placement that tells its controller each side's end shares itself with the handles, even under
/// no lease and a document that takes no end. The controller is told the reported outcome once;
/// each end is owed until its side ends, and a side dropped with nothing reported tells nothing.
#[cfg(feature = "follower")]
#[tokio::test(start_paused = true)]
async fn the_sides_of_a_placement_that_tells_report_and_owe_until_their_ends() {
    use std::pin::pin;

    use tokio::time::timeout;
    use tokio_stream::StreamExt as _;

    use crate::service::{
        client::tests::{poll, Peer},
        proto::gateway_frame::Frame,
    };

    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let rows = [Some(WorkerId(7)), Some(WorkerId(9))];
    for leased in [true, false] {
        let mut host = None;
        without_an_end(|| host = Some(Host::of_pairs()));
        let host = host.expect("a host whose stage takes no end");
        let mut placement = if leased {
            let classes = PartnerClasses::number(1, [&[0_u32][..]]);
            placed(host.engine, &host.workers, host.lists(&classes), false)
        } else {
            let [prefill, decode] = host.workers.each_ref().map(Arc::clone);
            let mut alone = Placement::alone(prefill, "prefill");
            alone.decode = Some(decode);
            alone
        };
        assert_eq!(placement.owes_events(), leased);
        placement.tells(&peer.link, host.engine, rows);
        assert!(placement.owes_events(), "an end its controller is told");
        let (mut prefill, decode) = placement.sides();
        let mut decode = decode.expect("a pair's decode side");
        let pair = match &decode.kept {
            Kept::Told(told) => match &told.lock().of {
                Of::Shared(pair) => Arc::clone(pair),
                Of::Whole(_) => panic!("a pair that tells shares its one placement"),
            },
            Kept::Own(_) => panic!("a side that tells shares it with its handles"),
        };
        host.words();
        prefill.sent();
        decode.sent();
        let end = prefill.side_end();
        end.reported(read(503, TransportClass::ServerError));
        drop(prefill);
        assert!(
            poll(pin!(peer.reports.next())).is_pending(),
            "a handle stands"
        );
        drop(end);
        let said = timeout(Duration::from_secs(5), peer.reports.next()).await;
        let said = said.expect("the prefill's end is told in time");
        let Some(Frame::Completed(first)) = said.and_then(|report| report.frame) else {
            panic!("the prefill's end, told: leased {leased}");
        };
        assert_eq!((first.served, first.status), (7, 503));
        assert!(owes(&decode), "the decode's end is owed");
        drop(decode);
        let none = poll(pin!(peer.reports.next())).is_pending();
        assert!(none, "an end with no outcome tells nothing");
        assert!(!pair.lock().placement.owes_events(), "every side ended");
        let heard: &[(&'static str, Side)] = if leased {
            &[("sent", P), ("sent", D)]
        } else {
            &[]
        };
        assert_eq!(host.words(), *heard);
    }
}

/// The tokens a side's readers state through its handles ride the outcome the side ends with: each
/// call adds, so two readers' parts sum, a part stated behind the report rides too, and the
/// reporter's own tokens are added to. Each sum saturates.
#[test]
fn the_tokens_a_sides_readers_state_ride_its_outcome() {
    let host = Host::of_singles();
    let good = Outcome::reported(200, TransportClass::Ok);

    let mut side = host.single();
    side.sent();
    let (first, second) = (side.side_end(), side.side_end());
    first.add_tokens(7, 5);
    second.add_tokens(6, 4);
    first.reported(good);
    second.add_tokens(1, 1);
    drop((side, first, second));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_in, heard.tokens_out), (14, 10));
    assert_eq!((heard.status, heard.class), (200, TransportClass::Ok));

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_tokens(7, 5);
    end.reported(read(200, TransportClass::Ok));
    drop((side, end));
    let heard = one_end(&host);
    let wrote = read(200, TransportClass::Ok);
    let summed = (wrote.tokens_in + 7, wrote.tokens_out + 5);
    assert_eq!((heard.tokens_in, heard.tokens_out), summed);

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_tokens(u32::MAX - 1, u32::MAX);
    end.add_tokens(5, 5);
    end.reported(good);
    drop((side, end));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_in, heard.tokens_out), (u32::MAX, u32::MAX));
}

/// A side that ends with no outcome states no tokens, whatever its readers stated: a cancelled end
/// has no measure.
#[test]
fn a_side_that_ends_with_no_outcome_states_no_tokens() {
    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_tokens(7, 5);
    drop((side, end));
    let heard = one_end(&host);
    assert_eq!((heard.class, heard.status), (TransportClass::Cancelled, 0));
    assert_eq!((heard.tokens_in, heard.tokens_out), (0, 0));
}

/// The time to a first token a side's reader states rides the outcome it ends with, saturating. A
/// side dropped unreported behind one ends cancelled with it alone.
#[test]
fn the_time_to_a_first_token_a_sides_reader_states_rides_its_outcome() {
    let host = Host::of_singles();
    let good = Outcome::reported(200, TransportClass::Ok);
    let dispatched = Instant::now();

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.state_ttft(dispatched, dispatched + Duration::from_micros(1500));
    end.reported(good);
    drop((side, end));
    assert_eq!(one_end(&host).ttft_micros, 1500);

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.state_ttft(dispatched, dispatched + Duration::from_secs(5_000));
    end.reported(good);
    drop((side, end));
    assert_eq!(one_end(&host).ttft_micros, u32::MAX);

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_tokens(5, 3);
    end.add_cached_tokens(2);
    end.state_ttft(dispatched, dispatched + Duration::from_micros(1500));
    drop((side, end));
    let heard = one_end(&host);
    let tokens = (heard.tokens_in, heard.tokens_out, heard.tokens_cached);
    assert_eq!(
        (heard.class, heard.ttft_micros, tokens),
        (TransportClass::Cancelled, 1500, (0, 0, 0))
    );
}

/// Of the times to a first token a side's readers state, the least stands in any order, and one
/// under a microsecond is not the zero that states none.
#[test]
fn the_least_time_to_a_first_token_stated_stands_and_no_positive_one_reads_as_none() {
    let host = Host::of_singles();
    let ended_stating = |times: &[Duration]| {
        let mut side = host.single();
        side.sent();
        let end = side.side_end();
        let dispatched = Instant::now();
        for &ttft in times {
            end.state_ttft(dispatched, dispatched + ttft);
        }
        end.reported(Outcome::reported(200, TransportClass::Ok));
        drop((side, end));
        one_end(&host).ttft_micros
    };
    let (ms, us) = (Duration::from_millis, Duration::from_micros);
    assert_eq!(ended_stating(&[ms(500), ms(10)]), 10_000);
    assert_eq!(ended_stating(&[Duration::ZERO, us(300)]), 300);
    assert_eq!(ended_stating(&[Duration::from_nanos(500), us(300)]), 1);
}

/// An end carrying a stated time to a first token is said no earlier than that token's read, so
/// its span covers the time: a failure or a good end reported before the read, or a cancel.
#[test]
fn an_end_carrying_a_stated_first_token_spans_that_tokens_read() {
    let host = Host::of_singles();
    let good = Outcome::reported(200, TransportClass::Ok);
    let a_minute = 60_000_000;
    // (row, the outcome reported ahead of the read, the time the end carries)
    let rows = [
        (
            "failure",
            Some(Outcome::reported(500, TransportClass::ServerError)),
            a_minute,
        ),
        ("good", Some(good), a_minute),
        ("cancel", None, a_minute),
        (
            "the reporter's own time",
            Some(Outcome {
                ttft_micros: 7,
                ..good
            }),
            7,
        ),
    ];
    for (row, reported, ttft_micros) in rows {
        let mut side = host.single();
        side.sent();
        let dispatched = Instant::now();
        let end = side.side_end();
        if let Some(outcome) = reported {
            end.reported(outcome);
        }
        end.state_ttft(dispatched, dispatched + Duration::from_secs(60));
        drop((side, end));
        let heard = one_end(&host);
        assert_eq!(heard.ttft_micros, ttft_micros, "{row}");
        let spans_the_read = heard.duration_micros >= a_minute;
        assert_eq!(spans_the_read, ttft_micros == a_minute, "{row}");
    }
}

/// Cached tokens follow the same saturating addition rule and are not clamped to input.
#[test]
fn the_cached_tokens_a_sides_readers_state_ride_its_outcome() {
    let host = Host::of_singles();
    let good = Outcome::reported(200, TransportClass::Ok);

    let mut side = host.single();
    side.sent();
    let (first, second) = (side.side_end(), side.side_end());
    first.add_tokens(7, 5);
    first.add_cached_tokens(3);
    second.add_cached_tokens(2);
    first.reported(good);
    second.add_cached_tokens(1);
    drop((side, first, second));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_in, heard.tokens_cached), (7, 6));

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_cached_tokens(4);
    let mut wrote = good;
    wrote.tokens_cached = 9;
    end.reported(wrote);
    drop((side, end));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_in, heard.tokens_cached), (0, 13));

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_cached_tokens(u32::MAX - 1);
    end.add_cached_tokens(5);
    end.reported(good);
    drop((side, end));
    assert_eq!(one_end(&host).tokens_cached, u32::MAX);
}

/// A side whose readers state no cached part ends with none: its input counts as uncached, whole.
/// So does a side that ends with no outcome.
#[test]
fn a_side_with_no_cached_part_stated_or_no_outcome_states_none() {
    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_tokens(7, 5);
    end.reported(Outcome::reported(200, TransportClass::Ok));
    drop((side, end));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_in, heard.tokens_cached), (7, 0));

    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    end.add_cached_tokens(4);
    drop((side, end));
    let heard = one_end(&host);
    let stated = (heard.class, heard.tokens_cached);
    assert_eq!(stated, (TransportClass::Cancelled, 0));
}

/// The side and its three sums must fit in two words beside its first token.
#[test]
fn a_sides_shared_state_holds_its_side_and_sums_in_two_words() {
    let rest = size_of::<Of>()
        + size_of::<Option<End>>()
        + size_of::<Option<Instant>>()
        + size_of::<Option<(u32, Instant)>>();
    assert_eq!(size_of::<Told>(), rest + 16);
}

/// The host states pair totals on the decode, leaving the prefill's counts empty.
#[test]
fn each_side_of_a_pair_carries_the_tokens_its_own_handle_stated() {
    let host = Host::of_pairs();
    let good = Outcome::reported(200, TransportClass::Ok);
    let (mut prefill, mut decode) = host.pair(false);
    prefill.sent();
    decode.sent();
    let (of_prefill, of_decode) = (prefill.side_end(), decode.side_end());
    drop((prefill, decode));
    of_decode.add_tokens(7, 5);
    of_decode.reported(good);
    of_prefill.reported(good);
    drop(of_decode);
    drop(of_prefill);
    let ends = host.ends();
    let stated = ends
        .iter()
        .map(|end| (end.side, end.tokens_in, end.tokens_out));
    assert_eq!(stated.collect::<Vec<_>>(), [(D, 7, 5), (P, 0, 0)]);
}

#[test]
fn a_pairs_cached_part_rides_its_decodes_end() {
    let host = Host::of_pairs();
    let good = Outcome::reported(200, TransportClass::Ok);
    let (mut prefill, mut decode) = host.pair(false);
    prefill.sent();
    decode.sent();
    let (of_prefill, of_decode) = (prefill.side_end(), decode.side_end());
    drop((prefill, decode));
    of_decode.add_tokens(7, 5);
    of_decode.add_cached_tokens(4);
    of_decode.reported(good);
    of_prefill.reported(good);
    drop(of_decode);
    drop(of_prefill);
    let ends = host.ends();
    let stated = ends.iter().map(|end| (end.side, end.tokens_cached));
    assert_eq!(stated.collect::<Vec<_>>(), [(D, 4), (P, 0)]);
}

/// The readers of a shared end each add their cached part: the parts sum in the outcome the last
/// reader's report ends the request with, and one stated behind the handle's taking is dropped.
#[test]
fn the_readers_of_a_shared_end_each_add_their_cached_part() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::tracking::{RequestEnd, SharedEnd};

    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    let worker = Arc::clone(&host.workers[0]);
    let guard = WorkerLoadGuard::with_key(worker, None).keeping(Box::new(side));
    let shared = SharedEnd::among(RequestEnd::of(&guard));
    let (first, second) = (shared.reader(), shared.reader());
    first.add_cached_tokens(3);
    assert!(first.take(false).is_empty());
    second.add_cached_tokens(2);
    let end = second.take(false);
    end.report(200, || true);
    shared.add_cached_tokens(9);
    drop((end, guard));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_cached, heard.status), (5, 200));
}

/// The readers of a shared end each add their part: the parts sum in the outcome the last reader's
/// report ends the request with, and one stated behind the handle's taking is dropped.
#[test]
fn the_readers_of_a_shared_end_each_add_their_part() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::tracking::{RequestEnd, SharedEnd};

    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    let worker = Arc::clone(&host.workers[0]);
    let guard = WorkerLoadGuard::with_key(worker, None).keeping(Box::new(side));
    let shared = SharedEnd::among(RequestEnd::of(&guard));
    let (first, second) = (shared.reader(), shared.reader());
    first.add_tokens(6, 5);
    assert!(
        first.take(false).is_empty(),
        "the good end is the last reader's"
    );
    second.add_tokens(7, 4);
    let end = second.take(false);
    assert!(!end.is_empty());
    end.report(200, || true);
    shared.add_tokens(9, 9);
    drop((end, guard));
    let heard = one_end(&host);
    assert_eq!((heard.tokens_in, heard.tokens_out), (13, 9));
    assert_eq!((heard.status, heard.class), (200, TransportClass::Ok));
}

/// A sibling still open behind another reader's failure can still state its first-token time.
#[test]
fn a_shared_ends_time_to_a_first_token_stands_behind_a_siblings_failure() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::tracking::{RequestEnd, SharedEnd};

    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    let worker = Arc::clone(&host.workers[0]);
    let guard = WorkerLoadGuard::with_key(worker, None).keeping(Box::new(side));
    let shared = SharedEnd::among(RequestEnd::of(&guard));
    let (first, second) = (shared.reader(), shared.reader());
    let end = first.take(true);
    end.report(500, || true);
    let dispatched = Instant::now();
    second.state_ttft(dispatched, dispatched + Duration::from_micros(1500));
    assert!(second.take(false).is_empty());
    shared.state_ttft(dispatched, dispatched + Duration::from_micros(200));
    drop((end, guard));
    let heard = one_end(&host);
    assert_eq!(
        (heard.class, heard.status, heard.ttft_micros),
        (TransportClass::ServerError, 500, 1500)
    );
}

/// A live first token stated behind a sibling's failure keeps the failure status and advances the
/// recorded end so `duration_micros` is no shorter than `ttft_micros`.
#[test]
fn a_failed_shared_end_advances_its_duration_to_a_later_first_token() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::tracking::{RequestEnd, SharedEnd};

    let host = Host::of_singles();
    let mut side = host.single();
    side.sent();
    let dispatched = Instant::now();
    let worker = Arc::clone(&host.workers[0]);
    let guard = WorkerLoadGuard::with_key(worker, None).keeping(Box::new(side));
    let shared = SharedEnd::among(RequestEnd::of(&guard));
    let (first, second) = (shared.reader(), shared.reader());
    let end = first.take(true);
    end.report(500, || true);
    thread::sleep(Duration::from_millis(20));
    second.state_ttft(dispatched.elapsed());
    assert!(second.take(false).is_empty());
    drop((end, guard));
    let heard = one_end(&host);
    assert_eq!(
        (heard.class, heard.status),
        (TransportClass::ServerError, 500)
    );
    assert!(
        heard.ttft_micros >= 20_000,
        "ttft {} < 20ms",
        heard.ttft_micros
    );
    assert!(
        heard.ttft_micros <= heard.duration_micros,
        "ttft {} > duration {}",
        heard.ttft_micros,
        heard.duration_micros
    );
}

/// `state_ttft_at` advances an already-recorded end only for a winning token read after it,
/// leaving earlier reads at the failure instant and covering unreported drops as well.
#[test]
fn state_ttft_at_tracks_the_contributing_tokens_actual_read() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::tracking::{RequestEnd, SharedEnd};

    let host = Host::of_singles();
    let start = Instant::now();
    let mut side = host.single();
    side.sent();
    let worker = Arc::clone(&host.workers[0]);
    let guard = WorkerLoadGuard::with_key(worker, None).keeping(Box::new(side));
    let shared = SharedEnd::among(RequestEnd::of(&guard));
    let (first, second, third) = (shared.reader(), shared.reader(), shared.reader());
    let end = first.take(true);
    end.report(500, || true);
    let after_report = Instant::now();
    // A later winning read advances the end; a slower sibling read does not move it further.
    second.state_ttft_at(
        Duration::from_millis(50),
        after_report + Duration::from_millis(50),
    );
    third.state_ttft_at(
        Duration::from_millis(90),
        after_report + Duration::from_millis(90),
    );
    assert!(second.take(false).is_empty());
    assert!(third.take(false).is_empty());
    drop((end, guard));
    let heard = one_end(&host);
    let cap = (after_report + Duration::from_millis(50))
        .duration_since(start)
        .as_micros();
    assert_eq!(
        (heard.class, heard.status, heard.ttft_micros),
        (TransportClass::ServerError, 500, 50_000)
    );
    assert!(
        heard.duration_micros >= 50_000 && u128::from(heard.duration_micros) <= cap,
        "duration {} not in [50_000, {cap}]",
        heard.duration_micros
    );

    // A token read before the failure leaves the failure timestamp untouched.
    let start = Instant::now();
    let mut side = host.single();
    side.sent();
    let worker = Arc::clone(&host.workers[0]);
    let guard = WorkerLoadGuard::with_key(worker, None).keeping(Box::new(side));
    let shared = SharedEnd::among(RequestEnd::of(&guard));
    let (first, second) = (shared.reader(), shared.reader());
    let end = first.take(true);
    end.report(500, || true);
    let after_report = Instant::now();
    let earlier = start
        .checked_sub(Duration::from_millis(10))
        .unwrap_or(start);
    second.state_ttft_at(Duration::from_micros(500), earlier);
    assert!(second.take(false).is_empty());
    drop((end, guard));
    let heard = one_end(&host);
    let report_cap = after_report.duration_since(start).as_micros();
    assert_eq!(
        (heard.class, heard.status, heard.ttft_micros),
        (TransportClass::ServerError, 500, 500)
    );
    assert!(
        u128::from(heard.duration_micros) <= report_cap,
        "duration {} exceeded report span {report_cap}",
        heard.duration_micros
    );

    // A dropped unreported side also advances its end to a later contributing read.
    let mut side = host.single();
    side.sent();
    let end = side.side_end();
    drop(side);
    let later = Instant::now() + Duration::from_millis(30);
    end.state_ttft_at(Duration::from_millis(30), later);
    drop(end);
    let heard = one_end(&host);
    assert_eq!(
        (heard.class, heard.ttft_micros),
        (TransportClass::Cancelled, 30_000)
    );
    assert!(
        heard.duration_micros >= 30_000,
        "duration {} < 30_000",
        heard.duration_micros
    );
}
