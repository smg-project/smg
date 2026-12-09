//! The cases of a single request asked first whether it states a key of
//! its place's sessions rule ([`key_ahead`]): which documents have the call
//! ask that first, that a request with no key is placed where a decision
//! places it, with no lease and on one read of its worker, that a request
//! with a key is decided by its rule with its key derived once, and which
//! requests are asked a decision as under any document.

use super::*;
use crate::{
    engine::{
        decision_engine::DecisionRefused, in_process::document::SingleFirst,
        sticky_sessions::SessionVerdict,
    },
    tracking::lease::LeaseId,
};

/// The four assignments a sessions rule states.
const ASSIGNMENTS: [Assignment; 4] = [
    Assignment::Delegate,
    Assignment::Random,
    Assignment::MinLoad,
    Assignment::MinGroup,
];

/// `preset` with the stock sessions rule on its one binding, by
/// `assignment`: the rule of the preset `manual`, which a gateway's routing
/// settings write for its sticky override. The rule's key is the value of
/// [`MANUAL_SESSION_HEADER`].
fn under_rule(preset: &str, assignment: Assignment) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let rule = manual.rule(0).cloned();
    let mut rule = rule.expect("the stock rule");
    rule.assignment = assignment;
    document.set_rule(0, Some(rule));
    document.generation = 1;
    document
}

/// The round robin under the stock rule by `delegate`, as its host holds it.
fn ruled() -> &'static InProcess {
    hosted(engine_of(&under_rule("round_robin", Assignment::Delegate)))
}

/// What the document in force on `engine` has a single request over a list
/// asked first.
fn first_under(engine: &InProcess) -> SingleFirst {
    engine.in_force().single_first
}

/// Whether the session table alone takes a word of a lease under `engine`.
fn table_alone(engine: &InProcess) -> bool {
    let document = engine.in_force();
    document.hears_leases() && !document.hears_leases_of(SessionVerdict::None)
}

/// The place in `list` of the worker `placement` names.
fn place_in(list: &[Arc<dyn Worker>], placement: &Placement<'_>) -> usize {
    let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    list.iter().position(taken).expect("a worker of the list")
}

/// `request` asked through the call, which asks its key first (`ahead`),
/// or asked a decision at once.
fn asked<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
    lent: LentList<'_>,
    ahead: bool,
) -> Result<Placement<'a>, Unplaced> {
    if ahead {
        engine.place(request)
    } else {
        single(engine.loaded(), request, Some(lent), &mut Call::default())
    }
}

/// Headers as pairs, with how many times the rule's source was read. With
/// `slow` each read of that source takes two milliseconds, and with
/// `panics` it panics.
struct Counted<'a> {
    carried: &'a [(&'a str, &'a str)],
    reads: Cell<u32>,
    slow: bool,
    panics: bool,
}

impl<'a> Counted<'a> {
    const fn of(carried: &'a [(&'a str, &'a str)]) -> Self {
        Self {
            carried,
            reads: Cell::new(0),
            slow: false,
            panics: false,
        }
    }
}

impl HeaderRead for Counted<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == MANUAL_SESSION_HEADER {
            assert!(!self.panics, "this reader panics");
            self.reads.set(self.reads.get() + 1);
            if self.slow {
                thread::sleep(Duration::from_millis(2));
            }
        }
        let (_, value) = self.carried.iter().find(|(held, _)| *held == name)?;
        Some(value.as_bytes())
    }
}

/// A picker that places by itself and takes `hears` of a lease's words. Its
/// pick alone names the first worker its list keeps. Its whole decision
/// names the workers the filters keep, in the list's order, and is counted
/// in `decisions`. With `turns` it marks every worker of `list` not ready
/// behind the reads that kept them.
#[derive(Debug)]
struct First {
    hears: EventSet,
    turns: bool,
    list: Arc<[Arc<dyn Worker>]>,
    decisions: Arc<AtomicU32>,
}

impl Lifecycle for First {
    fn hears(&self) -> EventSet {
        self.hears
    }
}

impl Picker for First {
    fn name(&self) -> &'static str {
        "first"
    }

    // A picker that places by itself refuses by no report.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        (0..pool.rows).find(|&place| keep(place))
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
        self.decisions.fetch_add(1, atomic::Ordering::Relaxed);
        push_drawn(candidates, kept, out);
        if self.turns {
            for worker in self.list.iter() {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
    }
}

/// The `random` preset under the stock rule by `delegate`, with [`First`]
/// in its pick's place over `list`, and the count of its whole decisions.
fn first_of(
    hears: EventSet,
    turns: bool,
    list: &Arc<[Arc<dyn Worker>]>,
) -> (&'static InProcess, Arc<AtomicU32>) {
    let list = Arc::clone(list);
    let decisions = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&decisions);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("first", move || {
        Box::new(First {
            hears,
            turns,
            list: Arc::clone(&list),
            decisions: Arc::clone(&counted),
        })
    });
    added.expect("a free name");
    let mut document = under_rule("random", Assignment::Delegate);
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "first".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (hosted(engine), decisions)
}

/// A document has a request's key asked first where its session table
/// alone takes a word of a lease, it keeps no sample, and one pick decides
/// every single place for a request that states no key. So under the stock
/// rule on each of the three presets one pick decides, by each assignment,
/// under the preset `manual`, and where a binding that names the rule
/// stands ahead of one that states none. A sample kept has a decision
/// asked, and so has a stage that takes a word of a lease beside the
/// table, and a place that asks more than a pick of a request with no key:
/// a profile that asks a whole decision, and a binding that lists labels,
/// under the rule or beside it.
#[test]
fn a_document_whose_table_alone_takes_a_word_has_a_key_asked_first() {
    for name in ["round_robin", "random", "passthrough"] {
        for assignment in ASSIGNMENTS {
            let engine = engine_of(&under_rule(name, assignment));
            assert!(table_alone(&engine), "{name} under {assignment:?}");
            let first = first_under(&engine);
            assert_eq!(first, SingleFirst::Key, "{name} under {assignment:?}");
        }
    }
    let stock = preset("manual");
    assert!(table_alone(&stock), "manual");
    assert_eq!(first_under(&stock), SingleFirst::Key, "manual");
    let plain = PolicySpec::preset("round_robin").expect("a built-in preset");
    let beside = engine_of(&ruled_ahead(plain));
    assert!(table_alone(&beside), "a rule ahead of a binding with none");
    assert_eq!(first_under(&beside), SingleFirst::Key);

    let mut sampled = under_rule("round_robin", Assignment::Delegate);
    sampled.explain.sample = 1;
    let sampled = engine_of(&sampled);
    assert!(table_alone(&sampled), "a sample takes no word");
    assert_eq!(first_under(&sampled), SingleFirst::Decision, "a sample");

    let list = pool(2);
    let (silent, _) = first_of(EventSet::NONE, false, &list);
    assert!(table_alone(silent), "the picker takes no word");
    assert_eq!(first_under(silent), SingleFirst::Key);
    let (hearing, _) = first_of(EventSet::LEASE, false, &list);
    assert!(!table_alone(hearing), "the picker takes a lease's words");
    let first = first_under(hearing);
    assert_eq!(first, SingleFirst::Decision, "a stage's word");

    for name in ["least_load", "cache_aware"] {
        let engine = engine_of(&under_rule(name, Assignment::Delegate));
        assert_eq!(first_under(&engine), SingleFirst::Decision, "{name}");
    }

    // A binding that lists labels holds its request to the workers that
    // carry them: one pick of the whole list would step past them.
    let gold = || vec!["tier=gold".to_owned()];
    let catalog = StageRegistry::builtin().holding_labels();
    let first_holding = |document: &PolicySpec| {
        let applied = AppliedSpec::validate_in(document, &catalog, &[]);
        first_under(&InProcess::new(applied.expect("a host that holds labels")))
    };
    let mut labelled = under_rule("round_robin", Assignment::Delegate);
    labelled.view.labels = gold();
    labelled.bindings[0].labels = gold();
    let first = first_holding(&labelled);
    assert_eq!(first, SingleFirst::Decision, "labels under the rule");
    let plain = PolicySpec::preset("round_robin").expect("a built-in preset");
    let mut labelled = ruled_ahead(plain);
    labelled.view.labels = gold();
    labelled.bindings[1].labels = gold();
    let first = first_holding(&labelled);
    assert_eq!(first, SingleFirst::Decision, "labels beside the rule");
}

/// A request with no key is picked, and no decision is made of it: under a
/// picker that counts its whole decisions, twelve such requests count
/// none, asked through the call as asked a decision at once. A request
/// that states a key is its rule's, and counts one.
#[test]
fn a_request_with_no_key_has_no_decision_made_of_it() {
    for ahead in [true, false] {
        let list = pool(3);
        let (engine, decisions) = first_of(EventSet::NONE, false, &list);
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        for _ in 0..12 {
            let placement = asked(engine, &request, lent, ahead);
            let placement = placement.expect("a placement");
            assert_eq!(place_in(&list, &placement), 0, "the first kept");
        }
        let made = decisions.load(atomic::Ordering::Relaxed);
        assert_eq!(made, 0, "ahead: {ahead}: no whole decision");
        let carried = [(MANUAL_SESSION_HEADER, "talk-1")];
        let keyed = PlaceRequest {
            headers: &carried,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        drop(asked(engine, &keyed, lent, ahead).expect("a placement"));
        let made = decisions.load(atomic::Ordering::Relaxed);
        assert_eq!(made, 1, "ahead: {ahead}: the rule's decision");
    }
}

/// A request that states no key of its rule is placed, ahead of its maker,
/// where a decision places it. Two engines of one document start their
/// lists at the same turn. One is asked through the call, which asks the
/// key first, and one is asked a decision. Twenty requests land on the same
/// workers in the same order, a worker that is not ready passed over by
/// both, and each takes one turn of its list. The placement names the
/// profile's label and no routing value and owes nothing, and no lease
/// takes an id.
#[test]
fn a_request_with_no_key_is_placed_where_a_decision_places_it() {
    for turn in [0, 7, 22] {
        let roads = [ruled(), ruled()];
        let lists = [pool(5), pool(5)];
        let members = lists.each_ref().map(|list| {
            list[3].set_status(WorkerStatus::NotReady);
            PublishedList::new(Arc::clone(list))
        });
        let mut places = [Vec::new(), Vec::new()];
        let mut steps = [0, 0];
        for (road, engine) in roads.into_iter().enumerate() {
            assert_eq!(first_under(engine), SingleFirst::Key);
            let lent = members[road].lent();
            let word = &engine.members_of(lent).rotation.0;
            word.store(turn, atomic::Ordering::Relaxed);
            let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            for _ in 0..20 {
                let placement = asked(engine, &request, lent, road == 0);
                let placement = placement.expect("a placement");
                assert!(!placement.owes_events() && placement.decode.is_none());
                let named = (placement.profile, placement.routing_key);
                assert_eq!(named, ("round_robin", None));
                places[road].push(place_in(&lists[road], &placement));
            }
            steps[road] = word.load(atomic::Ordering::Relaxed) - turn;
            let ids = engine.leases.0.load(atomic::Ordering::Relaxed);
            assert_eq!(ids, LeaseId::OWN, "no id taken");
        }
        assert_eq!(places[0], places[1], "from turn {turn}");
        assert!(!places[0].contains(&3), "the worker that is not ready");
        assert_eq!(steps, [20, 20], "from turn {turn}: a turn a request");
    }
}

/// A request that states a key is its rule's, asked through the call as
/// asked a decision at once: its placement names the key, holds the lease
/// of the rule's pick, and a key that comes back lands on the worker its
/// first request took. The rule's source is read once a request by either
/// road: the making behind the call's first word takes the key that word
/// derived.
#[test]
fn a_request_that_states_a_key_is_its_rules_with_its_key_derived_once() {
    let talks = ["talk-1", "talk-2", "talk-1", "talk-3", "talk-2", "talk-1"];
    let mut places = [Vec::new(), Vec::new()];
    for (road, ahead) in [true, false].into_iter().enumerate() {
        let engine = ruled();
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        for talk in talks {
            let carried = [(MANUAL_SESSION_HEADER, talk)];
            let headers = Counted::of(&carried);
            let request = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
            };
            let placement = asked(engine, &request, lent, ahead);
            let mut placement = placement.expect("a placement");
            assert_eq!(placement.routing_key, Some(talk), "ahead: {ahead}");
            assert!(placement.owes_events(), "ahead: {ahead}: the rule's lease");
            assert_eq!(headers.reads.get(), 1, "ahead: {ahead}: read once");
            places[road].push(place_in(&list, &placement));
            placement.sent(Side::Single);
        }
        let ids = engine.leases.0.load(atomic::Ordering::Relaxed);
        assert_ne!(ids, LeaseId::OWN, "ahead: {ahead}: each pick took an id");
    }
    assert_eq!(places[0], places[1], "one rule by either road");
    let of = |talk: &str| {
        let at = talks
            .iter()
            .zip(&places[0])
            .filter(|(said, _)| **said == talk);
        at.map(|(_, place)| *place).collect::<BTreeSet<usize>>()
    };
    for talk in ["talk-1", "talk-2"] {
        assert_eq!(of(talk).len(), 1, "{talk} keeps its worker");
    }
}

/// A request of a binding that names no rule is asked no key: under a
/// document whose rule stands on another binding, a request that carries
/// the header the view names as a routing value's source is picked
/// with no read of it, and takes no lease. Asked through the call as asked
/// a decision at once.
#[test]
fn a_request_of_a_binding_with_no_rule_pays_no_read_of_a_header() {
    let plain = PolicySpec::preset("round_robin").expect("a built-in preset");
    let mut document = ruled_ahead(plain);
    let rule = document.bindings[0]
        .sessions
        .as_mut()
        .expect("the stock rule");
    rule.sticky_header.clear();
    let source = KeySourceSpec {
        header: Some(MANUAL_SESSION_HEADER.to_owned()),
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Key);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let lent = members.lent();
    let carried = [(MANUAL_SESSION_HEADER, "talk-1")];
    for ahead in [true, false] {
        let headers = Counted::of(&carried);
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        for _ in 0..6 {
            let placement = asked(engine, &request, lent, ahead);
            let placement = placement.expect("a placement");
            assert!(!placement.owes_events(), "a pick, and no lease");
            assert_eq!(placement.routing_key, None, "ahead: {ahead}");
        }
        assert_eq!(headers.reads.get(), 0, "ahead: {ahead}: no rule, no read");
    }
}

/// Two rules in one document: its first binding states the stock rule for
/// the models `ruled-*`, and its second states a rule keyed by `own`, a
/// header of its own, for every other model.
fn two_rules(own: &str) -> PolicySpec {
    let mut document = under_rule("round_robin", Assignment::Delegate);
    let mut other = document.bindings[0].clone();
    "ruled-*".clone_into(&mut other.matcher.model);
    let mut rule = document.rule(0).cloned().expect("the stock rule");
    own.clone_into(&mut rule.sticky_header);
    rule.headers.clear();
    document.view.headers.push(own.to_owned());
    document.bindings.insert(0, other);
    document.bindings[1].sessions = Some("own".into());
    document.set_rule(1, Some(rule));
    document
}

/// The key is asked by the sources of the request's own binding, the one
/// its list found for its model. Under a document of two rules a request of
/// the second that carries its rule's header is that rule's. One that
/// carries the first binding's header alone states no key, and is picked.
/// Asked through the call as asked a decision at once.
#[test]
fn a_key_is_asked_by_the_sources_of_the_requests_own_binding() {
    const OWN: &str = "x-own-session";
    let engine = hosted(engine_of(&two_rules(OWN)));
    assert_eq!(first_under(engine), SingleFirst::Key);
    let members = PublishedList::new(pool(4));
    let lent = members.lent();
    for ahead in [true, false] {
        let own = [(OWN, "talk-1")];
        let keyed = PlaceRequest {
            headers: &own,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let placement = asked(engine, &keyed, lent, ahead);
        let placement = placement.expect("a placement");
        assert_eq!(placement.routing_key, Some("talk-1"), "ahead: {ahead}");
        assert!(placement.owes_events(), "ahead: {ahead}: its rule's lease");

        let others = [(MANUAL_SESSION_HEADER, "talk-2")];
        let unkeyed = PlaceRequest {
            headers: &others,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let placement = asked(engine, &unkeyed, lent, ahead);
        let placement = placement.expect("a placement");
        assert_eq!(placement.routing_key, None, "ahead: {ahead}");
        assert!(!placement.owes_events(), "ahead: {ahead}: a pick");
    }
}

/// A list keeps the binding of one model, its first request's. A request
/// of another model over that list is asked its key all the same, by the
/// sources of the binding its own model resolves to and not by the kept
/// one's. Under a document of two rules the list's first request is of the
/// second binding. A request of the first binding's model that carries the
/// stock header is then its own rule's. One that carries the second
/// binding's header alone states no key, and is picked. Asked through the
/// call as asked a decision at once.
#[test]
fn a_request_of_another_model_than_its_lists_is_asked_its_own_key() {
    const OWN: &str = "x-own-session";
    const OTHER: &str = "ruled-1";
    let engine = hosted(engine_of(&two_rules(OWN)));
    let members = PublishedList::new(pool(4));
    let lent = members.lent();
    for ahead in [true, false] {
        // The list's word is of its first request's model.
        let first = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        let placement = asked(engine, &first, lent, ahead);
        let placement = placement.expect("a placement");
        assert!(!placement.owes_events(), "ahead: {ahead}: a pick");

        let stock = [(MANUAL_SESSION_HEADER, "talk-1")];
        let keyed = PlaceRequest {
            headers: &stock,
            ..PlaceRequest::of(OTHER, WorkerLists::Single(lent))
        };
        let placement = asked(engine, &keyed, lent, ahead);
        let placement = placement.expect("a placement");
        assert_eq!(placement.routing_key, Some("talk-1"), "ahead: {ahead}");
        assert!(placement.owes_events(), "ahead: {ahead}: its rule's lease");

        let kept = [(OWN, "talk-2")];
        let unkeyed = PlaceRequest {
            headers: &kept,
            ..PlaceRequest::of(OTHER, WorkerLists::Single(lent))
        };
        let placement = asked(engine, &unkeyed, lent, ahead);
        let placement = placement.expect("a placement");
        assert_eq!(placement.routing_key, None, "ahead: {ahead}");
        assert!(!placement.owes_events(), "ahead: {ahead}: a pick");
    }
}

/// A request with no key whose pick keeps nobody is asked its first
/// decision behind that pick, and the decision asks no pick again. Over a
/// list no worker of which is ready the request leaves one step in its
/// list's word and is answered the decision's shed, asked through the call
/// as asked a decision at once.
#[test]
fn a_pick_behind_the_key_that_keeps_nobody_is_asked_once() {
    let mut said = Vec::new();
    for ahead in [true, false] {
        let engine = ruled();
        let list = pool(3);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let word = &engine.members_of(lent).rotation.0;
        word.store(20, atomic::Ordering::Relaxed);
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        for asked_so_far in 1..=3 {
            let answer = asked(engine, &request, lent, ahead);
            said.push(answer.expect_err("no worker is ready"));
            let stepped = word.load(atomic::Ordering::Relaxed);
            assert_eq!(stepped, 20 + asked_so_far, "ahead: {ahead}: one turn");
        }
        assert_eq!(engine.faults(), 0);
    }
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(said, vec![shed; 6]);
}

/// The key is asked under the engine's catch, as a decision asks it. A
/// reader of headers that panics there costs its request alone: the
/// request is answered a fault, the fault is counted, and nothing unwinds
/// into the caller. Asked through the call as asked a decision at once.
#[test]
fn a_key_asked_ahead_that_panics_costs_its_request_alone() {
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    for ahead in [true, false] {
        let engine = ruled();
        let members = PublishedList::new(pool(3));
        let lent = members.lent();
        let headers = Counted {
            panics: true,
            ..Counted::of(&[])
        };
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        for fault in 1..=2 {
            let answer = asked(engine, &request, lent, ahead).err();
            assert_eq!(answer, faulted, "ahead: {ahead}");
            assert_eq!(engine.faults(), fault, "ahead: {ahead}");
        }
    }
}

/// A budget sheds no first decision behind the key, and its call counts
/// the budget from the instant read ahead of the key.
///
/// Over a list no worker of which is ready, a request whose key takes two
/// milliseconds to read and that states a budget of one is answered its
/// decision's shed all the same, and not the budget's. Where its decision
/// names workers that turn not ready behind it, the call's next ask is
/// shed under `budget`: the two milliseconds are the call's. Asked through
/// the call as asked a decision at once.
#[test]
fn a_budget_is_counted_from_ahead_of_the_key() {
    let shed = |reason, emptied_by| Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        side: None,
    };
    for (turns, ahead) in [(false, true), (false, false), (true, true), (true, false)] {
        let list = pool(3);
        let (engine, _) = first_of(EventSet::NONE, turns, &list);
        assert_eq!(first_under(engine), SingleFirst::Key);
        if !turns {
            for worker in list.iter() {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let carried = [(MANUAL_SESSION_HEADER, "talk-1")];
        let headers = Counted {
            slow: true,
            ..Counted::of(&carried)
        };
        let request = PlaceRequest {
            headers: &headers,
            budget_micros: 1_000,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let answer = asked(engine, &request, lent, ahead).err();
        let expected = if turns {
            shed(ShedReason::Deadline, "budget")
        } else {
            shed(ShedReason::NoEndpoints, "healthy")
        };
        assert_eq!(answer, Some(expected), "turns: {turns}, ahead: {ahead}");
    }
}

/// A plain request that states a route's rule is asked a decision at once
/// under a document that asks a key first too: where its rule is asked is
/// its call's asks' to say. The rule takes the last two workers of four:
/// twelve requests land on those two, and the rule is asked for each. So
/// is a retry, which is not plain: it is decided whole, and placed on
/// another worker than the one it tried.
#[test]
fn a_request_that_states_a_rule_or_a_retry_is_asked_a_decision() {
    let engine = ruled();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let taken = [2, 3].map(|at: usize| worker_id(list[at].as_ref()));
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for turn in 0..12 {
        let before = calls.get();
        let placement = engine.place(&request).expect("a placement");
        let place = place_in(&list, &placement);
        assert!(place >= 2, "request {turn}: place {place}");
        assert!(calls.get() > before, "request {turn}: the rule");
    }

    for tried in 0..4 {
        let tried_ids = [worker_id(list[tried].as_ref())];
        let retry = PlaceRequest {
            attempt: 1,
            tried: &tried_ids,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&retry).expect("a placement");
        assert_ne!(place_in(&list, &placement), tried, "the worker it tried");
    }
}
