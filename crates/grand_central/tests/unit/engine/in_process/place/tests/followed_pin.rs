//! Under `manual`, a send confirms a leased claim. When only the session table listens,
//! a first attempt may follow a settled pin to an eligible worker without building a
//! request or issuing a lease. The caller still owes a send and then an end. Reporting
//! the end alone reports the send first, as for a lease.

use super::{
    binding_labels::{holding, six},
    overriding::went,
    *,
};
use crate::{
    engine::{
        sticky_sessions::{SessionExpiry, SessionPins, SessionVerdict},
        view::{Identity, Session},
    },
    tracking::lease::TransportClass,
};

const KEY: &str = "talk-1";

type Word = fn(&mut Placement<'_>);

fn fine() -> Outcome {
    Outcome::reported(200, TransportClass::Ok)
}

fn session() -> Session {
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        session_key: Identity::plain(KEY),
        ..RequestFacts::default()
    };
    facts.session()
}

fn held(engine: &InProcess) -> Option<(SessionPins, SessionExpiry)> {
    let spec = engine.standing_spec();
    spec.engine().sessions().held(session())
}

fn manual(edit: impl FnOnce(&mut SessionsSpec)) -> &'static InProcess {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    edit(document.rule_mut(0).expect("the stock rule"));
    hosted(engine_of(&document))
}

type Told = Arc<Mutex<Vec<(Session, SessionVerdict)>>>;

/// This picker hears every lease even though no binding names its profile.
#[derive(Debug)]
struct Listens(Told);

impl Lifecycle for Listens {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push((lease.session, lease.session_verdict));
    }
}

impl Picker for Listens {
    fn name(&self) -> &'static str {
        "listens"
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

fn heard_beside() -> (&'static InProcess, Told) {
    let told = Told::default();
    let lent = Arc::clone(&told);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("listens", move || Box::new(Listens(Arc::clone(&lent))));
    added.expect("a free name");
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let mut random = PolicySpec::preset("random").expect("a built-in preset");
    let listener = random.profiles.remove("random");
    let mut listener = listener.expect("the preset's profile");
    listener.pick = "listens".into();
    document.profiles.insert("listener".into(), listener);
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));
    let beside = engine.in_force().hears_leases_of(SessionVerdict::None);
    assert!(
        beside,
        "a stage beside the table takes a word of every lease"
    );
    (engine, told)
}

fn keyed(members: &PublishedList) -> PlaceRequest<'_> {
    const HEADERS: [(&str, &str); 1] = [(MANUAL_SESSION_HEADER, KEY)];
    PlaceRequest {
        headers: &HEADERS,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

fn pinned(engine: &'static InProcess, members: &PublishedList) -> WorkerId {
    let mut first = engine.place(&keyed(members)).expect("a placement");
    assert!(first.owes_events(), "a claim's lease is owed its send");
    first.sent(Side::Single);
    first.id()
}

#[test]
fn a_keyed_request_follows_its_settled_pin_under_no_lease() {
    let engine = manual(|_| {});
    let follows = engine.in_force().first_ask.follows_settled;
    assert!(follows, "the preset names a place that follows a pin");
    let members = PublishedList::new(pool(8));
    let home = pinned(engine, &members);
    for _ in 0..16 {
        let mut next = engine.place(&keyed(&members)).expect("a placement");
        assert_eq!(next.id(), home, "the key keeps its worker");
        assert!(!next.leased(), "a followed pin holds no lease");
        assert!(next.owes_events(), "a followed pin owes its send");
        next.sent(Side::Single);
        assert!(next.owes_events(), "and its end, as under a lease");
        next.ended(Side::Single, fine());
        assert!(!next.owes_events(), "nothing behind its end");
    }
    let pins = held(engine).map(|(pins, _)| pins);
    assert_eq!(pins, Some([home, WorkerId(0)]));
}

/// The short path must expose the same cleartext routing key as the leased request.
#[test]
fn a_followed_pin_names_the_key_its_document_derived() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.rule_mut(0);
    rule.expect("the stock rule").sticky_header = String::new();
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
    let engine = hosted(engine_of(&document));
    let members = PublishedList::new(pool(8));
    let by_id = PlaceRequest {
        request_id: Some(KEY),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut first = engine.place(&by_id).expect("a placement");
    assert_eq!(first.routing_key, Some(KEY), "the request made names it");
    first.sent(Side::Single);
    let next = engine.place(&by_id).expect("a placement");
    assert_eq!(next.id(), first.id(), "the key keeps its worker");
    assert!(!next.leased(), "the short path: no lease");
    assert_eq!(next.routing_key, Some(KEY), "the followed pin names it");
}

/// With expiry disabled, reads cannot move a deadline, so we can compare the whole entry.
/// A retry takes the leased path even for the same settled pin.
#[test]
fn a_followed_pin_leaves_the_table_as_the_leased_road_leaves_it() {
    let engine = manual(|rule| (rule.ttl_s, rule.sweep_s) = (u32::MAX, u32::MAX));
    let members = PublishedList::new(pool(8));
    let home = pinned(engine, &members);
    let stood = held(engine);
    assert_eq!(stood, Some(([home, WorkerId(0)], SessionExpiry::Never)));

    let mut short = engine.place(&keyed(&members)).expect("a placement");
    assert!(!short.leased(), "the short path: no lease");
    assert_eq!(held(engine), stood, "the follow writes no pin");
    short.sent(Side::Single);
    assert_eq!(held(engine), stood, "the send writes nothing");

    let again = PlaceRequest {
        attempt: 1,
        ..keyed(&members)
    };
    let mut leased = engine.place(&again).expect("a placement");
    assert_eq!(leased.id(), home, "the leased road follows the same pin");
    assert!(leased.leased(), "a request made is leased");
    assert_eq!(
        (short.id(), short.profile, short.overlap),
        (leased.id(), leased.profile, leased.overlap),
        "the two roads name one worker, one profile and one overlap"
    );
    assert!(short.owes_events(), "the short road owes its end yet");
    leased.sent(Side::Single);
    assert_eq!(held(engine), stood, "its dispatch leaves the entry too");
}

/// A second request can confirm the first request's outstanding claim by sending.
#[test]
fn a_key_whose_claim_stands_is_made_and_leased() {
    let engine = manual(|_| {});
    let members = PublishedList::new(pool(8));
    let first = engine.place(&keyed(&members)).expect("a placement");
    let mut second = engine.place(&keyed(&members)).expect("a placement");
    assert_eq!(second.id(), first.id(), "the claim is followed");
    assert!(second.leased(), "a claim that stands asks its lease");
    second.sent(Side::Single);
    let third = engine.place(&keyed(&members)).expect("a placement");
    assert_eq!(third.id(), first.id());
    assert!(
        !third.leased(),
        "the claim confirmed, the pin is followed under no lease"
    );
}

/// An open breaker prevents sending. A worker vetoed here for overload is still ready,
/// so the shortcut must check the pin's eligibility.
#[test]
fn a_pin_that_is_not_eligible_takes_the_whole_pass() {
    let left = |veto: fn(&Arc<dyn Worker>), what: &str| {
        let engine = manual(|_| {});
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let home = pinned(engine, &members);
        let at = list
            .iter()
            .position(|worker| worker_id(worker.as_ref()) == home);
        veto(&list[at.expect("the pinned worker stands in the list")]);
        let moved = engine.place(&keyed(&members)).expect("a placement");
        assert_ne!(moved.id(), home, "{what}: the worker is left");
        assert!(moved.leased(), "{what}: the rule's new claim is leased");
    };
    left(trip, "an open breaker");
    let overload = |worker: &Arc<dyn Worker>| {
        assert!(worker.set_overloaded(true), "the veto is set");
        let state = worker.routing_state();
        assert!(ready(worker.as_ref()) && !state.eligible());
    };
    left(overload, "the overload veto");
}

/// Under `Recovery::Original`, if a retry displaces the first pin before dispatch, the
/// send restores the worker that served the key even if the retry's commit then fails.
#[test]
fn a_claim_between_a_follow_and_its_send_is_answered_by_the_send() {
    let words: [(&str, Word); 2] = [
        ("its send", |followed| followed.sent(Side::Single)),
        ("its end alone", |followed| {
            followed.ended(Side::Single, fine());
        }),
    ];
    for (what, say) in words {
        let engine = manual(|rule| rule.recovery = Recovery::Original);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let pins = || held(engine).map(|(pins, _)| pins);

        let home = pinned(engine, &members);
        let at = list
            .iter()
            .position(|worker| worker_id(worker.as_ref()) == home);
        let first = &list[at.expect("the pinned worker stands in the list")];
        assert!(first.set_overloaded(true), "the veto is set");
        let mut moved = engine.place(&keyed(&members)).expect("a placement");
        moved.sent(Side::Single);
        let second = moved.id();
        assert!(first.set_overloaded(false), "the veto is lifted");
        assert_eq!(
            pins(),
            Some([home, second]),
            "two pins, the first one first"
        );

        let mut followed = engine.place(&keyed(&members)).expect("a placement");
        assert_eq!(followed.id(), home, "the first pin is followed");
        assert!(!followed.leased(), "under no lease");

        let tried = [home, second];
        let retry = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..keyed(&members)
        };
        let claimed = engine.place(&retry).expect("a placement");
        let third = claimed.id();
        assert_eq!(
            pins(),
            Some([second, third]),
            "the claim takes the first pin's place"
        );

        say(&mut followed);
        assert_eq!(
            pins(),
            Some([third, home]),
            "{what} puts the worker the request went to back"
        );

        // Model the lease release after a failed retry commit by removing its claim.
        let spec = engine.standing_spec();
        let table = spec.engine().sessions();
        table.move_claim(session(), third, WorkerId(0), 0);
        assert_eq!(pins(), Some([home, WorkerId(0)]), "behind {what}");
    }
}

/// A cap counts per key and a sample needs the full decision. The listener checks the
/// session and verdict because even a shortcut could issue a lease here, without a session.
#[test]
fn a_place_or_a_document_that_asks_more_makes_every_keyed_request() {
    let capped = manual(|rule| rule.inflight_cap = 4);
    let sampled = {
        let mut document = PolicySpec::preset("manual").expect("a built-in preset");
        document.generation = 1;
        document.explain.sample = 1;
        hosted(engine_of(&document))
    };
    let (heard, told) = heard_beside();
    let engines = [
        ("a cap", capped),
        ("a sample", sampled),
        ("a stage that hears", heard),
    ];
    for (what, engine) in engines {
        let follows = engine.in_force().first_ask.follows_settled;
        assert!(!follows, "{what}: the call asks no follow");
        let members = PublishedList::new(pool(8));
        let home = pinned(engine, &members);
        for _ in 0..4 {
            let mut next = engine.place(&keyed(&members)).expect("a placement");
            assert_eq!(next.id(), home, "{what}: the key keeps its worker");
            assert!(next.leased(), "{what}: the request is leased");
            next.sent(Side::Single);
        }
    }
    let told = told.lock();
    assert_eq!(told.len(), 5, "the stage is told a lease a request");
    let states_it = |(stated, verdict): &(Session, SessionVerdict)| {
        *stated == session() && *verdict != SessionVerdict::None
    };
    assert!(
        told.iter().all(states_it),
        "each lease states its key's session, and the table's word of it: {told:?}"
    );
}

/// Here the labelled binding forces a decision before any early key lookup, disabling
/// the shortcut even for the unlabelled binding.
#[test]
fn a_keyed_request_beside_a_labelled_place_is_made_and_leased() {
    let preset = PolicySpec::preset("manual").expect("a built-in preset");
    let mut document = serde_json::to_value(preset).expect("the preset's text");
    document["view"]["labels"] = serde_json::json!(["tier=gold"]);
    let filters = ["healthy", "not-overloaded", "not-tried"];
    document["profiles"]["gold"] = serde_json::json!({"filter": filters, "pick": "round-robin"});
    let gold = serde_json::json!({
        "match": {"model": "gold-*"}, "labels": ["tier=gold"],
        "profile": "gold",
    });
    let bindings = document["bindings"].as_array_mut();
    bindings.expect("the preset's bindings").insert(0, gold);
    let document: PolicySpec = serde_json::from_value(document).expect("a well-formed document");
    let engine = holding(&document);
    let names_one = engine.standing_spec().engine().picks_labelled();
    assert!(names_one, "the document names a labelled place of one pick");
    let allowed = engine.in_force().picks_labelled;
    assert!(!allowed, "the rule's table takes a word of a lease");
    let first = engine.in_force().single_first;
    assert_eq!(first, SingleFirst::Decision, "no key is asked first");
    let follows = engine.in_force().first_ask.follows_settled;
    assert!(!follows, "so the call asks no follow");

    let list = six();
    let members = PublishedList::new(Arc::clone(&list));
    let home = pinned(engine, &members);
    let mut shares = [0; 6];
    for _ in 0..6 {
        let mut next = engine.place(&keyed(&members)).expect("a placement");
        assert_eq!(next.id(), home, "the key keeps its worker");
        assert!(next.leased(), "the request is made and leased");
        next.sent(Side::Single);
        let labelled = PlaceRequest::of("gold-1", WorkerLists::Single(members.lent()));
        let (at, profile) = went(&list, engine.place(&labelled));
        assert_eq!(profile, "gold");
        shares[at] += 1;
    }
    assert_eq!(
        shares,
        [2, 2, 0, 0, 2, 0],
        "the labelled workers take turns"
    );
}

/// Here only the binding whose rule assigns unkeyed requests can follow a pin without a
/// lease. The request's model determines the binding and session despite the list's fingerprint.
#[test]
fn a_keyed_request_of_a_pickers_place_is_made_beside_one_that_follows() {
    let preset = PolicySpec::preset("manual").expect("a built-in preset");
    let mut document = serde_json::to_value(preset).expect("the preset's text");
    let turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    let turns = serde_json::to_value(turns).expect("the preset's text");
    document["generation"] = 1.into();
    document["profiles"]["turns"] = turns["profiles"]["round_robin"].clone();
    let mut ruled = document["bindings"][0].clone();
    ruled["match"] = serde_json::json!({"model": "turns-*"});
    ruled["profile"] = "turns".into();
    let bindings = document["bindings"].as_array_mut();
    bindings.expect("the preset's bindings").insert(0, ruled);
    let document: PolicySpec = serde_json::from_value(document).expect("a well-formed document");
    let engine = hosted(engine_of(&document));
    let asked = (
        engine.in_force().single_first,
        engine.in_force().first_ask.follows_settled,
    );
    assert_eq!(asked, (SingleFirst::Key, true), "a key first, and a follow");

    const HEADERS: [(&str, &str); 1] = [(MANUAL_SESSION_HEADER, KEY)];
    let members = PublishedList::new(pool(8));
    let of = |model| PlaceRequest {
        headers: &HEADERS,
        ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
    };
    // The picker's place, whose model's word the list keeps.
    let mut turn = engine.place(&of("turns-1")).expect("a placement");
    assert!(turn.owes_events(), "a claim's lease is owed its send");
    turn.sent(Side::Single);
    for _ in 0..4 {
        let mut next = engine.place(&of("turns-1")).expect("a placement");
        assert_eq!(next.id(), turn.id(), "the key keeps its worker");
        assert!(next.leased(), "a picker's place: made and leased");
        next.sent(Side::Single);
    }
    let mut home = engine.place(&of(MODEL)).expect("a placement");
    assert!(home.leased(), "a claim's lease is owed its send");
    home.sent(Side::Single);
    for _ in 0..4 {
        let mut next = engine.place(&of(MODEL)).expect("a placement");
        assert_eq!(next.id(), home.id(), "the key keeps its worker");
        assert!(!next.leased(), "a followed pin holds no lease");
        assert!(next.owes_events(), "and owes its send");
        next.sent(Side::Single);
    }
}

/// Every lifecycle end of an unleased session-table send reports its pin once in order.
#[test]
fn a_followed_pin_reports_its_send_once_through_every_end() {
    #[derive(Clone, Copy)]
    enum EndKind {
        DroppedUnsent,
        SentThenEnded,
        EndedUnsent,
        SideDroppedUnsent,
        SideSentThenDropped,
    }

    let cases = [
        (EndKind::DroppedUnsent, false, "dropped unsent"),
        (EndKind::SentThenEnded, true, "sent then ended"),
        (EndKind::EndedUnsent, true, "ended unsent"),
        (EndKind::SideDroppedUnsent, false, "side dropped unsent"),
        (EndKind::SideSentThenDropped, true, "side sent then dropped"),
    ];
    for (kind, expects_send, label) in cases {
        let engine = manual(|rule| rule.recovery = Recovery::Original);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let pins = || held(engine).map(|(pins, _)| pins);

        let home = pinned(engine, &members);
        let at = list
            .iter()
            .position(|worker| worker_id(worker.as_ref()) == home)
            .expect("pinned worker stands in the list");
        assert!(list[at].set_overloaded(true));
        let mut moved = engine.place(&keyed(&members)).expect("a placement");
        moved.sent(Side::Single);
        let second = moved.id();
        assert!(list[at].set_overloaded(false));
        assert_eq!(pins(), Some([home, second]));

        let mut followed = engine.place(&keyed(&members)).expect("a placement");
        assert_eq!(followed.id(), home);
        assert!(!followed.leased() && followed.owes_events());

        let tried = [home, second];
        let retry = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..keyed(&members)
        };
        let claimed = engine.place(&retry).expect("a placement");
        let third = claimed.id();
        assert_eq!(pins(), Some([second, third]));

        let forget_home = || {
            engine
                .standing_spec()
                .engine()
                .sessions()
                .forget_workers(&[home]);
            assert_eq!(
                pins(),
                Some([third, WorkerId(0)]),
                "{label}: home forgotten"
            );
        };

        match kind {
            EndKind::DroppedUnsent => drop(followed),
            EndKind::SentThenEnded => {
                followed.sent(Side::Single);
                assert!(followed.owes_events());
                assert_eq!(pins(), Some([third, home]), "{label}: sent restores pin");
                forget_home();
                followed.sent(Side::Single);
                followed.ended(Side::Single, fine());
                assert!(!followed.owes_events());
                drop(followed);
            }
            EndKind::EndedUnsent => {
                followed.ended(Side::Single, fine());
                assert!(!followed.owes_events());
                assert_eq!(pins(), Some([third, home]), "{label}: end restores pin");
                forget_home();
                followed.sent(Side::Single);
                followed.ended(Side::Single, fine());
                drop(followed);
            }
            EndKind::SideDroppedUnsent => {
                let (side, decode) = followed.kept().sides();
                assert!(decode.is_none());
                drop(side);
            }
            EndKind::SideSentThenDropped => {
                let (mut side, decode) = followed.kept().sides();
                assert!(decode.is_none());
                side.sent();
                assert_eq!(
                    pins(),
                    Some([third, home]),
                    "{label}: side sent restores pin"
                );
                forget_home();
                side.sent();
                drop(side);
            }
        }

        let expected = if expects_send {
            Some([third, WorkerId(0)])
        } else {
            Some([second, third])
        };
        assert_eq!(pins(), expected, "{label}");
    }
}
