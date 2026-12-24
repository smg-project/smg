use std::{
    cell::OnceCell,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    test_support::{ready_worker, worker_with_model_aliases},
    worker::{WorkerStatus, WorkerType},
};

use crate::{
    document::{
        spec::{AppliedSpec, PolicySpec},
        Assignment,
    },
    engine::{
        decision::Decision,
        decision_engine::{DecideOutcome, Decides, DecisionEngine, Request, RequestMaker},
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        records,
        sticky_sessions::{shards_for_this_host, SessionVerdict},
        view::{Constraints, Identity, Phase, RequestFacts, Session, WorkerId},
    },
    policies::consistent_hashing::{tests::InOrder, LentRing},
    store::GatewayId,
    tracking::{
        lease::{Outcome, ReleaseReason, Side, TransportClass},
        DecisionGuard,
    },
};

const MODEL: &str = "model-a";

fn preset(name: &str) -> InProcess {
    InProcess::new(stock(name, 1))
}

fn stock(name: &str, number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = number;
    AppliedSpec::validate(&document).expect("the document validates")
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

struct Asks<'a> {
    request: Request<'a>,
    members: &'a PublishedList,
}

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.members.lent())
    }
}

/// A zero hash means no session key.
fn keyed(key: u64, members: &PublishedList) -> Asks<'_> {
    Asks {
        request: Request {
            id: b"request",
            facts: RequestFacts {
                model: MODEL,
                seed: key,
                session_key: Identity::hashed(key),
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        },
        members,
    }
}

fn decided(engine: &InProcess, asks: &Asks<'_>) -> DecideOutcome {
    let decided = engine.decide_under(GatewayId::LOCAL, asks, Instant::now());
    let whole = decided.expect("an answer").whole();
    whole.expect("a whole decision").0
}

fn targets(decision: &Decision) -> Vec<(u32, WorkerId)> {
    let pick = decision.pick().expect("a pick");
    pick.targets
        .iter()
        .map(|target| (target.position, target.id))
        .collect()
}

fn served(worker: WorkerId) -> Outcome {
    Outcome {
        side: Side::Single,
        served: worker,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

#[test]
fn a_rings_keyed_request_goes_to_the_workers_its_callers_ring_reaches() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let order = [5, 2, 7, 0, 3, 6, 1, 4];
    let ring = InOrder(order.iter().map(|&at| list[at].url().to_owned()).collect());
    let places = |asks: &Asks<'_>| -> Vec<u32> {
        let decision = decided(&engine, asks).decision;
        let trace = &decision.pick().expect("a pick").trace;
        assert!(trace.drew_first(), "a pass over the list ran");
        targets(&decision).iter().map(|&(place, _)| place).collect()
    };
    let mut asks = keyed(9, &members);
    asks.request.facts.ring = Some(&ring);
    asks.request.facts.ring_positions = &[10];
    assert_eq!(places(&asks), [7, 0, 3, 6]);
    list[7].set_status(WorkerStatus::NotReady);
    list[3].set_status(WorkerStatus::NotReady);
    assert_eq!(places(&asks), [0, 6, 1, 4]);
}

#[test]
fn a_key_an_empty_lent_ring_places_goes_to_the_ready_worker_at_its_position() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = InOrder(Vec::new());
    let mut asks = keyed(9, &members);
    asks.request.facts.ring = Some(&ring);
    asks.request.facts.ring_positions = &[13];
    let first = |asks: &Asks<'_>| targets(&decided(&engine, asks).decision)[0].0;
    assert_eq!(first(&asks), 5);
    list[2].set_status(WorkerStatus::NotReady);
    assert_eq!(first(&asks), 7);
}

struct Derives<'a> {
    headers: &'a [(&'a str, &'a [u8])],
    ring: &'a InOrder,
    members: &'a PublishedList,
    /// Request facts borrow the ring position computed in `make`.
    position: OnceCell<u64>,
}

impl RequestMaker for Derives<'_> {
    fn model(&self) -> &str {
        MODEL
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let sources = spec.key_sources_for(MODEL, Phase::Single);
        let header = |name: &str| {
            let named = self.headers.iter().find(|(listed, _)| *listed == name);
            named.map(|(_, value)| *value)
        };
        let keys = sources
            .expect("the ring's sources")
            .derive_keys(header, None, Some(self.ring));
        let position = keys
            .ring_position
            .map(|at| self.position.get_or_init(|| at));
        Request {
            id: b"request",
            facts: RequestFacts {
                model: MODEL,
                session_key: keys.session.map_or(Identity::NONE, |key| key.key),
                client_key: keys.client_key,
                ring: Some(self.ring),
                ring_positions: position.map_or(&[], std::slice::from_ref),
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        }
    }
}

impl LendsLists for Derives<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.members.lent())
    }
}

#[test]
fn a_requests_headers_place_it_on_the_ring_its_caller_lends() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let order = [6, 1, 4, 0, 7, 2, 5, 3];
    let ring = InOrder(order.iter().map(|&at| list[at].url().to_owned()).collect());
    let reached = |text: &str| -> Vec<u32> {
        let from = (ring.position(text) % 8) as usize;
        let around = order.iter().cycle().skip(from).take(4);
        around.map(|&at| at as u32).collect()
    };
    let placed = |headers: &[(&str, &[u8])]| -> Vec<u32> {
        let asks = Derives {
            headers,
            ring: &ring,
            members: &members,
            position: OnceCell::new(),
        };
        let decided = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
        let decision = decided
            .expect("an answer")
            .whole()
            .expect("whole")
            .0
            .decision;
        targets(&decision).iter().map(|&(place, _)| place).collect()
    };
    let keyed: [(&str, &[u8]); 2] = [
        ("x-forwarded-for", b"10.0.0.1"),
        ("x-smg-routing-key", b"conv-1"),
    ];
    assert_eq!(placed(&keyed), reached("conv-1"));
    assert_eq!(placed(&keyed[..1]), reached("10.0.0.1"));
    assert!(
        !placed(&[]).is_empty(),
        "no key: placed over the whole list"
    );
}

#[test]
fn a_rings_keyed_request_keeps_its_keys_workers_whatever_its_seed() {
    for ring in ["consistent_hashing", "prefix_hash"] {
        let engine = preset(ring);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let named = |key: u64, seed: u64| {
            let mut asks = keyed(key, &members);
            asks.request.facts.seed = seed;
            targets(&decided(&engine, &asks).decision)
        };
        let mut owners = Vec::new();
        for key in 1..=32 {
            let first = named(key, 0);
            for seed in 1..8 {
                assert_eq!(named(key, seed), first, "{ring}: key {key} at seed {seed}");
            }
            owners.push(first[0]);
        }
        owners.sort_unstable();
        owners.dedup();
        assert!(owners.len() > 1, "{ring}: every key went to one worker");
    }
}

#[test]
fn a_key_over_prefill_workers_passes_an_owner_over_its_thresholds() {
    let engine = preset("consistent_hashing");
    let list: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|at| {
            let url = format!("http://prefill-{at}:8000");
            let worker = worker_with_model_aliases(&url, MODEL, &[], WorkerType::Prefill);
            worker.set_status(WorkerStatus::Ready);
            worker
        })
        .collect();
    let members = PublishedList::new(Arc::clone(&list));
    let ring = InOrder(list.iter().map(|worker| worker.url().to_owned()).collect());
    let places = |lent: bool| -> Vec<u32> {
        let mut asks = keyed(9, &members);
        if lent {
            asks.request.facts.ring = Some(&ring);
            asks.request.facts.ring_positions = &[0];
        }
        let decision = decided(&engine, &asks).decision;
        let trace = &decision.pick().expect("a pick").trace;
        assert!(!lent || trace.drew_first(), "a pass over the list ran");
        targets(&decision).iter().map(|&(place, _)| place).collect()
    };
    for lent in [true, false] {
        let free = places(lent);
        let owner = &list[free[0] as usize];
        owner.set_overloaded(true);
        assert_eq!(places(lent)[0], free[1], "ring lent: {lent}");
        owner.set_overloaded(false);
    }
}

#[test]
fn a_key_over_decode_or_encode_workers_passes_an_owner_over_its_thresholds() {
    for role in [WorkerType::Decode, WorkerType::Encode] {
        let engine = preset("consistent_hashing");
        let list: Arc<[Arc<dyn Worker>]> = (0..8)
            .map(|at| {
                let url = format!("http://other-{at}:8000");
                let worker = worker_with_model_aliases(&url, MODEL, &[], role);
                worker.set_status(WorkerStatus::Ready);
                worker
            })
            .collect();
        let members = PublishedList::new(Arc::clone(&list));
        let ring = InOrder(list.iter().map(|worker| worker.url().to_owned()).collect());
        let places = |lent: bool| -> Vec<u32> {
            let mut asks = keyed(9, &members);
            if lent {
                asks.request.facts.ring = Some(&ring);
                asks.request.facts.ring_positions = &[0];
            }
            let decision = decided(&engine, &asks).decision;
            let trace = &decision.pick().expect("a pick").trace;
            assert!(!lent || trace.drew_first(), "a pass over the list ran");
            targets(&decision).iter().map(|&(place, _)| place).collect()
        };
        for lent in [true, false] {
            let free = places(lent);
            let owner = &list[free[0] as usize];
            owner.set_overloaded(true);
            assert_eq!(places(lent)[0], free[1], "{role:?}, ring lent: {lent}");
            owner.set_overloaded(false);
        }
    }
}

#[test]
fn a_worker_that_left_its_list_moves_no_other_key() {
    for ring in ["consistent_hashing", "prefix_hash"] {
        let (seen, fresh) = (preset(ring), preset(ring));
        let named = |engine: &InProcess, list: &Arc<[Arc<dyn Worker>]>, key: u64| {
            let members = PublishedList::new(Arc::clone(list));
            targets(&decided(engine, &keyed(key, &members)).decision)
        };
        let whole = pool(8);
        for key in 1..=64 {
            named(&seen, &whole, key);
        }
        let others = whole.iter().enumerate().filter(|&(at, _)| at != 3);
        let rest: Arc<[Arc<dyn Worker>]> = others.map(|(_, worker)| Arc::clone(worker)).collect();
        for key in 1..=64 {
            let (stale, never) = (named(&seen, &rest, key), named(&fresh, &rest, key));
            assert_eq!(stale, never, "{ring}: key {key}");
        }
    }
}

#[test]
fn a_sessions_pin_is_made_at_the_dispatch_and_followed_with_no_pass_over_the_list() {
    let engine = preset("manual");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let asks = keyed(41, &members);
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let placed = *first.decision().pick().expect("a pick");
    assert!(matches!(placed.session_verdict, SessionVerdict::Claimed(_)));
    assert!(
        !placed.trace.drew_first(),
        "the whole pass places a new key"
    );
    let pinned = first.take(0).expect("the first target");
    first.dispatched(now);
    first.completed(&served(pinned.id), now);
    drop(first);

    for _ in 0..3 {
        let followed = decided(&engine, &asks).decision;
        let pick = followed.pick().expect("a pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(targets(&followed), [(pinned.position, pinned.id)]);
        assert!(pick.trace.drew_first(), "no pass over the list ran");
    }
    let other = decided(&engine, &keyed(42, &members)).decision;
    assert!(!other.pick().expect("a pick").trace.drew_first());

    list[pinned.position as usize].set_status(WorkerStatus::NotReady);
    let moved = decided(&engine, &asks).decision;
    let pick = moved.pick().expect("a pick");
    assert!(
        !pick.trace.drew_first(),
        "the whole pass places the key anew"
    );
    assert!(pick.targets.iter().all(|target| target.id != pinned.id));
}

#[test]
fn a_maker_that_reads_by_the_model_keeps_a_session_on_its_worker_under_two_bindings() {
    struct ByModel<'a> {
        talk: &'a [u8],
        tokens: u32,
        members: &'a PublishedList,
    }

    impl RequestMaker for ByModel<'_> {
        fn model(&self) -> &str {
            MODEL
        }

        fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
            let sources = spec.key_sources_for(MODEL, Phase::Single);
            let header = |name: &str| (name == "x-talk").then_some(self.talk);
            let sources = sources.expect("the model's one key");
            let keys = sources.derive_keys(header, None, None);
            Request {
                id: b"request",
                facts: RequestFacts {
                    model: MODEL,
                    prompt_tokens: self.tokens,
                    session_key: keys.session.map_or(Identity::NONE, |key| key.key),
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            }
        }
    }

    impl LendsLists for ByModel<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.members.lent())
        }
    }

    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
            "profiles":{"p":{"filter":["healthy"],"pick":"random"}},
            "sessions":{"sticky":{}},
            "bindings":[
                {"match":{"model":"model-a","prompt_tokens":{"min":8}},"profile":"p",
                 "sessions":"sticky"},
                {"match":{"model":"model-a"},"profile":"p",
                 "sessions":"sticky"}]}"#,
    )
    .expect("a well-formed document");
    let applied = AppliedSpec::validate(&document);
    let engine = InProcess::new(applied.expect("the stock table takes one key"));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = |talk: &'static [u8], tokens| ByModel {
        talk,
        tokens,
        members: &members,
    };
    let now = Instant::now();
    let long = asks(b"s-1", 8);
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &long, now).expect("a decision");
    let placed = *first.decision().pick().expect("a pick");
    assert!(matches!(placed.session_verdict, SessionVerdict::Claimed(_)));
    let pinned = first.take(0).expect("the first target");
    first.dispatched(now);
    first.completed(&served(pinned.id), now);
    drop(first);

    let verdict = |talk: &'static [u8], tokens| {
        let decided = engine.decide_under(GatewayId::LOCAL, &asks(talk, tokens), Instant::now());
        let whole = decided.expect("an answer").whole().expect("whole").0;
        let pick = *whole.decision.pick().expect("a pick");
        (pick.session_verdict, targets(&whole.decision))
    };
    for tokens in [4, 8] {
        let followed = (SessionVerdict::Pinned, vec![(pinned.position, pinned.id)]);
        assert_eq!(verdict(b"s-1", tokens), followed, "{tokens} tokens");
    }
    let (other, _) = verdict(b"s-2", 4);
    assert!(matches!(other, SessionVerdict::Claimed(_)), "{other:?}");
}

#[test]
fn a_sessions_pin_stands_across_a_new_document() {
    let engine = preset("manual");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let asks = keyed(41, &members);
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let pinned = first.take(0).expect("the first target");
    first.dispatched(now);
    first.completed(&served(pinned.id), now);
    drop(first);

    let applied = engine.apply(stock("manual", 2));
    applied.expect("a number above the standing one");
    let followed = decided(&engine, &asks).decision;
    let pick = followed.pick().expect("a pick");
    assert_eq!(pick.trace.generation, 2, "under the new document");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(targets(&followed), [(pinned.position, pinned.id)]);
}

#[test]
fn a_dispatch_said_behind_a_new_document_pins_its_session() {
    let engine = preset("manual");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let asks = keyed(41, &members);
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let sent_to = first.take(0).expect("the first target");

    let mut next = PolicySpec::preset("manual").expect("a built-in preset");
    next.generation = 2;
    let profile = next.profiles.get_mut("manual");
    profile.expect("the preset's profile").filter.reverse();
    let next = AppliedSpec::validate(&next).expect("the document validates");
    engine.apply(next).expect("a number above the standing one");
    first.dispatched(now);
    first.completed(&served(sent_to.id), now);
    drop(first);

    let followed = decided(&engine, &asks).decision;
    let pick = followed.pick().expect("a pick");
    assert_eq!(pick.trace.generation, 2, "under the new document");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(targets(&followed), [(sent_to.position, sent_to.id)]);
}

/// Reversing the filters prevents stage reuse while the decision for key 41 is outstanding.
fn held_behind_a_new_document<'e>(
    engine: &'e InProcess,
    members: &PublishedList,
) -> DecisionGuard<&'e InProcess> {
    let now = Instant::now();
    let asks = keyed(41, members);
    let first = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, now);
    let first = first.expect("a decision");
    let mut next = PolicySpec::preset("manual").expect("a built-in preset");
    next.generation = 2;
    let profile = next.profiles.get_mut("manual");
    profile.expect("the preset's profile").filter.reverse();
    let next = AppliedSpec::validate(&next).expect("the document validates");
    engine.apply(next).expect("a number above the standing one");
    first
}

#[test]
fn a_dispatch_on_a_second_target_behind_a_new_document_moves_its_sessions_pin() {
    let engine = preset("manual");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let mut first = held_behind_a_new_document(&engine, &members);
    let claimed = first.take(0).expect("the first target");
    let sent_to = first.take(1).expect("the second target");
    assert_ne!(sent_to.id, claimed.id);
    first.dispatched(now);
    first.completed(&served(sent_to.id), now);
    drop(first);

    let followed = decided(&engine, &keyed(41, &members)).decision;
    let pick = followed.pick().expect("a pick");
    assert_eq!(pick.trace.generation, 2, "under the new document");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(targets(&followed), [(sent_to.position, sent_to.id)]);
}

#[test]
fn a_release_at_a_failed_commit_behind_a_new_document_withdraws_its_sessions_claim() {
    let engine = preset("manual");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let mut first = held_behind_a_new_document(&engine, &members);
    first.released(ReleaseReason::CommitFailed, Instant::now());
    drop(first);

    let placed = decided(&engine, &keyed(41, &members)).decision;
    let pick = placed.pick().expect("a pick");
    assert_eq!(pick.trace.generation, 2, "under the new document");
    assert_ne!(pick.session_verdict, SessionVerdict::Pinned);
    assert!(!pick.trace.drew_first(), "the whole pass places the key");
}

#[test]
fn a_handle_released_as_a_late_decision_gives_its_claim_back_and_a_dropped_one_keeps_it() {
    let engine = preset("manual");
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    for (key, late) in [(71, true), (72, false)] {
        let asks = keyed(key, &members);
        let first = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
        let mut first = first.expect("a decision");
        let verdict = first.decision().pick().expect("a pick").session_verdict;
        let SessionVerdict::Claimed(claimed) = verdict else {
            panic!("a new key's decision claims its worker: {verdict:?}");
        };
        if late {
            first.released(ReleaseReason::LateDecision, now);
        }
        drop(first);
        let next = decided(&engine, &asks).decision;
        let verdict = next.pick().expect("a pick").session_verdict;
        if late {
            let anew = matches!(verdict, SessionVerdict::Claimed(_));
            assert!(anew, "the key is placed anew: {verdict:?}");
        } else {
            assert_eq!(verdict, SessionVerdict::Pinned, "the claim stays");
            assert_eq!(targets(&next)[0].1, claimed);
        }
    }
}

#[test]
fn the_engines_pass_drops_the_session_keys_past_their_end() {
    let engine = preset("manual");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let asks = keyed(51, &members);
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let pinned = first.take(0).expect("the first target");
    first.dispatched(now);
    first.completed(&served(pinned.id), now);
    drop(first);
    let sessions = engine.standing_spec().engine().sessions();
    assert_eq!(sessions.len(), 1);
    // The stock rule sweeps every minute. The first sweep after four idle hours drops the pin.
    engine.sweep(now + Duration::from_secs(14_000));
    assert_eq!(sessions.len(), 1, "inside the idle time");
    engine.sweep(now + Duration::from_secs(14_500));
    assert_eq!(sessions.len(), 0, "past its end");
}

#[test]
fn a_key_idle_past_its_time_keeps_its_worker_until_the_sweep() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the stock rule");
    (rule.ttl_s, rule.sweep_s) = (60, 3_600);
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("it validates"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (asks, now) = (keyed(61, &members), Instant::now());
    let served_at = |secs: u64| {
        let at = now + Duration::from_secs(secs);
        let decided = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, at);
        let mut decided = decided.expect("a decision");
        let verdict = decided.decision().pick().expect("a pick").session_verdict;
        let target = decided.take(0).expect("the first target");
        decided.dispatched(at);
        decided.completed(&served(target.id), at);
        (verdict, target.id)
    };
    let (placed, worker) = served_at(0);
    assert!(matches!(placed, SessionVerdict::Claimed(_)));
    assert_eq!(served_at(61), (SessionVerdict::Pinned, worker));
    assert!(matches!(served_at(3_600).0, SessionVerdict::Claimed(_)));
}

#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(expected = "ahead of the hand-over of its session table")
)]
fn a_document_whose_engine_holds_a_key_is_not_handed_a_table() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let made = spec.engine().sessions();
    made.dispatched(
        Session::from_raw(71),
        SessionVerdict::Pinned,
        WorkerId(1),
        0,
    );
    assert_eq!(made.len(), 1);
    let engine = InProcess::new(spec);
    assert_eq!(engine.sessions.len(), 0);
}

/// The spec supplies both times. The default four-hour idle time could mask a missed update.
#[test]
fn the_session_table_is_the_engines_own_under_every_document() {
    for (name, ruled, idle_s) in [
        ("manual", true, None),
        ("random", false, None),
        ("manual", true, Some(600)),
    ] {
        let document = || {
            let mut document = PolicySpec::preset(name).expect("a built-in preset");
            document.generation = 1;
            if let Some(idle_s) = idle_s {
                let rule = document.rule_mut(0);
                rule.expect("the stock rule").ttl_s = idle_s;
            }
            AppliedSpec::validate(&document).expect("the document validates")
        };
        let alone = document();
        let made = alone.engine().sessions();
        assert_eq!(made.shards() == 1, !ruled, "{name}");
        assert_eq!(made.sweep_micros() != 0, ruled, "{name}");
        if let Some(idle_s) = idle_s {
            let stated = u64::from(idle_s) * 1_000_000;
            assert_eq!(made.absence_micros(), stated, "the rule's own idle time");
        }
        let engine = InProcess::new(document());
        let own = &*engine.sessions;
        assert!(
            std::ptr::eq(engine.spec().engine().sessions(), own),
            "{name}: the document's engine reads the engine's table"
        );
        assert_eq!(own.shards(), shards_for_this_host(), "{name}");
        assert_eq!(
            (own.sweep_micros(), own.absence_micros()),
            (made.sweep_micros(), made.absence_micros()),
            "{name}: the document's two times"
        );
    }
}

#[test]
fn keyed_decisions_reach_all_four_live_workers_after_two_thousand_replacements() {
    let first = |engine: &InProcess, members: &PublishedList, key: u64| {
        let mut asks = keyed(key, members);
        asks.request.facts.seed = 1;
        let named = targets(&decided(engine, &asks).decision);
        let &(place, id) = named.first().expect("a first target");
        (place as usize, id)
    };

    let engine = preset("consistent_hashing");
    let mut live = pool(4);
    let mut members = PublishedList::new(Arc::clone(&live));
    for key in 1..=2_000 {
        let (slot, departed) = first(&engine, &members, key);
        assert_eq!(
            departed,
            records::worker_id(live[slot].as_ref()),
            "key {key}"
        );
        engine.forget(live[slot].url());

        assert_ne!(
            first(&engine, &members, key).1,
            departed,
            "key {key} still picks its departed owner"
        );

        let next = ready_worker(&format!("http://replacement-{key}:8000"), MODEL);
        engine.joined(next.url());
        Arc::make_mut(&mut live)[slot] = next;
        members = PublishedList::new(Arc::clone(&live));

        let (place, id) = first(&engine, &members, 77);
        assert_eq!(
            id,
            records::worker_id(live[place].as_ref()),
            "key 77 after replacement {key}"
        );
    }

    let fresh = preset("consistent_hashing");
    let final_members = PublishedList::new(Arc::clone(&live));
    let mut reached = [false; 4];
    for key in 1..=500 {
        let (place, id) = first(&engine, &members, key);
        assert_eq!(id, records::worker_id(live[place].as_ref()), "key {key}");
        assert_eq!((place, id), first(&fresh, &final_members, key), "key {key}");
        reached[place] = true;
    }
    assert_eq!(reached, [true; 4], "each live worker owns a key");
}

#[test]
fn a_key_with_no_pin_takes_the_lists_turn_and_claims_its_worker() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    let turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.profiles = turns.profiles;
    document.bindings[0].profile = Some("round_robin".into());
    document.rule_mut(0).expect("the stock rule").assignment = Assignment::Delegate;
    document.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("the document validates"));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let ask = |key: u64| decided(&engine, &keyed(key, &members)).decision;
    let places = |decision: &Decision| -> Vec<u32> {
        targets(decision).iter().map(|target| target.0).collect()
    };
    let turned = |from: u32| -> Vec<u32> { (0..4).map(|step| (from + step) % 16).collect() };

    let plain = ask(0);
    let start = places(&plain)[0];
    assert_eq!(places(&plain), turned(start));

    let new = ask(41);
    let pick = new.pick().expect("a pick");
    assert_eq!(places(&new), turned(start + 1), "the list's next turn");
    let claimed = targets(&new)[0];
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(claimed.1));
    assert!(pick.trace.drew_first(), "no pass over the list ran");

    let followed = ask(41);
    let pick = followed.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(targets(&followed), [claimed]);
    assert_eq!(
        places(&ask(0)),
        turned(start + 2),
        "a followed claim turns nothing"
    );

    let down = (start + 3) % 16;
    list[down as usize].set_status(WorkerStatus::NotReady);
    let widened = ask(42);
    let pick = widened.pick().expect("a pick");
    assert!(!pick.trace.drew_first(), "the whole pass places the key");
    let placed = targets(&widened)[0];
    assert_ne!(placed.0, down);
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(placed.1));
    assert_eq!(targets(&ask(42)), [placed]);
    assert_eq!(
        places(&ask(0))[0],
        (start + 4) % 16,
        "the key's request turned once"
    );

    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    assert!(ask(43).pick().is_none(), "no worker is ready");
    for worker in list.iter() {
        worker.set_status(WorkerStatus::Ready);
    }
    assert_eq!(
        places(&ask(0))[0],
        (start + 5) % 16,
        "a key that is shed turns nothing"
    );

    let twice: Arc<[Arc<dyn Worker>]> = list.iter().chain([&list[0]]).cloned().collect();
    let twice = PublishedList::new(twice);
    let passed = decided(&engine, &keyed(44, &twice)).decision;
    let pick = passed.pick().expect("a pick");
    assert!(!pick.trace.drew_first(), "the whole pass places the key");
    assert_eq!(
        pick.session_verdict,
        SessionVerdict::Claimed(targets(&passed)[0].1)
    );
}

#[test]
fn the_size_of_a_block_changes_no_pick_under_a_preset_that_reads_no_block() {
    for name in ["power_of_two", "least_load", "consistent_hashing"] {
        for key in 1..=16 {
            let named = |block_size: u32| {
                let engine = preset(name);
                assert!(engine.spec().reads_no_block(), "{name}");
                let members = PublishedList::new(pool(8));
                let mut asks = keyed(key, &members);
                asks.request.facts.prompt_tokens = 300;
                asks.request.facts.block_size = block_size;
                targets(&decided(&engine, &asks).decision)
            };
            assert_eq!(named(16), named(0), "{name}, key {key}");
        }
    }
}

#[test]
fn an_unlent_ring_walks_on_demand_after_learning_the_pool() {
    let engine = preset("consistent_hashing");
    let list = pool(16);
    list[3].set_status(WorkerStatus::NotReady);
    list[7].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let all_places: Vec<u32> = (0..16).collect();
    let _ = decided(&engine, &keyed(1, &members));
    for key in 1..=32u64 {
        let decision = decided(&engine, &keyed(key, &members)).decision;
        let pick = decision.pick().expect("a pick");
        assert!(
            pick.trace.drew_first(),
            "key {key}: steady-state unlent ring must walk on demand"
        );
        let mut forced = keyed(key, &members);
        forced.request.constraints.places = Some(&all_places);
        let reference = decided(&engine, &forced).decision;
        assert!(
            !reference.pick().expect("a pick").trace.drew_first(),
            "key {key}: reference must run the whole pass"
        );
        assert_eq!(targets(&decision), targets(&reference), "key {key}");
    }
    for worker in list.iter().take(12) {
        worker.set_status(WorkerStatus::NotReady);
    }
    let many_down = decided(&engine, &keyed(5, &members)).decision;
    let mut forced = keyed(5, &members);
    forced.request.constraints.places = Some(&all_places);
    assert_eq!(
        targets(&many_down),
        targets(&decided(&engine, &forced).decision)
    );
    for worker in list.iter() {
        worker.set_status(WorkerStatus::Ready);
    }
    let gone = targets(&decided(&engine, &keyed(7, &members)).decision)[0];
    engine.forget(list[gone.0 as usize].url());
    let after = decided(&engine, &keyed(7, &members)).decision;
    assert_ne!(targets(&after)[0].1, gone.1, "departed owner is skipped");
    let twice: Arc<[Arc<dyn Worker>]> = list.iter().chain([&list[0]]).cloned().collect();
    let twice = PublishedList::new(twice);
    let _ = decided(&engine, &keyed(1, &twice));
    let dup = decided(&engine, &keyed(2, &twice)).decision;
    assert!(
        !dup.pick().expect("a pick").trace.drew_first(),
        "duplicate ids must fall back to the whole pass"
    );
    let mut next = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    next.generation = 2;
    let applied = AppliedSpec::validate(&next).expect("validates");
    engine.apply(applied).expect("applies");
    let after_stale = decided(&engine, &keyed(7, &members)).decision;
    assert_ne!(targets(&after_stale)[0].1, gone.1, "fence survives reload");
    let remaining: Arc<[Arc<dyn Worker>]> = list
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != gone.0 as usize)
        .map(|(_, w)| Arc::clone(w))
        .collect();
    let live_members = PublishedList::new(remaining);
    let _ = decided(&engine, &keyed(1, &live_members));
    let reloaded = decided(&engine, &keyed(5, &live_members)).decision;
    assert!(
        reloaded.pick().expect("a pick").trace.drew_first(),
        "reloaded generation keeps on-demand own-ring walk"
    );
}

#[test]
fn creating_an_unrelated_pool_does_not_invalidate_an_unchanged_own_ring_pool() {
    let engine = preset("consistent_hashing");
    let pool_a = PublishedList::new(pool(8));
    let _ = decided(&engine, &keyed(1, &pool_a));
    let warm = decided(&engine, &keyed(2, &pool_a)).decision;
    assert!(warm.pick().expect("a pick").trace.drew_first());
    let other_workers: Arc<[Arc<dyn Worker>]> = (100..108)
        .map(|at| ready_worker(&format!("http://other-{at}:8000"), MODEL))
        .collect();
    let pool_b = PublishedList::new(other_workers);
    let _ = decided(&engine, &keyed(1, &pool_b));
    let all: Vec<u32> = (0..8).collect();
    for key in 1..=16u64 {
        let after = decided(&engine, &keyed(key, &pool_a)).decision;
        assert!(
            after.pick().expect("a pick").trace.drew_first(),
            "key {key}: creating unrelated pool_b must not force pool_a off its on-demand walk"
        );
        let mut forced = keyed(key, &pool_a);
        forced.request.constraints.places = Some(&all);
        let reference = decided(&engine, &forced).decision;
        assert!(!reference.pick().expect("a pick").trace.drew_first());
        assert_eq!(targets(&after), targets(&reference), "key {key}");
    }
}

#[test]
fn an_unlent_client_key_walks_on_demand_and_respects_overload_veto() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let _ = decided(&engine, &keyed(1, &members));
    let mut asks = keyed(0, &members);
    asks.request.facts.client_key = 42;
    let decision = decided(&engine, &asks).decision;
    assert!(
        decision.pick().expect("a pick").trace.drew_first(),
        "unlent client-keyed request must take the on-demand walk"
    );
    let all: Vec<u32> = (0..8).collect();
    let mut forced = keyed(0, &members);
    forced.request.facts.client_key = 42;
    forced.request.constraints.places = Some(&all);
    let reference = decided(&engine, &forced).decision;
    assert!(!reference.pick().expect("a pick").trace.drew_first());
    assert_eq!(targets(&decision), targets(&reference));
    let owner_place = targets(&decision)[0].0 as usize;
    list[owner_place].set_overloaded(true);
    let steered = decided(&engine, &asks).decision;
    assert!(steered.pick().expect("a pick").trace.drew_first());
    assert_eq!(targets(&steered)[0], targets(&decision)[1]);
}

#[test]
fn sixty_five_warmed_unlent_pools_keep_their_on_demand_walk_in_round_robin() {
    let engine = preset("consistent_hashing");
    let pools: Vec<PublishedList> = (0..65)
        .map(|p| {
            let workers: Arc<[Arc<dyn Worker>]> = (0..4)
                .map(|w| ready_worker(&format!("http://pool-{p}-w-{w}:8000"), MODEL))
                .collect();
            PublishedList::new(workers)
        })
        .collect();
    for list in &pools {
        let _ = decided(&engine, &keyed(1, list));
    }
    let all: Vec<u32> = (0..4).collect();
    for (p, list) in pools.iter().enumerate() {
        let decision = decided(&engine, &keyed(7 + p as u64, list)).decision;
        assert!(
            decision.pick().expect("a pick").trace.drew_first(),
            "pool {p} of 65 must stay on its on-demand walk without eviction"
        );
        let mut forced = keyed(7 + p as u64, list);
        forced.request.constraints.places = Some(&all);
        let reference = decided(&engine, &forced).decision;
        assert!(!reference.pick().expect("a pick").trace.drew_first());
        assert_eq!(targets(&decision), targets(&reference), "pool {p}");
    }
}

#[test]
fn overlapping_in_process_pools_keep_each_lists_own_ring_and_skip_retired_workers() {
    let engine = preset("consistent_hashing");
    let shared: Arc<[Arc<dyn Worker>]> = (1_000..=1_063)
        .map(|at| ready_worker(&format!("http://shared-{at}:8000"), MODEL))
        .collect();
    let sole_worker = ready_worker("http://sole-2024:8000", MODEL);
    let pool1 = PublishedList::new(Arc::clone(&shared));
    let pool2 = PublishedList::new(Arc::clone(&shared));
    let pool3 = PublishedList::new(Arc::from([Arc::clone(&sole_worker)]));
    let pool4 = PublishedList::new(Arc::from([
        Arc::clone(&shared[0]),
        Arc::clone(&sole_worker),
    ]));
    for list in [&pool1, &pool2, &pool3, &pool4] {
        let _ = decided(&engine, &keyed(1, list));
    }
    let pick3 = decided(&engine, &keyed(2, &pool3)).decision;
    assert!(pick3.pick().expect("a pick").trace.drew_first());
    assert_eq!(
        targets(&pick3),
        [(0, WorkerId::from_address(sole_worker.url()))]
    );

    let pick4 = decided(&engine, &keyed(2, &pool4)).decision;
    assert!(pick4.pick().expect("a pick").trace.drew_first());
    let all4 = [0u32, 1];
    let mut forced4 = keyed(2, &pool4);
    forced4.request.constraints.places = Some(&all4);
    let ref4 = decided(&engine, &forced4).decision;
    assert!(!ref4.pick().expect("a pick").trace.drew_first());
    assert_eq!(targets(&pick4), targets(&ref4));

    engine.forget(shared[0].url());
    let after_forget = decided(&engine, &keyed(2, &pool4)).decision;
    assert!(
        !after_forget.pick().expect("a pick").trace.drew_first(),
        "stale list holding a retired worker must fall back to the whole pass"
    );
    assert_eq!(
        targets(&after_forget)[0],
        (1, WorkerId::from_address(sole_worker.url()))
    );
    assert_eq!(
        targets(&after_forget),
        targets(&decided(&engine, &forced4).decision)
    );
    let clean_pool3 = decided(&engine, &keyed(2, &pool3)).decision;
    assert!(
        clean_pool3.pick().expect("a pick").trace.drew_first(),
        "live list without the retired worker keeps its on-demand walk"
    );
}

#[test]
fn first_unlent_keyed_decision_uses_the_lists_ring_directly_without_building_two_rings() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let first = decided(&engine, &keyed(1, &members)).decision;
    assert!(
        first.pick().expect("a pick").trace.drew_first(),
        "first unlent keyed decision must walk the list's ring directly instead of building two rings"
    );
    let all: Vec<u32> = (0..8).collect();
    let mut forced = keyed(1, &members);
    forced.request.constraints.places = Some(&all);
    let reference = decided(&engine, &forced).decision;
    assert!(!reference.pick().expect("a pick").trace.drew_first());
    assert_eq!(targets(&first), targets(&reference));
}

#[test]
fn a_snapshot_omitting_an_excluded_worker_skips_it_on_a_stale_list() {
    use crate::{engine::in_process::single::tests::engines, tracking::Membership};

    let dp_list = engines(&[4, 4]).0;
    for (label, list, exclude_during_warm) in [
        ("single-rank excluded", pool(8), true),
        ("single-rank unexcluded", pool(8), false),
        ("dp-ranks unexcluded", Arc::clone(&dp_list), false),
        ("dp-ranks excluded", dp_list, true),
    ] {
        let engine = preset("consistent_hashing");
        let members = PublishedList::new(Arc::clone(&list));
        let owner_id =
            targets(&decided(&preset("consistent_hashing"), &keyed(1, &members)).decision)[0].1;
        let excluded = [owner_id];
        let mut warm = keyed(1, &members);
        if exclude_during_warm {
            warm.request.constraints.excluded = &excluded;
        }
        let _ = decided(&engine, &warm);
        let stay: Vec<WorkerId> = list
            .iter()
            .map(|w| WorkerId::from_address(w.url()))
            .filter(|&id| id != owner_id)
            .collect();
        engine.on_membership(&Membership::Snapshot(&stay));
        let after = decided(&engine, &keyed(1, &members)).decision;
        assert_ne!(
            targets(&after)[0].1,
            owner_id,
            "{label}: snapshot-omitted worker must not be picked"
        );
    }
}

#[test]
fn a_snapshot_after_dropping_a_warmed_list_still_skips_the_departed_owner() {
    use crate::tracking::Membership;

    let engine = preset("consistent_hashing");
    let list = pool(8);
    let list_a = PublishedList::new(Arc::clone(&list));
    let list_b = PublishedList::new(Arc::clone(&list));
    let warm = decided(&engine, &keyed(1, &list_a)).decision;
    assert!(warm.pick().expect("a pick").trace.drew_first());
    let owner_id = targets(&warm)[0].1;
    drop(list_a);

    let stay: Vec<WorkerId> = list
        .iter()
        .map(|w| WorkerId::from_address(w.url()))
        .filter(|&id| id != owner_id)
        .collect();
    engine.on_membership(&Membership::Snapshot(&stay));

    let after = decided(&engine, &keyed(1, &list_b)).decision;
    assert_ne!(
        targets(&after)[0].1,
        owner_id,
        "dropped warmed list must still fence snapshot-omitted owner for unvisited stale list"
    );
}

#[test]
fn three_consistent_hash_profiles_walk_many_pools_and_fence_dropped_list_snapshots() {
    use crate::{
        document::spec::{BindingSpec, Match, ProfileNames},
        tracking::Membership,
    };

    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let base = document.profiles["consistent_hashing"].clone();
    document.bindings.clear();
    let models = ["m-0", "m-1", "m-2"];
    for (idx, model) in models.iter().enumerate() {
        let name = format!("ch-{idx}");
        document.profiles.insert(name.clone(), base.clone());
        document.bindings.push(BindingSpec {
            matcher: Match {
                model: (*model).to_string(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One(name)),
            ..BindingSpec::default()
        });
    }
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("validates"));
    let reference_engine = InProcess::new(AppliedSpec::validate(&document).expect("validates"));
    let worker_lists: Vec<Arc<[Arc<dyn Worker>]>> = (0..65)
        .map(|p| {
            (0..4)
                .map(|at| ready_worker(&format!("http://multi-{p}-{at}:8000"), MODEL))
                .collect()
        })
        .collect();
    let mut pools: Vec<PublishedList> = worker_lists
        .iter()
        .map(|list| PublishedList::new(Arc::clone(list)))
        .collect();
    let reference_pools: Vec<PublishedList> = worker_lists
        .iter()
        .map(|list| PublishedList::new(Arc::clone(list)))
        .collect();
    let stale_pool0 = PublishedList::new(Arc::clone(&worker_lists[0]));
    let all = [0u32, 1, 2, 3];

    fn ask_model<'a>(model: &'static str, key: u64, members: &'a PublishedList) -> Asks<'a> {
        let mut ask = keyed(key, members);
        ask.request.facts.model = model;
        ask
    }
    for (p, (list, ref_list)) in pools.iter().zip(&reference_pools).enumerate() {
        for &model in &models {
            let decision = decided(&engine, &ask_model(model, 7 + p as u64, list)).decision;
            assert!(
                decision.pick().expect("a pick").trace.drew_first(),
                "{model} pool {p}: must walk on demand"
            );
            let mut forced = ask_model(model, 7 + p as u64, ref_list);
            forced.request.constraints.places = Some(&all);
            let reference = decided(&reference_engine, &forced).decision;
            assert!(!reference.pick().expect("a pick").trace.drew_first());
            assert_eq!(targets(&decision), targets(&reference), "{model} pool {p}");
        }
    }

    let owner0 = targets(&decided(&engine, &ask_model("m-0", 7, &pools[0])).decision)[0].1;
    drop(pools.remove(0));
    let stay: Vec<WorkerId> = worker_lists
        .iter()
        .flat_map(|list| list.iter().map(|w| WorkerId::from_address(w.url())))
        .filter(|&id| id != owner0)
        .collect();
    engine.on_membership(&Membership::Snapshot(&stay));

    for &model in &models {
        let after = decided(&engine, &ask_model(model, 7, &stale_pool0)).decision;
        assert_ne!(
            targets(&after)[0].1,
            owner0,
            "{model}: all three profiles must skip snapshot-omitted owner after list drop"
        );
    }
}

#[test]
fn a_fresh_pool_after_empty_snapshot_keeps_key_affinity() {
    use crate::tracking::Membership;

    let engine = preset("consistent_hashing");
    engine.on_membership(&Membership::Snapshot(&[]));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let all = [0u32, 1];
    let mut ask1 = keyed(1, &members);
    ask1.request.facts.seed = 1;
    let mut ask2 = keyed(1, &members);
    ask2.request.facts.seed = 2;
    let pick1 = decided(&engine, &ask1).decision;
    let pick2 = decided(&engine, &ask2).decision;
    assert!(pick1.pick().expect("a pick").trace.drew_first());
    assert!(pick2.pick().expect("a pick").trace.drew_first());
    assert_eq!(targets(&pick1)[0], targets(&pick2)[0]);

    ask1.request.constraints.places = Some(&all);
    ask2.request.constraints.places = Some(&all);
    let full1 = decided(&engine, &ask1).decision;
    let full2 = decided(&engine, &ask2).decision;
    assert!(!full1.pick().expect("a pick").trace.drew_first());
    assert_eq!(targets(&full1)[0], targets(&full2)[0]);
    assert_eq!(targets(&pick1)[0], targets(&full1)[0]);
}

#[test]
fn overloaded_owner_place_probes_beside_without_writing_the_pool() {
    use std::cell::Cell;

    use crate::{
        document::spec::MANUAL_SESSION_HEADER,
        engine::{records::RECORDS_WRITTEN, PlaceRequest},
    };

    let engine: &'static InProcess = Box::leak(Box::new(preset("consistent_hashing")));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
    let make_req = || PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&make_req()).expect("initial placement");
    let owner = list
        .iter()
        .position(|w| Arc::ptr_eq(w, &placed.worker))
        .expect("owner in list");
    let next1 = (owner + 1) % 8;
    let next2 = (owner + 2) % 8;

    for worker in list.iter() {
        worker.set_overloaded(true);
    }
    list[next1].set_overloaded(false);
    RECORDS_WRITTEN.with(|c| c.set(0));
    let placed = engine.place(&make_req()).expect("healthy neighbor stands");
    assert!(Arc::ptr_eq(&placed.worker, &list[owner]));
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 2);

    engine.forget(list[next1].url());
    list[next2].set_overloaded(false);
    RECORDS_WRITTEN.with(|c| c.set(0));
    let placed = engine
        .place(&make_req())
        .expect("second neighbor stands past retired first");
    assert!(Arc::ptr_eq(&placed.worker, &list[owner]));
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 3);

    list[next2].set_overloaded(true);
    RECORDS_WRITTEN.with(|c| c.set(0));
    let placed = engine.place(&make_req()).expect("falls back to full pass");
    assert!(Arc::ptr_eq(&placed.worker, &list[owner]));
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4 + 8);
}

#[test]
fn a_readmitted_worker_dropped_by_a_second_snapshot_is_still_fenced() {
    use crate::tracking::Membership;

    let engine = preset("consistent_hashing");
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let warm = decided(&engine, &keyed(1, &members)).decision;
    assert!(warm.pick().expect("a pick").trace.drew_first());
    let owner = targets(&warm)[0].1;
    let other = list
        .iter()
        .map(|w| WorkerId::from_address(w.url()))
        .find(|&id| id != owner)
        .expect("other worker");

    engine.on_membership(&Membership::Snapshot(&[other]));
    engine.on_membership(&Membership::Snapshot(&[owner, other]));
    engine.on_membership(&Membership::Snapshot(&[other]));

    let after = decided(&engine, &keyed(1, &members)).decision;
    assert_ne!(
        targets(&after)[0].1,
        owner,
        "readmitted worker dropped by a second snapshot must stay fenced"
    );

    engine.on_membership(&Membership::Added(owner));
    engine.on_membership(&Membership::Snapshot(&[other]));
    let after_added = decided(&engine, &keyed(1, &members)).decision;
    assert_ne!(
        targets(&after_added)[0].1,
        owner,
        "worker readmitted via Added then dropped by Snapshot must stay fenced"
    );
}

#[test]
fn lent_ring_and_unrelated_model_lists_do_not_build_list_rings() {
    use crate::document::spec::{BindingSpec, Match, ProfileNames};

    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let rr = PolicySpec::preset("round_robin")
        .expect("round_robin preset")
        .profiles
        .remove("round_robin")
        .expect("round_robin profile");
    document.profiles.insert("round_robin".into(), rr);
    document.bindings = vec![
        BindingSpec {
            matcher: Match {
                model: "m-ch".into(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One("consistent_hashing".into())),
            ..BindingSpec::default()
        },
        BindingSpec {
            matcher: Match {
                model: "m-rr".into(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One("round_robin".into())),
            ..BindingSpec::default()
        },
    ];
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("validates"));

    let rr_list = PublishedList::new(pool(4));
    let mut rr_ask = keyed(1, &rr_list);
    rr_ask.request.facts.model = "m-rr";
    let _ = decided(&engine, &rr_ask);
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(rr_list.lent())
            .expect("rr list filled");
        assert!(
            members.records(&doc.spec, engine.clock()).ring().is_none(),
            "unrelated round-robin model list must not build a list ring"
        );
    }

    let lent_workers = pool(4);
    let lent_list = PublishedList::new(Arc::clone(&lent_workers));
    let host_ring = InOrder(lent_workers.iter().map(|w| w.url().to_owned()).collect());
    let pos = [host_ring.position("talk-1")];
    let mut lent_ask = keyed(1, &lent_list);
    lent_ask.request.facts.model = "m-ch";
    lent_ask.request.facts.ring = Some(&host_ring);
    lent_ask.request.facts.ring_positions = &pos;
    let lent_pick = decided(&engine, &lent_ask).decision;
    assert!(lent_pick.pick().expect("a pick").trace.drew_first());
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(lent_list.lent())
            .expect("lent list filled");
        assert!(
            members.records(&doc.spec, engine.clock()).ring().is_none(),
            "host that lends its own ring must not build a list ring"
        );
    }

    let unlent_list = PublishedList::new(pool(4));
    let mut unlent_ask = keyed(1, &unlent_list);
    unlent_ask.request.facts.model = "m-ch";
    let unlent_pick = decided(&engine, &unlent_ask).decision;
    assert!(unlent_pick.pick().expect("a pick").trace.drew_first());
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(unlent_list.lent())
            .expect("unlent list filled");
        assert!(
            members.records(&doc.spec, engine.clock()).ring().is_some(),
            "unlent consistent-hashing list builds and caches its ring"
        );
    }
}

#[test]
fn disjoint_consistent_hash_profiles_keep_listed_ids_isolated() {
    use crate::{
        document::spec::{BindingSpec, Match, ProfileNames},
        tracking::Membership,
    };

    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let base = document.profiles["consistent_hashing"].clone();
    document.bindings.clear();
    for (idx, model) in ["m-0", "m-1"].iter().enumerate() {
        let name = format!("ch-{idx}");
        document.profiles.insert(name.clone(), base.clone());
        document.bindings.push(BindingSpec {
            matcher: Match {
                model: (*model).into(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One(name)),
            ..BindingSpec::default()
        });
    }
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("validates"));
    let workers0: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|at| ready_worker(&format!("http://iso0-{at}:8000"), "m-0"))
        .collect();
    let workers1: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|at| ready_worker(&format!("http://iso1-{at}:8000"), "m-1"))
        .collect();
    let list0 = PublishedList::new(Arc::clone(&workers0));
    let stale0 = PublishedList::new(Arc::clone(&workers0));
    let list1 = PublishedList::new(Arc::clone(&workers1));

    let mut ask0 = keyed(7, &list0);
    ask0.request.facts.model = "m-0";
    let pick0 = decided(&engine, &ask0).decision;
    assert!(pick0.pick().expect("a pick").trace.drew_first());
    let owner0 = targets(&pick0)[0].1;

    let mut ask1 = keyed(7, &list1);
    ask1.request.facts.model = "m-1";
    let pick1 = decided(&engine, &ask1).decision;
    assert!(pick1.pick().expect("a pick").trace.drew_first());

    drop(list0);
    let stay: Vec<WorkerId> = workers0
        .iter()
        .chain(workers1.iter())
        .map(|w| WorkerId::from_address(w.url()))
        .filter(|&id| id != owner0)
        .collect();
    engine.on_membership(&Membership::Snapshot(&stay));

    let mut after0 = keyed(7, &stale0);
    after0.request.facts.model = "m-0";
    let decided0 = decided(&engine, &after0).decision;
    assert_ne!(
        targets(&decided0)[0].1,
        owner0,
        "m-0 scorer must fence its own departed owner"
    );

    let mut after1 = keyed(7, &stale0);
    after1.request.facts.model = "m-1";
    let decided1 = decided(&engine, &after1).decision;
    assert!(
        decided1.pick().expect("a pick").trace.drew_first(),
        "m-1 scorer must not have tracked m-0's pool ids or set its fenced flag"
    );
    assert_eq!(
        targets(&decided1)[0].1,
        owner0,
        "m-1 scorer must not fence an unrelated model's snapshot-omitted worker"
    );
}

#[test]
fn profile_above_sixty_four_notes_list_members_for_snapshot_fencing() {
    use crate::{
        document::spec::{BindingSpec, Match, ProfileNames},
        tracking::Membership,
    };

    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let base = document.profiles["consistent_hashing"].clone();
    document.bindings.clear();
    for idx in 0..66 {
        let name = format!("ch-{idx:02}");
        document.profiles.insert(name.clone(), base.clone());
        document.bindings.push(BindingSpec {
            matcher: Match {
                model: format!("m-{idx:02}"),
                ..Match::default()
            },
            profile: Some(ProfileNames::One(name)),
            ..BindingSpec::default()
        });
    }
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("validates"));
    let workers = pool(4);
    let list_a = PublishedList::new(Arc::clone(&workers));
    let list_b = PublishedList::new(Arc::clone(&workers));

    let mut warm = keyed(1, &list_a);
    warm.request.facts.model = "m-65";
    let pick = decided(&engine, &warm).decision;
    assert!(pick.pick().expect("a pick").trace.drew_first());
    let owner = targets(&pick)[0].1;
    let second = decided(&engine, &warm).decision;
    assert!(second.pick().expect("a pick").trace.drew_first());
    drop(list_a);

    let stay: Vec<WorkerId> = workers
        .iter()
        .map(|w| WorkerId::from_address(w.url()))
        .filter(|&id| id != owner)
        .collect();
    engine.on_membership(&Membership::Snapshot(&stay));

    let mut after = keyed(1, &list_b);
    after.request.facts.model = "m-65";
    let decided_after = decided(&engine, &after).decision;
    assert_ne!(
        targets(&decided_after)[0].1,
        owner,
        "profile index >= 64 must record listed members and fence dropped-list snapshots"
    );
}
