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

#[tokio::test]
async fn decide_pin_and_decide_reconcile_placeholder_overlap_when_facts_overlap_is_unset() {
    use serde_json::json;
    use smg_worker::{
        common_proto::EngineLoad,
        load::monitor::WorkerMonitor,
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType},
    };

    use crate::{
        engine::{
            decision::Target,
            records::{worker_id, DecisionClock, Live, PoolRecords},
        },
        stages::lifecycle::Lifecycle,
        tracking::lease::Lease,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let mk = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register");
        w
    };
    let w0 = mk("grpc://keys-pin-a.invalid:50051");
    let w1 = mk("grpc://keys-pin-b.invalid:50051");
    w1.increment_load();
    w1.increment_load();
    let workers = [Arc::clone(&w0), Arc::clone(&w1)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "sessions": { "sticky": {} },
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
                    {
                        "has-room": {
                            "used": {
                                "load.waiting_uncached_tokens": 1.0,
                                "sent.tokens": 1.0
                            },
                            "capacity_per_worker": 5_000.0
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "sessions": "sticky" }]
    }))
    .expect("spec");
    let spec = AppliedSpec::validate(&doc).expect("valid");
    let clock = DecisionClock::new();
    let pool_rec = PoolRecords::new(&workers, &spec, &clock);

    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);
    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };

    monitor.apply_pushed_load(&w0, 0, &idle, t_send);
    monitor.apply_pushed_load(&w1, 0, &idle, t_send);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();

    let live1 = Live::at(spec.engine(), &clock, t_send, Some(&snap1), None);
    let mut seed_facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        session_key: Identity::plain("keys-pin-session"),
        ..RequestFacts::default()
    };
    let seeded = records::decide(
        spec.engine(),
        &pool_rec,
        &workers,
        &live1,
        &mut seed_facts,
        &Constraints::default(),
    );
    let seeded_pick = seeded.pick().expect("initial pin pick");
    assert_eq!(
        seeded_pick.session_verdict,
        SessionVerdict::Claimed(worker_id(w0.as_ref()))
    );
    let target0 = *seeded_pick.targets.first().expect("initial pin target");
    assert_eq!(target0.position, 0);
    let lease = Lease {
        issued_micros: clock.micros(t_send),
        tokens: 4_000,
        session: seed_facts.session(),
        session_verdict: seeded_pick.session_verdict,
        ..Lease::default()
    };
    let dispatch_target = Target {
        position: 0,
        id: worker_id(w0.as_ref()),
        dp_rank: 0,
        pair: None,
    };
    spec.engine()
        .on_dispatched(&lease, &dispatch_target, Side::Single, 0);
    w0.increment_load();
    w1.decrement_load();
    w1.decrement_load();

    monitor.apply_pushed_load(&w0, 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&w1, 0, &idle, t_ph);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let live2 = Live::at(spec.engine(), &clock, now, Some(&snap2), None);

    let mut pin_facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        session_key: Identity::plain("keys-pin-session"),
        ..RequestFacts::default()
    };
    assert!(pin_facts.overlap.is_none());
    let pinned = super::decide_pin(
        spec.engine(),
        &pool_rec,
        &workers,
        &live2,
        &mut pin_facts,
        &Constraints::default(),
    )
    .expect("decide_pin must reconcile 4000 placeholder + 4000 send <= 5000 cap");
    let pick = pinned.pick().expect("pinned pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(
        pick.targets.first().map(|t| t.position),
        Some(0),
        "decide_pin must keep pinned worker 0"
    );

    let mut keyed_facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        session_key: Identity::plain("keys-pin-session"),
        ..RequestFacts::default()
    };
    assert!(keyed_facts.overlap.is_none());
    let keyed = super::decide(
        spec.engine(),
        &pool_rec,
        &workers,
        &live2,
        &mut keyed_facts,
        &Constraints::default(),
        None,
    )
    .expect("keys::decide must reconcile 4000 placeholder + 4000 send <= 5000 cap");
    let kpick = keyed.pick().expect("keyed pick");
    assert_eq!(kpick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(
        kpick.targets.first().map(|t| t.position),
        Some(0),
        "keys::decide must keep pinned worker 0"
    );
}
