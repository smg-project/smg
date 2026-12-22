use super::{
    bare::{leveled, stated, word_under, Noted},
    *,
};
use crate::{
    engine::{
        decision_engine::{Decides, Leased},
        framework::AloneAsks,
        in_process::single::tests::{request, Asks},
    },
    tracking::lease::TransportClass,
};

const ATTEMPTS: [u8; 2] = [0, 1];

fn attempted<'a>(members: &'a PublishedList, prompt: Prompt<'a>, attempt: u8) -> PlaceRequest<'a> {
    PlaceRequest {
        attempt,
        ..stated(members, prompt)
    }
}

fn stock() -> &'static InProcess {
    hosted(preset("power_of_two"))
}

fn stock_under(edit: impl FnOnce(&mut PolicySpec)) -> &'static InProcess {
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    edit(&mut document);
    hosted(engine_of(&document))
}

fn heard() -> (&'static InProcess, Arc<Noted>) {
    heard_under(|_| {})
}

fn heard_under(edit: impl FnOnce(&mut PolicySpec)) -> (&'static InProcess, Arc<Noted>) {
    let stock = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let mut score = stock.profiles["power_of_two"].score.clone();
    leveled(true, move |document| {
        let profile = document.profiles.get_mut("power_of_two");
        let profile = profile.expect("the preset's profile");
        score.append(&mut profile.score);
        profile.score = score;
        edit(document);
    })
}

fn keyed_by_id(document: &mut PolicySpec) {
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
}

#[derive(Debug)]
struct Quiet;

impl Lifecycle for Quiet {}

impl Scorer for Quiet {
    fn name(&self) -> &'static str {
        "quiet"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        false
    }
}

fn quiet() -> &'static InProcess {
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("quiet", || Box::new(Quiet));
    added.expect("a free name");
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile").score = vec!["quiet".into()];
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    hosted(InProcess::new(spec.expect("the stages hold the scorer")))
}

fn bare_lease(engine: &'static InProcess) -> Option<Leased> {
    let members = PublishedList::new(pool(8));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let request = stated(&members, Prompt::NONE);
    let call = Call::default();
    let made = Made::asked(loaded, &request, &call);
    let plain = made.plain().expect("a plain request");
    let mut whole = None;
    loaded.decide_bare_at(&made, plain, own, 7, Instant::now(), &mut whole);
    whole.expect("the decision").0.lease
}

pub(super) fn counted(engine: &InProcess, worker: WorkerId) -> ([u64; 4], Vec<u64>) {
    let row = Candidate {
        id: worker,
        ..Candidate::default()
    };
    let pass = engine.standing_spec().engine().sent_credits[0].pass(&RequestFacts::default());
    let held = pass.of(&row);
    let mut at = Vec::new();
    pass.sends(&row, |at_micros, _| at.push(at_micros));
    at.sort_unstable();
    let unsized_requests = u64::from(held.unsized_requests);
    let sizes = [u64::from(held.requests), held.tokens, unsized_requests];
    ([sizes[0], sizes[1], sizes[2], held.estimated_tokens], at)
}

fn counted_over(engine: &InProcess, list: &[Arc<dyn Worker>]) -> ([u64; 4], Vec<u64>) {
    let (mut sums, mut all) = ([0; 4], Vec::new());
    for worker in list {
        let (sizes, mut at) = counted(engine, worker_id(worker.as_ref()));
        for (sum, size) in sums.iter_mut().zip(sizes) {
            *sum += size;
        }
        all.append(&mut at);
    }
    all.sort_unstable();
    (sums, all)
}

fn ok() -> Outcome {
    Outcome::reported(200, TransportClass::Ok)
}

#[test]
fn a_place_whose_sends_alone_are_counted_is_issued_no_lease() {
    let engine = stock();
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    assert!(engine.loaded().document.owes_sends_alone);
    assert!(bare_lease(engine).is_none(), "no lease is issued");

    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..16 {
        let request = stated(&members, Prompt::NONE);
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
    }
    assert_eq!(ids(), before, "no id is taken");
    assert_eq!(counted_over(engine, &list).0[0], 16, "each send is counted");

    let asks = Asks::of(request(), Some(&members));
    let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
    let (decided, _) = answered.expect("an answer").whole().expect("no place");
    assert!(decided.lease.is_some(), "the engine's own entry is leased");
    assert!(ids() > before, "its lease takes an id");
}

#[test]
fn a_stage_that_takes_a_leases_word_keeps_the_lease() {
    let (engine, noted) = heard();
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    assert!(!engine.loaded().document.owes_sends_alone);
    assert!(bare_lease(engine).is_some(), "a lease is issued");
    assert_eq!(noted.issued.lock().len(), 1, "the stage hears the issue");
}

#[test]
fn a_document_that_keeps_a_sample_keeps_the_lease() {
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = 1;
    let engine = hosted(engine_of(&document));
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    assert!(!engine.loaded().document.owes_sends_alone);
    assert!(bare_lease(engine).is_some(), "a lease is issued");
}

#[test]
fn a_place_whose_document_counts_no_send_owes_nothing() {
    let engine = quiet();
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    assert!(!engine.loaded().document.owes_sends_alone);
    assert!(bare_lease(engine).is_none(), "no lease is issued");
    let members = PublishedList::new(pool(8));
    let request = stated(&members, Prompt::NONE);
    let placement = engine.place(&request).expect("a placement");
    assert!(!placement.owes_events(), "nothing is owed");
}

#[test]
fn a_send_feeds_the_count_alike_under_a_lease_and_under_none() {
    let tokens: Vec<u32> = (0..300).collect();
    let prompts = [
        Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        Prompt {
            text: Some("a prompt of text, with two words and more"),
            ..Prompt::NONE
        },
        Prompt::NONE,
    ];
    for attempt in ATTEMPTS {
        let mut held = Vec::new();
        let mut leased = Vec::new();
        for engine in [heard().0, stock()] {
            let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
            let ids_before = ids();
            let list = pool(8);
            let members = PublishedList::new(Arc::clone(&list));
            let now = || engine.clock.micros(Instant::now());
            let mut sent = HashMap::<WorkerId, u64>::new();
            let mut said = Vec::new();
            for prompt in prompts.iter().cycle().take(24) {
                let request = attempted(&members, *prompt, attempt);
                let mut placement = engine.place(&request).expect("a placement");
                assert_eq!(placement.id(), worker_id(placement.worker.as_ref()));
                assert!(placement.owes_events(), "the send is owed");
                let before = now();
                placement.sent(Side::Single);
                said.push((before, now()));
                assert!(placement.owes_events(), "the end is owed");
                let taken = placement.id();
                *sent.entry(taken).or_default() += 1;
                placement.ended(Side::Single, ok());
                assert!(!placement.owes_events(), "nothing is owed behind the end");
                let other = |worker: &&Arc<dyn Worker>| worker_id(worker.as_ref()) != taken;
                placement.worker = Arc::clone(list.iter().find(other).expect("another worker"));
                assert_eq!(placement.id(), taken, "the target's id");
            }
            for worker in list.iter() {
                let id = worker_id(worker.as_ref());
                let requests = counted(engine, id).0[0];
                assert_eq!(requests, sent.get(&id).copied().unwrap_or(0), "{id:?}");
            }
            let (sums, at) = counted_over(engine, &list);
            assert_eq!(at.len(), said.len());
            // A send is dated the whole microseconds from its decision behind the decision's own
            // instant: at most one short of the clock's read ahead of the word.
            for (at, (before, after)) in at.iter().zip(&said) {
                assert!((before.saturating_sub(1)..=*after).contains(at), "{at}");
            }
            held.push(sums);
            leased.push(ids() > ids_before);
        }
        assert_eq!(leased, [true, false], "attempt {attempt}: the two roads");
        assert_eq!(
            held[0], held[1],
            "attempt {attempt}: under a lease, and under none"
        );
        assert_eq!(held[0][..3], [24, 8 * 300, 16]);
    }
}

#[test]
fn a_send_is_counted_once_where_it_is_said() {
    for (engine, _leased, attempt) in [
        (heard().0, true, 0),
        (stock(), false, 0),
        (heard().0, true, 1),
        (stock(), false, 1),
    ] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let total = || counted_over(engine, &list).0[0];
        let place = || {
            let request = attempted(&members, Prompt::NONE, attempt);
            engine.place(&request).expect("a placement").kept()
        };

        drop(place());
        assert_eq!(total(), 0, "dropped unsent");

        let mut twice = place();
        twice.sent(Side::Single);
        twice.sent(Side::Single);
        assert_eq!(total(), 1, "said twice");
        assert_eq!(counted(engine, twice.id()).0[0], 1, "on its worker's rank");
        twice.ended(Side::Single, ok());
        twice.sent(Side::Single);
        assert_eq!(total(), 1, "said again behind the end");

        let mut named = place();
        named.sent(Side::Encode);
        assert_eq!(total(), 1, "an encode side's word");
        named.sent(Side::Prefill);
        assert_eq!(total(), 2, "any other side's");

        let (mut side, decode) = place().sides();
        assert!(decode.is_none(), "a single request has one side");
        assert!(
            !side.side_end().is_empty(),
            "least-load hands an end handle"
        );
        side.sent();
        side.sent();
        drop(side);
        assert_eq!(total(), 3, "a side counts its send once");
        assert_eq!(engine.unheard(), 0);
    }
}

#[test]
fn an_end_said_with_no_send_counts_the_send_first() {
    for (engine, attempt) in [(heard().0, 0), (stock(), 0), (heard().0, 1), (stock(), 1)] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let now = || engine.clock.micros(Instant::now());
        let place = || {
            let request = attempted(&members, Prompt::NONE, attempt);
            engine.place(&request).expect("a placement").kept()
        };

        let mut placement = place();
        let before = now();
        placement.ended(
            Side::Single,
            Outcome::reported(502, TransportClass::ServerError),
        );
        let after = now();
        assert!(!placement.owes_events(), "nothing is owed behind the end");
        let (sizes, at) = counted(engine, placement.id());
        assert_eq!((sizes[0], at.len()), (1, 1), "the send is counted");
        assert!(
            (before.saturating_sub(1)..=after).contains(&at[0]),
            "{at:?}"
        );

        let (side, _) = place().sides();
        drop(side);
        assert_eq!(counted_over(engine, &list).0[0], 1, "a side never sent");
    }
}

#[test]
fn a_send_behind_a_removal_or_a_list_that_moved_is_counted_as_a_leases_dispatch() {
    for (engine, attempt) in [(heard().0, 0), (stock(), 0), (heard().0, 1), (stock(), 1)] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let ids: Vec<WorkerId> = list
            .iter()
            .map(|worker| worker_id(worker.as_ref()))
            .collect();
        let counts = || {
            ids.iter()
                .map(|&id| counted(engine, id).0[0])
                .collect::<Vec<u64>>()
        };
        let only = |id: WorkerId| {
            ids.iter()
                .map(|&at| u64::from(at == id))
                .collect::<Vec<u64>>()
        };
        let place = |members: &PublishedList| {
            let request = attempted(members, Prompt::NONE, attempt);
            engine.place(&request).expect("a placement").kept()
        };

        let mut gone = place(&members);
        engine.forget(gone.worker.url());
        gone.sent(Side::Single);
        assert_eq!(counts(), only(gone.id()), "behind its worker's removal");
        engine.joined(gone.worker.url());
        assert_eq!(counts(), [0; 8], "a join forgets what the id held");

        let mut moved = place(&members);
        let next: Arc<[Arc<dyn Worker>]> = list.iter().rev().take(5).cloned().collect();
        let next = PublishedList::new(next);
        drop(place(&next));
        moved.sent(Side::Single);
        assert_eq!(counts(), only(moved.id()), "behind a list that moved");
    }
}

#[test]
fn a_send_said_behind_a_new_document_is_counted_in_the_document_in_force() {
    for attempt in ATTEMPTS {
        let engine = stock();
        let first = Arc::clone(&engine.standing_spec().engine().sent_credits[0]);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let request = attempted(&members, Prompt::NONE, attempt);
        let mut placement = engine.place(&request).expect("a placement").kept();

        let mut next = PolicySpec::preset("power_of_two").expect("a built-in preset");
        next.generation = 2;
        let profile = next.profiles.get_mut("power_of_two");
        profile.expect("the preset's profile").sent_report_delay_ms = Some(60_000);
        let next = AppliedSpec::validate(&next).expect("the document validates");
        let applied = engine.apply(next);
        applied.expect("a number above the standing one");
        let second = &engine.standing_spec().engine().sent_credits[0];
        assert!(!Arc::ptr_eq(&first, second), "the count is built new");

        placement.sent(Side::Single);
        let counted = counted(engine, placement.id()).0[0];
        assert_eq!(
            counted, 1,
            "attempt {attempt}: the count in force takes the send"
        );
    }
}

fn read(placement: &mut Placement<'_>, request: &PlaceRequest<'_>) -> impl PartialEq + fmt::Debug {
    let own = placement.id() == worker_id(placement.worker.as_ref());
    let key = placement.routing_key.map(str::to_owned);
    let fields = (placement.profile, key, placement.overlap);
    let encoders = (placement.encoders.workers().len(), placement.encoders.one());
    let decode = (
        placement.decode.is_some(),
        placement.decode_id(),
        placement.decode_profile,
        placement.decode_chosen(),
        placement.decode_again(request),
    );
    (own, fields, encoders, decode, placement.owes_events())
}

#[test]
fn a_placement_answers_its_host_alike_under_a_lease_and_under_none() {
    let mut read_at = Vec::new();
    let mut keys = Vec::new();
    let mut leased = Vec::new();
    for (engine, attempt) in [
        (heard().0, 0),
        (stock(), 0),
        (heard().0, 1),
        (stock(), 1),
        (heard_under(keyed_by_id).0, 0),
        (stock_under(keyed_by_id), 0),
    ] {
        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let ids_before = ids();
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let request = attempted(&members, Prompt::NONE, attempt);
        let mut placement = engine.place(&request).expect("a placement");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        assert!(list.iter().any(taken), "a worker of the list");
        keys.push(placement.routing_key.map(str::to_owned));
        let placed = read(&mut placement, &request);
        placement.sent(Side::Single);
        let sent = read(&mut placement, &request);
        placement.ended(Side::Single, ok());
        let ended = read(&mut placement, &request);

        let kept = engine.place(&request).expect("a placement").kept();
        let (side, decode) = kept.sides();
        let split = (decode.is_none(), side.profile(), side.decode_chosen());
        read_at.push(((placed, sent, ended, split), side.side_end().is_empty()));
        leased.push(ids() > ids_before);
    }
    assert_eq!(leased, [true, false, true, false, true, false]);
    let [heard, bare, heard_again, again, heard_keyed, keyed] = &read_at[..] else {
        panic!("six placements");
    };
    assert_eq!(heard.0, bare.0, "decided over its bare facts");
    assert_eq!(heard_again.0, again.0, "a second attempt");
    assert_eq!(heard_keyed.0, keyed.0, "a request that states a key");
    let id = || Some("r-1".to_owned());
    assert_eq!(keys, [None, None, None, None, id(), id()]);
    assert!(!heard.1 && !heard_again.1 && !heard_keyed.1);
    assert!(
        !bare.1 && !again.1 && !keyed.1,
        "an unleased least-load side hands an end handle for completion credit"
    );
}

#[test]
fn a_placement_that_owes_its_send_under_no_lease_states_no_key() {
    use crate::{
        document::{PolicySettings, RoutingSettings},
        tracking::KeyRead,
    };
    let engine = stock();
    assert!(engine.standing_spec().engine().owes_sends_alone());
    assert!(
        bare_lease(engine).is_none(),
        "the bare decision is issued no lease"
    );
    let members = PublishedList::new(pool(4));
    let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
    let request = PlaceRequest {
        headers: &headers,
        request_id: Some("request-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(placement.owes_events(), "it owes its send");
    assert_eq!(placement.key_read(), key_read::NO_KEY, "no lease, no word");
    assert_eq!(placement.kept().key_read(), key_read::NO_KEY, "nor kept");

    // The same picker under the sticky override: its rule takes a dispatch and a release, so the
    // document owes no send alone and the bare decision is leased.
    let mut settings = RoutingSettings {
        policy: PolicySettings::of_label("power_of_two").expect("a policy"),
        worker_overload_protection: false, // no load reports here
        ..RoutingSettings::default()
    };
    settings.routing_key_override.enabled = true;
    let document = settings.policy_document();
    let mut document = document.expect("the settings' document under the override");
    document.generation = 1;
    let ruled = hosted(engine_of(&document));
    assert!(!ruled.standing_spec().engine().owes_sends_alone());
    assert!(
        bare_lease(ruled).is_some(),
        "a sessions rule takes a word of the lease"
    );
    let placement = ruled.place(&request).expect("a placement");
    assert_eq!(placement.key_read(), [KeyRead::HEADER, KeyRead::NONE]);
    let plain = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let placement = ruled.place(&plain).expect("a placement");
    assert_eq!(
        placement.key_read(),
        key_read::NO_KEY,
        "no key, under the rule"
    );
}

#[test]
fn a_request_the_call_made_is_issued_no_lease_where_sends_alone_are_counted() {
    let tokens: Vec<u32> = (0..300).collect();
    let prompt = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    let made = [
        (stock(), 1),
        (stock_under(keyed_by_id), 0),
        (hosted(preset("least_load")), 0),
        (hosted(preset("cache_aware")), 0),
    ];
    for (at, (engine, attempt)) in made.into_iter().enumerate() {
        assert!(engine.loaded().document.owes_sends_alone, "engine {at}");
        assert_eq!(word_under(engine).is_some(), at == 0, "engine {at}");
        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let before = ids();
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..16 {
            let request = attempted(&members, prompt, attempt);
            let mut placement = engine.place(&request).expect("a placement");
            assert!(placement.owes_events(), "engine {at}: the send is owed");
            placement.sent(Side::Single);
            assert!(placement.owes_events(), "engine {at}: the end is owed");
            placement.ended(Side::Single, ok());
            assert!(!placement.owes_events(), "engine {at}: nothing is owed");
        }
        assert_eq!(ids(), before, "engine {at}: no id is taken");
        let sums = counted_over(engine, &list).0;
        assert_eq!(sums[..3], [16, 16 * 300, 0], "engine {at}: each send");

        let asks = Asks::of(request(), Some(&members));
        let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
        let (decided, _) = answered.expect("an answer").whole().expect("no place");
        assert!(decided.lease.is_some(), "engine {at}: its own entry");
        assert!(ids() > before, "engine {at}: its lease takes an id");
    }
}

#[test]
fn a_request_the_call_made_keeps_its_lease_under_every_other_document() {
    let sampled = stock_under(|document| document.explain.sample = 1);
    let ruled = {
        let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
        document.generation = 1;
        hosted(engine_of(&ruled_ahead(document)))
    };
    let shadowed = stock_under(|document| {
        let twin = document.profiles.values().next().cloned();
        let twin = twin.expect("the preset's profile");
        document.profiles.insert("twin".into(), twin);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    });
    let kept = [
        (heard().0, false),
        (sampled, false),
        (ruled, false),
        (shadowed, true),
    ];
    for (at, (engine, owes_alone)) in kept.into_iter().enumerate() {
        let owes = engine.loaded().document.owes_sends_alone;
        assert_eq!(owes, owes_alone, "engine {at}");
        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let before = ids();
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let request = attempted(&members, Prompt::NONE, 1);
        let mut placement = engine.place(&request).expect("a placement");
        assert!(ids() > before, "engine {at}: its lease takes an id");
        placement.sent(Side::Single);
        placement.ended(Side::Single, ok());
        let sends = counted_over(engine, &list).0[0];
        assert_eq!(sends, 1, "engine {at}: the dispatch is counted once");
    }
}

#[test]
fn a_calls_later_asks_owe_one_send_and_hold_no_lease() {
    for (engine, leased) in [(heard().0, true), (stock(), false)] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let only = worker_id(list[5].as_ref());
        let refused = Cell::new(0_u32);
        let admits = |worker: &dyn Worker| {
            let takes = worker_id(worker) == only;
            refused.set(refused.get() + u32::from(!takes));
            takes
        };
        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let before = ids();
        for _ in 0..16 {
            let request = PlaceRequest {
                admits: Some(&admits),
                ..stated(&members, Prompt::NONE)
            };
            let mut placement = engine.place(&request).expect("a placement");
            assert_eq!(placement.id(), only, "the worker the rule takes");
            assert!(placement.owes_events(), "the send is owed");
            placement.sent(Side::Single);
            placement.ended(Side::Single, ok());
        }
        assert!(refused.get() > 0, "a decision named a worker refused");
        assert_eq!(ids() > before, leased, "an id under a lease alone");
        for worker in list.iter() {
            let id = worker_id(worker.as_ref());
            let held = counted(engine, id).0[0];
            assert_eq!(held, 16 * u64::from(id == only), "{id:?}");
        }
        assert_eq!(engine.unheard(), 0);
    }
}

#[test]
fn a_send_said_past_a_leases_deadline_is_counted_under_a_lease_and_under_none() {
    let late = Duration::from_secs(6);
    for (engine, leased) in [(heard().0, true), (stock(), false)] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let again = attempted(&members, Prompt::NONE, 1);
        let ago = Instant::now().checked_sub(late);
        let ago = ago.expect("a clock six seconds old");
        let loaded = engine.loaded();
        let call = Call::default();
        let made = Made::asked(loaded, &again, &call);
        let mut whole = None;
        let alone = loaded.decide_into(&made, Some(&made), || made.plain(), || ago, &mut whole);
        assert!(matches!(alone, Ok(None)), "a whole decision");
        let (decided, later) = whole.expect("the decision");
        let due = decided.lease.as_ref().map(|leased| leased.due);
        assert_eq!(due.is_some(), leased);
        assert!(
            due.is_none_or(|due| due <= Instant::now()),
            "past its deadline"
        );
        let of_decision = made.dated.micros_at(ago);
        let kept = (!leased).then(|| engine.clock.micros(ago));
        assert_eq!(of_decision, kept, "the count");
        let owes = |rank| {
            if loaded.document.owes_sends_alone {
                owing(loaded, &again, ago, of_decision, rank)
            } else {
                Encoders::default()
            }
        };
        let sides = |target: &Target| Ok((Arc::clone(&list[target.position as usize]), None));
        let mut missed = Vec::new();
        let walked = walk(
            loaded,
            &decided,
            later,
            ago,
            &mut missed,
            owes,
            |_| (),
            sides,
        );
        let mut placement = walked.expect("a pick").expect("a target");
        let now = || engine.clock.micros(Instant::now());
        let before = now();
        placement.sent(Side::Single);
        let after = now();
        let (sizes, at) = counted(engine, placement.id());
        assert_eq!((sizes[0], at.len()), (1, 1), "the late send is counted");
        assert!(
            (before.saturating_sub(1)..=after).contains(&at[0]),
            "{at:?}"
        );
        let since = at[0] - engine.clock.micros(ago);
        assert!(since >= 6_000_000, "{since}");
        placement.ended(Side::Single, ok());
        assert!(!placement.owes_events(), "nothing is owed behind the end");

        let asks = Asks::of(request(), Some(&members));
        let answered = engine.decide_under(GatewayId::LOCAL, &asks, ago);
        let (decided, later) = answered.expect("an answer").whole().expect("no place");
        assert!(decided.lease.is_some(), "the engine's own entry is leased");
        let mut guard = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, ago);
        guard.dispatched(Instant::now());
        guard.completed(&ok(), Instant::now());
        assert_eq!(counted_over(engine, &list).0[0], 2, "its late dispatch");
    }
}

#[test]
fn a_request_keeps_the_count_of_a_decision_that_is_issued_no_lease() {
    for (engine, leased) in [(heard().0, true), (stock(), false)] {
        for attempt in ATTEMPTS {
            let list = pool(8);
            let members = PublishedList::new(Arc::clone(&list));
            let asked = attempted(&members, Prompt::NONE, attempt);
            let ago = Instant::now().checked_sub(Duration::from_secs(6));
            let ago = ago.expect("a clock six seconds old");
            let loaded = engine.loaded();
            let call = Call::default();
            let made = Made::asked(loaded, &asked, &call);
            assert_eq!(made.dated.micros_at(ago), None, "no decision yet");
            let mut whole = None;
            let alone = loaded.decide_into(&made, Some(&made), || made.plain(), || ago, &mut whole);
            assert!(matches!(alone, Ok(None)), "a whole decision");
            let (decided, _) = whole.expect("the decision");
            assert_eq!(decided.lease.is_some(), leased, "attempt {attempt}");
            let kept = (!leased).then(|| engine.clock.micros(ago));
            assert_eq!(made.dated.micros_at(ago), kept, "attempt {attempt}");
            assert_eq!(
                made.dated.micros_at(Instant::now()),
                None,
                "another instant"
            );
        }
    }
}

const PROMPT: u32 = 4_096;

fn cache_aware(credits: bool) -> &'static InProcess {
    use crate::engine::in_process::single::tests::lending;
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    credit(&mut document, credits);
    let spec = AppliedSpec::validate(&document);
    hosted(lending(spec.expect("the document validates")).0)
}

fn credit(document: &mut PolicySpec, credits: bool) {
    use crate::document::spec::ScoreSpec;
    let profile = document.profiles.get_mut("cache_aware");
    for stage in &mut profile.expect("the preset's profile").score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            let spill = prefix.spill.get_or_insert_with(Default::default);
            spill.uncached_credit = credits.then_some(true);
        }
    }
}

fn cache_aware_hashed(credits: bool) -> &'static InProcess {
    use crate::engine::in_process::single::tests::placement_map::{hashed_document, lending_under};
    let mut document = hashed_document(None);
    credit(&mut document, credits);
    hosted(lending_under(&document).0)
}

#[test]
fn a_send_under_the_uncached_credit_holds_no_lease_and_counts_what_is_left() {
    use super::prompt_entry::{stating, Entry};
    use crate::stages::DEFAULT_MEAN_PREFILL_TOKENS;
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let left = [
        (false, u64::from(PROMPT)),
        (true, u64::from(DEFAULT_MEAN_PREFILL_TOKENS)),
    ];
    for (credits, second) in left {
        let engine = cache_aware(credits);
        let owes = engine.loaded().document.owes_sends_alone;
        assert!(
            owes,
            "credits {credits}: a count alone takes a lease's word"
        );
        let word = word_under(engine);
        assert_ne!(word, Some(AloneAsks::Bare), "its requests are made");
        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let before = ids();
        let members = PublishedList::new(pool(2));
        let entry = Entry::of(&tokens);
        let request = stating(&members, &entry, None);
        let send = || {
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Single);
            placement.id()
        };
        let holder = send();
        let whole = counted(engine, holder).0[1];
        assert_eq!(whole, u64::from(PROMPT), "credits {credits}");
        assert_eq!(send(), holder, "the prompt goes back to its worker");
        let sent = counted(engine, holder).0[1] - whole;
        assert_eq!(sent, second, "credits {credits}: the second send");
        assert_eq!(ids(), before, "credits {credits}: no id is taken");
    }
}

#[test]
fn a_send_under_no_lease_counts_whole_in_the_count_beside_one_that_credits() {
    use super::prompt_entry::{stating, Entry};
    use crate::{
        document::spec::{BindingSpec, Match},
        engine::in_process::single::tests::lending,
        stages::DEFAULT_MEAN_PREFILL_TOKENS,
    };
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    // Cloned before the credit, which only `cache_aware` takes.
    let mut late = document.profiles["cache_aware"].clone();
    late.sent_ttl_ms = Some(60_000);
    document.profiles.insert("late".into(), late);
    credit(&mut document, true);
    let elsewhere = BindingSpec {
        matcher: Match {
            model: "elsewhere".into(),
            ..Match::default()
        },
        profile: Some("late".into()),
        ..BindingSpec::default()
    };
    document.bindings.insert(0, elsewhere);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = hosted(lending(spec).0);
    let owes = engine.loaded().document.owes_sends_alone;
    assert!(owes, "a count alone takes a lease's word");
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let members = PublishedList::new(pool(2));
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, None);
    let send = || {
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        placement.id()
    };
    let read = |worker: WorkerId| -> Vec<(bool, u64)> {
        let row = Candidate {
            id: worker,
            ..Candidate::default()
        };
        let spec = engine.standing_spec();
        let counts = spec.engine().sent_credits.iter();
        counts
            .map(|count| {
                let held = count.read(&RequestFacts::default(), &row);
                (count.credits_remainder(), held.tokens)
            })
            .collect()
    };
    let holder = send();
    let first = read(holder);
    assert_eq!(first.len(), 2, "a count a time limit");
    assert_eq!(send(), holder, "the prompt goes back to its worker");
    for ((credits, before), (_, after)) in first.into_iter().zip(read(holder)) {
        let left = if credits {
            DEFAULT_MEAN_PREFILL_TOKENS
        } else {
            PROMPT
        };
        assert_eq!(after - before, u64::from(left), "credits {credits}");
    }
}

fn cache_aware_of(generation: u64, hashed: bool, credits: bool, sample: bool) -> AppliedSpec {
    use crate::engine::in_process::single::tests::placement_map::hashed_document;
    let preset = || PolicySpec::preset("cache_aware").expect("a built-in preset");
    let mut document = if hashed {
        hashed_document(None)
    } else {
        preset()
    };
    document.generation = generation;
    document.explain.sample = u32::from(sample);
    credit(&mut document, credits);
    AppliedSpec::validate(&document).expect("the document validates")
}

fn said_behind_a_reload(hashed: bool, credits: [bool; 2], sample: bool, other: bool) -> u64 {
    use super::prompt_entry::{stating, Entry};
    use crate::engine::{
        in_process::single::tests::{lending, placement_map::lending_map_of},
        Overlap,
    };
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let first = cache_aware_of(1, hashed, credits[0], sample);
    let engine = if hashed {
        lending_map_of(first).0
    } else {
        lending(first).0
    };
    let engine = hosted(engine);
    let made = engine.loaded().document.owes_sends_alone;
    assert_eq!(made, !sample, "a request made");
    let members = PublishedList::new(pool(8));
    let entry = Entry::of(&tokens);
    let first = engine.place(&stating(&members, &entry, None));
    let mut first = first.expect("a placement");
    first.sent(Side::Single);
    let holder = first.id();

    // The profile's stages order by their rows, so the rule is asked of the list's eight workers
    // ahead of the decision: it takes each of them there, and refuses the holder at its pick.
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        calls.get() <= 8 || worker_id(worker) != holder
    };
    let rule: Option<WorkerRule<'_>> = if other { Some(&admits) } else { None };
    let entry = Entry::of(&tokens);
    let second = engine.place(&stating(&members, &entry, rule));
    let mut second = second.expect("a placement");
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert_eq!(second.id() != holder, other, "the target taken");
    let states = !other && (!hashed || credits[0]);
    assert_eq!(second.overlap != Overlap::NONE, states, "the statement");
    second.overlap = Overlap::NONE;

    let applied = engine.apply(cache_aware_of(2, hashed, credits[1], false));
    applied.expect("a number above the standing one");
    let before = counted(engine, second.id()).0[1];
    second.sent(Side::Single);
    counted(engine, second.id()).0[1] - before
}

#[test]
fn a_send_said_behind_a_reload_of_the_credit_counts_alike_under_a_lease_and_under_none() {
    use crate::stages::DEFAULT_MEAN_PREFILL_TOKENS;
    let whole = u64::from(PROMPT);
    let left = u64::from(DEFAULT_MEAN_PREFILL_TOKENS);
    let rows = [
        (false, [false, true], false, left),
        (false, [false, true], true, whole),
        (false, [true, false], false, whole),
        (true, [false, true], false, whole),
    ];
    for (hashed, credits, other, takes) in rows {
        for sample in [true, false] {
            let sent = said_behind_a_reload(hashed, credits, sample, other);
            let row =
                format!("hashed {hashed}, credits {credits:?}, other {other}, sample {sample}");
            assert_eq!(sent, takes, "{row}");
        }
    }
}

#[test]
fn a_labelled_bindings_request_owes_its_send_where_its_sends_are_counted() {
    use super::binding_labels::{holding, six, turned_among_gold};
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"live":{"filter":["healthy","not-overloaded","not-tried"],
                            "score":["least-load"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"labels":["tier=gold"],"profile":"live"}]}"#;
    let counting = holding(&serde_json::from_str(text).expect("a well-formed document"));
    for (engine, owes) in [(turned_among_gold(false), false), (counting, true)] {
        let words = engine.loaded().document;
        let roads = (words.picks_labelled, words.owes_sends_alone);
        assert_eq!(roads, (!owes, owes), "one short road a document");
        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let before = ids();
        let list = six();
        let members = PublishedList::new(Arc::clone(&list));
        let mut went = [0_u64; 6];
        for _ in 0..12 {
            let request = stated(&members, Prompt::NONE);
            let mut placement = engine.place(&request).expect("a placement");
            assert_eq!(placement.owes_events(), owes, "owed where counted");
            let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            let at = list.iter().position(taken);
            went[at.expect("a worker of the list")] += 1;
            placement.sent(Side::Single);
            placement.ended(Side::Single, ok());
        }
        assert_eq!(went[2] + went[3] + went[5], 0, "{went:?}");
        assert_eq!(went.iter().sum::<u64>(), 12, "{went:?}");
        assert_eq!(ids(), before, "owes {owes}: no id is taken");
        if owes {
            let sent = |worker: &Arc<dyn Worker>| counted(engine, worker_id(worker.as_ref())).0[0];
            let sent: Vec<u64> = list.iter().map(sent).collect();
            assert_eq!(sent, went, "each send on the rank of its worker");
        }
    }
}

#[test]
fn a_place_beside_another_profiles_count_of_sends_owes_its_send() {
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    let turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let mut plain = turns.bindings[0].clone();
    "plain".clone_into(&mut plain.matcher.model);
    document.profiles.extend(turns.profiles);
    document.bindings.insert(0, plain);
    let engine = hosted(engine_of(&document));
    assert!(engine.loaded().document.owes_sends_alone);
    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut went = [0_u64; 8];
    for _ in 0..16 {
        let request = PlaceRequest {
            model: "plain",
            ..stated(&members, Prompt::NONE)
        };
        let mut placement = engine.place(&request).expect("a placement");
        assert!(placement.owes_events(), "its send is owed");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken);
        went[at.expect("a worker of the list")] += 1;
        placement.sent(Side::Single);
        placement.ended(Side::Single, ok());
    }
    assert_eq!(went, [2; 8], "the rotation's turns");
    assert_eq!(ids(), before, "no id is taken");
    let sent = |worker: &Arc<dyn Worker>| counted(engine, worker_id(worker.as_ref())).0[0];
    let sent: Vec<u64> = list.iter().map(sent).collect();
    assert_eq!(sent, went, "each send on the rank of its worker");
}

/// Must agree with the classic policy, which books a holder of its placement map the prompt less
/// the boundary the holder holds (`select_worker_hash` and `select_expected_wait_on_holders`,
/// model_gateway/src/policies/cache_aware.rs).
#[test]
fn a_send_inside_a_lent_placement_map_counts_what_is_left_past_its_head() {
    use super::prompt_entry::{stating, Entry};
    use crate::engine::decision::{Overlap, OverlapSource};
    const PROMPT: u32 = 4_096;
    const HEAD: u32 = 256;
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let head = Overlap {
        blocks: 256,
        of: 4_096,
        source: OverlapSource::Map,
        margin_held: false,
    };
    for (credits, stated, second) in [(false, Overlap::NONE, PROMPT), (true, head, PROMPT - HEAD)] {
        let engine = cache_aware_hashed(credits);
        let members = PublishedList::new(pool(2));
        let entry = Entry::of(&tokens);
        let request = stating(&members, &entry, None);
        let send = || {
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Single);
            (placement.id(), placement.overlap)
        };
        let (holder, said) = send();
        assert_eq!(said, Overlap::NONE, "credits {credits}: a miss");
        let whole = counted(engine, holder).0[1];
        assert_eq!(whole, u64::from(PROMPT), "credits {credits}");
        let (again, said) = send();
        assert_eq!(again, holder, "the prompt goes back to its worker");
        assert_eq!(said, stated, "credits {credits}: the holder's pick");
        let sent = counted(engine, holder).0[1] - whole;
        assert_eq!(
            sent,
            u64::from(second),
            "credits {credits}: the second send"
        );
    }
}

#[test]
fn a_pick_inside_a_lent_placement_map_states_the_head_for_any_count_that_credits() {
    use super::prompt_entry::{stating, Entry};
    use crate::{
        document::spec::{CanarySpec, ScoreSpec},
        engine::{
            decision::{Overlap, OverlapSource},
            in_process::single::tests::placement_map::{hashed_document, lending_under},
        },
    };
    const PROMPT: u64 = 4_096;
    const HEAD: u64 = 256;
    let tokens: Vec<u32> = (0..4_096).collect();
    let head = Overlap {
        blocks: 256,
        of: 4_096,
        source: OverlapSource::Map,
        margin_held: false,
    };
    let (whole, credited) = (2 * PROMPT, 2 * PROMPT - HEAD);
    let cases = [
        (false, false, vec![whole]),
        (true, false, vec![credited, whole]),
        (false, true, vec![credited, whole]),
        (true, true, vec![credited]),
    ];
    for (canary, (own, next, counts)) in [true, false].into_iter().flat_map(|canary| {
        let cases = cases
            .iter()
            .map(|(own, next, counts)| (*own, *next, counts));
        cases.map(move |case| (canary, case))
    }) {
        let said_of = format!("canary {canary}, own {own}, second {next}");
        let mut document = hashed_document(None);
        let preset = document.profiles.get("cache_aware");
        let mut copy = preset.expect("the preset's profile").clone();
        for stage in &mut copy.score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                let spill = prefix.spill.get_or_insert_with(Default::default);
                spill.uncached_credit = next.then_some(true);
            }
        }
        document.profiles.insert("next".into(), copy);
        credit(&mut document, own);
        let decides = if canary {
            let share = r#"{ "profile": "next", "percent": 100 }"#;
            let share: CanarySpec = serde_json::from_str(share).expect("a canary");
            document.bindings[0].canary = Some(share);
            "next"
        } else {
            document.bindings[0].shadow = Some(ShadowSpec::Profile("next".into()));
            "cache_aware"
        };
        let engine = hosted(lending_under(&document).0);
        let members = PublishedList::new(pool(2));
        let entry = Entry::of(&tokens);
        let request = stating(&members, &entry, None);
        let send = || {
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Single);
            assert_eq!(placement.profile, decides, "{said_of}: who decides");
            (placement.id(), placement.overlap)
        };
        let (holder, said) = send();
        assert_eq!(said, Overlap::NONE, "{said_of}: a miss");
        let (again, said) = send();
        assert_eq!(again, holder, "the prompt goes back to its worker");
        let stated = if own || next { head } else { Overlap::NONE };
        assert_eq!(said, stated, "{said_of}: the holder's pick");
        let row = Candidate {
            id: holder,
            ..Candidate::default()
        };
        let standing = engine.standing_spec();
        let held = standing.engine().sent_credits.iter();
        let held = held.map(|count| count.pass(&RequestFacts::default()).of(&row).tokens);
        let mut held: Vec<u64> = held.collect();
        held.sort_unstable();
        assert_eq!(&held, counts, "{said_of}: each count");
    }
}
