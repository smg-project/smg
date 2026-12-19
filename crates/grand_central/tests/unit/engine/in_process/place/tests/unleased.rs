//! The cases of a placement that owes its send under no lease ([`Placement::taken`]): under which
//! specs a single request the placing call decides is issued no lease, over its bare facts, at a
//! place one pick decides and over the request the call made; that a count of sends is fed alike by
//! a lease's dispatch and by such a placement's send; and what the placement answers its host.
//!
//! "Both attempts" means a request decided over its bare facts and one the call made
//! ([`ATTEMPTS`]). The roads compared are a lease's and none's: the stage's spec takes ids of its
//! engine's counter, and the preset's takes none.

use super::{
    bare::{leveled, stated, word_under, Noted},
    *,
};
use crate::{
    engine::{
        decision_engine::{Decides, Leased},
        framework::AloneAsks,
        in_process::single::tests::{request, Asks},
        LoadRow,
    },
    policies::least_load::LeastLoad,
    tracking::lease::TransportClass,
};

/// The two requests the cases place: a first attempt, which the call decides over its bare facts
/// under the preset, and a second attempt, which is not plain and which the call makes.
const ATTEMPTS: [u8; 2] = [0, 1];

/// `stated` as the attempt `attempt` of its request.
fn attempted<'a>(members: &'a PublishedList, prompt: Prompt<'a>, attempt: u8) -> PlaceRequest<'a> {
    PlaceRequest {
        attempt,
        ..stated(members, prompt)
    }
}

/// The `power_of_two` preset as it stands: its count of sends is all that
/// takes a word of a lease, and it keeps no sample.
fn stock() -> &'static InProcess {
    hosted(preset("power_of_two"))
}

/// [`stock`] as `edit` leaves its spec.
fn stock_under(edit: impl FnOnce(&mut PolicySpec)) -> &'static InProcess {
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    edit(&mut document);
    hosted(engine_of(&document))
}

/// The preset with a scorer beside its own that takes a lease's words and
/// scores every row alike ([`bare::Level`]), and what that scorer noted.
/// The preset's count of sends stands, and every pick keeps its lease: the
/// lease's road to that count.
fn heard() -> (&'static InProcess, Arc<Noted>) {
    heard_under(|_| {})
}

/// [`heard`] as `edit` leaves its spec.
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

/// Names the request's own id as the one source of a routing value of `document`: a request under
/// it states a key, so the call makes it, and its placement names the id.
fn keyed_by_id(document: &mut PolicySpec) {
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
}

/// A scorer that scores every row alike, says it reads nothing of a
/// request, and takes no word of a lease.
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

/// The preset with [`Quiet`] in its scorer's place: the spec counts no send, and nothing of it
/// takes a word of a lease.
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

/// The lease of the decision over a plain request's bare facts on
/// `engine`, as the call that places a request asks it.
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

/// What `engine`'s one count of sends holds for `worker` at its first
/// rank: its requests, their stated tokens, how many of them state no size
/// and what those are estimated at; and each send's instant, oldest first.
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

/// [`counted`] over every worker of `list`: the sums, and every send's
/// instant, oldest first.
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

/// Where a count of sends is all that takes a word of a lease and no sample is kept, the decision
/// over bare facts is issued no lease and no id of the engine's counter.
#[test]
fn a_place_whose_sends_alone_are_counted_is_issued_no_lease() {
    // The engine's own entry has a host that holds the decision and no placement.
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

/// A stage that takes a word of a lease beside the count keeps every
/// pick's lease: the stage hears its issue.
#[test]
fn a_stage_that_takes_a_leases_word_keeps_the_lease() {
    let (engine, noted) = heard();
    assert_eq!(word_under(engine), Some(AloneAsks::Bare));
    assert!(!engine.loaded().document.owes_sends_alone);
    assert!(bare_lease(engine).is_some(), "a lease is issued");
    assert_eq!(noted.issued.lock().len(), 1, "the stage hears the issue");
}

/// A document that keeps a sample of its decisions keeps every pick's
/// lease.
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

/// A place whose spec counts no send, and none of whose stages takes a word of a lease, owes
/// nothing: its placement holds no lease and no send, and its host may let it go.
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

/// A count of sends is fed alike by a lease's dispatch and by the send of a placement that owes it
/// under no lease, on both attempts, and the placement answers its host alike.
#[test]
fn a_send_feeds_the_count_alike_under_a_lease_and_under_none() {
    // The two counts hold the same requests, tokens, unsized sends and estimate, each send dated
    // inside the call that said it. An event is owed until its end is said, and the placement's id
    // is the one its decision named its target by.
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
                // The id is the one the decision named its target by,
                // whatever object its host reads the worker field as later.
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
            // A send is dated the whole microseconds from its decision
            // behind the decision's own instant: at most one short of the
            // clock's read ahead of the word.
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

/// A send is counted once, where it is said, under a lease and under none, on both attempts: a
/// placement dropped unsent leaves nothing, and a send said twice counts once.
#[test]
fn a_send_is_counted_once_where_it_is_said() {
    // A send said again behind the end counts once. An encode side's word counts nothing, and any
    // other side's counts the send. A side the host keeps counts the same way, and under no lease
    // hands an empty handle on its end: no stage takes one.
    for (engine, leased, attempt) in [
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
        assert_eq!(side.side_end().is_empty(), !leased);
        side.sent();
        side.sent();
        drop(side);
        assert_eq!(total(), 3, "a side counts its send once");
        assert_eq!(engine.unheard(), 0);
    }
}

/// An end said with an outcome of a request whose send was never said counts the send first, at the
/// end's instant, under a lease and under none, on both attempts.
#[test]
fn an_end_said_with_no_send_counts_the_send_first() {
    // A request whose send failed was sent. A side dropped with no outcome and no send counts
    // nothing.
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

/// Behind the removal of its worker or a list that moved, a send is counted as a lease's dispatch
/// is, on both attempts: under the id its decision named the worker by, on that worker's rank.
#[test]
fn a_send_behind_a_removal_or_a_list_that_moved_is_counted_as_a_leases_dispatch() {
    // No other worker's count moves. A removed worker's rank is entered again by the send, and a
    // join of that id forgets it.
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

/// A send said behind a new spec is counted in the spec in force at the word, as a lease's dispatch
/// is ([`InProcess::say`]), on both attempts.
#[test]
fn a_send_said_behind_a_new_document_is_counted_in_the_document_in_force() {
    // The placement keeps its engine's door and no spec. The later spec's profile writes a report
    // delay, so its count of sends is another object.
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

/// What a host reads of a single request's placement at one instant, by
/// every public reader beside the worker picked: whether its id is its
/// worker's own, its fields, its encoders, what it answers of a decode and
/// of a decode call, and whether an event is owed.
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

/// A placement answers its host alike under a lease and under none, by every public reader: as
/// placed, behind its send and behind its end, and by the one side its host keeps of it.
#[test]
fn a_placement_answers_its_host_alike_under_a_lease_and_under_none() {
    // Three requests are read: one decided over its bare facts, a second attempt, and one whose
    // binding reads its id as a routing value, the last two made by the call. Under a lease the
    // side hands a handle on its end, under none an empty one.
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
        bare.1 && again.1 && keyed.1,
        "the side of no lease hands an empty handle"
    );
}

/// A placement that owes its send under no lease states no routing key ([`Placement::key_read`]):
/// no lease stands here. Under the sticky override the same picker leases the request.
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

    // The same picker under the sticky override: its rule takes a dispatch
    // and a release, so the document owes no send alone and the bare
    // decision is leased.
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

/// A request the placing call makes is issued as its bare decision is: where a count of sends is
/// all that takes a word of a lease, no lease and no id; each send counts once, with its tokens.
#[test]
fn a_request_the_call_made_is_issued_no_lease_where_sends_alone_are_counted() {
    // The engine's own entry, whose host holds the decision and no placement, keeps its lease under
    // each.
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
        // The preset's own place alone is decided with no request made,
        // and a second attempt at it is not plain.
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

/// A request the call made keeps its lease under every spec that does not owe its sends alone (a
/// lease-taking stage, a kept sample, a sessions rule's binding), and beside a shadow profile.
#[test]
fn a_request_the_call_made_keeps_its_lease_under_every_other_document() {
    // A sessions rule's session table takes a lease's words. A request decided beside a shadow
    // profile keeps its lease under the preset as it stands: its issue is the whole decision's.
    // Each lease's dispatch feeds the count once. A count that credits a send's remainder keeps no
    // request's lease by itself: the uncached-credit case at this file's end holds it.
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

/// A call whose route's rule takes one worker of its list asks until a decision names that worker:
/// a decision that names two others is given up, and later asks are held to the worker taken.
#[test]
fn a_calls_later_asks_owe_one_send_and_hold_no_lease() {
    // Each later ask is of a request the call made. Under a count of sends alone none of those
    // decisions is issued a lease, so none is released, and each request's one send is counted on
    // the rank of the worker taken and on no other. Under a stage's lease the same sends are
    // counted the same way, and the leases take ids.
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

/// A send said past a lease's deadline (five seconds behind its decision) counts under a lease and
/// under none: a late dispatch finds its lease, a late send owed under none counts alike.
#[test]
fn a_send_said_past_a_leases_deadline_is_counted_under_a_lease_and_under_none() {
    // A host that holds its decisions files no lease and no pass of it ends one. The request is
    // made and decided as the placing call decides it, at an instant six seconds ago, and its send
    // is said now: the count dates it now, the decision's instant and the six seconds since. The
    // engine's own entry reads the same: its guard's late dispatch is counted.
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
        // As the call's ask walks its decision: the request made hands the
        // count of a decision that is issued no lease, and none of one
        // whose lease carries it.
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

        // A host's own decision keeps its lease, and its guard's dispatch
        // past the deadline is counted too.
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

/// A request its call states keeps the instant of a decision issued no lease, with that instant's
/// count on the engine's clock, and hands the count for that instant alone, on both attempts.
#[test]
fn a_request_keeps_the_count_of_a_decision_that_is_issued_no_lease() {
    // So the send its placement owes states the number a lease of the decision would carry, and a
    // send owed at any other instant counts its own: ahead of a decision, and at an instant the
    // decision did not read. A decision that keeps its lease keeps no count beside the request: the
    // lease carries it.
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

/// The tokens of the prompt the uncached-credit cases send twice: over a tree index its worker
/// holds it whole behind the first send.
const PROMPT: u32 = 4_096;

/// The `cache_aware` preset over a tree index, under a host that lends its
/// token tree. Where `credits`, its `prefix-affinity` writes the uncached
/// credit, so the profile's count of sends credits a send's remainder.
fn cache_aware(credits: bool) -> &'static InProcess {
    use crate::engine::in_process::single::tests::lending;
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    credit(&mut document, credits);
    let spec = AppliedSpec::validate(&document);
    hosted(lending(spec.expect("the document validates")).0)
}

/// Where `credits`, the `prefix-affinity` of the document's `cache_aware`
/// profile writes the uncached credit.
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

/// The `cache_aware` preset under a hash index whose heads end at 64 and
/// 256 tokens, as a gateway's flags mean it ([`hashed_document`]), under a
/// host that lends its placement map. Where `credits`, its
/// `prefix-affinity` writes the uncached credit, as [`cache_aware`]'s.
///
/// [`hashed_document`]: crate::engine::in_process::single::tests::hashed_document
fn cache_aware_hashed(credits: bool) -> &'static InProcess {
    use crate::engine::in_process::single::tests::{hashed_document, lending_under};
    let mut document = hashed_document(None);
    credit(&mut document, credits);
    hosted(lending_under(&document).0)
}

/// A count that credits a send's remainder loses nothing to the placements that owe a send under no
/// lease: their pick is issued no lease, with the credit and without.
#[test]
fn a_send_under_the_uncached_credit_holds_no_lease_and_counts_what_is_left() {
    // The uncached credit is a word of a profile's `prefix-affinity`, which reads the request, so a
    // request of the profile is made. Under the credit, the placing call's send of a prompt its
    // worker holds whole counts the mean prefill of the profile's `least-load`, as its lease's
    // dispatch did. With the word unset every count counts a send whole. A request decided with
    // none made states no holding, and is issued no lease under either.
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
        // The prompt's first send is a miss, and counts whole.
        let holder = send();
        let whole = counted(engine, holder).0[1];
        assert_eq!(whole, u64::from(PROMPT), "credits {credits}");
        // Its second names the holder: the pick states the tree's match.
        assert_eq!(send(), holder, "the prompt goes back to its worker");
        let sent = counted(engine, holder).0[1] - whole;
        assert_eq!(sent, second, "credits {credits}: the second send");
        assert_eq!(ids(), before, "credits {credits}: no id is taken");
    }
}

/// A spec of two counts of sends, one crediting a send's remainder, counts a send no lease states
/// in both, as it counts a dispatch: the crediting count takes what is left, the other the whole.
#[test]
fn a_send_under_no_lease_counts_whole_in_the_count_beside_one_that_credits() {
    // The second profile, `late`, has the preset's stages without the credit, under a time limit of
    // its own and bound to a model no request asks for: it keeps a count of its own.
    use super::prompt_entry::{stating, Entry};
    use crate::{
        document::spec::{BindingSpec, Match},
        engine::in_process::single::tests::lending,
        stages::DEFAULT_MEAN_PREFILL_TOKENS,
    };
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut late = document.profiles["cache_aware"].clone();
    late.sent_ttl_ms = Some(60_000);
    document.profiles.insert("late".into(), late);
    // The credit is a word of the profile `cache_aware` alone.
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
    // Each count's tokens for a worker, with whether the count credits.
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
    // The prompt's first send is a miss, and each count takes it whole.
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

/// The `cache_aware` preset of `generation`, under a hash index where `hashed`
/// ([`cache_aware_hashed`]'s spec). Where `credits`, its `prefix-affinity` writes the uncached
/// credit. Where `sample`, the spec keeps a sample of its decisions, so every pick of it is leased.
fn cache_aware_of(generation: u64, hashed: bool, credits: bool, sample: bool) -> AppliedSpec {
    use crate::engine::in_process::single::tests::hashed_document;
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

/// What the count in force takes of a prompt's second send, said behind a reload of the uncached
/// credit. The first spec writes the credit where `credits[0]` and keeps a sample where `sample`,
/// and the second writes the credit where `credits[1]`. The prompt's first send is a miss. Its
/// second is placed under the first spec, whose pick names the holder first and states that it
/// holds the prompt whole. Where `hashed`, the specs stand under a hash index and the host lends
/// its placement map ([`cache_aware_hashed`]): the pick states the holder's head where the first
/// spec writes the credit, and nothing under any other. Where `other`, the request's rule refuses
/// the holder at its pick, and the walk takes another target of the same decision. The host writes
/// the placement's statement off ahead of the send: a send states its own.
fn said_behind_a_reload(hashed: bool, credits: [bool; 2], sample: bool, other: bool) -> u64 {
    use super::prompt_entry::{stating, Entry};
    use crate::engine::{
        in_process::single::tests::{lending, lending_map_of},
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
    // A request made holds no lease where no sample is kept.
    let made = engine.loaded().document.owes_sends_alone;
    assert_eq!(made, !sample, "a request made");
    let members = PublishedList::new(pool(8));
    let entry = Entry::of(&tokens);
    let first = engine.place(&stating(&members, &entry, None));
    let mut first = first.expect("a placement");
    first.sent(Side::Single);
    let holder = first.id();

    // The profile's stages order by their rows, so the rule is asked of
    // the list's eight workers ahead of the decision: it takes each of
    // them there, and refuses the holder at its pick.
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
    // The pick's statement is of its first target, and inside a lent map
    // it is made for a count of its own document that credits.
    let states = !other && (!hashed || credits[0]);
    assert_eq!(second.overlap != Overlap::NONE, states, "the statement");
    second.overlap = Overlap::NONE;

    let applied = engine.apply(cache_aware_of(2, hashed, credits[1], false));
    applied.expect("a number above the standing one");
    let before = counted(engine, second.id()).0[1];
    second.sent(Side::Single);
    counted(engine, second.id()).0[1] - before
}

/// A send said behind a reload of the uncached credit is counted alike under a lease and under
/// none: by the count in force at the send, and by what the send's decision said its worker holds.
#[test]
fn a_send_said_behind_a_reload_of_the_credit_counts_alike_under_a_lease_and_under_none() {
    // A request placed under a spec that keeps no sample holds no lease, and its placement's send
    // states that share itself. Behind a spec that turns the credit on, the send to the prompt's
    // holder counts the mean prefill of the profile's `least-load`, where a send that stated no
    // share counted the whole prompt. A send to another target of the decision counts whole: the
    // pick states nothing of that worker. So does a send placed under the credit and said behind a
    // spec that turns it off. So does a send to the holder decided inside a lent placement map,
    // under a hash index: such a pick states its holder's head for a count of its own spec that
    // credits, and that spec wrote no credit. Each reads the same number under the lease a kept
    // sample gives.
    use crate::stages::DEFAULT_MEAN_PREFILL_TOKENS;
    let whole = u64::from(PROMPT);
    let left = u64::from(DEFAULT_MEAN_PREFILL_TOKENS);
    // Whether the documents stand under a hash index, the credit's word
    // under the two, whether the walk took another target than the pick's
    // first, and what the count takes.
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

/// A labelled binding's request meets the placing call's two short roads, each under its own spec:
/// under the rotation alone no lease word is taken; under a counting profile no lease is issued.
#[test]
fn a_labelled_bindings_request_owes_its_send_where_its_sends_are_counted() {
    // Under the rotation one pick decides the place among the workers that carry the label. Under a
    // profile that counts its sends the call makes the request and holds it to the same workers:
    // the placement owes its send, counted on the worker taken and on no other. Neither takes an id
    // of its engine's counter.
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
        // `tier=gold` stands at 0, 1 and 4.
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

/// A place one pick decides owes its send where another profile of its spec counts sends: the
/// placement states each send, and the count takes it on the worker's rank, as a lease's dispatch.
#[test]
fn a_place_beside_another_profiles_count_of_sends_owes_its_send() {
    // The rotation's binding takes no word of a lease, and its workers' sends are the other
    // profile's to read. No id of the engine's counter is taken.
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

/// Under a hash index the placing call's send to a holder of the prompt's head counts what is left
/// past the head, inside the placement map its host lends. Under the uncached credit the second
/// send's pick states the head ([`OverlapSource::Map`]); with the word unset the send counts whole.
///
/// Must agree with the classic policy, which books a holder of its placement map the prompt less
/// the boundary the holder holds (`select_worker_hash` and `select_expected_wait_on_holders`,
/// model_gateway/src/policies/cache_aware.rs).
///
/// [`OverlapSource::Map`]: crate::engine::OverlapSource::Map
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
        // The prompt's first send is a miss: nobody is named.
        let (holder, said) = send();
        assert_eq!(said, Overlap::NONE, "credits {credits}: a miss");
        let whole = counted(engine, holder).0[1];
        assert_eq!(whole, u64::from(PROMPT), "credits {credits}");
        // Its second is named the holder at the head of 256 tokens.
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

/// Inside a lent placement map a pick states its holder's head wherever a count of the spec credits
/// a send's remainder, whichever profile reads that count ([`OverlapSource::Map`]).
///
/// [`OverlapSource::Map`]: crate::engine::OverlapSource::Map
#[test]
fn a_pick_inside_a_lent_placement_map_states_the_head_for_any_count_that_credits() {
    // A second profile, a copy of the binding's own, stands as the binding's canary, which decides
    // every request, and then as its shadow, which decides none. Each of the two writes the
    // uncached credit or leaves it out. Where either writes it, each count books the two sends by
    // its own rule: one that credits a remainder books the second as the prompt less the head, and
    // one that credits none books both whole. Where neither writes it the pick states nothing. A
    // dispatch tells every count of the spec, so the head is stated by the test the dispatch asks
    // before it reads a holding.
    use super::prompt_entry::{stating, Entry};
    use crate::{
        document::spec::{CanarySpec, ScoreSpec},
        engine::{
            decision::{Overlap, OverlapSource},
            in_process::single::tests::{hashed_document, lending_under},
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
    // The binding's own profile and the second one, each with the credit or
    // without: what each count holds of the two sends, the lower first.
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
        // The prompt's first send is a miss: nobody is named.
        let (holder, said) = send();
        assert_eq!(said, Overlap::NONE, "{said_of}: a miss");
        // Its second is named the holder at the head of 256 tokens.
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

/// A host that decides in its own process tells no count a request's end: only a controller
/// counts one, by the rank its file heard the send go to. A lease sent under one count and
/// ended under a document that keeps that count beside a second one counts nothing in it.
#[cfg(feature = "controller")]
#[test]
fn a_host_in_process_counts_no_end_under_one_count_or_two() {
    use crate::{
        document::spec::{BindingSpec, Match},
        tracking::dispatch_credit::ReportedSends,
    };
    // The preset keeping a sample of its decisions, so every pick of it is leased.
    let sampling = |generation, late: bool| {
        let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
        document.generation = generation;
        document.explain.sample = 1;
        if late {
            let mut profile = document.profiles["power_of_two"].clone();
            profile.sent_ttl_ms = Some(60_000);
            document.profiles.insert("late".into(), profile);
            let elsewhere = BindingSpec {
                matcher: Match {
                    model: "elsewhere".into(),
                    ..Match::default()
                },
                profile: Some("late".into()),
                ..BindingSpec::default()
            };
            document.bindings.insert(0, elsewhere);
        }
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let engine = hosted(InProcess::new(sampling(1, false)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let request = attempted(&members, Prompt::NONE, 0);
    let worker = worker_id(list[0].as_ref());
    let mut sent = engine.place(&request).expect("a placement").kept();
    sent.sent(Side::Single);
    // The worker's report, sampled where the count dated the send: it reflects the request.
    let sampled = *counted(engine, worker).1.last().expect("a send");
    let standing = Arc::clone(&engine.standing_spec().engine().sent_credits[0]);
    standing.reported((worker, 0), sampled);

    let pushed = engine.apply(sampling(2, true));
    pushed.expect("a later generation");
    let counts = &engine.standing_spec().engine().sent_credits;
    assert_eq!(counts.len(), 2, "a count a time limit");
    let kept = counts.iter().any(|count| Arc::ptr_eq(count, &standing));
    assert!(kept, "the engine goes on with the standing count");
    sent.ended(Side::Single, ok());
    // What a decision reads of the worker's row under that report.
    let row = Candidate {
        id: worker,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sampled,
        ..Candidate::default()
    };
    let mut ended = 0;
    let read = standing.reads_unlimited();
    read.rows().reported(&row, |count, _| ended = count);
    assert_eq!(ended, 0);
}

/// A `least-load` stage made in code feeds a count of its own, which no host tells a report or
/// a request's end: a leased request sent to a worker and ended there takes nothing out of the
/// work that worker reports.
#[test]
fn a_stage_over_its_own_count_counts_no_completion() {
    #[derive(Debug)]
    struct Own(Arc<LeastLoad>);

    impl Lifecycle for Own {
        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since: u32) {
            self.0.on_dispatched(lease, target, side, since);
        }

        fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
            self.0.on_completed(lease, outcome);
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }
    }

    impl Scorer for Own {
        fn name(&self) -> &'static str {
            "own"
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

    let stage = Arc::new(LeastLoad::new(0.15, 1_024, 1_000.0));
    let mut stages = StageRegistry::builtin();
    let shared = Arc::clone(&stage);
    let added = stages.scorer("own", move || Box::new(Own(Arc::clone(&shared))));
    added.expect("a free name");
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile").score = vec!["own".into()];
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the scorer")));

    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let request = attempted(&members, Prompt::NONE, 0);
    let mut placement = engine.place(&request).expect("a placement").kept();
    placement.sent(Side::Single);
    placement.ended(Side::Single, ok());

    // The worker's row beside a peer's, each under a report of two running requests that was
    // sampled behind the send: the report releases the send's credit.
    let row = |id| Candidate {
        id,
        load: Some(LoadRow {
            running: 2,
            ..LoadRow::default()
        }),
        load_sampled_at_micros: u64::MAX >> 16,
        ..Candidate::default()
    };
    let worker = worker_id(list[0].as_ref());
    let rows = [row(worker), row(WorkerId(1))];
    let mut scores = [0.0; 2];
    stage.score(&RequestFacts::default(), &rows, &[0, 1], &mut scores);
    assert_eq!(scores, [1.0, 1.0]);
    assert_eq!(
        stage.ended_on(worker, u64::MAX >> 16),
        [0, 0],
        "at either rank"
    );
}

/// A push puts a `least-load` profile over the count a standing `least-cost` stage read under
/// the same settings: the engine goes on with that count, which tracks completions from there.
#[cfg(feature = "controller")]
#[test]
fn a_count_kept_across_a_push_tracks_completions_for_its_new_reader() {
    let engine = stock_under(|document| {
        let profile = document.profiles.get_mut("power_of_two");
        let reads_sends = r#"{"least-cost":{"terms":{"sent.requests":1}}}"#;
        let scorer = serde_json::from_str(reads_sends).expect("a scorer");
        profile.expect("the preset's profile").score = vec![scorer];
    });
    let stood = engine.standing_spec().engine();
    assert!(!stood.tracks_completions(), "no reader prices completions");
    let standing = Arc::clone(&stood.sent_credits[0]);

    let mut next = PolicySpec::preset("power_of_two").expect("a built-in preset");
    next.generation = 2;
    let applied = engine.apply(AppliedSpec::validate(&next).expect("the document validates"));
    applied.expect("a later generation");
    let pushed = engine.standing_spec().engine();
    assert!(
        Arc::ptr_eq(&standing, &pushed.sent_credits[0]),
        "the engine goes on with the standing count"
    );
    assert!(pushed.tracks_completions());
}
