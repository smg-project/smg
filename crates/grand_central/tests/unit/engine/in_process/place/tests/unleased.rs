//! The cases of a placement that owes its send under no lease
//! ([`Placement::taken`]): under which documents the decision over a
//! request's bare facts is issued no lease, that a count of sends is fed
//! alike by a lease's dispatch and by such a placement's send, and what the
//! placement answers its host.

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

/// The `power_of_two` preset as it stands: its count of sends is all that
/// takes a word of a lease, and it keeps no sample.
fn stock() -> &'static InProcess {
    hosted(preset("power_of_two"))
}

/// The preset with a scorer beside its own that takes a lease's words and
/// scores every row alike ([`bare::Level`]), and what that scorer noted.
/// The preset's count of sends stands, and every pick keeps its lease: the
/// lease's road to that count.
fn heard() -> (&'static InProcess, Arc<Noted>) {
    let stock = PolicySpec::preset("power_of_two").expect("a built-in preset");
    let mut score = stock.profiles["power_of_two"].score.clone();
    leveled(true, move |document| {
        let profile = document.profiles.get_mut("power_of_two");
        let profile = profile.expect("the preset's profile");
        score.append(&mut profile.score);
        profile.score = score;
    })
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

/// The preset with [`Quiet`] in its scorer's place: the document counts no
/// send, and nothing of it takes a word of a lease.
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

/// Under the preset as it stands a count of sends is all that takes a word
/// of a lease, and the document keeps no sample: the decision the placing
/// call asks over a request's bare facts is issued no lease, and takes no
/// id of the engine's counter. The engine's own entry, whose host holds the
/// decision and no placement, keeps its lease.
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

/// A place whose document counts no send, and none of whose stages takes a
/// word of a lease, owes nothing: its placement holds no lease and no send,
/// and its host may let it go.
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

/// A count of sends is fed alike by a lease's dispatch and by the send of
/// a placement that owes it under no lease. The same requests are placed
/// and sent on both roads: of token ids, of text and of no prompt. On each
/// the count holds one send a request on the rank of the worker its
/// placement names, dated inside the call that said it, and the two counts
/// hold the same requests, stated tokens, sends of no stated size and
/// estimate of those. A placement answers its host alike on both: an event
/// is owed until its end is said, and its id is the one its decision named
/// its target by.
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
    let mut held = Vec::new();
    for engine in [heard().0, stock()] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let now = || engine.clock.micros(Instant::now());
        let mut sent = HashMap::<WorkerId, u64>::new();
        let mut said = Vec::new();
        for prompt in prompts.iter().cycle().take(24) {
            let request = stated(&members, *prompt);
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
            // The id is the one the decision named its target by, whatever
            // object its host reads the worker field as later.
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
        // A send is dated the whole microseconds from its decision behind
        // the decision's own instant: at most one short of the clock's
        // read ahead of the word.
        for (at, (before, after)) in at.iter().zip(&said) {
            assert!((before.saturating_sub(1)..=*after).contains(at), "{at}");
        }
        held.push(sums);
    }
    assert_eq!(held[0], held[1], "under a lease, and under none");
    assert_eq!(held[0][..3], [24, 8 * 300, 16]);
}

/// A send is counted once, where it is said, under a lease and under none.
/// A placement dropped unsent leaves nothing behind. A send said twice is
/// counted once, and so is one said again behind the end. An encode side's
/// word counts nothing, and any other side's counts the send. A side the
/// host keeps counts its send the same way, and under no lease it hands an
/// empty handle on its end: no stage takes one.
#[test]
fn a_send_is_counted_once_where_it_is_said() {
    for (engine, leased) in [(heard().0, true), (stock(), false)] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let total = || counted_over(engine, &list).0[0];
        let place = || {
            let request = stated(&members, Prompt::NONE);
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

/// An end said with an outcome of a request whose send was never said
/// counts the send first, at the end's instant, under a lease and under
/// none: a request whose send failed was sent. A side dropped with no
/// outcome and no send counts nothing.
#[test]
fn an_end_said_with_no_send_counts_the_send_first() {
    for engine in [heard().0, stock()] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let now = || engine.clock.micros(Instant::now());
        let place = || {
            let request = stated(&members, Prompt::NONE);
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

/// Behind the removal of its worker, and behind a list that moved, a send
/// is counted as a lease's dispatch is: under the id its decision named
/// the worker by, on that worker's rank, and no other worker's count
/// moves. A removed worker's rank is entered again by the send, on both
/// roads, and a join of that id forgets it.
#[test]
fn a_send_behind_a_removal_or_a_list_that_moved_is_counted_as_a_leases_dispatch() {
    for engine in [heard().0, stock()] {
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
            let request = stated(members, Prompt::NONE);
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

/// A send said behind a new document is counted in the document in force
/// at the word, as a lease's dispatch is ([`InProcess::say`]): the
/// placement keeps its engine's door and no document. The later document's
/// profile has another text, so its count of sends is another object.
#[test]
fn a_send_said_behind_a_new_document_is_counted_in_the_document_in_force() {
    let engine = stock();
    let first = Arc::clone(&engine.standing_spec().engine().sent_credits[0]);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let request = stated(&members, Prompt::NONE);
    let mut placement = engine.place(&request).expect("a placement").kept();

    let mut next = PolicySpec::preset("power_of_two").expect("a built-in preset");
    next.generation = 2;
    let profile = next.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile").filter.reverse();
    let next = AppliedSpec::validate(&next).expect("the document validates");
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    let second = &engine.standing_spec().engine().sent_credits[0];
    assert!(!Arc::ptr_eq(&first, second), "the count is built new");

    placement.sent(Side::Single);
    let counted = counted(engine, placement.id()).0[0];
    assert_eq!(counted, 1, "the count in force takes the send");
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

/// A placement answers its host alike under a lease and under none, by
/// every public reader: as placed, behind its send and behind its end, and
/// by the one side its host keeps of it. Two leases stand beside the
/// placement that holds none. One is the lease a stage keeps beside the
/// count. The other is the lease a second attempt keeps under the preset
/// as it stands: its side hands the empty handle the side of no lease
/// hands, since no stage of that preset takes an end.
#[test]
fn a_placement_answers_its_host_alike_under_a_lease_and_under_none() {
    let mut read_at = Vec::new();
    for (engine, attempt) in [(heard().0, 0), (stock(), 1), (stock(), 0)] {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let request = PlaceRequest {
            attempt,
            ..stated(&members, Prompt::NONE)
        };
        let mut placement = engine.place(&request).expect("a placement");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        assert!(list.iter().any(taken), "a worker of the list");
        let placed = read(&mut placement, &request);
        placement.sent(Side::Single);
        let sent = read(&mut placement, &request);
        placement.ended(Side::Single, ok());
        let ended = read(&mut placement, &request);

        let kept = engine.place(&request).expect("a placement").kept();
        let (side, decode) = kept.sides();
        let split = (decode.is_none(), side.profile(), side.decode_chosen());
        read_at.push(((placed, sent, ended, split), side.side_end().is_empty()));
    }
    let [heard, again, bare] = &read_at[..] else {
        panic!("three placements");
    };
    assert_eq!(heard.0, bare.0, "under a stage's lease, and under none");
    assert_eq!(
        again, bare,
        "under a second attempt's lease, and under none"
    );
    assert!(bare.1, "the side of no lease hands an empty handle");
}

/// What a placement that owes its send under no lease states of its
/// request's routing key ([`Placement::key_read`]): none. The word stands
/// with a placement's lease, and no lease stands here. None was read
/// either: a document that states a sessions rule takes a dispatch and a
/// release of its own, so a count of sends is not all that takes a word
/// of a lease there. The same picker under the sticky override leases the
/// same request, and its placement states its key's source.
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

/// A count that credits a send's remainder loses nothing to the placements
/// that owe a send under no lease. The uncached credit is a word of a
/// profile's `prefix-affinity`, and that stage reads the request: a
/// request of the profile is made, and its pick keeps its lease, under a
/// document whose sends alone are counted too. So the placing call's send
/// of a prompt its worker holds whole counts the mean prefill of the
/// profile's `least-load`, by the lease's dispatch, where it counts the
/// whole prompt with the word unset. The document says the same of its
/// sends with the credit and without: a request decided with none made
/// states no holding, and is issued no lease under either.
#[test]
fn a_send_under_the_uncached_credit_keeps_its_lease_and_counts_what_is_left() {
    use super::prompt_entry::{stating, Entry};
    use crate::stages::DEFAULT_MEAN_PREFILL_TOKENS;
    const PROMPT: u32 = 4_096;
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
        // A thread takes its ids a run at once: the counter moved.
        assert!(ids() > before, "credits {credits}: its picks are leased");
    }
}

/// Under a hash index the placing call's send to a holder of the prompt's
/// head counts what is left past the head. The request is decided inside
/// the placement map its host lends. The prompt's first send is a miss:
/// its placement states nothing and counts whole. Its second goes back to
/// its worker, which the map names at the head of 256 tokens, the deepest
/// boundary the prompt reaches. Under the uncached credit that pick states
/// the head ([`OverlapSource::Map`]), and the send counts the prompt less
/// the head. With the word unset the pick states nothing and the send
/// counts whole, as it did.
///
/// The classic policy books a holder of its placement map the prompt less
/// the boundary the holder holds (`select_worker_hash` and
/// `select_expected_wait_on_holders`,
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

/// Inside a lent placement map a pick states its holder's head wherever a
/// count of the document credits a send's remainder, whichever profile
/// reads that count. A second profile, a copy of the binding's own, stands
/// here as the binding's canary, which decides every request, and then as
/// its shadow, which decides none. Each of the two profiles writes the
/// uncached credit or leaves it out. Where either writes it, the pick of
/// the holder states the head ([`OverlapSource::Map`]), and each count
/// books the two sends by its own rule: one that credits a remainder
/// books the second as the prompt less the head, and one that credits
/// none books both whole. Where neither writes it the pick states
/// nothing, as it did. A dispatch tells every count of the document, so
/// the head is stated by the test the dispatch asks before it reads a
/// holding.
///
/// [`OverlapSource::Map`]: crate::engine::OverlapSource::Map
#[test]
fn a_pick_inside_a_lent_placement_map_states_the_head_for_any_count_that_credits() {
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
