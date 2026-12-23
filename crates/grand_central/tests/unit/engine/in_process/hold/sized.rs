use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    thread,
    time::Duration,
};

use kv_index::{ChainBlockMap, ChainIndex, ContentHash, StoredBlock};
use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};

use super::{
    super::{once, Step},
    *,
};
use crate::{
    document::{
        spec::{Assignment, RulePlaced, ShadowSpec},
        MANUAL_SESSION_HEADER,
    },
    engine::{
        decision::{Queue, Trace, AFFINITY_COLUMN},
        framework::admission::booked::tests::charged as kept_words,
        in_process::{
            single::tests::{
                handed_whole_of, keyed_by_block, lending, lending_text,
                placement_map::{hashed_document, lending_map_of},
                recorded, recorded_at, under_sessions, Words,
            },
            task::tests::publish_reports,
        },
        view::{AffinityFacts, Identity},
        CacheIndex, CacheIndexes, Demands, HashSeeds, HeaderRead, PromptEntry, SessionVerdict,
        TokenKey,
    },
    policies::consistent_hashing::{self, LentRing},
    tracking::{DecisionGuard, Placement},
};

mod encode;
mod order;

const PROMPT: u32 = 4_096;

/// The count a send gets on a worker that holds its whole prompt: the mean prefill that the
/// profile's load stage states by default.
const FLOOR: f64 = 1_024.0;

const THREE_PARTS: u32 = 2 * PROMPT + 1_024;

const TRACED: u32 = THREE_PARTS + 1_024;

const HOSTS_PART: u32 = PROMPT + 2 * 1_024;

fn limit_of(tokens: u32) -> Value {
    json!({ "single": [{ "limit": tokens, "metrics": [{ "name": "sent.uncached_tokens" }] }] })
}

fn load_limits() -> Value {
    limit_of(THREE_PARTS)
}

fn loads(engine: &InProcess) -> Vec<f64> {
    stood(engine).0.remove(0)
}

fn prompt(first: u32) -> Vec<u32> {
    (first..first + PROMPT).collect()
}

struct Entry<'a>(&'a [u32]);

impl PromptEntry for Entry<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
    }
}

fn stating<'a>(
    priority: i32,
    ticket: Option<Ticket>,
    members: &'a PublishedList,
    entry: &'a Entry<'a>,
    headers: &'a dyn HeaderRead,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(entry.0),
            entry: Some(entry),
            ..Prompt::NONE
        },
        headers,
        ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    }
}

fn kept(engine: InProcess) -> &'static InProcess {
    Box::leak(Box::new(engine))
}

type Keeps = Box<dyn Fn(&[Arc<dyn Worker>], &[u32]) -> usize>;

type Cached = Box<dyn Fn(&dyn Worker, &[u32])>;

struct Road {
    engine: &'static InProcess,
    left: f64,
    keeps: Keeps,
    cached: Cached,
}

impl Road {
    fn storing(
        engine: &'static InProcess,
        left: f64,
        keeps: impl Fn(&[Arc<dyn Worker>], &[u32]) -> usize + 'static,
    ) -> Self {
        Self {
            engine,
            left,
            keeps: Box::new(keeps),
            cached: Box::new(|_, _| {}),
        }
    }
}

async fn told(road: Road) {
    let Road {
        engine,
        left,
        keeps,
        cached,
    } = road;
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>, tokens: &[u32]| {
        let entry = Entry(tokens);
        let placed = engine.place(&stating(priority, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);
    let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));

    let mut first = place(0, None, &seen).expect("a placement");
    first.sent(Side::Single);
    cached(first.worker.as_ref(), &seen);
    assert_eq!(held(engine), (vec![whole], 0), "a miss counts whole");

    let mut again = place(-100, None, &seen).expect("room");
    assert_eq!(held(engine), (vec![whole + left], 1), "its estimate");
    let booked = place(-100, None, &other).expect("room");
    let full = 2.0 * whole + left;
    assert_eq!(held(engine), (vec![full], 2), "nobody holds this one");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);

    let before = keeps(&list, &unseen);
    let waits = place(-100, None, &unseen).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the worker stands at its limit: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(keeps(&list, &unseen), before, "a ticket stores nothing");
    assert_eq!(held(engine), (vec![full], 2), "and books nothing");

    again.sent(Side::Single);
    assert_eq!(held(engine), (vec![full], 1), "the send counts its part");

    drop(booked);
    assert_eq!(held(engine), (vec![whole + left], 0));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine).0, stood(engine).1),
        (vec![whole + left], 1),
        "the turn is out, and holds no part"
    );
    let mut turned = place(-100, Some(ticket), &unseen).expect("its turn came");
    assert_eq!(turned.overlap.blocks, 0, "nobody held its prompt");
    assert_eq!(held(engine), (vec![full], 1), "the part of its issue");
    assert_eq!(stood(engine).1, 0, "the pick ended the turn");
    turned.sent(Side::Single);
    cached(turned.worker.as_ref(), &unseen);
    assert_eq!(held(engine), (vec![full], 0), "the send counts that part");
    assert_ne!(keeps(&list, &unseen), before, "a placed request is kept");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "a turn is the ticket's"
    );
}

fn sized(document: PolicySpec) -> AppliedSpec {
    validated(&holding(document, 1, load_limits(), 8))
}

#[tokio::test]
async fn a_request_decided_inside_a_lent_tree_books_what_its_match_leaves() {
    let (engine, tree) = lending(sized(stock("cache_aware")));
    let stored = move |_: &[Arc<dyn Worker>], tokens: &[u32]| {
        tree.match_prefix_with_counts(tokens).matched_token_count
    };
    told(Road::storing(kept(engine), FLOOR, stored)).await;
}

#[tokio::test]
async fn a_request_decided_inside_a_lent_map_books_what_its_head_leaves() {
    let limit = limit_of(3 * PROMPT - 256);
    let document = holding(hashed_document(None), 1, limit, 8);
    let (engine, map) = lending_map_of(validated(&document));
    let stored = move |_: &[Arc<dyn Worker>], _: &[u32]| map.len();
    let left = f64::from(PROMPT - 256);
    told(Road::storing(kept(engine), left, stored)).await;
}

#[tokio::test]
async fn a_request_named_by_the_record_books_what_its_holder_leaves() {
    let engine = kept(InProcess::new(sized(keyed_by_block(stock("cache_aware")))));
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        recorded(engine, list, tokens).iter().sum::<u32>() as usize
    };
    told(Road::storing(engine, FLOOR, stored)).await;
}

#[tokio::test]
async fn a_request_handed_its_column_books_what_its_deepest_entry_leaves() {
    let engine = kept(InProcess::new(sized(handed_whole_of(stock("cache_aware")))));
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        recorded(engine, list, tokens).iter().sum::<u32>() as usize
    };
    told(Road::storing(engine, FLOOR, stored)).await;
}

struct Hands(Arc<ChainIndex>);

impl CacheIndexes for Hands {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

fn handing_events(engine: &'static InProcess) -> (Arc<ChainIndex>, Cached) {
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity().set_indexes(Arc::new(host));
    let events = Arc::clone(&index);
    let cached = move |holder: &dyn Worker, tokens: &[u32]| {
        let number = events.intern_worker(holder.url());
        let number = number.expect("a worker number");
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut stated = RequestFacts::default();
        hashes.write_to(&mut stated);
        let block = |&hash: &u64| StoredBlock {
            seq_hash: hash.into(),
            content_hash: ContentHash(hash),
        };
        let blocks: Vec<StoredBlock> = stated.block_hashes.iter().map(block).collect();
        let stored = events.apply_stored(number, &blocks, None, &mut ChainBlockMap::new());
        stored.expect("the stored blocks");
    };
    (index, Box::new(cached))
}

#[tokio::test]
async fn a_request_named_by_an_index_of_cache_events_books_what_its_holder_leaves() {
    let engine = kept(InProcess::new(sized(stock("cache_aware"))));
    let (index, cached) = handing_events(engine);
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        let numbers = list
            .iter()
            .filter_map(|worker| index.worker_number(worker.url()));
        let events: usize = numbers.map(|number| index.worker_blocks(number)).sum();
        assert_eq!(recorded(engine, list, tokens), [0], "no record");
        events
    };
    let road = Road {
        cached,
        ..Road::storing(engine, FLOOR, stored)
    };
    told(road).await;
}

#[tokio::test]
async fn a_ticketed_request_of_a_pinned_key_renews_no_pin() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let document = holding(under_sessions(rule_placed), 1, limit_of(PROMPT), 8);
        let engine = kept(InProcess::new(validated(&document)));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let talks = [(MANUAL_SESSION_HEADER, "talk-1")];
        let tokens = prompt(0);
        let entry = Entry(&tokens);
        let place = |ticket| {
            let request = stating(-100, ticket, &members, &entry, &talks);
            engine.place(&request).map(Placement::kept)
        };
        // Date the pin before the arrival so a renewal is observable without waiting.
        let at = Instant::now()
            .checked_sub(Duration::from_millis(2))
            .expect("an earlier instant");
        let mut asks = Asks::of(stated(), Some(&members));
        asks.key = Some(&tokens);
        asks.request.facts.session_key = Identity::plain("talk-1");
        asks.request.facts.prompt_tokens = PROMPT;
        let first = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, at);
        let mut first = first.expect("a decision");
        let target = first.take(0).expect("the first target");
        let pinned = &list[target.position as usize];
        first.dispatched(at);
        let from = engine.clock.micros(at + Duration::from_secs(60));
        let idle = || {
            let document = engine.in_force();
            let sessions = document.spec.engine().sessions();
            let told = sessions.pins_and_idle_at(asks.request.facts.session(), from);
            told.expect("the key's pin").1
        };

        let made = idle();
        let beside = |worker: &dyn Worker| worker.url() != pinned.url();
        let other_prompt = prompt(1_000_000);
        let other_entry = Entry(&other_prompt);
        let named = PlaceRequest {
            admits: Some(&beside),
            ..stating(-100, None, &members, &other_entry, &())
        };
        let other = engine.place(&named).map(Placement::kept);
        let mut other = other.expect("the other worker has room");
        other.sent(Side::Single);
        let whole = f64::from(PROMPT);
        assert_eq!(loads(engine), [whole, whole], "{rule_placed:?}");
        let waits = place(None).map(drop);
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("{rule_placed:?}: no worker has room: {waits:?}");
        };
        assert_eq!(counted(engine, AdmissionResult::Held), 1);
        assert_eq!(idle(), made, "{rule_placed:?}: no pin is renewed");

        drop(first);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let mut turned = place(Some(ticket)).expect("its turn came");
        assert!(Arc::ptr_eq(&turned.worker, pinned), "the pin");
        assert!(idle() < made, "{rule_placed:?}: followed and renewed");

        turned.sent(Side::Single);
        let sends = 2.0 * f64::from(PROMPT);
        assert_eq!(held(engine), (vec![sends], 0), "{rule_placed:?}");
        engine.sweep(Instant::now());
        assert_eq!(held(engine), (vec![sends], 0), "{rule_placed:?}: once");
    }
}

fn talking<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    tokens: &'a [u32],
) -> impl Fn(i32, &'static str) -> Placement<'static> + 'a {
    move |priority, id| {
        let entry = Entry(tokens);
        let talks = [(MANUAL_SESSION_HEADER, "talk-1")];
        let request = PlaceRequest {
            request_id: Some(id),
            ..stating(priority, None, members, &entry, &talks)
        };
        engine.place(&request).expect("a placement").kept()
    }
}

fn kept_pick(engine: &InProcess, id: &str) -> (SessionVerdict, bool) {
    let record = engine.explained(id.as_bytes());
    let pick = *record
        .expect("the decision is kept")
        .decision
        .pick()
        .expect("a pick");
    (pick.session_verdict, !pick.trace.drew_first())
}

#[test]
fn a_pinned_keys_request_whose_step_passes_follows_its_pin_by_one_record() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let mut document = under_sessions(rule_placed);
        document.explain.sample = 1;
        let (engine, _tree) = lending(sized(document));
        let engine = kept(engine);
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let place = talking(engine, &members, &tokens);
        let whole = f64::from(PROMPT);

        let mut first = place(0, "first");
        first.sent(Side::Single);
        assert_eq!(held(engine), (vec![whole], 0), "a miss counts whole");

        let mut again = place(-100, "again");
        assert!(Arc::ptr_eq(&again.worker, &first.worker), "the pin");
        assert_eq!(counted(engine, AdmissionResult::Passed), 1);
        assert_eq!(held(engine), (vec![whole + FLOOR], 1), "its estimate");
        let told = rule_placed == RulePlaced::Told;
        let stated = again.overlap;
        let held_whole = stated.of != 0 && stated.blocks == stated.of;
        assert_eq!(held_whole, told, "{rule_placed:?}: {stated:?}");
        again.sent(Side::Single);
        let sent = if told { whole + FLOOR } else { 2.0 * whole };
        assert_eq!(
            held(engine),
            (vec![sent], 0),
            "{rule_placed:?}: what its dispatch states"
        );
        assert_eq!(
            kept_pick(engine, "again"),
            (SessionVerdict::Pinned, false),
            "{rule_placed:?}: no pass over the list ran"
        );
    }
}

fn reading_no_holder(mut document: PolicySpec) -> PolicySpec {
    let plain = json!({
        "filter": ["healthy", "not-overloaded", "not-tried"],
        "score": ["least-requests"],
        "pick": "best",
    });
    let plain = serde_json::from_value(plain).expect("a well-formed profile");
    document.profiles.clear();
    document.profiles.insert("plain".to_owned(), plain);
    document.bindings[0].profile = Some("plain".into());
    document
}

#[test]
fn a_pinned_keys_request_follows_its_pin_where_no_profile_reads_holders() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let mut document = reading_no_holder(under_sessions(rule_placed));
        document.explain.sample = 1;
        let engine = kept(InProcess::new(sized(document)));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let place = talking(engine, &members, &tokens);
        let whole = f64::from(PROMPT);

        let mut first = place(0, "first");
        first.sent(Side::Single);
        let mut again = place(-100, "again");
        assert!(Arc::ptr_eq(&again.worker, &first.worker), "the pin");
        assert_eq!(held(engine), (vec![2.0 * whole], 1), "its whole prompt");
        again.sent(Side::Single);
        assert_eq!(held(engine), (vec![2.0 * whole], 0), "{rule_placed:?}");
        assert_eq!(
            kept_pick(engine, "again"),
            (SessionVerdict::Pinned, false),
            "{rule_placed:?}: no pass over the list ran"
        );
    }
}

fn beside_a_reader(document: PolicySpec) -> PolicySpec {
    let (short, profiles) = (document.bindings[0].clone(), document.profiles.clone());
    let mut document = reading_no_holder(document);
    document.profiles.extend(profiles);
    let bound = serde_json::from_value(json!({ "min": PROMPT }));
    document.bindings[0].matcher.prompt_tokens = Some(bound.expect("a well-formed bound"));
    document.bindings.push(short);
    document
}

#[test]
fn a_pinned_keys_request_that_is_named_no_holder_leaves_no_entry_of_its_prompt() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let mut document = beside_a_reader(under_sessions(rule_placed));
        document.explain.sample = 1;
        let (engine, tree) = lending(sized(document));
        let engine = kept(engine);
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens = prompt(0);
        let place = talking(engine, &members, &tokens);
        let stored = |tokens: &[u32]| tree.match_prefix_with_counts(tokens).matched_token_count;
        let whole = f64::from(PROMPT);

        let mut first = place(0, "first");
        assert_eq!(first.profile, "plain", "a prompt of the first binding");
        first.sent(Side::Single);
        let mut again = place(-100, "again");
        assert!(Arc::ptr_eq(&again.worker, &first.worker), "the pin");
        assert_eq!(held(engine), (vec![2.0 * whole], 1), "its whole prompt");
        again.sent(Side::Single);
        assert_eq!(held(engine), (vec![2.0 * whole], 0), "{rule_placed:?}");
        assert_eq!(
            kept_pick(engine, "again"),
            (SessionVerdict::Pinned, false),
            "{rule_placed:?}: no pass over the list ran"
        );
        assert_eq!(stored(&tokens), 0, "{rule_placed:?}: no entry");

        let short = &tokens[..tokens.len() - 1];
        let entry = Entry(short);
        let other = engine.place(&stating(0, None, &members, &entry, &()));
        let mut other = other.expect("a placement").kept();
        assert_eq!(other.profile, "cache_aware", "the binding as it stood");
        assert_eq!(other.overlap.blocks, 0, "{rule_placed:?}: no holder");
        other.sent(Side::Single);
        assert_ne!(stored(short), 0, "{rule_placed:?}: its own pick is kept");
    }
}

#[test]
fn a_pin_followed_ahead_for_a_request_named_no_holder_leaves_no_entry_of_its_prompt() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let document = || {
            let mut document = beside_a_reader(under_sessions(rule_placed));
            document.explain.sample = 1;
            document
        };
        let (in_tree, tree) = lending(sized(document()));
        let (in_map, map) = lending_map_of(sized(keyed_by_block(document())));
        let by_record = kept(InProcess::new(sized(keyed_by_block(document()))));
        let roads: [(&str, &'static InProcess, Keeps); 3] = [
            (
                "a lent tree",
                kept(in_tree),
                Box::new(move |_, tokens| {
                    tree.match_prefix_with_counts(tokens).matched_token_count
                }),
            ),
            ("a lent map", kept(in_map), Box::new(move |_, _| map.len())),
            (
                "the record",
                by_record,
                Box::new(move |list, tokens| {
                    recorded(by_record, list, tokens).iter().sum::<u32>() as usize
                }),
            ),
        ];
        for (road, engine, keeps) in roads {
            let told = format!("{rule_placed:?}, {road}");
            let list = pool(2);
            let members = PublishedList::new(Arc::clone(&list));
            let tokens = prompt(0);
            let short = &tokens[..tokens.len() - 1];
            let place = talking(engine, &members, &tokens);

            let mut first = place(0, "first");
            assert_eq!(first.profile, "plain", "a prompt of the first binding");
            first.sent(Side::Single);
            assert_eq!(keeps(&list[..], short), 0, "{told}: its pass keeps nothing");
            let mut again = place(0, "again");
            assert!(Arc::ptr_eq(&again.worker, &first.worker), "the pin");
            assert_eq!(
                kept_pick(engine, "again"),
                (SessionVerdict::Pinned, false),
                "{told}: by the key's rows, ahead"
            );
            assert_eq!(again.overlap.of, 0, "{told}: its placement states no share");
            again.sent(Side::Single);
            assert_eq!(keeps(&list[..], short), 0, "{told}: no entry");

            let entry = Entry(short);
            let other = engine.place(&stating(0, None, &members, &entry, &()));
            let mut other = other.expect("a placement").kept();
            assert_eq!(other.profile, "cache_aware", "the binding as it stood");
            assert_eq!(other.overlap.blocks, 0, "{told}: no holder");
            other.sent(Side::Single);
            assert_ne!(keeps(&list[..], short), 0, "{told}: its own pick is kept");
        }
    }
}

#[test]
fn a_ring_walked_request_named_no_holder_leaves_no_entry_of_its_prompt() {
    let reader = stock("cache_aware");
    let mut document = stock("consistent_hashing");
    document.explain.sample = 1;
    document.profiles.extend(reader.profiles);
    let bound = serde_json::from_value(json!({ "min": PROMPT }));
    document.bindings[0].matcher.prompt_tokens = Some(bound.expect("a well-formed bound"));
    // The ring's key less its target source: a spec that names one asks a
    // request's number first, ahead of the walk this case is about.
    let key = document.view.routing_key.as_mut();
    key.expect("the preset's key")
        .sources
        .retain(|source| !source.target);
    document.bindings.extend(reader.bindings);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let (engine, tree) = lending(applied.expect("the document validates"));
    let engine = kept(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let order = [1, 0];
    let addresses = order.iter().map(|&at| list[at].url().to_owned());
    let ring = consistent_hashing::tests::InOrder(addresses.collect());
    let tokens = prompt(0);
    let short = &tokens[..tokens.len() - 1];
    let stored = || tree.match_prefix_with_counts(short).matched_token_count;
    let entry = Entry(&tokens);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let place = |id: &'static str, lent: bool| {
        let request = PlaceRequest {
            request_id: Some(id),
            ring: lent.then_some(&ring as &dyn LentRing),
            ..stating(0, None, &members, &entry, &keyed)
        };
        engine.place(&request).expect("a placement").kept()
    };

    let mut passed = place("passed", false);
    assert_eq!(passed.profile, "consistent_hashing", "the first binding");
    assert!(kept_pick(engine, "passed").1, "a pass over the list");
    passed.sent(Side::Single);
    assert_eq!(stored(), 0, "its pass keeps nothing");

    let mut walked = place("walked", true);
    assert!(!kept_pick(engine, "walked").1, "ahead, the walk answers");
    assert_eq!(walked.overlap.of, 0, "its placement states no share");
    walked.sent(Side::Single);
    assert_eq!(stored(), 0, "no entry");

    let entry = Entry(short);
    let other = engine.place(&stating(0, None, &members, &entry, &()));
    let mut other = other.expect("a placement").kept();
    assert_eq!(other.profile, "cache_aware", "the binding as it stood");
    assert_eq!(other.overlap.blocks, 0, "no holder");
    other.sent(Side::Single);
    assert_ne!(stored(), 0, "its own pick is kept");
}

#[test]
fn a_ring_walked_request_whose_step_passes_is_answered_by_its_walk() {
    let mut document = stock("consistent_hashing");
    document.explain.sample = 1;
    let engine = kept(InProcess::new(sized(document)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let order = [1, 0];
    let addresses = order.iter().map(|&at| list[at].url().to_owned());
    let ring = consistent_hashing::tests::InOrder(addresses.collect());
    let reached = order[(ring.position("conv-1") % 2) as usize];
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let keyed = [("x-smg-routing-key", "conv-1")];
    let place = |priority: i32, id: &'static str| {
        let request = PlaceRequest {
            request_id: Some(id),
            ring: Some(&ring),
            ..stating(priority, None, &members, &entry, &keyed)
        };
        engine.place(&request).expect("a placement").kept()
    };

    let first = place(0, "first");
    assert!(
        Arc::ptr_eq(&first.worker, &list[reached]),
        "its ring's owner"
    );
    assert!(!kept_pick(engine, "first").1, "ahead, the walk answers");
    let again = place(-100, "again");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "its step");
    assert!(Arc::ptr_eq(&again.worker, &first.worker), "the same walk");
    assert!(!kept_pick(engine, "again").1, "no pass over the list ran");
}

#[test]
fn a_pinned_keys_request_whose_maker_hands_a_column_is_the_whole_decisions() {
    let (engine, _tree) = lending(sized(under_sessions(RulePlaced::Told)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // One entry over two workers: a column filled for another list.
    let column = [AffinityFacts::default()];
    let now = Instant::now();
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.session_key = Identity::hashed(41);
    let first = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now);
    let mut first = first.expect("a decision");
    let pinned = first.take(0).expect("the first target");
    first.dispatched(now);

    asks.request.facts.priority = -100;
    let followed = decided(&engine, &asks).decision;
    let pick = followed.pick().expect("a pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|to| to.id), Some(pinned.id));
    assert!(pick.trace.drew_first(), "no pass over the list ran");

    asks.request.facts.affinity = &column;
    let refused = decided(&engine, &asks).decision;
    let Decision::Shed(shed) = &refused else {
        panic!("the whole decision refuses the column: {refused:?}");
    };
    assert_eq!(
        (shed.reason, shed.emptied_by),
        (ShedReason::PolicyDeclined, AFFINITY_COLUMN)
    );
    assert_eq!(counted(&engine, AdmissionResult::Passed), 2, "each step");
}

#[test]
fn a_canarys_request_of_a_pinned_key_is_its_forms_behind_a_step() {
    let mut document = under_sessions(RulePlaced::Told);
    document.explain.sample = 1;
    let next = json!({
        "filter": ["healthy", "not-overloaded", "not-tried"],
        "score": ["least-requests"],
        "pick": "best",
    });
    let next = serde_json::from_value(next).expect("a well-formed profile");
    document.profiles.insert("next".to_owned(), next);
    let canary = json!({ "profile": "next", "percent": 100 });
    let canary = serde_json::from_value(canary).expect("a well-formed canary");
    document.bindings[0].canary = Some(canary);
    let engine = kept(InProcess::new(sized(document)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let place = talking(engine, &members, &tokens);

    let mut first = place(0, "first");
    assert_eq!(first.profile, "next", "the canary takes every request");
    first.sent(Side::Single);
    let again = place(-100, "again");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "its step");
    assert!(Arc::ptr_eq(&again.worker, &first.worker), "the pin");
    assert_eq!(again.profile, "next", "decided under the canary's profile");
    assert_eq!(
        kept_pick(engine, "again"),
        (SessionVerdict::Pinned, true),
        "the canary's own pass follows the pin"
    );
}

#[tokio::test]
async fn a_ticket_keeps_the_part_it_was_issued_for() {
    let (engine, _tree) = lending(sized(stock("cache_aware")));
    let engine = kept(engine);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>, first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(priority, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);
    let booked = [1_000_000, 2_000_000, 3_000_000].map(|other| place(-100, None, other));
    assert_eq!(held(engine), (vec![3.0 * whole], 3), "{booked:?}");
    let waits = place(-100, None, 0).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the worker has no room: {waits:?}");
    };

    let mut sent = place(0, None, 0).expect("a placement");
    sent.sent(Side::Single);
    assert_eq!(held(engine), (vec![4.0 * whole], 3), "a miss");
    drop(booked);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine).0, stood(engine).1),
        (vec![whole], 1),
        "the turn is out, and the send alone stands on the worker"
    );

    let mut turned = place(-100, Some(ticket), 0).expect("its turn came");
    assert_eq!(turned.overlap.blocks, turned.overlap.of, "held whole");
    assert_eq!(held(engine), (vec![2.0 * whole], 1), "booked as issued");
    turned.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![whole + FLOOR], 0),
        "the send counts the floor that its dispatch states"
    );
}

#[tokio::test]
async fn a_send_that_states_more_than_its_pick_booked_overloads_its_worker_at_its_count() {
    let document = holding(stock("cache_aware"), 1, limit_of(5_000), 8);
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tokens: &[u32], ticket: Option<Ticket>| {
        let entry = Entry(tokens);
        let placed = engine.place(&stating(-100, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let first: Vec<u32> = (0..5_000).collect();
    let small: Vec<u32> = (1_000_000..1_001_000).collect();
    let large: Vec<u32> = (2_000_000..2_006_000).collect();
    let booked = place(&first, None).expect("the worker has room");
    assert_eq!(loads(engine), [5_000.0], "at its limit");
    let waits = place(&small, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the worker has no room: {waits:?}");
    };
    drop(booked);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let mut turned = place(&large, Some(ticket)).expect("its turn came");
    assert_eq!(loads(engine), [1_000.0], "booked as issued");
    let fits = place(&small, None).expect("under its limit the worker has room");
    drop(fits);
    assert_eq!(loads(engine), [1_000.0]);
    turned.sent(Side::Single);
    assert_eq!(
        loads(engine),
        [6_000.0],
        "the send counts what its dispatch states"
    );
    let waits = place(&small, None).map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the worker is overloaded at the send's count: {waits:?}"
    );
}

#[tokio::test]
async fn a_reserve_holds_a_band_at_its_mark_of_the_tokens_left_to_prefill() {
    let queues = json!([
        {
            "priority": -11,
            "size": 8,
            "timeout_ms": 1000,
            "limit_percent": 50,
        },
        {
            "priority": -1,
            "size": 8,
            "timeout_ms": 1000,
        },
    ]);
    let limit = limit_of(4 * PROMPT);
    let document = queued(holding(stock("cache_aware"), 1, limit, 8), queues);
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>, first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(priority, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);
    let mut low: Vec<_> = [1_000_000, 2_000_000]
        .into_iter()
        .map(|other| place(-100, None, other).expect("room"))
        .collect();
    let waits = place(-100, None, 0).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the worker stands at its band's mark: {waits:?}");
    };
    assert_eq!(held(engine), (vec![2.0 * whole], 2), "a half stands free");
    let high = place(-5, None, 3_000_000).expect("the reserve");
    assert_eq!(held(engine), (vec![3.0 * whole], 3));

    drop(high);
    engine.sweep(Instant::now());
    assert_eq!(
        (held(engine), stood(engine).1),
        ((vec![2.0 * whole], 2), 0),
        "no turn"
    );
    drop(low.pop());
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine).0, stood(engine).1),
        (vec![whole], 1),
        "the turn is out, and holds no part"
    );
    let turned = place(-100, Some(ticket), 0).expect("its turn came");
    assert_eq!(held(engine), (vec![2.0 * whole], 2), "its issue's part");
    drop((turned, low));
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0), "every booking ended whole");
}

#[test]
fn the_end_of_a_send_to_its_holder_gives_back_the_floor() {
    let (engine, _tree) = lending(sized(stock("cache_aware")));
    let engine = kept(engine);
    let members = PublishedList::new(pool(2));
    let tokens = prompt(0);
    let place = || {
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(0, None, &members, &entry, &()));
        placed.map(Placement::kept).expect("a placement")
    };
    let whole = f64::from(PROMPT);
    let mut miss = place();
    miss.sent(Side::Single);
    let mut hit = place();
    assert!(Arc::ptr_eq(&hit.worker, &miss.worker), "its holder");
    hit.sent(Side::Single);
    assert_eq!(held(engine), (vec![whole + FLOOR], 0), "what is left");
    drop(hit);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![whole], 0), "its end takes the floor");
    drop(miss);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0), "a miss's end, its prompt");
}

#[test]
fn a_send_of_text_alone_counts_what_its_holder_leaves() {
    let (engine, _tree) = lending_text(sized(stock("cache_aware")));
    let engine = kept(engine);
    let members = PublishedList::new(pool(2));
    let text = "a".repeat(4 * PROMPT as usize);
    let entry = Words(&text);
    let place = |priority: i32| {
        let prompt = Prompt {
            text: Some(entry.0),
            entry: Some(&entry),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let stated = PlaceRequest {
            prompt,
            ..request(priority, 0, None, lists)
        };
        let placed = engine.place(&stated);
        placed.map(Placement::kept).expect("a placement")
    };
    let whole = f64::from(PROMPT);
    let mut miss = place(0);
    miss.sent(Side::Single);
    assert_eq!(held(engine), (vec![whole], 0), "a miss counts whole");
    let mut hit = place(-100);
    assert!(Arc::ptr_eq(&hit.worker, &miss.worker), "its holder");
    assert_eq!(hit.overlap.blocks, hit.overlap.of, "held whole");
    assert_eq!(held(engine), (vec![whole + FLOOR], 1), "its estimate");
    hit.sent(Side::Single);
    assert_eq!(held(engine), (vec![whole + FLOOR], 0), "what it booked");
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![whole + FLOOR], 0), "by the count too");
    drop(hit);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![whole], 0), "its end takes the floor");
    drop(miss);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0), "a miss's end, its prompt");
}

#[tokio::test]
async fn a_ticket_of_a_load_limit_of_whole_tokens_books_its_whole_prompt_under_the_term() {
    // Two workers, each overloaded at a whole prompt's tokens.
    let whole_tokens =
        json!({ "single": [{ "limit": PROMPT, "metrics": [{ "name": "sent.tokens" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, whole_tokens, 8));
    let members = PublishedList::new(pool(2));
    let tokens = prompt(0);
    let place = |ticket: Option<Ticket>| {
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(-100, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let fitted = [(); 2].map(|()| place(None).expect("room"));
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room: {other:?}"),
    };
    let [first, second, third] = [(); 3].map(|()| waits(place(None)));

    // The later spec keeps the admission, and its load limit reads the tokens
    // left to prefill. One ticket's turn has the list asked, with nothing
    // booked: the two others take theirs by the later load limit, one for
    // each worker that has room.
    let next = validated(&holding(stock("round_robin"), 2, load_limits(), 8));
    engine.apply(next).expect("a number above the standing");
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now);
    let asked = place(Some(first)).expect("its turn came");
    drop((fitted, asked));
    engine.sweep(Instant::now());
    assert_eq!(
        engine.turn(second).await,
        Turn::Now,
        "by the later load limit"
    );
    assert_eq!(
        engine.turn(third).await,
        Turn::Now,
        "by the later load limit"
    );
    let whole = f64::from(PROMPT);
    assert_eq!(
        (held(engine), stood(engine).1),
        ((vec![0.0], 0), 2),
        "two turns are out, and no worker holds a part yet"
    );

    let mut sent = place(Some(second)).expect("its turn came");
    assert_eq!(
        (held(engine), stood(engine).1),
        ((vec![whole], 1), 1),
        "its whole prompt, on its picked worker"
    );
    sent.sent(Side::Single);
    assert_eq!(held(engine), (vec![whole], 0), "the send counts that part");
    let given_up = place(Some(third)).expect("its turn came");
    assert_eq!(held(engine), (vec![2.0 * whole], 1));
    drop(given_up);
    assert_eq!(held(engine), (vec![whole], 0), "the send alone is left");
}

/// A spec whose load limit reads the tokens left to prefill is warned of once
/// at its start, where its view reads 256 block hashes of a prompt or
/// fewer: the estimate that sizes its held requests reads no deeper. The
/// load limit says which reader of the estimate the spec holds, and a pushed
/// spec is warned of as the first is. A deeper view gets no load limit, and
/// neither does a spec whose load limit reads `sent.tokens`.
#[test]
fn a_spec_whose_load_limit_reads_the_term_is_warned_of_its_read_depth() {
    let warned = |said: &str| {
        let of_depth = |load_limit: &&str| load_limit.contains("estimated uncached tokens");
        said.lines().filter(of_depth).count()
    };
    let shallow = |generation: u64| {
        let mut spec = holding(stock("round_robin"), generation, load_limits(), 8);
        spec.view.max_block_hashes = 256;
        spec
    };
    let mut engine = None;
    let said = logged(|| engine = Some(hosted(&shallow(1))));
    assert_eq!(warned(&said), 1, "once: {said}");
    for stated in ["WARN", "depth_blocks=256", "by_match=false", "by_line=true"] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let engine = engine.expect("the engine started");
    let again = validated(&shallow(2));
    let said = logged(|| engine.apply(again).expect("a number above the standing"));
    assert_eq!(warned(&said), 1, "a pushed spec: {said}");

    let default_depth = holding(stock("round_robin"), 1, load_limits(), 8);
    let said = logged(|| _ = hosted(&default_depth));
    assert_eq!(warned(&said), 0, "the default depth: {said}");
    let mut deep = holding(stock("round_robin"), 1, load_limits(), 8);
    deep.view.max_block_hashes = 257;
    let said = logged(|| _ = hosted(&deep));
    assert_eq!(warned(&said), 0, "a deeper view: {said}");
    let whole = json!({ "single": [{ "limit": 6144, "metrics": [{ "name": "sent.tokens" }] }] });
    let mut plain = holding(stock("round_robin"), 1, whole, 8);
    plain.view.max_block_hashes = 256;
    let said = logged(|| _ = hosted(&plain));
    assert_eq!(warned(&said), 0, "a load limit of whole tokens: {said}");

    let sized = shallow(1);
    let mut counted = logging(stock("round_robin"), 1, load_limits(), 0.5);
    counted.view.max_block_hashes = 256;
    let at_door = logged(|| InProcess::warn_of_start(&validated(&sized)));
    assert!(at_door.contains("by_match=false by_line=true"), "{at_door}");
    for spec in [&sized, &counted, &default_depth, &deep, &plain] {
        let at_door = logged(|| InProcess::warn_of_start(&validated(spec)));
        let at_start = logged(|| _ = hosted(spec));
        assert_eq!(warned(&at_door), warned(&at_start), "{at_door}");
    }
}

#[test]
fn a_match_by_the_estimate_stands_beside_a_load_limit_of_the_term() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "warm":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":{"single":[{"limit":6144,"metrics":[{"name":"sent.uncached_tokens"}]}]},
          "scheduler":{"retry_after_s":{"min":1,"max":2},
            "queues":[{"priority":-1,"size":8,"timeout_ms":1000}]}}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":4096}},"profile":"cold",
           "admission":"batch"},
          {"match":{"model":"*"},"profile":"warm","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = kept(InProcess::new(applied.expect("the document validates")));
    let members = PublishedList::new(pool(2));
    let placed_by = |tokens: &[u32], id: &str| {
        let entry = Entry(tokens);
        let request = PlaceRequest {
            request_id: Some(id),
            ..stating(-100, None, &members, &entry, &())
        };
        let placed = engine.place(&request).expect("a placement");
        let profile = placed.profile;
        placed.kept().sent(Side::Single);
        let record = engine.explained(id.as_bytes());
        (profile, record.expect("the decision is kept").binding)
    };
    let whole = prompt(0);
    assert_eq!(placed_by(&whole, "at-the-bound"), ("cold", Some(0)));
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "judged once");
    let sent = f64::from(PROMPT);
    assert_eq!(held(engine).0, [sent], "its send counts whole");
    assert_eq!(placed_by(&whole[1..], "under-the-bound"), ("warm", Some(1)));
    assert_eq!(counted(engine, AdmissionResult::Passed), 2, "judged once");
}

#[test]
fn a_request_of_no_prompt_waits_where_no_worker_has_room() {
    let document = holding(stock("cache_aware"), 1, limit_of(PROMPT), 8);
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let bare = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let fits = engine.place(&bare).expect("the worker has room");
    assert_eq!(held(engine), (vec![0.0], 1), "booked at no token");
    drop(fits);
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let booked = engine.place(&stating(-100, None, &members, &entry, &()));
    let booked = booked.map(Placement::kept).expect("room");
    let whole = f64::from(PROMPT);
    assert_eq!(held(engine), (vec![whole], 1));
    let waits = engine.place(&bare).map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the worker has no room for it: {waits:?}"
    );
    assert_eq!(held(engine), (vec![whole], 1));
    drop(booked);
    assert_eq!(held(engine), (vec![0.0], 0));
}

#[test]
fn a_retry_and_a_decision_made_again_take_no_step() {
    let engine = in_order(holding(stock("cache_aware"), 1, load_limits(), 8));
    let list = pool(14);
    for worker in &list[..8] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let whole = f64::from(PROMPT);
    let request = stating(-100, None, &members, &entry, &());
    let mut placement = engine.place(&request).expect("a placement");
    assert!(
        Arc::ptr_eq(&placement.worker, &list[8]),
        "the third decision's first target"
    );
    assert_eq!(counted(engine, AdmissionResult::Passed), 1);
    assert_eq!(held(engine), (vec![0.0], 0), "the pick given up ended it");
    placement.sent(Side::Single);
    assert_eq!(held(engine), (vec![whole], 0));

    let retry = PlaceRequest {
        attempt: 1,
        ..stating(-100, None, &members, &entry, &())
    };
    let mut again = engine.place(&retry).expect("a placement");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "not judged");
    assert_eq!(held(engine), (vec![whole], 0), "and nothing booked");
    again.sent(Side::Single);
    assert_eq!(held(engine).1, 0);
}

#[test]
fn a_decision_that_unwinds_or_places_nowhere_leaves_no_part_booked() {
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    let held_at_one = || holding(stock("cache_aware"), 1, limit_of(PROMPT), 8);
    let engine = panicking(held_at_one());
    let members = PublishedList::new(pool(2));
    for _ in 0..6 {
        let placed = engine.place(&stating(-100, None, &members, &entry, &()));
        assert_eq!(placed.err(), faulted);
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0], 0), "behind six panics");

    let engine = in_order(held_at_one());
    let list = pool(14);
    for worker in &list[..12] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        let placed = engine.place(&stating(-100, None, &members, &entry, &()));
        assert_eq!(placed.err(), Some(Unplaced::NoWorkers));
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0], 0), "behind six empty calls");

    let engine = kept(InProcess::new(validated(&held_at_one())));
    let members = PublishedList::new(pool(2));
    let demands = Demands {
        vision: true,
        ..Demands::default()
    };
    for _ in 0..6 {
        let request = PlaceRequest {
            demands,
            ..stating(-100, None, &members, &entry, &())
        };
        let declined = engine.place(&request).map(|_| ());
        assert!(declined.is_err(), "no worker takes images: {declined:?}");
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0], 0), "behind six declines");
}

#[test]
fn count_only_counts_by_the_part_that_enforce_books() {
    let traced = |engine: &'static InProcess| {
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let trace = [0, 0, 1_000_000, 0, 0];
        let mut sent = Vec::new();
        for (at, first) in trace.into_iter().enumerate() {
            let tokens = prompt(first);
            let entry = Entry(&tokens);
            let priority = if at == 0 { 0 } else { -100 };
            let passed = counted(engine, AdmissionResult::Passed);
            let placed = engine.place(&stating(priority, None, &members, &entry, &()));
            let Ok(mut placement) = placed.map(Placement::kept) else {
                continue;
            };
            // A request that `count-only` would hold is given up unsent, as
            // the one `enforce` holds is not sent.
            if at != 0 && counted(engine, AdmissionResult::Passed) == passed {
                continue;
            }
            placement.sent(Side::Single);
            sent.push(placement);
        }
        let held_back =
            counted(engine, AdmissionResult::Held) + counted(engine, AdmissionResult::WouldHold);
        let passed = counted(engine, AdmissionResult::Passed);
        (passed, held_back, held(engine).0)
    };
    let enforce = holding(stock("cache_aware"), 1, limit_of(TRACED), 8);
    let (enforcing, _tree) = lending(validated(&enforce));
    let catalog = StageRegistry::builtin();
    let logged = logging(stock("cache_aware"), 1, limit_of(TRACED), 1.0);
    let logged = AppliedSpec::validate_in(&logged, &catalog, &[]);
    let (logging, _tree) = lending(logged.expect("the document validates"));
    let enforced = traced(kept(enforcing));
    assert_eq!(
        enforced,
        (3, 1, vec![f64::from(TRACED)]),
        "three passes take the worker to its limit"
    );
    assert_eq!(traced(kept(logging)), enforced);
}

#[test]
fn a_share_under_one_books_a_pass_at_its_estimate() {
    let catalog = StageRegistry::builtin();
    let logged = logging(stock("cache_aware"), 1, limit_of(3 * PROMPT), 0.5);
    let logged = AppliedSpec::validate_in(&logged, &catalog, &[]);
    let (engine, _tree) = lending(logged.expect("the document validates"));
    let engine = kept(engine);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |priority: i32| {
        let placed = engine.place(&stating(priority, None, &members, &entry, &()));
        placed.expect("a placement")
    };
    let mut first = place(0);
    first.sent(Side::Single);
    let booked = [place(-100), place(-100)];
    let half = 1.5 * f64::from(PROMPT);
    assert_eq!(held(engine), (vec![half], 2), "each at the floor");
    let over = place(-100);
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![half], 2), "placed with no part");
    drop((booked, over));
    assert_eq!(held(engine), (vec![f64::from(PROMPT)], 0), "the send");
}

fn charging(mut document: PolicySpec) -> PolicySpec {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 1_000_000 }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

fn words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    kept_words(admitted.expect("an admission is on"))
}

fn good() -> Outcome {
    Outcome {
        tokens_in: PROMPT,
        tokens_out: 1,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

#[tokio::test]
async fn a_charged_request_books_its_estimate_and_keeps_its_word() {
    let document = charging(holding(stock("cache_aware"), 1, load_limits(), 8));
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>, first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let request = PlaceRequest {
            body_tokens: PROMPT,
            ..stating(priority, ticket, &members, &entry, &())
        };
        engine.place(&request).map(Placement::kept)
    };
    let whole = f64::from(PROMPT);

    let mut first = place(0, None, 0).expect("a placement");
    first.sent(Side::Single);
    assert_eq!((held(engine), words(engine)), ((vec![whole], 0), 1));

    let mut again = place(-100, None, 0).expect("room");
    let sized = whole + FLOOR;
    assert_eq!(
        (held(engine), words(engine)),
        ((vec![sized], 1), 2),
        "its estimate, and its word"
    );
    again.sent(Side::Single);
    assert_eq!(
        (held(engine), words(engine)),
        ((vec![sized], 0), 2),
        "the send ends the booking, and the word stands"
    );
    again.ended(Side::Single, good());
    assert_eq!(words(engine), 1, "the end takes the word");
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![whole], 0), "and the upkeep its send");

    let given_up = place(-100, None, 1_000_000).expect("room");
    assert_eq!((held(engine), words(engine)), ((vec![2.0 * whole], 1), 2));
    drop(given_up);
    assert_eq!(
        (held(engine), words(engine)),
        ((vec![whole], 0), 1),
        "one release ends both"
    );

    let booked = [2_000_000, 3_000_000].map(|other| place(-100, None, other));
    assert_eq!(held(engine), (vec![3.0 * whole], 2), "{booked:?}");
    let waits = place(-100, None, 4_000_000).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the worker has no room: {waits:?}");
    };
    assert_eq!(words(engine), 3, "a ticket leaves no word");
    drop(booked);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut turned = place(-100, Some(ticket), 4_000_000).expect("its turn came");
    assert_eq!(
        (held(engine).1, words(engine)),
        (1, 2),
        "the pick's booking, and the word made again"
    );
    turned.sent(Side::Single);
    turned.ended(Side::Single, good());
    first.ended(Side::Single, good());
    assert_eq!((held(engine).1, words(engine)), (0, 0));
}

#[test]
fn a_charged_request_under_count_only_counts_at_its_estimate() {
    let catalog = StageRegistry::builtin();
    let logged = charging(logging(stock("cache_aware"), 1, load_limits(), 1.0));
    let logged = AppliedSpec::validate_in(&logged, &catalog, &[]);
    let (engine, _tree) = lending(logged.expect("the document validates"));
    let engine = kept(engine);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |priority: i32| {
        let request = PlaceRequest {
            body_tokens: PROMPT,
            ..stating(priority, None, &members, &entry, &())
        };
        engine.place(&request).expect("a placement")
    };
    let whole = f64::from(PROMPT);
    let mut first = place(0);
    first.sent(Side::Single);
    let mut sent: Vec<_> = (0..2).map(|_| place(-100)).collect();
    sent.iter_mut().for_each(|placed| placed.sent(Side::Single));
    let mut third = place(-100);
    assert_eq!(counted(engine, AdmissionResult::Passed), 3);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 0);
    assert_eq!(
        (held(engine), words(engine)),
        ((vec![whole + 2.0 * FLOOR], 0), 4),
        "nothing booked, and a word a request"
    );
    third.sent(Side::Single);
    third.ended(Side::Single, good());
    assert_eq!(words(engine), 3, "the end takes the word");
}

#[test]
fn a_pair_under_a_singles_binding_counts_at_its_whole_prompt() {
    let limit = || limit_of(PROMPT);
    let logged = |share: f64| log_hosted(&logging(stock("round_robin"), 1, limit(), share));
    let enforced = hosted(&holding(stock("round_robin"), 1, limit(), 8));
    let tokens = prompt(0);
    for engine in [logged(1.0), logged(0.5), enforced] {
        let sides = Sides::two();
        for _ in 0..6 {
            let pair = PlaceRequest {
                prompt: Prompt {
                    tokens: Some(&tokens),
                    ..Prompt::NONE
                },
                ..sides.request(false)
            };
            let declined = engine.place(&pair).map(|_| ());
            assert!(declined.is_err(), "no binding of its plan: {declined:?}");
        }
        assert_eq!(counted(engine, AdmissionResult::Passed), 6);
        assert_eq!(
            held(engine),
            (vec![0.0], 0),
            "no worker holds a token behind them"
        );
    }
}

fn idle(sampled: &[Instant]) -> HashMap<String, WorkerLoadResponse> {
    let report = |&at: &Instant| WorkerLoadResponse {
        sampled_at: Some(at),
        ..one_rank_load_reqs_only(0, 0.0, 0.0)
    };
    let stated = sampled.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

#[tokio::test(start_paused = true)]
async fn each_workers_load_stands_at_zero_behind_passes_a_ticket_a_refusal_and_the_reports() {
    let limit = PROMPT + 1_024;
    let document = holding(stock("cache_aware"), 1, limit_of(limit), 1);
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let start = tokio::time::Instant::now().into_std();
    publish_reports(engine, &idle(&[start, start]));
    tokio::time::advance(Duration::from_millis(1)).await;
    let place = |priority: i32, ticket: Option<Ticket>, first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(priority, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);
    let mut sent = [0.0; 2];
    let mut send = |mut placement: Placement<'static>, counts: f64| {
        placement.sent(Side::Single);
        let to = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placement.worker));
        sent[to.expect("a worker of the list")] += counts;
        placement
    };

    let first = send(place(0, None, 0).expect("a placement"), whole);
    let again = send(place(-100, None, 0).expect("room"), FLOOR);
    assert!(Arc::ptr_eq(&first.worker, &again.worker));
    let bare = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let unsized_one = engine.place(&bare).expect("room");
    let beside = |worker: &dyn Worker| worker.url() != first.worker.url();
    let tokens: Vec<_> = (1_000_000..1_000_000 + limit).collect();
    let entry = Entry(&tokens);
    let named = PlaceRequest {
        admits: Some(&beside),
        ..stating(-100, None, &members, &entry, &())
    };
    let booked = engine.place(&named).map(Placement::kept).expect("room");
    assert_eq!(held(engine), (vec![2.0 * f64::from(limit)], 2));
    let waits = place(-100, None, 2_000_000).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("no worker has room for it: {waits:?}");
    };
    let refused = place(-100, None, 3_000_000).map(|_| ());
    assert!(
        matches!(
            refused,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: ADMISSION,
                ..
            })
        ),
        "the admission holds one ticket: {refused:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    drop((booked, unsized_one));
    engine.sweep(tokio::time::Instant::now().into_std());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let turned = send(
        place(-100, Some(ticket), 2_000_000).expect("its turn"),
        whole,
    );
    assert_eq!(held(engine), (vec![sent[0] + sent[1]], 0), "the sends");
    assert_eq!(sent[0] + sent[1], 2.0 * whole + FLOOR);

    tokio::time::advance(Duration::from_secs(1)).await;
    let later = tokio::time::Instant::now().into_std();
    publish_reports(engine, &idle(&[later, start]));
    assert_eq!(held(engine), (vec![sent[1]], 0), "the second's stand");
    publish_reports(engine, &idle(&[later, later]));
    assert_eq!(held(engine), (vec![0.0], 0), "the sum at zero");
    assert_eq!(
        stood(engine),
        (vec![vec![0.0, 0.0]], 0),
        "each worker's load at zero, and no turn out"
    );
    drop((first, again, turned));
}

#[test]
fn a_form_asked_again_reads_its_first_step() {
    let ticket = Decision::Queue(Queue {
        ticket: 7,
        max_wait_micros: 1,
        trace: Trace::default(),
    });
    let (mut taken, mut asks) = (None, 0);
    let mut ask = |answer: fn(Decision) -> Step<'static>| {
        once(&mut taken, || {
            asks += 1;
            answer(ticket)
        })
    };
    assert_eq!(ask(Step::Answer), Some(ticket));
    assert_eq!(ask(|_| Step::Go), Some(ticket), "the first answer");
    assert_eq!(asks, 1, "the step was taken once");

    let mut taken = None;
    assert_eq!(once(&mut taken, || Step::Go), None);
    assert_eq!(
        once(&mut taken, || Step::Answer(ticket)),
        None,
        "as at first"
    );
}

fn pairing<'a>(
    priority: i32,
    ticket: Option<Ticket>,
    lists: PairLists<'a>,
    entry: &'a Entry<'a>,
    headers: &'a dyn HeaderRead,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(entry.0),
            entry: Some(entry),
            ..Prompt::NONE
        },
        headers,
        ..request(priority, 0, ticket, WorkerLists::Pair(lists))
    }
}

fn pair_limits_of(prefill: u32) -> Value {
    json!({
        "prefill": [{ "limit": prefill, "metrics": [{ "name": "sent.uncached_tokens" }] }],
        "decode": [{ "limit": 1_000_000, "metrics": [{ "name": "sent.uncached_tokens" }] }],
    })
}

fn pair_load_limits() -> Value {
    pair_limits_of(THREE_PARTS)
}

fn pair_presets() -> PolicySpec {
    PolicySpec::pair_presets("cache_aware", "round_robin").expect("the pair presets")
}

fn pair_sized(document: PolicySpec) -> AppliedSpec {
    validated(&holding(document, 1, pair_load_limits(), 8))
}

async fn pair_told(road: Road) {
    let Road {
        engine,
        left,
        keeps,
        cached,
    } = road;
    let sides = Sides::one_prefill();
    let prefills = Arc::clone(sides.published[0].workers());
    let place = |priority: i32, ticket: Option<Ticket>, tokens: &[u32]| {
        let entry = Entry(tokens);
        let placed = engine.place(&pairing(priority, ticket, sides.lists(), &entry, &()));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);
    let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));

    let mut first = place(0, None, &seen).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    cached(first.worker.as_ref(), &seen);
    assert_eq!(held(engine), (vec![whole, whole], 0), "a miss counts whole");

    let mut again = place(-100, None, &seen).expect("room");
    let stated = again.overlap;
    assert!(stated.of != 0 && stated.blocks == stated.of, "{stated:?}");
    assert_eq!(
        held(engine),
        (vec![whole + left, 2.0 * whole], 1),
        "its estimate on the prefills, its whole prompt on the decodes"
    );
    let booked = place(-100, None, &other).expect("room");
    let full = 2.0 * whole + left;
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 2),
        "nobody holds this one"
    );
    assert_eq!(loads(engine), [full], "the one prefill that is counted");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);

    let before = keeps(&prefills, &unseen);
    let waits = place(-100, None, &unseen).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefill stands at its limit: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(keeps(&prefills, &unseen), before, "a ticket stores nothing");
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 2),
        "and books nothing"
    );

    again.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 1),
        "the prefill's send counts its part"
    );
    again.sent(Side::Decode);
    assert_eq!(
        held(engine),
        (vec![full, 3.0 * whole], 1),
        "the decode's send counts whole"
    );

    drop(booked);
    assert_eq!(
        held(engine),
        (vec![whole + left, 3.0 * whole], 0),
        "no word takes a counted decode back"
    );
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (whole + left, 2),
        "the turn is out on both sides, and no prefill holds its part yet"
    );
    let mut turned = place(-100, Some(ticket), &unseen).expect("its turn came");
    assert_eq!(turned.overlap.blocks, 0, "nobody held its prompt");
    assert_eq!(
        (held(engine).0[0], stood(engine).1),
        (full, 0),
        "the pick ended the turn, and put on the part of its issue"
    );
    turned.sent(Side::Prefill);
    cached(turned.worker.as_ref(), &unseen);
    assert_eq!(held(engine).0[0], full, "the send counts that part");
    assert_ne!(keeps(&prefills, &unseen), before, "a placed pair is kept");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "a turn is the ticket's"
    );
}

#[tokio::test]
async fn a_pair_named_by_the_record_books_what_its_prefills_holder_leaves() {
    let engine = kept(InProcess::new(pair_sized(keyed_by_block(pair_presets()))));
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        let held = recorded_at(engine, list, tokens, Phase::Prefill);
        held.iter().sum::<u32>() as usize
    };
    pair_told(Road::storing(engine, FLOOR, stored)).await;
}

#[tokio::test]
async fn a_pair_decided_inside_a_lent_tree_books_what_its_prefills_match_leaves() {
    let (engine, tree) = lending(pair_sized(pair_presets()));
    let stored = move |_: &[Arc<dyn Worker>], tokens: &[u32]| {
        tree.match_prefix_with_counts(tokens).matched_token_count
    };
    pair_told(Road::storing(kept(engine), FLOOR, stored)).await;
}

#[tokio::test]
async fn a_pair_named_by_an_index_of_cache_events_books_what_its_prefills_holder_leaves() {
    let engine = kept(InProcess::new(pair_sized(pair_presets())));
    let (index, cached) = handing_events(engine);
    let stored = move |list: &[Arc<dyn Worker>], _: &[u32]| {
        let numbers = list
            .iter()
            .filter_map(|worker| index.worker_number(worker.url()));
        numbers.map(|number| index.worker_blocks(number)).sum()
    };
    let road = Road {
        cached,
        ..Road::storing(engine, FLOOR, stored)
    };
    pair_told(road).await;
}

#[test]
fn a_pair_whose_prefill_profile_reads_no_holder_is_sized_whole() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = kept(InProcess::new(pair_sized(presets)));
    let sides = Sides::two();
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let whole = f64::from(PROMPT);
    let place = |priority: i32| {
        let placed = engine.place(&pairing(priority, None, sides.lists(), &entry, &()));
        placed.map(Placement::kept)
    };

    let mut first = place(0).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![whole, whole], 0));
    let mut again = place(-100).expect("room");
    assert_eq!(again.overlap.of, 0, "no holding is stated");
    assert_eq!(held(engine), (vec![2.0 * whole, 2.0 * whole], 1), "whole");
    again.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![2.0 * whole, 2.0 * whole], 0), "whole");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1);
}

#[test]
fn a_pair_counts_at_its_estimate_under_count_only_as_under_enforce() {
    let presets = || keyed_by_block(pair_presets());
    let limits = || pair_limits_of(TRACED);
    let enforced = hosted(&holding(presets(), 1, limits(), 8));
    let logged = log_hosted(&logging(presets(), 1, limits(), 1.0));
    let whole = f64::from(PROMPT);
    for (engine, over) in [
        (enforced, AdmissionResult::Held),
        (logged, AdmissionResult::WouldHold),
    ] {
        let sides = Sides::one_prefill();
        let place = |priority: i32, tokens: &[u32]| {
            let entry = Entry(tokens);
            let placed = engine.place(&pairing(priority, None, sides.lists(), &entry, &()));
            placed.map(Placement::kept)
        };
        let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));
        let mut sent = Vec::new();
        for (priority, tokens) in [(0, &seen), (-100, &other), (-100, &seen)] {
            let mut pair = place(priority, tokens).expect("room");
            pair.sent(Side::Prefill);
            sent.push(pair);
        }
        assert_eq!(held(engine).0[0], 2.0 * whole + FLOOR, "{over:?}");
        assert_eq!(counted(engine, AdmissionResult::Passed), 2, "{over:?}");

        let mut fits = place(-100, &seen).expect("the prefill has room");
        assert_eq!(counted(engine, AdmissionResult::Passed), 3, "{over:?}");
        fits.sent(Side::Prefill);
        assert_eq!(held(engine).0[0], f64::from(TRACED), "{over:?}");

        let last = place(-100, &unseen).map(|_| ());
        assert_eq!(
            counted(engine, over),
            1,
            "{over:?}: the prefill has no room"
        );
        assert_eq!(counted(engine, AdmissionResult::Passed), 3, "{over:?}");
        match over {
            AdmissionResult::Held => assert!(matches!(last, Err(Unplaced::Held(_))), "{last:?}"),
            _ => assert!(last.is_ok(), "placed at once: {last:?}"),
        }
        drop((sent, fits));
    }
}

#[test]
fn the_lists_own_decision_judges_a_pair_as_the_placing_call_does_under_count_only() {
    let (seen, unseen) = (prompt(0), prompt(1_000_000));
    let whole = f64::from(PROMPT);
    for (share, limit) in [(1.0, HOSTS_PART), (0.75, 2 * PROMPT)] {
        let presets = keyed_by_block(pair_presets());
        let engine = log_hosted(&logging(presets, 1, pair_limits_of(limit), share));
        let sides = Sides::one_prefill();
        let mut sent = Vec::new();
        let mut send = |priority: i32| {
            let entry = Entry(&seen);
            let placed = engine.place(&pairing(priority, None, sides.lists(), &entry, &()));
            let mut pair = placed.map(Placement::kept).expect("the prefill has room");
            pair.sent(Side::Prefill);
            sent.push(pair);
        };
        send(0);
        send(-100);
        assert_eq!(
            loads(engine),
            [whole + FLOOR],
            "share {share}: a floor under this host's part"
        );
        let (before, passed) = (stood(engine), counted(engine, AdmissionResult::Passed));

        let lists = sides.lists();
        let decide = |tokens: &[u32]| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut request = stated();
            request.facts.phase = Phase::Prefill;
            request.facts.priority = -100;
            hashes.write_to(&mut request.facts);
            let decision = lists.decide(engine, None, Instant::now(), &mut request, None);
            assert!(decision.pick().is_some(), "share {share}: {decision:?}");
        };
        (0..3).for_each(|_| decide(&seen));
        assert_eq!(
            counted(engine, AdmissionResult::Passed),
            passed + 3,
            "share {share}: the prefill has room"
        );
        assert_eq!(
            stood(engine),
            before,
            "share {share}: nothing stays on the prefill, and no turn is out"
        );

        send(-100);
        decide(&seen);
        decide(&unseen);
        assert_eq!(
            counted(engine, AdmissionResult::WouldHold),
            2,
            "share {share}: the prefill has no room"
        );
        let passes = counted(engine, AdmissionResult::Passed);
        assert_eq!(passes, passed + 4, "share {share}: the one send more");
    }
}

#[test]
fn the_lists_own_decision_takes_no_step_for_a_sized_pair_under_enforce() {
    let presets = keyed_by_block(pair_presets());
    let engine = hosted(&holding(presets, 1, pair_load_limits(), 8));
    let sides = Sides::two();
    let lists = sides.lists();
    let tokens = prompt(0);
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let mut request = stated();
    request.facts.phase = Phase::Prefill;
    request.facts.priority = -100;
    hashes.write_to(&mut request.facts);
    let decision = lists.decide(engine, None, Instant::now(), &mut request, None);
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "nothing is booked");
    let passed = counted(engine, AdmissionResult::Passed);
    assert_eq!(passed, 0, "and nothing is counted");
}

#[test]
fn a_charged_pair_books_its_estimate_and_keeps_its_word() {
    let presets = keyed_by_block(pair_presets());
    let engine = hosted(&charging(holding(presets, 1, pair_load_limits(), 8)));
    let sides = Sides::two();
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |priority: i32| {
        let request = PlaceRequest {
            body_tokens: PROMPT,
            ..pairing(priority, None, sides.lists(), &entry, &())
        };
        engine.place(&request).map(Placement::kept).expect("room")
    };
    let whole = f64::from(PROMPT);

    let mut first = place(0);
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!((held(engine), words(engine)), ((vec![whole, whole], 0), 1));

    let mut again = place(-100);
    let sized = vec![whole + FLOOR, 2.0 * whole];
    assert_eq!(
        (held(engine), words(engine)),
        ((sized.clone(), 1), 2),
        "its estimate on the prefills, and its word"
    );
    again.sent(Side::Prefill);
    assert_eq!(
        (held(engine), words(engine)),
        ((sized, 0), 2),
        "the prefill's send ends the booking, and the word stands"
    );
    again.sent(Side::Decode);
    again.ended(Side::Prefill, good());
    assert_eq!(words(engine), 2, "the word waits for the decode's end");
    again.ended(Side::Decode, good());
    assert_eq!(words(engine), 1, "the decode's end takes the word");
}

fn pair_under_sessions(kept: RulePlaced) -> PolicySpec {
    let mut document = pair_presets();
    let manual = stock("manual");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("the stock rule");
    (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
    rule.rule_placed = kept;
    document.set_rule(0, Some(rule));
    document
}

#[tokio::test]
async fn a_ticketed_pair_of_a_pinned_key_renews_no_pin() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let document = pair_under_sessions(rule_placed);
        let document = holding(document, 1, pair_limits_of(PROMPT), 8);
        let engine = kept(InProcess::new(validated(&document)));
        let sides = Sides::two();
        let talks = [(MANUAL_SESSION_HEADER, "talk-1")];
        let place =
            |priority: i32, headers: &dyn HeaderRead, ticket: Option<Ticket>, first: u32| {
                let tokens = prompt(first);
                let entry = Entry(&tokens);
                let lists = sides.lists();
                let placed = engine.place(&pairing(priority, ticket, lists, &entry, headers));
                placed.map(Placement::kept)
            };
        // Measured as of one instant behind every decision of this case, so a later read shortens
        // the idle time.
        let from = engine
            .clock
            .micros(Instant::now() + Duration::from_secs(60));
        let idle = || {
            [Phase::Prefill, Phase::Decode].map(|phase| {
                let key = RequestFacts {
                    model: MODEL,
                    phase,
                    session_key: Identity::plain("talk-1"),
                    ..RequestFacts::default()
                };
                let document = engine.in_force();
                let sessions = document.spec.engine().sessions();
                let told = sessions.pins_and_idle_at(key.session(), from);
                told.expect("the side's pin").1
            })
        };

        let mut first = place(0, &talks, None, 0).expect("a placement");
        first.sent(Side::Prefill);
        first.sent(Side::Decode);
        let made = idle();
        let beside = |worker: &dyn Worker| worker.url() != first.worker.url();
        let tokens = prompt(1_000_000);
        let entry = Entry(&tokens);
        let named = PlaceRequest {
            admits: Some(&beside),
            ..pairing(-100, None, sides.lists(), &entry, &())
        };
        let other = engine.place(&named).map(Placement::kept);
        let mut other = other.expect("the other prefill has room");
        other.sent(Side::Prefill);
        let whole = f64::from(PROMPT);
        assert_eq!(loads(engine), [whole, whole], "{rule_placed:?}");
        thread::sleep(Duration::from_millis(2));

        let waits = place(-100, &talks, None, 0).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("{rule_placed:?}: no prefill has room: {waits:?}");
        };
        assert_eq!(counted(engine, AdmissionResult::Held), 1);
        assert_eq!(idle(), made, "{rule_placed:?}: no pin is renewed");

        drop(other);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let turned = place(-100, &talks, Some(ticket), 0).expect("its turn came");
        assert!(Arc::ptr_eq(&turned.worker, &first.worker), "the pin");
        let renewed = idle();
        assert!(
            renewed[0] < made[0] && renewed[1] < made[1],
            "{rule_placed:?}: followed and renewed: {renewed:?} of {made:?}"
        );
    }
}

#[test]
fn a_pair_that_its_step_answers_counts_no_word_of_a_sides_shadow() {
    let mut document = keyed_by_block(pair_presets());
    let shadow = stock("round_robin").profiles.into_values().next();
    let shadow = shadow.expect("the preset's profile");
    document.profiles.insert("prefill-next".to_owned(), shadow);
    let named = BTreeMap::from([("prefill".to_owned(), "prefill-next".to_owned())]);
    document.bindings[0].shadow = Some(ShadowSpec::Sides(named));
    let engine = hosted(&holding(document, 1, pair_load_limits(), 1));
    let sides = Sides::one_prefill();
    let place = |first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&pairing(-100, None, sides.lists(), &entry, &()));
        placed.map(Placement::kept)
    };
    let said = || {
        let mut said = 0;
        let _ = engine.shadow_counts(|count| said += count.count);
        said
    };
    let whole = f64::from(PROMPT);

    let passed = [0, 1_000_000, 2_000_000].map(place);
    assert!(passed.iter().all(Result::is_ok), "{passed:?}");
    assert_eq!(said(), 3, "one word a pair that its profiles decided");
    let waits = place(3_000_000).map(|_| ());
    assert!(matches!(waits, Err(Unplaced::Held(_))), "{waits:?}");
    let refused = place(4_000_000).map(|_| ());
    assert!(
        matches!(
            refused,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: ADMISSION,
                ..
            })
        ),
        "the admission holds one ticket: {refused:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    assert_eq!(said(), 3, "neither is a profile's decision");
    assert_eq!(held(engine), (vec![3.0 * whole, 3.0 * whole], 3));
    drop(passed);
    assert_eq!(
        held(engine),
        (vec![0.0, 3.0 * whole], 0),
        "the prefill's load at zero, and no word takes a counted decode back"
    );
}

#[derive(Debug)]
struct Shut;

impl PairAdmission for Shut {
    fn has_capacity(&self, _: usize) -> bool {
        false
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

#[test]
fn a_pairs_decision_that_unwinds_or_places_nowhere_leaves_no_part_booked() {
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let sides = Sides::two();
    let held_at_one = || holding(pair_presets(), 1, pair_limits_of(PROMPT), 8);
    let engine = panicking(held_at_one());
    for _ in 0..6 {
        let placed = engine.place(&pairing(-100, None, sides.lists(), &entry, &()));
        let faulted = placed.map(|_| ());
        assert!(faulted.is_err(), "its picker panics: {faulted:?}");
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "behind six panics");

    let engine = kept(InProcess::new(validated(&held_at_one())));
    for _ in 0..6 {
        let lists = PairLists {
            admission: &Shut,
            ..sides.lists()
        };
        let placed = engine.place(&pairing(-100, None, lists, &entry, &()));
        let nowhere = placed.map(|_| ());
        assert!(nowhere.is_err(), "no prefill is admitted: {nowhere:?}");
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "behind six empty picks");
}

#[test]
fn a_cached_prefill_completed_after_decode_again_releases_only_its_uncached_remainder() {
    let mut document = keyed_by_block(pair_presets());
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&holding(document, 1, pair_limits_of(2 * PROMPT), 8));
    let sides = Sides::one_prefill();
    let whole = f64::from(PROMPT);
    let half_tokens = f64::from(PROMPT / 2);
    let seen = prompt(0);
    let mut half = seen[..PROMPT as usize / 2].to_vec();
    half.extend(500_000..500_000 + PROMPT / 2);
    let mut half_b = seen[..PROMPT as usize / 2].to_vec();
    half_b.extend(600_000..600_000 + PROMPT / 2);
    let unseen = prompt(1_000_000);
    let extra = prompt(2_000_000);
    let blocked_prompt = prompt(3_000_000);
    let place = |priority: i32, tokens: &[u32]| {
        let entry = Entry(tokens);
        let mut req = pairing(priority, None, sides.lists(), &entry, &());
        req.decode_again = true;
        engine.place(&req).map(Placement::kept)
    };
    fn again_req<'a>(sides: &'a Sides, entry: &'a Entry<'a>) -> PlaceRequest<'a> {
        let mut req = pairing(-100, None, sides.lists(), entry, &());
        req.decode_again = true;
        req
    }

    let mut warm = place(0, &seen).expect("warmup placement");
    warm.sent(Side::Prefill);
    warm.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    drop(warm);
    engine.sweep(Instant::now());
    assert_eq!(loads(engine), [0.0], "warmup drained");

    let mut cached = place(-100, &seen).expect("cached pair fits");
    assert!(
        cached.overlap.of != 0 && cached.overlap.blocks == cached.overlap.of,
        "full prefix hit: {:?}",
        cached.overlap
    );
    cached.sent(Side::Prefill);
    let mut live = place(-100, &unseen).expect("live request fits");
    live.sent(Side::Prefill);
    assert_eq!(loads(engine), [FLOOR + whole]);

    let seen_entry = Entry(&seen);
    assert_eq!(cached.decode_again(&again_req(&sides, &seen_entry)), Ok(()));
    cached.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    engine.sweep(Instant::now());
    assert_eq!(
        loads(engine),
        [whole],
        "cached prefill completion after decode_again releases only its uncached remainder"
    );
    cached.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    drop(cached);

    let partial = place(-100, &half).expect("half-cached pair fits");
    assert!(
        partial.overlap.of != 0 && partial.overlap.blocks * 2 == partial.overlap.of,
        "half prefix hit: {:?}",
        partial.overlap
    );
    let (mut prefill_side, decode_side) = partial.sides();
    let mut decode_side = decode_side.expect("pair has decode side");
    prefill_side.sent();
    assert_eq!(loads(engine), [whole + half_tokens]);
    prefill_side
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(prefill_side);
    let half_entry = Entry(&half);
    assert!(decode_side
        .decode_again(&again_req(&sides, &half_entry))
        .is_ok());
    engine.sweep(Instant::now());
    assert_eq!(
        loads(engine),
        [whole],
        "split-side deferred prefill completion after decode_again releases only the 2,048 uncached tokens"
    );
    drop(decode_side);

    let half_b_entry = Entry(&half_b);
    let mut dropped = place(-100, &half_b).expect("dropped pair fits");
    dropped.sent(Side::Prefill);
    assert_eq!(loads(engine), [whole + half_tokens]);
    assert_eq!(
        dropped.decode_again(&again_req(&sides, &half_b_entry)),
        Ok(())
    );
    drop(dropped);
    engine.sweep(Instant::now());
    assert_eq!(
        loads(engine),
        [whole],
        "dropped cached prefill after decode_again releases only its uncached remainder"
    );

    let mut second_live = place(-100, &extra).expect("second live request fits");
    second_live.sent(Side::Prefill);
    assert_eq!(loads(engine), [2.0 * whole]);
    let waits = place(-100, &blocked_prompt).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("load limit must stay closed while live requests hold uncached tokens: {waits:?}");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);

    live.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    second_live.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    drop((live, second_live));
    engine.sweep(Instant::now());
    assert_eq!(loads(engine), [0.0]);
}

fn alternate_pair(
    engine: &'static InProcess,
    sides: &Sides,
    tokens: &[u32],
    later: bool,
) -> Placement<'static> {
    let now = Instant::now();
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut asks = Asks::of(stated(), None);
    asks.members = WorkerLists::Pair(sides.lists());
    asks.key = Some(tokens);
    asks.request.facts.phase = Phase::Prefill;
    asks.request.facts.priority = -100;
    asks.request.facts.prompt_tokens = PROMPT;
    hashes.write_to(&mut asks.request.facts);
    asks.request.constraints.decode_later = later;
    let (decided, chosen) = engine
        .decide_at(&asks, || now)
        .expect("a pair decision")
        .whole()
        .expect("a whole pair decision");
    let pick = decided.decision.pick().expect("a pair pick");
    assert!(
        pick.targets.as_slice().len() >= 2,
        "need at least two pair targets: {}",
        pick.targets.as_slice().len()
    );
    assert!(
        pick.overlap().of != 0 && pick.overlap().blocks == pick.overlap().of,
        "full prefix hit expected: {:?}",
        pick.overlap()
    );
    let target = pick.targets.as_slice()[1];
    let pair = target.pair.expect("a pair target");
    let prefill = Arc::clone(&sides.published[0].workers()[target.position as usize]);
    let decode = Arc::clone(&sides.published[1].workers()[pair.decode_position as usize]);
    Placement::taken(
        engine.loaded(),
        &decided,
        chosen,
        now,
        1,
        prefill,
        Some(decode),
        |_| Default::default(),
        |_| {},
    )
    .expect("an alternate-target placement")
}

fn warmed() -> (&'static InProcess, Sides, Vec<u32>) {
    let mut document = keyed_by_block(pair_presets());
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&holding(document, 1, pair_limits_of(2 * PROMPT), 8));
    let sides = Sides::one_prefill();
    let seen = prompt(0);
    let entry = Entry(&seen);
    let mut warm = engine
        .place(&pairing(0, None, sides.lists(), &entry, &()))
        .map(Placement::kept)
        .expect("warmup placement");
    warm.sent(Side::Prefill);
    warm.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    drop(warm);
    engine.sweep(Instant::now());
    assert_eq!(loads(engine), [0.0], "warmup drained");
    (engine, sides, seen)
}

#[test]
fn an_alternate_target_cached_prefill_releases_its_full_charge_without_decode_again() {
    let (engine, sides, seen) = warmed();
    let whole = f64::from(PROMPT);

    for later in [false, true] {
        let mut completed = alternate_pair(engine, &sides, &seen, later);
        assert_eq!(
            completed
                .lease_mut()
                .and_then(|guard| guard.lease())
                .map(|leased| leased.lease.target_index),
            Some(0),
            "later={later}: held lease starts at index 0 before dispatch"
        );
        completed.sent(Side::Prefill);
        assert_eq!(
            loads(engine),
            [whole],
            "later={later}: alternate-target dispatch charges full prompt"
        );
        if !later {
            let moved = completed
                .lease_mut()
                .expect("a held guard")
                .take_decode(0)
                .is_some();
            assert!(moved, "decode moves to target 0");
            completed.sent(Side::Decode);
        }
        completed.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        engine.sweep(Instant::now());
        assert_eq!(
            loads(engine),
            [0.0],
            "later={later}: completion releases full charged prompt with zero phantom tokens"
        );
        drop(completed);

        let mut cancelled = alternate_pair(engine, &sides, &seen, later);
        cancelled.sent(Side::Prefill);
        assert_eq!(loads(engine), [whole]);
        drop(cancelled);
        engine.sweep(Instant::now());
        assert_eq!(
            loads(engine),
            [0.0],
            "later={later}: drop releases full charged prompt with zero phantom tokens"
        );
    }
}

#[test]
fn an_alternate_target_cached_prefill_releases_its_full_charge_after_failed_decode_again() {
    let (engine, sides, seen) = warmed();
    let whole = f64::from(PROMPT);
    let entry = Entry(&seen);

    let again_req = || {
        let mut req = pairing(-100, None, sides.lists(), &entry, &());
        req.decode_again = true;
        req
    };
    let set_decodes = |status: WorkerStatus| {
        for worker in sides.published[1].workers().iter() {
            worker.set_status(status);
        }
    };

    for complete in [true, false] {
        let mut shed_case = alternate_pair(engine, &sides, &seen, true);
        shed_case.sent(Side::Prefill);
        assert_eq!(loads(engine), [whole]);
        set_decodes(WorkerStatus::NotReady);
        let shed = shed_case.decode_again(&again_req());
        set_decodes(WorkerStatus::Ready);
        assert!(
            matches!(shed, Err(Unplaced::Shed { .. })),
            "complete={complete}: expected shed decode_again, got {shed:?}"
        );
        assert!(shed_case.decode_chosen());
        if complete {
            shed_case.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        }
        drop(shed_case);
        engine.sweep(Instant::now());
        assert_eq!(
            loads(engine),
            [0.0],
            "complete={complete}: shed decode_again leaves zero phantom tokens"
        );

        let mut rolled_back = alternate_pair(engine, &sides, &seen, true);
        rolled_back.sent(Side::Prefill);
        assert_eq!(loads(engine), [whole]);
        let reject_all = |_: &dyn Worker| false;
        let rollback_req = PlaceRequest {
            admits: Some(&reject_all),
            ..again_req()
        };
        let rolled = rolled_back.decode_again(&rollback_req);
        assert!(
            matches!(rolled, Err(Unplaced::NoWorkers)),
            "complete={complete}: expected rolled-back decode_again, got {rolled:?}"
        );
        assert!(rolled_back.decode_chosen());
        if complete {
            rolled_back.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        }
        drop(rolled_back);
        engine.sweep(Instant::now());
        assert_eq!(
            loads(engine),
            [0.0],
            "complete={complete}: rolled-back decode_again leaves zero phantom tokens"
        );
    }
}

#[test]
fn an_alternate_target_cached_prefill_releases_its_full_charge_after_decode_again_succeeds() {
    let (engine, sides, seen) = warmed();
    let whole = f64::from(PROMPT);
    let entry = Entry(&seen);
    let mut req = pairing(-100, None, sides.lists(), &entry, &());
    req.decode_again = true;

    let mut succeeded = alternate_pair(engine, &sides, &seen, true);
    succeeded.sent(Side::Prefill);
    assert_eq!(loads(engine), [whole]);
    assert_eq!(succeeded.decode_again(&req), Ok(()));
    assert_eq!(
        succeeded
            .lease_mut()
            .and_then(|guard| guard.lease())
            .map(|leased| leased.lease.target_index),
        Some(1),
        "successful decode_again preserves prefill target_index"
    );
    succeeded.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    drop(succeeded);
    engine.sweep(Instant::now());
    assert_eq!(
        loads(engine),
        [0.0],
        "successful decode_again leaves zero phantom tokens"
    );
}
