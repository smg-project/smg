//! The cases of an admission's load limit that reads the tokens left to
//! prefill (`sent.uncached_tokens`), in a host's own process. A send counts
//! on such a load limit at its prompt's tokens less what its worker holds
//! of them, never under the floor of the count that the term reads. A held
//! request books its estimate of that number: its prompt's tokens less what
//! the deepest holder its decision is named holds. A request of text alone
//! is sized by its text's bytes, four a token, at both ends. The step is
//! taken inside the decision's naming, so a request that takes a ticket
//! leaves its ticket and its count, and nothing else.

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
                handed_whole_of, hashed_document, keyed_by_block, lending, lending_map_of,
                lending_text, recorded, recorded_at, under_sessions, Words,
            },
            task::tests::{monitor, settle, spawned},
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

/// A prompt's tokens in these cases: 256 blocks, as many as a request
/// carries hashes for.
const PROMPT: u32 = 4_096;

/// What a send counts on the load limit where its worker holds its prompt
/// whole: the floor of the count that the term reads, the mean prefill that
/// the profile's load stage states by default.
const FLOOR: f64 = 1_024.0;

/// One load limit of the tokens left to prefill over two workers of 6,144 each:
/// its ceiling is three whole prompts.
fn load_limits() -> Value {
    json!([{ "used": { "sent.uncached_tokens": 1 }, "capacity_per_worker": 6144 }])
}

/// A prompt of [`PROMPT`] tokens from `first` on: two that start 4,096
/// apart share no token.
fn prompt(first: u32) -> Vec<u32> {
    (first..first + PROMPT).collect()
}

/// A caller's entry for its prompt in a tree or a placement map it lends:
/// the prompt's token ids under no cache partition.
struct Entry<'a>(&'a [u32]);

impl PromptEntry for Entry<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
    }
}

/// One request of the band `priority` over `members` for the prompt
/// `entry` names, with the ticket it waited on and its `headers`.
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

/// `engine` as its host holds it: for the life of the process.
fn kept(engine: InProcess) -> &'static InProcess {
    Box::leak(Box::new(engine))
}

/// What a road keeps of where prompts went, over a list and for a prompt:
/// a number that a write moves.
type Keeps = Box<dyn Fn(&[Arc<dyn Worker>], &[u32]) -> usize>;

/// The cache events of a worker that was sent a prompt, where a road reads
/// an index of them.
type Cached = Box<dyn Fn(&dyn Worker, &[u32])>;

/// One road by which a decision is named who holds its prompt, as the
/// story of these cases reads it ([`told`]).
struct Road {
    engine: &'static InProcess,
    /// What a send counts where it goes to the worker that the road names
    /// as the holder of its prompt.
    left: f64,
    keeps: Keeps,
    cached: Cached,
}

impl Road {
    /// A road whose own decisions store where a prompt went: no worker's
    /// event is read.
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

/// The story each road is held to, over two workers and a load limit of three
/// whole prompts.
///
/// A send of a prompt nobody holds counts whole. A held request of that
/// prompt then books its estimate, `left` on this road, and one of a
/// prompt nobody holds books its whole prompt. The next request of a held
/// band has no room. It takes a ticket and is counted, and the road keeps
/// nothing of it: its step answered inside its decision's naming, ahead of
/// every stage, and a decision with no pick stores nothing.
///
/// The request that booked its estimate goes to the holder, so its send
/// counts what it booked. Room opens where a booked request is given up:
/// the turn books the part the ticket was issued for. The request is named
/// again at its turn, and its pick states that nobody held its prompt: a
/// ticket that had stored the prompt would be its holder. Its send counts
/// whole, and the road keeps the prompt from then on.
async fn told(road: Road) {
    let Road {
        engine,
        left,
        keeps,
        cached,
    } = road;
    let list = pool(2);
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
    assert!(Arc::ptr_eq(&again.worker, &first.worker), "its holder");
    assert_eq!(held(engine), (vec![whole + left], 1), "its estimate");
    let booked = place(-100, None, &other).expect("room");
    let full = 2.0 * whole + left;
    assert_eq!(held(engine), (vec![full], 2), "nobody holds this one");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);

    let before = keeps(&list, &unseen);
    let waits = place(-100, None, &unseen).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit has no room for it: {waits:?}");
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
    assert_eq!(held(engine).0, [full], "the turn books the ticket's part");
    let mut turned = place(-100, Some(ticket), &unseen).expect("its turn came");
    assert_eq!(turned.overlap.blocks, 0, "nobody held its prompt");
    assert_eq!(held(engine), (vec![full], 1));
    turned.sent(Side::Single);
    cached(turned.worker.as_ref(), &unseen);
    assert_eq!(held(engine), (vec![full], 0), "a miss counts whole");
    assert_ne!(keeps(&list, &unseen), before, "a placed request is kept");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "a turn is the ticket's"
    );
}

/// The document of a preset whose first binding names the admission of
/// these cases ([`load_limits`]), as a host that holds requests validates it.
fn sized(document: PolicySpec) -> AppliedSpec {
    validated(&holding(document, 1, load_limits(), 8))
}

/// Inside the match of a token tree its host lends, a held request is
/// sized by the match: the tree holds the whole prompt for its worker, so
/// the request books the floor. A ticketed request leaves the tree as it
/// stood but for the mark of use that every match leaves on its path.
#[tokio::test]
async fn a_request_decided_inside_a_lent_tree_books_what_its_match_leaves() {
    let (engine, tree) = lending(sized(stock("cache_aware")));
    let stored = move |_: &[Arc<dyn Worker>], tokens: &[u32]| {
        tree.match_prefix_with_counts(tokens).matched_token_count
    };
    told(Road::storing(kept(engine), FLOOR, stored)).await;
}

/// Inside a placement map its host lends under a hash index, a held
/// request is sized by its deepest head: the map's heads end at 64 and 256
/// tokens, so the request books its prompt less 256 tokens. A ticketed
/// request leaves the map as it stood.
#[tokio::test]
async fn a_request_decided_inside_a_lent_map_books_what_its_head_leaves() {
    let (engine, map) = lending_map_of(sized(hashed_document(None)));
    let stored = move |_: &[Arc<dyn Worker>], _: &[u32]| map.len();
    let left = f64::from(PROMPT - 256);
    told(Road::storing(kept(engine), left, stored)).await;
}

/// Under a hash index with a boundary at every block, where no map is
/// lent, a held request is sized by the engine's record of sent prefixes:
/// the record holds the whole prompt for its worker, so the request books
/// the floor. A ticketed request leaves no entry in the record.
#[tokio::test]
async fn a_request_named_by_the_record_books_what_its_holder_leaves() {
    let engine = kept(InProcess::new(sized(keyed_by_block(stock("cache_aware")))));
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        recorded(engine, list, tokens).iter().sum::<u32>() as usize
    };
    told(Road::storing(engine, FLOOR, stored)).await;
}

/// A profile that is handed its column whole is sized by the column's
/// deepest entry: the record holds the whole prompt for its worker, so
/// the request books the floor. A ticketed request leaves no entry in the
/// record.
#[tokio::test]
async fn a_request_handed_its_column_books_what_its_deepest_entry_leaves() {
    let engine = kept(InProcess::new(sized(handed_whole_of(stock("cache_aware")))));
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        recorded(engine, list, tokens).iter().sum::<u32>() as usize
    };
    told(Road::storing(engine, FLOOR, stored)).await;
}

/// A host that hands its index of cache events and lends no tree.
struct Hands(Arc<ChainIndex>);

impl CacheIndexes for Hands {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

/// `engine` under a host that hands its index of cache events and lends no
/// tree ([`Hands`]): that index, and the events of a worker that was sent a
/// prompt, which store the prompt whole for it.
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

/// Under an index of cache events a held request is sized by the index's
/// rows: once its worker's events store the prompt whole, the request
/// books the floor. The engine writes no index, so what a ticketed request
/// could leave is its count alone: the index holds what the workers'
/// events stored, and the record of sent prefixes holds nothing.
#[tokio::test]
async fn a_request_named_by_an_index_of_cache_events_books_what_its_holder_leaves() {
    let engine = kept(InProcess::new(sized(stock("cache_aware"))));
    let (index, cached) = handing_events(engine);
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        let numbers = list
            .iter()
            .filter_map(|worker| index.worker_number(worker.url()));
        let events: usize = numbers.map(|number| index.worker_blocks(number)).sum();
        assert_eq!(recorded(engine, list, tokens), [0, 0], "no record");
        events
    };
    let road = Road {
        cached,
        ..Road::storing(engine, FLOOR, stored)
    };
    told(road).await;
}

/// A request of a pinned key that takes a ticket renews no pin: its key's
/// entry in the session table stands as its last send left it, under
/// either word of the rule. The step answers ahead of the read that
/// follows a pin, since no key's rows answer ahead of a step. At its turn
/// the request follows its pin, and that read renews it.
#[tokio::test]
async fn a_ticketed_request_of_a_pinned_key_renews_no_pin() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let engine = kept(InProcess::new(sized(under_sessions(rule_placed))));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let talks = [(MANUAL_SESSION_HEADER, "talk-1")];
        let place =
            |priority: i32, headers: &dyn HeaderRead, ticket: Option<Ticket>, first: u32| {
                let tokens = prompt(first);
                let entry = Entry(&tokens);
                let placed = engine.place(&stating(priority, ticket, &members, &entry, headers));
                placed.map(Placement::kept)
            };
        let key = RequestFacts {
            model: MODEL,
            session_key: Identity::plain("talk-1"),
            ..RequestFacts::default()
        };
        // How long ago a decision last read the key, as of one instant
        // behind every decision of this case: a later read shortens it.
        let from = engine
            .clock
            .micros(Instant::now() + Duration::from_secs(60));
        let idle = || {
            let document = engine.in_force();
            let sessions = document.spec.engine().sessions();
            let told = sessions.told_at(key.session(), from);
            told.expect("the key's pin").1
        };

        // The key's first request is its profile's, and its dispatch
        // makes the pin. Two held requests of no key then fill the load limit.
        let mut first = place(0, &talks, None, 0).expect("a placement");
        first.sent(Side::Single);
        let made = idle();
        let booked = [1_000_000, 2_000_000].map(|other| place(-100, &(), None, other));
        assert_eq!(held(engine).1, 2, "{rule_placed:?}: {booked:?}");
        thread::sleep(Duration::from_millis(2));

        let waits = place(-100, &talks, None, 0).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("{rule_placed:?}: the load limit is full: {waits:?}");
        };
        assert_eq!(counted(engine, AdmissionResult::Held), 1);
        assert_eq!(idle(), made, "{rule_placed:?}: no pin is renewed");

        drop(booked);
        engine.sweep(Instant::now());
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let mut turned = place(-100, &talks, Some(ticket), 0).expect("its turn came");
        assert!(Arc::ptr_eq(&turned.worker, &first.worker), "the pin");
        assert!(idle() < made, "{rule_placed:?}: followed and renewed");

        // Its send counts whole under either word: a pick the rule keeps
        // from the profile states no holding, and here no road names one.
        // The upkeep's pass reads each send in its own count, once.
        turned.sent(Side::Single);
        let sends = 2.0 * f64::from(PROMPT);
        assert_eq!(held(engine), (vec![sends], 0), "{rule_placed:?}");
        engine.sweep(Instant::now());
        assert_eq!(held(engine), (vec![sends], 0), "{rule_placed:?}: once");
    }
}

/// One request of the band `priority` under the session key `talk-1`, for
/// the prompt `tokens`, found again by `id` among the decisions its engine
/// keeps.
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

/// The pick `engine` kept of the request `id`: its session verdict, and
/// whether a pass over its list ran for it.
fn kept_pick(engine: &InProcess, id: &str) -> (SessionVerdict, bool) {
    let record = engine.explained(id.as_bytes());
    let pick = *record
        .expect("the decision is kept")
        .decision
        .pick()
        .expect("a pick");
    (pick.session_verdict, !pick.trace.drew_first())
}

/// A request of a pinned key whose step passes is answered by the rows its
/// key names: its pin, by its one worker's record, with no pass over its
/// list, under either word of the rule. The step stands first, inside the
/// decision's naming: the tree that its host lends holds the key's prompt
/// whole for its worker, so the request books the floor. The pick is
/// handed on as a pin's that the whole pass follows. Under `told` it
/// states what its worker holds, and its send counts the floor. Under
/// `untold` it states nothing, and its send counts whole.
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

        // The key's first request is its profile's: its dispatch makes the
        // pin, and the tree holds its prompt for its worker from here on.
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
        let sent = if told { FLOOR } else { whole };
        assert_eq!(held(engine), (vec![whole + sent], 0), "{rule_placed:?}");
        assert_eq!(
            kept_pick(engine, "again"),
            (SessionVerdict::Pinned, false),
            "{rule_placed:?}: no pass over the list ran"
        );
    }
}

/// `document` with its first binding's profile turned to one that reads no
/// holder: the fewest requests in flight among the workers that its filters
/// keep, by a pass over the list.
fn reading_no_holder(mut document: PolicySpec) -> PolicySpec {
    let plain = json!({
        "filter": ["healthy", "not-overloaded", "not-tried"],
        "score": ["least-requests"],
        "pick": "best",
    });
    let plain = serde_json::from_value(plain).expect("a well-formed profile");
    document.profiles.clear();
    document.profiles.insert("plain".to_owned(), plain);
    document.bindings[0].profile = Some("plain".to_owned());
    document
}

/// Where no profile of the phase reads holders a decision has no naming,
/// and its step is taken at the whole prompt. A request of a pinned key
/// whose step passes follows its pin there too, by its one worker's
/// record: the pin's worker holds a request in flight, and the profile's
/// own pass would send to the idle one.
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

/// `document` with its first binding kept for the prompts of these cases
/// and turned to a profile that reads no holder ([`reading_no_holder`]),
/// and every shorter prompt under the binding as it stood, whose profile
/// reads who holds a prompt. The model's requests are then named their
/// holders by the request, and a request of the first binding is named
/// none.
fn beside_a_reader(document: PolicySpec) -> PolicySpec {
    let (short, profiles) = (document.bindings[0].clone(), document.profiles.clone());
    let mut document = reading_no_holder(document);
    document.profiles.extend(profiles);
    let bound = serde_json::from_value(json!({ "min": PROMPT }));
    document.bindings[0].matcher.prompt_tokens = Some(bound.expect("a well-formed bound"));
    document.bindings.push(short);
    document
}

/// A request that is named no holder leaves no entry of its prompt, by a
/// pin followed behind its step as by the whole pass: its profile reads no
/// holder, beside a profile of its model that reads them. No lookup is
/// asked for such a request, and the pin is returned as it stands. The
/// tree that its host lends so holds nothing of the prompt behind either
/// request, and each send counts whole. The model's other profile then
/// finds no holder of the prompt, and its own pick is the tree's first
/// entry.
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

        // One token short, the prompt is the other binding's: its profile
        // reads holders, is named none, and its pick is kept.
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

/// The same request of a band that is not held takes no step, and its
/// key's rows answer ahead. Nothing is kept of its prompt there either: an
/// answer made ahead for a request that is named no holder is returned as
/// it stands, as its whole pass's pick is. That holds on each road that
/// keeps where a prompt went: a tree or a placement map that its host
/// lends, and the engine's own record of sent prefixes. Each is read for
/// all but the prompt's last token, a prompt of the model's other profile.
/// It holds nothing behind the key's first request or behind the one that
/// follows its pin, and that profile is named no holder.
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

            // One token short, the prompt is the other binding's: its
            // profile reads holders, and is named none.
            let entry = Entry(short);
            let other = engine.place(&stating(0, None, &members, &entry, &()));
            let mut other = other.expect("a placement").kept();
            assert_eq!(other.profile, "cache_aware", "the binding as it stood");
            assert_eq!(other.overlap.blocks, 0, "{told}: no holder");
            // Each road reads what it keeps: its own pick is kept.
            other.sent(Side::Single);
            assert_ne!(keeps(&list[..], short), 0, "{told}: its own pick is kept");
        }
    }
}

/// A request that its ring's walk places ahead is such a request too, where
/// its ring profile reads no holder beside a profile of its model that
/// reads them. A host that keys a request by its own binding takes that
/// document: the ring's binding states the routing key. The walk's answer
/// is returned as it stands, as the whole pass's pick is for the same
/// request lent no ring: the tree that its host lends holds nothing of the
/// prompt behind either send, and the model's other profile is named no
/// holder of it.
#[test]
fn a_ring_walked_request_named_no_holder_leaves_no_entry_of_its_prompt() {
    let reader = stock("cache_aware");
    let mut document = stock("consistent_hashing");
    document.explain.sample = 1;
    document.profiles.extend(reader.profiles);
    let bound = serde_json::from_value(json!({ "min": PROMPT }));
    document.bindings[0].matcher.prompt_tokens = Some(bound.expect("a well-formed bound"));
    // Beside a match by a fact of the request the key is read off headers:
    // the preset's target source is not in this build there.
    let key = document.bindings[0].routing_key.as_mut();
    key.expect("the preset's key")
        .sources
        .retain(|source| !source.target);
    document.bindings.extend(reader.bindings);
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .keying_by_binding();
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

    // Lent no ring, the request is the whole pass's.
    let mut passed = place("passed", false);
    assert_eq!(passed.profile, "consistent_hashing", "the first binding");
    assert!(kept_pick(engine, "passed").1, "a pass over the list");
    passed.sent(Side::Single);
    assert_eq!(stored(), 0, "its pass keeps nothing");

    // Lent its ring, the walk answers ahead.
    let mut walked = place("walked", true);
    assert!(!kept_pick(engine, "walked").1, "ahead, the walk answers");
    assert_eq!(walked.overlap.of, 0, "its placement states no share");
    walked.sent(Side::Single);
    assert_eq!(stored(), 0, "no entry");

    // One token short, the prompt is the other binding's: its profile
    // reads holders, and is named none.
    let entry = Entry(short);
    let other = engine.place(&stating(0, None, &members, &entry, &()));
    let mut other = other.expect("a placement").kept();
    assert_eq!(other.profile, "cache_aware", "the binding as it stood");
    assert_eq!(other.overlap.blocks, 0, "no holder");
    // The tree reads what it keeps: its own pick is kept.
    other.sent(Side::Single);
    assert_ne!(stored(), 0, "its own pick is kept");
}

/// A request that states a place on the ring its caller lends is answered
/// behind its step by its ring's walk, as a pinned key's request is by its
/// pin: the profile's one scorer places it, and no pass over its list runs.
/// The walk hands out the worker that it hands out ahead of a decision with
/// no step: the one that the lent ring reaches first from the key's place.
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

/// A host's own maker reaches the form behind a step too, and may hand its
/// decision a column of its own. For a request that carries one the key's
/// rows answer nothing, behind a step as ahead of one: the whole decision
/// reads the column. So a pinned key's request whose maker hands a column
/// of another length than its list is refused there, inside the lookup
/// that names holders, where the same request with no column follows its
/// pin.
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
    // The key's first request is of a band the admission does not hold: its
    // dispatch makes the pin.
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

/// A canary's request of a pinned key is the canary's form's to decide,
/// behind a step as ahead of one: the rows that a key names would say the
/// word of the binding's own profile. The canary takes every request of
/// this binding, so the key's request whose step passes is decided under
/// the canary's profile, by a pass that follows the pin itself.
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

/// A ticket keeps the part it was issued for, whoever holds its prompt at
/// its turn. The request takes its ticket while nobody holds its prompt,
/// so its part is the whole prompt. A send of that prompt then stores it:
/// at its turn the request's own estimate would be the floor. The turn
/// books the ticket's part all the same, and that part is what ends at
/// the request's send, which counts what its holder leaves.
#[tokio::test]
async fn a_ticket_keeps_the_part_it_was_issued_for() {
    let (engine, _tree) = lending(sized(stock("cache_aware")));
    let engine = kept(engine);
    let list = pool(2);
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
        panic!("the load limit is full: {waits:?}");
    };

    // A send of the same prompt, of a band that is not held: its worker
    // holds the prompt from here on.
    let mut sent = place(0, None, 0).expect("a placement");
    sent.sent(Side::Single);
    assert_eq!(held(engine), (vec![4.0 * whole], 3), "a miss");
    drop(booked);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [2.0 * whole], "the part of its issue");

    let mut turned = place(-100, Some(ticket), 0).expect("its turn came");
    assert!(Arc::ptr_eq(&turned.worker, &sent.worker), "its holder");
    assert_eq!(turned.overlap.blocks, turned.overlap.of, "held whole");
    assert_eq!(held(engine), (vec![2.0 * whole], 1), "booked as issued");
    turned.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![whole + FLOOR], 0),
        "the booking ended whole, and the send counts what is left"
    );
}

/// A queue's own ceiling holds over a load limit of the tokens left to
/// prefill as over any other. A request of the queue's band whose part
/// does not fit under that ceiling takes a ticket, and a request of a band
/// over the queue books into the room over it. The ticket's turn books
/// the part of its issue under that ceiling, and every booking ends whole:
/// nothing stands booked behind the last request.
#[tokio::test]
async fn a_queues_own_ceiling_holds_a_band_at_its_part_of_the_tokens_left_to_prefill() {
    // Three whole prompts fill the load limit. The bands from -10 to -1
    // read it whole, and the bands under them three quarters of it: two
    // prompts and a quarter.
    let queues = json!([
        {
            "priority": { "max": -11 },
            "size": 8,
            "timeout_ms": 1000,
            "limit_percent": 75,
        },
        { "priority": { "min": -10, "max": -1 }, "size": 8, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("cache_aware"), 1, load_limits(), 8), queues);
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let members = PublishedList::new(pool(2));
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
        panic!("its band's ceiling holds two prompts: {waits:?}");
    };
    assert_eq!(held(engine), (vec![2.0 * whole], 2), "a third stands free");
    // A band over the queue reads the whole ceiling, past the ticket.
    let high = place(-5, None, 3_000_000).expect("the room over the lower ceiling");
    assert_eq!(held(engine), (vec![3.0 * whole], 3));

    // That prompt ends: a third prompt is over the lower band's ceiling
    // still, and the ticket waits on.
    drop(high);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![2.0 * whole], 2), "no turn");
    // A prompt of its own band ends: the turn books the ticket's part.
    drop(low.pop());
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [2.0 * whole], "the part of its issue");
    let turned = place(-100, Some(ticket), 0).expect("its turn came");
    assert_eq!(held(engine), (vec![2.0 * whole], 2));
    drop((turned, low));
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0), "every booking ended whole");
}

/// An end gives back what its send put in. A send to the worker that
/// holds its prompt whole counts the floor on the load limit, and its request's
/// end takes the floor out again. The send that nobody held stays whole
/// until its own end.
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

/// A request of text alone is sized by its text's bytes, four a token, at
/// its booking and at its send. The string tree its host lends holds the
/// text whole for its worker, so a held request of it books the floor, and
/// its send counts what it booked. The engine's upkeep reads the count of
/// sends, and the load limit reads the same number behind it. The
/// request's end takes the floor out again, and the send that nobody held
/// stays whole until its own end.
#[test]
fn a_send_of_text_alone_counts_what_its_holder_leaves() {
    let (engine, _tree) = lending_text(sized(stock("cache_aware")));
    let engine = kept(engine);
    let members = PublishedList::new(pool(2));
    // Four bytes a token: a text of [`PROMPT`] tokens.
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

/// A ticket that waits across a pushed spec keeps the part it was issued
/// for. One that a load limit of `sent.tokens` issued states no tokens left to
/// prefill. Where the later spec's load limit reads them, its turn books its
/// whole prompt, as a request with no estimate does, and the booking's end
/// takes the same tokens out again: at its request's send, and where its
/// request is given up.
#[tokio::test]
async fn a_ticket_of_a_load_limit_of_whole_tokens_books_its_whole_prompt_under_the_term() {
    // Two workers of 6,144 tokens each: the limit is three whole prompts.
    let whole_tokens = json!([{ "used": { "sent.tokens": 1 }, "capacity_per_worker": 6144 }]);
    let engine = hosted(&holding(stock("round_robin"), 1, whole_tokens, 8));
    let members = PublishedList::new(pool(2));
    let tokens = prompt(0);
    let place = |ticket: Option<Ticket>| {
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(-100, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let fitted = [(); 3].map(|()| place(None).expect("room"));
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full: {other:?}"),
    };
    let [first, second, third] = [(); 3].map(|()| waits(place(None)));

    // The later spec keeps the admission, and its load limit reads the tokens
    // left to prefill. One ticket's turn has the list asked, with nothing
    // booked: the two others book by the later load limit.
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
    assert_eq!(held(engine), (vec![2.0 * whole], 0), "two whole prompts");

    let mut sent = place(Some(second)).expect("its turn came");
    assert_eq!(held(engine), (vec![2.0 * whole], 1), "booked as its turn");
    sent.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![2.0 * whole], 0),
        "the send counts whole, and the booking's end took its size out"
    );
    let given_up = place(Some(third)).expect("its turn came");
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
    let mut engine = None;
    let said =
        logged(|| engine = Some(hosted(&holding(stock("round_robin"), 1, load_limits(), 8))));
    assert_eq!(warned(&said), 1, "once: {said}");
    for stated in ["WARN", "depth_blocks=256", "by_match=false", "by_line=true"] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let engine = engine.expect("the engine started");
    let again = validated(&holding(stock("round_robin"), 2, load_limits(), 8));
    let said = logged(|| engine.apply(again).expect("a number above the standing"));
    assert_eq!(warned(&said), 1, "a pushed spec: {said}");

    let mut deep = holding(stock("round_robin"), 1, load_limits(), 8);
    deep.view.max_block_hashes = 257;
    let said = logged(|| _ = hosted(&deep));
    assert_eq!(warned(&said), 0, "a deeper view: {said}");
    let whole_tokens = json!([{ "used": { "sent.tokens": 1 }, "capacity_per_worker": 6144 }]);
    let plain = holding(stock("round_robin"), 1, whole_tokens, 8);
    let said = logged(|| _ = hosted(&plain));
    assert_eq!(warned(&said), 0, "a load limit of whole tokens: {said}");

    // The engine's door reads a checked spec as a start reads the one it
    // takes ([`InProcess::warn_of_start`]): whether an admission's load
    // limit is sized stands in the checked spec.
    let sized = holding(stock("round_robin"), 1, load_limits(), 8);
    let counted = logging(stock("round_robin"), 1, load_limits(), 0.5);
    let at_door = logged(|| InProcess::warn_of_start(&validated(&sized)));
    assert!(at_door.contains("by_match=false by_line=true"), "{at_door}");
    for spec in [&sized, &counted, &deep, &plain] {
        let at_door = logged(|| InProcess::warn_of_start(&validated(spec)));
        let at_start = logged(|| _ = hosted(spec));
        assert_eq!(warned(&at_door), warned(&at_start), "{at_door}");
    }
}

/// A spec may hold both readers of the estimate: a binding that matches
/// by a request's estimated uncached tokens, and an admission under
/// `count-only` whose load limit reads the tokens left to prefill. Each takes a
/// number of its own: the match over the model's workers, ahead of the
/// binding, and the load limit by the binding's own naming. A request finds
/// its binding once: the binding its estimate names decides it, the
/// admission judges it once, and its send counts on the load limit.
#[test]
fn a_match_by_the_estimate_stands_beside_a_load_limit_of_the_term() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "warm":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":[{"used":{"sent.uncached_tokens":1},"capacity_per_worker":6144}],
          "scheduler":{"retry_after_s":{"min":1,"max":2},
            "queues":[{"priority":{"max":-1},"size":8,"timeout_ms":1000}]}}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":4096}},"profile":"cold",
           "admission":"batch"},
          {"match":{"model":"*"},"profile":"warm","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .asking_by_placing_calls();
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

/// A request that states no prompt asks nothing of such a load limit, and
/// is judged against what the others left all the same: the judgment goes
/// by the load limits' own word, not by the size of the part. An open load
/// limit passes it, booked at no token, and at a full load limit it takes a
/// ticket.
#[test]
fn a_request_of_no_prompt_is_judged_against_what_the_others_left() {
    let (engine, _tree) = lending(sized(stock("cache_aware")));
    let engine = kept(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let bare = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let fits = engine.place(&bare).expect("an open load limit passes it");
    assert_eq!(held(engine), (vec![0.0], 1), "booked at no token");
    drop(fits);
    let booked = [0, 1_000_000, 2_000_000].map(|first| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(-100, None, &members, &entry, &()));
        placed.map(Placement::kept)
    });
    let full = 3.0 * f64::from(PROMPT);
    assert_eq!(held(engine), (vec![full], 3), "at its limit: {booked:?}");
    let waits = engine.place(&bare).map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "a full load limit holds it: {waits:?}"
    );
    assert_eq!(held(engine), (vec![full], 3));
    drop(booked);
    assert_eq!(held(engine), (vec![0.0], 0));
}

/// A retry and a decision that a placing call makes again take no step
/// under such load limits, as under any. The call's first decision takes the
/// step inside its naming and books the request's part. The call can send
/// to none of that decision's targets and gives it up, which ends the
/// booking: the request is counted once, and placed by a later decision
/// with nothing booked. A retry is neither judged nor counted. The send
/// of each counts on the load limit.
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

/// A request that books its part and whose decision unwinds, places it
/// nowhere or declines it ahead of its rows leaves no part on the load
/// limits. The step is taken inside the naming, and its booking stands
/// outside it: the booking ends where the panic passes it, and where the
/// call gives up a pick it can send to no target of. A decision that
/// reaches no naming takes the step behind it, at the whole prompt. Each of
/// these requests is counted once, and none is held behind a part that
/// another left: each load limit's ceiling is three such parts, and each
/// form runs six in a row.
#[test]
fn a_decision_that_unwinds_or_places_nowhere_leaves_no_part_booked() {
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    let engine = panicking(holding(stock("cache_aware"), 1, load_limits(), 8));
    let members = PublishedList::new(pool(2));
    for _ in 0..6 {
        let placed = engine.place(&stating(-100, None, &members, &entry, &()));
        assert_eq!(placed.err(), faulted);
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0], 0), "behind six panics");

    // The load limit counts the two workers that are ready, and the three
    // decisions of a call name the twelve that are not.
    let engine = in_order(holding(stock("cache_aware"), 1, load_limits(), 8));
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

    // A demand no worker meets declines the request ahead of its rows.
    let engine = kept(InProcess::new(sized(stock("cache_aware"))));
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

/// One trace of requests under `enforce` and under `count-only` at the whole
/// `share`: each admission judges a request by the same part, its
/// estimate, so the two pass the same requests and the count
/// `would-hold` says what `enforce` holds. A request that passes is sent
/// at once. Three passes of the trace stand on the estimate: a judgment
/// by the whole prompt would not pass them. The trace ends at its first
/// hold: behind a waiting ticket `enforce` keeps the order, which
/// `count-only` does not count.
#[test]
fn count_only_counts_by_the_part_that_enforce_books() {
    // What an engine answers the trace: its passes, the requests it held
    // or would hold, and its load limit's use at the end.
    let traced = |engine: &'static InProcess| {
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        // A miss, then its prompt again, a prompt nobody holds, and the
        // first prompt four times more: the load limit's ceiling is reached at
        // the last but one.
        let trace = [0, 0, 1_000_000, 0, 0, 0, 0];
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
    let (enforcing, _tree) = lending(sized(stock("cache_aware")));
    let catalog = StageRegistry::builtin().stating_priorities();
    let logged = logging(stock("cache_aware"), 1, load_limits(), 1.0);
    let logged = AppliedSpec::validate_in(&logged, &catalog, &[]);
    let (logging, _tree) = lending(logged.expect("the document validates"));
    let enforced = traced(kept(enforcing));
    let limit = 3.0 * f64::from(PROMPT);
    assert_eq!(
        enforced,
        (5, 1, vec![limit]),
        "five passes fill the load limit"
    );
    assert_eq!(traced(kept(logging)), enforced);
}

/// Under `count-only` at a `share` under 1 a pass books its estimate, as
/// under `enforce`: this host's half of the load limit is a prompt and a half,
/// so behind one whole send two requests of the held prompt fill it, a
/// third passes beside them as the one part more, and the fourth is
/// counted `would-hold`. Sized whole, a second would not pass.
#[test]
fn a_share_under_one_books_a_pass_at_its_estimate() {
    let catalog = StageRegistry::builtin().stating_priorities();
    let logged = logging(stock("cache_aware"), 1, load_limits(), 0.5);
    let logged = AppliedSpec::validate_in(&logged, &catalog, &[]);
    let (engine, _tree) = lending(logged.expect("the document validates"));
    let engine = kept(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let place = |priority: i32| {
        let placed = engine.place(&stating(priority, None, &members, &entry, &()));
        placed.expect("a placement")
    };
    let mut first = place(0);
    first.sent(Side::Single);
    let booked = [place(-100), place(-100), place(-100)];
    // The half, and the floor of the one part more.
    let stood = 1.75 * f64::from(PROMPT);
    assert_eq!(held(engine), (vec![stood], 3), "each at the floor");
    let over = place(-100);
    assert_eq!(counted(engine, AdmissionResult::Passed), 3);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![stood], 3), "placed with no part");
    drop((booked, over));
    assert_eq!(held(engine), (vec![f64::from(PROMPT)], 0), "the send");
}

/// `document`, whose admissions each state a limit of tokens too, by
/// admission and of an amount no case reaches: a host keeps the word of
/// each request's charge until the end of its lease.
fn charging(mut document: PolicySpec) -> PolicySpec {
    let limits = json!([{ "by": "admission", "tokens_per_minute": 1_000_000 }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

/// How many requests `engine` keeps the word of a charge for.
fn words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    kept_words(admitted.expect("an admission is on"))
}

/// A good end of a request of these cases: its whole prompt and one token
/// of its answer.
fn good() -> Outcome {
    Outcome {
        tokens_in: PROMPT,
        tokens_out: 1,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// Under a limit of tokens a host keeps the word of each request's charge
/// to the end of its lease. A request of load limits that read the tokens left
/// to prefill takes its step inside its decision there too. It books its
/// estimate, and its word is kept behind the same pick, under the same
/// key. Its send ends the booking and counts what its worker leaves, and
/// its end takes the word. A request given up ahead of its send ends both
/// by its one release. A request that takes a ticket leaves no word, and
/// its turn keeps the word made again beside the part the turn booked.
#[tokio::test]
async fn a_charged_request_books_its_estimate_and_keeps_its_word() {
    let document = charging(holding(stock("cache_aware"), 1, load_limits(), 8));
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let list = pool(2);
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

    // A send of a band that is not held: its worker holds the prompt from
    // here on, and its word stands to its end.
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

    let given_up = place(-100, None, 1_000_000).expect("room");
    assert_eq!((held(engine), words(engine)), ((vec![sized + whole], 1), 2));
    drop(given_up);
    assert_eq!(
        (held(engine), words(engine)),
        ((vec![sized], 0), 1),
        "one release ends both"
    );

    // The load limit's ceiling is three whole prompts: one more fits, and the
    // next takes a ticket.
    let booked = place(-100, None, 2_000_000).expect("room");
    let waits = place(-100, None, 3_000_000).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit has no room for it: {waits:?}");
    };
    assert_eq!(words(engine), 2, "a ticket leaves no word");
    drop(booked);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let mut turned = place(-100, Some(ticket), 3_000_000).expect("its turn came");
    assert_eq!(
        (held(engine).1, words(engine)),
        (1, 2),
        "the turn's booking, and the word made again"
    );
    turned.sent(Side::Single);
    turned.ended(Side::Single, good());
    first.ended(Side::Single, good());
    assert_eq!((held(engine).1, words(engine)), (0, 0));
}

/// Under `count-only` at the whole `share` such a request is judged by its
/// estimate with nothing booked, and its word is kept alone behind its
/// pick: its end takes it.
#[test]
fn a_charged_request_under_count_only_is_judged_by_its_estimate() {
    let catalog = StageRegistry::builtin().stating_priorities();
    let logged = charging(logging(stock("cache_aware"), 1, load_limits(), 1.0));
    let logged = AppliedSpec::validate_in(&logged, &catalog, &[]);
    let (engine, _tree) = lending(logged.expect("the document validates"));
    let engine = kept(engine);
    let list = pool(2);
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
    // Two more sends of the held prompt reach the load limit's ceiling only
    // where each counts whole: judged by its estimate, the third request
    // passes.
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

/// A pair of a model whose one binding is of the `single` plan is asked
/// of that binding's admission ahead of its decline: the ask reads the
/// admission by the request's model and phase, whatever plan its binding
/// states. Under a load limit that reads the tokens left to prefill such a pair
/// has no estimate. It counts at its whole prompt, by the load limits' own
/// rule, and what its booking moves in, its end moves out: the load limit reads
/// nothing behind it. So it is under `count-only` at the whole `share`,
/// which books nothing, and at a `share` under 1 and under `enforce`,
/// where the pair books its part until its decision declines it. Six
/// pairs in a row pass a load limit of three whole prompts.
#[test]
fn a_pair_under_a_singles_binding_counts_at_its_whole_prompt() {
    let logged = |share: f64| log_hosted(&logging(stock("round_robin"), 1, load_limits(), share));
    let enforced = hosted(&holding(stock("round_robin"), 1, load_limits(), 8));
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
            "nothing stays on the load limit"
        );
    }
}

/// One report a worker of the list, each idle and sampled at its instant
/// of `sampled`.
fn idle(sampled: &[Instant]) -> HashMap<String, WorkerLoadResponse> {
    let report = |&at: &Instant| WorkerLoadResponse {
        sampled_at: Some(at),
        ..one_rank_load_reqs_only(0, 0.0, 0.0)
    };
    let stated = sampled.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// The sums of the tokens left to prefill stand at zero behind passes, a
/// ticket, a refusal and the reports that end the sends, with parts of
/// three sizes among them: a whole prompt, the floor and no token. Each
/// worker's report ends its own sends and no other's. A request of the load
/// limit's whole ceiling then passes, which holds only where no sum keeps a
/// token: not the booked ones, the sent ones or those of a request that
/// tries to book.
#[tokio::test(start_paused = true)]
async fn the_sums_stand_at_zero_behind_passes_a_ticket_a_refusal_and_the_reports() {
    let document = holding(stock("cache_aware"), 1, load_limits(), 1);
    let (engine, _tree) = lending(validated(&document));
    let engine = kept(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let start = tokio::time::Instant::now().into_std();
    let (feed, channel) = monitor(&idle(&[start, start]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |priority: i32, ticket: Option<Ticket>, first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&stating(priority, ticket, &members, &entry, &()));
        placed.map(Placement::kept)
    };
    let whole = f64::from(PROMPT);
    // What the sends to each worker of the list count.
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
    let bare = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let unsized_one = engine.place(&bare).expect("room");
    let booked = place(-100, None, 1_000_000).expect("room");
    assert_eq!(held(engine), (vec![2.0 * whole + FLOOR], 2));
    let waits = place(-100, None, 2_000_000).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit has no room for it: {waits:?}");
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
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let turned = send(
        place(-100, Some(ticket), 2_000_000).expect("its turn"),
        whole,
    );
    assert_eq!(held(engine), (vec![sent[0] + sent[1]], 0), "the sends");
    assert_eq!(sent[0] + sent[1], 2.0 * whole + FLOOR);

    // The first worker's report, sampled behind the sends, ends its own.
    tokio::time::sleep(Duration::from_secs(1)).await;
    let later = tokio::time::Instant::now().into_std();
    feed.publish(&idle(&[later, start]));
    settle().await;
    assert_eq!(held(engine), (vec![sent[1]], 0), "the second's stand");
    feed.publish(&idle(&[later, later]));
    settle().await;
    assert_eq!(held(engine), (vec![0.0], 0), "each sum at zero");
    drop((first, again, turned));

    let limit: Vec<u32> = (5_000_000..5_000_000 + 3 * PROMPT).collect();
    let entry = Entry(&limit);
    let fits = engine.place(&stating(-100, None, &members, &entry, &()));
    let fits = fits.expect("a part of the whole ceiling passes an empty load limit");
    assert_eq!(held(engine), (vec![3.0 * whole], 1));
    drop(fits);
    task.abort();
}

/// A form that asks its step again reads the first answer: the step is
/// taken once a decision, so nothing is judged or counted a second time.
/// A step that lets its request go on answers nothing at either ask.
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

/// One request of the band `priority` over a pair's two `lists` for the
/// prompt `entry` names, with the ticket it waited on and its `headers`.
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

/// A pair's two load limits of the tokens left to prefill: the prefills'
/// ceiling is three whole prompts over two workers of 6,144 each, and the
/// decodes' is out of reach.
fn pair_load_limits() -> Value {
    json!([
        { "pool": "prefill", "used": { "sent.uncached_tokens": 1 }, "capacity_per_worker": 6144 },
        { "pool": "decode", "used": { "sent.uncached_tokens": 1 }, "capacity_per_worker": 1_000_000 },
    ])
}

/// The pair preset of these cases: `cache_aware` on the prefills, whose
/// profile reads who holds the prompt, and `round_robin` on the decodes.
fn pair_presets() -> PolicySpec {
    PolicySpec::pair_presets("cache_aware", "round_robin").expect("the pair presets")
}

/// `document` with its first binding under the admission of these cases
/// ([`pair_load_limits`]), as a host that holds requests validates it.
fn pair_sized(document: PolicySpec) -> AppliedSpec {
    validated(&holding(document, 1, pair_load_limits(), 8))
}

/// The story each road of a pair is held to, over two prefills, two decodes
/// and the load limits of [`pair_load_limits`]: a single request's
/// ([`told`]), with the pair's part on its two sides. A road's list is the
/// prefills'.
///
/// A pair under load limits that read the tokens left to prefill is sized
/// by its prefills' column, where its own profile reads who holds the
/// prompt at the prefill phase: one request and its prompt less what the
/// deepest holder among its prefills holds, never under the floor. A decode
/// worker prefills nothing: on the decodes the pair is sized at its whole
/// prompt, and a decode's send counts whole. A decode issued with its
/// prefill is a send from that issue, and no word takes it back.
///
/// A pair of a prompt nobody holds counts whole on both sides. A held pair
/// of that prompt then books its estimate on the prefills, `left` on this
/// road, and one of a prompt nobody holds books its whole prompt. The next
/// held pair has no room: it takes a ticket and is counted, and the road
/// keeps nothing of it, since its step answered inside its decision, ahead
/// of every stage. The pair that booked its estimate goes to the holder, so
/// its prefill's send counts what it booked. Room opens where a booked pair
/// is given up: the turn books the part the ticket was issued for. The pair
/// is named again at its turn, and its pick states that nobody held its
/// prompt. The road keeps the prompt from then on.
async fn pair_told(road: Road) {
    let Road {
        engine,
        left,
        keeps,
        cached,
    } = road;
    let sides = Sides::two();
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
    assert!(Arc::ptr_eq(&again.worker, &first.worker), "its holder");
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
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);

    let before = keeps(&prefills, &unseen);
    let waits = place(-100, None, &unseen).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefills' load limit has no room for it: {waits:?}");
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
    assert_eq!(held(engine).0[0], full, "the turn books the ticket's part");
    let mut turned = place(-100, Some(ticket), &unseen).expect("its turn came");
    assert_eq!(turned.overlap.blocks, 0, "nobody held its prompt");
    turned.sent(Side::Prefill);
    cached(turned.worker.as_ref(), &unseen);
    assert_eq!(held(engine).0[0], full, "a miss counts whole");
    assert_ne!(keeps(&prefills, &unseen), before, "a placed pair is kept");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "a turn is the ticket's"
    );
}

/// Under a hash index with a boundary at every block, a held pair is sized
/// by its prefills' record of sent prefixes: the record holds the whole
/// prompt for its prefill, so the pair books the floor there. A ticketed
/// pair leaves no entry in the record.
#[tokio::test]
async fn a_pair_named_by_the_record_books_what_its_prefills_holder_leaves() {
    let engine = kept(InProcess::new(pair_sized(keyed_by_block(pair_presets()))));
    let stored = move |list: &[Arc<dyn Worker>], tokens: &[u32]| {
        let held = recorded_at(engine, list, tokens, Phase::Prefill);
        held.iter().sum::<u32>() as usize
    };
    pair_told(Road::storing(engine, FLOOR, stored)).await;
}

/// A pair whose prefill side is decided inside the token tree its host
/// lends is sized inside that match, by the column the match fills: the
/// tree holds the whole prompt for its prefill, so the pair books the floor
/// there. A ticketed pair leaves the tree as it stood but for the mark of
/// use that every match leaves on its path.
#[tokio::test]
async fn a_pair_decided_inside_a_lent_tree_books_what_its_prefills_match_leaves() {
    let (engine, tree) = lending(pair_sized(pair_presets()));
    let stored = move |_: &[Arc<dyn Worker>], tokens: &[u32]| {
        tree.match_prefix_with_counts(tokens).matched_token_count
    };
    pair_told(Road::storing(kept(engine), FLOOR, stored)).await;
}

/// Under an index of cache events a held pair is sized by the index's rows
/// of its prefills: once its prefill's events store the prompt whole, the
/// pair books the floor there. The engine writes no index, so what a
/// ticketed pair could leave there is nothing: the index holds what the
/// workers' events stored.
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

/// A pair whose own profile reads no holder at the prefill phase has no
/// estimate: nothing is named for it, its pick states no holding, and its
/// send counts whole. Under load limits that read the tokens left to
/// prefill it is sized at its whole prompt, ahead of its decision, as under
/// load limits of `sent.tokens`.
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

/// One judgment: an admission that keeps no booking, under `count-only` at
/// the whole share, judges a pair by the part that `enforce` books, its
/// estimate off its prefills' column. Over one trace the two count the
/// same passes, and `count-only` counts `would-hold` where `enforce` holds.
///
/// Three prefill sends stand first, of 9,216 tokens together: two of
/// prompts nobody held, and one to the holder of its prompt at the floor.
/// A held pair of the prompt that a prefill holds whole then fits by its
/// estimate, the floor, where its whole prompt would not. A pair of a
/// prompt nobody holds has no room behind it.
#[test]
fn a_pair_is_judged_by_its_estimate_under_count_only_as_under_enforce() {
    let presets = || keyed_by_block(pair_presets());
    let enforced = hosted(&holding(presets(), 1, pair_load_limits(), 8));
    let logged = log_hosted(&logging(presets(), 1, pair_load_limits(), 1.0));
    let whole = f64::from(PROMPT);
    for (engine, over) in [
        (enforced, AdmissionResult::Held),
        (logged, AdmissionResult::WouldHold),
    ] {
        let sides = Sides::two();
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

        let mut fits = place(-100, &seen).expect("its estimate fits");
        assert_eq!(counted(engine, AdmissionResult::Passed), 3, "{over:?}");
        fits.sent(Side::Prefill);
        assert_eq!(held(engine).0[0], 2.0 * whole + 2.0 * FLOOR, "{over:?}");

        let last = place(-100, &unseen).map(|_| ());
        assert_eq!(
            counted(engine, over),
            1,
            "{over:?}: no room for a whole prompt"
        );
        assert_eq!(counted(engine, AdmissionResult::Passed), 3, "{over:?}");
        match over {
            AdmissionResult::Held => assert!(matches!(last, Err(Unplaced::Held(_))), "{last:?}"),
            _ => assert!(last.is_ok(), "placed at once: {last:?}"),
        }
        drop((sent, fits));
    }
}

/// The lists' own decision judges a pair as the placing call does: under
/// `count-only` a held pair of a prompt that a prefill holds whole is judged
/// by its estimate off its prefills' column, the floor, at the whole `share`
/// and at a `share` under 1. That decision issues no lease, so what its step
/// books ends behind it: three such pairs in a row pass, where the whole
/// prompt of one has no room, and the load limits read as they did. A pair
/// of a prompt nobody holds is counted `would-hold`.
///
/// Three prefill sends stand first, of 9,216 tokens together under a
/// ceiling of 12,288. At a `share` of three quarters they are this host's
/// whole part of the ceiling. A pair at the floor passes beside them as
/// the host's one part more, and a kept booking would hold the next. A
/// whole prompt is more than the room that is left, at either share.
#[test]
fn the_lists_own_decision_judges_a_pair_by_its_estimate_under_count_only() {
    let (seen, other, unseen) = (prompt(0), prompt(1_000_000), prompt(2_000_000));
    let trace = [(0, &seen), (-100, &other), (-100, &seen)];
    for share in [1.0, 0.75] {
        let presets = keyed_by_block(pair_presets());
        let engine = log_hosted(&logging(presets, 1, pair_load_limits(), share));
        let sides = Sides::two();
        let mut sent = Vec::new();
        for (priority, tokens) in trace {
            let entry = Entry(tokens);
            let placed = engine.place(&pairing(priority, None, sides.lists(), &entry, &()));
            let mut pair = placed.map(Placement::kept).expect("room");
            pair.sent(Side::Prefill);
            sent.push(pair);
        }
        let (stood, passed) = (held(engine), counted(engine, AdmissionResult::Passed));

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
            "share {share}: its estimate fits"
        );
        decide(&unseen);
        assert_eq!(
            counted(engine, AdmissionResult::WouldHold),
            1,
            "share {share}: no room for a whole prompt"
        );
        assert_eq!(held(engine), stood, "share {share}: nothing stays booked");
        drop(sent);
    }
}

/// Under `enforce` the lists' own decision takes no step for such a pair, as
/// for a pair of any other load limits: it issues no lease whose word would
/// end a booking. Nothing is booked and nothing is counted, and the pair is
/// decided as ever.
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

/// Under a limit of tokens a host keeps the word of a pair's charge to the
/// end of its decode. A pair that is sized by its prefills' column takes
/// its step inside its decision there too: it books its estimate on the
/// prefills, and its word is kept beside that booking, under its lease. Its
/// prefill's send ends the booking while the word stands, and its decode's
/// end takes the word.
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

    // A pair of a band that is not held: its prefill holds the prompt from
    // here on, and its word stands to its decode's end.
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

/// The pair preset under the stock sessions rule with no cap, which leaves
/// a new key to each side's own profile, and `kept`, the rule's word of a
/// side it places alone.
fn pair_under_sessions(kept: RulePlaced) -> PolicySpec {
    let mut document = pair_presets();
    let manual = stock("manual");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.bindings[0].sessions.clone().expect("the stock rule");
    (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
    rule.rule_placed = kept;
    document.bindings[0].sessions = Some(rule);
    document
}

/// A pair of a pinned key that takes a ticket renews no pin: its key's
/// entry of each side stands in the session table as its last pair left
/// it, under either word of the rule. The step answers inside the pair's
/// decision, where the decision is handed its prefills' column, ahead of
/// the read that follows a pin. At its turn the pair follows its pins, and
/// that read renews them.
#[tokio::test]
async fn a_ticketed_pair_of_a_pinned_key_renews_no_pin() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let engine = kept(InProcess::new(pair_sized(pair_under_sessions(rule_placed))));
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
        // How long ago a decision last read the key on each side, as of
        // one instant behind every decision of this case: a later read
        // shortens it.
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
                let told = sessions.told_at(key.session(), from);
                told.expect("the side's pin").1
            })
        };

        // The key's first pair is its profiles', and its dispatches make
        // the pins. Two held pairs of no key then fill the prefills' load
        // limit.
        let mut first = place(0, &talks, None, 0).expect("a placement");
        first.sent(Side::Prefill);
        first.sent(Side::Decode);
        let made = idle();
        let booked = [1_000_000, 2_000_000].map(|other| place(-100, &(), None, other));
        assert_eq!(held(engine).1, 2, "{rule_placed:?}: {booked:?}");
        thread::sleep(Duration::from_millis(2));

        let waits = place(-100, &talks, None, 0).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("{rule_placed:?}: the prefills' load limit is full: {waits:?}");
        };
        assert_eq!(counted(engine, AdmissionResult::Held), 1);
        assert_eq!(idle(), made, "{rule_placed:?}: no pin is renewed");

        drop(booked);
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

/// A pair that its step answers inside its decision counts no word of a
/// side's shadow, a ticket's as a refusal's: no profile made its decision.
/// The thread's scratch may still say that the pair before ran under a
/// binding that names a side's shadow, and the shadows' own first test
/// turns such a decision away. A pair that passes its step is decided as
/// ever, and its prefill's shadow is counted once.
///
/// The admission holds one ticket. Three held pairs of prompts nobody
/// holds fill the prefills' load limit, the fourth takes the ticket, and
/// the fifth is refused. What a booking moved in on the prefills, its end
/// moves out.
#[test]
fn a_pair_that_its_step_answers_counts_no_word_of_a_sides_shadow() {
    let mut document = keyed_by_block(pair_presets());
    let shadow = stock("round_robin").profiles.into_values().next();
    let shadow = shadow.expect("the preset's profile");
    document.profiles.insert("prefill-next".to_owned(), shadow);
    let named = BTreeMap::from([("prefill".to_owned(), "prefill-next".to_owned())]);
    document.bindings[0].shadow = Some(ShadowSpec::Sides(named));
    let engine = hosted(&holding(document, 1, pair_load_limits(), 1));
    let sides = Sides::two();
    let place = |first: u32| {
        let tokens = prompt(first);
        let entry = Entry(&tokens);
        let placed = engine.place(&pairing(-100, None, sides.lists(), &entry, &()));
        placed.map(Placement::kept)
    };
    // What the engine counted of the shadows, every kind together.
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
        "the prefills' sum at zero, and no word takes a counted decode back"
    );
}

/// The admission of a pair's caller that admits no prefill.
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

/// A pair that books its part and whose decision unwinds or places it
/// nowhere leaves no part on either side's load limit. The step is taken
/// inside the decision, and its booking stands outside it: the booking
/// ends where the panic passes it, and where the decision picks nobody.
/// Each of these pairs is counted once, and none is held behind a part
/// that another left: the prefills' ceiling is three such parts, and each
/// form runs six in a row.
#[test]
fn a_pairs_decision_that_unwinds_or_places_nowhere_leaves_no_part_booked() {
    let tokens = prompt(0);
    let entry = Entry(&tokens);
    let sides = Sides::two();
    let engine = panicking(holding(pair_presets(), 1, pair_load_limits(), 8));
    for _ in 0..6 {
        let placed = engine.place(&pairing(-100, None, sides.lists(), &entry, &()));
        let faulted = placed.map(|_| ());
        assert!(faulted.is_err(), "its picker panics: {faulted:?}");
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "behind six panics");

    // Its caller admits no prefill: the pair's profiles place it nowhere.
    let engine = kept(InProcess::new(pair_sized(pair_presets())));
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
