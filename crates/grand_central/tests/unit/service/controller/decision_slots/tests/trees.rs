//! The cases of a replica's own trees of sent prefixes at a decision. Under
//! a tree index a served request that is named its rows reads no record of
//! sent prefixes. It lands where its prefix was sent by the tree its
//! replica keeps and lends its engine, in which its frame names its entry
//! by its block hashes.

use super::*;
use crate::worker_host::{EventIndexes, SentTrees};

/// Lends the bed's store what a controller's build lends it: the indexes of
/// the bed's worker objects, and with them the replica's trees of sent
/// prefixes. The trees are the ones the bed's holder was handed, which it
/// tells a row that leaves.
fn lent(bed: &Bed) -> Arc<SentTrees> {
    let objects = &bed.reads.objects;
    let tables = objects.kv_tables().expect("the holder keeps tables");
    let trees = objects.sent_trees().expect("the holder keeps trees");
    let indexes = EventIndexes::new(tables, objects, Arc::clone(&trees));
    bed.store.lend_cache_indexes(Arc::new(indexes));
    trees
}

/// A leading bed under `spec`, one decider, lent as a controller's build
/// lends its store.
fn lent_bed(spec: AppliedSpec, steps: Vec<Step>) -> (Bed, Arc<SentTrees>) {
    let bed = bed(Some(spec), true, (1, 8), steps);
    let trees = lent(&bed);
    (bed, trees)
}

/// The bed under the built-in `cache_aware` and its index of the default
/// kind, a tree.
fn tree_bed() -> (Bed, Arc<SentTrees>) {
    lent_bed(preset("cache_aware", 1), Vec::new())
}

/// [`hashed`] with what `edit` writes over its facts.
fn hashed_as(
    id: u8,
    seed: u64,
    edit: impl FnOnce(&mut proto::RequestFacts),
) -> proto::DecideRequest {
    let mut frame = hashed(id, seed);
    edit(frame.facts.as_mut().expect("the case's frame has facts"));
    frame
}

/// The ids one worker holds of the case's frame in the replica's tree: the
/// one page of the frame's partition, and its eight blocks as one page
/// each.
const ENTRY: usize = SentTrees::PAGE + 8 * SentTrees::PAGE;

/// Under a tree index, on workers that publish no cache events, a served
/// request lands where its prefix was sent: the replica's tree names the
/// worker, and the engine's record takes no entry. The frame's eight
/// blocks stand in the tree as one page each, behind the one page of its
/// partition, once for the one worker.
#[tokio::test]
async fn a_served_request_under_a_tree_index_lands_where_its_prefix_was_sent() {
    let (mut bed, trees) = tree_bed();
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    // Each lease on file books its worker: load alone would send the
    // next request to another.
    for (id, seed) in (2..=4).zip(101..) {
        let returned = picked(&bed.ask(hashed(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
    assert_eq!(sent_prefixes(&bed).unwrap_or_default(), Vec::new());
    assert_eq!(trees.token_tree(MODEL).total_token_size(), ENTRY);
}

/// Two cache partitions share no entry. A frame's block hashes are made
/// under the seed its workers hash their events by, which leaves a
/// partition's extra key out, so two partitions can carry the same hashes.
/// The frame's partition seed leads its entry as one page. So a request of
/// another partition is named no holder by the first's entry: it goes by
/// load, to another worker than the one a lease books. A request of the
/// first partition again lands where its prefix was sent. The tree holds
/// the two entries, one a partition.
#[tokio::test]
async fn a_served_request_of_another_partition_follows_no_entry_of_the_first() {
    let (mut bed, trees) = tree_bed();
    let under = |partition: u64| {
        move |id, seed| hashed_as(id, seed, |facts| facts.namespace_seed = partition)
    };
    let (one, other) = (under(7), under(8));
    let sent = picked(&bed.ask(one(1, 100)).await);
    let apart = picked(&bed.ask(other(2, 101)).await);
    assert_ne!(apart, sent, "the lease on file books the first worker");
    assert_eq!(picked(&bed.ask(one(3, 102)).await), sent);
    assert_eq!(trees.token_tree(MODEL).total_token_size(), 2 * ENTRY);
}

/// A frame hashed by windows of text names its entry in the replica's tree
/// as a frame of token blocks does, a page a window. The next requests of
/// its prefix land where the first was sent, though each lease on file
/// books that worker. Its eight windows stand in the tree as one page
/// each, behind the one page of its partition.
///
/// The page that leads a text frame's entry says its kind. So a frame of
/// token blocks that carries the same hashes under the same partition
/// follows no entry of the text frame's: it goes by load, to another
/// worker, and the tree holds the two entries.
#[tokio::test]
async fn a_served_request_of_text_lands_where_its_prefix_was_sent() {
    let (mut bed, trees) = tree_bed();
    let text = |id, seed| {
        hashed_as(id, seed, |facts| {
            facts.hash_kind = proto::HashKind::Text.into();
            facts.block_size = 64;
        })
    };
    let sent = picked(&bed.ask(text(1, 100)).await);
    for (id, seed) in (2..=4).zip(101..) {
        let returned = picked(&bed.ask(text(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
    assert_eq!(trees.token_tree(MODEL).total_token_size(), ENTRY);
    let apart = picked(&bed.ask(hashed(5, 104)).await);
    assert_ne!(apart, sent, "the leases on file book the first worker");
    assert_eq!(trees.token_tree(MODEL).total_token_size(), 2 * ENTRY);
}

/// Beside an index of cache events that holds a block the replica's tree
/// is asked for a frame of text too: a request hashed by its text reads no
/// index. One worker of the model publishes cache events and stored a
/// chain, so the model's index holds a block. The next requests of a text
/// frame's prefix still land where the first was sent, though each lease
/// on file books that worker, and its windows stand in the tree.
#[tokio::test]
async fn a_served_request_of_text_lands_where_its_prefix_was_sent_beside_an_index() {
    let (mut bed, trees) = tree_bed();
    let key = "http://events:8000".to_owned();
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        wire_modes: WireModes::HTTP,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    };
    let hearing = written_ready(&bed.store, &bed.reads.objects, facts);
    let tables = bed.reads.objects.kv_tables();
    let tables = tables.expect("the holder keeps tables");
    let stored = stored_chain(&tables, hearing, 1, &[9_000, 9_001]);
    assert_eq!(stored, BatchOutcome::Applied);
    let text = |id, seed| {
        hashed_as(id, seed, |facts| {
            facts.hash_kind = proto::HashKind::Text.into();
            facts.block_size = 64;
        })
    };
    let sent = picked(&bed.ask(text(1, 100)).await);
    for (id, seed) in (2..=4).zip(101..) {
        let returned = picked(&bed.ask(text(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
    assert_eq!(trees.token_tree(MODEL).total_token_size(), ENTRY);
}

/// A frame of text whose window is no whole number of tokens names no
/// entry: its request is named no holder, and the next request of its
/// prefix goes by load, to another worker than the one a lease books. The
/// tree takes nothing.
#[tokio::test]
async fn a_served_request_of_text_in_windows_of_no_whole_tokens_goes_by_load() {
    let (mut bed, trees) = tree_bed();
    let text = |id, seed| {
        hashed_as(id, seed, |facts| {
            facts.hash_kind = proto::HashKind::Text.into();
            facts.block_size = 62;
        })
    };
    let sent = picked(&bed.ask(text(1, 100)).await);
    let next = picked(&bed.ask(text(2, 101)).await);
    assert_ne!(next, sent, "the lease on file books the first worker");
    assert_eq!(trees.token_tree(MODEL).total_token_size(), 0);
}

/// Under a hash index the engine keeps the record itself and asks its host
/// for no tree: the replica makes none.
#[tokio::test]
async fn under_a_hash_index_the_replica_is_asked_for_no_tree() {
    let (mut bed, trees) = lent_bed(keyed_cache_aware(1), Vec::new());
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    assert_eq!(picked(&bed.ask(hashed(2, 101)).await), sent);
    assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    assert_eq!(trees.models(), 0);
}

/// A worker that leaves is told to the trees in the holder's turn, and the
/// trees' next pass takes it out. The next request of its prefix is named
/// no holder and is placed among the workers that stand.
#[tokio::test]
async fn a_worker_that_left_is_named_by_the_tree_no_more() {
    let (mut bed, trees) = tree_bed();
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    let tree = trees.token_tree(MODEL);
    assert_eq!(tree.total_token_size(), ENTRY);
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let row = objects.read_row(sent).expect("the row");
    let removed = objects.remove(store, sent, row.revision);
    assert!(removed.is_some(), "the holder took the row out");
    assert_eq!(tree.total_token_size(), ENTRY, "the turn walks no tree");
    // The pass, as the presence sweep's tick asks it.
    let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
    due.expect("a worker left").run();
    assert_eq!(tree.total_token_size(), 0);
    let next = picked(&bed.ask(hashed(2, 101)).await);
    assert_ne!(next, sent);
    assert!(bed.workers.contains(&next));
}

/// Nothing empties the trees where a replica stops leading. One that led,
/// gave its lease up and leads again under a later term reads what it
/// wrote before: a request of the prefix it sent under its first term
/// lands on that worker.
#[tokio::test]
async fn a_replica_that_leads_again_reads_the_tree_it_wrote_before() {
    let (mut bed, _trees) = tree_bed();
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    assert!(bed.elector.release().expect("the release"));
    let answer = bed.ask(hashed(2, 101)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    let tick = bed.elector.tick(bed.script.taken).expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 2 });
    bed.store.set_term(2);
    let again = bed.ask(hashed(3, 102)).await;
    assert_eq!((again.term, picked(&again)), (2, sent));
}

/// A block is one page of the tree whatever size its frame states, so no
/// block is too long to name and none too short. A frame of one-token
/// blocks, one of long blocks, and one whose blocks' tokens together pass
/// what 32 bits hold each land where their prefix was sent, and the tree
/// holds one page a block of each. The engine reads the last frame's match
/// and its size as the most 32 bits hold.
#[tokio::test]
async fn a_frame_names_every_block_whatever_block_size_it_states() {
    let sized = |size: u32| move |id, seed| hashed_as(id, seed, |facts| facts.block_size = size);
    for size in [1, 200_000, 3_000_000_000] {
        let (mut bed, trees) = tree_bed();
        let framed = sized(size);
        let sent = picked(&bed.ask(framed(1, 100)).await);
        let next = picked(&bed.ask(framed(2, 101)).await);
        assert_eq!(next, sent, "blocks of {size}");
        let held = trees.token_tree(MODEL).total_token_size();
        assert_eq!(held, ENTRY, "blocks of {size}");
    }
}

/// A tree's entry is a prediction made at the decision, as the record's is
/// under a hash index. A served decision whose last read of the clock
/// finds its budget gone leaves as `Busy` and gives its lease up. Its
/// entry stands, and the next request with that prefix follows it.
#[tokio::test]
async fn a_decision_that_leaves_as_busy_has_written_its_entry_in_the_tree() {
    let fresh = |steps: Vec<Step>| lent_bed(preset("cache_aware", 1), steps).0;
    // Where the late request lands, and a second request that lands
    // elsewhere as the first of its prefix, each on a bed of its own.
    let late = picked(&fresh(Vec::new()).ask(hashed(1, 100)).await);
    let mut elsewhere = None;
    for seed in 101..=132 {
        if picked(&fresh(Vec::new()).ask(hashed(2, seed)).await) != late {
            elsewhere = Some(seed);
            break;
        }
    }
    let seed = elsewhere.expect("a seed that lands on another worker");
    // The same two requests on one bed. The first decision's last read
    // of the clock shows its budget gone, and the second is taken at
    // the first's instant again.
    let steps = [Duration::ZERO, BUDGET, Duration::ZERO].map(Step::At);
    let mut bed = fresh(steps.into());
    let answer = bed.ask(hashed(1, 100)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.store.live(GATEWAY), 0);
    let next = picked(&bed.ask(hashed(2, seed)).await);
    assert_eq!(next, late, "the late decision's entry is followed");
}
