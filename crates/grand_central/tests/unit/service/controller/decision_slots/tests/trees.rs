//! With a tree index and the rows supplied here, the replica matches frame hashes in its tree
//! instead of reading the engine's sent-prefix record. In the repeated-prefix loops and seven-block
//! matches, leases book the matching worker, so load alone would send the next request elsewhere.
//!
//! The holder queues departing addresses during its turn. The presence sweep requests the pass
//! that removes them. Only the deepest matching node supplies tenants, so a stale or ineligible
//! worker can hide a shorter match. See `worker_host::sent_trees` for same-address replacements.

use smg_worker::model_card::ModelCard;

use super::*;
use crate::worker_host::{EventIndexes, SentTrees};

/// Lend the store the same trees the holder notifies of departures, as in the controller.
fn lent(bed: &Bed) -> Arc<SentTrees> {
    let objects = &bed.reads.objects;
    let tables = objects.kv_tables().expect("the holder keeps tables");
    let trees = objects.sent_trees().expect("the holder keeps trees");
    let indexes = EventIndexes::new(tables, objects, Arc::clone(&trees));
    bed.store.lend_cache_indexes(Arc::new(indexes));
    trees
}

/// The bed leads with one decider.
fn lent_bed(spec: AppliedSpec, steps: Vec<Step>) -> (Bed, Arc<SentTrees>) {
    let bed = bed(Some(spec), true, (1, 8), steps);
    let trees = lent(&bed);
    (bed, trees)
}

/// `cache_aware` defaults to a tree index.
fn tree_bed() -> (Bed, Arc<SentTrees>) {
    lent_bed(preset("cache_aware", 1), Vec::new())
}

fn hashed_as(
    id: u8,
    seed: u64,
    edit: impl FnOnce(&mut proto::RequestFacts),
) -> proto::DecideRequest {
    let mut frame = hashed(id, seed);
    edit(frame.facts.as_mut().expect("the case's frame has facts"));
    frame
}

/// IDs per worker for this frame. The first page encodes the partition seed and hash kind.
/// Each of the eight token blocks or valid text windows takes one page regardless of size.
const ENTRY: usize = SentTrees::PAGE + 8 * SentTrees::PAGE;

/// None of these workers publishes cache events.
#[tokio::test]
async fn a_served_request_under_a_tree_index_lands_where_its_prefix_was_sent() {
    let (mut bed, trees) = tree_bed();
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    for (id, seed) in (2..=4).zip(101..) {
        let returned = picked(&bed.ask(hashed(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
    assert_eq!(sent_prefixes(&bed).unwrap_or_default(), Vec::new());
    assert_eq!(trees.token_tree(MODEL).total_token_size(), ENTRY);
}

/// Frames use the workers' event seed, which omits the extra key. Partitions can share hashes.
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

/// The token frame reuses the text frame's hashes and partition to isolate the hash kind.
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

/// Text hashes bypass the cache-event index even when it holds a block for the model.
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

/// A text window must span a whole number of tokens to name a tree entry.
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

/// Under this hash index the engine keeps the sent-prefix record itself.
#[tokio::test]
async fn under_a_hash_index_the_replica_is_asked_for_no_tree() {
    let (mut bed, trees) = lent_bed(keyed_cache_aware(1), Vec::new());
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    assert_eq!(picked(&bed.ask(hashed(2, 101)).await), sent);
    assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    assert_eq!(trees.models(), 0);
}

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
    let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
    due.expect("a worker left").run();
    assert_eq!(tree.total_token_size(), 0);
    let next = picked(&bed.ask(hashed(2, 101)).await);
    assert_ne!(next, sent);
    assert!(bed.workers.contains(&next));
}

/// As in the gateway, a leader adding only a model at the same address preserves sent prefixes.
#[tokio::test]
async fn a_next_life_at_its_address_keeps_what_the_address_was_sent() {
    let (mut bed, trees) = tree_bed();
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    let tree = trees.token_tree(MODEL);
    assert_eq!(tree.total_token_size(), ENTRY);
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let mut facts = objects.read_row(sent).expect("the row").facts;
    // The engine never restarted. The comparison ignores the health loop's nonempty engine ID.
    let told = ("kv_engine_id".to_owned(), "engine-1".to_owned());
    facts.labels.extend([told]);
    let in_place = written_ready(store, objects, facts.clone());
    assert_eq!(in_place, sent, "a label moves no life");
    facts.labels.remove("kv_engine_id");
    facts.incarnation += 1;
    facts.models.push("model-b".to_owned());
    let next = written_ready(store, objects, facts);
    assert_ne!(next, sent, "another worker's next life takes a new id");
    let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
    assert!(due.is_none(), "a next life tells the trees nothing");
    assert_eq!(tree.total_token_size(), ENTRY);
    assert_eq!(picked(&bed.ask(hashed(2, 101)).await), next);
}

#[tokio::test]
async fn a_next_life_that_left_the_model_hides_no_other_workers_match() {
    let (mut bed, trees) = tree_bed();
    let (shorter, deeper) = seven_and_eight(&mut bed).await;
    leaves_the_model(&mut bed, &trees, deeper, shorter).await;
}

/// Return the seven-block and eight-block holders of the same prompt, in that order.
async fn seven_and_eight(bed: &mut Bed) -> (WorkerId, WorkerId) {
    let seven = hashed_as(1, 100, |facts| {
        facts.block_hashes.truncate(7);
        facts.prompt_tokens = 7 * 16;
    });
    let shorter = picked(&bed.ask(seven).await);
    let whole = hashed_as(2, 101, |facts| facts.tried.push(shorter.0));
    let deeper = picked(&bed.ask(whole).await);
    assert_ne!(deeper, shorter);
    (shorter, deeper)
}

async fn leaves_the_model(bed: &mut Bed, trees: &SentTrees, deeper: WorkerId, shorter: WorkerId) {
    let another = |facts: &mut WorkerFacts| facts.models = vec!["model-b".to_owned()];
    told_as_left(bed, trees, deeper, shorter, another).await;
}

/// Given workers as in `seven_and_eight`, `moved` must cause the holder to queue the address
/// of `deeper` for removal. The next pass exposes the match on `shorter`.
async fn told_as_left(
    bed: &mut Bed,
    trees: &SentTrees,
    deeper: WorkerId,
    shorter: WorkerId,
    moved: impl FnOnce(&mut WorkerFacts),
) {
    let tree = trees.token_tree(MODEL);
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let mut facts = objects.read_row(deeper).expect("the row").facts;
    facts.incarnation += 1;
    moved(&mut facts);
    let next = written_ready(store, objects, facts);
    assert_ne!(next, deeper, "another worker's next life takes a new id");
    let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
    due.expect("the next life is told to the trees").run();
    assert_eq!(tree.total_token_size(), ENTRY - SentTrees::PAGE);
    assert_eq!(picked(&bed.ask(hashed(3, 102)).await), shorter);
}

/// Registry lists follow the registered models even when a card refresh changes the models served.
#[tokio::test]
async fn a_next_life_behind_a_card_refresh_is_held_to_the_models_its_row_stated() {
    let (mut bed, trees) = tree_bed();
    let (shorter, deeper) = seven_and_eight(&mut bed).await;
    let objects = &bed.reads.objects;
    let key = objects.read_row(deeper).expect("the row").facts.key;
    let object = objects.registry().get_by_url(&key).expect("the object");
    let other = vec![ModelCard::new("model-b")];
    assert!(objects.registry().refresh_models(&object, other));
    leaves_the_model(&mut bed, &trees, deeper, shorter).await;
}

/// An empty engine ID remains a label a selector can match, so dropping it counts as a change.
#[tokio::test]
async fn a_next_life_that_dropped_an_engine_id_of_no_value_hides_no_other_workers_match() {
    let (mut bed, trees) = tree_bed();
    let (shorter, deeper) = seven_and_eight(&mut bed).await;
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let mut facts = objects.read_row(deeper).expect("the row").facts;
    facts
        .labels
        .insert("kv_engine_id".to_owned(), String::new());
    let in_place = written_ready(store, objects, facts);
    assert_eq!(in_place, deeper, "a label moves no life");
    let dropped = |facts: &mut WorkerFacts| {
        let stated = facts.labels.remove("kv_engine_id");
        assert_eq!(stated.as_deref(), Some(""), "the row kept the key");
        facts.models.push("model-b".to_owned());
    };
    told_as_left(&mut bed, &trees, deeper, shorter, dropped).await;
}

/// Without a card, the registry lists the worker under its `model_id` label if present.
#[tokio::test]
async fn a_next_life_of_a_worker_with_no_card_hides_no_other_workers_match() {
    let (mut bed, trees) = tree_bed();
    let key = String::from("http://bare:8000");
    let bare = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        dp_size: 1,
        max_running: Some(4),
        labels: [("model_id".to_owned(), MODEL.to_owned())].into(),
        ..WorkerFacts::default()
    };
    let bare = written_ready(&bed.store, &bed.reads.objects, bare);
    let seven = hashed_as(1, 100, |facts| {
        facts.block_hashes.truncate(7);
        facts.prompt_tokens = 7 * 16;
        facts.tried.push(bare.0);
    });
    let shorter = picked(&bed.ask(seven).await);
    assert_ne!(shorter, bare);
    let carded: Vec<_> = bed.workers.iter().map(|worker| worker.0).collect();
    let whole = hashed_as(2, 101, |facts| facts.tried.extend(carded));
    assert_eq!(picked(&bed.ask(whole).await), bare);
    leaves_the_model(&mut bed, &trees, bare, shorter).await;
}

/// Without cards or a model label, only the wildcard covers this worker. It spans all workers.
#[tokio::test]
async fn a_next_life_that_states_its_first_model_left_no_list() {
    let (mut bed, trees) = tree_bed();
    let key = String::from("http://bare:8000");
    let life = |incarnation, models: Vec<String>| WorkerFacts {
        key: key.clone(),
        engine: key.clone(),
        incarnation,
        role: Role::Single,
        dp_size: 1,
        max_running: Some(4),
        models,
        ..WorkerFacts::default()
    };
    let unnamed = written_ready(&bed.store, &bed.reads.objects, life(1, Vec::new()));
    let named = life(2, vec![MODEL.to_owned()]);
    let named = written_ready(&bed.store, &bed.reads.objects, named);
    assert_ne!(named, unnamed, "another worker's next life takes a new id");
    let carded: Vec<_> = bed.workers.iter().map(|worker| worker.0).collect();
    let whole = hashed_as(1, 100, |facts| facts.tried.extend(carded));
    assert_eq!(picked(&bed.ask(whole).await), named);
    let tree = trees.token_tree(MODEL);
    assert_eq!(tree.total_token_size(), ENTRY);
    let due = bed
        .store
        .deciding(|world| trees.due(world.spec(), Instant::now()));
    assert!(due.is_none(), "the wildcard's list is no model's");
    assert_eq!(tree.total_token_size(), ENTRY);
    assert_eq!(picked(&bed.ask(hashed(2, 101)).await), named);
}

/// A change beyond models can affect eligibility. Adding gRPC to HTTP changes the object's wire.
#[tokio::test]
async fn a_next_life_that_moved_a_fact_of_its_row_hides_no_other_workers_match() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let moves: [&dyn Fn(&mut WorkerFacts); 3] = [
        &|facts| facts.wire_modes = WireModes::GRPC,
        &|facts| facts.wire_modes = both,
        &|facts| {
            facts.vision = true;
            facts.models.push("model-b".to_owned());
        },
    ];
    for (at, moved) in moves.into_iter().enumerate() {
        let (mut bed, trees) = tree_bed();
        let store = Arc::clone(&bed.store);
        let speaking = |name: &str| {
            let objects = &bed.reads.objects;
            ready(&store, objects, name, MODEL, Role::Single, WireModes::HTTP)
        };
        let spoken = ["h0", "h1", "h2"].map(speaking);
        let http = |frame| constrained(frame, u32::from(WireModes::HTTP.bits()), None);
        let seven = hashed_as(1, 100, |facts| {
            facts.block_hashes.truncate(7);
            facts.prompt_tokens = 7 * 16;
        });
        let shorter = picked(&bed.ask(http(seven)).await);
        assert!(spoken.contains(&shorter), "a worker that speaks HTTP");
        let whole = hashed_as(2, 101, |facts| facts.tried.push(shorter.0));
        let deeper = picked(&bed.ask(http(whole)).await);
        assert_ne!(deeper, shorter);
        let tree = trees.token_tree(MODEL);
        let objects = &bed.reads.objects;
        let mut facts = objects.read_row(deeper).expect("the row").facts;
        facts.incarnation += 1;
        moved(&mut facts);
        let next = written_ready(&store, objects, facts);
        assert_ne!(next, deeper, "move {at}: a next life takes a new id");
        let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
        let Some(due) = due else {
            panic!("move {at}: a fact of the row moved, and the pass is due");
        };
        due.run();
        assert_eq!(tree.total_token_size(), ENTRY - SentTrees::PAGE, "{at}");
        let landed = picked(&bed.ask(http(hashed(3, 102))).await);
        assert_eq!(landed, shorter, "move {at}");
    }
}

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

/// When the total exceeds 32 bits here, the full match and prompt size both cap at `u32::MAX`.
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

/// Like a hash record, the tree predicts sends at decision time. Here `Busy` ends the lease.
#[tokio::test]
async fn a_decision_that_leaves_as_busy_has_written_its_entry_in_the_tree() {
    let fresh = |steps: Vec<Step>| lent_bed(preset("cache_aware", 1), steps).0;
    // Find a seed that would pick elsewhere without the first decision's entry.
    let late = picked(&fresh(Vec::new()).ask(hashed(1, 100)).await);
    let mut elsewhere = None;
    for seed in 101..=132 {
        if picked(&fresh(Vec::new()).ask(hashed(2, seed)).await) != late {
            elsewhere = Some(seed);
            break;
        }
    }
    let seed = elsewhere.expect("a seed that lands on another worker");
    // Exhaust the budget at the final clock read. Take both requests at the same initial instant.
    let steps = [Duration::ZERO, BUDGET, Duration::ZERO].map(Step::At);
    let mut bed = fresh(steps.into());
    let answer = bed.ask(hashed(1, 100)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.store.live(GATEWAY), 0);
    let next = picked(&bed.ask(hashed(2, seed)).await);
    assert_eq!(next, late, "the late decision's entry is followed");
}
