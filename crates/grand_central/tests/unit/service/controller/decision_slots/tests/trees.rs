//! The cases of a replica's own trees of sent prefixes at a decision. Under
//! a tree index a served request that is named its rows reads no record of
//! sent prefixes. It lands where its prefix was sent by the tree its
//! replica keeps and lends its engine, in which its frame names its entry
//! by its block hashes.

use smg_worker::model_card::ModelCard;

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

/// A worker's next life that its leader writes is no removal, and the holder
/// tells the trees nothing. A worker is registered again with a second model
/// beside its first: by the store's rule another worker, under a new id,
/// though its engine never restarted. The tick finds no work, the tree
/// holds the address's entry on, and the next request of its prefix lands
/// on the next life, as it does under the trees a gateway lends its
/// engine.
///
/// The old life's row holds its engine's id among its labels, as a health
/// loop's read writes it. The next life takes its own labels whole and
/// states none: that label is no fact the two lives are compared by.
#[tokio::test]
async fn a_next_life_at_its_address_keeps_what_the_address_was_sent() {
    let (mut bed, trees) = tree_bed();
    let sent = picked(&bed.ask(hashed(1, 100)).await);
    let tree = trees.token_tree(MODEL);
    assert_eq!(tree.total_token_size(), ENTRY);
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let mut facts = objects.read_row(sent).expect("the row").facts;
    let told = ("kv_engine_id".to_owned(), "engine-1".to_owned());
    facts.labels.extend([told]);
    let in_place = written_ready(store, objects, facts.clone());
    assert_eq!(in_place, sent, "a label moves no life");
    facts.labels.remove("kv_engine_id");
    facts.incarnation += 1;
    facts.models.push("model-b".to_owned());
    let next = written_ready(store, objects, facts);
    assert_ne!(next, sent, "another worker's next life takes a new id");
    // The pass, as the presence sweep's tick asks it: no address left.
    let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
    assert!(due.is_none(), "a next life tells the trees nothing");
    assert_eq!(tree.total_token_size(), ENTRY);
    assert_eq!(picked(&bed.ask(hashed(2, 101)).await), next);
}

/// A next life that left a model's list is told to the trees as a worker
/// that left is. Its entries there would name nobody and hide another
/// worker's shorter match: a match answers the tenants of its deepest node
/// alone. One worker holds the first seven blocks of a prompt and another
/// all eight. The second is registered again serving another model alone.
/// The next pass takes its entries out, and the next request of the prompt
/// lands on the worker that holds seven blocks: a lease books that worker,
/// so load alone would send the request to another.
#[tokio::test]
async fn a_next_life_that_left_the_model_hides_no_other_workers_match() {
    let (mut bed, trees) = tree_bed();
    let (shorter, deeper) = seven_and_eight(&mut bed).await;
    leaves_the_model(&mut bed, &trees, deeper, shorter).await;
}

/// Two workers of `bed` that were sent one prompt: the first holds its
/// first seven blocks, and the second all eight.
async fn seven_and_eight(bed: &mut Bed) -> (WorkerId, WorkerId) {
    let seven = hashed_as(1, 100, |facts| {
        facts.block_hashes.truncate(7);
        facts.prompt_tokens = 7 * 16;
    });
    let shorter = picked(&bed.ask(seven).await);
    // The whole prompt, held away from that worker as a retry is.
    let whole = hashed_as(2, 101, |facts| facts.tried.push(shorter.0));
    let deeper = picked(&bed.ask(whole).await);
    assert_ne!(deeper, shorter);
    (shorter, deeper)
}

/// `deeper`, which holds all eight blocks of the case's prompt, is
/// registered again serving another model alone: another worker's next
/// life, which left the list of [`MODEL`] ([`told_as_left`]).
async fn leaves_the_model(bed: &mut Bed, trees: &SentTrees, deeper: WorkerId, shorter: WorkerId) {
    let another = |facts: &mut WorkerFacts| facts.models = vec!["model-b".to_owned()];
    told_as_left(bed, trees, deeper, shorter, another).await;
}

/// `deeper`, which holds all eight blocks of the case's prompt, is
/// registered again with its row as `moved` leaves it: another worker's
/// next life, which the holder tells the trees. Their next pass takes its
/// entries out, so the tree holds what `shorter` holds, the first seven
/// blocks, and the next request of the prompt lands on `shorter`.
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
    // The pass, as the presence sweep's tick asks it.
    let due = store.deciding(|world| trees.due(world.spec(), Instant::now()));
    due.expect("the next life is told to the trees").run();
    assert_eq!(tree.total_token_size(), ENTRY - SentTrees::PAGE);
    assert_eq!(picked(&bed.ask(hashed(3, 102)).await), shorter);
}

/// The registry writes a worker's lists from its registration, and a
/// refresh of its cards moves none. So a next life is held to the models
/// its old life's row stated, not to the cards its object serves at that
/// minute. One worker holds the first seven blocks of a prompt and another
/// all eight. The second's cards are refreshed to another model alone, and
/// the registry lists it under [`MODEL`] on. It is then registered again
/// serving that other model alone: it left the list of [`MODEL`]
/// ([`leaves_the_model`]).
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

/// An engine id that states no value is a label of its worker's object,
/// where a binding's selector can name its key. So two lives are compared
/// by it as by every label. One worker holds the first seven blocks of a
/// prompt and another all eight. The second's row holds the key with no
/// value, written in place. Its next life serves a second model and
/// states the key no more: the next pass takes its entries out, and the
/// next request of the prompt lands on the worker that holds seven
/// blocks.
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

/// A worker that lists no card stands in the list of the model that its
/// `model_id` label states: the registry lists it there. Its next life
/// under a card of another model left that list, and is told to the trees
/// as the next life above is. One worker holds the first seven blocks of
/// a prompt, and the worker with no card all eight: the whole prompt is
/// held away from every other worker, as a retry holds it.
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
    // The whole prompt, held away from every worker that lists a card.
    let carded: Vec<_> = bed.workers.iter().map(|worker| worker.0).collect();
    let whole = hashed_as(2, 101, |facts| facts.tried.extend(carded));
    assert_eq!(picked(&bed.ask(whole).await), bare);
    leaves_the_model(&mut bed, &trees, bare, shorter).await;
}

/// A worker that lists no card and states no model stands under the
/// wildcard, which is no model's list: a request that names the wildcard
/// is decided over every worker. Its next life that states its first
/// model left no list, so the holder tells the trees nothing. The tick
/// finds no work, and what the address was sent under that model ahead of
/// the tick stands: the next request of the prefix lands on it.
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
    // The whole prompt, held away from every worker of the bed's own.
    let carded: Vec<_> = bed.workers.iter().map(|worker| worker.0).collect();
    let whole = hashed_as(1, 100, |facts| facts.tried.extend(carded));
    assert_eq!(picked(&bed.ask(whole).await), named);
    let tree = trees.token_tree(MODEL);
    assert_eq!(tree.total_token_size(), ENTRY);
    // The pass, as the presence sweep's tick asks it: no address left.
    let due = bed
        .store
        .deciding(|world| trees.due(world.spec(), Instant::now()));
    assert!(due.is_none(), "the wildcard's list is no model's");
    assert_eq!(tree.total_token_size(), ENTRY);
    assert_eq!(picked(&bed.ask(hashed(2, 101)).await), named);
}

/// A next life that moves another fact of its row than its models is told
/// to the trees as one that left a list is. A request's places are read by
/// such a fact, so a request that took the old life can find the next no
/// place: its entries would hide another worker's shorter match from that
/// request. Three workers speak HTTP, and each frame of the case states
/// that wire. One worker holds the first seven blocks of a prompt and
/// another all eight. The second is registered again with one fact moved:
/// on gRPC alone, on gRPC beside HTTP, which moves the wire its object
/// speaks, and as a worker that takes images, with a second model. Each
/// time the next pass takes its entries out, and the next request of the
/// prompt lands on the worker that holds seven blocks: a lease books that
/// worker, so load alone would send the request to another.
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
        // The whole prompt, held away from that worker as a retry is.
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
        // The pass, as the presence sweep's tick asks it.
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
