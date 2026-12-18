//! For `single`, `sent.uncached_tokens` charges the prompt length less the longest prefix
//! held according to the cache-event index. Filing books that estimate. Dispatch converts
//! the booking to a send. Dispatch and completion must use the same count from the lease
//! record. After dispatch, the limit reflects completion on the next sweep.

use smg_worker::kv_events::port::BatchOutcome;

use super::*;
use crate::{
    engine::{HashSeeds, PromptHashes},
    service::controller::workers::worker_objects::WorkerObjects,
    store::Signals,
    worker_host::tests::stored_chain,
};

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// The tokens of one block of a case's prompt.
const BLOCK: u32 = 16;

/// The blocks that the cases' one worker holds, from the root.
const HEAD: u64 = 256;

/// Prompt length in blocks.
const PROMPT: u64 = 2 * HEAD;

/// Uncached tokens for a half-cached prompt.
const LEFT: f64 = 4_096.0;

/// Tokens per prompt.
const WHOLE: f64 = 8_192.0;

/// `holding_with` queues negative priorities. Here `capacity` is uncached tokens per worker.
fn sizing(capacity: u32) -> AppliedSpec {
    limited_by("sent.uncached_tokens", false, capacity)
}

/// With `credit`, the profile counts a send to a holder by the tokens left to prefill.
fn limited_by(used: &str, credit: bool, capacity: u32) -> AppliedSpec {
    let document = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{ "p": {{
            "score": [
              {{ "least-load": {{ "mean_prefill_tokens": 64 }} }},
              {{ "prefix-affinity": {{ "spill": {{ "uncached_credit": {credit} }} }} }}
            ],
            "pick": "best"
          }} }},
          "bindings": [{{ "profile": "p" }}]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    let load_limits = serde_json::json!({
        "single": [{ "limit": capacity, "metrics": [{ "name": used }] }]
    });
    let served = Controller::served_catalog(StageRegistry::builtin());
    holding_with(document, load_limits, served)
}

fn holding_a_head(capacity: u32) -> (Bed, WorkerId) {
    let head: Vec<u64> = (1..=HEAD).collect();
    holding_a_chain(capacity, &head)
}

fn holding_a_chain(capacity: u32, chain: &[u64]) -> (Bed, WorkerId) {
    holding_under(sizing(capacity), chain)
}

/// The store shares the holder's cache indexes. `chain` starts at the root.
fn holding_under(document: AppliedSpec, chain: &[u64]) -> (Bed, WorkerId) {
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(document).expect("above the unbound start");
    let key = "http://events:8000".to_owned();
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        wire_modes: WireModes::HTTP,
        models: vec![BOOKED.to_owned()],
        dp_size: 1,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    };
    let worker = written_ready(&store, &objects, facts);
    assert_eq!(
        stored_chain(&tables, worker, 1, chain),
        BatchOutcome::Applied
    );
    MemoryStore::set_term(&store, 1);
    ((store, objects), worker)
}

/// Use the gateway's prompt hashing with `size` tokens per block for this model.
fn cut_at(tokens: &[u32], size: u32) -> Vec<u64> {
    let spec = sizing(1);
    let hashes =
        PromptHashes::under_document(&spec, Some(size), Some(tokens), None, HashSeeds::PLAIN);
    let mut facts = RequestFacts::default();
    hashes.write_to(&mut facts);
    facts.block_hashes.to_vec()
}

fn cut_frame(id: u8, tokens: &[u32], size: u32) -> proto::DecideRequest {
    let mut frame = frame_of(id, None);
    let facts = frame.facts.as_mut().expect("the frame's facts");
    facts.block_hashes = cut_at(tokens, size);
    facts.hash_kind = proto::HashKind::Token.into();
    facts.block_size = size;
    facts.namespace_seed = HashSeeds::PLAIN.partition;
    facts.prompt_tokens = u32::try_from(tokens.len()).expect("a short prompt");
    frame
}

/// Like `cut_frame`, this inherits priority -100 and hold support from `frame_of`.
/// With `held`, the prompt starts with the stored chain and ends with request-specific hashes.
fn prompt_of(id: u8, held: bool, ticket: Option<u64>) -> proto::DecideRequest {
    let own = 1_000 * u64::from(id);
    let head = if held { 1..=HEAD } else { own + 1..=own + HEAD };
    let mut frame = frame_of(id, ticket);
    let facts = frame.facts.as_mut().expect("the frame's facts");
    facts.block_hashes = head.chain(own + HEAD + 1..=own + PROMPT).collect();
    facts.hash_kind = proto::HashKind::Token.into();
    facts.prompt_tokens = u32::try_from(PROMPT).expect("a few blocks") * BLOCK;
    frame
}

/// Requires a pick that can be filed under term 1.
fn leased((store, objects): &Bed, frame: proto::DecideRequest) -> Lease {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, objects, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the lease").expect("a pick")
}

/// Dispatch targets the first worker in the pick.
fn in_flight(bed: &Bed, hand: &Hand, frame: proto::DecideRequest) -> Lease {
    let lease = leased(bed, frame);
    let word = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &word, Instant::now()).expect("the frame reads");
    lease
}

/// The controller's tick refreshes each worker's contribution to the limit.
fn swept(store: &MemoryStore) -> (Vec<f64>, usize) {
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    booked_on(store)
}

#[test]
fn a_part_stands_at_the_tokens_left_from_its_filing_to_its_leases_end() {
    let (bed, worker) = holding_a_head(16_384);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = leased(&bed, prompt_of(1, true, None));
    assert_eq!(lease.booked, worker, "its one worker");
    assert_eq!(booked_on(store), (vec![LEFT], 1), "booked at its estimate");
    let word = a_dispatched(lease.id.0);
    lifecycle::dispatched(store, &hand, &word, Instant::now()).expect("the frame reads");
    assert_eq!(swept(store), (vec![LEFT], 0), "sent at the tokens left");

    let whole = leased(&bed, prompt_of(2, false, None));
    assert_eq!(booked_on(store), (vec![LEFT + WHOLE], 1), "nobody holds it");
    lifecycle::released(store, &hand, &a_released(whole.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![LEFT], 0), "a release ends its part");

    completed(store, &hand, &a_completed(lease.id.0, lease.booked)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![LEFT], 0), "an end restates nothing");
    assert_eq!(swept(store), (vec![0.0], 0), "the upkeep reads the end");
}

#[test]
fn a_singles_send_counts_the_tokens_left_under_any_side_its_frame_names() {
    let sides = [
        proto::Side::Single,
        proto::Side::Prefill,
        proto::Side::Decode,
        proto::Side::Encode,
    ];
    for side in sides {
        let (bed, _) = holding_a_head(16_384);
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = leased(&bed, prompt_of(1, true, None));
        let word = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(lease.id.0)
        };
        lifecycle::dispatched(store, &hand, &word, Instant::now()).expect("the frame reads");
        assert_eq!(
            swept(store),
            (vec![LEFT], 0),
            "{side:?}: sent at the tokens left"
        );

        completed(store, &hand, &a_completed(lease.id.0, lease.booked)).expect("the frame reads");
        assert_eq!(
            swept(store),
            (vec![0.0], 0),
            "{side:?}: its end gives that back"
        );
    }
}

/// Two half-cached prompts fill the limit until the sweep after the first completion.
#[test]
fn a_held_request_passes_where_a_part_of_tokens_left_ends() {
    let (bed, _) = holding_a_head(8_192);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = in_flight(&bed, &hand, prompt_of(1, true, None));
    in_flight(&bed, &hand, prompt_of(2, true, None));
    assert_eq!(swept(store), (vec![2.0 * LEFT], 0), "both are in flight");
    let ticket = ticket_of(&answered(&bed, prompt_of(3, true, None), GATEWAY, false));
    swept(store);
    let waits = answered(&bed, prompt_of(3, true, Some(ticket)), GATEWAY, false);
    assert_eq!(ticket_of(&waits), ticket, "the ticket waits on");

    completed(store, &hand, &a_completed(first.id.0, first.booked)).expect("the frame reads");
    swept(store);
    let turned = answered(&bed, prompt_of(3, true, Some(ticket)), GATEWAY, false);
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
}

/// Without a known model block size, the gateway uses the spec's default of 16 tokens here.
/// Those hashes miss the stored 32-token blocks, so the store records no send of that prefix.
#[test]
fn a_frame_cut_at_another_block_size_counts_whole() {
    let tokens: Vec<u32> = (0..4_096).collect();
    let stored = cut_at(&tokens[..2_048], 32);
    assert_eq!(stored.len(), 64, "the first half, in blocks of 32 tokens");
    let (bed, worker) = holding_a_chain(16_384, &stored);
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let other = leased(&bed, cut_frame(1, &tokens, 16));
    assert_eq!(other.booked, worker, "its one worker");
    assert_eq!(booked_on(store), (vec![4_096.0], 1), "booked whole");
    let word = a_dispatched(other.id.0);
    lifecycle::dispatched(store, &hand, &word, Instant::now()).expect("the frame reads");
    assert_eq!(swept(store), (vec![4_096.0], 0), "sent whole");
    completed(store, &hand, &a_completed(other.id.0, other.booked)).expect("the frame reads");
    assert_eq!(swept(store), (vec![0.0], 0), "the upkeep reads the end");

    leased(&bed, cut_frame(2, &tokens, 32));
    assert_eq!(booked_on(store), (vec![2_048.0], 1), "its half is held");
}

/// Subtracting the full prompt would also erase the other request's half.
#[test]
fn the_end_of_a_send_to_a_holder_gives_back_the_tokens_left() {
    let (bed, _) = holding_a_head(16_384);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = in_flight(&bed, &hand, prompt_of(1, true, None));
    in_flight(&bed, &hand, prompt_of(2, true, None));
    assert_eq!(swept(store), (vec![2.0 * LEFT], 0), "both are in flight");

    completed(store, &hand, &a_completed(first.id.0, first.booked)).expect("the frame reads");
    let unmoved = (vec![2.0 * LEFT], 0);
    assert_eq!(booked_on(store), unmoved, "an end restates nothing");
    assert_eq!(swept(store), (vec![LEFT], 0), "the second's half stands");

    // Completion without dispatch ends a booking but must not subtract a send.
    let unsent = leased(&bed, prompt_of(3, true, None));
    assert_eq!(booked_on(store), (vec![2.0 * LEFT], 1), "a send and a part");
    completed(store, &hand, &a_completed(unsent.id.0, unsent.booked)).expect("the frame reads");
    assert_eq!(swept(store), (vec![LEFT], 0), "the second's half counts on");
}

/// No `Completed` follows a gateway's release after dispatch, so `Released` must subtract
/// the same token count as the send.
#[test]
fn a_release_behind_its_dispatch_gives_back_the_tokens_left() {
    let (bed, _) = holding_a_head(16_384);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = in_flight(&bed, &hand, prompt_of(1, true, None));
    let second = in_flight(&bed, &hand, prompt_of(2, true, None));
    in_flight(&bed, &hand, prompt_of(3, true, None));
    assert_eq!(swept(store), (vec![3.0 * LEFT], 0), "three are in flight");

    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(swept(store), (vec![2.0 * LEFT], 0), "two halves stand");
    completed(store, &hand, &a_completed(second.id.0, second.booked)).expect("the frame reads");
    assert_eq!(swept(store), (vec![LEFT], 0), "the third's half stands");
}

/// The `sent.tokens` limit counts whole prompts even when the profile credits cached tokens.
#[test]
fn a_load_limit_of_whole_sends_reads_whole_under_a_profile_that_credits() {
    let head: Vec<u64> = (1..=HEAD).collect();
    let (bed, _) = holding_under(limited_by("sent.tokens", true, 32_768), &head);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = in_flight(&bed, &hand, prompt_of(1, true, None));
    in_flight(&bed, &hand, prompt_of(2, true, None));
    assert_eq!(swept(store), (vec![2.0 * WHOLE], 0), "both count whole");

    completed(store, &hand, &a_completed(first.id.0, first.booked)).expect("the frame reads");
    assert_eq!(swept(store), (vec![WHOLE], 0), "one whole prompt stands");
}
