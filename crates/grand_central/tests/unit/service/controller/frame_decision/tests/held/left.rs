//! The cases of a controller's load limit that reads the tokens left to
//! prefill (`sent.uncached_tokens`), on the `single` side. The standalone
//! service takes the name through its own catalog
//! ([`Controller::served_catalog`]). A request's part is its estimate: its
//! prompt's tokens less what the deepest holder holds of them, by the
//! controller's own index of cache events. The part stands booked from its
//! filing, counts as a send from its gateway's `Dispatched` frame at the
//! same tokens, and leaves the load limit where its lease ends.

use smg_worker::kv_events::port::BatchOutcome;

use super::*;
use crate::{
    engine::{HashSeeds, PromptHashes},
    service::controller::workers::worker_objects::WorkerObjects,
    store::Signals,
    worker_host::tests::stored_chain,
};

/// A store and the holder of its worker objects.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// The tokens of one block of a case's prompt.
const BLOCK: u32 = 16;

/// The blocks that the cases' one worker holds, from the root.
const HEAD: u64 = 256;

/// The blocks of a case's prompt: twice the worker's.
const PROMPT: u64 = 2 * HEAD;

/// The tokens that a prompt leaves to prefill where its worker holds its
/// first half.
const LEFT: f64 = 4_096.0;

/// The tokens of a whole prompt.
const WHOLE: f64 = 8_192.0;

/// A document of one profile that reads who holds a prompt, with an
/// admission that holds every band under zero ([`holding_with`]). Its one
/// load limit, of the `single` side, reads the tokens left to prefill:
/// `capacity` of them a worker. It is validated over the catalog that the
/// standalone service serves under.
fn sizing(capacity: u32) -> AppliedSpec {
    limited_by("sent.uncached_tokens", false, capacity)
}

/// [`sizing`]'s document, whose one load limit reads the metric `used`, and
/// whose profile credits a send to a holder with the tokens left where
/// `credit` (`spill.uncached_credit`).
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

/// [`holding_a_chain`] of [`HEAD`] blocks, which the cases' prompts name by
/// their numbers.
fn holding_a_head(capacity: u32) -> (Bed, WorkerId) {
    let head: Vec<u64> = (1..=HEAD).collect();
    holding_a_chain(capacity, &head)
}

/// [`holding_under`] of [`sizing`]'s document.
fn holding_a_chain(capacity: u32, chain: &[u64]) -> (Bed, WorkerId) {
    holding_under(sizing(capacity), chain)
}

/// A store under `document` with one worker that reports cache events. The
/// store is lent its holder's indexes, as a controller's build lends them,
/// and that index says that the worker stored the chain of blocks `chain`,
/// from the root.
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

/// The block hashes of `tokens` cut at `size` tokens a block, as a host
/// hashes a prompt of token ids under the cases' document: the hashing a
/// frame's maker runs, by the size its host knows for the model.
fn cut_at(tokens: &[u32], size: u32) -> Vec<u64> {
    let spec = sizing(1);
    let hashes =
        PromptHashes::under_document(&spec, Some(size), Some(tokens), None, HashSeeds::PLAIN);
    let mut facts = RequestFacts::default();
    hashes.write_to(&mut facts);
    facts.block_hashes.to_vec()
}

/// The frame of request `id` in the band -100, from a host that holds
/// requests: the prompt `tokens`, cut at `size` tokens a block.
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

/// The frame of request `id` in the band -100, from a host that holds
/// requests, which states `ticket`. Its prompt is [`PROMPT`] blocks hashed
/// by token: the stored chain's where `held`, then blocks of its own.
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

/// The lease of `frame`'s pick, decided and filed under term 1 as a
/// deciding thread does behind [`decide`].
fn leased((store, objects): &Bed, frame: proto::DecideRequest) -> Lease {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the lease").expect("a pick")
}

/// [`leased`], then dispatched by its gateway's frame on its pick's first
/// target: a request in flight.
fn in_flight(bed: &Bed, hand: &Hand, frame: proto::DecideRequest) -> Lease {
    let lease = leased(bed, frame);
    let word = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &word, Instant::now()).expect("the frame reads");
    lease
}

/// What the load limit reads behind the engine's upkeep, which a
/// controller's tick runs: it restates each worker's part.
fn swept(store: &MemoryStore) -> (Vec<f64>, usize) {
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    booked_on(store)
}

/// A request's part stands at its estimate from its filing to its lease's
/// end. The controller's index says that the one worker holds the first
/// half of the prompt: the part books the half left, and not the whole
/// prompt. The gateway's `Dispatched` frame counts the send at the same
/// tokens, by what the lease's record keeps of its pick. A prompt that
/// nobody holds books whole. The `Completed` frame restates nothing, and
/// the upkeep behind it reads the load limit less that send.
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

/// A single's send counts at the tokens left and ends its booking under any side its frame
/// names, and its end gives that back: the counts take it as a single's.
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

/// A held request passes where a part of tokens left ends. The load limit
/// has room for one whole prompt. Two requests whose head the worker holds
/// fit by their estimates alone, and are sent. A third takes a ticket,
/// which waits on behind an upkeep. The first lease's `Completed` frame
/// and one upkeep later, the same ticket is answered a pick.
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

/// A frame whose blocks are cut at another size than the index's counts
/// whole. The worker stored the first half of a prompt in blocks of 32
/// tokens. A frame that hashes the prompt by 16 tokens, as a gateway that
/// learned no size of the model's does, states blocks that the index does
/// not hold. Its part books whole, and its `Dispatched` frame counts the
/// send whole: the store's record holds no send of that prefix. The same
/// prompt cut at 32 tokens books the half left.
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

/// The end of a send gives back what the send put in. The worker holds the
/// first half of two prompts, and both requests are in flight: the load
/// limit reads the half left of each. The first lease's `Completed` frame
/// restates nothing, and the upkeep behind it reads the second request's
/// half. The file lends the end what its record keeps of the pick's
/// statement, as it lends the dispatch. An end that read no holding took
/// the whole prompt out, and the load limit then read nothing of the
/// request in flight.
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

    // An end that no dispatch came ahead of ends no send: no count took it,
    // and it takes nothing of the request in flight.
    let unsent = leased(&bed, prompt_of(3, true, None));
    assert_eq!(booked_on(store), (vec![2.0 * LEFT], 1), "a send and a part");
    completed(store, &hand, &a_completed(unsent.id.0, unsent.booked)).expect("the frame reads");
    assert_eq!(swept(store), (vec![LEFT], 0), "the second's half counts on");
}

/// A release that finds its lease dispatched gives back the same. No
/// `Completed` frame follows a gateway's `Released` frame behind its own
/// `Dispatched`, so that release ends the send, by the tokens the dispatch
/// counted. Three requests whose head the worker holds are in flight. One
/// is released and one completes: the load limit reads the third's half.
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

/// A load limit of whole sends reads each end whole under a profile that
/// credits. The profile writes `spill.uncached_credit: true`, and the load
/// limit reads `sent.tokens`: its count takes each send whole, whatever
/// the profile's own count credits. Two requests whose head the worker
/// holds count two whole prompts, and the first's end leaves one.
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
