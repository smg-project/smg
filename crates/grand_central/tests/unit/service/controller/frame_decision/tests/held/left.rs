use smg_worker::kv_events::port::BatchOutcome;

use super::*;
use crate::{
    engine::{AdmissionResult, HashSeeds, PromptHashes},
    service::controller::{frame_decision::decide_encode, workers::worker_objects::WorkerObjects},
    store::{EncodeHandoff, EncodeOffer, Signals},
    worker_host::tests::{stored_chain, stored_state_group},
};

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

const BLOCK: u32 = 16;

const HEAD: u64 = 256;

const PROMPT: u64 = 2 * HEAD;

const LEFT: f64 = 4_096.0;

const WHOLE: f64 = 8_192.0;

fn sizing(capacity: u32) -> AppliedSpec {
    limited_by("sent.uncached_tokens", false, capacity)
}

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

fn in_flight(bed: &Bed, hand: &Hand, frame: proto::DecideRequest) -> Lease {
    let lease = leased(bed, frame);
    let word = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &word, Instant::now()).expect("the frame reads");
    lease
}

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

fn pair_sizing_spec(plan: &str, prefill_cap: u32, decode_cap: u32) -> AppliedSpec {
    let encode = if plan == "epd" {
        r#", "encode": "d""#
    } else {
        ""
    };
    let document = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{
            "p": {{
              "score": [
                {{ "least-load": {{ "mean_prefill_tokens": 64 }} }},
                {{ "prefix-affinity": {{ "spill": {{ "uncached_credit": false }} }} }}
              ],
              "pick": "best"
            }},
            "d": {{ "pick": "round-robin" }}
          }},
          "admissions": {{
            "batch": {{
              "load_limits": {{
                "prefill": [{{ "limit": {prefill_cap}, "metrics": [{{ "name": "sent.uncached_tokens" }}] }}],
                "decode": [{{ "limit": {decode_cap}, "metrics": [{{ "name": "sent.uncached_tokens" }}] }}]
              }},
              "scheduler": {{
                "retry_after_s": {{ "min": 1, "max": 2 }},
                "queues": [{{ "priority": -1, "size": 8, "timeout_ms": 60000 }}]
              }}
            }}
          }},
          "bindings": [{{
            "plan": "{plan}",
            "profile": {{ "prefill": "p", "decode": "d"{encode} }},
            "admission": "batch"
          }}]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    let served = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
    AppliedSpec::validate_in(&document, &served, &[])
        .expect("a controller takes sent.uncached_tokens on prefill and decode")
}

fn pair_holding_head(document: AppliedSpec, encode: bool) -> (Bed, WorkerId, WorkerId) {
    let head: Vec<u64> = (1..=HEAD).collect();
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(document).expect("above the unbound start");
    let add = |name: &str, role: Role| {
        let key = format!("http://{name}:8000");
        let handoff = match role {
            Role::Encode | Role::Prefill if encode => EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: role == Role::Encode,
                consumer: role == Role::Prefill,
                connector: Some("a".to_owned()),
                references: false,
                contract: None,
            },
            _ => EncodeOffer::default(),
        };
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            encode: handoff,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let prefill = add("p0", Role::Prefill);
    let decode = add("d0", Role::Decode);
    if encode {
        add("e0", Role::Encode);
    }
    assert_eq!(
        stored_chain(&tables, prefill, 1, &head),
        BatchOutcome::Applied
    );
    MemoryStore::set_term(&store, 1);
    ((store, objects), prefill, decode)
}

fn pair_prompt_of(id: u8, held: bool, ticket: Option<u64>, items: bool) -> proto::DecideRequest {
    let mut frame = prompt_of(id, held, ticket);
    let facts = frame.facts.as_mut().expect("the frame's facts");
    facts.phase = if items {
        proto::Phase::Encode.into()
    } else {
        proto::Phase::Prefill.into()
    };
    if items {
        frame.encode = Some(proto::EncodeItems {
            keys: vec![proto::Identity {
                form: Some(proto::identity::Form::Plain("item-a".to_owned())),
            }],
            one: None,
            references: false,
            decode_images: false,
        });
    }
    frame
}

fn pair_leased((store, objects): &Bed, frame: proto::DecideRequest, encode: bool) -> Lease {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = if encode {
            decide_encode(store, world, objects, &taken, &mut frames, &loads, &own)
        } else {
            decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
        };
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(store, world, objects, &taken, 1, &decision, booked)
    });
    filed
        .expect("the store files the leases")
        .expect("a pick")
        .0
}

fn pair_answered((store, objects): &Bed, frame: proto::DecideRequest, encode: bool) -> Decision {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let mut taken = taken_at(&request, GATEWAY, (now, now), None);
    taken.term = TERM;
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store
        .deciding(|world| {
            if encode {
                decide_encode(store, world, objects, &taken, &mut frames, &loads, &own)
            } else {
                decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
            }
        })
        .expect("the engine decides")
        .0
}

#[test]
fn a_pair_part_stands_at_prefill_tokens_left_and_decode_whole() {
    for (plan, encode) in [("pd-pair", false), ("epd", true)] {
        let spec = pair_sizing_spec(plan, 16_384, 32_768);
        let (bed, prefill, decode) = pair_holding_head(spec, encode);
        let store = &bed.0;
        let hand = open(store, GATEWAY);

        let lease = pair_leased(&bed, pair_prompt_of(1, true, None, encode), encode);
        assert_eq!(lease.booked, prefill, "{plan}");
        assert_eq!(
            booked_on(store),
            (vec![LEFT, WHOLE], 1),
            "{plan}: prefill booked at uncached, decode at whole"
        );
        let prefill_sent = sent(&lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(store, &hand, &prefill_sent, Instant::now())
            .expect("the frame reads");
        assert_eq!(
            swept(store),
            (vec![LEFT, WHOLE], 0),
            "{plan}: prefill sent at tokens left, decode counted whole at issue"
        );

        let whole = pair_leased(&bed, pair_prompt_of(2, false, None, encode), encode);
        assert_eq!(
            booked_on(store),
            (vec![LEFT + WHOLE, 2.0 * WHOLE], 1),
            "{plan}: unheld prompt books whole on both sides"
        );
        lifecycle::released(store, &hand, &a_released(whole.id.0)).expect("the frame reads");
        assert_eq!(
            booked_on(store),
            (vec![LEFT, 2.0 * WHOLE], 0),
            "{plan}: release drops prefill booking"
        );

        let prefill_end = proto::Completed {
            side: proto::Side::Prefill.into(),
            ..a_completed(lease.id.0, prefill)
        };
        completed(store, &hand, &prefill_end).expect("the frame reads");
        let decode_end = proto::Completed {
            side: proto::Side::Decode.into(),
            ..a_completed(lease.id.0, decode)
        };
        completed(store, &hand, &decode_end).expect("the frame reads");
        assert_eq!(swept(store).0[0], 0.0, "{plan}: prefill load back to zero");
    }
}

#[test]
fn a_held_pair_request_passes_where_a_prefill_part_of_tokens_left_ends() {
    let spec = pair_sizing_spec("pd-pair", 8_192, 32_768);
    let (bed, prefill, _) = pair_holding_head(spec, false);
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let first = pair_leased(&bed, pair_prompt_of(1, true, None, false), false);
    let first_sent = sent(&first, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &first_sent, Instant::now()).expect("the frame reads");
    let second = pair_leased(&bed, pair_prompt_of(2, true, None, false), false);
    let second_sent = sent(&second, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &second_sent, Instant::now()).expect("the frame reads");
    assert_eq!(swept(store), (vec![2.0 * LEFT, 2.0 * WHOLE], 0));

    let ticket = ticket_of(&pair_answered(
        &bed,
        pair_prompt_of(3, true, None, false),
        false,
    ));
    swept(store);
    let waits = pair_answered(&bed, pair_prompt_of(3, true, Some(ticket), false), false);
    assert_eq!(ticket_of(&waits), ticket, "the ticket waits on");

    let prefill_end = proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(first.id.0, prefill)
    };
    completed(store, &hand, &prefill_end).expect("the frame reads");
    swept(store);
    let turned = pair_answered(&bed, pair_prompt_of(3, true, Some(ticket), false), false);
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
}

#[test]
fn a_pair_counts_and_holds_at_its_prefill_estimate() {
    let spec = pair_sizing_spec("pd-pair", 4_096, 32_768);
    let (bed, prefill, _) = pair_holding_head(spec, false);
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let first = pair_leased(&bed, pair_prompt_of(1, true, None, false), false);
    let first_sent = sent(&first, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &first_sent, Instant::now()).expect("the frame reads");
    swept(store);
    let second = pair_answered(&bed, pair_prompt_of(2, false, None, false), false);
    assert!(
        matches!(second, Decision::Queue(_)),
        "over 4096 holds: {second:?}"
    );
    let mut judged = [0u64; 2];
    store.with_snapshot(|world| {
        world.front().admission_counts(|count| {
            if count.band == Some(-100) {
                match count.result {
                    AdmissionResult::Passed => judged[0] += count.count,
                    AdmissionResult::Held => judged[1] += count.count,
                    _ => {}
                }
            }
        });
    });
    assert_eq!(judged, [1, 1], "cached fits 4096, unheld over 4096");
    let prefill_end = proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(first.id.0, prefill)
    };
    completed(store, &hand, &prefill_end).expect("the frame reads");
}

#[test]
fn a_sized_pair_with_a_token_rate_limit_charges_and_books_at_its_estimate() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "p": {
          "score": [
            { "least-load": { "mean_prefill_tokens": 64 } },
            { "prefix-affinity": { "spill": { "uncached_credit": false } } }
          ],
          "pick": "best"
        },
        "d": { "pick": "round-robin" }
      },
      "admissions": {
        "batch": {
          "rate_limits": [{ "shared": true, "mode": "enforce", "tokens_per_minute": 10000, "burst_s": 60 }],
          "load_limits": {
            "prefill": [{ "limit": 16384, "metrics": [{ "name": "sent.uncached_tokens" }] }],
            "decode": [{ "limit": 32768, "metrics": [{ "name": "sent.uncached_tokens" }] }]
          },
          "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60000 }]
          }
        }
      },
      "bindings": [{
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "batch"
      }]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let served = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
    let spec = AppliedSpec::validate_in(&document, &served, &[]).expect("validates");
    let (bed, prefill, decode) = pair_holding_head(spec, false);
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let mut frame = pair_prompt_of(1, true, None, false);
    frame.body_tokens = 9_000;
    let lease = pair_leased(&bed, frame, false);
    assert_eq!(lease.booked, prefill);
    assert_eq!(booked_on(store), (vec![LEFT, WHOLE], 1));

    let mut second = pair_prompt_of(2, true, None, false);
    second.body_tokens = 9_000;
    let refused = pair_answered(&bed, second, false);
    assert!(
        matches!(refused, Decision::Shed(ref s) if s.reason == ShedReason::FlowLimit),
        "token rate debit must block a second request before settlement: {refused:?}"
    );

    let prefill_sent = sent(&lease, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &prefill_sent, Instant::now()).expect("the frame reads");
    assert_eq!(swept(store), (vec![LEFT, WHOLE], 0));

    let prefill_end = proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(lease.id.0, prefill)
    };
    completed(store, &hand, &prefill_end).expect("the frame reads");
    let decode_end = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(lease.id.0, decode)
    };
    completed(store, &hand, &decode_end).expect("the frame reads");
    assert_eq!(swept(store).0[0], 0.0);

    let mut third = pair_prompt_of(3, true, None, false);
    third.body_tokens = 9_000;
    let settled = pair_answered(&bed, third, false);
    assert!(
        settled.pick().is_some(),
        "completion settlement must restore token rate room: {settled:?}"
    );
}

#[test]
fn an_unmatched_pair_request_is_declined_not_held_on_a_saturated_limit() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "p": {
          "score": [
            { "least-load": { "mean_prefill_tokens": 64 } },
            { "prefix-affinity": { "spill": { "uncached_credit": false } } }
          ],
          "pick": "best"
        },
        "d": { "pick": "round-robin" }
      },
      "admissions": {
        "batch": {
          "load_limits": {
            "prefill": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }],
            "decode": [{ "limit": 32768, "metrics": [{ "name": "sent.uncached_tokens" }] }]
          },
          "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60000 }]
          }
        }
      },
      "bindings": [{
        "match": { "model": "model-http", "uncached_tokens": { "max": 4096 } },
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "batch"
      }]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let served = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
    let spec = AppliedSpec::validate_in(&document, &served, &[]).expect("validates");
    let (bed, _, _) = pair_holding_head(spec, false);

    let _first = pair_leased(&bed, pair_prompt_of(1, true, None, false), false);
    assert!(
        matches!(
            pair_answered(&bed, pair_prompt_of(2, true, None, false), false),
            Decision::Queue(_)
        ),
        "matched warm request queues on saturated prefill limit"
    );
    let cold = pair_answered(&bed, pair_prompt_of(3, false, None, false), false);
    assert!(
        matches!(cold, Decision::Shed(_)),
        "unmatched cold request must be declined, not queued: {cold:?}"
    );
}

#[test]
fn a_pair_frame_of_no_stated_block_size_is_sized_over_a_cache_group() {
    let spec = pair_sizing_spec("pd-pair", 16_384, 32_768);
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(spec).expect("above the unbound start");
    let add = |name: &str, role: Role| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let prefill = add("p0", Role::Prefill);
    let _decode = add("d0", Role::Decode);
    let head: Vec<u64> = (1..=HEAD).collect();
    assert_eq!(
        stored_chain(&tables, prefill, 1, &head),
        BatchOutcome::Applied
    );
    assert_eq!(
        stored_state_group(&tables, prefill, 2, (1, &head), 4 * BLOCK, &[200]),
        BatchOutcome::Applied
    );
    MemoryStore::set_term(&store, 1);

    let mut frame = pair_prompt_of(1, true, None, false);
    frame.facts.as_mut().expect("facts").block_size = 0;
    let bed = (Arc::clone(&store), objects);
    let lease = pair_leased(&bed, frame, false);
    assert_eq!(lease.booked, prefill);
    let expected_left = f64::from((u32::try_from(PROMPT).expect("prompt") - 200) * BLOCK);
    assert_eq!(
        booked_on(&store),
        (vec![expected_left, WHOLE], 1),
        "omitted block_size must use spec default for grouped cache lookup"
    );
}

#[test]
fn a_pair_sizing_step_ignores_an_ineligible_cached_prefill() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "view": { "labels": ["tier=fast"] },
      "profiles": {
        "p": {
          "score": [
            { "least-load": { "mean_prefill_tokens": 64 } },
            { "prefix-affinity": { "spill": { "uncached_credit": false } } }
          ],
          "pick": "best"
        },
        "d": { "pick": "round-robin" }
      },
      "admissions": {
        "batch": {
          "load_limits": {
            "prefill": [{ "limit": 16384, "metrics": [{ "name": "sent.uncached_tokens" }] }],
            "decode": [{ "limit": 32768, "metrics": [{ "name": "sent.uncached_tokens" }] }]
          },
          "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60000 }]
          }
        }
      },
      "bindings": [{
        "plan": "pd-pair",
        "labels": ["tier=fast"],
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "batch"
      }]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let served = Controller::served_catalog(StageRegistry::builtin())
        .holding_requests()
        .holding_labels();
    let spec = AppliedSpec::validate_in(&document, &served, &[]).expect("validates");
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(spec).expect("above the unbound start");
    let add = |name: &str, role: Role, fast: bool| {
        let key = format!("http://{name}:8000");
        let labels = if fast {
            [("tier".to_owned(), "fast".to_owned())].into()
        } else {
            Default::default()
        };
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            labels,
            dp_size: 1,
            max_running: Some(4),
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let cached = add("p0", Role::Prefill, false);
    let cold = add("p1", Role::Prefill, true);
    let _decode = add("d0", Role::Decode, true);
    let head: Vec<u64> = (1..=HEAD).collect();
    assert_eq!(
        stored_chain(&tables, cached, 1, &head),
        BatchOutcome::Applied
    );
    MemoryStore::set_term(&store, 1);

    let bed = (Arc::clone(&store), objects);
    let lease = pair_leased(&bed, pair_prompt_of(1, true, None, false), false);
    assert_eq!(lease.booked, cold);
    assert_eq!(
        booked_on(&store),
        (vec![WHOLE, WHOLE], 1),
        "ineligible cached prefill must not reduce sized booking"
    );
}

#[test]
fn a_pair_sizing_step_credits_a_shallower_eligible_cached_prefill() {
    for (plan, encode) in [("pd-pair", false), ("epd", true)] {
        let encode_profile = if encode { r#", "encode": "d""# } else { "" };
        let document = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "view": {{ "labels": ["tier=fast"] }},
              "profiles": {{
                "p": {{
                  "score": [
                    {{ "least-load": {{ "mean_prefill_tokens": 64 }} }},
                    {{ "prefix-affinity": {{ "spill": {{ "uncached_credit": false }} }} }}
                  ],
                  "pick": "best"
                }},
                "d": {{ "pick": "round-robin" }}
              }},
              "admissions": {{
                "batch": {{
                  "load_limits": {{
                    "prefill": [{{ "limit": 16384, "metrics": [{{ "name": "sent.uncached_tokens" }}] }}],
                    "decode": [{{ "limit": 32768, "metrics": [{{ "name": "sent.uncached_tokens" }}] }}]
                  }},
                  "scheduler": {{
                    "retry_after_s": {{ "min": 1, "max": 2 }},
                    "queues": [{{ "priority": -1, "size": 8, "timeout_ms": 60000 }}]
                  }}
                }}
              }},
              "bindings": [{{
                "plan": "{plan}",
                "labels": ["tier=fast"],
                "profile": {{ "prefill": "p", "decode": "d"{encode_profile} }},
                "admission": "batch"
              }}]
            }}"#
        );
        let document: PolicySpec =
            serde_json::from_str(&document).expect("a document of this build");
        let served = Controller::served_catalog(StageRegistry::builtin())
            .holding_requests()
            .holding_labels();
        let spec = AppliedSpec::validate_in(&document, &served, &[]).expect("validates");
        let store = Arc::new(MemoryStore::new());
        let workers = WorkerObjects::new(Arc::clone(&store));
        store.lend_cache_indexes(workers.cache_indexes());
        let (objects, tables) = (workers.holder(), workers.kv_tables());
        store.apply(spec).expect("above the unbound start");
        let add = |name: &str, role: Role, fast: bool| {
            let key = format!("http://{name}:8000");
            let labels = if fast {
                [("tier".to_owned(), "fast".to_owned())].into()
            } else {
                Default::default()
            };
            let handoff = match role {
                Role::Encode | Role::Prefill if encode => EncodeOffer {
                    handoff: EncodeHandoff::Push,
                    producer: role == Role::Encode,
                    consumer: role == Role::Prefill,
                    connector: Some("a".to_owned()),
                    references: false,
                    contract: None,
                },
                _ => EncodeOffer::default(),
            };
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                engine_kind: "one".to_owned(),
                incarnation: 1,
                role,
                wire_modes: WireModes::HTTP,
                models: vec![BOOKED.to_owned()],
                labels,
                dp_size: 1,
                max_running: Some(4),
                encode: handoff,
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            };
            written_ready(&store, &objects, facts)
        };
        let deeper_ineligible = add("p0", Role::Prefill, false);
        let shallower_eligible = add("p1", Role::Prefill, true);
        let _cold_eligible = add("p2", Role::Prefill, true);
        let _decode = add("d0", Role::Decode, true);
        if encode {
            add("e0", Role::Encode, true);
        }
        let head: Vec<u64> = (1..=HEAD).collect();
        let half = HEAD / 2;
        assert_eq!(
            stored_chain(&tables, deeper_ineligible, 1, &head),
            BatchOutcome::Applied
        );
        assert_eq!(
            stored_chain(
                &tables,
                shallower_eligible,
                1,
                &head[..usize::try_from(half).expect("half")]
            ),
            BatchOutcome::Applied
        );
        MemoryStore::set_term(&store, 1);

        let bed = (Arc::clone(&store), objects);
        let lease = pair_leased(&bed, pair_prompt_of(1, true, None, encode), encode);
        assert_eq!(lease.booked, shallower_eligible, "{plan}");
        let expected_left = f64::from(
            (u32::try_from(PROMPT).expect("prompt") - u32::try_from(half).expect("half")) * BLOCK,
        );
        assert_eq!(expected_left, 6_144.0);
        assert_eq!(
            booked_on(&store),
            (vec![expected_left, WHOLE], 1),
            "{plan}: shallower eligible prefill must still receive cache credit when deeper holder is ineligible"
        );
    }
}

#[test]
fn a_native_hard_exclusion_excludes_cached_holder_from_sized_admission() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: BOOKED.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("valid native capabilities");

    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store
        .apply(sizing(16_384))
        .expect("above the unbound start");
    let make_worker = |key: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            wire_modes: WireModes::GRPC,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            encoded.clone(),
        );
        written_ready(&store, &objects, facts)
    };
    let cached = make_worker("grpc://events-cached:50051");
    let cold = make_worker("grpc://events-cold:50051");
    let head: Vec<u64> = (1..=HEAD).collect();
    assert_eq!(
        stored_chain(&tables, cached, 1, &head),
        BatchOutcome::Applied
    );
    MemoryStore::set_term(&store, 1);
    let _hand = open(&store, GATEWAY);

    let mut frame = prompt_of(1, true, None);
    frame.demands = Some(proto::Demands {
        native_realtime: true,
        ..proto::Demands::default()
    });
    frame.tried_engines = vec![cached.0];
    frame.facts.as_mut().expect("facts").attempt = 0;

    let bed = (Arc::clone(&store), objects);
    let lease = leased(&bed, frame);
    assert_eq!(
        lease.booked, cold,
        "must route to the cold unexcluded worker"
    );
    assert_eq!(
        booked_on(&store),
        (vec![WHOLE], 1),
        "cold worker must be booked for all 8,192 uncached tokens, not credited for excluded holder"
    );
}
