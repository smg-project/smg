//! A served encode request's prefill under the uncached credit. Its pick
//! states what its prefill holds, as a pair's does, and the count of sends
//! takes the prefill's dispatch less that share. The pair's case is
//! `a_served_pairs_prefill_sent_to_a_holder_counts_the_prompt_left_to_prefill`,
//! one folder up.

use std::{sync::Arc, time::Instant};

use super::{super::sent, encode_frame, holder, member, sessions::leased_encode, GATEWAY};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::view::{Candidate, RequestFacts, Role, WorkerId},
    service::{
        controller::{
            decision_slots::tests::encode::PUSHING,
            lifecycle::{self, tests::open},
        },
        proto,
    },
    store::MemoryStore,
};

/// The encode plan of the case: the prefills' `least-load` reads their
/// count of sends under a mean prefill of 64 tokens, beside a
/// `prefix-affinity` that writes `spill.uncached_credit`. The decodes and
/// the encoders are drawn.
fn crediting_encode_plan() -> AppliedSpec {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "encoders": { "pick": "random" },
            "prefills": {
              "score": [
                { "least-load": { "mean_prefill_tokens": 64 } },
                { "prefix-affinity": { "spill": { "uncached_credit": true } } }
              ],
              "pick": "best"
            },
            "decodes": { "pick": "random" }
          },
          "bindings": [
            { "plan": "epd",
              "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" } }
          ]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    AppliedSpec::validate(&document).expect("the document validates")
}

/// A served encode request's prefill sent to a worker that holds the
/// request's head counts the prompt left to prefill, under a document that
/// writes the uncached credit: its pick states what its prefill holds, the
/// prefill side's record keeps the statement, and the prefill's dispatch
/// is lent it. The first request meets no holder: it states a miss of its
/// blocks, and its prefill counts whole. The second states the same head
/// and as much again behind it, and its prefill counts the half left. A
/// pick states nothing of a decode: each decode's send counts whole. Each
/// request's item takes the one encoder, whose send no count takes.
#[test]
fn a_served_encode_requests_prefill_sent_to_a_holder_counts_the_prompt_left_to_prefill() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting_encode_plan())
        .expect("above the unbound start");
    let prefill = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let decode = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let encoder = member(&store, &objects, "e0", Role::Encode, PUSHING);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    // The `n`th encode request, with one item, of a prompt of `blocks`
    // blocks of sixteen tokens whose hashes count up from one: decided,
    // leased, and each side sent on the pick's first target. The answer is
    // what the pick states.
    let sent_request = |n: u8, blocks: u64| {
        let mut frame = encode_frame(n, 1);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = (1..=blocks).collect();
        facts.hash_kind = proto::HashKind::Token.into();
        facts.prompt_tokens = (blocks * 16).try_into().expect("a prompt of thousands");
        let (decision, encoders, filed) = leased_encode(&store, &objects, frame, now);
        assert_eq!(encoders, [encoder], "request {n}: the item's encoder");
        let (lease, issued) = filed.expect("a pick");
        assert!(issued.is_some(), "issued with its prefill");
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            let word = sent(&lease, side, 0);
            lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
        }
        decision.pick().expect("an encode request's pick").overlap()
    };
    let tokens = |worker: WorkerId| {
        let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
        let row = Candidate {
            id: worker,
            ..Candidate::default()
        };
        count.read(&RequestFacts::default(), &row).tokens
    };
    let first = sent_request(1, 256);
    let missed = (first.blocks, first.of);
    assert_eq!(missed, (0, 256), "a miss is stated: {first:?}");
    assert_eq!((tokens(prefill), tokens(decode)), (4_096, 4_096));
    let second = sent_request(2, 512);
    let held = (second.blocks, second.of);
    assert_eq!(held, (256, 512), "its prefill holds the head: {second:?}");
    assert_eq!(tokens(prefill), 4_096 + 4_096, "the half left");
    assert_eq!(tokens(decode), 4_096 + 8_192, "a decode counts whole");
    assert_eq!(tokens(encoder), 0, "no count takes an encoder's send");
}
