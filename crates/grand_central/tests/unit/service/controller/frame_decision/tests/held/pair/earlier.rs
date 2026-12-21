//! A pair's lease behind a later document: each word ends the pools it names in the lease's own
//! document, and so does a decode call's issue.

use super::{
    super::earlier::{admitted_in_force, own},
    *,
};

/// [`held_pairs`]' document of four sends a worker, under `generation`.
fn pairs(generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("presets of this build");
    document.generation = generation;
    holding_with(document, pool_load_limits(4), StageRegistry::builtin())
}

#[test]
fn each_word_of_a_pair_filed_under_an_earlier_document_ends_its_pools_there() {
    let told = |word: &str| {
        let bed = pair_bed(pairs(1));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let now = Instant::now();
        let dispatched = |lease: &Lease, side: proto::Side| {
            let frame = sent(lease, side, 0);
            lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
        };
        let filed = filed_pair(&bed, (1, true), 1).expect("the store files the lease");
        let (lease, _) = filed.expect("a pick");
        if word == "decode's dispatch" {
            dispatched(&lease, proto::Side::Prefill);
        }
        let earlier = admitted_in_force(store);
        assert_eq!(own(&earlier), (vec![1.0, 1.0], 1), "both parts count");
        store.apply(pairs(2)).expect("above the first document");
        match word {
            "prefill's dispatch" => dispatched(&lease, proto::Side::Prefill),
            "decode's dispatch" => dispatched(&lease, proto::Side::Decode),
            "prefill's end" => {
                completed(store, &hand, &prefill_ended(&lease)).expect("the frame reads");
            }
            _ => {
                let frame = a_released(lease.id.0);
                lifecycle::released(store, &hand, &frame).expect("the frame reads");
            }
        }
        own(&earlier)
    };
    let words = [
        "prefill's dispatch",
        "decode's dispatch",
        "prefill's end",
        "release",
    ];
    let ended = [
        (vec![0.0, 1.0], 1),
        (vec![1.0, 0.0], 0),
        (vec![0.0, 0.0], 0),
        (vec![0.0, 0.0], 0),
    ];
    assert_eq!(words.map(told), ended);
}

#[test]
fn a_decode_call_behind_a_later_document_ends_the_decodes_part_of_its_pair_there() {
    let bed = pair_bed(pairs(1));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let filed = filed_pair(&bed, (1, true), 1).expect("the store files the lease");
    let (lease, _) = filed.expect("a pick");
    let frame = sent(&lease, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    let earlier = admitted_in_force(store);
    assert_eq!(
        own(&earlier),
        (vec![1.0, 1.0], 1),
        "the chosen decode books on"
    );
    store.apply(pairs(2)).expect("above the first document");

    let call = at_call(1, lease.id, WireModes::NONE, None);
    let (_, issued) = leased_call(store, objects, call, now);
    assert!(issued.is_some(), "the call issues the side");
    assert_eq!(
        own(&earlier),
        (vec![0.0, 1.0], 0),
        "the call's issue ended the booking while gen 2 counted the send"
    );
}
