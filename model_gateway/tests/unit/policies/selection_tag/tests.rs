use super::*;
use crate::policies::test_support::make_worker;

const DEEPEST: PickClass = PickClass {
    selection: "cache-aware-default",
    outcome: DEEPEST_HOLDER,
};

#[test]
fn a_pick_is_classed_against_the_deepest_prefix_the_decision_read() {
    for (held, deepest, every, expected) in [
        (0.0, 0.0, true, MISS),
        (0.0, 0.0, false, MISS),
        (4.0, 4.0, false, DEEPEST_HOLDER),
        (4.0, 4.0, true, DEEPEST_HOLDER),
        (2.0, 4.0, false, SHALLOWER_HOLDER),
        (2.0, 4.0, true, SHALLOWER_HOLDER),
        (0.0, 4.0, true, NON_HOLDER),
        (0.0, 4.0, false, NOT_DEEPEST),
    ] {
        assert_eq!(
            outcome(held, deepest, every),
            expected,
            "{held} of {deepest} (every holder read: {every})"
        );
    }
}

#[tokio::test]
async fn a_scope_keeps_its_latest_pick_and_nothing_leaks_outside_it() {
    let worker = make_worker("http://w1:8000");
    note(&worker, DEEPEST);
    assert_eq!(class_for(worker.as_ref()), None);
    let inside = scope(async {
        assert_eq!(class_for(worker.as_ref()), None);
        note(&worker, DEEPEST);
        let noted = class_for(worker.as_ref());
        clear();
        (noted, class_for(worker.as_ref()))
    })
    .await;
    assert_eq!(inside, (Some(DEEPEST), None));
}

#[tokio::test]
async fn an_attempt_reads_only_the_pick_of_its_own_worker() {
    let chosen = make_worker("http://w1:8000");
    let other = make_worker("http://w2:8000");
    let read = scope(async {
        note(&chosen, DEEPEST);
        (class_for(chosen.as_ref()), class_for(other.as_ref()))
    })
    .await;
    assert_eq!(read, (Some(DEEPEST), None));
}

#[tokio::test]
async fn a_kept_pick_leaves_the_requests_latest_pick_as_it_was() {
    let prefill = make_worker("http://p:8000");
    let encoder = make_worker("http://e:8000");
    let read = scope(async {
        note(&prefill, DEEPEST);
        kept(|| {
            note(
                &encoder,
                PickClass {
                    selection: "cache-aware-default",
                    outcome: MISS,
                },
            );
        });
        (class_for(prefill.as_ref()), class_for(encoder.as_ref()))
    })
    .await;
    assert_eq!(read, (Some(DEEPEST), None));
}

/// The scope wraps the request's future once: it adds the slot, not a second
/// copy of the future (the gRPC pipeline boxes the scoped future per request).
#[test]
fn a_scope_holds_its_future_once() {
    let future = async {
        let held = [7u8; 4096];
        tokio::task::yield_now().await;
        held.len()
    };
    let alone = size_of_val(&future);
    let scoped = size_of_val(&scope(future));
    assert!(
        scoped < alone + 256,
        "a future of {alone} bytes scoped takes {scoped}"
    );
}
