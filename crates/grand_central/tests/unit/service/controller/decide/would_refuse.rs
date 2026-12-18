//! The case of the amount that a rate limit under `count-only` had no room
//! for, on a gateway's `Decide` stream.

use super::*;
use crate::service::controller::decision_slots::tests::would_refuse::{
    counting_singles, of_tenant, stated,
};

/// A stream sends the amount beside its request's decision
/// (`Decision.would_refuse`). The request's decider handed it over with
/// the decision, and the stream builds the frame that states it. A request
/// that the limit has room for is sent with none.
#[tokio::test]
async fn a_stream_sends_the_amount_a_counted_limit_lacked_beside_the_decision() {
    let bed = bed_with((1, 8), None, []).await;
    let counted = bed.store.apply(counting_singles(2));
    counted.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // One request a minute for a tenant: its second has no room.
    let amounts = [
        proto::LimitAmount::Unspecified,
        proto::LimitAmount::Requests,
    ];
    for (id, amount) in (1..).zip(amounts) {
        stream.send(of_tenant(frame(id, u64::from(id)), "a")).await;
        let answer = stream.answer().await;
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        assert_eq!(stated(&answer), amount, "the request {id}");
    }
}
