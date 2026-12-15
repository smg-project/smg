//! A gateway's failed ends under its own ids, said over its sessions: what one session may count
//! on a worker's breaker, what a session that starts again counts, and what counts nothing.

use super::*;

/// Sends `ends` under own ids numbered from `first`, then a second hello, which the session
/// refuses by name: the ends before it were read in order.
async fn says(bed: &Bed, first: u64, ends: &[(u16, Class)], served: WorkerId) {
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    for (count, &(status, class)) in (first..).zip(ends) {
        let ended = proto::Completed {
            status: u32::from(status),
            class: class.into(),
            ..a_completed(LeaseId::OWN | count, served)
        };
        session.send(frame(1, Some(Frame::Completed(ended)))).await;
    }
    session.send(hello(GATEWAY)).await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "a session stands on this stream: a second Hello needs a new stream".to_owned()
        )
    );
}

fn passes(bed: &Bed, served: WorkerId) -> bool {
    let object = bed
        .shared
        .objects
        .object_of(served)
        .expect("the worker's object");
    object.routing_state().can_execute
}

const FAILED: (u16, Class) = (500, Class::ServerError);

/// Six failed ends of one session leave the breaker closed: it counts at most four. A gateway
/// that connects again counts from nothing: its first failed end is the fifth in a row, and opens
/// it by itself.
#[tokio::test]
async fn a_gateway_that_connects_again_opens_a_breaker_by_itself() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );

    says(&bed, 1, &[FAILED; 6], served).await;
    assert!(passes(&bed, served), "one session's six open no breaker");
    says(&bed, 7, &[FAILED], served).await;
    assert!(
        !passes(&bed, served),
        "the next session's first is the fifth"
    );
}

/// A 429, a failed connect and a cancel said under own ids record nothing, whatever status
/// each states: none starts the row again, and none adds to it.
#[tokio::test]
async fn a_429_a_failed_connect_and_a_cancel_under_own_ids_record_nothing() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let pushed_back = (429, Class::ClientError);
    let connect = (503, Class::ConnectFailed);
    let cancel = (500, Class::Cancelled);

    says(
        &bed,
        1,
        &[FAILED, pushed_back, FAILED, connect, cancel],
        served,
    )
    .await;
    says(&bed, 6, &[FAILED, FAILED], served).await;
    assert!(passes(&bed, served), "four failures in a row, not more");
    says(&bed, 8, &[FAILED], served).await;
    assert!(!passes(&bed, served), "the fifth in a row");
}
