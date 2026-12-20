//! A gateway process that crashed, and the process that starts again under its name.

use super::*;
use crate::{
    service::controller::gateways::tests::lease,
    store::{LeaseRecord, LeaseState},
};

/// The first `Hello` of a process that starts again under the name: it states that it
/// holds nothing, so it lists no lease, no pin and no veto.
fn started_again() -> proto::GatewayFrame {
    frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            version: "1.0.0-test".to_owned(),
            resume: true,
            ..proto::Hello::default()
        })),
    )
}

/// A crashed process, dropped with a request sent and a veto said, and the `Welcome` of
/// the process that starts again under its name.
async fn crashed_and_started_again(bed: &mut Bed, worker: WorkerId) -> Opened {
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let mut crashed = open(bed.addr).await;
    crashed.welcomed(1).await;
    let sent = LeaseRecord {
        state: LeaseState::Dispatched { at: Instant::now() },
        target: worker,
        ..lease(gateway, 1, Instant::now())
    };
    bed.store.set_term(1);
    bed.store.issue(sent).expect("the lease");
    crashed.send(veto(worker, 1, MINUTE, false)).await;
    shows(bed, worker, true).await;
    drop(crashed);

    let mut started = open(bed.addr).await;
    started.send(started_again()).await;
    let answer = started.frame().await;
    assert!(
        matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
        "a Welcome answers the Hello: {answer:?}"
    );
    started
}

/// what-breaks, "A gateway stops": the old process's request stops counting at the new one's
/// first connection.
#[tokio::test]
async fn a_process_started_again_under_the_name_ends_the_old_ones_requests_at_its_welcome() {
    let mut bed = bed(PATIENT).await;
    let w = worker(&bed.store, "http://a:8000");
    let _started = crashed_and_started_again(&mut bed, w).await;
    assert_eq!(bed.store.live(told(GATEWAY).gateway()), 0);
}

/// what-breaks, "A gateway stops": the old process's breakers go with its requests.
#[tokio::test]
async fn a_process_started_again_under_the_name_keeps_no_veto_of_the_old_one() {
    let mut bed = bed(PATIENT).await;
    let w = worker(&bed.store, "http://a:8000");
    let _started = crashed_and_started_again(&mut bed, w).await;
    assert!(
        !vetoed(&bed, w),
        "the old process's veto on {w:?} stands behind the new process's Welcome"
    );
}
