//! A gateway process that crashed, and the process that starts again under its name.

use super::{
    pages::{counting, paged},
    *,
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

/// A crashed process, dropped with a request in flight on `worker` and a veto said, and the
/// `Welcome` of the process that starts again under its name. Both stand through the grace
/// period, until that `Welcome`.
async fn crashed_and_started_again(bed: &mut Bed) -> (Opened, WorkerId) {
    bed.leads(1);
    bed.store.set_term(1);
    let objects = Arc::clone(&bed.shared.objects);
    let worker = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let mut crashed = open(bed.addr).await;
    crashed.send(counting(1)).await;
    let dispatched = proto::LeaseAssertion {
        worker_id: worker.0,
        dispatched: true,
        ..single(1)
    };
    crashed.send(paged(0, vec![dispatched], true)).await;
    let answer = crashed.frame().await;
    assert!(
        matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
        "a Welcome answers the Hello: {answer:?}"
    );
    crashed.send(veto(worker, 1, MINUTE, false)).await;
    shows(bed, worker, true).await;
    drop(crashed);

    let started = Instant::now();
    while bed.present(Instant::now() + GRACE_PERIOD) {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the stream's end started no grace period in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert_eq!(
        booked(bed, worker),
        (1, 1),
        "the request stands in the grace period"
    );
    assert!(vetoed(bed, worker), "the veto stands in the grace period");

    let mut started = open(bed.addr).await;
    started.send(started_again()).await;
    let answer = started.frame().await;
    assert!(
        matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
        "a Welcome answers the Hello: {answer:?}"
    );
    (started, worker)
}

/// What the worker's load and the gateway's live leases read.
fn booked(bed: &Bed, worker: WorkerId) -> (usize, usize) {
    let load = bed
        .shared
        .objects
        .object_of(worker)
        .expect("its object")
        .load();
    (load, bed.store.live(told(GATEWAY).gateway()))
}

/// `docs/what-breaks-when-a-part-fails.md`, "A gateway stops": the old process's requests stop
/// counting at the new one's first connection.
#[tokio::test]
async fn a_process_started_again_under_the_name_ends_the_old_ones_requests_at_its_welcome() {
    let mut bed = bed(PATIENT).await;
    let (_started, worker) = crashed_and_started_again(&mut bed).await;
    assert_eq!(booked(&bed, worker), (0, 0));
}

/// The same section: the old process's breakers go with its requests.
#[tokio::test]
async fn a_process_started_again_under_the_name_keeps_no_veto_of_the_old_one() {
    let mut bed = bed(PATIENT).await;
    let (_started, worker) = crashed_and_started_again(&mut bed).await;
    assert!(
        !vetoed(&bed, worker),
        "the old process's veto on {worker:?} stands behind the new process's Welcome"
    );
}
