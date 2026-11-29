//! A request's end through the bound controller: the outcome a gateway's
//! session reports is recorded on the served worker's circuit breaker,
//! and the decisions behind it read that breaker.

use std::{io::Write, time::Duration};

use smg_grand_central::{
    document::API_VERSION,
    engine::{fingerprint, WorkerId},
    service::{
        controller::{Controller, Scope, State},
        proto::{
            completed::Class, controller_frame, decide_answer, decision, gateway_frame,
            grand_central_client::GrandCentralClient, Completed, DecideAnswer, DecideRequest,
            Dispatched, GatewayFrame, Hello, RequestFacts, Side,
        },
    },
    store::{GatewayId, LeasesStore, MemoryStore, WorkerFacts},
    tracking::LeaseId,
};
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use tonic::{codegen::tokio_stream::wrappers::ReceiverStream, Streaming};

use crate::{config, ready, stating};

const GATEWAY: &str = "sender";
const MODEL: &str = "work";

/// One decision of the stream for a request of [`MODEL`], numbered `n`:
/// the worker it picks first and the lease it issues, past the stream's
/// credits.
async fn decided(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut Streaming<DecideAnswer>,
    n: u32,
) -> Result<(WorkerId, u64), String> {
    let request = DecideRequest {
        request_id: n.to_be_bytes().to_vec(),
        facts: Some(RequestFacts {
            model: MODEL.to_owned(),
            prompt_tokens: 64,
            budget_micros: 1_470_000,
            ..RequestFacts::default()
        }),
        ..DecideRequest::default()
    };
    requests
        .send(request)
        .await
        .map_err(|_| "the stream takes no request".to_owned())?;
    loop {
        let answer = answers
            .message()
            .await
            .map_err(|status| format!("a status, not an answer: {status:?}"))?
            .ok_or("the stream's end, not an answer")?;
        match answer.answer {
            Some(decide_answer::Answer::Credit(_)) => {}
            Some(decide_answer::Answer::Decision(made)) => {
                let Some(decision::Outcome::Pick(pick)) = &made.outcome else {
                    return Err(format!("the decision picks no worker: {made:?}"));
                };
                let placed = pick.targets.first().zip(made.leases.first());
                let Some((target, lease)) = placed else {
                    return Err(format!("a pick with no target or no lease: {made:?}"));
                };
                return Ok((WorkerId(target.id), lease.id));
            }
            other => return Err(format!("neither a credit nor a decision: {other:?}")),
        }
    }
}

/// The gateway's report of one request it sent to `served` under `lease`:
/// its dispatch, then its end under `status` and `class`. It returns once
/// the end is applied: the lease has left the file.
async fn reported(
    frames: &mpsc::Sender<GatewayFrame>,
    store: &MemoryStore,
    (served, lease): (WorkerId, u64),
    (status, class): (u32, Class),
) -> Result<(), String> {
    let dispatched = Dispatched {
        lease_id: lease,
        side: Side::Single.into(),
        since_decision_micros: 83,
        ..Dispatched::default()
    };
    let completed = Completed {
        lease_id: lease,
        side: Side::Single.into(),
        served: served.0,
        status,
        class: class.into(),
        duration_micros: 5_000,
        ..Completed::default()
    };
    for frame in [
        gateway_frame::Frame::Dispatched(dispatched),
        gateway_frame::Frame::Completed(completed),
    ] {
        let frame = GatewayFrame {
            frame: Some(frame),
            ..GatewayFrame::default()
        };
        frames
            .send(frame)
            .await
            .map_err(|_| "the session takes no report".to_owned())?;
    }
    let gateway = GatewayId(fingerprint(GATEWAY.as_bytes()));
    while LeasesStore::get(store, gateway, LeaseId(lease)).is_some() {
        tokio::time::sleep(Duration::from_millis(3)).await;
    }
    Ok(())
}

/// A worker whose requests keep failing is held back for every gateway.
/// Two workers serve one model under a document that takes turns between
/// the healthy ones. A gateway's session reports each request it sent: a
/// server's error for the worker of the first decision, a good end for
/// the other. Behind that worker's fifth failure in a row its breaker is
/// open, and no decision sends it a request.
#[tokio::test]
async fn a_worker_whose_requests_keep_failing_is_held_back_by_its_breaker() {
    const PATIENCE: Duration = Duration::from_secs(20);
    const FAILED: (u32, Class) = (500, Class::ServerError);
    const GOOD: (u32, Class) = (200, Class::Ok);

    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("the listener");
    let mut file = tempfile::NamedTempFile::new().expect("a policy file");
    write!(
        file,
        "apiVersion: {API_VERSION}\nprofiles:\n  turns:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n  - match: {{ model: \"*\" }}\n    profile: turns\n"
    )
    .expect("the document is written");
    controller
        .spec_file(file.path())
        .await
        .expect("the document validates");

    let (store, holder) = (controller.store(), controller.workers());
    for key in ["http://first:8000", "http://second:8000"] {
        let stated = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        ready(&holder, &store, stated).expect("a ready worker");
    }
    store.publish_now();

    let mut readiness = controller.readiness();
    let addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway listener");
    let (stop, stopped) = oneshot::channel::<()>();
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a session")
            .into_inner();
        let hello = Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: 1,
            protocol_max: 1,
            ..Hello::default()
        };
        let hello = GatewayFrame {
            frame: Some(gateway_frame::Frame::Hello(hello)),
            ..GatewayFrame::default()
        };
        frames.send(hello).await.expect("the Hello");
        let welcome = session.message().await.expect("a frame");
        assert!(matches!(
            welcome.expect("a Welcome").frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a decide stream")
            .into_inner();

        // The worker of the first decision fails each request it is sent,
        // five in a row. The other worker's requests end well.
        let (mut failing, mut failures, mut n) = (None, 0, 0_u32);
        while failures < 5 {
            let placed = decided(&requests, &mut answers, n).await;
            let placed = placed.expect("a decision");
            n += 1;
            let fails = *failing.get_or_insert(placed.0) == placed.0;
            failures += u32::from(fails);
            let said = if fails { FAILED } else { GOOD };
            let told = reported(&frames, &store, placed, said).await;
            told.expect("the session takes the reports");
        }

        // Its breaker is open: no decision behind the fifth failure sends
        // it a request.
        for n in n..n + 8 {
            let placed = decided(&requests, &mut answers, n).await;
            let placed = placed.expect("a decision");
            assert_ne!(Some(placed.0), failing, "a worker with an open breaker");
            let told = reported(&frames, &store, placed, GOOD).await;
            told.expect("the session takes the reports");
        }
    };
    let (served, ()) = tokio::join!(
        controller.serve(async {
            let _ = stopped.await;
        }),
        async {
            let within = timeout(PATIENCE, probe).await;
            within.expect("the decisions and their reports");
            stop.send(()).expect("the serve is listening for the stop");
        }
    );
    served.expect("a clean stop");
}
