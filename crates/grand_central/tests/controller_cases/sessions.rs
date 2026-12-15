//! A gateway's session through the bound controller: the grace period behind
//! its stream's end, a term floor above the term, and a serve dropped under
//! an open session.

use std::time::{Duration, Instant};

use smg_grand_central::{
    engine::{fingerprint, WorkerId},
    service::{
        controller::{Controller, Scope, State},
        proto::{
            controller_frame, gateway_frame, grand_central_client::GrandCentralClient,
            GatewayFrame, Hello, LeaderRequest,
        },
    },
    store::{GatewayId, LeaseRecord, LeaseState, PickRecord},
    tracking::{Lease, LeaseId},
};
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use tonic::{codegen::tokio_stream::wrappers::ReceiverStream, Code};

use crate::{config, stating};

/// A gateway's session through the bound controller. It is welcomed under
/// the leader's term, and the run loop's sweep lets it go a grace period
/// after its stream's end: the lease it held is released then, not before.
#[tokio::test]
async fn a_gateway_gone_past_its_grace_period_is_let_go_by_the_run_loop() {
    const GATEWAY: &str = "gateway-a";
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let store = controller.store();
    // The store keys a gateway by its subject's fingerprint.
    let gateway = GatewayId(fingerprint(GATEWAY.as_bytes()));

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses
            .of(Scope::Gateway)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut answers = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("the stream opens")
            .into_inner();
        let mut hello = Hello::default();
        hello.gateway_id = GATEWAY.to_owned();
        hello.protocol_min = 2;
        hello.protocol_max = 2;
        frames
            .send({
                let mut built = GatewayFrame::default();
                built.seq = 0;
                built.term_floor = 0;
                built.frame = Some(gateway_frame::Frame::Hello(hello));
                built
            })
            .await
            .expect("the stream takes the Hello");
        let answer = timeout(Duration::from_secs(20), answers.message())
            .await
            .expect("a Welcome within the case's patience")
            .expect("a frame, not a status")
            .expect("a frame, not the stream's end");
        let leading = answer.term;
        let grace = match answer.frame {
            Some(controller_frame::Frame::Welcome(welcome)) => {
                Duration::from_millis(u64::from(welcome.grace_period_ms))
            }
            other => panic!("a Welcome answers a Hello: {other:?}"),
        };

        // A lease the gateway holds, as a decision records it.
        let now = Instant::now();
        store
            .issue(LeaseRecord {
                lease: {
                    let mut lease = Lease::default();
                    lease.id = LeaseId(1);
                    lease
                },
                gateway,
                request: 1,
                target: WorkerId(7),
                picked: PickRecord::default(),
                decode: None,
                untold: false,
                term: leading,
                issued_at: now,
                dispatch_deadline: now + Duration::from_secs(600),
                state: LeaseState::ISSUED,
            })
            .expect("a lease under the leader's term");
        assert_eq!(store.live(gateway), 1);

        // The stream ends. The gateway stays present for the grace period,
        // then the sweep releases what it held.
        drop(frames);
        drop(answers);
        let ended = Instant::now();
        while store.live(gateway) > 0 {
            assert!(
                ended.elapsed() < grace + Duration::from_secs(20),
                "the lease stands {:?} after the stream's end",
                ended.elapsed()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            ended.elapsed() >= grace,
            "let go {:?} after the stream's end, inside the grace period of {grace:?}",
            ended.elapsed()
        );

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

#[tokio::test]
async fn a_future_floor_leaves_the_lone_controller_leading_until_a_retry_can_raise_its_term() {
    const GATEWAY: &str = "gateway-a";
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses
            .of(Scope::Gateway)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("the listener accepts");
        let leader = client
            .leader(LeaderRequest::default())
            .await
            .expect("Leader is served")
            .into_inner();
        let start = leader.term;
        let hello = |gateway: &'static str, floor| {
            let mut client = client.clone();
            async move {
                let (frames, sent) = mpsc::channel(4);
                let mut answers = client
                    .session(stating(Some(gateway), ReceiverStream::new(sent)))
                    .await?
                    .into_inner();
                let sent = frames
                    .send({
                        let mut built = GatewayFrame::default();
                        built.seq = 0;
                        built.term_floor = floor;
                        built.frame = Some(gateway_frame::Frame::Hello({
                            let mut hello = Hello::default();
                            hello.gateway_id = gateway.to_owned();
                            hello.protocol_min = 2;
                            hello.protocol_max = 2;
                            hello
                        }));
                        built
                    })
                    .await;
                // A replica between its takes may end the stream first.
                if sent.is_err() {
                    return Ok(None);
                }
                let answer = answers.message().await?;
                Ok::<_, tonic::Status>(answer.and_then(|answer| match answer.frame {
                    Some(controller_frame::Frame::Welcome(_)) => Some(answer.term),
                    _ => None,
                }))
            }
        };

        let high = start + 65_536;
        let refused = hello("gateway-b", high).await.expect_err("a future floor");
        assert_eq!(refused.code(), Code::FailedPrecondition, "{refused:?}");
        assert_eq!(
            refused.message(),
            format!(
                "the gateway's term floor {high} is above this controller's term {start}. \
                 Retry when the controller's clock reaches second {} since 2026-01-01 UTC",
                high + 1
            )
        );
        let still = client
            .clone()
            .leader(LeaderRequest::default())
            .await
            .expect("Leader")
            .into_inner();
        assert!(still.is_leader);
        assert_eq!(
            (still.controller_id, still.term),
            (leader.controller_id, start)
        );
        assert_eq!(
            hello(GATEWAY, start).await.expect("another gateway"),
            Some(start)
        );

        let floor = start + 1;
        let term = timeout(Duration::from_secs(30), async {
            loop {
                match hello(GATEWAY, floor).await {
                    Ok(Some(term)) => break term,
                    Err(status) => assert_eq!(status.code(), Code::FailedPrecondition, "{status}"),
                    Ok(None) => {}
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("a retry gets Welcome after the clock passes the floor");
        assert_eq!(term, floor + 1, "the take after the floor's word");

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// A host cancels a served controller by dropping it. A gateway's session
/// that is still open keeps its task, and the task keeps the service's
/// shared state with the election's door. The door holds the election's
/// words weakly: the election hears its handle go and closes the fence at
/// the drop, not at the session's close.
#[tokio::test]
async fn a_serve_dropped_under_an_open_session_closes_the_fence_at_the_drop() {
    const GATEWAY: &str = "gateway-a";
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let fence = controller.fence();

    let mut serve = Box::pin(controller.serve(std::future::pending::<()>()));
    let opened = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses
            .of(Scope::Gateway)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut answers = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a stream")
            .into_inner();
        frames
            .send({
                let mut built = GatewayFrame::default();
                built.seq = 0;
                built.term_floor = 0;
                built.frame = Some(gateway_frame::Frame::Hello({
                    let mut hello = Hello::default();
                    hello.gateway_id = GATEWAY.to_owned();
                    hello.protocol_min = 2;
                    hello.protocol_max = 2;
                    hello
                }));
                built
            })
            .await
            .expect("the stream takes the Hello");
        let welcome = answers
            .message()
            .await
            .expect("an answer")
            .expect("a frame");
        assert!(
            matches!(welcome.frame, Some(controller_frame::Frame::Welcome(_))),
            "{welcome:?}"
        );
        (client, frames, answers)
    };
    let held = tokio::select! {
        ended = &mut serve => Err(ended),
        held = opened => Ok(held),
    };
    // The session stays open to the end of the case.
    let _session = held.expect("the session opens while the controller serves");
    assert!(
        fence.leader_term(Instant::now()).is_some(),
        "the replica leads"
    );

    drop(serve);
    let dropped = Instant::now();
    while fence.leader_term(Instant::now()).is_some() {
        assert!(
            dropped.elapsed() < Duration::from_secs(5),
            "the fence is open {:?} after the drop, under the open session",
            dropped.elapsed()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A link's session through the bound controller that runs a spec file.
/// Its welcome states the generation in force, and the file's document is
/// pushed behind it. The file's next document is pushed while the session
/// stands. The link's answers end nothing, and the spec read call lists the
/// last one.
#[cfg(feature = "follower")]
#[tokio::test]
async fn a_link_is_pushed_the_policy_spec_behind_its_welcome_and_at_the_files_next_document() {
    use smg_grand_central::service::{
        client::Link,
        proto::{GatewayAckRow, GetPolicySpecRequest},
    };
    use tonic::transport::Endpoint;

    const GATEWAY: &str = "gateway-a";
    const PATIENCE: Duration = Duration::from_secs(20);
    let document =
        |pick: &str| format!("apiVersion: smg.policy/v1\nprofiles:\n  work:\n    pick: {pick}\n");
    let (first, second) = (document("random"), document("round-robin"));
    let file = tempfile::NamedTempFile::new().expect("a policy file");
    std::fs::write(file.path(), &first).expect("the first document is written");

    let mut controller = Controller::bind(config()).await.expect("bind");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the document validates");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let at = |scope| {
            let addr = addresses.of(scope).expect("every scope is mounted");
            format!("http://{addr}")
        };
        let endpoint = Endpoint::from_shared(at(Scope::Gateway)).expect("a URI");
        let link = Box::pin(Link::connect(endpoint, GATEWAY))
            .await
            .expect("the link's session opens");
        assert_eq!(link.welcome().generation, 1);
        let mut pushes = link.spec_pushes();
        let push = timeout(PATIENCE, pushes.next())
            .await
            .expect("a push within the case's patience")
            .expect("the link stands");
        assert_eq!(push.generation, 1);
        assert_eq!(push.document, first.as_bytes());
        assert_eq!(push.format, "yaml");
        link.spec_ack(1, Ok(()));

        // The file's next document: the controller's watch reads it once it
        // stood still, and the session that stands is pushed it.
        std::fs::write(file.path(), &second).expect("the second document is written");
        let push = timeout(PATIENCE, pushes.next())
            .await
            .expect("the next push within the case's patience")
            .expect("the link stands");
        assert_eq!(push.generation, 2);
        assert_eq!(push.document, second.as_bytes());
        // A refusal is an answer too: the read call lists it once the
        // session read it, and the session stands behind it.
        link.spec_ack(2, Err("refused by the case".to_owned()));
        let mut control = GrandCentralClient::connect(at(Scope::Control))
            .await
            .expect("the listener accepts");
        let mut refused = GatewayAckRow::default();
        refused.gateway_id = GATEWAY.to_owned();
        refused.generation = 2;
        refused.accepted = false;
        refused.error = "refused by the case".to_owned();
        let listed = async {
            loop {
                let read = stating(Some("operator-a"), GetPolicySpecRequest::default());
                let answer = control.get_policy_spec(read).await.expect("the document");
                if answer.into_inner().acks == [refused.clone()] {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        timeout(PATIENCE, listed)
            .await
            .expect("the read call lists the link's last answer");
        assert!(
            timeout(Duration::from_millis(100), link.closed())
                .await
                .is_err(),
            "the session stands behind its answers"
        );
        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("the serve returns");
}

/// A link's session welcomed ahead of its document's bytes. The
/// controller's file shows one document, and the store then takes a second
/// by its own entry, which passes no door: the controller runs a generation
/// whose bytes its door does not hold, as a replica does whose store took
/// its generation by another road than its file. The welcome states that
/// generation and no push follows it. When the file shows that document,
/// the door keeps its bytes and the session that stands is pushed them.
#[cfg(feature = "follower")]
#[tokio::test]
async fn a_link_welcomed_ahead_of_its_documents_bytes_is_pushed_them_when_the_file_shows_them() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        service::client::Link,
    };
    use tonic::transport::Endpoint;

    const GATEWAY: &str = "gateway-a";
    const PATIENCE: Duration = Duration::from_secs(20);
    let document =
        |pick: &str| format!("apiVersion: smg.policy/v1\nprofiles:\n  work:\n    pick: {pick}\n");
    let (first, second) = (document("random"), document("round-robin"));
    let file = tempfile::NamedTempFile::new().expect("a policy file");
    std::fs::write(file.path(), &first).expect("the first document is written");

    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the document validates");
    // The second document by the store's own entry: the door holds the
    // first one's bytes, and none of the generation the store runs now.
    let mut running: PolicySpec = serde_yaml::from_str(&second).expect("a document");
    running.generation = 2;
    let running = AppliedSpec::validate(&running).expect("a valid document");
    controller
        .store()
        .apply(running)
        .expect("above the file's generation");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("the gateway listener");
        let endpoint = Endpoint::from_shared(format!("http://{addr}")).expect("a URI");
        let link = Box::pin(Link::connect(endpoint, GATEWAY))
            .await
            .expect("the link's session opens");
        assert_eq!(link.welcome().generation, 2);
        let mut pushes = link.spec_pushes();

        // The file shows the document the store runs: the door keeps its
        // bytes, and the session that stands is pushed them.
        std::fs::write(file.path(), &second).expect("the second document is written");
        let push = timeout(PATIENCE, pushes.next())
            .await
            .expect("a push within the case's patience")
            .expect("the link stands");
        assert_eq!(push.generation, 2);
        assert_eq!(push.document, second.as_bytes());
        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("the serve returns");
}

/// A host under the bound controller comes to run each spec the controller
/// runs. The crate's keeper holds the host's one link, and the crate's
/// reader of the pushes runs beside it over the host's own engine. The
/// file's spec is pushed behind the welcome and goes in force under that
/// engine's next number, and so does the file's next spec while the
/// session stands. The spec read call lists the host's answer to each. A
/// spec whose view reads a header the host denies is taken by the
/// controller and refused by the host in its check's own words: the read
/// call lists the refusal, and the host's engine keeps the spec before.
#[cfg(feature = "follower")]
#[tokio::test]
async fn a_hosts_engine_comes_to_run_each_spec_its_served_controller_pushes() {
    use std::{future::Future, sync::Arc};

    use smg_grand_central::{
        document::{operator::Format, AppliedSpec, PolicySpec},
        engine::InProcess,
        service::{
            client::apply_pushes,
            proto::{GatewayAckRow, GetPolicySpecRequest},
            worker_follower::{LinkKeeper, WorkerFollowerSettings},
        },
        stages::StageRegistry,
        store::MemoryStore,
        worker_host::{Members, Objects},
    };
    use smg_worker::registry::WorkerRegistry;

    const HOST: &str = "gateway-a";
    /// A header this host denies a spec's view. The controller denies it
    /// to none.
    const DENIED: &str = "x-tenant-id";
    const REFUSAL: &str = "view.headers[0]: header \"x-tenant-id\" is on the deny-list";
    const PATIENCE: Duration = Duration::from_secs(20);

    /// Waits until `reached` answers true, a case's patience at most.
    async fn until<F: Future<Output = bool>>(what: &str, mut reached: impl FnMut() -> F) {
        let waited = timeout(PATIENCE, async {
            while !reached().await {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });
        waited
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
    }

    let document = |view: &str, pick: &str| {
        format!("apiVersion: smg.policy/v1\n{view}profiles:\n  work:\n    pick: {pick}\n")
    };
    let (first, second) = (document("", "random"), document("", "round-robin"));
    let reads_denied = document("view:\n  headers: [x-tenant-id]\n", "random");
    // A document's digest, as an engine that runs it states it.
    let digest = |text: &str| {
        let read = Format::Yaml
            .read(text.as_bytes())
            .expect("the document reads");
        AppliedSpec::validate(&read)
            .expect("the document validates")
            .digest()
    };
    let file = tempfile::NamedTempFile::new().expect("a policy file");
    std::fs::write(file.path(), &first).expect("the first document is written");

    let mut controller = Controller::bind(config()).await.expect("bind");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the document validates");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let host = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let at = |scope| addresses.of(scope).expect("every scope is mounted");

        // The host's own engine, under a spec of its own until a push.
        let own = PolicySpec::preset("least_load").expect("a preset of this build");
        let own = AppliedSpec::validate(&own).expect("the preset validates");
        let engine = InProcess::new(own);
        let started = engine.spec().generation();
        let runs = || {
            let spec = engine.spec();
            (spec.generation(), spec.digest())
        };

        // The keeper dials the host's one link, and the reader of its
        // pushes puts each spec in force on the engine.
        let address = at(Scope::Gateway).to_string();
        let settings = WorkerFollowerSettings::of(address, None, HOST.to_owned());
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let store = Arc::new(MemoryStore::new());
        let keeper = LinkKeeper::start(settings, store, Arc::new(objects), || {});
        let stages = StageRegistry::builtin();
        let reading = apply_pushes(keeper.link(), &engine, &stages, &[DENIED], |_, spec| {
            engine.apply(spec)
        });

        let control = GrandCentralClient::connect(format!("http://{}", at(Scope::Control)))
            .await
            .expect("the listener accepts");
        // Whether the read call lists `answer` as this host's last one.
        let answered = |answer: GatewayAckRow| {
            let mut control = control.clone();
            async move {
                let read = stating(Some("operator-a"), GetPolicySpecRequest::default());
                let listed = control.get_policy_spec(read).await.expect("the document");
                listed.into_inner().acks == [answer]
            }
        };
        let taken = |generation| {
            let mut gateway_ack_row = GatewayAckRow::default();
            gateway_ack_row.gateway_id = HOST.to_owned();
            gateway_ack_row.generation = generation;
            gateway_ack_row.accepted = true;
            gateway_ack_row.error = String::new();
            gateway_ack_row
        };

        let steps = async {
            // The file's spec, pushed behind the welcome.
            let pushed = (started + 1, digest(&first));
            until("the first spec in force", || async { runs() == pushed }).await;
            until("the first answer", || answered(taken(1))).await;

            // The file's next spec, pushed while the session stands.
            std::fs::write(file.path(), &second).expect("the second document is written");
            let pushed = (started + 2, digest(&second));
            until("the next spec in force", || async { runs() == pushed }).await;
            until("the next answer", || answered(taken(2))).await;

            // A spec the controller takes and this host refuses.
            std::fs::write(file.path(), &reads_denied).expect("the third document is written");
            let mut refused = GatewayAckRow::default();
            refused.gateway_id = HOST.to_owned();
            refused.generation = 3;
            refused.accepted = false;
            refused.error = REFUSAL.to_owned();
            until("the refusal", || answered(refused.clone())).await;
            assert_eq!(runs(), pushed, "the spec before stands");
        };
        tokio::select! {
            () = reading => unreachable!("the reader of the pushes ended"),
            () = steps => {}
        }
        keeper.stop().await;
        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, host);
    served.expect("the serve returns");
}
