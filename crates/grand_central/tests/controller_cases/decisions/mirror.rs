use super::*;

#[tokio::test]
async fn a_controller_declines_a_valid_mirror_ask_and_refuses_an_out_of_range_one() {
    const GATEWAY: &str = "gateway-mirror";
    const MODEL: &str = "model-a";
    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let spec_file = dir.path().join("plain.yaml");
    let spec = "\
apiVersion: smg.policy/v1
profiles:
  current: { pick: round-robin }
bindings:
  - match: { model: \"*\" }
    profile: current
";
    std::fs::write(&spec_file, spec).expect("write spec file");
    controller.spec_file(&spec_file).await.expect("spec file");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let key = "http://live-0.fleet:8000".to_owned();
    let _worker = ready(
        &holder,
        &store,
        WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        },
    )
    .expect("ready worker");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses
            .of(Scope::Gateway)
            .expect("gateway scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let leader = client
            .leader(LeaderRequest::default())
            .await
            .expect("Leader")
            .into_inner();
        assert_eq!((leader.protocol_min, leader.protocol_max), (3, 4));

        // A gateway from v1.16 to v1.18 offers protocol 2 to 3 and is welcomed on 3.
        let hello_frame = |gateway_id: &str, min: u32, max: u32| {
            let mut h = Hello::default();
            gateway_id.clone_into(&mut h.gateway_id);
            (h.protocol_min, h.protocol_max) = (min, max);
            let mut f = GatewayFrame::default();
            f.frame = Some(gateway_frame::Frame::Hello(h));
            f
        };
        let (old_tx, old_rx) = mpsc::channel(4);
        let mut old_session = client
            .session(stating(Some("gateway-old"), ReceiverStream::new(old_rx)))
            .await
            .expect("old session opens")
            .into_inner();
        old_tx
            .send(hello_frame("gateway-old", 2, 3))
            .await
            .expect("send old hello");
        let old_welcome = timeout(Duration::from_secs(10), old_session.message())
            .await
            .expect("old welcome")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            old_welcome.frame,
            Some(controller_frame::Frame::Welcome(w)) if w.protocol == 3
        ));

        let (tx, rx) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session opens")
            .into_inner();
        tx.send(hello_frame(GATEWAY, 3, 4))
            .await
            .expect("send hello");
        let welcome = timeout(Duration::from_secs(10), session.message())
            .await
            .expect("welcome")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            welcome.frame,
            Some(controller_frame::Frame::Welcome(w)) if w.protocol == 4
        ));

        let (ask_tx, ask_rx) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide opens")
            .into_inner();
        let make = |id: u8, mirror: bool, decode_later: bool| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.seed = u64::from(id);
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = vec![id];
            req.facts = Some(facts);
            req.decode_later = decode_later;
            req.mirror = mirror;
            req
        };

        ask_tx
            .send(make(1, true, false))
            .await
            .expect("send mirror");
        let answer = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("mirror answer")
            .expect("ok")
            .expect("frame");
        match answer.answer {
            Some(decide_answer::Answer::Decision(decision)) => {
                assert!(decision.leases.is_empty(), "no lease for declined mirror");
                match decision.outcome {
                    Some(decision::Outcome::Shed(shed)) => {
                        assert_eq!(shed.reason, proto::ShedReason::PolicyDeclined as i32);
                        assert_eq!(shed.emptied_by, "binding");
                    }
                    other => panic!("expected PolicyDeclined shed, got {other:?}"),
                }
            }
            other => panic!("expected Decision, got {other:?}"),
        }
        assert_eq!(store.live(GatewayId(fingerprint(GATEWAY.as_bytes()))), 0);

        ask_tx
            .send(make(2, true, true))
            .await
            .expect("send invalid mirror");
        let status = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("error status")
            .expect_err("invalid mirror closes stream");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(
            status.message().contains("mirror"),
            "status must name mirror: {}",
            status.message()
        );

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}
