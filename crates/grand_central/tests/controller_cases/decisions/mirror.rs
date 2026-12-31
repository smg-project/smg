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

#[tokio::test]
async fn a_mirror_ask_with_or_without_again_leaves_live_leases_samples_and_counters_untouched() {
    use smg_grand_central::service::proto::{
        explain_request, snapshot_request::Slice, Dispatched, ExplainRequest, SnapshotRequest,
    };

    const GATEWAY: &str = "gateway-mirror-iso";
    const MODEL: &str = "model-a";

    let live_lines = |scrape: &str| -> Vec<String> {
        let mut lines: Vec<String> = scrape
            .lines()
            .filter(|line| {
                !line.starts_with('#')
                    && (line.starts_with("smg_grand_central_decide_")
                        || line.starts_with("smg_selection_")
                        || line.starts_with("smg_policy_"))
            })
            .map(str::to_owned)
            .collect();
        lines.sort();
        lines
    };

    // Part A: bound controller with explain sampling enabled.
    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let spec_file = dir.path().join("sampled.yaml");
    let spec = "\
apiVersion: smg.policy/v1
explain:
  sample: 1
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
    let key = "http://live-iso.fleet:8000".to_owned();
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
        let gw_addr = addresses
            .of(Scope::Gateway)
            .expect("gateway scope is mounted");
        let ctl_addr = addresses
            .of(Scope::Control)
            .expect("control scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{gw_addr}"))
            .await
            .expect("connect gateway");
        let mut control = GrandCentralClient::connect(format!("http://{ctl_addr}"))
            .await
            .expect("connect control");

        let (tx, rx) = mpsc::channel(8);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session opens")
            .into_inner();
        let mut hello = Hello::default();
        GATEWAY.clone_into(&mut hello.gateway_id);
        (hello.protocol_min, hello.protocol_max) = (3, 4);
        let mut hello_frame = GatewayFrame::default();
        hello_frame.frame = Some(gateway_frame::Frame::Hello(hello));
        tx.send(hello_frame).await.expect("send hello");
        let welcome = timeout(Duration::from_secs(10), session.message())
            .await
            .expect("welcome")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            welcome.frame,
            Some(controller_frame::Frame::Welcome(w)) if w.protocol == 4
        ));

        let (ask_tx, ask_rx) = mpsc::channel(8);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide opens")
            .into_inner();
        let make = |id: &[u8], mirror: bool, again: bool, prompt_text: &str| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.seed = 42;
            facts.budget_micros = 5_000_000;
            facts.block_size = 16;
            facts.prompt_tokens = 32;
            facts.prompt_text = prompt_text.as_bytes().to_vec();
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req.again = again;
            req
        };

        // Live request gets a waiting lease and an explain sample.
        ask_tx
            .send(make(b"req-live", false, false, ""))
            .await
            .expect("send live");
        let live_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("live answer")
            .expect("ok")
            .expect("frame");
        let live_lease_id = match live_ans.answer {
            Some(decide_answer::Answer::Decision(d)) => {
                assert_eq!(d.leases.len(), 1);
                d.leases[0].id
            }
            other => panic!("expected live Decision, got {other:?}"),
        };
        let gw_id = GatewayId(fingerprint(GATEWAY.as_bytes()));
        assert_eq!(store.live(gw_id), 1);

        let (status, before_scrape) = http_get(addresses.admin, "/metrics")
            .await
            .expect("metrics");
        assert_eq!(status, 200);
        let before = live_lines(&before_scrape);

        // Mirror asks: plain, with `again` sharing the live request's ID, and with prompt_text.
        ask_tx
            .send(make(b"req-mirror", true, false, ""))
            .await
            .expect("send plain mirror");
        let plain_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("plain mirror answer")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            plain_ans.answer,
            Some(decide_answer::Answer::Decision(d))
                if d.leases.is_empty()
                    && matches!(d.outcome, Some(decision::Outcome::Shed(ref s)) if s.emptied_by == "binding")
        ));

        ask_tx
            .send(make(b"req-live", true, true, ""))
            .await
            .expect("send mirror again with live id");
        let again_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("again mirror answer")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            again_ans.answer,
            Some(decide_answer::Answer::Decision(d))
                if d.leases.is_empty()
                    && matches!(d.outcome, Some(decision::Outcome::Shed(ref s)) if s.emptied_by == "binding")
        ));

        ask_tx
            .send(make(b"req-text", true, false, "hello"))
            .await
            .expect("send mirror with prompt_text");
        let text_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("text mirror answer")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            text_ans.answer,
            Some(decide_answer::Answer::Busy(b)) if b.reason() == busy::Reason::Unspecified
        ));

        // Live waiting lease is still intact and dispatchable.
        assert_eq!(store.live(gw_id), 1, "mirror again must not end live lease");
        let mut dispatched = Dispatched::default();
        dispatched.lease_id = live_lease_id;
        dispatched.side = proto::Side::Single as i32;
        dispatched.target_index = 0;
        let mut disp_frame = GatewayFrame::default();
        disp_frame.seq = 1;
        disp_frame.frame = Some(gateway_frame::Frame::Dispatched(dispatched));
        tx.send(disp_frame).await.expect("send dispatched");
        let mut lease_req = SnapshotRequest::default();
        lease_req.slices = vec![Slice::Leases.into()];
        let dispatched_ok = timeout(Duration::from_secs(5), async {
            loop {
                let snap = control
                    .get_snapshot(stating(Some("operator"), lease_req.clone()))
                    .await
                    .expect("snapshot")
                    .into_inner();
                if snap.leases.iter().any(|row| {
                    row.lease.as_ref().is_some_and(|l| l.id == live_lease_id) && row.dispatched
                }) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;
        dispatched_ok.expect("waiting live lease stayed dispatchable after mirror again");

        // Explain sample holds the live request and none of the mirror asks.
        let mut live_exp = ExplainRequest::default();
        live_exp.key = Some(explain_request::Key::RequestId(b"req-live".to_vec()));
        GATEWAY.clone_into(&mut live_exp.gateway_id);
        let explained = control
            .explain(stating(Some("operator"), live_exp))
            .await
            .expect("live explain sample kept")
            .into_inner();
        assert!(
            matches!(
                explained.decision.and_then(|d| d.outcome),
                Some(decision::Outcome::Pick(_))
            ),
            "mirror again must not overwrite live explain sample"
        );
        let mut mirror_exp = ExplainRequest::default();
        mirror_exp.key = Some(explain_request::Key::RequestId(b"req-mirror".to_vec()));
        GATEWAY.clone_into(&mut mirror_exp.gateway_id);
        let mirror_miss = control
            .explain(stating(Some("operator"), mirror_exp))
            .await
            .expect_err("mirror must not be sampled");
        assert_eq!(mirror_miss.code(), Code::NotFound);

        let (status, after_scrape) = http_get(addresses.admin, "/metrics")
            .await
            .expect("metrics");
        assert_eq!(status, 200);
        let after = live_lines(&after_scrape);
        assert_eq!(
            after, before,
            "mirror asks must leave all live decide/selection/policy counters untouched"
        );

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");

    // Part B: unbound controller (no policy spec) answers Busy without bumping live counters.
    let mut unbound = Controller::bind(config()).await.expect("bind unbound");
    unbound
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let u_addr = unbound.addresses();
    let mut u_ready = unbound.readiness();
    let (u_stop, u_stopped) = oneshot::channel::<()>();
    let u_serve = unbound.serve(crate::shutdown::requested(u_stopped));
    let u_probe = async {
        assert_eq!(u_ready.wait_for(State::Leader).await, Some(State::Leader));
        let gw_addr = u_addr.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{gw_addr}"))
            .await
            .expect("connect unbound");
        let (tx, rx) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("unbound session")
            .into_inner();
        let mut hello = Hello::default();
        GATEWAY.clone_into(&mut hello.gateway_id);
        (hello.protocol_min, hello.protocol_max) = (3, 4);
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello));
        tx.send(hf).await.expect("hello");
        let _ = timeout(Duration::from_secs(10), session.message())
            .await
            .expect("welcome")
            .expect("ok")
            .expect("frame");

        let (status, before_u) = http_get(u_addr.admin, "/metrics").await.expect("metrics");
        assert_eq!(status, 200);
        let before_u = live_lines(&before_u);

        let (ask_tx, ask_rx) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        for (id, again) in [(b"u1".as_slice(), false), (b"u2".as_slice(), true)] {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = true;
            req.again = again;
            ask_tx.send(req).await.expect("send unbound mirror");
            let ans = timeout(Duration::from_secs(10), answers.message())
                .await
                .expect("unbound mirror answer")
                .expect("ok")
                .expect("frame");
            assert!(matches!(
                ans.answer,
                Some(decide_answer::Answer::Busy(b)) if b.reason() == busy::Reason::Unspecified
            ));
        }

        let (status, after_u) = http_get(u_addr.admin, "/metrics").await.expect("metrics");
        assert_eq!(status, 200);
        assert_eq!(
            live_lines(&after_u),
            before_u,
            "unbound mirror Busy must leave live counters untouched"
        );
        u_stop.send(()).expect("stop unbound");
    };
    let (u_served, ()) = tokio::join!(u_serve, u_probe);
    u_served.expect("clean stop unbound");
}
