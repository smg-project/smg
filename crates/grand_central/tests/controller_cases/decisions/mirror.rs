use std::sync::Arc;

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

#[tokio::test]
async fn a_controller_places_mirror_asks_on_shadow_workers_without_moving_live_state() {
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{
            completed::Class, identity, Completed, DecideAnswer, Dispatched, Identity, ShedReason,
            Side,
        },
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-place";
    const SHADOW_MODEL: &str = "model-shadow";
    const PLAIN_MODEL: &str = "model-plain";

    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let spec_yaml = format!(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
  routing_key: {{ sources: [{{ header: x-session }}] }}
sessions:
  sticky: {{ ttl_s: 60 }}
admissions:
  rpm:
    rate_limits:
      - by: admission
        requests_per_minute: 3
        mode: enforce
profiles:
  current: {{ filter: [healthy], pick: round-robin }}
bindings:
  - match: {{ model: \"{SHADOW_MODEL}\" }}
    labels: [lane=live]
    profile: current
    sessions: sticky
    admission: rpm
    shadow: {{ labels: [lane=trial], percent: 100 }}
  - match: {{ model: \"{PLAIN_MODEL}\" }}
    labels: [lane=live]
    profile: current
"
    );
    let spec_path = dir.path().join("shadow.yaml");
    std::fs::write(&spec_path, spec_yaml).expect("write spec");
    controller
        .spec_file(&spec_path)
        .await
        .expect("controller accepts shadow spec");
    let (store, holder) = (controller.store(), controller.workers());

    let add_worker = |key: &str, lane: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            models: vec![SHADOW_MODEL.to_owned(), PLAIN_MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        ready(&holder, &store, facts).expect("ready worker")
    };
    let live_0 = add_worker("http://live-0.fleet:8000", "live");
    let live_1 = add_worker("http://live-1.fleet:8000", "live");
    let trial_0 = add_worker("http://trial-0.fleet:8000", "trial");
    let trial_1 = add_worker("http://trial-1.fleet:8000", "trial");

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let (tx, rx) = mpsc::channel(16);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session")
            .into_inner();
        let mut hello = Hello::default();
        GATEWAY.clone_into(&mut hello.gateway_id);
        (hello.protocol_min, hello.protocol_max) = (3, 4);
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello));
        tx.send(hf).await.expect("hello");
        let welcome = timeout(Duration::from_secs(10), session.message())
            .await
            .expect("welcome")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            welcome.frame,
            Some(controller_frame::Frame::Welcome(w)) if w.protocol == 4
        ));

        let (ask_tx, ask_rx) = mpsc::channel(16);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();

        let make_ask = |id: &[u8], model: &str, key: Option<u64>, mirror: bool| {
            let mut facts = RequestFacts::default();
            model.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            if let Some(k) = key {
                let mut ident = Identity::default();
                ident.form = Some(identity::Form::Hash(k));
                facts.session_key = Some(ident);
            }
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req
        };

        let pick_of = |ans: DecideAnswer| -> (u64, u64) {
            match ans.answer {
                Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                    Some(decision::Outcome::Pick(p)) => (p.targets[0].id, d.leases[0].id),
                    other => panic!("expected Pick, got {other:?}"),
                },
                other => panic!("expected Decision, got {other:?}"),
            }
        };
        let shed_of = |ans: DecideAnswer| -> (i32, String) {
            match ans.answer {
                Some(decide_answer::Answer::Decision(d)) => {
                    assert!(d.leases.is_empty(), "shed must issue no lease");
                    match d.outcome {
                        Some(decision::Outcome::Shed(s)) => (s.reason, s.emptied_by),
                        other => panic!("expected Shed, got {other:?}"),
                    }
                }
                other => panic!("expected Decision, got {other:?}"),
            }
        };

        // Two live requests use two of the 3-rpm admission slots and pin session key 77 on live.
        ask_tx
            .send(make_ask(b"l1", SHADOW_MODEL, Some(77), false))
            .await
            .expect("send l1");
        let l1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l1")
            .expect("ok")
            .expect("frame");
        let (live_pinned, l1_lease) = pick_of(l1);
        assert!(live_pinned == live_0.0 || live_pinned == live_1.0);

        ask_tx
            .send(make_ask(b"l2", SHADOW_MODEL, Some(88), false))
            .await
            .expect("send l2");
        let l2 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l2")
            .expect("ok")
            .expect("frame");
        let (l2_worker, l2_lease) = pick_of(l2);
        assert!(l2_worker == live_0.0 || l2_worker == live_1.0);

        let complete = |lease: u64, worker: u64| {
            let tx = tx.clone();
            let store = Arc::clone(&store);
            async move {
                let mut d = Dispatched::default();
                d.lease_id = lease;
                d.side = Side::Single.into();
                d.since_decision_micros = 50;
                let mut c = Completed::default();
                c.lease_id = lease;
                c.side = Side::Single.into();
                c.served = worker;
                c.status = 200;
                c.class = Class::Ok.into();
                c.duration_micros = 1_000;
                for f in [
                    gateway_frame::Frame::Dispatched(d),
                    gateway_frame::Frame::Completed(c),
                ] {
                    let mut gf = GatewayFrame::default();
                    gf.frame = Some(f);
                    tx.send(gf).await.expect("send lease event");
                }
                let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
                timeout(Duration::from_secs(10), async {
                    while MemoryStore::get(&store, gw, LeaseId(lease)).is_some() {
                        tokio::time::sleep(Duration::from_millis(3)).await;
                    }
                })
                .await
                .unwrap_or_else(|_| panic!("timed out waiting for lease {lease} to complete"));
            }
        };
        complete(l1_lease, live_pinned).await;
        complete(l2_lease, l2_worker).await;

        let live_lines = |body: &str| -> Vec<String> {
            let mut lines: Vec<String> = body
                .lines()
                .filter(|l| {
                    !l.starts_with('#')
                        && (l.starts_with("smg_grand_central_decide_")
                            || l.starts_with("smg_selection_")
                            || l.starts_with("smg_policy_"))
                })
                .map(str::to_owned)
                .collect();
            lines.sort();
            lines
        };
        let (status, before) = http_get(addresses.admin, "/metrics")
            .await
            .expect("metrics before mirror");
        assert_eq!(status, 200);
        let before = live_lines(&before);
        assert!(
            before
                .iter()
                .any(|l| l.starts_with("smg_grand_central_decide_seconds_count")),
            "baseline must capture live decide counters: {before:?}"
        );

        // Mirror asks take no slot of live's 3-rpm admission budget (one slot remains after `l1`
        // and `l2`), pin key 77 on the copies side's own sticky table, and pick strictly trial
        // workers.
        let mut trial_pinned = None;
        for id in [b"m1".as_slice(), b"m2".as_slice()] {
            ask_tx
                .send(make_ask(id, SHADOW_MODEL, Some(77), true))
                .await
                .expect("send mirror");
            let ans = timeout(Duration::from_secs(10), answers.message())
                .await
                .expect("mirror answer")
                .expect("ok")
                .expect("frame");
            let (picked, lease) = pick_of(ans);
            assert!(
                picked == trial_0.0 || picked == trial_1.0,
                "mirror ask must pick a trial worker, got {picked}"
            );
            assert_ne!(picked, live_0.0);
            assert_ne!(picked, live_1.0);
            if let Some(prev) = trial_pinned {
                assert_eq!(picked, prev, "copies sticky table should pin key 77");
            } else {
                trial_pinned = Some(picked);
            }
            complete(lease, picked).await;
        }

        // A mirror ask on a fresh session key 55 (unpinned on live) must pin key 55 on copies
        // without ever inserting key 55 into the live engine's session table.
        assert_eq!(
            store.deciding(|world| world.spec().engine().sessions().len()),
            2,
            "live SessionTable should hold only keys 77 and 88 before fresh-session mirror ask"
        );
        ask_tx
            .send(make_ask(b"m-fresh", SHADOW_MODEL, Some(55), true))
            .await
            .expect("send fresh mirror");
        let fresh_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("fresh mirror answer")
            .expect("ok")
            .expect("frame");
        let (fresh_worker, fresh_lease) = pick_of(fresh_ans);
        assert!(fresh_worker == trial_0.0 || fresh_worker == trial_1.0);
        complete(fresh_lease, fresh_worker).await;
        let live_sessions_after = store.deciding(|world| world.spec().engine().sessions().len());
        assert_eq!(
            live_sessions_after, 2,
            "mirror dispatch on fresh session key 55 must not write into live SessionTable"
        );

        // A model without `shadow` declines mirror asks under `binding`.
        ask_tx
            .send(make_ask(b"m-plain", PLAIN_MODEL, None, true))
            .await
            .expect("send plain mirror");
        let plain_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("plain mirror answer")
            .expect("ok")
            .expect("frame");
        assert_eq!(
            shed_of(plain_ans),
            (ShedReason::PolicyDeclined as i32, "binding".to_owned())
        );

        // Live metrics did not move from any mirror ask or completion.
        let (status, after) = http_get(addresses.admin, "/metrics")
            .await
            .expect("metrics after mirror");
        assert_eq!(status, 200);
        assert_eq!(
            live_lines(&after),
            before,
            "mirror asks must not move non-mirror counters"
        );

        // Live sticky pin key 77 still routes to `live_pinned` (3rd request uses remaining rpm
        // budget untouched by mirror asks), and a 4th live request hits the 3-rpm rate limit.
        ask_tx
            .send(make_ask(b"l3", SHADOW_MODEL, Some(77), false))
            .await
            .expect("send l3");
        let l3 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l3")
            .expect("ok")
            .expect("frame");
        let (l3_worker, l3_lease) = pick_of(l3);
        assert_eq!(
            l3_worker, live_pinned,
            "mirror traffic must not overwrite live sticky pin 77"
        );
        complete(l3_lease, l3_worker).await;

        ask_tx
            .send(make_ask(b"l4", SHADOW_MODEL, Some(99), false))
            .await
            .expect("send l4");
        let l4 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l4")
            .expect("ok")
            .expect("frame");
        assert_eq!(
            shed_of(l4).0,
            ShedReason::FlowLimit as i32,
            "4th live request must hit the 3-rpm rate limit"
        );

        // Even with live's 3-rpm budget now exhausted, another mirror ask still picks a trial
        // worker and completes cleanly.
        ask_tx
            .send(make_ask(b"m3", SHADOW_MODEL, Some(77), true))
            .await
            .expect("send m3 after FlowLimit");
        let m3 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m3 answer")
            .expect("ok")
            .expect("frame");
        let (m3_worker, m3_lease) = pick_of(m3);
        assert_eq!(
            m3_worker,
            trial_pinned.expect("trial pinned"),
            "mirror ask must bypass exhausted live rate limit and pick trial worker"
        );
        complete(m3_lease, m3_worker).await;

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn a_shadow_added_and_removed_while_requests_run_keeps_live_isolated() {
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{completed::Class, Completed, Dispatched, ShedReason, Side},
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-reload";
    const MODEL: &str = "model-a";

    let dir = tempfile::TempDir::new().expect("tempdir");
    let spec_path = dir.path().join("policy.yaml");
    let plain_yaml = "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  current: { filter: [healthy], pick: round-robin }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
";
    let shadow_yaml = "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  current: { filter: [healthy], pick: round-robin }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
";
    let replace_spec = |yaml: &str| {
        let tmp = dir.path().join("policy.yaml.next");
        std::fs::write(&tmp, yaml).expect("write next spec");
        std::fs::rename(&tmp, &spec_path).expect("rename spec");
    };
    std::fs::write(&spec_path, plain_yaml).expect("write initial spec");

    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(&spec_path)
        .await
        .expect("load initial plain spec");
    let (store, holder) = (controller.store(), controller.workers());
    let add = |key: &str, lane: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        ready(&holder, &store, facts).expect("ready worker")
    };
    let live = add("http://live-reload:8000", "live");
    let trial = add("http://trial-reload:8000", "trial");

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let (tx, rx) = mpsc::channel(16);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session")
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

        let (ask_tx, ask_rx) = mpsc::channel(16);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        let ask = |id: &[u8], mirror: bool| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req
        };
        let wait_gen = |min_gen: u64| {
            let store = Arc::clone(&store);
            async move {
                timeout(Duration::from_secs(5), async {
                    while store.deciding(|w| w.spec().generation()) < min_gen {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("spec generation advanced");
            }
        };

        // Gen 1 (no shadow): mirror declines under `binding`.
        ask_tx.send(ask(b"g1-m", true)).await.expect("send g1-m");
        let g1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("g1")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            g1.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(
                    d.outcome,
                    Some(decision::Outcome::Shed(ref s))
                        if s.reason == ShedReason::PolicyDeclined as i32 && s.emptied_by == "binding"
                )
        ));

        // Gen 2 (shadow added via spec-file hot reload): mirror places on trial worker.
        replace_spec(shadow_yaml);
        wait_gen(2).await;
        ask_tx.send(ask(b"g2-m", true)).await.expect("send g2-m");
        let g2 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("g2")
            .expect("ok")
            .expect("frame");
        let copy_lease = match g2.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => {
                    assert_eq!(p.targets[0].id, trial.0);
                    d.leases[0].id
                }
                other => panic!("expected trial pick under gen 2, got {other:?}"),
            },
            other => panic!("expected Decision under gen 2, got {other:?}"),
        };

        // Gen 3 (shadow removed while copy_lease is in flight): late completion clears cleanly,
        // live still routes to live, and subsequent mirror asks decline under `binding`.
        replace_spec(plain_yaml);
        wait_gen(3).await;
        let mut d = Dispatched::default();
        d.lease_id = copy_lease;
        d.side = Side::Single.into();
        d.since_decision_micros = 50;
        let mut c = Completed::default();
        c.lease_id = copy_lease;
        c.side = Side::Single.into();
        c.served = trial.0;
        c.status = 200;
        c.class = Class::Ok.into();
        c.duration_micros = 1_000;
        for f in [
            gateway_frame::Frame::Dispatched(d),
            gateway_frame::Frame::Completed(c),
        ] {
            let mut gf = GatewayFrame::default();
            gf.frame = Some(f);
            tx.send(gf).await.expect("late copy lease event");
        }
        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(copy_lease)).is_some() {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for lease {copy_lease} to complete"));

        ask_tx.send(ask(b"g3-m", true)).await.expect("send g3-m");
        let g3_m = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("g3-m")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            g3_m.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(
                    d.outcome,
                    Some(decision::Outcome::Shed(ref s))
                        if s.reason == ShedReason::PolicyDeclined as i32 && s.emptied_by == "binding"
                )
        ));

        ask_tx.send(ask(b"g3-l", false)).await.expect("send g3-l");
        let g3_l = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("g3-l")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            g3_l.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == live.0)
        ));

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn a_departed_shadow_worker_sheds_mirror_and_never_picks_a_live_worker() {
    use smg_grand_central::service::proto::ShedReason;

    const GATEWAY: &str = "gateway-mirror-depart";
    const MODEL: &str = "model-a";
    const TRIAL_KEY: &str = "http://trial-depart:8000";

    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let spec_path = dir.path().join("shadow.yaml");
    std::fs::write(
        &spec_path,
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  current: { filter: [healthy], pick: round-robin }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("write spec");
    controller
        .spec_file(&spec_path)
        .await
        .expect("controller accepts shadow spec");
    let (store, holder) = (controller.store(), controller.workers());

    let add = |key: &str, lane: &str, incarnation: u64| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        ready(&holder, &store, facts).expect("ready worker")
    };
    let live = add("http://live-depart:8000", "live", 1);
    let trial = add(TRIAL_KEY, "trial", 1);

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let (tx, rx) = mpsc::channel(8);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session")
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

        let (ask_tx, ask_rx) = mpsc::channel(8);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        let ask = |id: &[u8], mirror: bool| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req
        };

        // Trial worker ready: mirror picks it.
        ask_tx.send(ask(b"m1", true)).await.expect("send m1");
        let m1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m1")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            m1.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == trial.0)
        ));

        // Trial worker departs: mirror sheds NoEndpoints and never falls back to live; live still
        // succeeds.
        let rev = holder
            .read_row_under(TRIAL_KEY)
            .expect("trial row")
            .revision;
        assert!(holder.remove(&store, trial, rev).is_some());

        ask_tx.send(ask(b"m2", true)).await.expect("send m2");
        let m2 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m2")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            m2.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Shed(ref s)) if s.reason == ShedReason::NoEndpoints as i32)
        ));

        ask_tx.send(ask(b"l1", false)).await.expect("send l1");
        let l1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l1")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            l1.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == live.0)
        ));

        // Trial worker rejoins: mirror places on it again.
        let trial2 = add(TRIAL_KEY, "trial", 2);
        ask_tx.send(ask(b"m3", true)).await.expect("send m3");
        let m3 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m3")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            m3.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == trial2.0)
        ));

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn a_least_load_shadow_places_and_completes_mirror_leases_without_moving_live_counts() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::{http::StatusCode, routing::get, Router};
    use openai_protocol::worker::RuntimeType;
    use smg_grand_central::{
        engine::{fingerprint, WireModes},
        service::proto::{completed::Class, Completed, Dispatched, Side},
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };
    use tokio::{net::TcpListener, sync::watch, task::JoinSet};

    use crate::net::loopback;

    const GATEWAY: &str = "gateway-mirror-least-load";
    const MODEL: &str = "model-ll";
    const METRICS: &str = "# HELP vllm:num_requests_running Requests running.\n\
                           vllm:num_requests_running{model_name=\"model-ll\"} 1\n\
                           vllm:num_requests_waiting{model_name=\"model-ll\"} 0\n\
                           vllm:kv_cache_usage_perc{model_name=\"model-ll\"} 0.25\n";

    // Gate states: 0 = fail early scrapes fast with 503 so the first successful poll starts
    // strictly after m2 is dispatched, 1 = serve one snapshot and hold later scrapes so no fresh
    // poll clears Completed(l2)'s credit before m3, 2 = release for shutdown.
    let (scrape_stage, scrape_gate) = watch::channel(0u8);
    let serve_metrics = |gate: watch::Receiver<u8>| async move {
        let listener = TcpListener::bind(loopback()).await.expect("bind metrics");
        let addr = listener.local_addr().expect("metrics addr");
        let served = Arc::new(AtomicBool::new(false));
        let app = Router::new().route(
            "/metrics",
            get(move || {
                let mut gate = gate.clone();
                let served = Arc::clone(&served);
                async move {
                    if *gate.borrow() == 0 {
                        return (StatusCode::SERVICE_UNAVAILABLE, "");
                    }
                    if served.swap(true, Ordering::Relaxed) {
                        let _ = gate.wait_for(|&stage| stage >= 2).await;
                    }
                    (StatusCode::OK, METRICS)
                }
            }),
        );
        let (stop, stopped) = oneshot::channel::<()>();
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = stopped.await;
                })
                .await;
        });
        tasks.detach_all();
        (format!("http://{addr}"), stop)
    };
    let (trial_0_url, stop_t0) = serve_metrics(scrape_gate.clone()).await;
    let (trial_1_url, stop_t1) = serve_metrics(scrape_gate).await;

    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut cfg = config();
    cfg.load_poll_interval = Duration::from_secs(1);
    let mut controller = Controller::bind(cfg).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let spec_path = dir.path().join("least-load-shadow.yaml");
    std::fs::write(
        &spec_path,
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  ll:
    filter: [healthy]
    score: [least-load]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: ll
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("write spec");
    controller
        .spec_file(&spec_path)
        .await
        .expect("controller accepts built-in least-load shadow spec");
    let (store, holder, loads) = (controller.store(), controller.workers(), controller.loads());
    let add = |key: &str, lane: &str, wires: WireModes, engine_kind: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: wires,
            engine_kind: engine_kind.to_owned(),
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        ready(&holder, &store, facts).expect("ready worker")
    };
    let live_0 = add("http://live-ll-0:8000", "live", WireModes::default(), "");
    let live_1 = add("http://live-ll-1:8000", "live", WireModes::default(), "");
    let trial_0 = add(
        &trial_0_url,
        "trial",
        WireModes::HTTP,
        RuntimeType::Vllm.as_str(),
    );
    let trial_1 = add(
        &trial_1_url,
        "trial",
        WireModes::HTTP,
        RuntimeType::Vllm.as_str(),
    );

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let (tx, rx) = mpsc::channel(16);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session")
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

        let (ask_tx, ask_rx) = mpsc::channel(16);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        let ask = |id: &[u8], mirror: bool| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req
        };

        // Two in-flight mirror asks spread across trial_0 and trial_1 via least-load send counts.
        ask_tx.send(ask(b"m1", true)).await.expect("send m1");
        let m1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m1")
            .expect("ok")
            .expect("frame");
        let (w1, l1) = match m1.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => (p.targets[0].id, d.leases[0].id),
                other => panic!("expected Pick, got {other:?}"),
            },
            other => panic!("expected Decision, got {other:?}"),
        };
        assert!(w1 == trial_0.0 || w1 == trial_1.0);

        ask_tx.send(ask(b"m2", true)).await.expect("send m2");
        let m2 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m2")
            .expect("ok")
            .expect("frame");
        let (w2, l2) = match m2.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => (p.targets[0].id, d.leases[0].id),
                other => panic!("expected Pick, got {other:?}"),
            },
            other => panic!("expected Decision, got {other:?}"),
        };
        assert!(w2 == trial_0.0 || w2 == trial_1.0);
        assert_ne!(
            w1, w2,
            "in-flight mirror lease must steer second ask to peer"
        );

        // Dispatch m2 (on tie-breaker loser w2), then publish one stale running=1 load report for
        // both trial workers after dispatch so Completed(l2) credits w2 in the copies engine.
        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        let mut d = Dispatched::default();
        d.lease_id = l2;
        d.side = Side::Single.into();
        d.since_decision_micros = 50;
        let mut df = GatewayFrame::default();
        df.frame = Some(gateway_frame::Frame::Dispatched(d));
        tx.send(df).await.expect("send m2 dispatch");
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(l2)).is_none_or(|r| r.state.is_issued()) {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for lease {l2} dispatch"));

        tokio::time::sleep(Duration::from_millis(5)).await;
        let _ = scrape_stage.send(1);
        timeout(Duration::from_secs(10), async {
            loop {
                let ready_reports = {
                    let snap = loads.borrow();
                    snap.report(&trial_0_url).is_some() && snap.report(&trial_1_url).is_some()
                };
                if ready_reports {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("timed out waiting for trial load reports");

        let mut c = Completed::default();
        c.lease_id = l2;
        c.side = Side::Single.into();
        c.served = w2;
        c.status = 200;
        c.class = Class::Ok.into();
        c.duration_micros = 10_000_000;
        let mut cf = GatewayFrame::default();
        cf.frame = Some(gateway_frame::Frame::Completed(c));
        tx.send(cf).await.expect("send m2 completion");
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(l2)).is_some() {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for lease {l2} to complete"));

        // m1 proved seed=0 breaks ties toward w1; m3 (also seed=0) lands on w2 only because
        // Completed(l2) credited w2 in the copies engine while m1 still holds w1.
        ask_tx.send(ask(b"m3", true)).await.expect("send m3");
        let m3 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m3")
            .expect("ok")
            .expect("frame");
        let w3 = match m3.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => p.targets[0].id,
                other => panic!("expected Pick, got {other:?}"),
            },
            other => panic!("expected Decision, got {other:?}"),
        };
        assert_eq!(
            w3, w2,
            "m2's completion must free w2 in the copies least-load"
        );

        let mut rel = proto::Released::default();
        rel.what = Some(proto::released::What::LeaseId(l1));
        rel.side = Side::Single.into();
        rel.reason = proto::released::Reason::ClientGone.into();
        let mut rf = GatewayFrame::default();
        rf.frame = Some(gateway_frame::Frame::Released(rel));
        tx.send(rf).await.expect("send m1 release");
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(l1)).is_some() {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for lease {l1} to release"));

        // Two in-flight live asks spread across live_0 and live_1 independently of mirror traffic.
        ask_tx.send(ask(b"live1", false)).await.expect("send live1");
        let live1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("live1")
            .expect("ok")
            .expect("frame");
        let lw1 = match live1.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => p.targets[0].id,
                other => panic!("expected live Pick, got {other:?}"),
            },
            other => panic!("expected live Decision, got {other:?}"),
        };
        assert!(lw1 == live_0.0 || lw1 == live_1.0);

        ask_tx.send(ask(b"live2", false)).await.expect("send live2");
        let live2 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("live2")
            .expect("ok")
            .expect("frame");
        let lw2 = match live2.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => p.targets[0].id,
                other => panic!("expected second live Pick, got {other:?}"),
            },
            other => panic!("expected second live Decision, got {other:?}"),
        };
        assert!(lw2 == live_0.0 || lw2 == live_1.0);
        assert_ne!(
            lw1, lw2,
            "two live asks must spread across live_0 and live_1"
        );
        let _ = scrape_stage.send(2);
        let _ = stop_t0.send(());
        let _ = stop_t1.send(());
        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn a_mirror_ask_for_an_earlier_unshadowed_binding_is_declined() {
    use smg_grand_central::service::proto::ShedReason;

    const GATEWAY: &str = "gateway-mirror-precedence";

    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let spec_path = dir.path().join("precedence.yaml");
    // Unshadowed `small-*` binding precedes shadowed catch-all `*`.
    std::fs::write(
        &spec_path,
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  current: { filter: [healthy], pick: round-robin }
bindings:
  - match: { model: \"small-*\" }
    labels: [lane=live]
    profile: current
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("write spec");
    controller
        .spec_file(&spec_path)
        .await
        .expect("controller accepts spec");
    let (store, holder) = (controller.store(), controller.workers());
    let add = |key: &str, lane: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            models: vec!["small-1".to_owned(), "other-1".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        ready(&holder, &store, facts).expect("ready worker")
    };
    let _live = add("http://live-prec:8000", "live");
    let trial = add("http://trial-prec:8000", "trial");

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let (tx, rx) = mpsc::channel(8);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session")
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

        let (ask_tx, ask_rx) = mpsc::channel(8);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        let ask = |id: &[u8], model: &str| {
            let mut facts = RequestFacts::default();
            model.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = true;
            req
        };

        // `small-1` matches the earlier unshadowed binding: must decline under `binding`.
        ask_tx
            .send(ask(b"small", "small-1"))
            .await
            .expect("send small");
        let ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("small answer")
            .expect("ok")
            .expect("frame");
        assert!(
            matches!(
                ans.answer,
                Some(decide_answer::Answer::Decision(ref d))
                    if d.leases.is_empty()
                        && matches!(
                            d.outcome,
                            Some(decision::Outcome::Shed(ref s))
                                if s.reason == ShedReason::PolicyDeclined as i32
                                    && s.emptied_by == "binding"
                        )
            ),
            "unshadowed small-* binding must decline mirror asks, got {ans:?}"
        );

        // `other-1` falls through to shadowed `*`: must place on trial.
        ask_tx
            .send(ask(b"other", "other-1"))
            .await
            .expect("send other");
        let ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("other answer")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            ans.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == trial.0)
        ));

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn a_live_retry_with_same_request_id_does_not_abandon_a_waiting_mirror_lease() {
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{completed::Class, Completed, Dispatched, Side},
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-retry-iso";
    const MODEL: &str = "model-a";

    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let spec_path = dir.path().join("shadow.yaml");
    std::fs::write(
        &spec_path,
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  current: { filter: [healthy], pick: round-robin }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("write spec");
    controller
        .spec_file(&spec_path)
        .await
        .expect("controller accepts shadow spec");
    let (store, holder) = (controller.store(), controller.workers());
    let add = |key: &str, lane: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        ready(&holder, &store, facts).expect("ready worker")
    };
    let live = add("http://live-retry:8000", "live");
    let trial = add("http://trial-retry:8000", "trial");

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(crate::shutdown::requested(stopped));
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let (tx, rx) = mpsc::channel(8);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("session")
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

        let (ask_tx, ask_rx) = mpsc::channel(8);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        let ask = |id: &[u8], mirror: bool, again: bool| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req.again = again;
            req
        };

        // 1. Mirror lease is issued and still waiting (not yet dispatched) under `same-id`.
        ask_tx
            .send(ask(b"same-id", true, false))
            .await
            .expect("send mirror");
        let m_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("mirror answer")
            .expect("ok")
            .expect("frame");
        let mirror_lease = match m_ans.answer {
            Some(decide_answer::Answer::Decision(d)) => match d.outcome {
                Some(decision::Outcome::Pick(p)) => {
                    assert_eq!(p.targets[0].id, trial.0);
                    d.leases[0].id
                }
                other => panic!("expected Pick, got {other:?}"),
            },
            other => panic!("expected Decision, got {other:?}"),
        };

        // 2. Live retry (`again = true`) under the same request ID must NOT abandon mirror_lease.
        ask_tx
            .send(ask(b"same-id", false, true))
            .await
            .expect("send live retry");
        let l_ans = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("live retry answer")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            l_ans.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == live.0)
        ));

        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        assert!(
            MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some(),
            "live retry with same request_id must not abandon waiting mirror lease"
        );

        // 3. The waiting mirror lease remains dispatchable and completes cleanly.
        let mut d = Dispatched::default();
        d.lease_id = mirror_lease;
        d.side = Side::Single.into();
        d.since_decision_micros = 50;
        let mut c = Completed::default();
        c.lease_id = mirror_lease;
        c.side = Side::Single.into();
        c.served = trial.0;
        c.status = 200;
        c.class = Class::Ok.into();
        c.duration_micros = 1_000;
        for f in [
            gateway_frame::Frame::Dispatched(d),
            gateway_frame::Frame::Completed(c),
        ] {
            let mut gf = GatewayFrame::default();
            gf.frame = Some(f);
            tx.send(gf).await.expect("send mirror completion");
        }
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some() {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for lease {mirror_lease} to complete"));

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn mirror_reconnect_reconciles_lost_dispatch_orphan_expiry_metrics_and_cross_leader_failover()
{
    use smg_grand_central::service::{
        client::Link,
        proto::{
            completed::Class, identity, Completed, Dispatched, Identity, Lease, LeaseAssertion,
            Side,
        },
    };
    use tonic::transport::Endpoint;

    const GATEWAY: &str = "gateway-mirror-reconnect";
    const MODEL: &str = "model-a";

    let spec = "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
  routing_key: { sources: [{ header: x-session }] }
sessions:
  sticky: { ttl_s: 300 }
admissions:
  capped:
    load_limits:
      single: [{ limit: 1, metrics: [{ name: sent.requests }] }]
    scheduler:
      retry_after_s: { min: 1, max: 2 }
      queues: [{ size: 8, timeout_ms: 5000 }]
profiles:
  current: { filter: [healthy], pick: round-robin }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    sessions: sticky
    admission: capped
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
";

    let make_controller = |spec_path: std::path::PathBuf| async move {
        let mut controller = Controller::bind(config()).await.expect("bind");
        controller
            .identity_as_told("gateway")
            .expect("gateway listener");
        std::fs::write(&spec_path, spec).expect("write spec");
        controller.spec_file(&spec_path).await.expect("accept spec");
        let (store, holder) = (controller.store(), controller.workers());
        let add = |key: &str, lane: &str| {
            let mut facts = WorkerFacts {
                key: key.to_owned(),
                engine: key.to_owned(),
                incarnation: 1,
                role: Role::Single,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                ..WorkerFacts::default()
            };
            facts.labels.insert("lane".to_owned(), lane.to_owned());
            ready(&holder, &store, facts).expect("ready worker")
        };
        let live_w = add("http://live-rec:8000", "live");
        let trial_w = add("http://trial-rec:8000", "trial");
        let addresses = controller.addresses();
        let readiness = controller.readiness();
        (controller, store, addresses, readiness, live_w, trial_w)
    };

    let dir = tempfile::TempDir::new().expect("tempdir");
    let (c1, store1, addr1, mut ready1, live1, trial1) =
        make_controller(dir.path().join("leader1.yaml")).await;
    let (stop1, stopped1) = oneshot::channel::<()>();
    let serve1 = c1.serve(crate::shutdown::requested(stopped1));

    let metric_of = |body: &str, result: &str| -> u64 {
        let needle = format!("smg_grand_central_hello_leases_total{{result=\"{result}\"}} ");
        body.lines()
            .find_map(|line| line.strip_prefix(&needle))
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    };

    let pick_id = |dec: &Decision| match &dec.outcome {
        Some(decision::Outcome::Pick(p)) => p.targets[0].id,
        other => panic!("expected Pick, got {other:?}"),
    };

    let probe = async {
        assert_eq!(ready1.wait_for(State::Leader).await, Some(State::Leader));
        let gw1_addr = addr1.of(Scope::Gateway).expect("gw1");
        let ep1 = Endpoint::from_shared(format!("http://{gw1_addr}")).expect("ep1");
        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));

        let ask_req = |id: &[u8], mirror: bool, session_key: u64| {
            let mut facts = RequestFacts::default();
            MODEL.clone_into(&mut facts.model);
            facts.phase = proto::Phase::Single.into();
            facts.budget_micros = 5_000_000;
            if session_key != 0 {
                let mut ident = Identity::default();
                ident.form = Some(identity::Form::Hash(session_key));
                facts.session_key = Some(ident);
            }
            let mut req = DecideRequest::default();
            req.request_id = id.to_vec();
            req.facts = Some(facts);
            req.mirror = mirror;
            req.holds_requests = !mirror;
            req
        };

        // 1. Connect via Link, dispatch mirror m1 (session key 55 -> trial1), and queue a live
        //    ticket behind a completed live request without sending Released(Ticket).
        let link = Link::connect(ep1, GATEWAY).await.expect("connect");
        let (m1_dec, _) = link
            .ask(ask_req(b"m-only", true, 55), Duration::from_secs(5))
            .await
            .expect("m1 decision");
        let m1_id = m1_dec.leases[0].id;
        assert_eq!(pick_id(&m1_dec), trial1.0);
        let mut d1 = Dispatched::default();
        d1.lease_id = m1_id;
        d1.side = Side::Single.into();
        link.queue_frame(gateway_frame::Frame::Dispatched(d1));
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store1, gw, LeaseId(m1_id)).is_none_or(|r| r.state.is_issued())
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for mirror lease {m1_id} dispatch"));

        let (l_dec, _) = link
            .ask(ask_req(b"live-fill", false, 0), Duration::from_secs(5))
            .await
            .expect("live fill");
        let l_fill_id = l_dec.leases[0].id;
        let mut dl = Dispatched::default();
        dl.lease_id = l_fill_id;
        dl.side = Side::Single.into();
        link.queue_frame(gateway_frame::Frame::Dispatched(dl));
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store1, gw, LeaseId(l_fill_id))
                .is_none_or(|r| r.state.is_issued())
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for live lease {l_fill_id} dispatch"));
        let (q_dec, _) = link
            .ask(ask_req(b"live-q", false, 0), Duration::from_secs(5))
            .await
            .expect("live queued");
        assert!(
            matches!(q_dec.outcome, Some(decision::Outcome::Queue(_))),
            "expected Queue, got {q_dec:?}"
        );
        let mut cl = Completed::default();
        cl.lease_id = l_fill_id;
        cl.side = Side::Single.into();
        cl.served = live1.0;
        cl.status = 200;
        cl.class = Class::Ok.into();
        link.queue_frame(gateway_frame::Frame::Completed(cl));
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store1, gw, LeaseId(l_fill_id)).is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for live lease {l_fill_id} completion"));

        // Issue mirror m2 without sending its Dispatched frame (simulating lost Dispatched).
        let (m2_dec, _) = link
            .ask(ask_req(b"m-lost-disp", true, 55), Duration::from_secs(5))
            .await
            .expect("m2 decision");
        let m2_id = m2_dec.leases[0].id;
        let m2_term = m2_dec.leases[0].term;
        assert!(MemoryStore::get(&store1, gw, LeaseId(m2_id))
            .expect("m2 issued")
            .state
            .is_issued());

        // Same-leader mirror-only resume=true reconciles m1 and lost-Dispatched m2, clears stale
        // live ticket, and keeps hello_leases_total{result="not_restored"} at 0.
        let mut raw = GrandCentralClient::connect(format!("http://{gw1_addr}"))
            .await
            .expect("raw connect");
        let assert_mirror = |id: u64, term: u64| {
            let mut l = Lease::default();
            l.id = id;
            l.term = term;
            l.kind = proto::LeaseKind::Credit.into();
            l.side = Side::Single.into();
            let mut a = LeaseAssertion::default();
            a.lease = Some(l);
            a.request_id = b"m".to_vec();
            a.worker_id = trial1.0;
            a.dispatched = true;
            a.chosen = true;
            a
        };
        let (tx, rx) = mpsc::channel(8);
        let mut sess = raw
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("raw session")
            .into_inner();
        let mut h = Hello::default();
        GATEWAY.clone_into(&mut h.gateway_id);
        (h.protocol_min, h.protocol_max) = (3, 4);
        h.lease_count = 2;
        h.resume = true;
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(h));
        tx.send(hf).await.expect("send hello");
        let mut pg = proto::HelloPage::default();
        pg.leases = vec![
            assert_mirror(m1_id, m1_dec.leases[0].term),
            assert_mirror(m2_id, m2_term),
        ];
        pg.last = true;
        let mut pf = GatewayFrame::default();
        pf.frame = Some(gateway_frame::Frame::HelloPage(pg));
        tx.send(pf).await.expect("send page");
        let w = timeout(Duration::from_secs(10), sess.message())
            .await
            .expect("welcome")
            .expect("ok")
            .expect("frame");
        assert!(
            matches!(w.frame, Some(controller_frame::Frame::Welcome(ref welcome)) if welcome.leases_restored == 2),
            "expected leases_restored == 2, got {w:?}"
        );
        assert!(matches!(
            MemoryStore::get(&store1, gw, LeaseId(m1_id))
                .expect("m1 kept")
                .state,
            LeaseState::Dispatched { .. }
        ));
        assert!(matches!(
            MemoryStore::get(&store1, gw, LeaseId(m2_id))
                .expect("m2 reconciled")
                .state,
            LeaseState::Dispatched { .. }
        ));
        let (_, metrics1) = http_get(addr1.admin, "/metrics").await.expect("metrics1");
        assert_eq!(metric_of(&metrics1, "restored"), 2);
        assert_eq!(metric_of(&metrics1, "not_restored"), 0);

        let (ask_tx, ask_rx) = mpsc::channel(4);
        let mut ans = raw
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        ask_tx
            .send(ask_req(b"live-after-clear", false, 0))
            .await
            .expect("send live");
        let got = timeout(Duration::from_secs(10), ans.message())
            .await
            .expect("live answer")
            .expect("ok")
            .expect("frame");
        assert!(
            matches!(
                got.answer,
                Some(decide_answer::Answer::Decision(ref d))
                    if matches!(d.outcome, Some(decision::Outcome::Pick(_)))
            ),
            "cancelled live ticket must not block placement after mirror-only resume: {got:?}"
        );

        // 2. Paged reconnect omitting m2 expires orphaned m2 immediately.
        drop(ask_tx);
        drop(ans);
        drop(tx);
        drop(sess);
        let (tx2, rx2) = mpsc::channel(8);
        let mut sess2 = raw
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx2)))
            .await
            .expect("raw session 2")
            .into_inner();
        let mut h2 = Hello::default();
        GATEWAY.clone_into(&mut h2.gateway_id);
        (h2.protocol_min, h2.protocol_max) = (3, 4);
        h2.lease_count = 1;
        h2.resume = true;
        let mut hf2 = GatewayFrame::default();
        hf2.frame = Some(gateway_frame::Frame::Hello(h2));
        tx2.send(hf2).await.expect("send hello2");
        let mut pg2 = proto::HelloPage::default();
        pg2.leases = vec![assert_mirror(m1_id, m1_dec.leases[0].term)];
        pg2.last = true;
        let mut pf2 = GatewayFrame::default();
        pf2.frame = Some(gateway_frame::Frame::HelloPage(pg2));
        tx2.send(pf2).await.expect("send page2");
        let _ = timeout(Duration::from_secs(10), sess2.message())
            .await
            .expect("welcome2")
            .expect("ok")
            .expect("frame");
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store1, gw, LeaseId(m2_id)).is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("orphaned mirror lease {m2_id} must expire when omitted"));
        drop(tx2);
        drop(sess2);

        // 3. Cross-leader failover: start leader c2 after c1 leads so c2.term >= c1.term.
        let (c2, store2, addr2, mut ready2, live2, trial2) =
            make_controller(dir.path().join("leader2.yaml")).await;
        let (stop2, stopped2) = oneshot::channel::<()>();
        let serve2 = c2.serve(crate::shutdown::requested(stopped2));
        let failover = async {
            assert_eq!(ready2.wait_for(State::Leader).await, Some(State::Leader));
            let gw2_addr = addr2.of(Scope::Gateway).expect("gw2");
            let ep2 = Endpoint::from_shared(format!("http://{gw2_addr}")).expect("ep2");
            link.redial(ep2, GATEWAY).await.expect("failover redial");
            assert_eq!(link.welcome().leases_restored, 2);
            assert_eq!(
                link.welcome().pins_restored,
                0,
                "mirror dispatch must never restore a pin into the live session table"
            );
            let rec2 = MemoryStore::get(&store2, gw, LeaseId(m1_id)).expect("m1 restored on c2");
            assert!(matches!(rec2.state, LeaseState::Dispatched { .. }));
            assert_eq!(rec2.target, trial2);
            let (_, metrics2) = http_get(addr2.admin, "/metrics").await.expect("metrics2");
            assert_eq!(metric_of(&metrics2, "restored"), 2);
            assert_eq!(metric_of(&metrics2, "not_restored"), 0);

            // Live ask on key 55 must land on live2 (no shadow pin leaked into live session table).
            let (live_after, _) = link
                .ask(ask_req(b"live-key-55", false, 55), Duration::from_secs(5))
                .await
                .expect("live on c2");
            assert_eq!(
                pick_id(&live_after),
                live2.0,
                "mirror pin on key 55 must never steer live requests to shadow worker"
            );

            // Completing restored mirror m1 on c2 frees it cleanly.
            let mut cm = Completed::default();
            cm.lease_id = m1_id;
            cm.side = Side::Single.into();
            cm.served = trial2.0;
            cm.status = 200;
            cm.class = Class::Ok.into();
            link.queue_frame(gateway_frame::Frame::Completed(cm));
            timeout(Duration::from_secs(10), async {
                while MemoryStore::get(&store2, gw, LeaseId(m1_id)).is_some() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("restored mirror {m1_id} did not complete on c2"));

            stop2.send(()).expect("stop2");
        };
        let (r2, ()) = tokio::join!(serve2, failover);
        r2.expect("c2 clean");

        stop1.send(()).expect("stop1");
    };
    let (served, ()) = tokio::join!(serve1, probe);
    served.expect("clean stop");
}
