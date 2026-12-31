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
                while MemoryStore::get(&store, gw, LeaseId(lease)).is_some() {
                    tokio::time::sleep(Duration::from_millis(3)).await;
                }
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
        while MemoryStore::get(&store, gw, LeaseId(copy_lease)).is_some() {
            tokio::time::sleep(Duration::from_millis(3)).await;
        }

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
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{completed::Class, Completed, Dispatched, Side},
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-least-load";
    const MODEL: &str = "model-ll";

    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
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
    let live_0 = add("http://live-ll-0:8000", "live");
    let trial_0 = add("http://trial-ll-0:8000", "trial");
    let trial_1 = add("http://trial-ll-1:8000", "trial");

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

        // Completing m1 decrements w1's copies send count so a third mirror ask returns to w1.
        let mut d = Dispatched::default();
        d.lease_id = l1;
        d.side = Side::Single.into();
        d.since_decision_micros = 50;
        let mut c = Completed::default();
        c.lease_id = l1;
        c.side = Side::Single.into();
        c.served = w1;
        c.status = 200;
        c.class = Class::Ok.into();
        c.duration_micros = 1_000;
        for f in [
            gateway_frame::Frame::Dispatched(d),
            gateway_frame::Frame::Completed(c),
        ] {
            let mut gf = GatewayFrame::default();
            gf.frame = Some(f);
            tx.send(gf).await.expect("send m1 completion");
        }
        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        while MemoryStore::get(&store, gw, LeaseId(l1)).is_some() {
            tokio::time::sleep(Duration::from_millis(3)).await;
        }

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
            w3, w1,
            "completed mirror lease must free w1 in copies least-load"
        );

        // Live ask still picks live_0 cleanly while m2 is in flight.
        ask_tx.send(ask(b"live1", false)).await.expect("send live1");
        let live1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("live1")
            .expect("ok")
            .expect("frame");
        assert!(matches!(
            live1.answer,
            Some(decide_answer::Answer::Decision(ref d))
                if matches!(d.outcome, Some(decision::Outcome::Pick(ref p)) if p.targets[0].id == live_0.0)
        ));
        let _ = l2;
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
        while MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some() {
            tokio::time::sleep(Duration::from_millis(3)).await;
        }

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn same_leader_reconnect_with_live_lease_keeps_running_mirror_lease_alive() {
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{
            completed::Class, Completed, Dispatched, HelloPage, LeaseAssertion, Side,
        },
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-reconnect";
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
    let live = add("http://live-reconn:8000", "live");
    let trial = add("http://trial-reconn:8000", "trial");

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

        let (tx1, rx1) = mpsc::channel(16);
        let mut sess1 = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx1)))
            .await
            .expect("session 1")
            .into_inner();
        let mut hello1 = Hello::default();
        GATEWAY.clone_into(&mut hello1.gateway_id);
        (hello1.protocol_min, hello1.protocol_max) = (3, 4);
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello1));
        tx1.send(hf).await.expect("hello 1");
        let _ = timeout(Duration::from_secs(10), sess1.message())
            .await
            .expect("welcome 1")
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

        // Issue and dispatch both one live lease and one mirror lease.
        ask_tx.send(ask(b"l1", false)).await.expect("send l1");
        let l1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l1")
            .expect("ok")
            .expect("frame");
        let live_lease_proto = match l1.answer {
            Some(decide_answer::Answer::Decision(d)) => d.leases[0],
            other => panic!("expected live Decision, got {other:?}"),
        };
        let live_lease = live_lease_proto.id;

        ask_tx.send(ask(b"m1", true)).await.expect("send m1");
        let m1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m1")
            .expect("ok")
            .expect("frame");
        let mut mirror_lease_proto = match m1.answer {
            Some(decide_answer::Answer::Decision(d)) => d.leases[0],
            other => panic!("expected mirror Decision, got {other:?}"),
        };
        let mirror_lease = mirror_lease_proto.id;
        mirror_lease_proto.session_key = 0;

        for lease_id in [live_lease, mirror_lease] {
            let mut d = Dispatched::default();
            d.lease_id = lease_id;
            d.side = Side::Single.into();
            d.since_decision_micros = 50;
            let mut gf = GatewayFrame::default();
            gf.frame = Some(gateway_frame::Frame::Dispatched(d));
            tx1.send(gf).await.expect("dispatch");
        }
        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        for lease_id in [live_lease, mirror_lease] {
            timeout(Duration::from_secs(10), async {
                while MemoryStore::get(&store, gw, LeaseId(lease_id))
                    .is_none_or(|r| r.state.is_issued())
                {
                    tokio::time::sleep(Duration::from_millis(3)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for lease {lease_id} dispatch"));
        }
        drop(tx1);
        drop(sess1);

        // Reconnect the same gateway to the same leader listing both the live lease and the
        // running mirror lease (marked chosen=true, as Link sends).
        let (tx2, rx2) = mpsc::channel(16);
        let mut sess2 = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx2)))
            .await
            .expect("session 2")
            .into_inner();
        let mut hello2 = Hello::default();
        GATEWAY.clone_into(&mut hello2.gateway_id);
        (hello2.protocol_min, hello2.protocol_max) = (3, 4);
        hello2.resume = true;
        hello2.lease_count = 2;
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello2));
        tx2.send(hf).await.expect("hello 2");

        let mut page = HelloPage::default();
        page.last = true;
        let mut assertion = LeaseAssertion::default();
        assertion.lease = Some(live_lease_proto);
        assertion.dispatched = true;
        assertion.worker_id = live.0;
        assertion.request_id = b"l1".to_vec();
        page.leases.push(assertion);
        let mut mirror_assertion = LeaseAssertion::default();
        mirror_assertion.lease = Some(mirror_lease_proto);
        mirror_assertion.dispatched = true;
        mirror_assertion.chosen = true;
        mirror_assertion.worker_id = trial.0;
        mirror_assertion.request_id = b"m1".to_vec();
        page.leases.push(mirror_assertion);
        let mut pf = GatewayFrame::default();
        pf.frame = Some(gateway_frame::Frame::HelloPage(page));
        tx2.send(pf).await.expect("hello page");

        let _ = timeout(Duration::from_secs(10), sess2.message())
            .await
            .expect("welcome 2")
            .expect("ok")
            .expect("frame");

        // The running mirror lease must STILL be on file (not expired by release_unlisted).
        assert!(
            MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some(),
            "same-leader reconnect listing mirror lease {mirror_lease} as chosen must keep it alive"
        );

        // And the mirror lease still completes cleanly on session 2.
        let mut c = Completed::default();
        c.lease_id = mirror_lease;
        c.side = Side::Single.into();
        c.served = trial.0;
        c.status = 200;
        c.class = Class::Ok.into();
        c.duration_micros = 1_000;
        let mut cf = GatewayFrame::default();
        cf.frame = Some(gateway_frame::Frame::Completed(c));
        tx2.send(cf).await.expect("complete mirror");
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some() {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for mirror lease {mirror_lease} completion"));

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn same_leader_reconnect_with_only_a_running_mirror_keeps_it_alive() {
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{
            completed::Class, Completed, Dispatched, HelloPage, LeaseAssertion, Side,
        },
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-only-reconnect";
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
    let _live = add("http://live-only-reconn:8000", "live");
    let trial = add("http://trial-only-reconn:8000", "trial");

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

        let (tx1, rx1) = mpsc::channel(16);
        let mut sess1 = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx1)))
            .await
            .expect("session 1")
            .into_inner();
        let mut hello1 = Hello::default();
        GATEWAY.clone_into(&mut hello1.gateway_id);
        (hello1.protocol_min, hello1.protocol_max) = (3, 4);
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello1));
        tx1.send(hf).await.expect("hello 1");
        let _ = timeout(Duration::from_secs(10), sess1.message())
            .await
            .expect("welcome 1")
            .expect("ok")
            .expect("frame");

        let (ask_tx, ask_rx) = mpsc::channel(8);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(ask_rx)))
            .await
            .expect("decide")
            .into_inner();
        let mut facts = RequestFacts::default();
        MODEL.clone_into(&mut facts.model);
        facts.phase = proto::Phase::Single.into();
        facts.budget_micros = 5_000_000;
        let mut req = DecideRequest::default();
        req.request_id = b"m-only".to_vec();
        req.facts = Some(facts);
        req.mirror = true;
        ask_tx.send(req).await.expect("send m-only");
        let m1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m1")
            .expect("ok")
            .expect("frame");
        let mut mirror_proto = match m1.answer {
            Some(decide_answer::Answer::Decision(d)) => d.leases[0],
            other => panic!("expected mirror Decision, got {other:?}"),
        };
        let mirror_lease = mirror_proto.id;
        mirror_proto.session_key = 0;

        let mut d = Dispatched::default();
        d.lease_id = mirror_lease;
        d.side = Side::Single.into();
        d.since_decision_micros = 50;
        let mut gf = GatewayFrame::default();
        gf.frame = Some(gateway_frame::Frame::Dispatched(d));
        tx1.send(gf).await.expect("dispatch mirror");

        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(mirror_lease))
                .is_none_or(|r| r.state.is_issued())
            {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for mirror lease {mirror_lease} dispatch"));
        drop(tx1);
        drop(sess1);

        // Reconnect holding ONLY the running mirror lease (listed as chosen=true on HelloPage).
        let (tx2, rx2) = mpsc::channel(16);
        let mut sess2 = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx2)))
            .await
            .expect("session 2")
            .into_inner();
        let mut hello2 = Hello::default();
        GATEWAY.clone_into(&mut hello2.gateway_id);
        (hello2.protocol_min, hello2.protocol_max) = (3, 4);
        hello2.resume = true;
        hello2.lease_count = 1;
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello2));
        tx2.send(hf).await.expect("hello 2");

        let mut page = HelloPage::default();
        page.last = true;
        let mut assertion = LeaseAssertion::default();
        assertion.lease = Some(mirror_proto);
        assertion.dispatched = true;
        assertion.chosen = true;
        assertion.worker_id = trial.0;
        assertion.request_id = b"m-only".to_vec();
        page.leases.push(assertion);
        let mut pf = GatewayFrame::default();
        pf.frame = Some(gateway_frame::Frame::HelloPage(page));
        tx2.send(pf).await.expect("hello page");

        let _ = timeout(Duration::from_secs(10), sess2.message())
            .await
            .expect("welcome 2")
            .expect("ok")
            .expect("frame");

        assert!(
            MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some(),
            "mirror-only reconnect listing mirror lease {mirror_lease} as chosen must keep it alive"
        );

        let mut c = Completed::default();
        c.lease_id = mirror_lease;
        c.side = Side::Single.into();
        c.served = trial.0;
        c.status = 200;
        c.class = Class::Ok.into();
        c.duration_micros = 1_000;
        let mut cf = GatewayFrame::default();
        cf.frame = Some(gateway_frame::Frame::Completed(c));
        tx2.send(cf).await.expect("complete mirror");
        timeout(Duration::from_secs(10), async {
            while MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_some() {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for mirror lease {mirror_lease} completion"));

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn same_leader_paged_reconnect_releases_orphaned_mirror_whose_completion_was_lost() {
    use smg_grand_central::{
        engine::fingerprint,
        service::proto::{Dispatched, HelloPage, LeaseAssertion, Side},
        store::{GatewayId, MemoryStore},
        tracking::LeaseId,
    };

    const GATEWAY: &str = "gateway-mirror-orphan-release";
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
    let live = add("http://live-orphan:8000", "live");
    let _trial = add("http://trial-orphan:8000", "trial");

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

        let (tx1, rx1) = mpsc::channel(16);
        let mut sess1 = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx1)))
            .await
            .expect("session 1")
            .into_inner();
        let mut hello1 = Hello::default();
        GATEWAY.clone_into(&mut hello1.gateway_id);
        (hello1.protocol_min, hello1.protocol_max) = (3, 4);
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello1));
        tx1.send(hf).await.expect("hello 1");
        let _ = timeout(Duration::from_secs(10), sess1.message())
            .await
            .expect("welcome 1")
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

        ask_tx.send(ask(b"l1", false)).await.expect("send l1");
        let l1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("l1")
            .expect("ok")
            .expect("frame");
        let live_proto = match l1.answer {
            Some(decide_answer::Answer::Decision(d)) => d.leases[0],
            other => panic!("expected live Decision, got {other:?}"),
        };
        let live_lease = live_proto.id;

        ask_tx.send(ask(b"m1", true)).await.expect("send m1");
        let m1 = timeout(Duration::from_secs(10), answers.message())
            .await
            .expect("m1")
            .expect("ok")
            .expect("frame");
        let mirror_lease = match m1.answer {
            Some(decide_answer::Answer::Decision(d)) => d.leases[0].id,
            other => panic!("expected mirror Decision, got {other:?}"),
        };

        for lease_id in [live_lease, mirror_lease] {
            let mut d = Dispatched::default();
            d.lease_id = lease_id;
            d.side = Side::Single.into();
            d.since_decision_micros = 50;
            let mut gf = GatewayFrame::default();
            gf.frame = Some(gateway_frame::Frame::Dispatched(d));
            tx1.send(gf).await.expect("dispatch");
        }
        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        for lease_id in [live_lease, mirror_lease] {
            timeout(Duration::from_secs(10), async {
                while MemoryStore::get(&store, gw, LeaseId(lease_id))
                    .is_none_or(|r| r.state.is_issued())
                {
                    tokio::time::sleep(Duration::from_millis(3)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for lease {lease_id} dispatch"));
        }
        drop(tx1);
        drop(sess1);

        // Reconnect listing ONLY live_lease (simulating a mirror whose Completed was dequeued by
        // transport and lost, so Link no longer holds mirror_lease).
        let (tx2, rx2) = mpsc::channel(16);
        let mut sess2 = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(rx2)))
            .await
            .expect("session 2")
            .into_inner();
        let mut hello2 = Hello::default();
        GATEWAY.clone_into(&mut hello2.gateway_id);
        (hello2.protocol_min, hello2.protocol_max) = (3, 4);
        hello2.resume = true;
        hello2.lease_count = 1;
        let mut hf = GatewayFrame::default();
        hf.frame = Some(gateway_frame::Frame::Hello(hello2));
        tx2.send(hf).await.expect("hello 2");

        let mut page = HelloPage::default();
        page.last = true;
        let mut assertion = LeaseAssertion::default();
        assertion.lease = Some(live_proto);
        assertion.dispatched = true;
        assertion.worker_id = live.0;
        assertion.request_id = b"l1".to_vec();
        page.leases.push(assertion);
        let mut pf = GatewayFrame::default();
        pf.frame = Some(gateway_frame::Frame::HelloPage(page));
        tx2.send(pf).await.expect("hello page");

        let _ = timeout(Duration::from_secs(10), sess2.message())
            .await
            .expect("welcome 2")
            .expect("ok")
            .expect("frame");

        assert!(
            MemoryStore::get(&store, gw, LeaseId(live_lease)).is_some(),
            "listed live lease {live_lease} must stay alive"
        );
        assert!(
            MemoryStore::get(&store, gw, LeaseId(mirror_lease)).is_none(),
            "unlisted orphaned mirror lease {mirror_lease} must be released on paged reconnect"
        );

        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}
