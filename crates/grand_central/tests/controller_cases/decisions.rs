use std::{
    collections::BTreeSet,
    io::Write,
    time::{Duration, Instant},
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{fingerprint, Role, WorkerId},
    service::{
        controller::{Config, Controller, Scope, State},
        proto::{
            self, busy, controller_frame, decide_answer, decision, gateway_frame,
            grand_central_client::GrandCentralClient, Credit, DecideRequest, Decision,
            GatewayFrame, Hello, LeaderRequest, RequestFacts,
        },
    },
    store::{GatewayId, LeaseState, MemoryStore, WorkerFacts},
    tracking::LeaseId,
};
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use tonic::{codegen::tokio_stream::wrappers::ReceiverStream, Code};

use crate::{config, net::http_get, ready, stating};

#[path = "decisions/demands.rs"]
mod demands;

#[tokio::test]
async fn a_present_gateway_is_answered_which_worker_on_its_decide_stream() {
    const GATEWAY: &str = "gateway-a";
    const MODEL: &str = "model-a";
    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let mut workers = Vec::new();
    for name in ["w0", "w1", "w2"] {
        let key = format!("http://{name}.fleet:8000");
        let stated = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            max_running: Some(256),
            ..WorkerFacts::default()
        };
        let id = ready(&holder, &store, stated).expect("a ready worker");
        workers.push(id.0);
    }
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    store.apply(spec).expect("above the unbound start");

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

        let (_unsent, sent) = mpsc::channel::<DecideRequest>(1);
        let refused = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect_err("no session of the gateway stands");
        assert_eq!(refused.code(), Code::FailedPrecondition);
        assert_eq!(
            refused.message(),
            "no session of this gateway stands on this controller: a decide stream is a present gateway's (say Hello on a Session stream first)"
        );

        let (frames, sent) = mpsc::channel(4);
        let mut session = client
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
        let answer = timeout(Duration::from_secs(20), session.message())
            .await
            .expect("a Welcome within the case's patience")
            .expect("a frame, not a status")
            .expect("a frame, not the stream's end");
        let window = match answer.frame {
            Some(controller_frame::Frame::Welcome(welcome)) => {
                assert_eq!(welcome.max_decide_streams, 256);
                welcome.decide_window
            }
            other => panic!("a Welcome answers a Hello: {other:?}"),
        };
        assert_eq!(window, 128);

        let (requests, sent) = mpsc::channel(256);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();
        for id in 0..window {
            requests
                .send({
                    let mut decide_request = DecideRequest::default();
                    decide_request.request_id = id.to_be_bytes().to_vec();
                    decide_request.facts = Some({
                        let mut request_facts = RequestFacts::default();
                        request_facts.model = MODEL.to_owned();
                        request_facts.seed = u64::from(id);
                        request_facts.budget_micros = 5_000_000;
                        request_facts
                    });
                    decide_request.constraints = None;
                    decide_request.again = false;
                    decide_request
                })
                .await
                .expect("the stream takes the request");
        }
        let (mut decided, mut credit) = (0u32, 0u32);
        let mut seen = BTreeSet::new();
        let mut term = None;
        while credit < window {
            let answer = timeout(Duration::from_secs(20), answers.message())
                .await
                .expect("an answer within the case's patience")
                .expect("an answer, not a status")
                .expect("an answer, not the stream's end");
            let first = *term.get_or_insert(answer.term);
            assert_eq!(answer.term, first, "the first take's term: {answer:?}");
            match answer.answer {
                Some(decide_answer::Answer::Decision(Decision {
                    outcome: Some(decision::Outcome::Pick(pick)),
                    ..
                })) => {
                    let bytes: [u8; 4] = answer
                        .request_id
                        .as_slice()
                        .try_into()
                        .expect("four-byte request id");
                    let id = u32::from_be_bytes(bytes);
                    assert!(id < window && seen.insert(id), "unexpected id {id}");
                    let target = pick.targets.first().expect("a target").id;
                    assert!(workers.contains(&target), "{target}");
                    decided += 1;
                }
                Some(decide_answer::Answer::Credit(Credit { window: grant, .. })) => {
                    assert!(answer.request_id.is_empty());
                    assert_eq!((grant, decided % grant), (window / 2, 0));
                    credit += grant;
                }
                other => panic!("a pick or a credit: {other:?}"),
            }
        }
        assert_eq!((decided, seen.len() as u32), (window, window));

        requests
            .send({
                let mut decide_request = DecideRequest::default();
                decide_request.request_id = vec![0xff];
                decide_request.facts = Some({
                    let mut request_facts = RequestFacts::default();
                    request_facts.model = MODEL.to_owned();
                    request_facts
                });
                decide_request.constraints = None;
                decide_request.again = false;
                decide_request
            })
            .await
            .expect("the stream takes the request");
        let answer = timeout(Duration::from_secs(20), answers.message())
            .await
            .expect("an answer within the case's patience")
            .expect("an answer, not a status")
            .expect("an answer, not the stream's end");
        match answer.answer {
            Some(decide_answer::Answer::Busy(told)) => {
                assert_eq!(told.reason(), busy::Reason::BudgetGoneOnArrival);
            }
            other => panic!("a Busy: {other:?}"),
        }
        let (status, scrape) = http_get(addresses.admin, "/metrics").await.expect("GET");
        assert_eq!(status, 200);
        for line in [
            "smg_grand_central_decide_busy_total{reason=\"budget_gone_on_arrival\"} 1",
            "smg_grand_central_decide_busy_total{reason=\"queue_depth\"} 0",
            "smg_grand_central_decide_no_decision_total{cause=\"fault\"} 0",
            "smg_grand_central_decide_answers_dropped_total{cause=\"queue_full\"} 0",
        ] {
            assert!(scrape.contains(line), "{line}\n{scrape}");
        }

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

#[tokio::test]
async fn a_worker_added_over_the_wire_is_decided_for_a_present_gateway() {
    use smg_grand_central::service::proto::{
        register_worker_request::Mode, worker_event::Event, RegisterWorkerRequest, WireMode,
        WorkerSpec,
    };
    const GATEWAY: &str = "gateway-w";
    const MODEL: &str = "model-w";
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let store = controller.store();
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    store.apply(spec).expect("above the unbound start");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let gateway = addresses
            .of(Scope::Gateway)
            .expect("every scope is mounted");
        let control = addresses
            .of(Scope::Control)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{gateway}"))
            .await
            .expect("the listener accepts");
        let mut operator = GrandCentralClient::connect(format!("http://{control}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut session = client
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
        let answer = timeout(Duration::from_secs(20), session.message())
            .await
            .expect("a Welcome within the case's patience")
            .expect("a frame, not a status")
            .expect("a frame, not the stream's end");
        assert!(
            matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
            "a Welcome answers a Hello: {answer:?}"
        );
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();

        let mut request = RegisterWorkerRequest::default();
        request.spec = Some({
            let mut worker_spec = WorkerSpec::default();
            worker_spec.url = "http://w.fleet:8000".to_owned();
            worker_spec.wire = WireMode::Grpc as i32;
            worker_spec.role = proto::Role::Single as i32;
            worker_spec.models = vec![MODEL.to_owned()];
            worker_spec.health_policy = Some({
                let mut health_policy = proto::HealthPolicy::default();
                health_policy.disabled = true;
                health_policy
            });
            worker_spec
        });
        request.mode = Mode::Add as i32;
        request.wait_ready = false;
        let added = operator
            .register_worker(stating(Some("operator-w"), request))
            .await
            .expect("the add is taken")
            .into_inner();
        let id = match added.event {
            Some(Event::Registered(row)) => WorkerId(row.id),
            other => panic!("a registration's answer: {other:?}"),
        };
        let answered = Instant::now();

        let mut asked = 0u32;
        loop {
            asked += 1;
            requests
                .send({
                    let mut decide_request = DecideRequest::default();
                    decide_request.request_id = asked.to_be_bytes().to_vec();
                    decide_request.facts = Some({
                        let mut request_facts = RequestFacts::default();
                        request_facts.model = MODEL.to_owned();
                        request_facts.seed = u64::from(asked);
                        request_facts.budget_micros = 5_000_000;
                        request_facts
                    });
                    decide_request.constraints = None;
                    decide_request.again = false;
                    decide_request
                })
                .await
                .expect("the stream takes the request");
            let picked = loop {
                let answer = timeout(Duration::from_secs(20), answers.message())
                    .await
                    .expect("an answer within the case's patience")
                    .expect("an answer, not a status")
                    .expect("an answer, not the stream's end");
                match answer.answer {
                    Some(decide_answer::Answer::Credit(_)) => {}
                    Some(decide_answer::Answer::Decision(Decision {
                        outcome: Some(decision::Outcome::Pick(pick)),
                        ..
                    })) => break pick.targets.first().map(|target| target.id),
                    _ => break None,
                }
            };
            assert!(
                answered.elapsed() < Config::DEFAULT_LOAD_POLL_INTERVAL / 4,
                "not decided {:?} after its answer, over {asked} requests",
                answered.elapsed()
            );
            if picked == Some(id.0) {
                break;
            }
        }

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

type Named = Result<Vec<u64>, String>;

async fn named(
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
) -> Result<(Named, Option<proto::EncodePlaced>), String> {
    loop {
        let answer = timeout(Duration::from_secs(20), answers.message())
            .await
            .map_err(|_| "no answer within the case's patience".to_owned())?
            .map_err(|status| format!("a status, not an answer: {status:?}"))?
            .ok_or("the stream's end, not an answer")?;
        match answer.answer {
            Some(decide_answer::Answer::Credit(_)) => {}
            Some(decide_answer::Answer::Decision(Decision {
                outcome: Some(decision::Outcome::Pick(pick)),
                ..
            })) => {
                let targets = pick.targets.iter().map(|target| target.id).collect();
                return Ok((Ok(targets), answer.encode));
            }
            Some(decide_answer::Answer::Decision(Decision {
                outcome: Some(decision::Outcome::Shed(shed)),
                ..
            })) if shed.reason() == proto::ShedReason::NoEndpoints => {
                return Ok((Err(shed.emptied_by), answer.encode));
            }
            other => {
                return Err(format!(
                    "neither a pick nor a shed for no endpoint: {other:?}"
                ))
            }
        }
    }
}

#[tokio::test]
async fn a_served_dispatch_and_an_issue_feed_a_registered_scorer_without_lifecycle_hooks() {
    use std::sync::{Arc, Mutex};

    use smg_grand_central::{
        document::API_VERSION,
        engine::{Candidate, Scorer, TieBand},
        service::proto::{Dispatched, Side},
        stages::{Lifecycle, StageRegistry},
        tracking::{CreditedDispatches, DispatchCredit},
    };

    #[derive(Debug)]
    struct SentScore {
        sent: Arc<DispatchCredit>,
        seen: Arc<Mutex<Vec<(WorkerId, CreditedDispatches)>>>,
    }

    impl Lifecycle for SentScore {}

    impl Scorer for SentScore {
        fn name(&self) -> &'static str {
            "sent-score"
        }

        fn score(
            &self,
            facts: &smg_grand_central::engine::RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            let reads = self.sent.pass(facts);
            let mut seen = self.seen.lock().expect("the scores");
            seen.clear();
            for (&index, score) in kept.iter().zip(out) {
                let row = &candidates[index as usize];
                let sent = reads.of(row);
                seen.push((row.id, sent));
                *score = if sent.requests == 0 { 1.0 } else { 0.0 };
            }
            TieBand::NORMALIZED
        }
    }

    const GATEWAY: &str = "sender";
    const MODEL: &str = "work";
    const TOKENS: u32 = 367;
    const PATIENCE: Duration = Duration::from_secs(12);
    /// The budget each request states, in microseconds: time on the
    /// controller's clock from the frame's receipt.
    const BUDGET_MICROS: u32 = 1_470_000;
    const ASKS: u8 = 3;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let scores = Arc::clone(&seen);
    catalog
        .scorer_with("sent-score", move |build| {
            Ok(Box::new(SentScore {
                sent: build.dispatch_credit(),
                seen: Arc::clone(&scores),
            }))
        })
        .expect("a free name");
    let mut controller = Controller::bind_with(config(), catalog)
        .await
        .expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("the listener");

    let mut file = tempfile::NamedTempFile::new().expect("a policy file");
    write!(
        file,
        "apiVersion: {API_VERSION}\nprofiles:\n  work:\n    sent_ttl_ms: 24001\n    score: [sent-score]\n    pick: best\n"
    )
    .expect("the document is written");
    controller
        .spec_file(file.path())
        .await
        .expect("the document validates");

    let (store, holder) = (controller.store(), controller.workers());
    for key in [
        "http://first:8000",
        "http://second:8000",
        "http://third:8000",
    ] {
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

    let mut readiness = controller.readiness();
    let addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway listener");
    let (stop, stopped) = oneshot::channel::<()>();
    let (served, ()) = tokio::join!(
        controller.serve(async {
            let _ = stopped.await;
        }),
        async {
            timeout(PATIENCE, async {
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
                frames
                    .send({
                        let mut built = GatewayFrame::default();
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
                    .expect("the Hello");
                let welcome = session
                    .message()
                    .await
                    .expect("a frame")
                    .expect("a Welcome");
                assert!(matches!(
                    welcome.frame,
                    Some(controller_frame::Frame::Welcome(_))
                ));

                let (requests, sent) = mpsc::channel(4);
                let mut answers = client
                    .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
                    .await
                    .expect("a decide stream")
                    .into_inner();
                let mut decided = Vec::new();
                for id in [b"a", b"b", b"c"] {
                    // A runner that holds a request past its budget gets `Busy`; such an answer
                    // behind the whole budget is asked again under a new id.
                    let (mut asks, mut request_id) = (0, id.to_vec());
                    let (answer, took) = loop {
                        asks += 1;
                        seen.lock().expect("the scores").clear();
                        let asked = Instant::now();
                        requests
                            .send({
                                let mut decide_request = DecideRequest::default();
                                decide_request.request_id = request_id.clone();
                                decide_request.facts = Some({
                                    let mut request_facts = RequestFacts::default();
                                    request_facts.model = MODEL.to_owned();
                                    request_facts.prompt_tokens = TOKENS;
                                    request_facts.budget_micros = BUDGET_MICROS;
                                    request_facts
                                });
                                decide_request.constraints = None;
                                decide_request.again = false;
                                decide_request
                            })
                            .await
                            .expect("a request");
                        let answer = answers
                            .message()
                            .await
                            .expect("an answer")
                            .expect("a decision");
                        let took = asked.elapsed();
                        let gone = matches!(
                            &answer.answer,
                            Some(decide_answer::Answer::Busy(told))
                                if told.reason() == busy::Reason::BudgetGoneOnArrival
                        );
                        let scored = !seen.lock().expect("the scores").is_empty();
                        if gone
                            && !scored
                            && took >= Duration::from_micros(u64::from(BUDGET_MICROS))
                            && asks < ASKS
                        {
                            request_id.push(asks);
                            continue;
                        }
                        break (answer, took);
                    };
                    let Some(decide_answer::Answer::Decision(answer)) = answer.answer else {
                        panic!(
                            "a decision answers the request (ask {asks}, {took:?} behind its send): {answer:?}"
                        );
                    };
                    let Some(decision::Outcome::Pick(pick)) = answer.outcome else {
                        panic!("the decision picks a worker: {answer:?}");
                    };
                    let target = WorkerId(pick.targets[0].id);
                    {
                        let seen = seen.lock().expect("the scores");
                        for &counted in &decided {
                            assert!(
                                seen.iter().any(|&(id, sent)| {
                                    id == counted
                                        && (sent.requests, sent.tokens, sent.unsized_requests)
                                            == (1, u64::from(TOKENS), 0)
                                }),
                                "each request decided before reads in the count: {seen:?}"
                            );
                        }
                        assert!(
                            seen.contains(&(target, CreditedDispatches::default())),
                            "the pick is a worker sent nothing: {seen:?}"
                        );
                    }
                    decided.push(target);
                    if decided.len() == 1 {
                        let lease_id = answer.leases[0].id;
                        frames
                            .send({
                                let mut built = GatewayFrame::default();
                                built.seq = 1;
                                built.frame = Some(gateway_frame::Frame::Dispatched({
                                    let mut dispatched = Dispatched::default();
                                    dispatched.lease_id = lease_id;
                                    dispatched.side = Side::Single.into();
                                    dispatched.since_decision_micros = 83;
                                    dispatched
                                }));
                                built
                            })
                            .await
                            .expect("a dispatch");
                        let gateway = GatewayId(fingerprint(GATEWAY.as_bytes()));
                        while !MemoryStore::get(&store, gateway, LeaseId(lease_id)).is_some_and(
                            |record| matches!(record.state, LeaseState::Dispatched { .. }),
                        ) {
                            tokio::time::sleep(Duration::from_millis(3)).await;
                        }
                    }
                }
            })
            .await
            .expect("the decisions and dispatch");
            stop.send(()).expect("the serve is listening for the stop");
        }
    );
    served.expect("a clean stop");
}

#[tokio::test]
async fn a_frames_tenant_and_band_find_its_binding_on_a_stock_controller() {
    use smg_grand_central::{
        document::API_VERSION,
        engine::BINDING,
        service::proto::{identity::Form, Identity},
    };

    const GATEWAY: &str = "gateway-a";
    const MODEL: &str = "m";
    // The document caps every tenant at 200, so a frame keeps the band it states.
    const ANOTHER: &str = "another";
    const PATIENCE: Duration = Duration::from_secs(12);

    let mut controller = Controller::bind(config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("the listener");

    // A trace numbers the profiles by name: 0, 1 and 2 here.
    let mut file = tempfile::NamedTempFile::new().expect("a policy file");
    write!(
        file,
        "apiVersion: {API_VERSION}
profiles:
  a-named: {{pick: random}}
  b-raised: {{pick: random}}
  c-shared: {{pick: random}}
tenants:
  acme: {{}}
  \"*\": {{max_priority: 200}}
bindings:
  - match: {{tenant: acme}}
    profile: a-named
  - match: {{priority: {{min: 100}}}}
    profile: b-raised
  - match: {{model: {MODEL}}}
    profile: c-shared
"
    )
    .expect("the document is written");
    controller
        .spec_file(file.path())
        .await
        .expect("a stock controller takes a document that matches by a tenant and by a band");

    let (store, holder) = (controller.store(), controller.workers());
    for (key, model) in [
        ("http://first:8000", MODEL),
        ("http://second:8000", MODEL),
        ("http://third:8000", ANOTHER),
    ] {
        let stated = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            models: vec![model.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        ready(&holder, &store, stated).expect("a ready worker");
    }

    let mut readiness = controller.readiness();
    let addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway listener");
    let (stop, stopped) = oneshot::channel::<()>();
    let (served, ()) = tokio::join!(
        controller.serve(async {
            let _ = stopped.await;
        }),
        async {
            timeout(PATIENCE, async {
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
                frames
                    .send({
                        let mut built = GatewayFrame::default();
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
                    .expect("the Hello");
                let welcome = session
                    .message()
                    .await
                    .expect("a frame")
                    .expect("a Welcome");
                assert!(matches!(
                    welcome.frame,
                    Some(controller_frame::Frame::Welcome(_))
                ));

                let (requests, sent) = mpsc::channel(4);
                let mut answers = client
                    .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
                    .await
                    .expect("a decide stream")
                    .into_inner();
                let stated = |form: Form| {
                    Some({
                        let mut identity = Identity::default();
                        identity.form = Some(form);
                        identity
                    })
                };
                let acme = fingerprint(b"acme");
                let frames_asked = [
                    (MODEL, stated(Form::Plain("acme".to_owned())), 0, Some(0)),
                    (MODEL, stated(Form::Hash(acme)), 0, Some(0)),
                    (MODEL, stated(Form::Plain("other".to_owned())), 0, Some(2)),
                    (MODEL, stated(Form::Plain("other".to_owned())), 100, Some(1)),
                    (MODEL, None, 0, Some(2)),
                    (MODEL, stated(Form::Hash(0)), 0, Some(2)),
                    (MODEL, stated(Form::Plain(String::new())), 0, Some(2)),
                    (MODEL, None, 200, Some(1)),
                    (MODEL, None, -100, Some(2)),
                    (ANOTHER, stated(Form::Plain("acme".to_owned())), 0, Some(0)),
                    (ANOTHER, None, 0, None),
                ];
                for (at, (model, tenant, priority, profile)) in frames_asked.into_iter().enumerate()
                {
                    requests
                        .send({
                            let mut decide_request = DecideRequest::default();
                            decide_request.request_id =
                                vec![b'r', u8::try_from(at).expect("a short list")];
                            decide_request.facts = Some({
                                let mut request_facts = RequestFacts::default();
                                request_facts.model = model.to_owned();
                                request_facts.tenant = tenant;
                                request_facts.priority = priority;
                                request_facts.budget_micros = 1_470_000;
                                request_facts
                            });
                            decide_request.constraints = None;
                            decide_request.again = false;
                            decide_request
                        })
                        .await
                        .expect("a request");
                    let answer = answers
                        .message()
                        .await
                        .expect("an answer")
                        .expect("a decision");
                    let Some(decide_answer::Answer::Decision(answer)) = answer.answer else {
                        panic!("a decision answers the request {at}: {answer:?}");
                    };
                    match (profile, &answer.outcome) {
                        (Some(profile), Some(decision::Outcome::Pick(_))) => {
                            let trace = answer.trace.as_ref().expect("a decision's trace");
                            assert_eq!(trace.profile, profile, "the frame {at}: {answer:?}");
                        }
                        (None, Some(decision::Outcome::Shed(shed))) => {
                            assert_eq!(shed.emptied_by, BINDING, "the frame {at}: {answer:?}");
                        }
                        _ => panic!("the frame {at}: {answer:?}"),
                    }
                }
            })
            .await
            .expect("the decisions");
            stop.send(()).expect("the serve is listening for the stop");
        }
    );
    served.expect("a clean stop");
}

#[tokio::test]
async fn a_bucket_document_places_a_prefill_by_size_and_hears_its_issue() {
    use smg_grand_central::document::API_VERSION;

    const MODEL: &str = "m";
    const GATEWAY: &str = "gateway-a";
    const PATIENCE: Duration = Duration::from_secs(20);
    let in_a_profile = format!(
        "apiVersion: {API_VERSION}\nprofiles:\n  work:\n    score: [bucket]\n    pick: best\n"
    );
    let preset = serde_json::to_string(&PolicySpec::preset("bucket").expect("the preset's form"))
        .expect("the preset is written");
    for document in [in_a_profile, preset] {
        let mut controller = Controller::bind(config()).await.expect("bind");
        controller
            .identity_as_told("gateway")
            .expect("the listener");
        let mut file = tempfile::NamedTempFile::new().expect("a policy file");
        file.write_all(document.as_bytes())
            .expect("the document is written");
        controller
            .spec_file(file.path())
            .await
            .expect("the stock controller serves the document");

        let (store, holder) = (controller.store(), controller.workers());
        let worker = |key: &str, role| WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        let prefills = ["http://p0:8000", "http://p1:8000"]
            .map(|key| ready(&holder, &store, worker(key, Role::Prefill)).expect("a prefill"));
        ready(&holder, &store, worker("http://d0:8000", Role::Decode)).expect("a decode");

        let mut readiness = controller.readiness();
        let addr = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway listener");
        let (stop, stopped) = oneshot::channel::<()>();
        let asks = async {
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
            let mut hello = Hello::default();
            hello.gateway_id = GATEWAY.to_owned();
            hello.protocol_min = 2;
            hello.protocol_max = 2;
            frames
                .send({
                    let mut built = GatewayFrame::default();
                    built.frame = Some(gateway_frame::Frame::Hello(hello));
                    built
                })
                .await
                .expect("the Hello");
            let welcome = session.message().await.expect("a frame");
            let welcome = welcome.expect("a Welcome").frame;
            assert!(matches!(welcome, Some(controller_frame::Frame::Welcome(_))));

            let (requests, sent) = mpsc::channel(4);
            let mut answers = client
                .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
                .await
                .expect("a decide stream")
                .into_inner();
            let mut placed = Vec::new();
            for n in 0..2_u32 {
                let mut facts = RequestFacts::default();
                facts.model = MODEL.to_owned();
                facts.phase = proto::Phase::Prefill.into();
                facts.prompt_tokens = 3_000;
                facts.budget_micros = 5_000_000;
                requests
                    .send({
                        let mut decide_request = DecideRequest::default();
                        decide_request.request_id = n.to_be_bytes().to_vec();
                        decide_request.facts = Some(facts);
                        decide_request
                    })
                    .await
                    .expect("a request");
                let (pick, _) = named(&mut answers).await.expect("an answer");
                let targets = pick.expect("the decision picks a pair");
                placed.push(WorkerId(targets[0]));
            }
            assert!(
                placed.iter().all(|prefill| prefills.contains(prefill)),
                "{placed:?}"
            );
            assert_ne!(placed[0], placed[1], "the first lease's booking was heard");
        };
        let (served, asked) = tokio::join!(
            controller.serve(async {
                let _ = stopped.await;
            }),
            async {
                let asked = timeout(PATIENCE, asks).await;
                stop.send(()).expect("the serve is listening for the stop");
                asked
            }
        );
        asked.expect("the decisions within the case's patience");
        served.expect("a clean stop");
    }
}

#[tokio::test]
async fn a_served_decisions_lease_is_told_in_a_snapshot() {
    use smg_grand_central::service::proto::{
        snapshot_request::Slice, Dispatched, Locality, Side, SnapshotRequest,
    };
    const GATEWAY: &str = "gateway-s";
    const MODEL: &str = "model-s";
    const PATIENCE: Duration = Duration::from_secs(20);
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let key = "http://s.fleet:8000".to_owned();
    let stated = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        max_running: Some(256),
        ..WorkerFacts::default()
    };
    let worker = ready(&holder, &store, stated).expect("a ready worker");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    store.apply(spec).expect("above the unbound start");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let gateway = addresses
            .of(Scope::Gateway)
            .expect("every scope is mounted");
        let control = addresses
            .of(Scope::Control)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{gateway}"))
            .await
            .expect("the listener accepts");
        let mut operator = GrandCentralClient::connect(format!("http://{control}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("the stream opens")
            .into_inner();
        let mut hello = Hello::default();
        hello.gateway_id = GATEWAY.to_owned();
        hello.protocol_min = 2;
        hello.protocol_max = 2;
        hello.locality = Some({
            let mut locality = Locality::default();
            locality.zone = "zone-s".to_owned();
            locality
        });
        frames
            .send({
                let mut built = GatewayFrame::default();
                built.frame = Some(gateway_frame::Frame::Hello(hello));
                built
            })
            .await
            .expect("the stream takes the Hello");
        let answer = timeout(PATIENCE, session.message())
            .await
            .expect("a Welcome within the case's patience")
            .expect("a frame, not a status")
            .expect("a frame, not the stream's end");
        assert!(
            matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
            "a Welcome answers a Hello: {answer:?}"
        );
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();
        requests
            .send({
                let mut decide_request = DecideRequest::default();
                decide_request.request_id = b"request-s".to_vec();
                decide_request.facts = Some({
                    let mut request_facts = RequestFacts::default();
                    request_facts.model = MODEL.to_owned();
                    request_facts.budget_micros = 5_000_000;
                    request_facts
                });
                decide_request
            })
            .await
            .expect("the stream takes the request");
        let answer = timeout(PATIENCE, answers.message())
            .await
            .expect("an answer within the case's patience")
            .expect("an answer, not a status")
            .expect("an answer, not the stream's end");
        let Some(decide_answer::Answer::Decision(decided)) = answer.answer else {
            panic!("a decision answers the request: {answer:?}");
        };
        let lease_id = decided.leases[0].id;

        let mut asked = SnapshotRequest::default();
        asked.slices = vec![Slice::Leases.into()];
        let mut told = async || {
            let answer = operator
                .get_snapshot(stating(Some("operator"), asked.clone()))
                .await;
            answer.expect("the snapshot is served").into_inner()
        };
        let waiting = told().await;
        let [row] = waiting.leases.as_slice() else {
            panic!("one lease row: {waiting:?}");
        };
        assert_eq!(
            (row.gateway_id.as_str(), row.worker_id, row.dispatched),
            (GATEWAY, worker.0, false),
            "{row:?}"
        );
        assert_eq!(row.request_id, fingerprint(b"request-s").to_be_bytes());
        let lease = row.lease.as_ref().expect("the side's lease");
        assert_eq!(
            (lease.id, lease.side(), lease.term),
            (lease_id, Side::Single, lease_id >> 32),
            "{row:?}"
        );
        assert!(lease.dispatch_ttl_ms > 0, "it waits for its dispatch");

        frames
            .send({
                let mut built = GatewayFrame::default();
                built.seq = 1;
                built.frame = Some(gateway_frame::Frame::Dispatched({
                    let mut dispatched = Dispatched::default();
                    dispatched.lease_id = lease_id;
                    dispatched.side = Side::Single.into();
                    dispatched
                }));
                built
            })
            .await
            .expect("the stream takes the dispatch");
        let started = Instant::now();
        loop {
            let answer = told().await;
            let [row] = answer.leases.as_slice() else {
                panic!("one lease row: {answer:?}");
            };
            if row.dispatched {
                let left = row.lease.as_ref().map(|lease| lease.dispatch_ttl_ms);
                assert_eq!(left, Some(0), "a dispatched side waits no more");
                break;
            }
            assert!(
                started.elapsed() < PATIENCE,
                "the dispatch is applied inside the patience: {answer:?}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let mut asked = SnapshotRequest::default();
        asked.slices = vec![Slice::Gateways.into()];
        let answer = operator
            .get_snapshot(stating(Some("operator"), asked))
            .await
            .expect("the snapshot is served")
            .into_inner();
        let [row] = answer.gateways.as_slice() else {
            panic!("one gateway row: {answer:?}");
        };
        assert_eq!(
            (row.gateway_id.as_str(), row.zone.as_str(), row.protocol),
            (GATEWAY, "zone-s", 2),
            "{row:?}"
        );
        assert_eq!(
            (row.decide_streams, row.idle_ms, row.leases),
            (1, 0, 1),
            "{row:?}"
        );
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

#[tokio::test]
async fn a_served_decide_accepts_a_named_profile_when_the_binding_profile_sets_sent_report_delay_ms(
) {
    const GATEWAY: &str = "gw-override-delay";
    const MODEL: &str = "model-a";
    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    controller.spec_store(dir.path()).await.expect("spec store");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let key = "http://w0.fleet:8000".to_owned();
    let stated = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        max_running: Some(256),
        ..WorkerFacts::default()
    };
    let worker = ready(&holder, &store, stated).expect("a ready worker");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let ctrl_addr = addresses
            .of(Scope::Control)
            .expect("control scope is mounted");
        let gw_addr = addresses
            .of(Scope::Gateway)
            .expect("gateway scope is mounted");
        let mut control = GrandCentralClient::connect(format!("http://{ctrl_addr}"))
            .await
            .expect("control listener accepts");
        let mut gateway = GrandCentralClient::connect(format!("http://{gw_addr}"))
            .await
            .expect("gateway listener accepts");

        let spec = r#"{
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "p1": {
                    "filter": ["healthy"],
                    "score": ["least-load"],
                    "pick": "best",
                    "sent_report_delay_ms": 100
                },
                "p2": { "filter": ["healthy"], "pick": "random" }
            },
            "admissions": {
                "adm": {
                    "load_limits": {
                        "single": [{
                            "metrics": [{ "name": "sent.requests", "multiplier": 1.0 }],
                            "limit": 2.0
                        }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 5 },
                        "queues": [{ "size": 4, "timeout_ms": 100 }]
                    }
                }
            },
            "bindings": [{
                "match": { "model": "*" },
                "plan": "single",
                "profile": "p1",
                "admission": "adm",
                "override": "allowed"
            }]
        }"#;
        let mut apply_req = proto::ApplyRequest::default();
        apply_req.document = spec.as_bytes().to_vec();
        "json".clone_into(&mut apply_req.format);
        apply_req.mode = proto::ApplyMode::Enforce.into();
        let applied = control
            .apply_policy_spec(stating(Some("admin"), apply_req))
            .await
            .expect("apply RPC succeeds")
            .into_inner();
        assert!(applied.accepted, "spec accepted: {applied:?}");

        let (frames, sent) = mpsc::channel(4);
        let mut session = gateway
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("session stream opens")
            .into_inner();
        let mut hello = Hello::default();
        hello.gateway_id = GATEWAY.to_owned();
        hello.protocol_min = 3;
        hello.protocol_max = 3;
        frames
            .send({
                let mut built = GatewayFrame::default();
                built.frame = Some(gateway_frame::Frame::Hello(hello));
                built
            })
            .await
            .expect("hello sent");
        let _ = timeout(Duration::from_secs(5), session.message())
            .await
            .expect("welcome within timeout")
            .expect("welcome frame");

        let (asks, rx) = mpsc::channel(4);
        let mut answers = gateway
            .decide(stating(Some(GATEWAY), ReceiverStream::new(rx)))
            .await
            .expect("decide stream opens")
            .into_inner();
        let mut req = DecideRequest::default();
        req.request_id = b"override-p2".to_vec();
        let mut facts = RequestFacts::default();
        facts.model = MODEL.to_owned();
        facts.budget_micros = 5_000_000;
        req.facts = Some(facts);
        req.named_profile = b"p2".to_vec();
        asks.send(req).await.expect("decide request sent");

        let decision = loop {
            let answer = timeout(Duration::from_secs(20), answers.message())
                .await
                .expect("decision within timeout")
                .expect("decision status")
                .expect("decision frame");
            match answer.answer {
                Some(decide_answer::Answer::Credit(_)) => {}
                Some(decide_answer::Answer::Decision(decision)) => break decision,
                other => panic!("unexpected answer: {other:?}"),
            }
        };
        let Some(decision::Outcome::Pick(pick)) = &decision.outcome else {
            panic!("override p2 picks instead of shedding: {decision:?}");
        };
        let targets: Vec<u64> = pick.targets.iter().map(|target| target.id).collect();
        assert_eq!(targets, vec![worker.0]);
        let trace = decision.trace.as_ref().expect("a decision's trace");
        assert_eq!(trace.profile, 1, "override p2 runs profile 1: {decision:?}");

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_remote_gateway_hashes_with_the_controllers_learned_block_size_from_welcome() {
    use std::sync::{Arc, Mutex};

    use mock_worker::{grpc::serve_with_listener_until, overrides::fresh_for_port};
    use smg_grand_central::{
        document::Needs,
        engine::{
            Candidate, InProcess, LentList, ListCell, PlaceRequest, RequestFacts, Scorer, TieBand,
            WireModes, WorkerData, WorkerLists,
        },
        service::{
            client::Link,
            proto::{HashKind, ModelHashing},
            watcher::Watcher,
        },
        stages::{Lifecycle, StageRegistry},
        store::{HealthPolicy, Signals},
        worker_host::{Members, Objects},
    };
    use smg_grpc_client::{vllm_proto, VllmEngineClient};
    use smg_worker::{
        identity::basic::{RuntimeType, Worker},
        registry::WorkerRegistry,
    };
    use tokio::net::TcpListener;
    use tokio_stream::StreamExt as _;
    use tonic::transport::Endpoint;

    use crate::{engines::engine_config, net::loopback};

    #[derive(Debug)]
    struct SeenBlocks(Arc<Mutex<Vec<(u32, usize, u32)>>>);
    impl Lifecycle for SeenBlocks {}
    impl Scorer for SeenBlocks {
        fn name(&self) -> &'static str {
            "seen-blocks"
        }
        fn needs(&self) -> Needs {
            let mut needs = Needs::default();
            needs.affinity = true;
            needs
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            let from_col = kept
                .iter()
                .filter_map(|&index| facts.affinity.get(index as usize))
                .map(|a| a.overlap_blocks)
                .max()
                .unwrap_or(0);
            let from_named = facts
                .named
                .map(|named| {
                    named
                        .holders
                        .iter()
                        .map(|h| h.overlap_blocks)
                        .max()
                        .unwrap_or(0)
                })
                .unwrap_or(0);
            self.0.lock().expect("lock").push((
                facts.block_size,
                facts.block_hashes.len(),
                from_col.max(from_named),
            ));
            out.fill(0.5);
            TieBand::NORMALIZED
        }
    }

    const GATEWAY: &str = "gateway-hashing";
    const MODEL: &str = "m";
    const BLOCK: u32 = 256;
    const EXPLICIT: u32 = 64;
    const PATIENCE: Duration = Duration::from_secs(30);

    let listener = TcpListener::bind(loopback())
        .await
        .expect("a loopback port");
    let engine_addr = listener.local_addr().expect("bound engine port");
    fresh_for_port(engine_addr.port());
    let mut mock_cfg = engine_config(engine_addr.port(), 1);
    mock_cfg.model_id = MODEL.to_owned();
    mock_cfg.engine.block_size = BLOCK;
    let (stop_engine, stopped_engine) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "test engine server shuts down on stop_engine drop"
    )]
    let engine_task = tokio::spawn(serve_with_listener_until(
        Arc::new(mock_cfg),
        listener,
        async move {
            let _ = stopped_engine.await;
        },
    ));

    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let seen_for_stage = Arc::clone(&seen);
    catalog
        .scorer_with("seen-blocks", move |_| {
            Ok(Box::new(SeenBlocks(Arc::clone(&seen_for_stage))))
        })
        .expect("free scorer name");

    let mut cfg = config();
    cfg.decide_shards = 1;
    let mut controller = Controller::bind_with(cfg, catalog).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder, tables) = (
        controller.store(),
        controller.workers(),
        controller.kv_tables(),
    );

    let w0_url = "http://w0.fleet:8000".to_owned();
    let w1_url = format!("http://{engine_addr}");
    let _w0 = ready(
        &holder,
        &store,
        WorkerFacts {
            key: w0_url.clone(),
            engine: w0_url,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            max_running: Some(256),
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        },
    )
    .expect("w0 ready");
    let w1_id = ready(
        &holder,
        &store,
        WorkerFacts {
            key: w1_url.clone(),
            engine: w1_url.clone(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            engine_kind: RuntimeType::Vllm.as_str().to_owned(),
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            max_running: Some(256),
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        },
    )
    .expect("w1 ready");

    let spec_json = |generation: u64, block_size: Option<u32>, scorer: &str| {
        let view = match block_size {
            Some(bs) => format!(r#","view":{{"block_size":{bs}}}"#),
            None => String::new(),
        };
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation}{view},
               "profiles":{{"p":{{"filter":["healthy"],"score":["prefix-affinity","{scorer}"],"pick":"best"}}}},
               "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("valid policy spec")
    };
    let ctrl_doc = spec_json(1, None, "seen-blocks");
    let mut ctrl_catalog = StageRegistry::builtin();
    let seen_for_spec = Arc::clone(&seen);
    ctrl_catalog
        .scorer_with("seen-blocks", move |_| {
            Ok(Box::new(SeenBlocks(Arc::clone(&seen_for_spec))))
        })
        .expect("free scorer name");
    let ctrl_spec =
        AppliedSpec::validate_in(&ctrl_doc, &ctrl_catalog, &[]).expect("ctrl spec validates");
    store.apply(ctrl_spec).expect("apply gen 1");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));

        let prompt: Vec<u32> = (1..=2 * BLOCK).collect();
        let client = VllmEngineClient::connect(&w1_url)
            .await
            .expect("connect mock engine");
        let mut stream = client
            .generate(vllm_proto::GenerateRequest {
                request_id: "seed-256".to_owned(),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: String::new(),
                        input_ids: prompt.clone(),
                    },
                )),
                sampling_params: Some(vllm_proto::SamplingParams {
                    max_tokens: Some(4),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            })
            .await
            .expect("generate starts");
        while let Some(frame) = stream.next().await {
            frame.expect("stream frame");
        }

        let started = Instant::now();
        while tables.block_size(MODEL) != Some(BLOCK) || tables.indexed_blocks(w1_id, 0) < 2 {
            assert!(
                started.elapsed() < PATIENCE,
                "controller did not learn 256-token blocks: size={:?} indexed={}",
                tables.block_size(MODEL),
                tables.indexed_blocks(w1_id, 0)
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let gateway_addr = addresses.of(Scope::Gateway).expect("gateway listener");
        let endpoint =
            Endpoint::from_shared(format!("http://{gateway_addr}")).expect("gateway endpoint");
        let link = Link::connect(endpoint, GATEWAY)
            .await
            .expect("connect link");
        let mut expected = ModelHashing::default();
        expected.model = MODEL.to_owned();
        expected.block_size = BLOCK;
        expected.kind = HashKind::Token.into();
        assert_eq!(link.welcome().hashing, vec![expected]);

        let gw_registry = Arc::new(WorkerRegistry::<Members>::new());
        let gw_store = Arc::new(MemoryStore::new());
        let gw_objects = Arc::new(Objects::new(Arc::clone(&gw_registry)));
        let mut watcher = Watcher::new(Arc::clone(&gw_store), Arc::clone(&gw_objects));
        let mut watch = watcher.open_on(&link).await.expect("open watch");
        while gw_registry.get_all().len() < 2 {
            assert!(watch.next().await.expect("watch event"));
        }
        drop(watch);

        let mut gw_doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
        gw_doc.generation = 1;
        gw_doc.view.block_size = None;
        let gw_spec = AppliedSpec::validate(&gw_doc).expect("gw spec validates");
        let (gw_engine, gw_task) = InProcess::start(
            gw_spec,
            WorkerData::of(Arc::clone(&gw_registry) as _, None, None),
        );
        #[expect(clippy::disallowed_methods, reason = "aborted at test end")]
        let gw_task = tokio::spawn(gw_task);

        let workers: Arc<[Arc<dyn Worker>]> = gw_registry.get_all().into();
        let cell = ListCell::default();

        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req.prompt.tokens = Some(&prompt);
        req.request_id = Some("req-welcome-256");
        let asked = gw_engine
            .place_asked(&link, &gw_objects, &req, Duration::from_secs(5))
            .await;
        let placed = asked.place(&req).expect("placed by controller");
        assert_eq!(
            placed.worker.url(),
            w1_url,
            "256-token prompt must match w1's cached blocks in the controller's index"
        );
        drop(placed);

        let first = seen
            .lock()
            .expect("lock")
            .pop()
            .expect("controller scored req 1");
        assert_eq!(first, (BLOCK, 2, 2));

        let mut explicit_gw = gw_doc.clone();
        explicit_gw.generation = 2;
        explicit_gw.view.block_size = Some(EXPLICIT);
        let gw_explicit = AppliedSpec::validate(&explicit_gw).expect("gw explicit spec");
        gw_engine.apply(gw_explicit).expect("gw gen 2");

        let mut req2 = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&workers, &cell)));
        req2.prompt.tokens = Some(&prompt);
        req2.request_id = Some("req-explicit-64");
        let asked2 = gw_engine
            .place_asked(&link, &gw_objects, &req2, Duration::from_secs(5))
            .await;
        let _placed2 = asked2.place(&req2).expect("placed under explicit view");

        let second = seen
            .lock()
            .expect("lock")
            .pop()
            .expect("controller scored req 2");
        assert_eq!(second, (EXPLICIT, (2 * BLOCK / EXPLICIT) as usize, 0));

        gw_task.abort();
        drop(stop_engine);
        let _ = engine_task.await;
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

#[tokio::test]
async fn concurrent_streams_crossing_inline_threshold_preserve_session_lifecycle_and_decode_of() {
    const GATEWAY: &str = "gateway-inline";
    const SINGLE_MODEL: &str = "model-single";
    const PAIR_MODEL: &str = "model-pair";
    let mut cfg = config();
    cfg.decide_shards = 4;
    let mut controller = Controller::bind(cfg).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    for (name, role, model) in [
        ("s0", Role::Single, SINGLE_MODEL),
        ("s1", Role::Single, SINGLE_MODEL),
        ("p0", Role::Prefill, PAIR_MODEL),
        ("p1", Role::Prefill, PAIR_MODEL),
        ("d0", Role::Decode, PAIR_MODEL),
        ("d1", Role::Decode, PAIR_MODEL),
    ] {
        let key = format!("http://{name}.fleet:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role,
            models: vec![model.to_owned()],
            dp_size: 1,
            max_running: Some(256),
            ..WorkerFacts::default()
        };
        ready(&holder, &store, facts).expect("ready worker");
    }
    let mut document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"random"}},"bindings":[{"match":{"model":"model-single"},"profile":"p"},{"match":{"model":"model-pair"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}}]}"#,
    )
    .expect("valid mixed spec");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("mixed spec validates");
    store.apply(spec).expect("apply gen 1");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses.of(Scope::Gateway).expect("gateway scope");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let (session_tx, session_rx) = mpsc::channel(256);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(session_rx)))
            .await
            .expect("session opens")
            .into_inner();
        let mut hello = Hello::default();
        hello.gateway_id = GATEWAY.to_owned();
        hello.protocol_min = 2;
        hello.protocol_max = 2;
        session_tx
            .send({
                let mut built = GatewayFrame::default();
                built.frame = Some(gateway_frame::Frame::Hello(hello));
                built
            })
            .await
            .expect("send hello");
        let welcome = timeout(Duration::from_secs(10), session.message())
            .await
            .expect("welcome wait")
            .expect("welcome ok")
            .expect("welcome frame");
        assert!(matches!(
            welcome.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));

        let open_decide = |mut c: GrandCentralClient<tonic::transport::Channel>| async move {
            let (tx, rx) = mpsc::channel(64);
            let answers = c
                .decide(stating(Some(GATEWAY), ReceiverStream::new(rx)))
                .await
                .expect("decide opens")
                .into_inner();
            (tx, answers)
        };
        async fn next_pick(answers: &mut tonic::Streaming<proto::DecideAnswer>) -> (u64, u64) {
            loop {
                let frame = timeout(Duration::from_secs(10), answers.message())
                    .await
                    .expect("answer timeout")
                    .expect("answer status")
                    .expect("answer item");
                match frame.answer {
                    Some(decide_answer::Answer::Credit(_)) => continue,
                    Some(decide_answer::Answer::Decision(Decision {
                        leases,
                        outcome: Some(decision::Outcome::Pick(pick)),
                        ..
                    })) => {
                        let lease = leases.first().expect("lease").id;
                        let worker = pick.targets.first().expect("target").id;
                        return (lease, worker);
                    }
                    other => panic!("expected pick, got {other:?}"),
                }
            }
        }
        let make_dispatched = |lease_id: u64, side: proto::Side| {
            let mut dispatched = proto::Dispatched::default();
            dispatched.lease_id = lease_id;
            dispatched.side = side as i32;
            gateway_frame::Frame::Dispatched(dispatched)
        };
        let make_completed = |lease_id: u64, served: u64, side: proto::Side| {
            let mut completed = proto::Completed::default();
            completed.lease_id = lease_id;
            completed.served = served;
            completed.class = proto::completed::Class::Ok as i32;
            completed.side = side as i32;
            gateway_frame::Frame::Completed(completed)
        };
        let make_req = |model: &str,
                        id: u32,
                        phase: proto::Phase,
                        again: bool,
                        decode_of: Option<u64>,
                        later: bool| {
            let mut facts = RequestFacts::default();
            facts.model = model.to_owned();
            facts.phase = phase as i32;
            facts.seed = u64::from(id);
            facts.budget_micros = 5_000_000;
            let mut req = DecideRequest::default();
            req.request_id = id.to_be_bytes().to_vec();
            req.again = again;
            req.decode_of = decode_of;
            req.decode_later = later;
            req.facts = Some(facts);
            req
        };

        let mut seq = 1u64;
        let mut send_frame = |frame: gateway_frame::Frame| {
            let cur = seq;
            seq += 1;
            let mut built = GatewayFrame::default();
            built.seq = cur;
            built.frame = Some(frame);
            built
        };

        let mut streams = Vec::new();
        for _ in 0..3 {
            streams.push(open_decide(client.clone()).await);
        }

        let req = make_req(SINGLE_MODEL, 100, proto::Phase::Single, false, None, false);
        streams[0].0.send(req).await.expect("send 100");
        let (first_lease, _) = next_pick(&mut streams[0].1).await;

        for _ in 0..3 {
            streams.push(open_decide(client.clone()).await);
        }
        assert_eq!(streams.len(), 6);

        let gw = GatewayId(fingerprint(GATEWAY.as_bytes()));
        let retry = make_req(SINGLE_MODEL, 100, proto::Phase::Single, true, None, false);
        streams[4].0.send(retry).await.expect("send retry 100");
        let (retry_lease, retry_worker) = next_pick(&mut streams[4].1).await;
        assert_ne!(retry_lease, first_lease);
        assert_eq!(store.get(gw, LeaseId(first_lease)), None);
        let d = send_frame(make_dispatched(retry_lease, proto::Side::Single));
        let c = send_frame(make_completed(
            retry_lease,
            retry_worker,
            proto::Side::Single,
        ));
        session_tx.send(d).await.expect("dispatch retry");
        session_tx.send(c).await.expect("complete retry");

        for id in 101u32..=108 {
            let first_idx = (id as usize) % streams.len();
            let req = make_req(SINGLE_MODEL, id, proto::Phase::Single, false, None, false);
            streams[first_idx].0.send(req).await.expect("send inline");
            let (inline_lease, _) = next_pick(&mut streams[first_idx].1).await;
            assert!(store.get(gw, LeaseId(inline_lease)).is_some());

            let retry_idx = (first_idx + 3) % streams.len();
            let retry = make_req(SINGLE_MODEL, id, proto::Phase::Single, true, None, false);
            streams[retry_idx]
                .0
                .send(retry)
                .await
                .expect("send inline retry");
            let (dedup_lease, dedup_worker) = next_pick(&mut streams[retry_idx].1).await;
            assert_ne!(dedup_lease, inline_lease);
            assert_eq!(store.get(gw, LeaseId(inline_lease)), None);
            let d = send_frame(make_dispatched(dedup_lease, proto::Side::Single));
            let c = send_frame(make_completed(
                dedup_lease,
                dedup_worker,
                proto::Side::Single,
            ));
            session_tx.send(d).await.expect("dispatch inline retry");
            session_tx.send(c).await.expect("complete inline retry");
        }

        let mut leases = Vec::new();
        for round in 0u32..12 {
            let idx = (round as usize) % streams.len();
            let id = 200 + round * 2;
            let pre = make_req(PAIR_MODEL, id, proto::Phase::Prefill, false, None, true);
            streams[idx].0.send(pre).await.expect("send prefill");
            let (lease, prefill_worker) = next_pick(&mut streams[idx].1).await;
            let dp = send_frame(make_dispatched(lease, proto::Side::Prefill));
            session_tx.send(dp).await.expect("dispatch prefill");
            timeout(Duration::from_secs(5), async {
                while !matches!(
                    store.get(gw, LeaseId(lease)).map(|r| r.state),
                    Some(LeaseState::Dispatched { .. })
                ) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("prefill dispatched");
            let decode_idx = (idx + 1) % streams.len();
            let dec = make_req(
                PAIR_MODEL,
                id + 1,
                proto::Phase::Decode,
                false,
                Some(lease),
                false,
            );
            streams[decode_idx].0.send(dec).await.expect("send decode");
            let (decode_lease, decode_worker) = next_pick(&mut streams[decode_idx].1).await;
            assert_eq!(decode_lease, lease);
            let dd = send_frame(make_dispatched(lease, proto::Side::Decode));
            session_tx.send(dd).await.expect("dispatch decode");
            leases.push((lease, prefill_worker, decode_worker));
            if round == 5 {
                streams.truncate(3);
            }
        }

        for (lease, prefill_worker, decode_worker) in leases {
            let cp = send_frame(make_completed(lease, prefill_worker, proto::Side::Prefill));
            let cd = send_frame(make_completed(lease, decode_worker, proto::Side::Decode));
            session_tx.send(cp).await.expect("complete prefill");
            session_tx.send(cd).await.expect("complete decode");
        }

        timeout(Duration::from_secs(5), async {
            while store.live(gw) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("all leases settle after lifecycle completion");
        assert_eq!(store.live(gw), 0);

        drop(streams);
        drop(session_tx);
        stop.send(()).expect("stop serve");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}
