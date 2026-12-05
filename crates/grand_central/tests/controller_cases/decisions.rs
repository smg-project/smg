//! A gateway's decide stream: which worker a present gateway is answered, a
//! worker added over the wire, a frame held to the workers that meet its
//! stated demand, and a dispatch that feeds a registered scorer. A
//! decision's lease in the operators' snapshot too.

use std::{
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

/// A gateway's whole way to "which worker": no decide stream before its
/// `Hello`, the `Welcome`'s window and cap, then a window's burst of
/// requests on one decide stream, each answered with a registered worker
/// under the leader's term, and the credit the answers give back. A
/// request the controller answers `Busy` is on its scrape, at its reason.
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
    // Three ready members serving the model, under a preset of this build.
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

        // Before its Hello the gateway is not present.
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
        let hello = Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: 2,
            protocol_max: 2,
            ..Hello::default()
        };
        frames
            .send(GatewayFrame {
                seq: 0,
                term_floor: 0,
                frame: Some(gateway_frame::Frame::Hello(hello)),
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

        // The whole window at once: the controller's queues hold a
        // stream's window, so none comes back for their depth.
        let (requests, sent) = mpsc::channel(256);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();
        for id in 0..window {
            requests
                .send(DecideRequest {
                    request_id: id.to_be_bytes().to_vec(),
                    facts: Some(RequestFacts {
                        model: MODEL.to_owned(),
                        seed: u64::from(id),
                        budget_micros: 5_000_000,
                        ..RequestFacts::default()
                    }),
                    constraints: None,
                    again: false,
                    ..Default::default()
                })
                .await
                .expect("the stream takes the request");
        }
        // The answers in the requests' order, a Credit frame of half the
        // window behind each half of them.
        let (mut decided, mut credit) = (0u32, 0u32);
        while credit < window {
            let answer = timeout(Duration::from_secs(20), answers.message())
                .await
                .expect("an answer within the case's patience")
                .expect("an answer, not a status")
                .expect("an answer, not the stream's end");
            assert_eq!(answer.term, 1, "the first take's term: {answer:?}");
            match answer.answer {
                Some(decide_answer::Answer::Decision(Decision {
                    outcome: Some(decision::Outcome::Pick(pick)),
                    ..
                })) => {
                    assert_eq!(answer.request_id, decided.to_be_bytes());
                    let target = pick.targets.first().expect("a target").id;
                    assert!(workers.contains(&target), "{target}");
                    decided += 1;
                }
                Some(decide_answer::Answer::Credit(Credit { window: grant })) => {
                    assert!(answer.request_id.is_empty());
                    assert_eq!((grant, decided % grant), (window / 2, 0));
                    credit += grant;
                }
                other => panic!("a pick or a credit: {other:?}"),
            }
        }
        assert_eq!(decided, window);

        // A request that brings no budget has none left: the gateway's to
        // decide, and counted at its reason on the controller's scrape.
        requests
            .send(DecideRequest {
                request_id: vec![0xff],
                facts: Some(RequestFacts {
                    model: MODEL.to_owned(),
                    ..RequestFacts::default()
                }),
                constraints: None,
                again: false,
                ..Default::default()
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

/// A worker added through the control listener is decided for a present
/// gateway with no ask for a build anywhere: its registration is in force
/// when the call answers, and no loop of the served controller pays for it.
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
        let hello = Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: 2,
            protocol_max: 2,
            ..Hello::default()
        };
        frames
            .send(GatewayFrame {
                seq: 0,
                term_floor: 0,
                frame: Some(gateway_frame::Frame::Hello(hello)),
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

        // The add of a worker whose policy turns its probes off: the call's
        // connect signal readies it. No call asks for a build: there is
        // none.
        let request = RegisterWorkerRequest {
            spec: Some(WorkerSpec {
                url: "http://w.fleet:8000".to_owned(),
                wire: WireMode::Grpc as i32,
                role: proto::Role::Single as i32,
                models: vec![MODEL.to_owned()],
                health_policy: Some(proto::HealthPolicy {
                    disabled: true,
                    ..Default::default()
                }),
                ..WorkerSpec::default()
            }),
            mode: Mode::Add as i32,
            wait_ready: false,
        };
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

        // One request at a time, until a pick names the worker.
        let mut asked = 0u32;
        loop {
            asked += 1;
            requests
                .send(DecideRequest {
                    request_id: asked.to_be_bytes().to_vec(),
                    facts: Some(RequestFacts {
                        model: MODEL.to_owned(),
                        seed: u64::from(asked),
                        budget_micros: 5_000_000,
                        ..RequestFacts::default()
                    }),
                    constraints: None,
                    again: false,
                    ..Default::default()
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
            // The bound holds for the pick too: one that comes late is no
            // pass.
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

/// What a frame's answer names: every worker of its pick, or the stage
/// that shed its request with no endpoint.
type Named = Result<Vec<u64>, String>;

/// One frame for `model` at `phase` that states `demands`, numbered `n`,
/// and what its answer names.
async fn demanded(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
    n: u32,
    (model, phase): (&str, proto::Phase),
    demands: Option<proto::Demands>,
) -> Result<Named, String> {
    requests
        .send(DecideRequest {
            request_id: n.to_be_bytes().to_vec(),
            facts: Some(RequestFacts {
                model: model.to_owned(),
                phase: phase.into(),
                seed: u64::from(n),
                budget_micros: 5_000_000,
                ..RequestFacts::default()
            }),
            demands,
            ..Default::default()
        })
        .await
        .map_err(|_| "the stream takes no request".to_owned())?;
    named(answers).await.map(|(named, _)| named)
}

/// What the stream's next answer names, past its credits, and where it
/// says an encode request's items go.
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

/// One encode request's frame for `model`, numbered `n`, with one item and
/// the hard demands it states, and what its answer names: the encoder of
/// the item, or the stage that shed the request with no endpoint.
async fn encoded(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
    n: u32,
    model: &str,
    demands: Option<proto::Demands>,
) -> Result<Named, String> {
    use smg_grand_central::service::proto::{identity::Form, EncodeItems, Identity, Phase};
    requests
        .send(DecideRequest {
            request_id: n.to_be_bytes().to_vec(),
            facts: Some(RequestFacts {
                model: model.to_owned(),
                seed: u64::from(n),
                budget_micros: 5_000_000,
                phase: Phase::Encode as i32,
                ..RequestFacts::default()
            }),
            encode: Some(EncodeItems {
                keys: vec![Identity {
                    form: Some(Form::Hash(u64::from(n))),
                }],
                ..EncodeItems::default()
            }),
            demands,
            ..Default::default()
        })
        .await
        .map_err(|_| "the stream takes no request".to_owned())?;
    let (named, placed) = named(answers).await?;
    Ok(named.map(|_| {
        let encoders = placed.into_iter().flat_map(|placed| placed.encoders);
        encoders.map(|encoder| encoder.id).collect()
    }))
}

/// A frame states its request's hard demands, and a controller holds the
/// request to the workers whose registrations meet them.
///
/// Three single workers are added through the control listener. One
/// states a runtime, media by reference under its registering party's
/// pipeline, a window and a way to decide a constraint. One states another
/// runtime, a pipeline of its own and another way, and no window. One
/// states nothing. Two prefills are added beside them, each on one of the
/// two runtimes.
///
/// A gateway that speaks protocol 2 alone reads a `Leader` range of 2 to
/// 3 and is welcomed on 2: the older version this build speaks. A demand
/// its frame states is read there as on the newer one.
/// Every pick of a demand names workers that meet it and no other. A
/// demand no worker meets is shed with no endpoint, under that demand's
/// own stage. So is a demand for vision, until one more single worker's
/// registration states that it takes images: that worker is then its every
/// pick.
///
/// A prefill frame states its demand too, and its list is held as a
/// prefill is: to a runtime, and to no way to decide a constraint. So does
/// a frame of the encode phase: one that states no list of items is
/// answered `Busy` with no reason, as one that states no demand is, and
/// its stream stands. A part of a demand out of its range ends its frame's
/// stream by the part's name.
#[tokio::test]
async fn a_frame_that_states_a_demand_is_held_to_the_workers_whose_registrations_meet_it() {
    use std::collections::BTreeSet;

    use smg_grand_central::service::proto::{
        demands::References, register_worker_request::Mode, worker_event::Event, DemandFacts,
        Demands, RegisterWorkerRequest, WireMode, WorkerSpec,
    };
    const GATEWAY: &str = "gateway-d";
    const MODEL: &str = "model-d";
    /// The asks a demand is given: each names workers that meet it, and
    /// together they name every such worker.
    const ASKS: u32 = 48;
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
        // What a peer that speaks protocol 2 alone sees of this build: a
        // range that holds its number, and a Welcome on it.
        let leader = client
            .leader(LeaderRequest::default())
            .await
            .expect("Leader asks for no principal")
            .into_inner();
        assert_eq!((leader.protocol_min, leader.protocol_max), (2, 3));
        let (frames, sent) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("the stream opens")
            .into_inner();
        let hello = Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: 2,
            protocol_max: 2,
            ..Hello::default()
        };
        frames
            .send(GatewayFrame {
                seq: 0,
                term_floor: 0,
                frame: Some(gateway_frame::Frame::Hello(hello)),
            })
            .await
            .expect("the stream takes the Hello");
        let answer = timeout(Duration::from_secs(20), session.message())
            .await
            .expect("a Welcome within the case's patience")
            .expect("a frame, not a status")
            .expect("a frame, not the stream's end");
        let welcomed = match answer.frame {
            Some(controller_frame::Frame::Welcome(welcome)) => Some(welcome.protocol),
            _ => None,
        };
        assert_eq!(
            welcomed,
            Some(2),
            "a peer that offers 2 alone is welcomed on 2"
        );
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();

        // Five workers whose policy turns their probes off: each call's
        // connect signal readies its worker.
        let on = |runtime: u32| DemandFacts {
            runtime,
            ..DemandFacts::default()
        };
        let (single, prefill) = (proto::Role::Single, proto::Role::Prefill);
        let stated = [
            (
                single,
                Some(DemandFacts {
                    runtime: 7,
                    references: true,
                    host_pipeline: true,
                    window: 4_096,
                    decoding: 3,
                }),
            ),
            (
                single,
                Some(DemandFacts {
                    runtime: 8,
                    references: true,
                    host_pipeline: false,
                    window: 0,
                    decoding: 4,
                }),
            ),
            (single, None),
            (prefill, Some(on(7))),
            (prefill, Some(on(8))),
        ];
        let mut ids = Vec::with_capacity(stated.len());
        for (i, (role, block)) in stated.into_iter().enumerate() {
            let request = RegisterWorkerRequest {
                spec: Some(WorkerSpec {
                    url: format!("http://d{i}.fleet:8000"),
                    wire: WireMode::Grpc as i32,
                    role: role as i32,
                    models: vec![MODEL.to_owned()],
                    health_policy: Some(proto::HealthPolicy {
                        disabled: true,
                        ..Default::default()
                    }),
                    demand_facts: block,
                    ..WorkerSpec::default()
                }),
                mode: Mode::Add as i32,
                wait_ready: false,
            };
            let added = operator
                .register_worker(stating(Some("operator-d"), request))
                .await
                .expect("the add is taken")
                .into_inner();
            match added.event {
                Some(Event::Registered(row)) => {
                    assert_eq!(row.demand_facts, block, "the answer tells the block");
                    assert!(!row.vision, "no registration here says it takes images");
                    ids.push(row.id);
                }
                other => panic!("a registration's answer: {other:?}"),
            }
        }
        let [first, second, third, ahead, beside] = ids[..] else {
            panic!("five workers");
        };
        let all = BTreeSet::from([first, second, third]);

        // Frames that state no demand, until their picks have named the
        // three: each registration is in force at its answer.
        let mut asked = 0u32;
        let mut named = BTreeSet::new();
        while named != all {
            asked += 1;
            assert!(
                asked < 4_096,
                "the three workers are not decided: {named:?}"
            );
            let of = (MODEL, proto::Phase::Single);
            let answer = demanded(&requests, &mut answers, asked, of, None).await;
            if let Ok(targets) = answer.expect("an answer") {
                named.extend(targets);
            }
        }

        let none = Demands::default();
        let at = |references: References| Demands {
            references: references.into(),
            ..none
        };
        let both = BTreeSet::from([first, second]);
        let wide = BTreeSet::from([second, third]);
        let picks = [
            (
                "a runtime",
                Demands { runtime: 7, ..none },
                BTreeSet::from([first]),
            ),
            (
                "the other runtime",
                Demands { runtime: 8, ..none },
                BTreeSet::from([second]),
            ),
            ("media by reference", at(References::Any), both.clone()),
            (
                "the party's pipeline",
                at(References::Caller),
                BTreeSet::from([first]),
            ),
            (
                "a pipeline of its own",
                at(References::Worker),
                BTreeSet::from([second]),
            ),
            (
                "an input its window holds",
                Demands {
                    input_window: 4_096,
                    ..none
                },
                all.clone(),
            ),
            (
                "an input past a window",
                Demands {
                    input_window: 4_097,
                    ..none
                },
                wide.clone(),
            ),
            (
                "an output past a window",
                Demands {
                    output_window: 4_097,
                    ..none
                },
                wide,
            ),
            (
                "a way to decide",
                Demands {
                    decoding: 3,
                    ..none
                },
                BTreeSet::from([first]),
            ),
            (
                "a runtime and media by reference",
                Demands {
                    runtime: 8,
                    ..at(References::Any)
                },
                BTreeSet::from([second]),
            ),
        ];
        // A prefill frame stands alone under this document: a prefill holds
        // a runtime, and no way to decide a constraint.
        let sides = [
            (
                "a prefill's runtime",
                Demands { runtime: 7, ..none },
                BTreeSet::from([ahead]),
            ),
            (
                "a way no prefill is held to",
                Demands {
                    decoding: 5,
                    ..none
                },
                BTreeSet::from([ahead, beside]),
            ),
        ];
        let alone = picks.map(|pick| (proto::Phase::Single, pick));
        let sided = sides.map(|pick| (proto::Phase::Prefill, pick));
        for (phase, (what, demands, meeting)) in alone.into_iter().chain(sided) {
            let mut named = BTreeSet::new();
            for _ in 0..ASKS {
                asked += 1;
                let of = (MODEL, phase);
                let answer = demanded(&requests, &mut answers, asked, of, Some(demands)).await;
                let answer = answer.expect("an answer");
                named.extend(answer.unwrap_or_else(|stage| panic!("{what} is shed by {stage}")));
            }
            assert_eq!(named, meeting, "{what}");
        }
        let sheds = [
            (
                "a runtime none states",
                Demands { runtime: 9, ..none },
                "wires",
            ),
            (
                "a way none states",
                Demands {
                    decoding: 5,
                    ..none
                },
                "decoding",
            ),
            (
                "vision",
                Demands {
                    vision: true,
                    ..none
                },
                "vision",
            ),
            (
                "a realtime session none takes",
                Demands {
                    realtime: true,
                    ..none
                },
                "realtime",
            ),
        ];
        for (what, demands, stage) in sheds {
            asked += 1;
            let of = (MODEL, proto::Phase::Single);
            let answer = demanded(&requests, &mut answers, asked, of, Some(demands)).await;
            assert_eq!(answer, Ok(Err(stage.to_owned())), "{what}");
        }

        // One more single worker's registration states that it takes images.
        // Its answer tells the bit, and a frame that demands vision is then
        // answered that worker and no other. The case's five workers stand
        // at d0 to d4.
        let request = RegisterWorkerRequest {
            spec: Some(WorkerSpec {
                url: "http://d5.fleet:8000".to_owned(),
                wire: WireMode::Grpc as i32,
                role: proto::Role::Single as i32,
                models: vec![MODEL.to_owned()],
                health_policy: Some(proto::HealthPolicy {
                    disabled: true,
                    ..Default::default()
                }),
                vision: Some(true),
                ..WorkerSpec::default()
            }),
            mode: Mode::Add as i32,
            wait_ready: false,
        };
        let added = operator
            .register_worker(stating(Some("operator-d"), request))
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(seeing)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert!(seeing.vision, "the answer tells the bit");
        let vision = Demands {
            vision: true,
            ..none
        };
        // The registration is acknowledged, so the first frame behind it
        // reads the fleet it left.
        let mut named = BTreeSet::new();
        for _ in 0..ASKS {
            asked += 1;
            let of = (MODEL, proto::Phase::Single);
            let answer = demanded(&requests, &mut answers, asked, of, Some(vision)).await;
            named.extend(answer.expect("an answer").expect("a pick"));
        }
        assert_eq!(named, BTreeSet::from([seeing.id]), "vision");

        // One more single worker's registration carries the label of a
        // worker that takes realtime sessions. No field of its block states
        // that: the controller asks the worker's object. A frame that
        // demands a realtime session is then answered that worker and no
        // other. The case's six workers stand at d0 to d5.
        let request = RegisterWorkerRequest {
            spec: Some(WorkerSpec {
                url: "http://d6.fleet:8000".to_owned(),
                wire: WireMode::Grpc as i32,
                role: proto::Role::Single as i32,
                models: vec![MODEL.to_owned()],
                health_policy: Some(proto::HealthPolicy {
                    disabled: true,
                    ..Default::default()
                }),
                labels: [("realtime".to_owned(), "true".to_owned())].into(),
                ..WorkerSpec::default()
            }),
            mode: Mode::Add as i32,
            wait_ready: false,
        };
        let added = operator
            .register_worker(stating(Some("operator-d"), request))
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(live)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert_eq!(live.demand_facts, None, "no block states the fact");
        let realtime = Demands {
            realtime: true,
            ..none
        };
        let mut named = BTreeSet::new();
        for _ in 0..ASKS {
            asked += 1;
            let of = (MODEL, proto::Phase::Single);
            let answer = demanded(&requests, &mut answers, asked, of, Some(realtime)).await;
            named.extend(answer.expect("an answer").expect("a pick"));
        }
        assert_eq!(named, BTreeSet::from([live.id]), "realtime");

        // A frame of the encode phase states its demand too. This one
        // states no list of items, so it has no decision: it is answered
        // `Busy` with no reason, and the stream stands.
        requests
            .send(DecideRequest {
                request_id: vec![0xe],
                facts: Some(RequestFacts {
                    model: MODEL.to_owned(),
                    phase: proto::Phase::Encode.into(),
                    budget_micros: 5_000_000,
                    ..RequestFacts::default()
                }),
                demands: Some(Demands { runtime: 7, ..none }),
                ..Default::default()
            })
            .await
            .expect("the stream takes the request");
        let (of, told) = loop {
            let next = timeout(Duration::from_secs(20), answers.message())
                .await
                .expect("an answer within the case's patience")
                .expect("an answer, not the stream's status")
                .expect("an answer, not the stream's end");
            match next.answer {
                Some(decide_answer::Answer::Credit(_)) => {}
                Some(decide_answer::Answer::Busy(told)) => break (next.request_id, told),
                other => panic!("a frame of the encode phase with no list: {other:?}"),
            }
        };
        assert_eq!(of[..], [0xe], "the frame's own answer");
        assert_eq!(told.reason(), busy::Reason::Unspecified);

        // A way to decide a constraint past the engine's byte is out of
        // range by its part's name, and its frame's stream ends.
        requests
            .send(DecideRequest {
                request_id: vec![0xd],
                facts: Some(RequestFacts {
                    model: MODEL.to_owned(),
                    budget_micros: 5_000_000,
                    ..RequestFacts::default()
                }),
                demands: Some(Demands {
                    decoding: 256,
                    ..none
                }),
                ..Default::default()
            })
            .await
            .expect("the stream takes the request");
        let ended = loop {
            let next = timeout(Duration::from_secs(20), answers.message())
                .await
                .expect("the stream's end within the case's patience");
            match next {
                Ok(Some(frame))
                    if matches!(frame.answer, Some(decide_answer::Answer::Credit(_))) => {}
                Ok(other) => panic!("the stream ends by a status: {other:?}"),
                Err(status) => break status,
            }
        };
        assert_eq!(ended.code(), Code::InvalidArgument, "{ended:?}");
        assert_eq!(
            ended.message(),
            "demands.decoding is out of its range in this protocol version"
        );

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// A worker's end of the encode handoff crosses its registration, and a
/// controller hands an encode request's item to the encoder that states it.
///
/// A prefill, a decode and an encoder are added through the control
/// listener under the `epd` plan. The prefill states that it consumes a
/// push over a connector, and the encoder states no end: an encode
/// request's frame is shed with no endpoint. The encoder then registers
/// again and states that it produces the push over that connector. Its row
/// changes in place, the answer tells the block, and every frame's answer
/// names that encoder for its item.
///
/// A frame that demands vision is its encoder's to meet. It is shed under
/// the encode pass's stage for vision while no encoder's registration
/// states that it takes images. Once one more encoder registers and
/// states that it does, such a frame's item goes to that encoder.
#[tokio::test]
async fn an_encode_frames_item_goes_to_the_encoder_whose_registration_states_its_end() {
    use smg_grand_central::service::proto::{
        register_worker_request::Mode, worker_event::Event, EncodeHandoff, EncodeOffer,
        RegisterWorkerRequest, WireMode, WorkerSpec,
    };
    const GATEWAY: &str = "gateway-e";
    const MODEL: &str = "model-e";
    const CONNECTOR: &str = "connector-e";
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let store = controller.store();
    let mut document =
        PolicySpec::epd_presets("random", "random", "random").expect("three presets of this build");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the plan validates");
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
        let operator = GrandCentralClient::connect(format!("http://{control}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("the stream opens")
            .into_inner();
        let hello = Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: 1,
            protocol_max: 2,
            ..Hello::default()
        };
        frames
            .send(GatewayFrame {
                seq: 0,
                term_floor: 0,
                frame: Some(gateway_frame::Frame::Hello(hello)),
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
            "{answer:?}"
        );
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();

        // Three workers of one runtime whose policy turns their probes off:
        // each call's connect signal readies its worker.
        let worker = |name: &str, role: proto::Role, encode: Option<EncodeOffer>| WorkerSpec {
            url: format!("http://{name}.fleet:8000"),
            wire: WireMode::Http as i32,
            role: role as i32,
            runtime: "one".to_owned(),
            models: vec![MODEL.to_owned()],
            health_policy: Some(proto::HealthPolicy {
                disabled: true,
                ..Default::default()
            }),
            encode,
            ..WorkerSpec::default()
        };
        let pushing = |producer: bool| EncodeOffer {
            handoff: EncodeHandoff::Push as i32,
            producer,
            consumer: !producer,
            connector: CONNECTOR.to_owned(),
            references: false,
            contract: String::new(),
        };
        let register = |spec: WorkerSpec, mode: Mode| {
            let mut operator = operator.clone();
            let request = RegisterWorkerRequest {
                spec: Some(spec),
                mode: mode as i32,
                wait_ready: false,
            };
            async move {
                operator
                    .register_worker(stating(Some("operator-e"), request))
                    .await
            }
        };
        let consuming = Some(pushing(false));
        let added = register(
            worker("p0", proto::Role::Prefill, consuming.clone()),
            Mode::Add,
        )
        .await
        .expect("the add is taken")
        .into_inner();
        let Some(Event::Registered(prefill)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert_eq!(prefill.encode, consuming, "the answer tells the block");
        for (name, role) in [("d0", proto::Role::Decode), ("e0", proto::Role::Encode)] {
            let added = register(worker(name, role, None), Mode::Add)
                .await
                .expect("the add is taken")
                .into_inner();
            let Some(Event::Registered(row)) = added.event else {
                panic!("a registration's answer: {:?}", added.event);
            };
            assert_eq!(row.encode, None, "{name} states no end and is told none");
        }

        // The encoder states no end: no frame's item has an encoder. Frames
        // are asked until the served loop has paid the builds the three
        // registrations owe. From the first frame the encode stage sheds,
        // every frame is shed there with no endpoint, and by no other stage.
        const ENCODERS: &str = "encoders";
        let mut asked = 0u32;
        let mut sheds = Vec::new();
        while sheds.len() < 8 {
            asked += 1;
            assert!(
                asked < 4_096,
                "no frame is shed at the encode stage: {sheds:?}"
            );
            match encoded(&requests, &mut answers, asked, MODEL, None).await {
                Ok(Err(stage)) if stage == ENCODERS => sheds.push(stage),
                Ok(Err(stage)) => assert!(
                    sheds.is_empty(),
                    "frame {asked} is shed by {stage} behind {sheds:?}"
                ),
                Ok(Ok(encoders)) => panic!("an encoder with no end is named: {encoders:?}"),
                Err(why) => panic!("{why}"),
            }
        }

        // The encoder registers again and states its end. The row changes
        // in place, and the answer tells the block.
        let producing = Some(pushing(true));
        let again = register(
            worker("e0", proto::Role::Encode, producing.clone()),
            Mode::Upsert,
        )
        .await
        .expect("the upsert is taken")
        .into_inner();
        let Some(Event::Relabelled(encoder)) = again.event else {
            panic!("a change in place: {:?}", again.event);
        };
        assert_eq!(encoder.encode, producing, "the answer tells the block");
        // A change in place keeps the row's status: the encoder was ready
        // while its frames were shed, so its missing end shed them.
        assert_eq!(
            encoder.status,
            proto::WorkerStatus::Ready as i32,
            "{encoder:?}"
        );

        // The change is acknowledged, so each frame behind it reads the
        // fleet it left: its item goes to that encoder.
        for _ in 0..8 {
            asked += 1;
            match encoded(&requests, &mut answers, asked, MODEL, None).await {
                Ok(Ok(encoders)) => assert_eq!(encoders, [encoder.id], "frame {asked}"),
                Ok(Err(stage)) => panic!("frame {asked} is shed by {stage}"),
                Err(why) => panic!("{why}"),
            }
        }

        // A frame that demands vision holds its item's encoder to it. This
        // encoder states that it takes no image: the frame is shed under
        // the encode pass's own stage for vision.
        let pixels = proto::Demands {
            vision: true,
            ..proto::Demands::default()
        };
        asked += 1;
        match encoded(&requests, &mut answers, asked, MODEL, Some(pixels)).await {
            Ok(Err(stage)) => assert_eq!(stage, "encode-vision", "frame {asked}"),
            Ok(Ok(encoders)) => panic!("an encoder that takes no image: {encoders:?}"),
            Err(why) => panic!("{why}"),
        }

        // One more encoder registers. It states the same end, and that it
        // takes images. The add is acknowledged, so each frame behind it
        // that demands vision reads the fleet it left: its item goes to
        // that encoder and to no other.
        let spec = WorkerSpec {
            vision: Some(true),
            ..worker("e1", proto::Role::Encode, producing.clone())
        };
        let added = register(spec, Mode::Add)
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(seeing)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        for _ in 0..4 {
            asked += 1;
            match encoded(&requests, &mut answers, asked, MODEL, Some(pixels)).await {
                Ok(Ok(encoders)) => assert_eq!(encoders, [seeing.id], "frame {asked}"),
                Ok(Err(stage)) => panic!("frame {asked} is shed by {stage}"),
                Err(why) => panic!("{why}"),
            }
        }

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

#[tokio::test]
async fn a_served_dispatch_feeds_a_registered_scorer_without_lifecycle_hooks() {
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
    /// How often one request is asked at most.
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
                    .send(GatewayFrame {
                        frame: Some(gateway_frame::Frame::Hello(Hello {
                            gateway_id: GATEWAY.to_owned(),
                            protocol_min: 2,
                            protocol_max: 2,
                            ..Hello::default()
                        })),
                        ..GatewayFrame::default()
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
                let mut first = None;
                for id in [b"a", b"b"] {
                    // A request's budget counts on the controller's clock
                    // from the frame's receipt. A runner that holds the
                    // request past it has it answered `Busy`, the budget gone
                    // on arrival: the controller's rule, and no word on a
                    // dispatch's credit. The case's own clock is the witness
                    // of such a runner. An answer of that reason behind the
                    // whole budget is asked again, under an id of its own;
                    // one that comes back sooner fails the case, and so does
                    // the last ask.
                    let (mut asks, mut request_id) = (0, id.to_vec());
                    let (answer, took) = loop {
                        asks += 1;
                        let asked = Instant::now();
                        requests
                            .send(DecideRequest {
                                request_id: request_id.clone(),
                                facts: Some(RequestFacts {
                                    model: MODEL.to_owned(),
                                    prompt_tokens: TOKENS,
                                    budget_micros: BUDGET_MICROS,
                                    ..RequestFacts::default()
                                }),
                                constraints: None,
                                again: false,
                                ..Default::default()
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
                        if gone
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
                    if let Some(dispatched) = first {
                        assert_ne!(target, dispatched);
                        let seen = seen.lock().expect("the scores");
                        assert!(seen.iter().any(|&(id, sent)| {
                            id == dispatched
                                && (sent.requests, sent.tokens, sent.unsized_requests)
                                    == (1, u64::from(TOKENS), 0)
                        }));
                        assert!(seen.contains(&(target, CreditedDispatches::default())));
                    } else {
                        first = Some(target);
                        let lease_id = answer.leases[0].id;
                        frames
                            .send(GatewayFrame {
                                seq: 1,
                                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                                    lease_id,
                                    side: Side::Single.into(),
                                    since_decision_micros: 83,
                                    ..Dispatched::default()
                                })),
                                ..GatewayFrame::default()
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

/// A controller of the stock build takes a document that matches by a
/// tenant and by a priority band, and decides each frame under the first
/// binding that takes it. A frame states its tenant by a plain key or by
/// the key's fingerprint, and the controller checks no caller. A client
/// that states none is of no tenant and in band zero: its frame passes to
/// the next binding that takes it, and where none does it is declined
/// under the name `binding`.
#[tokio::test]
async fn a_frames_tenant_and_band_find_its_binding_on_a_stock_controller() {
    use smg_grand_central::{
        document::API_VERSION,
        engine::BINDING,
        service::proto::{identity::Form, Identity},
    };

    const GATEWAY: &str = "gateway-a";
    const MODEL: &str = "m";
    // A model the last binding does not name: its requests are decided by
    // a binding that takes them by their tenant or their band, or by none.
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
        "apiVersion: {API_VERSION}\nprofiles:\n  a-named: {{pick: random}}\n  b-raised: {{pick: random}}\n  c-shared: {{pick: random}}\nbindings:\n  - match: {{tenant: acme}}\n    profile: a-named\n  - match: {{priority: {{min: 100}}}}\n    profile: b-raised\n  - match: {{model: {MODEL}}}\n    profile: c-shared\n"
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
                    .send(GatewayFrame {
                        frame: Some(gateway_frame::Frame::Hello(Hello {
                            gateway_id: GATEWAY.to_owned(),
                            protocol_min: 2,
                            protocol_max: 2,
                            ..Hello::default()
                        })),
                        ..GatewayFrame::default()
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
                let stated = |form: Form| Some(Identity { form: Some(form) });
                let acme = fingerprint(b"acme");
                // Each frame: its model, its tenant, its band, and the
                // profile that decides it, or none where no binding takes
                // it.
                let frames_asked = [
                    (MODEL, stated(Form::Plain("acme".to_owned())), 0, Some(0)),
                    (MODEL, stated(Form::Hash(acme)), 0, Some(0)),
                    (MODEL, stated(Form::Plain("other".to_owned())), 0, Some(2)),
                    (MODEL, stated(Form::Plain("other".to_owned())), 100, Some(1)),
                    // A client that states no tenant: none, a fingerprint
                    // of zero, an empty name.
                    (MODEL, None, 0, Some(2)),
                    (MODEL, stated(Form::Hash(0)), 0, Some(2)),
                    (MODEL, stated(Form::Plain(String::new())), 0, Some(2)),
                    (MODEL, None, 200, Some(1)),
                    (MODEL, None, -100, Some(2)),
                    // A binding by a tenant names no model: it takes the
                    // tenant's request for any. No binding takes a frame
                    // of no tenant, in band zero, for a model the last
                    // binding does not name.
                    (ANOTHER, stated(Form::Plain("acme".to_owned())), 0, Some(0)),
                    (ANOTHER, None, 0, None),
                ];
                for (at, (model, tenant, priority, profile)) in frames_asked.into_iter().enumerate()
                {
                    requests
                        .send(DecideRequest {
                            request_id: vec![b'r', u8::try_from(at).expect("a short list")],
                            facts: Some(RequestFacts {
                                model: model.to_owned(),
                                tenant,
                                priority,
                                budget_micros: 1_470_000,
                                ..RequestFacts::default()
                            }),
                            constraints: None,
                            again: false,
                            ..Default::default()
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

/// A controller that runs a document naming the `bucket` scorer serves it,
/// as the stage named in a profile and as the preset. A prefill is placed
/// by its request's size, and the stage hears the lease its controller
/// issued: the second request of one size goes to the other prefill
/// worker, by the stage's balance rule over the first one's booking.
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
            let hello = Hello {
                gateway_id: GATEWAY.to_owned(),
                protocol_min: 2,
                protocol_max: 2,
                ..Hello::default()
            };
            frames
                .send(GatewayFrame {
                    frame: Some(gateway_frame::Frame::Hello(hello)),
                    ..GatewayFrame::default()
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
            // Two prefills of 3,000 tokens. The first goes to the owner of
            // that size. Its lease books 3,000 tokens there, and the
            // second goes to the least booked worker, the other one.
            let mut placed = Vec::new();
            for n in 0..2_u32 {
                let facts = RequestFacts {
                    model: MODEL.to_owned(),
                    phase: proto::Phase::Prefill.into(),
                    prompt_tokens: 3_000,
                    budget_micros: 5_000_000,
                    ..RequestFacts::default()
                };
                requests
                    .send(DecideRequest {
                        request_id: n.to_be_bytes().to_vec(),
                        facts: Some(facts),
                        ..Default::default()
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

/// A served decision's lease is told by the operators' snapshot, over the
/// wire, while it is in flight. The row is under its gateway's name, on
/// the worker the pick named, by the fingerprint of its request's id. It
/// waits for its dispatch at first, and reads dispatched once the gateway
/// said so.
///
/// The gateway is told too, in the gateways slice: by its name, under the
/// zone and the protocol its `Hello` said, with its one decide stream and
/// its one lease in flight.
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
        let hello = Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: 2,
            protocol_max: 2,
            locality: Some(Locality {
                zone: "zone-s".to_owned(),
                ..Locality::default()
            }),
            ..Hello::default()
        };
        frames
            .send(GatewayFrame {
                frame: Some(gateway_frame::Frame::Hello(hello)),
                ..GatewayFrame::default()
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
            .send(DecideRequest {
                request_id: b"request-s".to_vec(),
                facts: Some(RequestFacts {
                    model: MODEL.to_owned(),
                    budget_micros: 5_000_000,
                    ..RequestFacts::default()
                }),
                ..Default::default()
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

        let asked = SnapshotRequest {
            slices: vec![Slice::Leases.into()],
            ..SnapshotRequest::default()
        };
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
            (lease_id, Side::Single, 1),
            "{row:?}"
        );
        assert!(lease.dispatch_ttl_ms > 0, "it waits for its dispatch");

        frames
            .send(GatewayFrame {
                seq: 1,
                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                    lease_id,
                    side: Side::Single.into(),
                    ..Dispatched::default()
                })),
                ..GatewayFrame::default()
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
        // The gateway itself, while its session and its decide stream stand
        // and its one lease is dispatched.
        let asked = SnapshotRequest {
            slices: vec![Slice::Gateways.into()],
            ..SnapshotRequest::default()
        };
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
