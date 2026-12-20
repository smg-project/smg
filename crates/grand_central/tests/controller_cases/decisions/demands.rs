//! With probes disabled here, the connect signal readies each worker. Initial frames can
//! trigger builds after registration. Once the fleet is serving requests, the first frame
//! after an acknowledged change must see it.

use super::*;

async fn demanded(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
    n: u32,
    (model, phase): (&str, proto::Phase),
    demands: Option<proto::Demands>,
) -> Result<Named, String> {
    requests
        .send({
            let mut decide_request = DecideRequest::default();
            decide_request.request_id = n.to_be_bytes().to_vec();
            decide_request.facts = Some({
                let mut request_facts = RequestFacts::default();
                model.clone_into(&mut request_facts.model);
                request_facts.phase = phase.into();
                request_facts.seed = u64::from(n);
                request_facts.budget_micros = 5_000_000;
                request_facts
            });
            decide_request.demands = demands;
            decide_request
        })
        .await
        .map_err(|_| "the stream takes no request".to_owned())?;
    named(answers).await.map(|(named, _)| named)
}

/// Like [`encoded_as`] without forwarding an image to the decode.
async fn encoded(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
    n: u32,
    model: &str,
    demands: Option<proto::Demands>,
) -> Result<Named, String> {
    encoded_as(requests, answers, n, model, demands, false).await
}

/// On success, return the item's encoder IDs or the stage that found no endpoint.
async fn encoded_as(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
    n: u32,
    model: &str,
    demands: Option<proto::Demands>,
    forwards: bool,
) -> Result<Named, String> {
    use smg_grand_central::service::proto::{identity::Form, EncodeItems, Identity, Phase};
    requests
        .send({
            let mut decide_request = DecideRequest::default();
            decide_request.request_id = n.to_be_bytes().to_vec();
            decide_request.facts = Some({
                let mut request_facts = RequestFacts::default();
                model.clone_into(&mut request_facts.model);
                request_facts.seed = u64::from(n);
                request_facts.budget_micros = 5_000_000;
                request_facts.phase = Phase::Encode as i32;
                request_facts
            });
            decide_request.encode = Some({
                let mut encode_items = EncodeItems::default();
                encode_items.keys = vec![{
                    let mut identity = Identity::default();
                    identity.form = Some(Form::Hash(u64::from(n)));
                    identity
                }];
                encode_items.decode_images = forwards;
                encode_items
            });
            decide_request.demands = demands;
            decide_request
        })
        .await
        .map_err(|_| "the stream takes no request".to_owned())?;
    let (named, placed) = named(answers).await?;
    Ok(named.map(|_| {
        let encoders = placed.into_iter().flat_map(|placed| placed.encoders);
        encoders.map(|encoder| encoder.id).collect()
    }))
}

/// Allow for initial builds by requiring eight consecutive matching answers.
/// Keep `asked` continuous across models on the same stream.
async fn settled(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut tonic::Streaming<proto::DecideAnswer>,
    asked: &mut u32,
    model: &str,
    forwards: bool,
) -> Result<Named, String> {
    let (mut last, mut alike) = (None, 0);
    loop {
        *asked += 1;
        if *asked >= 8_192 {
            return Err("no eight frames in a row are answered alike".to_owned());
        }
        let now = encoded_as(requests, answers, *asked, model, None, forwards).await?;
        if last.as_ref() == Some(&now) {
            alike += 1;
        } else {
            alike = 1;
            last = Some(now.clone());
        }
        if alike == 8 {
            return Ok(now);
        }
    }
}

/// On protocol 2 as on 3, a valid demand no worker meets sheds at its own stage with no endpoint.
#[tokio::test]
async fn a_frame_that_states_a_demand_is_held_to_the_workers_whose_registrations_meet_it() {
    use std::collections::BTreeSet;

    use smg_grand_central::service::proto::{
        demands::References, register_worker_request::Mode, worker_event::Event, DemandFacts,
        Demands, RegisterWorkerRequest, WireMode, WorkerSpec,
    };
    const GATEWAY: &str = "gateway-d";
    const MODEL: &str = "model-d";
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

        let on = |runtime: u32| {
            let mut demand_facts = DemandFacts::default();
            demand_facts.runtime = runtime;
            demand_facts
        };
        let (single, prefill) = (proto::Role::Single, proto::Role::Prefill);
        let stated = [
            (
                single,
                Some({
                    let mut demand_facts = DemandFacts::default();
                    demand_facts.runtime = 7;
                    demand_facts.references = true;
                    demand_facts.host_pipeline = true;
                    demand_facts.window = 4_096;
                    demand_facts.decoding = 3;
                    demand_facts
                }),
            ),
            (
                single,
                Some({
                    let mut demand_facts = DemandFacts::default();
                    demand_facts.runtime = 8;
                    demand_facts.references = true;
                    demand_facts.host_pipeline = false;
                    demand_facts.window = 0;
                    demand_facts.decoding = 4;
                    demand_facts
                }),
            ),
            (single, None),
            (prefill, Some(on(7))),
            (prefill, Some(on(8))),
        ];
        let mut ids = Vec::with_capacity(stated.len());
        for (i, (role, block)) in stated.into_iter().enumerate() {
            let mut request = RegisterWorkerRequest::default();
            request.spec = Some({
                let mut worker_spec = WorkerSpec::default();
                worker_spec.url = format!("http://d{i}.fleet:8000");
                worker_spec.wire = WireMode::Grpc as i32;
                worker_spec.role = role as i32;
                worker_spec.models = vec![MODEL.to_owned()];
                worker_spec.health_policy = Some({
                    let mut health_policy = proto::HealthPolicy::default();
                    health_policy.disabled = true;
                    health_policy
                });
                worker_spec.demand_facts = block;
                worker_spec.vision = Some(false);
                worker_spec
            });
            request.mode = Mode::Add as i32;
            request.wait_ready = false;
            let added = operator
                .register_worker(stating(Some("operator-d"), request))
                .await
                .expect("the add is taken")
                .into_inner();
            match added.event {
                Some(Event::Registered(row)) => {
                    assert_eq!(row.demand_facts, block, "the answer tells the block");
                    assert!(
                        !row.vision,
                        "every registration here says it takes no image"
                    );
                    ids.push(row.id);
                }
                other => panic!("a registration's answer: {other:?}"),
            }
        }
        let [first, second, third, ahead, beside] = ids[..] else {
            panic!("five workers");
        };
        let all = BTreeSet::from([first, second, third]);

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
        let at = |references: References| {
            let mut demands = none;
            demands.references = references.into();
            demands
        };
        let both = BTreeSet::from([first, second]);
        let wide = BTreeSet::from([second, third]);
        let picks = [
            (
                "a runtime",
                {
                    let mut demands = none;
                    demands.runtime = 7;
                    demands
                },
                BTreeSet::from([first]),
            ),
            (
                "the other runtime",
                {
                    let mut demands = none;
                    demands.runtime = 8;
                    demands
                },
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
                {
                    let mut demands = none;
                    demands.input_window = 4_096;
                    demands
                },
                all.clone(),
            ),
            (
                "an input past a window",
                {
                    let mut demands = none;
                    demands.input_window = 4_097;
                    demands
                },
                wide.clone(),
            ),
            (
                "an output past a window",
                {
                    let mut demands = none;
                    demands.output_window = 4_097;
                    demands
                },
                wide,
            ),
            (
                "a way to decide",
                {
                    let mut demands = none;
                    demands.decoding = 3;
                    demands
                },
                BTreeSet::from([first]),
            ),
            (
                "a runtime and media by reference",
                {
                    let mut demands = at(References::Any);
                    demands.runtime = 8;
                    demands
                },
                BTreeSet::from([second]),
            ),
        ];
        // Here a standalone prefill matches runtime but ignores the decoding constraint.
        let sides = [
            (
                "a prefill's runtime",
                {
                    let mut demands = none;
                    demands.runtime = 7;
                    demands
                },
                BTreeSet::from([ahead]),
            ),
            (
                "a way no prefill is held to",
                {
                    let mut demands = none;
                    demands.decoding = 5;
                    demands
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
                {
                    let mut demands = none;
                    demands.runtime = 9;
                    demands
                },
                "wires",
            ),
            (
                "a way none states",
                {
                    let mut demands = none;
                    demands.decoding = 5;
                    demands
                },
                "decoding",
            ),
            (
                "vision",
                {
                    let mut demands = none;
                    demands.vision = true;
                    demands
                },
                "vision",
            ),
            (
                "a realtime session none takes",
                {
                    let mut demands = none;
                    demands.realtime = true;
                    demands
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

        let mut request = RegisterWorkerRequest::default();
        request.spec = Some({
            let mut worker_spec = WorkerSpec::default();
            worker_spec.url = "http://d5.fleet:8000".to_owned();
            worker_spec.wire = WireMode::Grpc as i32;
            worker_spec.role = proto::Role::Single as i32;
            worker_spec.models = vec![MODEL.to_owned()];
            worker_spec.health_policy = Some({
                let mut health_policy = proto::HealthPolicy::default();
                health_policy.disabled = true;
                health_policy
            });
            worker_spec.vision = Some(true);
            worker_spec
        });
        request.mode = Mode::Add as i32;
        request.wait_ready = false;
        let added = operator
            .register_worker(stating(Some("operator-d"), request))
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(seeing)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert!(seeing.vision, "the answer tells the bit");
        let vision = {
            let mut demands = none;
            demands.vision = true;
            demands
        };
        let mut named = BTreeSet::new();
        for _ in 0..ASKS {
            asked += 1;
            let of = (MODEL, proto::Phase::Single);
            let answer = demanded(&requests, &mut answers, asked, of, Some(vision)).await;
            named.extend(answer.expect("an answer").expect("a pick"));
        }
        assert_eq!(named, BTreeSet::from([seeing.id]), "vision");

        // The controller asks the worker object about realtime support. The label supplies
        // that fact outside `DemandFacts`.
        let mut request = RegisterWorkerRequest::default();
        request.spec = Some({
            let mut worker_spec = WorkerSpec::default();
            worker_spec.url = "http://d6.fleet:8000".to_owned();
            worker_spec.wire = WireMode::Grpc as i32;
            worker_spec.role = proto::Role::Single as i32;
            worker_spec.models = vec![MODEL.to_owned()];
            worker_spec.health_policy = Some({
                let mut health_policy = proto::HealthPolicy::default();
                health_policy.disabled = true;
                health_policy
            });
            worker_spec.labels = [("realtime".to_owned(), "true".to_owned())].into();
            worker_spec
        });
        request.mode = Mode::Add as i32;
        request.wait_ready = false;
        let added = operator
            .register_worker(stating(Some("operator-d"), request))
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(live)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert_eq!(live.demand_facts, None, "no block states the fact");
        let realtime = {
            let mut demands = none;
            demands.realtime = true;
            demands
        };
        let mut named = BTreeSet::new();
        for _ in 0..ASKS {
            asked += 1;
            let of = (MODEL, proto::Phase::Single);
            let answer = demanded(&requests, &mut answers, asked, of, Some(realtime)).await;
            named.extend(answer.expect("an answer").expect("a pick"));
        }
        assert_eq!(named, BTreeSet::from([live.id]), "realtime");

        // Without an item list, encode returns the same unspecified Busy with or without a
        // demand and leaves the stream open.
        requests
            .send({
                let mut decide_request = DecideRequest::default();
                decide_request.request_id = vec![0xe];
                decide_request.facts = Some({
                    let mut request_facts = RequestFacts::default();
                    request_facts.model = MODEL.to_owned();
                    request_facts.phase = proto::Phase::Encode.into();
                    request_facts.budget_micros = 5_000_000;
                    request_facts
                });
                decide_request.demands = Some({
                    let mut demands = none;
                    demands.runtime = 7;
                    demands
                });
                decide_request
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

        // The engine stores the decoding constraint in one byte.
        requests
            .send({
                let mut decide_request = DecideRequest::default();
                decide_request.request_id = vec![0xd];
                decide_request.facts = Some({
                    let mut request_facts = RequestFacts::default();
                    request_facts.model = MODEL.to_owned();
                    request_facts.budget_micros = 5_000_000;
                    request_facts
                });
                decide_request.demands = Some({
                    let mut demands = none;
                    demands.decoding = 256;
                    demands
                });
                decide_request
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

/// The encoder must match the prefill's handoff and meet a frame's demand for vision.
#[tokio::test]
async fn an_encode_frames_item_goes_to_the_encoder_whose_registration_states_its_end() {
    use std::collections::BTreeSet;

    use smg_grand_central::service::proto::{
        register_worker_request::Mode, worker_event::Event, EncodeHandoff, EncodeOffer,
        RegisterWorkerRequest, WireMode, WorkerSpec,
    };
    const GATEWAY: &str = "gateway-e";
    const MODEL: &str = "model-e";
    const CONNECTOR: &str = "connector-e";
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
        let mut hello = Hello::default();
        hello.gateway_id = GATEWAY.to_owned();
        hello.protocol_min = 1;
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
            "{answer:?}"
        );
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a present gateway's stream opens")
            .into_inner();

        let worker = |name: &str, role: proto::Role, encode: Option<EncodeOffer>| {
            let mut worker_spec = WorkerSpec::default();
            worker_spec.url = format!("http://{name}.fleet:8000");
            worker_spec.wire = WireMode::Http as i32;
            worker_spec.role = role as i32;
            worker_spec.runtime = "one".to_owned();
            worker_spec.models = vec![MODEL.to_owned()];
            worker_spec.health_policy = Some({
                let mut health_policy = proto::HealthPolicy::default();
                health_policy.disabled = true;
                health_policy
            });
            worker_spec.encode = encode;
            worker_spec
        };
        let pushing = |producer: bool| {
            let mut encode_offer = EncodeOffer::default();
            encode_offer.handoff = EncodeHandoff::Push as i32;
            encode_offer.producer = producer;
            encode_offer.consumer = !producer;
            encode_offer.connector = CONNECTOR.to_owned();
            encode_offer.references = false;
            encode_offer.contract = String::new();
            encode_offer
        };
        let register = |spec: WorkerSpec, mode: Mode| {
            let mut operator = operator.clone();
            let mut request = RegisterWorkerRequest::default();
            request.spec = Some(spec);
            request.mode = mode as i32;
            request.wait_ready = false;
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
        for (name, role, vision) in [
            ("d0", proto::Role::Decode, None),
            ("e0", proto::Role::Encode, Some(false)),
        ] {
            let mut spec = worker(name, role, None);
            spec.vision = vision;
            let added = register(spec, Mode::Add)
                .await
                .expect("the add is taken")
                .into_inner();
            let Some(Event::Registered(row)) = added.event else {
                panic!("a registration's answer: {:?}", added.event);
            };
            assert_eq!(row.encode, None, "{name} states no end and is told none");
        }

        // While registrations trigger builds, another stage may shed first. Once `encoders`
        // sheds for the missing handoff, it must keep doing so until the update.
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
        // The update preserves status. The ready encoder lacked a handoff when `encoders` shed.
        assert_eq!(
            encoder.status,
            proto::WorkerStatus::Ready as i32,
            "{encoder:?}"
        );

        for _ in 0..8 {
            asked += 1;
            match encoded(&requests, &mut answers, asked, MODEL, None).await {
                Ok(Ok(encoders)) => assert_eq!(encoders, [encoder.id], "frame {asked}"),
                Ok(Err(stage)) => panic!("frame {asked} is shed by {stage}"),
                Err(why) => panic!("{why}"),
            }
        }

        // Omitting vision on update preserves the encoder's explicit refusal.
        assert!(!encoder.vision, "a registration that states none keeps it");
        let mut pixels = proto::Demands::default();
        pixels.vision = true;
        asked += 1;
        match encoded(&requests, &mut answers, asked, MODEL, Some(pixels)).await {
            Ok(Err(stage)) => assert_eq!(stage, "encode-vision", "frame {asked}"),
            Ok(Ok(encoders)) => panic!("an encoder that takes no image: {encoders:?}"),
            Err(why) => panic!("{why}"),
        }

        let mut spec = worker("e1", proto::Role::Encode, producing.clone());
        spec.vision = Some(true);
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

        // As in discovery, a new row with no vision field accepts images by default unless
        // `supports_vision` is `"false"`.
        let silent = worker("e2", proto::Role::Encode, producing.clone());
        let added = register(silent, Mode::Add)
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(unsaid)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert!(unsaid.vision, "a new row that states no word takes images");
        let mut spec = worker("e3", proto::Role::Encode, producing);
        spec.labels = [("supports_vision".to_owned(), "false".to_owned())].into();
        let added = register(spec, Mode::Add)
            .await
            .expect("the add is taken")
            .into_inner();
        let Some(Event::Registered(labelled)) = added.event else {
            panic!("a registration's answer: {:?}", added.event);
        };
        assert!(!labelled.vision, "a label that says `false` takes none");
        let mut named = BTreeSet::new();
        for _ in 0..ASKS {
            asked += 1;
            match encoded(&requests, &mut answers, asked, MODEL, Some(pixels)).await {
                Ok(Ok(encoders)) => named.extend(encoders),
                Ok(Err(stage)) => panic!("frame {asked} is shed by {stage}"),
                Err(why) => panic!("{why}"),
            }
        }
        assert_eq!(named, BTreeSet::from([seeing.id, unsaid.id]), "vision");

        // As in discovery, a new row with no offer uses runtime and role here. The prefill
        // inherits rendezvous. No rule reads a decode's handoff.
        const MEETING: &str = "model-m";
        let meets = |name: &str, role: proto::Role, encode: Option<EncodeOffer>| {
            let mut spec = worker(name, role, encode);
            spec.runtime = "tokenspeed".to_owned();
            spec.models = vec![MEETING.to_owned()];
            spec
        };
        let meeting = Some({
            let mut encode_offer = EncodeOffer::default();
            encode_offer.handoff = EncodeHandoff::Rendezvous as i32;
            encode_offer
        });
        let mut told = Vec::new();
        for (name, role, states, tells) in [
            ("e4", proto::Role::Encode, meeting.clone(), meeting.clone()),
            ("p1", proto::Role::Prefill, None, meeting.clone()),
            ("d1", proto::Role::Decode, None, None),
        ] {
            let added = register(meets(name, role, states), Mode::Add)
                .await
                .expect("the add is taken")
                .into_inner();
            let Some(Event::Registered(row)) = added.event else {
                panic!("a registration's answer: {:?}", added.event);
            };
            assert_eq!(row.encode, tells, "{name} is told the end of its runtime");
            told.push(row);
        }
        assert_eq!(
            settled(&requests, &mut answers, &mut asked, MEETING, false).await,
            Ok(Ok(vec![told[0].id])),
            "a prefill that states no end takes the item its runtime's encoder hands"
        );

        // A supplied block replaces the whole offer. An empty block clears the handoff.
        let emptied = meets("p1", proto::Role::Prefill, Some(EncodeOffer::default()));
        let again = register(emptied, Mode::Upsert)
            .await
            .expect("the upsert is taken")
            .into_inner();
        let Some(Event::Relabelled(row)) = again.event else {
            panic!("a change in place: {:?}", again.event);
        };
        assert_eq!(row.encode, None, "an empty block states no end");
        assert_eq!(
            settled(&requests, &mut answers, &mut asked, MEETING, false).await,
            Ok(Err("ec-compatible".to_owned())),
            "a prefill whose block states no end is handed no item"
        );

        // As in the gateway, only the push runtime checks decode vision for forwarded images.
        // Rendezvous can still place this request.
        const SEEING: &str = "model-s";
        let mut seen = Vec::new();
        for (name, role, states, vision) in [
            ("e5", proto::Role::Encode, meeting.clone(), true),
            ("p2", proto::Role::Prefill, meeting, true),
            ("d2", proto::Role::Decode, None, false),
        ] {
            let mut spec = meets(name, role, states);
            spec.models = vec![SEEING.to_owned()];
            spec.vision = Some(vision);
            let added = register(spec, Mode::Add)
                .await
                .expect("the add is taken")
                .into_inner();
            let Some(Event::Registered(row)) = added.event else {
                panic!("a registration's answer: {:?}", added.event);
            };
            assert_eq!(row.vision, vision, "{name} is told the word it states");
            seen.push(row);
        }
        assert_eq!(
            settled(&requests, &mut answers, &mut asked, SEEING, true).await,
            Ok(Ok(vec![seen[0].id])),
            "a decode of a runtime held to no word on images takes the request"
        );

        const PUSHING: &str = "model-p";
        for (name, role, states, vision) in [
            ("e6", proto::Role::Encode, Some(pushing(true)), true),
            ("p3", proto::Role::Prefill, Some(pushing(false)), true),
            ("d3", proto::Role::Decode, None, false),
        ] {
            let mut spec = worker(name, role, states);
            spec.runtime = "vllm".to_owned();
            spec.models = vec![PUSHING.to_owned()];
            spec.vision = Some(vision);
            let added = register(spec, Mode::Add)
                .await
                .expect("the add is taken")
                .into_inner();
            let Some(Event::Registered(row)) = added.event else {
                panic!("a registration's answer: {:?}", added.event);
            };
            assert_eq!(row.vision, vision, "{name} is told the word it states");
        }
        assert_eq!(
            settled(&requests, &mut answers, &mut asked, PUSHING, true).await,
            Ok(Err("decode-vision".to_owned())),
            "a decode of the one runtime held to its word takes no such request"
        );

        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}
