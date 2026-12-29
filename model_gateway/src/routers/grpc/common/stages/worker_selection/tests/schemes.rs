use std::sync::atomic::{AtomicUsize, Ordering};

use openai_protocol::worker::WorkerStatus;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    identity::basic::{MOONCAKE_CONNECTOR, MORIIO_CONNECTOR},
    labels::CACHE_PARTITION_FIELDS_LABEL,
    settings::PdPairingMode,
};

use super::*;
use crate::{
    config::types::RoutingKeyOverrideConfig,
    routers::{common::placement::tests::engine_on, grpc::sequential_pd::SequentialPlan},
};

const NIXL: Option<&str> = Some(NIXL_CONNECTOR);
const WEB: &str = "https://a/1.png";
const FILE: &str = "file:///media/1.png";

type Labels = Vec<(&'static str, &'static str)>;

fn fetching_files(labels: &[(&'static str, &'static str)]) -> Labels {
    let mut labels = labels.to_vec();
    labels.extend([
        ("mm_processor", "inprocess"),
        ("mm_media_ref_schemes", "http,https,data,file"),
    ]);
    labels
}

struct Ask {
    urls: &'static [&'static str],
    prompt_tokens: usize,
    cache_salt: Option<&'static str>,
    pipeline: PipelinePin,
    reads_grids: bool,
}

const ASKS_FOR_A_FILE: Ask = Ask {
    urls: &[FILE],
    prompt_tokens: 3,
    cache_salt: None,
    pipeline: PipelinePin::Any,
    reads_grids: true,
};

fn request(registry: &Arc<WorkerRegistry>, ask: &Ask) -> RequestContext {
    let mut body = serde_json::json!({"model": "test-model", "text": "Hello"});
    if let Some(salt) = ask.cache_salt {
        body["cache_salt"] = salt.into();
    }
    let mut ctx = prepared_ctx_of(Arc::clone(registry), None, body);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; ask.prompt_tokens],
    });
    let image = |url: &&str| llm_multimodal::MediaContentPart::ImageUrl {
        url: (*url).to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    };
    let mut plan = multimodal::MediaPlan::new(ask.urls.iter().map(image));
    plan.set_language_model_reads_grids(ask.reads_grids);
    ctx.state.multimodal_refs = Some(plan);
    ctx.state.media_refs_pipeline = ask.pipeline;
    ctx
}

fn pair_of(workers: Option<&WorkerSelection>) -> (String, String) {
    match workers.expect("a pair is selected") {
        WorkerSelection::Disaggregated {
            prefill, decode, ..
        } => (prefill.url().to_string(), decode.url().to_string()),
        WorkerSelection::Single { .. } => panic!("expected a PD selection"),
    }
}

/// The pairs six turns of a round robin take, or the first turn's refusal.
async fn answered(
    registry: &Arc<WorkerRegistry>,
    ask: &Ask,
) -> Result<Vec<(String, String)>, (StatusCode, String)> {
    let stage = round_robin_pd_stage(Arc::clone(registry));
    let mut pairs = Vec::new();
    for _ in 0..6 {
        let mut ctx = request(registry, ask);
        stage.execute(&mut ctx).await.map_err(|refusal| {
            let code = error::extract_error_code_from_response(&refusal);
            (refusal.status(), code.to_owned())
        })?;
        pairs.push(pair_of(ctx.state.workers.as_ref()));
    }
    pairs.sort();
    pairs.dedup();
    Ok(pairs)
}

fn scheme_refused() -> Result<Vec<(String, String)>, (StatusCode, String)> {
    let code = "media_ref_scheme_not_accepted";
    Err((StatusCode::BAD_REQUEST, code.to_owned()))
}

/// The pair 9301 and 9311 fetches local files, and the pair 9300 and 9310 does not.
fn half_fetch_files(model_id: &str) -> Arc<WorkerRegistry> {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    refs_pool(
        model_id,
        &[
            (9300, prefill, with_refs(VISION_ENCODER), NIXL, None),
            (9301, prefill, fetching_files(VISION_ENCODER), NIXL, None),
            (9310, decode, with_refs(VISION_ENCODER), NIXL, None),
            (9311, decode, fetching_files(VISION_ENCODER), NIXL, None),
        ],
    )
}

#[tokio::test]
async fn a_pair_that_fetches_every_url_is_picked_while_another_is_free() {
    let registry = half_fetch_files("test-model");
    let mixed = Ask {
        urls: &[WEB, FILE],
        ..ASKS_FOR_A_FILE
    };
    for ask in [ASKS_FOR_A_FILE, mixed] {
        assert_eq!(
            answered(&registry, &ask).await,
            Ok(vec![pair_at(9301, 9311)]),
            "{:?}",
            ask.urls
        );
    }
    let web = Ask {
        urls: &[WEB],
        ..ASKS_FOR_A_FILE
    };
    let spread = answered(&registry, &web).await.expect("every pair serves");
    assert!(
        spread.len() > 1,
        "a url all fetch narrows nobody: {spread:?}"
    );
}

#[tokio::test]
async fn a_fetching_pair_that_is_down_leaves_a_refusal_that_a_retry_can_cure() {
    let registry = half_fetch_files("test-model");
    registry
        .get_by_url("grpc://127.0.0.1:9311")
        .expect("registered")
        .set_status(WorkerStatus::NotReady);
    let unavailable = "no_available_workers".to_owned();
    assert_eq!(
        answered(&registry, &ASKS_FOR_A_FILE).await,
        Err((StatusCode::SERVICE_UNAVAILABLE, unavailable))
    );
}

#[tokio::test]
async fn a_stripped_decode_serves_a_url_that_the_decode_with_an_encoder_does_not_fetch() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let unread = Ask {
        reads_grids: false,
        ..ASKS_FOR_A_FILE
    };
    // The side is never sent the reference, so the schemes it states bind nobody.
    for stripped in [NO_VISION_ENCODER.to_vec(), with_refs(NO_VISION_ENCODER)] {
        let registry = refs_pool(
            "test-model",
            &[
                (9301, prefill, fetching_files(VISION_ENCODER), NIXL, None),
                (9310, decode, with_refs(VISION_ENCODER), NIXL, None),
                (9312, decode, stripped, NIXL, None),
            ],
        );
        assert_eq!(
            answered(&registry, &unread).await,
            Ok(vec![pair_at(9301, 9312)])
        );
    }
}

type Pool<'a> = Vec<PoolWorker<'a>>;

#[tokio::test]
async fn a_url_nobody_who_reads_the_media_fetches_keeps_the_refusal_of_its_scheme() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let web = || with_refs(VISION_ENCODER);
    let files = || fetching_files(VISION_ENCODER);
    let gateways = || {
        let mut labels = VISION_ENCODER.to_vec();
        labels.extend([
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
        ]);
        labels
    };
    let by_the_gateways = Ask {
        pipeline: PipelinePin::Only,
        ..ASKS_FOR_A_FILE
    };
    let unread = || Ask {
        reads_grids: false,
        ..ASKS_FOR_A_FILE
    };
    let cases: [(&str, Ask, Pool<'_>); 8] = [
        (
            "no worker fetches it",
            ASKS_FOR_A_FILE,
            vec![
                (9300, prefill, web(), NIXL, None),
                (9310, decode, web(), NIXL, None),
            ],
        ),
        (
            "the prefill alone fetches it",
            ASKS_FOR_A_FILE,
            vec![
                (9301, prefill, files(), NIXL, None),
                (9310, decode, web(), NIXL, None),
            ],
        ),
        (
            "the decode alone fetches it",
            ASKS_FOR_A_FILE,
            vec![
                (9300, prefill, web(), NIXL, None),
                (9311, decode, files(), NIXL, None),
            ],
        ),
        (
            "a prefill and a decode that do not pair fetch it",
            ASKS_FOR_A_FILE,
            vec![
                (9300, prefill, web(), NIXL, None),
                (9310, decode, web(), NIXL, None),
                (9301, prefill, files(), Some(MOONCAKE_CONNECTOR), None),
                (9311, decode, files(), NIXL, None),
            ],
        ),
        (
            "the decode that fetches it has no vision encoder",
            ASKS_FOR_A_FILE,
            vec![
                (9301, prefill, files(), NIXL, None),
                (9310, decode, web(), NIXL, None),
                (9313, decode, fetching_files(NO_VISION_ENCODER), NIXL, None),
            ],
        ),
        (
            "the stripped decode's prefill returns no media identity",
            unread(),
            vec![
                (9301, prefill, files(), None, None),
                (9310, decode, web(), NIXL, None),
                (9312, decode, NO_VISION_ENCODER.to_vec(), NIXL, None),
            ],
        ),
        (
            "nor does it for a stripped decode that fetches it",
            unread(),
            vec![
                (9301, prefill, files(), None, None),
                (9310, decode, web(), None, None),
                (9313, decode, fetching_files(NO_VISION_ENCODER), None, None),
            ],
        ),
        (
            "the pair that fetches it runs another pipeline",
            by_the_gateways,
            vec![
                (9300, prefill, gateways(), NIXL, None),
                (9310, decode, gateways(), NIXL, None),
                (9301, prefill, files(), NIXL, None),
                (9311, decode, files(), NIXL, None),
            ],
        ),
    ];
    for (name, ask, workers) in cases {
        let registry = refs_pool("test-model", &workers);
        assert_eq!(answered(&registry, &ask).await, scheme_refused(), "{name}");
        for (port, ..) in &workers {
            let url = format!("grpc://127.0.0.1:{port}");
            let worker = registry.get_by_url(&url).expect("registered");
            worker.set_status(WorkerStatus::NotReady);
        }
        let answer = answered(&registry, &ask).await;
        assert_eq!(answer, scheme_refused(), "{name}, all of them down");
    }
}

#[tokio::test]
async fn a_pair_that_fetches_the_url_and_fails_another_demand_is_refused_by_that_demand() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let web = || with_refs(VISION_ENCODER);
    let files = || fetching_files(VISION_ENCODER);
    let salted = |mut labels: Labels| {
        labels.push((CACHE_PARTITION_FIELDS_LABEL, "cache_salt"));
        labels
    };
    let long = |reads_grids| Ask {
        prompt_tokens: 1000,
        reads_grids,
        ..ASKS_FOR_A_FILE
    };
    let of_a_tenant = Ask {
        cache_salt: Some("tenant-a"),
        ..ASKS_FOR_A_FILE
    };
    let cases: [(&str, &str, Ask, Pool<'_>); 3] = [
        (
            "too narrow",
            "context_length_exceeded",
            long(true),
            vec![
                (9300, prefill, web(), NIXL, Some(4096)),
                (9310, decode, web(), NIXL, Some(4096)),
                (9301, prefill, files(), NIXL, Some(64)),
                (9311, decode, files(), NIXL, Some(64)),
            ],
        ),
        (
            "its stripped decode is too narrow",
            "context_length_exceeded",
            long(false),
            vec![
                (9301, prefill, files(), NIXL, Some(4096)),
                (9310, decode, web(), NIXL, Some(4096)),
                (9312, decode, NO_VISION_ENCODER.to_vec(), NIXL, Some(64)),
            ],
        ),
        (
            "drops the cache salt",
            "cache_partition_not_supported",
            of_a_tenant,
            vec![
                (9300, prefill, salted(web()), NIXL, None),
                (9310, decode, salted(web()), NIXL, None),
                (9301, prefill, files(), NIXL, None),
                (9311, decode, files(), NIXL, None),
            ],
        ),
    ];
    for (name, code, ask, workers) in cases {
        let registry = refs_pool("test-model", &workers);
        let expected = Err((StatusCode::BAD_REQUEST, code.to_owned()));
        assert_eq!(answered(&registry, &ask).await, expected, "{name}");
    }

    let moriio = Some(MORIIO_CONNECTOR);
    let registry = refs_pool(
        "test-model",
        &[
            (9300, prefill, web(), NIXL, None),
            (9310, decode, web(), NIXL, None),
            (9302, prefill, files(), moriio, None),
            (9314, decode, files(), moriio, None),
        ],
    );
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let mut ctx = request(&registry, &ASKS_FOR_A_FILE);
    let picked = stage.execute(&mut ctx).await;
    assert!(picked.is_ok(), "the dispatch refuses it, not the pick");
    let workers = ctx.state.workers.expect("a pair is selected");
    assert_eq!(pair_of(Some(&workers)), pair_at(9302, 9314));
    let ExecutionPlan::Single(ProtoRequest::Generate(sent)) = retained_plan(&[1, 2, 3]) else {
        panic!("one request");
    };
    let refusal = SequentialPlan::refuses(&sent, &workers, true).expect_err("no transfer");
    assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
}

#[tokio::test]
async fn a_pool_with_no_pair_that_reads_the_media_is_refused_for_good() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let web = || with_refs(VISION_ENCODER);
    let blind = || with_refs(NO_VISION_ENCODER);
    let cases: [(&str, &str, Pool<'_>); 3] = [
        (
            "one prefill has no encoder, the other takes no references",
            "multimodal_not_supported",
            vec![
                (9300, prefill, blind(), NIXL, None),
                (9301, prefill, VISION_ENCODER.to_vec(), NIXL, None),
                (9310, decode, web(), NIXL, None),
            ],
        ),
        (
            "no decode has the encoder that the grids need",
            "media_ref_scheme_not_accepted",
            vec![
                (9300, prefill, web(), NIXL, None),
                (9310, decode, blind(), NIXL, None),
                (9311, decode, blind(), NIXL, None),
            ],
        ),
        (
            "and the prefill that fetches it has none either",
            "media_ref_scheme_not_accepted",
            vec![
                (9300, prefill, web(), NIXL, None),
                (9301, prefill, fetching_files(NO_VISION_ENCODER), NIXL, None),
                (9310, decode, blind(), NIXL, None),
            ],
        ),
    ];
    for (name, code, workers) in cases {
        let registry = refs_pool("test-model", &workers);
        let refused = vec![Err((StatusCode::BAD_REQUEST, code.to_owned()))];
        for engine in [false, true] {
            let stage = stage_of(&registry, ["round_robin"; 2], engine);
            let answers = placed_and_retried(&registry, &stage, None).await;
            assert_eq!(answers, refused, "engine {engine}: {name}");
        }
    }
}

#[tokio::test]
async fn a_decode_without_an_encoder_reads_the_media_only_where_its_pair_hands_the_identity_over() {
    let unread = Ask {
        reads_grids: false,
        ..ASKS_FOR_A_FILE
    };
    let moriio = Some(MORIIO_CONNECTOR);
    // The pairing mode that is off pairs a MoRI-IO decode with a NIXL prefill.
    for (runtime, connector, mode) in [
        (RuntimeType::Sglang, NIXL, PdPairingMode::Lenient),
        (RuntimeType::Vllm, moriio, PdPairingMode::Off),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        for (port, role, vision, schemes, connector) in [
            (9301, WorkerType::Prefill, "true", "https,file", NIXL),
            (9310, WorkerType::Decode, "true", "https", NIXL),
            (9313, WorkerType::Decode, "false", "https,file", connector),
        ] {
            let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new("test-model"))
                .worker_type(role)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .kv_connector(connector.expect("stated"))
                .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                .label("mm_media_ref_schemes", schemes)
                .label("supports_vision", vision)
                .health_config(no_health_check());
            registry.register(Arc::new(worker.build())).unwrap();
        }
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(mode);
        let mode = WorkerSelectionMode::PrefillDecode;
        let stage =
            WorkerSelectionStage::new(Arc::clone(&registry), Arc::new(policies), mode, None);
        for _ in 0..4 {
            let mut ctx = request(&registry, &unread);
            let answer = stage.execute(&mut ctx).await;
            let answer = vec![read(answer, ctx.state.workers.as_ref())];
            assert_eq!(answer, no_pair_fetches(), "{runtime:?}");
        }
    }
}

/// The request behind its first placement, whatever that answered.
async fn retried(stage: &WorkerSelectionStage, mut first: RequestContext) -> DispatchContext {
    drop(stage.execute(&mut first).await);
    let mut ctx = dispatch_ctx(
        "test-model",
        WireConstraint {
            requires_media_refs: true,
            ..grpc_wire(RuntimeType::Vllm)
        },
    );
    ctx.headers = first.input.headers;
    ctx.routing = first.state.routing_snapshot.expect("the first placement's");
    ctx
}

fn stage_of(
    registry: &Arc<WorkerRegistry>,
    [prefill, decode]: [&str; 2],
    engine: bool,
) -> WorkerSelectionStage {
    let config = |name: &str| match name {
        "round_robin" => PolicyConfig::RoundRobin,
        _ => PolicyConfig::ConsistentHashing,
    };
    let policies = if engine {
        let own_key = RoutingKeyOverrideConfig::default();
        let policies = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, own_key);
        let document = PolicySpec::pair_presets(prefill, decode).expect("a pair of presets");
        engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
        policies
    } else {
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(PolicyFactory::create_from_config(&config(prefill)));
        policies.set_decode_policy(PolicyFactory::create_from_config(&config(decode)));
        policies
    };
    let mode = WorkerSelectionMode::PrefillDecode;
    WorkerSelectionStage::new(Arc::clone(registry), Arc::new(policies), mode, None)
}

fn numbered(registry: &Arc<WorkerRegistry>, number: Option<&str>) -> RequestContext {
    let mut ctx = request(registry, &ASKS_FOR_A_FILE);
    ctx.input.headers = number.map(|number| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", number.parse().expect("a value"));
        headers
    });
    ctx
}

const RING: &str = "consistent_hashing";

type Answer = Result<(String, String), (StatusCode, String)>;

fn read(answer: Result<(), Response>, workers: Option<&WorkerSelection>) -> Answer {
    answer.map(|()| pair_of(workers)).map_err(|refusal| {
        let code = error::extract_error_code_from_response(&refusal);
        (refusal.status(), code.to_owned())
    })
}

/// What four first placements and four retries of a request with the number are answered.
async fn placed_and_retried(
    registry: &Arc<WorkerRegistry>,
    stage: &WorkerSelectionStage,
    number: Option<&str>,
) -> Vec<Answer> {
    let mut answers = Vec::new();
    for _ in 0..4 {
        let mut ctx = numbered(registry, number);
        let answer = stage.execute(&mut ctx).await;
        answers.push(read(answer, ctx.state.workers.as_ref()));
        let mut ctx = retried(stage, numbered(registry, number)).await;
        let answer = stage.reselect(&mut ctx, &retained_plan(&[1, 2, 3])).await;
        answers.push(read(answer, ctx.workers.as_ref()));
    }
    answers.sort();
    answers.dedup();
    answers
}

fn no_pair_fetches() -> Vec<Answer> {
    vec![scheme_refused().map(|_| Default::default())]
}

#[tokio::test]
async fn a_number_binds_the_side_that_reads_it_and_the_other_side_fetches_the_url() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let versioned = |mut labels: Labels, version| {
        labels.push(("version", version));
        labels
    };
    let (web, files) = (with_refs(VISION_ENCODER), fetching_files(VISION_ENCODER));
    let alike = vec![
        (9300, prefill, web.clone(), NIXL, None),
        (9301, prefill, files.clone(), NIXL, None),
        (9310, decode, web.clone(), NIXL, None),
        (9311, decode, files.clone(), NIXL, None),
    ];
    // A version keeps two prefills apart in the pair index and changes nobody's decodes.
    let mut upgrading = alike.clone();
    upgrading[0].2 = versioned(web.clone(), "1");
    upgrading[1].2 = versioned(files, "2");
    // One list of decodes, and it is not the whole pool.
    let mut beside_another = alike.clone();
    beside_another.push((9319, decode, web, Some(MOONCAKE_CONNECTOR), None));
    for (pool, workers) in [
        ("alike", alike),
        ("upgrading", upgrading),
        ("beside another", beside_another),
    ] {
        let registry = refs_pool("test-model", &workers);
        let listed = registry.get_routing_pool("test-model", RoutingPool::GrpcPrefill);
        let listed: Vec<_> = listed.iter().map(|w| w.url().to_owned()).collect();
        let prefills = [9300, 9301].map(|port| format!("grpc://127.0.0.1:{port}"));
        assert_eq!(listed, prefills, "{pool}");
        for (engine, sides) in [false, true].into_iter().flat_map(|engine| {
            let turns = "round_robin";
            [[RING, RING], [RING, turns], [turns, RING]].map(|sides| (engine, sides))
        }) {
            let stage = stage_of(&registry, sides, engine);
            for (number, expected) in [
                (None, vec![Ok(pair_at(9301, 9311))]),
                (Some("0"), no_pair_fetches()),
                (Some("1"), vec![Ok(pair_at(9301, 9311))]),
            ] {
                let answers = placed_and_retried(&registry, &stage, number).await;
                let case = format!("{pool}, engine {engine}, {sides:?}, {number:?}");
                assert_eq!(answers, expected, "{case}");
            }
        }
    }
}

#[tokio::test]
async fn a_prefill_with_no_decode_that_fetches_the_url_keeps_its_number() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let mooncake = Some(MOONCAKE_CONNECTOR);
    let registry = refs_pool(
        "test-model",
        &[
            (9300, prefill, fetching_files(VISION_ENCODER), NIXL, None),
            (
                9301,
                prefill,
                fetching_files(VISION_ENCODER),
                mooncake,
                None,
            ),
            (9310, decode, with_refs(VISION_ENCODER), NIXL, None),
            (9311, decode, fetching_files(VISION_ENCODER), mooncake, None),
        ],
    );
    for engine in [false, true] {
        let stage = stage_of(&registry, [RING, "round_robin"], engine);
        for (number, expected) in [
            (None, vec![Ok(pair_at(9301, 9311))]),
            (Some("0"), no_pair_fetches()),
            (Some("1"), vec![Ok(pair_at(9301, 9311))]),
        ] {
            let answers = placed_and_retried(&registry, &stage, number).await;
            assert_eq!(answers, expected, "engine {engine}, {number:?}");
        }
    }
}

#[test]
fn a_walk_over_the_pairs_asks_no_worker_twice() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let web = || with_refs(VISION_ENCODER);
    let mut workers = Vec::new();
    // Two lists in turn: neither may be walked again behind the other.
    for at in 0..8 {
        let connector = [NIXL, Some("SharedStorageConnector")][usize::from(at % 2)];
        workers.push((9320 + at, prefill, web(), connector, None));
        workers.push((9330 + at, decode, web(), connector, None));
    }
    let registry = refs_pool("test-model", &workers);
    let snapshot = registry.get_routing_snapshot("test-model");
    let pairs = snapshot.pd_pairs(PdWire::Grpc, PdPairingMode::Lenient);
    let asked = std::cell::RefCell::new(Vec::new());
    let no_decode = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker.url().to_owned());
        *worker.worker_type() == prefill
    };
    assert!(!pair_admitted_by(&pairs, None, &no_decode));
    let asked = asked.into_inner();
    let apart: std::collections::BTreeSet<_> = asked.iter().collect();
    assert_eq!(apart.len(), asked.len(), "{asked:?}");
    let decodes = asked.iter().filter(|url| url.contains(":933"));
    assert_eq!(decodes.count(), 8, "every decode of either list");
}

#[test]
fn a_pick_among_many_asks_each_worker_a_few_times_where_one_decode_fetches_the_url() {
    const SIDE: u16 = 48;
    let versioned = |mut labels: Labels, at: u16| {
        labels.push(("version", ["1", "2"][usize::from(at % 2)]));
        labels
    };
    let mut workers = Vec::new();
    for at in 0..SIDE {
        let files = fetching_files(VISION_ENCODER);
        let decode = if at + 1 == SIDE {
            files.clone()
        } else {
            with_refs(VISION_ENCODER)
        };
        workers.push((
            9400 + at,
            WorkerType::Prefill,
            versioned(files, at),
            NIXL,
            None,
        ));
        workers.push((9500 + at, WorkerType::Decode, decode, NIXL, None));
    }
    let schemes = ["file".to_owned()];
    let demand = PairDemands {
        schemes: &schemes,
        ..PairDemands::new(true, true).with_media_refs(true, PipelinePin::Any, false)
    };
    for engine in [false, true] {
        for down in [false, true] {
            let registry = refs_pool("test-model", &workers);
            let last = format!("grpc://127.0.0.1:{}", 9500 + SIDE - 1);
            if down {
                let last = registry.get_by_url(&last).expect("registered");
                last.set_status(WorkerStatus::NotReady);
            }
            let stage = stage_of(&registry, ["round_robin"; 2], engine);
            let asked = AtomicUsize::new(0);
            let counting = |_: &dyn Worker| {
                asked.fetch_add(1, Ordering::Relaxed);
                true
            };
            let inputs = PlacementInputs {
                candidate_filter: Some(&counting),
                ..PlacementInputs::default()
            };
            let picked = stage.select_pd_pair("test-model", inputs, None, None, demand);
            let asked = asked.into_inner();
            let case = format!("engine {engine}, down {down}: {asked} asks");
            let decode = picked.ok().map(|(_, decode, _)| decode.url().to_owned());
            assert_eq!(decode, (!down).then_some(last), "{case}");
            assert!(asked <= 16 * usize::from(SIDE), "{case}");
        }
    }
}

#[tokio::test]
async fn a_number_that_no_policy_reads_leaves_the_schemes_in_the_pick() {
    let registry = half_fetch_files("test-model");
    // The document names the target header, as under a ring, and neither of its profiles is one.
    let ring = PolicySpec::pair_presets(RING, RING).expect("a pair of presets");
    let mut unread = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    unread.view.routing_key = ring.view.routing_key;
    let unread = AppliedSpec::validate(&unread).expect("valid");
    assert!(unread.names_target());
    let policies = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, Default::default());
    engine_on(&policies, unread);
    let mode = WorkerSelectionMode::PrefillDecode;
    let unread = WorkerSelectionStage::new(Arc::clone(&registry), Arc::new(policies), mode, None);
    let stages = [
        stage_of(&registry, ["round_robin"; 2], false),
        stage_of(&registry, ["round_robin"; 2], true),
        unread,
    ];
    for (at, stage) in stages.iter().enumerate() {
        let answers = placed_and_retried(&registry, stage, Some("0")).await;
        assert_eq!(answers, [Ok(pair_at(9301, 9311))], "stage {at}");
    }
}

#[tokio::test]
async fn a_retry_is_refused_where_the_pair_that_fetches_the_url_has_left() {
    for engine in [false, true] {
        for gone in ["grpc://127.0.0.1:9301", "grpc://127.0.0.1:9311"] {
            let registry = half_fetch_files("test-model");
            let stage = stage_of(&registry, ["round_robin"; 2], engine);
            let mut ctx = retried(&stage, request(&registry, &ASKS_FOR_A_FILE)).await;
            registry.remove_by_url(gone).expect("registered");
            // The retained request is one runtime's: a pair of another that fetches it is no help.
            for (port, role) in [(9302, WorkerType::Prefill), (9312, WorkerType::Decode)] {
                let other = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new("test-model"))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                    .label("mm_media_ref_schemes", "file")
                    .health_config(no_health_check());
                registry.register(Arc::new(other.build())).unwrap();
            }
            let answer = stage.reselect(&mut ctx, &retained_plan(&[1, 2, 3])).await;
            let answer = vec![read(answer, ctx.workers.as_ref())];
            assert_eq!(answer, no_pair_fetches(), "engine {engine}, {gone} left");
        }
    }
}

#[tokio::test]
async fn only_a_prefill_decode_request_keeps_its_schemes_for_a_retry() {
    let registry = half_fetch_files("test-model");
    for (mode, kept) in [
        (WorkerSelectionMode::PrefillDecode, &["file"][..]),
        (WorkerSelectionMode::EncodePrefillDecode, &[]),
        (WorkerSelectionMode::Regular, &[]),
    ] {
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let stage = WorkerSelectionStage::new(Arc::clone(&registry), policies, mode, None);
        let mut ctx = request(&registry, &ASKS_FOR_A_FILE);
        drop(stage.execute(&mut ctx).await);
        let routing = ctx.state.routing_snapshot.expect("the routing inputs");
        assert_eq!(routing.ref_schemes, kept, "{mode:?}");
    }
}

/// Where the engine's second pick moves a request with a file URL behind its prefill.
#[expect(
    clippy::disallowed_methods,
    reason = "test listener task; it ends with the test's runtime"
)]
async fn moved_to(first: &Labels, second: &Labels, reads_grids: bool) -> Option<u16> {
    use crate::routers::{common::placement::tests::hearing_pairs_on, grpc::client::GrpcClient};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            held.push(socket);
        }
    });
    let client = GrpcClient::connect(&format!("grpc://127.0.0.1:{port}"), "vllm")
        .await
        .expect("a client");
    let registry = Arc::new(WorkerRegistry::new());
    let files = fetching_files(VISION_ENCODER);
    for (port, role, labels, client) in [
        (9350, WorkerType::Prefill, &files, None),
        (9360, WorkerType::Decode, first, None),
        (port, WorkerType::Decode, second, Some(client)),
    ] {
        let mut worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .model(ModelCard::new("test-model"))
            .worker_type(role)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector(NIXL_CONNECTOR)
            .health_config(no_health_check());
        for (key, value) in labels {
            worker = worker.label(*key, *value);
        }
        if let Some(client) = client {
            worker = worker.engine_connection(BackendClient::Grpc(client));
        }
        registry.register(Arc::new(worker.build())).unwrap();
    }
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    hearing_pairs_on(&policies, true);
    let mode = WorkerSelectionMode::PrefillDecode;
    let stage = WorkerSelectionStage::new(Arc::clone(&registry), Arc::new(policies), mode, None);
    let held = |url: &str| registry.get_by_url(url).expect("registered");
    let (one, other) = ("grpc://127.0.0.1:9360", format!("grpc://127.0.0.1:{port}"));
    held(&other).set_status(WorkerStatus::NotReady);
    let (prefill, decode, _) = stage
        .placed_pd_pair(
            "test-model",
            PlacementInputs::default(),
            None,
            None,
            PairDemands::default(),
            placement::Stated::nothing,
        )
        .expect("a pair");
    assert_eq!(decode.url(), one);
    drop(prefill.guard(None));
    let ahead = decode.ahead(Some("key"));
    held(one).set_status(WorkerStatus::NotReady);
    held(&other).set_status(WorkerStatus::Ready);

    let wire = WireConstraint {
        requires_media_refs: true,
        ..grpc_wire(RuntimeType::Vllm)
    };
    let mut routing = dispatch_ctx("test-model", wire).routing;
    routing.language_model_reads_grids = reads_grids;
    routing.ref_schemes = vec!["file".to_owned()];
    let request = RequestAgain {
        model_id: "test-model",
        routing: &routing,
        headers: None,
        tokens: &[1, 2, 3],
        prefill_prompt_tokens: 0,
        wire,
        tried: &[],
        ledger: &AttemptLedger::default(),
        claimed: false,
    };
    let (moved, guard) = stage.decode_again(&request, &decode, ahead);
    drop(guard);
    let moved = moved?.decode.url().to_owned();
    assert_eq!(moved, other);
    Some(port)
}

#[tokio::test]
async fn a_decode_is_moved_only_to_one_that_fetches_the_url_it_is_sent() {
    let (files, web) = (fetching_files(VISION_ENCODER), with_refs(VISION_ENCODER));
    let to_files = moved_to(&files, &files, true).await;
    assert!(to_files.is_some(), "a decode that fetches it takes it");
    let to_web = moved_to(&files, &web, true).await;
    assert_eq!(to_web, None, "the first decode stands");

    let stripped = with_refs(NO_VISION_ENCODER);
    let unsent = moved_to(&stripped, &stripped, false).await;
    assert!(unsent.is_some(), "a stripped decode is sent no URL");
}

#[tokio::test]
async fn a_retry_stays_on_the_pairs_that_fetch_the_url() {
    let registry = half_fetch_files("test-model");
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let mut ctx = retried(&stage, request(&registry, &ASKS_FOR_A_FILE)).await;
    for turn in 0..6 {
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .expect("a pair that fetches it is free");
        let pair = pair_of(ctx.workers.as_ref());
        assert_eq!(pair, pair_at(9301, 9311), "turn {turn}");
        ctx.pd_prefill_guard = None;
    }
}
