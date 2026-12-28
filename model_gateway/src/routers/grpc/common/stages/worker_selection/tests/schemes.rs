use openai_protocol::worker::WorkerStatus;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    identity::basic::{MOONCAKE_CONNECTOR, MORIIO_CONNECTOR},
    labels::CACHE_PARTITION_FIELDS_LABEL,
    settings::PdPairingMode,
};

use super::*;
use crate::{
    config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::engine_on,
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

#[tokio::test]
async fn a_url_no_pair_can_serve_keeps_the_refusal_of_its_scheme() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let web = || with_refs(VISION_ENCODER);
    let files = || fetching_files(VISION_ENCODER);
    let salted = |mut labels: Labels| {
        labels.push((CACHE_PARTITION_FIELDS_LABEL, "cache_salt"));
        labels
    };
    let gateways = || {
        let mut labels = VISION_ENCODER.to_vec();
        labels.extend([
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
        ]);
        labels
    };
    let moriio = Some(MORIIO_CONNECTOR);
    let long = Ask {
        prompt_tokens: 1000,
        ..ASKS_FOR_A_FILE
    };
    let unread = |prompt_tokens| Ask {
        prompt_tokens,
        reads_grids: false,
        ..ASKS_FOR_A_FILE
    };
    let of_a_tenant = Ask {
        cache_salt: Some("tenant-a"),
        ..ASKS_FOR_A_FILE
    };
    let by_the_gateways = Ask {
        pipeline: PipelinePin::Only,
        ..ASKS_FOR_A_FILE
    };
    let cases: [(&str, Ask, Vec<PoolWorker<'_>>); 10] = [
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
            "the pair that fetches it is too narrow",
            long,
            vec![
                (9300, prefill, web(), NIXL, Some(4096)),
                (9310, decode, web(), NIXL, Some(4096)),
                (9301, prefill, files(), NIXL, Some(64)),
                (9311, decode, files(), NIXL, Some(64)),
            ],
        ),
        (
            "the stripped decode beside it is too narrow",
            unread(1000),
            vec![
                (9301, prefill, files(), NIXL, Some(4096)),
                (9310, decode, web(), NIXL, Some(4096)),
                (9312, decode, NO_VISION_ENCODER.to_vec(), NIXL, Some(64)),
            ],
        ),
        (
            "the stripped decode's prefill returns no media identity",
            unread(3),
            vec![
                (9301, prefill, files(), None, None),
                (9310, decode, web(), NIXL, None),
                (9312, decode, NO_VISION_ENCODER.to_vec(), NIXL, None),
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
            "the pair that fetches it has no PD transfer over gRPC",
            ASKS_FOR_A_FILE,
            vec![
                (9300, prefill, web(), NIXL, None),
                (9310, decode, web(), NIXL, None),
                (9302, prefill, files(), moriio, None),
                (9314, decode, files(), moriio, None),
            ],
        ),
        (
            "the pair that fetches it drops the cache salt",
            of_a_tenant,
            vec![
                (9300, prefill, salted(web()), NIXL, None),
                (9310, decode, salted(web()), NIXL, None),
                (9301, prefill, files(), NIXL, None),
                (9311, decode, files(), NIXL, None),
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

#[tokio::test]
async fn a_worker_named_by_its_number_is_counted_among_those_that_do_not_fetch_the_url() {
    const RING: &str = "consistent_hashing";
    let registry = half_fetch_files("test-model");
    for (pool, urls) in [
        (RoutingPool::GrpcPrefill, [9300, 9301]),
        (RoutingPool::GrpcDecode, [9310, 9311]),
    ] {
        let pool = registry.get_routing_pool("test-model", pool);
        let listed: Vec<_> = pool.iter().map(|w| w.url().to_owned()).collect();
        assert_eq!(listed, urls.map(|port| format!("grpc://127.0.0.1:{port}")));
    }
    let refused = || scheme_refused().map(|_| (String::new(), String::new()));
    for engine in [false, true] {
        for sides in [[RING, RING], [RING, "round_robin"], ["round_robin", RING]] {
            let both = sides == [RING, RING];
            let stage = stage_of(&registry, sides, engine);
            for (number, first, again) in [
                (None, Ok(pair_at(9301, 9311)), pair_at(9301, 9311)),
                (Some("0"), refused(), pair_at(9300, 9310)),
                (Some("1"), Ok(pair_at(9301, 9311)), pair_at(9301, 9311)),
            ] {
                // One side's number leaves the other side to its policy, which reads no scheme.
                if number == Some("1") && !both {
                    continue;
                }
                let case = format!("engine {engine}, {sides:?}, {number:?}");
                let mut ctx = numbered(&registry, number);
                let answer = stage.execute(&mut ctx).await;
                let answer = answer.map(|()| pair_of(ctx.state.workers.as_ref()));
                let answer = answer.map_err(|refusal| {
                    let code = error::extract_error_code_from_response(&refusal);
                    (refusal.status(), code.to_owned())
                });
                assert_eq!(answer, first, "{case}");
                let mut ctx = retried(&stage, numbered(&registry, number)).await;
                let plan = retained_plan(&[1, 2, 3]);
                let retry = stage.reselect(&mut ctx, &plan).await;
                assert!(retry.is_ok(), "{case}: a retry finds the worker it names");
                if number.is_none() || both {
                    assert_eq!(pair_of(ctx.workers.as_ref()), again, "{case}: a retry");
                }
            }
        }
    }
}

#[test]
fn a_walk_over_the_pairs_asks_each_worker_once() {
    let (prefill, decode) = (WorkerType::Prefill, WorkerType::Decode);
    let web = || with_refs(VISION_ENCODER);
    let mooncake = Some(MOONCAKE_CONNECTOR);
    let mut workers = Vec::new();
    // Two lists in turn: neither may be walked again behind the other.
    for at in 0..8 {
        let connector = [NIXL, Some("SharedStorageConnector")][usize::from(at % 2)];
        workers.push((9320 + at, prefill, web(), connector, None));
        workers.push((9330 + at, decode, web(), connector, None));
    }
    workers.push((9340, prefill, web(), mooncake, None));
    workers.push((9341, decode, fetching_files(VISION_ENCODER), mooncake, None));
    let registry = refs_pool("test-model", &workers);
    let snapshot = registry.get_routing_snapshot("test-model");
    let pairs = snapshot.pd_pairs(PdWire::Grpc, PdPairingMode::Lenient);
    let asked = std::cell::Cell::new(0);
    let files = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        *worker.worker_type() == prefill || multimodal::takes_schemes(worker, &["file"])
    };
    assert!(pair_admitted_by(&pairs, None, &files), "the last list fits");
    assert_eq!(asked.get(), workers.len(), "each worker is asked once");
}

#[tokio::test]
async fn a_number_that_no_policy_reads_leaves_the_schemes_in_the_pick() {
    let registry = half_fetch_files("test-model");
    for engine in [false, true] {
        let stage = stage_of(&registry, ["round_robin"; 2], engine);
        for turn in 0..4 {
            let mut ctx = numbered(&registry, Some("0"));
            let answer = stage.execute(&mut ctx).await;
            assert!(answer.is_ok(), "engine {engine}, turn {turn}");
            let pair = pair_of(ctx.state.workers.as_ref());
            assert_eq!(pair, pair_at(9301, 9311), "engine {engine}, turn {turn}");
        }
    }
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
