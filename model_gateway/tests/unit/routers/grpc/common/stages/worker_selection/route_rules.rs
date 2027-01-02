use std::{
    any::Any,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

use smg_grand_central::engine::take_decode_place_searches;
use smg_worker::{
    connection::engine::EngineConnection,
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{basic::WorkerMetadata, error::WorkerResult},
    model_card::ModelCard,
    pd::pairing::PdPairing,
    runtime::{StallReason, WorkerRuntime},
    test_support::no_health_check,
};

use super::{
    super::tests::{refs_plan, windowed_worker_on},
    *,
};
use crate::{
    config::types::{PolicyConfig, RoutingKeyOverrideConfig},
    routers::common::placement::tests::engine_on,
};

fn decisions(page: &str) -> u64 {
    counted_in(
        page,
        "smg_grand_central_decide_seconds_count{",
        &["outcome=\"decision\""],
    )
}

fn prefill_not_held(page: &str) -> u64 {
    counted_in(
        page,
        "smg_grand_central_decide_busy_total{",
        &["reason=\"decode_prefill_not_held\""],
    )
}

async fn ask_decode_unleased(
    served: &Served,
    stage: &WorkerSelectionStage,
    request: &RequestAgain<'_>,
    workers: &WorkerSelection,
    row: WorkerId,
) {
    let asking = asking(stage);
    let chosen = chosen_decode(workers);
    let mut guards = LoadGuards::behind_prefill(workers, None, 1);
    let ask = placement::controller_answers_within(WITHIN, async {
        loop {
            let before = served.page().await;
            let wait = stage.ask_decode(&asking, request, chosen);
            let asked = wait.expect("the decode is due after prefill").await;
            assert_eq!(served.counted_on(row), 0);
            guards.map_decode(|ahead| {
                let (moved, guard) = stage.decode_placed(&asking, request, chosen, ahead, asked);
                assert!(moved.is_none());
                guard
            });
            let after = served.page().await;
            let answered = decisions(&after) - decisions(&before);
            // The prefill's `Dispatched` frame can reach the controller after this ask; placing
            // the `Busy` answer above frees the decode's turn for the next ask.
            if answered == 0 && prefill_not_held(&after) > prefill_not_held(&before) {
                tokio::time::sleep(Duration::from_millis(5)).await;
                continue;
            }
            assert_eq!(answered, 1, "the controller answered");
            break;
        }
    });
    tokio::time::timeout(WITHIN, ask)
        .await
        .expect("the controller heard the prefill send and answered");
}

fn refusals(page: &str, name: &str) -> u64 {
    counted_in(
        page,
        "smg_policy_sheds_total{",
        &[&format!("name=\"{name}\"")],
    )
}

/// Each `ask` must count its placement's send ([`count_sent`]) so a late local placement moves the
/// local counter.
pub(super) async fn refused_once<
    T,
    E: std::fmt::Debug + PartialEq,
    F: Future<Output = Result<T, E>>,
>(
    served: &Served,
    app: &AppContext,
    name: &str,
    expected: &E,
    ask: impl Fn() -> F,
) {
    let local = || {
        let mut page = String::new();
        let engine = app.policy_registry.engine().expect("the gateway's engine");
        engine.render_series(&mut page);
        [
            counted_in(&page, "smg_policy_sheds_total{", &[]),
            counted_in(&page, "smg_policy_placed_without_controller_total{", &[]),
        ]
    };
    let mut observed = (0, 0, false);
    for _ in 0..32 {
        let before = served.page().await;
        let own = local();
        let answer = ask().await;
        let after = served.page().await;
        observed = (
            decisions(&after) - decisions(&before),
            refusals(&after, name) - refusals(&before, name),
            local() == own,
        );
        // A missed deadline hands the request to the gateway's own decision.
        if !observed.2 {
            continue;
        }
        assert_eq!(answer.err().as_ref(), Some(expected));
        if observed == (1, 1, true) {
            break;
        }
    }
    assert_eq!(
        observed,
        (1, 1, true),
        "one controller refusal under {name} and no local decision"
    );
}

async fn placed_by_controller(stage: &WorkerSelectionStage, request: impl Fn() -> RequestContext) {
    for _ in 0..32 {
        if turned(stage, request()).await.expect("an eligible worker") {
            return;
        }
    }
    panic!("no request was placed by the controller");
}

#[tokio::test]
async fn the_controller_requires_the_worker_to_advertise_each_cache_field() {
    let spec = PolicySpec::preset("round_robin").expect("a stock preset");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let key_only = grpc_worker(
        "grpc://127.0.0.1:8495",
        MODEL,
        RuntimeType::Sglang,
        &[("cache_partition_fields", "extra_key")],
    );
    let salt_only = grpc_worker(
        "grpc://127.0.0.1:8496",
        MODEL,
        RuntimeType::Sglang,
        &[("cache_partition_fields", "cache_salt")],
    );
    served.tell(key_only.as_ref());
    served.tell(salt_only.as_ref());
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 2, mode).await;
    let request = |salt, key| {
        let body = serde_json::json!({
            "model": MODEL, "text": "Hello", "cache_salt": salt, "extra_key": key
        });
        let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), None, body);
        MODEL.clone_into(&mut ctx.input.model_id);
        ctx
    };
    placed_by_controller(&stage, || request("", "key")).await;
    placed_by_controller(&stage, || request("salt", "")).await;
    let expected = (
        StatusCode::BAD_REQUEST,
        "cache_partition_not_supported".to_owned(),
    );
    refused_once(&served, &app, "cache-partition", &expected, || {
        turned(&stage, request("salt", "key"))
    })
    .await;
    served.stopped().await;
    until("the session's end", || !stands(&app)).await;
    assert_eq!(turned(&stage, request("salt", "key")).await, Err(expected));
    assert_eq!(turned(&stage, request("", "key")).await, Ok(false));
    assert_eq!(turned(&stage, request("salt", "")).await, Ok(false));
}

#[tokio::test]
async fn a_later_decode_that_lost_the_cache_field_gets_no_lease() {
    let served = served_under(picking_the_decode_later()).await;
    let worker = |url, role, labels: &[(&str, &str)]| {
        windowed_worker_on(url, MODEL, role, labels, Some("NixlConnector"), None)
    };
    let salt = &[("cache_partition_fields", "cache_salt")];
    let prefill = worker("grpc://127.0.0.1:8497", WorkerType::Prefill, salt);
    let decode = |labels| worker("grpc://127.0.0.1:8498", WorkerType::Decode, labels);
    served.tell(prefill.as_ref());
    let row = served.tell(decode(salt).as_ref());
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 2).await;
    let mut routing = routing_of("partitioned");
    routing.cache_partition = CachePartitionDemand::of(&CachePartition {
        cache_salt: Some("salt"),
        ..CachePartition::default()
    });
    let demand = EpdDemands {
        partition: routing.cache_partition,
        ..no_item()
    };
    let (_, held) = placement::controller_answers_within(
        WITHIN,
        the_controller_places_of(&stage, &[], demand, None),
    )
    .await;
    let (workers, ahead) = turn_of(held);
    let _sent = ahead.sent();
    assert_eq!(served.tell(decode(&[]).as_ref()), row);

    let ledger = AttemptLedger::default();
    let request = request_again(&routing, &ledger, wire_of(&workers));
    ask_decode_unleased(&served, &stage, &request, &workers, row).await;
    served.stopped().await;
}

#[tokio::test]
async fn a_later_decode_too_narrow_for_the_request_gets_no_lease() {
    let pair = ContextRequirements::of_demand(6, false, None);
    let encode = ContextRequirements::default();
    for (bounds, tokens, prefill_prompt_tokens) in [
        (pair, &[1; 3][..], 0),
        (encode, &[1; 6][..], 0),
        (encode, &[1; 3][..], 6),
    ] {
        a_later_decode_too_narrow_for(bounds, tokens, prefill_prompt_tokens).await;
    }
}

async fn a_later_decode_too_narrow_for(
    bounds: ContextRequirements,
    tokens: &[u32],
    prefill_prompt_tokens: u32,
) {
    let served = served_under(picking_the_decode_later()).await;
    // Only the controller's rows state a window; the cards state none.
    let worker = |url, role, labels: &[(&str, &str)], window| {
        windowed_worker_on(
            url,
            MODEL,
            role,
            labels,
            Some("NixlConnector"),
            Some(window),
        )
    };
    let salt = &[("cache_partition_fields", "cache_salt")];
    let prefill = worker("grpc://127.0.0.1:8484", WorkerType::Prefill, salt, 8);
    let first = |labels| worker("grpc://127.0.0.1:8485", WorkerType::Decode, labels, 8);
    served.tell(prefill.as_ref());
    let first_row = served.tell(first(salt).as_ref());
    let (app, stage) = encode_gateway(Some(served.address)).await;
    following_later(&app, 2).await;
    let mut routing = routing_of("windowed");
    routing.cache_partition = CachePartitionDemand::of(&CachePartition {
        cache_salt: Some("salt"),
        ..CachePartition::default()
    });
    let demand = EpdDemands {
        partition: routing.cache_partition,
        ..no_item()
    };
    let (_, held) = placement::controller_answers_within(
        WITHIN,
        the_controller_places_of(&stage, &[], demand, None),
    )
    .await;
    let (workers, ahead) = turn_of(held);
    let _sent = ahead.sent();
    assert_eq!(served.tell(first(&[]).as_ref()), first_row);
    let narrow = worker("grpc://127.0.0.1:8486", WorkerType::Decode, salt, 4);
    let narrow_row = served.tell(narrow.as_ref());
    joined(&app, 3).await;
    routing.context_requirements = bounds;

    let ledger = AttemptLedger::default();
    let request = RequestAgain {
        tokens,
        prefill_prompt_tokens,
        ..request_again(&routing, &ledger, wire_of(&workers))
    };
    ask_decode_unleased(&served, &stage, &request, &workers, narrow_row).await;
    served.stopped().await;
}

#[tokio::test]
async fn the_controller_refuses_each_route_rule_once_with_the_same_code_as_the_gateway() {
    let spec = PolicySpec::preset("round_robin").expect("a stock preset");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let worker = windowed_worker_on(
        "grpc://127.0.0.1:8491",
        MODEL,
        WorkerType::Regular,
        &[
            ("supports_vision", "false"),
            ("context_length", "3"),
            ("cache_partition_fields", "cache_salt,extra_key"),
        ],
        None,
        Some(3),
    );
    served.tell(worker.as_ref());
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;
    let request = |tokens, budget, image: bool, key| {
        let body = serde_json::json!({
            "model": MODEL, "text": "Hello", "cache_salt": "s", "extra_key": key,
            "sampling_params": {"max_new_tokens": budget}
        });
        let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), None, body);
        MODEL.clone_into(&mut ctx.input.model_id);
        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![1; tokens],
        });
        ctx.state.multimodal_intermediate = image.then(|| image_intermediate(None));
        ctx
    };
    let cases = [
        ("vision", "multimodal_not_supported", 3, 3, true, ""),
        ("context-window", "context_length_exceeded", 4, 3, false, ""),
        ("context-window", "context_length_exceeded", 3, 4, false, ""),
        (
            "cache-partition",
            "cache_partition_not_supported",
            3,
            3,
            false,
            "k",
        ),
    ];
    placed_by_controller(&stage, || request(3, 3, false, "")).await;
    for (name, code, tokens, budget, image, key) in cases {
        let ask = || turned(&stage, request(tokens, budget, image, key));
        let expected = (StatusCode::BAD_REQUEST, code.to_owned());
        refused_once(&served, &app, name, &expected, ask).await;

        let plan = retained_plan(&vec![1; tokens]);
        let retry = || async {
            let mut ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
            ctx.tried.push("grpc://127.0.0.1:8490".to_owned());
            ctx.routing.needs_vision = image;
            ctx.routing.context_requirements = ContextRequirements::of_counts(tokens, budget);
            ctx.routing.cache_partition = CachePartitionDemand::of(&CachePartition {
                cache_salt: Some("s"),
                extra_key: Some(key),
                lora_path: None,
            });
            let answer = stage.reselect(&mut ctx, &plan).await;
            if answer.is_ok() {
                let workers = ctx.workers.as_ref().expect("the stage placed it");
                count_sent(workers, ctx.pd_prefill_guard.take());
            }
            answer.map_err(|refusal| {
                let code = error::extract_error_code_from_response(&refusal);
                (refusal.status(), code.to_owned())
            })
        };
        refused_once(&served, &app, name, &expected, retry).await;
    }

    served.stopped().await;
    until("the session's end", || !stands(&app)).await;
    for (_, code, tokens, budget, image, key) in cases {
        let answer = turned(&stage, request(tokens, budget, image, key)).await;
        assert_eq!(answer, Err((StatusCode::BAD_REQUEST, code.to_owned())));
    }
    assert_eq!(turned(&stage, request(3, 3, false, "")).await, Ok(false));
}

#[tokio::test]
async fn the_controller_checks_the_pipeline_and_the_options_on_each_reference() {
    let spec = PolicySpec::preset("round_robin").expect("a stock preset");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let worker = grpc_worker(
        "grpc://127.0.0.1:8492",
        MODEL,
        RuntimeType::Vllm,
        &[
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "https"),
        ],
    );
    served.tell(worker.as_ref());
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;
    let unsupported = "multimodal_hint_unsupported_in_worker_mode";
    let pipeline = "multimodal_worker_processing_unsupported_model";
    let cases = [
        (PipelinePin::Only, false, false, "pipeline", pipeline),
        (PipelinePin::Any, true, false, "references", unsupported),
        (PipelinePin::Never, false, true, "references", unsupported),
    ];
    let request = |pin, hints, detail| {
        let mut ctx = reference_request(&app, 4);
        ctx.state.media_refs_pipeline = pin;
        ctx.state.media_refs_hints = hints;
        ctx.state.media_refs_detail = detail;
        ctx
    };
    for (pin, hints, detail, name, code) in cases {
        let expected = (StatusCode::BAD_REQUEST, code.to_owned());
        let ask = || turned(&stage, request(pin, hints, detail));
        refused_once(&served, &app, name, &expected, ask).await;
    }
    served.stopped().await;
    until("the session's end", || !stands(&app)).await;
    for (pin, hints, detail, _, code) in cases {
        let answer = turned(&stage, request(pin, hints, detail)).await;
        assert_eq!(answer, Err((StatusCode::BAD_REQUEST, code.to_owned())));
    }
}

fn reference_request(app: &AppContext, budget: u32) -> RequestContext {
    let body = serde_json::json!({
        "model": MODEL, "text": "Hello", "sampling_params": {"max_new_tokens": budget}
    });
    let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), None, body);
    MODEL.clone_into(&mut ctx.input.model_id);
    ctx.state.multimodal_refs = Some(refs_plan(false));
    ctx
}

#[tokio::test]
async fn a_prefill_can_take_the_image_and_leave_a_stripped_side_to_the_decode() {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("a pair");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let prefill = windowed_worker_on(
        "grpc://127.0.0.1:8493",
        MODEL,
        WorkerType::Prefill,
        &[
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "https"),
            ("context_length", "3"),
        ],
        Some("NixlConnector"),
        Some(3),
    );
    let decode = windowed_worker_on(
        "grpc://127.0.0.1:8494",
        MODEL,
        WorkerType::Decode,
        &[("supports_vision", "false"), ("context_length", "4")],
        Some("NixlConnector"),
        Some(4),
    );
    served.tell(prefill.as_ref());
    served.tell(decode.as_ref());
    let mode = WorkerSelectionMode::PrefillDecode;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 2, mode).await;
    placed_by_controller(&stage, || reference_request(&app, 4)).await;
    let image = |grid| {
        let mut ctx = reference_request(&app, 4);
        ctx.state.multimodal_refs = None;
        ctx.state.multimodal_intermediate = Some(image_intermediate(grid));
        ctx
    };
    for grid in [None, Some("image_grid_thw")] {
        placed_by_controller(&stage, || image(grid)).await;
    }
    let too_long = (
        StatusCode::BAD_REQUEST,
        "context_length_exceeded".to_owned(),
    );
    refused_once(&served, &app, "context-window", &too_long, || {
        turned(&stage, reference_request(&app, 5))
    })
    .await;
    let needs_refs = || {
        let mut ctx = reference_request(&app, 4);
        ctx.state.multimodal_refs = Some(refs_plan(true));
        turned(&stage, ctx)
    };
    let missing = (
        StatusCode::SERVICE_UNAVAILABLE,
        "no_media_ref_capable_worker".to_owned(),
    );
    refused_once(&served, &app, "references", &missing, needs_refs).await;

    let vision = windowed_worker_on(
        "grpc://127.0.0.1:8499",
        MODEL,
        WorkerType::Decode,
        &[("context_length", "3")],
        Some("NixlConnector"),
        Some(3),
    );
    served.tell(vision.as_ref());
    joined(&app, 3).await;
    let gridded = || turned(&stage, image(Some("image_grid_thw")));
    refused_once(&served, &app, "context-window", &too_long, gridded).await;
    placed_by_controller(&stage, || image(None)).await;
    served.stopped().await;
    until("the session's end", || !stands(&app)).await;
    assert_eq!(needs_refs().await, Err(missing));
    assert_eq!(gridded().await, Err(too_long));
    assert_eq!(turned(&stage, image(None)).await, Ok(false));
}

#[tokio::test]
async fn a_vision_decode_too_narrow_leaves_a_reference_request_to_a_stripped_decode() {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("a pair");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let refs = &[
        ("mm_processor", "inprocess"),
        ("mm_media_ref_schemes", "https"),
    ];
    let workers = [
        ("grpc://127.0.0.1:8511", WorkerType::Prefill, &refs[..], 9),
        (
            "grpc://127.0.0.1:8512",
            WorkerType::Decode,
            &[("supports_vision", "false")][..],
            8,
        ),
        ("grpc://127.0.0.1:8513", WorkerType::Decode, &refs[..], 4),
    ];
    for (url, role, labels, window) in workers {
        let worker = windowed_worker_on(
            url,
            MODEL,
            role,
            labels,
            Some("NixlConnector"),
            Some(window),
        );
        served.tell(worker.as_ref());
    }
    let mode = WorkerSelectionMode::PrefillDecode;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 3, mode).await;
    placed_by_controller(&stage, || reference_request(&app, 6)).await;
    served.stopped().await;
}

#[tokio::test]
async fn a_window_only_the_controller_holds_is_refused_as_too_long() {
    let spec = PolicySpec::preset("round_robin").expect("a stock preset");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let worker = windowed_worker_on(
        "grpc://127.0.0.1:8497",
        MODEL,
        WorkerType::Regular,
        &[],
        None,
        Some(3),
    );
    served.tell(worker.as_ref());
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;
    window_refused_only_by_the_controller(served, &app, &stage).await;
}

#[tokio::test]
async fn a_pair_window_only_the_controller_holds_is_refused_as_too_long() {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("a pair");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    for (url, role) in [
        ("grpc://127.0.0.1:8487", WorkerType::Prefill),
        ("grpc://127.0.0.1:8488", WorkerType::Decode),
    ] {
        let worker = windowed_worker_on(url, MODEL, role, &[], Some("NixlConnector"), Some(3));
        served.tell(worker.as_ref());
    }
    let mode = WorkerSelectionMode::PrefillDecode;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 2, mode).await;
    window_refused_only_by_the_controller(served, &app, &stage).await;
}

async fn window_refused_only_by_the_controller(
    served: Served,
    app: &AppContext,
    stage: &WorkerSelectionStage,
) {
    let request = |tokens| {
        let mut ctx = reference_request(app, 1);
        ctx.state.multimodal_refs = None;
        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![1; tokens],
        });
        ctx
    };
    placed_by_controller(stage, || request(2)).await;
    let expected = (
        StatusCode::BAD_REQUEST,
        "context_length_exceeded".to_owned(),
    );
    let late_before = placed_without_controller(app, &["reason=\"late\""]);
    let delayed = AtomicBool::new(true);
    let ask = || async {
        let held = if delayed.swap(false, Ordering::Relaxed) {
            Some(hold_controller(&served.its_thread).await)
        } else {
            None
        };
        let answer = turned(stage, request(4)).await;
        if let Some(let_go) = held {
            let_go.send(()).expect("the controller's thread waits");
        }
        answer
    };
    refused_once(&served, app, "context-window", &expected, ask).await;
    assert!(
        placed_without_controller(app, &["reason=\"late\""]) > late_before,
        "counted the late local placement before the controller refused"
    );
    served.stopped().await;
}

#[tokio::test]
async fn a_registration_with_no_demand_facts_takes_references_by_its_labels() {
    let spec = PolicySpec::preset("round_robin").expect("a stock preset");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let worker = grpc_worker(
        "grpc://127.0.0.1:8498",
        MODEL,
        RuntimeType::Vllm,
        &[
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "https"),
        ],
    );
    let mut stated = worker_host::facts(worker.as_ref(), None);
    stated.demand_facts = Default::default();
    stated.incarnation = 1;
    let told = served
        .holder
        .upsert(&served.store, stated, Registrant::Control);
    let id = told.expect("the controller's store takes the row").id();
    let revision = served.holder.read_row(id).expect("the row stands").revision;
    served.holder.connect_row(&served.store, id, revision);
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;
    placed_by_controller(&stage, || reference_request(&app, 4)).await;
    served.stopped().await;
}

#[derive(Debug)]
struct CountingPreparedWorker {
    inner: Arc<dyn Worker>,
    prepared_reads: Arc<AtomicUsize>,
    metadata_reads: Option<Arc<AtomicUsize>>,
    worker_type_reads: Option<Arc<AtomicUsize>>,
}

impl CountingPreparedWorker {
    fn prepared_only(inner: Arc<dyn Worker>, prepared_reads: Arc<AtomicUsize>) -> Arc<dyn Worker> {
        Arc::new(Self {
            inner,
            prepared_reads,
            metadata_reads: None,
            worker_type_reads: None,
        })
    }

    fn tracking_metadata(
        inner: Arc<dyn Worker>,
        prepared_reads: Arc<AtomicUsize>,
        metadata_reads: Arc<AtomicUsize>,
    ) -> Arc<dyn Worker> {
        Arc::new(Self {
            inner,
            prepared_reads,
            metadata_reads: Some(metadata_reads),
            worker_type_reads: None,
        })
    }

    fn tracking_reads(
        inner: Arc<dyn Worker>,
        prepared_reads: Arc<AtomicUsize>,
        metadata_reads: Arc<AtomicUsize>,
        worker_type_reads: Arc<AtomicUsize>,
    ) -> Arc<dyn Worker> {
        Arc::new(Self {
            inner,
            prepared_reads,
            metadata_reads: Some(metadata_reads),
            worker_type_reads: Some(worker_type_reads),
        })
    }
}

#[async_trait::async_trait]
impl Worker for CountingPreparedWorker {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn url(&self) -> &str {
        self.inner.url()
    }

    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }

    fn worker_type(&self) -> &WorkerType {
        if let Some(reads) = &self.worker_type_reads {
            reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.worker_type()
    }

    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }

    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }

    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }

    fn is_overloaded(&self) -> bool {
        self.inner.is_overloaded()
    }

    fn set_overloaded(&self, overloaded: bool) -> bool {
        self.inner.set_overloaded(overloaded)
    }

    fn stall_reason(&self) -> Option<StallReason> {
        self.inner.stall_reason()
    }

    fn set_stall(&self, reason: Option<StallReason>) -> bool {
        self.inner.set_stall(reason)
    }

    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        self.inner.runtime_state()
    }

    fn routing_state(&self) -> RoutingState {
        self.inner.routing_state()
    }

    fn published_available(&self) -> bool {
        self.inner.published_available()
    }

    fn load(&self) -> usize {
        self.inner.load()
    }

    fn increment_load(&self) {
        self.inner.increment_load();
    }

    fn decrement_load(&self) {
        self.inner.decrement_load();
    }

    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }

    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.inner.routing_key_inflight(routing_key)
    }

    fn increment_routing_key_load(&self, routing_key: &str) {
        self.inner.increment_routing_key_load(routing_key);
    }

    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.inner.decrement_routing_key_load(routing_key);
    }

    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }

    fn increment_processed(&self) {
        self.inner.increment_processed();
    }

    fn metadata(&self) -> &WorkerMetadata {
        if let Some(reads) = &self.metadata_reads {
            reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.metadata()
    }

    fn max_running_requests(&self) -> Option<u16> {
        self.inner.max_running_requests()
    }

    fn pd_pairing(&self) -> &PdPairing {
        self.inner.pd_pairing()
    }

    fn prepared_input(&self) -> Option<&prepared_input::PreparedInputCapability> {
        self.prepared_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.prepared_input()
    }

    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }

    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }

    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }

    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }

    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

fn prepared_sglang_worker_with_options(
    port: u16,
    role: WorkerType,
    revision: &str,
    version: u32,
    partition_fields: Option<&str>,
) -> Arc<dyn Worker> {
    let mut cap = test_capability(role, 2);
    cap.model_revision = revision.into();
    cap.version = version;
    let cap_json = serde_json::to_string(&cap).expect("prepared capability json");
    let key = prepared_input::PreparedInputCapability::parse(&cap_json)
        .expect("parsed prepared capability")
        .pairing_key();
    let mut builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .model(ModelCard::new(MODEL))
        .worker_type(role)
        .runtime_type(RuntimeType::Sglang)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .label("supports_vision", "true")
        .label("sglang_prepared", cap_json)
        .label("sglang_prepared_key", key)
        .label(
            "mm_processor",
            if role == WorkerType::Encode {
                "smg"
            } else {
                ""
            },
        )
        .label("mm_media_ref_schemes", "http,https,data");
    if let Some(fields) = partition_fields {
        builder = builder.label("cache_partition_fields", fields);
    }
    Arc::new(builder.build())
}

fn prepared_sglang_worker_with_version(
    port: u16,
    role: WorkerType,
    revision: &str,
    version: u32,
) -> Arc<dyn Worker> {
    prepared_sglang_worker_with_options(port, role, revision, version, Some("cache_salt"))
}

fn prepared_sglang_worker(port: u16, role: WorkerType, revision: &str) -> Arc<dyn Worker> {
    prepared_sglang_worker_with_version(port, role, revision, prepared_input::VERSION)
}

#[tokio::test]
async fn a_controllers_prepared_input_answer_checks_no_encoder_on_the_request_path() {
    let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
        .expect("epd round-robin presets");
    let pushed = spec.digest().expect("spec digest");
    let served = served_under(spec).await;
    for (port, role, revision, version) in [
        (8970, WorkerType::Encode, "rev-a", prepared_input::VERSION),
        (8971, WorkerType::Prefill, "rev-a", prepared_input::VERSION),
        (
            8972,
            WorkerType::Decode,
            "rev-a",
            prepared_input::VERSION + 1,
        ),
        (8973, WorkerType::Decode, "rev-a", prepared_input::VERSION),
    ] {
        served.tell(prepared_sglang_worker_with_version(port, role, revision, version).as_ref());
    }
    let (app, stage) = stage_under(
        &served,
        encode_config(None),
        pushed,
        4,
        WorkerSelectionMode::EncodePrefillDecode,
    )
    .await;

    let encoder_reads = Arc::new(AtomicUsize::new(0));
    for port in 8980..8984 {
        let wrapped = CountingPreparedWorker::prepared_only(
            prepared_sglang_worker(port, WorkerType::Encode, "rev-other"),
            Arc::clone(&encoder_reads),
        );
        hold_here(&app, wrapped);
    }
    assert_eq!(
        app.worker_registry
            .get_routing_snapshot(MODEL)
            .pool(RoutingPool::GrpcEncode)
            .len(),
        5
    );

    let place_once = |demand: EpdDemands| {
        let stage = &stage;
        async move {
            let (selected, ((encoders, prefill, decode, _), mut ahead)) =
                the_controller_places_of(stage, &[vec![7]], demand, None).await;
            assert!(
                prepared_input::pipeline_fits(
                    encoders[0].worker.as_ref(),
                    prefill.as_ref(),
                    decode.worker().as_ref(),
                ),
                "every selected prepared-input triple must satisfy pipeline_fits"
            );
            ahead.take_count().count();
            assert_eq!(selected.placed, (1, 0), "controller must place the request");
            selected.pair.1
        }
    };

    // Warm lazy encode_columns for this generation, then measure steady-state controller checks.
    assert_eq!(place_once(one_image(None)).await, "grpc://127.0.0.1:8973");
    let decode_index = app
        .worker_registry
        .get_routing_snapshot(MODEL)
        .routing()
        .pool_member_index(RoutingPool::GrpcDecode)
        .expect("decode index")
        .clone();
    encoder_reads.store(0, Ordering::SeqCst);
    let _ = decode_index.take_address_probes();
    let _ = take_decode_place_searches();

    let assert_o1_searches = |context: &str| {
        let searches = take_decode_place_searches();
        assert_eq!(
            searches.lookups, 0,
            "{context}: must validate decode serving in O(1) without production binary search"
        );
        if cfg!(debug_assertions) {
            assert!(
                searches.debug_checks > 0,
                "{context}: debug build must count decode_places verification searches"
            );
        } else {
            assert_eq!(searches.debug_checks, 0, "{context}: release debug checks");
        }
    };

    for _ in 0..4 {
        assert_eq!(place_once(one_image(None)).await, "grpc://127.0.0.1:8973");
    }
    assert_eq!(
        encoder_reads.load(Ordering::SeqCst),
        0,
        "checking controller answers must not scan the encode pool"
    );
    assert_o1_searches("default controller checks");
    assert_eq!(
        decode_index.take_address_probes(),
        0,
        "checking controller answers must not probe the decode address map"
    );

    // Cold partition demand (different encode_rule slot) must also do zero encode-pool scans.
    let salted = EpdDemands {
        partition: CachePartitionDemand::of(&CachePartition {
            cache_salt: Some("tenant-a"),
            ..CachePartition::default()
        }),
        ..one_image(None)
    };
    let _ = take_decode_place_searches();
    let _ = decode_index.take_address_probes();
    for _ in 0..2 {
        assert_eq!(place_once(salted).await, "grpc://127.0.0.1:8973");
    }
    assert_eq!(
        encoder_reads.load(Ordering::SeqCst),
        0,
        "checking controller answers under a cold partition demand must not scan the encode pool"
    );
    assert_o1_searches("cold partition controller checks");
    assert_eq!(decode_index.take_address_probes(), 0);

    // Generation change: add a compatible rev-b triple with capability-derived pairing keys.
    for (port, role) in [
        (8974, WorkerType::Prefill),
        (8975, WorkerType::Decode),
        (8976, WorkerType::Encode),
    ] {
        served.tell(prepared_sglang_worker(port, role, "rev-b").as_ref());
    }
    until("the rev-b triple joins the gateway", || {
        let snap = app.worker_registry.get_routing_snapshot(MODEL);
        snap.pool(RoutingPool::GrpcPrefill).len() == 2
            && snap.pool(RoutingPool::GrpcDecode).len() == 3
            && snap.pool(RoutingPool::GrpcEncode).len() == 6
    })
    .await;
    let _ = place_once(one_image(None)).await;
    let next_decode_index = app
        .worker_registry
        .get_routing_snapshot(MODEL)
        .routing()
        .pool_member_index(RoutingPool::GrpcDecode)
        .expect("next decode index")
        .clone();
    encoder_reads.store(0, Ordering::SeqCst);
    let _ = next_decode_index.take_address_probes();
    let _ = take_decode_place_searches();
    let mut seen = BTreeSet::new();
    for _ in 0..6 {
        seen.insert(place_once(one_image(None)).await);
    }
    assert_eq!(
        encoder_reads.load(Ordering::SeqCst),
        0,
        "after a generation change, controller checks must still not scan the encode pool"
    );
    assert_o1_searches("post-generation controller checks");
    assert_eq!(next_decode_index.take_address_probes(), 0);
    assert!(
        seen.contains("grpc://127.0.0.1:8973")
            && seen.contains("grpc://127.0.0.1:8975")
            && !seen.contains("grpc://127.0.0.1:8972"),
        "both rev-a and rev-b decodes should be served with pipeline_fits triples: {seen:?}"
    );
    served.stopped().await;
}

#[test]
fn a_named_prepared_input_epd_request_uses_lent_decode_places_without_per_decode_lookups() {
    let mut spec =
        PolicySpec::epd_presets("round_robin", "consistent_hashing", "consistent_hashing")
            .expect("epd consistent-hashing presets");
    spec.generation = 1;
    let applied = AppliedSpec::validate(&spec).expect("valid epd spec");
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::ConsistentHashing,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, applied);
    let policies = Arc::new(policies);

    let mut target_zero = HeaderMap::new();
    target_zero.insert("x-smg-target-worker", HeaderValue::from_static("0"));
    let named_inputs = PlacementInputs {
        headers: Some(&target_zero),
        ..PlacementInputs::default()
    };

    // Case 1 (all served): named EPD must not probe the decode index per candidate in taking.
    let all_registry = Arc::new(WorkerRegistry::new());
    all_registry
        .register(prepared_sglang_worker(9010, WorkerType::Encode, "rev-a"))
        .expect("encode");
    all_registry
        .register(prepared_sglang_worker(9011, WorkerType::Prefill, "rev-a"))
        .expect("prefill");
    let mut all_meta: Vec<(String, Arc<AtomicUsize>)> = Vec::new();
    let prepared_reads = Arc::new(AtomicUsize::new(0));
    for port in 9020..9028 {
        let meta = Arc::new(AtomicUsize::new(0));
        let worker = CountingPreparedWorker::tracking_metadata(
            prepared_sglang_worker(port, WorkerType::Decode, "rev-a"),
            Arc::clone(&prepared_reads),
            Arc::clone(&meta),
        );
        all_meta.push((worker.url().to_owned(), meta));
        all_registry.register(worker).expect("decode");
    }
    let all_stage = WorkerSelectionStage::new(
        all_registry,
        Arc::clone(&policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let _ = all_stage
        .select_encode_prefill_decode_workers(
            MODEL,
            named_inputs,
            &[vec![7]],
            one_image(None),
            None,
        )
        .unwrap_or_else(|_| panic!("warm named all-served EPD"));
    let all_decode_index = all_stage
        .worker_registry
        .get_routing_snapshot(MODEL)
        .routing()
        .pool_member_index(RoutingPool::GrpcDecode)
        .expect("all-served decode index")
        .clone();
    prepared_reads.store(0, Ordering::SeqCst);
    let _ = all_decode_index.take_address_probes();
    for (_, meta) in &all_meta {
        meta.store(0, Ordering::SeqCst);
    }
    let (_, _, chosen, _) = all_stage
        .select_encode_prefill_decode_workers(
            MODEL,
            named_inputs,
            &[vec![7]],
            one_image(None),
            None,
        )
        .unwrap_or_else(|_| panic!("named all-served EPD"));
    assert_eq!(prepared_reads.load(Ordering::SeqCst), 0);
    assert_eq!(
        all_decode_index.take_address_probes(),
        0,
        "named all-served EPD must perform 0 address-map probes across all 8 decodes"
    );
    for (url, meta) in &all_meta {
        if url != chosen.url() {
            assert!(
                meta.load(Ordering::SeqCst) <= 1,
                "non-selected decode {url} must read metadata at most once (no per-decode prepared lookup), got {}",
                meta.load(Ordering::SeqCst)
            );
        }
    }

    // Case 2 (partial serve): lent decode_places skips unserved decodes completely in taking.
    let partial_registry = Arc::new(WorkerRegistry::new());
    partial_registry
        .register(prepared_sglang_worker(9030, WorkerType::Encode, "rev-a"))
        .expect("encode");
    partial_registry
        .register(prepared_sglang_worker(9031, WorkerType::Prefill, "rev-a"))
        .expect("prefill");
    partial_registry
        .register(prepared_sglang_worker(9032, WorkerType::Decode, "rev-a"))
        .expect("served decode");
    let unserved_meta = Arc::new(AtomicUsize::new(0));
    for port in 9040..9048 {
        let worker = CountingPreparedWorker::tracking_metadata(
            prepared_sglang_worker_with_version(
                port,
                WorkerType::Decode,
                "rev-a",
                prepared_input::VERSION + 1,
            ),
            Arc::clone(&prepared_reads),
            Arc::clone(&unserved_meta),
        );
        partial_registry.register(worker).expect("unserved decode");
    }
    let partial_stage = WorkerSelectionStage::new(
        partial_registry,
        policies,
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let (_, _, chosen, _) = partial_stage
        .select_encode_prefill_decode_workers(
            MODEL,
            named_inputs,
            &[vec![7]],
            one_image(None),
            None,
        )
        .unwrap_or_else(|_| panic!("warm named partial EPD"));
    assert_eq!(chosen.url(), "grpc://127.0.0.1:9032");
    let partial_decode_index = partial_stage
        .worker_registry
        .get_routing_snapshot(MODEL)
        .routing()
        .pool_member_index(RoutingPool::GrpcDecode)
        .expect("partial decode index")
        .clone();
    prepared_reads.store(0, Ordering::SeqCst);
    unserved_meta.store(0, Ordering::SeqCst);
    let _ = partial_decode_index.take_address_probes();
    let (_, _, chosen, _) = partial_stage
        .select_encode_prefill_decode_workers(
            MODEL,
            named_inputs,
            &[vec![7]],
            one_image(None),
            None,
        )
        .unwrap_or_else(|_| panic!("named partial EPD"));
    assert_eq!(chosen.url(), "grpc://127.0.0.1:9032");
    assert_eq!(prepared_reads.load(Ordering::SeqCst), 0);
    assert_eq!(
        partial_decode_index.take_address_probes(),
        0,
        "named partial-serve EPD must perform 0 address-map probes"
    );
    assert_eq!(
        unserved_meta.load(Ordering::SeqCst),
        0,
        "unserved decodes must not be visited by admits during named bulk taking"
    );
}

#[test]
fn warm_unnamed_round_robin_epd_uses_rule_cell_over_partially_served_pool() {
    let mut spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
        .expect("epd round-robin presets");
    spec.generation = 1;
    let applied = AppliedSpec::validate(&spec).expect("valid epd spec");
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, applied);

    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(prepared_sglang_worker(9050, WorkerType::Encode, "rev-a"))
        .expect("encode");

    let prepared_reads = Arc::new(AtomicUsize::new(0));
    let mut prefill_reads: Vec<(String, Arc<AtomicUsize>, Arc<AtomicUsize>)> = Vec::new();
    for (port, partition) in [
        (9051, Some("cache_salt")),
        (9052, Some("cache_salt")),
        (9053, None),
    ] {
        let meta = Arc::new(AtomicUsize::new(0));
        let worker_type = Arc::new(AtomicUsize::new(0));
        let worker = CountingPreparedWorker::tracking_reads(
            prepared_sglang_worker_with_options(
                port,
                WorkerType::Prefill,
                "rev-a",
                prepared_input::VERSION,
                partition,
            ),
            Arc::clone(&prepared_reads),
            Arc::clone(&meta),
            Arc::clone(&worker_type),
        );
        prefill_reads.push((worker.url().to_owned(), meta, worker_type));
        registry.register(worker).expect("prefill");
    }

    let mut served_decode_reads: Vec<(String, Arc<AtomicUsize>, Arc<AtomicUsize>)> = Vec::new();
    let unserved_meta = Arc::new(AtomicUsize::new(0));
    let unserved_type = Arc::new(AtomicUsize::new(0));
    for (port, version, partition) in [
        (9060, prepared_input::VERSION, Some("cache_salt")),
        (9061, prepared_input::VERSION + 1, Some("cache_salt")),
        (9062, prepared_input::VERSION, None),
        (9063, prepared_input::VERSION, Some("cache_salt")),
    ] {
        let is_served = version == prepared_input::VERSION;
        let (meta, worker_type) = if is_served {
            (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)))
        } else {
            (Arc::clone(&unserved_meta), Arc::clone(&unserved_type))
        };
        let worker = CountingPreparedWorker::tracking_reads(
            prepared_sglang_worker_with_options(
                port,
                WorkerType::Decode,
                "rev-a",
                version,
                partition,
            ),
            Arc::clone(&prepared_reads),
            Arc::clone(&meta),
            Arc::clone(&worker_type),
        );
        if is_served {
            served_decode_reads.push((worker.url().to_owned(), meta, worker_type));
        }
        registry.register(worker).expect("decode");
    }

    let stage = WorkerSelectionStage::new(
        registry,
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let snap = stage.worker_registry.get_routing_snapshot(MODEL);
    let decode_index = snap
        .routing()
        .pool_member_index(RoutingPool::GrpcDecode)
        .expect("decode index")
        .clone();

    let reset_all = || {
        prepared_reads.store(0, Ordering::SeqCst);
        unserved_meta.store(0, Ordering::SeqCst);
        unserved_type.store(0, Ordering::SeqCst);
        let _ = decode_index.take_address_probes();
        for (_, m, wt) in &prefill_reads {
            m.store(0, Ordering::SeqCst);
            wt.store(0, Ordering::SeqCst);
        }
        for (_, m, wt) in &served_decode_reads {
            m.store(0, Ordering::SeqCst);
            wt.store(0, Ordering::SeqCst);
        }
    };

    let default_demand = one_image(None);
    let salted = EpdDemands {
        partition: CachePartitionDemand::of(&CachePartition {
            cache_salt: Some("tenant-a"),
            ..CachePartition::default()
        }),
        ..one_image(None)
    };
    let debug_recheck = usize::from(cfg!(debug_assertions));

    // Warm snapshot-level pd_pairs and encode_columns with salted first so the unpartitioned
    // RuleCell slot stays cold for a clean cold positive control below.
    let _ = stage
        .select_encode_prefill_decode_workers(
            MODEL,
            PlacementInputs::default(),
            &[vec![7]],
            salted,
            None,
        )
        .unwrap_or_else(|_| panic!("warm salted unnamed EPD"));
    assert_eq!(
        format!("{:?}", snap.encode_rule(salted.partition.number())),
        "Some(RuleCell { prefills: Some(Some(2)), decodes: Some(Some(2)) })",
        "salted demand must cache combined serving and partition eligibility in RuleCell"
    );
    assert_eq!(
        format!("{:?}", snap.encode_rule(default_demand.partition.number())),
        "Some(RuleCell { prefills: None, decodes: None })",
        "unpartitioned RuleCell must still be cold before default demand runs"
    );

    reset_all();
    let mut salted_prefills = BTreeSet::new();
    let mut salted_decodes = BTreeSet::new();
    for turn in 0..4 {
        let (_, p, d, _) = stage
            .select_encode_prefill_decode_workers(
                MODEL,
                PlacementInputs::default(),
                &[vec![7]],
                salted,
                None,
            )
            .unwrap_or_else(|_| panic!("warm salted turn {turn}"));
        if turn == 0 {
            let salted_debug_recheck = 2 * debug_recheck;
            for (url, meta, wt) in &prefill_reads {
                if url != p.url() {
                    assert!(
                        wt.load(Ordering::SeqCst) <= debug_recheck,
                        "warm salted EPD must not re-evaluate rule on non-selected prefill {url}"
                    );
                    assert!(
                        meta.load(Ordering::SeqCst) <= salted_debug_recheck,
                        "warm salted EPD must not rescan non-selected prefill {url}"
                    );
                }
            }
            for (url, meta, wt) in &served_decode_reads {
                if url != d.url() {
                    assert!(
                        wt.load(Ordering::SeqCst) <= debug_recheck,
                        "warm salted EPD must not re-evaluate rule on non-selected decode {url}"
                    );
                    assert!(
                        meta.load(Ordering::SeqCst) <= salted_debug_recheck,
                        "warm salted EPD must not rescan non-selected decode {url}"
                    );
                }
            }
        }
        salted_prefills.insert(p.url().to_owned());
        salted_decodes.insert(d.url().to_owned());
    }
    assert_eq!(
        salted_prefills,
        BTreeSet::from([
            "grpc://127.0.0.1:9051".to_owned(),
            "grpc://127.0.0.1:9052".to_owned(),
        ])
    );
    assert_eq!(
        salted_decodes,
        BTreeSet::from([
            "grpc://127.0.0.1:9060".to_owned(),
            "grpc://127.0.0.1:9063".to_owned(),
        ])
    );
    assert_eq!(prepared_reads.load(Ordering::SeqCst), 0);
    assert_eq!(decode_index.take_address_probes(), 0);
    assert_eq!(unserved_meta.load(Ordering::SeqCst), 0);
    assert_eq!(unserved_type.load(Ordering::SeqCst), 0);

    // Cold unpartitioned positive control: pd_pairs and encode_columns are warm, so worker_type()
    // reads on non-selected prefills and served decodes come solely from rule evaluation.
    reset_all();
    let (_, cold_p, cold_d, _) = stage
        .select_encode_prefill_decode_workers(
            MODEL,
            PlacementInputs::default(),
            &[vec![7]],
            default_demand,
            None,
        )
        .unwrap_or_else(|_| panic!("cold unnamed round-robin EPD"));
    assert_eq!(
        format!("{:?}", snap.encode_rule(default_demand.partition.number())),
        "Some(RuleCell { prefills: Some(None), decodes: Some(None) })",
        "partially served generation must still populate the generation's encode RuleCell"
    );
    for (url, _, wt) in &prefill_reads {
        if url != cold_p.url() {
            assert_eq!(
                wt.load(Ordering::SeqCst),
                1,
                "cold unpartitioned EPD must evaluate rule once on non-selected prefill {url}"
            );
        }
    }
    for (url, _, wt) in &served_decode_reads {
        if url != cold_d.url() {
            assert_eq!(
                wt.load(Ordering::SeqCst),
                1,
                "cold unpartitioned EPD must evaluate rule once on non-selected decode {url}"
            );
        }
    }
    assert_eq!(unserved_type.load(Ordering::SeqCst), 0);

    // Warm unpartitioned bound: RuleCell skips pool rescans for both prefills and served decodes.
    reset_all();
    let (_, chosen_p, chosen_d, _) = stage
        .select_encode_prefill_decode_workers(
            MODEL,
            PlacementInputs::default(),
            &[vec![7]],
            default_demand,
            None,
        )
        .unwrap_or_else(|_| panic!("second unnamed round-robin EPD"));
    assert_ne!(chosen_d.url(), "grpc://127.0.0.1:9061");
    assert_eq!(prepared_reads.load(Ordering::SeqCst), 0);
    assert_eq!(decode_index.take_address_probes(), 0);
    assert_eq!(unserved_meta.load(Ordering::SeqCst), 0);
    assert_eq!(unserved_type.load(Ordering::SeqCst), 0);
    for (url, _, wt) in &prefill_reads {
        if url != chosen_p.url() {
            assert!(
                wt.load(Ordering::SeqCst) <= debug_recheck,
                "warm unnamed EPD must not re-evaluate rule on non-selected prefill {url}"
            );
        }
    }
    for (url, meta, wt) in &served_decode_reads {
        if url != chosen_d.url() {
            assert!(
                wt.load(Ordering::SeqCst) <= debug_recheck,
                "warm unnamed EPD must not re-evaluate rule on non-selected decode {url}"
            );
            assert!(
                meta.load(Ordering::SeqCst) <= debug_recheck,
                "warm unnamed EPD must not rescan non-selected decode {url}"
            );
        }
    }

    let mut seen_decodes = BTreeSet::new();
    seen_decodes.insert(chosen_d.url().to_owned());
    for _ in 0..5 {
        let (_, _, d, _) = stage
            .select_encode_prefill_decode_workers(
                MODEL,
                PlacementInputs::default(),
                &[vec![7]],
                default_demand,
                None,
            )
            .unwrap_or_else(|_| panic!("repeated unnamed round-robin EPD"));
        seen_decodes.insert(d.url().to_owned());
    }
    assert_eq!(
        seen_decodes,
        BTreeSet::from([
            "grpc://127.0.0.1:9060".to_owned(),
            "grpc://127.0.0.1:9062".to_owned(),
            "grpc://127.0.0.1:9063".to_owned(),
        ])
    );
    assert_eq!(unserved_meta.load(Ordering::SeqCst), 0);
    assert_eq!(unserved_type.load(Ordering::SeqCst), 0);
}
