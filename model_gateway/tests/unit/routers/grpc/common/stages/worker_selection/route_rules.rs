use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    super::tests::{refs_plan, windowed_worker_on},
    *,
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

fn file_request(app: &AppContext, budget: u32, reads_grids: bool) -> RequestContext {
    let mut ctx = reference_request(app, budget);
    let mut plan = multimodal::MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
        url: "file:///media/1.png".to_owned().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }]);
    plan.set_language_model_reads_grids(reads_grids);
    ctx.state.multimodal_refs = Some(plan);
    ctx
}

#[tokio::test]
async fn a_controller_is_asked_for_a_decode_with_an_encoder_where_no_pair_fetches_the_url() {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("a pair");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let labels = |vision, window| {
        [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "https"),
            ("supports_vision", vision),
            ("context_length", window),
        ]
    };
    for (url, role, vision, window) in [
        ("grpc://127.0.0.1:8541", WorkerType::Prefill, "true", 64),
        ("grpc://127.0.0.1:8542", WorkerType::Decode, "true", 4),
        ("grpc://127.0.0.1:8543", WorkerType::Decode, "false", 64),
    ] {
        let labels = labels(vision, if window == 4 { "4" } else { "64" });
        let connector = Some("NixlConnector");
        let worker = windowed_worker_on(url, MODEL, role, &labels, connector, Some(window));
        served.tell(worker.as_ref());
    }
    let mode = WorkerSelectionMode::PrefillDecode;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 3, mode).await;
    // The one decode with an encoder is too narrow, so the refusal is the controller's own. Asked
    // for any decode, it would answer with the wide one.
    let too_long = (
        StatusCode::BAD_REQUEST,
        "context_length_exceeded".to_owned(),
    );
    refused_once(&served, &app, "context-window", &too_long, || {
        turned(&stage, file_request(&app, 6, true))
    })
    .await;
    served.stopped().await;
}

#[tokio::test]
async fn a_controller_s_decode_that_does_not_fetch_the_url_gives_way_to_a_stripped_one() {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("a pair");
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let fetches = |schemes| {
        [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", schemes),
            ("context_length", "64"),
        ]
    };
    let (files, web) = (fetches("https,file"), fetches("https"));
    let stripped = [("supports_vision", "false"), ("context_length", "64")];
    for (url, role, labels) in [
        ("grpc://127.0.0.1:8531", WorkerType::Prefill, &files[..]),
        ("grpc://127.0.0.1:8532", WorkerType::Decode, &web[..]),
        ("grpc://127.0.0.1:8533", WorkerType::Decode, &stripped[..]),
    ] {
        let worker = windowed_worker_on(url, MODEL, role, labels, Some("NixlConnector"), Some(64));
        served.tell(worker.as_ref());
    }
    let mode = WorkerSelectionMode::PrefillDecode;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 3, mode).await;
    let file = || file_request(&app, 4, false);
    // Asked for a decode that takes images, the controller would never answer with the other one.
    placed_by_controller(&stage, file).await;
    for _ in 0..4 {
        let served_here = turned(&stage, file()).await;
        assert!(
            served_here.is_ok(),
            "an unfit answer is no refusal: {served_here:?}"
        );
    }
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
