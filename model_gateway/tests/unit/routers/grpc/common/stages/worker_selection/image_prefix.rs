use std::collections::HashMap;

use llm_multimodal::{
    EncoderFieldLayouts, ImageDetail, ImageFrame, ImageSource, PlaceholderRange,
    PreprocessedEncoderInputs,
};
use ndarray::{ArrayD, IxDyn};
use openai_protocol::model_card::ModelCard;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{CacheIndexes, InProcess},
};
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};

use super::{
    tests::{dispatch_ctx, grpc_wire, prepared_ctx_of, retained_plan},
    *,
};
use crate::{
    config::PolicyConfig,
    policies::{EngineCaches, PolicyFactory},
    routers::grpc::{
        backend_client::BasicWorkerBuilder,
        multimodal::{
            MediaBatch, MultimodalIntermediate, PrecomputedMultimodalIntermediate, PromptBinding,
        },
    },
};

const MODEL: &str = "test-model";

fn prompt_tokens() -> Vec<u32> {
    let mut ids = vec![1, 2, 3, 4];
    ids.extend(std::iter::repeat_n(99, 48));
    ids.extend(std::iter::repeat_n(5, 12));
    ids
}

fn image_intermediate(hash: &str) -> MultimodalIntermediate {
    MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
        preprocessed: PreprocessedEncoderInputs {
            encoder_input: ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![1.0])
                .expect("shape")
                .into(),
            feature_token_counts: vec![48],
            item_sizes: vec![(64, 64)],
            model_specific: HashMap::new(),
        },
        media: MediaBatch::Images(vec![Arc::new(ImageFrame::new(
            image::DynamicImage::new_rgb8(1, 1),
            bytes::Bytes::from_static(b"img"),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            hash.to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 4,
                length: 48,
            },
            patches: vec![],
        }],
        placeholder_token_id: Some(99),
        field_layouts: EncoderFieldLayouts::default(),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    }])
    .expect("valid image intermediate")
}

fn register_sglang_pd_workers(
    registry: &WorkerRegistry,
    prefills: usize,
    decodes: usize,
) -> (Vec<String>, Vec<String>) {
    let register = |count: usize, base: usize, kind: WorkerType| -> Vec<String> {
        (0..count)
            .map(|i| {
                let url = format!("grpc://127.0.0.1:{}", base + i);
                registry
                    .register(Arc::new(
                        BasicWorkerBuilder::new(url.clone())
                            .model(ModelCard::new(MODEL))
                            .worker_type(kind)
                            .connection_mode(ConnectionMode::Grpc)
                            .runtime_type(RuntimeType::Sglang)
                            .health_config(no_health_check())
                            .build(),
                    ))
                    .expect("register worker");
                url
            })
            .collect()
    };
    (
        register(prefills, 8000, WorkerType::Prefill),
        register(decodes, 8100, WorkerType::Decode),
    )
}

fn gc_pd_stage(
    prefill_preset: &str,
    decode_preset: &str,
    classic_prefill: PolicyConfig,
    prefills: usize,
    decodes: usize,
) -> (
    WorkerSelectionStage,
    Arc<WorkerRegistry>,
    Vec<String>,
    Vec<String>,
) {
    let registry = Arc::new(WorkerRegistry::new());
    let (prefill_urls, decode_urls) = register_sglang_pd_workers(&registry, prefills, decodes);
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    policies.set_prefill_policy(PolicyFactory::create_from_config(&classic_prefill));
    policies.set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));

    let document = PolicySpec::pair_presets(prefill_preset, decode_preset).expect("pair presets");
    let spec = AppliedSpec::validate(&document).expect("valid policy spec");
    if spec.needs().sent_prefixes {
        policies.lend_trees(&document, spec.block_size(), &registry);
    }
    let engine = InProcess::new(spec);
    if let Some(caches) = EngineCaches::of(None, policies.lent_cell(), true) {
        engine
            .affinity()
            .set_indexes(Arc::new(caches) as Arc<dyn CacheIndexes>);
    }
    policies.set_engine(Box::leak(Box::new(engine)));

    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        policies,
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    (stage, registry, prefill_urls, decode_urls)
}

fn set_load(registry: &WorkerRegistry, url: &str, target: usize) {
    let worker = registry.get_by_url(url).expect("registered worker");
    while worker.load() < target {
        worker.increment_load();
    }
    while worker.load() > target {
        worker.decrement_load();
    }
}

fn multimodal_ctx(registry: &Arc<WorkerRegistry>, hash: Option<&str>) -> RequestContext {
    let mut ctx = prepared_ctx_of(
        Arc::clone(registry),
        None,
        serde_json::json!({ "text": "Describe." }),
    );
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: Some("Describe.".to_string()),
        token_ids: prompt_tokens(),
    });
    ctx.state.multimodal_intermediate = hash.map(image_intermediate);
    ctx
}

async fn select_urls(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    hash: Option<&str>,
) -> (String, String, bool) {
    let mut ctx = multimodal_ctx(registry, hash);
    stage.execute(&mut ctx).await.expect("selection succeeds");
    let workers = ctx.state.workers.as_ref().expect("selected workers");
    let prefill = workers
        .prefill_worker()
        .expect("prefill worker")
        .url()
        .to_string();
    let decode = workers
        .decode_worker()
        .expect("decode worker")
        .url()
        .to_string();
    let has_prefix = ctx
        .state
        .routing_snapshot
        .as_ref()
        .expect("routing snapshot")
        .prefill_image_prefix
        .is_some();
    (prefill, decode, has_prefix)
}

#[tokio::test]
async fn grand_central_pd_cache_aware_distinguishes_distinct_images_with_same_placeholders() {
    let (stage, registry, prefills, _) =
        gc_pd_stage("cache_aware", "round_robin", PolicyConfig::RoundRobin, 2, 1);

    set_load(&registry, &prefills[0], 0);
    set_load(&registry, &prefills[1], 5);
    let (warm_p, _, warm_marked) = select_urls(&stage, &registry, Some("red-image")).await;
    assert_eq!(warm_p, prefills[0]);

    set_load(&registry, &prefills[0], 3);
    set_load(&registry, &prefills[1], 0);
    let (same_p, _, _) = select_urls(&stage, &registry, Some("red-image")).await;
    assert_eq!(same_p, prefills[0], "same image should hit cached prefill");

    let (diff_p, _, diff_marked) = select_urls(&stage, &registry, Some("blue-image")).await;
    assert_eq!(
        diff_p, prefills[1],
        "distinct image with identical placeholder tokens must miss loaded prefill"
    );
    assert!(warm_marked && diff_marked);

    let (_, _, text_marked) = select_urls(&stage, &registry, None).await;
    assert!(
        !text_marked,
        "text-only prompt must compute no image prefix"
    );
}

#[tokio::test]
async fn grand_central_pd_cache_aware_both_sides_scopes_image_markers_to_prefill_tree() {
    let (stage, registry, prefills, decodes) =
        gc_pd_stage("cache_aware", "cache_aware", PolicyConfig::RoundRobin, 2, 2);

    set_load(&registry, &prefills[0], 0);
    set_load(&registry, &prefills[1], 5);
    set_load(&registry, &decodes[0], 0);
    set_load(&registry, &decodes[1], 5);
    let (warm_p, warm_d, _) = select_urls(&stage, &registry, Some("red-image")).await;
    assert_eq!(
        (warm_p.as_str(), warm_d.as_str()),
        (prefills[0].as_str(), decodes[0].as_str())
    );

    set_load(&registry, &prefills[0], 3);
    set_load(&registry, &prefills[1], 0);
    set_load(&registry, &decodes[0], 3);
    set_load(&registry, &decodes[1], 0);
    let (blue_p, blue_d, _) = select_urls(&stage, &registry, Some("blue-image")).await;
    assert_eq!(
        blue_p, prefills[1],
        "prefill tree must distinguish distinct images"
    );
    assert_eq!(
        blue_d, decodes[0],
        "decode tree must keep unmarked token keys like classic cache_aware"
    );
}

#[tokio::test]
async fn grand_central_pd_non_cache_aware_prefill_retains_image_prefix_for_reload() {
    let (stage, registry, _, _) =
        gc_pd_stage("round_robin", "cache_aware", PolicyConfig::RoundRobin, 2, 2);
    let (_, _, marked) = select_urls(&stage, &registry, Some("red-image")).await;
    assert!(
        marked,
        "Grand Central PD retains compact image markers so retries stay marked after policy reload"
    );
    let (_, _, text_marked) = select_urls(&stage, &registry, None).await;
    assert!(!text_marked, "text-only prompt still skips image prefixing");
}

#[tokio::test]
async fn grand_central_pd_retry_retains_image_prefix_affinity() {
    let (stage, registry, prefills, _) =
        gc_pd_stage("cache_aware", "round_robin", PolicyConfig::RoundRobin, 3, 1);

    set_load(&registry, &prefills[0], 5);
    set_load(&registry, &prefills[1], 0);
    set_load(&registry, &prefills[2], 5);
    let mut warm_ctx = multimodal_ctx(&registry, Some("red-image"));
    stage.execute(&mut warm_ctx).await.expect("warm red");
    let red_snapshot = warm_ctx
        .state
        .routing_snapshot
        .take()
        .expect("red snapshot");
    assert_eq!(
        warm_ctx
            .state
            .workers
            .as_ref()
            .and_then(WorkerSelection::prefill_worker)
            .expect("prefill")
            .url(),
        prefills[1]
    );
    drop(warm_ctx);

    let tokens = prompt_tokens();
    let plan = retained_plan(&tokens);
    let blue_prefix = multimodal::prefill_image_prefix(&tokens, &image_intermediate("blue-image"));

    set_load(&registry, &prefills[0], 0);
    set_load(&registry, &prefills[1], 3);
    set_load(&registry, &prefills[2], 0);

    let mut red_retry = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
    red_retry.tried = vec![prefills[0].clone()];
    red_retry.routing = red_snapshot;
    stage
        .reselect_workers(&mut red_retry, &plan)
        .await
        .expect("red retry");
    assert_eq!(
        red_retry
            .workers
            .as_ref()
            .and_then(WorkerSelection::prefill_worker)
            .expect("prefill")
            .url(),
        prefills[1],
        "retry with same image should hit cached prefill"
    );
    drop(red_retry);

    let mut blue_retry = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
    blue_retry.tried = vec![prefills[0].clone()];
    blue_retry.routing.prefill_image_prefix = blue_prefix;
    stage
        .reselect_workers(&mut blue_retry, &plan)
        .await
        .expect("blue retry");
    assert_eq!(
        blue_retry
            .workers
            .as_ref()
            .and_then(WorkerSelection::prefill_worker)
            .expect("prefill")
            .url(),
        prefills[2],
        "retry with distinct image must miss loaded prefill and pick idle peer"
    );
}

#[tokio::test]
async fn grand_central_pd_reload_from_round_robin_to_cache_aware_keeps_image_prefix_on_retry() {
    let (stage, registry, prefills, _) =
        gc_pd_stage("round_robin", "round_robin", PolicyConfig::RoundRobin, 3, 1);

    let mut red_ctx = multimodal_ctx(&registry, Some("red-image"));
    stage.execute(&mut red_ctx).await.expect("initial red");
    let red_snapshot = red_ctx.state.routing_snapshot.take().expect("red snapshot");
    drop(red_ctx);

    let mut blue_ctx = multimodal_ctx(&registry, Some("blue-image"));
    stage.execute(&mut blue_ctx).await.expect("initial blue");
    let blue_snapshot = blue_ctx
        .state
        .routing_snapshot
        .take()
        .expect("blue snapshot");
    drop(blue_ctx);

    let mut next_doc = PolicySpec::pair_presets("cache_aware", "round_robin").expect("presets");
    next_doc.generation = 2;
    let next_spec = AppliedSpec::validate(&next_doc).expect("valid reloaded spec");
    let engine = stage.policy_registry.engine().expect("engine");
    stage
        .policy_registry
        .put_pushed(engine, &registry, next_doc, next_spec)
        .expect("reload to cache_aware");

    set_load(&registry, &prefills[0], 5);
    set_load(&registry, &prefills[1], 0);
    set_load(&registry, &prefills[2], 5);
    let (warm_p, _, _) = select_urls(&stage, &registry, Some("red-image")).await;
    assert_eq!(warm_p, prefills[1]);

    let tokens = prompt_tokens();
    let plan = retained_plan(&tokens);
    set_load(&registry, &prefills[0], 0);
    set_load(&registry, &prefills[1], 3);
    set_load(&registry, &prefills[2], 0);

    let mut red_retry = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
    red_retry.tried = vec![prefills[0].clone()];
    red_retry.routing = red_snapshot;
    stage
        .reselect_workers(&mut red_retry, &plan)
        .await
        .expect("red retry after reload");
    assert_eq!(
        red_retry
            .workers
            .as_ref()
            .and_then(WorkerSelection::prefill_worker)
            .expect("prefill")
            .url(),
        prefills[1],
        "retry captured under round_robin must hit red-warmed prefill after reload to cache_aware"
    );
    drop(red_retry);

    let mut blue_retry = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
    blue_retry.tried = vec![prefills[0].clone()];
    blue_retry.routing = blue_snapshot;
    stage
        .reselect_workers(&mut blue_retry, &plan)
        .await
        .expect("blue retry after reload");
    assert_eq!(
        blue_retry
            .workers
            .as_ref()
            .and_then(WorkerSelection::prefill_worker)
            .expect("prefill")
            .url(),
        prefills[2],
        "distinct-image retry captured under round_robin must miss loaded prefill after reload"
    );
}
