use smg_grand_central::document::{DecodePick, PolicySpec, ProfileNames};
use smg_worker::identity::basic::WorkerType;

use super::{
    tests::{engine_on, pairs_of, pd_registry, supplied_with, MODEL},
    *,
};
use crate::{app_context::AppContext, config::RouterConfig};

fn inputs_of(tokens: &[u32]) -> PlacementInputs<'_> {
    PlacementInputs {
        tokens: Some(tokens),
        ..Default::default()
    }
}

#[test]
fn a_fact_of_the_request_chooses_a_pairs_decode_profile() {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let turned = document.profiles["prefill"].clone();
    document.profiles.insert("turned".to_owned(), turned);
    let mut long = document.bindings[0].clone();
    let sized = serde_json::json!({"min": 8});
    long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("a pair binding names its profiles by side");
    };
    sides.insert("decode".to_owned(), "turned".to_owned());
    document.bindings.insert(0, long);
    let policies = supplied_with(&document, true);
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(
        &policies,
        spec.expect("the gateway's check takes a decode profile for each binding"),
    );

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let worker = |url: &str| registry.get_by_url(url).expect("registered");
    let named = worker("grpc://d:1");
    let (long, short): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (0..4).collect());
    let placed = |tokens: &[u32]| {
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            inputs_of(tokens),
            Stated::nothing,
            None,
        );
        pair.expect("the engine places the pair")
    };
    let again = |tokens: &[u32], pair: &PlacedPair, ahead: WorkerLoadGuard| {
        let pairs = || pairs_of(&registry, &policies);
        decode_again(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            inputs_of(tokens),
            &pair.decode,
            ahead,
            false,
        )
    };

    named.increment_load();
    let decodes = |tokens: &[u32]| {
        let mut urls = [0, 1].map(|_| placed(tokens).decode.url().to_owned());
        urls.sort();
        urls
    };
    assert_eq!(decodes(&short), ["grpc://d:2", "grpc://d:2"]);
    assert_eq!(decodes(&long), ["grpc://d:1", "grpc://d:2"]);
    named.decrement_load();

    let pair = placed(&long);
    let first = pair.decode.url().to_owned();
    let held = worker(&first);
    drop(pair.prefill.guard(None));
    let ahead = pair.decode.ahead(None);
    held.increment_load();
    let (moved, guard) = again(&short, &pair, ahead);
    let moved_to = moved.as_ref().map(|decode| decode.url().to_owned());
    let other = ["grpc://d:1", "grpc://d:2"]
        .into_iter()
        .find(|url| *url != first);
    assert_eq!(moved_to.as_deref(), other, "from {first}");
    let decode = moved.as_ref().unwrap_or(&pair.decode);
    drop(decode.sent(guard));
    held.decrement_load();
}

#[tokio::test]
async fn sglang_pd_decode_reports_least_load_in_selection_metrics_and_evidence() {
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

    use crate::{
        app_context::testing::started_app_context,
        config::{PolicyConfig, RoutingMode},
        policies::Side,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::steps::shared::UpdatePoliciesStep,
    };

    let main_policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
    let mut cfg = RouterConfig::builder()
        .mode(RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        })
        .grpc_connection()
        .policy(main_policy.clone())
        .build_unchecked();
    cfg.grand_central = true;
    let ctx = Arc::new(started_app_context(cfg));
    ctx.policy_registry
        .set_side_policy(Side::Prefill, &main_policy);
    ctx.policy_registry
        .set_side_policy(Side::Decode, &main_policy);

    let make = |url: &str, role: WorkerType, rt: RuntimeType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(role)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(rt)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    let sp = make(
        "grpc://127.0.0.1:24001",
        WorkerType::Prefill,
        RuntimeType::Sglang,
    );
    let sd = make(
        "grpc://127.0.0.1:24002",
        WorkerType::Decode,
        RuntimeType::Sglang,
    );
    ctx.worker_registry.register(Arc::clone(&sp)).expect("sp");
    ctx.worker_registry.register(Arc::clone(&sd)).expect("sd");
    UpdatePoliciesStep::register(&ctx, &[sp, sd], None, false)
        .await
        .expect("register");

    async fn place_once(ctx: &AppContext) -> (Vec<String>, Vec<String>) {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let recorder = PrometheusBuilder::new().build_recorder();
        let rows = cache_trace::scope(true, async {
            let pairs = pairs_of(&ctx.worker_registry, &ctx.policy_registry);
            let placed = metrics::with_local_recorder(&recorder, || {
                select_pair(
                    &ctx.worker_registry,
                    &ctx.policy_registry,
                    MODEL,
                    &pairs,
                    None,
                    None,
                    PlacementInputs::default(),
                    Stated::nothing,
                    None,
                )
            });
            assert!(placed.is_ok(), "pair placed");
            cache_trace::captured_selections()
                .into_iter()
                .map(|r| r["policy"].as_str().unwrap_or("").to_owned())
                .collect::<Vec<_>>()
        })
        .await;
        let metrics_text = recorder.handle().render();
        let selection_lines: Vec<String> = metrics_text
            .lines()
            .filter(|l| l.starts_with("smg_worker_selection_total{"))
            .map(str::to_owned)
            .collect();
        (rows, selection_lines)
    }

    let (rows, lines) = place_once(&ctx).await;
    assert_eq!(rows, ["cache_aware", "least_load"], "evidence: {rows:?}");
    assert!(
        lines
            .iter()
            .any(|l| l.contains("worker_type=\"decode\"") && l.contains("policy=\"least_load\"")),
        "SGLang decode must count under least_load: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("worker_type=\"prefill\"") && l.contains("policy=\"cache_aware\"")),
        "SGLang prefill must stay cache_aware: {lines:?}"
    );

    let vp = make(
        "grpc://127.0.0.1:24003",
        WorkerType::Prefill,
        RuntimeType::Vllm,
    );
    ctx.worker_registry.register(Arc::clone(&vp)).expect("vp");
    UpdatePoliciesStep::register(&ctx, &[vp], None, false)
        .await
        .expect("register");

    let (mixed_rows, mixed_lines) = place_once(&ctx).await;
    assert_eq!(
        mixed_rows,
        ["cache_aware", "cache_aware"],
        "mixed evidence: {mixed_rows:?}"
    );
    assert!(
        mixed_lines
            .iter()
            .any(|l| l.contains("worker_type=\"decode\"") && l.contains("policy=\"cache_aware\"")),
        "mixed decode must return to cache_aware: {mixed_lines:?}"
    );
}
