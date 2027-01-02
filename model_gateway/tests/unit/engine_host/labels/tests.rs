use std::{cell::RefCell, sync::Arc, thread};

use openai_protocol::worker::{RuntimeType, WorkerType};
use smg_grand_central::document::PolicySpec;
use smg_worker::identity::basic::Worker;

use crate::{
    app_context::{AppContext, AppContextBuilder},
    config::{PolicyConfig, RouterConfig},
    kv_events::event_monitor::KvEventMonitor,
    policies::PolicyRegistry,
    routers::common::snapshot::{WorkerMonitor, WorkerRegistry},
};

const MODEL: &str = "llama";

thread_local! {
    static BEFORE_APPLY: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
}

/// Runs `step` on this thread right ahead of each apply of a label's spec.
pub(crate) fn watch_before_apply(step: impl Fn() + 'static) {
    BEFORE_APPLY.set(Some(Box::new(step)));
}

pub(super) fn run_before_apply() {
    BEFORE_APPLY.with_borrow(|step| {
        if let Some(step) = step {
            step();
        }
    });
}

fn started(config: &RouterConfig) -> Arc<PolicyRegistry> {
    started_over(config).0
}

fn started_over(config: &RouterConfig) -> (Arc<PolicyRegistry>, Arc<WorkerRegistry>) {
    let policies = Arc::new(PolicyRegistry::of_config(config));
    let workers = Arc::new(WorkerRegistry::new());
    let monitor = WorkerMonitor::new(Arc::clone(&workers), Arc::clone(&policies), 1, false, true);
    AppContextBuilder::start_engine_by_hand(config, None, &policies, &workers, &monitor)
        .expect("the configuration's own spec");
    (policies, workers)
}

fn round_robin() -> RouterConfig {
    let mut config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    config.grand_central = true;
    config
}

fn generation(policies: &PolicyRegistry) -> u64 {
    policies.engine().expect("an engine").spec().generation()
}

fn placing(policies: &PolicyRegistry, model: &str) -> Option<String> {
    policies.placing_profile(model)
}

fn labelled(policy: &str, model: &str) -> String {
    smg_grand_central::document::RoutingSettings::label_profile(policy, model)
}

#[tokio::test]
async fn the_first_registration_decides_a_models_policy_until_its_last_worker_leaves() {
    let policies = started(&round_robin());
    let start = generation(&policies);
    assert_eq!(placing(&policies, MODEL).as_deref(), Some("round_robin"));

    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(
        placing(&policies, MODEL),
        Some(labelled("cache_aware", MODEL))
    );
    assert_eq!(placing(&policies, "qwen").as_deref(), Some("round_robin"));
    assert_eq!(generation(&policies), start + 1);
    for spelling in ["cache_aware", "CacheAware", "CACHE_AWARE"] {
        assert_eq!(policies.label_places(MODEL, spelling), Some(true));
    }

    policies.on_worker_added(MODEL, Some("random"));
    assert_eq!(
        placing(&policies, MODEL),
        Some(labelled("cache_aware", MODEL))
    );
    assert_eq!(generation(&policies), start + 1);
    assert_eq!(policies.label_places(MODEL, "random"), Some(false));

    policies.on_model_unserved(MODEL);
    assert_eq!(placing(&policies, MODEL).as_deref(), Some("round_robin"));
    assert_eq!(generation(&policies), start + 2);

    policies.on_worker_added(MODEL, Some("random"));
    assert_eq!(placing(&policies, MODEL), Some(labelled("random", MODEL)));
    assert_eq!(generation(&policies), start + 3);
    assert_eq!(policies.classic_made_or_asked(), 0);
}

#[tokio::test]
async fn a_registration_decides_with_no_label_and_with_one_that_builds_nothing() {
    let policies = started(&round_robin());
    let start = generation(&policies);

    policies.on_worker_added(MODEL, None);
    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(placing(&policies, MODEL).as_deref(), Some("round_robin"));
    assert_eq!(policies.label_places(MODEL, "cache_aware"), Some(false));
    assert_eq!(policies.label_places(MODEL, "RoundRobin"), Some(true));

    policies.on_worker_added("phi", Some("no-such-policy"));
    assert_eq!(policies.label_places("phi", "no-such-policy"), Some(false));
    policies.on_worker_added("phi", Some("random"));
    assert_eq!(placing(&policies, "phi").as_deref(), Some("round_robin"));

    for model in [MODEL, "phi"] {
        policies.on_model_unserved(model);
    }
    assert_eq!(generation(&policies), start, "no spec was put in force");
}

#[tokio::test]
async fn a_label_of_the_settings_own_policy_gives_its_model_a_profile_of_its_own() {
    let policies = started(&round_robin());
    let start = generation(&policies);

    policies.on_worker_added("qwen", Some("RoundRobin"));
    assert_eq!(generation(&policies), start + 1);
    assert_eq!(
        placing(&policies, "qwen"),
        Some(labelled("round_robin", "qwen"))
    );
    assert_eq!(placing(&policies, MODEL).as_deref(), Some("round_robin"));
    for spelling in ["round_robin", "RoundRobin"] {
        assert_eq!(policies.label_places("qwen", spelling), Some(true));
    }
    assert_eq!(policies.label_places("qwen", "random"), Some(false));

    policies.on_model_unserved("qwen");
    assert_eq!(generation(&policies), start + 2);
    assert_eq!(placing(&policies, "qwen").as_deref(), Some("round_robin"));

    policies.on_worker_added("qw*n", Some("round_robin"));
    assert_eq!(generation(&policies), start + 2, "no spec was put in force");
    assert_eq!(placing(&policies, "qw*n").as_deref(), Some("round_robin"));
    assert_eq!(policies.label_places("qw*n", "RoundRobin"), Some(true));
    assert_eq!(policies.label_places("qw*n", "random"), Some(false));
    assert_eq!(policies.classic_made_or_asked(), 0);
}

#[tokio::test]
async fn a_refused_label_fails_alone_and_leaves_the_spec_in_force() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let policies = started(&round_robin());
    let start = generation(&policies);

    let refusals = |wanted: usize| {
        logs.assert(|lines: &[&str]| {
            let refused = "of model llama* is not applied";
            let told = lines.iter().filter(|line| line.contains(refused));
            match told.filter(|line| line.contains("WARN")).count() {
                count if count == wanted => Ok(()),
                count => Err(format!("the lines that name the refusal: {count}")),
            }
        });
    };
    policies.on_worker_added("llama*", Some("cache_aware"));
    assert_eq!(generation(&policies), start);
    refusals(1);
    logs.assert(|lines: &[&str]| {
        let refused = "Worker label policy = cache_aware of model llama* is not applied";
        match lines.iter().filter(|line| line.contains(refused)).count() {
            1 => Ok(()),
            count => Err(format!("the lines that name the label's policy: {count}")),
        }
    });

    policies.on_worker_added(MODEL, Some("random"));
    assert_eq!(placing(&policies, MODEL), Some(labelled("random", MODEL)));
    assert_eq!(generation(&policies), start + 1);

    policies.on_worker_added("llama*", Some("random"));
    refusals(1);
    policies.on_model_unserved("llama*");
    assert_eq!(generation(&policies), start + 1);

    policies.on_model_unserved(MODEL);
    assert_eq!(placing(&policies, MODEL).as_deref(), Some("round_robin"));
    assert_eq!(generation(&policies), start + 2);
}

#[tokio::test]
async fn the_text_questions_follow_each_spec_a_label_puts_in_force() {
    let policies = started(&round_robin());
    assert!(!policies.any_policy_needs_request_text(None));

    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert!(policies.any_policy_needs_request_text(None));

    policies.on_model_unserved(MODEL);
    assert!(!policies.any_policy_needs_request_text(None));
}

#[tokio::test]
async fn the_body_question_follows_each_spec_a_label_puts_in_force() {
    use crate::config::RoutingKeyOverrideConfig;

    let mut keyed = round_robin();
    keyed.routing_key_override = RoutingKeyOverrideConfig {
        enabled: true,
        ..Default::default()
    };
    for (config, label, body) in [
        (keyed, "random", [true, true, true]),
        (round_robin(), "cache_aware", [false, true, false]),
    ] {
        let policies = started(&config);
        let start = generation(&policies);
        let asked = || policies.any_policy_needs_request_body(None);
        assert_eq!(asked(), body[0], "{label}: before the label");

        policies.on_worker_added(MODEL, Some(label));
        assert_eq!(generation(&policies), start + 1, "{label}");
        assert_eq!(asked(), body[1], "{label}: behind its apply");

        policies.on_model_unserved(MODEL);
        assert_eq!(generation(&policies), start + 2, "{label}");
        assert_eq!(asked(), body[2], "{label}: behind the last leave");
    }
}

#[tokio::test]
async fn registrations_of_one_model_at_once_put_one_spec_in_force() {
    let labels = ["cache_aware", "random", "power_of_two", "least_load"];
    let policies = started(&round_robin());
    let start = generation(&policies);
    thread::scope(|scope| {
        for label in labels {
            let policies = &policies;
            scope.spawn(move || {
                policies.on_worker_added(MODEL, Some(label));
            });
        }
    });
    assert_eq!(generation(&policies), start + 1);
    let decided = placing(&policies, MODEL);
    let named = labels
        .iter()
        .filter(|label| Some(labelled(label, MODEL)) == decided);
    assert_eq!(named.count(), 1, "{decided:?}");
    let stand = labels.map(|label| policies.label_places(MODEL, label));
    assert_eq!(
        stand.iter().filter(|stands| **stands == Some(true)).count(),
        1
    );
}

#[tokio::test]
async fn a_label_puts_no_spec_in_force_where_it_binds_nothing() {
    let mut config = RouterConfig::builder()
        .prefill_decode_mode(
            vec![("grpc://prefill:1".to_owned(), None)],
            vec!["grpc://decode:1".to_owned()],
        )
        .grpc_connection()
        .build_unchecked();
    config.grand_central = true;
    let policies = started(&config);
    let start = generation(&policies);
    assert_eq!(placing(&policies, MODEL), None);

    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(generation(&policies), start);
    assert_eq!(placing(&policies, MODEL), None);
    assert_eq!(policies.label_places(MODEL, "cache_aware"), Some(false));
    policies.on_model_unserved(MODEL);
    assert_eq!(generation(&policies), start);
}

#[tokio::test]
async fn beside_a_supplied_spec_no_label_is_read() {
    let supplied = PolicySpec::preset("least_load").expect("a stock preset");
    let config = RouterConfig {
        grand_central: true,
        policy_spec: Some(supplied),
        ..RouterConfig::default()
    };
    let policies = started(&config);
    let start = generation(&policies);

    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(generation(&policies), start);
    assert_eq!(placing(&policies, MODEL).as_deref(), Some("least_load"));
    assert_eq!(policies.label_places(MODEL, "cache_aware"), Some(false));
    assert_eq!(policies.label_places(MODEL, "least_load"), Some(true));
    policies.on_model_unserved(MODEL);
    assert_eq!(generation(&policies), start);
}

#[tokio::test]
async fn under_the_classic_policies_a_label_builds_its_policy_object() {
    let config = RouterConfig::builder()
        .grand_central(false)
        .round_robin_policy()
        .build_unchecked();
    let policies = PolicyRegistry::of_config(&config);
    let policy = policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(policy.name(), "cache_aware");
    assert_eq!(policies.label_places(MODEL, "cache_aware"), None);
    assert_eq!(placing(&policies, MODEL), None);
}

#[tokio::test]
async fn a_spec_a_label_puts_in_force_publishes_the_worker_lists_again() {
    use openai_protocol::worker::RuntimeType;
    use smg_worker::registry::Generation;

    use crate::routers::common::{
        placement::{select_single, PlacementInputs, Stated},
        snapshot::{test_support::grpc_worker, RoutingPool, WorkerRegistryExt},
    };

    const STAYS: &str = "qwen";
    const UNSERVED: &str = "phi";
    let (policies, workers) = started_over(&round_robin());
    let worker = grpc_worker("grpc://stays:9000", STAYS, RuntimeType::Vllm, &[]);
    workers.register(worker).expect("a worker");
    let pool = RoutingPool::GrpcPipelineRegular;
    let place = || {
        let asked = |model| {
            let inputs = PlacementInputs::default();
            let nothing = Stated::nothing;
            select_single(&workers, &policies, model, pool, None, inputs, nothing)
        };
        assert!(asked(STAYS).is_ok(), "a worker");
        assert!(asked(UNSERVED).is_err(), "no worker");
    };
    let cell = |model| format!("{:?}", workers.get_routing_snapshot(model).lent(pool).cell);

    place();
    let published = workers.get_routing_snapshot(STAYS);
    assert!(cell(STAYS).contains("values: 1,"), "{}", cell(STAYS));
    policies.on_worker_added(STAYS, None);
    let stands = workers.get_routing_snapshot(STAYS);
    assert!(Arc::ptr_eq(&published, &stands), "no spec, no publish");

    for _ in 0..2 {
        policies.on_worker_added(MODEL, Some("cache_aware"));
        assert!(cell(STAYS).contains("values: 0,"), "{}", cell(STAYS));
        place();
        policies.on_model_unserved(MODEL);
        place();
    }
    let now = workers.get_routing_snapshot(STAYS);
    assert!(!Arc::ptr_eq(&published, &now), "a new value");
    let same_list = Arc::ptr_eq(published.members(), now.members());
    assert!(same_list, "over the list it held");
    assert!(cell(STAYS).contains("values: 1,"), "{}", cell(STAYS));
    assert!(cell(UNSERVED).contains("values: 0,"), "{}", cell(UNSERVED));
}

#[tokio::test]
async fn a_model_no_worker_serves_is_not_found_before_and_behind_a_labels_spec() {
    use axum::http::StatusCode;
    use openai_protocol::chat::ChatCompletionRequest;

    use crate::{
        app_context::{testing::app_context_for_tests, AppContext},
        middleware::{TenantKey, TenantRequestMeta},
        routers::{
            common::snapshot::{RoutingPool, WorkerRegistryExt},
            router::Router,
            RouterTrait,
        },
    };

    const UNSERVED: &str = "phi";
    let config = round_robin();
    let (policies, workers) = started_over(&config);
    let made = app_context_for_tests(config, Arc::clone(&workers));
    let mut context = AppContext::clone(&made);
    context.policy_registry = Arc::clone(&policies);
    let router = Router::new(&Arc::new(context)).await.expect("a router");
    let tenant = TenantRequestMeta::new(TenantKey::new("a-tenant"));
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": UNSERVED,
        "messages": [{"role": "user", "content": "hello"}],
    }))
    .expect("a chat request");
    let request = Arc::new(request);

    for labelled in [false, true] {
        if labelled {
            let start = generation(&policies);
            policies.on_worker_added(MODEL, Some("cache_aware"));
            assert_eq!(generation(&policies), start + 1, "a label's spec");
        }
        let asked = Arc::clone(&request);
        let response = router.route_chat(None, &tenant, asked, UNSERVED).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX);
        let body = body.await.expect("the answer's body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("JSON");
        assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    }
    let unserved = workers.get_routing_snapshot(UNSERVED);
    let kept = format!("{:?}", unserved.lent(RoutingPool::HttpRegular).cell);
    assert!(kept.contains("values: 0,"), "{kept}");
}

#[tokio::test]
async fn a_label_whose_spec_first_reads_sent_prefixes_lends_the_trees() {
    use openai_protocol::worker::RuntimeType;

    use crate::routers::common::{
        placement::{select_single, PlacementInputs, Stated},
        snapshot::{test_support::grpc_worker, RoutingPool},
    };

    let (policies, workers) = started_over(&round_robin());
    assert!(policies.lent_trees().is_none(), "the start's spec");
    policies.on_worker_added("qwen", Some("random"));
    assert!(policies.lent_trees().is_none(), "a label that reads none");

    for at in 0..4 {
        let url = format!("grpc://w{at}:9000");
        let worker = grpc_worker(&url, MODEL, RuntimeType::Vllm, &[]);
        workers.register(worker).expect("a worker");
    }
    policies.on_worker_added(MODEL, Some("cache_aware"));
    let trees = policies.lent_trees().expect("the label's spec lent them");
    assert_eq!(trees.follows(), generation(&policies));
    let turn = |said: &[u32]| {
        let inputs = PlacementInputs {
            tokens: Some(said),
            ..PlacementInputs::default()
        };
        let pool = RoutingPool::GrpcPipelineRegular;
        let placed = select_single(
            &workers,
            &policies,
            MODEL,
            pool,
            None,
            inputs,
            Stated::nothing,
        );
        placed.expect("a worker").into_worker().url().to_owned()
    };
    let mut said: Vec<u32> = (0..256).collect();
    let first = turn(&said);
    for next in 1..8_u32 {
        said.extend(next * 1_000_000..next * 1_000_000 + 16);
        assert_eq!(turn(&said), first, "turn {next}");
    }
    let tree = trees.token_tree(MODEL);
    let held: Vec<String> = tree.get_tenant_token_counts().into_keys().collect();
    assert_eq!(held, [first.as_str()]);
}

#[tokio::test]
async fn trees_the_start_lent_follow_each_spec_a_label_puts_in_force() {
    use crate::config::types::PolicyConfig;

    let mut config = RouterConfig {
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        ..RouterConfig::default()
    };
    config.grand_central = true;
    let policies = started(&config);
    let start = generation(&policies);
    let trees = policies.lent_trees().expect("the start lent them");
    assert_eq!(trees.follows(), start);
    let tree = trees.token_tree(MODEL);

    policies.on_worker_added("qwen", Some("random"));
    assert_eq!(generation(&policies), start + 1);
    let lent = policies.lent_trees().expect("the trees stand");
    assert!(Arc::ptr_eq(&lent, &trees), "one owner");
    assert_eq!(trees.follows(), start + 1, "the label's spec");
    assert!(
        Arc::ptr_eq(&trees.token_tree(MODEL), &tree),
        "its entry stands"
    );

    policies.on_model_unserved("qwen");
    assert_eq!(generation(&policies), start + 2);
    assert_eq!(trees.follows(), start + 2, "the spec without the label");
    assert!(Arc::ptr_eq(&trees.token_tree(MODEL), &tree));
}

#[tokio::test]
async fn trees_a_label_lent_stand_while_the_label_leaves_and_comes_again() {
    let policies = started(&round_robin());
    let engine = policies.engine().expect("an engine");
    let block_size = engine.spec().block_size();
    assert!(policies.lent_trees().is_none(), "the start's spec");

    policies.on_worker_added(MODEL, Some("cache_aware"));
    let trees = policies.lent_trees().expect("the label's spec lent them");
    assert_eq!(trees.follows(), generation(&policies));
    assert_eq!(engine.spec().block_size(), block_size);
    assert!(trees.pages_by(block_size), "the settings' one block size");
    let tree = trees.token_tree(MODEL);
    let prompt: Vec<u32> = (0..64).collect();
    tree.insert_tokens(&prompt, "http://holder:8000");

    policies.on_model_unserved(MODEL);
    assert_eq!(trees.follows(), generation(&policies), "without the label");
    assert_eq!(engine.spec().block_size(), block_size);
    assert!(trees.pages_by(block_size));

    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(trees.follows(), generation(&policies), "the label again");
    assert_eq!(engine.spec().block_size(), block_size);
    assert!(trees.pages_by(block_size));
    let again = trees.token_tree(MODEL);
    assert!(Arc::ptr_eq(&again, &tree), "the tree it was");
    assert_eq!(again.total_token_size(), 64, "with its prompt");
}

/// The engine requires a strictly higher generation.
#[tokio::test]
async fn a_refused_apply_puts_the_trees_back_under_the_document_they_followed() {
    use std::collections::BTreeMap;

    use smg_grand_central::stages::StageRegistry;

    use crate::config::types::PolicyConfig;

    let mut config = RouterConfig {
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        ..RouterConfig::default()
    };
    config.grand_central = true;
    let policies = started(&config);
    let start = generation(&policies);
    let trees = policies.lent_trees().expect("the start lent them");
    assert_eq!(trees.follows(), start);

    // Manual apply at `u64::MAX` leaves trees on the startup document and forces the next refusal.
    let (_, last) = config
        .hosted_policy_with_labels(&BTreeMap::new(), u64::MAX, &StageRegistry::builtin())
        .expect("the settings' own spec");
    let engine = policies.engine().expect("an engine");
    assert!(engine.apply(last).is_ok(), "a higher number");
    assert_eq!(generation(&policies), u64::MAX);

    policies.on_worker_added("qwen", Some("random"));
    assert_eq!(
        generation(&policies),
        u64::MAX,
        "the label's spec is refused"
    );
    assert_eq!(placing(&policies, "qwen").as_deref(), Some("cache_aware"));
    assert_eq!(
        trees.follows(),
        start,
        "back under the document they followed"
    );
}

/// Using the profile name would add per-model values to the selection metric's `policy` label.
#[tokio::test]
async fn a_labelled_models_request_is_counted_and_traced_under_its_labels_policy() {
    use openai_protocol::worker::RuntimeType;

    use crate::{
        observability::{cache_trace, metrics::test_support::render_with_recorder},
        routers::common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::{test_support::grpc_worker, RoutingPool},
        },
    };

    const OTHER: &str = "qwen";
    let (policies, workers) = started_over(&round_robin());
    for (url, model) in [
        ("grpc://labelled:9000", MODEL),
        ("grpc://other:9000", OTHER),
    ] {
        let worker = grpc_worker(url, model, RuntimeType::Vllm, &[]);
        workers.register(worker).expect("a worker");
    }
    policies.on_worker_added(MODEL, Some("random"));
    assert_eq!(placing(&policies, MODEL), Some(labelled("random", MODEL)));

    let pool = RoutingPool::GrpcPipelineRegular;
    let (rendered, rows) = cache_trace::scope(true, async {
        let rendered = render_with_recorder(|| {
            for model in [MODEL, OTHER] {
                let inputs = PlacementInputs::default();
                let nothing = Stated::nothing;
                let placed = select_single(&workers, &policies, model, pool, None, inputs, nothing);
                assert!(placed.is_ok(), "{model}: a worker");
            }
        });
        (rendered, cache_trace::captured_selections())
    })
    .await;
    let named: Vec<_> = rows.iter().map(|row| row["policy"].as_str()).collect();
    assert_eq!(named, [Some("random"), Some("round_robin")]);
    for (model, policy) in [(MODEL, "random"), (OTHER, "round_robin")] {
        let series = format!("model=\"{model}\",policy=\"{policy}\"}} 1");
        assert!(rendered.contains(&series), "{series}:\n{rendered}");
    }
    assert!(!rendered.contains("random:"), "{rendered}");
}

#[tokio::test]
async fn live_pd_workers_drive_engine_aware_defaults_without_altering_supplied_specs() {
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, RuntimeType, WorkerType},
    };
    use smg_grand_central::{document::OverloadSwitch, engine::Phase};
    use smg_worker::{
        identity::basic::{ConnectionMode, Worker},
        jobs::WorkerJobAsker,
    };
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use crate::{
        app_context::{testing::started_app_context, AppContext},
        config::{PolicyConfig, RoutingMode},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::steps::{
            local::{create_worker_removal_workflow_data, RemoveFromPolicyRegistryStep},
            shared::UpdatePoliciesStep,
        },
    };

    let pd_worker = |url: &str, role: WorkerType, runtime: RuntimeType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(role)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    let pd_ctx = |policy_spec: Option<PolicySpec>| -> Arc<AppContext> {
        let mut config = RouterConfig::builder()
            .mode(RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            })
            .grpc_connection()
            .policy(if policy_spec.is_some() {
                RouterConfig::default().policy
            } else {
                PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
            })
            .build_unchecked();
        config.grand_central = true;
        config.policy_spec = policy_spec;
        Arc::new(started_app_context(config))
    };
    let add = |ctx: &Arc<AppContext>, w: Arc<dyn Worker>| {
        let ctx = Arc::clone(ctx);
        async move {
            ctx.worker_registry.register(Arc::clone(&w)).expect("reg");
            UpdatePoliciesStep::register(&ctx, &[w], None, false)
                .await
                .expect("register");
        }
    };
    let remove = |ctx: &Arc<AppContext>, w: Arc<dyn Worker>| {
        let ctx = Arc::clone(ctx);
        async move {
            let url = w.url().to_string();
            ctx.worker_registry.remove_by_url(&url);
            let mut data = create_worker_removal_workflow_data(
                url.clone(),
                None,
                Arc::clone(&ctx),
                WorkerJobAsker::Api,
            );
            data.worker_urls = vec![url];
            data.actual_workers_to_remove = Some(vec![w]);
            let mut wf = WorkflowContext::new(WorkflowInstanceId::new(), data);
            RemoveFromPolicyRegistryStep
                .execute(&mut wf)
                .await
                .expect("remove");
        }
    };
    let has_overload_limits = |ctx: &AppContext| {
        ctx.policy_registry
            .engine()
            .expect("engine")
            .spec()
            .overload_switch()
            == OverloadSwitch::On
    };
    let decode_scorers = |ctx: &AppContext| -> Vec<&'static str> {
        let spec = ctx.policy_registry.engine().expect("engine").spec();
        let (_, profile) = spec
            .engine()
            .profile_for(MODEL, Phase::Decode)
            .expect("decode profile");
        profile.scorers.iter().map(|w| w.scorer.name()).collect()
    };

    // SGLang PD drops worker_load_pd_pair AND drops decode prefix-affinity.
    let sglang_ctx = pd_ctx(None);
    let sp = pd_worker(
        "grpc://127.0.0.1:21001",
        WorkerType::Prefill,
        RuntimeType::Sglang,
    );
    let sd = pd_worker(
        "grpc://127.0.0.1:25001",
        WorkerType::Decode,
        RuntimeType::Sglang,
    );
    add(&sglang_ctx, Arc::clone(&sp)).await;
    add(&sglang_ctx, Arc::clone(&sd)).await;
    assert!(
        !has_overload_limits(&sglang_ctx),
        "SGLang PD drops worker_load_pd_pair"
    );
    assert_eq!(decode_scorers(&sglang_ctx), ["least-load"]);
    assert!(sglang_ctx
        .policy_registry
        .worker_needs_kv_events(sp.as_ref()));
    assert!(
        !sglang_ctx
            .policy_registry
            .worker_needs_kv_events(sd.as_ref()),
        "SGLang PD drops decode prefix-affinity"
    );

    // Mixed SGLang + vLLM restores worker_load_pd_pair and decode prefix-affinity; removing vLLM reverts.
    let vp = pd_worker(
        "grpc://127.0.0.1:21002",
        WorkerType::Prefill,
        RuntimeType::Vllm,
    );
    add(&sglang_ctx, Arc::clone(&vp)).await;
    assert!(
        has_overload_limits(&sglang_ctx),
        "mixed pool keeps worker_load_pd_pair"
    );
    assert_eq!(
        decode_scorers(&sglang_ctx),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert!(sglang_ctx
        .policy_registry
        .worker_needs_kv_events(sd.as_ref()));
    remove(&sglang_ctx, Arc::clone(&vp)).await;
    assert!(
        !has_overload_limits(&sglang_ctx),
        "homogeneous SGLang restored"
    );
    assert_eq!(decode_scorers(&sglang_ctx), ["least-load"]);
    assert!(!sglang_ctx
        .policy_registry
        .worker_needs_kv_events(sd.as_ref()));

    // Mixed SGLang + TokenSpeed also retains worker_load_pd_pair.
    let td_mix = pd_worker(
        "grpc://127.0.0.1:25002",
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
    );
    add(&sglang_ctx, Arc::clone(&td_mix)).await;
    assert!(
        has_overload_limits(&sglang_ctx),
        "SGLang + TokenSpeed is mixed"
    );
    assert!(sglang_ctx
        .policy_registry
        .worker_needs_kv_events(sd.as_ref()));

    // TokenSpeed PD drops worker_load_pd_pair AND keeps decode prefix-affinity.
    let ts_ctx = pd_ctx(None);
    let tp = pd_worker(
        "grpc://127.0.0.1:21011",
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
    );
    let td = pd_worker(
        "grpc://127.0.0.1:25011",
        WorkerType::Decode,
        RuntimeType::TokenSpeed,
    );
    add(&ts_ctx, Arc::clone(&tp)).await;
    add(&ts_ctx, Arc::clone(&td)).await;
    assert!(
        !has_overload_limits(&ts_ctx),
        "TokenSpeed PD drops worker_load_pd_pair"
    );
    assert_eq!(
        decode_scorers(&ts_ctx),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert!(ts_ctx.policy_registry.worker_needs_kv_events(tp.as_ref()));
    assert!(
        ts_ctx.policy_registry.worker_needs_kv_events(td.as_ref()),
        "TokenSpeed PD keeps decode prefix-affinity"
    );

    // vLLM PD and Unspecified PD retain worker_load_pd_pair and decode prefix-affinity.
    for runtime in [RuntimeType::Vllm, RuntimeType::Unspecified] {
        let ctx = pd_ctx(None);
        let p = pd_worker("grpc://127.0.0.1:21021", WorkerType::Prefill, runtime);
        let d = pd_worker("grpc://127.0.0.1:25021", WorkerType::Decode, runtime);
        add(&ctx, Arc::clone(&p)).await;
        add(&ctx, Arc::clone(&d)).await;
        assert!(
            has_overload_limits(&ctx),
            "{runtime} PD retains worker_load_pd_pair"
        );
        assert_eq!(
            decode_scorers(&ctx),
            ["prefix-affinity", "kv-pressure", "least-load"]
        );
        assert!(ctx.policy_registry.worker_needs_kv_events(d.as_ref()));
    }

    // Explicit operator PolicySpec is never altered when SGLang PD workers register.
    let supplied_doc = RouterConfig {
        grand_central: true,
        connection_mode: ConnectionMode::Grpc,
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        ..RouterConfig::default()
    }
    .policy_document()
    .expect("default pd spec with worker_load_pd_pair");
    let supplied_ctx = pd_ctx(Some(supplied_doc));
    let start_gen = generation(&supplied_ctx.policy_registry);
    let sp2 = pd_worker(
        "grpc://127.0.0.1:21031",
        WorkerType::Prefill,
        RuntimeType::Sglang,
    );
    let sd2 = pd_worker(
        "grpc://127.0.0.1:25031",
        WorkerType::Decode,
        RuntimeType::Sglang,
    );
    add(&supplied_ctx, Arc::clone(&sp2)).await;
    add(&supplied_ctx, Arc::clone(&sd2)).await;
    assert_eq!(generation(&supplied_ctx.policy_registry), start_gen);
    assert!(has_overload_limits(&supplied_ctx));
    assert!(supplied_ctx
        .policy_registry
        .worker_needs_kv_events(sd2.as_ref()));

    // Removing all PD workers reverts to default, and single-pool defaults stay untouched.
    remove(&ts_ctx, Arc::clone(&tp)).await;
    remove(&ts_ctx, Arc::clone(&td)).await;
    assert!(has_overload_limits(&ts_ctx), "empty PD pool reverts");

    let mut regular_cfg = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .build_unchecked();
    regular_cfg.grand_central = true;
    let regular_ctx = Arc::new(started_app_context(regular_cfg));
    let reg_gen = generation(&regular_ctx.policy_registry);
    let rw = pd_worker(
        "grpc://127.0.0.1:21041",
        WorkerType::Regular,
        RuntimeType::Sglang,
    );
    add(&regular_ctx, rw).await;
    assert_eq!(generation(&regular_ctx.policy_registry), reg_gen);
    assert!(!has_overload_limits(&regular_ctx));
}

fn monitored_pd_ctx(policy: PolicyConfig) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
    use crate::{app_context::testing::started_app_context, config::RoutingMode};

    let mut cfg = RouterConfig::builder()
        .mode(RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        })
        .grpc_connection()
        .policy(policy)
        .build_unchecked();
    cfg.grand_central = true;
    cfg.enable_igw = true;
    let mut ctx = started_app_context(cfg);
    let loads = Arc::new(WorkerMonitor::new(
        Arc::clone(&ctx.worker_registry),
        Arc::clone(&ctx.policy_registry),
        1,
        false,
        false,
    ));
    let events = Arc::new(KvEventMonitor::new());
    events.set_worker_registry(&ctx.worker_registry);
    ctx.worker_monitor = Some(loads);
    ctx.kv_event_monitor = Some(Arc::clone(&events));
    (Arc::new(ctx), events)
}

fn make_grpc_worker(
    url: &str,
    model: &str,
    role: WorkerType,
    rt: RuntimeType,
    shadow: bool,
) -> Arc<dyn Worker> {
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::{identity::basic::ConnectionMode, labels::SHADOW_LABEL};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut builder = BasicWorkerBuilder::new(url)
        .worker_type(role)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(rt)
        .model(ModelCard::new(model))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if shadow {
        builder = builder.label(SHADOW_LABEL, "canary");
    }
    Arc::new(builder.build())
}

async fn register_pd_worker(ctx: &Arc<AppContext>, w: Arc<dyn Worker>, hint: Option<&'static str>) {
    use crate::workflow::steps::shared::UpdatePoliciesStep;

    ctx.worker_registry.register(Arc::clone(&w)).expect("reg");
    UpdatePoliciesStep::register(ctx, &[w], hint, false)
        .await
        .expect("register");
}

async fn remove_pd_worker(ctx: &Arc<AppContext>, w: Arc<dyn Worker>) {
    use smg_worker::jobs::WorkerJobAsker;
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use crate::workflow::steps::local::{
        create_worker_removal_workflow_data, RemoveFromPolicyRegistryStep,
    };

    let url = w.url().to_string();
    ctx.worker_registry.remove_by_url(&url);
    let mut data = create_worker_removal_workflow_data(
        url.clone(),
        None,
        Arc::clone(ctx),
        WorkerJobAsker::Api,
    );
    data.worker_urls = vec![url];
    data.actual_workers_to_remove = Some(vec![w]);
    let mut wf = WorkflowContext::new(WorkflowInstanceId::new(), data);
    RemoveFromPolicyRegistryStep
        .execute(&mut wf)
        .await
        .expect("remove");
}

#[tokio::test]
async fn shadow_vllm_pd_worker_leaves_sglang_pd_homogeneous() {
    use smg_grand_central::{document::OverloadSwitch, engine::Phase};

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sp = make_grpc_worker(
        "grpc://127.0.0.1:22001",
        MODEL,
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:22002",
        MODEL,
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    let shadow_vllm = make_grpc_worker(
        "grpc://127.0.0.1:22003",
        MODEL,
        WorkerType::Prefill,
        RuntimeType::Vllm,
        true,
    );
    register_pd_worker(&ctx, sp, None).await;
    register_pd_worker(&ctx, sd, None).await;
    register_pd_worker(&ctx, shadow_vllm, None).await;

    let spec = ctx.policy_registry.engine().expect("engine").spec();
    assert_ne!(
        spec.overload_switch(),
        OverloadSwitch::On,
        "shadow vLLM worker must not make SGLang PD mixed"
    );
    let (_, profile) = spec
        .engine()
        .profile_for(MODEL, Phase::Decode)
        .expect("decode profile");
    let scorers: Vec<&str> = profile.scorers.iter().map(|w| w.scorer.name()).collect();
    assert_eq!(scorers, ["least-load"]);
    monitor.stop().await;
}

#[tokio::test]
async fn mixed_epd_with_vllm_encode_worker_retains_overload_limits() {
    use smg_grand_central::{document::OverloadSwitch, engine::Phase};

    use crate::{app_context::testing::started_app_context, config::RoutingMode};

    let epd_ctx = |startup: Option<RuntimeType>| -> Arc<AppContext> {
        let mut cfg = RouterConfig::builder()
            .mode(RoutingMode::EncodePrefillDecode {
                encode_urls: Vec::new(),
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            })
            .grpc_connection()
            .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
            .build_unchecked();
        cfg.grand_central = true;
        cfg.startup_worker_runtime_type = startup;
        Arc::new(started_app_context(cfg))
    };
    let has_overload = |ctx: &AppContext| {
        ctx.policy_registry
            .engine()
            .expect("engine")
            .spec()
            .overload_switch()
            == OverloadSwitch::On
    };
    let decode_scorers = |ctx: &AppContext| -> Vec<&'static str> {
        let spec = ctx.policy_registry.engine().expect("engine").spec();
        let (_, profile) = spec
            .engine()
            .profile_for(MODEL, Phase::Decode)
            .expect("decode profile");
        profile.scorers.iter().map(|w| w.scorer.name()).collect()
    };

    let epd = epd_ctx(None);
    let se = make_grpc_worker(
        "grpc://127.0.0.1:22101",
        MODEL,
        WorkerType::Encode,
        RuntimeType::Sglang,
        false,
    );
    let ep = make_grpc_worker(
        "grpc://127.0.0.1:22102",
        MODEL,
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    let ed = make_grpc_worker(
        "grpc://127.0.0.1:22103",
        MODEL,
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&epd, se, None).await;
    register_pd_worker(&epd, ep, None).await;
    register_pd_worker(&epd, ed, None).await;
    assert!(
        !has_overload(&epd),
        "homogeneous SGLang EPD drops worker_load_epd"
    );
    assert_eq!(decode_scorers(&epd), ["least-load"]);

    let ve = make_grpc_worker(
        "grpc://127.0.0.1:22104",
        MODEL,
        WorkerType::Encode,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&epd, Arc::clone(&ve), None).await;
    assert!(
        has_overload(&epd),
        "vLLM Encode + SGLang PD is a mixed EPD pool and must keep worker_load_epd"
    );
    assert_eq!(
        decode_scorers(&epd),
        ["prefix-affinity", "kv-pressure", "least-load"]
    );

    remove_pd_worker(&epd, ve).await;
    assert!(
        !has_overload(&epd),
        "removing vLLM Encode restores homogeneous SGLang EPD"
    );
    assert_eq!(decode_scorers(&epd), ["least-load"]);

    let epd_sglang_start = epd_ctx(Some(RuntimeType::Sglang));
    assert!(!has_overload(&epd_sglang_start));
    let ve_only = make_grpc_worker(
        "grpc://127.0.0.1:22105",
        MODEL,
        WorkerType::Encode,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&epd_sglang_start, ve_only, None).await;
    assert!(
        has_overload(&epd_sglang_start),
        "vLLM Encode worker must override startup SGLang runtime on EPD"
    );
}

#[tokio::test]
async fn pd_removal_with_unserved_label_reconciles_decode_stream() {
    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23001",
        "model-d",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&sd), None).await;
    assert!(monitor.get_indexer("model-d").is_none());
    let slot_loads = monitor.slot_ids_for_test(sd.url()).await.0.expect("Loads");

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23002",
        "model-v",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&vp), Some("round_robin")).await;
    assert!(monitor.get_indexer("model-d").is_some());
    let slot_mixed = monitor.slot_ids_for_test(sd.url()).await.0.expect("Events");
    assert_ne!(slot_mixed, slot_loads);

    remove_pd_worker(&ctx, vp).await;
    assert!(
        monitor.get_indexer("model-d").is_none(),
        "removing labelled vLLM worker must downgrade SGLang decode back to Loads"
    );
    let slot_after = monitor.slot_ids_for_test(sd.url()).await.0.expect("Loads");
    assert_ne!(slot_after, slot_mixed);
    monitor.stop().await;
}

#[tokio::test]
async fn shadow_update_with_unserved_label_reconciles_decode_stream() {
    use openai_protocol::worker::WorkerUpdateRequest;
    use smg_worker::jobs::WorkerJobAsker;
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use crate::workflow::steps::local::{
        create_worker_update_workflow_data, UpdatePoliciesForWorkerStep,
    };

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23003",
        "model-d",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sd, None).await;
    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23004",
        "model-v2",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&ctx, vp, Some("round_robin")).await;
    assert!(monitor.get_indexer("model-d").is_some());

    let vp_shadow = make_grpc_worker(
        "grpc://127.0.0.1:23004",
        "model-v2",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        true,
    );
    ctx.worker_registry
        .register_or_replace_clearing_drain(Arc::clone(&vp_shadow));
    let mut udata = create_worker_update_workflow_data(
        vp_shadow.url().to_string(),
        WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        Arc::clone(&ctx),
        WorkerJobAsker::Api,
    );
    udata.updated_workers = Some(vec![vp_shadow]);
    let mut uwf = WorkflowContext::new(WorkflowInstanceId::new(), udata);
    UpdatePoliciesForWorkerStep
        .execute(&mut uwf)
        .await
        .expect("update");
    assert!(
        monitor.get_indexer("model-d").is_none(),
        "shadowing labelled vLLM worker must downgrade SGLang decode back to Loads"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn concurrent_on_worker_added_still_reconciles_pd_streams() {
    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23005",
        "model-d",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sd, None).await;
    assert!(monitor.get_indexer("model-d").is_none());

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23006",
        "model-v3",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    ctx.worker_registry
        .register(Arc::clone(&vp))
        .expect("reg vp");
    ctx.policy_registry
        .on_worker_added("model-other", Some("round_robin"));
    assert!(monitor.get_indexer("model-d").is_none());

    UpdatePoliciesStep::register(&ctx, &[vp], None, false)
        .await
        .expect("register");
    assert!(
        monitor.get_indexer("model-d").is_some(),
        "UpdatePoliciesStep must reconcile even when concurrent on_worker_added committed mixed"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn cancelled_update_policies_step_reconciles_pd_without_manual_sync() {
    use std::{future::Future, task::Context, time::Duration};

    use futures::task::noop_waker_ref;
    use tokio::{task::yield_now, time::timeout};

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23011",
        "model-d",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sd, None).await;
    assert!(monitor.get_indexer("model-d").is_none());

    let old_p = make_grpc_worker(
        "grpc://127.0.0.1:23012",
        "model-p",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&old_p), None).await;
    let hold = monitor.hold_reservation(old_p.url()).await;

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23012",
        "model-p",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    ctx.worker_registry
        .register_or_replace_clearing_drain(Arc::clone(&vp));
    let workers = vec![vp];
    let mut step = Box::pin(UpdatePoliciesStep::register(&ctx, &workers, None, false));
    {
        let mut cx = Context::from_waker(noop_waker_ref());
        assert!(
            Future::poll(step.as_mut(), &mut cx).is_pending(),
            "register commits mixed spec then suspends in start_kv_stream"
        );
    }
    drop(step);
    yield_now().await;
    drop(hold);

    timeout(Duration::from_secs(1), async {
        while monitor.get_indexer("model-d").is_none() {
            yield_now().await;
        }
    })
    .await
    .expect("detached PD sync must reconcile decode stream without manual sync or another change");
    monitor.stop().await;
}

#[tokio::test]
async fn pd_runtime_transition_warns_when_shed_loses_default_limits() {
    use crate::{
        app_context::testing::started_app_context,
        config::RoutingMode,
        observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    };

    let pd_cfg = |startup: Option<RuntimeType>| {
        let mut cfg = RouterConfig::builder()
            .mode(RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            })
            .grpc_connection()
            .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
            .worker_overload_shed(true)
            .build_unchecked();
        cfg.grand_central = true;
        cfg.enable_igw = true;
        cfg.startup_worker_runtime_type = startup;
        cfg
    };
    let shed_lines = |logs: &LinesAtWarnOrAbove| -> Vec<String> {
        logs.lines()
            .into_iter()
            .map(|(_, line)| line)
            .filter(|line| line.contains("--worker-overload-shed has no overload limit"))
            .collect()
    };

    let ctx = Arc::new(started_app_context(pd_cfg(None)));
    let logs = LinesAtWarnOrAbove::default();
    let _guard = test_subscriber(logs.clone());

    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23101",
        "model-shed",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sd, None).await;
    assert_eq!(
        shed_lines(&logs).len(),
        1,
        "transition to SGLang PD must warn when --worker-overload-shed loses default limits"
    );

    let reg = make_grpc_worker(
        "grpc://127.0.0.1:23102",
        "model-labeled",
        WorkerType::Regular,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, reg, Some("round_robin")).await;
    assert_eq!(
        shed_lines(&logs).len(),
        1,
        "same-runtime label apply must not duplicate the shed warning"
    );

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23103",
        "model-shed",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&vp), None).await;
    assert_eq!(
        shed_lines(&logs).len(),
        1,
        "transition to mixed PD restores default limits and must not warn"
    );

    remove_pd_worker(&ctx, vp).await;
    assert_eq!(
        shed_lines(&logs).len(),
        2,
        "returning to homogeneous SGLang PD must warn again"
    );

    let mut ts_cfg = pd_cfg(None);
    ts_cfg.enable_igw = false;
    let ts_ctx = Arc::new(started_app_context(ts_cfg));
    assert_eq!(
        shed_lines(&logs).len(),
        2,
        "pure PD startup with unknown runtime keeps default limits and must not warn"
    );
    let ts_w = make_grpc_worker(
        "grpc://127.0.0.1:23104",
        "model-ts",
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        false,
    );
    register_pd_worker(&ts_ctx, ts_w, None).await;
    assert_eq!(
        shed_lines(&logs).len(),
        3,
        "transition to TokenSpeed PD must also warn when --worker-overload-shed loses default limits"
    );

    let zmq_ctx = Arc::new(started_app_context(pd_cfg(Some(RuntimeType::Sglang))));
    let after_zmq_start = shed_lines(&logs).len();
    assert_eq!(
        after_zmq_start, 4,
        "startup-pinned SGLang runtime warns once at startup"
    );
    let zmq_w = make_grpc_worker(
        "grpc://127.0.0.1:23105",
        "model-zmq",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&zmq_ctx, zmq_w, Some("round_robin")).await;
    assert_eq!(
        shed_lines(&logs).len(),
        after_zmq_start,
        "startup-pinned SGLang runtime must not warn again when SGLang worker registers with a label"
    );
}

#[tokio::test]
async fn concurrent_follow_spec_does_not_strand_cache_aware_label_on_loads() {
    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::RoundRobin);
    let w_reg = make_grpc_worker(
        "grpc://127.0.0.1:23021",
        "model-r",
        WorkerType::Regular,
        RuntimeType::Sglang,
        false,
    );
    ctx.worker_registry
        .register(Arc::clone(&w_reg))
        .expect("reg w_reg");

    let sp = make_grpc_worker(
        "grpc://127.0.0.1:23022",
        "model-p",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sp, None).await;
    assert!(monitor.slot_ids_for_test(w_reg.url()).await.0.is_some());
    assert!(monitor.get_indexer("model-r").is_none());

    UpdatePoliciesStep::register(&ctx, &[w_reg], Some("cache_aware"), false)
        .await
        .expect("register");
    assert!(
        monitor.get_indexer("model-r").is_some(),
        "on_worker_added label apply must upgrade w_reg from Loads to Events"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn worker_events_skips_local_registered_pd_sync_but_reconciles_mesh_and_removed() {
    use std::time::Duration;

    use openai_protocol::model_card::ModelCard;
    use smg_worker::{identity::basic::ConnectionMode, registry::RemoteWorkerState};
    use tokio::{task::yield_now, time::timeout};

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            tokenizer_registration::TokenizerLoadFailure,
            worker_events::spawn_worker_event_reactions,
        },
    };

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    assert!(ctx.tokenizer_load_failures.record(
        "fence-startup",
        TokenizerLoadFailure::Failed("f".to_owned())
    ));
    let fence_old = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:23099")
            .model(ModelCard::new("fence-old"))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    ctx.worker_registry.register(fence_old).expect("reg fence");
    assert!(ctx
        .tokenizer_load_failures
        .record("fence-old", TokenizerLoadFailure::Failed("f".to_owned())));
    spawn_worker_event_reactions(&ctx);
    timeout(Duration::from_secs(5), async {
        while ctx.tokenizer_load_failures.get("fence-startup").is_some() {
            yield_now().await;
        }
    })
    .await
    .expect("startup walk finished");

    let w_reg = make_grpc_worker(
        "grpc://127.0.0.1:23032",
        "model-r2",
        WorkerType::Regular,
        RuntimeType::Sglang,
        false,
    );
    let sp = make_grpc_worker(
        "grpc://127.0.0.1:23031",
        "model-p",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    ctx.worker_registry
        .register(Arc::clone(&w_reg))
        .expect("reg w_reg");
    ctx.worker_registry.register(sp).expect("reg sp");

    let fence_new = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:23099")
            .model(ModelCard::new("fence-new"))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    ctx.worker_registry
        .register_or_replace_clearing_drain(fence_new);
    timeout(Duration::from_secs(5), async {
        while ctx.tokenizer_load_failures.get("fence-old").is_some() {
            yield_now().await;
        }
    })
    .await
    .expect("worker_events processed local Registered and Replaced");

    assert!(
        monitor.slot_ids_for_test(w_reg.url()).await.0.is_none(),
        "worker_events must not open a stream for an in-flight local registration"
    );

    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23033",
        "model-d2",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sd, None).await;
    assert!(monitor.get_indexer("model-d2").is_none());

    let remote_vllm = make_grpc_worker(
        "grpc://127.0.0.1:23034",
        "model-remote",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    let remote_state = RemoteWorkerState {
        worker_id: "peer-vllm".to_owned(),
        model_id: "model-remote".to_owned(),
        url: remote_vllm.url().to_owned(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&remote_vllm.metadata().spec).expect("spec"),
    };
    ctx.worker_registry.on_remote_worker_state(&remote_state);
    timeout(Duration::from_secs(5), async {
        while monitor.get_indexer("model-d2").is_none() {
            yield_now().await;
        }
    })
    .await
    .expect("mesh vLLM import must upgrade local SGLang decode to Events");

    ctx.worker_registry.remove_by_url(remote_vllm.url());
    timeout(Duration::from_secs(5), async {
        while monitor.get_indexer("model-d2").is_some() {
            yield_now().await;
        }
    })
    .await
    .expect("mesh vLLM removal must downgrade local SGLang decode back to Loads");
    monitor.stop().await;
}

#[tokio::test]
async fn delayed_registration_recomputes_stream_kind_under_slot_lock() {
    use std::{future::Future, task::Context};

    use futures::task::noop_waker_ref;

    use crate::{
        app_context::testing::started_app_context, config::RoutingMode,
        workflow::steps::shared::UpdatePoliciesStep,
    };

    let mut cfg = RouterConfig::builder()
        .mode(RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        })
        .grpc_connection()
        .policy(PolicyConfig::RoundRobin)
        .build_unchecked();
    cfg.grand_central = true;
    cfg.enable_igw = true;
    let mut ctx = started_app_context(cfg);
    let loads = Arc::new(WorkerMonitor::new(
        Arc::clone(&ctx.worker_registry),
        Arc::clone(&ctx.policy_registry),
        1,
        false,
        true,
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_worker_registry(&ctx.worker_registry);
    ctx.worker_monitor = Some(loads);
    ctx.kv_event_monitor = Some(Arc::clone(&monitor));
    let ctx = Arc::new(ctx);

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23111",
        "model-rr",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    let old_d = make_grpc_worker(
        "grpc://127.0.0.1:23112",
        "model-rr",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&vp), None).await;
    register_pd_worker(&ctx, Arc::clone(&old_d), None).await;
    assert!(
        monitor.slot_ids_for_test(old_d.url()).await.0.is_some(),
        "mixed round-robin PD with default load limits needs Loads"
    );

    let hold = monitor.hold_reservation(old_d.url()).await;
    let new_d = make_grpc_worker(
        "grpc://127.0.0.1:23112",
        "model-rr",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    ctx.worker_registry
        .register_or_replace_clearing_drain(Arc::clone(&new_d));
    let workers = vec![Arc::clone(&new_d)];
    let mut delayed = Box::pin(UpdatePoliciesStep::register(&ctx, &workers, None, false));
    {
        let mut cx = Context::from_waker(noop_waker_ref());
        assert!(
            Future::poll(delayed.as_mut(), &mut cx).is_pending(),
            "delayed registration parks behind old_d teardown reservation"
        );
    }

    drop(hold);
    remove_pd_worker(&ctx, vp).await;
    delayed.await.expect("delayed register");

    assert!(
        monitor.slot_ids_for_test(new_d.url()).await.0.is_none(),
        "delayed registration must recompute desired kind under slot lock and open no Loads stream on SGLang round-robin PD"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn timed_out_workflows_coalesce_pd_sync_into_single_runner() {
    use std::time::Duration;

    use tokio::{runtime::Handle, task::yield_now, time::timeout};

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23121",
        "model-coal-d",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&sd), None).await;
    assert!(monitor.get_indexer("model-coal-d").is_none());

    let hold = monitor.hold_reservation(sd.url()).await;
    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23122",
        "model-coal-p",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    ctx.worker_registry
        .register(Arc::clone(&vp))
        .expect("reg vp");

    assert!(
        timeout(
            Duration::from_millis(50),
            UpdatePoliciesStep::register(&ctx, std::slice::from_ref(&vp), None, false),
        )
        .await
        .is_err(),
        "initial registration must time out while decode reservation is held"
    );
    yield_now().await;
    let baseline = Handle::current().metrics().num_alive_tasks();

    for _ in 0..10 {
        assert!(
            timeout(
                Duration::from_millis(10),
                UpdatePoliciesStep::register(&ctx, std::slice::from_ref(&vp), None, false),
            )
            .await
            .is_err(),
            "repeated registration must time out while single runner is blocked"
        );
    }
    yield_now().await;
    let after = Handle::current().metrics().num_alive_tasks();
    assert_eq!(
        after, baseline,
        "timed-out workflows must coalesce into one background PD sync runner (baseline={baseline}, after={after})"
    );
    assert!(
        monitor.get_indexer("model-coal-p").is_some(),
        "cache-aware prefill opened its own model index"
    );
    assert!(
        monitor.get_indexer("model-coal-d").is_none(),
        "decode index must stay absent until the held reservation is released"
    );

    drop(hold);
    timeout(Duration::from_secs(2), async {
        while monitor.get_indexer("model-coal-d").is_none() {
            yield_now().await;
        }
    })
    .await
    .expect("single runner must finish reconciling decode once stall clears");
    monitor.stop().await;
}

mod panic_worker {
    use std::{
        any::Any,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
    };

    use async_trait::async_trait;
    use openai_protocol::worker::{WorkerStatus, WorkerType};
    use reqwest::Client;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{ConnectionMode, Worker, WorkerMetadata, WorkerRuntime},
            error::WorkerResult,
        },
    };

    #[derive(Debug)]
    pub(crate) struct PanicOnRankWorker {
        pub(crate) inner: Arc<dyn Worker>,
        pub(crate) armed: Arc<AtomicBool>,
        pub(crate) one_shot: bool,
    }

    #[async_trait]
    impl Worker for PanicOnRankWorker {
        fn as_any(&self) -> &dyn Any {
            self.inner.as_any()
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn base_url(&self) -> &str {
            self.inner.base_url()
        }
        fn dp_rank(&self) -> Option<usize> {
            let trip = if self.one_shot {
                self.armed.swap(false, Ordering::SeqCst)
            } else {
                self.armed.load(Ordering::SeqCst)
            };
            assert!(!trip, "injected follow_spec panic");
            self.inner.dp_rank()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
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
            self.inner.metadata()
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
        fn http_client(&self) -> Arc<Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
            self.inner.runtime_state()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }
}

pub(crate) use panic_worker::PanicOnRankWorker;

#[tokio::test]
async fn pd_sync_panic_fails_awaiting_workflow_step_and_recovers() {
    use std::{
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::Duration,
    };

    use openai_protocol::worker::WorkerSpec;
    use smg_worker::jobs::WorkerJobAsker;
    use wfaas::{
        FailureAction, StepDefinition, StepId, StepStatus, WorkflowDefinition, WorkflowEngine,
        WorkflowId, WorkflowStatus,
    };

    use crate::{
        observability::logging::test_support::every_line,
        workflow::{
            data::WorkerRegistrationMode,
            steps::{
                create_worker_workflow_data,
                shared::{sync_pd_runtime, UpdatePoliciesStep},
            },
        },
    };

    let logs = every_line();
    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let armed = Arc::new(AtomicBool::new(false));
    let sd: Arc<dyn Worker> = Arc::new(PanicOnRankWorker {
        inner: make_grpc_worker(
            "grpc://127.0.0.1:23131",
            "model-panic",
            WorkerType::Decode,
            RuntimeType::Sglang,
            false,
        ),
        armed: Arc::clone(&armed),
        one_shot: false,
    });
    register_pd_worker(&ctx, Arc::clone(&sd), None).await;
    assert!(monitor.get_indexer("model-panic").is_none());

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23132",
        "model-panic-p",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    ctx.worker_registry
        .register(Arc::clone(&vp))
        .expect("reg vp");
    armed.store(true, Ordering::SeqCst);

    let engine = WorkflowEngine::new();
    let def = WorkflowDefinition::new("pd_panic_wf", "pd sync panic").add_step(
        StepDefinition::new(
            "update_policies",
            "Update Policies",
            Arc::new(UpdatePoliciesStep),
        )
        .with_timeout(Duration::from_secs(5))
        .with_failure_action(FailureAction::FailWorkflow),
    );
    engine.register_workflow(def).unwrap();
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(vp.url()),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&ctx),
        WorkerJobAsker::Api,
    );
    data.actual_workers = Some(vec![Arc::clone(&vp)]);
    let wf_id = engine
        .start_workflow(WorkflowId::new("pd_panic_wf"), data)
        .await
        .unwrap();
    let state = engine
        .wait_for_terminal_state(wf_id, "pd_panic_wf", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(
        state.status,
        WorkflowStatus::Failed,
        "reconciliation panic must fail awaiting workflow step instead of reporting success"
    );
    assert_eq!(
        state.step_states[&StepId::new("update_policies")].status,
        StepStatus::Failed
    );
    assert!(
        logs.contain("injected follow_spec panic"),
        "reconciliation runner must log panic failure"
    );
    logs.assert(|lines: &[&str]| {
        let count = lines
            .iter()
            .filter(|l| l.contains("ERROR") && l.contains("PD stream reconciliation failed"))
            .count();
        if count == 1 {
            Ok(())
        } else {
            Err(format!("expected 1 ERROR panic log, got {count}"))
        }
    });

    armed.store(false, Ordering::SeqCst);
    sync_pd_runtime(&ctx).await.expect("recovery sync succeeds");
    assert!(
        monitor.get_indexer("model-panic").is_some(),
        "subsequent PD sync must recover after earlier panic"
    );

    let hold = monitor.hold_reservation(vp.url()).await;
    ctx.worker_registry.remove_by_url(vp.url());
    armed.store(true, Ordering::SeqCst);
    let sd2 = make_grpc_worker(
        "grpc://127.0.0.1:23132",
        "model-panic-p",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        false,
    );
    ctx.worker_registry
        .register(Arc::clone(&sd2))
        .expect("reg sd2");
    {
        use std::{future::Future, task::Context};

        use futures::task::noop_waker_ref;

        let workers = vec![Arc::clone(&sd2)];
        let mut step = Box::pin(UpdatePoliciesStep::register(&ctx, &workers, None, false));
        let mut cx = Context::from_waker(noop_waker_ref());
        assert!(Future::poll(step.as_mut(), &mut cx).is_pending());
    }
    drop(hold);
    tokio::time::timeout(Duration::from_secs(2), async {
        let seen = AtomicUsize::new(0);
        loop {
            logs.assert(|lines: &[&str]| {
                seen.store(
                    lines
                        .iter()
                        .filter(|l| {
                            l.contains("ERROR") && l.contains("PD stream reconciliation failed")
                        })
                        .count(),
                    Ordering::SeqCst,
                );
                Ok(())
            });
            if seen.load(Ordering::SeqCst) >= 2 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("detached reconciliation panic must log ERROR");

    armed.store(false, Ordering::SeqCst);
    sync_pd_runtime(&ctx)
        .await
        .expect("sync recovers after detached panic");
    assert!(
        monitor.get_indexer("model-panic").is_none(),
        "decode downgrades back to Loads after detached panic clears"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn runtime_rebuild_logs_worker_change_refusal_and_pd_runtime_on_apply() {
    use std::{
        collections::BTreeMap,
        sync::{atomic::AtomicBool, OnceLock},
    };

    use smg_grand_central::engine::PolicyLabelHost;

    use crate::observability::logging::test_support::every_line;

    let logs = every_line();
    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23141",
        "model-log",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    register_pd_worker(&ctx, sd, None).await;
    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23142",
        "model-log",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&ctx, vp, None).await;

    logs.assert(|lines: &[&str]| {
        let saw_sglang = lines
            .iter()
            .any(|l| l.contains("INFO") && l.contains("pd_runtime") && l.contains("sglang"));
        let saw_mixed = lines
            .iter()
            .any(|l| l.contains("INFO") && l.contains("pd_runtime") && l.contains("mixed"));
        if saw_sglang && saw_mixed {
            Ok(())
        } else {
            Err(format!(
                "expected INFO lines with pd_runtime sglang and mixed, saw: {lines:?}"
            ))
        }
    });

    let host = super::Host::default();
    host.set_respec(
        Box::new(|_, _, _| Err("refused for test".to_owned())),
        Arc::new(WorkerRegistry::new()),
        Arc::new(OnceLock::new()),
        Arc::new(AtomicBool::new(false)),
    );
    assert!(host.respec(&BTreeMap::new(), 2, None).is_none());
    logs.assert(|lines: &[&str]| {
        let saw_neutral = lines.iter().any(|l| {
            l.contains("WARN")
                && l.contains("The policy spec is not built again after a worker change")
        });
        let saw_old = lines
            .iter()
            .any(|l| l.contains("behind a model's last worker"));
        if saw_neutral && !saw_old {
            Ok(())
        } else {
            Err(format!(
                "expected neutral worker-change refusal without last-worker wording, saw: {lines:?}"
            ))
        }
    });
    monitor.stop().await;
}

#[tokio::test]
async fn pd_sync_panic_in_older_generation_continues_to_newer_generation() {
    use std::{
        future::Future,
        sync::atomic::{AtomicBool, Ordering},
        task::Context,
        time::Duration,
    };

    use futures::task::noop_waker_ref;
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::{identity::basic::ConnectionMode, registry::RemoteWorkerState};
    use tokio::{task::yield_now, time::timeout};

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::steps::shared::sync_pd_runtime,
    };

    let (ctx, monitor) = monitored_pd_ctx(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let sd = make_grpc_worker(
        "grpc://127.0.0.1:23151",
        "model-gen-d",
        WorkerType::Decode,
        RuntimeType::Sglang,
        false,
    );
    let armed = Arc::new(AtomicBool::new(false));
    let sp: Arc<dyn Worker> = Arc::new(PanicOnRankWorker {
        inner: Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:23152")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("model-gen-p"))
                .dp_config(1, 2)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ),
        armed: Arc::clone(&armed),
        one_shot: true,
    });
    register_pd_worker(&ctx, Arc::clone(&sd), None).await;
    register_pd_worker(&ctx, Arc::clone(&sp), None).await;
    assert!(monitor.get_indexer("model-gen-d").is_none());

    let vp = make_grpc_worker(
        "grpc://127.0.0.1:23153",
        "model-gen-vp",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    register_pd_worker(&ctx, Arc::clone(&vp), None).await;
    assert!(monitor.get_indexer("model-gen-d").is_some());

    let hold_sp = monitor.hold_reservation(sp.url()).await;
    ctx.worker_registry.remove_by_url(vp.url());
    let mut wait_g = Box::pin(sync_pd_runtime(&ctx));
    let mut wait_g_late = Box::pin(sync_pd_runtime(&ctx));
    {
        let mut cx = Context::from_waker(noop_waker_ref());
        assert!(Future::poll(wait_g.as_mut(), &mut cx).is_pending());
        assert!(Future::poll(wait_g_late.as_mut(), &mut cx).is_pending());
    }
    timeout(Duration::from_secs(2), async {
        while monitor.get_indexer("model-gen-d").is_some() || hold_sp.receiver_count() < 2 {
            yield_now().await;
        }
    })
    .await
    .expect("pass G visited decode and parked behind sp reservation");

    let remote_vllm = make_grpc_worker(
        "grpc://127.0.0.1:23154",
        "model-gen-remote",
        WorkerType::Prefill,
        RuntimeType::Vllm,
        false,
    );
    let remote_state = RemoteWorkerState {
        worker_id: "peer-gen-vllm".to_owned(),
        model_id: "model-gen-remote".to_owned(),
        url: remote_vllm.url().to_owned(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&remote_vllm.metadata().spec).expect("spec"),
    };
    ctx.worker_registry.on_remote_worker_state(&remote_state);
    let mut wait_g_next = Box::pin(sync_pd_runtime(&ctx));
    {
        let mut cx = Context::from_waker(noop_waker_ref());
        assert!(Future::poll(wait_g_next.as_mut(), &mut cx).is_pending());
    }

    let hold_sd = monitor.hold_reservation(sd.url()).await;
    armed.store(true, Ordering::SeqCst);
    drop(hold_sp);

    let res_g = timeout(Duration::from_secs(2), &mut wait_g)
        .await
        .expect("panicked generation G waiter resolved");
    assert!(
        res_g.is_err(),
        "waiter for panicked generation G must receive StepFailed, got: {res_g:?}"
    );
    {
        let mut cx = Context::from_waker(noop_waker_ref());
        assert!(
            Future::poll(wait_g_next.as_mut(), &mut cx).is_pending(),
            "newer generation G+1 waiter must not fail on older generation G panic"
        );
    }

    drop(hold_sd);
    timeout(Duration::from_secs(2), wait_g_next)
        .await
        .expect("newer generation G+1 waiter finished")
        .expect("newer generation G+1 must succeed on chained pass without retry");
    let res_g_late = timeout(Duration::from_secs(2), wait_g_late)
        .await
        .expect("late-polled generation G waiter resolved");
    assert!(
        res_g_late.is_err(),
        "successful chained G+1 pass must not hide generation G panic from late-polled waiter, got: {res_g_late:?}"
    );
    assert!(
        monitor.get_indexer("model-gen-d").is_some(),
        "chained G+1 pass must upgrade decode to Events after G panicked"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn stream_sync_preserves_first_outcome_per_cohort_and_fails_all_on_abort() {
    use super::{PassEnd, StreamSync};

    let sync = StreamSync::default();
    sync.0.lock().applied = 1;
    let (g1, mut rx1, spawn1) = sync.claim().expect("cohort 1");
    assert_eq!((g1, spawn1), (1, true));
    sync.0.lock().applied = 2;
    let (g2, mut rx2, spawn2) = sync.claim().expect("cohort 2");
    assert_eq!((g2, spawn2), (2, false));

    // Generation 1 panics and chains to 2, which succeeds before rx1 is polled.
    assert_eq!(sync.finish(PassEnd::Panicked(1, "boom".into())), Some(2));
    assert_eq!(sync.finish(PassEnd::Done(2)), None);
    assert_eq!(
        rx2.wait_for(Option::is_some).await.unwrap().as_ref(),
        Some(&Ok(()))
    );
    assert_eq!(
        rx1.wait_for(Option::is_some).await.unwrap().as_ref(),
        Some(&Err("boom".into()))
    );

    // Abort stops the runner and fails all pending cohorts across generations.
    sync.0.lock().applied = 3;
    let (_, mut rx3, spawn3) = sync.claim().expect("cohort 3");
    assert!(spawn3);
    sync.0.lock().applied = 4;
    let (_, mut rx4, spawn4) = sync.claim().expect("cohort 4");
    assert!(!spawn4);
    assert_eq!(sync.finish(PassEnd::Aborted("aborted".into())), None);
    for rx in [&mut rx3, &mut rx4] {
        assert_eq!(
            rx.wait_for(Option::is_some).await.unwrap().as_ref(),
            Some(&Err("aborted".into()))
        );
    }

    // A later claim after abort spawns a fresh runner whose cohort does not see the old error.
    let (g4, mut rx4_retry, spawn_retry) = sync.claim().expect("retry cohort 4");
    assert_eq!((g4, spawn_retry), (4, true));
    assert_eq!(sync.finish(PassEnd::Done(4)), None);
    assert_eq!(
        rx4_retry.wait_for(Option::is_some).await.unwrap().as_ref(),
        Some(&Ok(()))
    );
}
