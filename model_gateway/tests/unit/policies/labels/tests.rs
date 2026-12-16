//! Grand Central worker `policy` labels. For single requests bound by the routing settings,
//! the first registration decides the model's policy until its last worker leaves.

use std::{sync::Arc, thread};

use smg_grand_central::document::PolicySpec;

use crate::{
    app_context::AppContextBuilder,
    config::RouterConfig,
    policies::PolicyRegistry,
    routers::common::snapshot::{WorkerMonitor, WorkerRegistry},
};

const MODEL: &str = "llama";

fn started(config: &RouterConfig) -> Arc<PolicyRegistry> {
    started_over(config).0
}

/// Start with stock stages, a label spec builder and the worker lists lent to the engine.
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

/// The name of the profile that places `model`'s single requests.
fn placing(policies: &PolicyRegistry, model: &str) -> Option<String> {
    policies.placing_profile(model)
}

fn labelled(policy: &str, model: &str) -> String {
    smg_grand_central::document::RoutingSettings::label_profile(policy, model)
}

/// A label can give one model its own profile without constructing a classic policy object.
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
    // A label is read in the spellings a classic registry reads it in.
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

/// Missing and unknown labels still decide the model. Neither requires a new spec on leave.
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

/// For exact model IDs a label matching the configured policy gets its own profile, as in
/// classic registration with a separate object. Without an exact binding the main profile suffices.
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

/// A `*` in the model ID prevents an exact binding. Refusal logs the reason once and lets
/// registration proceed. The model stays decided until its last worker leaves.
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

/// The registry must refresh its cached text requirements after each label spec change.
#[tokio::test]
async fn the_text_questions_follow_each_spec_a_label_puts_in_force() {
    let policies = started(&round_robin());
    assert!(!policies.any_policy_needs_request_text(None));

    policies.on_worker_added(MODEL, Some("cache_aware"));
    assert!(policies.any_policy_needs_request_text(None));

    policies.on_model_unserved(MODEL);
    assert!(!policies.any_policy_needs_request_text(None));
}

/// Without token IDs, the sticky override needs the body for the request ID even for a
/// text-free policy. With the override off here, only the need for prompt text matters.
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

/// Concurrent registrations for the same model serialize the policy decision.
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

/// This single gRPC router plans only prefill/decode pairs, leaving no single request to bind.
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

/// `label_places` still checks the supplied profile's name against the policy name.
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

/// The classic registry has no engine to answer spec queries.
#[tokio::test]
async fn under_the_classic_policies_a_label_builds_its_policy_object() {
    let config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    let policies = PolicyRegistry::of_config(&config);
    let policy = policies.on_worker_added(MODEL, Some("cache_aware"));
    assert_eq!(policy.name(), "cache_aware");
    assert_eq!(policies.label_places(MODEL, "cache_aware"), None);
    assert_eq!(placing(&policies, MODEL), None);
}

/// Applying a label spec gives even unchanged served models a fresh cell for the first request
/// to fill. A registration that applies no spec leaves their lists alone.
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
    // The shared empty list is never republished. Unserved requests use their own cell.
    assert!(cell(UNSERVED).contains("values: 0,"), "{}", cell(UNSERVED));
}

/// Grand Central must match the classic gateway's 404 `model_not_found` response.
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

/// The engine must see the newly lent trees through the object it received at startup.
/// The label's spec sizes them. A classic registry builds the model's trees at registration.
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

/// Label changes reuse the owner and preserve a model's tree if its `index` entry is unchanged.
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

/// Specs from these settings share a block size, so this tree keeps its pages and prompt
/// even while the spec without the label reads no sent prefixes.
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

/// Trees follow the proposed document before apply. A refusal must restore the previous sizing.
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

/// As in classic selection, single-request metrics and traces use the policy name. Using
/// the profile name would add per-model values to the selection metric's `policy` label.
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
