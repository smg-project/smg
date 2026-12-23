use std::cell::Cell;

use axum::http::StatusCode;
use openai_protocol::worker::WorkerStatus;
use smg_grand_central::{document::PolicySpec, engine::Scorer, stages::StageRegistry};

use super::{
    pair_callers::{
        index_handed_to, said_since, side_shadows, stores_blocks, SaysProfile, BLOCK, BOUND,
        READ_WITHIN,
    },
    tests::{ec_registry, image_intermediate, prepared_ctx, prepared_ctx_of, retained_plan},
    *,
};
use crate::{
    config::{
        types::{PolicyConfig, RoutingKeyOverrideConfig, RoutingMode},
        RouterConfig,
    },
    middleware::TenantRequestMeta,
    policies::kv_index::index_backend::KvIndex,
    routers::{
        common::{
            place_request::{
                callers::{asking, Said, OWN_TENANT},
                PROFILE_HEADER,
            },
            placement::tests::engine_on,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "test-model";

thread_local! {
    pub(super) static PAIR_CHECKS: Cell<usize> = const { Cell::new(0) };
}

fn stage_under(
    says: &[&'static str],
    turns: &[&str],
    bindings: &str,
) -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let registry = ec_registry(
        MODEL,
        &[
            (9160, WorkerType::Encode, "ECCPUConnector"),
            (9161, WorkerType::Prefill, "ECCPUConnector"),
            (9162, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    stage_over(registry, "", says, turns, bindings)
}

fn stage_over(
    registry: Arc<WorkerRegistry>,
    fields: &str,
    says: &[&'static str],
    turns: &[&str],
    bindings: &str,
) -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let said = Said::default();
    let mut stages = StageRegistry::builtin();
    let mut profiles = Vec::new();
    for &word in says {
        let heard = Arc::clone(&said);
        let scorer = move || -> Box<dyn Scorer> { Box::new(SaysProfile(Arc::clone(&heard), word)) };
        stages.scorer(word, scorer).expect("a free name");
        profiles.push(format!(r#""{word}":{{"score":["{word}"],"pick":"best"}}"#));
    }
    for name in turns {
        profiles.push(format!(
            r#""{name}":{{"filter":["healthy"],"pick":"round-robin"}}"#
        ));
    }
    let profiles = profiles.join(",");
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{fields}
            "tenants":{{"*":{{"max_priority":200}}}},
            "profiles":{{{profiles}}},
            "bindings":[{bindings}]}}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    for binding in &document.bindings {
        let canary = binding.canary.iter().flat_map(|canary| &canary.tenants);
        for tenant in binding.matcher.tenant.iter().chain(canary) {
            document.tenants.entry(tenant.clone()).or_default();
        }
    }
    let config = RouterConfig {
        mode: RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        policy: PolicyConfig::RoundRobin,
        connection_mode: ConnectionMode::Grpc,
        priority_scheduler_enabled: true,
        ..RouterConfig::default()
    };
    let table = config.stage_table(Some(stages));
    let spec = config
        .hosted_policy(&document, &table)
        .unwrap_or_else(|refused| panic!("the gateway's own check takes the spec: {refused}"));
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, spec);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    (stage, registry, said)
}

fn encode_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let sides = |prefill: &str| {
        let profiles = format!(r#"{{"encode":"items","prefill":"{prefill}","decode":"later"}}"#);
        format!(r#""plan":"epd","profile":{profiles}"#)
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
           {{"match":{{"model":"*","priority":{{"min":1}}}},{high}}},
           {{"match":{{"model":"*"}},{rest}}}"#,
        own = sides("own"),
        high = sides("high"),
        rest = sides("rest"),
    );
    stage_under(&["own", "high", "rest"], &["items", "later"], &bindings)
}

fn canary_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let binding = format!(
        r#"{{"match":{{"model":"*"}},"plan":"epd",
            "profile":{{"encode":"items","prefill":"live","decode":"later"}},
            "canary":{{"profile":{{"prefill":"next","decode":"after"}},
                       "tenants":["{OWN_TENANT}"]}}}}"#
    );
    stage_under(&["live", "next"], &["items", "later", "after"], &binding)
}

fn encode_ctx(
    registry: &Arc<WorkerRegistry>,
    tenant: Option<&str>,
    class: Option<&'static str>,
    pictured: bool,
) -> RequestContext {
    let mut ctx = prepared_ctx(Arc::clone(registry), None);
    ctx.input.tenant_request_meta = tenant.map(|key| TenantRequestMeta::new(TenantKey::new(key)));
    ctx.input.headers = class.map(asking);
    if pictured {
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
    }
    ctx
}

fn encoders_of(ctx: &RequestContext) -> usize {
    match ctx.state.workers.as_ref().expect("a selection") {
        WorkerSelection::Disaggregated {
            encode_assignments: Some(encoders),
            ..
        } => encoders.len(),
        WorkerSelection::Disaggregated { .. } => 0,
        WorkerSelection::Single { .. } => panic!("a pair"),
    }
}

fn overload_stage(refuse: bool) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    use smg_grand_central::document::AppliedSpec;

    let registry = ec_registry(
        MODEL,
        &[
            (9160, WorkerType::Encode, "ECCPUConnector"),
            (9161, WorkerType::Prefill, "ECCPUConnector"),
            (9162, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {
            "filter": ["healthy", {"has-capacity": {"refuse_when_all_overloaded": refuse}}],
            "pick": "round-robin"
        }},
        "bindings": [{"plan": "epd", "profile": {"encode": "p", "prefill": "p", "decode": "p"}}]
    }))
    .expect("an encode policy");
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(
        &policies,
        AppliedSpec::validate(&spec).expect("an overload rule"),
    );
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    (stage, registry)
}

fn worker_at(registry: &WorkerRegistry, port: u16) -> Arc<dyn Worker> {
    registry
        .get_by_url(&format!("grpc://127.0.0.1:{port}"))
        .expect("registered")
}

fn selection_sheds(page: &str) -> Option<&str> {
    let series = r#"smg_worker_overload_shed_total{stage="selection"} "#;
    page.lines().find_map(|line| line.strip_prefix(series))
}

#[test]
fn an_encoder_miss_without_a_partition_does_not_check_every_vision_pair() {
    let (stage, registry) = overload_stage(true);
    let plain =
        BasicWorkerBuilder::carrying(&worker_at(&registry, 9162)).label("supports_vision", "false");
    registry.register_or_replace(Arc::new(plain.build()));
    let encoder = worker_at(&registry, 9160);
    for (ready, overloaded) in [(false, false), (true, true), (true, false)] {
        encoder.set_status(if ready {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        });
        registry.set_worker_overloaded(&encoder, overloaded);
        PAIR_CHECKS.set(0);
        let result = stage.select_encode_prefill_decode_workers(
            MODEL,
            PlacementInputs::default(),
            &[vec![1]],
            tests::one_image(true),
            None,
        );
        match result {
            Err(EpdSelectionFailure::Unavailable) if !ready => {}
            Err(EpdSelectionFailure::Placement(failure)) if overloaded => {
                assert!(matches!(
                    failure.verdict,
                    PlacementFailure::AllOverloaded(_)
                ));
            }
            Err(EpdSelectionFailure::DecodeVisionUnsupported) if ready && !overloaded => {}
            _ => panic!("unexpected refusal with ready={ready}, overloaded={overloaded}"),
        }
        assert_eq!(PAIR_CHECKS.get() > 0, ready && !overloaded);
    }
}

#[test]
fn a_pinned_runtime_cannot_turn_a_missing_decode_into_an_overload_refusal() {
    for refuse in [false, true] {
        let (stage, registry) = overload_stage(refuse);
        assert!(registry.set_worker_overloaded(&worker_at(&registry, 9161), true));
        worker_at(&registry, 9162).set_status(WorkerStatus::NotReady);
        let demand = EpdDemands {
            wire: Some(tests::grpc_wire(RuntimeType::Vllm)),
            ..tests::one_image(false)
        };
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let result = stage.select_encode_prefill_decode_workers(
            MODEL,
            PlacementInputs::default(),
            &[vec![1]],
            demand,
            None,
        );
        let Err(EpdSelectionFailure::Placement(failure)) = result else {
            panic!("the pair is unavailable");
        };
        let answer = stage.pair_failure(MODEL, *failure);
        let code = if refuse {
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
        } else {
            placement::NO_AVAILABLE_WORKERS_CODE
        };
        assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error::extract_error_code_from_response(&answer), code);
        let page = recorder.handle().render();
        assert_eq!(selection_sheds(&page), refuse.then_some("1"));
    }
}

#[tokio::test]
async fn an_encode_overload_refusal_reaches_the_client_and_counts_once() {
    use smg_worker::labels::CACHE_PARTITION_FIELDS_LABEL;

    let (stage, registry) = overload_stage(true);
    let engine_sheds = || {
        let mut page = String::new();
        let engine = stage.policy_registry.engine().expect("the encode engine");
        engine.render_series(&mut page);
        page.lines()
            .filter(|line| line.starts_with("smg_policy_sheds_total{"))
            .map(|line| line.rsplit_once(' ').expect("a series").1)
            .map(|count| count.parse::<u64>().expect("a count"))
            .sum::<u64>()
    };
    for (port, salt, fields) in [
        (9160, "", ""),
        (9161, "", ""),
        (9162, "", ""),
        (9160, "s", ""),
        (9160, "s", "cache_salt"),
    ] {
        if !salt.is_empty() {
            for partner in [9161, 9162] {
                let member = BasicWorkerBuilder::carrying(&worker_at(&registry, partner))
                    .label(CACHE_PARTITION_FIELDS_LABEL, fields);
                registry.register_or_replace(Arc::new(member.build()));
            }
        }
        let worker = worker_at(&registry, port);
        assert!(registry.set_worker_overloaded(&worker, true));
        let body = serde_json::json!({"model": MODEL, "text": "Hello", "cache_salt": salt});
        let mut ctx = prepared_ctx_of(Arc::clone(&registry), None, body);
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let before = engine_sheds();
        let answer = stage
            .execute(&mut ctx)
            .await
            .expect_err("one overloaded role");
        assert_eq!(engine_sheds() - before, 1, "one placement on {port}");
        let code = error::extract_error_code_from_response(&answer);
        let page = recorder.handle().render();
        let count = selection_sheds(&page);
        if salt.is_empty() || fields == "cache_salt" {
            assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                code,
                overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
                "{port}"
            );
            assert!(answer.headers().contains_key(RETRY_AFTER));
            assert_eq!(count, Some("1"), "{port}");
        } else {
            assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
            assert_eq!(code, cache_partition::NOT_SUPPORTED_CODE);
            assert!(!answer.headers().contains_key(RETRY_AFTER));
            assert_eq!(count, None);
        }
        assert!(registry.set_worker_overloaded(&worker, false));
    }
}

#[tokio::test]
async fn an_encode_requests_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = encode_stage();
    for pictured in [true, false] {
        for (tenant, class, profile) in [
            (Some(OWN_TENANT), None, "own"),
            (Some(OWN_TENANT), Some("interactive"), "own"),
            (Some("auth:other"), None, "rest"),
            (Some("auth:other"), Some("interactive"), "high"),
            (None, Some("interactive"), "high"),
            (None, None, "rest"),
        ] {
            let mut ctx = encode_ctx(&registry, tenant, class, pictured);
            stage.execute(&mut ctx).await.expect("a placement");
            let row = format!("{tenant:?} {class:?}, an image: {pictured}");
            assert_eq!(said_since(&said), [profile], "{row}");
            assert_eq!(encoders_of(&ctx), usize::from(pictured), "{row}");
        }
    }
}

#[tokio::test]
async fn an_encode_requests_retry_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = encode_stage();
    let plan = retained_plan(&[1, 2, 3]);
    for pictured in [true, false] {
        for (tenant, class, profile) in [
            (OWN_TENANT, None, "own"),
            ("auth:other", Some("interactive"), "high"),
            ("auth:other", None, "rest"),
        ] {
            let mut first = encode_ctx(&registry, Some(tenant), class, pictured);
            stage.execute(&mut first).await.expect("a placement");
            let row = format!("{tenant} {class:?}, an image: {pictured}");
            assert_eq!(said_since(&said), [profile], "{row}");

            let mut retry = Box::new(first).into_dispatch().expect("the build");
            for attempt in 1..=2 {
                stage.reselect(&mut retry, &plan).await.expect("a retry");
                assert_eq!(said_since(&said), [profile], "{row}, retry {attempt}");
            }

            let (next, next_profile) = match tenant {
                OWN_TENANT => ("auth:third", "rest"),
                _ => (OWN_TENANT, "own"),
            };
            retry.caller = Some(TenantRequestMeta::new(TenantKey::new(next)));
            retry.headers = None;
            stage.reselect(&mut retry, &plan).await.expect("a retry");
            assert_eq!(said_since(&said), [next_profile], "{row}, as {next}");
        }
    }
}

#[tokio::test]
async fn an_encode_request_is_placed_by_its_bindings_canary_by_tenants() {
    let (stage, registry, said) = canary_stage();
    let plan = retained_plan(&[1, 2, 3]);
    for pictured in [true, false] {
        for (tenant, profile) in [
            (Some(OWN_TENANT), "next"),
            (Some("auth:other"), "live"),
            (None, "live"),
        ] {
            let mut first = encode_ctx(&registry, tenant, None, pictured);
            stage.execute(&mut first).await.expect("a placement");
            let row = format!("{tenant:?}, an image: {pictured}");
            assert_eq!(said_since(&said), [profile], "{row}");
            assert_eq!(encoders_of(&first), usize::from(pictured), "{row}");

            let mut retry = Box::new(first).into_dispatch().expect("the build");
            stage.reselect(&mut retry, &plan).await.expect("a retry");
            assert_eq!(said_since(&said), [profile], "{row}, a retry");

            let (next, next_profile) = match tenant {
                Some(OWN_TENANT) => ("auth:third", "live"),
                _ => (OWN_TENANT, "next"),
            };
            retry.caller = Some(TenantRequestMeta::new(TenantKey::new(next)));
            stage.reselect(&mut retry, &plan).await.expect("a retry");
            assert_eq!(said_since(&said), [next_profile], "{row}, as {next}");
        }
    }
}

async fn refused_naming(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    name: Option<&'static str>,
) -> (StatusCode, String) {
    let mut ctx = encode_ctx(registry, None, None, true);
    ctx.input.headers = name.map(|name| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-policy-profile", HeaderValue::from_static(name));
        headers
    });
    let answer = stage.execute(&mut ctx).await.expect_err("a refusal");
    assert!(!answer.headers().contains_key(RETRY_AFTER), "{name:?}");
    let code = error::extract_error_code_from_response(&answer);
    (answer.status(), code.to_owned())
}

#[tokio::test]
async fn an_encode_request_that_names_no_profile_of_its_binding_is_answered_400() {
    let binding = r#"{"match":{"model":"*"},"plan":"pd-pair",
        "profile":{"prefill":"own","decode":"own"},"override":"allowed"}"#;
    let (stage, registry, _) = stage_under(&[], &["own", "other"], binding);
    let lacks = "no_policy_plan_for_model".to_owned();
    let unbound = (StatusCode::NOT_IMPLEMENTED, lacks);
    assert_eq!(refused_naming(&stage, &registry, None).await, unbound);
    let named = refused_naming(&stage, &registry, Some("other")).await;
    assert_eq!(named, unbound, "a profile the binding can take");
    let declined = refused_naming(&stage, &registry, Some("nobody")).await;
    let unknown = "unknown_policy_profile".to_owned();
    assert_eq!(declined, (StatusCode::BAD_REQUEST, unknown));
}

fn decode_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let sides = |decode: &str, named: &str| {
        let profiles = format!(r#"{{"encode":"items","prefill":"first","decode":"{decode}"}}"#);
        format!(r#""plan":"epd","profile":{profiles}{named}"#)
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
           {{"match":{{"model":"*"}},{rest}}}"#,
        own = sides("own", r#","override":"allowed""#),
        rest = sides("rest", ""),
    );
    stage_under(&["first", "own", "rest", "named"], &["items"], &bindings)
}

fn items_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let sides = |encode: &str| {
        let profiles = format!(r#"{{"encode":"{encode}","prefill":"first","decode":"later"}}"#);
        format!(r#""plan":"epd","profile":{profiles}"#)
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
           {{"match":{{"model":"*"}},{rest}}}"#,
        own = sides("own"),
        rest = sides("rest"),
    );
    stage_under(&["own", "rest"], &["first", "later"], &bindings)
}

#[tokio::test]
async fn an_encode_requests_pair_is_decoded_by_the_profile_of_the_binding_its_caller_names() {
    let (stage, registry, said) = decode_stage();
    let rows: [(Option<&str>, bool, &[&str]); 6] = [
        (Some(OWN_TENANT), false, &["first", "own"]),
        (Some("auth:other"), false, &["first", "rest"]),
        (None, false, &["first", "rest"]),
        (Some(OWN_TENANT), true, &["named"]),
        (Some("auth:other"), true, &["first", "rest"]),
        (None, true, &["first", "rest"]),
    ];
    for pictured in [true, false] {
        for (tenant, named, profiles) in rows {
            let mut ctx = encode_ctx(&registry, tenant, None, pictured);
            if named {
                let mut headers = HeaderMap::new();
                headers.insert(PROFILE_HEADER.clone(), HeaderValue::from_static("named"));
                ctx.input.headers = Some(headers);
            }
            stage.execute(&mut ctx).await.expect("a placement");
            let row = format!("{tenant:?}, a name: {named}, an image: {pictured}");
            assert_eq!(said_since(&said), profiles, "{row}");
            assert_eq!(encoders_of(&ctx), usize::from(pictured), "{row}");
        }
    }
}

#[tokio::test]
async fn an_encode_requests_item_is_placed_by_the_encode_profile_of_the_binding_its_caller_names() {
    let (stage, registry, said) = items_stage();
    for (tenant, profile) in [
        (Some(OWN_TENANT), "own"),
        (Some("auth:other"), "rest"),
        (None, "rest"),
    ] {
        let mut pictured = encode_ctx(&registry, tenant, None, true);
        stage.execute(&mut pictured).await.expect("a placement");
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
        assert_eq!(encoders_of(&pictured), 1, "{tenant:?}");

        let mut bare = encode_ctx(&registry, tenant, None, false);
        stage.execute(&mut bare).await.expect("a placement");
        assert!(said_since(&said).is_empty(), "{tenant:?}, no image");
        assert_eq!(encoders_of(&bare), 0, "{tenant:?}, no image");
    }
}

fn shadowed_stage(named: [bool; 2]) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let sides = |named: bool| {
        let shadow = r#","shadow":{"prefill":"twin","decode":"twin"}"#;
        let shadow = if named { shadow } else { "" };
        let profiles = r#"{"encode":"items","prefill":"first","decode":"later"}"#;
        format!(r#""plan":"epd","profile":{profiles}{shadow}"#)
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
           {{"match":{{"model":"*"}},{rest}}}"#,
        own = sides(named[0]),
        rest = sides(named[1]),
    );
    let turns = ["items", "first", "later", "twin"];
    let (stage, registry, _) = stage_under(&[], &turns, &bindings);
    (stage, registry)
}

#[tokio::test]
async fn an_encode_requests_shadows_beside_a_match_are_counted_under_its_own_binding() {
    let rows = [
        ([true, true], Some(OWN_TENANT), [1, 0]),
        ([true, true], Some("auth:other"), [0, 1]),
        ([true, false], Some(OWN_TENANT), [1, 0]),
        ([true, false], None, [0, 0]),
        ([false, true], Some(OWN_TENANT), [0, 0]),
        ([false, true], None, [0, 1]),
    ];
    for pictured in [true, false] {
        for (named, tenant, asked) in rows {
            let (stage, registry) = shadowed_stage(named);
            let mut ctx = encode_ctx(&registry, tenant, None, pictured);
            stage.execute(&mut ctx).await.expect("a placement");
            let row = format!("{named:?}, {tenant:?}, an image: {pictured}");
            assert_eq!(encoders_of(&ctx), usize::from(pictured), "{row}");
            for (place, asked) in (0..).zip(asked) {
                for [agreed, other, rest] in side_shadows(&stage, place) {
                    let read = (agreed + other, rest);
                    assert_eq!(read, (asked, 0), "{row}, binding {place}");
                }
            }
        }
    }
}

const GOLD: [&str; 3] = [
    "grpc://127.0.0.1:9171",
    "grpc://127.0.0.1:9173",
    "grpc://127.0.0.1:9174",
];

fn gold_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = ec_registry(
        MODEL,
        &[
            (9170, WorkerType::Encode, "ECCPUConnector"),
            (9171, WorkerType::Encode, "ECCPUConnector"),
            (9172, WorkerType::Prefill, "ECCPUConnector"),
            (9173, WorkerType::Prefill, "ECCPUConnector"),
            (9174, WorkerType::Decode, "ECCPUConnector"),
            (9175, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    for url in GOLD {
        let plain = registry.get_by_url(url).expect("a worker of the fleet");
        let gold = BasicWorkerBuilder::carrying(&plain).label("tier", "gold");
        registry.register_or_replace(Arc::new(gold.build()));
    }
    let sides = r#""plan":"epd","profile":{"encode":"items","prefill":"first","decode":"later"}"#;
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},"labels":["tier=gold"],{sides}}},
           {{"match":{{"model":"*"}},{sides}}}"#
    );
    let view = r#""view":{"labels":["tier=gold"]},"#;
    let turns = ["items", "first", "later"];
    let (stage, registry, _) = stage_over(registry, view, &[], &turns, &bindings);
    (stage, registry)
}

fn placed_of(ctx: &RequestContext) -> [String; 3] {
    let WorkerSelection::Disaggregated {
        encode_assignments: Some(encoders),
        prefill,
        decode,
        ..
    } = ctx.state.workers.as_ref().expect("a selection")
    else {
        panic!("an encode request's selection");
    };
    let [encoder] = encoders.as_slice() else {
        panic!("one item's encoder");
    };
    let (prefill, decode) = (prefill.url(), decode.worker().url());
    [encoder.worker.url(), prefill, decode].map(str::to_owned)
}

#[tokio::test]
async fn an_encode_request_is_held_to_the_labels_of_its_own_binding() {
    let (stage, registry) = gold_stage();
    for turn in 0..4 {
        let mut ctx = encode_ctx(&registry, Some(OWN_TENANT), None, true);
        stage.execute(&mut ctx).await.expect("a placement");
        assert_eq!(placed_of(&ctx), GOLD, "the tenant's request, turn {turn}");
    }
    let mut roles: [Vec<String>; 3] = Default::default();
    for _ in 0..4 {
        let mut ctx = encode_ctx(&registry, Some("auth:other"), None, true);
        stage.execute(&mut ctx).await.expect("a placement");
        for (role, url) in roles.iter_mut().zip(placed_of(&ctx)) {
            role.push(url);
        }
    }
    for mut role in roles {
        role.sort_unstable();
        role.dedup();
        assert_eq!(role.len(), 2, "another request takes both in turn");
    }
}

fn keyed_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = ec_registry(
        MODEL,
        &[
            (9180, WorkerType::Encode, "ECCPUConnector"),
            (9181, WorkerType::Encode, "ECCPUConnector"),
            (9182, WorkerType::Prefill, "ECCPUConnector"),
            (9183, WorkerType::Prefill, "ECCPUConnector"),
            (9184, WorkerType::Decode, "ECCPUConnector"),
            (9185, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let sides = |rule: &str| {
        format!(
            r#""plan":"epd","profile":{{"encode":"items","prefill":"first","decode":"later"}},
               "sessions":"{rule}""#
        )
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
           {{"match":{{"model":"*"}},"plan":"epd","profile":{{"encode":"items","prefill":"first","decode":"later"}}}}"#,
        own = sides("talk"),
    );
    let fields = r#""view":{"headers":["x-talk","x-chat"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "sessions":{"talk":{"inflight_cap":65535}},"#;
    let turns = ["items", "first", "later"];
    let (stage, registry, _) = stage_over(registry, fields, &[], &turns, &bindings);
    (stage, registry)
}

async fn placed_four(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    tenant: &str,
    (kept, value): (&'static str, &'static str),
    varied: &'static str,
) -> Vec<[String; 3]> {
    let mut placed = Vec::new();
    for turn in 0..4 {
        let mut ctx = encode_ctx(registry, Some(tenant), None, true);
        let mut headers = HeaderMap::new();
        headers.insert(kept, HeaderValue::from_static(value));
        let other = format!("{value}-{turn}");
        headers.insert(varied, other.parse().expect("a header value"));
        ctx.input.headers = Some(headers);
        stage.execute(&mut ctx).await.expect("a placement");
        placed.push(placed_of(&ctx));
    }
    placed
}

#[tokio::test]
async fn an_encode_requests_pair_follows_the_key_of_its_own_binding() {
    let (stage, registry) = keyed_stage();
    let taken = |placed: &[[String; 3]], role: usize| {
        let mut took: Vec<&str> = placed.iter().map(|row| row[role].as_str()).collect();
        took.sort_unstable();
        took.dedup();
        took.len()
    };
    let pinned = placed_four(
        &stage,
        &registry,
        OWN_TENANT,
        ("x-talk", "talk-1"),
        "x-chat",
    )
    .await;
    assert_eq!(
        taken(&pinned, 1),
        1,
        "{OWN_TENANT}, the prefills: {pinned:?}"
    );
    assert_eq!(
        taken(&pinned, 2),
        1,
        "{OWN_TENANT}, the decodes: {pinned:?}"
    );
    assert_eq!(
        taken(&pinned, 0),
        2,
        "{OWN_TENANT}, the encoders: {pinned:?}"
    );
    let turned = placed_four(
        &stage,
        &registry,
        OWN_TENANT,
        ("x-chat", "talk-2"),
        "x-talk",
    )
    .await;
    assert_eq!(taken(&turned, 1), 2, "{OWN_TENANT}, four keys: {turned:?}");
    assert_eq!(taken(&turned, 2), 2, "{OWN_TENANT}, four keys: {turned:?}");
    let unruled = placed_four(
        &stage,
        &registry,
        "auth:other",
        ("x-talk", "talk-1"),
        "x-chat",
    )
    .await;
    assert_eq!(
        taken(&unruled, 1),
        2,
        "auth:other, unruled prefills: {unruled:?}"
    );
    assert_eq!(
        taken(&unruled, 2),
        2,
        "auth:other, unruled decodes: {unruled:?}"
    );
}

const ENCODER: &str = "grpc://127.0.0.1:9190";
const PREFILL: &str = "grpc://127.0.0.1:9192";
const DECODE: &str = "grpc://127.0.0.1:9193";

/// [`ENCODER`], [`PREFILL`] and [`DECODE`] are each a worker of the fleet in that role: a store at
/// another address reaches no worker, and a step that shows a block is not read would pass in
/// silence.
fn estimating_stage() -> (
    WorkerSelectionStage,
    Arc<WorkerRegistry>,
    Said,
    Arc<KvIndex>,
) {
    let registry = ec_registry(
        MODEL,
        &[
            (9190, WorkerType::Encode, "ECCPUConnector"),
            (9191, WorkerType::Prefill, "ECCPUConnector"),
            (9192, WorkerType::Prefill, "ECCPUConnector"),
            (9193, WorkerType::Decode, "ECCPUConnector"),
            (9194, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let sides = |prefill: &str| {
        let profiles = format!(r#"{{"encode":"items","prefill":"{prefill}","decode":"later"}}"#);
        format!(r#""plan":"epd","profile":{profiles}"#)
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","uncached_tokens":{{"min":{BOUND}}}}},{cold}}},
           {{"match":{{"model":"*"}},{warm}}}"#,
        cold = sides("cold"),
        warm = sides("warm"),
    );
    let (says, turns) = (["cold", "warm"], ["items", "later"]);
    let (stage, registry, said) = stage_over(registry, "", &says, &turns, &bindings);
    for (url, role) in [
        (ENCODER, WorkerType::Encode),
        (PREFILL, WorkerType::Prefill),
        (DECODE, WorkerType::Decode),
    ] {
        let worker = registry.get_by_url(url);
        let found = worker.map(|worker| *worker.worker_type());
        assert_eq!(found, Some(role), "{url} is such a worker of the fleet");
    }
    let policies = &stage.policy_registry;
    let engine = policies.engine().expect("the stage's engine");
    let index = index_handed_to(engine, policies, MODEL);
    (stage, registry, said, index)
}

async fn decided_by(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    said: &Said,
    (tokens, pictured): (usize, bool),
) -> Vec<&'static str> {
    let mut ctx = encode_ctx(registry, None, None, pictured);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; tokens],
    });
    stage.execute(&mut ctx).await.expect("a placement");
    assert_eq!(encoders_of(&ctx), usize::from(pictured), "its encoders");
    said_since(said)
}

fn stores_pictured_blocks(index: &KvIndex, url: &str, blocks: i64) {
    use smg_grpc_client::common_proto::{
        kv_block_extra_key::Key, kv_cache_event::Data, KvBlock, KvBlockExtraKey, KvBlocksStored,
        KvCacheEvent, KvEventBatch, KvMultimodalKey,
    };

    use crate::policies::kv_index::event_monitor::bench_support::IndexFeed;

    let held = |offset: i64| KvBlock {
        block_hash: 100 + offset,
        token_ids: vec![7; BLOCK],
        block_size: i32::try_from(BLOCK).expect("a block's size"),
        extra_keys: if offset == 1 {
            vec![KvBlockExtraKey {
                key: Some(Key::Multimodal(KvMultimodalKey {
                    identifier: "image-hash".to_owned(),
                    offset: 0,
                })),
            }]
        } else {
            Vec::new()
        },
        ..Default::default()
    };
    let batch = KvEventBatch {
        events: vec![KvCacheEvent {
            event_id: 2,
            data: Some(Data::Stored(KvBlocksStored {
                blocks: (1..=blocks).map(held).collect(),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    let mut feed = IndexFeed::new(index, url).expect("a free worker number");
    feed.apply(index, &batch);
}

#[tokio::test]
async fn an_encode_request_takes_the_binding_its_estimated_uncached_tokens_name() {
    let (stage, registry, said, index) = estimating_stage();
    let decided = &|tokens, pictured| decided_by(&stage, &registry, &said, (tokens, pictured));
    for pictured in [true, false] {
        let shape = format!("no block is held, an image: {pictured}");
        assert_eq!(decided(BOUND, pictured).await, ["cold"], "{shape}");
        assert_eq!(decided(BOUND - 1, pictured).await, ["warm"], "{shape}");
    }
    let wait_warm = |pictured| async move {
        // The estimate lies past the prefill's block, once the list's
        // table of holders is read again.
        let mut last = Vec::new();
        let read = async {
            loop {
                last = decided(BOUND, pictured).await;
                if last == ["warm"] {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let read = tokio::time::timeout(READ_WITHIN, read).await;
        let shape = format!("an image: {pictured}");
        assert!(
            read.is_ok(),
            "a prefill's block is read: last {last:?}, {shape}"
        );
        let longer = decided(BOUND + BLOCK, pictured).await;
        assert_eq!(longer, ["cold"], "two blocks past the prefill's, {shape}");
        let under = decided(BOUND + BLOCK - 1, pictured).await;
        assert_eq!(under, ["warm"], "under the bound, {shape}");
    };
    stores_blocks(&index, ENCODER, 2);
    stores_blocks(&index, DECODE, 2);
    stores_blocks(&index, PREFILL, 1);
    wait_warm(false).await;
    assert_eq!(
        decided(BOUND, true).await,
        ["cold"],
        "pictured request must not match media-less blocks"
    );
    stores_pictured_blocks(&index, ENCODER, 2);
    stores_pictured_blocks(&index, DECODE, 2);
    stores_pictured_blocks(&index, PREFILL, 1);
    wait_warm(true).await;
}

#[test]
fn an_encode_overload_refusal_uses_the_encode_profiles_refusal_block() {
    let registry = ec_registry(
        MODEL,
        &[
            (9170, WorkerType::Encode, "ECCPUConnector"),
            (9171, WorkerType::Prefill, "ECCPUConnector"),
            (9172, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "enc": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 521, "headers": { "x-side": "encode" } }
                    }
                }],
                "pick": "round-robin"
            },
            "pair": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "bindings": [{ "plan": "epd", "profile": { "encode": "enc", "prefill": "pair", "decode": "pair" } }]
    }))
    .expect("an encode policy");
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    let applied = config
        .hosted_policy(&spec, &stages)
        .expect("gateway validates encode refusal block");
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, applied);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let encoder = worker_at(&registry, 9170);
    assert!(registry.set_worker_overloaded(&encoder, true));
    let Err(EpdSelectionFailure::Placement(failure)) = stage.select_encode_prefill_decode_workers(
        MODEL,
        PlacementInputs::default(),
        &[vec![1]],
        tests::one_image(false),
        None,
    ) else {
        panic!("expected encode overload failure");
    };
    let answer = stage.pair_failure(MODEL, *failure);
    assert_eq!(answer.status(), StatusCode::from_u16(521).unwrap());
    assert_eq!(answer.headers()["x-side"], "encode");
    assert_eq!(
        error::extract_error_code_from_response(&answer),
        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );
}

#[test]
fn epd_liveness_and_encoder_overload_fallbacks_count_independently() {
    use smg_grand_central::document::AppliedSpec;
    use smg_worker::identity::basic::StallReason;

    use crate::routers::common::placement::tests::{liveness_fallbacks, overload_fallbacks};

    let registry = ec_registry(
        MODEL,
        &[
            (9173, WorkerType::Encode, "ECCPUConnector"),
            (9174, WorkerType::Prefill, "ECCPUConnector"),
            (9175, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let mut spec =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    spec.generation = 1;
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, AppliedSpec::validate(&spec).expect("valid"));
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let encoder = worker_at(&registry, 9173);
    let decode = worker_at(&registry, 9175);

    let cases = [
        ("pair liveness + encoder overload", true, false, true, 1, 1),
        ("pair liveness only", true, false, false, 0, 1),
        ("encoder overload only", false, false, true, 1, 0),
        ("pair overload + encoder overload", false, true, true, 1, 0),
    ];
    for (label, decode_stalled, decode_over, encode_over, want_overload, want_liveness) in cases {
        decode.set_stall(decode_stalled.then_some(StallReason::Wedged));
        registry.set_worker_overloaded(&decode, decode_over);
        registry.set_worker_overloaded(&encoder, encode_over);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let selected = metrics::with_local_recorder(&recorder, || {
            stage.select_encode_prefill_decode_workers(
                MODEL,
                PlacementInputs::default(),
                &[vec![1]],
                tests::one_image(false),
                None,
            )
        });
        assert!(selected.is_ok(), "{label}: selection failed");
        let rendered = recorder.handle().render();
        assert_eq!(
            overload_fallbacks(&rendered),
            want_overload,
            "{label}: overload fallback count"
        );
        assert_eq!(
            liveness_fallbacks(&rendered),
            want_liveness,
            "{label}: liveness fallback count"
        );
    }
}

#[test]
fn epd_after_prefill_decode_again_does_not_double_count_encoder_overload() {
    use smg_grand_central::document::{AppliedSpec, DecodePick};
    use smg_worker::identity::basic::StallReason;

    use crate::routers::common::placement::tests::{liveness_fallbacks, overload_fallbacks};

    let registry = ec_registry(
        MODEL,
        &[
            (9176, WorkerType::Encode, "ECCPUConnector"),
            (9177, WorkerType::Prefill, "ECCPUConnector"),
            (9178, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let mut spec =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    spec.generation = 1;
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, AppliedSpec::validate(&spec).expect("valid"));
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let encoder = worker_at(&registry, 9176);
    let decode_worker = worker_at(&registry, 9178);

    for encode_over in [false, true] {
        decode_worker.set_stall(Some(StallReason::Wedged));
        registry.set_worker_overloaded(&decode_worker, false);
        registry.set_worker_overloaded(&encoder, encode_over);

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let Ok((_encoders, prefill, decode, runtime_type)) =
            metrics::with_local_recorder(&recorder, || {
                stage.placed_encode_prefill_decode_workers(
                    MODEL,
                    PlacementInputs::default(),
                    &[vec![1]],
                    tests::one_image(false),
                    None,
                    EncodeStated::default,
                    None,
                )
            })
        else {
            panic!("encode_over={encode_over}: initial EPD selection failed");
        };
        assert!(decode.owed_behind_prefill());
        let before = recorder.handle().render();
        assert_eq!(
            overload_fallbacks(&before),
            u64::from(encode_over),
            "encode_over={encode_over}: before decode_again overload"
        );
        assert_eq!(
            liveness_fallbacks(&before),
            1,
            "encode_over={encode_over}: before decode_again liveness"
        );

        drop(prefill.guard(None));
        let ahead = decode.ahead(None);
        decode_worker.set_stall(None);
        registry.set_worker_overloaded(&decode_worker, true);

        let routing = RoutingSnapshot {
            prefill_image_prefix: None,
            media_spans: None,
            context_requirements: ContextRequirements::default(),
            routing_text: None,
            rid: None,
            cache_namespace: None,
            needs_vision: false,
            decode_needs_vision: false,
            language_model_reads_grids: true,
            cache_partition: CachePartitionDemand::default(),
            runtime_pin: None,
        };
        let ledger = AttemptLedger::default();
        let request = RequestAgain {
            model_id: MODEL,
            routing: &routing,
            headers: None,
            tokens: &[1, 2, 3],
            prefill_prompt_tokens: 0,
            wire: tests::grpc_wire(runtime_type),
            tried: &[],
            ledger: &ledger,
            claimed: false,
        };
        let (moved, guard) = metrics::with_local_recorder(&recorder, || {
            stage.decode_again(&request, &decode, ahead)
        });
        assert!(moved.is_none());
        assert!(guard.counts(&decode_worker));
        let after = recorder.handle().render();
        assert_eq!(
            overload_fallbacks(&after),
            1,
            "encode_over={encode_over}: after decode_again overload"
        );
        assert_eq!(
            liveness_fallbacks(&after),
            1,
            "encode_over={encode_over}: after decode_again liveness"
        );
    }
}
