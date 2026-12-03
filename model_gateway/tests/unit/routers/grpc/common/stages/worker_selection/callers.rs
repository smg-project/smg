//! The cases of a request's caller stated to Grand Central by the regular
//! selection: a first selection off the request's input, and a retry off
//! the meta and the headers the build kept. The spec in force gives one
//! tenant a profile of its own, and the bands over `default` another.

use openai_protocol::model_card::ModelCard;
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};

use super::{
    tests::{prepared_ctx, regular_stage, retained_plan},
    *,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::routers::common::place_request::callers::{callers_spec_behind, unmatched_engine_on};
use crate::{
    middleware::TenantRequestMeta,
    routers::{
        common::place_request::callers::{
            asking, callers_engine_on, leasing_callers_engine_on, Said, OWN_TENANT,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "test-model";

/// A regular stage over two workers of [`MODEL`], with the registry a
/// request's context is made over.
fn workers_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    for url in ["grpc://127.0.0.1:8841", "grpc://127.0.0.1:8842"] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    (regular_stage(Arc::clone(&registry)), registry)
}

/// [`workers_stage`] whose requests Grand Central decides under the spec
/// of [`callers_engine_on`], or of [`leasing_callers_engine_on`] where
/// `leased`. With it, what the spec's profiles said.
fn stage(leased: bool) -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let (stage, registry) = workers_stage();
    let said = if leased {
        leasing_callers_engine_on(&stage.policy_registry)
    } else {
        callers_engine_on(&stage.policy_registry)
    };
    (stage, registry, said)
}

fn caller(tenant: &str) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new(tenant))
}

/// What the profiles said since the last read.
fn said_since(said: &Said) -> Vec<&'static str> {
    std::mem::take(&mut *said.lock().expect("the profiles said"))
}

/// A first selection states the request's caller off its input: the
/// tenant's own profile takes the requests of its tenant and no other's,
/// and the bands' profile another tenant's request in a band over
/// `default`. A request whose input holds no meta states no caller.
#[tokio::test]
async fn a_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = stage(false);
    for (tenant, class, profile) in [
        (Some(OWN_TENANT), None, "own"),
        (Some(OWN_TENANT), Some("interactive"), "own"),
        (Some("auth:other"), None, "rest"),
        (Some("auth:other"), Some("interactive"), "high"),
        (None, Some("interactive"), "rest"),
    ] {
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.input.tenant_request_meta = tenant.map(caller);
        ctx.input.headers = class.map(asking);
        stage.execute(&mut ctx).await.expect("a selection");
        assert_eq!(said_since(&said), [profile], "{tenant:?} {class:?}");
    }
}

/// One request of each binding, selected and then retried twice, under a
/// spec whose stages take a lease's words where `leased`. A retry holds
/// the request no more. It states the caller again off the meta and the
/// headers the build kept, so the binding its caller names decides each
/// retry as it decided the first attempt. The first answer keeps the
/// engine's side where `leased`, and none where not.
async fn each_retry_is_decided_by_the_binding_its_caller_names(leased: bool) {
    let (stage, registry, said) = stage(leased);
    let plan = retained_plan(&[1, 2, 3]);
    for (tenant, class, profile) in [
        (OWN_TENANT, None, "own"),
        ("auth:other", Some("interactive"), "high"),
        ("auth:other", None, "rest"),
    ] {
        let mut first = prepared_ctx(Arc::clone(&registry), None);
        first.input.tenant_request_meta = Some(caller(tenant));
        first.input.headers = class.map(asking);
        stage.execute(&mut first).await.expect("a selection");
        let Some(WorkerSelection::Single { worker }) = first.state.workers.as_ref() else {
            panic!("a single selection");
        };
        assert_eq!(worker.keeps_side(), leased, "{tenant} {class:?}");

        let mut retry = Box::new(first).into_dispatch().expect("the build");
        for _ in 0..2 {
            stage.reselect(&mut retry, &plan).await.expect("a retry");
        }
        assert_eq!(said_since(&said), [profile; 3], "{tenant} {class:?}");
    }
}

/// A retry is decided by the binding its caller names, where the engine
/// is owed nothing of the request.
#[tokio::test]
async fn a_retry_is_decided_by_the_binding_its_caller_names() {
    each_retry_is_decided_by_the_binding_its_caller_names(false).await;
}

/// The same where the engine is owed the request's events and the answer
/// keeps the engine's side of the request.
#[tokio::test]
async fn a_leased_retry_is_decided_by_the_binding_its_caller_names() {
    each_retry_is_decided_by_the_binding_its_caller_names(true).await;
}

/// A spec pushed between a request's two attempts decides the retry by
/// the request's caller. The spec before it matched by no caller, so the
/// first attempt stated none and read none. The retry states the caller
/// under the spec then in force: the tenant's own profile takes its
/// request, and the bands' profile another tenant's in a band over
/// `default`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_retry_behind_a_pushed_spec_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry) = workers_stage();
    let policies = &stage.policy_registry;
    let said = unmatched_engine_on(policies);
    let plan = retained_plan(&[1, 2, 3]);
    let callers = [
        (OWN_TENANT, None, "own"),
        ("auth:other", Some("interactive"), "high"),
        ("auth:other", None, "rest"),
    ];
    let mut retries = Vec::new();
    for (tenant, class, _) in callers {
        let mut first = prepared_ctx(Arc::clone(&registry), None);
        first.input.tenant_request_meta = Some(caller(tenant));
        first.input.headers = class.map(asking);
        stage.execute(&mut first).await.expect("a selection");
        retries.push(Box::new(first).into_dispatch().expect("the build"));
    }
    assert_eq!(said_since(&said), ["rest"; 3], "no caller is stated yet");

    let (document, spec) = callers_spec_behind(&said);
    let engine = policies.engine().expect("the engine of the spec before");
    let put = policies.put_pushed(engine, &registry, document, spec);
    assert!(put.is_ok(), "the engine's next number");

    for ((tenant, class, profile), mut retry) in callers.into_iter().zip(retries) {
        stage.reselect(&mut retry, &plan).await.expect("a retry");
        assert_eq!(said_since(&said), [profile], "{tenant} {class:?}");
    }
}
