use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::model_card::ModelCard;
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

pub(crate) fn worker(
    registry: &WorkerRegistry,
    port: u16,
    model: &str,
    role: WorkerType,
    connection: ConnectionMode,
    runtime: RuntimeType,
) {
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .model(ModelCard::new(model).with_alias(format!("{model}-alias")))
                .worker_type(role)
                .connection_mode(connection)
                .runtime_type(runtime)
                .build(),
        ))
        .unwrap();
}

pub(crate) fn registry() -> Arc<WorkerRegistry> {
    let registry = Arc::new(WorkerRegistry::new());
    worker(
        &registry,
        9601,
        "base",
        WorkerType::Regular,
        ConnectionMode::Grpc,
        RuntimeType::Sglang,
    );
    registry
}

#[test]
fn model_suffix_selects_a_preloaded_adapter_and_preserves_exact_names() {
    let registry = registry();
    for base in ["base", "base-alias"] {
        let mut model = format!("{base}:adapter");
        let mut path = None;
        assert_eq!(
            normalize_model(&registry, false, None, &mut model, &mut path).expect("adapter"),
            Some(base.to_string())
        );
        assert_eq!(model, base);
        assert_eq!(path.as_deref(), Some("adapter"));
    }
    worker(
        &registry,
        9602,
        "base:revision",
        WorkerType::Regular,
        ConnectionMode::Grpc,
        RuntimeType::Sglang,
    );
    for literal in [
        "base:revision",
        "base:revision-alias",
        "unknown:adapter",
        "unknown:provider:model",
    ] {
        let mut model = literal.to_string();
        let mut path = None;
        assert!(
            normalize_model(&registry, false, None, &mut model, &mut path)
                .unwrap()
                .is_none()
        );
        assert_eq!(model, literal);
        assert!(path.is_none());
    }
    let mut model = "base:revision:adapter".to_string();
    let mut path = None;
    assert_eq!(
        normalize_model(&registry, false, None, &mut model, &mut path).expect("nested selector"),
        Some("base:revision".to_string())
    );
}

#[test]
fn conflicting_or_empty_adapter_names_are_refused_before_routing() {
    let registry = registry();
    for (model, path) in [
        ("base:", None),
        ("base:  ", None),
        ("base:adapter", Some("other")),
    ] {
        let mut model = model.to_string();
        let mut path = path.map(str::to_string);
        assert_eq!(
            normalize_model(&registry, false, None, &mut model, &mut path)
                .unwrap_err()
                .status(),
            StatusCode::BAD_REQUEST
        );
    }
    let mut model = "base:adapter".to_string();
    let mut path = Some("adapter".to_string());
    assert!(
        normalize_model(&registry, false, None, &mut model, &mut path)
            .unwrap()
            .is_some()
    );
}

#[test]
fn non_sglang_and_http_model_ids_are_not_reinterpreted() {
    for (connection, runtime) in [
        (ConnectionMode::Grpc, RuntimeType::Vllm),
        (ConnectionMode::Http, RuntimeType::Sglang),
    ] {
        let registry = WorkerRegistry::new();
        worker(
            &registry,
            9603,
            "base",
            WorkerType::Regular,
            connection,
            runtime,
        );
        let mut model = "base:adapter".to_string();
        let mut path = None;
        assert!(
            normalize_model(&registry, false, None, &mut model, &mut path)
                .unwrap()
                .is_none()
        );
        assert_eq!(model, "base:adapter");
        assert!(path.is_none());
    }
}
