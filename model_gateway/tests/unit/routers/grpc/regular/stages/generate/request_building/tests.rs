use std::sync::Arc;

use openai_protocol::generate::GenerateRequest;
use serde_json::json;

use super::*;
use crate::routers::grpc::context::PreparationOutput;

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn the_build_moves_the_prepared_ids_into_the_request() {
    use crate::routers::grpc::{
        context::ExecutionPlanKind,
        proto_wrapper::ProtoRequest,
        regular::stages::testing::{components, mock_backend_client},
        testing::bytes_allocated_during,
    };

    const MODEL: &str = "test-model";
    let ids: Vec<u32> = (0..1_u32 << 18).map(|i| i % 1000).collect();
    let id_bytes = (ids.len() * size_of::<u32>()) as u64;
    let (client, _engine) = mock_backend_client(MODEL).await;
    let request: GenerateRequest =
        serde_json::from_value(json!({"model": MODEL, "text": "hi"})).expect("a generate request");
    let mut ctx =
        RequestContext::for_generate(Arc::new(request), None, MODEL.to_string(), components());
    ctx.state.clients = Some(ClientSelection::Single { client });
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: ids.clone(),
    });
    let stage = GenerateRequestBuildingStage::new(PlanSettings {
        inject_pd_metadata: false,
        plan_kind: ExecutionPlanKind::Single,
    });

    let mut built = None;
    let bytes = bytes_allocated_during(|| built = Some(stage.build_plan(&mut ctx)));
    let build = built
        .expect("the build ran")
        .map_err(|refusal| refusal.status())
        .expect("built");

    let ExecutionPlan::Single(ProtoRequest::Generate(request)) = build.plan else {
        panic!("a single generate plan")
    };
    assert_eq!(request.token_ids(), ids.as_slice());
    assert!(
        bytes < id_bytes,
        "the build copied the prepared ids: {bytes} bytes"
    );
}

#[tokio::test]
async fn pd_generate_stage_builds_single_plan_for_single_selection() {
    use smg_worker::identity::basic::{Worker, WorkerType};

    use crate::routers::grpc::{
        backend_client::BasicWorkerBuilder,
        context::{ExecutionPlanKind, WorkerSelection},
        proto_wrapper::ProtoRequest,
        regular::stages::testing::{components, mock_backend_client},
    };

    const MODEL: &str = "test-model";
    let (client, engine) = mock_backend_client(MODEL).await;
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-0:30001")
            .worker_type(WorkerType::Decode)
            .build(),
    );
    let request: GenerateRequest = serde_json::from_value(json!({
        "model": MODEL, "text": "hi", "rid": "client-rid-1"
    }))
    .expect("generate request");
    let mut ctx =
        RequestContext::for_generate(Arc::new(request), None, MODEL.to_string(), components());
    ctx.state.workers = Some(WorkerSelection::Single {
        worker: worker.into(),
    });
    ctx.state.clients = Some(ClientSelection::Single { client });
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![1, 2, 3],
    });
    let stage = GenerateRequestBuildingStage::new(PlanSettings {
        inject_pd_metadata: true,
        plan_kind: ExecutionPlanKind::PrefillDecode,
    });

    let mut build = stage
        .build_plan(&mut ctx)
        .map_err(|r| r.status())
        .expect("generate single plan built");
    assert!(matches!(
        build.plan,
        ExecutionPlan::Single(ProtoRequest::Generate(_))
    ));
    let first_id = build.plan.request_id().to_string();
    assert!(
        first_id.starts_with("client-rid-1-"),
        "PD pipeline must suffix client rid even on local first attempt: {first_id}"
    );
    build.stamp.id.restamp(&mut build.plan).expect("restamp");
    assert_ne!(
        build.plan.request_id(),
        first_id,
        "retry onto PD pair must mint a fresh suffixed engine id"
    );
    engine.abort();
}
