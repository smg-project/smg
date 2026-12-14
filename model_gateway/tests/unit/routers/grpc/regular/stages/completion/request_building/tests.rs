use std::sync::Arc;

use futures::FutureExt;
use openai_protocol::completion::CompletionRequest;
use serde_json::json;

use super::*;
use crate::routers::grpc::context::CompletionItem;

/// The build is the preparation's last reader, so each prompt's ids move
/// into its engine request: over a mebibyte of ids a prompt the build
/// allocates less than one prompt's ids, and each request carries its own.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn the_build_moves_each_prompts_ids_into_its_request() {
    use crate::routers::grpc::{
        context::ExecutionPlanKind,
        regular::stages::testing::{components, mock_backend_client},
        testing::bytes_allocated_during,
    };

    const MODEL: &str = "test-model";
    let prompt =
        |offset: u32| -> Vec<u32> { (0..1_u32 << 18).map(|i| (i + offset) % 1000).collect() };
    let prompts = [prompt(0), prompt(1)];
    let id_bytes = (prompts[0].len() * size_of::<u32>()) as u64;
    let (client, _engine) = mock_backend_client(MODEL).await;
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": MODEL, "prompt": ["a", "b"], "max_tokens": 7
    }))
    .expect("a completion request");
    let mut ctx =
        RequestContext::for_completion(Arc::new(request), None, MODEL.to_string(), components());
    ctx.state.clients = Some(ClientSelection::Single { client });
    ctx.state.preparation = Some(PreparationOutput::Completion {
        items: prompts
            .iter()
            .zip(["a", "b"])
            .map(|(ids, text)| CompletionItem {
                text: text.to_string(),
                token_ids: ids.clone(),
            })
            .collect(),
        joined_routing_text: Some("a b".to_string()),
    });
    let stage = CompletionRequestBuildingStage::new(PlanSettings {
        inject_pd_metadata: false,
        plan_kind: ExecutionPlanKind::Single,
    });

    let mut built = None;
    let bytes = bytes_allocated_during(|| built = stage.build(&mut ctx).now_or_never());
    let build = built
        .expect("the build does not wait")
        .map_err(|refusal| refusal.status())
        .expect("built");

    let ExecutionPlan::Batch { requests, .. } = build.plan else {
        panic!("a batch plan")
    };
    assert_eq!(requests.len(), prompts.len());
    for (request, ids) in requests.iter().zip(&prompts) {
        assert_eq!(request.token_ids(), ids.as_slice());
    }
    assert!(
        bytes < id_bytes,
        "the build copied the prepared ids: {bytes} bytes"
    );
}
