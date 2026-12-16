//! The cases count the bytes a build allocates by the allocator's own
//! counter, so they stand where the lib's test binary runs under it.
#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

use std::sync::Arc;

use futures::FutureExt;
use serde_json::json;

use super::*;
use crate::routers::grpc::{
    context::ClientSelection,
    proto_wrapper::ProtoRequest,
    regular::stages::testing::{components, mock_backend_client},
    testing::bytes_allocated_during,
};

const MODEL: &str = "test-model";

/// A prepared input told apart by `offset`: a text of 64 KiB beside a
/// mebibyte of ids.
fn prepared(offset: u8) -> (String, Vec<u32>) {
    let text = char::from(b'a' + offset).to_string().repeat(1 << 16);
    let ids = (0..1_u32 << 18)
        .map(|i| (i + u32::from(offset)) % 1000)
        .collect();
    (text, ids)
}

/// The plan the build makes of `inputs` on the mock engine's client, and the
/// bytes the build allocated.
async fn build_counted(inputs: &[(String, Vec<u32>)]) -> (ExecutionPlan, u64) {
    let (client, _engine) = mock_backend_client(MODEL).await;
    let request: EmbeddingRequest =
        serde_json::from_value(json!({"model": MODEL, "input": "hi"})).expect("a request");
    let mut ctx =
        RequestContext::for_embedding(Arc::new(request), None, MODEL.to_string(), components());
    ctx.state.clients = Some(ClientSelection::Single { client });
    ctx.state.preparation = Some(PreparationOutput::Embedding {
        inputs: inputs
            .iter()
            .map(|(text, ids)| EmbeddingInput {
                text: Some(text.clone()),
                token_ids: ids.clone(),
            })
            .collect(),
    });
    let stage = EmbeddingRequestBuildingStage::new();

    let mut built = None;
    let bytes = bytes_allocated_during(|| built = stage.build(&mut ctx).now_or_never());
    let build = built
        .expect("the build does not wait")
        .map_err(|refusal| refusal.status())
        .expect("built");
    (build.plan, bytes)
}

/// The engine request carries the input's text and every one of its ids.
fn assert_carries(request: &ProtoEmbedRequest, (text, ids): &(String, Vec<u32>)) {
    assert_eq!(request.token_ids(), ids.as_slice());
    let ProtoEmbedRequest::Vllm(request) = request else {
        panic!("the mock engine's wire")
    };
    let carried = request.tokenized.as_ref().map(|input| &input.original_text);
    assert_eq!(carried, Some(text));
}

/// The build is the preparation's last reader, so a single input's text and
/// ids move into the engine's request: the build allocates less than the
/// text, and the request carries the text and every id.
#[tokio::test]
async fn the_build_moves_a_single_inputs_text_and_ids_into_its_request() {
    let input = prepared(0);
    let (plan, bytes) = build_counted(std::slice::from_ref(&input)).await;

    let ExecutionPlan::Single(ProtoRequest::Embed(request)) = plan else {
        panic!("a single embed plan")
    };
    assert_carries(&request, &input);
    assert!(
        bytes < input.0.len() as u64,
        "the build copied the prepared input: {bytes} bytes"
    );
}

/// Each input of a batch moves into its own engine request: the build
/// allocates less than one input's text, and each request carries its own
/// text and ids.
#[tokio::test]
async fn the_build_moves_each_inputs_text_and_ids_into_its_request() {
    let inputs = [prepared(0), prepared(1)];
    let (plan, bytes) = build_counted(&inputs).await;

    let ExecutionPlan::EmbedBatch { requests, .. } = plan else {
        panic!("an embed batch plan")
    };
    assert_eq!(requests.len(), inputs.len());
    for (request, input) in requests.iter().zip(&inputs) {
        assert_carries(request, input);
    }
    assert!(
        bytes < inputs[0].0.len() as u64,
        "the build copied the prepared inputs: {bytes} bytes"
    );
}
