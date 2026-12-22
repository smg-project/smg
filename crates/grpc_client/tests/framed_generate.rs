use std::collections::HashMap;

use bytes::Bytes;
use futures::StreamExt;
use smg_grpc_client::{
    sglang_proto as sglang, vllm_proto as proto, SglangSchedulerClient, VllmEngineClient,
};

mod common;
use common::{
    generate_request, spawn_mock, spawn_mock_decoding_up_to, spawn_sglang_mock_decoding_up_to,
};

const CLASS_1080P: usize = 1920 * 1080 * 3 * 4;
const DECODE_LIMIT: usize = 64 << 20;

fn inline_tensor(fill: u8, len: usize) -> proto::TensorData {
    proto::TensorData {
        shape: vec![1, (len / 4) as u32],
        dtype: "float32".into(),
        payload: Some(proto::tensor_data::Payload::Inline(Bytes::from(vec![
            fill;
            len
        ]))),
    }
}

fn framed_request() -> proto::GenerateRequest {
    proto::GenerateRequest {
        request_id: "framed-1".to_string(),
        mm_inputs: Some(proto::MultimodalInputs {
            pixel_values: Some(inline_tensor(1, CLASS_1080P)),
            model_specific_tensors: HashMap::from([(
                "image_grid_thw".to_string(),
                inline_tensor(2, 24),
            )]),
            ..Default::default()
        }),
        extra_mm_inputs: vec![proto::MultimodalInputs {
            pixel_values: Some(inline_tensor(3, 64 * 1024)),
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[tokio::test]
async fn both_generate_paths_read_the_ranked_logprobs_version_per_response() {
    let (endpoint, state) = spawn_mock().await.expect("mock vLLM");
    let client = VllmEngineClient::connect(&endpoint).await.expect("client");
    let mut request = generate_request("ranked");
    request.sampling_params = Some(proto::SamplingParams {
        logprobs: Some(2),
        ..Default::default()
    });
    for (version, expected) in [(Some("1"), true), (None, false), (Some("2"), false)] {
        state.set_ranked_logprobs_version(version);
        for framed in [false, true] {
            let mut stream = if framed {
                client.generate_framed(request.clone()).await
            } else {
                client.generate(request.clone()).await
            }
            .expect("generate");
            assert_eq!(
                stream.has_ranked_output_logprobs(),
                expected,
                "{version:?}, framed={framed}"
            );
            drop(state.lock_tx().take());
            assert!(stream.next().await.is_none());
        }
    }
}

#[tokio::test]
async fn a_framed_request_reaches_the_engine_as_the_request_it_was() {
    let (endpoint, state) = spawn_mock_decoding_up_to(DECODE_LIMIT).await.unwrap();
    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    let request = framed_request();
    let mut stream = client
        .generate_framed(request.clone())
        .await
        .expect("the framed call is accepted");
    drop(state.lock_tx().take());
    assert!(stream.next().await.is_none(), "no message, a clean end");
    assert_eq!(
        state.last_generated().as_ref(),
        Some(&request),
        "the engine decoded the request the client framed"
    );
}

#[tokio::test]
async fn a_failing_engine_reads_back_as_its_status() {
    let (endpoint, state) = spawn_mock_decoding_up_to(DECODE_LIMIT).await.unwrap();
    state.fail_generate_with(tonic::Code::Unavailable);
    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    let error = client
        .generate_framed(framed_request())
        .await
        .err()
        .expect("the trailers-only status");
    assert_eq!(error.code(), tonic::Code::Unavailable);
}

fn framed_sglang_request() -> sglang::GenerateRequest {
    let tensor = |fill: u8, len: usize| sglang::TensorData {
        data: Bytes::from(vec![fill; len]),
        shape: vec![1, (len / 4) as u32],
        dtype: "float32".into(),
    };
    sglang::GenerateRequest {
        request_id: "framed-sglang-1".to_string(),
        mm_inputs: Some(Box::new(sglang::MultimodalInputs {
            pixel_values: Some(tensor(1, CLASS_1080P)),
            model_specific_tensors: HashMap::from([("image_grid_thw".to_string(), tensor(2, 24))]),
            ..Default::default()
        })),
        extra_mm_inputs: vec![sglang::MultimodalInputs {
            pixel_values: Some(tensor(3, 64 * 1024)),
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[tokio::test]
async fn a_framed_sglang_request_reaches_the_engine_as_the_request_it_was() {
    let (endpoint, state) = spawn_sglang_mock_decoding_up_to(DECODE_LIMIT)
        .await
        .unwrap();
    let client = SglangSchedulerClient::connect(&endpoint).await.unwrap();
    let request = framed_sglang_request();
    let mut stream = client
        .generate_framed(request.clone())
        .await
        .expect("the framed call is accepted");
    drop(state.lock_tx_sglang().take());
    assert!(stream.next().await.is_none(), "no message, a clean end");
    assert_eq!(
        state.last_generated_sglang().as_ref(),
        Some(&request),
        "the engine decoded the request the client framed"
    );
}

#[tokio::test]
async fn a_failing_sglang_engine_reads_back_as_its_status() {
    let (endpoint, state) = spawn_sglang_mock_decoding_up_to(DECODE_LIMIT)
        .await
        .unwrap();
    state.fail_generate_with(tonic::Code::Unavailable);
    let client = SglangSchedulerClient::connect(&endpoint).await.unwrap();
    let error = client
        .generate_framed(framed_sglang_request())
        .await
        .err()
        .expect("the trailers-only status");
    assert_eq!(error.code(), tonic::Code::Unavailable);
}
