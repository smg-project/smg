use std::sync::Arc;

use smg_grpc_client::{
    common_proto, sglang_proto, vllm_proto as proto, SglangSchedulerClient, TraceInjector,
    VllmEngineClient,
};
use tonic::metadata::{MetadataMap, MetadataValue};

mod common;
use common::{generate_request, spawn_mock, spawn_sglang_mock, MockState, TRACE_HEADER};

const TRACE_PARENT: &str = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
const UNSAMPLED_PARENT: &str = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-00";

struct ProbeInjector(&'static str);

impl TraceInjector for ProbeInjector {
    fn inject(
        &self,
        metadata: &mut MetadataMap,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        metadata.insert(TRACE_HEADER, MetadataValue::from_static(self.0));
        Ok(())
    }
}

type Failure = Box<dyn std::error::Error + Send + Sync>;

async fn traced_client() -> Result<(VllmEngineClient, Arc<MockState>), Failure> {
    let (endpoint, state) = spawn_mock().await?;
    let client = VllmEngineClient::connect_with_trace_injector(
        &endpoint,
        Arc::new(ProbeInjector(TRACE_PARENT)),
    )
    .await?;
    Ok((client, state))
}

fn carried(call: &'static str) -> Vec<(&'static str, Option<String>)> {
    vec![(call, Some(TRACE_PARENT.to_owned()))]
}

#[tokio::test]
async fn generate_carries_the_trace_context() {
    let (client, state) = traced_client().await.unwrap();
    let _stream = client.generate(generate_request("traced-1")).await.unwrap();
    assert_eq!(state.traced(), carried("Generate"));
}

#[tokio::test]
async fn generate_framed_carries_the_trace_context() {
    let (client, state) = traced_client().await.unwrap();
    let _stream = client
        .generate_framed(generate_request("traced-framed"))
        .await
        .unwrap();
    assert_eq!(state.traced(), carried("Generate"));
}

#[tokio::test]
async fn the_sglang_framed_generate_preserves_sampled_and_unsampled_parents() {
    for parent in [TRACE_PARENT, UNSAMPLED_PARENT] {
        let (endpoint, state) = spawn_sglang_mock().await.unwrap();
        let client = SglangSchedulerClient::connect_with_trace_injector(
            &endpoint,
            Arc::new(ProbeInjector(parent)),
        )
        .await
        .unwrap();
        let _stream = client
            .generate_framed(sglang_proto::GenerateRequest {
                request_id: "traced-sglang".to_string(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(state.traced(), [("Generate", Some(parent.to_owned()))]);
    }
}

#[tokio::test]
async fn embed_carries_the_trace_context() {
    let (client, state) = traced_client().await.unwrap();
    client.embed(proto::EmbedRequest::default()).await.unwrap();
    assert_eq!(state.traced(), carried("Embed"));
}

#[tokio::test]
async fn flush_cache_carries_the_trace_context() {
    let (client, state) = traced_client().await.unwrap();
    client.flush_cache(1.5).await.unwrap();
    assert_eq!(state.traced(), carried("FlushCache"));
}

#[tokio::test]
async fn start_profile_carries_the_trace_context() {
    let (client, state) = traced_client().await.unwrap();
    client
        .start_profile(common_proto::StartProfileRequest::default())
        .await
        .unwrap();
    assert_eq!(state.traced(), carried("StartProfile"));
}

#[tokio::test]
async fn stop_profile_carries_the_trace_context() {
    let (client, state) = traced_client().await.unwrap();
    client.stop_profile().await.unwrap();
    assert_eq!(state.traced(), carried("StopProfile"));
}

#[tokio::test]
async fn the_plain_connect_injects_nothing() {
    let (endpoint, state) = spawn_mock().await.unwrap();
    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    let _stream = client.generate(generate_request("plain-1")).await.unwrap();
    assert_eq!(state.traced(), [("Generate", None)]);
}
