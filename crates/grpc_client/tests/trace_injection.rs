use std::{sync::Arc, time::Duration};

use smg_grpc_client::{
    common_proto, sglang_encoder_proto, sglang_proto, vllm_proto as proto, SglangSchedulerClient,
    TraceInjector, VllmEngineClient,
};
use tonic::metadata::{MetadataMap, MetadataValue};

mod common;
use common::{
    generate_request, spawn_mock, spawn_sglang_mock, MockState, TRACESTATE_HEADER, TRACE_HEADER,
};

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

#[tokio::test]
async fn encode_native_carries_sampled_and_unsampled_trace_context() {
    struct StateInjector(&'static str, &'static str);
    impl TraceInjector for StateInjector {
        fn inject(
            &self,
            metadata: &mut MetadataMap,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            metadata.insert(TRACE_HEADER, MetadataValue::from_static(self.0));
            metadata.insert(TRACESTATE_HEADER, MetadataValue::from_static(self.1));
            Ok(())
        }
    }

    struct FailingInjector;
    impl TraceInjector for FailingInjector {
        fn inject(
            &self,
            _metadata: &mut MetadataMap,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Err("injector error".into())
        }
    }

    let make_req = |id: &str| sglang_encoder_proto::EncodeRequest {
        req_id: id.to_string(),
        ..Default::default()
    };

    for parent in [TRACE_PARENT, UNSAMPLED_PARENT] {
        let (endpoint, state) = spawn_sglang_mock().await.unwrap();
        let client = SglangSchedulerClient::connect_with_trace_injector(
            &endpoint,
            Arc::new(StateInjector(parent, "vendor=a")),
        )
        .await
        .unwrap();
        client
            .encode_native(make_req("enc-traced"), Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(
            state.traced_headers(),
            [(
                "Encode",
                Some(parent.to_owned()),
                Some("vendor=a".to_owned()),
            )]
        );
    }

    let (endpoint, state) = spawn_sglang_mock().await.unwrap();
    let plain = SglangSchedulerClient::connect(&endpoint).await.unwrap();
    plain
        .encode_native(make_req("enc-plain"), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(state.traced_headers(), [("Encode", None, None)]);

    let (endpoint, state) = spawn_sglang_mock().await.unwrap();
    let failing =
        SglangSchedulerClient::connect_with_trace_injector(&endpoint, Arc::new(FailingInjector))
            .await
            .unwrap();
    failing
        .encode_native(make_req("enc-failing-injector"), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(state.traced_headers(), [("Encode", None, None)]);
}
