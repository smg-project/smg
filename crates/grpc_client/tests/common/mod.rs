//! In-process mock engine that records aborted request ids and trace headers, and hands the open
//! generate stream's sender to the test.
#![allow(
    dead_code,
    clippy::allow_attributes,
    reason = "each test binary reads the helpers it needs; the others are unused there"
)]

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use smg_grpc_client::{
    sglang_encoder_proto as sglang_encoder, sglang_proto as sglang, vllm_proto as proto,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{metadata::MetadataValue, transport::Server, Request, Response, Status};

pub mod measure;

pub type GenerateTx = mpsc::Sender<Result<proto::GenerateResponse, Status>>;
pub type SglangGenerateTx = mpsc::Sender<Result<sglang::GenerateResponse, Status>>;
pub type TracedHeaders = (&'static str, Option<String>, Option<String>);

/// The W3C trace context headers, written by the client's trace injector.
pub const TRACE_HEADER: &str = "traceparent";
pub const TRACESTATE_HEADER: &str = "tracestate";

#[derive(Default)]
pub struct MockState {
    generate_tx: Mutex<Option<GenerateTx>>,
    aborted: Mutex<Vec<String>>,
    traced: Mutex<Vec<(&'static str, Option<String>)>>,
    traced_headers: Mutex<Vec<TracedHeaders>>,
    generated: Mutex<Option<proto::GenerateRequest>>,
    generate_status: Mutex<Option<tonic::Code>>,
    ranked_logprobs_version: Mutex<Option<&'static str>>,
    generate_tx_sglang: Mutex<Option<SglangGenerateTx>>,
    generated_sglang: Mutex<Option<sglang::GenerateRequest>>,
}

impl MockState {
    pub fn lock_tx(&self) -> std::sync::MutexGuard<'_, Option<GenerateTx>> {
        self.generate_tx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn aborted_ids(&self) -> Vec<String> {
        self.aborted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn traced(&self) -> Vec<(&'static str, Option<String>)> {
        self.traced
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn traced_headers(&self) -> Vec<TracedHeaders> {
        self.traced_headers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn lock_tx_sglang(&self) -> std::sync::MutexGuard<'_, Option<SglangGenerateTx>> {
        self.generate_tx_sglang
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn last_generated_sglang(&self) -> Option<sglang::GenerateRequest> {
        self.generated_sglang
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn last_generated(&self) -> Option<proto::GenerateRequest> {
        self.generated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn fail_generate_with(&self, code: tonic::Code) {
        *self
            .generate_status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(code);
    }

    pub fn set_ranked_logprobs_version(&self, version: Option<&'static str>) {
        *self
            .ranked_logprobs_version
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = version;
    }

    fn record_trace<T>(&self, call: &'static str, request: &Request<T>) {
        let header = request
            .metadata()
            .get(TRACE_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let state = request
            .metadata()
            .get(TRACESTATE_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        self.traced
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((call, header.clone()));
        self.traced_headers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((call, header, state));
    }
}

#[derive(Clone, Default)]
struct MockEngine {
    state: Arc<MockState>,
}

#[tonic::async_trait]
impl proto::vllm_engine_server::VllmEngine for MockEngine {
    async fn start_profile(
        &self,
        request: Request<smg_grpc_client::common_proto::StartProfileRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::ProfileResponse>, Status> {
        self.state.record_trace("StartProfile", &request);
        Ok(Response::new(
            smg_grpc_client::common_proto::ProfileResponse::default(),
        ))
    }

    async fn stop_profile(
        &self,
        request: Request<smg_grpc_client::common_proto::StopProfileRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::ProfileResponse>, Status> {
        self.state.record_trace("StopProfile", &request);
        Ok(Response::new(
            smg_grpc_client::common_proto::ProfileResponse::default(),
        ))
    }

    type GenerateStream = ReceiverStream<Result<proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.state.record_trace("Generate", &request);
        if let Some(code) = *self
            .state
            .generate_status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(Status::new(code, "scripted"));
        }
        *self
            .state
            .generated
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(request.into_inner());
        let (tx, rx) = mpsc::channel(4);
        *self.state.lock_tx() = Some(tx);
        let mut response = Response::new(ReceiverStream::new(rx));
        if let Some(version) = *self
            .state
            .ranked_logprobs_version
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            response.metadata_mut().insert(
                "smg-vllm-ranked-logprobs",
                MetadataValue::from_static(version),
            );
        }
        Ok(response)
    }

    async fn abort(
        &self,
        request: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        self.state
            .aborted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(request.into_inner().request_ids);
        Ok(Response::new(proto::AbortResponse::default()))
    }

    async fn flush_cache(
        &self,
        request: Request<smg_grpc_client::common_proto::FlushCacheRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::FlushCacheResponse>, Status> {
        self.state.record_trace("FlushCache", &request);
        Ok(Response::new(
            smg_grpc_client::common_proto::FlushCacheResponse {
                success: request.into_inner().timeout_s == 1.5,
                message: "reset result".to_string(),
            },
        ))
    }

    async fn embed(
        &self,
        request: Request<proto::EmbedRequest>,
    ) -> Result<Response<proto::EmbedResponse>, Status> {
        self.state.record_trace("Embed", &request);
        Ok(Response::new(proto::EmbedResponse::default()))
    }

    async fn health_check(
        &self,
        _request: Request<proto::HealthCheckRequest>,
    ) -> Result<Response<proto::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn get_model_info(
        &self,
        _request: Request<proto::GetModelInfoRequest>,
    ) -> Result<Response<proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn get_server_info(
        &self,
        _request: Request<proto::GetServerInfoRequest>,
    ) -> Result<Response<proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn get_loads(
        &self,
        _request: Request<proto::GetLoadsRequest>,
    ) -> Result<Response<proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    type GetTokenizerStream =
        ReceiverStream<Result<smg_grpc_client::common_proto::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<smg_grpc_client::common_proto::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    type SubscribeKvEventsStream =
        ReceiverStream<Result<smg_grpc_client::common_proto::KvEventBatch, Status>>;

    async fn subscribe_kv_events(
        &self,
        _request: Request<smg_grpc_client::common_proto::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }
}

#[tonic::async_trait]
impl sglang::sglang_scheduler_server::SglangScheduler for MockEngine {
    type GenerateStream = ReceiverStream<Result<sglang::GenerateResponse, Status>>;

    async fn generate(
        &self,
        request: Request<sglang::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.state.record_trace("Generate", &request);
        if let Some(code) = *self
            .state
            .generate_status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(Status::new(code, "scripted"));
        }
        *self
            .state
            .generated_sglang
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(request.into_inner());
        let (tx, rx) = mpsc::channel(4);
        *self.state.lock_tx_sglang() = Some(tx);
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn embed(
        &self,
        _request: Request<sglang::EmbedRequest>,
    ) -> Result<Response<sglang::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn health_check(
        &self,
        _request: Request<sglang::HealthCheckRequest>,
    ) -> Result<Response<sglang::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn abort(
        &self,
        _request: Request<sglang::AbortRequest>,
    ) -> Result<Response<sglang::AbortResponse>, Status> {
        Ok(Response::new(sglang::AbortResponse::default()))
    }

    async fn get_model_info(
        &self,
        _request: Request<sglang::GetModelInfoRequest>,
    ) -> Result<Response<sglang::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn get_server_info(
        &self,
        _request: Request<sglang::GetServerInfoRequest>,
    ) -> Result<Response<sglang::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn get_loads(
        &self,
        _request: Request<sglang::GetLoadsRequest>,
    ) -> Result<Response<sglang::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn flush_cache(
        &self,
        _request: Request<smg_grpc_client::common_proto::FlushCacheRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn start_profile(
        &self,
        _request: Request<smg_grpc_client::common_proto::StartProfileRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn stop_profile(
        &self,
        _request: Request<smg_grpc_client::common_proto::StopProfileRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    type GetTokenizerStream =
        ReceiverStream<Result<smg_grpc_client::common_proto::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<smg_grpc_client::common_proto::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    type SubscribeKvEventsStream =
        ReceiverStream<Result<smg_grpc_client::common_proto::KvEventBatch, Status>>;

    async fn subscribe_kv_events(
        &self,
        _request: Request<smg_grpc_client::common_proto::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn load_lo_ra_adapter(
        &self,
        _request: Request<sglang::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sglang::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _request: Request<sglang::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sglang::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _request: Request<sglang::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sglang::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }
}

#[tonic::async_trait]
impl sglang_encoder::sglang_encoder_server::SglangEncoder for MockEngine {
    async fn encode(
        &self,
        request: Request<sglang_encoder::EncodeRequest>,
    ) -> Result<Response<sglang_encoder::EncodeResponse>, Status> {
        self.state.record_trace("Encode", &request);
        Ok(Response::new(sglang_encoder::EncodeResponse::default()))
    }

    async fn send(
        &self,
        _request: Request<sglang_encoder::SendRequest>,
    ) -> Result<Response<sglang_encoder::SendResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }

    async fn scheduler_receive_url(
        &self,
        _request: Request<sglang_encoder::SchedulerReceiveUrlRequest>,
    ) -> Result<Response<sglang_encoder::SchedulerReceiveUrlResponse>, Status> {
        Err(Status::unimplemented("unused in tests"))
    }
}

#[derive(Clone, Copy)]
pub enum Wire {
    Vllm,
    Sglang,
}

pub async fn spawn_mock(
) -> Result<(String, Arc<MockState>), Box<dyn std::error::Error + Send + Sync>> {
    serve(Wire::Vllm, None).await
}

pub async fn spawn_sglang_mock(
) -> Result<(String, Arc<MockState>), Box<dyn std::error::Error + Send + Sync>> {
    serve(Wire::Sglang, None).await
}

pub async fn spawn_sglang_mock_decoding_up_to(
    max_message_bytes: usize,
) -> Result<(String, Arc<MockState>), Box<dyn std::error::Error + Send + Sync>> {
    serve(Wire::Sglang, Some(max_message_bytes)).await
}

pub async fn spawn_mock_decoding_up_to(
    max_message_bytes: usize,
) -> Result<(String, Arc<MockState>), Box<dyn std::error::Error + Send + Sync>> {
    serve(Wire::Vllm, Some(max_message_bytes)).await
}

async fn serve(
    wire: Wire,
    max_message_bytes: Option<usize>,
) -> Result<(String, Arc<MockState>), Box<dyn std::error::Error + Send + Sync>> {
    let mock = MockEngine::default();
    let state = Arc::clone(&mock.state);
    let router = match wire {
        Wire::Vllm => {
            let mut service = proto::vllm_engine_server::VllmEngineServer::new(mock);
            if let Some(bytes) = max_message_bytes {
                service = service.max_decoding_message_size(bytes);
            }
            Server::builder().add_service(service)
        }
        Wire::Sglang => {
            let mut service =
                sglang::sglang_scheduler_server::SglangSchedulerServer::new(mock.clone());
            let mut encoder = sglang_encoder::sglang_encoder_server::SglangEncoderServer::new(mock);
            if let Some(bytes) = max_message_bytes {
                service = service.max_decoding_message_size(bytes);
                encoder = encoder.max_decoding_message_size(bytes);
            }
            Server::builder().add_service(service).add_service(encoder)
        }
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(router.serve_with_incoming(TcpListenerStream::new(listener)));
    Ok((format!("http://{addr}"), state))
}

pub fn generate_request(id: &str) -> proto::GenerateRequest {
    proto::GenerateRequest {
        request_id: id.to_string(),
        ..Default::default()
    }
}

pub async fn wait_for_abort(state: &MockState) -> Vec<String> {
    for _ in 0..200 {
        let ids = state.aborted_ids();
        if !ids.is_empty() {
            return ids;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    state.aborted_ids()
}
