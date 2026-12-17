//! `vllm.grpc.engine.VllmEngine` over the shared state: each RPC delegates to
//! its handler module.

use std::sync::Arc;

use smg_grpc_client::{
    common_proto as common,
    vllm_engine::RANKED_LOGPROBS_HEADER,
    vllm_proto::{self as vllm, vllm_engine_server::VllmEngine},
};
use tonic::{Request, Response, Status};

use super::{admin, embed, generate, info, State};
use crate::{kv_events, rpc, trace_context, BoxStream};

/// The `VllmEngine` service over the shared state.
#[derive(Clone)]
pub(super) struct VllmEngineService {
    pub(super) state: Arc<State>,
}

#[tonic::async_trait]
impl VllmEngine for VllmEngineService {
    type GenerateStream = BoxStream<vllm::GenerateResponse>;
    type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;

    async fn generate(
        &self,
        request: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let trace_headers = trace_context::trace_headers(request.metadata());
        let request = request.into_inner();
        let ranked = request
            .sampling_params
            .as_ref()
            .and_then(|params| params.logprobs)
            .is_some_and(|count| count != 0);
        let stream = generate::generate(&self.state, request, trace_headers).await;
        let mut response = rpc::generated(&self.state, stream)?;
        if ranked {
            response.metadata_mut().insert(
                RANKED_LOGPROBS_HEADER,
                tonic::metadata::MetadataValue::from_static("1"),
            );
        }
        Ok(response)
    }

    async fn embed(
        &self,
        request: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        embed::embed(&self.state, request.into_inner())
            .await
            .map(Response::new)
    }

    async fn health_check(
        &self,
        _request: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        Ok(Response::new(info::health_check(&self.state)))
    }

    async fn flush_cache(
        &self,
        request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        admin::flush_cache(&self.state, request)
            .await
            .map(Response::new)
    }

    async fn start_profile(
        &self,
        request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        admin::start_profile(&self.state, request)
            .await
            .map(Response::new)
    }

    async fn stop_profile(
        &self,
        request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        admin::stop_profile(&self.state, request)
            .await
            .map(Response::new)
    }

    async fn abort(
        &self,
        request: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        self.state
            .shared
            .registry
            .abort(&request.into_inner().request_ids)?;
        Ok(Response::new(vllm::AbortResponse::default()))
    }

    async fn get_model_info(
        &self,
        _request: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        Ok(Response::new(info::model_info(&self.state)))
    }

    async fn get_server_info(
        &self,
        _request: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        Ok(Response::new(info::server_info(&self.state).await))
    }

    async fn get_loads(
        &self,
        request: Request<vllm::GetLoadsRequest>,
    ) -> Result<Response<vllm::GetLoadsResponse>, Status> {
        info::loads(&self.state, request.into_inner().dp_rank).map(Response::new)
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        rpc::get_tokenizer(&self.state).await
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        rpc::subscribe_kv_events(&self.state, request, kv_events::VLLM_DISABLED_MESSAGE)
    }
}
