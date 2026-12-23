//! gRPC clients for vLLM, TensorRT-LLM, MLX, TokenSpeed, and SGLang backends.

pub use smg_worker::{common_proto, worker::KvChannelPrep};
pub mod abort_on_drop;
pub mod channel;
pub mod codec;
pub mod constraint_failure;
pub mod engine_labels;
pub mod engine_load;
#[cfg(feature = "engine-port")]
pub mod engine_port;
mod framed;
pub mod media_fault;
pub mod media_hints;
pub mod media_identity;
pub mod mlx_engine;
pub mod request_deadline;
mod request_fields;
pub mod sglang_managed;
pub mod sglang_scheduler;
pub mod tokenizer_bundle;
pub mod tokenspeed_encoder;
pub mod tokenspeed_scheduler;
pub mod trtllm_service;
pub mod vllm_engine;

use std::sync::Arc;

pub use abort_on_drop::{AbortOnDropClient, AbortOnDropStream};
pub use channel::{
    connect_channel, connect_channel_with, connect_channel_with_timeout, connect_channel_with_tls,
    dial_failure_without_peer, is_keep_alive_timeout, is_transport_failure,
    keep_alive_timeout_status, normalize_grpc_endpoint, Channel, GrpcTlsConfig,
    DEFAULT_CONNECT_TIMEOUT, INSTANCE_ID_METADATA_KEY,
};
pub use constraint_failure::{
    constraint_failed_status, constraint_refused_status, is_constraint_failure,
    is_constraint_refusal, CONSTRAINT_FAILED_METADATA_KEY, CONSTRAINT_REFUSED_METADATA_KEY,
};
pub use h2;
pub use media_fault::{media_code, stamp_media_code, WorkerMediaFault, MEDIA_CODE_METADATA_KEY};
pub use media_hints::MediaItemHints;
pub use mlx_engine::{proto as mlx_proto, MlxEngineClient};
pub use request_deadline::{is_request_timeout, RequestDeadline};
pub use request_fields::{FormatSetAside, OutputConstraint};
pub use sglang_scheduler::{
    proto as sglang_proto, SglangGenerateRequestOptions, SglangSchedulerClient,
};
pub use tokenspeed_encoder::{tokenspeed_encoder_proto, TokenSpeedEncoderClient};
pub use tokenspeed_scheduler::{tokenspeed_proto, TokenSpeedSchedulerClient};
use tonic::{codegen::http::uri::PathAndQuery, metadata::MetadataMap};
pub use trtllm_service::{proto as trtllm_proto, TrtllmServiceClient};
pub use vllm_engine::{proto as vllm_proto, VllmEngineClient};

macro_rules! impl_get_tokenizer {
    () => {
        pub async fn get_tokenizer(
            &self,
        ) -> Result<
            $crate::tokenizer_bundle::StreamBundle,
            Box<dyn std::error::Error + Send + Sync>,
        > {
            use $crate::common_proto::GetTokenizerRequest;
            let request = tonic::Request::new(GetTokenizerRequest {});
            let mut client = self.client.clone();
            $crate::tokenizer_bundle::collect_bundle_from_rpc(
                client.get_tokenizer(request),
                |chunk| (chunk.data, chunk.sha256),
                std::time::Duration::from_secs(120),
            )
            .await
        }
    };
}
pub(crate) use impl_get_tokenizer;

/// The servicer bounds its own scheduler round-trip at `max(30, timeout_s + 10)` seconds, so the
/// margin must cover that budget plus transport overhead.
pub const FLUSH_RPC_DEADLINE_MARGIN: std::time::Duration = std::time::Duration::from_secs(45);

/// Stopping a profile can take a long time while the backend serializes large traces.
pub const PROFILE_RPC_DEADLINE: std::time::Duration = std::time::Duration::from_secs(630);

/// The abort runs in a detached task no caller can cancel; bounding it stops those tasks
/// accumulating against a wedged backend.
pub const ABORT_RPC_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);

macro_rules! impl_flush_cache {
    () => {
        /// `timeout_s`: 0 = flush immediately (fails if requests are in flight), >0 = wait up to
        /// that many seconds for the scheduler to go idle first.
        pub async fn flush_cache(
            &self,
            timeout_s: f32,
        ) -> Result<$crate::common_proto::FlushCacheResponse, tonic::Status> {
            tracing::debug!("Requesting cache flush (timeout_s={timeout_s})");
            let mut request =
                tonic::Request::new($crate::common_proto::FlushCacheRequest { timeout_s });
            if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
                tracing::warn!("Failed to inject trace context: {}", e);
            }
            let deadline = std::time::Duration::from_secs_f32(timeout_s.max(0.0))
                + $crate::FLUSH_RPC_DEADLINE_MARGIN;
            let mut client = self.client.clone();
            let response = tokio::time::timeout(deadline, client.flush_cache(request))
                .await
                .map_err(|_| {
                    tonic::Status::deadline_exceeded(format!(
                        "FlushCache did not complete within {deadline:?}"
                    ))
                })??;
            Ok(response.into_inner())
        }
    };
}
pub(crate) use impl_flush_cache;

macro_rules! impl_admin_ops {
    () => {
        $crate::impl_flush_cache!();

        /// Start the profiler on the backend scheduler; `DEADLINE_EXCEEDED` when it does not answer
        /// within `PROFILE_RPC_DEADLINE`.
        pub async fn start_profile(
            &self,
            req: $crate::common_proto::StartProfileRequest,
        ) -> Result<$crate::common_proto::ProfileResponse, tonic::Status> {
            tracing::debug!("Requesting profile start");
            let mut request = tonic::Request::new(req);
            if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
                tracing::warn!("Failed to inject trace context: {}", e);
            }
            let mut client = self.client.clone();
            let response =
                tokio::time::timeout($crate::PROFILE_RPC_DEADLINE, client.start_profile(request))
                    .await
                    .map_err(|_| {
                        tonic::Status::deadline_exceeded(format!(
                            "StartProfile did not complete within {:?}",
                            $crate::PROFILE_RPC_DEADLINE
                        ))
                    })??;
            Ok(response.into_inner())
        }

        /// Stop the profiler on the backend scheduler and export traces; `DEADLINE_EXCEEDED` when
        /// it does not answer within `PROFILE_RPC_DEADLINE`.
        pub async fn stop_profile(
            &self,
        ) -> Result<$crate::common_proto::ProfileResponse, tonic::Status> {
            tracing::debug!("Requesting profile stop");
            let mut request = tonic::Request::new($crate::common_proto::StopProfileRequest {});
            if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
                tracing::warn!("Failed to inject trace context: {}", e);
            }
            let mut client = self.client.clone();
            let response =
                tokio::time::timeout($crate::PROFILE_RPC_DEADLINE, client.stop_profile(request))
                    .await
                    .map_err(|_| {
                        tonic::Status::deadline_exceeded(format!(
                            "StopProfile did not complete within {:?}",
                            $crate::PROFILE_RPC_DEADLINE
                        ))
                    })??;
            Ok(response.into_inner())
        }
    };
}
pub(crate) use impl_admin_ops;

/// A servicer's state snapshot is cut into chunks of 2,048 blocks, which can exceed tonic's 4 MiB
/// default at large block sizes.
pub const KV_EVENT_MAX_DECODING_MESSAGE_SIZE: usize = 64 * 1024 * 1024;

macro_rules! impl_subscribe_kv_events {
    () => {
        /// Pre-dial the KV-event sibling; returns its caller-bound verdict, or `OutOfRange` once on peer change.
        pub async fn prepare_kv_events_channel(
            &self,
        ) -> Result<$crate::KvChannelPrep, tonic::Status> {
            self.channel.prepare_sibling().await
        }
        /// Run a primary probe and discard (`None`) completions from superseded HTTP/2 connections.
        pub async fn probe_primary_transport<F, Fut, T, E>(&self, f: F) -> Option<Result<T, E>>
        where
            F: FnOnce() -> Fut,
            Fut: std::future::Future<Output = Result<T, E>>,
        {
            self.channel.same_primary_transport(f).await
        }
        /// Subscribe to KV cache events from the backend.
        pub async fn subscribe_kv_events(
            &self,
            start_sequence_number: u64,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe_kv_events_asking(start_sequence_number, 0, false, None)
                .await
        }

        /// The caller must skip `load_only` batches before any sequence check; one that dedupes by
        /// `sequence_number` alone belongs on [`Self::subscribe_kv_events`].
        pub async fn subscribe_kv_events_with_load_records(
            &self,
            start_sequence_number: u64,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe_kv_events_with_load_records_at(start_sequence_number, 0)
                .await
        }

        /// Like [`Self::subscribe_kv_events_with_load_records`], echoing the publisher incarnation
        /// `start_sequence_number` belongs to so a restarted relay rejects the stale cursor.
        pub async fn subscribe_kv_events_with_load_records_at(
            &self,
            start_sequence_number: u64,
            publisher_incarnation: u64,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe_kv_events_asking(
                start_sequence_number,
                publisher_incarnation,
                true,
                None,
            )
            .await
        }

        /// Subscribe to KV cache events with load records using a prepared transport verdict.
        pub async fn subscribe_kv_events_with_load_records_prepared(
            &self,
            start_sequence_number: u64,
            publisher_incarnation: u64,
            prep: $crate::KvChannelPrep,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe_kv_events_asking(
                start_sequence_number,
                publisher_incarnation,
                true,
                Some(prep),
            )
            .await
        }

        /// A servicer that predates `loads_only` streams its events too; the caller drops them.
        pub async fn subscribe_load_records(
            &self,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe(
                $crate::common_proto::SubscribeKvEventsRequest {
                    start_sequence_number: 0,
                    load_records_before_first_batch: true,
                    loads_only: true,
                    content_hashes_only: false,
                    publisher_incarnation: 0,
                },
                None,
            )
            .await
        }

        /// Subscribe to load records using a prepared transport verdict.
        pub async fn subscribe_load_records_prepared(
            &self,
            prep: $crate::KvChannelPrep,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe(
                $crate::common_proto::SubscribeKvEventsRequest {
                    start_sequence_number: 0,
                    load_records_before_first_batch: true,
                    loads_only: true,
                    content_hashes_only: false,
                    publisher_incarnation: 0,
                },
                Some(prep),
            )
            .await
        }

        async fn subscribe_kv_events_asking(
            &self,
            start_sequence_number: u64,
            publisher_incarnation: u64,
            load_records_before_first_batch: bool,
            prep: Option<$crate::KvChannelPrep>,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            self.subscribe(
                $crate::common_proto::SubscribeKvEventsRequest {
                    start_sequence_number,
                    load_records_before_first_batch,
                    loads_only: false,
                    content_hashes_only: false,
                    publisher_incarnation,
                },
                prep,
            )
            .await
        }

        async fn subscribe(
            &self,
            request: $crate::common_proto::SubscribeKvEventsRequest,
            prep: Option<$crate::KvChannelPrep>,
        ) -> Result<tonic::Streaming<$crate::common_proto::KvEventBatch>, tonic::Status> {
            let (ch, _) = self
                .channel
                .kv_channel(Some(!request.loads_only), prep)
                .await?;
            let request = tonic::Request::new(request);
            let mut client = Self::proto_client(ch)
                .max_decoding_message_size($crate::KV_EVENT_MAX_DECODING_MESSAGE_SIZE);
            let response = client.subscribe_kv_events(request).await?;
            Ok(response.into_inner())
        }
    };
}
pub(crate) use impl_subscribe_kv_events;

/// Trait for injecting trace context into gRPC metadata.
pub trait TraceInjector: Send + Sync {
    /// Inject trace context into the given metadata map.
    fn inject(
        &self,
        metadata: &mut MetadataMap,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;
}

/// A no-op trace injector that does nothing.
#[derive(Clone, Default)]
pub struct NoopTraceInjector;

impl TraceInjector for NoopTraceInjector {
    fn inject(
        &self,
        _metadata: &mut MetadataMap,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }
}

pub type BoxedTraceInjector = Arc<dyn TraceInjector>;

/// The method extension the generated call sets is left out: no layer of this client reads it, and
/// setting it allocates on every request.
pub(crate) async fn boxed_generate<Req, Resp>(
    grpc: &mut tonic::client::Grpc<Channel>,
    request: tonic::Request<Req>,
    path: &'static str,
) -> Result<tonic::Response<tonic::Streaming<Box<Resp>>>, tonic::Status>
where
    Req: prost::Message + Send + Sync + 'static,
    Resp: prost::Message + Default + Send + Sync + 'static,
{
    grpc.ready()
        .await
        .map_err(|e| tonic::Status::unknown(format!("Service was not ready: {e}")))?;
    grpc.server_streaming(
        request,
        PathAndQuery::from_static(path),
        codec::SizedProstCodec::<Req, Box<Resp>>::default(),
    )
    .await
}

pub(crate) const fn service_name_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The invoking module defines the `AbortOnDropStream` alias `generate` returns
/// (`crate::AbortOnDropStream<Box<$proto::GenerateResponse>, Self>`).
macro_rules! impl_engine_client_basics {
    ($proto:ident, $proto_client:path, $display_name:literal, $service:literal, $generated_service:expr) => {
        $crate::impl_engine_client_basics!(
            $proto,
            $proto_client,
            $display_name,
            $service,
            $generated_service,
            None::<usize>
        );
    };
    ($proto:ident, $proto_client:path, $display_name:literal, $service:literal, $generated_service:expr, $receive_limit:expr) => {
        /// Create a new client and connect to the backend.
        pub async fn connect(
            endpoint: &str,
        ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
            Self::connect_with_trace_injector(
                endpoint,
                std::sync::Arc::new($crate::NoopTraceInjector),
            )
            .await
        }

        /// Create a new client with a custom trace injector.
        pub async fn connect_with_trace_injector(
            endpoint: &str,
            trace_injector: $crate::BoxedTraceInjector,
        ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
            Self::connect_with(
                endpoint,
                trace_injector,
                &smg_worker::worker::EngineDial::default(),
            )
            .await
        }

        /// Create a new client with a custom trace injector, over a channel that sends the worker's
        /// API key of `dial` on every call.
        pub async fn connect_with(
            endpoint: &str,
            trace_injector: $crate::BoxedTraceInjector,
            dial: &smg_worker::worker::EngineDial,
        ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
            let channel = $crate::channel::connect_channel_with(
                endpoint,
                $crate::channel::DEFAULT_CONNECT_TIMEOUT,
                dial,
            )
            .await?;
            // After the dial, so the line names the peer as the channel does
            // (host and port): the endpoint as given may carry userinfo.
            tracing::debug!(
                "Connected to {} gRPC server at {}",
                $display_name,
                channel.peer()
            );
            let client = <$proto_client>::new(channel.clone());
            Ok(Self {
                client,
                trace_injector,
                channel,
            })
        }

        /// Build a client over an already-connected [`Channel`]($crate::Channel).
        pub fn from_channel(
            channel: $crate::channel::Channel,
            trace_injector: $crate::BoxedTraceInjector,
        ) -> Self {
            Self {
                client: Self::proto_client(channel.clone()),
                trace_injector,
                channel,
            }
        }

        fn proto_client(channel: $crate::channel::Channel) -> $proto_client {
            <$proto_client>::new(channel)
        }
        /// The client's own channel, the one its generated stub rides; a request sent as body
        /// frames drives it directly.
        pub fn channel(&self) -> &$crate::channel::Channel {
            &self.channel
        }

        #[must_use]
        pub fn with_trace_injector(mut self, trace_injector: $crate::BoxedTraceInjector) -> Self {
            self.trace_injector = trace_injector;
            self
        }

        /// Keep this a plain fn, not an async fn: the dispatch boxes this future for every request,
        /// so the largest engine's request sets the box's size class on every path.
        pub fn generate(
            &self,
            req: $proto::GenerateRequest,
        ) -> impl std::future::Future<Output = Result<AbortOnDropStream, tonic::Status>> + '_ {
            let request_id = req.request_id.clone();
            let mut grpc = tonic::client::Grpc::new(self.channel.clone());
            if let Some(limit) = $receive_limit {
                grpc = grpc.max_decoding_message_size(limit);
            }
            let mut request = tonic::Request::new(req);
            async move {
                // Injected when the future first runs, so an instrumented future's span is the
                // parent.
                if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
                    tracing::warn!("Failed to inject trace context: {}", e);
                }
                const _: () = assert!(
                    $crate::service_name_eq($service, $generated_service),
                    "the generate path's service name is not the generated service's name"
                );
                let stream = $crate::boxed_generate::<
                    $proto::GenerateRequest,
                    $proto::GenerateResponse,
                >(&mut grpc, request, concat!("/", $service, "/Generate"))
                .await?;
                Ok(AbortOnDropStream::new(stream, request_id, self.clone()))
            }
        }

        pub async fn health_check(&self) -> Result<$proto::HealthCheckResponse, tonic::Status> {
            tracing::debug!("Sending health check request");
            let request = tonic::Request::new($proto::HealthCheckRequest {});
            let mut client = self.client.clone();
            let response = client.health_check(request).await?;
            tracing::debug!("Health check response received");
            Ok(response.into_inner())
        }

        pub async fn get_model_info(&self) -> Result<$proto::GetModelInfoResponse, tonic::Status> {
            tracing::debug!("Requesting model info");
            let request = tonic::Request::new($proto::GetModelInfoRequest {});
            let mut client = self.client.clone();
            let response = client.get_model_info(request).await?;
            tracing::debug!("Model info response received");
            Ok(response.into_inner())
        }

        pub async fn get_server_info(
            &self,
        ) -> Result<$proto::GetServerInfoResponse, tonic::Status> {
            tracing::debug!("Requesting server info");
            let request = tonic::Request::new($proto::GetServerInfoRequest {});
            let mut client = self.client.clone();
            let response = client.get_server_info(request).await?;
            tracing::debug!("Server info response received");
            Ok(response.into_inner())
        }
    };
}
pub(crate) use impl_engine_client_basics;

macro_rules! impl_abort_for_drop_with_reason {
    ($client:ty) => {
        impl $crate::AbortOnDropClient for $client {
            fn abort_for_drop(
                self,
                request_id: String,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = Result<(), tonic::Status>> + Send>,
            > {
                Box::pin(async move {
                    self.abort_request(request_id, "Stream dropped".to_string())
                        .await
                })
            }
        }
    };
}
pub(crate) use impl_abort_for_drop_with_reason;

macro_rules! impl_abort_without_reason {
    ($proto:ident) => {
        pub async fn abort_request(
            &self,
            request_id: String,
            _reason: String,
        ) -> Result<(), tonic::Status> {
            tracing::debug!("Sending abort request for {}", request_id);
            let request = tonic::Request::new($proto::AbortRequest {
                request_ids: vec![request_id.clone()],
            });

            let mut client = self.client.clone();
            let _response = client.abort(request).await?;
            tracing::debug!("Abort response received for {}", request_id);
            Ok(())
        }
    };
}
pub(crate) use impl_abort_without_reason;

macro_rules! impl_embed {
    ($proto:ident) => {
        /// Submit an embedding request.
        pub async fn embed(
            &self,
            req: $proto::EmbedRequest,
        ) -> Result<$proto::EmbedResponse, tonic::Status> {
            let mut client = self.client.clone();
            let mut request = tonic::Request::new(req);

            if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
                tracing::warn!("Failed to inject trace context: {}", e);
            }

            let response = client.embed(request).await?;
            Ok(response.into_inner())
        }
    };
}
pub(crate) use impl_embed;

pub(crate) fn stated_values(
    values: &[common_proto::NamedValue],
) -> Vec<openai_protocol::worker::NamedValue> {
    values.iter().map(Into::into).collect()
}

macro_rules! impl_rank_load_conversions {
    ($proto:ident $(, $values:ident $(, $active:ident)?)?) => {
        impl From<$proto::SchedulerLoad> for openai_protocol::worker::SchedulerLoadSnapshot {
            fn from(load: $proto::SchedulerLoad) -> Self {
                Self {
                    is_placeholder: load.is_placeholder,
                    dp_rank: load.dp_rank,
                    num_running_reqs: load.num_running_reqs,
                    num_waiting_reqs: load.num_waiting_reqs,
                    num_waiting_uncached_tokens: load.num_waiting_uncached_tokens,
                    num_total_reqs: load.num_total_reqs,
                    num_used_tokens: load.num_used_tokens,
                    max_total_num_tokens: load.max_total_num_tokens,
                    token_usage: load.token_usage,
                    $($(active_token_usage: load.$active,)?)?
                    gen_throughput: load.gen_throughput,
                    prefill_throughput: load.prefill_throughput,
                    cache_hit_rate: load.cache_hit_rate,
                    utilization: load.utilization,
                    max_running_requests: load.max_running_requests,
                    $(values: $crate::stated_values(&load.$values),)?
                    ..Default::default()
                }
            }
        }

        impl From<$proto::GetLoadsResponse> for openai_protocol::worker::WorkerLoadResponse {
            fn from(resp: $proto::GetLoadsResponse) -> Self {
                Self {
                    timestamp: resp.timestamp,
                    version: resp.version,
                    dp_rank_count: resp.dp_rank_count,
                    loads: resp.loads.into_iter().map(Into::into).collect(),
                    aggregate: None,
                    sampled_at: None,
                    dp_rank_count_unverified: !resp.dp_rank_count_verified,
                    source: openai_protocol::worker::LoadReportSource::Poll,
                }
            }
        }
    };
}
pub(crate) use impl_rank_load_conversions;

/// The generated client and messages of SGLang's `sglang.grpc.encoder` gRPC service.
#[expect(
    clippy::allow_attributes,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]
pub mod sglang_encoder_proto {
    #![allow(clippy::all, clippy::absolute_paths, unused_qualifications)]
    tonic::include_proto!("sglang.grpc.encoder");
}
