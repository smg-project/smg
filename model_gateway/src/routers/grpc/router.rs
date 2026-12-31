use std::{
    borrow::Cow,
    future::Future,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    common::{Tool as ChatTool, ToolChoice as ChatToolChoice},
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    messages::{
        CountMessageTokensRequest, CountMessageTokensResponse, CreateMessageRequest, Message,
        MessageDelta, MessageDeltaUsage, MessageStreamEvent, OutputConfig, StopReason, ToolChoice,
        Usage,
    },
    profile::ProviderProfile,
    responses::ResponsesRequest,
    transcription::{AudioFile, TranscriptionRequest},
    UNKNOWN_MODEL_ID,
};
use smg_worker::identity::basic::WorkerType;
use tracing::{debug, info, warn};
use uuid::Uuid;

use super::{
    common::{
        responses::{
            background, handlers::cancel_response_impl, streaming::build_sse_response_from_stream,
            utils::refuse_tools_without_a_direct_caller, BackgroundResponses, BackgroundStream,
            ResponsesContext,
        },
        stages::{
            context_length_exceeded, helpers::resolve_request_id_stamp, smallest_context_length,
            RateLimitCell,
        },
    },
    context::{RequestType, SharedComponents},
    mode::Mode,
    multimodal::{media_plan_chat, media_plan_messages, mm_settings, MultimodalComponents},
    pipeline::{Endpoint, PipelineDeps, RequestPipeline},
    regular::{
        responses,
        stages::{decisions::supports_worker as supports_decisions_worker, reading},
        streaming::StreamingProcessor,
    },
    spec::MessagesTools,
    utils::{message_utils, missing_tokenizer_response, ParserResolver},
};
use crate::{
    app_context::AppContext,
    config::{types::RetryConfig, GroupedDpSticky},
    middleware::TenantRequestMeta,
    observability::metrics::metrics_labels,
    routers::{
        common::{
            json_response, lora, placement,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        error,
        grpc::regular::symphony::template::Templates,
        inference_pool::scope_of_meta,
        RouterTrait,
    },
    tenant::storage_tenant,
};

/// The gRPC family router: one router over the gRPC request pipelines, built for one `Mode`.
#[derive(Clone)]
pub struct GrpcRouter {
    worker_registry: Arc<WorkerRegistry>,
    mode: Mode,
    pipeline: RequestPipeline,
    embedding_pipeline: Option<RequestPipeline>,
    classify_pipeline: Option<RequestPipeline>,
    decisions_pipeline: Option<RequestPipeline>,
    transcription_pipeline: Option<RequestPipeline>,
    messages_pipeline: RequestPipeline,
    completion_pipeline: RequestPipeline,
    shared_components: Arc<SharedComponents>,
    responses_context: Option<ResponsesContext>,
    retry_config: RetryConfig,
    max_buffered_request_bytes: u64,
}

impl GrpcRouter {
    /// Errs when the multimodal components fail or, outside EPD mode, no MCP orchestrator is set;
    /// in EPD mode the Responses endpoint answers 501.
    pub fn new(ctx: &Arc<AppContext>, mode: Mode) -> Result<Self, String> {
        let tokenizer_registry = ctx.tokenizer_registry.clone();

        let worker_registry = ctx.worker_registry.clone();
        let policy_registry = ctx.policy_registry.clone();

        let mut multimodal = MultimodalComponents::with_shared_connector(
            ctx.multimodal_config_registry.clone(),
            ctx.router_config.mm_per_request_image_limit,
            ctx.router_config.multimodal_max_inflight_bytes,
            mm_settings(),
            &ctx.media_connector,
        )
        .map_err(|e| format!("multimodal components: {e:#}"))?;
        multimodal.pixels_go_to = mode.pixels_go_to();
        multimodal.policy_registry = Some(policy_registry.clone());
        let multimodal = Some(Arc::new(multimodal));

        let shared_components = Arc::new(SharedComponents {
            tokenizer_registry: tokenizer_registry.clone(),
            worker_registry: worker_registry.clone(),
            parser_resolver: ParserResolver::new(
                worker_registry.clone(),
                ctx.configured_tool_parser.clone(),
                ctx.configured_reasoning_parser.clone(),
            )
            .reading_by_alias(Arc::clone(&ctx.by_alias)),
            multimodal,
            tokenizer_autoload: !ctx.router_config.disable_tokenizer_autoload,
            tokenizer_load_failures: ctx.tokenizer_load_failures.clone(),
            templates: Arc::new(Templates::new(tokenizer_registry.clone())),
        });

        let queue_timeout = Duration::from_secs(ctx.router_config.queue_timeout_secs);
        // Zero, the default, arms no deadline.
        let request_timeout = Duration::from_secs(ctx.router_config.grpc_request_timeout_secs);
        let grouped_dp_sticky = ctx.router_config.grouped_dp_sticky;
        if grouped_dp_sticky != GroupedDpSticky::Off {
            match mode {
                Mode::Regular => info!(
                    grouped_dp_sticky = grouped_dp_sticky.as_str(),
                    "Sticky keys are pinned to the engines of grouped data-parallel workers"
                ),
                Mode::PrefillDecode => info!(
                    grouped_dp_sticky = grouped_dp_sticky.as_str(),
                    "Sticky keys are pinned to the engines of grouped data-parallel prefill \
                     workers through their bootstrap rooms"
                ),
                Mode::EncodePrefillDecode => {}
            }
        }
        let deps = PipelineDeps::new(
            worker_registry.clone(),
            policy_registry.clone(),
            ctx.prefill_admission.clone(),
            ctx.rate_limit_manager.clone(),
            queue_timeout,
        )
        .with_request_timeout(request_timeout)
        .with_grouped_dp_sticky(grouped_dp_sticky)
        .with_prepared_input(ctx.router_config.is_sglang_epd());

        // Present in every mode: chat/generate, messages, completion.
        let pipeline = RequestPipeline::build(Endpoint::Chat, mode, &deps)
            .ok_or_else(|| format!("gRPC router: no chat pipeline for mode {mode:?}"))?;
        let messages_pipeline = RequestPipeline::build(Endpoint::Messages, mode, &deps)
            .ok_or_else(|| format!("gRPC router: no messages pipeline for mode {mode:?}"))?;
        let completion_pipeline = RequestPipeline::build(Endpoint::Completion, mode, &deps)
            .ok_or_else(|| format!("gRPC router: no completion pipeline for mode {mode:?}"))?;

        let embedding_pipeline = RequestPipeline::build(Endpoint::Embeddings, mode, &deps);
        let classify_pipeline = RequestPipeline::build(Endpoint::Classify, mode, &deps);
        let decisions_pipeline = RequestPipeline::build(Endpoint::Decisions, mode, &deps);
        let transcription_pipeline = RequestPipeline::build(Endpoint::Transcription, mode, &deps);

        let responses_context = if mode == Mode::EncodePrefillDecode {
            None
        } else {
            let mcp_orchestrator = ctx
                .mcp_orchestrator
                .get()
                .ok_or_else(|| "gRPC router requires MCP manager".to_string())?
                .clone();

            let background_responses = Arc::new(BackgroundResponses::new(
                ctx.router_config.max_background_responses,
            ));

            Some(ResponsesContext::new(
                Arc::new(pipeline.clone()),
                shared_components.clone(),
                ctx.response_storage.clone(),
                ctx.conversation_storage.clone(),
                ctx.conversation_item_storage.clone(),
                mcp_orchestrator,
                ctx.mcp_format_registry.clone(),
                // No storage context at start-up; `route_responses_impl` derives each request's
                // context in the request task.
                None,
                background_responses,
            ))
        };

        Ok(GrpcRouter {
            worker_registry,
            mode,
            pipeline,
            embedding_pipeline,
            classify_pipeline,
            decisions_pipeline,
            transcription_pipeline,
            messages_pipeline,
            completion_pipeline,
            shared_components,
            responses_context,
            retry_config: ctx.router_config.effective_retry_config(),
            max_buffered_request_bytes: ctx.router_config.max_buffered_request_bytes,
        })
    }

    /// Retry overrides are keyed by canonical model ID, so `model_id` must already be canonical; an
    /// alias would miss the override and fall back to the router default.
    fn resolve_retry_config_for_canonical(&self, canonical_model_id: &str) -> RetryConfig {
        self.worker_registry
            .get_retry_config(canonical_model_id)
            .unwrap_or_else(|| self.retry_config.clone())
    }

    /// Resolved once before the pipeline; re-resolving mid-request would let an alias repointed
    /// during retries dispatch a different model than the rate-limit reservation was made for.
    fn resolve_canonical_model_id(&self, model_id: &str) -> String {
        self.worker_registry
            .resolve_model_alias(model_id)
            .as_deref()
            .unwrap_or(model_id)
            .to_string()
    }

    /// Only a non-2xx answer's reservation is closed here; a 2xx answer must have settled it inline
    /// or handed it to its stream.
    async fn execute_reserved<Fut>(
        &self,
        model_id: String,
        run: impl FnOnce(String, Arc<RateLimitCell>, RetryConfig) -> Fut,
    ) -> Response
    where
        Fut: Future<Output = Response>,
    {
        let rate_limit_cell = Arc::new(RateLimitCell::new());
        let retry_config = self.resolve_retry_config_for_canonical(&model_id);
        let response = run(model_id, rate_limit_cell.clone(), retry_config).await;
        if !response.status().is_success() {
            rate_limit_cell.close_unsettled().await;
        }
        response
    }

    /// Only check availability for an early reply. Otherwise placement owns the decision,
    /// including how Grand Central accounts for an empty pool.
    fn check_scope_at_admission(
        &self,
        tenant_meta: &TenantRequestMeta,
        model_id: &str,
        early_reply: bool,
    ) -> Result<(), Response> {
        if early_reply {
            self.pipeline
                .check_inference_pool_scope(Some(tenant_meta), model_id)
        } else if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            self.pipeline.check_pool_support(scope)
        } else {
            Ok(())
        }
    }

    /// Resolve the route once. Keep the requested name until the chat context selects its wire.
    fn chat_request_for_pipeline(
        &self,
        tenant_meta: &TenantRequestMeta,
        mut body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Result<(Arc<ChatCompletionRequest>, String, ProviderProfile), Response> {
        if let Err(response) = super::validate_text_only_output(&body) {
            return Err(*response);
        }

        debug!("Processing chat completion request for model: {}", model_id);

        let canonical = self.worker_registry.resolve_model_alias(model_id);
        let served = canonical.as_deref().unwrap_or(model_id);
        let target = canonical.as_deref().or_else(|| {
            body.lora_path.as_ref()?;
            tenant_meta
                .extension::<lora::NormalizedChatBase>()
                .map(|_| served)
        });
        let provider = ProviderProfile::for_resolved_model(model_id, target);
        let validation = provider.prepare_resolved_chat(Arc::make_mut(&mut body), model_id, target);
        let result = match validation {
            Ok(()) => self.check_scope_at_admission(tenant_meta, served, false),
            Err(err) => self
                .pipeline
                .check_validation_scope(tenant_meta, served, &self.shared_components, || {
                    !media_plan_chat(&body.messages, &body.other).is_empty()
                })
                .and_then(|()| Err(openai_protocol::validated::validation_error_response(&err))),
        };
        if let Err(refusal) = result {
            const ENDPOINT: &str = metrics_labels::ENDPOINT_CHAT;
            let label = self.worker_registry.metric_model_label(served);
            self.pipeline
                .record_labeled_request(ENDPOINT, label, body.stream);
            self.pipeline
                .record_labeled_error(ENDPOINT, label, &refusal);
            return Err(refusal);
        }
        let model_id_cloned = served.to_owned();
        Ok((body, model_id_cloned, provider))
    }

    async fn route_chat_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: String,
        provider: ProviderProfile,
        pipeline: &RequestPipeline,
    ) -> Response {
        // The request Arc moves into the pipeline: no handle survives out
        // here, so the parsed request frees at the build boundary.
        self.execute_reserved(
            model_id,
            |model_id, rate_limit_cell, retry_config| async move {
                pipeline
                    .execute_chat(
                        body,
                        None,
                        headers.cloned(),
                        model_id,
                        provider,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                        Some(&retry_config),
                    )
                    .await
            },
        )
        .await
    }

    async fn route_generate_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        debug!("Processing generate request for model: {}", model_id);

        // Native RL clients never send `model` on `/generate`; with exactly one served model,
        // default to it. Untagged workers register under the wildcard, so they are filtered out:
        // more than two indexed names are several models, and none of them is copied.
        let may_default =
            model_id == UNKNOWN_MODEL_ID && self.worker_registry.indexed_model_count() <= 2;
        let resolved_model_id: Cow<'_, str> = if may_default {
            let served_models: Vec<String> = self
                .worker_registry
                .get_models()
                .into_iter()
                .filter(|served| served != UNKNOWN_MODEL_ID)
                .collect();
            match served_models.as_slice() {
                [only] => {
                    debug!(
                        "Defaulting model-less generate request to the single served model: {}",
                        only
                    );
                    Cow::Owned(only.clone())
                }
                _ => Cow::Borrowed(model_id),
            }
        } else {
            Cow::Borrowed(model_id)
        };

        let model_id_cloned = self.resolve_canonical_model_id(&resolved_model_id);
        let mut canonical_body = body;
        canonical_body.model = model_id_cloned.clone();

        self.execute_reserved(
            model_id_cloned,
            |model_id, rate_limit_cell, retry_config| async move {
                self.pipeline
                    .execute_generate(
                        Arc::new(canonical_body),
                        headers.cloned(),
                        model_id,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                        Some(&retry_config),
                    )
                    .await
            },
        )
        .await
    }

    async fn route_responses_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: ResponsesRequest,
        model_id: &str,
    ) -> Response {
        let Some(responses_context) = &self.responses_context else {
            return error::not_implemented(
                "responses_not_implemented",
                "Responses endpoint not implemented",
            );
        };

        let (canonical_model_id, profile, effort_refusal) =
            canonicalize_responses_request(&self.worker_registry, &mut body, model_id);
        let model_id = canonical_model_id.as_ref();

        const ENDPOINT: &str = metrics_labels::ENDPOINT_RESPONSES;
        let started = Instant::now();
        // The canonical id is the label carried by every admitted turn. Never admit a
        // client-supplied unknown model to a metric series, or recheck membership afterward.
        let served = self.worker_registry.contains_canonical_model(model_id);
        let label = if served || model_id == UNKNOWN_MODEL_ID {
            model_id
        } else {
            metrics_labels::MODEL_OTHER
        };
        self.pipeline
            .record_labeled_request(ENDPOINT, label, body.stream.unwrap_or(false));
        let response = async move {
            if !served {
                return error::model_not_found(model_id);
            }
            let refused = refuse_tools_without_a_direct_caller(body.tools.as_deref());
            let queued = body.background == Some(true) && responses_context.background.enabled();
            if let Err(response) =
                self.check_scope_at_admission(tenant_meta, model_id, refused.is_some() || queued)
            {
                return response;
            }
            if let Some(response) = refused {
                return response;
            }
            if let Some(refusal) = effort_refusal {
                return match self.pipeline.check_validation_scope(
                    tenant_meta,
                    model_id,
                    &self.shared_components,
                    || false,
                ) {
                    Ok(()) => refusal,
                    Err(scope_refusal) => scope_refusal,
                };
            }

            clear_unapplied_reasoning_keys(&mut body);
            if body.background == Some(true) {
                if responses_context.background.enabled() {
                    let request_context = smg_data_connector::current_request_context();
                    let ctx = ResponsesContext {
                        request_context,
                        ..responses_context.clone()
                    };
                    return self
                        .route_background_responses(
                            &ctx,
                            headers,
                            tenant_meta,
                            body,
                            model_id,
                            profile,
                        )
                        .await;
                }
                body.background = None;
            }

            // Read in the request task: the stream persists from a task of its own, where the
            // middleware's task-local is gone.
            let ctx = ResponsesContext {
                request_context: smg_data_connector::current_request_context(),
                ..responses_context.clone()
            };
            responses::route_responses(
                &ctx,
                Arc::new(body),
                headers.cloned(),
                tenant_meta.clone(),
                model_id.to_string(),
                profile,
            )
            .await
        }
        .await;
        if response.status().is_success() {
            self.pipeline
                .record_labeled_duration(ENDPOINT, label, started);
        } else {
            self.pipeline
                .record_labeled_error(ENDPOINT, label, &response);
        }
        response
    }

    async fn route_background_responses(
        &self,
        ctx: &ResponsesContext,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        request: ResponsesRequest,
        model_id: &str,
        profile: responses::ResponsesProfile,
    ) -> Response {
        // The work runs on behind the answer, so a queue's `can_preempt`
        // lists no placing call of a background response.
        placement::committed();
        let id = format!("resp_{}", Uuid::now_v7());
        let Some(slot) = ctx.background.admit(&id) else {
            warn!(
                in_flight = ctx.background.in_flight(),
                max_in_flight = ctx.background.max_in_flight(),
                "Background response refused: the limit is reached"
            );
            return background::limit_reached(ctx.background.max_in_flight());
        };
        let request = Arc::new(request);
        let queued = background::queued_response(&id, &request);
        if let Err(e) = background::store_record(
            &ctx.response_storage,
            &queued,
            &request,
            storage_tenant(tenant_meta).as_deref(),
            ctx.request_context.clone(),
        )
        .await
        {
            return error::storage_failure(
                "store_response_failed",
                "Failed to store the queued response",
                &e,
            );
        }
        debug!(response_id = %id, "Background response queued");

        let tenant_meta = tenant_meta.clone();
        let headers = headers.cloned();
        let model_id = model_id.to_string();
        if request.stream.unwrap_or(false) {
            let stream = BackgroundStream::new(slot);
            let answer = responses::route_responses_background_stream(
                ctx,
                request,
                headers,
                tenant_meta,
                model_id,
                profile,
                stream,
            )
            .await;
            return background::close_before_stream(
                &ctx.response_storage,
                ctx.request_context.clone(),
                &id,
                answer,
            )
            .await;
        }

        background::spawn(
            ctx.clone(),
            slot,
            request,
            Box::new(move |ctx, request| {
                Box::pin(async move {
                    responses::route_responses_background(
                        ctx,
                        request,
                        headers,
                        tenant_meta,
                        model_id,
                        profile,
                        id,
                    )
                    .await
                })
            }),
        );
        json_response(&queued)
    }

    async fn route_embeddings_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: EmbeddingRequest,
        model_id: &str,
    ) -> Response {
        let Some(embedding_pipeline) = self.embedding_pipeline.as_ref() else {
            return error::not_implemented(
                "embeddings_not_implemented",
                "Embeddings not implemented",
            );
        };
        debug!("Processing embedding request for model: {}", model_id);

        self.execute_reserved(
            model_id.to_string(),
            |model_id, rate_limit_cell, _retry_config| async move {
                embedding_pipeline
                    .execute_embeddings(
                        Arc::new(body),
                        headers.cloned(),
                        model_id,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                    )
                    .await
            },
        )
        .await
    }

    /// Local Messages replies (`count_tokens` and `max_tokens: 0`) need only pool scope and a served
    /// model.
    fn check_local_messages_scope(
        &self,
        tenant_meta: &TenantRequestMeta,
        served: &str,
        snapshot: Option<&ModelWorkerSnapshot>,
    ) -> Result<(), Response> {
        self.pipeline
            .check_inference_pool_scope_on(Some(tenant_meta), served, snapshot)?;
        if snapshot.map_or_else(
            || !self.worker_registry.contains_model(served),
            |s| s.is_empty(),
        ) {
            return Err(error::model_not_found(served));
        }
        Ok(())
    }

    /// Checks the prepared Messages request and applies the resolved `output_config.effort`.
    /// On refusal, `check_scope` runs first so a missing worker or model wins.
    fn settle_messages_controls(
        provider: ProviderProfile,
        prepared: Result<(), Response>,
        config: &mut Option<Box<OutputConfig>>,
        requested: &str,
        canonical: Option<&str>,
        check_scope: impl FnOnce() -> Result<(), Response>,
    ) -> Result<(), Response> {
        if let Err(refusal) = prepared {
            return check_scope().and(Err(refusal));
        }
        let Some(effort) = config.as_mut().and_then(|config| config.effort.as_mut()) else {
            return Ok(());
        };
        match provider.validate_messages_effort(requested, canonical, effort) {
            Ok(level) if level == effort.as_str() => Ok(()),
            Ok(level) => {
                *effort = level.to_owned();
                Ok(())
            }
            Err(error) => check_scope().and_then(|()| {
                Err(openai_protocol::validated::validation_error_response(
                    &error,
                ))
            }),
        }
    }

    fn messages_request_for_pipeline(
        &self,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
    ) -> Result<
        (
            Arc<CreateMessageRequest>,
            String,
            ProviderProfile,
            MessagesTools,
        ),
        Response,
    > {
        let canonical = self.worker_registry.resolve_model_alias(model_id);
        self.messages_request_for_resolved(tenant_meta, body, model_id, canonical)
    }

    fn messages_request_for_resolved(
        &self,
        tenant_meta: &TenantRequestMeta,
        mut body: Arc<CreateMessageRequest>,
        model_id: &str,
        canonical: Option<Arc<str>>,
    ) -> Result<
        (
            Arc<CreateMessageRequest>,
            String,
            ProviderProfile,
            MessagesTools,
        ),
        Response,
    > {
        debug!("Processing messages request for model: {}", model_id);

        let pinned = canonical
            .is_none()
            .then(|| self.worker_registry.pinned_alias_snapshot(model_id))
            .flatten();
        let profile_canonical = canonical
            .clone()
            .or_else(|| pinned.as_ref().and_then(|s| s.model_id().cloned()));
        let provider = ProviderProfile::for_resolved_model(model_id, profile_canonical.as_deref())
            .effective_dispatch_profile(model_id, profile_canonical.as_deref());
        let model_id_cloned = canonical.as_deref().unwrap_or(model_id).to_owned();
        // The handler's `Arc` is the only handle here, so this borrows the request in place.
        let canonical_body = Arc::make_mut(&mut body);
        let prepared = provider
            .prepare_resolved_messages(canonical_body)
            .map_err(|err| openai_protocol::validated::validation_error_response(&err));
        let local = canonical_body.max_tokens == 0;
        let messages = &canonical_body.messages;
        if let Err(refusal) = Self::settle_messages_controls(
            provider,
            prepared,
            &mut canonical_body.output_config,
            model_id,
            profile_canonical.as_deref(),
            || {
                if local {
                    self.check_local_messages_scope(
                        tenant_meta,
                        &model_id_cloned,
                        pinned.as_deref(),
                    )
                } else {
                    self.pipeline.check_validation_scope_on(
                        tenant_meta,
                        &model_id_cloned,
                        pinned.as_deref(),
                        &self.shared_components,
                        || !media_plan_messages(messages).is_empty(),
                    )
                }
            },
        ) {
            const ENDPOINT: &str = metrics_labels::ENDPOINT_MESSAGES;
            let stream = canonical_body.stream.unwrap_or(false);
            self.messages_pipeline
                .record_request(ENDPOINT, &model_id_cloned, stream);
            self.messages_pipeline
                .record_error(Some(ENDPOINT), &model_id_cloned, &refusal);
            return Err(refusal);
        }
        canonical_body.model.clone_from(&model_id_cloned);
        // The request's own `tools` reads `None` from here on; the tools, and whether they were
        // set, travel beside the request in `MessagesTools`.
        let tools = MessagesTools::take_from(canonical_body);
        Ok((body, model_id_cloned, provider, tools))
    }

    fn settle_count_request(
        &self,
        tenant_meta: &TenantRequestMeta,
        body: &mut CountMessageTokensRequest,
        model_id: &str,
    ) -> Result<ProviderProfile, Response> {
        let canonical = self.worker_registry.resolve_model_alias(model_id);
        self.settle_count_request_for_resolved(tenant_meta, body, model_id, canonical)
    }

    fn settle_count_request_for_resolved(
        &self,
        tenant_meta: &TenantRequestMeta,
        body: &mut CountMessageTokensRequest,
        model_id: &str,
        canonical: Option<Arc<str>>,
    ) -> Result<ProviderProfile, Response> {
        let pinned = canonical
            .is_none()
            .then(|| self.worker_registry.pinned_alias_snapshot(model_id))
            .flatten();
        let profile_canonical = canonical
            .clone()
            .or_else(|| pinned.as_ref().and_then(|s| s.model_id().cloned()));
        let provider = ProviderProfile::for_resolved_model(model_id, profile_canonical.as_deref())
            .effective_dispatch_profile(model_id, profile_canonical.as_deref());
        canonical
            .as_deref()
            .unwrap_or(model_id)
            .clone_into(&mut body.model);
        Self::settle_messages_controls(
            provider,
            Ok(()),
            &mut body.output_config,
            model_id,
            profile_canonical.as_deref(),
            || self.check_local_messages_scope(tenant_meta, &body.model, pinned.as_deref()),
        )?;
        self.pipeline.check_inference_pool_scope_on(
            Some(tenant_meta),
            &body.model,
            pinned.as_deref(),
        )?;
        Ok(provider)
    }

    async fn route_messages_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        canonical_body: Arc<CreateMessageRequest>,
        model_id_cloned: String,
        provider: ProviderProfile,
        tools: MessagesTools,
    ) -> Response {
        if canonical_body.max_tokens == 0 {
            const ENDPOINT: &str = metrics_labels::ENDPOINT_MESSAGES;
            self.messages_pipeline.record_request(
                ENDPOINT,
                &model_id_cloned,
                canonical_body.stream.unwrap_or(false),
            );
            let response = match self
                .pipeline
                .check_inference_pool_scope(Some(tenant_meta), &model_id_cloned)
            {
                Ok(()) => {
                    self.empty_message_response(
                        tenant_meta,
                        canonical_body,
                        &model_id_cloned,
                        provider,
                        &tools,
                    )
                    .await
                }
                Err(refusal) => refusal,
            };
            if !response.status().is_success() {
                self.messages_pipeline
                    .record_error(Some(ENDPOINT), &model_id_cloned, &response);
            }
            return response;
        }

        self.execute_reserved(
            model_id_cloned,
            |model_id, rate_limit_cell, retry_config| async move {
                self.messages_pipeline
                    .execute_messages(
                        canonical_body,
                        tools,
                        headers.cloned(),
                        model_id,
                        provider,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                        Some(&retry_config),
                    )
                    .await
            },
        )
        .await
    }

    /// Takes the request by reference: by value and borrowed across the await, the task would hold
    /// two copies of it.
    async fn route_messages_count_tokens_impl(
        &self,
        body: &CountMessageTokensRequest,
        provider: ProviderProfile,
    ) -> Response {
        match self
            .count_prompt_tokens(
                &body.model,
                provider,
                message_utils::MessagesPrompt::for_count(body, provider),
                &body.chat_tools(),
                body.tool_choice.as_ref(),
                false,
            )
            .await
        {
            Ok(input_tokens) => json_response(&CountMessageTokensResponse { input_tokens }),
            Err(refused) => refused,
        }
    }

    async fn count_prompt_tokens(
        &self,
        model_id: &str,
        provider: ProviderProfile,
        prompt: message_utils::MessagesPrompt<'_>,
        chat_tools: &[ChatTool],
        tool_choice: Option<&ToolChoice>,
        record_media: bool,
    ) -> Result<u32, Response> {
        if !self.worker_registry.contains_model(model_id) {
            return Err(error::model_not_found(model_id));
        }
        let Some(tokenizer) = self.shared_components.tokenizer_registry.get(model_id) else {
            return Err(missing_tokenizer_response(
                "GrpcRouter::count_prompt_tokens",
                model_id,
                true,
                self.shared_components.tokenizer_autoload,
                self.shared_components
                    .tokenizer_load_failures
                    .get(model_id)
                    .as_ref(),
            ));
        };
        let narrowed = message_utils::template_tools(chat_tools, tool_choice);
        let chat_tool_choice = tool_choice.map(ChatToolChoice::from);
        let tools = message_utils::listed_tools(&narrowed, chat_tool_choice.as_ref(), provider);
        let media = message_utils::resolve_messages_media(
            &self.shared_components,
            model_id,
            &*tokenizer,
            prompt.messages,
            record_media,
            !tools.is_empty(),
        )
        .await?;
        message_utils::count_input_tokens(
            prompt,
            tokenizer,
            &tools,
            media.placeholders(),
            media.media_order,
            &|| reading::call_turns(&self.shared_components, model_id, model_id),
            &|| reading::needs_tool_descriptions(&self.shared_components, model_id, model_id),
        )
        .await
        .map_err(|e| match e {
            message_utils::CountError::Render(e) => {
                if e.is_template_failure() {
                    tracing::error!(model = %model_id, "the chat template failed to render");
                }
                debug!(model = %model_id, error = %e, "Prompt error text");
                e.answer()
            }
            message_utils::CountError::Encode(e) => {
                tracing::error!(model = %model_id, error = %e, "tokenization failed");
                error::internal_error("tokenization_failed", format!("Tokenization failed: {e}"))
            }
        })
    }

    async fn empty_message_response(
        &self,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
        provider: ProviderProfile,
        tools: &MessagesTools,
    ) -> Response {
        let input_tokens = match self
            .count_prompt_tokens(
                model_id,
                provider,
                message_utils::MessagesPrompt::for_request(&body, provider),
                &tools.chat_tools,
                body.tool_choice.as_ref(),
                true,
            )
            .await
        {
            Ok(input_tokens) => input_tokens,
            Err(refused) => return refused,
        };
        if let Some(limit) =
            smallest_context_length(&self.worker_registry.get_by_model(model_id), model_id)
        {
            if input_tokens > limit {
                return context_length_exceeded(input_tokens as usize, limit, model_id);
            }
        }
        let stream = body.stream.unwrap_or(false);
        let (id, _) = resolve_request_id_stamp(
            &RequestType::Messages(body),
            Some(tenant_meta),
            "msg_",
            self.mode != Mode::Regular,
        );
        let message = Message {
            id,
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: Vec::new(),
            model: model_id.to_string(),
            stop_reason: Some(StopReason::MaxTokens),
            stop_sequence: None,
            stop_details: None,
            usage: Usage::from_counts(input_tokens, 0),
            container: None,
        };
        if !stream {
            return json_response(&message);
        }

        let events = [
            MessageStreamEvent::MessageStart {
                message: Message {
                    stop_reason: None,
                    ..message
                },
            },
            MessageStreamEvent::MessageDelta {
                delta: MessageDelta {
                    stop_reason: Some(StopReason::MaxTokens),
                    ..MessageDelta::default()
                },
                usage: MessageDeltaUsage {
                    output_tokens: 0,
                    input_tokens: Some(input_tokens),
                    cache_creation_input_tokens: Some(0),
                    cache_read_input_tokens: Some(0),
                    server_tool_use: None,
                    output_tokens_details: None,
                },
            },
            MessageStreamEvent::MessageStop,
        ];
        let mut frames: Vec<Result<bytes::Bytes, std::io::Error>> =
            Vec::with_capacity(events.len());
        let mut buffer = bytes::BytesMut::new();
        for event in &events {
            if let Err(e) = StreamingProcessor::format_messages_sse_into(&mut buffer, event) {
                tracing::error!(model = %model_id, error = %e, "max_tokens 0: a stream event does not serialize");
                return error::internal_error("messages_event_serialization_failed", e);
            }
            frames.push(Ok(buffer.split().freeze()));
        }
        build_sse_response_from_stream(futures::stream::iter(frames))
    }

    async fn route_completion_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CompletionRequest,
        model_id: &str,
    ) -> Response {
        debug!("Processing completion request for model: {}", model_id);

        let model_id_cloned = self.resolve_canonical_model_id(model_id);
        let mut canonical_body = body;
        canonical_body.model = model_id_cloned.clone();

        self.execute_reserved(
            model_id_cloned,
            |model_id, rate_limit_cell, retry_config| async move {
                self.completion_pipeline
                    .execute_completion(
                        Arc::new(canonical_body),
                        headers.cloned(),
                        model_id,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                        Some(&retry_config),
                    )
                    .await
            },
        )
        .await
    }

    async fn route_decisions_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: DecisionsRequest,
        model_id: &str,
    ) -> Response {
        let Some(pipeline) = self.decisions_pipeline.as_ref() else {
            return error::not_implemented(
                "decisions_not_supported",
                "Decisions requires a regular SGLang gRPC router",
            );
        };
        let canonical = self.resolve_canonical_model_id(model_id);
        if canonical == UNKNOWN_MODEL_ID {
            return error::model_not_found(model_id);
        }
        let Some(snapshot) = self.worker_registry.model_routing_snapshot(&canonical) else {
            return error::model_not_found(model_id);
        };
        if !snapshot
            .pool(RoutingPool::GrpcPipelineRegular)
            .iter()
            .any(|worker| supports_decisions_worker(worker.as_ref()))
        {
            return error::not_implemented(
                "decisions_not_supported",
                "Decisions scoring requires a regular SGLang gRPC worker",
            );
        }
        body.model = canonical.clone();
        self.execute_reserved(
            canonical,
            |model_id, rate_limit_cell, retry_config| async move {
                pipeline
                    .execute_decisions(
                        Arc::new(body),
                        headers.cloned(),
                        model_id,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                        Some(&retry_config),
                    )
                    .await
            },
        )
        .await
    }

    async fn route_classify_impl(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ClassifyRequest,
        model_id: &str,
    ) -> Response {
        let Some(classify_pipeline) = self.classify_pipeline.as_ref() else {
            return error::not_implemented("classify_not_implemented", "Classify not implemented");
        };
        debug!("Processing classify request for model: {}", model_id);

        self.execute_reserved(
            model_id.to_string(),
            |model_id, rate_limit_cell, _retry_config| async move {
                classify_pipeline
                    .execute_classify(
                        Arc::new(body),
                        headers.cloned(),
                        model_id,
                        self.shared_components.clone(),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                    )
                    .await
            },
        )
        .await
    }
}

impl std::fmt::Debug for GrpcRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.mode {
            Mode::Regular => {
                let stats = self.worker_registry.stats();
                f.debug_struct("GrpcRouter")
                    .field("workers_count", &stats.total_workers)
                    .finish()
            }
            Mode::PrefillDecode | Mode::EncodePrefillDecode => {
                // Count every worker this router can serve (gRPC and ZMQ both
                // ride the gRPC pipeline), not just ConnectionMode::Grpc.
                let count_pipeline_workers = |worker_type| {
                    self.worker_registry
                        .get_workers_filtered(None, Some(worker_type), None, None, false)
                        .iter()
                        .filter(|w| w.connection_mode().uses_grpc_pipeline())
                        .count()
                };
                let prefill_workers = count_pipeline_workers(WorkerType::Prefill);
                let decode_workers = count_pipeline_workers(WorkerType::Decode);
                f.debug_struct("GrpcRouter")
                    .field("prefill_workers_count", &prefill_workers)
                    .field("decode_workers_count", &decode_workers)
                    .finish()
            }
        }
    }
}

#[async_trait]
impl RouterTrait for GrpcRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        self.route_generate_impl(headers, tenant_meta, body, model_id)
            .await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        match self.chat_request_for_pipeline(tenant_meta, body, model_id) {
            Ok((body, model_id, provider)) => {
                let pipeline = &self.pipeline;
                self.route_chat_impl(headers, tenant_meta, body, model_id, provider, pipeline)
                    .await
            }
            Err(response) => response,
        }
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ResponsesRequest,
        model_id: &str,
    ) -> Response {
        self.route_responses_impl(headers, tenant_meta, body, model_id)
            .await
    }

    async fn cancel_response(
        &self,
        _headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        response_id: &str,
    ) -> Response {
        let Some(responses_context) = self.responses_context.as_ref() else {
            return error::not_implemented(
                "cancel_response_not_implemented",
                "Cancel response not implemented",
            );
        };
        let tenant = storage_tenant(tenant_meta);
        cancel_response_impl(responses_context, tenant.as_deref(), response_id).await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: EmbeddingRequest,
        model_id: &str,
    ) -> Response {
        self.route_embeddings_impl(headers, tenant_meta, body, model_id)
            .await
    }

    async fn route_classify(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ClassifyRequest,
        model_id: &str,
    ) -> Response {
        self.route_classify_impl(headers, tenant_meta, body, model_id)
            .await
    }

    async fn route_decisions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: DecisionsRequest,
        model_id: &str,
    ) -> Response {
        self.route_decisions_impl(headers, tenant_meta, body, model_id)
            .await
    }

    async fn route_audio_transcriptions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: &TranscriptionRequest,
        audio: AudioFile,
        model_id: &str,
    ) -> Response {
        let Some(pipeline) = self.transcription_pipeline.as_ref() else {
            return error::not_implemented(
                "audio_transcriptions_not_implemented",
                "Audio transcriptions not implemented",
            );
        };
        let model_id = self.resolve_canonical_model_id(model_id);
        let mut canonical_body = body.clone();
        canonical_body.model.clone_from(&model_id);
        // Audio larger than `max_buffered_request_bytes` gets one attempt, as on the HTTP router: a
        // retry holds the built request beside the one it sends.
        let retried = audio.bytes.len() as u64 <= self.max_buffered_request_bytes;
        self.execute_reserved(
            model_id,
            |model_id, rate_limit_cell, retry_config| async move {
                pipeline
                    .execute_transcription(
                        Arc::new(canonical_body),
                        Arc::new(audio),
                        headers.cloned(),
                        model_id,
                        Arc::clone(&self.shared_components),
                        Some(tenant_meta.clone()),
                        Some(rate_limit_cell),
                        retried.then_some(&retry_config),
                    )
                    .await
            },
        )
        .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CompletionRequest,
        model_id: &str,
    ) -> Response {
        self.route_completion_impl(headers, tenant_meta, body, model_id)
            .await
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
    ) -> Response {
        let (body, model_id, provider, tools) =
            match self.messages_request_for_pipeline(tenant_meta, body, model_id) {
                Ok(ready) => ready,
                Err(refusal) => return refusal,
            };
        self.route_messages_impl(headers, tenant_meta, body, model_id, provider, tools)
            .await
    }

    async fn route_messages_count_tokens(
        &self,
        _headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: CountMessageTokensRequest,
        model_id: &str,
    ) -> Response {
        let provider = match self.settle_count_request(tenant_meta, &mut body, model_id) {
            Ok(provider) => provider,
            Err(refusal) => return refusal,
        };
        self.route_messages_count_tokens_impl(&body, provider).await
    }

    fn router_type(&self) -> &'static str {
        self.mode.router_type()
    }
}

/// Resolve a Responses request's model alias, for both the routing decisions
/// and the request the Responses layer will read.
///
/// The Responses layer builds its SSE events and its tool call responses from
/// the request rather than from the pipeline context, so the alias has to be
/// gone before dispatch. Otherwise a plain answer reports the canonical ID
/// while a tool call answer reports the alias.
///
/// The id is rewritten on the body the router already owns, so neither the
/// alias nor the canonical case copies the request. Returns the canonical
/// model ID the workers are selected by; the common path borrows it untouched
/// and allocates nothing. Beside it, the provider profile of that resolution.
fn canonicalize_responses_request<'a>(
    worker_registry: &WorkerRegistry,
    body: &mut ResponsesRequest,
    model_id: &'a str,
) -> (Cow<'a, str>, responses::ResponsesProfile, Option<Response>) {
    let canonical_model = worker_registry.resolve_model_alias(model_id);
    let provider = ProviderProfile::for_resolved_model(model_id, canonical_model.as_deref());
    let (prompt_effort, effort_refusal) = match body.reasoning.as_ref().and_then(|r| r.effort) {
        Some(effort) => match provider.validate_responses_reasoning_effort(
            model_id,
            canonical_model.as_deref(),
            effort.as_str(),
        ) {
            Ok(level) => (Some(level), None),
            Err(err) => (
                None,
                Some(openai_protocol::validated::validation_error_response(&err)),
            ),
        },
        None => (None, None),
    };
    let profile = responses::ResponsesProfile {
        provider,
        prompt_effort,
    };
    let Some(canonical_model) = canonical_model else {
        return (Cow::Borrowed(model_id), profile, effort_refusal);
    };
    body.model.clear();
    body.model.push_str(&canonical_model);
    (
        Cow::Owned(canonical_model.to_string()),
        profile,
        effort_refusal,
    )
}

/// Echoed in every Response object the router writes, so a `mode: "pro"` request would read back as
/// run in `pro` mode on an engine that ran in its default.
fn clear_unapplied_reasoning_keys(body: &mut ResponsesRequest) {
    if let Some(reasoning) = body.reasoning.as_mut() {
        reasoning.mode = None;
        reasoning.context = None;
        reasoning.generate_summary = None;
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/router/reads_by_key.rs"]
mod reads_by_key;
#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/router/tests.rs"]
mod tests;
