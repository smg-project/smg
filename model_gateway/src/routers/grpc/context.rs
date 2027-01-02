//! Request context types for the two-phase gRPC router pipeline; `RequestContext::into_dispatch`
//! drops the parsed request and yields the request-free `DispatchContext`.

use std::{sync::Arc, time::Instant};

use axum::http::HeaderMap;
use llm_multimodal::registry::transcription::TranscriptionFamily;
use llm_tokenizer::{stop::StopSequenceDecoder, traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{
    chat::{ChatCompletionRequest, ChatCompletionResponse},
    classify::{ClassifyRequest, ClassifyResponse},
    completion::{CompletionRequest, CompletionResponse},
    decisions::{DecisionResponse, DecisionsRequest},
    embedding::{EmbeddingRequest, EmbeddingResponse},
    generate::{GenerateRequest, GenerateResponse},
    messages::{CreateMessageRequest, Message},
    profile::ProviderProfile,
    transcription::{AudioFile, TranscriptionRequest},
};
use smg_grpc_client::{vllm_proto as vllm, RequestDeadline};
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerLoadGuard};
use tracing::{debug, error};

use super::{
    backend_client::BackendClient,
    common::{
        response_formatting::TokenCounts,
        stages::{
            cache_partition::CachePartitionDemand,
            encode::{EncodeDispatchPlan, PreparedInputPlan},
            helpers::{IdStamp, SamplingBaseline, SamplingDefaultsMask, ToolConstraintStamp},
            pd_protocol::{EncodeHandoff, PdProtocol},
            request_execution::EncodeWatch,
            RateLimitCell,
        },
    },
    multimodal::{
        ec_push::PushEncodePlan, InflightPermit, MediaPlan, MultimodalComponents,
        MultimodalIntermediate,
    },
    proto_wrapper::{
        EncodeItemBootstrapInfo, ProtoEmbedComplete, ProtoEmbedRequest, ProtoGenerateRequest,
        ProtoInputLogProbs, ProtoRequest, ProtoStream,
    },
    regular::{
        stages::decisions::scoring::{DecisionPrompt, DecisionScoring},
        symphony::{PromptReplay, Reading, StopRest},
    },
    spec::{MessagesTools, ResponseSpec},
    utils::{Names, ParserResolver, WorkerDecoding},
    wire::Wire,
};
use crate::{
    middleware::{RequestStarted, TenantRequestMeta},
    observability::{cache_trace, metrics::Metrics, selection_tag::PickClass},
    routers::{
        common::{
            attempt_ledger::AttemptLedger,
            cache_namespace::{CacheNamespace, PrefillImagePrefix},
            pd_admission::PdAdmissionGuard,
            placement::{CountAtSend, Placed, RequestEnd, RequestHold, SharedEnd, Stated},
            prefill_load::{PrefillAhead, PrefillLoadGuard},
            snapshot::WorkerRegistry,
            sse::SseSender,
        },
        error::internal_error,
        grpc::regular::symphony::{template::Templates, PreparedConstraint},
    },
    workflow::TokenizerLoadFailures,
};

pub(crate) struct RequestContext {
    pub input: RequestInput,
    pub components: Arc<SharedComponents>,
    pub state: ProcessingState,
}

pub(crate) struct RequestInput {
    pub request_type: RequestType,
    pub headers: Option<HeaderMap>,
    pub model_id: String,
    /// When true, `new_inner` skips alias re-resolution and `resolve_tokenizer` rejects unserved
    /// canonical models even on a tokenizer cache hit.
    pub model_resolved: bool,
    pub streaming: bool,
    pub tenant_request_meta: Option<TenantRequestMeta>,
    pub rate_limit_cell: Option<Arc<RateLimitCell>>,
    /// Maps each `chat_request.messages` index to its caller `input` index (same length when set).
    pub message_index_map: Option<Arc<Vec<Option<usize>>>>,
}

pub(crate) enum RequestType {
    Chat(Arc<ChatCompletionRequest>),
    Generate(Arc<GenerateRequest>),
    Completion(Arc<CompletionRequest>),
    Embedding(Arc<EmbeddingRequest>),
    Classify(Arc<ClassifyRequest>),
    Decisions(Arc<DecisionsRequest>),
    Messages(Arc<CreateMessageRequest>),
    Transcription {
        request: Arc<TranscriptionRequest>,
        audio: Arc<AudioFile>,
    },
}

fn openai_response_model(model: &str, adapter: Option<&str>) -> String {
    adapter.map_or_else(|| model.to_string(), |adapter| format!("{model}:{adapter}"))
}

impl RequestType {
    /// Context for a resolved `model_id` (caller must already put `model_id` in the request).
    pub(crate) fn resolved(
        self,
        headers: Option<HeaderMap>,
        model_id: String,
        deps: Arc<SharedComponents>,
    ) -> Box<RequestContext> {
        RequestContext::new_inner(self, headers, model_id, deps, Some(None)).into()
    }

    pub(crate) fn pins_sglang(&self) -> bool {
        matches!(self, Self::Decisions(_)) || self.lora_adapter().is_some()
    }

    /// The LoRA adapter the request names (`lora_path`, or a generate request's `lora_id`), if any.
    pub fn lora_adapter(&self) -> Option<&str> {
        match self {
            Self::Chat(request) => request.lora_path.as_deref(),
            Self::Generate(request) => request.lora_path.as_deref().or(request.lora_id.as_deref()),
            Self::Completion(request) => request.lora_path.as_deref(),
            _ => None,
        }
    }

    fn set_model(&mut self, model_id: &str) {
        fn replace(model: &mut String, model_id: &str) {
            model.clear();
            model.push_str(model_id);
        }

        match self {
            Self::Chat(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Generate(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Completion(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Embedding(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Classify(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Decisions(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Messages(request) => replace(&mut Arc::make_mut(request).model, model_id),
            Self::Transcription { request, .. } => {
                replace(&mut Arc::make_mut(request).model, model_id);
            }
        }
    }

    /// Parallel samples the request asks for: 1 when unset or zero, or when the surface has no
    /// such parameter.
    pub fn sampling_n(&self) -> u32 {
        match self {
            Self::Chat(r) => r.choices(),
            Self::Completion(r) => r.choices(),
            Self::Generate(r) => r.choices(),
            _ => 1,
        }
    }

    /// Client-supplied backend request id (`rid`), where the protocol carries one.
    pub fn rid(&self) -> Option<&str> {
        match self {
            Self::Chat(r) => r.rid.as_deref(),
            Self::Generate(r) => r.rid.as_deref(),
            Self::Completion(r) => r.rid.as_deref(),
            Self::Embedding(r) => r.rid.as_deref(),
            Self::Classify(r) => r.rid.as_deref(),
            Self::Messages(r) => r.rid.as_deref(),
            Self::Decisions(_) | Self::Transcription { .. } => None,
        }
    }
}

impl std::fmt::Display for RequestType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Chat(_) => write!(f, "Chat"),
            Self::Generate(_) => write!(f, "Generate"),
            Self::Completion(_) => write!(f, "Completion"),
            Self::Embedding(_) => write!(f, "Embedding"),
            Self::Classify(_) => write!(f, "Classify"),
            Self::Decisions(_) => write!(f, "Decisions"),
            Self::Messages(_) => write!(f, "Messages"),
            Self::Transcription { .. } => write!(f, "Transcription"),
        }
    }
}

impl std::fmt::Display for FinalResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Chat(_) => write!(f, "Chat"),
            Self::Generate(_) => write!(f, "Generate"),
            Self::Completion(_) => write!(f, "Completion"),
            Self::Embedding(_) => write!(f, "Embedding"),
            Self::Classify(_) => write!(f, "Classify"),
            Self::Decisions(_) => write!(f, "Decisions"),
            Self::Messages(_) => write!(f, "Messages"),
            Self::Transcription { .. } => write!(f, "Transcription"),
        }
    }
}

pub(crate) struct SharedComponents {
    pub tokenizer_registry: Arc<TokenizerRegistry>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub parser_resolver: ParserResolver,
    pub multimodal: Option<Arc<MultimodalComponents>>,
    pub tokenizer_autoload: bool,
    pub tokenizer_load_failures: Arc<TokenizerLoadFailures>,
    pub templates: Arc<Templates>,
}

#[derive(Default)]
pub(crate) struct ProcessingState {
    pub preparation: Option<PreparationOutput>,

    pub parser_names: Option<Names>,

    /// The provider profile of the request's model: the one its route resolved with the model
    /// (`RequestContext::for_resolved_chat`), else `ProviderProfile::for_model`'s, derived once
    /// by the chat and Messages preparations; read by the later stages in place of a
    /// derivation of their own (the constraint's tool-call reading, request building, the
    /// response spec). `None` on the other endpoints; a read then derives it itself.
    pub provider: Option<ProviderProfile>,
    /// MiniMax aliases can name a different stream contract from the served model.
    pub alias_wire: Option<Wire>,
    /// The table's replay of the rendered prompt, as preparation read it for the forced call's
    /// tag (`reading::prepare`): request building's reasoning decision takes it in place of a
    /// second replay of the same prompt (`reading::reasoning_decision`). `None` where the
    /// endpoint's preparation reads no prompt; a decision then replays itself.
    pub prompt_thought: Option<PromptReplay>,
    /// Parser-only view of the last turn, consumed when assigning the response reader.
    pub replay_turn: Option<Box<str>>,
    /// The output format selected during preparation, retained for request building.
    pub reading: Option<Reading>,

    pub messages_tools: Option<MessagesTools>,

    /// Owned here rather than in `PreparationOutput` so EPD's `EncodeStage` can borrow it for the
    /// encode serialization before request building `take()`s it.
    pub multimodal_intermediate: Option<MultimodalIntermediate>,

    /// Media references kept for a worker that processes them itself; never
    /// `Some` together with `multimodal_intermediate`. Request building takes it.
    pub multimodal_refs: Option<MediaPlan>,

    pub assembled_media_refs: Option<vllm::MediaRefs>,

    pub image_anchor: Option<u32>,

    pub media_refs_forwarded: bool,

    pub constraint_decided_on: Option<WorkerDecoding>,

    pub media_refs_pipeline: PipelinePin,

    pub media_refs_hints: bool,

    pub media_refs_detail: bool,

    pub encode_outputs: Option<EncodeOutputs>,

    pub multimodal_inflight: Option<InflightPermit>,

    pub tokenizer: Option<Arc<dyn Tokenizer>>,

    pub workers: Option<WorkerSelection>,

    pub sticky_key: Option<String>,

    pub routing_snapshot: Option<RoutingSnapshot>,

    pub clients: Option<ClientSelection>,

    pub pd_prefill_guard: Option<PrefillAhead>,

    pub response: ResponseState,
}

/// Worker-selection inputs that outlive the parsed request, and the media's
/// answer a pair's dispatch reads for its decode side
/// (`language_model_reads_grids`). The prompt's token ids are not kept: a
/// retry reads them off the retained plan
/// ([`ExecutionPlan::routing_token_ids`]).
pub(crate) struct RoutingSnapshot {
    /// Exact context checks retained for initial selection and retries.
    pub context_requirements: super::common::stages::ContextRequirements,
    /// Captured when the prompt has no token ids, or when a configured policy
    /// reads request text next to them.
    pub routing_text: Option<String>,
    pub prefill_image_prefix: Option<PrefillImagePrefix>,
    pub rid: Option<String>,
    pub cache_namespace: Option<CacheNamespace>,
    pub needs_vision: bool,
    pub decode_needs_vision: bool,
    /// A language-model-only decode worker takes a request's decode side stripped only when this is
    /// `false`; `true`, the answer that keeps the refusal, unless the request's preprocessed media
    /// or its single-sample prefill-decode media plan answers.
    pub language_model_reads_grids: bool,
    pub cache_partition: CachePartitionDemand,
    pub runtime_pin: Option<WireConstraint>,
    pub compiled_reading: bool,
}

pub(crate) use crate::routers::common::placement::{PipelinePin, WireConstraint};

impl WireConstraint {
    fn of(
        workers: &WorkerSelection,
        requires_media_refs: bool,
        pipeline: PipelinePin,
        hints: bool,
        detail: bool,
    ) -> Self {
        match workers {
            WorkerSelection::Single { worker } => Self {
                runtime: worker.metadata().spec.runtime_type,
                connection: *worker.connection_mode(),
                requires_media_refs,
                pipeline,
                hints,
                detail,
            },
            WorkerSelection::Disaggregated {
                prefill,
                runtime_type,
                ..
            } => Self {
                runtime: *runtime_type,
                connection: *prefill.connection_mode(),
                requires_media_refs,
                pipeline,
                hints,
                detail,
            },
        }
    }
}

pub(crate) struct DispatchContext {
    pub root_request_id: Option<String>,
    pub request_id: Option<String>,
    pub cache_trace: Option<String>,
    pub attempt: u32,
    pub ledger: AttemptLedger,
    pub tried: Vec<String>,
    pub model_id: String,
    pub dispatch_model: String,
    pub streaming: bool,
    pub created: u64,
    pub headers: Option<HeaderMap>,
    pub caller: Option<TenantRequestMeta>,
    pub rate_limit_cell: Option<Arc<RateLimitCell>>,
    pub routing: RoutingSnapshot,
    pub wire: WireConstraint,
    pub constraint_decided_on: Option<WorkerDecoding>,
    pub tokenizer: Option<Arc<dyn Tokenizer>>,
    pub workers: Option<WorkerSelection>,
    pub pd_stated: Stated,
    pub sticky_key: Option<String>,
    pub clients: Option<ClientSelection>,
    pub encode_outputs: Option<EncodeOutputs>,
    /// Kept across attempts: a replay waits on the first attempt's encode sends, which this keeps
    /// alive, and a failure among them ends the replay's wait.
    pub encode_watch: Option<EncodeWatch>,
    pub multimodal_inflight: Option<InflightPermit>,
    pub dispatch: Option<DispatchMetadata>,
    pub load_guards: Option<LoadGuards>,
    pub pd_prefill_guard: Option<PrefillAhead>,
    pub requeue_hold: Option<RequestHold>,
    pub response: ResponseState,
}

impl DispatchContext {
    /// Cached tokenizer (cheap Arc clone).
    pub fn tokenizer_arc(&self) -> Option<Arc<dyn Tokenizer>> {
        self.tokenizer.clone()
    }
}

pub(crate) trait StageOutput {
    const NOT_COMPLETED: (&'static str, &'static str);
}

impl StageOutput for PreparationOutput {
    const NOT_COMPLETED: (&'static str, &'static str) =
        ("preparation_not_completed", "Preparation not completed");
}

impl StageOutput for WorkerSelection {
    const NOT_COMPLETED: (&'static str, &'static str) = (
        "worker_selection_not_completed",
        "Worker selection not completed",
    );
}

impl StageOutput for ClientSelection {
    const NOT_COMPLETED: (&'static str, &'static str) = (
        "client_acquisition_not_completed",
        "Client acquisition not completed",
    );
}

impl StageOutput for ExecutionResult {
    const NOT_COMPLETED: (&'static str, &'static str) =
        ("no_execution_result", "No execution result");
}

impl StageOutput for DispatchMetadata {
    const NOT_COMPLETED: (&'static str, &'static str) =
        ("dispatch_metadata_not_set", "Dispatch metadata not set");
}

impl StageOutput for Arc<dyn Tokenizer> {
    const NOT_COMPLETED: (&'static str, &'static str) = (
        "tokenizer_not_cached",
        "Tokenizer not cached in context - preparation stage may have been skipped",
    );
}

impl StageOutput for StopSequenceDecoder {
    const NOT_COMPLETED: (&'static str, &'static str) = (
        "stop_decoder_not_initialized",
        "Stop decoder not initialized",
    );
}

impl<T: StageOutput> StageOutput for &T {
    const NOT_COMPLETED: (&'static str, &'static str) = T::NOT_COMPLETED;
}

impl<T: StageOutput> StageOutput for &mut T {
    const NOT_COMPLETED: (&'static str, &'static str) = T::NOT_COMPLETED;
}

pub(crate) fn stage_output<T: StageOutput>(
    output: Option<T>,
    function: &'static str,
) -> Result<T, axum::response::Response> {
    output.ok_or_else(|| {
        let (code, message) = T::NOT_COMPLETED;
        error!(function = function, "{message}");
        internal_error(code, message)
    })
}

pub(crate) fn wrong_response_spec(function: &'static str) -> axum::response::Response {
    error!(function = function, "Wrong response spec");
    internal_error("wrong_response_spec", "Wrong response spec")
}

pub(crate) struct BuildOutput {
    pub plan: ExecutionPlan,
    pub spec: ResponseSpec,
    pub stamp: AttemptStamp,
}

pub(crate) struct AttemptStamp {
    pub id: IdStamp,
    pub sampling_mask: Option<SamplingDefaultsMask>,
    pub sampling_baseline: Option<SamplingBaseline>,
    pub tool_constraint: Option<ToolConstraintStamp>,
    pub inject_pd_metadata: bool,
}

pub(crate) enum EncodeOutputs {
    PreparedInput(Box<PreparedInputPlan>),
    /// Owns the encode jobs' SHM/RDMA Drop guards: dropping this before dispatch reclaims the
    /// staged `/dev/shm` segments.
    Rendezvous {
        bootstrap_info: Vec<EncodeItemBootstrapInfo>,
        dispatch: EncodeDispatchPlan,
    },
    Push(PushEncodePlan),
}

#[derive(Clone)]
pub(crate) enum ExecutionPlan {
    Single(ProtoRequest),
    PrefillDecode(ProtoGenerateRequest),
    EncodePrefillDecode {
        request: ProtoGenerateRequest,
    },
    /// Sub-request ids are `{shared_request_id}-p{i}`; the client-visible response id is
    /// `shared_request_id`.
    Batch {
        kind: ExecutionPlanKind,
        shared_request_id: String,
        requests: Vec<ProtoGenerateRequest>,
    },
    EmbedBatch {
        shared_request_id: String,
        requests: Vec<ProtoEmbedRequest>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecutionPlanKind {
    Single,
    PrefillDecode,
    EncodePrefillDecode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanSettings {
    pub inject_pd_metadata: bool,
    pub plan_kind: ExecutionPlanKind,
}

impl PlanSettings {
    /// When a PD pipeline routes a request locally to a single worker (such as
    /// bidirectional `pd-pair` overflow), execute it as a single-worker plan
    /// without injecting PD bootstrap metadata.
    pub(crate) fn for_selection(self, workers: Option<&WorkerSelection>) -> Self {
        if matches!(workers, Some(WorkerSelection::Single { .. })) {
            Self {
                inject_pd_metadata: false,
                plan_kind: ExecutionPlanKind::Single,
            }
        } else {
            self
        }
    }

    #[cfg(test)]
    pub(crate) fn signature(self) -> String {
        format!(
            "inject_pd_metadata={}, {:?}",
            self.inject_pd_metadata, self.plan_kind
        )
    }
}

impl ExecutionPlan {
    /// Under a push handoff the encoder binds an attempt's clone to the prefill replica it reserved
    /// on, so the retained pre-encode plan cannot replay that binding after a failure.
    pub(crate) fn replays_replica_bound_handoff(&self, handoff: Option<EncodeHandoff>) -> bool {
        if handoff != Some(EncodeHandoff::Push) {
            return false;
        }
        let carries_media = |request: &ProtoGenerateRequest| {
            request.has_mm_inputs() || request.has_vllm_media_refs()
        };
        match self {
            Self::EncodePrefillDecode { request } => carries_media(request),
            Self::Batch {
                kind: ExecutionPlanKind::EncodePrefillDecode,
                requests,
                ..
            } => requests.iter().any(carries_media),
            _ => false,
        }
    }

    pub(crate) fn generate(kind: ExecutionPlanKind, request: ProtoGenerateRequest) -> Self {
        match kind {
            ExecutionPlanKind::Single => Self::Single(ProtoRequest::Generate(request)),
            ExecutionPlanKind::PrefillDecode => Self::PrefillDecode(request),
            ExecutionPlanKind::EncodePrefillDecode => Self::EncodePrefillDecode { request },
        }
    }

    /// Aligns a retained generate plan with a retry attempt's worker selection when
    /// bidirectional `pd-pair` overflow switches between a single worker and a PD pair.
    pub(crate) fn align_with_workers(&mut self, workers: &WorkerSelection) {
        let single = matches!(workers, WorkerSelection::Single { .. });
        match self {
            Self::PrefillDecode(_) if single => {
                let placeholder = Self::EmbedBatch {
                    shared_request_id: String::new(),
                    requests: Vec::new(),
                };
                if let Self::PrefillDecode(req) = std::mem::replace(self, placeholder) {
                    *self = Self::Single(ProtoRequest::Generate(req));
                }
            }
            Self::Single(ProtoRequest::Generate(_)) if !single => {
                let placeholder = Self::EmbedBatch {
                    shared_request_id: String::new(),
                    requests: Vec::new(),
                };
                if let Self::Single(ProtoRequest::Generate(req)) =
                    std::mem::replace(self, placeholder)
                {
                    *self = Self::PrefillDecode(req);
                }
            }
            Self::Batch {
                kind: kind @ ExecutionPlanKind::PrefillDecode,
                ..
            } if single => {
                *kind = ExecutionPlanKind::Single;
            }
            Self::Batch {
                kind: kind @ ExecutionPlanKind::Single,
                ..
            } if !single => {
                *kind = ExecutionPlanKind::PrefillDecode;
            }
            _ => {}
        }
    }

    pub(crate) fn embed(request: ProtoEmbedRequest) -> Self {
        Self::Single(ProtoRequest::Embed(request))
    }

    pub(crate) fn request_id(&self) -> &str {
        match self {
            Self::Single(request) => request.request_id(),
            Self::PrefillDecode(request) | Self::EncodePrefillDecode { request, .. } => {
                request.request_id()
            }
            Self::Batch {
                shared_request_id, ..
            }
            | Self::EmbedBatch {
                shared_request_id, ..
            } => shared_request_id,
        }
    }

    pub(crate) fn request_type(&self) -> &'static str {
        match self {
            Self::Single(ProtoRequest::Generate(_))
            | Self::PrefillDecode(_)
            | Self::EncodePrefillDecode { .. }
            | Self::Batch { .. } => "generate",
            Self::Single(ProtoRequest::Embed(_)) | Self::EmbedBatch { .. } => "embed",
        }
    }

    pub(crate) fn mode_label(&self) -> &'static str {
        match self {
            Self::Single(_) | Self::EmbedBatch { .. } => "single",
            Self::PrefillDecode(_) => "prefill_decode",
            Self::EncodePrefillDecode { .. } => "encode_prefill_decode",
            Self::Batch { kind, .. } => match kind {
                ExecutionPlanKind::Single => "single",
                ExecutionPlanKind::PrefillDecode => "prefill_decode",
                ExecutionPlanKind::EncodePrefillDecode => "encode_prefill_decode",
            },
        }
    }

    pub(crate) fn wire_len(&mut self) -> usize {
        match self {
            Self::Single(request) => request.counted_wire_len(),
            Self::PrefillDecode(request) | Self::EncodePrefillDecode { request } => {
                request.counted_wire_len()
            }
            Self::Batch { requests, .. } => requests
                .iter_mut()
                .map(ProtoGenerateRequest::counted_wire_len)
                .sum(),
            Self::EmbedBatch { requests, .. } => requests
                .iter_mut()
                .map(ProtoEmbedRequest::counted_wire_len)
                .sum(),
        }
    }

    /// A batch plan here is a build-stage wiring bug: fail rather than let a retry re-dispatch the
    /// previous attempt's ids.
    pub(crate) fn set_request_id(
        &mut self,
        request_id: String,
    ) -> Result<(), axum::response::Response> {
        match self {
            Self::Single(ProtoRequest::Generate(request))
            | Self::PrefillDecode(request)
            | Self::EncodePrefillDecode { request } => {
                request.set_request_id(request_id);
                Ok(())
            }
            Self::Single(ProtoRequest::Embed(request)) => {
                request.set_request_id(request_id);
                Ok(())
            }
            Self::Batch { .. } | Self::EmbedBatch { .. } => {
                error!(
                    function = "ExecutionPlan::set_request_id",
                    "Single id stamp on a batch plan"
                );
                Err(internal_error(
                    "id_stamp_plan_mismatch",
                    "Id stamp does not match the plan shape",
                ))
            }
        }
    }

    pub(crate) fn routing_token_ids(&self) -> &[u32] {
        match self {
            Self::Single(request) => request.token_ids(),
            Self::PrefillDecode(request) | Self::EncodePrefillDecode { request } => {
                request.token_ids()
            }
            Self::Batch { requests, .. } => requests.first().map_or(&[], |r| r.token_ids()),
            Self::EmbedBatch { requests, .. } => requests.first().map_or(&[], |r| r.token_ids()),
        }
    }

    pub(crate) fn total_input_token_count(&self) -> usize {
        match self {
            Self::Single(request) => request.token_ids().len(),
            Self::PrefillDecode(request) | Self::EncodePrefillDecode { request } => {
                request.token_ids().len()
            }
            Self::Batch { requests, .. } => requests.iter().map(|r| r.token_ids().len()).sum(),
            Self::EmbedBatch { requests, .. } => requests.iter().map(|r| r.token_ids().len()).sum(),
        }
    }

    pub(crate) fn generate_requests_mut(
        &mut self,
    ) -> impl Iterator<Item = &mut ProtoGenerateRequest> {
        match self {
            Self::Single(ProtoRequest::Generate(request))
            | Self::PrefillDecode(request)
            | Self::EncodePrefillDecode { request } => std::slice::from_mut(request).iter_mut(),
            Self::Single(ProtoRequest::Embed(_)) | Self::EmbedBatch { .. } => [].iter_mut(),
            Self::Batch { requests, .. } => requests.iter_mut(),
        }
    }
}

pub(crate) enum PreparationOutput {
    Decisions {
        items: Vec<DecisionPrompt>,
        scoring: DecisionScoring,
    },
    Chat {
        token_ids: Vec<u32>,
        processed_messages: super::ProcessedMessages,
        tool_constraints: PreparedConstraint,
    },
    Messages {
        token_ids: Vec<u32>,
        processed_messages: super::ProcessedMessages,
        tool_constraints: PreparedConstraint,
        spec: Box<super::spec::MessagesResponseSpec>,
    },
    Transcription {
        token_ids: Vec<u32>,
        processed_messages: super::ProcessedMessages,
        chat_request: Arc<ChatCompletionRequest>,
        format: super::spec::TranscriptionResponseFormat,
        family: &'static dyn TranscriptionFamily,
    },
    Completion {
        items: Vec<CompletionItem>,
        joined_routing_text: Option<String>,
    },
    Generate {
        original_text: Option<String>,
        token_ids: Vec<u32>,
    },
    /// The inputs of an embedding or classification request, one per input
    /// of the batch, in the request's order.
    Embedding { inputs: Vec<EmbeddingInput> },
}

pub(crate) struct CompletionItem {
    pub text: String,
    pub token_ids: Vec<u32>,
}

pub(crate) struct EmbeddingInput {
    pub text: Option<String>,
    pub token_ids: Vec<u32>,
}

impl PreparationOutput {
    /// The prompt's token ids: for a batch, the first item's, or empty when it has none.
    pub fn token_ids(&self) -> &[u32] {
        match self {
            Self::Decisions { items, .. } => {
                items.first().map_or(&[], |item| item.token_ids.as_slice())
            }
            Self::Chat { token_ids, .. }
            | Self::Messages { token_ids, .. }
            | Self::Transcription { token_ids, .. }
            | Self::Generate { token_ids, .. } => token_ids,
            Self::Completion { items, .. } => {
                items.first().map_or(&[], |item| item.token_ids.as_slice())
            }
            Self::Embedding { inputs } => inputs
                .first()
                .map_or(&[], |input| input.token_ids.as_slice()),
        }
    }

    /// Total input token count across every item -- for accounting (rate-limit reservation), not
    /// routing.
    pub fn total_input_token_count(&self) -> usize {
        match self {
            Self::Decisions { items, .. } => items.iter().map(|item| item.token_ids.len()).sum(),
            Self::Completion { items, .. } => items.iter().map(|item| item.token_ids.len()).sum(),
            Self::Embedding { inputs } => inputs.iter().map(|input| input.token_ids.len()).sum(),
            other => other.token_ids().len(),
        }
    }

    /// Each prompt of a batched `Completion` and each `Embedding` input is its own engine request,
    /// so the context window applies per item.
    pub fn max_input_token_count(&self) -> usize {
        match self {
            Self::Decisions { items, .. } => items
                .iter()
                .map(|item| item.token_ids.len())
                .max()
                .unwrap_or(0),
            Self::Completion { items, .. } => items
                .iter()
                .map(|item| item.token_ids.len())
                .max()
                .unwrap_or(0),
            Self::Embedding { inputs } => inputs
                .iter()
                .map(|input| input.token_ids.len())
                .max()
                .unwrap_or(0),
            other => other.token_ids().len(),
        }
    }

    /// The text worker routing reads, or `None` when none is kept: a completion's joined prompts
    /// when set, else a batch's first item's text.
    pub fn routing_text(&self) -> Option<&str> {
        match self {
            Self::Decisions { items, .. } => items.first().map(|item| item.text.as_str()),
            Self::Chat {
                processed_messages, ..
            }
            | Self::Messages {
                processed_messages, ..
            }
            | Self::Transcription {
                processed_messages, ..
            } => Some(&processed_messages.text),
            Self::Completion {
                items,
                joined_routing_text,
            } => joined_routing_text
                .as_deref()
                .or_else(|| items.first().map(|item| item.text.as_str())),
            Self::Embedding { inputs } => inputs.first().and_then(|input| input.text.as_deref()),
            Self::Generate { original_text, .. } => original_text.as_deref(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct EncodeWorkerAssignment {
    pub item_index: usize,
    pub worker: Arc<dyn Worker>,
}

pub(crate) enum WorkerSelection {
    /// The one worker of a single request, as its placement answered it: the
    /// request's load guard is made from the answer ([`LoadGuards::new`]).
    Single { worker: Placed },
    Disaggregated {
        encode_assignments: Option<Vec<EncodeWorkerAssignment>>,
        prefill: Arc<dyn Worker>,
        decode: Placed,
        runtime_type: RuntimeType,
    },
}

#[derive(Clone)]
pub(crate) enum ClientSelection {
    Single {
        client: BackendClient,
    },
    Disaggregated {
        prefill: BackendClient,
        decode: BackendClient,
    },
}

#[derive(Clone)]
pub(crate) struct DispatchMetadata {
    pub request_id: String,
    pub model: String,
    pub created: u64,
    pub weight_version: Option<String>,
    pub selection: Option<PickClass>,
}

pub(crate) enum LoadGuards {
    Single {
        _guard: WorkerLoadGuard,
    },
    /// The Prefill load is a `PrefillLoadGuard` that drops when the Prefill phase ends.
    Disaggregated {
        _decode: WorkerLoadGuard,
    },
    Batch {
        _guards: Vec<LoadGuards>,
    },
    Admitted {
        _admission: PdAdmissionGuard,
        _guards: Box<LoadGuards>,
    },
    Traced {
        _span: StreamSpan,
        _guards: Box<LoadGuards>,
    },
}

/// The OpenTelemetry layer stamps a span's end at its last exit, not its close, so the span is
/// entered once more on drop or it would end at dispatch.
pub(crate) struct StreamSpan(tracing::Span);

impl Drop for StreamSpan {
    fn drop(&mut self) {
        let _last_exit = self.0.enter();
    }
}

impl LoadGuards {
    /// The load guard of a selection the next dispatch sends to at once: the single worker's, or
    /// the decode side's for a pair.
    #[inline(always)]
    pub fn new(selection: &WorkerSelection, routing_key: Option<&str>) -> Self {
        match selection {
            WorkerSelection::Single { worker } => LoadGuards::Single {
                _guard: worker.guard(routing_key),
            },
            WorkerSelection::Disaggregated { decode, .. } => LoadGuards::Disaggregated {
                _decode: decode.guard(routing_key),
            },
        }
    }

    /// Like [`Self::scaled`], but a pair's decode guard is made ahead of its send, for a dispatch
    /// that may refuse or wait for the prefill first ([`Placed::owed_behind_prefill`]).
    pub fn behind_prefill(
        selection: &WorkerSelection,
        routing_key: Option<&str>,
        count: usize,
    ) -> Self {
        let ahead = || match selection {
            WorkerSelection::Disaggregated { decode, .. } => LoadGuards::Disaggregated {
                _decode: decode.ahead(routing_key),
            },
            single @ WorkerSelection::Single { .. } => Self::new(single, routing_key),
        };
        if count <= 1 {
            ahead()
        } else {
            Self::Batch {
                _guards: (0..count).map(|_| ahead()).collect(),
            }
        }
    }

    pub(crate) fn map_decode(&mut self, with: impl FnOnce(WorkerLoadGuard) -> WorkerLoadGuard) {
        let Some(held) = self.decode_guards() else {
            return;
        };
        // The placeholder counts nothing and allocates nothing.
        let empty = Self::Batch {
            _guards: Vec::new(),
        };
        *held = match std::mem::replace(held, empty) {
            Self::Disaggregated { _decode } => Self::Disaggregated {
                _decode: with(_decode),
            },
            other => other,
        };
    }

    fn decode_guards(&mut self) -> Option<&mut Self> {
        match self {
            Self::Disaggregated { .. } => Some(self),
            Self::Batch { _guards } => _guards.iter_mut().find_map(Self::decode_guards),
            Self::Admitted { _guards, .. } | Self::Traced { _guards, .. } => {
                _guards.decode_guards()
            }
            Self::Single { .. } => None,
        }
    }

    pub(crate) fn claimed(&self) -> bool {
        match self {
            Self::Admitted { .. } => true,
            Self::Traced { _guards, .. } => _guards.claimed(),
            Self::Single { .. } | Self::Disaggregated { .. } | Self::Batch { .. } => false,
        }
    }

    pub(crate) fn claim_moved(&mut self, claim: Option<PdAdmissionGuard>) {
        let guards = std::mem::replace(
            self,
            Self::Batch {
                _guards: Vec::new(),
            },
        );
        let guards = match guards {
            Self::Admitted { _guards, .. } => *_guards,
            guards => guards,
        };
        *self = Self::admitted(claim, guards);
    }

    /// Ties an admission claim to the guards, so the claim is held exactly as long as they are;
    /// with `None`, the guards unchanged.
    #[inline(always)]
    pub fn admitted(admission: Option<PdAdmissionGuard>, guards: Self) -> Self {
        match admission {
            Some(admission) => Self::Admitted {
                _admission: admission,
                _guards: Box::new(guards),
            },
            None => guards,
        }
    }

    /// Keep `span` open for as long as the guards are held.
    pub fn traced(span: tracing::Span, guards: Self) -> Self {
        Self::Traced {
            _span: StreamSpan(span),
            _guards: Box::new(guards),
        }
    }

    /// The guards of `count` concurrent sub-requests: one [`Self::new`] set for each.
    pub fn scaled(selection: &WorkerSelection, routing_key: Option<&str>, count: usize) -> Self {
        if count <= 1 {
            Self::new(selection, routing_key)
        } else {
            Self::Batch {
                _guards: (0..count)
                    .map(|_| Self::new(selection, routing_key))
                    .collect(),
            }
        }
    }

    pub(crate) fn end(&self) -> RequestEnd {
        match self {
            Self::Single { _guard } => RequestEnd::of(_guard),
            Self::Batch { _guards } => _guards.first().map_or_else(RequestEnd::default, Self::end),
            Self::Admitted { _guards, .. } | Self::Traced { _guards, .. } => _guards.end(),
            Self::Disaggregated { .. } => RequestEnd::default(),
        }
    }

    pub(crate) fn decode_end(&self) -> RequestEnd {
        match self {
            Self::Disaggregated { _decode } => RequestEnd::of(_decode),
            Self::Batch { _guards } => _guards
                .first()
                .map_or_else(RequestEnd::default, Self::decode_end),
            Self::Admitted { _guards, .. } | Self::Traced { _guards, .. } => _guards.decode_end(),
            Self::Single { .. } => RequestEnd::default(),
        }
    }
}

#[derive(Default)]
pub(crate) struct ResponseState {
    pub stop_decoder: Option<StopSequenceDecoder>,

    pub stop_rest: Option<Arc<StopRest>>,

    pub router_stop_obligations: Vec<String>,

    /// Stored here because `PreparationOutput` is consumed by request building before response
    /// processing runs.
    pub skip_special_tokens: Option<bool>,

    pub execution_result: Option<ExecutionResult>,

    pub final_response: Option<FinalResponse>,

    /// The engine's counters of a collected chat, messages or transcription answer, which the
    /// settlement reads: the client-facing usage differs from them.
    pub engine_counts: Option<TokenCounts>,

    /// Kept here, not on the response spec: every attempt but the last dispatches a clone of the
    /// spec, and the text is moved to the answer, never copied.
    pub prompt_text: Option<String>,
}

impl RequestContext {
    fn new(
        request_type: RequestType,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new_inner(request_type, headers, model_id, components, None)
    }

    /// `resolved` is `Some` when the caller resolved `model_id` already, with an optional profile.
    fn new_inner(
        mut request_type: RequestType,
        headers: Option<HeaderMap>,
        mut model_id: String,
        components: Arc<SharedComponents>,
        resolved: Option<Option<ProviderProfile>>,
    ) -> Self {
        if resolved.is_none() {
            if let Some(canonical_model_id) =
                components.worker_registry.resolve_model_alias(&model_id)
            {
                model_id.clear();
                model_id.push_str(&canonical_model_id);
                request_type.set_model(&model_id);
            }
        }
        let streaming = match &request_type {
            RequestType::Chat(req) => req.stream,
            RequestType::Generate(req) => req.stream,
            RequestType::Completion(req) => req.stream,
            RequestType::Messages(req) => req.stream.unwrap_or(false),
            RequestType::Transcription { .. } => false,
            RequestType::Embedding(_) | RequestType::Classify(_) | RequestType::Decisions(_) => {
                false
            }
        };
        Self {
            input: RequestInput {
                request_type,
                headers,
                model_id,
                model_resolved: resolved.is_some(),
                streaming,
                tenant_request_meta: None,
                rate_limit_cell: None,
                message_index_map: None,
            },
            components,
            state: ProcessingState {
                provider: resolved.flatten(),
                ..ProcessingState::default()
            },
        }
    }

    /// Fails when worker selection's outputs (routing snapshot, wire) are absent: defaulted routing
    /// inputs could re-select a worker the retained plan cannot be dispatched to.
    pub fn into_dispatch(
        self: Box<Self>,
    ) -> Result<Box<DispatchContext>, axum::response::Response> {
        // Fields leave the box one at a time: a local that bound `state`
        // whole would copy all of it to the stack first.
        let RequestInput {
            request_type,
            headers,
            model_id,
            model_resolved: _,
            streaming,
            tenant_request_meta,
            rate_limit_cell,
            message_index_map: _,
        } = self.input;
        // Native `/generate` callers may leave the model field empty, so the resolved id is
        // preferred there.
        let dispatch_model = match &request_type {
            RequestType::Chat(req) => openai_response_model(&req.model, req.lora_path.as_deref()),
            RequestType::Completion(req) => {
                openai_response_model(&req.model, req.lora_path.as_deref())
            }
            RequestType::Generate(_) => model_id.clone(),
            RequestType::Embedding(req) => req.model.clone(),
            RequestType::Classify(req) => req.model.clone(),
            RequestType::Decisions(req) => req.model.clone(),
            RequestType::Messages(req) => req.model.clone(),
            RequestType::Transcription { request, .. } => request.model.clone(),
        };
        drop(request_type);
        drop(self.components);
        let routing = self.state.routing_snapshot.ok_or_else(|| {
            error!(
                function = "RequestContext::into_dispatch",
                "Routing snapshot not captured by worker selection"
            );
            internal_error(
                "routing_snapshot_not_captured",
                "Routing snapshot not captured",
            )
        })?;
        let wire = WireConstraint::of(
            stage_output(self.state.workers.as_ref(), "RequestContext::into_dispatch")?,
            self.state.media_refs_forwarded,
            if self.state.media_refs_forwarded {
                self.state.media_refs_pipeline
            } else {
                PipelinePin::Any
            },
            self.state.media_refs_forwarded && self.state.media_refs_hints,
            self.state.media_refs_forwarded && self.state.media_refs_detail,
        );
        let request_id =
            super::common::stages::helpers::middleware_request_id(tenant_request_meta.as_ref())
                .map(str::to_owned);
        let (created, _) =
            super::common::stages::helpers::request_wall_clock(tenant_request_meta.as_ref());
        Ok(Box::new(DispatchContext {
            root_request_id: if cache_trace::enabled() {
                request_id.clone()
            } else {
                None
            },
            request_id,
            cache_trace: None,
            attempt: 0,
            ledger: AttemptLedger::default(),
            tried: Vec::new(),
            model_id,
            dispatch_model,
            streaming,
            created,
            headers,
            caller: tenant_request_meta,
            rate_limit_cell,
            routing,
            wire,
            constraint_decided_on: self.state.constraint_decided_on,
            tokenizer: self.state.tokenizer,
            workers: self.state.workers,
            pd_stated: Stated::nothing(),
            sticky_key: self.state.sticky_key,
            clients: self.state.clients,
            encode_outputs: self.state.encode_outputs,
            encode_watch: None,
            multimodal_inflight: self.state.multimodal_inflight,
            dispatch: None,
            load_guards: None,
            pd_prefill_guard: self.state.pd_prefill_guard,
            requeue_hold: None,
            response: self.state.response,
        }))
    }

    #[cfg(test)]
    pub fn for_chat(
        request: Arc<ChatCompletionRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(RequestType::Chat(request), headers, model_id, components)
    }

    /// Keep the alias's wire, then put the resolved `model_id` in the body for parser
    /// selection and response metadata. Matching names avoid copying a shared request.
    pub(crate) fn for_resolved_chat(
        mut request: Arc<ChatCompletionRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        provider: ProviderProfile,
        components: Arc<SharedComponents>,
    ) -> Self {
        let mut alias_wire = None;
        if request.model != model_id {
            if request.stream
                && ProviderProfile::for_model(&request.model) == ProviderProfile::Minimax
            {
                alias_wire = Some(Wire::of(ProviderProfile::Minimax, &request.model));
            }
            Arc::make_mut(&mut request).model.clone_from(&model_id);
        }
        let mut ctx = Self::new_inner(
            RequestType::Chat(request),
            headers,
            model_id,
            components,
            Some(Some(provider)),
        );
        ctx.state.alias_wire = alias_wire;
        ctx
    }

    #[cfg(test)]
    pub fn for_transcription(
        request: Arc<TranscriptionRequest>,
        audio: Arc<AudioFile>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(
            RequestType::Transcription { request, audio },
            headers,
            model_id,
            components,
        )
    }

    #[cfg(test)]
    pub fn for_generate(
        request: Arc<GenerateRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(
            RequestType::Generate(request),
            headers,
            model_id,
            components,
        )
    }

    #[cfg(test)]
    pub fn for_completion(
        request: Arc<CompletionRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(
            RequestType::Completion(request),
            headers,
            model_id,
            components,
        )
    }

    /// Create context for a Decisions scoring request.
    #[cfg(test)]
    pub fn for_decisions(
        request: Arc<DecisionsRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(
            RequestType::Decisions(request),
            headers,
            model_id,
            components,
        )
    }

    pub fn for_embedding(
        request: Arc<EmbeddingRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(
            RequestType::Embedding(request),
            headers,
            model_id,
            components,
        )
    }

    pub fn for_classify(
        request: Arc<ClassifyRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        Self::new(
            RequestType::Classify(request),
            headers,
            model_id,
            components,
        )
    }

    /// A Messages context carrying `tools`, which the route took out of the request, for the
    /// preparation to build the response spec from.
    #[cfg(test)]
    pub fn for_messages(
        request: Arc<CreateMessageRequest>,
        tools: MessagesTools,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        let mut ctx = Self::new(
            RequestType::Messages(request),
            headers,
            model_id,
            components,
        );
        ctx.state.messages_tools = Some(tools);
        ctx
    }

    #[cfg(test)]
    pub fn for_messages_carrying_its_tools(
        request: Arc<CreateMessageRequest>,
        headers: Option<HeaderMap>,
        model_id: String,
        components: Arc<SharedComponents>,
    ) -> Self {
        let tools = MessagesTools::from(&*request);
        Self::for_messages(request, tools, headers, model_id, components)
    }

    /// Get Arc clone of chat request (panics if not chat)
    pub fn chat_request_arc(&self) -> Arc<ChatCompletionRequest> {
        let RequestType::Chat(req) = &self.input.request_type else {
            expected_shape("chat")
        };
        Arc::clone(req)
    }

    /// Get Arc clones of the transcription request and its audio (panics if not a transcription
    /// request).
    pub fn transcription_input_arc(&self) -> (Arc<TranscriptionRequest>, Arc<AudioFile>) {
        let RequestType::Transcription { request, audio } = &self.input.request_type else {
            expected_shape("transcription")
        };
        (Arc::clone(request), Arc::clone(audio))
    }

    /// Get Arc clone of generate request (panics if not generate)
    pub fn generate_request_arc(&self) -> Arc<GenerateRequest> {
        let RequestType::Generate(req) = &self.input.request_type else {
            expected_shape("generate")
        };
        Arc::clone(req)
    }

    /// Get Arc clone of completion request (panics if not completion)
    pub fn completion_request_arc(&self) -> Arc<CompletionRequest> {
        let RequestType::Completion(req) = &self.input.request_type else {
            expected_shape("completion")
        };
        Arc::clone(req)
    }

    /// Get Arc clone of messages request (panics if not messages)
    pub fn messages_request_arc(&self) -> Arc<CreateMessageRequest> {
        let RequestType::Messages(req) = &self.input.request_type else {
            expected_shape("messages")
        };
        Arc::clone(req)
    }

    /// Check if request is streaming (captured at construction).
    pub fn is_streaming(&self) -> bool {
        self.input.streaming
    }

    /// The tokenizer resolved for this request, if any, as an `Arc` clone.
    pub fn tokenizer_arc(&self) -> Option<Arc<dyn Tokenizer>> {
        self.state.tokenizer.clone()
    }
}

#[expect(
    clippy::panic,
    reason = "typed accessor: caller guarantees variant via RequestType construction"
)]
#[track_caller]
fn expected_shape(shape: &str) -> ! {
    panic!("Expected {shape} request")
}

impl WorkerSelection {
    pub fn single(&self) -> Option<&Arc<dyn Worker>> {
        match self {
            Self::Single { worker } => Some(worker.worker()),
            Self::Disaggregated { .. } => None,
        }
    }

    /// The workers this selection dispatches to: the one worker, or the prefill and decode sides.
    pub fn workers(&self) -> impl Iterator<Item = &Arc<dyn Worker>> {
        let (first, second) = match self {
            Self::Single { worker } => (worker.worker(), None),
            Self::Disaggregated {
                prefill, decode, ..
            } => (prefill, Some(decode.worker())),
        };
        std::iter::once(first).chain(second)
    }

    #[inline]
    pub(crate) fn end(&self, guards: Option<&LoadGuards>) -> RequestEnd {
        match self {
            Self::Single { worker } => {
                worker.end_of(|| guards.map_or_else(RequestEnd::default, LoadGuards::end))
            }
            Self::Disaggregated { .. } => RequestEnd::default(),
        }
    }

    #[inline]
    pub(crate) fn tells_end(&self) -> bool {
        match self {
            Self::Single { worker } => worker.tells_end(),
            Self::Disaggregated { .. } => false,
        }
    }

    #[inline]
    pub(crate) fn decode_tells_end(&self) -> bool {
        match self {
            Self::Single { .. } => false,
            Self::Disaggregated { decode, .. } => decode.tells_end(),
        }
    }

    pub(crate) fn decode_end(&self, guards: Option<&LoadGuards>) -> RequestEnd {
        match self {
            Self::Single { .. } => RequestEnd::default(),
            Self::Disaggregated { decode, .. } => {
                decode.end_of(|| guards.map_or_else(RequestEnd::default, LoadGuards::decode_end))
            }
        }
    }

    /// The engines (base URLs) this selection dispatches to: the one worker, or the prefill and
    /// decode sides.
    pub fn engines(&self) -> impl Iterator<Item = &str> {
        self.workers().map(|worker| worker.base_url())
    }

    /// Record an attempt's circuit-breaker outcome on every worker, through the request's ledger
    /// (one failure charge per request per worker).
    pub fn record_outcome(&self, ledger: &AttemptLedger, status_code: u16) {
        match self {
            Self::Single { worker } => ledger.record_outcome(&**worker, status_code),
            Self::Disaggregated {
                prefill, decode, ..
            } => {
                ledger.record_outcome(prefill.as_ref(), status_code);
                ledger.record_outcome(&**decode, status_code);
            }
        }
    }

    /// Records the prefill's and the decode's circuit-breaker outcome, each from its own status,
    /// skipping a side whose status is `None`; does nothing for a single worker.
    pub fn record_prefill_decode_outcomes(
        &self,
        ledger: &AttemptLedger,
        prefill_status: Option<u16>,
        decode_status: Option<u16>,
    ) {
        if let Self::Disaggregated {
            prefill, decode, ..
        } = self
        {
            if let Some(status) = prefill_status {
                ledger.record_outcome(prefill.as_ref(), status);
            }
            if let Some(status) = decode_status {
                ledger.record_outcome(&**decode, status);
            }
        }
    }

    /// Records a circuit-breaker outcome on the prefill worker alone; ignored for a single worker.
    pub fn record_outcome_prefill(&self, ledger: &AttemptLedger, status_code: u16) {
        match self {
            Self::Disaggregated { prefill, .. } => {
                ledger.record_outcome(prefill.as_ref(), status_code);
            }
            Self::Single { .. } => {
                debug!("record_outcome_prefill called on Single worker selection, ignoring");
            }
        }
    }

    /// Records a circuit-breaker outcome on the decode worker alone; ignored for a single worker.
    pub fn record_outcome_decode(&self, ledger: &AttemptLedger, status_code: u16) {
        match self {
            Self::Disaggregated { decode, .. } => {
                ledger.record_outcome(&**decode, status_code);
            }
            Self::Single { .. } => {
                debug!("record_outcome_decode called on Single worker selection, ignoring");
            }
        }
    }

    #[cfg(test)]
    #[expect(clippy::type_complexity)]
    pub fn disaggregated_pair(&self) -> Option<(&Arc<dyn Worker>, &Arc<dyn Worker>)> {
        match self {
            Self::Disaggregated {
                prefill, decode, ..
            } => Some((prefill, decode.worker())),
            Self::Single { .. } => None,
        }
    }

    pub fn prefill_worker(&self) -> Option<&Arc<dyn Worker>> {
        match self {
            Self::Disaggregated { prefill, .. } => Some(prefill),
            Self::Single { .. } => None,
        }
    }

    pub fn decode_worker(&self) -> Option<&Arc<dyn Worker>> {
        self.decode().map(Placed::worker)
    }

    pub(crate) fn take_count(&self) -> CountAtSend {
        match self {
            Self::Single { worker } => worker.take_count(),
            Self::Disaggregated { .. } => CountAtSend::default(),
        }
    }

    pub(crate) fn decode(&self) -> Option<&Placed> {
        match self {
            Self::Disaggregated { decode, .. } => Some(decode),
            Self::Single { .. } => None,
        }
    }

    pub(crate) fn with_decode(&self, decode: Placed) -> Option<Self> {
        match self {
            Self::Disaggregated {
                encode_assignments,
                prefill,
                runtime_type,
                ..
            } => Some(Self::Disaggregated {
                encode_assignments: encode_assignments.clone(),
                prefill: Arc::clone(prefill),
                decode,
                runtime_type: *runtime_type,
            }),
            Self::Single { .. } => None,
        }
    }

    pub fn disaggregated_runtime_type(&self) -> Option<&RuntimeType> {
        match self {
            Self::Disaggregated { runtime_type, .. } => Some(runtime_type),
            Self::Single { .. } => None,
        }
    }

    pub fn encode_assignments(&self) -> Option<&[EncodeWorkerAssignment]> {
        match self {
            Self::Disaggregated {
                encode_assignments, ..
            } => encode_assignments.as_deref(),
            Self::Single { .. } => None,
        }
    }

    /// The encode handoff of the selected runtime's EPD form (its row of the disaggregation table);
    /// `None` for a single worker or a runtime without an encode role.
    pub fn encode_handoff(&self) -> Option<EncodeHandoff> {
        self.disaggregated_runtime_type()
            .and_then(|runtime| PdProtocol::encode_handoff(*runtime))
    }
}

impl ClientSelection {
    /// The client that builds the request: the single engine's, or the prefill's when
    /// disaggregated.
    pub fn builder(&self) -> &BackendClient {
        match self {
            Self::Single { client } => client,
            Self::Disaggregated { prefill, .. } => prefill,
        }
    }

    pub fn single(&self) -> Option<&BackendClient> {
        match self {
            Self::Single { client } => Some(client),
            Self::Disaggregated { .. } => None,
        }
    }

    pub fn single_mut(&mut self) -> Option<&mut BackendClient> {
        match self {
            Self::Single { client } => Some(client),
            Self::Disaggregated { .. } => None,
        }
    }

    pub fn disaggregated_mut(&mut self) -> Option<(&mut BackendClient, &mut BackendClient)> {
        match self {
            Self::Disaggregated { prefill, decode } => Some((prefill, decode)),
            Self::Single { .. } => None,
        }
    }

    /// The single engine's client, or an internal-error response, logged under `function`, when
    /// the clients are disaggregated.
    pub fn single_or_mismatch(
        &mut self,
        function: &'static str,
    ) -> Result<&mut BackendClient, axum::response::Response> {
        self.single_mut().ok_or_else(|| {
            error!(function, "Expected single client but got disaggregated");
            internal_error(
                "expected_single_client_got_disaggregated",
                "Expected single client but got disaggregated",
            )
        })
    }

    /// The prefill and decode clients, or an internal-error response, logged under `function`,
    /// when the client is single.
    pub fn disaggregated_or_mismatch(
        &mut self,
        function: &'static str,
    ) -> Result<(&mut BackendClient, &mut BackendClient), axum::response::Response> {
        self.disaggregated_mut().ok_or_else(|| {
            error!(function, "Expected disaggregated clients but got single");
            internal_error(
                "expected_disaggregated_clients_got_single",
                "Expected disaggregated clients but got single",
            )
        })
    }
}

pub(crate) enum ExecutionResult {
    Single {
        stream: ProtoStream,
        /// Captured before the RPC, whose headers may wait for the first chunk.
        dispatch_start: Instant,
    },
    PrefillDecode {
        prefill: ProtoStream,
        decode: Box<ProtoStream>,
        /// Indexed by fan-out sample; a side whose prefill already completed in the execution stage
        /// (sequential PD) carries `None`.
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        pd_timing: PdTiming,
        prefill_input_logprobs: Option<ProtoInputLogProbs<'static>>,
    },
    /// An embedding request's answers, one per input in the request's
    /// order: each a response in hand, not a stream.
    Embedding { responses: Vec<ProtoEmbedComplete> },
    /// Batched completion fan-out: one result per prompt, in prompt order.
    Batch { results: Vec<ExecutionResult> },
}

impl ExecutionResult {
    #[must_use]
    pub(crate) fn until_client_gone(self, client: &SseSender, request_id: &str) -> Self {
        match self {
            Self::Single {
                stream,
                dispatch_start,
            } => Self::Single {
                stream: stream.until_client_gone(client, request_id),
                dispatch_start,
            },
            Self::PrefillDecode {
                prefill,
                decode,
                prefill_guards,
                pd_timing,
                prefill_input_logprobs,
            } => Self::PrefillDecode {
                prefill: prefill.until_client_gone(client, request_id),
                decode: Box::new(decode.until_client_gone(client, request_id)),
                prefill_guards,
                pd_timing,
                prefill_input_logprobs,
            },
            Self::Embedding { .. } => self,
            Self::Batch { results } => Self::Batch {
                results: results
                    .into_iter()
                    .map(|result| result.until_client_gone(client, request_id))
                    .collect(),
            },
        }
    }

    pub(crate) fn apply_deadline(&mut self, deadline: RequestDeadline) {
        match self {
            Self::Single { stream, .. } => stream.apply_deadline(deadline),
            Self::PrefillDecode {
                prefill, decode, ..
            } => {
                prefill.apply_deadline(deadline);
                decode.apply_deadline(deadline);
            }
            Self::Embedding { .. } => {}
            Self::Batch { results } => {
                for result in results {
                    result.apply_deadline(deadline);
                }
            }
        }
    }

    pub(crate) fn report_through(&mut self, end: RequestEnd) {
        match self {
            Self::Single { stream, .. } => stream.report_through(end),
            Self::PrefillDecode {
                prefill, decode, ..
            } => ProtoStream::report_pair_through(prefill, decode, end),
            Self::Embedding { responses } => {
                if !responses.is_empty() {
                    let prompts = responses.iter().map(ProtoEmbedComplete::prompt_tokens);
                    end.add_tokens(prompts.fold(0, u32::saturating_add), 0);
                    end.report(200, || true);
                }
            }
            Self::Batch { results } if !end.is_empty() => {
                let shared = SharedEnd::among(end);
                // Every reader takes its share before a layer is put: a layer may meet its stream's
                // end where it is put, and a good end is the batch's only behind every reader's.
                let streams = results.iter().filter(|result| {
                    matches!(result, Self::Single { .. } | Self::PrefillDecode { .. })
                });
                let mut shares: Vec<_> = streams.map(|_| shared.reader()).collect();
                for result in results {
                    match result {
                        Self::Single { stream, .. } => {
                            stream.put_report_layer(RequestEnd::default(), shares.pop());
                        }
                        Self::PrefillDecode {
                            prefill, decode, ..
                        } => {
                            let (end, share) = (RequestEnd::default(), shares.pop());
                            ProtoStream::put_pair_layers(prefill, decode, end, share);
                        }
                        // A batch holds the streams of its sub-requests
                        // alone. A result of another kind takes no share
                        // of the end: the batch's good end does not wait
                        // on it.
                        Self::Embedding { .. } | Self::Batch { .. } => {}
                    }
                }
            }
            Self::Batch { .. } => {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Waited {
    pub(crate) since_entry: std::time::Duration,
    pub(crate) since_body: std::time::Duration,
}

pub(crate) type DispatchWait = Option<Waited>;

/// `None` outside the request's future (a background Responses run, a bare test), so a streamed
/// answer reads it in its entry point, before its body runs.
#[inline]
pub(crate) fn dispatch_wait(dispatched: Instant) -> DispatchWait {
    let stamp = RequestStarted::carried()?;
    let since_entry = dispatched.saturating_duration_since(stamp.instant());
    Some(Waited {
        since_entry,
        since_body: stamp.less_upload_wait(since_entry),
    })
}

#[derive(Clone)]
pub(crate) struct PdTiming {
    pub prefill_start: Instant,
    /// Sequential dispatch sends decode once prefill is drained and relayed; parallel dispatch
    /// sends both together, so this is the prefill instant.
    pub decode_sent: Instant,
    pub runtime: &'static str,
}

impl PdTiming {
    pub(crate) fn record_first_decode_token(&self, backend_type: &'static str, model: &str) {
        let now = Instant::now();
        Metrics::record_pd_ttft(
            backend_type,
            model,
            self.runtime,
            now.duration_since(self.prefill_start),
        );
        Metrics::record_pd_decode_ttft(
            backend_type,
            model,
            self.runtime,
            now.duration_since(self.decode_sent),
        );
    }
}

#[derive(Debug)]
pub(crate) enum FinalResponse {
    Decisions(DecisionResponse),
    Chat(ChatCompletionResponse),
    Generate(Vec<GenerateResponse>),
    Completion(CompletionResponse),
    Embedding(EmbeddingResponse),
    Classify(ClassifyResponse),
    Messages(Box<Message>),
    Transcription {
        text: String,
        format: super::spec::TranscriptionResponseFormat,
    },
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/context/tests.rs"]
mod tests;
