//! A retry may change workers. See [`restamp_plan_for_attempt`] for what the plan must keep.

use std::{
    fmt,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::response::Response;
use engine_zmq_adapter::stops::encode_single_token_stops;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::{common::ResponseFormat, worker::GrammarStart};
use rand::RngExt;
use smg_grpc_client::{
    mlx_proto,
    sglang_proto::{self, DisaggregatedParams},
    tokenspeed_proto, vllm_proto,
};
use smg_worker::identity::{
    basic::{Worker, DEFAULT_BOOTSTRAP_PORT},
    sampling_defaults::{SamplingDefaults, DEFAULT_SAMPLING_PARAMS_LABEL},
};
use tracing::{debug, error, warn};

use super::pd_protocol::{DpPlacement, PdProtocol, PdRendezvous};
use crate::{
    middleware::{RequestId, TenantRequestMeta},
    routers::{
        error,
        grpc::{
            backend_client::{connected_backend_client, BackendClient},
            context::{
                stage_output, AttemptStamp, ClientSelection, EncodeOutputs, ExecutionPlan,
                RequestContext, RequestType, WorkerSelection,
            },
            multimodal::{
                assemble_media_refs, assemble_multimodal_data,
                assemble_multimodal_data_after_encode, assembly_error_response,
                reserve_multimodal_inflight,
            },
            proto_wrapper::{AnswerConstraint, MultimodalData, ProtoGenerateRequest},
            utils,
        },
    },
};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SamplingDefaultsMask {
    temperature: bool,
    top_p: bool,
    top_k: bool,
    min_p: bool,
    repetition_penalty: bool,
}

impl SamplingDefaultsMask {
    /// Transcription uses the synthesized chat request to identify unset sampling fields.
    pub(crate) fn from_chat_request(
        request: &openai_protocol::chat::ChatCompletionRequest,
    ) -> Self {
        Self {
            temperature: request.temperature.is_none(),
            top_p: request.top_p.is_none(),
            top_k: request.top_k.is_none(),
            min_p: request.min_p.is_none(),
            repetition_penalty: request.repetition_penalty.is_none(),
        }
    }

    pub(crate) fn from_request_type(request_type: &RequestType) -> Option<Self> {
        match request_type {
            RequestType::Chat(request) => Some(Self::from_chat_request(request)),
            RequestType::Completion(request) => Some(Self {
                temperature: request.temperature.is_none(),
                top_p: request.top_p.is_none(),
                top_k: request.top_k.is_none(),
                min_p: request.min_p.is_none(),
                repetition_penalty: request.repetition_penalty.is_none(),
            }),
            RequestType::Generate(request) => {
                let params = request.sampling_params.as_ref();
                Some(Self {
                    temperature: params.and_then(|params| params.temperature).is_none(),
                    top_p: params.and_then(|params| params.top_p).is_none(),
                    top_k: params.and_then(|params| params.top_k).is_none(),
                    min_p: params.and_then(|params| params.min_p).is_none(),
                    repetition_penalty: params
                        .and_then(|params| params.repetition_penalty)
                        .is_none(),
                })
            }
            RequestType::Messages(request) => Some(Self {
                temperature: request.temperature.is_none(),
                top_p: request.top_p.is_none(),
                top_k: request.top_k.is_none(),
                // Messages omits both fields. Only model defaults can supply request-level values.
                min_p: true,
                repetition_penalty: true,
            }),
            RequestType::Embedding(_)
            | RequestType::Classify(_)
            | RequestType::Decisions(_)
            | RequestType::Transcription { .. } => None,
        }
    }

    fn any(self) -> bool {
        self.temperature || self.top_p || self.top_k || self.min_p || self.repetition_penalty
    }
}

/// Middleware accepts a client ID from a configured header or generates one.
pub(crate) fn middleware_request_id(tenant_meta: Option<&TenantRequestMeta>) -> Option<&str> {
    tenant_meta
        .and_then(|meta| meta.extension::<RequestId>())
        .map(|request_id| request_id.0.as_str())
}

/// Unix seconds and subsecond nanoseconds from the UUIDv7 charge ID minted for this
/// request or Responses iteration. Reuse that clock read so `created`, the initial engine
/// ID stamp and the charge ID agree to the second. Fall back to the clock if unavailable.
pub(crate) fn request_wall_clock(tenant_meta: Option<&TenantRequestMeta>) -> (u64, u32) {
    tenant_meta
        .and_then(|meta| meta.request_charge_id().get_timestamp())
        .map_or_else(
            || {
                let since_epoch = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default();
                (since_epoch.as_secs(), since_epoch.subsec_nanos())
            },
            |stamp| stamp.to_unix(),
        )
}

/// Random bits distinguish UUIDs ordered by [`request_wall_clock`] without another clock read.
fn request_stamp_uuid(tenant_meta: Option<&TenantRequestMeta>) -> uuid::Uuid {
    let (seconds, nanos) = request_wall_clock(tenant_meta);
    uuid::Uuid::new_v7(uuid::Timestamp::from_unix(uuid::NoContext, seconds, nanos))
}

/// Capture the ID rule at build so retries generate IDs as a fresh build would.
/// NIXL-tagged prefill retains the ID until its KV lease expires, and Responses tool
/// loops dispatch each iteration separately. Derived engine IDs need a fresh component
/// per dispatch, subject to the `Exact` and `BatchIdStamp` rules.
pub(crate) enum IdStamp {
    /// Bare `rid` outside PD stays stable across attempts by `/generate` contract.
    Exact,
    /// Fresh `{base}-{uuid}` for PD `rid` or middleware IDs. Reuse the first `base_len`
    /// bytes of the plan's ID so the stamp needs no copy.
    Suffixed { base_len: usize },
    /// `{prefix}{uuid}` minted fresh per attempt.
    Minted { prefix: &'static str },
    /// Batched completion fan-out: shared id plus per-sub engine ids.
    Batch(BatchIdStamp),
}

pub(crate) struct BatchIdStamp {
    /// `None`: the shared id is minted fresh per attempt as `{prefix}{uuid}`.
    pub stable_shared: Option<String>,
    pub prefix: &'static str,
    /// Add a fresh UUID per sub-request in PD or for middleware IDs.
    /// Sub-request IDs from a client `rid` stay stable outside PD.
    pub unique_subs: bool,
}

/// Single requests prefer `rid`, then the middleware ID, then `{prefix}{uuid}`.
/// Initial UUIDs use the request timestamp. See [`IdStamp`] for retries.
pub(crate) fn resolve_request_id_stamp(
    request_type: &RequestType,
    tenant_meta: Option<&TenantRequestMeta>,
    prefix: &'static str,
    disaggregated: bool,
) -> (String, IdStamp) {
    if let Some(rid) = request_type.rid() {
        return if disaggregated {
            let stamp = IdStamp::Suffixed {
                base_len: rid.len(),
            };
            (suffixed_id(rid, request_stamp_uuid(tenant_meta)), stamp)
        } else {
            (rid.to_string(), IdStamp::Exact)
        };
    }
    match middleware_request_id(tenant_meta) {
        Some(request_id) => (
            suffixed_id(request_id, request_stamp_uuid(tenant_meta)),
            IdStamp::Suffixed {
                base_len: request_id.len(),
            },
        ),
        None => (
            minted_id(prefix, request_stamp_uuid(tenant_meta)),
            IdStamp::Minted { prefix },
        ),
    }
}

/// Preallocate the known length to avoid the buffer growth of `format!` for these IDs.
fn suffixed_id(base: &str, uuid: uuid::Uuid) -> String {
    let mut id = String::with_capacity(base.len() + 1 + uuid::fmt::Hyphenated::LENGTH);
    id.push_str(base);
    id.push('-');
    push_hyphenated(&mut id, uuid);
    id
}

/// `base_len` counts bytes. Reject malformed suffixes before reusing the base.
fn suffixed_base(id: &str, base_len: usize) -> Option<&str> {
    let (base, suffix) = id.split_at_checked(base_len)?;
    let is_uuid_suffix = suffix.len() == 1 + uuid::fmt::Hyphenated::LENGTH
        && suffix
            .strip_prefix('-')
            .is_some_and(|uuid| uuid::Uuid::try_parse(uuid).is_ok());
    is_uuid_suffix.then_some(base)
}

fn minted_id(prefix: &str, uuid: uuid::Uuid) -> String {
    let mut id = String::with_capacity(prefix.len() + uuid::fmt::Hyphenated::LENGTH);
    id.push_str(prefix);
    push_hyphenated(&mut id, uuid);
    id
}

fn push_hyphenated(id: &mut String, uuid: uuid::Uuid) {
    let mut text = [0u8; uuid::fmt::Hyphenated::LENGTH];
    id.push_str(uuid.hyphenated().encode_lower(&mut text));
}

/// Keep the shared client or middleware ID unsuffixed for the response.
/// `BatchIdStamp::unique_subs` governs the engine IDs.
pub(crate) fn resolve_batch_id_stamp(
    request_type: &RequestType,
    tenant_meta: Option<&TenantRequestMeta>,
    prefix: &'static str,
    disaggregated: bool,
) -> (String, BatchIdStamp) {
    let (shared, stable_shared, unique_subs) = match request_type.rid() {
        Some(rid) => (rid.to_string(), Some(rid.to_string()), disaggregated),
        None => match middleware_request_id(tenant_meta) {
            Some(request_id) => (request_id.to_string(), Some(request_id.to_string()), true),
            None => (minted_id(prefix, uuid::Uuid::now_v7()), None, disaggregated),
        },
    };
    (
        shared,
        BatchIdStamp {
            stable_shared,
            prefix,
            unique_subs,
        },
    )
}

pub(crate) fn batch_sub_id(shared: &str, index: usize, unique: bool) -> String {
    if unique {
        format!("{shared}-p{index}-{}", uuid::Uuid::now_v7())
    } else {
        format!("{shared}-p{index}")
    }
}

/// For tokenized `Generate`, workers generate from IDs. Only worker-side media processors
/// need `original_text`. Omit it on text-only requests to avoid retaining and sending
/// a second copy of the prompt alongside its IDs.
pub(crate) fn wire_prompt_text(rendered_prompt: String, carries_media: bool) -> String {
    if carries_media {
        rendered_prompt
    } else {
        String::new()
    }
}

fn plan_mismatch(what: &'static str) -> Response {
    error!(function = "IdStamp::restamp", "{what}");
    error::internal_error(
        "id_stamp_plan_mismatch",
        "Id stamp does not match the plan shape",
    )
}

impl IdStamp {
    /// A mismatched stamp signals a build-stage bug. Fail instead of reusing stale engine IDs.
    pub(crate) fn restamp(&self, plan: &mut ExecutionPlan) -> Result<(), Response> {
        match self {
            Self::Exact => Ok(()),
            Self::Suffixed { base_len } => match suffixed_base(plan.request_id(), *base_len) {
                Some(base) => {
                    let id = suffixed_id(base, uuid::Uuid::now_v7());
                    plan.set_request_id(id)
                }
                None => Err(plan_mismatch(
                    "Suffixed id stamp on a plan whose id is not its base and a uuid",
                )),
            },
            Self::Minted { prefix } => plan.set_request_id(minted_id(prefix, uuid::Uuid::now_v7())),
            Self::Batch(batch) => {
                let shared = batch
                    .stable_shared
                    .clone()
                    .unwrap_or_else(|| minted_id(batch.prefix, uuid::Uuid::now_v7()));
                match plan {
                    ExecutionPlan::Batch {
                        shared_request_id,
                        requests,
                        ..
                    } => {
                        for (i, request) in requests.iter_mut().enumerate() {
                            request.set_request_id(batch_sub_id(&shared, i, batch.unique_subs));
                        }
                        *shared_request_id = shared;
                        Ok(())
                    }
                    ExecutionPlan::EmbedBatch {
                        shared_request_id,
                        requests,
                    } => {
                        for (i, request) in requests.iter_mut().enumerate() {
                            request.set_request_id(batch_sub_id(&shared, i, batch.unique_subs));
                        }
                        *shared_request_id = shared;
                        Ok(())
                    }
                    ExecutionPlan::Single(_)
                    | ExecutionPlan::PrefillDecode(_)
                    | ExecutionPlan::EncodePrefillDecode { .. } => {
                        Err(plan_mismatch("Batch id stamp on a non-batch plan"))
                    }
                }
            }
        }
    }
}

/// Before applying the first worker's defaults, save only the fields `restore_masked`
/// can read. Other entries stay at their defaults. Restore masked fields before applying
/// the retry worker's defaults so the previous worker's values cannot leak through.
#[derive(Clone)]
pub(crate) enum SamplingBaseline {
    Sglang(sglang_proto::SamplingParams),
    Vllm(vllm_proto::SamplingParams),
    Mlx(mlx_proto::SamplingParams),
    TokenSpeed(tokenspeed_proto::SamplingParams),
}

impl SamplingBaseline {
    fn capture(request: &ProtoGenerateRequest) -> Option<Self> {
        // Keep in sync with `restore_masked`. Cloning would copy stops, logit bias and constraints.
        macro_rules! masked_fields {
            ($params:expr, $proto:ident) => {
                $params.as_ref().map(|params| $proto::SamplingParams {
                    temperature: params.temperature,
                    top_p: params.top_p,
                    top_k: params.top_k,
                    min_p: params.min_p,
                    repetition_penalty: params.repetition_penalty,
                    ..Default::default()
                })
            };
        }
        match request {
            ProtoGenerateRequest::Sglang(req) => {
                masked_fields!(req.sampling_params, sglang_proto).map(Self::Sglang)
            }
            ProtoGenerateRequest::Vllm(req) => {
                masked_fields!(req.sampling_params, vllm_proto).map(Self::Vllm)
            }
            ProtoGenerateRequest::Mlx(req) => {
                masked_fields!(req.sampling_params, mlx_proto).map(Self::Mlx)
            }
            ProtoGenerateRequest::TokenSpeed(req) => {
                masked_fields!(req.sampling_params, tokenspeed_proto).map(Self::TokenSpeed)
            }
            ProtoGenerateRequest::Trtllm(_) => None,
        }
    }

    fn restore_masked(
        &self,
        request: &mut ProtoGenerateRequest,
        mask: SamplingDefaultsMask,
    ) -> Result<(), Response> {
        macro_rules! restore {
            ($params:expr, $baseline:expr) => {{
                let params = $params;
                let baseline = $baseline;
                if mask.temperature {
                    params.temperature = baseline.temperature;
                }
                if mask.top_p {
                    params.top_p = baseline.top_p;
                }
                if mask.top_k {
                    params.top_k = baseline.top_k;
                }
                if mask.min_p {
                    params.min_p = baseline.min_p;
                }
                if mask.repetition_penalty {
                    params.repetition_penalty = baseline.repetition_penalty;
                }
            }};
        }
        match (request, self) {
            (ProtoGenerateRequest::Sglang(req), Self::Sglang(baseline)) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    restore!(params, baseline);
                }
                Ok(())
            }
            (ProtoGenerateRequest::Vllm(req), Self::Vllm(baseline)) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    restore!(params, baseline);
                }
                Ok(())
            }
            (ProtoGenerateRequest::Mlx(req), Self::Mlx(baseline)) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    restore!(params, baseline);
                }
                Ok(())
            }
            (ProtoGenerateRequest::TokenSpeed(req), Self::TokenSpeed(baseline)) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    restore!(params, baseline);
                }
                Ok(())
            }
            _ => {
                error!(
                    function = "SamplingBaseline::restore_masked",
                    "Sampling baseline does not match the plan's backend"
                );
                Err(error::internal_error(
                    "sampling_baseline_plan_mismatch",
                    "Sampling baseline does not match the plan shape",
                ))
            }
        }
    }
}

/// Use the same `AutoTag` or `AnswerTag` table for the initial build and stamped retries.
pub(crate) trait TagForStart: fmt::Debug + Send + Sync {
    /// Use the engine's grammar start and supported node vocabulary.
    /// `None` means the table supplies no tag for that engine.
    fn tag_for(
        &self,
        start: GrammarStart,
        vocabulary: utils::TagVocabulary,
    ) -> Result<Option<String>, String>;

    /// Without a tag, a JSON answer falls back to the request's schema, serialized only
    /// when needed. `auto` returns `None` and leaves an untagged request unconstrained.
    fn schema(&self) -> Option<&serde_json::Value>;

    /// If the prompt opened the JSON answer, start on the first token because no closing
    /// thought marker will trigger the reasoning parser. Otherwise use the worker's start.
    fn starts_at_once(&self) -> bool {
        false
    }
}

/// Both variants retain the requested `require_reasoning` before a first-token grammar
/// suppresses it on SGLang, so a retry can restore it.
#[derive(Clone, Debug)]
pub(crate) enum ToolConstraintStamp {
    /// Reuse the tag built for the model's common grammar start.
    Fixed {
        tag: String,
        /// Preserve a tag built for the first token unchanged and signal that start on retries.
        first_token: bool,
        require_reasoning: bool,
    },
    /// Recompute the `auto` or JSON answer tag for each worker's start and vocabulary.
    /// A later retry can restore a tag after the fallback in [`TagForStart::schema`].
    Table {
        tag: Arc<dyn TagForStart>,
        require_reasoning: bool,
    },
}

impl ToolConstraintStamp {
    /// Capture only a forced call's structural tag. A JSON schema needs no reshaping.
    /// Pass `own_format` as the builder saw `response_format` (`None` if set aside).
    /// When the body's format wins, retries must keep it, including a structural tag
    /// that could otherwise be mistaken for the forced call's tag.
    pub(crate) fn capture(
        unshaped: Option<(String, String)>,
        first_token: bool,
        require_reasoning: bool,
        request: &ProtoGenerateRequest,
        own_format: Option<&ResponseFormat>,
    ) -> Option<Self> {
        let constraint = unshaped.filter(|(kind, _)| kind == "structural_tag")?;
        let carried = request.structural_tag()?;
        // Match the builder's `response_format_constraint` serialization.
        if let Some(own @ ResponseFormat::StructuralTag { .. }) = own_format {
            if serde_json::to_string(own).is_ok_and(|tag| tag == carried) {
                return None;
            }
        }
        Some(Self::Fixed {
            tag: constraint.1,
            first_token,
            require_reasoning,
        })
    }

    /// A JSON answer can be stamped with its tag or with its schema alone.
    /// Capture `auto` only if the built request carries a structural tag. If it carries
    /// none, including when `response_format` displaced the tag, retries cannot add one.
    pub(crate) fn capture_table(
        tag: Arc<dyn TagForStart>,
        require_reasoning: bool,
        request: &ProtoGenerateRequest,
    ) -> Option<Self> {
        let carried = request.structural_tag().is_some()
            || (request.json_schema().is_some() && tag.schema().is_some());
        if !carried {
            return None;
        }
        Some(Self::Table {
            tag,
            require_reasoning,
        })
    }

    fn restamp(
        &self,
        request: &mut ProtoGenerateRequest,
        workers: &WorkerSelection,
    ) -> Result<(), Response> {
        let failed = |e: String| {
            error!(
                function = "restamp_plan_for_attempt",
                error = %e,
                "Failed to shape the tool constraint for the retry's worker"
            );
            error::internal_error(
                "invalid_tool_constraint",
                format!("Invalid tool constraint: {e}"),
            )
        };
        // Match `GenerateRequestBuildOptions` for dialects that can bypass the reasoning
        // gate when the grammar starts at the first token.
        let (first_token, require_reasoning) = match self {
            Self::Fixed {
                tag,
                first_token,
                require_reasoning,
            } => {
                request.set_structural_tag(tag.clone());
                (*first_token, *require_reasoning)
            }
            Self::Table {
                tag,
                require_reasoning,
            } => {
                let decoding = utils::WorkerDecoding::of(Some(workers));
                let shaped = tag
                    .tag_for(decoding.start, decoding.vocabulary)
                    .map_err(failed)?;
                let first_token = tag.starts_at_once()
                    || (shaped.is_some() && decoding.start == GrammarStart::FirstToken);
                match (shaped, tag.schema()) {
                    (shaped, Some(schema)) => {
                        request.restore_answer_constraint(match shaped {
                            Some(tag) => AnswerConstraint::StructuralTag(tag),
                            None => AnswerConstraint::JsonSchema(schema.to_string()),
                        });
                    }
                    (Some(tag), None) => request.restore_structural_tag(tag),
                    (None, None) => request.clear_structural_tag(),
                }
                (first_token, *require_reasoning)
            }
        };
        request.set_grammar_from_first_token(first_token, require_reasoning);
        Ok(())
    }
}

/// Refresh applicable PD rooms on retry. Preserve EPD encode rooms because they
/// identify jobs already launched by the first dispatch.
pub(crate) fn restamp_plan_for_attempt(
    plan: &mut ExecutionPlan,
    stamp: &AttemptStamp,
    workers: &WorkerSelection,
) -> Result<(), Response> {
    stamp.id.restamp(plan)?;
    for request in plan.generate_requests_mut() {
        if let (Some(mask), Some(baseline)) = (stamp.sampling_mask, &stamp.sampling_baseline) {
            baseline.restore_masked(request, mask)?;
            apply_sampling_defaults_with_mask(request, mask, Some(workers));
        }
        if let Some(tool_constraint) = &stamp.tool_constraint {
            tool_constraint.restamp(request, workers)?;
        }
        if stamp.inject_pd_metadata {
            maybe_inject_pd_metadata(request, workers);
        }
        maybe_inject_pd_rendezvous(request, workers);
    }
    Ok(())
}

/// In PD, use decode's defaults when available because decode generates the visible tokens.
fn sampling_defaults_for_request(workers: Option<&WorkerSelection>) -> Option<SamplingDefaults> {
    let worker = match workers? {
        WorkerSelection::Single { worker } => worker.worker(),
        WorkerSelection::Disaggregated { decode, .. } => decode.worker(),
    };
    let json = worker
        .metadata()
        .spec
        .labels
        .get(DEFAULT_SAMPLING_PARAMS_LABEL)?;

    match SamplingDefaults::from_json_str(json) {
        Ok(defaults) => defaults,
        Err(e) => {
            warn!(
                worker_url = %worker.redacted_url(),
                error = %e,
                "Ignoring invalid default sampling params label"
            );
            None
        }
    }
}

/// Keep the returned [`SamplingBaseline`] for retries.
pub(crate) fn apply_sampling_defaults(
    request: &mut ProtoGenerateRequest,
    mask: Option<SamplingDefaultsMask>,
    workers: Option<&WorkerSelection>,
) -> Option<SamplingBaseline> {
    let mask = mask?;
    if !mask.any() || matches!(request, ProtoGenerateRequest::Trtllm(_)) {
        return None;
    }
    let baseline = SamplingBaseline::capture(request);
    apply_sampling_defaults_with_mask(request, mask, workers);
    baseline
}

/// The proto already contains backend fallbacks. Reuse the original request's mask
/// on retries so only fields the client omitted can take model defaults.
fn apply_sampling_defaults_with_mask(
    request: &mut ProtoGenerateRequest,
    mask: SamplingDefaultsMask,
    workers: Option<&WorkerSelection>,
) {
    if matches!(request, ProtoGenerateRequest::Trtllm(_)) {
        return;
    }

    if !mask.any() {
        return;
    }

    let Some(defaults) = sampling_defaults_for_request(workers) else {
        return;
    };

    match request {
        ProtoGenerateRequest::Sglang(req) => {
            let Some(params) = req.sampling_params.as_mut() else {
                warn!("Cannot apply sampling defaults to SGLang request without sampling_params");
                return;
            };
            apply_sglang_sampling_defaults(params, defaults, mask);
        }
        ProtoGenerateRequest::Vllm(req) => {
            let Some(params) = req.sampling_params.as_mut() else {
                warn!("Cannot apply sampling defaults to vLLM request without sampling_params");
                return;
            };
            apply_vllm_sampling_defaults(params, defaults, mask);
        }
        ProtoGenerateRequest::Mlx(req) => {
            let Some(params) = req.sampling_params.as_mut() else {
                warn!("Cannot apply sampling defaults to MLX request without sampling_params");
                return;
            };
            apply_mlx_sampling_defaults(params, defaults, mask);
        }
        ProtoGenerateRequest::TokenSpeed(req) => {
            let Some(params) = req.sampling_params.as_mut() else {
                warn!(
                    "Cannot apply sampling defaults to TokenSpeed request without sampling_params"
                );
                return;
            };
            apply_tokenspeed_sampling_defaults(params, defaults, mask);
        }
        ProtoGenerateRequest::Trtllm(_) => {}
    }
}

macro_rules! apply_numeric_default {
    ($params:expr, $defaults:expr, $mask:expr, $field:ident) => {
        if $mask.$field {
            if let Some(value) = $defaults.$field {
                $params.$field = value;
            }
        }
    };
}

macro_rules! apply_unsigned_top_k_default {
    ($params:expr, $defaults:expr, $mask:expr) => {
        if $mask.top_k {
            if let Some(value) = $defaults.top_k {
                $params.top_k = value.max(0) as u32;
            }
        }
    };
}

macro_rules! optional_temperature_sampling_defaults_fn {
    ($fn_name:ident, $params_ty:path) => {
        fn $fn_name(
            params: &mut $params_ty,
            defaults: SamplingDefaults,
            mask: SamplingDefaultsMask,
        ) {
            if mask.temperature {
                if let Some(value) = defaults.temperature {
                    params.temperature = Some(value);
                }
            }
            apply_numeric_default!(params, defaults, mask, top_p);
            apply_unsigned_top_k_default!(params, defaults, mask);
            apply_numeric_default!(params, defaults, mask, min_p);
            apply_numeric_default!(params, defaults, mask, repetition_penalty);
        }
    };
}

fn apply_sglang_sampling_defaults(
    params: &mut sglang_proto::SamplingParams,
    defaults: SamplingDefaults,
    mask: SamplingDefaultsMask,
) {
    apply_numeric_default!(params, defaults, mask, temperature);
    apply_numeric_default!(params, defaults, mask, top_p);
    apply_numeric_default!(params, defaults, mask, top_k);
    apply_numeric_default!(params, defaults, mask, min_p);
    apply_numeric_default!(params, defaults, mask, repetition_penalty);
}

optional_temperature_sampling_defaults_fn!(
    apply_vllm_sampling_defaults,
    vllm_proto::SamplingParams
);
optional_temperature_sampling_defaults_fn!(apply_mlx_sampling_defaults, mlx_proto::SamplingParams);

/// TokenSpeed uses optional scalars to distinguish an explicit zero from an unset field.
fn apply_tokenspeed_sampling_defaults(
    params: &mut tokenspeed_proto::SamplingParams,
    defaults: SamplingDefaults,
    mask: SamplingDefaultsMask,
) {
    macro_rules! apply_opt {
        ($field:ident) => {
            if mask.$field {
                if let Some(value) = defaults.$field {
                    params.$field = Some(value);
                }
            }
        };
    }
    apply_opt!(temperature);
    apply_opt!(top_p);
    apply_opt!(top_k);
    apply_opt!(min_p);
    apply_opt!(repetition_penalty);
}

/// Response processing must match and trim the returned strings with `StopSequenceDecoder`.
/// Strip them on these paths and add any that the available tokenizer encodes as one
/// token to `stop_token_ids` for early stopping.
///
/// - SGLang gRPC rejects string stops with HTTP 400 under `skip_tokenizer_init=True`.
/// - Direct ZMQ sends only token IDs to vLLM EngineCore and TokenSpeed, so neither
///   can match the strings on that wire.
///
/// Leave other paths unchanged and return an empty list. vLLM gRPC detokenizes
/// server-side for stops, TRT-LLM tokenizes stop words and MLX has no string stop field.
pub(crate) fn resolve_string_stops(
    request: &mut ProtoGenerateRequest,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
    token_only_wire: bool,
) -> Vec<String> {
    match request {
        ProtoGenerateRequest::Sglang(req) => {
            if let Some(params) = req.sampling_params.as_mut() {
                let stops = std::mem::take(&mut params.stop);
                encode_single_token_stops(&stops, &mut params.stop_token_ids, tokenizer);
                return stops;
            }
        }
        ProtoGenerateRequest::Vllm(req) if token_only_wire => {
            // The ZMQ client handles EOS injection for tokenizer-less EngineCore in
            // `zmq_client::fold_tokenizer_eos_backstop`.
            if let Some(params) = req.sampling_params.as_mut() {
                let stops = std::mem::take(&mut params.stop);
                encode_single_token_stops(&stops, &mut params.stop_token_ids, tokenizer);
                return stops;
            }
        }
        ProtoGenerateRequest::TokenSpeed(req) if token_only_wire => {
            // TokenSpeed's scheduler stops at EOS itself and needs no frontend EOS IDs.
            if let Some(params) = req.sampling_params.as_mut() {
                let stops = std::mem::take(&mut params.stop);
                encode_single_token_stops(&stops, &mut params.stop_token_ids, tokenizer);
                return stops;
            }
        }
        _ => {}
    }
    Vec::new()
}

/// See `PdRendezvous::SglangBootstrap`. Sequential PD handles connector parameters
/// separately in `routers::grpc::sequential_pd`.
pub(crate) fn maybe_inject_pd_metadata(
    request: &mut ProtoGenerateRequest,
    workers: &WorkerSelection,
) {
    if let WorkerSelection::Disaggregated {
        prefill,
        runtime_type,
        ..
    } = workers
    {
        let protocol = PdProtocol::for_runtime(*runtime_type)
            .filter(|protocol| protocol.rendezvous == PdRendezvous::SglangBootstrap);
        if let Some(protocol) = protocol {
            inject_sglang_bootstrap_metadata(request, prefill, protocol.dp_placement);
        }
    }
}

fn inject_sglang_bootstrap_metadata(
    request: &mut ProtoGenerateRequest,
    prefill_worker: &Arc<dyn Worker>,
    dp_placement: DpPlacement,
) {
    let metadata = prefill_worker.metadata();
    let hostname = metadata.bootstrap_host();
    let bootstrap_port = metadata.bootstrap_port().unwrap_or(DEFAULT_BOOTSTRAP_PORT);
    // This wire's room is an `int32`: minted under that bound, the cast is exact.
    let room_id = mint_room(dp_placement, prefill_worker, i64::from(i32::MAX)) as i32;

    let disagg_params = DisaggregatedParams {
        bootstrap_host: hostname.to_string(),
        bootstrap_port: bootstrap_port as i32,
        bootstrap_room: room_id,
    };

    // The reported runtime can disagree with the proto. Avoid the panicking accessor.
    let ProtoGenerateRequest::Sglang(sglang_request) = request else {
        warn!("PD bootstrap metadata requested for a non-SGLang request; skipping injection");
        return;
    };
    sglang_request.disaggregated_params = Some(disagg_params);

    debug!(
        "Injected bootstrap metadata: host={}, port={}, room={}",
        hostname, bootstrap_port, room_id
    );
}

/// For `KvBootstrapRoom`, mint one room per request before `execute_parallel_pd` clones it.
/// Both sides need the same parameters. Decode finds the KV source by room on prefill's
/// Mooncake bootstrap server, independently of EPD's per-item encode rooms.
pub(crate) fn maybe_inject_pd_rendezvous(
    request: &mut ProtoGenerateRequest,
    workers: &WorkerSelection,
) {
    let (prefill, runtime_type) = match workers {
        WorkerSelection::Disaggregated {
            prefill,
            runtime_type,
            ..
        } => (prefill, runtime_type),
        WorkerSelection::Single { .. } => return,
    };
    let Some(protocol) = PdProtocol::for_runtime(*runtime_type) else {
        return;
    };
    if protocol.rendezvous == PdRendezvous::KvBootstrapRoom {
        inject_kv_bootstrap_room(request, prefill, protocol.dp_placement);
    }
}

fn builder_client<'a>(
    clients: Option<&'a ClientSelection>,
    function: &'static str,
) -> Result<&'a BackendClient, Response> {
    stage_output(clients, function).map(ClientSelection::builder)
}

/// With no media intermediate, return `None`. Otherwise take it for prefill serialization
/// once the worker is known. Resolve the builder here so the caller needn't borrow clients
/// across this call. Preserve media errors and reserve in-flight capacity for inline bytes.
pub(crate) async fn assemble_prompt_media(
    ctx: &mut RequestContext,
    function: &'static str,
) -> Result<Option<MultimodalData>, Response> {
    let Some(intermediate) = ctx.state.multimodal_intermediate.take() else {
        return Ok(None);
    };
    let builder = builder_client(ctx.state.clients.as_ref(), function)?;
    // Only rendezvous drops pixels here. The push encoder needs them in the built prompt.
    let assembled = if matches!(
        ctx.state.encode_outputs,
        Some(EncodeOutputs::Rendezvous { .. })
    ) {
        assemble_multimodal_data_after_encode(intermediate, builder, ctx.state.workers.as_ref())
            .await
    } else {
        assemble_multimodal_data(intermediate, builder, ctx.state.workers.as_ref()).await
    };
    let data = assembled.map_err(|e| {
        error!(function = function, error = %e, "Failed to assemble multimodal request");
        assembly_error_response(&e)
    })?;
    ctx.state.multimodal_inflight = reserve_multimodal_inflight(
        ctx.components
            .multimodal
            .as_ref()
            .and_then(|multimodal| multimodal.inflight.as_deref()),
        data.inline_bytes(),
    )
    .await?;
    Ok(Some(data))
}

/// Resolve Symphony's `Format::engine_stops` before finalization. Prefer the worker
/// tokenizer's single-token ID. If unavailable, fall back to the format's ID only when
/// the model marks the table via its cards or registry name (`marked_by_the_model`).
/// Skip that fallback for a table chosen by parser labels or flags alone because the ID
/// may mean another token. `ignore_eos` skips all table stops to let generation continue.
pub(crate) fn table_stop_ids(
    ctx: &RequestContext,
    stops: &[(String, u32)],
    marked_by_the_model: bool,
    ignore_eos: bool,
) -> Vec<u32> {
    let mut ids = Vec::new();
    if ignore_eos {
        return ids;
    }
    for (text, own_id) in stops {
        let mut held = Vec::new();
        encode_single_token_stops(
            std::slice::from_ref(text),
            &mut held,
            ctx.tokenizer_arc().as_ref(),
        );
        let id = match held.first() {
            Some(id) => *id,
            None if marked_by_the_model => *own_id,
            None => continue,
        };
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Finalize stops before planning. Leave the dispatch plan in `encode_outputs` when
/// moving per-item encode rooms. Attach KV rendezvous data where required and media
/// references for worker-side processing before PD clones the request for both sides.
/// Worker selection may already have assembled the references.
pub(crate) fn finish_generate_request(
    ctx: &mut RequestContext,
    proto_request: &mut ProtoGenerateRequest,
    inject_pd_metadata: bool,
    function: &'static str,
) -> Result<(), Response> {
    let builder = builder_client(ctx.state.clients.as_ref(), function)?;
    // A stop ID derived from a string would also fire inside a thought.
    if ctx.state.response.stop_rest.is_some() {
        proto_request.take_stop_strings();
    }
    ctx.state.response.router_stop_obligations =
        builder.finalize_generate_request(proto_request, ctx.tokenizer_arc().as_ref());

    if inject_pd_metadata {
        if let Some(workers) = ctx.state.workers.as_ref() {
            maybe_inject_pd_metadata(proto_request, workers);
        }
    }

    if let Some(EncodeOutputs::Rendezvous { bootstrap_info, .. }) =
        ctx.state.encode_outputs.as_mut()
    {
        proto_request.set_encode_bootstrap_info(std::mem::take(bootstrap_info));
    }

    if let Some(workers) = ctx.state.workers.as_ref() {
        maybe_inject_pd_rendezvous(proto_request, workers);
    }

    if let Some(plan) = ctx.state.multimodal_refs.take() {
        let assembled = ctx.state.assembled_media_refs.take();
        if builder.is_zmq() {
            return Err(error::bad_request(
                "multimodal_not_supported",
                "media references require a supported gRPC worker",
            ));
        }
        // `PreparedInput` sends images and per-item OpenAI `detail` to encode and clears
        // `mm_inputs` on both PD sides. Bypass `vllm::MediaRefs` to avoid rejecting those hints.
        if !matches!(
            ctx.state.encode_outputs,
            Some(EncodeOutputs::PreparedInput(_))
        ) {
            let refs = match assembled {
                Some(refs) => refs,
                None => assemble_media_refs(&plan)
                    .map_err(|e| error::bad_request(e.code(), e.to_string()))?,
            };
            proto_request
                .set_media_refs(refs)
                .map_err(|e| error::bad_request("multimodal_not_supported", e))?;
        }
        ctx.state.media_refs_forwarded = true;
    }
    Ok(())
}

/// For prefill KV or encode embeddings, prefer registered host and port independently,
/// then handshake values, then the default port. A direct-ZMQ URL names the gateway's
/// bind address, so it cannot identify the engine host.
pub(crate) fn bootstrap_rendezvous<'a>(
    registered_host: &'a str,
    registered_port: Option<u16>,
    declared: Option<(&'a str, u16)>,
) -> (&'a str, u16) {
    let host = match registered_host {
        "" => declared.map_or("", |(host, _)| host),
        host => host,
    };
    let port = registered_port
        .or_else(|| declared.map(|(_, port)| port))
        .unwrap_or(DEFAULT_BOOTSTRAP_PORT);
    (host, port)
}

fn inject_kv_bootstrap_room(
    request: &mut ProtoGenerateRequest,
    prefill_worker: &Arc<dyn Worker>,
    dp_placement: DpPlacement,
) {
    let metadata = prefill_worker.metadata();
    let backend = connected_backend_client(prefill_worker.as_ref());
    let (hostname, bootstrap_port) = bootstrap_rendezvous(
        metadata.bootstrap_host(),
        metadata.bootstrap_port(),
        backend
            .as_deref()
            .and_then(BackendClient::declared_bootstrap),
    );
    // Use 63 bits to limit collisions without deduplication. With `RoomResidue` under
    // `round_robin`, decode follows the prefill residue so prefix reuse can reduce KV transfer.
    let room_id = mint_room(dp_placement, prefill_worker, i64::MAX);

    request.set_kv_bootstrap_info(hostname.to_string(), bootstrap_port as i32, room_id);

    debug!(
        "Injected PD rendezvous: host={}, port={}, room={}",
        hostname, bootstrap_port, room_id
    );
}

/// Draw in `0..bound`. For `RoomResidue` with a valid rank and `1 < dp_size < bound`,
/// ensure `room % dp_size` equals the selected rank. The engine uses this for placement,
/// so do not shard on the low bits. Other cases, including oversized groups, draw freely.
pub(super) fn mint_room(dp_placement: DpPlacement, worker: &Arc<dyn Worker>, bound: i64) -> i64 {
    match (dp_placement, worker.dp_rank(), worker.dp_size()) {
        (DpPlacement::RoomResidue, Some(rank), Some(dp))
            if dp > 1 && rank < dp && i64::try_from(dp).is_ok_and(|dp| dp < bound) =>
        {
            // `rank < dp < bound` makes both casts exact and the draw range nonempty.
            let dp = dp as i64;
            let base = rand::rng().random_range(0..bound - dp);
            base - (base % dp) + rank as i64
        }
        _ => rand::rng().random_range(0..bound),
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/helpers/tests/mod.rs"]
mod tests;
