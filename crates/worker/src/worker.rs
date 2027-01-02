//! Canonical worker types and identity.
//!
//! This module defines the single source of truth for worker identity, type
//! enums, and core configuration. These types are shared across API
//! request/response boundaries and internal runtime state.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, LazyLock},
    time::Duration,
};

#[cfg(feature = "axum")]
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use bitflags::bitflags;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
#[cfg(feature = "axum")]
use serde_json::json;

use super::{
    identity::endpoint::Endpoint,
    model_card::ModelCard,
    settings::{
        DEFAULT_DRAIN_SETTLE_SECS, DEFAULT_HEALTH_CHECK_INTERVAL_SECS,
        DEFAULT_HEALTH_CHECK_TIMEOUT_SECS, DEFAULT_HEALTH_FAILURE_THRESHOLD,
        DEFAULT_HEALTH_SUCCESS_THRESHOLD,
    },
    value_bounds,
};

pub const DEFAULT_WORKER_PRIORITY: u32 = 50;
pub const DEFAULT_WORKER_COST: f32 = 1.0;

/// Worker type classification.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum WorkerType {
    /// Regular worker for standard routing.
    #[default]
    Regular,
    /// Prefill worker for PD disaggregated mode.
    Prefill,
    /// Decode worker for PD disaggregated mode.
    Decode,
    /// Encode worker for EPD disaggregated mode: runs the vision tower and
    /// ships image embeddings to a prefill worker over Mooncake.
    Encode,
}

impl WorkerType {
    /// Static string form, identical to `Display`. For hot-path metric labels
    /// that must avoid per-call allocation/interning.
    pub const fn as_str(self) -> &'static str {
        match self {
            WorkerType::Regular => "regular",
            WorkerType::Prefill => "prefill",
            WorkerType::Decode => "decode",
            WorkerType::Encode => "encode",
        }
    }
}

impl std::fmt::Display for WorkerType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for WorkerType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("regular") {
            Ok(WorkerType::Regular)
        } else if s.eq_ignore_ascii_case("prefill") {
            Ok(WorkerType::Prefill)
        } else if s.eq_ignore_ascii_case("decode") {
            Ok(WorkerType::Decode)
        } else if s.eq_ignore_ascii_case("encode") {
            Ok(WorkerType::Encode)
        } else {
            Err(format!("Unknown worker type: {s}"))
        }
    }
}

/// Connection mode for worker communication.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ConnectionMode {
    /// HTTP/REST connection.
    #[default]
    Http,
    /// gRPC connection.
    Grpc,
    /// Direct ZMQ connection to an engine core (bypasses the gRPC Python
    /// servicer). Speaks the engine's native ZMQ wire: over `ipc://` sockets
    /// to a same-host engine, over `tcp://` to engines on other hosts.
    Zmq,
}

impl ConnectionMode {
    /// Classify a worker URL by its scheme — the single source of truth for
    /// scheme → connection mode. Returns `None` for a bare `host:port` (no
    /// scheme) or an unrecognized scheme, leaving the default to the caller
    /// (some probe both protocols; some default to HTTP).
    pub fn from_url(url: &str) -> Option<Self> {
        if url.starts_with("ipc://") || url.starts_with("tcp://") {
            Some(ConnectionMode::Zmq)
        } else if url.starts_with("grpc://") || url.starts_with("grpcs://") {
            Some(ConnectionMode::Grpc)
        } else if url.starts_with("http://") || url.starts_with("https://") {
            Some(ConnectionMode::Http)
        } else {
            None
        }
    }

    /// Whether the gateway speaks the engine's wire protocol directly for this
    /// mode. gRPC and direct-ZMQ are distinct transports that both ride the
    /// gRPC-router pipeline (differing only in the client behind it); HTTP is
    /// proxied and has its own router. Callers use this to treat gRPC and ZMQ
    /// workers uniformly.
    pub fn uses_grpc_pipeline(self) -> bool {
        matches!(self, ConnectionMode::Grpc | ConnectionMode::Zmq)
    }

    /// Static string form, identical to `Display`. For hot-path metric labels
    /// that must avoid per-call allocation/interning.
    pub const fn as_str(self) -> &'static str {
        match self {
            ConnectionMode::Http => "http",
            ConnectionMode::Grpc => "grpc",
            ConnectionMode::Zmq => "zmq",
        }
    }
}

impl std::fmt::Display for ConnectionMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Worker lifecycle status, modeled after Kubernetes pod conditions.
///
/// Separates "starting up" from "can serve traffic" from "broken" to prevent
/// premature removal of workers that haven't been locally verified.
///
/// Uses `#[repr(u8)]` with explicit discriminants so atomic storage
/// (one byte) and wire compatibility do not depend on enum ordering.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum WorkerStatus {
    /// Just registered, not yet proven healthy locally.
    /// Not routable. Health checker probes until first success.
    #[default]
    Pending = 0,

    /// Locally verified and passing health checks. Routable.
    Ready = 1,

    /// Was Ready, now failing readiness checks. Not routable.
    /// NOT removed — may recover. Health checker continues probing.
    NotReady = 2,

    /// Sustained liveness failure. Will be removed if `--remove-unhealthy-workers`.
    Failed = 3,

    /// Marked for removal (e.g. K8s pod has `deletionTimestamp`). Excluded
    /// from selection so no new traffic is routed, but kept in the registry
    /// so in-flight requests can complete before the worker is removed.
    Draining = 4,
}

impl WorkerStatus {
    /// Try to convert a `u8` discriminant to a `WorkerStatus`.
    /// Returns `None` for unrecognized values.
    pub fn try_from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Pending),
            1 => Some(Self::Ready),
            2 => Some(Self::NotReady),
            3 => Some(Self::Failed),
            4 => Some(Self::Draining),
            _ => None,
        }
    }

    /// Convert a `u8` discriminant to a `WorkerStatus`, falling back to
    /// `Pending` for unrecognized values (with a debug assertion).
    pub fn from_u8(value: u8) -> Self {
        let maybe = Self::try_from_u8(value);
        debug_assert!(
            maybe.is_some(),
            "invalid WorkerStatus discriminant: {value}"
        );
        maybe.unwrap_or(Self::Pending)
    }

    /// Returns `true` if the worker is routable (only `Ready`).
    pub fn is_routable(self) -> bool {
        matches!(self, Self::Ready)
    }
}

impl std::fmt::Display for WorkerStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkerStatus::Pending => write!(f, "pending"),
            WorkerStatus::Ready => write!(f, "ready"),
            WorkerStatus::NotReady => write!(f, "not_ready"),
            WorkerStatus::Failed => write!(f, "failed"),
            WorkerStatus::Draining => write!(f, "draining"),
        }
    }
}

/// Composite key identifying a group of workers with the same characteristics.
///
/// Groups workers by `(model_id, worker_type, connection_mode)` — the natural
/// partitioning used for metrics, load monitoring, and policy management.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorkerGroupKey {
    pub model_id: String,
    pub worker_type: WorkerType,
    pub connection_mode: ConnectionMode,
}

impl std::fmt::Display for WorkerGroupKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}:{}",
            self.model_id, self.worker_type, self.connection_mode
        )
    }
}

/// Runtime implementation type for workers.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum RuntimeType {
    /// No runtime type specified — the backend will be auto-detected.
    #[default]
    Unspecified,
    /// SGLang runtime.
    Sglang,
    /// vLLM runtime.
    Vllm,
    /// TensorRT-LLM runtime.
    Trtllm,
    /// MLX runtime (Apple Silicon).
    Mlx,
    /// TokenSpeed runtime.
    TokenSpeed,
    /// Generic OpenAI-compatible HTTP backend whose engine could not be
    /// identified (e.g. a nested SMG gateway fronting the real engine).
    /// Routed as plain OpenAI HTTP; no engine-specific features are assumed.
    Generic,
    /// External OpenAI-compatible API (not local inference).
    External,
}

impl RuntimeType {
    /// Returns `true` when the caller supplied an explicit runtime type.
    pub fn is_specified(self) -> bool {
        !matches!(self, RuntimeType::Unspecified)
    }

    /// Static string form, identical to `Display`. For hot-path metric labels
    /// that must avoid per-call allocation/interning.
    pub fn as_str(self) -> &'static str {
        match self {
            RuntimeType::Unspecified => "unspecified",
            RuntimeType::Sglang => "sglang",
            RuntimeType::Vllm => "vllm",
            RuntimeType::Trtllm => "trtllm",
            RuntimeType::Mlx => "mlx",
            RuntimeType::TokenSpeed => "tokenspeed",
            RuntimeType::Generic => "generic",
            RuntimeType::External => "external",
        }
    }
}

impl std::fmt::Display for RuntimeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for RuntimeType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("unspecified") {
            Ok(RuntimeType::Unspecified)
        } else if s.eq_ignore_ascii_case("sglang") {
            Ok(RuntimeType::Sglang)
        } else if s.eq_ignore_ascii_case("vllm") {
            Ok(RuntimeType::Vllm)
        } else if s.eq_ignore_ascii_case("trtllm") || s.eq_ignore_ascii_case("tensorrt-llm") {
            Ok(RuntimeType::Trtllm)
        } else if s.eq_ignore_ascii_case("mlx") {
            Ok(RuntimeType::Mlx)
        } else if s.eq_ignore_ascii_case("tokenspeed") {
            Ok(RuntimeType::TokenSpeed)
        } else if s.eq_ignore_ascii_case("generic") {
            Ok(RuntimeType::Generic)
        } else if s.eq_ignore_ascii_case("external") {
            Ok(RuntimeType::External)
        } else {
            Err(format!("Unknown runtime type: {s}"))
        }
    }
}

/// Provider type for external API transformations.
///
/// Different providers have different API formats and requirements.
/// `None` (when used as `Option<ProviderType>`) means native/passthrough —
/// no transformation needed (local engine backends).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ProviderType {
    /// OpenAI API — strip the engine-specific fields.
    #[serde(alias = "openai")]
    OpenAI,
    /// xAI/Grok — special handling for input items.
    #[serde(alias = "xai", alias = "grok")]
    #[expect(
        clippy::upper_case_acronyms,
        reason = "xAI is a proper company name; XAI matches industry convention and existing serde aliases"
    )]
    XAI,
    /// Anthropic Claude — different API format.
    #[serde(alias = "anthropic", alias = "claude")]
    Anthropic,
    /// Google Gemini — special logprobs handling.
    #[serde(alias = "gemini", alias = "google")]
    Gemini,
    /// Custom provider with string identifier.
    #[serde(untagged)]
    Custom(String),
}

impl ProviderType {
    /// Get provider name as string.
    pub fn as_str(&self) -> &str {
        match self {
            Self::OpenAI => "openai",
            Self::XAI => "xai",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::Custom(s) => s.as_str(),
        }
    }

    /// Detect provider from URL host.
    /// Returns `None` for URLs that don't match known providers or can't be parsed.
    pub fn from_url(url: &str) -> Option<Self> {
        let host = url::Url::parse(url).ok()?.host_str()?.to_lowercase();

        if host_matches_domain(&host, "openai.com") {
            Some(Self::OpenAI)
        } else if host_matches_domain(&host, "x.ai") {
            Some(Self::XAI)
        } else if host_matches_domain(&host, "anthropic.com") {
            Some(Self::Anthropic)
        } else if host_matches_domain(&host, "googleapis.com") {
            Some(Self::Gemini)
        } else {
            None
        }
    }

    /// Environment variable name for per-provider admin API key (model discovery).
    /// Returns `None` for `Custom` providers since there's no known env var.
    pub fn admin_key_env_var(&self) -> Option<&'static str> {
        match self {
            Self::OpenAI => Some("OPENAI_ADMIN_KEY"),
            Self::XAI => Some("XAI_ADMIN_KEY"),
            Self::Anthropic => Some("ANTHROPIC_ADMIN_KEY"),
            Self::Gemini => Some("GEMINI_ADMIN_KEY"),
            Self::Custom(_) => None,
        }
    }

    /// Whether this provider uses `x-api-key` header instead of `Authorization: Bearer`.
    pub fn uses_x_api_key(&self) -> bool {
        matches!(self, Self::Anthropic)
    }

    /// Detect provider from model name (heuristic fallback).
    /// Returns `None` for models that don't match known external providers.
    pub fn from_model_name(model: &str) -> Option<Self> {
        let model_lower = model.to_lowercase();
        if model_lower.starts_with("grok") {
            Some(Self::XAI)
        } else if model_lower.starts_with("gemini") {
            Some(Self::Gemini)
        } else if model_lower.starts_with("claude") {
            Some(Self::Anthropic)
        } else if (model_lower.starts_with("gpt") && !is_gpt_oss_model(&model_lower))
            || model_lower.starts_with("o1")
            || model_lower.starts_with("o3")
        {
            Some(Self::OpenAI)
        } else {
            None
        }
    }
}

fn host_matches_domain(host: &str, domain: &str) -> bool {
    let h = host.strip_suffix('.').unwrap_or(host);
    let p = h.strip_suffix(domain);
    h == domain || p.is_some_and(|p| p.len() > 1 && p.ends_with('.'))
}

/// True when any `/` or `:` segment starts with `gpt-oss` at a token boundary.
pub fn is_gpt_oss_model(model: &str) -> bool {
    model.split(['/', ':']).any(|s| {
        let b = s.as_bytes();
        b.len() >= 7
            && b[..7].eq_ignore_ascii_case(b"gpt-oss")
            && matches!(b.get(7), None | Some(b'-' | b'_' | b'.' | b'0'..=b'9'))
    })
}

impl std::fmt::Display for ProviderType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

fn default_priority() -> u32 {
    DEFAULT_WORKER_PRIORITY
}

fn default_cost() -> f32 {
    DEFAULT_WORKER_COST
}

fn default_health_check_timeout() -> u64 {
    DEFAULT_HEALTH_CHECK_TIMEOUT_SECS
}

fn default_health_check_interval() -> u64 {
    DEFAULT_HEALTH_CHECK_INTERVAL_SECS
}

fn default_health_success_threshold() -> u32 {
    DEFAULT_HEALTH_SUCCESS_THRESHOLD
}

fn default_health_failure_threshold() -> u32 {
    DEFAULT_HEALTH_FAILURE_THRESHOLD
}

fn default_max_connection_attempts() -> u32 {
    20
}

fn default_drain_settle_secs() -> u64 {
    DEFAULT_DRAIN_SETTLE_SECS
}

/// Health check configuration shared across protocol and runtime layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HealthCheckConfig {
    /// Health check timeout in seconds (default: 5).
    #[serde(default = "default_health_check_timeout")]
    pub timeout_secs: u64,

    /// Health check interval in seconds (default: 60).
    #[serde(default = "default_health_check_interval")]
    pub check_interval_secs: u64,

    /// Consecutive passing health checks a NotReady or Failed worker needs to return to Ready (default: 2).
    #[serde(default = "default_health_success_threshold")]
    pub success_threshold: u32,

    /// Number of failed health checks before marking worker as unhealthy (default: 3).
    #[serde(default = "default_health_failure_threshold")]
    pub failure_threshold: u32,

    /// Disable periodic health checks for this worker (default: false).
    #[serde(default)]
    pub disable_health_check: bool,

    /// Seconds to keep a worker in `Draining` after `RemoveWorker` is
    /// submitted before the registry entry is actually removed. Lets
    /// in-flight requests complete naturally (default: 5). Set to `0`
    /// to skip draining and remove immediately.
    #[serde(default = "default_drain_settle_secs")]
    pub drain_settle_secs: u64,
}

impl HealthCheckConfig {
    /// Default health check settings shared by the gateway and Grand Central.
    pub const DEFAULT: Self = Self {
        timeout_secs: DEFAULT_HEALTH_CHECK_TIMEOUT_SECS,
        check_interval_secs: DEFAULT_HEALTH_CHECK_INTERVAL_SECS,
        success_threshold: DEFAULT_HEALTH_SUCCESS_THRESHOLD,
        failure_threshold: DEFAULT_HEALTH_FAILURE_THRESHOLD,
        disable_health_check: false,
        drain_settle_secs: DEFAULT_DRAIN_SETTLE_SECS,
    };
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Models configuration for a worker.
///
/// Encodes the three real cases instead of relying on `Vec` semantics:
/// - `Wildcard` — accepts any model (empty models list on the wire)
/// - `Single` — serves exactly one model
/// - `Multi` — serves multiple distinct models (len >= 2)
#[derive(Debug, Clone, Default)]
pub enum WorkerModels {
    /// Worker accepts any model (e.g., external API without discovery).
    #[default]
    Wildcard,
    /// Worker serves exactly one model (most common for local inference).
    Single(Box<ModelCard>),
    /// Worker serves multiple distinct models (len >= 2).
    Multi(Vec<ModelCard>),
}

#[cfg(test)]
thread_local! {
    pub(crate) static WORKER_MODELS_FIND_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl WorkerModels {
    /// Returns `true` if this is a wildcard (accepts any model).
    pub fn is_wildcard(&self) -> bool {
        matches!(self, Self::Wildcard)
    }

    /// Returns the primary model: `Single` → `Some`, `Multi` → first, `Wildcard` → `None`.
    pub fn primary(&self) -> Option<&ModelCard> {
        match self {
            Self::Wildcard => None,
            Self::Single(card) => Some(card.as_ref()),
            Self::Multi(cards) => cards.first(),
        }
    }

    /// Returns all models as a slice (empty for `Wildcard`).
    pub fn all(&self) -> &[ModelCard] {
        match self {
            Self::Wildcard => &[],
            Self::Single(card) => std::slice::from_ref(card.as_ref()),
            Self::Multi(cards) => cards,
        }
    }

    /// Find a model by ID, preferring an exact canonical ID match over aliases.
    pub fn find(&self, id: &str) -> Option<&ModelCard> {
        match self {
            Self::Wildcard => None,
            Self::Single(card) => card.matches(id).then_some(card.as_ref()),
            Self::Multi(cards) => {
                let mut alias_match = None;
                for card in cards {
                    #[cfg(test)]
                    WORKER_MODELS_FIND_SCANS.with(|c| c.set(c.get() + 1));
                    if card.id == id {
                        return Some(card);
                    }
                    if alias_match.is_none() && card.aliases.iter().any(|a| a == id) {
                        alias_match = Some(card);
                    }
                }
                alias_match
            }
        }
    }

    /// Returns `true` if the worker supports the given model ID.
    /// Wildcard workers always return `true`.
    pub fn supports(&self, id: &str) -> bool {
        match self {
            Self::Wildcard => true,
            _ => self.find(id).is_some(),
        }
    }

    /// Iterate over all models. Empty iterator for `Wildcard`.
    pub fn iter(&self) -> impl Iterator<Item = &ModelCard> {
        self.all().iter()
    }
}

impl From<Vec<ModelCard>> for WorkerModels {
    fn from(models: Vec<ModelCard>) -> Self {
        match models.len() {
            0 => Self::Wildcard,
            1 => {
                let Some(model) = models.into_iter().next() else {
                    return Self::Wildcard;
                };
                Self::Single(Box::new(model))
            }
            _ => Self::Multi(models),
        }
    }
}

/// Serialize as `Vec<ModelCard>` for wire compatibility.
impl Serialize for WorkerModels {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.all().serialize(serializer)
    }
}

/// Deserialize from `Vec<ModelCard>` for wire compatibility.
impl<'de> Deserialize<'de> for WorkerModels {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let models = Vec::<ModelCard>::deserialize(deserializer)?;
        Ok(Self::from(models))
    }
}

/// JsonSchema: wire format is `Vec<ModelCard>`.
impl JsonSchema for WorkerModels {
    fn schema_name() -> Cow<'static, str> {
        "WorkerModels".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        Vec::<ModelCard>::json_schema(generator)
    }
}

/// When the gateway hands a worker's engine a grammar: only when the request
/// asks for one (a forced tool choice, a strict tool the model may call, or a
/// JSON response format), which every worker does unless told otherwise, or on
/// every turn, for a model trained to be read through one. Set on the worker
/// spec, as the `constrained_decoding` worker label, or reported by the engine's
/// servicer in server info; the spec wins over the labels, and a configured
/// label over a discovered one ([`ConstrainedDecoding::of`]).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ConstrainedDecoding {
    /// A grammar only when the request asks for one.
    #[default]
    Requested,
    /// A grammar on every turn.
    Always,
}

impl ConstrainedDecoding {
    /// The worker label that carries the policy when it is not on the spec.
    pub const LABEL: &'static str = "constrained_decoding";
    /// The label's value for [`Self::Requested`].
    pub const REQUESTED: &'static str = "requested";
    /// The label's value for [`Self::Always`].
    pub const ALWAYS: &'static str = "always";

    /// The policy a label value names, or why it names none.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim() {
            Self::REQUESTED => Ok(Self::Requested),
            Self::ALWAYS => Ok(Self::Always),
            other => Err(format!(
                "constrained_decoding must be '{}' or '{}', not '{other}'",
                Self::REQUESTED,
                Self::ALWAYS
            )),
        }
    }

    /// The policy a worker's `constrained_decoding` label names; anything
    /// else, the label's absence included, is [`Self::Requested`].
    pub fn from_label(value: Option<&str>) -> Self {
        value
            .and_then(|value| Self::parse(value).ok())
            .unwrap_or_default()
    }

    /// The label value for the policy.
    pub fn as_label(self) -> &'static str {
        match self {
            Self::Requested => Self::REQUESTED,
            Self::Always => Self::ALWAYS,
        }
    }

    /// A worker's policy: the spec's when set, else its label's.
    pub fn of(spec: &WorkerSpec) -> Self {
        spec.constrained_decoding
            .unwrap_or_else(|| Self::from_label(spec.labels.get(Self::LABEL).map(String::as_str)))
    }
}

/// The vocabulary of structural-tag nodes a worker's grammar compiler
/// takes, from its `structural_tag_vocabulary` label: the current one unless
/// the label says `older`, for an xgrammar before 0.1.34 (0.1.33 added
/// `optional`, `plus`, `star` and `token`; 0.1.34 allows an unlimited element
/// before a sequence's end). Tags go to such a worker spelled without
/// `optional`, `plus`, `star` or words after an unlimited element (a `token`
/// node stays as derived); a worker without the label gets the tag as built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TagVocabulary {
    /// Every node the tables use.
    #[default]
    Current,
    /// Without `optional`, `plus`, `star` or words after an unlimited element;
    /// a `token` node stays as derived.
    Older,
}

impl TagVocabulary {
    /// The worker label that carries it.
    pub const LABEL: &'static str = "structural_tag_vocabulary";
    /// The label's value for [`Self::Current`], from an engine known to compile a strict tool's tag
    /// under `auto`. It names the first xgrammar release that does; later ones report it too.
    pub const XGRAMMAR_0_2_7: &'static str = "xgrammar-0.2.7";
    /// The label's value for [`Self::Older`].
    pub const OLDER: &'static str = "older";

    /// The vocabulary a worker's `structural_tag_vocabulary` label names;
    /// anything else, the label's absence included, is [`Self::Current`].
    pub fn from_label(value: Option<&str>) -> Self {
        match value {
            Some(Self::OLDER) => Self::Older,
            _ => Self::Current,
        }
    }
}

/// Where the engine that runs a forced call's grammar starts applying it on a
/// prompt that ends inside the model's thinking block, as its worker
/// advertises it (the `constrained_decoding_start` label).
///
/// An engine's own server picks the grammar's shape from this: it sends
/// xgrammar's reasoning-aware tags (the thought, its close, then the calls)
/// when it runs no reasoning parser and the bare calls when it does, because
/// its grammar backend then waits for the thought's end; an engine with a
/// reasoning parser set (and `enable_in_reasoning` off) waits the same way.
/// The gateway reads the same fact from the worker and shapes the calls'
/// prefix accordingly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrammarStart {
    /// The worker does not say (an older servicer, an engine without the
    /// label): free text with nothing owed at its end precedes the calls,
    /// which fits an engine of either kind.
    #[default]
    Unknown,
    /// The engine applies the grammar only once its reasoning parser has
    /// seen the model's own `</think>`: nothing precedes the calls, so the
    /// call is forced right at that gate, as the engine's own server does.
    AfterReasoning,
    /// The engine applies the grammar from the first generated token: the
    /// thought, its close and then the calls, so the call is not forced into
    /// the thought.
    FirstToken,
}

impl GrammarStart {
    /// The worker label that carries it.
    pub const LABEL: &'static str = "constrained_decoding_start";
    /// The label's value for [`Self::AfterReasoning`].
    pub const AFTER_REASONING: &'static str = "after_reasoning";
    /// The label's value for [`Self::FirstToken`].
    pub const FIRST_TOKEN: &'static str = "first_token";

    /// The start a worker's `constrained_decoding_start` label names; anything
    /// else, the label's absence included, is [`Self::Unknown`].
    pub fn from_label(value: Option<&str>) -> Self {
        match value {
            Some(Self::AFTER_REASONING) => Self::AfterReasoning,
            Some(Self::FIRST_TOKEN) => Self::FirstToken,
            _ => Self::Unknown,
        }
    }
}

const REDACTED_API_KEY: &str = "<redacted>";

/// Core worker identity and configuration.
///
/// The single canonical representation of "what is a worker". Used as the
/// shared sub-struct across API requests, API responses, and internal runtime
/// state via `#[serde(flatten)]`.
///
/// Fields use `#[serde(default)]` so the same struct works for both input
/// (partial config from user) and output (fully resolved state).
#[serde_with::skip_serializing_none]
#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerSpec {
    /// Worker URL.
    pub url: String,

    /// Models this worker can serve.
    #[serde(default, skip_serializing_if = "WorkerModels::is_wildcard")]
    pub models: WorkerModels,

    /// Worker type: regular, prefill, or decode.
    #[serde(default)]
    pub worker_type: WorkerType,

    /// Connection mode: http or grpc.
    #[serde(default)]
    pub connection_mode: ConnectionMode,

    /// Runtime type: sglang, vllm, trtllm, or external.
    #[serde(default, alias = "runtime")]
    pub runtime_type: RuntimeType,

    /// External provider for API transformations.
    /// `None` means native/passthrough.
    pub provider: Option<ProviderType>,

    /// Additional labels/tags.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub labels: HashMap<String, String>,

    /// Worker priority (higher = preferred).
    #[serde(default = "default_priority")]
    pub priority: u32,

    /// Worker cost factor (baseline = 1.0).
    #[serde(default = "default_cost")]
    pub cost: f32,

    /// Worker API key. Accepted on input, never included in responses.
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,

    /// Bootstrap port for prefill workers in PD disaggregated mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_port: Option<u16>,

    /// Bootstrap hostname (derived from URL at construction time).
    #[serde(default, skip)]
    pub bootstrap_host: String,

    /// Base URL without DP rank suffix (for DP-aware workers).
    /// When set, `url` contains the rank-suffixed form (`{base}@{rank}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_base_url: Option<String>,

    /// Data-parallel rank (None = not DP-aware).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_rank: Option<usize>,

    /// Total data-parallel group size (None = not DP-aware).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_size: Option<usize>,

    /// KV connector type (e.g. "MooncakeConnector", "NixlConnector").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_connector: Option<String>,

    /// KV role (e.g. "kv_producer", "kv_consumer", "kv_both").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_role: Option<String>,

    /// KV transfer engine id (the engine's `kv_transfer_config.engine_id`; Mooncake PD).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_engine_id: Option<String>,

    /// KV cache block size (tokens per block) for event-driven routing.
    /// When set, overrides the router-level default for this worker's model.
    /// Typically matches the backend engine's page size (e.g. 16 for one of the engines).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_block_size: Option<usize>,
    /// Explicit PD pairing protocol. A prefill and a decode with this set
    /// pair only when the values are equal, and nothing derived about their
    /// transport, engine version or KV layout is compared. The same value
    /// can arrive as a `pairing_protocol` worker label, or from the engine
    /// itself: the gRPC servicers report their `SMG_PAIRING_PROTOCOL`
    /// environment in server info, so a deployment can inject it into the
    /// engine container. Absent everywhere: the router derives the pairing
    /// descriptor from the worker's discovered labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_protocol: Option<String>,
    /// When the gateway hands this worker's engine a grammar: `always` for a
    /// model read through one on every turn, `requested` (the default) for a
    /// grammar only when the request asks. The same value can arrive as a
    /// `constrained_decoding` worker label or from the engine's servicer in
    /// server info; this field wins ([`ConstrainedDecoding::of`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constrained_decoding: Option<ConstrainedDecoding>,

    /// Per-worker health check overrides (partial — only `Some` fields override router defaults).
    #[serde(default, skip_serializing_if = "HealthCheckUpdate::is_empty")]
    pub health: HealthCheckUpdate,

    /// Per-worker HTTP connection pool overrides.
    #[serde(default, skip_serializing_if = "HttpPoolConfig::is_empty")]
    pub http_pool: HttpPoolConfig,

    /// Per-worker resilience overrides (retry + circuit breaker).
    #[serde(default, skip_serializing_if = "ResilienceUpdate::is_empty")]
    pub resilience: ResilienceUpdate,

    /// Maximum connection attempts during worker registration (default: 20).
    #[serde(default = "default_max_connection_attempts")]
    pub max_connection_attempts: u32,

    /// Per-worker load monitor interval override (seconds).
    /// When set, workers in the same group use this interval for load polling.
    /// Falls back to the router's interval: `load_monitor_interval_ms` of the
    /// router config where it is set, else its `load_monitor_interval_secs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_monitor_interval_secs: Option<u64>,

    /// Per-worker multimodal tensor transport override (`inline` | `shm` | `auto` | `rdma`).
    /// Overrides the router-level `multimodal_tensor_transport` for this worker
    /// (e.g. force `shm` for a co-located worker, `inline` for a remote one).
    /// The RDMA lane is process-wide and only the router-level settings turn
    /// it on or off (the router-level `multimodal_tensor_transport`, or the
    /// legacy `mm_pixel_rdma`): `rdma` here alone does not turn it on. While
    /// the lane is on, the gateway tries it first for each encoder input of
    /// a gRPC worker whose runtime pulls from it, unless that input went to
    /// shared memory: `inline` here does not keep a worker off the lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multimodal_tensor_transport: Option<TransportMode>,

    /// Per-worker minimum multimodal tensor size (bytes) before the SHM transport
    /// is used. Overrides the router-level `multimodal_shm_min_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multimodal_shm_min_bytes: Option<usize>,

    /// Handshake address the frontend BINDS for this worker's engine handshake.
    /// Only meaningful for `connection_mode: zmq`; must be a `tcp://` address.
    /// When unset, the frontend derives a deterministic port from the worker's
    /// `ipc://` path instead — this override exists for engines that dial a
    /// fixed, pre-agreed address rather than the derived one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zmq_handshake_address: Option<String>,

    /// Per-worker absolute overload threshold overrides (partial — only `Some`
    /// fields override gateway defaults). Either field set enables overload
    /// protection for this worker even when the gateway leaves it off.
    #[serde(default, skip_serializing_if = "OverloadUpdate::is_empty")]
    pub overload: OverloadUpdate,
}

impl std::fmt::Debug for WorkerSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // List every field so new fields require a formatting decision.
        let Self {
            url,
            models,
            worker_type,
            connection_mode,
            runtime_type,
            provider,
            labels,
            priority,
            cost,
            api_key,
            bootstrap_port,
            bootstrap_host,
            dp_base_url,
            dp_rank,
            dp_size,
            kv_connector,
            kv_role,
            kv_engine_id,
            kv_block_size,
            pairing_protocol,
            constrained_decoding,
            health,
            http_pool,
            resilience,
            max_connection_attempts,
            load_monitor_interval_secs,
            multimodal_tensor_transport,
            multimodal_shm_min_bytes,
            zmq_handshake_address,
            overload,
        } = self;

        // An address prints redacted because its userinfo can carry a credential; a rank is read
        // only when the address is its base, an `@` and digits, else the `@` and digits are
        // userinfo and host, or bytes of an IPC path.
        let url = if self.url_is_ranked() {
            Endpoint::redacted_str(url)
        } else {
            Endpoint::redacted_str_unranked(url)
        };
        f.debug_struct("WorkerSpec")
            .field("url", &url)
            .field("models", models)
            .field("worker_type", worker_type)
            .field("connection_mode", connection_mode)
            .field("runtime_type", runtime_type)
            .field("provider", provider)
            .field("labels", labels)
            .field("priority", priority)
            .field("cost", cost)
            .field("api_key", &api_key.is_some().then_some(REDACTED_API_KEY))
            .field("bootstrap_port", bootstrap_port)
            .field("bootstrap_host", bootstrap_host)
            .field(
                "dp_base_url",
                &dp_base_url.as_deref().map(Endpoint::redacted_str_unranked),
            )
            .field("dp_rank", dp_rank)
            .field("dp_size", dp_size)
            .field("kv_connector", kv_connector)
            .field("kv_role", kv_role)
            .field("kv_engine_id", kv_engine_id)
            .field("kv_block_size", kv_block_size)
            .field("pairing_protocol", pairing_protocol)
            .field("constrained_decoding", constrained_decoding)
            .field("health", health)
            .field("http_pool", http_pool)
            .field("resilience", resilience)
            .field("max_connection_attempts", max_connection_attempts)
            .field("load_monitor_interval_secs", load_monitor_interval_secs)
            .field("multimodal_tensor_transport", multimodal_tensor_transport)
            .field("multimodal_shm_min_bytes", multimodal_shm_min_bytes)
            .field("zmq_handshake_address", zmq_handshake_address)
            .field("overload", overload)
            .finish()
    }
}

impl WorkerSpec {
    /// Create a new `WorkerSpec` with the given URL and sensible defaults.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            models: WorkerModels::Wildcard,
            worker_type: WorkerType::default(),
            connection_mode: ConnectionMode::default(),
            runtime_type: RuntimeType::default(),
            provider: None,
            labels: HashMap::new(),
            priority: DEFAULT_WORKER_PRIORITY,
            cost: DEFAULT_WORKER_COST,
            api_key: None,
            bootstrap_port: None,
            bootstrap_host: String::new(),
            dp_base_url: None,
            dp_rank: None,
            dp_size: None,
            kv_connector: None,
            kv_role: None,
            kv_engine_id: None,
            kv_block_size: None,
            pairing_protocol: None,
            constrained_decoding: None,
            health: HealthCheckUpdate::default(),
            http_pool: HttpPoolConfig::default(),
            resilience: ResilienceUpdate::default(),
            max_connection_attempts: default_max_connection_attempts(),
            load_monitor_interval_secs: None,
            multimodal_tensor_transport: None,
            multimodal_shm_min_bytes: None,
            zmq_handshake_address: None,
            overload: OverloadUpdate::default(),
        }
    }

    /// The provider the spec names, else the one its URL names.
    pub fn reached_provider(&self) -> Option<ProviderType> {
        let named = self.provider.clone();
        named.or_else(|| ProviderType::from_url(&self.url))
    }

    /// Whether [`Self::url`] carries a rank: it is the spec's base
    /// ([`Self::dp_base_url`]), an `@` and digits, as a registration writes
    /// a rank's address beside its base. In any other address an `@` and
    /// digits at the end are a userinfo and a host, or bytes of an IPC
    /// path, and no rank is read out of it.
    pub fn url_is_ranked(&self) -> bool {
        self.dp_base_url
            .as_deref()
            .and_then(|base| self.url.strip_prefix(base))
            .and_then(|rest| rest.strip_prefix('@'))
            .is_some_and(|rank| {
                !rank.is_empty() && rank.bytes().all(|digit| digit.is_ascii_digit())
            })
    }

    /// [`Self::url`] as a request's success path shows it: the registered
    /// string byte for byte where it holds no userinfo, query or fragment,
    /// and its redacted form otherwise ([`Endpoint::redacted_url`]). A
    /// rank is read out of the address by the spec's own fields alone
    /// ([`Self::url_is_ranked`]). In any other address nothing is split
    /// off the end: an `@` and digits there are a userinfo before a host,
    /// which is masked, or bytes of an IPC path, which is written whole.
    pub fn redacted_url(&self) -> String {
        if self.url_is_ranked() {
            Endpoint::redacted_url(&self.url)
        } else {
            Endpoint::redacted_url_unranked(&self.url)
        }
    }
}

/// Multimodal tensor transport mode for large payloads.
///
/// - `Inline`: carry tensor bytes in the gRPC message; while the RDMA lane is
///   on, a worker whose runtime pulls from it is still tried over the lane.
/// - `Shm`: use same-host `/dev/shm` when SMG can write it.
/// - `Auto`: use `/dev/shm` only when the receiving worker is verified to share
///   SMG's `/dev/shm`; otherwise fall back to inline.
/// - `Rdma`: use the NIXL RDMA pixel lane (requires the `mm-rdma` build
///   feature + NIXL); falls back to inline when RDMA is unavailable. Only the
///   router-level settings turn the lane on: as a per-worker value, `rdma`
///   carries the tensors as `inline` does.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum TransportMode {
    #[default]
    Inline,
    Shm,
    Auto,
    Rdma,
}

impl TransportMode {
    /// Parse from a case-insensitive string (`inline` | `shm` | `auto` | `rdma`).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "inline" => Some(Self::Inline),
            "shm" => Some(Self::Shm),
            "auto" => Some(Self::Auto),
            "rdma" => Some(Self::Rdma),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inline => "inline",
            Self::Shm => "shm",
            Self::Auto => "auto",
            Self::Rdma => "rdma",
        }
    }
}

impl std::fmt::Display for TransportMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TransportMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
            .ok_or_else(|| format!("invalid transport mode '{s}'; expected inline|shm|auto|rdma"))
    }
}

/// Where media is fetched and preprocessed for one engine's gRPC workers.
///
/// - `Auto`: forward media references when every worker serving the model
///   advertises worker-side processing; otherwise preprocess on the router.
/// - `Router`: always preprocess on the router (kill switch).
/// - `Worker`: forward references; a request carrying per-item hints
///   (`max_long_side_pixel`, `fps`, or non-default `detail`) forwards them
///   when every media-processing worker of the model applies the required
///   hints (`mm_item_hints` / `mm_item_detail`) and the request carries no
///   audio and is not pinned to SGLang, and is preprocessed on the router,
///   which applies them, otherwise; fail when no capable worker exists.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum MmProcessingMode {
    #[default]
    Auto,
    Router,
    Worker,
}

impl MmProcessingMode {
    /// Parse from a case-insensitive string (`auto` | `router` | `worker`).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "router" => Some(Self::Router),
            "worker" => Some(Self::Worker),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Router => "router",
            Self::Worker => "worker",
        }
    }
}

impl std::fmt::Display for MmProcessingMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for MmProcessingMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!("invalid multimodal processing mode '{s}'; expected auto|router|worker")
        })
    }
}

/// A retained channel must still have permission to send when it is ready.
pub trait GrpcSendPolicy: Send + Sync {
    fn check(&self) -> Result<(), &'static str>;
}

/// Source attached to a `tonic::Status` when a [`GrpcSendPolicy`] refuses a call before send.
#[derive(Debug, Clone, Copy)]
pub struct GrpcPolicyRefusal(pub &'static str);

impl std::fmt::Display for GrpcPolicyRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for GrpcPolicyRefusal {}

/// Why a gRPC connect failed: refused by this process, or failed dialing or awaiting the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineConnectError {
    /// Refused by this process (before a dial, or by its send policy after one); never charged.
    NotDialed(String),
    /// Failed dialing or awaiting the engine (refused socket, timeout, TLS, transport); charged.
    Failed(String),
}

impl EngineConnectError {
    pub fn not_dialed(reason: impl std::fmt::Display) -> Self {
        Self::NotDialed(reason.to_string())
    }

    pub fn failed(reason: impl std::fmt::Display) -> Self {
        Self::Failed(reason.to_string())
    }

    /// Unwraps a boxed [`EngineConnectError`], or classifies any other error as [`Self::Failed`].
    pub fn from_boxed(error: Box<dyn std::error::Error + Send + Sync>) -> Self {
        error
            .downcast::<Self>()
            .map_or_else(|other| Self::Failed(other.to_string()), |typed| *typed)
    }
}

impl std::fmt::Display for EngineConnectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::NotDialed(reason) | Self::Failed(reason)) = self;
        f.write_str(reason)
    }
}

impl std::error::Error for EngineConnectError {}

/// Primary HTTP/2 transport transitions reported on an [`EngineDial`] channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportState {
    Connected,
    Failed,
}
/// May do only one of the three things that the README lists, then return: "The transport hook of a gRPC channel".
pub type TransportStateHook = Arc<dyn Fn(TransportState) + Send + Sync>;

/// The live transport policy and bearer key for every gRPC call. Debug output masks the key.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct EngineDial {
    api_key: Option<Arc<str>>,
    key_unsent: bool,
    policy: Option<Arc<dyn GrpcSendPolicy>>,
    transport_hook: Option<TransportStateHook>,
}

impl EngineDial {
    pub fn for_key(key: Option<&str>) -> Self {
        key.map_or_else(Self::default, |key| Self::default().with_api_key(key))
    }

    #[must_use]
    pub fn with_policy_guard(mut self, guard: Option<impl GrpcSendPolicy + 'static>) -> Self {
        self.policy = guard.map(|guard| Arc::new(guard) as Arc<dyn GrpcSendPolicy>);
        self
    }

    pub fn policy_guard(&self) -> Option<&Arc<dyn GrpcSendPolicy>> {
        self.policy.as_ref()
    }

    #[must_use]
    pub fn with_transport_hook(mut self, hook: Option<TransportStateHook>) -> Self {
        self.transport_hook = hook;
        self
    }

    pub fn transport_hook(&self) -> Option<&TransportStateHook> {
        self.transport_hook.as_ref()
    }

    // HTTP/2 allows an internal tab but no trailing whitespace.
    pub(crate) fn header_rejects(key: &str) -> bool {
        key.ends_with([' ', '\t']) || key.bytes().any(|b| b != b'\t' && (b < 0x20 || b == 0x7f))
    }

    /// Empty means no key. A nonempty key that HTTP/2 cannot carry sets `key_unsent`.
    #[must_use]
    pub fn with_api_key(mut self, key: impl AsRef<str>) -> Self {
        let key = key.as_ref();
        self.key_unsent = Self::header_rejects(key);
        let carried = !key.is_empty() && !self.key_unsent;
        self.api_key = carried.then(|| Arc::from(key));
        self
    }

    pub fn shared_api_key(&self) -> Option<&Arc<str>> {
        self.api_key.as_ref()
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    pub fn key_unsent(&self) -> bool {
        self.key_unsent
    }
}

impl std::fmt::Debug for EngineDial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineDial")
            .field("api_key", &self.api_key.as_ref().map(|_| REDACTED_API_KEY))
            .field("key_unsent", &self.key_unsent)
            .finish()
    }
}

/// Worker information for API responses.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerInfo {
    /// Worker unique identifier.
    pub id: String,

    /// Primary model ID for backwards compatibility.
    /// Computed from `models[0].id` (single/multi) or `null` (wildcard).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,

    /// Worker identity and configuration.
    ///
    /// Stored behind an `Arc` so building a `WorkerInfo` for a response (e.g.
    /// `GET /workers`) shares the spec instead of deep-cloning it per worker.
    #[serde(flatten)]
    pub spec: Arc<WorkerSpec>,

    /// Whether the worker is healthy.
    pub is_healthy: bool,

    /// Worker lifecycle status (Pending, Ready, NotReady, Failed).
    /// Present alongside `is_healthy` for backward compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<WorkerStatus>,

    /// Current load on the worker.
    pub load: usize,

    /// Whether the router speaks HTTP/2 to the worker.
    #[serde(default)]
    pub http2: bool,

    /// The effective PD pairing key of a prefill or decode worker: the
    /// explicit `pairing_protocol`, else the descriptor derived from the
    /// engine's labels (`runtime/transport/layout`; the engine version is
    /// left out because it only counts under strict mode). Prefill and
    /// decode workers pair only within one key. Absent on regular workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pd_pairing: Option<String>,

    /// Why the gateway's liveness tracker currently keeps the worker out of
    /// routing (`unreachable` or `wedged`) while its health status stands;
    /// absent when it is routable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stalled: Option<String>,

    /// The worker's last polled engine load, as published by the load
    /// monitor. `None` when load monitoring has produced nothing for this
    /// worker yet. Unrelated to `load` above, which counts in-flight
    /// requests the router has sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_load: Option<WorkerLoadResponse>,

    /// Job status for async operations (if available).
    pub job_status: Option<JobStatus>,

    /// Operator-owned bootstrap port (explicit `spec.bootstrap_port` or an
    /// operator-supplied `disaggregation_bootstrap_port` label override), used
    /// by manifest export without pinning engine-discovered ports or changing
    /// the public `/workers` JSON shape.
    #[serde(skip)]
    pub operator_bootstrap_port: Option<u16>,
}

impl WorkerInfo {
    /// Create a partial WorkerInfo for pending workers (not yet registered).
    pub fn pending(worker_id: &str, url: String, job_status: Option<JobStatus>) -> Self {
        Self {
            id: worker_id.to_string(),
            model_id: None,
            spec: Arc::new(WorkerSpec::new(url)),
            is_healthy: false,
            status: Some(WorkerStatus::Pending),
            load: 0,
            http2: false,
            pd_pairing: None,
            stalled: None,
            engine_load: None,
            job_status,
            operator_bootstrap_port: None,
        }
    }
}

/// Job status for async control plane operations
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct JobStatus {
    pub job_type: String,
    pub worker_url: String,
    pub status: String,
    pub message: Option<String>,
    pub timestamp: u64,
}

impl JobStatus {
    /// A status with the given word, stamped now, with the message a
    /// terminal status carries.
    fn stamped(job_type: &str, worker_url: &str, status: &str, message: Option<String>) -> Self {
        Self {
            job_type: job_type.to_string(),
            worker_url: worker_url.to_string(),
            status: status.to_string(),
            message,
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        }
    }

    /// Create a pending job status
    pub fn pending(job_type: &str, worker_url: &str) -> Self {
        Self::stamped(job_type, worker_url, "pending", None)
    }

    /// Create a processing job status
    pub fn processing(job_type: &str, worker_url: &str) -> Self {
        Self::stamped(job_type, worker_url, "processing", None)
    }

    /// Create a failed job status
    pub fn failed(job_type: &str, worker_url: &str, error: String) -> Self {
        Self::stamped(job_type, worker_url, "failed", Some(error))
    }
}

#[cfg(test)]
mod job_status_tests {
    use super::JobStatus;

    #[test]
    fn a_status_carries_its_word_its_message_and_a_stamp_of_now() {
        let seconds_since_epoch = || {
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
        };
        let before = seconds_since_epoch();
        let pending = JobStatus::pending("AddWorker", "http://w:8000");
        let processing = JobStatus::processing("AddWorker", "http://w:8000");
        let failed = JobStatus::failed("AddWorker", "http://w:8000", "boom".to_string());
        let after = seconds_since_epoch();
        let words = |status: &JobStatus| (status.status.clone(), status.message.clone());
        assert_eq!(words(&pending), ("pending".to_string(), None));
        assert_eq!(words(&processing), ("processing".to_string(), None));
        assert_eq!(
            words(&failed),
            ("failed".to_string(), Some("boom".to_string()))
        );
        for status in [&pending, &processing, &failed] {
            assert_eq!(status.job_type, "AddWorker");
            assert_eq!(status.worker_url, "http://w:8000");
            assert!(
                (before..=after).contains(&status.timestamp),
                "stamped between {before} and {after}, not at {}",
                status.timestamp
            );
        }
    }
}

/// Worker list response
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerListResponse {
    pub workers: Vec<WorkerInfo>,
    pub total: usize,
    pub stats: WorkerStats,
}

/// Worker statistics
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerStats {
    pub total_workers: usize,
    pub healthy_workers: usize,
    pub total_models: usize,
    pub total_load: usize,
    pub by_type: WorkerTypeStats,
}

/// Worker statistics by type
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerTypeStats {
    pub regular: usize,
    pub prefill: usize,
    pub decode: usize,
}

/// Partial health check config for PATCH-style updates.
///
/// Each `None` field means "keep the existing value". This avoids the problem
/// where `#[serde(default)]` on [`HealthCheckConfig`] would silently reset
/// unspecified fields to defaults.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HealthCheckUpdate {
    pub timeout_secs: Option<u64>,
    pub check_interval_secs: Option<u64>,
    pub success_threshold: Option<u32>,
    pub failure_threshold: Option<u32>,
    pub disable_health_check: Option<bool>,
    /// Per-worker override for `HealthCheckConfig::drain_settle_secs`.
    pub drain_settle_secs: Option<u64>,
}

impl HealthCheckUpdate {
    /// Returns `true` if all fields are `None` (no overrides specified).
    pub fn is_empty(&self) -> bool {
        self.timeout_secs.is_none()
            && self.check_interval_secs.is_none()
            && self.success_threshold.is_none()
            && self.failure_threshold.is_none()
            && self.disable_health_check.is_none()
            && self.drain_settle_secs.is_none()
    }
}

impl HealthCheckUpdate {
    /// Merge this update into an existing [`HealthCheckConfig`], returning a new config.
    /// Only `Some` fields are applied; `None` fields keep the existing value.
    pub fn apply_to(&self, existing: &HealthCheckConfig) -> HealthCheckConfig {
        HealthCheckConfig {
            timeout_secs: self.timeout_secs.unwrap_or(existing.timeout_secs),
            check_interval_secs: self
                .check_interval_secs
                .unwrap_or(existing.check_interval_secs),
            success_threshold: self.success_threshold.unwrap_or(existing.success_threshold),
            failure_threshold: self.failure_threshold.unwrap_or(existing.failure_threshold),
            disable_health_check: self
                .disable_health_check
                .unwrap_or(existing.disable_health_check),
            drain_settle_secs: self.drain_settle_secs.unwrap_or(existing.drain_settle_secs),
        }
    }
}

/// Per-worker HTTP connection configuration.
/// All fields optional — `None` means "use router/global default".
#[serde_with::skip_serializing_none]
#[derive(
    Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct HttpPoolConfig {
    /// Max idle connections per host (default: 500).
    pub pool_max_idle_per_host: Option<usize>,
    /// Idle connection timeout in seconds (default: the router's
    /// `upstream_pool_idle_timeout_secs`).
    pub pool_idle_timeout_secs: Option<u64>,
    /// Request timeout in seconds (default: the router's `request_timeout_secs`).
    pub timeout_secs: Option<u64>,
    /// Connect timeout in seconds (default: 10).
    pub connect_timeout_secs: Option<u64>,
    /// Speak HTTP/2 to this worker via prior knowledge (h2c). `None` lets the
    /// router negotiate per worker when `upstream_http2` is set.
    pub http2: Option<bool>,
}

impl HttpPoolConfig {
    /// Returns `true` if all fields are `None` (no overrides).
    pub fn is_empty(&self) -> bool {
        self.pool_max_idle_per_host.is_none()
            && self.pool_idle_timeout_secs.is_none()
            && self.timeout_secs.is_none()
            && self.connect_timeout_secs.is_none()
            && self.http2.is_none()
    }
}

/// Per-worker absolute overload threshold overrides.
/// All fields optional — `None` means "use gateway default". Either field set
/// enables overload protection for this worker even when the gateway leaves
/// it off. Mirrors `HealthCheckUpdate` pattern for PATCH-style config.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OverloadUpdate {
    /// Queued (waiting) requests summed across DP ranks at or above which this
    /// worker is considered overloaded. Must be `>= 1`.
    pub waiting_requests: Option<usize>,
    /// Mean KV-cache token usage across DP ranks at or above which this worker
    /// is considered overloaded. Must be in `(0.0, 1.0]`.
    pub token_usage: Option<f64>,
}

impl OverloadUpdate {
    /// Returns `true` if all fields are `None` (no overrides specified).
    pub fn is_empty(&self) -> bool {
        self.waiting_requests.is_none() && self.token_usage.is_none()
    }
}

/// Per-worker resilience overrides (retry + circuit breaker).
/// All fields optional — `None` means "use router default".
/// Mirrors `HealthCheckUpdate` pattern for PATCH-style config.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResilienceUpdate {
    /// Max retry attempts (includes first attempt). 1 = no retries.
    pub max_retries: Option<u32>,
    /// Initial backoff delay in milliseconds.
    pub initial_backoff_ms: Option<u64>,
    /// Maximum backoff delay in milliseconds.
    pub max_backoff_ms: Option<u64>,
    /// Backoff multiplier for exponential backoff.
    pub backoff_multiplier: Option<f32>,
    /// Jitter factor (0.0–1.0) applied to backoff delay.
    pub jitter_factor: Option<f32>,
    /// Disable retries entirely for this worker.
    pub disable_retry: Option<bool>,

    /// Consecutive failures to open the circuit.
    pub cb_failure_threshold: Option<u32>,
    /// Consecutive successes to close the circuit from half-open.
    pub cb_success_threshold: Option<u32>,
    /// Seconds to wait before attempting half-open.
    pub cb_timeout_secs: Option<u64>,
    /// A closed circuit's failure more than this many seconds after the last
    /// one starts a new streak.
    pub cb_window_secs: Option<u64>,
    /// `true` gives this worker the failure threshold `u32::MAX`, as the
    /// router's `--disable-circuit-breaker` gives every worker, and wins over
    /// `cb_failure_threshold`. `false` under the router's flag gives a
    /// working breaker only together with `cb_failure_threshold`.
    pub disable_circuit_breaker: Option<bool>,

    /// HTTP status codes this worker counts as circuit-breaker failures.
    /// When set, replaces the default set (408, 429, 500, 502, 503, 504)
    /// verbatim - entries are not merged in. This does not gate retries:
    /// whether a response is retried is a router-global rule, independent of
    /// this set, so narrowing it cannot make a status non-retryable.
    pub retryable_status_codes: Option<Vec<u16>>,
    /// Capacity-pushback HTTP status codes: still retryable on another
    /// worker, but never counted as circuit-breaker failures (backpressure
    /// is a routing signal, not a fault). When set, replaces the default
    /// set (429).
    pub capacity_status_codes: Option<Vec<u16>>,
}

impl ResilienceUpdate {
    /// Returns `true` if all fields are `None` (no overrides).
    pub fn is_empty(&self) -> bool {
        self.max_retries.is_none()
            && self.initial_backoff_ms.is_none()
            && self.max_backoff_ms.is_none()
            && self.backoff_multiplier.is_none()
            && self.jitter_factor.is_none()
            && self.disable_retry.is_none()
            && self.cb_failure_threshold.is_none()
            && self.cb_success_threshold.is_none()
            && self.cb_timeout_secs.is_none()
            && self.cb_window_secs.is_none()
            && self.disable_circuit_breaker.is_none()
            && self.retryable_status_codes.is_none()
            && self.capacity_status_codes.is_none()
    }
}

/// Worker update request
#[serde_with::skip_serializing_none]
#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerUpdateRequest {
    /// Update priority
    pub priority: Option<u32>,

    /// Update cost
    pub cost: Option<f32>,

    /// Update labels
    pub labels: Option<HashMap<String, String>>,

    /// Update API key (for key rotation)
    pub api_key: Option<String>,

    /// Update health check configuration (partial — only specified fields change)
    pub health: Option<HealthCheckUpdate>,
}

impl std::fmt::Debug for WorkerUpdateRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            priority,
            cost,
            labels,
            api_key,
            health,
        } = self;

        f.debug_struct("WorkerUpdateRequest")
            .field("priority", priority)
            .field("cost", cost)
            .field("labels", labels)
            .field("api_key", &api_key.is_some().then_some(REDACTED_API_KEY))
            .field("health", health)
            .finish()
    }
}

/// Query parameters for `GET /workers`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListWorkersQuery {
    /// Only return workers serving this model, e.g. `?model=moonshotai/Kimi-K2.5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The shape of the answer: the worker records when absent, or
    /// `manifest`, the file discovery provider's manifest, which a second
    /// gateway reads with `--discovery-provider file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<WorkerListFormat>,
    /// Only the workers of this origin: `local`, registered at start-up or
    /// through this API, or `discovery`, registered by a discovery provider
    /// that re-registers them on its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<WorkerListOrigin>,
}

/// The shape `GET /workers` answers in, when not the worker records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum WorkerListFormat {
    /// The file discovery provider's manifest: `{"version": 1, "workers": [...]}`.
    Manifest,
}

/// Who registered a worker, as `GET /workers?origin=` filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum WorkerListOrigin {
    /// The start-up flags or the worker API.
    Local,
    /// A discovery provider: Kubernetes, a file, Slurm or Consul.
    Discovery,
}

/// Generic API response
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerApiResponse {
    pub success: bool,
    pub message: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker: Option<WorkerInfo>,
}

/// Error response
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerErrorResponse {
    pub error: String,
    pub code: String,
}

/// Result from flush cache operations across workers
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct FlushCacheResult {
    /// Workers whose cache flush succeeded, named by `redacted_url()` (display string, not a registry key).
    pub successful: Vec<String>,
    /// Workers whose cache flush failed, as `(redacted_url, error)` pairs (display string, not a registry key).
    pub failed: Vec<(String, String)>,
    pub total_workers: usize,
    pub http_workers: usize,
    /// gRPC workers, and direct-ZMQ workers that were not skipped (including ones whose connection failed).
    #[serde(default)]
    pub grpc_workers: usize,
    /// Workers skipped because their transport has no cache-flush RPC
    /// (direct-ZMQ engines whose wire carries no control calls). Keeps
    /// `total = http + grpc + zmq` exact.
    #[serde(default)]
    pub zmq_workers: usize,
    pub message: String,
}

/// Options for starting a profiling run on workers.
///
/// Mirrors the engines' native profile parameters: serialized verbatim as
/// the JSON body for HTTP workers and mapped to the `StartProfile` RPC for
/// gRPC workers. Unset fields fall back to backend defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ProfileOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_step: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_steps: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub with_stack: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub record_shapes: Option<bool>,
    pub profile_by_stage: bool,
}

/// Result from profile start/stop operations across workers
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ProfileResult {
    /// Workers whose profiling operation succeeded, named by `redacted_url()` (display string, not a registry key).
    pub successful: Vec<String>,
    /// Workers whose profiling operation failed, as `(redacted_url, error)` pairs (display string, not a registry key).
    pub failed: Vec<(String, String)>,
    pub total_workers: usize,
    pub message: String,
}

/// Request body for the gateway `/start_profile` route: profile options
/// plus an optional worker URL to target a single worker (e.g. one
/// PD-disaggregation role). All workers are profiled when `url` is unset.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct StartProfileRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(flatten)]
    pub options: ProfileOptions,
}

/// Request body for the gateway `/stop_profile` route: optional worker URL
/// to target a single worker.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct StopProfileRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// A token count offered by name from the fixed used-token field.
pub const KV_TOKENS_USED: &str = "kv_tokens_used";
/// A token count offered by name from the fixed token-capacity field.
pub const KV_TOKENS_CAPACITY: &str = "kv_tokens_capacity";

/// The two names offered from the fixed token counts and their unit, each
/// made once.
static FIXED_COUNT_NAMES: LazyLock<[Arc<str>; 3]> = LazyLock::new(|| {
    [
        Arc::from(KV_TOKENS_USED),
        Arc::from(KV_TOKENS_CAPACITY),
        Arc::from("tokens"),
    ]
});

/// One value an engine reports by name alongside its fixed fields. The name
/// and the unit are shared strings: a copy of an entry, which the load
/// monitor makes where several workers share one polled answer and where
/// it publishes a pushed report, allocates none. A connection that knows a
/// name ahead of its reports makes it once and clones it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NamedValue {
    pub name: Arc<str>,
    pub unit: Arc<str>,
    pub value: f64,
    /// Age of this value's sample in milliseconds, when the engine reports it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub age_ms: Option<u32>,
}

/// The scheduler's load report for one data-parallel rank.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SchedulerLoadSnapshot {
    /// URL of the worker this rank belongs to. Set by a gateway serving a
    /// fleet-wide `/loads`; engines reporting their own load leave it unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    /// `regular`, `prefill`, `decode`, or `encode`. Set alongside `worker`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_type: Option<String>,
    /// The servicer filled this row before the rank reported its first snapshot.
    /// A legacy response without a marker keeps its original row count.
    #[serde(skip)]
    #[schemars(skip)]
    pub is_placeholder: bool,
    /// Queue counts arrived before any finite KV ratio; `token_usage` stays `0.0` for JSON.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kv_unmeasured: bool,
    pub dp_rank: i32,
    pub num_running_reqs: i32,
    pub num_waiting_reqs: i32,
    /// Queued token-work: waiting-queue tokens not yet served from cache. 0 when
    /// the backend does not report it — callers degrade gracefully.
    pub num_waiting_uncached_tokens: i32,
    pub num_total_reqs: i32,
    pub num_used_tokens: i32,
    pub max_total_num_tokens: i32,
    /// Token usage ratio (0.0–1.0).
    pub token_usage: f64,
    /// Non-evictable KV occupancy, excluding retained, reclaimable prefix cache.
    /// Older backends omit this; pressure then uses their legacy token usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_token_usage: Option<f64>,
    /// Context tokens (prompt plus committed output) of every request the
    /// rank holds. Older backends omit this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_resident_tokens: Option<i64>,
    pub gen_throughput: f64,
    /// Actual non-cached input tokens per active prefill second; unknown/stale is None.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_throughput: Option<f64>,
    /// Estimated running prefill work; absent on older engines.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_running_prefill_tokens: Option<f64>,
    /// Token-work decay rate, sampled with the running estimate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_prefill_token_rate: Option<f64>,
    pub cache_hit_rate: f64,
    pub utilization: f64,
    pub max_running_requests: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<EngineMemoryMetricsSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queues: Option<EngineQueueMetricsSnapshot>,
    /// PD disaggregation signals, populated only when the backend reports a
    /// `disagg` section. `None` for HTTP or older engines. Canonical schema
    /// other engines map into; one engine derives the queue depths from its
    /// per-stage DisaggregationMetrics counters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_transfer_latency_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_transfer_speed_gb_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_queue_reqs: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_queue_reqs: Option<i32>,
    /// "prefill", "decode", or "null" as reported by the backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disagg_mode: Option<String>,
    /// Values the engine reports by name, as the one record or answer this
    /// snapshot was read from states them. A pushed record's list takes
    /// the place of the rank's last: a name the record leaves out is not
    /// in its snapshot, and that says nothing about the value. A reader
    /// that wants a value across records keeps the last one it read; the
    /// load sink hears every record.
    ///
    /// A report holds a list to bounds ([`Self::bound_values`]). A pushed
    /// record's snapshot is built under them, and the load monitor puts a
    /// polled answer's list under them before a sink or a reader sees it.
    /// Off the wire the key fails no answer: an entry that is no named
    /// value is read with no name, and a key that is no list as no list.
    #[serde(
        default,
        deserialize_with = "value_bounds::stated",
        skip_serializing_if = "Vec::is_empty"
    )]
    #[schemars(
        description = "Values the engine reports by name, as the one record or answer this \
                       snapshot was read from states them. A list takes the place of the \
                       rank's last: a name it leaves out is not in the snapshot, and that says \
                       nothing about the value. A report keeps the first 64 entries of a list, \
                       less each one with an empty name, a name over 63 bytes, a unit over 31 \
                       bytes, a value that is not finite, or a name an entry kept ahead of it \
                       states."
    )]
    pub values: Vec<NamedValue>,
    /// The parts of this entry that its own source did not carry. A pushed
    /// record's are the parts it left out ([`LoadRecord::snapshot`]): the
    /// load monitor kept them from an older record of the rank, or the
    /// rank has none of them yet. Empty for a polled answer, which has no
    /// key that says a part was left out. Never serialized: an answer on
    /// the wire states its figures and no mark.
    #[serde(skip)]
    #[schemars(skip)]
    pub kept: LoadTelemetry,
    /// How old the kept `num_used_tokens` is at this entry's own sample, in
    /// milliseconds: the time since the count was last stated, by a record
    /// of the rank or by a poll's answer. The time is rounded up to a whole
    /// millisecond: a reader ends the count by this age, and a count must
    /// never read younger than it is. The load monitor writes it, for a
    /// count this entry keeps ([`Self::kept`]), in a report of one rank
    /// and of several: the age counts back from this entry's own sample
    /// ([`Self::sampled_at`]). `None` for a count this entry's own source
    /// states and for a count nothing has stated. Never serialized, as
    /// the mark is not.
    #[serde(skip)]
    #[schemars(skip)]
    pub kept_used_tokens_age_ms: Option<u32>,
    /// How old the kept `max_total_num_tokens` is at this entry's own
    /// sample, as [`Self::kept_used_tokens_age_ms`] says of the used count.
    #[serde(skip)]
    #[schemars(skip)]
    pub kept_total_tokens_age_ms: Option<u32>,
    /// This rank's sample time on the gateway clock. A push or a cached
    /// ZMQ observation can predate the other rows in its report. An unstamped
    /// row uses the report's sample time.
    #[serde(skip)]
    #[schemars(skip)]
    pub sampled_at: Option<std::time::Instant>,
    /// A newer poll of the worker left this rank out, and the rank has not
    /// pushed since: its counts stay on file, and no overload verdict
    /// reads them. The load monitor sets it. Not serialized.
    #[serde(skip)]
    #[schemars(skip)]
    pub verdict_excluded: bool,
    /// Prompt tokens without a first output across all clients (`prefill_pending_tokens`), copied
    /// from a pushed `EngineLoad`. `WorkerMonitor` keeps it only when the record states that rank
    /// alone (`Some(0)` is zero backlog; `None` is polled, omitted, multi-rank, or unattributable);
    /// excluded rows stay on file while `LoadSnapshot::has_prefill_pending` skips them, and a newer
    /// poll listing the rank clears it unless placeholder-only over a non-excluded pushed real row.
    #[serde(skip)]
    #[schemars(skip)]
    pub prefill_pending_tokens: Option<u32>,
}

impl SchedulerLoadSnapshot {
    /// Express the running-work projection at another local sample instant.
    /// Rebasing rank samples keeps aggregate reports on their shared clock.
    pub fn rebase_prefill_work(&mut self, from: std::time::Instant, to: std::time::Instant) {
        if let (Some(work), Some(rate)) = (
            self.estimated_running_prefill_tokens,
            self.estimated_prefill_token_rate,
        ) {
            if work.is_finite() && work >= 0. && rate.is_finite() && rate >= 0. {
                let rebased = work + rate * from.saturating_duration_since(to).as_secs_f64()
                    - rate * to.saturating_duration_since(from).as_secs_f64();
                self.estimated_running_prefill_tokens = Some(if rebased.is_nan() {
                    rebased
                } else {
                    rebased.max(0.)
                });
            }
        }
    }

    /// Puts [`Self::values`] under the bounds a report holds named values
    /// to, in place, and answers how many entries left the list. A report
    /// considers a list's first 64 entries. Of those it drops each one
    /// with an empty name, a name over 63 bytes, a unit over 31 bytes, a
    /// value that is not finite, or a name an entry kept ahead of it
    /// states: the first of a name stands. The kept entries keep their
    /// order.
    ///
    /// The load monitor passes every polled answer through this and counts
    /// what it answers. A pushed record's snapshot is built under the same
    /// bounds. A host that takes an answer by a way of its own calls this
    /// before it reads the list.
    pub fn bound_values(&mut self) -> usize {
        value_bounds::bound(&mut self.values)
    }

    /// Values the engine reports by name, followed by the two fixed token
    /// counts, each where a record stated it and its name is absent from
    /// the list. A stated count is offered at zero too: an engine that goes
    /// idle states zero tokens held, and a reader that keeps the last value
    /// it read must hear it.
    ///
    /// Three rules say what is offered, and all are read here alone. A
    /// count this snapshot's own source stated is offered with no age of
    /// its own. A count the source did not carry ([`Self::kept`]) is
    /// offered where the entry states how old it is
    /// ([`Self::kept_used_tokens_age_ms`]), under that age: the count as
    /// it was last stated, which a reader ends by the age. A
    /// kept count with no age is not offered: no record of the rank has
    /// stated it, and the entry stores a zero. An entry with no token
    /// capacity offers neither count,
    /// whatever its source: an engine that reports its counts reports its
    /// capacity ([`WorkerLoadResponse::has_absolute_token_data`]), and one
    /// that keeps no such size fills both with zero on every record. The
    /// capacity is the entry's, so a record that leaves it out is read by
    /// the one the entry keeps.
    pub fn named_values(&self) -> impl Iterator<Item = NamedValue> + '_ {
        let [used, capacity, tokens] = &*FIXED_COUNT_NAMES;
        let sized = self.max_total_num_tokens > 0;
        let fixed = [
            (
                used,
                self.num_used_tokens,
                LoadTelemetry::USED_TOKENS,
                self.kept_used_tokens_age_ms,
            ),
            (
                capacity,
                self.max_total_num_tokens,
                LoadTelemetry::TOTAL_TOKENS,
                self.kept_total_tokens_age_ms,
            ),
        ]
        .into_iter()
        .filter(move |&(name, _, part, age)| {
            sized
                && (!self.kept.contains(part) || age.is_some())
                && !self.values.iter().any(|value| value.name == *name)
        })
        .map(move |(name, count, part, age)| NamedValue {
            name: Arc::clone(name),
            unit: Arc::clone(tokens),
            value: f64::from(count),
            age_ms: age.filter(|_| self.kept.contains(part)),
        });
        self.values.iter().cloned().chain(fixed)
    }

    /// When `num_used_tokens` was stated relative to `at` (`None` if kept without an age).
    pub fn used_tokens_stated_at(&self, at: std::time::Instant) -> Option<std::time::Instant> {
        if !self.kept.contains(LoadTelemetry::USED_TOKENS) {
            return Some(at);
        }
        let age = Duration::from_millis(u64::from(self.kept_used_tokens_age_ms?));
        Some(at.checked_sub(age).unwrap_or(at))
    }

    /// Explicit age carried on a `kv_tokens_used` named value when this row stated `num_used_tokens`.
    pub fn stated_used_tokens_age_ms(&self) -> Option<u32> {
        if self.kept.contains(LoadTelemetry::USED_TOKENS) {
            return None;
        }
        self.values
            .iter()
            .find(|v| v.name.as_ref() == KV_TOKENS_USED)
            .and_then(|v| v.age_ms)
    }

    /// Non-evictable KV tokens currently allocated on this rank for active
    /// requests, or `None` when the rank reports no positive KV capacity
    /// (such as a ratio-only Prometheus scrape) or when the selected ratio is
    /// non-finite (`NaN` or `±inf`).
    ///
    /// Derived from `active_token_usage` when present, otherwise `token_usage`,
    /// multiplied by `max_total_num_tokens`. Both ratios are core fields that
    /// stay fresh across core-only pushed records, reflect active occupancy
    /// (including PD decode transfer allocations), and exclude reclaimable
    /// prefix cache on engines that distinguish it.
    pub fn active_kv_tokens(&self) -> Option<u64> {
        if self.max_total_num_tokens <= 0 || self.kv_unmeasured {
            return None;
        }
        let ratio = self.active_token_usage.unwrap_or(self.token_usage);
        if !ratio.is_finite() {
            return None;
        }
        let tokens = (ratio.clamp(0.0, 1.0) * f64::from(self.max_total_num_tokens)).round();
        Some(tokens as u64)
    }
}

bitflags! {
    /// The telemetry a pushed load record can carry beside its core: one
    /// flag for each part of [`SchedulerLoadSnapshot`] whose figure a report
    /// keeps from the last record that carried it. An optional figure
    /// outside these six is published as the record sends it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct LoadTelemetry: u8 {
        /// `cache_hit_rate`.
        const CACHE_HIT_RATE = 1 << 0;
        /// `num_used_tokens`.
        const USED_TOKENS = 1 << 1;
        /// `max_total_num_tokens`.
        const TOTAL_TOKENS = 1 << 2;
        /// `memory`.
        const MEMORY = 1 << 3;
        /// `queues`.
        const QUEUES = 1 << 4;
        /// The KV transfer latency and speed, the prefill and decode queue
        /// depths and the mode.
        const DISAGGREGATION = 1 << 5;
    }
}

/// A load record pushed on a worker's stream, as the worker's load report
/// and its liveness read it. The wire's message implements this where it is
/// declared, so the code that keeps the report names no wire type.
pub trait LoadRecord {
    /// The sample's age when the record was sent.
    fn age(&self) -> Duration;

    /// The telemetry the record carries. A flagged part it leaves out
    /// keeps, in the report, the figure of the last record that carried it;
    /// nothing else is kept.
    fn telemetry(&self) -> LoadTelemetry;

    /// The record's fields in the shape of a rank's entry, with omitted
    /// telemetry at the type's default and no mark of what was left out.
    /// What a record type writes. A reader takes [`Self::snapshot`].
    fn fields(&self) -> SchedulerLoadSnapshot;

    /// The rank's entry from the record: its fields, marked with the parts
    /// the record did not carry ([`SchedulerLoadSnapshot::kept`]). The
    /// mark is written here, once, for every record type. The rank is the
    /// caller's to set.
    fn snapshot(&self) -> SchedulerLoadSnapshot {
        let mut snapshot = self.fields();
        snapshot.kept = LoadTelemetry::all().difference(self.telemetry());
        snapshot
    }

    /// How many values the record names, ahead of the bounds its snapshot
    /// keeps them under: what the snapshot's list holds fewer was dropped
    /// at a bound, and the load monitor counts it. Zero for a record that
    /// names none. Every record type says it: a default would let one that
    /// carries values count no drop.
    fn values_sent(&self) -> usize;

    /// How long the engine has produced no output while it held requests
    /// it reports on every step. `None` while it holds none, or when the
    /// sender cannot tell.
    fn engine_silence(&self) -> Option<Duration>;

    /// Whether the engine reports every scheduler step, so its silence is
    /// one step's at most while it serves.
    fn reports_every_step(&self) -> bool;

    /// Prompt tokens handed to the engine that have produced no output yet,
    /// across every client of the sender: the prefill work in hand. `None`
    /// when the sender does not report it.
    fn prefill_pending(&self) -> Option<u64>;

    /// Managed DP rank count of the sender when the record states it: `Some(n)`
    /// with `n >= 1` for an authoritative width, `Some(0)` for a zero-filled
    /// placeholder whose rank has no engine snapshot yet, or `None` when the
    /// sender predates the field.
    fn dp_rank_count(&self) -> Option<u32> {
        None
    }

    /// Bitmask of managed global DP ranks (`0 <= r < 64`) of the sender when
    /// the record states it (`dp_rank_mask`), or `None` when the sender predates
    /// the field or manages any rank past 63.
    fn managed_rank_mask(&self) -> Option<u64> {
        None
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct EngineMemoryMetricsSnapshot {
    pub weight_gb: f64,
    pub kv_cache_gb: f64,
    pub graph_gb: f64,
    pub token_capacity: i32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct EngineQueueMetricsSnapshot {
    pub waiting: i32,
    pub grammar: i32,
    pub paused: i32,
    pub retracted: i32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct EngineAggregateMetricsSnapshot {
    pub total_running_reqs: i32,
    pub total_waiting_reqs: i32,
    pub total_reqs: i32,
    pub avg_token_usage: f64,
    pub avg_throughput: f64,
    pub avg_utilization: f64,
}

impl EngineAggregateMetricsSnapshot {
    /// Roll per-rank snapshots up into one summary. Counts sum, ratios
    /// average, rounded the way the engine servicers round so a gateway
    /// aggregate and an engine aggregate read the same.
    ///
    /// Returns `None` for an empty slice: no ranks reported means no load
    /// data, which must not read as an idle fleet.
    pub fn from_ranks(loads: &[SchedulerLoadSnapshot]) -> Option<Self> {
        if loads.is_empty() {
            return None;
        }
        let n = loads.len() as f64;
        let sum_i32 = |f: fn(&SchedulerLoadSnapshot) -> i32| {
            loads.iter().map(f).fold(0i32, i32::saturating_add)
        };
        let avg = |f: fn(&SchedulerLoadSnapshot) -> f64, decimals: i32| {
            let scale = 10f64.powi(decimals);
            (loads.iter().map(f).sum::<f64>() / n * scale).round() / scale
        };
        let avg_kv = |f: fn(&SchedulerLoadSnapshot) -> f64| {
            let (sum, count) = loads
                .iter()
                .filter(|l| !l.is_placeholder && !l.kv_unmeasured)
                .map(f)
                .fold((0.0, 0usize), |(s, c), v| (s + v, c + 1));
            if count == 0 {
                0.0
            } else {
                (sum / count as f64 * 10_000.0).round() / 10_000.0
            }
        };

        let total_running_reqs = sum_i32(|l| l.num_running_reqs);
        let total_waiting_reqs = sum_i32(|l| l.num_waiting_reqs);
        Some(Self {
            total_running_reqs,
            total_waiting_reqs,
            total_reqs: total_running_reqs.saturating_add(total_waiting_reqs),
            avg_token_usage: avg_kv(|l| l.token_usage),
            avg_throughput: avg(|l| l.gen_throughput, 2),
            avg_utilization: avg_kv(|l| l.utilization),
        })
    }
}

/// Where a [`WorkerLoadResponse`] came from, recorded where the report is written.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LoadReportSource {
    /// Synthetic starting record; no engine stated this load.
    None,
    /// Push-path publication (`version = "pushed"`): load records pushed on the
    /// worker's event stream, whose rows may include quiet ranks refreshed by
    /// a fallback poll.
    Events,
    /// Prometheus `/metrics` scrape of an engine without a native load route.
    Scrape,
    /// Polled load response (HTTP native route, gRPC or ZMQ `GetLoads`, a
    /// host's `LoadSource`, or a fleet rollup). Default so an unstamped
    /// report reads as a poll rather than a synthetic starting record.
    #[default]
    Poll,
}

/// Full load response for a single worker across all DP ranks.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct WorkerLoadResponse {
    pub timestamp: String,
    pub version: String,
    pub dp_rank_count: i32,
    pub loads: Vec<SchedulerLoadSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aggregate: Option<EngineAggregateMetricsSnapshot>,
    /// When the engine's state behind this report was sampled, on the
    /// gateway's clock: the poll's sample time, or a pushed record's receipt
    /// less its age and any servicer margin. A policy releases only the
    /// dispatches it made before this instant.
    /// Not serialized: it is meaningful only in the process that set it.
    #[serde(skip)]
    #[schemars(skip)]
    pub sampled_at: Option<std::time::Instant>,
    /// Whether `dp_rank_count` has not been verified against an authoritative
    /// managed rank width (for example, a synthetic `/metrics` scrape, a
    /// legacy unverified response, or a partial pushed report).
    #[serde(skip)]
    #[schemars(skip)]
    pub dp_rank_count_unverified: bool,
    /// Where this report came from, recorded where the report is written.
    /// Not serialized: provenance is process-local.
    #[serde(skip)]
    #[schemars(skip)]
    pub source: LoadReportSource,
}

impl WorkerLoadResponse {
    /// Scope a backend response to one virtual DP worker. A missing rank is
    /// unavailable; it must never inherit another rank or an aggregate. A
    /// gateway fleet rollup cannot be projected because its rank IDs repeat
    /// independently under each annotated worker. An unpinned empty answer
    /// keeps a positive managed width so it cannot retract ranks. Scoping
    /// never upgrades an unverified answer, even if other ranks are absent.
    pub fn for_dp_rank(mut self, rank: Option<usize>) -> Option<Self> {
        if rank.is_some() && !self.ranks_are_dp_ranks() {
            return None;
        }
        if let Some(rank) = rank {
            let rank = i32::try_from(rank).ok()?;
            self.loads.retain(|load| load.dp_rank == rank);
            self.sampled_at = self.loads.first()?.sampled_at.or(self.sampled_at);
            self.aggregate = None;
            self.dp_rank_count = 1;
            self.dp_rank_count_unverified |= self.loads.len() != 1;
        }
        if self.loads.is_empty() && (rank.is_some() || self.dp_rank_count <= 0) {
            return None;
        }
        Some(self)
    }

    fn mean_measured(&self, f: impl Fn(&SchedulerLoadSnapshot) -> f64) -> f64 {
        let (sum, count) = self
            .loads
            .iter()
            .filter(|l| !l.is_placeholder && !l.kv_unmeasured)
            .map(f)
            .fold((0.0, 0usize), |(s, n), r| (s + r, n + 1));
        if count == 0 {
            0.0
        } else {
            sum / count as f64
        }
    }

    /// Average token usage ratio across measured DP ranks. Returns 0.0 if none.
    pub fn effective_token_usage(&self) -> f64 {
        self.mean_measured(|l| l.token_usage)
    }

    /// Average non-evictable KV pressure across measured ranks, with the legacy fallback per rank.
    pub fn effective_kv_pressure(&self) -> f64 {
        self.mean_measured(|l| l.active_token_usage.unwrap_or(l.token_usage))
    }

    /// Total used tokens summed across all DP ranks.
    pub fn total_used_tokens(&self) -> i64 {
        self.loads.iter().map(|l| l.num_used_tokens as i64).sum()
    }

    /// Number of independently serving DP ranks verified by this report, or
    /// `None` when rank coverage is unverified (`dp_rank_count_unverified`),
    /// `dp_rank_count` is non-positive, row count differs from `dp_rank_count`,
    /// the report is a nested-gateway fleet rollup (`!ranks_are_dp_ranks()`),
    /// any row is a placeholder, or any `dp_rank` is negative or duplicated.
    pub fn verified_dp_rank_count(&self) -> Option<u32> {
        if self.dp_rank_count_unverified
            || self.dp_rank_count <= 0
            || !self.lists_every_rank()
            || !self.ranks_are_dp_ranks()
        {
            return None;
        }
        let expected = usize::try_from(self.dp_rank_count).ok()?;
        if self.loads.len() != expected
            || self
                .loads
                .iter()
                .any(|load| load.dp_rank < 0 || load.is_placeholder)
        {
            return None;
        }
        let sorted_unique = self.loads.windows(2).all(|w| w[0].dp_rank < w[1].dp_rank);
        if !sorted_unique {
            if self.loads.len() <= 16 {
                let has_dup = self.loads.iter().enumerate().any(|(i, load)| {
                    self.loads[..i]
                        .iter()
                        .any(|earlier| earlier.dp_rank == load.dp_rank)
                });
                if has_dup {
                    return None;
                }
            } else {
                let mut seen = HashSet::with_capacity(self.loads.len());
                if !self.loads.iter().all(|load| seen.insert(load.dp_rank)) {
                    return None;
                }
            }
        }
        u32::try_from(self.loads.len()).ok()
    }

    /// Sums per-rank active KV tokens across `self.loads` without re-checking
    /// rank coverage; callers that already checked [`Self::verified_dp_rank_count`]
    /// call this to avoid running the coverage check twice.
    pub fn sum_active_kv_tokens(&self) -> Option<u64> {
        self.loads.iter().try_fold(0u64, |sum, rank| {
            Some(sum.saturating_add(rank.active_kv_tokens()?))
        })
    }

    /// Total non-evictable KV tokens held by active requests summed across all
    /// DP ranks; `None` unless [`Self::verified_dp_rank_count`] succeeds and
    /// every rank reports positive KV capacity and a finite active usage ratio.
    pub fn total_active_kv_tokens(&self) -> Option<u64> {
        self.verified_dp_rank_count()?;
        self.sum_active_kv_tokens()
    }

    /// Active KV comparable at one decode rank's configured drain rate. Grouped
    /// multi-rank workers aggregate ranks behind one endpoint. TokenSpeed reads
    /// `num_resident_tokens` directly instead of scaling allocator blocks.
    ///
    /// Returns `None` for grouped workers, mismatched [`WorkerSpec::dp_rank`],
    /// unverified or incomplete reports, excluded ranks, negative running
    /// counts, invalid resident counts, missing capacity, or bad ratios. Native
    /// HTTP polls lack verified coverage and metrics scrapes lack capacity. Legacy
    /// usage must agree with running work (`0.0` when idle gives `Some(0)`);
    /// explicit active usage can measure zero or a transfer before decode.
    pub fn decode_active_kv_tokens(&self, spec: &WorkerSpec) -> Option<u32> {
        let [rank] = self.loads.as_slice() else {
            return None;
        };
        let rank_matches = match spec.dp_rank {
            Some(expected) => usize::try_from(rank.dp_rank) == Ok(expected),
            None => spec.dp_size.unwrap_or(1) == 1,
        };
        if !rank_matches || rank.verdict_excluded || rank.num_running_reqs < 0 {
            return None;
        }
        if spec.runtime_type == RuntimeType::TokenSpeed {
            self.verified_dp_rank_count()?;
            return u32::try_from(rank.num_resident_tokens?).ok();
        }
        // Active usage counts transfers before decode starts; legacy usage can include reclaimable
        // cache when idle or default to zero when omitted, so only it must agree with the running
        // count.
        let ratio = rank.active_token_usage.unwrap_or(rank.token_usage);
        if !(0.0..=1.0).contains(&ratio)
            || (rank.active_token_usage.is_none() && (ratio == 0.0) != (rank.num_running_reqs == 0))
        {
            return None;
        }
        u32::try_from(self.total_active_kv_tokens()?).ok()
    }

    /// Whether this response carries real absolute per-rank token counts
    /// (as opposed to a ratio-only snapshot synthesized from Prometheus
    /// `/metrics`, which knows KV *usage* but not token capacity).
    ///
    /// A running engine always reports its KV token capacity, so a positive
    /// `max_total_num_tokens` on any rank marks the absolute-token fields
    /// (`num_used_tokens`, `dp_rank_loads`, `total_used_tokens`) as
    /// meaningful. Callers that need absolute tokens — the DP-rank load
    /// cache — should gate on this so a ratio-only snapshot is not read as
    /// "0 tokens used", and on [`Self::ranks_are_dp_ranks`] so a fleet
    /// rollup is not read as one engine's ranks.
    pub fn has_absolute_token_data(&self) -> bool {
        self.loads.iter().any(|l| l.max_total_num_tokens > 0)
    }

    /// Total queued (waiting, uncached) tokens summed across all DP ranks.
    pub fn total_waiting_uncached_tokens(&self) -> i64 {
        self.loads
            .iter()
            .map(|l| l.num_waiting_uncached_tokens as i64)
            .sum()
    }

    /// The ranks whose counts are current. A rank a newer poll left out and
    /// that has not pushed since is on file but in no load reading: the
    /// busy test, the report served onward and the load limits skip it. The
    /// `total_*` sums here still add every row.
    pub fn current_ranks(&self) -> impl Iterator<Item = &SchedulerLoadSnapshot> {
        self.loads.iter().filter(|rank| !rank.verdict_excluded)
    }

    /// Whether the report lists at least one entry and as many as the ranks it
    /// states: a report short of a rank states no whole-worker sum.
    pub fn lists_every_rank(&self) -> bool {
        !self.loads.is_empty()
            && self.loads.len() >= usize::try_from(self.dp_rank_count).unwrap_or(0)
    }

    /// Resident context tokens summed across all DP ranks; `None` unless
    /// every rank reports them. A report that lists fewer entries than the
    /// ranks it states answers `None` too, ahead of any sum: the ranks it
    /// leaves out are in none. The sum is exact in any order of the ranks,
    /// in a count wider than a rank's: a sum past either end of what the
    /// answer holds reads as that end, and nothing wraps.
    pub fn total_resident_tokens(&self) -> Option<i64> {
        if !self.lists_every_rank() {
            return None;
        }
        let mut total = 0i64;
        for load in &self.loads {
            match total.checked_add(load.num_resident_tokens?) {
                Some(sum) => total = sum,
                None => return self.wide_total_resident_tokens(),
            }
        }
        Some(total)
    }

    /// [`Self::total_resident_tokens`] for a report whose running sum left
    /// the ranks' width: the whole sum in a wider count, held at the nearer
    /// end of what the answer holds.
    #[cold]
    fn wide_total_resident_tokens(&self) -> Option<i64> {
        let total = self.loads.iter().try_fold(0i128, |sum, load| {
            Some(sum + i128::from(load.num_resident_tokens?))
        })?;
        Some(i64::try_from(total).unwrap_or(if total < 0 { i64::MIN } else { i64::MAX }))
    }

    /// Total running requests summed across all DP ranks.
    pub fn total_running_reqs(&self) -> i64 {
        self.loads.iter().map(|l| l.num_running_reqs as i64).sum()
    }

    /// Total waiting (queued) requests summed across all DP ranks.
    pub fn total_waiting_reqs(&self) -> i64 {
        self.loads.iter().map(|l| l.num_waiting_reqs as i64).sum()
    }

    /// Total generation throughput (tokens/s) summed across all DP ranks.
    pub fn total_gen_throughput(&self) -> f64 {
        self.loads.iter().map(|l| l.gen_throughput).sum()
    }

    /// Whether these ranks are one engine's DP ranks rather than a
    /// gateway's fleet rollup, where every entry names its own `worker`.
    ///
    /// `dp_rank` is only unique within an engine, so a rollup repeats
    /// `dp_rank: 0` once per non-DP worker. Callers that key by rank — the
    /// DP-rank load cache — must gate on this, or one worker's entry
    /// overwrites another's.
    pub fn ranks_are_dp_ranks(&self) -> bool {
        self.loads.iter().all(|l| l.worker.is_none())
    }

    /// Whether one engine's answer holds a row for every one of its `ranks`,
    /// so that [`Self::for_dp_rank`] finds each rank's own report in it.
    pub fn names_dp_ranks(&self, ranks: usize) -> bool {
        self.ranks_are_dp_ranks()
            && (0..ranks).all(|rank| {
                self.loads
                    .iter()
                    .any(|load| usize::try_from(load.dp_rank) == Ok(rank))
            })
    }

    pub fn dp_rank_loads(&self) -> HashMap<isize, isize> {
        let mut map = HashMap::new();
        for snapshot in &self.loads {
            map.insert(snapshot.dp_rank as isize, snapshot.num_used_tokens as isize);
        }
        map
    }

    /// Aggregate current rows (`!verdict_excluded`) by `dp_rank` for per-rank
    /// `smg_engine_*` gauge export.
    pub fn rank_load_metrics(&self) -> BTreeMap<i32, RankLoadMetrics<'_>> {
        #[derive(Default)]
        struct PdAcc {
            latency: (f64, usize),
            speed: (f64, usize),
            prefill_queue: Option<i64>,
            decode_queue: Option<i64>,
        }

        #[derive(Default)]
        struct RankAcc<'a> {
            running: i64,
            waiting: i64,
            token_usage: f64,
            weighted_usage: f64,
            gen_throughput: f64,
            cache_hit_rate: f64,
            kv_capacity_tokens: i64,
            sized_rows: usize,
            rows: usize,
            pd: Vec<(&'a str, PdAcc)>,
        }

        let add_mean = |acc: &mut (f64, usize), value: Option<f64>| {
            if let Some(v) = value {
                acc.0 += v;
                acc.1 += 1;
            }
        };
        let add_sum = |acc: &mut Option<i64>, value: Option<i32>| {
            if let Some(v) = value {
                *acc = Some(acc.unwrap_or(0) + i64::from(v));
            }
        };

        let mut ranks = BTreeMap::<i32, RankAcc<'_>>::new();
        for row in self.current_ranks() {
            let agg = ranks.entry(row.dp_rank).or_default();
            agg.running += i64::from(row.num_running_reqs);
            agg.waiting += i64::from(row.num_waiting_reqs);
            agg.token_usage += row.token_usage;
            agg.gen_throughput += row.gen_throughput;
            agg.cache_hit_rate += row.cache_hit_rate;
            if row.max_total_num_tokens > 0 {
                agg.kv_capacity_tokens += i64::from(row.max_total_num_tokens);
                agg.weighted_usage += row.token_usage * f64::from(row.max_total_num_tokens);
                agg.sized_rows += 1;
            }
            agg.rows += 1;

            if let Some(role) = row.disagg_mode.as_deref().filter(|_| {
                row.kv_transfer_latency_ms.is_some()
                    || row.kv_transfer_speed_gb_s.is_some()
                    || row.prefill_queue_reqs.is_some()
                    || row.decode_queue_reqs.is_some()
            }) {
                let idx = match agg.pd.binary_search_by_key(&role, |(r, _)| *r) {
                    Ok(i) => i,
                    Err(i) => {
                        agg.pd.insert(i, (role, PdAcc::default()));
                        i
                    }
                };
                let pd = &mut agg.pd[idx].1;
                add_mean(&mut pd.latency, row.kv_transfer_latency_ms);
                add_mean(&mut pd.speed, row.kv_transfer_speed_gb_s);
                add_sum(&mut pd.prefill_queue, row.prefill_queue_reqs);
                add_sum(&mut pd.decode_queue, row.decode_queue_reqs);
            }
        }

        let mean = |(sum, count): (f64, usize)| match count {
            0 => None,
            1 => Some(sum),
            n => Some(sum / n as f64),
        };

        ranks
            .into_iter()
            .map(|(rank, agg)| {
                let all_sized = agg.sized_rows == agg.rows;
                let (token_usage, cache_hit_rate) = if agg.rows == 1 {
                    (agg.token_usage, agg.cache_hit_rate)
                } else {
                    let rows = agg.rows as f64;
                    let usage = if all_sized {
                        agg.weighted_usage / agg.kv_capacity_tokens as f64
                    } else {
                        agg.token_usage / rows
                    };
                    (usage, agg.cache_hit_rate / rows)
                };
                let pd = agg
                    .pd
                    .into_iter()
                    .map(|(role, pd)| RankPdLoad {
                        role,
                        kv_transfer_latency_ms: mean(pd.latency),
                        kv_transfer_speed_gb_s: mean(pd.speed),
                        prefill_queue_reqs: pd.prefill_queue,
                        decode_queue_reqs: pd.decode_queue,
                    })
                    .collect();
                (
                    rank,
                    RankLoadMetrics {
                        num_running_reqs: agg.running,
                        num_waiting_reqs: agg.waiting,
                        token_usage,
                        gen_throughput: agg.gen_throughput,
                        cache_hit_rate,
                        kv_capacity_tokens: all_sized.then_some(agg.kv_capacity_tokens),
                        pd,
                    },
                )
            })
            .collect()
    }
}

/// Aggregated disaggregation gauges for one `(dp_rank, disagg_mode)` pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankPdLoad<'a> {
    pub role: &'a str,
    pub kv_transfer_latency_ms: Option<f64>,
    pub kv_transfer_speed_gb_s: Option<f64>,
    pub prefill_queue_reqs: Option<i64>,
    pub decode_queue_reqs: Option<i64>,
}

/// Per-rank engine load gauges aggregated across current rows sharing a rank.
#[derive(Debug, Clone, PartialEq)]
pub struct RankLoadMetrics<'a> {
    pub num_running_reqs: i64,
    pub num_waiting_reqs: i64,
    pub token_usage: f64,
    pub gen_throughput: f64,
    pub cache_hit_rate: f64,
    pub kv_capacity_tokens: Option<i64>,
    pub pd: Vec<RankPdLoad<'a>>,
}

#[cfg(feature = "axum")]
impl IntoResponse for FlushCacheResult {
    fn into_response(self) -> Response {
        let status = if self.failed.is_empty() {
            StatusCode::OK
        } else {
            StatusCode::PARTIAL_CONTENT
        };

        let mut body = json!({
            "status": if self.failed.is_empty() { "success" } else { "partial_success" },
            "message": self.message,
            "workers_flushed": self.successful.len(),
            "total_http_workers": self.http_workers,
            "total_grpc_workers": self.grpc_workers,
            "total_zmq_workers_skipped": self.zmq_workers,
            "total_workers": self.total_workers
        });

        if !self.failed.is_empty() {
            body["successful"] = json!(self.successful);
            body["failed"] = json!(self
                .failed
                .into_iter()
                .map(|(url, err)| json!({"worker": url, "error": err}))
                .collect::<Vec<_>>());
        }

        (status, Json(body)).into_response()
    }
}

#[cfg(feature = "axum")]
impl IntoResponse for ProfileResult {
    fn into_response(self) -> Response {
        let status = if self.total_workers == 0 {
            StatusCode::NOT_FOUND
        } else if self.failed.is_empty() {
            StatusCode::OK
        } else {
            StatusCode::PARTIAL_CONTENT
        };

        let status_str = match status {
            StatusCode::OK => "success",
            StatusCode::PARTIAL_CONTENT => "partial_success",
            _ => "error",
        };
        let mut body = json!({
            "status": status_str,
            "message": self.message,
            "workers_profiled": self.successful.len(),
            "total_workers": self.total_workers
        });

        if !self.failed.is_empty() {
            body["successful"] = json!(self.successful);
            body["failed"] = json!(self
                .failed
                .into_iter()
                .map(|(url, err)| json!({"worker": url, "error": err}))
                .collect::<Vec<_>>());
        }

        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod worker_type_tests {
    use super::WorkerType;

    #[test]
    fn as_str_matches_display_serde_and_from_str() {
        for worker_type in [
            WorkerType::Regular,
            WorkerType::Prefill,
            WorkerType::Decode,
            WorkerType::Encode,
        ] {
            assert_eq!(worker_type.to_string(), worker_type.as_str());
            assert_eq!(
                serde_json::to_value(worker_type).unwrap(),
                worker_type.as_str()
            );
            assert_eq!(worker_type.as_str().parse(), Ok(worker_type));
        }
    }
}

#[cfg(test)]
mod connection_mode_tests {
    use super::ConnectionMode;

    #[test]
    fn as_str_matches_display_and_serde() {
        for mode in [
            ConnectionMode::Http,
            ConnectionMode::Grpc,
            ConnectionMode::Zmq,
        ] {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(serde_json::to_value(mode).unwrap(), mode.as_str());
        }
    }

    #[test]
    fn from_url_classifies_known_schemes() {
        assert_eq!(
            ConnectionMode::from_url("ipc:///tmp/e"),
            Some(ConnectionMode::Zmq)
        );
        assert_eq!(
            ConnectionMode::from_url("tcp://10.0.0.5:31000"),
            Some(ConnectionMode::Zmq)
        );
        assert_eq!(
            ConnectionMode::from_url("grpc://h:1"),
            Some(ConnectionMode::Grpc)
        );
        assert_eq!(
            ConnectionMode::from_url("grpcs://h:1"),
            Some(ConnectionMode::Grpc)
        );
        assert_eq!(
            ConnectionMode::from_url("http://h:1"),
            Some(ConnectionMode::Http)
        );
        assert_eq!(
            ConnectionMode::from_url("https://h"),
            Some(ConnectionMode::Http)
        );
    }

    #[test]
    fn from_url_returns_none_for_bare_or_unknown() {
        assert_eq!(ConnectionMode::from_url("host:30000"), None);
        assert_eq!(ConnectionMode::from_url("ftp://host"), None);
    }
}

#[cfg(test)]
mod runtime_type_tests {
    use super::RuntimeType;

    #[test]
    fn generic_round_trips_through_str_and_serde() {
        assert_eq!(RuntimeType::Generic.as_str(), "generic");
        assert_eq!(
            "generic".parse::<RuntimeType>().unwrap(),
            RuntimeType::Generic
        );
        assert_eq!(
            serde_json::to_string(&RuntimeType::Generic).unwrap(),
            "\"generic\""
        );
        assert_eq!(
            serde_json::from_str::<RuntimeType>("\"generic\"").unwrap(),
            RuntimeType::Generic
        );
    }

    #[test]
    fn generic_counts_as_specified() {
        assert!(RuntimeType::Generic.is_specified());
    }
}

#[cfg(test)]
mod worker_status_tests {
    use super::WorkerStatus;

    #[test]
    fn test_try_from_u8_draining() {
        assert_eq!(WorkerStatus::try_from_u8(4), Some(WorkerStatus::Draining));
    }

    #[test]
    fn test_try_from_u8_unknown_returns_none() {
        assert_eq!(WorkerStatus::try_from_u8(5), None);
        assert_eq!(WorkerStatus::try_from_u8(255), None);
    }

    #[test]
    fn test_from_u8_draining() {
        assert_eq!(WorkerStatus::from_u8(4), WorkerStatus::Draining);
    }

    #[test]
    fn test_display_draining_is_snake_case() {
        assert_eq!(WorkerStatus::Draining.to_string(), "draining");
    }

    #[test]
    fn test_serde_round_trip_draining() {
        let s = serde_json::to_string(&WorkerStatus::Draining).unwrap();
        assert_eq!(s, "\"draining\"");
        let back: WorkerStatus = serde_json::from_str(&s).unwrap();
        assert_eq!(back, WorkerStatus::Draining);
    }

    #[test]
    fn test_draining_is_not_routable() {
        assert!(!WorkerStatus::Draining.is_routable());
    }

    #[test]
    fn test_only_ready_is_routable() {
        for s in [
            WorkerStatus::Pending,
            WorkerStatus::Ready,
            WorkerStatus::NotReady,
            WorkerStatus::Failed,
            WorkerStatus::Draining,
        ] {
            assert_eq!(s.is_routable(), s == WorkerStatus::Ready, "{s:?}");
        }
    }
}

#[cfg(test)]
mod health_check_drain_settle_tests {
    use super::{HealthCheckConfig, HealthCheckUpdate};

    #[test]
    fn test_default_drain_settle_secs_is_5() {
        assert_eq!(HealthCheckConfig::default().drain_settle_secs, 5);
    }

    #[test]
    fn test_health_check_update_overrides_drain_settle_secs() {
        let base = HealthCheckConfig::default();
        let update = HealthCheckUpdate {
            drain_settle_secs: Some(30),
            ..Default::default()
        };
        let merged = update.apply_to(&base);
        assert_eq!(merged.drain_settle_secs, 30);
    }

    #[test]
    fn test_health_check_update_keeps_default_when_unset() {
        let base = HealthCheckConfig {
            drain_settle_secs: 12,
            ..Default::default()
        };
        let update = HealthCheckUpdate::default();
        assert_eq!(update.apply_to(&base).drain_settle_secs, 12);
    }

    #[test]
    fn test_health_check_update_is_empty_includes_drain_settle_secs() {
        let mut update = HealthCheckUpdate::default();
        assert!(update.is_empty());
        update.drain_settle_secs = Some(3);
        assert!(!update.is_empty());
    }

    #[test]
    fn test_health_check_config_deserialize_omitted_uses_default() {
        let json = r#"{
            "timeout_secs": 30,
            "check_interval_secs": 60,
            "success_threshold": 2,
            "failure_threshold": 3
        }"#;
        let cfg: HealthCheckConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.drain_settle_secs, 5);
    }

    #[test]
    fn test_health_check_config_defaults_and_empty_json_use_shared_timeout() {
        let expected = HealthCheckConfig {
            timeout_secs: 5,
            check_interval_secs: 60,
            success_threshold: 2,
            failure_threshold: 3,
            disable_health_check: false,
            drain_settle_secs: 5,
        };
        assert_eq!(HealthCheckConfig::DEFAULT, expected);
        assert_eq!(HealthCheckConfig::default(), expected);
        let from_empty: HealthCheckConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, expected);
    }
}

#[cfg(test)]
mod overload_update_tests {
    use serde_json::json;

    use super::{OverloadUpdate, WorkerSpec};

    #[test]
    fn spec_without_block_deserializes_empty_and_is_not_serialized() {
        let spec: WorkerSpec = serde_json::from_value(json!({"url": "http://w:1"})).unwrap();
        assert!(spec.overload.is_empty());

        let out = serde_json::to_value(&spec).unwrap();
        assert!(out.get("overload").is_none());
    }

    #[test]
    fn overload_block_round_trips_per_field() {
        let spec: WorkerSpec = serde_json::from_value(json!({
            "url": "http://w:1",
            "overload": {"waiting_requests": 8, "token_usage": 0.85},
        }))
        .unwrap();
        assert_eq!(spec.overload.waiting_requests, Some(8));
        assert_eq!(spec.overload.token_usage, Some(0.85));

        let out = serde_json::to_value(&spec).unwrap();
        assert_eq!(out["overload"]["waiting_requests"], 8);
        assert_eq!(out["overload"]["token_usage"], 0.85);

        let partial: WorkerSpec = serde_json::from_value(json!({
            "url": "http://w:1",
            "overload": {"token_usage": 0.9},
        }))
        .unwrap();
        assert_eq!(partial.overload.waiting_requests, None);
        assert_eq!(partial.overload.token_usage, Some(0.9));
        assert!(!partial.overload.is_empty());
    }

    #[test]
    fn is_empty_tracks_both_fields() {
        let mut update = OverloadUpdate::default();
        assert!(update.is_empty());
        update.waiting_requests = Some(1);
        assert!(!update.is_empty());
        update = OverloadUpdate {
            waiting_requests: None,
            token_usage: Some(1.0),
        };
        assert!(!update.is_empty());
    }
}

#[cfg(test)]
mod load_snapshot_tests {
    use std::{fs, path::Path};

    use super::*;

    #[test]
    fn named_values_offer_the_fixed_token_counts_independently() {
        let mut snapshot = SchedulerLoadSnapshot {
            kept: LoadTelemetry::USED_TOKENS | LoadTelemetry::TOTAL_TOKENS,
            ..Default::default()
        };
        assert!(snapshot.named_values().next().is_none());

        snapshot.num_used_tokens = 211;
        snapshot.max_total_num_tokens = 1_373;
        snapshot.kept = LoadTelemetry::TOTAL_TOKENS;
        let used = NamedValue {
            name: "kv_tokens_used".into(),
            unit: "tokens".into(),
            value: 211.0,
            age_ms: None,
        };
        assert_eq!(
            snapshot.named_values().collect::<Vec<_>>().as_slice(),
            std::slice::from_ref(&used)
        );

        snapshot.kept = LoadTelemetry::empty();
        let capacity = NamedValue {
            name: "kv_tokens_capacity".into(),
            unit: "tokens".into(),
            value: 1_373.0,
            age_ms: None,
        };
        let values: Vec<_> = snapshot.named_values().collect();
        assert_eq!(values, [used, capacity.clone()]);
        let again: Vec<_> = snapshot.named_values().collect();
        assert!(values.iter().zip(&again).all(|(first, second)| {
            Arc::ptr_eq(&first.name, &second.name) && Arc::ptr_eq(&first.unit, &second.unit)
        }));
        assert!(Arc::ptr_eq(&values[0].unit, &values[1].unit));

        snapshot.num_used_tokens = 0;
        let idle = NamedValue {
            value: 0.0,
            ..values[0].clone()
        };
        assert_eq!(
            snapshot.named_values().collect::<Vec<_>>(),
            [idle, capacity]
        );
        snapshot.max_total_num_tokens = 0;
        assert!(snapshot.named_values().next().is_none());
    }

    #[test]
    fn the_offer_reads_the_mark_and_the_entrys_capacity() {
        let names = |snapshot: &SchedulerLoadSnapshot| -> Vec<String> {
            snapshot
                .named_values()
                .map(|value| value.name.to_string())
                .collect()
        };
        let entry = |capacity: i32, kept: LoadTelemetry| SchedulerLoadSnapshot {
            num_used_tokens: 211,
            max_total_num_tokens: capacity,
            kept,
            ..Default::default()
        };
        assert_eq!(
            names(&entry(1_373, LoadTelemetry::empty())),
            [KV_TOKENS_USED, KV_TOKENS_CAPACITY]
        );
        assert_eq!(
            names(&entry(1_373, LoadTelemetry::TOTAL_TOKENS)),
            [KV_TOKENS_USED]
        );
        for capacity in [0, -1] {
            assert!(names(&entry(capacity, LoadTelemetry::empty())).is_empty());
        }
        let mark = LoadTelemetry::USED_TOKENS | LoadTelemetry::MEMORY;
        let mut bounded = entry(1_373, mark);
        assert_eq!(bounded.bound_values(), 0);
        assert_eq!(bounded.kept, mark);
    }

    #[test]
    fn a_polled_rank_with_no_token_capacity_states_neither_fixed_count() {
        let names = |snapshot: &SchedulerLoadSnapshot| -> Vec<(String, f64)> {
            snapshot
                .named_values()
                .map(|value| (value.name.to_string(), value.value))
                .collect()
        };
        for used in [0, 211] {
            let mut polled = SchedulerLoadSnapshot {
                num_used_tokens: used,
                ..Default::default()
            };
            assert_eq!(polled.bound_values(), 0);
            assert!(names(&polled).is_empty(), "{used} used");
        }
        let mut polled = SchedulerLoadSnapshot {
            max_total_num_tokens: 1_373,
            ..Default::default()
        };
        assert_eq!(polled.bound_values(), 0);
        assert_eq!(
            names(&polled),
            [
                (KV_TOKENS_USED.to_owned(), 0.0),
                (KV_TOKENS_CAPACITY.to_owned(), 1_373.0)
            ]
        );
    }

    /// An entry's size. A report holds its entries until the worker's next
    /// one, a poll that several workers share copies entries for each of
    /// them but the last (the entries of the worker's own rank where an
    /// engine answers, every entry of a gateway's rollup), and a pushed
    /// report's publish copies each of its entries, so a field the entry
    /// gains is a cost of each, on the path with Grand Central and on the
    /// one without: the pin is exact. The entry's own sample instant is two
    /// words of it.
    #[test]
    fn a_load_entry_takes_the_pinned_bytes() {
        assert_eq!(size_of::<Option<std::time::Instant>>(), 16);
        assert_eq!(size_of::<SchedulerLoadSnapshot>(), 392);
    }

    /// A count the entry keeps from an older record is offered where the
    /// entry states its age, under that age, and not where it states none.
    /// A count of the entry's own record is offered with no age, whatever
    /// age the entry holds for it.
    #[test]
    fn named_values_offer_a_kept_count_under_its_age_and_none_without_one() {
        let mut snapshot = SchedulerLoadSnapshot {
            num_used_tokens: 211,
            max_total_num_tokens: 1_373,
            ..Default::default()
        };
        let offered = |snapshot: &SchedulerLoadSnapshot| -> Vec<(String, f64, Option<u32>)> {
            snapshot
                .named_values()
                .map(|value| (value.name.to_string(), value.value, value.age_ms))
                .collect()
        };
        let used = |age| (KV_TOKENS_USED.to_owned(), 211.0, age);
        let capacity = |age| (KV_TOKENS_CAPACITY.to_owned(), 1_373.0, age);
        assert_eq!(offered(&snapshot), [used(None), capacity(None)]);
        snapshot.kept = LoadTelemetry::USED_TOKENS;
        assert_eq!(offered(&snapshot), [capacity(None)]);
        snapshot.kept = LoadTelemetry::USED_TOKENS | LoadTelemetry::TOTAL_TOKENS;
        assert!(offered(&snapshot).is_empty());
        snapshot.kept_used_tokens_age_ms = Some(40);
        assert_eq!(offered(&snapshot), [used(Some(40))]);
        snapshot.kept_total_tokens_age_ms = Some(0);
        assert_eq!(offered(&snapshot), [used(Some(40)), capacity(Some(0))]);
        snapshot.kept = LoadTelemetry::TOTAL_TOKENS;
        assert_eq!(offered(&snapshot), [used(None), capacity(Some(0))]);
        snapshot.values = vec![NamedValue {
            name: KV_TOKENS_CAPACITY.into(),
            unit: "tokens".into(),
            value: 9.0,
            age_ms: None,
        }];
        assert_eq!(
            offered(&snapshot),
            [(KV_TOKENS_CAPACITY.to_owned(), 9.0, None), used(None)]
        );
        let json = serde_json::to_value(&snapshot).unwrap();
        assert_eq!(json["num_used_tokens"], 211);
        assert_eq!(json["max_total_num_tokens"], 1_373);
        for key in [
            "kept",
            "kept_used_tokens_age_ms",
            "kept_total_tokens_age_ms",
        ] {
            assert!(json.get(key).is_none(), "{key}");
        }
    }

    #[test]
    fn explicit_token_values_take_precedence_over_fixed_counts() {
        for (name, other) in [
            ("kv_tokens_used", "kv_tokens_capacity"),
            ("kv_tokens_capacity", "kv_tokens_used"),
        ] {
            let value = NamedValue {
                name: name.into(),
                unit: "tokens".into(),
                value: 0.0,
                age_ms: Some(43),
            };
            let snapshot = SchedulerLoadSnapshot {
                num_used_tokens: 313,
                max_total_num_tokens: 2_812,
                values: vec![value.clone()],
                ..Default::default()
            };
            let values: Vec<_> = snapshot.named_values().collect();
            assert_eq!(values.len(), 2);
            assert_eq!(values[0], value);
            assert_eq!(&*values[1].name, other);
        }
    }

    #[test]
    fn the_snapshot_schema_matches_the_snapshot_type() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("scheduler-load.schema.json");
        let schema = schemars::schema_for!(SchedulerLoadSnapshot);
        let generated = serde_json::to_string_pretty(&schema).unwrap() + "\n";
        if std::env::var_os("WRITE_SCHEDULER_LOAD_SCHEMA").is_some() {
            fs::write(path, generated).unwrap();
        } else {
            assert_eq!(
                fs::read_to_string(path).unwrap(),
                generated,
                "scheduler-load.schema.json is stale; write it again with \
                 WRITE_SCHEDULER_LOAD_SCHEMA=1 cargo test -p smg-worker --all-features \
                 the_snapshot_schema_matches_the_snapshot_type",
            );
        }
    }
}

#[cfg(test)]
mod aggregate_rollup_tests {
    use super::{EngineAggregateMetricsSnapshot, SchedulerLoadSnapshot};

    fn rank(
        num_running_reqs: i32,
        num_waiting_reqs: i32,
        token_usage: f64,
        gen_throughput: f64,
        utilization: f64,
    ) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            num_running_reqs,
            num_waiting_reqs,
            token_usage,
            gen_throughput,
            utilization,
            ..Default::default()
        }
    }

    #[test]
    fn no_ranks_is_none_not_idle() {
        assert!(EngineAggregateMetricsSnapshot::from_ranks(&[]).is_none());
    }

    #[test]
    fn counts_sum_and_ratios_average() {
        let aggregate = EngineAggregateMetricsSnapshot::from_ranks(&[
            rank(4, 1, 0.2, 100.0, 0.3),
            rank(6, 3, 0.6, 200.0, 0.7),
        ])
        .expect("aggregate");

        assert_eq!(aggregate.total_running_reqs, 10);
        assert_eq!(aggregate.total_waiting_reqs, 4);
        assert_eq!(aggregate.total_reqs, 14);
        assert_eq!(aggregate.avg_token_usage, 0.4);
        assert_eq!(aggregate.avg_throughput, 150.0);
        assert_eq!(aggregate.avg_utilization, 0.5);
    }

    #[test]
    fn averages_round_the_way_the_engines_round() {
        // 1/3 at 4 decimals for ratios, 2 for throughput.
        let aggregate = EngineAggregateMetricsSnapshot::from_ranks(&[
            rank(0, 0, 1.0, 1.0, 1.0),
            rank(0, 0, 0.0, 0.0, 0.0),
            rank(0, 0, 0.0, 0.0, 0.0),
        ])
        .expect("aggregate");

        assert_eq!(aggregate.avg_token_usage, 0.3333);
        assert_eq!(aggregate.avg_throughput, 0.33);
        assert_eq!(aggregate.avg_utilization, 0.3333);
    }

    #[test]
    fn counts_saturate_instead_of_overflowing() {
        let aggregate = EngineAggregateMetricsSnapshot::from_ranks(&[
            rank(i32::MAX, i32::MAX, 0.0, 0.0, 0.0),
            rank(1, 1, 0.0, 0.0, 0.0),
        ])
        .expect("aggregate");

        assert_eq!(aggregate.total_running_reqs, i32::MAX);
        assert_eq!(aggregate.total_reqs, i32::MAX);
    }
}

#[cfg(test)]
mod constrained_decoding_tests {
    use super::*;

    /// A label names one of the two policies or nothing; the spec's typed
    /// value wins over the label; absent everywhere, a worker is `requested`.
    #[test]
    fn constrained_decoding_resolves_spec_then_label() {
        assert_eq!(
            ConstrainedDecoding::parse("always"),
            Ok(ConstrainedDecoding::Always)
        );
        assert_eq!(
            ConstrainedDecoding::parse(" requested "),
            Ok(ConstrainedDecoding::Requested)
        );
        assert!(ConstrainedDecoding::parse("sometimes")
            .unwrap_err()
            .contains("'requested' or 'always'"));
        assert_eq!(
            ConstrainedDecoding::from_label(None),
            ConstrainedDecoding::Requested
        );
        assert_eq!(
            ConstrainedDecoding::from_label(Some("always")),
            ConstrainedDecoding::Always
        );
        assert_eq!(
            ConstrainedDecoding::from_label(Some("sometimes")),
            ConstrainedDecoding::Requested
        );
        assert_eq!(ConstrainedDecoding::Always.as_label(), "always");

        let mut spec = WorkerSpec::new("http://w:8000");
        assert_eq!(
            ConstrainedDecoding::of(&spec),
            ConstrainedDecoding::Requested
        );
        spec.labels
            .insert(ConstrainedDecoding::LABEL.to_string(), "always".to_string());
        assert_eq!(ConstrainedDecoding::of(&spec), ConstrainedDecoding::Always);
        spec.constrained_decoding = Some(ConstrainedDecoding::Requested);
        assert_eq!(
            ConstrainedDecoding::of(&spec),
            ConstrainedDecoding::Requested
        );
    }

    /// The spec field round-trips through JSON in the label's spelling and is
    /// left out when unset.
    #[test]
    fn constrained_decoding_serializes_as_its_label_value() {
        let mut spec = WorkerSpec::new("http://w:8000");
        assert!(!serde_json::to_string(&spec)
            .unwrap()
            .contains("constrained_decoding"));
        spec.constrained_decoding = Some(ConstrainedDecoding::Always);
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(json["constrained_decoding"], "always");
        let parsed: WorkerSpec =
            serde_json::from_str(r#"{"url":"http://w:8000","constrained_decoding":"requested"}"#)
                .unwrap();
        assert_eq!(
            parsed.constrained_decoding,
            Some(ConstrainedDecoding::Requested)
        );
        assert!(serde_json::from_str::<WorkerSpec>(
            r#"{"url":"http://w:8000","constrained_decoding":"sometimes"}"#
        )
        .is_err());
    }
}

#[cfg(test)]
mod debug_tests {
    use super::{EngineDial, WorkerSpec, WorkerUpdateRequest};

    #[test]
    fn an_engine_dial_prints_no_api_key() {
        let marker = "pebble";
        let dial = EngineDial::default().with_api_key(marker);
        assert_eq!(dial.api_key(), Some(marker));
        for text in [format!("{dial:?}"), format!("{dial:#?}")] {
            assert!(!text.contains(marker), "{text}");
            assert!(text.contains("<redacted>"), "{text}");
        }
        let bare = EngineDial::default();
        assert_eq!(bare.api_key(), None);
        assert!(bare.transport_hook().is_none());
        let observed = bare
            .clone()
            .with_transport_hook(Some(std::sync::Arc::new(|_| {})));
        assert!(observed.transport_hook().is_some());
        assert_eq!(
            format!("{observed:?}"),
            "EngineDial { api_key: None, key_unsent: false }"
        );
        assert_eq!(
            format!("{bare:?}"),
            "EngineDial { api_key: None, key_unsent: false }"
        );
        for (key, expected, unsent) in [
            ("", None, false),
            ("made-up-key ", None, true),
            ("made-up-key\t", None, true),
            ("made-up\nkey", None, true),
            ("made-up\u{7f}key", None, true),
            ("made up\tkey", Some("made up\tkey"), false),
        ] {
            let dial = EngineDial::for_key(Some(key));
            assert_eq!(
                (dial.api_key(), dial.key_unsent()),
                (expected, unsent),
                "{key:?}"
            );
        }
    }

    #[test]
    fn a_spec_prints_no_api_key() {
        let marker = "pebble";
        let mut spec = WorkerSpec::new("http://worker:8000");
        spec.api_key = Some(marker.to_string());

        let compact = format!("{spec:?}");
        let pretty = format!("{spec:#?}");
        assert!(!compact.contains(marker), "{compact}");
        assert!(!pretty.contains(marker), "{pretty}");
        assert!(
            compact.contains(r#"api_key: Some("<redacted>")"#),
            "{compact}"
        );
        assert!(
            pretty.contains("api_key: Some(\n        \"<redacted>\",\n    )"),
            "{pretty}"
        );

        spec.api_key = None;
        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(text.contains("api_key: None"), "{text}");
        }
    }

    #[test]
    fn a_spec_prints_no_credential_of_its_addresses() {
        let mut spec = WorkerSpec::new("http://user:pebble@worker:8000");
        spec.dp_base_url = Some("http://cedar@worker:8001".to_string());

        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(!text.contains("pebble"), "{text}");
            assert!(!text.contains("cedar"), "{text}");
            assert!(text.contains("***@worker:8000"), "{text}");
            assert!(text.contains("***@worker:8001"), "{text}");
        }
    }

    #[test]
    fn a_spec_reads_a_rank_out_of_the_address_beside_a_base_alone() {
        let mut spec = WorkerSpec::new("http://pebble@2130706433");
        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(!text.contains("pebble"), "{text}");
        }

        spec.url = "http://cedar@worker:8000@1".to_string();
        spec.dp_base_url = Some("http://cedar@worker:8000".to_string());
        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(!text.contains("cedar"), "{text}");
            assert!(
                text.contains(r#"url: "http://***@worker:8000@1""#),
                "{text}"
            );
            assert!(text.contains(r#""http://***@worker:8000""#), "{text}");
        }

        spec.url = "http://cedar@8001@1".to_string();
        spec.dp_base_url = Some("http://cedar@8001".to_string());
        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(!text.contains("cedar"), "{text}");
            assert!(text.contains(r#"url: "http://***@8001@1""#), "{text}");
            assert!(text.contains(r#""http://***@8001""#), "{text}");
        }
    }

    #[test]
    fn a_base_beside_an_address_that_is_not_its_rank_prints_no_userinfo() {
        let mut spec = WorkerSpec::new("http://pebble@2130706433");
        spec.dp_base_url = Some("http://other:8000".to_string());
        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(!text.contains("pebble"), "{text}");
        }
    }

    #[test]
    fn a_spec_prints_a_socket_path_that_ends_like_a_rank_as_it_stands() {
        let mut spec = WorkerSpec::new("ipc:///tmp/w@0");
        spec.dp_base_url = Some("ipc:///tmp/g@00".to_string());
        assert!(!spec.url_is_ranked());
        assert_eq!(spec.redacted_url(), "ipc:///tmp/w@0");
        for text in [format!("{spec:?}"), format!("{spec:#?}")] {
            assert!(text.contains(r#"url: "ipc:///tmp/w@0""#), "{text}");
            assert!(text.contains(r#""ipc:///tmp/g@00""#), "{text}");
            assert!(!text.contains("unparsable"), "{text}");
        }
    }

    #[test]
    fn a_spec_ranks_the_address_that_is_its_base_and_digits_alone() {
        let mut spec = WorkerSpec::new("http://worker:8000@1");
        assert!(!spec.url_is_ranked());
        assert_eq!(spec.redacted_url(), "http://***@1");
        spec.dp_base_url = Some("http://worker:8000".to_string());
        assert!(spec.url_is_ranked());
        assert_eq!(spec.redacted_url(), "http://worker:8000@1");
        for url in [
            "http://worker:8000",
            "http://worker:8000@",
            "http://worker:8000@1a",
            "http://worker:80001@1",
            "http://other:8000@1",
        ] {
            spec.url = url.to_string();
            assert!(!spec.url_is_ranked(), "{url}");
        }
        spec.url = "http://cedar@worker:8000@12".to_string();
        spec.dp_base_url = Some("http://cedar@worker:8000".to_string());
        assert!(spec.url_is_ranked());
        assert_eq!(spec.redacted_url(), "http://***@worker:8000@12");
        let plain = WorkerSpec::new("http://Worker:8080/");
        assert_eq!(plain.redacted_url(), "http://Worker:8080/");
        let token = WorkerSpec::new("http://pebble@2130706433");
        assert_eq!(token.redacted_url(), "http://***@2130706433");
    }

    #[test]
    fn a_key_rotation_request_prints_no_api_key() {
        let marker = "cedar";
        let mut request = WorkerUpdateRequest {
            priority: Some(73),
            cost: None,
            labels: None,
            api_key: Some(marker.to_string()),
            health: None,
        };

        let compact = format!("{request:?}");
        let pretty = format!("{request:#?}");
        assert!(!compact.contains(marker), "{compact}");
        assert!(!pretty.contains(marker), "{pretty}");
        assert!(
            compact.contains(r#"api_key: Some("<redacted>")"#),
            "{compact}"
        );
        assert!(
            pretty.contains("api_key: Some(\n        \"<redacted>\",\n    )"),
            "{pretty}"
        );

        request.api_key = None;
        let expected = "WorkerUpdateRequest { priority: Some(73), cost: None, labels: None, api_key: None, health: None }";
        assert_eq!(format!("{request:?}"), expected);
        let pretty = format!("{request:#?}");
        assert!(pretty.contains("api_key: None"), "{pretty}");
    }

    #[test]
    fn a_spec_still_prints_its_other_fields() {
        let spec = WorkerSpec {
            priority: 73,
            ..WorkerSpec::new("http://worker:8000")
        };

        let text = format!("{spec:?}");
        assert!(
            text.starts_with(r#"WorkerSpec { url: "http://worker:8000","#),
            "{text}"
        );
        assert!(text.contains("priority: 73"), "{text}");

        let pretty = format!("{spec:#?}");
        let field_count = pretty
            .lines()
            .filter_map(|line| line.strip_prefix("    "))
            .filter(|line| line.starts_with(|c: char| c.is_ascii_lowercase()))
            .count();
        assert_eq!(field_count, 30);
    }
}

#[cfg(test)]
mod active_kv_and_rank_coverage_tests {
    use super::{RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerSpec};

    /// The decode floor needs one comparable report, including a measured zero.
    #[test]
    fn decode_active_kv_requires_a_verified_single_worker_measurement() {
        let mut spec = WorkerSpec::new("http://decode:1");
        let mut load = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![rank(0, 100_000, 75_000, 0.75, Some(0.25))],
            ..Default::default()
        };
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(25_000));
        load.loads[0].active_token_usage = None;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].token_usage = 0.0;
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(0));
        load.loads[0].token_usage = 0.75;
        load.loads[0].active_token_usage = Some(0.25);
        load.loads[0].num_running_reqs = 3;
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(25_000));
        load.loads[0].active_token_usage = Some(0.0);
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(0));
        load.loads[0].active_token_usage = None;
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(75_000));
        for ratio in [0.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            load.loads[0].token_usage = ratio;
            assert_eq!(load.decode_active_kv_tokens(&spec), None);
        }
        load.loads[0].token_usage = 0.75;
        load.dp_rank_count_unverified = true;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.dp_rank_count_unverified = false;
        load.loads[0].verdict_excluded = true;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].verdict_excluded = false;
        spec.runtime_type = RuntimeType::TokenSpeed;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        spec.runtime_type = RuntimeType::Vllm;
        spec.dp_rank = Some(0);
        spec.dp_size = Some(4);
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(75_000));
        spec.dp_rank = Some(1);
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        spec.dp_rank = None;
        spec.dp_size = Some(2);
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
    }

    #[test]
    fn decode_active_kv_measures_pinned_dp_ranks_and_rejects_mismatches() {
        let whole = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: vec![
                rank(0, 128_000, 83_200, 0.70, Some(0.65)),
                rank(1, 128_000, 3_840, 0.20, Some(0.03)),
                rank(2, 128_000, 32_000, 0.40, Some(0.25)),
                rank(3, 128_000, 0, 0.10, Some(0.0)),
            ],
            ..Default::default()
        };
        let expected = [83_200, 3_840, 32_000, 0];
        for (dp_rank, tokens) in expected.into_iter().enumerate() {
            let mut spec = WorkerSpec::new(format!("grpc://decode:50051@{dp_rank}"));
            spec.dp_rank = Some(dp_rank);
            spec.dp_size = Some(4);
            let projected = whole.clone().for_dp_rank(Some(dp_rank)).unwrap();
            assert_eq!(projected.decode_active_kv_tokens(&spec), Some(tokens));
            // An unprojected multi-rank response stays rejected even for a pinned worker.
            assert_eq!(whole.decode_active_kv_tokens(&spec), None);
        }

        // Global rank IDs beyond local dp_size (e.g. multi-frontend vLLM) still match by rank.
        let mut global_spec = WorkerSpec::new("grpc://decode:50051@2");
        global_spec.runtime_type = RuntimeType::Vllm;
        global_spec.dp_rank = Some(2);
        global_spec.dp_size = Some(2);
        let projected_rank2 = whole.clone().for_dp_rank(Some(2)).unwrap();
        assert_eq!(
            projected_rank2.decode_active_kv_tokens(&global_spec),
            Some(32_000)
        );

        // Wrong rank, unprojected dp_rank_count, placeholder, unverified, excluded, fleet rollup,
        // and TokenSpeed without resident tokens all stay rejected on pinned DP workers.
        let mut mismatch_spec = global_spec.clone();
        mismatch_spec.dp_rank = Some(1);
        assert_eq!(
            projected_rank2.decode_active_kv_tokens(&mismatch_spec),
            None
        );

        let mut wide_count = projected_rank2.clone();
        wide_count.dp_rank_count = 4;
        assert_eq!(wide_count.decode_active_kv_tokens(&global_spec), None);

        let mut placeholder = projected_rank2.clone();
        placeholder.loads[0].is_placeholder = true;
        assert_eq!(placeholder.decode_active_kv_tokens(&global_spec), None);

        let mut unverified = projected_rank2.clone();
        unverified.dp_rank_count_unverified = true;
        assert_eq!(unverified.decode_active_kv_tokens(&global_spec), None);

        let mut excluded = projected_rank2.clone();
        excluded.loads[0].verdict_excluded = true;
        assert_eq!(excluded.decode_active_kv_tokens(&global_spec), None);

        let mut rollup = projected_rank2.clone();
        rollup.loads[0].worker = Some("grpc://downstream:50051".to_string());
        assert_eq!(rollup.decode_active_kv_tokens(&global_spec), None);

        let mut tokenspeed = global_spec;
        tokenspeed.runtime_type = RuntimeType::TokenSpeed;
        assert_eq!(projected_rank2.decode_active_kv_tokens(&tokenspeed), None);
    }

    #[test]
    fn tokenspeed_decode_active_kv_reads_resident_tokens_and_guards_bounds() {
        let mut spec = WorkerSpec::new("grpc://decode:50051");
        spec.runtime_type = RuntimeType::TokenSpeed;
        let mut load = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2,
                num_resident_tokens: Some(12_345),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(12_345));

        load.loads[0].num_running_reqs = 0;
        load.loads[0].num_resident_tokens = Some(0);
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(0));

        load.loads[0].num_running_reqs = 2;
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(0));

        load.loads[0].num_running_reqs = 0;
        load.loads[0].num_resident_tokens = Some(4_096);
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(4_096));

        load.loads[0].num_resident_tokens = Some(i64::from(u32::MAX));
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(u32::MAX));

        for invalid in [
            None,
            Some(-1),
            Some(i64::MIN),
            Some(i64::from(u32::MAX) + 1),
            Some(i64::MAX),
        ] {
            load.loads[0].num_resident_tokens = invalid;
            load.loads[0].max_total_num_tokens = 100_000;
            load.loads[0].token_usage = 0.75;
            load.loads[0].active_token_usage = Some(0.5);
            assert_eq!(
                load.decode_active_kv_tokens(&spec),
                None,
                "invalid resident tokens: {invalid:?}"
            );
        }

        load.loads[0].num_resident_tokens = Some(12_345);
        load.loads[0].num_running_reqs = -1;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].num_running_reqs = 1;
        assert_eq!(load.decode_active_kv_tokens(&spec), Some(12_345));

        load.dp_rank_count_unverified = true;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.dp_rank_count_unverified = false;

        load.dp_rank_count = 0;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.dp_rank_count = 2;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.dp_rank_count = 1;

        load.loads[0].is_placeholder = true;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].is_placeholder = false;

        load.loads[0].verdict_excluded = true;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].verdict_excluded = false;

        load.loads[0].dp_rank = -1;
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].dp_rank = 0;

        load.loads[0].worker = Some("grpc://downstream:50051".to_string());
        assert_eq!(load.decode_active_kv_tokens(&spec), None);
        load.loads[0].worker = None;

        assert_eq!(
            WorkerLoadResponse::default().decode_active_kv_tokens(&spec),
            None
        );

        for runtime in [RuntimeType::Sglang, RuntimeType::Vllm, RuntimeType::Trtllm] {
            let mut other = WorkerSpec::new("grpc://decode:50051");
            other.runtime_type = runtime;
            assert_eq!(load.decode_active_kv_tokens(&other), Some(50_000));
            let mut no_cap = load.clone();
            no_cap.loads[0].max_total_num_tokens = 0;
            assert_eq!(no_cap.decode_active_kv_tokens(&other), None);
        }
    }

    #[test]
    fn tokenspeed_decode_active_kv_measures_pinned_dp_ranks_and_rejects_partial_or_grouped() {
        let mut whole = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: vec![
                rank(0, 0, 0, 0.40, None),
                rank(1, 0, 0, 0.0, None),
                rank(2, 0, 0, 0.25, None),
                rank(3, 128_000, 32_000, 0.25, Some(0.25)),
            ],
            ..Default::default()
        };
        let residents = [Some(83_200), Some(0), Some(32_000), None];
        for (snap, resident) in whole.loads.iter_mut().zip(residents) {
            snap.num_resident_tokens = resident;
        }

        let expected = [Some(83_200), Some(0), Some(32_000), None];
        for (dp_rank, tokens) in expected.into_iter().enumerate() {
            let mut spec = WorkerSpec::new(format!("grpc://decode:50051@{dp_rank}"));
            spec.runtime_type = RuntimeType::TokenSpeed;
            spec.dp_rank = Some(dp_rank);
            spec.dp_size = Some(4);
            let projected = whole.clone().for_dp_rank(Some(dp_rank)).unwrap();
            assert_eq!(projected.decode_active_kv_tokens(&spec), tokens);
            assert_eq!(whole.decode_active_kv_tokens(&spec), None);
        }

        let mut global_spec = WorkerSpec::new("grpc://decode:50051@2");
        global_spec.runtime_type = RuntimeType::TokenSpeed;
        global_spec.dp_rank = Some(2);
        global_spec.dp_size = Some(2);
        let projected_rank2 = whole.clone().for_dp_rank(Some(2)).unwrap();
        assert_eq!(
            projected_rank2.decode_active_kv_tokens(&global_spec),
            Some(32_000)
        );

        let mut grouped = WorkerSpec::new("grpc://decode:50051");
        grouped.runtime_type = RuntimeType::TokenSpeed;
        grouped.dp_size = Some(4);
        assert_eq!(projected_rank2.decode_active_kv_tokens(&grouped), None);
        assert_eq!(whole.decode_active_kv_tokens(&grouped), None);

        let mut mismatch = global_spec.clone();
        mismatch.dp_rank = Some(1);
        assert_eq!(projected_rank2.decode_active_kv_tokens(&mismatch), None);

        let mut wide_count = projected_rank2.clone();
        wide_count.dp_rank_count = 4;
        assert_eq!(wide_count.decode_active_kv_tokens(&global_spec), None);

        let mut unverified = whole.clone();
        unverified.dp_rank_count_unverified = true;
        let unverified_rank2 = unverified.for_dp_rank(Some(2)).unwrap();
        assert_eq!(unverified_rank2.decode_active_kv_tokens(&global_spec), None);

        let mut partial = whole;
        partial.loads.pop();
        assert!(partial.for_dp_rank(Some(3)).is_none());
    }

    fn rank(
        dp_rank: i32,
        capacity: i32,
        used: i32,
        token_usage: f64,
        active_token_usage: Option<f64>,
    ) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank,
            max_total_num_tokens: capacity,
            num_used_tokens: used,
            token_usage,
            active_token_usage,
            ..Default::default()
        }
    }

    #[test]
    fn active_kv_tokens_prefers_active_usage_and_clamps() {
        for (snap, expected) in [
            (rank(0, 100_000, 75_000, 0.75, Some(0.0)), Some(0)),
            (rank(0, 100_000, 75_000, 0.75, Some(0.25)), Some(25_000)),
            (rank(0, 100_000, 75_000, 0.75, Some(1.5)), Some(100_000)),
            (rank(0, 100_000, 75_000, 0.75, None), Some(75_000)),
            // Fresh core `token_usage` (`0.0`) wins over stale kept `num_used_tokens`,
            // and negative float noise clamps to `0` matching `effective_kv_pressure`.
            (rank(0, 100_000, 42_000, 0.0, None), Some(0)),
            (rank(0, 0, 0, 0.5, Some(0.5)), None),
            (rank(0, 100_000, 10_000, 0.1, Some(-0.01)), Some(0)),
            (rank(0, 100_000, 10_000, f64::NAN, None), None),
            (rank(0, 100_000, 10_000, 0.1, Some(f64::INFINITY)), None),
            (rank(0, 100_000, 10_000, f64::NEG_INFINITY, None), None),
        ] {
            assert_eq!(snap.active_kv_tokens(), expected, "{snap:?}");
        }
    }

    #[test]
    fn verified_dp_rank_count_and_total_active_kv_tokens_require_complete_unique_ranks() {
        let complete = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                rank(1, 100_000, 40_000, 0.4, Some(0.3)),
                rank(0, 100_000, 80_000, 0.8, Some(0.5)),
            ],
            ..Default::default()
        };
        assert_eq!(complete.verified_dp_rank_count(), Some(2));
        assert_eq!(complete.total_active_kv_tokens(), Some(80_000));

        let mut unverified = complete.clone();
        unverified.dp_rank_count_unverified = true;
        assert_eq!(unverified.verified_dp_rank_count(), None);
        assert_eq!(unverified.total_active_kv_tokens(), None);

        let mut partial = complete.clone();
        partial.loads.pop();
        assert_eq!(partial.verified_dp_rank_count(), None);

        let mut duplicate = complete.clone();
        duplicate.loads[0].dp_rank = 0;
        assert_eq!(duplicate.verified_dp_rank_count(), None);

        let mut negative = complete.clone();
        negative.loads[0].dp_rank = -1;
        assert_eq!(negative.verified_dp_rank_count(), None);

        let scoped = complete.clone().for_dp_rank(Some(1)).expect("rank 1");
        assert_eq!(scoped.verified_dp_rank_count(), Some(1));
        assert_eq!(scoped.total_active_kv_tokens(), Some(30_000));
        assert!(complete.for_dp_rank(Some(9)).is_none());
        let dup_scoped = duplicate.for_dp_rank(Some(0)).expect("dup rank 0");
        assert_eq!(dup_scoped.verified_dp_rank_count(), None);

        // Unpinned empty responses preserve a positive managed width so
        // reconciliation distinguishes missing telemetry from rank removal.
        let empty_managed = WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            ..Default::default()
        };
        let preserved = empty_managed
            .clone()
            .for_dp_rank(None)
            .expect("positive managed width survives unpinned projection");
        assert_eq!(preserved.dp_rank_count, 2);
        assert!(preserved.loads.is_empty());
        assert!(empty_managed.for_dp_rank(Some(0)).is_none());
        assert!(WorkerLoadResponse::default().for_dp_rank(None).is_none());

        assert_eq!(
            partial
                .clone()
                .for_dp_rank(Some(1))
                .unwrap()
                .verified_dp_rank_count(),
            Some(1)
        );
        assert_eq!(
            unverified
                .for_dp_rank(Some(1))
                .expect("untrusted row")
                .verified_dp_rank_count(),
            None
        );
        let mut partial_unverified = partial.clone();
        partial_unverified.dp_rank_count_unverified = true;
        assert_eq!(
            partial_unverified
                .for_dp_rank(Some(1))
                .expect("reported row")
                .verified_dp_rank_count(),
            None
        );
    }

    #[test]
    fn placeholder_and_unmeasured_ranks_do_not_dilute_kv_pressure() {
        use crate::health::overload::OverloadThresholds;

        let mut placeholder = rank(1, 100_000, 0, 0.0, None);
        placeholder.is_placeholder = true;
        let mixed = WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            loads: vec![
                rank(0, 100_000, 95_000, 0.95, Some(0.95)),
                placeholder.clone(),
            ],
            ..Default::default()
        };
        assert!((mixed.effective_kv_pressure() - 0.95).abs() < 1e-9);
        assert!((mixed.effective_token_usage() - 0.95).abs() < 1e-9);
        let thresh = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(0.90),
        };
        assert!(thresh.is_overloaded(&mixed));

        let ph_only = WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            loads: vec![placeholder],
            ..Default::default()
        };
        assert_eq!(ph_only.effective_kv_pressure(), 0.0);
        assert_eq!(ph_only.effective_token_usage(), 0.0);

        let mut unmeasured = rank(1, 0, 0, 0.0, None);
        unmeasured.kv_unmeasured = true;
        unmeasured.num_waiting_reqs = 100;
        let with_unmeasured = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                rank(0, 100_000, 95_000, 0.95, Some(0.95)),
                unmeasured.clone(),
            ],
            ..Default::default()
        };
        assert!((with_unmeasured.effective_kv_pressure() - 0.95).abs() < 1e-9);
        assert!((with_unmeasured.effective_token_usage() - 0.95).abs() < 1e-9);
        assert_eq!(with_unmeasured.total_waiting_reqs(), 100);
        assert!(thresh.is_overloaded(&with_unmeasured));
        let agg =
            super::EngineAggregateMetricsSnapshot::from_ranks(&with_unmeasured.loads).unwrap();
        assert_eq!(agg.total_waiting_reqs, 100);
        assert!((agg.avg_token_usage - 0.95).abs() < 1e-4);
        assert_eq!(unmeasured.active_kv_tokens(), None);
    }

    #[test]
    fn reported_non_finite_pressure_preserves_shared_api_for_other_backends() {
        use crate::health::overload::OverloadThresholds;

        let thresh = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(0.90),
        };
        let pos_inf = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![rank(0, 100_000, 0, f64::INFINITY, None)],
            ..Default::default()
        };
        assert_eq!(pos_inf.effective_kv_pressure(), f64::INFINITY);
        assert_eq!(pos_inf.effective_token_usage(), f64::INFINITY);
        assert!(
            thresh.is_overloaded(&pos_inf),
            "reported +inf must keep the KV overload veto active"
        );
        let nan = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![rank(0, 100_000, 0, f64::NAN, None)],
            ..Default::default()
        };
        assert!(nan.effective_kv_pressure().is_nan());
    }
}

#[cfg(test)]
mod prefill_work_tests {
    use super::*;
    #[test]
    fn rank_estimates_share_an_aggregate_clock_without_double_aging() {
        let base = std::time::Instant::now();
        let newer = base + Duration::from_secs(1);
        let mut rank = SchedulerLoadSnapshot {
            estimated_running_prefill_tokens: Some(24000.),
            estimated_prefill_token_rate: Some(8000.),
            ..Default::default()
        };
        rank.rebase_prefill_work(newer, base);
        assert_eq!(rank.estimated_running_prefill_tokens, Some(32000.));
        rank.rebase_prefill_work(base, base + Duration::from_secs(2));
        assert_eq!(rank.estimated_running_prefill_tokens, Some(16000.));
        rank.rebase_prefill_work(base + Duration::from_secs(2), base + Duration::from_secs(8));
        assert_eq!(rank.estimated_running_prefill_tokens, Some(0.));
    }
}

#[cfg(test)]
mod provider_type_tests {
    use super::*;

    #[test]
    fn from_model_name_excludes_gpt_oss_while_keeping_openai_gpt_prefixes() {
        for passthrough in [
            "gpt-oss",
            "gpt-oss-20b",
            "gpt-oss-120b",
            "GPT-OSS-20B",
            "gpt-oss:20b",
            "gpt-oss_20b",
            "gpt-oss.20b",
            "gpt-oss20b",
            "gpt-oss/20b",
            "openai/gpt-oss-120b",
            "custom-local-model",
        ] {
            assert_eq!(
                ProviderType::from_model_name(passthrough),
                None,
                "expected None for {passthrough}"
            );
        }
        assert!(is_gpt_oss_model("GPT-OSS-20B"));
        assert!(is_gpt_oss_model("openai/gpt-oss_20b"));
        assert!(!is_gpt_oss_model("gpt-ossified"));
        assert!(!is_gpt_oss_model("gpt-4o"));

        for (model, expected) in [
            ("gpt-4o", ProviderType::OpenAI),
            ("gpt-5", ProviderType::OpenAI),
            ("gpt-ossified", ProviderType::OpenAI),
            ("o1-mini", ProviderType::OpenAI),
            ("o3-mini", ProviderType::OpenAI),
            ("grok-3", ProviderType::XAI),
            ("claude-3-5-sonnet", ProviderType::Anthropic),
            ("gemini-2.5-pro", ProviderType::Gemini),
        ] {
            assert_eq!(
                ProviderType::from_model_name(model),
                Some(expected),
                "unexpected provider for {model}"
            );
        }
    }

    #[test]
    fn from_url_requires_exact_or_dot_delimited_provider_domains() {
        for unrelated in [
            "https://api.box.ai",
            "https://api.box.ai/v1",
            "https://helix.ai",
            "https://notopenai.com",
            "https://myanthropic.com",
            "https://evilgoogleapis.com",
            "https://x.ai.example.com",
            "https://.x.ai",
            "http://internal-proxy:8000",
        ] {
            assert_eq!(
                ProviderType::from_url(unrelated),
                None,
                "expected None for {unrelated}"
            );
        }

        for (url, expected) in [
            ("https://x.ai", ProviderType::XAI),
            ("https://api.x.ai", ProviderType::XAI),
            ("https://api.x.ai/v1", ProviderType::XAI),
            ("https://us.api.x.ai", ProviderType::XAI),
            ("https://API.X.AI", ProviderType::XAI),
            ("https://api.x.ai.", ProviderType::XAI),
            ("https://openai.com", ProviderType::OpenAI),
            ("https://api.openai.com", ProviderType::OpenAI),
            ("https://anthropic.com", ProviderType::Anthropic),
            ("https://api.anthropic.com", ProviderType::Anthropic),
            ("https://googleapis.com", ProviderType::Gemini),
            (
                "https://generativelanguage.googleapis.com",
                ProviderType::Gemini,
            ),
        ] {
            assert_eq!(
                ProviderType::from_url(url),
                Some(expected),
                "unexpected provider for {url}"
            );
        }
    }
}
