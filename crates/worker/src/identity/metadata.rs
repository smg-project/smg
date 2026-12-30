use std::{collections::HashMap, sync::Arc, time::Duration};

use crate::{
    health::overload::OverloadThresholds,
    identity::{
        basic::{card_by_name, index_card_names, shared_card_provider},
        endpoint::Scheme,
        error::{WorkerError, WorkerResult},
    },
    labels::{MediaRefSchemes, PeerPrefix, DECLARED_PROVIDER_LABEL},
    model_card::ModelCard,
    model_type::{Endpoint, ModelType},
    pd::pairing::PdPairing,
    worker::{
        ConnectionMode, ConstrainedDecoding, EngineDial, GrammarStart, HealthCheckConfig,
        ProviderType, TagBackend, TagVocabulary, WorkerSpec, WorkerType, WorkerUpdateRequest,
    },
    UNKNOWN_MODEL_ID,
};

/// Name index over the spec it was built from. The `Weak` pins that allocation, so a replaced
/// `WorkerMetadata::spec` never shares its address and `find` falls back to a scan.
/// The declared provider outlives the spec's cards when discovered ones replaced them.
#[derive(Debug, Clone, Default)]
pub(crate) struct SpecCardIndex(
    std::sync::Weak<WorkerSpec>,
    Arc<rustc_hash::FxHashMap<String, usize>>,
    bool,
    Option<ProviderType>,
);

impl SpecCardIndex {
    pub(crate) fn for_spec(spec: &Arc<WorkerSpec>) -> Self {
        let declared = match spec.labels.get(DECLARED_PROVIDER_LABEL) {
            Some(name) => serde_json::from_value(name.as_str().into()).ok(),
            None => shared_card_provider(spec.models.all()).cloned(),
        };
        Self(
            Arc::downgrade(spec),
            Arc::new(index_card_names(spec.models.all())),
            false,
            declared.filter(|p: &ProviderType| !p.as_str().is_empty()),
        )
    }

    pub(crate) fn declared_provider(&self) -> Option<&ProviderType> {
        self.3.as_ref()
    }

    pub(crate) fn with_discovered(mut self, discovered: bool) -> Self {
        self.2 = discovered;
        self
    }

    pub(crate) fn find<'a>(&self, spec: &'a Arc<WorkerSpec>, id: &str) -> Option<&'a ModelCard> {
        if std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(spec)) {
            card_by_name(&spec.models, &self.1, id)
        } else {
            spec.models.find(id)
        }
    }

    pub(crate) fn is_discovered(&self, spec: &Arc<WorkerSpec>) -> bool {
        self.2 && std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(spec))
    }
}

#[derive(Debug, Clone)]
pub struct WorkerMetadata {
    /// Set once at construction and not mutated afterwards.
    pub spec: Arc<WorkerSpec>,
    pub redacted_url: String,
    /// Resolved health check config (router defaults plus per-worker overrides) used at runtime;
    /// `spec.health` only stores the partial overrides from the API layer.
    pub health_config: HealthCheckConfig,
    pub health_endpoint: String,
    pub zmq_startup_timeout: Duration,
    /// `None` leaves the link's streams open for as long as the client reads them.
    pub zmq_request_timeout: Option<Duration>,
    pub overload: OverloadThresholds,
    pub http2: bool,
    pub pd_pairing: PdPairing,
    pub discovered_labels: Arc<HashMap<String, String>>,
    /// The worker's constrained-decoding labels (`constrained_decoding`,
    /// `constrained_decoding_start`, `structural_tag_vocabulary`), parsed
    /// once at construction: request building reads them for every worker
    /// of the model on every request, so nothing on a request path looks a
    /// label up.
    pub decoding: DecodingLabels,
    /// The running window the labels name
    /// (`running_window::running_window`), parsed once at construction: a
    /// pair placement asks the decode workers of the model for it on every
    /// request, so nothing on a request path looks a label up.
    pub running_window: Option<u16>,
    /// The peer the labels name, parsed once at construction: a request's path reads it.
    pub peer_prefix: Option<PeerPrefix>,
    /// Parsed once at construction: a request with media references reads it.
    pub media_ref_schemes: MediaRefSchemes,
    /// Effective bootstrap port for PD/EPD mode: the explicitly configured
    /// `spec.bootstrap_port`, else a non-zero `disaggregation_bootstrap_port`
    /// label on `Prefill` / `Encode` workers. Resolved once at construction so
    /// `spec.bootstrap_port` stays strictly the operator-configured value and
    /// label refreshes pick up port changes automatically.
    pub bootstrap_port: Option<u16>,
    pub(crate) spec_card_index: SpecCardIndex,
}

/// Engine/operator label carrying a worker's KV/embedding disaggregation bootstrap port
/// (`--disaggregation-bootstrap-port`).
pub const DISAGGREGATION_BOOTSTRAP_PORT_LABEL: &str = "disaggregation_bootstrap_port";

/// Parse a `disaggregation_bootstrap_port` label value as a non-zero `u16`.
pub fn parse_bootstrap_port_label(raw: &str) -> Option<u16> {
    raw.trim().parse::<u16>().ok().filter(|&port| port != 0)
}

/// The bootstrap port of `spec`: its configured `bootstrap_port`, else on a `Prefill` or `Encode`
/// worker a valid `disaggregation_bootstrap_port` label, a malformed one logged and skipped.
pub fn resolved_bootstrap_port(spec: &WorkerSpec, worker: &str) -> Option<u16> {
    if let Some(port) = spec.bootstrap_port {
        return Some(port);
    }
    if !matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Encode) {
        return None;
    }
    let raw = spec.labels.get(DISAGGREGATION_BOOTSTRAP_PORT_LABEL)?;
    let port = parse_bootstrap_port_label(raw);
    if port.is_none() {
        tracing::warn!(
            %worker,
            label = DISAGGREGATION_BOOTSTRAP_PORT_LABEL,
            value = %raw.chars().take(32).collect::<String>(),
            bytes = raw.len(),
            "skipped a bootstrap-port label that is not a valid port (1..=65535)"
        );
    }
    port
}

/// A worker's constrained-decoding labels as the routers read them, parsed once from its spec at
/// construction ([`WorkerMetadata::decoding`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodingLabels {
    pub policy: ConstrainedDecoding,
    pub start: GrammarStart,
    pub vocabulary: TagVocabulary,
    pub backend: TagBackend,
    /// The engine says that it compiles `vocabulary`'s current form; without the label it is only
    /// assumed to.
    pub compiles_tags: bool,
}

impl DecodingLabels {
    /// The labels of `spec`, read once.
    pub fn of(spec: &WorkerSpec) -> Self {
        let vocabulary = spec.labels.get(TagVocabulary::LABEL).map(String::as_str);
        let backend = TagBackend::from_vocabulary(vocabulary).unwrap_or_else(|| {
            TagBackend::from_label(spec.labels.get(TagBackend::LABEL).map(String::as_str))
        });
        Self {
            policy: ConstrainedDecoding::of(spec),
            start: GrammarStart::from_label(
                spec.labels.get(GrammarStart::LABEL).map(String::as_str),
            ),
            vocabulary: TagVocabulary::from_label(vocabulary),
            backend,
            compiles_tags: vocabulary == Some(TagVocabulary::XGRAMMAR_0_2_7),
        }
    }
}

/// Why a keyed gRPC worker that asks for TLS is refused.
pub const KEYED_GRPC_NEEDS_TLS: &str =
    "the gRPC worker channel does not support authenticated TLS.";

/// A keyed gRPC worker must explicitly select the plaintext worker channel.
pub const KEYED_GRPC_NEEDS_EXPLICIT_URL: &str =
    "a keyed gRPC worker needs an explicit grpc:// URL. The worker channel sends the key in clear text.";

pub(crate) const KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL: &str =
    "a keyed gRPC worker over TLS needs an explicit lowercase grpcs:// URL.";

pub(crate) const KEYED_GRPC_NEEDS_EXPLICIT_URL_WITH_TLS: &str =
    "a keyed gRPC worker needs an explicit lowercase grpcs:// (TLS) or grpc:// (clear text) URL.";

pub(crate) const KEYED_GRPC_TLS_DOWNGRADE: &str =
    "a keyed gRPC worker with a grpcs:// URL cannot dial a plaintext target.";

pub(crate) const UNSENT_KEY: &str = "the worker's API key cannot travel in a gRPC header";

#[derive(Clone, Default)]
pub(crate) struct WorkerKeyCheck {
    original: Option<Arc<str>>,
    refusal: Option<&'static str>,
}

impl WorkerKeyCheck {
    pub(crate) fn discovered_at(address: &str) -> Self {
        Self {
            original: Some(Arc::from(address)),
            refusal: None,
        }
    }

    pub(crate) fn validate_with_tls(&mut self, spec: &mut WorkerSpec, supports_tls: bool) {
        // A withheld discovery key leaves only its refusal until a caller supplies a new key.
        let Some(key) = spec.api_key.as_deref() else {
            return;
        };
        let mode = spec.key_transport();
        self.refusal = self.check_with_tls(spec, mode, key, supports_tls).err();
        if (mode == ConnectionMode::Grpc && key.is_empty())
            || (self.original.is_some() && self.refusal.is_some())
        {
            spec.api_key = None;
        }
    }

    pub(crate) fn check_with_tls(
        &self,
        spec: &WorkerSpec,
        mode: ConnectionMode,
        key: &str,
        supports_tls: bool,
    ) -> Result<(), &'static str> {
        if mode == ConnectionMode::Grpc && key.is_empty() {
            return Ok(());
        }
        if let Some(original) = &self.original {
            check_worker_key_with_tls(original, Some(mode), true, supports_tls)?;
        }
        check_worker_key_with_tls(&spec.url, Some(mode), true, supports_tls)?;
        if mode == ConnectionMode::Grpc {
            if let Some(original) = self.original.as_deref() {
                check_grpc_tls_match(original, &spec.url)?;
            }
            if let Some(base) = spec.dp_base_url.as_deref() {
                check_worker_key_with_tls(base, Some(mode), true, supports_tls)?;
                check_grpc_tls_match(&spec.url, base)?;
            }
        }
        check_grpc_header(Some(mode), Some(key))
    }

    pub(crate) fn result(&self) -> Result<(), &'static str> {
        self.refusal.map_or(Ok(()), Err)
    }
}

fn check_grpc_tls_match(source: &str, target: &str) -> Result<(), &'static str> {
    if source.starts_with("grpcs://") && !target.starts_with("grpcs://") {
        return Err(KEYED_GRPC_TLS_DOWNGRADE);
    }
    Ok(())
}

impl ConnectionMode {
    /// Whether this is gRPC with a non-empty key, so the worker cannot be advertised to hosts that
    /// receive no credentials.
    pub fn requires_local_grpc_key(self, key: Option<&str>) -> bool {
        self == Self::Grpc && key.is_some_and(|key| !key.is_empty())
    }
}

impl EngineDial {
    /// Check the original address before adding a scheme, assuming a connector without TLS. A
    /// malformed key cannot authorize an anonymous probe.
    pub fn check_grpc(&self, url: &str) -> Result<(), &'static str> {
        self.check_grpc_with_tls(url, false)
    }

    pub(crate) fn check_grpc_with_tls(
        &self,
        url: &str,
        supports_tls: bool,
    ) -> Result<(), &'static str> {
        if self.key_unsent() {
            return Err(UNSENT_KEY);
        }
        check_worker_key_with_tls(
            url,
            Some(ConnectionMode::Grpc),
            self.api_key().is_some(),
            supports_tls,
        )
    }

    pub(crate) fn check_grpc_pair_with_tls(
        &self,
        source: &str,
        target: &str,
        supports_tls: bool,
    ) -> Result<(), &'static str> {
        self.check_grpc_with_tls(source, supports_tls)?;
        self.check_grpc_with_tls(target, supports_tls)?;
        self.api_key()
            .map_or(Ok(()), |_| check_grpc_tls_match(source, target))
    }
}

fn check_grpc_header(mode: Option<ConnectionMode>, key: Option<&str>) -> Result<(), &'static str> {
    let Some(key) = key else {
        return Ok(());
    };
    if matches!(mode, None | Some(ConnectionMode::Grpc)) && EngineDial::header_rejects(key) {
        return Err(UNSENT_KEY);
    }
    Ok(())
}

impl WorkerUpdateRequest {
    /// Check that the key can travel in a gRPC header when `url` is gRPC or has no scheme, since a
    /// bare group can select gRPC ranks even when its plain registration uses HTTP.
    pub fn check_grpc_key(&self, url: &str) -> Result<(), &'static str> {
        let mode = ConnectionMode::from_url(url);
        check_grpc_header(mode, self.api_key.as_deref())
    }
}

/// Check the address and the worker's transport before sending a key, assuming a connector without
/// TLS.
pub fn check_worker_key(
    url: &str,
    mode: Option<ConnectionMode>,
    has_key: bool,
) -> Result<(), &'static str> {
    check_worker_key_with_tls(url, mode, has_key, false)
}

pub(crate) fn check_worker_key_with_tls(
    url: &str,
    mode: Option<ConnectionMode>,
    has_key: bool,
    supports_tls: bool,
) -> Result<(), &'static str> {
    if !has_key {
        return Ok(());
    }
    if url.starts_with("grpc://") {
        return match mode {
            None | Some(ConnectionMode::Grpc) => Ok(()),
            _ => Err("a grpc:// URL requires gRPC to send the API key."),
        };
    }
    if supports_tls && url.starts_with("grpcs://") {
        return match mode {
            Some(ConnectionMode::Grpc) => Ok(()),
            _ => Err("a grpcs:// URL requires gRPC to send the API key."),
        };
    }
    match (Scheme::split_from(url), mode) {
        (Some((Scheme::Grpcs, _)), _) | (Some((Scheme::Https, _)), Some(ConnectionMode::Grpc)) => {
            Err(if supports_tls {
                KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL
            } else {
                KEYED_GRPC_NEEDS_TLS
            })
        }
        (Some((Scheme::Grpc, _)), _) | (_, Some(ConnectionMode::Grpc)) => Err(if supports_tls {
            KEYED_GRPC_NEEDS_EXPLICIT_URL_WITH_TLS
        } else {
            KEYED_GRPC_NEEDS_EXPLICIT_URL
        }),
        _ => Ok(()),
    }
}

impl WorkerSpec {
    pub(crate) fn key_transport(&self) -> ConnectionMode {
        if self.url.starts_with("grpc://") {
            ConnectionMode::Grpc
        } else {
            self.connection_mode
        }
    }

    /// Check that the spec's API key, if any, may be sent over its address and transport, assuming
    /// a connector without TLS; the error says why not.
    pub fn check_key(&self) -> Result<(), &'static str> {
        self.check_key_with_tls(false)
    }

    pub(crate) fn check_key_with_tls(&self, supports_tls: bool) -> Result<(), &'static str> {
        let mode = if supports_tls && self.url.starts_with("grpcs://") {
            ConnectionMode::Grpc
        } else {
            self.key_transport()
        };
        self.api_key.as_deref().map_or(Ok(()), |key| {
            WorkerKeyCheck::default().check_with_tls(self, mode, key, supports_tls)
        })
    }
}

impl WorkerMetadata {
    /// Get the bootstrap hostname for PD mode (parsed from URL at construction time).
    pub fn bootstrap_host(&self) -> &str {
        &self.spec.bootstrap_host
    }

    /// Get the bootstrap port for PD mode.
    pub fn bootstrap_port(&self) -> Option<u16> {
        self.bootstrap_port
    }

    /// A `disaggregation_bootstrap_port` label counts only when it differs from the value discovery
    /// reported, so manifest export keeps operator overrides without pinning discovered ports.
    pub fn operator_bootstrap_port(&self) -> Option<u16> {
        if let Some(port) = self.spec.bootstrap_port {
            return Some(port);
        }
        if !matches!(
            self.spec.worker_type,
            WorkerType::Prefill | WorkerType::Encode
        ) {
            return None;
        }
        let raw = self.spec.labels.get(DISAGGREGATION_BOOTSTRAP_PORT_LABEL)?;
        if self
            .discovered_labels
            .get(DISAGGREGATION_BOOTSTRAP_PORT_LABEL)
            == Some(raw)
        {
            return None;
        }
        parse_bootstrap_port_label(raw)
    }

    /// The rank-free base used for requests. The worker's `url()` keeps the registry key.
    pub fn base_url(&self) -> &str {
        join_base(
            self.spec
                .dp_base_url
                .as_deref()
                .unwrap_or(self.spec.url.as_str()),
        )
    }

    /// Whether the router speaks HTTP/2 prior knowledge to this worker.
    pub fn http2(&self) -> bool {
        self.http2
    }

    /// Check if this worker is DP-aware.
    pub fn is_dp_aware(&self) -> bool {
        self.spec.dp_rank.is_some()
    }

    /// Get DP rank if this is a DP-aware worker.
    pub fn dp_rank(&self) -> Option<usize> {
        self.spec.dp_rank
    }

    /// Get DP size if this worker is part of a DP group.
    pub fn dp_size(&self) -> Option<usize> {
        self.spec.dp_size
    }

    /// `None` awaits as many engines as the first to dial declares (one, from an engine that
    /// declares none).
    pub fn zmq_engine_count(&self) -> Option<usize> {
        self.spec.dp_size.map(|count| count.max(1))
    }

    /// Add the worker's `data_parallel_rank` to a request when it is DP-aware; errors when the
    /// request is then not a JSON object.
    pub fn prepare_request(&self, mut req: serde_json::Value) -> WorkerResult<serde_json::Value> {
        if let Some(rank) = self.spec.dp_rank {
            if let Some(map) = req.as_object_mut() {
                map.insert("data_parallel_rank".to_string(), serde_json::json!(rank));
                Ok(req)
            } else {
                Err(WorkerError::InvalidConfiguration {
                    message: "Request must be a JSON object for DP-aware routing".to_string(),
                })
            }
        } else {
            Ok(req)
        }
    }

    /// True when [`Self::prepare_request`] would modify the request.
    pub fn mutates_request(&self) -> bool {
        self.spec.dp_rank.is_some()
    }

    /// The ID of the worker's primary model, else its `model_id` label, else `unknown`.
    pub fn model_id(&self) -> &str {
        self.spec
            .models
            .primary()
            .map(|m| m.id.as_str())
            .or_else(|| self.spec.labels.get("model_id").map(|s| s.as_str()))
            .unwrap_or(UNKNOWN_MODEL_ID)
    }

    /// Get the priority of this worker (higher value = higher priority).
    pub fn priority(&self) -> u32 {
        self.spec.priority
    }

    /// Get the cost factor of this worker (baseline = 1.0).
    pub fn cost(&self) -> f32 {
        self.spec.cost
    }

    /// `None` means native/passthrough.
    pub fn default_provider(&self) -> Option<&ProviderType> {
        self.spec.provider.as_ref()
    }

    /// Find a model card by ID (including aliases)
    pub fn find_model(&self, model_id: &str) -> Option<&ModelCard> {
        self.spec_card_index.find(&self.spec, model_id)
    }

    /// Check if this worker can serve a given model.
    pub fn supports_model(&self, model_id: &str) -> bool {
        self.spec.models.is_wildcard() || self.find_model(model_id).is_some()
    }

    /// Falls back to LLM capabilities if the model is not found; non-LLM workers are always
    /// registered with explicit models via discovery, never as wildcards.
    pub fn supports_endpoint(&self, model_id: &str, endpoint: Endpoint) -> bool {
        if let Some(model) = self.find_model(model_id) {
            model.supports_endpoint(endpoint)
        } else {
            ModelType::LLM.supports_endpoint(endpoint)
        }
    }

    pub fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.find_model(model_id)
            .and_then(|m| m.provider.as_ref())
            .or(self.spec.provider.as_ref())
    }

    /// Get all model IDs this worker can serve.
    pub fn model_ids(&self) -> impl Iterator<Item = &str> {
        self.spec.models.iter().map(|m| m.id.as_str())
    }

    /// Check if this worker is in wildcard mode (accepts any model).
    pub fn is_wildcard(&self) -> bool {
        self.spec.models.is_wildcard()
    }

    /// Whether the spec's model cards came from upstream discovery rather than operator config.
    pub fn has_discovered_models(&self) -> bool {
        self.spec_card_index.is_discovered(&self.spec)
    }
}

/// Trim trailing slashes only from an HTTP path. A slash in a query can be
/// part of a token, and the ZMQ adapter hashes the exact socket path.
pub fn join_base(url: &str) -> &str {
    if url.ends_with('/')
        && (url.starts_with("http://") || url.starts_with("https://"))
        && !url.contains(['?', '#'])
    {
        url.trim_end_matches('/')
    } else {
        url
    }
}

/// The URL of `route` under `base`, keeping the base's query and appending the route's parameters
/// to it; fragments are dropped.
pub fn http_route_url(base: &str, route: &str) -> String {
    let route = route.strip_prefix('/').unwrap_or(route);
    let route = route.split_once('#').map_or(route, |(path, _)| path);
    let mut url = String::with_capacity(base.len() + 1 + route.len());
    let (prefix, suffix) = base.split_at(base.find(['?', '#']).unwrap_or(base.len()));
    url.push_str(prefix.trim_end_matches('/'));
    url.push('/');
    if !suffix.starts_with('?') {
        url.push_str(route);
        return url;
    }
    let query = suffix.split_once('#').map_or(suffix, |(query, _)| query);
    let (path, params) = route.split_once('?').unwrap_or((route, ""));
    url.push_str(path);
    url.push_str(query);
    if !params.is_empty() {
        if query != "?" {
            url.push('&');
        }
        url.push_str(params);
    }
    url
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_checks_retain_keyed_grpcs_tls_refusal() {
        for mode in [
            None,
            Some(ConnectionMode::Grpc),
            Some(ConnectionMode::Http),
            Some(ConnectionMode::Zmq),
        ] {
            assert_eq!(
                check_worker_key("grpcs://engine:50051", mode, true),
                Err(KEYED_GRPC_NEEDS_TLS),
                "{mode:?}"
            );
        }
        assert_eq!(
            EngineDial::for_key(Some("secret")).check_grpc("grpcs://engine:50051"),
            Err(KEYED_GRPC_NEEDS_TLS)
        );
        let mut spec = WorkerSpec::new("grpcs://engine:50051");
        spec.connection_mode = ConnectionMode::Grpc;
        spec.api_key = Some("secret".to_string());
        assert_eq!(spec.check_key(), Err(KEYED_GRPC_NEEDS_TLS));
        assert_eq!(
            WorkerKeyCheck::default().check_with_tls(&spec, ConnectionMode::Grpc, "secret", false),
            Err(KEYED_GRPC_NEEDS_TLS)
        );
    }

    #[test]
    fn decoding_labels_parse_backend_with_vocabulary_precedence() {
        let spec_with = |pairs: &[(&str, &str)]| {
            let mut spec = WorkerSpec::new("grpc://engine:50051");
            for (k, v) in pairs {
                spec.labels.insert((*k).to_string(), (*v).to_string());
            }
            DecodingLabels::of(&spec)
        };

        // Direct grammar_backend parsing, including colon options and aliases.
        for (raw, want) in [
            ("outlines", TagBackend::Outlines),
            ("outlines:strict", TagBackend::Outlines),
            ("lm-format-enforcer", TagBackend::Outlines),
            ("llguidance", TagBackend::Llguidance),
            ("guidance", TagBackend::Llguidance),
            ("guidance:no-backtrack", TagBackend::Llguidance),
            ("xgrammar", TagBackend::Xgrammar),
            ("xgrammar:disable-any-whitespace", TagBackend::Xgrammar),
            ("none", TagBackend::Xgrammar),
        ] {
            assert_eq!(TagBackend::from_label(Some(raw)), want, "{raw}");
            assert_eq!(
                spec_with(&[(TagBackend::LABEL, raw)]).backend,
                want,
                "fallback {raw}"
            );
        }

        // Explicit structural_tag_vocabulary wins over a conflicting grammar_backend.
        assert_eq!(
            spec_with(&[
                (TagVocabulary::LABEL, TagVocabulary::XGRAMMAR_0_2_7),
                (TagBackend::LABEL, "outlines"),
            ])
            .backend,
            TagBackend::Xgrammar
        );
        assert_eq!(
            spec_with(&[
                (TagVocabulary::LABEL, TagVocabulary::OLDER),
                (TagBackend::LABEL, "llguidance"),
            ])
            .backend,
            TagBackend::Xgrammar
        );
        assert_eq!(
            spec_with(&[
                (TagVocabulary::LABEL, TagVocabulary::OUTLINES),
                (TagBackend::LABEL, "xgrammar"),
            ])
            .backend,
            TagBackend::Outlines
        );
        assert_eq!(
            spec_with(&[
                (TagVocabulary::LABEL, TagVocabulary::LLGUIDANCE),
                (TagBackend::LABEL, "xgrammar"),
            ])
            .backend,
            TagBackend::Llguidance
        );

        // Absent, empty, or unrecognized vocabulary falls back to grammar_backend.
        for vocab in ["", "   ", "custom-unknown"] {
            assert_eq!(
                spec_with(&[
                    (TagVocabulary::LABEL, vocab),
                    (TagBackend::LABEL, "outlines"),
                ])
                .backend,
                TagBackend::Outlines,
                "vocab={vocab:?}"
            );
        }
        assert_eq!(spec_with(&[]).backend, TagBackend::Xgrammar);
    }
}
