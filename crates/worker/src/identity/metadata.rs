//! A worker's metadata: the protocol-level spec it embeds and the
//! internal-only fields for health checking and endpoint routing, with the
//! readers the registry, the routers and the bindings use.

use std::{collections::HashMap, sync::Arc, time::Duration};

use crate::{
    health::overload::OverloadThresholds,
    identity::{
        endpoint::Scheme,
        error::{WorkerError, WorkerResult},
    },
    model_card::ModelCard,
    model_type::{Endpoint, ModelType},
    pd::pairing::PdPairing,
    worker::{
        ConnectionMode, ConstrainedDecoding, EngineDial, GrammarStart, HealthCheckConfig,
        ProviderType, TagVocabulary, WorkerSpec, WorkerType, WorkerUpdateRequest,
    },
    UNKNOWN_MODEL_ID,
};

/// Metadata associated with a worker.
///
/// Embeds [`WorkerSpec`] for identity/config fields shared with the
/// protocol layer, plus internal-only fields for health checking and
/// endpoint routing.
#[derive(Debug, Clone)]
pub struct WorkerMetadata {
    /// Protocol-level worker identity and configuration.
    ///
    /// Behind an `Arc` so it can be shared into response `WorkerInfo`s (e.g.
    /// `GET /workers`) without a per-worker deep clone. Set once at construction
    /// and not mutated afterwards.
    pub spec: Arc<WorkerSpec>,
    /// The URL as a request's success path shows it: the routed-worker
    /// response header, the cache-trace header and the request-sent event.
    /// The registered URL byte for byte when it has no userinfo, query or
    /// fragment; otherwise its redacted form. The spec's own rule writes it
    /// (`WorkerSpec::redacted_url`): a rank is read out of the address its
    /// spec ranks alone. In any other, an `@` and digits at the end are a
    /// userinfo before a host, which is masked, or bytes of an IPC path.
    /// Computed once at construction (the worker builder); nothing on a
    /// request path parses the URL.
    pub redacted_url: String,
    /// Resolved health check config (router defaults + per-worker overrides).
    /// This is the concrete config used at runtime; `spec.health` only stores
    /// the partial overrides from the API layer.
    pub health_config: HealthCheckConfig,
    /// Health check endpoint path (internal-only, from router config).
    pub health_endpoint: String,
    /// The longest any one stage of a ZMQ engine's startup handshake may stay
    /// silent (from router config); it alone covers the engine's init between
    /// its HELLO and its READY, which the gateway sees nothing of otherwise.
    pub zmq_startup_timeout: Duration,
    /// The bound on a request over the worker's ZMQ link, from its dispatch
    /// to its last message (resolved at registration as the HTTP worker
    /// client's per-request timeout is: the worker's own
    /// `http_pool.timeout_secs`, else the router's `request_timeout_secs`);
    /// `None` leaves the link's streams open for as long as the client reads
    /// them.
    pub zmq_request_timeout: Option<Duration>,
    /// Effective absolute overload thresholds (per signal: `spec.overload`
    /// override, else gateway default). Resolved once at registration; the
    /// load monitor's ingestion predicate scores every report against these,
    /// so nothing on a request path re-resolves them.
    pub overload: OverloadThresholds,
    /// Whether the router speaks HTTP/2 prior knowledge to this worker:
    /// `spec.http_pool.http2` when declared, else negotiated at registration
    /// under `upstream_http2`.
    pub http2: bool,
    /// What this worker offers a PD rendezvous partner, derived once from
    /// the spec and its discovered labels (#2483).
    pub pd_pairing: PdPairing,
    /// The labels discovery read from the engine when the worker was
    /// registered or last refreshed, before the operator's own labels were
    /// merged over them. A refresh on the engine's next transition into
    /// service replaces exactly these (see the update step's
    /// `refreshed_labels`), so a label the operator set or overrode keeps its
    /// value. Empty for a worker that was not discovered (a mesh import, a
    /// test fixture).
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
    /// Effective bootstrap port for PD/EPD mode: the explicitly configured
    /// `spec.bootstrap_port`, else a non-zero `disaggregation_bootstrap_port`
    /// label on `Prefill` / `Encode` workers. Resolved once at construction so
    /// `spec.bootstrap_port` stays strictly the operator-configured value and
    /// label refreshes pick up port changes automatically.
    pub bootstrap_port: Option<u16>,
}

/// Engine/operator label carrying a worker's KV/embedding disaggregation
/// bootstrap port (`--disaggregation-bootstrap-port`).
pub const DISAGGREGATION_BOOTSTRAP_PORT_LABEL: &str = "disaggregation_bootstrap_port";

/// Parse a `disaggregation_bootstrap_port` label value as a non-zero `u16`.
pub fn parse_bootstrap_port_label(raw: &str) -> Option<u16> {
    raw.trim().parse::<u16>().ok().filter(|&port| port != 0)
}

/// Resolve the effective bootstrap port for `spec`: an explicitly configured
/// `spec.bootstrap_port` always wins; otherwise `Prefill` and `Encode` workers
/// adopt a valid `disaggregation_bootstrap_port` label and warn on malformed
/// engine reports.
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

/// A worker's constrained-decoding labels as the routers read them, parsed
/// once from its spec at construction ([`WorkerMetadata::decoding`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodingLabels {
    /// Whether the engine constrains every turn or only the requested ones
    /// (the spec's `constrained_decoding` field, else its label).
    pub policy: ConstrainedDecoding,
    /// Where the engine starts a grammar (the `constrained_decoding_start`
    /// label; unknown without one).
    pub start: GrammarStart,
    /// The vocabulary of structural-tag nodes its grammar compiler takes
    /// (the `structural_tag_vocabulary` label; the current one without one).
    pub vocabulary: TagVocabulary,
}

impl DecodingLabels {
    /// The labels of `spec`, read once.
    pub fn of(spec: &WorkerSpec) -> Self {
        Self {
            policy: ConstrainedDecoding::of(spec),
            start: GrammarStart::from_label(
                spec.labels.get(GrammarStart::LABEL).map(String::as_str),
            ),
            vocabulary: TagVocabulary::from_label(
                spec.labels.get(TagVocabulary::LABEL).map(String::as_str),
            ),
        }
    }
}

/// Why a keyed gRPC worker that asks for TLS is refused: the worker channel
/// sends a key in clear text alone, over an explicit `grpc://` URL. A worker
/// dialled under TLS (`grpcs://`, or `https://` read as gRPC) gets none. The
/// text reaches the caller as it is (the admin API's 400, a failed
/// detection), so it says what to do: register the worker without one.
pub const KEYED_GRPC_NEEDS_TLS: &str =
    "the gRPC worker channel sends no API key under authenticated TLS. Register the worker without one.";

/// A keyed gRPC worker must explicitly select the plaintext worker channel.
pub const KEYED_GRPC_NEEDS_EXPLICIT_URL: &str =
    "a keyed gRPC worker needs an explicit grpc:// URL. The worker channel sends the key in clear text.";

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

    pub(crate) fn validate(&mut self, spec: &mut WorkerSpec) {
        // A withheld discovery key leaves only its refusal until a caller supplies a new key.
        let Some(key) = spec.api_key.as_deref() else {
            return;
        };
        let mode = spec.key_transport();
        self.refusal = self.check(spec, mode, key).err();
        if (mode == ConnectionMode::Grpc && key.is_empty())
            || (self.original.is_some() && self.refusal.is_some())
        {
            spec.api_key = None;
        }
    }

    pub(crate) fn check(
        &self,
        spec: &WorkerSpec,
        mode: ConnectionMode,
        key: &str,
    ) -> Result<(), &'static str> {
        if mode == ConnectionMode::Grpc && key.is_empty() {
            return Ok(());
        }
        if let Some(original) = &self.original {
            check_worker_key(original, Some(mode), true)?;
        }
        check_worker_key(&spec.url, Some(mode), true)?;
        if let (ConnectionMode::Grpc, Some(base)) = (mode, &spec.dp_base_url) {
            check_worker_key(base, Some(mode), true)?;
        }
        check_grpc_header(Some(mode), Some(key))
    }

    pub(crate) fn result(&self) -> Result<(), &'static str> {
        self.refusal.map_or(Ok(()), Err)
    }
}

impl ConnectionMode {
    /// A gRPC worker with a local key cannot be advertised to hosts that receive no credentials.
    pub fn requires_local_grpc_key(self, key: Option<&str>) -> bool {
        self == Self::Grpc && key.is_some_and(|key| !key.is_empty())
    }
}

impl EngineDial {
    /// Check the original address before adding a scheme. A malformed key cannot authorize an anonymous probe.
    pub fn check_grpc(&self, url: &str) -> Result<(), &'static str> {
        if self.key_unsent() {
            return Err(UNSENT_KEY);
        }
        check_worker_key(url, Some(ConnectionMode::Grpc), self.api_key().is_some())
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
    /// A bare group can select gRPC ranks even when its plain registration uses HTTP.
    pub fn check_grpc_key(&self, url: &str) -> Result<(), &'static str> {
        let mode = ConnectionMode::from_url(url);
        check_grpc_header(mode, self.api_key.as_deref())
    }
}

/// Check the address and the worker's transport before sending a key.
pub fn check_worker_key(
    url: &str,
    mode: Option<ConnectionMode>,
    has_key: bool,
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
    match (Scheme::split_from(url), mode) {
        (Some((Scheme::Grpcs, _)), _) | (Some((Scheme::Https, _)), Some(ConnectionMode::Grpc)) => {
            Err(KEYED_GRPC_NEEDS_TLS)
        }
        (Some((Scheme::Grpc, _)), _) | (_, Some(ConnectionMode::Grpc)) => {
            Err(KEYED_GRPC_NEEDS_EXPLICIT_URL)
        }
        _ => Ok(()),
    }
}

impl WorkerSpec {
    // A registration spec defaults to HTTP before connection detection.
    pub(crate) fn key_transport(&self) -> ConnectionMode {
        if self.url.starts_with("grpc://") {
            ConnectionMode::Grpc
        } else {
            self.connection_mode
        }
    }

    /// Check the transport and header before queuing, probing or reusing a connection.
    pub fn check_key(&self) -> Result<(), &'static str> {
        self.api_key.as_deref().map_or(Ok(()), |key| {
            WorkerKeyCheck::default().check(self, self.key_transport(), key)
        })
    }
}

impl WorkerMetadata {
    // ── Identity / transport ────────────────────────────────────────

    /// Get the bootstrap hostname for PD mode (parsed from URL at
    /// construction time).
    pub fn bootstrap_host(&self) -> &str {
        &self.spec.bootstrap_host
    }

    /// Get the bootstrap port for PD mode.
    pub fn bootstrap_port(&self) -> Option<u16> {
        self.bootstrap_port
    }

    /// Bootstrap port owned by the operator rather than discovered from the
    /// engine: an explicit `spec.bootstrap_port`, else a `Prefill` / `Encode`
    /// `disaggregation_bootstrap_port` label that differs from the value
    /// discovery reported (so manifest export preserves operator overrides
    /// without pinning engine-discovered ports).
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

    // ── DP awareness ────────────────────────────────────────────────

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

    /// Number of ZMQ engines this worker's handshake awaits. A grouped ZMQ
    /// worker carries `dp_size = Some(N)` with no `dp_rank` — one worker, one
    /// socket set, N engines dialing in (the connector balances across them
    /// and drives the wave protocol for lockstep groups). `None` for a worker
    /// given no count, which awaits as many engines as the first to dial
    /// declares (one, from an engine that declares none). The rank workers a
    /// group given a count registers as carry the group's `dp_size` too, and
    /// await the same engines over the connection they share.
    pub fn zmq_engine_count(&self) -> Option<usize> {
        self.spec.dp_size.map(|count| count.max(1))
    }

    /// Transform a request for DP-aware routing.
    ///
    /// When the worker has a `dp_rank`, injects `data_parallel_rank`
    /// into the request body. Otherwise returns the request unchanged.
    /// Sync because the body is pure JSON manipulation — the previous
    /// `async` on the trait method had no `await` inside.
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

    // ── Routing priorities / model lookup ───────────────────────────

    /// Get the model ID this worker serves.
    ///
    /// Checks `ModelCards` first, then falls back to the `model_id`
    /// label, and finally [`UNKNOWN_MODEL_ID`] if nothing is set.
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

    /// Get the default provider type for this worker.
    /// `None` means native/passthrough.
    pub fn default_provider(&self) -> Option<&ProviderType> {
        self.spec.provider.as_ref()
    }

    // ── Model lookups ───────────────────────────────────────────────

    /// Find a model card by ID (including aliases)
    pub fn find_model(&self, model_id: &str) -> Option<&ModelCard> {
        self.spec.models.find(model_id)
    }

    /// Check if this worker can serve a given model.
    /// Wildcard workers accept any model.
    pub fn supports_model(&self, model_id: &str) -> bool {
        self.spec.models.supports(model_id)
    }

    /// Check if this worker supports an endpoint for a given model.
    /// Falls back to LLM capabilities if model not found — this is safe because
    /// non-LLM workers (embeddings, rerank) are always registered with explicit
    /// models via discovery, never as wildcards.
    pub fn supports_endpoint(&self, model_id: &str, endpoint: Endpoint) -> bool {
        if let Some(model) = self.find_model(model_id) {
            model.supports_endpoint(endpoint)
        } else {
            ModelType::LLM.supports_endpoint(endpoint)
        }
    }

    /// Get the provider for a given model.
    /// Returns the model's provider if found, otherwise the worker's default provider.
    pub fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.find_model(model_id)
            .and_then(|m| m.provider.as_ref())
            .or(self.spec.provider.as_ref())
    }

    /// Get all model IDs this worker can serve
    pub fn model_ids(&self) -> impl Iterator<Item = &str> {
        self.spec.models.iter().map(|m| m.id.as_str())
    }

    /// Check if this worker is in wildcard mode (accepts any model).
    pub fn is_wildcard(&self) -> bool {
        self.spec.models.is_wildcard()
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

/// Join a worker route to the path. Keep the worker's query before any
/// route parameters and leave the fragment off the wire.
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
