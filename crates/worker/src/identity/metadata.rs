//! A worker's metadata: the protocol-level spec it embeds and the
//! internal-only fields for health checking and endpoint routing, with the
//! readers the registry, the routers and the bindings use.

use std::{collections::HashMap, sync::Arc, time::Duration};

use crate::{
    health::overload::OverloadThresholds,
    identity::error::{WorkerError, WorkerResult},
    model_card::ModelCard,
    model_type::{Endpoint, ModelType},
    pd::pairing::PdPairing,
    worker::{
        ConstrainedDecoding, GrammarStart, HealthCheckConfig, ProviderType, TagVocabulary,
        WorkerSpec,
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
    /// Computed once at construction (the worker builder, the Go binding's
    /// worker); nothing on a request path parses the URL.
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
    /// The running window the labels name (`basic::running_window`), parsed
    /// once at construction: a pair placement asks the decode workers of the
    /// model for it on every request, so nothing on a request path looks a
    /// label up.
    pub running_window: Option<u16>,
    /// Shared SGLang attention-DP group width (`attn_dp_size` /
    /// `enable_dp_attention`), resolved once at construction so decode
    /// `least_load` never hashes `spec.labels` on the request hot path.
    pub attention_dp_width: Option<u32>,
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

impl WorkerMetadata {
    // ── Identity / transport ────────────────────────────────────────

    /// Get the bootstrap hostname for PD mode (parsed from URL at
    /// construction time).
    pub fn bootstrap_host(&self) -> &str {
        &self.spec.bootstrap_host
    }

    /// Get the bootstrap port for PD mode.
    pub fn bootstrap_port(&self) -> Option<u16> {
        self.spec.bootstrap_port
    }

    /// The base URL without any DP rank suffix and, for an `http://` or
    /// `https://` base, without a trailing slash: every route joins to it with
    /// one slash, however the URL was registered. A socket address stays as
    /// given. The worker's `url()` keeps the registered form, the registry's key.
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

    /// Shared SGLang attention-DP group width: `Some(k)` when `attn_dp_size > 1`
    /// or when legacy `enable_dp_attention=true` carries `dp_size > 1`,
    /// `Some(0)` when legacy `enable_dp_attention=true` has no `dp_size` (so
    /// all schedulers in an unpinned report share one group), or `None` for
    /// plain DP. Resolved once at construction ([`Self::resolve_attention_dp_width`]).
    #[inline]
    pub fn attention_dp_width(&self) -> Option<u32> {
        self.attention_dp_width
    }

    /// Resolves [`Self::attention_dp_width`] once from `spec` at construction.
    pub fn resolve_attention_dp_width(spec: &WorkerSpec) -> Option<u32> {
        if let Some(width) = spec
            .labels
            .get("attn_dp_size")
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|&width| width > 1)
        {
            return Some(width);
        }
        if spec
            .labels
            .get("enable_dp_attention")
            .is_some_and(|value| value == "true")
        {
            return Some(
                spec.dp_size
                    .and_then(|size| u32::try_from(size).ok())
                    .filter(|&size| size > 1)
                    .unwrap_or(0),
            );
        }
        None
    }

    /// Divisor (`>= 1`) applied to a decode worker's `dp_ranks`-scaled drain
    /// rate so attention-DP schedulers sharing one tensor-parallel group
    /// divide one replica's rate across the group — both when grouped
    /// (`4 / 4 = 1.0x`, `8 / 4 = 2.0x`) and when expanded into rank-pinned
    /// workers (`1 / 4 = 0.25x`).
    ///
    /// Only a rank-pinned worker (`dp_rank.is_some()`) takes a fractional
    /// `< 1x` drain rate. An unpinned worker with an unverified report, a
    /// missing report, or a single-row `/metrics` aggregate stays at `>= 1x`
    /// (`width.min(schedulers)` when verified, `1` when unverified).
    pub fn attention_dp_divisor(&self, verified_schedulers: Option<u32>) -> u32 {
        attention_dp_divisor(
            self.spec.dp_rank.is_some(),
            self.attention_dp_width(),
            verified_schedulers,
        )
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

/// Divisor (`>= 1`) applied to a decode worker's `dp_ranks`-scaled drain rate
/// so attention-DP schedulers sharing one tensor-parallel group divide one
/// replica's rate across the group without ever penalizing an unpinned worker
/// below `1x` on an unverified, missing, or single-row aggregate report.
pub fn attention_dp_divisor(
    rank_pinned: bool,
    attention_dp_width: Option<u32>,
    verified_schedulers: Option<u32>,
) -> u32 {
    match (rank_pinned, attention_dp_width, verified_schedulers) {
        (_, None, _) => 1,
        (true, Some(width), _) if width > 1 => width,
        (true, _, _) => 1,
        (false, Some(0), Some(schedulers)) => schedulers.max(1),
        (false, Some(width), Some(schedulers)) => width.min(schedulers).max(1),
        (false, _, None) => 1,
    }
}

/// The form of a URL a route is joined to: an `http://` or `https://` base
/// without its trailing slash, so both joins in use, `{base}/{route}` and
/// `{base}{route}`, read one slash whether the URL was registered as
/// `http://h:8000` or `http://h:8000/`. Any other address (`ipc://`, `tcp://`,
/// `grpc://`) is not a base routes join to and stays as given: the ZMQ
/// adapter hashes the exact path for its handshake port and socket files.
pub fn join_base(url: &str) -> &str {
    if url.starts_with("http://") || url.starts_with("https://") {
        url.trim_end_matches('/')
    } else {
        url
    }
}
