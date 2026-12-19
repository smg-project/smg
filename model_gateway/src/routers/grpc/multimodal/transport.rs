//! Multimodal tensor transport resolution.
//!
//! Decides how large multimodal tensors travel from the gateway to the worker:
//! the SHM-vs-inline transport mode, its size threshold, the encoder-input wire
//! dtype, and the `/dev/shm` namespace verification that makes the SHM path safe.
//!
//! Resolution precedence for the transport mode and SHM threshold:
//! per-worker `WorkerSpec` override → router config (seeded once at startup via
//! [`init_mm_transport_defaults`]) → `SMG_MM_*` env (with the legacy
//! `SMG_TOKENSPEED_MM_*` names as a fallback) → built-in default (`inline`,
//! 64 KiB).

use std::{
    borrow::Cow,
    sync::{Arc, OnceLock},
    time::Duration,
};

use llm_multimodal::{EncoderDtype, Modality, TransparencyPolicy};
use openai_protocol::worker::{ConnectionMode, RuntimeType, TransportMode};
use smg_mm_rdma::{RdmaConfig, RdmaExporter, STAGES_OVER_RDMA};
use smg_worker::identity::basic::Worker;
use tracing::{error, info, warn};

use super::{
    encoder_budget::WIRE_MESSAGE_CAP, serialize::wire_dtype, settings::mm_settings,
    transparency::runtime_transparency_policy,
};
use crate::routers::{
    common::snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
    grpc::{
        backend_client::{connected_backend_client, BackendClient},
        context::WorkerSelection,
        proto_wrapper::mm_shm_dev_writable,
    },
};

const DEFAULT_SHM_MIN_BYTES: usize = 64 * 1024;

/// Router-level transport defaults, resolved once at startup from `RouterConfig`
/// (falling back to env, then built-in defaults). Per-worker `WorkerSpec`
/// overrides take precedence over these at request time.
#[derive(Debug, Clone, Copy)]
struct MmTransportDefaults {
    mode: TransportMode,
    shm_min_bytes: usize,
    /// The router keeps every tensor on its gRPC connections
    /// (`--require-peer-tls`): no worker's own setting moves one to shared
    /// memory, and the RDMA lane stays off.
    inline_only: bool,
}

impl MmTransportDefaults {
    /// The transport mode for a worker whose spec states `own`: its own
    /// before the router's, and inline alone for a router that keeps every
    /// tensor on its gRPC connections.
    fn mode_for(self, own: Option<TransportMode>) -> TransportMode {
        if self.inline_only {
            TransportMode::Inline
        } else {
            own.unwrap_or(self.mode)
        }
    }
}

static DEFAULTS: OnceLock<MmTransportDefaults> = OnceLock::new();

/// Seed the process-wide transport defaults from router config. Config values
/// win; unset values fall back to env, then the built-in defaults. Call once at
/// startup before serving; idempotent (first call wins). `inline_only` keeps
/// every tensor on the router's gRPC connections, whatever a worker's own
/// spec states.
pub(crate) fn init_mm_transport_defaults(
    mode: Option<TransportMode>,
    shm_min_bytes: Option<usize>,
    inline_only: bool,
) {
    let resolved = MmTransportDefaults {
        mode: if inline_only {
            TransportMode::Inline
        } else {
            mode.or_else(mm_tensor_transport_mode_from_env)
                .unwrap_or_default()
        },
        shm_min_bytes: shm_min_bytes
            .or_else(mm_shm_min_bytes_from_env)
            .unwrap_or(DEFAULT_SHM_MIN_BYTES),
        inline_only,
    };
    let _ = DEFAULTS.set(resolved);
    log_transport_config_once(resolved);
}

/// The resolved router-level defaults. If [`init_mm_transport_defaults`] was
/// never called (e.g. in tests), resolve lazily from env + built-in defaults.
fn mm_transport_defaults() -> MmTransportDefaults {
    if let Some(defaults) = DEFAULTS.get() {
        return *defaults;
    }
    MmTransportDefaults {
        mode: mm_tensor_transport_mode_from_env().unwrap_or_default(),
        shm_min_bytes: mm_shm_min_bytes_from_env().unwrap_or(DEFAULT_SHM_MIN_BYTES),
        inline_only: false,
    }
}

fn mm_tensor_transport_mode_from_env() -> Option<TransportMode> {
    static LEGACY_WARNED: OnceLock<()> = OnceLock::new();
    let raw = env_with_deprecated_alias(
        "SMG_MM_TENSOR_TRANSPORT",
        "SMG_TOKENSPEED_MM_TENSOR_TRANSPORT",
        &LEGACY_WARNED,
    )?;
    match TransportMode::parse(&raw) {
        Some(mode) => Some(mode),
        None => {
            log_unknown_transport_once(&raw);
            None
        }
    }
}

fn mm_shm_min_bytes_from_env() -> Option<usize> {
    static LEGACY_WARNED: OnceLock<()> = OnceLock::new();
    let raw = env_with_deprecated_alias(
        "SMG_MM_SHM_MIN_BYTES",
        "SMG_TOKENSPEED_MM_SHM_MIN_BYTES",
        &LEGACY_WARNED,
    )?;
    match raw.parse::<usize>() {
        Ok(value) => Some(value),
        Err(_) => {
            log_invalid_shm_min_bytes_once(&raw);
            None
        }
    }
}

/// Read the canonical env var, falling back to the deprecated alias. When the
/// value comes from the alias, log a one-time migration warning (guarded by
/// `warned`, one warning per variable).
fn env_with_deprecated_alias(
    canonical: &str,
    deprecated: &str,
    warned: &OnceLock<()>,
) -> Option<String> {
    if let Some(value) = read_env_nonempty(canonical) {
        return Some(value);
    }
    let value = read_env_nonempty(deprecated)?;
    warned.get_or_init(|| {
        warn!(
            deprecated,
            canonical,
            "Deprecated multimodal transport env var is set; migrate to the canonical name"
        );
    });
    Some(value)
}

fn read_env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Resolve whether large multimodal tensors should use the SHM transport for
/// this request: per-worker override → router default. `shm` forces SHM whenever
/// SMG can write `/dev/shm` (the operator asserts co-location); `auto` also
/// requires the receiving worker to be verified as sharing SMG's `/dev/shm`;
/// `inline` (the default) keeps the gRPC path.
pub(super) fn resolve_mm_shm_enabled(
    workers: Option<&WorkerSelection>,
    skip_pixel_values: bool,
) -> bool {
    let mode = mm_transport_defaults().mode_for(worker_transport_mode_override(workers));
    match mode {
        TransportMode::Shm => mm_shm_dev_writable(),
        TransportMode::Auto => {
            worker_shares_dev_shm(workers, skip_pixel_values) && mm_shm_dev_writable()
        }
        // `rdma` routes large tensors through the NIXL pixel lane, not SHM.
        TransportMode::Inline | TransportMode::Rdma => false,
    }
}

/// Resolve the SHM size threshold (bytes) for this request: per-worker override
/// → router default.
pub(super) fn resolve_mm_shm_min_bytes(workers: Option<&WorkerSelection>) -> usize {
    worker_shm_min_bytes_override(workers).unwrap_or_else(|| mm_transport_defaults().shm_min_bytes)
}

// ===================== RDMA pixel lane =====================
//
// The gateway owns all RDMA *policy*: it decides whether the lane is on (a
// first-class `TransportMode::Rdma`, with the legacy `SMG_MM_PIXEL_RDMA` env as a
// backward-compatible fallback), parses the env-derived `RdmaConfig`, and builds
// the single process-wide exporter. The engine-neutral `smg-mm-rdma` crate owns
// only the NIXL mechanics + wire format; it reads no env and no globals. In the
// default (stub) build the exporter is inert, so every export falls back to inline.

/// Fixed agent name the encode worker passes to `fetch_remote_metadata`.
const RDMA_GATEWAY_AGENT_NAME: &str = "smg-gateway-encode";
/// Default arena geometry: 64 slots x 32 MiB = 2 GiB host DRAM. A slot must hold
/// one image's framed pixel buffer; raise `SMG_RDMA_SLOT_BYTES` for larger images.
const DEFAULT_RDMA_POOL_SLOTS: usize = 64;
const DEFAULT_RDMA_SLOT_BYTES: usize = 32 * 1024 * 1024;
/// Upper bound on the pre-registered arena (`pool_slots * slot_bytes`). A plausible
/// env misconfiguration (huge `SMG_RDMA_POOL_SLOTS` x `SMG_RDMA_SLOT_BYTES`) would
/// otherwise flow into a single `vec![0u8; total]` whose allocation failure aborts
/// the process instead of falling back to inline. 8 GiB is well above the 2 GiB
/// default and any realistic pool.
const MAX_RDMA_ARENA_BYTES: usize = 8 * 1024 * 1024 * 1024;
/// Fixed slack added to the derived worker-max-hold when deriving the slot TTL.
/// A const rather than an env knob: it only ever widens the lost-notif leak window
/// (a capacity nit, never correctness -- the crate's per-lease gen framing makes a
/// recycled-under-read slot detectable independent of the TTL), and 30s dwarfs any
/// Encode-RPC delivery jitter. `--rdma-slot-ttl-s` / `SMG_RDMA_SLOT_TTL_S` remains
/// the full-TTL override.
const RDMA_SLOT_TTL_SLACK: Duration = Duration::from_secs(30);

/// Process-wide RDMA pixel exporter, built lazily on first use from env-derived
/// config when the RDMA lane is enabled. `None` when the lane is off or NIXL init
/// fails (callers then stay on the inline path).
pub(crate) fn mm_rdma_exporter() -> Option<&'static RdmaExporter> {
    static EXPORTER: OnceLock<Option<RdmaExporter>> = OnceLock::new();
    EXPORTER
        .get_or_init(|| {
            if !rdma_lane_enabled() {
                return None;
            }
            let cfg = build_rdma_config_from_env();
            if cfg.listen_ip.is_empty() {
                // Without a listener IP the worker can't do the cross-node metadata
                // exchange, so every export would fall back to inline anyway. Skip
                // building the NIXL agent + (2 GiB default) arena for nothing.
                warn!(
                    "EPD RDMA: lane enabled but no listener IP (--rdma-listen-ip / SMG_RDMA_LISTEN_IP); staying on the inline path"
                );
                return None;
            }
            match RdmaExporter::new(cfg) {
                Ok(exporter) => Some(exporter),
                Err(e) => {
                    error!(error = %e, "EPD RDMA: exporter init failed; inline fallback");
                    None
                }
            }
        })
        .as_ref()
}

/// Whether the RDMA pixel lane is active: the first-class `TransportMode::Rdma`
/// (`--multimodal-tensor-transport rdma` / `SMG_MM_TENSOR_TRANSPORT=rdma`), with
/// the legacy `--mm-pixel-rdma` / `SMG_MM_PIXEL_RDMA` switch as a fallback.
fn rdma_lane_enabled() -> bool {
    let defaults = mm_transport_defaults();
    !defaults.inline_only
        && (defaults.mode == TransportMode::Rdma || mm_settings().pixel_rdma.value)
}

/// Build the exporter config from the `SMG_RDMA_*` env knobs. All RDMA policy lives
/// here; the crate consumes the resulting [`RdmaConfig`] verbatim.
fn build_rdma_config_from_env() -> RdmaConfig {
    // Bound both slot size and count so the arena stays within MAX_RDMA_ARENA_BYTES:
    // a fat-fingered env pair must not turn into an unbounded startup allocation.
    let slot_bytes =
        rdma_env_positive("SMG_RDMA_SLOT_BYTES", DEFAULT_RDMA_SLOT_BYTES).min(MAX_RDMA_ARENA_BYTES);
    let pool_slots = clamp_pool_slots(
        rdma_env_positive("SMG_RDMA_POOL_SLOTS", DEFAULT_RDMA_POOL_SLOTS),
        slot_bytes,
    );
    RdmaConfig {
        // Empty listener IP => the exporter cannot do the cross-node metadata
        // exchange, so the caller stays on the inline path (checked before we build
        // the exporter in `mm_rdma_exporter`).
        listen_ip: mm_settings()
            .rdma_listen_ip
            .value
            .clone()
            .unwrap_or_default(),
        listen_port: rdma_env_parse("SMG_RDMA_LISTEN_PORT", 18515),
        agent_name: RDMA_GATEWAY_AGENT_NAME.to_string(),
        pool_slots,
        slot_bytes,
        slot_ttl: derive_rdma_slot_ttl(),
    }
}

/// Clamp the slot count so the arena (`pool_slots * slot_bytes`) stays within
/// [`MAX_RDMA_ARENA_BYTES`], bounding the startup allocation. Keeps at least one
/// slot; warns when it has to reduce an oversized request.
fn clamp_pool_slots(pool_slots: usize, slot_bytes: usize) -> usize {
    let max_slots = (MAX_RDMA_ARENA_BYTES / slot_bytes.max(1)).max(1);
    if pool_slots > max_slots {
        warn!(
            requested = pool_slots,
            capped = max_slots,
            slot_bytes,
            max_arena_bytes = MAX_RDMA_ARENA_BYTES,
            "EPD RDMA: requested pixel arena exceeds the cap; reducing slot count"
        );
        return max_slots;
    }
    pool_slots
}

/// The worst-case wall time the encode worker may hold a shipped descriptor before
/// and during its one-sided READ: it waits up to `SMG_RDMA_LANDING_WAIT_S` for a
/// free landing slot, then READs for up to `SMG_RDMA_READ_TIMEOUT_S`. These mirror
/// the encode servicer's own knobs (same env names, same defaults) so the two sides
/// cannot drift. The gateway must not reclaim a slot inside this window.
fn worker_max_hold() -> Duration {
    Duration::from_secs(
        rdma_env_parse::<u64>("SMG_RDMA_LANDING_WAIT_S", 120)
            + rdma_env_parse::<u64>("SMG_RDMA_READ_TIMEOUT_S", 60),
    )
}

/// How long a leased slot may live without a free-notif before the reaper
/// force-reclaims it. MUST exceed [`worker_max_hold`] or the TTL races a still-valid
/// READ: the reaper frees the slot, the next image re-leases the SAME address, and
/// the late READ silently returns the WRONG image's pixels. Derived by default
/// (= `worker_max_hold` + [`RDMA_SLOT_TTL_SLACK`]); `--rdma-slot-ttl-s` /
/// `SMG_RDMA_SLOT_TTL_S` overrides, but an override that does not exceed the hold is
/// rejected (see [`resolve_slot_ttl`]).
fn derive_rdma_slot_ttl() -> Duration {
    resolve_slot_ttl(mm_settings().rdma_slot_ttl_s.value, worker_max_hold())
}

/// Apply the TTL invariant to an optional `--rdma-slot-ttl-s` / `SMG_RDMA_SLOT_TTL_S`
/// override: honor it
/// only if it strictly exceeds `hold` (otherwise the reaper could reclaim a slot the
/// worker is still READing and cross-wire images). A too-small override is ignored
/// with a warning in favor of the derived `hold + RDMA_SLOT_TTL_SLACK`. Pure (takes
/// `hold` as a parameter) so the invariant is unit-tested without touching the env.
fn resolve_slot_ttl(override_secs: Option<u64>, hold: Duration) -> Duration {
    if let Some(secs) = override_secs {
        let ttl = Duration::from_secs(secs);
        if ttl > hold {
            return ttl;
        }
        warn!(
            ttl_s = secs,
            hold_s = hold.as_secs(),
            "--rdma-slot-ttl-s / SMG_RDMA_SLOT_TTL_S must exceed the worker's max hold; ignoring override"
        );
    }
    hold + RDMA_SLOT_TTL_SLACK
}

/// Parse a numeric env knob, falling back to `default` when unset or unparsable.
fn rdma_env_parse<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Parse a positive `usize` env knob, falling back to `default` when unset,
/// unparsable, or zero.
fn rdma_env_positive(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn worker_transport_mode_override(workers: Option<&WorkerSelection>) -> Option<TransportMode> {
    primary_worker(workers)?
        .metadata()
        .spec
        .multimodal_tensor_transport
}

fn worker_shm_min_bytes_override(workers: Option<&WorkerSelection>) -> Option<usize> {
    primary_worker(workers)?
        .metadata()
        .spec
        .multimodal_shm_min_bytes
}

/// The worker whose per-worker overrides apply. Multimodal tensors are sent to
/// wherever the vision encoder runs: the encode worker in EPD (so its spec wins),
/// otherwise the single/prefill worker that does the encoding itself.
fn primary_worker(workers: Option<&WorkerSelection>) -> Option<&Arc<dyn Worker>> {
    match workers? {
        WorkerSelection::Single { worker } => Some(worker.worker()),
        WorkerSelection::Disaggregated {
            encode_assignments,
            prefill,
            ..
        } => encode_assignments
            .as_ref()
            .and_then(|assignments| assignments.first())
            .map(|assignment| &assignment.worker)
            .or(Some(prefill)),
    }
}

/// SGLang's declared floating encoder dtype, with float32 for older workers.
pub(super) fn mm_sglang_encoder_input_dtype(workers: Option<&WorkerSelection>) -> EncoderDtype {
    with_worker_encoder_dtype(workers, sglang_wire_dtype)
}

/// Accept only floating encoder inputs; unknown labels retain the legacy wire.
fn sglang_wire_dtype(label: Option<&str>) -> EncoderDtype {
    match label {
        Some("bfloat16") => EncoderDtype::BFloat16,
        Some("float16") => EncoderDtype::Float16,
        _ => EncoderDtype::Float32,
    }
}

/// The wire dtype for the vLLM encoder input.
///
/// Defaults to float32 rather than to the narrower width the TokenSpeed path
/// prefers: a worker only reads the bytes at the width it already knows, so the
/// router keeps sending the widest one until it is told the other end reads
/// something else.
pub(super) fn mm_vllm_encoder_input_dtype(workers: Option<&WorkerSelection>) -> Cow<'static, str> {
    let override_dtype = mm_vllm_encoder_input_dtype_from_env();
    with_worker_encoder_dtype(workers, |worker_dtype| {
        resolve_mm_vllm_encoder_input_dtype(override_dtype, worker_dtype).kept()
    })
}

fn resolve_mm_vllm_encoder_input_dtype<'a>(
    override_dtype: Option<&'static str>,
    worker_dtype: Option<&'a str>,
) -> ResolvedDtype<'a> {
    override_dtype
        .map(ResolvedDtype::Process)
        .or_else(|| worker_dtype.map(ResolvedDtype::Worker))
        .unwrap_or(ResolvedDtype::Process("float32"))
}

/// Where a resolved dtype name lives: the router's overrides and the built-in
/// defaults are the process's own strings; a worker's label lives in its
/// metadata (or in a direct SGLang worker's connection) and is copied only
/// when an assembly keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedDtype<'a> {
    Process(&'static str),
    Worker(&'a str),
}

impl<'a> ResolvedDtype<'a> {
    fn as_str(self) -> &'a str {
        match self {
            Self::Process(dtype) => dtype,
            Self::Worker(dtype) => dtype,
        }
    }

    /// The name as an assembly keeps it for the request: borrowed when it is
    /// the process's own, one copy when it is the worker's.
    fn kept(self) -> Cow<'static, str> {
        match self {
            Self::Process(dtype) => Cow::Borrowed(dtype),
            Self::Worker(dtype) => Cow::Owned(dtype.to_owned()),
        }
    }
}

fn mm_vllm_encoder_input_dtype_from_env() -> Option<&'static str> {
    static DTYPE: OnceLock<Option<String>> = OnceLock::new();
    cached_env_dtype(&DTYPE, "SMG_VLLM_ENCODER_INPUT_DTYPE")
}

pub(super) fn mm_encoder_input_dtype(
    modality: Modality,
    workers: Option<&WorkerSelection>,
) -> Cow<'static, str> {
    let modality_override = mm_modality_encoder_input_dtype_from_env(modality);
    let default_override = mm_default_encoder_input_dtype_from_env();
    with_worker_encoder_dtype(workers, |worker_dtype| {
        resolve_mm_encoder_input_dtype(modality_override, default_override, worker_dtype).kept()
    })
}

fn resolve_mm_encoder_input_dtype<'a>(
    modality_override: Option<&'static str>,
    default_override: Option<&'static str>,
    worker_dtype: Option<&'a str>,
) -> ResolvedDtype<'a> {
    // Use one configurable wire policy across modalities, with an optional
    // per-modality override for encoder contracts that require another dtype.
    modality_override
        .or(default_override)
        .map(ResolvedDtype::Process)
        .or_else(|| worker_dtype.map(ResolvedDtype::Worker))
        .unwrap_or(ResolvedDtype::Process("bfloat16"))
}

fn mm_modality_encoder_input_dtype_from_env(modality: Modality) -> Option<&'static str> {
    static IMAGE_DTYPE: OnceLock<Option<String>> = OnceLock::new();
    static VIDEO_DTYPE: OnceLock<Option<String>> = OnceLock::new();
    static AUDIO_DTYPE: OnceLock<Option<String>> = OnceLock::new();

    match modality {
        Modality::Image | Modality::ImageEmbeds => {
            cached_env_dtype(&IMAGE_DTYPE, "SMG_TOKENSPEED_IMAGE_ENCODER_INPUT_DTYPE")
        }
        Modality::Video => {
            cached_env_dtype(&VIDEO_DTYPE, "SMG_TOKENSPEED_VIDEO_ENCODER_INPUT_DTYPE")
        }
        Modality::Audio => {
            cached_env_dtype(&AUDIO_DTYPE, "SMG_TOKENSPEED_AUDIO_ENCODER_INPUT_DTYPE")
        }
    }
}

fn mm_default_encoder_input_dtype_from_env() -> Option<&'static str> {
    static DEFAULT_DTYPE: OnceLock<Option<String>> = OnceLock::new();
    cached_env_dtype(&DEFAULT_DTYPE, "SMG_TOKENSPEED_ENCODER_INPUT_DTYPE")
}

/// The override `name` names, read from the environment once and borrowed
/// from the cell for the rest of the process.
fn cached_env_dtype(cell: &'static OnceLock<Option<String>>, name: &str) -> Option<&'static str> {
    cell.get_or_init(|| std::env::var(name).ok().filter(|dtype| !dtype.is_empty()))
        .as_deref()
}

/// The label a vLLM worker advertises when its engine rescales and normalizes
/// pixels on device (`GetServerInfoResponse.mm_device_do_normalize`).
pub(super) const MM_DEVICE_DO_NORMALIZE_LABEL: &str = "mm_device_do_normalize";

/// Whether the selected vLLM worker normalizes pixels on device, in which
/// case it takes the pixels' own bytes and would normalize floats twice.
pub(super) fn mm_vllm_device_normalizes(workers: Option<&WorkerSelection>) -> bool {
    primary_worker(workers).is_some_and(|worker| device_normalizes(worker.as_ref()))
}

fn device_normalizes(worker: &dyn Worker) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get(MM_DEVICE_DO_NORMALIZE_LABEL)
        .is_some_and(|value| value == "true")
}

/// `read` over the primary worker's encoder dtype label, borrowed for the
/// call: an explicit label wins; a direct SGLang worker otherwise reads the
/// current connection's declaration, including after reconnects; neither
/// needs a copy to be read.
fn with_worker_encoder_dtype<T>(
    workers: Option<&WorkerSelection>,
    read: impl FnOnce(Option<&str>) -> T,
) -> T {
    let Some(worker) = primary_worker(workers) else {
        return read(None);
    };
    let backend = connected_backend_client(worker.as_ref());
    read(encoder_dtype_label_with_backend(
        worker.as_ref(),
        backend.as_deref(),
    ))
}

/// Preserve explicit labels; infer a dtype only when all connected engines agree.
fn encoder_dtype_label_with_backend<'a>(
    worker: &'a dyn Worker,
    backend: Option<&'a BackendClient>,
) -> Option<&'a str> {
    let spec = &worker.metadata().spec;
    if let Some(dtype) = spec
        .labels
        .get("multimodal_encoder_dtype")
        .filter(|dtype| !dtype.is_empty())
    {
        return Some(dtype.as_str());
    }
    if spec.runtime_type != RuntimeType::Sglang {
        return None;
    }
    let BackendClient::Zmq(client) = backend? else {
        return None;
    };
    let dtype = client.ready_response()?.multimodal_encoder_dtype.as_ref()?;
    client
        .engines()
        .iter()
        .all(|engine| engine.ready_response.multimodal_encoder_dtype.as_ref() == Some(dtype))
        .then_some(dtype.as_str())
}

/// The router's own encoder dtype overrides, read once from the environment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct DtypeOverrides {
    vllm: Option<&'static str>,
    image: Option<&'static str>,
    default: Option<&'static str>,
}

impl DtypeOverrides {
    fn from_env() -> Self {
        Self {
            vllm: mm_vllm_encoder_input_dtype_from_env(),
            image: mm_modality_encoder_input_dtype_from_env(Modality::Image),
            default: mm_default_encoder_input_dtype_from_env(),
        }
    }
}

/// What a request's pixels read from every worker the selection can pick
/// (over `pools`, the pools of the pipeline's mode) before any image is
/// decoded, all three from ONE walk of the pools. The pools are read as the
/// selection reads them (the wildcard model id resolves over the global
/// snapshot), so the workers resolved here are the workers that can be
/// picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageWireFacts {
    /// The dtype every one of those workers reads its image encoder input
    /// in, resolved from what each already advertises (its runtime, its
    /// `multimodal_encoder_dtype` label) and the router's overrides, by the
    /// rules assembly applies to the selected worker. `None` for an empty or
    /// a disagreeing set, and whenever a worker is served otherwise (the
    /// pixels' own bytes for an engine that normalizes on device, a wire
    /// that carries no preprocessed floats): the per-destination write then
    /// stays as it is. `None` as well when the one-pass wire write is
    /// switched off (the `one_pass_wire` setting, `SMG_MM_ONE_PASS_WIRE=0`):
    /// every request then takes the two-pass path (the patch layout, then
    /// the write in the worker's dtype at assembly), which writes the same
    /// bytes.
    pub(crate) dtype: Option<EncoderDtype>,
    /// The byte bound the request's pixel tensors must stay within, when
    /// every one of those workers takes them inline in the gateway's own
    /// Generate message: the gRPC framing's [`WIRE_MESSAGE_CAP`]. `None` when
    /// any may take them another way (an SHM handle, the RDMA lane, a
    /// TRT-LLM worker's file bytes, a ZMQ wire with no such framing) or when
    /// none is known: the framing itself still refuses a message it cannot
    /// carry, as the request's own size.
    pub(crate) cap: Option<usize>,
    /// The rule the frames decode under: every worker of those pools shares
    /// one runtime in a deployment the router can match, and that runtime's
    /// loader rule applies ([`runtime_transparency_policy`]). A model whose
    /// workers in the pools mix runtimes, or has none there, keeps the frame
    /// as decoded, which is the behaviour before this policy existed.
    pub(crate) transparency: TransparencyPolicy,
    /// The one runtime of those workers, under the same rule; `None` for
    /// mixed runtimes or none: the configs then stand as loaded.
    pub(crate) runtime: Option<RuntimeType>,
}

/// [`ImageWireFacts`] for a request to `model_id` over `pools`.
pub(crate) fn mm_image_wire_facts_over(
    registry: &WorkerRegistry,
    model_id: &str,
    pools: &[RoutingPool],
) -> ImageWireFacts {
    let overrides = mm_settings()
        .one_pass_wire
        .value
        .then(DtypeOverrides::from_env);
    image_wire_facts_over(
        registry,
        model_id,
        pools,
        overrides.as_ref(),
        &rdma_lane_stages,
    )
}

/// [`mm_image_wire_facts_over`] with the dtype overrides given (`None` when
/// the one-pass write is off: no dtype is read) and the RDMA lane's reading
/// as a closure, evaluated only when a TokenSpeed candidate comes up (the
/// exporter is built lazily on its first read, an arena and its
/// registration, which a fleet without TokenSpeed never needs), and so that
/// a test reads both states. Each answer folds the workers until one
/// decides it; the walk ends once all three are decided. One pool's
/// snapshot after the other, nothing allocated.
fn image_wire_facts_over(
    registry: &WorkerRegistry,
    model_id: &str,
    pools: &[RoutingPool],
    overrides: Option<&DtypeOverrides>,
    rdma_lane_stages: &dyn Fn() -> bool,
) -> ImageWireFacts {
    // Each answer is `None` once a worker decided it. Open, the dtype holds
    // the overrides and the dtype agreed so far, the cap whether a pool
    // walked whole had a worker, the runtime the one shared so far.
    let mut dtype = overrides.map(|overrides| (overrides, None));
    let mut cap = Some(false);
    let mut runtime = Some(None);
    let snapshot = registry.get_canonical_routing_snapshot(model_id);
    for pool in pools {
        if dtype.is_none() && cap.is_none() && runtime.is_none() {
            break;
        }
        let workers = snapshot.pool(*pool);
        for worker in workers.iter() {
            if let Some((overrides, agreed)) = &mut dtype {
                if agree_on_image_wire_dtype(agreed, std::iter::once(worker), overrides).is_none() {
                    dtype = None;
                }
            }
            if cap.is_some() && !pixels_ride_in_the_message(worker, rdma_lane_stages) {
                cap = None;
            }
            if let Some(shared) = runtime {
                let own = worker.metadata().spec.runtime_type;
                runtime = shared
                    .is_none_or(|shared| shared == own)
                    .then_some(Some(own));
            }
            if dtype.is_none() && cap.is_none() && runtime.is_none() {
                break;
            }
        }
        if let Some(any) = &mut cap {
            *any |= !workers.is_empty();
        }
    }
    ImageWireFacts {
        dtype: dtype.and_then(|(_, agreed)| agreed),
        cap: cap.filter(|any| *any).map(|_| WIRE_MESSAGE_CAP),
        transparency: runtime
            .flatten()
            .map_or(TransparencyPolicy::KeepAlpha, runtime_transparency_policy),
        runtime: runtime.flatten(),
    }
}

/// Defer one-pass writes until every destination has a known, matching
/// dtype: folds `workers` into `agreed` (`None` while no worker has spoken),
/// `None` at the first worker no one-pass layout serves or that disagrees
/// with the dtype agreed so far, `Some(())` when every one of them agrees.
fn agree_on_image_wire_dtype<'a>(
    agreed: &mut Option<EncoderDtype>,
    workers: impl Iterator<Item = &'a Arc<dyn Worker>>,
    overrides: &DtypeOverrides,
) -> Option<()> {
    for worker in workers {
        let backend = connected_backend_client(worker.as_ref());
        let dtype = image_wire_dtype_with_backend(worker.as_ref(), overrides, backend.as_deref())?;
        match agreed {
            None => *agreed = Some(dtype),
            Some(existing) if *existing == dtype => {}
            Some(_) => return None,
        }
    }
    Some(())
}

/// Whether the RDMA lane stages pixels in this process: a build with the real
/// exporter ([`STAGES_OVER_RDMA`]; the default build's exporter constructs but
/// exports nothing, so its bytes ride inline) and the exporter built (the lane
/// on, a listener IP, NIXL up). The build is asked first, so a build without
/// the lane never constructs the exporter from this reading.
fn rdma_lane_stages() -> bool {
    STAGES_OVER_RDMA && mm_rdma_exporter().is_some()
}

/// Whether `worker` takes a request's pixel tensors inline in the Generate
/// message the gateway encodes: a gRPC worker whose runtime reads them from
/// the message. SGLang always does. TokenSpeed stages every encoder input
/// over the RDMA lane whenever the lane stages in this process
/// (`rdma_lane_stages`, read only here: the dispatch's `into_proto(true)` and
/// the EPD encode stage read no per-worker mode); otherwise it and vLLM follow the
/// transport mode (the per-worker override or the router default, read as
/// the SHM path reads it): `inline` rides in the message, and so does `rdma`
/// (vLLM never pulls RDMA, and TokenSpeed without a staging lane falls back
/// to inline); `shm`, and `auto` on a shared `/dev/shm`, send a handle
/// instead. A TRT-LLM worker takes the files' bytes and a ZMQ wire has no
/// such framing.
fn pixels_ride_in_the_message(
    worker: &Arc<dyn Worker>,
    rdma_lane_stages: &dyn Fn() -> bool,
) -> bool {
    let spec = &worker.metadata().spec;
    if spec.connection_mode != ConnectionMode::Grpc {
        return false;
    }
    match spec.runtime_type {
        RuntimeType::Sglang => true,
        RuntimeType::TokenSpeed if rdma_lane_stages() => false,
        RuntimeType::Vllm | RuntimeType::TokenSpeed => {
            match mm_transport_defaults().mode_for(spec.multimodal_tensor_transport) {
                TransportMode::Inline | TransportMode::Rdma => true,
                TransportMode::Shm => !mm_shm_dev_writable(),
                TransportMode::Auto => {
                    !(mm_shm_dev_writable()
                        && local_shm_namespace_id()
                            .is_some_and(|local| worker_matches_shm_namespace(worker, local)))
                }
            }
        }
        RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::External
        | RuntimeType::Generic
        | RuntimeType::Unspecified => false,
    }
}

/// Use one connection snapshot for both the dtype and pending-handshake check.
/// Initialization between those decisions must not freeze a float32 layout.
fn image_wire_dtype_with_backend(
    worker: &dyn Worker,
    overrides: &DtypeOverrides,
    backend: Option<&BackendClient>,
) -> Option<EncoderDtype> {
    let label = encoder_dtype_label_with_backend(worker, backend);
    let spec = &worker.metadata().spec;
    if spec.runtime_type == RuntimeType::Sglang
        && spec.connection_mode == ConnectionMode::Zmq
        && label.is_none()
        && backend.is_none()
    {
        return None;
    }
    image_wire_dtype(
        spec.runtime_type,
        label,
        device_normalizes(worker),
        overrides,
    )
}

/// One worker's image wire dtype under assembly's rules; `None` when no
/// one-pass layout can serve it.
fn image_wire_dtype(
    runtime: RuntimeType,
    label: Option<&str>,
    device_normalizes: bool,
    overrides: &DtypeOverrides,
) -> Option<EncoderDtype> {
    let dtype = match runtime {
        RuntimeType::Sglang => sglang_wire_dtype(label),
        RuntimeType::Vllm if device_normalizes => return None,
        RuntimeType::Vllm => wire_dtype(
            resolve_mm_vllm_encoder_input_dtype(overrides.vllm, label).as_str(),
            true,
        ),
        RuntimeType::TokenSpeed => wire_dtype(
            resolve_mm_encoder_input_dtype(overrides.image, overrides.default, label).as_str(),
            false,
        ),
        RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::Generic
        | RuntimeType::External
        | RuntimeType::Unspecified => return None,
    };
    (dtype != EncoderDtype::Uint8).then_some(dtype)
}

fn log_transport_config_once(defaults: MmTransportDefaults) {
    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| {
        info!(
            mode = %defaults.mode,
            shm_min_bytes = defaults.shm_min_bytes,
            dev_writable = mm_shm_dev_writable(),
            "Multimodal tensor transport configured"
        );
    });
}

fn log_unknown_transport_once(value: &str) {
    static WARNED: OnceLock<()> = OnceLock::new();
    WARNED.get_or_init(|| {
        warn!(
            value,
            "Unknown multimodal tensor transport value; expected inline|shm|auto|rdma, using inline"
        );
    });
}

fn log_invalid_shm_min_bytes_once(value: &str) {
    static WARNED: OnceLock<()> = OnceLock::new();
    WARNED.get_or_init(|| {
        warn!(
            value,
            "Invalid multimodal SHM min-bytes value; expected a non-negative integer, using default"
        );
    });
}

/// Whether the worker is *verified* to share SMG's `/dev/shm`, making the SHM
/// transport safe for this payload.
///
/// Rather than inferring locality from the worker URL (TCP loopback proves only
/// network locality, not a shared `/dev/shm`), the worker advertises its
/// `/dev/shm` filesystem identity (`<boot_id>:<st_dev of /dev/shm>`) via
/// `GetServerInfo`, which discovery stores in the worker's `shm_namespace_id`
/// label. Two processes share `/dev/shm` iff these tokens match: `boot_id` pins
/// the host, and `st_dev` is the tmpfs superblock device, identical whenever the
/// same tmpfs backs both `/dev/shm` mounts — including separate containers that
/// share it via `--ipc`/bind-mount (where mount-namespace inodes differ but the
/// underlying superblock is the same). We compare the worker's token to ours:
/// equal ⇒ shared. A missing/empty token or any mismatch is treated as
/// non-sharing, so `auto` safely falls back to inline.
fn worker_shares_dev_shm(workers: Option<&WorkerSelection>, skip_pixel_values: bool) -> bool {
    let Some(local) = local_shm_namespace_id() else {
        return false;
    };
    match workers {
        Some(WorkerSelection::Single { worker }) => {
            worker_matches_shm_namespace(worker.worker(), local)
        }
        Some(WorkerSelection::Disaggregated {
            encode_assignments,
            prefill,
            decode,
            ..
        }) => {
            if !skip_pixel_values {
                if let Some(encode_assignments) = encode_assignments {
                    // EPD: encoder_input (pixels) ships gateway -> encode worker, so SHM
                    // is safe only if every encode worker assigned in this request shares
                    // the gateway's /dev/shm. A mixed local/remote fan-out must fall back
                    // to inline/RDMA rather than giving a remote worker an unreadable SHM handle.
                    return encode_assignments
                        .iter()
                        .all(|assignment| worker_matches_shm_namespace(&assignment.worker, local));
                }
            }
            worker_matches_shm_namespace(prefill, local)
                && worker_matches_shm_namespace(decode.worker(), local)
        }
        None => false,
    }
}

fn worker_matches_shm_namespace(worker: &Arc<dyn Worker>, local: &str) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get("shm_namespace_id")
        .is_some_and(|id| !id.is_empty() && id == local)
}

/// This process's `/dev/shm` filesystem identity: `<boot_id>:<st_dev of /dev/shm>`.
/// `boot_id` pins the host (it is not namespaced) and `st_dev` is the tmpfs
/// superblock device backing `/dev/shm`; together they identify the tmpfs so two
/// processes sharing it (even across containers via `--ipc`/bind-mount) produce
/// the same token. Computed once; `None` if it can't be determined (then `auto`
/// stays inline).
fn local_shm_namespace_id() -> Option<&'static str> {
    static ID: OnceLock<Option<String>> = OnceLock::new();
    ID.get_or_init(compute_shm_namespace_id).as_deref()
}

#[cfg(unix)]
fn compute_shm_namespace_id() -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let boot_id = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let shm_dev = std::fs::metadata("/dev/shm").ok()?.dev();
    Some(format!("{}:{shm_dev}", boot_id.trim()))
}

#[cfg(not(unix))]
fn compute_shm_namespace_id() -> Option<String> {
    None
}

#[cfg(all(
    test,
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[path = "../../../../tests/unit/routers/grpc/multimodal/transport/allocation_pins.rs"]
mod allocation_pins;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/transport/tests.rs"]
mod tests;
