//! Per-engine wire protocol modules plus the engine-neutral seam the transport
//! and connector are generic over.
//!
//! vLLM's EngineCore protocol, TokenSpeed's native msgpack protocol (issues
//! #2003/#2006), SGLang's scheduler structs (spoken by the SMG plugin inside
//! the scheduler) and the TensorRT-LLM shim's request (answered with that
//! plugin's slim records) live alongside each other. All are msgpack-over-ZMQ with a
//! single-byte request-type frame and share the same transport — only the
//! message struct shapes differ, so the transport and connector are
//! parameterized over the [`EngineProtocol`] trait and each engine family
//! provides one implementation.

use std::time::Duration;

use bytes::Bytes;

use self::{
    cache_hits::CacheHits, handshake::EngineCoreReadyResponse, kv_transfer::KvTransferStats,
};
use crate::{
    codec::{FrameStr, OpaqueValue},
    Result,
};

pub mod cache_hits;
pub mod control;
pub mod handshake;
pub mod kv_transfer;
pub(crate) mod positional;
pub mod sglang;
pub mod tokenspeed;
pub mod trtllm;
pub mod vllm;

/// Engine-neutral per-rank load signal. Each protocol maps its native scheduler
/// stats into this shape (vLLM its `SchedulerStats`, TokenSpeed and SGLang the
/// load tail of their slim batches), so the connector and gateway consume one
/// load type regardless of engine.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineLoad {
    /// Requests currently in model-execution batches.
    pub num_running: u64,
    /// Total waiting requests, including deferred requests.
    pub num_waiting: u64,
    /// KV-cache usage ratio (`1.0` == 100%).
    pub kv_cache_usage: f64,
    /// Non-evictable active KV occupancy when distinct from `kv_cache_usage`
    /// (for example `Some(0.0)` once engine-confirmed completion empties the rank).
    pub active_kv_usage: Option<f64>,
    /// Prompt plus committed output tokens held by this rank, when reported.
    pub num_resident_tokens: Option<u64>,
    /// Prompt tokens still to compute, excluding cached prefixes, when reported.
    pub num_waiting_uncached_tokens: Option<u64>,
    /// Estimated running prefill token-work at the report's sample time.
    pub estimated_running_prefill_tokens: Option<f64>,
    /// Tokens per second for aging the running-work estimate.
    pub estimated_prefill_token_rate: Option<f64>,
}

/// A *wave* is vLLM's term (not ours) for one round of work by a data-parallel
/// group whose ranks step in lockstep: they all-reduce every step, so they drain
/// the wave together and then all park. A request handed to one parked rank
/// leaves the others asleep until someone starts the next wave. Upstream names:
/// `current_wave`, `wave_complete`, `START_DP_WAVE` in
/// `vllm/v1/engine/core.py`. Only vLLM's MoE data parallelism steps this way;
/// dense DP ranks are independent and report no waves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveEvent {
    /// The group drained this wave and is now parked (vLLM `wave_complete`).
    Complete(u64),
    /// A rank took a request for an already-drained wave and needs the rest of
    /// the group started on this one (vLLM `start_wave`).
    Start(u64),
}

/// An engine's answer to a utility RPC (vLLM `call_utility`), matched to the
/// waiting caller by `call_id`. Protocols without utility RPCs never produce
/// one.
#[derive(Debug, Clone, PartialEq)]
pub struct UtilityReply {
    pub call_id: i64,
    /// The returned value, or the engine's failure message.
    pub outcome: std::result::Result<OpaqueValue, String>,
}

/// A single per-request output decoded from one engine tick. Lets the
/// engine-neutral connector route outputs to their request streams without
/// knowing the concrete protocol payload.
pub trait EngineOutput {
    /// The request id this output belongs to (the registry routing key).
    fn request_id(&self) -> &str;
    /// Whether this output is terminal for the request.
    fn finished(&self) -> bool;
    /// Whether this terminal output completed normally (as opposed to a client
    /// abort or validation/request error that freed blocks immediately without
    /// a KV handoff).
    fn completed_normally(&self) -> bool {
        self.finished()
    }
    /// Generated tokens prove the engine finished receiving the remote prompt.
    fn generated_tokens(&self) -> bool {
        false
    }
    /// Whether a terminal output leaves KV blocks pinned in the engine past
    /// this output (for example, vLLM disaggregated prefill handing off
    /// `kv_transfer_params` to a remote decode worker).
    fn retains_kv_on_finish(&self) -> bool {
        false
    }
    /// Replace the id with the request's own copy, shared by every output
    /// of the request: an output waiting in its stream then keeps no view of
    /// the step frame it was decoded from.
    fn own_request_id(&mut self, id: FrameStr);
    /// The id as this output holds it, shared by a reference count: the
    /// step's finished set keeps it without a copy.
    fn request_id_shared(&self) -> FrameStr;
}

/// The ids of a step's finished outputs, each shared with its output, in a
/// vector sized once: a step without a finish allocates nothing for it.
pub(crate) fn finished_request_ids<O: EngineOutput>(outputs: &[O]) -> Vec<FrameStr> {
    let finished = outputs.iter().filter(|output| output.finished()).count();
    let mut ids = Vec::with_capacity(finished);
    ids.extend(
        outputs
            .iter()
            .filter(|output| output.finished())
            .map(EngineOutput::request_id_shared),
    );
    ids
}

/// One decoded engine tick: the per-request outputs plus the piggybacked load
/// signal and any out-of-band finished ids. The connector consumes this shape
/// for every protocol.
pub struct EngineBatch<O> {
    /// The DP rank / ZMQ index the batch came from.
    pub engine_index: u32,
    /// Per-request outputs produced in this tick.
    pub outputs: Vec<O>,
    /// Request ids finished in this tick, including ones the connector could
    /// derive from a terminal output: a protocol without an out-of-band finish
    /// channel may list them here too. The connector unions both sources, so
    /// the overlap is harmless. An id a terminal output also carries is shared
    /// with it; an out-of-band id (a wire's own finished set) is the decoded
    /// string, moved in without a further copy.
    pub finished_request_ids: Vec<FrameStr>,
    /// Per-rank load signal, when the protocol carries it (`None` otherwise).
    pub load: Option<EngineLoad>,
    /// The KV-transfer samples the rank's connector reported with this tick,
    /// when the protocol carries them and the connector recorded any (`None`
    /// on every other tick, which is most of them: hence boxed).
    pub kv_transfer: Option<Box<KvTransferStats>>,
    /// The prompt tokens the tick's admissions found cached, by the cache
    /// tier that served them, when the protocol carries them and any were
    /// (`None` on every other tick, which is most of them: hence boxed).
    pub cache_hits: Option<Box<CacheHits>>,
    /// Wave-control notification from a lockstep engine group (`None` on every
    /// ordinary tick).
    pub wave: Option<WaveEvent>,
    /// A utility RPC reply (`None` on every ordinary tick).
    pub utility: Option<UtilityReply>,
}

impl<O> Default for EngineBatch<O> {
    fn default() -> Self {
        Self {
            engine_index: 0,
            outputs: Vec::new(),
            finished_request_ids: Vec::new(),
            load: None,
            kv_transfer: None,
            cache_hits: None,
            wave: None,
            utility: None,
        }
    }
}

/// A per-engine wire protocol spoken over the shared ZMQ transport.
///
/// The transport and connector are generic over this trait; each engine family
/// (vLLM EngineCore, TokenSpeed) provides one zero-sized implementation. Only
/// the struct shapes and framing differ — the request registry, streaming,
/// auto-abort, and load tracking are shared.
pub trait EngineProtocol: Send + Sync + 'static {
    /// The typed add-request the connector submits.
    type Request: Send + 'static;
    /// The typed per-request output streamed back.
    type Output: EngineOutput + Send + 'static;
    /// What this protocol reads off an engine's handshake and needs when it
    /// frames that engine's requests or decodes its outputs: where the engine
    /// declared the optional output columns this client knows, whether its
    /// request decoder resolves tensors sent as auxiliary frames, which form
    /// of a request its release reads (`()` for a protocol that needs none).
    /// Read once for each engine as it connects
    /// ([`EngineProtocol::read_layout`]): an engine's own is handed to every
    /// [`EngineProtocol::encode_add`] of a request it is sent, and the one
    /// the engines of its connection agree on (the default where they
    /// differ) to every [`EngineProtocol::decode_batch`].
    type Layout: Clone + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static;

    /// The single-byte request-type frame prepended to an add-request.
    fn add_frame() -> Bytes;
    /// The single-byte request-type frame prepended to an abort.
    fn abort_frame() -> Bytes;

    /// The request's id (the registry routing key).
    fn request_id(request: &Self::Request) -> &str;
    /// Wire id to replace when a retry could receive a previous attempt's outputs.
    /// Protocols with an immutable id reject reuse until the abort is reconciled.
    fn retry_id_mut(_request: &mut Self::Request) -> Option<&mut String> {
        None
    }
    /// The prompt tokens of an add-request: what the engine has to prefill
    /// before the request's first output.
    fn prompt_tokens(request: &Self::Request) -> u64;
    /// Whether the engine reports this request on every scheduler step that
    /// decodes it, so an engine silent with such a request in flight is a
    /// scheduler that is not stepping: the connector counts the silence it
    /// reports over these requests only. A request the engine reports at
    /// intervals (one that does not stream, whose output comes at its end or
    /// every forced interval; one streamed every so many tokens) is quiet
    /// while healthy, and is left out of that count.
    fn reported_every_step(request: &Self::Request) -> bool;
    /// SMG-pinned DP rank, if any (else the sole engine is used).
    fn data_parallel_rank(request: &Self::Request) -> Option<u32>;
    /// Whether `request` can leave KV blocks pinned in the engine past its
    /// terminal output (for example, vLLM disaggregated prefill with
    /// `do_remote_decode: true` or TensorRT-LLM `context_only` requests).
    fn retains_kv_on_finish(_request: &Self::Request) -> bool {
        false
    }
    /// Whether cancelling a request can leave an asynchronous KV receive in flight.
    fn retains_kv_on_abort(_request: &Self::Request) -> bool {
        false
    }
    /// Whether load snapshots attached to terminal output batches still count
    /// requests finishing in that batch (pre-commit counts, such as TokenSpeed).
    /// Backends that publish post-commit counts (vLLM v1) or cached load tails
    /// (SGLang) return `false`, requiring explicit `(0, 0)` idle snapshots to
    /// reconcile unacknowledged local aborts.
    fn stats_count_finishing() -> bool {
        false
    }
    /// Maximum staleness of a backend's cached load snapshot; aborts within
    /// this window cannot be reconciled by `raw_counts` alone.
    fn load_stats_cache_window() -> Duration {
        Duration::ZERO
    }
    /// Reject fields this client cannot represent on the wire.
    fn validate(request: &Self::Request) -> Result<()>;
    /// Encode the add payload plus any aux tensor frames (empty on the text
    /// path) for an engine of `layout`.
    fn encode_add(request: &Self::Request, layout: &Self::Layout) -> Result<(Vec<u8>, Vec<Bytes>)>;
    /// Encode the abort payload for one request id.
    fn encode_abort(request_id: &str) -> Result<Vec<u8>>;
    /// Encode "start `wave` on every rank" as `(request-type frame, payload)`.
    /// No rank is excluded: a rank that skips the update keeps an older wave
    /// number, and an engine ignores any wave below its own. `Ok(None)` when
    /// the protocol has no wave protocol — its ranks run independently, so
    /// there is nothing to wake.
    fn encode_start_wave(wave: u64) -> Result<Option<(Bytes, Vec<u8>)>>;
    /// Encode a utility (control) call, `method(*args)` on one rank answered by
    /// a [`UtilityReply`] under `call_id`, as `(request-type frame, payload)`.
    /// `Ok(None)` when the protocol has no control messages.
    fn encode_utility(
        _call_id: i64,
        _method: &str,
        _args: &[OpaqueValue],
    ) -> Result<Option<(Bytes, Vec<u8>)>> {
        Ok(None)
    }
    /// Check the positional layouts the engine declared at its handshake
    /// ([`EngineCoreReadyResponse::positional_layouts`], the field order of
    /// each array-encoded struct it decodes) against the prefixes this
    /// protocol's encoders fill, once per engine before its first request: a
    /// struct whose field order moved under this client is named here, with
    /// the field that differs, instead of failing every request it is sent
    /// in. `Ok(())` for an engine that declares no layouts, and for a
    /// protocol with no positional request structs to check.
    fn check_layouts(_ready: &EngineCoreReadyResponse) -> Result<()> {
        Ok(())
    }
    /// An engine's [`EngineProtocol::Layout`], read off its ready
    /// response: the positions the engine declares for the optional
    /// output columns this protocol knows, unset (the default) for a column
    /// it does not declare, and what it declares its request decoder
    /// resolves. Never an error: an engine that declares nothing is an older
    /// engine, whose requests are framed and whose outputs decode as they
    /// always were.
    fn read_layout(_ready: &EngineCoreReadyResponse) -> Self::Layout {
        Self::Layout::default()
    }
    /// Decode one output message (frame 0 plus ordered aux frames) into a
    /// batch, reading the optional output columns where `layout` puts them.
    fn decode_batch(frames: &[Bytes], layout: &Self::Layout) -> Result<EngineBatch<Self::Output>>;
}
