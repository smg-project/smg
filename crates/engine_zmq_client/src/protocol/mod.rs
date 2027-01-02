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

/// Engine-neutral per-rank load signal.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineLoad {
    pub num_running: u64,
    pub num_waiting: u64,
    /// Deferred waiting requests (such as vLLM `WAITING_FOR_REMOTE_KVS`) kept out of
    /// `num_waiting` while still counting as engine-side work for idle checks and DP routing.
    pub num_skipped_waiting: u64,
    /// A ratio: `1.0` is a full cache, not 100.
    pub kv_cache_usage: f64,
    pub active_kv_usage: Option<f64>,
    pub num_resident_tokens: Option<u64>,
    pub num_waiting_uncached_tokens: Option<u64>,
    pub estimated_running_prefill_tokens: Option<f64>,
    pub estimated_prefill_token_rate: Option<f64>,
}

/// A wave notice from a vLLM data-parallel group whose ranks step in lockstep: the group drained
/// the numbered round of work (a *wave*) and parked, or a rank needs the group started on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveEvent {
    Complete(u64),
    Start(u64),
}

/// An engine's answer to a utility RPC (vLLM `call_utility`), matched to the waiting caller by
/// `call_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct UtilityReply {
    pub call_id: i64,
    pub outcome: std::result::Result<OpaqueValue, String>,
}

/// A single per-request output decoded from one engine tick.
pub trait EngineOutput {
    /// The request id this output belongs to (the registry routing key).
    fn request_id(&self) -> &str;
    /// Whether this output is terminal for the request.
    fn finished(&self) -> bool;
    /// Whether this terminal output completed normally, as opposed to a client abort or
    /// validation/request error that freed blocks immediately without a KV handoff.
    fn completed_normally(&self) -> bool {
        self.finished()
    }
    /// Whether this output carries generated tokens, which proves the engine finished receiving a
    /// remote prompt; `false` from a protocol that does not tell.
    fn generated_tokens(&self) -> bool {
        false
    }
    /// Whether a terminal output leaves KV blocks pinned in the engine past this output (for
    /// example, vLLM disaggregated prefill handing off `kv_transfer_params` to a remote decode
    /// worker).
    fn retains_kv_on_finish(&self) -> bool {
        false
    }
    /// Replace the id with the request's own copy, shared by every output of the request: an output
    /// waiting in its stream then keeps no view of the step frame it was decoded from.
    fn own_request_id(&mut self, id: FrameStr);
    /// The id as this output holds it, shared by a reference count: the step's finished set keeps
    /// it without a copy.
    fn request_id_shared(&self) -> FrameStr;
}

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

pub use self::kv_transfer::{StepMetrics, StepTelemetry};

/// One decoded engine tick: the per-request outputs plus the piggybacked load signal and any
/// out-of-band finished ids.
pub struct EngineBatch<O> {
    pub engine_index: u32,
    pub outputs: Vec<O>,
    pub finished_request_ids: Vec<FrameStr>,
    pub load: Option<EngineLoad>,
    /// The KV-transfer samples the rank's connector reported with this tick,
    /// when the protocol carries them and the connector recorded any (`None`
    /// on every other tick, which is most of them: hence boxed).
    pub kv_transfer: Option<Box<KvTransferStats>>,
    /// The tick's cached prompt tokens by source, if any (`None` on most ticks: hence boxed).
    pub cache_hits: Option<Box<CacheHits>>,
    pub preemptions: u64,
    pub eager_step: Option<bool>,
    /// Wave-control notification from a lockstep engine group (`None` on every
    /// ordinary tick).
    pub wave: Option<WaveEvent>,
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
            preemptions: 0,
            eager_step: None,
            wave: None,
            utility: None,
        }
    }
}

/// A per-engine wire protocol spoken over the shared ZMQ transport.
pub trait EngineProtocol: Send + Sync + 'static {
    /// The typed add-request the connector submits.
    type Request: Send + 'static;
    /// The typed per-request output streamed back.
    type Output: EngineOutput + Send + 'static;
    /// What this protocol reads off an engine's handshake to frame its requests and decode its
    /// outputs (`()` for a protocol that needs none).
    type Layout: Clone + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static;

    /// The single-byte request-type frame prepended to an add-request.
    fn add_frame() -> Bytes;
    /// The single-byte request-type frame prepended to an abort.
    fn abort_frame() -> Bytes;

    /// The request's id (the registry routing key).
    fn request_id(request: &Self::Request) -> &str;
    /// Protocols with an immutable id reject reuse until the abort is reconciled.
    fn retry_id_mut(_request: &mut Self::Request) -> Option<&mut String> {
        None
    }
    /// The prompt tokens of an add-request: what the engine has to prefill before the request's
    /// first output.
    fn prompt_tokens(request: &Self::Request) -> u64;
    /// The connector counts silence only over requests the engine reports every step; a request
    /// reported at intervals is quiet while healthy.
    fn reported_every_step(request: &Self::Request) -> bool;
    /// The data-parallel rank SMG pinned the request to; `None` lets the client pick the least
    /// loaded rank.
    fn data_parallel_rank(request: &Self::Request) -> Option<u32>;
    /// Whether `request` can leave KV blocks pinned in the engine past its terminal output, as a
    /// disaggregated prefill that hands its KV to a remote decode worker does.
    fn retains_kv_on_finish(_request: &Self::Request) -> bool {
        false
    }
    /// Whether cancelling a request can leave an asynchronous KV receive in flight.
    fn retains_kv_on_abort(_request: &Self::Request) -> bool {
        false
    }
    /// Whether load snapshots on terminal output batches still count requests finishing in that
    /// batch; `false` requires explicit `(0, 0)` idle snapshots to reconcile local aborts.
    fn stats_count_finishing() -> bool {
        false
    }
    /// How stale an engine's cached load snapshot can be: an idle snapshot does not settle a local
    /// abort made within this window.
    fn load_stats_cache_window() -> Duration {
        Duration::ZERO
    }
    /// Reject fields this client cannot represent on the wire.
    fn validate(request: &Self::Request) -> Result<()>;
    /// Encode the add payload plus any aux tensor frames (empty on the text path) for an engine of
    /// `layout`.
    fn encode_add(request: &Self::Request, layout: &Self::Layout) -> Result<(Vec<u8>, Vec<Bytes>)>;
    /// Encode the abort payload for one request id.
    fn encode_abort(request_id: &str) -> Result<Vec<u8>>;
    /// No rank is excluded: a rank that skips the update keeps an older wave number, and an engine
    /// ignores any wave below its own; `Ok(None)` when the protocol has no waves.
    fn encode_start_wave(wave: u64) -> Result<Option<(Bytes, Vec<u8>)>>;
    /// Encode a utility (control) call, `method(*args)` on one rank answered by a [`UtilityReply`]
    /// under `call_id`, as `(request-type frame, payload)`.
    fn encode_utility(
        _call_id: i64,
        _method: &str,
        _args: &[OpaqueValue],
    ) -> Result<Option<(Bytes, Vec<u8>)>> {
        Ok(None)
    }
    /// Checks the field orders an engine declared at its handshake against those this protocol's
    /// encoders fill, once before its first request; an error names the field that moved.
    fn check_layouts(_ready: &EngineCoreReadyResponse) -> Result<()> {
        Ok(())
    }
    /// An engine's [`EngineProtocol::Layout`], read off its ready response; an optional output
    /// column the engine does not declare stays unset.
    fn read_layout(_ready: &EngineCoreReadyResponse) -> Self::Layout {
        Self::Layout::default()
    }
    /// Negotiates the shared output layout across connected ranks; defaults to requiring equality.
    fn shared_layout(layouts: &[Self::Layout]) -> Self::Layout {
        match layouts.first() {
            Some(first) if layouts.iter().all(|layout| layout == first) => first.clone(),
            _ => Self::Layout::default(),
        }
    }
    /// Decode one output message (frame 0 plus ordered aux frames) into a batch, reading the
    /// optional output columns where `layout` puts them.
    fn decode_batch(frames: &[Bytes], layout: &Self::Layout) -> Result<EngineBatch<Self::Output>>;
}
