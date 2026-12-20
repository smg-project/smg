use std::time::Duration;

use bytes::Bytes;

use self::{handshake::EngineCoreReadyResponse, kv_transfer::KvTransferStats};
use crate::{
    codec::{FrameStr, OpaqueValue},
    Result,
};

pub mod control;
pub mod handshake;
pub mod kv_transfer;
pub(crate) mod positional;
pub mod sglang;
pub mod tokenspeed;
pub mod trtllm;
pub mod vllm;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineLoad {
    pub num_running: u64,
    pub num_waiting: u64,
    pub kv_cache_usage: f64,
    pub active_kv_usage: Option<f64>,
    pub num_resident_tokens: Option<u64>,
    pub num_waiting_uncached_tokens: Option<u64>,
    pub estimated_running_prefill_tokens: Option<f64>,
    pub estimated_prefill_token_rate: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveEvent {
    Complete(u64),
    Start(u64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct UtilityReply {
    pub call_id: i64,
    pub outcome: std::result::Result<OpaqueValue, String>,
}

pub trait EngineOutput {
    fn request_id(&self) -> &str;
    fn finished(&self) -> bool;
    /// Whether this terminal output completed normally, as opposed to a client abort or
    /// validation/request error that freed blocks immediately without a KV handoff.
    fn completed_normally(&self) -> bool {
        self.finished()
    }
    fn generated_tokens(&self) -> bool {
        false
    }
    fn retains_kv_on_finish(&self) -> bool {
        false
    }
    fn own_request_id(&mut self, id: FrameStr);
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

pub struct EngineBatch<O> {
    pub engine_index: u32,
    pub outputs: Vec<O>,
    pub finished_request_ids: Vec<FrameStr>,
    pub load: Option<EngineLoad>,
    /// The KV-transfer samples the rank's connector reported with this tick,
    /// when the protocol carries them and the connector recorded any (`None`
    /// on every other tick, which is most of them: hence boxed).
    pub kv_transfer: Option<Box<KvTransferStats>>,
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
            wave: None,
            utility: None,
        }
    }
}

pub trait EngineProtocol: Send + Sync + 'static {
    type Request: Send + 'static;
    type Output: EngineOutput + Send + 'static;
    type Layout: Clone + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static;

    fn add_frame() -> Bytes;
    fn abort_frame() -> Bytes;

    fn request_id(request: &Self::Request) -> &str;
    /// Protocols with an immutable id reject reuse until the abort is reconciled.
    fn retry_id_mut(_request: &mut Self::Request) -> Option<&mut String> {
        None
    }
    fn prompt_tokens(request: &Self::Request) -> u64;
    /// The connector counts silence only over requests the engine reports every step; a request
    /// reported at intervals is quiet while healthy.
    fn reported_every_step(request: &Self::Request) -> bool;
    fn data_parallel_rank(request: &Self::Request) -> Option<u32>;
    fn retains_kv_on_finish(_request: &Self::Request) -> bool {
        false
    }
    fn retains_kv_on_abort(_request: &Self::Request) -> bool {
        false
    }
    /// Whether load snapshots on terminal output batches still count requests finishing in that
    /// batch; `false` requires explicit `(0, 0)` idle snapshots to reconcile local aborts.
    fn stats_count_finishing() -> bool {
        false
    }
    fn load_stats_cache_window() -> Duration {
        Duration::ZERO
    }
    fn validate(request: &Self::Request) -> Result<()>;
    fn encode_add(request: &Self::Request, layout: &Self::Layout) -> Result<(Vec<u8>, Vec<Bytes>)>;
    fn encode_abort(request_id: &str) -> Result<Vec<u8>>;
    /// No rank is excluded: a rank that skips the update keeps an older wave number, and an engine
    /// ignores any wave below its own; `Ok(None)` when the protocol has no waves.
    fn encode_start_wave(wave: u64) -> Result<Option<(Bytes, Vec<u8>)>>;
    fn encode_utility(
        _call_id: i64,
        _method: &str,
        _args: &[OpaqueValue],
    ) -> Result<Option<(Bytes, Vec<u8>)>> {
        Ok(None)
    }
    fn check_layouts(_ready: &EngineCoreReadyResponse) -> Result<()> {
        Ok(())
    }
    fn read_layout(_ready: &EngineCoreReadyResponse) -> Self::Layout {
        Self::Layout::default()
    }
    fn decode_batch(frames: &[Bytes], layout: &Self::Layout) -> Result<EngineBatch<Self::Output>>;
}
