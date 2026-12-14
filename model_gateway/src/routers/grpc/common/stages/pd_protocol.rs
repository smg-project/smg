//! Per-runtime PD (prefill/decode) disaggregation protocol descriptors.
//!
//! Every way one runtime's PD implementation differs from another's is a row
//! in [`PdProtocol::for_runtime`]: dispatch shape, rendezvous carrier, DP
//! placement carrier, and the encode handoff of its EPD (encode/prefill/decode)
//! form. Stage code branches on these semantic axes, never on `RuntimeType`
//! identity, so teaching the router a new runtime's PD protocol means deciding
//! the four axes in one place — the exhaustive match below turns a skipped
//! decision into a compile error instead of an audit of scattered
//! `== RuntimeType::X` checks.
//!
//! The encode handoff's form is the worker crate's word for the runtime
//! ([`encode_handoff`], an exhaustive match of its own): the table takes it,
//! and so does a controller's reading of a worker it found, so one rule
//! states the form for both.

use smg_worker::{identity::basic::RuntimeType, pd::encode::encode_handoff};

/// Shape of the disaggregated dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdDispatch {
    /// Prefill runs to completion first, then decode: the router relays the
    /// KV handoff state between the sides (vLLM `kv_transfer_params`).
    Sequential,
    /// Prefill and decode dispatch together and rendezvous on bootstrap info
    /// carried in the request itself. The decode side's first output follows
    /// the prefill side's KV handoff, and may come an engine step before the
    /// prefill side's own response: the prefill silence rule takes it as the
    /// prefill worker's sign of life (`liveness::prefill_side_reprieve`). A
    /// runtime whose decode could answer without the handoff does not fit
    /// this shape as it stands.
    Parallel,
}

/// How the prefill/decode rendezvous travels to the engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdRendezvous {
    /// SGLang-style `DisaggregatedParams` bootstrap metadata (host, port,
    /// room), injected by `helpers::maybe_inject_pd_metadata`.
    SglangBootstrap,
    /// KV bootstrap host/port/room fields on the generate request
    /// (TokenSpeed), injected by `helpers::maybe_inject_pd_rendezvous`.
    KvBootstrapRoom,
    /// No in-request rendezvous: the sequential dispatch path relays the
    /// handoff state between the sides instead.
    None,
}

/// How DP placement constrains rendezvous construction; requests also carry rank pins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DpPlacement {
    /// The engine honors the per-request `data_parallel_rank` pin field, set
    /// on each side from its selected dp-aware virtual worker.
    PinField,
    /// The room encodes the prefill rank: the prefill engine places a request
    /// by its room's residue, a rank pin yielding to it, and the decode
    /// receiver locates its KV source there. Each request also carries its
    /// selected rank pin; an engine must support PD pins to honor independent
    /// decode placement.
    RoomResidue,
}

/// How an encode worker's output reaches the prefill side under EPD: the
/// worker crate's three forms. What each form asks of this gateway stands
/// over the table ([`PdProtocol::for_runtime`]).
pub(crate) use smg_worker::pd::encode::EncodeHandoff;

/// PD disaggregation protocol for one runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PdProtocol {
    pub dispatch: PdDispatch,
    pub rendezvous: PdRendezvous,
    pub dp_placement: DpPlacement,
    /// `None`: the runtime serves PD but no encode role beside it.
    pub encode: Option<EncodeHandoff>,
}

impl PdProtocol {
    /// The PD protocol table. `None` means the runtime does not support PD
    /// disaggregated mode.
    ///
    /// The `encode` column is the worker crate's word for the runtime. What
    /// each of its forms asks of this gateway:
    ///
    /// - `PreparedInput`: SGLang E-local processing and native transfer,
    ///   followed by P layout export.
    /// - `Rendezvous`: the gateway mints one bootstrap room per encode item
    ///   and carries it in the prefill request; the encode job is dispatched
    ///   beside the prefill/decode pair and the prefill side pulls the
    ///   embedding at the room. The encoder is reached by its RPC (a gRPC
    ///   encode worker) or by the encode frame of an encode server on the
    ///   ZMQ lane (TokenSpeed).
    /// - `Push`: the encoder answers first, with the prompt's expanded
    ///   identity and the transfer handles; the prefill side consumes a
    ///   pixel-less prompt that names them. A push connector also needs the
    ///   consumer replica's address and gateway-minted transfer ids, which
    ///   the gateway releases when the prefill side never takes them (vLLM's
    ///   EC connectors). The handoff is bound to the replica it reserved on,
    ///   so an attempt that encoded is never replayed on another pair.
    pub(crate) fn for_runtime(runtime: RuntimeType) -> Option<Self> {
        match runtime {
            RuntimeType::Sglang => Some(Self {
                dispatch: PdDispatch::Parallel,
                rendezvous: PdRendezvous::SglangBootstrap,
                dp_placement: DpPlacement::RoomResidue,
                encode: encode_handoff(runtime),
            }),
            RuntimeType::Vllm => Some(Self {
                dispatch: PdDispatch::Sequential,
                rendezvous: PdRendezvous::None,
                dp_placement: DpPlacement::PinField,
                encode: encode_handoff(runtime),
            }),
            RuntimeType::TokenSpeed => Some(Self {
                dispatch: PdDispatch::Parallel,
                rendezvous: PdRendezvous::KvBootstrapRoom,
                dp_placement: DpPlacement::RoomResidue,
                encode: encode_handoff(runtime),
            }),
            RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::Generic
            | RuntimeType::External
            | RuntimeType::Unspecified => None,
        }
    }

    /// The encode handoff of a runtime's EPD form; `None` for a runtime
    /// without PD or without an encode role.
    pub(crate) fn encode_handoff(runtime: RuntimeType) -> Option<EncodeHandoff> {
        Self::for_runtime(runtime).and_then(|protocol| protocol.encode)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/pd_protocol/tests.rs"]
mod tests;
