//! Branch on the protocol fields in [`PdProtocol::for_runtime`] instead of `RuntimeType`.
//! The exhaustive match requires a dispatch, rendezvous, DP placement and encode handoff
//! decision for each PD runtime. The gateway and controller share the worker crate's
//! `encode_handoff` for EPD (encode/prefill/decode).

use smg_worker::{identity::basic::RuntimeType, pd::encode::encode_handoff};

/// Parallel dispatch requires decode's first output to follow the prefill KV handoff.
/// It may precede prefill's response by an engine step, so the prefill silence check
/// (`liveness::prefill_side_reprieve`) treats it as evidence of prefill progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdDispatch {
    /// Decode waits for prefill to finish. `sequential_pd` can relay vLLM `kv_transfer_params`
    /// from prefill to decode.
    Sequential,
    /// Dispatch both sides together with bootstrap information in the request.
    Parallel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdRendezvous {
    /// SGLang `DisaggregatedParams` (host, port, room) via `helpers::maybe_inject_pd_metadata`.
    SglangBootstrap,
    /// TokenSpeed generate fields (host, port, room) via `helpers::maybe_inject_pd_rendezvous`.
    KvBootstrapRoom,
    /// No bootstrap rendezvous in the request. See `PdDispatch::Sequential`.
    None,
}

/// Each side carries its selected DP-aware worker's `data_parallel_rank` pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DpPlacement {
    /// The engine honors the request's rank pin.
    PinField,
    /// The room residue overrides the prefill pin and locates the KV source for decode.
    /// Independent decode placement requires PD pin support. See `helpers::mint_room`.
    RoomResidue,
}

pub(crate) use smg_worker::pd::encode::EncodeHandoff;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PdProtocol {
    pub dispatch: PdDispatch,
    pub rendezvous: PdRendezvous,
    pub dp_placement: DpPlacement,
    /// `None`: the runtime serves PD but no encode role beside it.
    pub encode: Option<EncodeHandoff>,
}

impl PdProtocol {
    /// Returns `None` for runtimes without PD. For EPD, the gateway follows `EncodeHandoff`.
    ///
    /// - `PreparedInput` uses local processing on the SGLang encoder and native transfer,
    ///   then prefill exports the layout.
    /// - `Rendezvous` dispatches encode alongside PD via gRPC or a TokenSpeed ZMQ encode
    ///   frame. The gateway mints one room per item and includes it in the prefill request
    ///   so prefill can pull the embedding.
    /// - With `Push`, the encoder answers first with the expanded prompt identity and
    ///   transfer handles. The pixel-free prefill prompt names both. Push connectors such
    ///   as vLLM's EC connectors need the consumer replica's address and gateway-issued
    ///   transfer IDs. The gateway releases IDs prefill never takes. The handoff binds to
    ///   the reserved replica, so never retry an encoded attempt on another pair.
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

    /// Returns `None` without PD or without an encode role.
    pub(crate) fn encode_handoff(runtime: RuntimeType) -> Option<EncodeHandoff> {
        Self::for_runtime(runtime).and_then(|protocol| protocol.encode)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/pd_protocol/tests.rs"]
mod tests;
