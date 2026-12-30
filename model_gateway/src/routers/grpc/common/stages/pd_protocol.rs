//! Branch on the protocol fields in [`PdProtocol::for_runtime`] instead of `RuntimeType`.

use smg_worker::{identity::basic::RuntimeType, pd::encode::encode_handoff};

/// Under `Parallel`, decode's first output may precede prefill's response by an engine step, so
/// the prefill silence check treats it as evidence of prefill progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdDispatch {
    Sequential,
    Parallel,
}

impl PdDispatch {
    /// Whether each sample goes out as a request of its own, with a decode room each. If not, one
    /// request with one room carries them all, though the engine may run each in a slot of its own.
    pub(crate) const fn splits_samples(self) -> bool {
        matches!(self, Self::Parallel)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdRendezvous {
    SglangBootstrap,
    KvBootstrapRoom,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DpPlacement {
    PinField,
    /// The room residue overrides the prefill pin and locates the KV source for decode.
    RoomResidue,
}

pub(crate) use smg_worker::pd::encode::EncodeHandoff;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PdProtocol {
    pub dispatch: PdDispatch,
    pub rendezvous: PdRendezvous,
    pub dp_placement: DpPlacement,
    pub encode: Option<EncodeHandoff>,
}

impl PdProtocol {
    /// With `EncodeHandoff::Push`, the handoff binds to the reserved replica, so never retry an
    /// encoded attempt on another pair.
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

    pub(crate) fn encode_handoff(runtime: RuntimeType) -> Option<EncodeHandoff> {
        Self::for_runtime(runtime).and_then(|protocol| protocol.encode)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/pd_protocol/tests.rs"]
mod tests;
