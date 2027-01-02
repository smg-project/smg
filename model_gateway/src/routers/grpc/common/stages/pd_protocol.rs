//! Branch on the protocol fields in [`PdProtocol::for_runtime`] instead of `RuntimeType`.

use smg_worker::identity::basic::RuntimeType;
pub(crate) use smg_worker::pd::encode::EncodeHandoff;

use super::super::runtime_caps::GrpcRuntimeCaps;
pub(crate) use super::super::runtime_caps::{DpPlacement, PdDispatch, PdRendezvous};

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
        let mode = GrpcRuntimeCaps::of(runtime).pd_mode()?;
        Some(Self {
            dispatch: mode.dispatch,
            rendezvous: mode.rendezvous,
            dp_placement: mode.dp_placement,
            encode: mode.encode,
        })
    }

    pub(crate) fn encode_handoff(runtime: RuntimeType) -> Option<EncodeHandoff> {
        Self::for_runtime(runtime).and_then(|protocol| protocol.encode)
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/pd_protocol/tests.rs"]
mod tests;
