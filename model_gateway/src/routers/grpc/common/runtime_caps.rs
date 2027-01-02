//! Static per-runtime capabilities for the gateway's gRPC and multimodal paths.
//! Every `RuntimeType` variant has one row in `CAPS`, selected by one exhaustive match.

use llm_multimodal::TransparencyPolicy;
use smg_worker::{
    identity::basic::RuntimeType,
    pd::encode::{encode_handoff, EncodeHandoff},
};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PdMode {
    pub(crate) dispatch: PdDispatch,
    pub(crate) rendezvous: PdRendezvous,
    pub(crate) dp_placement: DpPlacement,
    pub(crate) encode: Option<EncodeHandoff>,
}

/// Whether multimodal pixels ride inline inside a gRPC request message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GrpcPixelTransport {
    NotInMessage,
    AlwaysInline,
    TransportMode,
    TransportModeOrRdma,
}

/// How the gateway selects the pre-encoded float wire dtype for an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageWireDtypePolicy {
    Unsupported,
    WorkerLabelFloat,
    DeviceNormalizeAwareFloat,
    ModalityOverrideFloat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Caps {
    display_name: &'static str,
    has_grpc_wire: bool,
    supports_decisions: bool,
    pd_mode: Option<PdMode>,
    grpc_pixel_transport: GrpcPixelTransport,
    image_wire_dtype_policy: ImageWireDtypePolicy,
    reads_zmq_ready_encoder_dtype: bool,
    transparency_policy: TransparencyPolicy,
    item_limit_description: &'static str,
}

const PLAIN: Caps = Caps {
    display_name: "unknown",
    has_grpc_wire: false,
    supports_decisions: false,
    pd_mode: None,
    grpc_pixel_transport: GrpcPixelTransport::NotInMessage,
    image_wire_dtype_policy: ImageWireDtypePolicy::Unsupported,
    reads_zmq_ready_encoder_dtype: false,
    transparency_policy: TransparencyPolicy::KeepAlpha,
    item_limit_description: "the engine's per-request media limit",
};

const fn pd(dispatch: PdDispatch, rendezvous: PdRendezvous, dp_placement: DpPlacement) -> PdMode {
    PdMode {
        dispatch,
        rendezvous,
        dp_placement,
        encode: None,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct GrpcRuntimeCaps {
    runtime: RuntimeType,
    caps: Caps,
}

impl GrpcRuntimeCaps {
    pub(crate) const fn display_name(&self) -> &'static str {
        self.caps.display_name
    }

    pub(crate) const fn has_grpc_wire(&self) -> bool {
        self.caps.has_grpc_wire
    }

    pub(crate) const fn supports_decisions(&self) -> bool {
        self.caps.supports_decisions
    }

    pub(crate) const fn pd_mode(&self) -> Option<PdMode> {
        match self.caps.pd_mode {
            Some(mut mode) => {
                mode.encode = encode_handoff(self.runtime);
                Some(mode)
            }
            None => None,
        }
    }

    pub(crate) const fn grpc_pixel_transport(&self) -> GrpcPixelTransport {
        self.caps.grpc_pixel_transport
    }

    pub(crate) const fn image_wire_dtype_policy(&self) -> ImageWireDtypePolicy {
        self.caps.image_wire_dtype_policy
    }

    pub(crate) const fn reads_zmq_ready_encoder_dtype(&self) -> bool {
        self.caps.reads_zmq_ready_encoder_dtype
    }

    pub(crate) const fn transparency_policy(&self) -> TransparencyPolicy {
        self.caps.transparency_policy
    }

    pub(crate) const fn item_limit_description(&self) -> &'static str {
        self.caps.item_limit_description
    }
}

macro_rules! grpc_runtime_caps {
    (
        $(
            RuntimeType::$variant:ident => {
                $( $field:ident : $value:expr , )*
                $( .. $base:expr )?
            }
        ),+ $(,)?
    ) => {
        #[repr(usize)]
        enum Slot {
            $($variant,)+
        }

        const CAP_COUNT: usize = 0 $(+ { let _ = Slot::$variant; 1 })+;

        const CAPS: [GrpcRuntimeCaps; CAP_COUNT] = [
            $(
                GrpcRuntimeCaps {
                    runtime: RuntimeType::$variant,
                    caps: Caps {
                        $($field: $value,)*
                        $(..$base)?
                    },
                },
            )+
        ];

        impl GrpcRuntimeCaps {
            pub(crate) const fn of(runtime: RuntimeType) -> &'static Self {
                let slot = match runtime {
                    $(RuntimeType::$variant => Slot::$variant,)+
                };
                &CAPS[slot as usize]
            }
        }
    };
}

grpc_runtime_caps! {
    RuntimeType::Unspecified => { ..PLAIN },
    RuntimeType::Sglang => {
        display_name: "SGLang",
        has_grpc_wire: true,
        supports_decisions: true,
        pd_mode: Some(pd(PdDispatch::Parallel, PdRendezvous::SglangBootstrap, DpPlacement::RoomResidue)),
        grpc_pixel_transport: GrpcPixelTransport::AlwaysInline,
        image_wire_dtype_policy: ImageWireDtypePolicy::WorkerLabelFloat,
        reads_zmq_ready_encoder_dtype: true,
        // SGLang loads with `discard_alpha_channel=True` (Pillow `convert("RGB")`), dropping alpha.
        transparency_policy: TransparencyPolicy::DropAlpha,
        item_limit_description: "the engine's --limit-mm-data-per-request",
    },
    RuntimeType::Vllm => {
        display_name: "vLLM",
        has_grpc_wire: true,
        pd_mode: Some(pd(PdDispatch::Sequential, PdRendezvous::None, DpPlacement::PinField)),
        grpc_pixel_transport: GrpcPixelTransport::TransportMode,
        image_wire_dtype_policy: ImageWireDtypePolicy::DeviceNormalizeAwareFloat,
        // vLLM opens images in RGB mode and composites alpha over white (`rgba_to_rgb`).
        transparency_policy: TransparencyPolicy::CompositeOverWhite,
        item_limit_description: "the engine's --limit-mm-per-prompt",
        ..PLAIN
    },
    RuntimeType::Trtllm => {
        display_name: "TRT-LLM",
        has_grpc_wire: true,
        ..PLAIN
    },
    RuntimeType::Mlx => {
        display_name: "MLX",
        has_grpc_wire: true,
        ..PLAIN
    },
    RuntimeType::TokenSpeed => {
        display_name: "TokenSpeed",
        has_grpc_wire: true,
        pd_mode: Some(pd(PdDispatch::Parallel, PdRendezvous::KvBootstrapRoom, DpPlacement::RoomResidue)),
        grpc_pixel_transport: GrpcPixelTransport::TransportModeOrRdma,
        image_wire_dtype_policy: ImageWireDtypePolicy::ModalityOverrideFloat,
        ..PLAIN
    },
    RuntimeType::Generic => { ..PLAIN },
    RuntimeType::External => { ..PLAIN },
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/common/runtime_caps/tests.rs"]
mod tests;
