use super::*;

const ALL_RUNTIMES: [RuntimeType; 8] = [
    RuntimeType::Unspecified,
    RuntimeType::Sglang,
    RuntimeType::Vllm,
    RuntimeType::Trtllm,
    RuntimeType::Mlx,
    RuntimeType::TokenSpeed,
    RuntimeType::Generic,
    RuntimeType::External,
];

#[test]
fn every_runtime_resolves_to_its_own_table_row() {
    assert_eq!(CAPS.len(), ALL_RUNTIMES.len());
    for runtime in ALL_RUNTIMES {
        let caps = GrpcRuntimeCaps::of(runtime);
        assert_eq!(caps.runtime, runtime, "{runtime:?} must map to its own row");
    }
}

#[test]
fn runtime_caps_table_pins_every_gateway_capability() {
    for (
        runtime,
        display_name,
        has_grpc_wire,
        supports_decisions,
        pd_mode,
        pixel_transport,
        dtype_policy,
        zmq_ready_dtype,
        transparency,
        item_limit,
    ) in [
        (
            RuntimeType::Unspecified,
            "unknown",
            false,
            false,
            None,
            GrpcPixelTransport::NotInMessage,
            ImageWireDtypePolicy::Unsupported,
            false,
            TransparencyPolicy::KeepAlpha,
            "the engine's per-request media limit",
        ),
        (
            RuntimeType::Sglang,
            "SGLang",
            true,
            true,
            Some(PdMode {
                dispatch: PdDispatch::Parallel,
                rendezvous: PdRendezvous::SglangBootstrap,
                dp_placement: DpPlacement::RoomResidue,
                encode: Some(EncodeHandoff::PreparedInput),
            }),
            GrpcPixelTransport::AlwaysInline,
            ImageWireDtypePolicy::WorkerLabelFloat,
            true,
            TransparencyPolicy::DropAlpha,
            "the engine's --limit-mm-data-per-request",
        ),
        (
            RuntimeType::Vllm,
            "vLLM",
            true,
            false,
            Some(PdMode {
                dispatch: PdDispatch::Sequential,
                rendezvous: PdRendezvous::None,
                dp_placement: DpPlacement::PinField,
                encode: Some(EncodeHandoff::Push),
            }),
            GrpcPixelTransport::TransportMode,
            ImageWireDtypePolicy::DeviceNormalizeAwareFloat,
            false,
            TransparencyPolicy::CompositeOverWhite,
            "the engine's --limit-mm-per-prompt",
        ),
        (
            RuntimeType::Trtllm,
            "TRT-LLM",
            true,
            false,
            None,
            GrpcPixelTransport::NotInMessage,
            ImageWireDtypePolicy::Unsupported,
            false,
            TransparencyPolicy::KeepAlpha,
            "the engine's per-request media limit",
        ),
        (
            RuntimeType::Mlx,
            "MLX",
            true,
            false,
            None,
            GrpcPixelTransport::NotInMessage,
            ImageWireDtypePolicy::Unsupported,
            false,
            TransparencyPolicy::KeepAlpha,
            "the engine's per-request media limit",
        ),
        (
            RuntimeType::TokenSpeed,
            "TokenSpeed",
            true,
            false,
            Some(PdMode {
                dispatch: PdDispatch::Parallel,
                rendezvous: PdRendezvous::KvBootstrapRoom,
                dp_placement: DpPlacement::RoomResidue,
                encode: Some(EncodeHandoff::Rendezvous),
            }),
            GrpcPixelTransport::TransportModeOrRdma,
            ImageWireDtypePolicy::ModalityOverrideFloat,
            false,
            TransparencyPolicy::KeepAlpha,
            "the engine's per-request media limit",
        ),
        (
            RuntimeType::Generic,
            "unknown",
            false,
            false,
            None,
            GrpcPixelTransport::NotInMessage,
            ImageWireDtypePolicy::Unsupported,
            false,
            TransparencyPolicy::KeepAlpha,
            "the engine's per-request media limit",
        ),
        (
            RuntimeType::External,
            "unknown",
            false,
            false,
            None,
            GrpcPixelTransport::NotInMessage,
            ImageWireDtypePolicy::Unsupported,
            false,
            TransparencyPolicy::KeepAlpha,
            "the engine's per-request media limit",
        ),
    ] {
        let caps = GrpcRuntimeCaps::of(runtime);
        assert_eq!(caps.display_name(), display_name, "{runtime:?}");
        assert_eq!(caps.has_grpc_wire(), has_grpc_wire, "{runtime:?}");
        assert_eq!(caps.supports_decisions(), supports_decisions, "{runtime:?}");
        assert_eq!(caps.pd_mode(), pd_mode, "{runtime:?}");
        assert_eq!(caps.grpc_pixel_transport(), pixel_transport, "{runtime:?}");
        assert_eq!(caps.image_wire_dtype_policy(), dtype_policy, "{runtime:?}");
        assert_eq!(
            caps.reads_zmq_ready_encoder_dtype(),
            zmq_ready_dtype,
            "{runtime:?}"
        );
        assert_eq!(caps.transparency_policy(), transparency, "{runtime:?}");
        assert_eq!(caps.item_limit_description(), item_limit, "{runtime:?}");
    }
}
