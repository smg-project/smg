use super::*;

#[test]
fn pd_protocol_table_rows() {
    let sglang = PdProtocol::for_runtime(RuntimeType::Sglang).unwrap();
    assert_eq!(sglang.dispatch, PdDispatch::Parallel);
    assert_eq!(sglang.rendezvous, PdRendezvous::SglangBootstrap);
    assert_eq!(sglang.dp_placement, DpPlacement::RoomResidue);
    assert_eq!(sglang.encode, Some(EncodeHandoff::PreparedInput));

    let vllm = PdProtocol::for_runtime(RuntimeType::Vllm).unwrap();
    assert_eq!(vllm.dispatch, PdDispatch::Sequential);
    assert_eq!(vllm.rendezvous, PdRendezvous::None);
    assert_eq!(vllm.dp_placement, DpPlacement::PinField);
    assert_eq!(vllm.encode, Some(EncodeHandoff::Push));

    let tokenspeed = PdProtocol::for_runtime(RuntimeType::TokenSpeed).unwrap();
    assert_eq!(tokenspeed.dispatch, PdDispatch::Parallel);
    assert_eq!(tokenspeed.rendezvous, PdRendezvous::KvBootstrapRoom);
    assert_eq!(tokenspeed.dp_placement, DpPlacement::RoomResidue);
    assert_eq!(tokenspeed.encode, Some(EncodeHandoff::Rendezvous));

    for runtime in [
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::Generic,
        RuntimeType::External,
        RuntimeType::Unspecified,
    ] {
        assert!(
            PdProtocol::for_runtime(runtime).is_none(),
            "{runtime} must not claim PD support"
        );
        assert_eq!(PdProtocol::encode_handoff(runtime), None);
    }
}
