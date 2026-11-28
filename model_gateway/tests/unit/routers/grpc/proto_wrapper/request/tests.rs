use super::*;

/// The prefill side's request says its embeddings come from an encode
/// worker while it carries encode rendezvous rooms; its pixel-free decode
/// clone, whose rooms are cleared, waits on the prefill's handoff instead,
/// and a request with no rooms never did.
#[test]
fn a_request_awaits_encode_only_while_it_carries_encode_rooms() {
    let mut request = ProtoGenerateRequest::TokenSpeed(Box::default());
    assert!(!request.awaits_encode(), "no rooms, no encode wait");
    request.set_encode_bootstrap_info(Vec::new());
    assert!(
        !request.awaits_encode(),
        "an empty room list is no encode wait"
    );
    request.set_encode_bootstrap_info(vec![EncodeItemBootstrapInfo {
        item_index: 0,
        bootstrap_host: "encode-worker".to_string(),
        bootstrap_port: 9000,
        bootstrap_room: 41,
    }]);
    assert!(
        request.awaits_encode(),
        "the prefill side waits on the encoder"
    );
    let mut decode = request.clone_without_mm_pixels();
    decode.clear_encode_bootstrap_info();
    assert!(
        !decode.awaits_encode(),
        "the decode side waits on the prefill's handoff, not on the encoder"
    );
    assert!(request.awaits_encode(), "the prefill side still does");
}

/// A request of the SGLang wire that carries the control of one prepared
/// attempt whose time left reads `timeout_ms`, with sampling bounds of its
/// own.
fn prepared_request(timeout_ms: u64) -> sglang::GenerateRequest {
    use prost::Message;
    use smg_grpc_client::sglang_managed::proto::InputBinding;
    sglang::GenerateRequest {
        request_id: "client".into(),
        sampling_params: Some(sglang::SamplingParams {
            max_new_tokens: Some(64),
            min_new_tokens: 30,
            ..Default::default()
        }),
        prepared_control: PrefillStart {
            version: 1,
            timeout_ms,
            binding: Some(InputBinding {
                prefill_rid: "attempt-p".into(),
                decode_rid: "attempt-d".into(),
                ..Default::default()
            }),
            ..Default::default()
        }
        .encode_to_vec(),
        ..Default::default()
    }
}

/// The message a wrapped request of the SGLang wire holds.
fn sglang_of(request: &ProtoGenerateRequest) -> &sglang::GenerateRequest {
    let ProtoGenerateRequest::Sglang(request) = request else {
        panic!("expected a request of the SGLang wire");
    };
    request
}

/// One request of every wire but SGLang, each with `client` as its id.
fn requests_of_the_other_wires() -> [ProtoGenerateRequest; 4] {
    [
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "client".into(),
            ..Default::default()
        })),
        ProtoGenerateRequest::Trtllm(Box::new(trtllm::GenerateRequest {
            request_id: "client".into(),
            ..Default::default()
        })),
        ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
            request_id: "client".into(),
            ..Default::default()
        })),
        ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed::GenerateRequest {
            request_id: "client".into(),
            ..Default::default()
        })),
    ]
}

/// The bytes a wrapped request puts on its wire.
fn wire_bytes(request: &ProtoGenerateRequest) -> Vec<u8> {
    use prost::Message;
    match request {
        ProtoGenerateRequest::Sglang(request) => request.encode_to_vec(),
        ProtoGenerateRequest::Vllm(request) => request.encode_to_vec(),
        ProtoGenerateRequest::Trtllm(request) => request.encode_to_vec(),
        ProtoGenerateRequest::Mlx(request) => request.encode_to_vec(),
        ProtoGenerateRequest::TokenSpeed(request) => request.encode_to_vec(),
    }
}

/// The split of a prepared pair caps the prefill side at one new token and
/// keeps the decode side's sampling bounds, the refresh restamps the time
/// left on the decode side, and a pair without a control passes untouched.
#[test]
fn split_prepared_preserves_decode_min_tokens_and_refreshes_timeout() {
    use prost::Message;
    let mut prefill = ProtoGenerateRequest::Sglang(Box::new(prepared_request(90_000)));
    let mut decode = prefill.clone();
    assert_eq!(
        ProtoGenerateRequest::split_prepared(&mut prefill, &mut decode).unwrap(),
        Some(Duration::from_millis(90_000))
    );
    let p_params = sglang_of(&prefill).sampling_params.as_ref().unwrap();
    assert_eq!(
        (p_params.max_new_tokens, p_params.min_new_tokens),
        (Some(1), 0)
    );
    let d_params = sglang_of(&decode).sampling_params.as_ref().unwrap();
    assert_eq!(
        (d_params.max_new_tokens, d_params.min_new_tokens),
        (Some(64), 30)
    );
    assert_eq!(
        (prefill.request_id(), decode.request_id()),
        ("attempt-p", "attempt-d")
    );

    let mut decode = sglang_of(&decode).clone();
    let short_deadline = Instant::now() + Duration::from_secs(5);
    refresh_prepared_timeout(&mut decode, short_deadline).unwrap();
    let refreshed = PrefillStart::decode(decode.prepared_control.as_slice()).unwrap();
    assert!(refreshed.timeout_ms > 0 && refreshed.timeout_ms <= 5_000);
    let expired = refresh_prepared_timeout(&mut decode, Instant::now())
        .expect_err("expired deadline must be rejected");
    assert_eq!(expired.code(), tonic::Code::DeadlineExceeded);

    // Ordinary PD requests have empty prepared_control and bypass splitting untouched.
    let plain = || {
        ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            request_id: "client".into(),
            ..Default::default()
        }))
    };
    let (mut plain_p, mut plain_d) = (plain(), plain());
    assert_eq!(
        ProtoGenerateRequest::split_prepared(&mut plain_p, &mut plain_d).unwrap(),
        None
    );
    assert_eq!(plain_p.request_id(), "client");
    assert_eq!(plain_d.request_id(), "client");
}

/// A control that does not parse, one without a binding and one whose
/// time left reads zero are each refused before either request changes.
#[test]
fn split_prepared_refuses_a_bad_control_with_its_code_and_words() {
    use prost::Message;
    let refused = |control: Vec<u8>| {
        let mut prefill = ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            request_id: "client".into(),
            prepared_control: control,
            ..Default::default()
        }));
        let mut decode = prefill.clone();
        let before = (wire_bytes(&prefill), wire_bytes(&decode));
        let status = ProtoGenerateRequest::split_prepared(&mut prefill, &mut decode).unwrap_err();
        assert_eq!((wire_bytes(&prefill), wire_bytes(&decode)), before);
        (status.code(), status.message().to_owned())
    };
    assert_eq!(
        refused(vec![0xff]),
        (
            tonic::Code::InvalidArgument,
            "invalid prepared control".to_owned()
        )
    );
    let unbound = PrefillStart {
        version: 1,
        timeout_ms: 90_000,
        ..Default::default()
    };
    assert_eq!(
        refused(unbound.encode_to_vec()),
        (
            tonic::Code::InvalidArgument,
            "missing prepared binding".to_owned()
        )
    );
    assert_eq!(
        refused(prepared_request(0).prepared_control),
        (
            tonic::Code::DeadlineExceeded,
            "prepared request expired".to_owned()
        )
    );
}

/// A pair that is not of the SGLang wire on both sides is no prepared pair:
/// the split answers `None` and changes neither side, also where one side is
/// of the SGLang wire and carries a control.
#[test]
fn split_prepared_leaves_a_pair_of_another_wire_as_it_stands() {
    let controlled = || ProtoGenerateRequest::Sglang(Box::new(prepared_request(90_000)));
    for other in requests_of_the_other_wires() {
        for (mut prefill, mut decode) in [
            (other.clone(), other.clone()),
            (controlled(), other.clone()),
            (other.clone(), controlled()),
        ] {
            let before = (wire_bytes(&prefill), wire_bytes(&decode));
            assert_eq!(
                ProtoGenerateRequest::split_prepared(&mut prefill, &mut decode).unwrap(),
                None
            );
            assert_eq!((wire_bytes(&prefill), wire_bytes(&decode)), before);
        }
    }
}

/// A request of another wire carries no prepared control: the attach lays
/// nothing on it and refuses nothing, where the SGLang wire refuses the same
/// call for a deadline that has passed.
#[test]
fn attach_prepared_layout_lays_nothing_on_another_wire() {
    for mut other in requests_of_the_other_wires() {
        let before = wire_bytes(&other);
        other
            .attach_prepared_layout(vec![7, 8, 9], Instant::now())
            .unwrap();
        assert_eq!(wire_bytes(&other), before);
    }

    let mut decode = ProtoGenerateRequest::Sglang(Box::new(prepared_request(90_000)));
    let expired = decode
        .attach_prepared_layout(vec![7, 8, 9], Instant::now())
        .unwrap_err();
    assert_eq!(
        (expired.code(), expired.message()),
        (tonic::Code::DeadlineExceeded, "prepared request expired")
    );
    assert!(sglang_of(&decode).prepared_input.is_empty());
}
