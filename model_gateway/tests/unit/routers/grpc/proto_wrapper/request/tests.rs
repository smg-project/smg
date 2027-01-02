use super::*;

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

fn encoded(request: &ProtoGenerateRequest) -> Vec<u8> {
    use prost::Message;
    match request {
        ProtoGenerateRequest::Sglang(req) => req.encode_to_vec(),
        ProtoGenerateRequest::Vllm(req) => req.encode_to_vec(),
        ProtoGenerateRequest::Trtllm(req) => req.encode_to_vec(),
        ProtoGenerateRequest::Mlx(req) => req.encode_to_vec(),
        ProtoGenerateRequest::TokenSpeed(req) => req.encode_to_vec(),
    }
}

fn tokenized_wires(text: &str, ids: &[u32]) -> [ProtoGenerateRequest; 5] {
    let request_id = "wire".to_string();
    [
        ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(sglang::TokenizedInput {
                original_text: text.to_string(),
                input_ids: ids.to_vec(),
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: text.to_string(),
                    input_ids: ids.to_vec(),
                },
            )),
            ..Default::default()
        })),
        ProtoGenerateRequest::Trtllm(Box::new(trtllm::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(trtllm::TokenizedInput {
                original_text: text.to_string(),
                input_token_ids: ids.to_vec(),
                query_token_ids: Vec::new(),
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(mlx::generate_request::Input::Tokenized(
                mlx::TokenizedInput {
                    original_text: text.to_string(),
                    input_ids: ids.to_vec(),
                },
            )),
            ..Default::default()
        })),
        ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed::GenerateRequest {
            request_id,
            tokenized: Some(tokenspeed::TokenizedInput {
                input_ids: ids.to_vec(),
                original_text: text.to_string(),
            }),
            ..Default::default()
        })),
    ]
}

fn assert_counted(mut request: ProtoGenerateRequest, case: &str) {
    let before = encoded(&request);
    let counted = request.counted_wire_len();
    assert_eq!(counted, request.wire_len(), "{case}: against wire_len");
    assert_eq!(counted, before.len(), "{case}: against the bytes written");
    assert!(
        encoded(&request) == before,
        "{case}: the request reads as before the count"
    );
    let mut wrapped = ProtoRequest::Generate(request);
    assert_eq!(
        wrapped.counted_wire_len(),
        counted,
        "{case}: under the request wrapper"
    );
}

#[test]
fn the_counted_wire_size_is_prosts_at_every_prompt_length() {
    // Per id width, lengths whose packed ids cross 2^7 and 2^14 bytes, where the prefix grows.
    const SWEEPS: [(u32, [usize; 4]); 3] = [
        (7, [0, 140, 16_350, 16_390]),
        (300, [50, 70, 8_170, 8_200]),
        (70_000, [30, 46, 5_450, 5_465]),
    ];
    let long_text = "t".repeat(16_300);
    for text in ["", "a short text", long_text.as_str()] {
        for (id, [low, low_end, high, high_end]) in SWEEPS {
            for len in (low..=low_end).chain(high..=high_end) {
                let ids = vec![id; len];
                for (wire, request) in tokenized_wires(text, &ids).into_iter().enumerate() {
                    let case = format!(
                        "wire {wire}, {len} ids of {id}, a text of {} bytes",
                        text.len()
                    );
                    assert_counted(request, &case);
                }
            }
        }
    }
}

#[test]
fn the_counted_wire_size_is_prosts_for_ids_of_every_width() {
    const EDGES: [u32; 10] = [
        0,
        127,
        128,
        16_383,
        16_384,
        2_097_151,
        2_097_152,
        268_435_455,
        268_435_456,
        u32::MAX,
    ];
    let mut lists: Vec<(String, Vec<u32>)> = EDGES
        .iter()
        .map(|&id| (format!("200 ids of {id}"), vec![id; 200]))
        .collect();
    lists.push((
        "the edges in turn".to_string(),
        EDGES.iter().copied().cycle().take(1_000).collect(),
    ));
    let narrow: Vec<u32> = (0..70_000_u32).map(|i| (i * 7_919) % 20_000).collect();
    let mut wide_first = narrow.clone();
    if let Some(first) = wide_first.first_mut() {
        *first = 2_097_152;
    }
    let mut wide_last = narrow.clone();
    if let Some(last) = wide_last.last_mut() {
        *last = u32::MAX;
    }
    let mut wide_both = wide_first.clone();
    if let Some(last) = wide_both.last_mut() {
        *last = 268_435_456;
    }
    lists.push(("70,000 ids, none wide".to_string(), narrow));
    lists.push(("70,000 ids, the first wide".to_string(), wide_first));
    lists.push(("70,000 ids, the last wide".to_string(), wide_last));
    lists.push((
        "70,000 ids, the first and the last wide".to_string(),
        wide_both,
    ));
    lists.push((
        "one whole run of three-byte ids".to_string(),
        vec![16_384; 65_536],
    ));
    lists.push((
        "one run and one id of three-byte ids".to_string(),
        vec![16_384; 65_537],
    ));
    for (name, ids) in &lists {
        for (wire, request) in tokenized_wires("a short text", ids).into_iter().enumerate() {
            assert_counted(request, &format!("wire {wire}, {name}"));
        }
    }
}

#[test]
fn the_counted_wire_size_of_a_request_without_prompt_ids_is_prosts() {
    let text = "a text prompt".to_string();
    let requests = [
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "wire".to_string(),
            input: Some(vllm::generate_request::Input::Text(text.clone())),
            ..Default::default()
        })),
        ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
            request_id: "wire".to_string(),
            input: Some(mlx::generate_request::Input::Text(text)),
            ..Default::default()
        })),
        ProtoGenerateRequest::Sglang(Box::default()),
        ProtoGenerateRequest::Vllm(Box::default()),
        ProtoGenerateRequest::Trtllm(Box::default()),
        ProtoGenerateRequest::Mlx(Box::default()),
        ProtoGenerateRequest::TokenSpeed(Box::default()),
    ];
    for (case, request) in requests.into_iter().enumerate() {
        assert_counted(request, &format!("request {case}"));
    }
}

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

fn sglang_of(request: &ProtoGenerateRequest) -> &sglang::GenerateRequest {
    let ProtoGenerateRequest::Sglang(request) = request else {
        panic!("expected a request of the SGLang wire");
    };
    request
}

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

#[test]
fn a_prepared_decode_side_is_cloned_without_the_prompt_its_split_clears() {
    let prompted = |mut request: sglang::GenerateRequest| {
        request.tokenized = Some(sglang::TokenizedInput {
            original_text: "Hello world".into(),
            input_ids: vec![1, 2, 3],
        });
        ProtoGenerateRequest::Sglang(Box::new(request))
    };
    let tokens = |request: &ProtoGenerateRequest| sglang_of(request).tokenized.clone();

    let mut prefill = prompted(prepared_request(90_000));
    let mut whole = prefill.clone_without_mm_pixels();
    let mut decode = prefill.clone_without_mm_pixels_or_prepared_prompt();
    assert_eq!(tokens(&decode), Some(sglang::TokenizedInput::default()));
    assert_eq!(tokens(&prefill), tokens(&whole));
    let mut prefill_of_whole = prefill.clone();
    ProtoGenerateRequest::split_prepared(&mut prefill, &mut decode).unwrap();
    ProtoGenerateRequest::split_prepared(&mut prefill_of_whole, &mut whole).unwrap();
    assert_eq!(
        (wire_bytes(&prefill), wire_bytes(&decode)),
        (wire_bytes(&prefill_of_whole), wire_bytes(&whole))
    );

    let mut plain = prompted(sglang::GenerateRequest::default());
    assert_eq!(
        wire_bytes(&plain.clone_without_mm_pixels_or_prepared_prompt()),
        wire_bytes(&plain.clone_without_mm_pixels())
    );
    assert_eq!(tokens(&plain).unwrap().input_ids, [1, 2, 3]);
    for mut other in requests_of_the_other_wires() {
        assert_eq!(
            wire_bytes(&other.clone_without_mm_pixels_or_prepared_prompt()),
            wire_bytes(&other.clone_without_mm_pixels())
        );
    }
}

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

fn stopping_wires(stop: &[&str]) -> [ProtoGenerateRequest; 5] {
    let stop: Vec<String> = stop.iter().map(|stop| (*stop).to_string()).collect();
    let stop_token_ids = vec![7];
    [
        ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            sampling_params: Some(sglang::SamplingParams {
                stop: stop.clone(),
                stop_token_ids: stop_token_ids.clone(),
                ..Default::default()
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            sampling_params: Some(vllm::SamplingParams {
                stop: stop.clone(),
                stop_token_ids: stop_token_ids.clone(),
                ..Default::default()
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Trtllm(Box::new(trtllm::GenerateRequest {
            stop: stop.clone(),
            stop_token_ids: stop_token_ids.clone(),
            ..Default::default()
        })),
        ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed::GenerateRequest {
            sampling_params: Some(tokenspeed::SamplingParams {
                stop,
                stop_token_ids: stop_token_ids.clone(),
                ..Default::default()
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
            sampling_params: Some(mlx::SamplingParams {
                stop_token_ids,
                ..Default::default()
            }),
            ..Default::default()
        })),
    ]
}

#[test]
fn taking_the_string_stops_leaves_the_request_as_one_built_without_them() {
    let carried = ["STOP", "END"];
    for (mut request, bare) in stopping_wires(&carried)
        .into_iter()
        .zip(stopping_wires(&[]))
    {
        let carries = !matches!(request, ProtoGenerateRequest::Mlx(_));
        let expected: &[&str] = if carries { &carried } else { &[] };
        assert_eq!(request.take_stop_strings(), expected, "every string stop");
        assert_eq!(
            wire_bytes(&request),
            wire_bytes(&bare),
            "the stop ids stay, the strings go"
        );
        assert!(request.take_stop_strings().is_empty(), "none is left");
    }
}

#[test]
fn cloned_extra_bytes_accounts_for_repeated_maps_and_structs_across_all_runtimes() {
    use std::collections::{BTreeMap, HashMap};

    use prost_types::{value::Kind, ListValue, Struct, Value};
    use vllm::sampling_params::Constraint;

    const N_IDS: usize = 4_096;
    const N_STOPS: usize = 4_096;
    const N_BIAS: usize = 512;

    let ids = vec![1_u32; N_IDS];
    let stops = vec!["x".to_string(); N_STOPS];
    let str_bias: HashMap<String, f32> = (0..N_BIAS).map(|i| (i.to_string(), 1.0)).collect();
    let i32_bias: HashMap<i32, f32> = (0..N_BIAS as i32).map(|i| (i, 1.0)).collect();
    let nested_list = Value {
        kind: Some(Kind::ListValue(ListValue {
            values: vec![Value { kind: None }; 128],
        })),
    };
    let custom = Struct {
        fields: BTreeMap::from([("items".to_string(), nested_list)]),
    };

    let min_ids = N_IDS * size_of::<u32>();
    let min_stops = N_STOPS * size_of::<String>();
    let min_str_bias = N_BIAS * size_of::<(String, f32)>() * 2;
    let min_i32_bias = N_BIAS * size_of::<(i32, f32)>() * 2;
    let min_custom = size_of::<(String, Value)>() + 128 * size_of::<Value>();

    let cases: Vec<(&str, ProtoGenerateRequest, ProtoGenerateRequest, usize)> = vec![
        (
            "sglang stop_token_ids",
            ProtoGenerateRequest::Sglang(Box::default()),
            ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
                sampling_params: Some(sglang::SamplingParams {
                    stop_token_ids: ids.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_ids,
        ),
        (
            "sglang stop strings",
            ProtoGenerateRequest::Sglang(Box::default()),
            ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
                sampling_params: Some(sglang::SamplingParams {
                    stop: stops.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_stops,
        ),
        (
            "sglang logit_bias + custom_params + token_ids_logprob",
            ProtoGenerateRequest::Sglang(Box::default()),
            ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
                token_ids_logprob: ids.clone(),
                sampling_params: Some(sglang::SamplingParams {
                    logit_bias: str_bias.clone(),
                    custom_params: Some(custom.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_ids + min_str_bias + min_custom,
        ),
        (
            "tokenspeed stop_token_ids",
            ProtoGenerateRequest::TokenSpeed(Box::default()),
            ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed::GenerateRequest {
                sampling_params: Some(tokenspeed::SamplingParams {
                    stop_token_ids: ids.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_ids,
        ),
        (
            "tokenspeed stop + logit_bias + custom_params + token_ids_logprob",
            ProtoGenerateRequest::TokenSpeed(Box::default()),
            ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed::GenerateRequest {
                token_ids_logprob: ids.clone(),
                sampling_params: Some(tokenspeed::SamplingParams {
                    stop: stops.clone(),
                    logit_bias: str_bias,
                    custom_params: Some(custom),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_ids + min_stops + min_str_bias + min_custom,
        ),
        (
            "vllm stop_token_ids",
            ProtoGenerateRequest::Vllm(Box::default()),
            ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                sampling_params: Some(vllm::SamplingParams {
                    stop_token_ids: ids.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_ids,
        ),
        (
            "vllm stop strings",
            ProtoGenerateRequest::Vllm(Box::default()),
            ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                sampling_params: Some(vllm::SamplingParams {
                    stop: stops.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_stops,
        ),
        (
            "vllm logit_bias + choices",
            ProtoGenerateRequest::Vllm(Box::default()),
            ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                sampling_params: Some(vllm::SamplingParams {
                    logit_bias: i32_bias.clone(),
                    constraint: Some(Constraint::Choice(vllm::ChoiceConstraint {
                        choices: stops.clone(),
                    })),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_i32_bias + min_stops,
        ),
        (
            "trtllm stop + stop_token_ids + bad + bad_token_ids + query + beam",
            ProtoGenerateRequest::Trtllm(Box::default()),
            ProtoGenerateRequest::Trtllm(Box::new(trtllm::GenerateRequest {
                stop: stops.clone(),
                stop_token_ids: ids.clone(),
                bad: stops,
                bad_token_ids: ids.clone(),
                tokenized: Some(trtllm::TokenizedInput {
                    query_token_ids: ids.clone(),
                    ..Default::default()
                }),
                sampling_config: Some(trtllm::SamplingConfig {
                    beam_width_array: vec![2; N_IDS],
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_stops * 2 + min_ids * 4,
        ),
        (
            "mlx stop_token_ids + logit_bias",
            ProtoGenerateRequest::Mlx(Box::default()),
            ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
                sampling_params: Some(mlx::SamplingParams {
                    stop_token_ids: ids,
                    logit_bias: i32_bias,
                    ..Default::default()
                }),
                ..Default::default()
            })),
            min_ids + min_i32_bias,
        ),
    ];

    for (name, bare, full, min_delta) in cases {
        let delta = full
            .cloned_extra_bytes()
            .saturating_sub(bare.cloned_extra_bytes());
        assert!(
            delta >= min_delta,
            "{name}: cloned_extra_bytes delta {delta} must be >= {min_delta}"
        );
    }
}
