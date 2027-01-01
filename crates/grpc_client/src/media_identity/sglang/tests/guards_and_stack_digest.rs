use super::*;

fn reference_message_field(hash: &mut Sha256, message: &impl Message) {
    let bytes = message.encode_to_vec();
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn reference_request_digest(req: &GenerateRequest) -> Vec<u8> {
    let mut hash = Sha256::new();
    hash.update((req.request_id.len() as u64).to_le_bytes());
    hash.update(req.request_id.as_bytes());
    if let Some(tokens) = &req.tokenized {
        reference_message_field(&mut hash, tokens);
    }
    if let Some(mm) = &req.mm_inputs {
        reference_message_field(&mut hash, mm.as_ref());
    }
    if let Some(pd) = &req.disaggregated_params {
        reference_message_field(&mut hash, pd);
    }
    hash.finalize().to_vec()
}

fn validate_counting(identity: &MediaIdentity, req: &GenerateRequest, key: &str) -> (bool, usize) {
    let before = DIGEST_CALLS.with(std::cell::Cell::get);
    let ok = validate(identity, req, key);
    let after = DIGEST_CALLS.with(std::cell::Cell::get);
    (ok, after - before)
}

fn mm_with_exact_encoded_len(target: usize) -> MultimodalInputs {
    // Field 1 (`image_urls`) has 1-byte key + varint(str_len) + str_len.
    let mut payload_len = target.saturating_sub(2);
    loop {
        let mm = MultimodalInputs {
            image_urls: vec!["x".repeat(payload_len)],
            ..Default::default()
        };
        let actual = mm.encoded_len();
        if actual == target {
            return mm;
        }
        if actual > target {
            payload_len -= actual - target;
        } else {
            payload_len += target - actual;
        }
    }
}

#[test]
fn message_field_matches_protobuf_across_empty_boundary_and_large_payloads() {
    let cases = [
        MultimodalInputs::default(),
        MultimodalInputs {
            image_urls: vec!["a".into()],
            ..Default::default()
        },
        mm_with_exact_encoded_len(1023),
        mm_with_exact_encoded_len(1024),
        mm_with_exact_encoded_len(1025),
        mm_with_exact_encoded_len(2048),
        mm_with_exact_encoded_len(2049),
        mm_with_exact_encoded_len(64 * 1024 - 1),
        mm_with_exact_encoded_len(64 * 1024),
        mm_with_exact_encoded_len(64 * 1024 + 1),
        MultimodalInputs {
            image_urls: (0..256)
                .map(|i| format!("https://example.test/{i}"))
                .collect(),
            image_data: vec![vec![0x5a; 1024], vec![0xa5; 1025]],
            ..Default::default()
        },
    ];
    assert_eq!(cases[0].encoded_len(), 0);

    for mm in cases {
        let mut expected = Sha256::new();
        reference_message_field(&mut expected, &mm);
        let mut actual = Sha256::new();
        message_field(&mut actual, &mm);
        assert_eq!(
            actual.finalize(),
            expected.finalize(),
            "encoded_len={}",
            mm.encoded_len()
        );
    }

    for pd in [
        DisaggregatedParams::default(),
        DisaggregatedParams {
            bootstrap_host: "prefill.internal".into(),
            bootstrap_port: 8998,
            bootstrap_room: 42,
        },
        DisaggregatedParams {
            bootstrap_host: "h".repeat(1500),
            bootstrap_port: 9000,
            bootstrap_room: i32::MAX,
        },
    ] {
        let mut expected = Sha256::new();
        reference_message_field(&mut expected, &pd);
        let mut actual = Sha256::new();
        message_field(&mut actual, &pd);
        assert_eq!(actual.finalize(), expected.finalize());
    }
}

#[test]
fn request_digest_matches_reference_across_optional_and_large_fields() {
    let (base, _) = fixture();
    let cases = [
        GenerateRequest::default(),
        base.clone(),
        GenerateRequest {
            tokenized: None,
            ..base.clone()
        },
        GenerateRequest {
            mm_inputs: None,
            ..base.clone()
        },
        GenerateRequest {
            disaggregated_params: None,
            ..base.clone()
        },
        GenerateRequest {
            mm_inputs: Some(Box::new(mm_with_exact_encoded_len(64 * 1024 + 17))),
            disaggregated_params: Some(DisaggregatedParams {
                bootstrap_host: "b".repeat(2048),
                bootstrap_port: 8998,
                bootstrap_room: 7,
            }),
            ..base.clone()
        },
    ];
    for req in cases {
        assert_eq!(request_digest(&req), reference_request_digest(&req));
    }

    let mut sampled = base.clone();
    sampled.sampling_params = Some(SamplingParams {
        n: 3,
        ..Default::default()
    });
    assert_eq!(request_digest(&sampled), request_digest(&base));
}

#[test]
fn validate_short_circuits_cheap_and_structural_guards_before_hashing() {
    let (req, identity) = fixture();

    // Valid identity runs digest once and accepts.
    assert_eq!(validate_counting(&identity, &req, "key"), (true, 1));

    // Valid video identity also runs digest once and accepts.
    let mut video_req = req.clone();
    let video_mm = video_req.mm_inputs.as_mut().unwrap();
    video_mm.image_urls.clear();
    video_mm
        .video_urls
        .push("https://example.test/v.mp4".into());
    let mut video_id = identity.clone();
    video_id.request_digest = request_digest(&video_req);
    let vid_mm = video_id.mm_inputs.as_mut().unwrap();
    vid_mm.modalities = vec!["video".into()];
    let grid = vid_mm
        .model_specific_tensors
        .remove("image_grid_thw")
        .unwrap();
    vid_mm
        .model_specific_tensors
        .insert("video_grid_thw".into(), grid);
    assert_eq!(validate_counting(&video_id, &video_req, "key"), (true, 1));

    // 32-byte digest mismatch (all cheap guards pass) runs digest once and rejects.
    let mut wrong_digest = identity.clone();
    wrong_digest.request_digest[0] ^= 0xff;
    assert_eq!(validate_counting(&wrong_digest, &req, "key"), (false, 1));

    // Every cheap / structural rejection must skip SHA-256 completely (0 digest calls).
    assert_eq!(validate_counting(&identity, &req, ""), (false, 0));
    assert_eq!(validate_counting(&identity, &req, "other"), (false, 0));

    let mut bad = identity.clone();
    bad.version += 1;
    assert_eq!(validate_counting(&bad, &req, "key"), (false, 0));

    for bad_len in [0usize, 1, 31, 33, 64] {
        let mut bad_digest_len = identity.clone();
        bad_digest_len.request_digest = vec![0xaa; bad_len];
        assert_eq!(
            validate_counting(&bad_digest_len, &req, "key"),
            (false, 0),
            "digest len {bad_len} must short-circuit before hashing"
        );
    }

    let mut bad_req = req.clone();
    bad_req.sampling_params = Some(SamplingParams {
        n: 2,
        ..Default::default()
    });
    assert_eq!(validate_counting(&identity, &bad_req, "key"), (false, 0));

    let mut no_pd = req.clone();
    no_pd.disaggregated_params = None;
    assert_eq!(validate_counting(&identity, &no_pd, "key"), (false, 0));

    let mut empty_ids = identity.clone();
    empty_ids.input_ids.clear();
    assert_eq!(validate_counting(&empty_ids, &req, "key"), (false, 0));

    let mut oversized = identity.clone();
    oversized
        .mm_inputs
        .as_mut()
        .unwrap()
        .model_specific_tensors
        .insert(
            "oversized".into(),
            TensorData {
                dtype: "uint8".into(),
                shape: vec![(MAX_IDENTITY_BYTES + 1) as u32],
                data: vec![0u8; MAX_IDENTITY_BYTES + 1].into(),
            },
        );
    assert_eq!(validate_counting(&oversized, &req, "key"), (false, 0));

    let mut no_mm = identity.clone();
    no_mm.mm_inputs = None;
    assert_eq!(validate_counting(&no_mm, &req, "key"), (false, 0));

    let mut no_token = identity.clone();
    no_token.mm_inputs.as_mut().unwrap().im_token_id = None;
    assert_eq!(validate_counting(&no_token, &req, "key"), (false, 0));

    let mut no_hash = identity.clone();
    no_hash.mm_inputs.as_mut().unwrap().feature_hash = None;
    assert_eq!(validate_counting(&no_hash, &req, "key"), (false, 0));

    let mut bad_placeholder = identity.clone();
    bad_placeholder.mm_inputs.as_mut().unwrap().mm_placeholders[0].length = 0;
    assert_eq!(validate_counting(&bad_placeholder, &req, "key"), (false, 0));

    let mut missing_grid = identity.clone();
    missing_grid
        .mm_inputs
        .as_mut()
        .unwrap()
        .model_specific_tensors
        .clear();
    assert_eq!(validate_counting(&missing_grid, &req, "key"), (false, 0));

    let mut bad_tensor = identity.clone();
    bad_tensor
        .mm_inputs
        .as_mut()
        .unwrap()
        .model_specific_tensors
        .get_mut("image_grid_thw")
        .unwrap()
        .data = vec![0u8; 4].into();
    assert_eq!(validate_counting(&bad_tensor, &req, "key"), (false, 0));
}
