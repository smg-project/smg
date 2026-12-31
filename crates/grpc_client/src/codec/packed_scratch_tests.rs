use prost::{bytes::BytesMut, encoding::encode_varint, Message};

use super::*;

fn prost_packed_varints(ids: &[u32]) -> Vec<u8> {
    let mut expected = Vec::new();
    for &id in ids {
        encode_varint(u64::from(id), &mut expected);
    }
    expected
}

fn scratch_len() -> usize {
    PACKED.with(|packed| packed.borrow().len())
}

fn poison_scratch(len: usize, fill: u8) {
    PACKED.with(|packed| {
        let mut packed = packed.borrow_mut();
        packed.clear();
        packed.resize(len, fill);
    });
}

fn sample_ids(count: usize, seed: u32) -> Vec<u32> {
    (0..count as u32)
        .map(|i| {
            let mixed = i.wrapping_add(seed).wrapping_mul(2_654_435_761);
            match i % 4 {
                0 => mixed % 128,
                1 => 128 + (mixed % (16_384 - 128)),
                2 => 16_384 + (mixed % (150_000 - 16_384)),
                _ => mixed % (1 << 21),
            }
        })
        .collect()
}

fn encode_carrier_matches_prost<T: Message + Clone + 'static>(message: T) {
    let expected = message.encode_to_vec();
    let mut carrier = message;
    let mut buf = BytesMut::new();
    assert!(encode_prompt_carrier(&mut carrier, &mut buf));
    assert_eq!(buf.as_ref(), expected.as_slice());
}

#[test]
fn with_packed_matches_prost_across_widths_and_poisoned_reuse() {
    std::thread::spawn(|| {
        let cases: &[Vec<u32>] = &[
            vec![],
            vec![0],
            vec![127],
            vec![128],
            vec![16_383],
            vec![16_384],
            vec![2_097_151],
            vec![2_097_152],
            vec![u32::MAX],
            vec![0, 127, 128, 16_383, 16_384, 2_097_151],
            vec![0, 127, 128, 16_383, 16_384, 2_097_151, 2_097_152, u32::MAX],
            sample_ids(PAIRED_FROM - 1, 1),
            sample_ids(PAIRED_FROM, 2),
            sample_ids(PAIRED_FROM + 1, 3),
        ];

        // Poison the scratch with non-zero bytes so any unread/unwritten byte leaks immediately.
        poison_scratch(4096, 0xA5);
        let initial_len = scratch_len();

        for ids in cases {
            let expected = prost_packed_varints(ids);
            with_packed(ids, |got| {
                assert_eq!(got, expected.as_slice(), "mismatch for {ids:?}");
            });
            assert_eq!(
                scratch_len(),
                initial_len,
                "shorter pack must keep initialized high-water length"
            );
        }
    })
    .join()
    .expect("poisoned reuse test holds");
}

#[test]
fn shrinking_after_large_prompt_keeps_initialized_scratch_without_stale_tail() {
    std::thread::spawn(|| {
        let sequence = [8_192usize, 3, 100, 4_096, 0, 1, 7, 8, 9, 2_048];
        let mut expected_high_water = 0usize;

        for (step, &count) in sequence.iter().enumerate() {
            let ids = sample_ids(count, (step as u32 + 1) * 97);
            expected_high_water = expected_high_water.max(count * 3 + 1);

            let expected_packed = prost_packed_varints(&ids);
            with_packed(&ids, |got| {
                assert_eq!(got, expected_packed.as_slice(), "with_packed step {step}");
            });
            assert_eq!(
                scratch_len(),
                expected_high_water,
                "with_packed must retain high-water len at step {step}"
            );

            // Poison the unused tail beyond the previous write and verify all five engines.
            PACKED.with(|packed| {
                for byte in packed.borrow_mut().iter_mut() {
                    *byte = 0xFF;
                }
            });

            let text = format!("turn-{step}");
            encode_carrier_matches_prost(sglang_proto::GenerateRequest {
                request_id: format!("req-sg-{step}"),
                tokenized: Some(sglang_proto::TokenizedInput {
                    original_text: text.clone(),
                    input_ids: ids.clone(),
                }),
                ..Default::default()
            });
            encode_carrier_matches_prost(tokenspeed_proto::GenerateRequest {
                request_id: format!("req-ts-{step}"),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: ids.clone(),
                    original_text: text.clone(),
                }),
                ..Default::default()
            });
            encode_carrier_matches_prost(vllm_proto::GenerateRequest {
                request_id: format!("req-vl-{step}"),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: text.clone(),
                        input_ids: ids.clone(),
                    },
                )),
                ..Default::default()
            });
            encode_carrier_matches_prost(trtllm_proto::GenerateRequest {
                request_id: format!("req-tr-{step}"),
                tokenized: Some(trtllm_proto::TokenizedInput {
                    original_text: text.clone(),
                    input_token_ids: ids.clone(),
                    query_token_ids: vec![5, 500],
                }),
                ..Default::default()
            });
            encode_carrier_matches_prost(mlx_proto::GenerateRequest {
                request_id: format!("req-mx-{step}"),
                input: Some(mlx_proto::generate_request::Input::Tokenized(
                    mlx_proto::TokenizedInput {
                        original_text: text,
                        input_ids: ids,
                    },
                )),
                ..Default::default()
            });
            assert_eq!(
                scratch_len(),
                expected_high_water,
                "encode_prompt_carrier must retain high-water len at step {step}"
            );
        }

        // Wide fallback after a large narrow buffer must also reuse without stale bytes or shrink.
        let wide = vec![u32::MAX, 2_097_152, 0, 128, 16_384, u32::MAX - 1];
        let expected_wide = prost_packed_varints(&wide);
        with_packed(&wide, |got| assert_eq!(got, expected_wide.as_slice()));
        encode_carrier_matches_prost(sglang_proto::GenerateRequest {
            request_id: "req-wide".to_string(),
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: "wide".to_string(),
                input_ids: wide,
            }),
            ..Default::default()
        });
        assert_eq!(scratch_len(), expected_high_water);
    })
    .join()
    .expect("shrinking sequence test holds");
}

#[test]
fn scratch_cap_boundary_keeps_at_cap_and_drops_above_cap() {
    let at_cap_tokens = (SCRATCH_CAP - 1) / 3;
    assert_eq!(at_cap_tokens * 3 + 1, SCRATCH_CAP);

    // Exact SCRATCH_CAP via with_packed is kept; one more token drops the buffer.
    std::thread::spawn(move || {
        let at_cap = vec![128u32; at_cap_tokens];
        with_packed(&at_cap, |got| {
            assert_eq!(got.len(), at_cap_tokens * 2);
        });
        assert_eq!(scratch_capacity(), SCRATCH_CAP);
        assert_eq!(scratch_len(), SCRATCH_CAP);

        let over_cap = vec![128u32; at_cap_tokens + 1];
        with_packed(&over_cap, |got| {
            assert_eq!(got.len(), (at_cap_tokens + 1) * 2);
        });
        assert_eq!(scratch_capacity(), 0);
        assert_eq!(scratch_len(), 0);

        // Wide ids exceeding SCRATCH_CAP also drop cleanly.
        let wide_over_cap = vec![u32::MAX; SCRATCH_CAP / 5 + 1];
        with_packed(&wide_over_cap, |got| {
            assert_eq!(got.len(), wide_over_cap.len() * 5);
        });
        assert_eq!(scratch_capacity(), 0);
        assert_eq!(scratch_len(), 0);
    })
    .join()
    .expect("with_packed cap boundary holds");

    // Same exact boundary through encode_prompt_request.
    std::thread::spawn(move || {
        encode_carrier_matches_prost(sglang_proto::GenerateRequest {
            request_id: "at-cap".to_string(),
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![128u32; at_cap_tokens],
            }),
            ..Default::default()
        });
        assert_eq!(scratch_capacity(), SCRATCH_CAP);
        assert_eq!(scratch_len(), SCRATCH_CAP);

        encode_carrier_matches_prost(sglang_proto::GenerateRequest {
            request_id: "over-cap".to_string(),
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![128u32; at_cap_tokens + 1],
            }),
            ..Default::default()
        });
        assert_eq!(scratch_capacity(), 0);
        assert_eq!(scratch_len(), 0);
    })
    .join()
    .expect("encode_prompt_request cap boundary holds");
}
