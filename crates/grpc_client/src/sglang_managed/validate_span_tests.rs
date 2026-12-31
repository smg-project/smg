use std::hint::black_box;

use super::{proto::*, *};

fn compact_binding() -> InputBinding {
    InputBinding {
        prefill_rid: "req-p".into(),
        decode_rid: "req-d".into(),
        bootstrap: Some(Bootstrap {
            host: "10.0.0.1".into(),
            port: 8998,
            room: 42,
        }),
        layout_contract: LAYOUT_COMPACT.into(),
        processor_contract: "smg-image-grid-v1".into(),
        model_revision: "rev1".into(),
    }
}

fn pack_u32_le(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn manifest_with_spans(
    binding: &InputBinding,
    count: usize,
    spans: &[(usize, usize)],
    use_le: bool,
) -> PreparedDecodeInput {
    let mut unpadded: Vec<u32> = (0..count).map(|i| 100 + (i as u32 % 50_000)).collect();
    let mut padded: Vec<i64> = unpadded.iter().map(|&id| i64::from(id)).collect();
    let mut offsets = Vec::with_capacity(spans.len());
    for &(start, end) in spans {
        for idx in start..=end {
            unpadded[idx] = 151_655;
            padded[idx] = 1_000_001;
        }
        offsets.push(Offset {
            start: start as u32,
            end: end as u32,
        });
    }
    let (unpadded_ids, unpadded_ids_le) = if use_le {
        (Vec::new(), pack_u32_le(&unpadded))
    } else {
        (unpadded, Vec::new())
    };
    PreparedDecodeInput {
        version: VERSION,
        binding: Some(binding.clone()),
        unpadded_ids,
        unpadded_ids_le,
        padded_ids: padded,
        images: vec![ImageMetadata {
            occurrence: 0,
            full_identity: vec![7; 32],
            pad_values: vec![1_000_001],
            processor_fingerprint: None,
            offsets,
            native_format: 1,
            grid_thw: Vec::new(),
            routing_label: None,
            native_hash: 0x0707_0707_0707_0707,
            modality: 1,
            second_per_grid_ts: Vec::new(),
        }],
        mrope_positions: None,
        mrope_runs_le: Vec::new(),
        mrope_delta: None,
        token_types: None,
        image_token_id: 151_655,
        video_token_id: 0,
        derive_padded_ids: false,
        ..PreparedDecodeInput::default()
    }
}

#[test]
fn validate_manifest_rejects_mismatches_at_every_outside_media_position_for_both_encodings() {
    let binding = compact_binding();
    let limits = Limits::default();
    let spans = [(3, 4), (9, 11)];
    for use_le in [false, true] {
        let base = manifest_with_spans(&binding, 16, &spans, use_le);
        assert!(validate_manifest(&base, &binding, limits).is_ok());

        // High u32 values zero-extend to i64 (must not sign-extend).
        let mut high = base.clone();
        if use_le {
            high.unpadded_ids_le[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        } else {
            high.unpadded_ids[0] = u32::MAX;
        }
        high.padded_ids[0] = i64::from(u32::MAX);
        assert!(validate_manifest(&high, &binding, limits).is_ok());
        high.padded_ids[0] = -1;
        assert_eq!(
            validate_manifest(&high, &binding, limits)
                .unwrap_err()
                .message(),
            "managed padded_ids diverged from unpadded_ids outside media spans"
        );

        for idx in [0, 1, 2, 5, 6, 7, 8, 12, 13, 14, 15] {
            let mut mutated = base.clone();
            mutated.padded_ids[idx] += 1;
            assert_eq!(
                validate_manifest(&mutated, &binding, limits)
                    .unwrap_err()
                    .message(),
                "managed padded_ids diverged from unpadded_ids outside media spans",
                "use_le={use_le}, idx={idx}"
            );
        }

        // Tokens inside media spans may differ from unpadded_ids.
        let mut inside = base;
        for idx in [3, 4, 9, 10, 11] {
            inside.padded_ids[idx] = 9_999_999;
        }
        assert!(validate_manifest(&inside, &binding, limits).is_ok());

        // Long spans (>= 8 tokens) exercise both the 8-wide chunk loop and the scalar tail,
        // including two identical XOR deltas inside one chunk (which would cancel under `^=`).
        let long = manifest_with_spans(&binding, 36, &[(19, 20)], use_le);
        assert!(validate_manifest(&long, &binding, limits).is_ok());
        let mut long_high = long.clone();
        if use_le {
            long_high.unpadded_ids_le[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        } else {
            long_high.unpadded_ids[3] = u32::MAX;
        }
        long_high.padded_ids[3] = i64::from(u32::MAX);
        assert!(validate_manifest(&long_high, &binding, limits).is_ok());
        long_high.padded_ids[3] = -1;
        assert_eq!(
            validate_manifest(&long_high, &binding, limits)
                .unwrap_err()
                .message(),
            "managed padded_ids diverged from unpadded_ids outside media spans"
        );
        for idx in [0, 7, 8, 15, 18, 21, 28, 29, 35] {
            let mut mutated = long.clone();
            mutated.padded_ids[idx] ^= 1;
            assert_eq!(
                validate_manifest(&mutated, &binding, limits)
                    .unwrap_err()
                    .message(),
                "managed padded_ids diverged from unpadded_ids outside media spans",
                "long use_le={use_le}, idx={idx}"
            );
        }
        let mut double_delta = long;
        double_delta.padded_ids[1] ^= 0x55;
        double_delta.padded_ids[2] ^= 0x55;
        assert_eq!(
            validate_manifest(&double_delta, &binding, limits)
                .unwrap_err()
                .message(),
            "managed padded_ids diverged from unpadded_ids outside media spans"
        );
    }
}

#[test]
fn validate_manifest_handles_empty_leading_adjacent_and_trailing_spans_for_both_encodings() {
    let binding = compact_binding();
    let limits = Limits::default();
    for use_le in [false, true] {
        let all_media = manifest_with_spans(&binding, 4, &[(0, 1), (2, 3)], use_le);
        assert!(validate_manifest(&all_media, &binding, limits).is_ok());

        let one = manifest_with_spans(&binding, 1, &[(0, 0)], use_le);
        assert!(validate_manifest(&one, &binding, limits).is_ok());

        let mut tail = manifest_with_spans(&binding, 5, &[(0, 1), (2, 3)], use_le);
        assert!(validate_manifest(&tail, &binding, limits).is_ok());
        tail.padded_ids[4] ^= 1;
        assert_eq!(
            validate_manifest(&tail, &binding, limits)
                .unwrap_err()
                .message(),
            "managed padded_ids diverged from unpadded_ids outside media spans"
        );
    }
}

#[test]
fn padded_matches_unpadded_returns_false_without_panicking_on_short_or_malformed_slices() {
    let binding = compact_binding();
    for use_le in [false, true] {
        let m = manifest_with_spans(&binding, 8, &[(3, 4)], use_le);
        assert!(padded_matches_unpadded(&m, 0..3));
        assert!(padded_matches_unpadded(&m, 5..8));
        assert!(padded_matches_unpadded(&m, 0..0));
        assert!(padded_matches_unpadded(&m, 8..8));
        assert!(!padded_matches_unpadded(&m, 0..9), "past end");
        assert!(
            !padded_matches_unpadded(&m, Range { start: 4, end: 2 }),
            "reversed range"
        );

        let mut short_padded = m.clone();
        short_padded.padded_ids.truncate(2);
        assert!(!padded_matches_unpadded(&short_padded, 0..3));

        let mut short_unpadded = m;
        if use_le {
            short_unpadded.unpadded_ids_le.truncate(8);
            assert!(!padded_matches_unpadded(&short_unpadded, 0..3));

            // Non-4-byte-aligned unpadded_ids_le must return false even for an in-bounds or empty range.
            for bad_len in [1_usize, 5, 7] {
                let mut unaligned = manifest_with_spans(&binding, 4, &[(1, 1)], true);
                unaligned.unpadded_ids_le.truncate(bad_len);
                assert!(!padded_matches_unpadded(&unaligned, 0..0), "len={bad_len}");
                assert!(!padded_matches_unpadded(&unaligned, 0..1), "len={bad_len}");
            }
        } else {
            short_unpadded.unpadded_ids.truncate(2);
            assert!(!padded_matches_unpadded(&short_unpadded, 0..3));
        }
    }
}

#[test]
#[ignore = "a cost, not a check"]
fn bench_validate_manifest() {
    let binding = compact_binding();
    let limits = Limits::default();
    let count: usize = std::env::var("BENCH_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(262_144);
    assert!(
        (320..=limits.tokens).contains(&count),
        "BENCH_TOKENS={count} must be in 320..={}",
        limits.tokens
    );
    let iters: usize = std::env::var("BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400);
    let use_le = std::env::var("BENCH_ENC").is_ok_and(|v| v == "le");
    let step = count / 5;
    let spans = [
        (step, step + 63),
        (2 * step, 2 * step + 63),
        (3 * step, 3 * step + 63),
        (4 * step, 4 * step + 63),
    ];
    let manifest = manifest_with_spans(&binding, count, &spans, use_le);
    for _ in 0..iters {
        validate_manifest(black_box(&manifest), &binding, limits).unwrap();
    }
}
