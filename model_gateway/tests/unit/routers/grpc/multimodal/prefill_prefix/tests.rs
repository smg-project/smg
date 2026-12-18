use super::*;

#[test]
fn grpc_image_prefix_keeps_the_common_text_and_images() {
    let tokens = [9; 16];
    let first = PlaceholderRange {
        offset: 2,
        length: 4,
    };
    let second = PlaceholderRange {
        offset: 8,
        length: 4,
    };
    let prefix = |second_hash| {
        image_markers(
            &tokens,
            [Some(("first-image", &first)), Some((second_hash, &second))],
        )
        .unwrap()
    };
    let original = prefix("second-image");
    assert_eq!(original, prefix("second-image"));
    let changed = prefix("different-image");
    assert_eq!(original[0], changed[0]);
    assert_eq!(original[1].0, 8);
    assert_ne!(original[1].1[0], changed[1].1[0]);
    assert_eq!(tokens, [9; 16]);

    let key = |markers: &PrefillImagePrefix| {
        let mut key = tokens;
        for (offset, marker) in markers.iter() {
            key[*offset..*offset + marker.len()].copy_from_slice(marker);
        }
        key
    };
    let tree = kv_index::TokenTree::with_config(4, Default::default());
    tree.insert_tokens(&tokens, "prefill");
    assert_eq!(
        tree.match_prefix_with_counts(&tokens).matched_token_count,
        16
    );
    let tree = kv_index::TokenTree::with_config(4, Default::default());
    tree.insert_tokens(&key(&original), "prefill");
    assert_eq!(
        tree.match_prefix_with_counts(&key(&prefix("second-image")))
            .matched_token_count,
        16
    );
    assert_eq!(
        tree.match_prefix_with_counts(&key(&changed))
            .matched_token_count,
        8
    );
}

#[test]
fn unsupported_spans_and_reserved_ids_keep_the_existing_key() {
    let short = PlaceholderRange {
        offset: 0,
        length: 3,
    };
    let complete = PlaceholderRange {
        offset: 0,
        length: 4,
    };
    assert!(image_markers(&[9; 4], [Some(("image", &short))]).is_none());
    assert!(image_markers(&[IMAGE_BIT; 4], [Some(("image", &complete))]).is_none());
    assert!(image_markers(&[9; 3], [Some(("image", &complete))]).is_none());
}
