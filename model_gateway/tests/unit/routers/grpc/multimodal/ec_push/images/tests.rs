use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

fn fixture() -> (ProtoGenerateRequest, Vec<EncodeWorkerAssignment>) {
    let request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![11, 9, 12, 9, 13, 9, 14],
                original_text: "original".into(),
            },
        )),
        media_refs: Some(vllm::MediaRefs {
            items: ["a", "b", "a"]
                .into_iter()
                .map(|url| vllm::MediaRef {
                    modality: Modality::Image as i32,
                    url: url.into(),
                    ..Default::default()
                })
                .collect(),
        }),
        ..Default::default()
    }));
    let workers: Vec<Arc<dyn Worker>> = ["grpc://e0:9000", "grpc://e1:9000"]
        .into_iter()
        .map(|url| Arc::new(BasicWorkerBuilder::new(url).build()) as Arc<dyn Worker>)
        .collect();
    let assignments = [0, 1, 1]
        .into_iter()
        .enumerate()
        .map(|(item_index, worker)| EncodeWorkerAssignment {
            item_index,
            worker: workers[worker].clone(),
        })
        .collect();
    (request, assignments)
}

/// Complete each E group with different image lengths and per-occurrence PUSH ids.
fn complete(groups: &mut [ImageGroup]) {
    for group in groups {
        let ProtoGenerateRequest::Vllm(child) = &group.request else {
            panic!()
        };
        let refs = &child.media_refs.as_ref().unwrap().items;
        let mut mm = vllm::MultimodalInputs {
            modality: Modality::Image as i32,
            batched_keys: vec!["image_grid_thw".into()],
            ..Default::default()
        };
        let mut expanded = Vec::new();
        let mut local = 0;
        let mut grid = Vec::new();
        let mut handles = serde_json::Map::new();
        for &token in tokens(child).unwrap() {
            if token != 9 {
                expanded.push(token);
                continue;
            }
            let hash = &refs[local].url;
            let length = if hash == "a" { 2 } else { 3 };
            mm.mm_hashes.push(hash.clone());
            mm.mm_placeholders.push(vllm::PlaceholderRange {
                offset: expanded.len() as u32,
                length,
            });
            expanded.extend(std::iter::repeat_n(9, length as usize));
            grid.extend(
                [1_i64, length as i64, 4]
                    .into_iter()
                    .flat_map(i64::to_le_bytes),
            );
            handles.insert(hash.clone(), serde_json::json!({"size_bytes": 128}));
            local += 1;
        }
        mm.model_specific_tensors.insert(
            "image_grid_thw".into(),
            vllm::TensorData {
                shape: vec![local as u32, 3],
                dtype: "int64".into(),
                payload: Some(vllm::tensor_data::Payload::Inline(grid.into())),
            },
        );
        let mut params = serde_json::json!({"ec_items": group.indices.iter().map(|i| {
        serde_json::json!({"transfer_id": format!("t{i}")})
    }).collect::<Vec<_>>()});
        super::super::apply_completion(
            &mut group.request,
            vllm::GenerateComplete {
                media_identity: Some(vllm::MediaIdentity {
                    prompt_token_ids: expanded,
                    mm_inputs: Some(mm),
                    extra_mm_inputs: vec![],
                }),
                ec_transfer_params_json: Some(serde_json::Value::Object(handles).to_string()),
                ..Default::default()
            },
            &mut params,
            "ECMooncakeConnector",
        )
        .unwrap();
    }
}

#[test]
fn grouped_images_restore_text_order_grids_and_duplicate_transfers() {
    let (mut request, assignments) = fixture();
    let mut groups = split(&mut request, &assignments, 9).unwrap();
    assert_eq!(
        groups.iter().map(|g| g.indices.clone()).collect::<Vec<_>>(),
        vec![vec![0], vec![1, 2]]
    );
    complete(&mut groups);
    groups.reverse(); // Encoder completion order must not affect prompt order.
    let ProtoGenerateRequest::Vllm(merged) = merge(&mut request, &groups, Some(9)).unwrap() else {
        panic!()
    };
    assert_eq!(
        tokens(&merged).unwrap(),
        &[11, 9, 9, 12, 9, 9, 9, 13, 9, 9, 14]
    );
    assert!(merged.media_refs.is_none());
    let mm = merged.mm_inputs.unwrap();
    assert_eq!(mm.mm_hashes, ["a", "b", "a"]);
    assert_eq!(
        mm.mm_placeholders
            .iter()
            .map(|p| (p.offset, p.length))
            .collect::<Vec<_>>(),
        [(1, 2), (4, 3), (8, 2)]
    );
    let grid = &mm.model_specific_tensors["image_grid_thw"];
    assert_eq!(grid.shape, [3, 3]);
    let Some(vllm::tensor_data::Payload::Inline(bytes)) = &grid.payload else {
        panic!()
    };
    let values: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(i64::from_le_bytes)
        .collect();
    assert_eq!(values, [1, 2, 4, 1, 3, 4, 1, 2, 4]);
    let handles: serde_json::Value =
        serde_json::from_str(merged.ec_transfer_params_json.as_ref().unwrap()).unwrap();
    assert_eq!(
        handles["ec_items"],
        serde_json::json!([
            {"mm_hash":"a", "transfer_id":"t0"},
            {"mm_hash":"b", "transfer_id":"t1"},
            {"mm_hash":"a", "transfer_id":"t2"},
        ])
    );
}

#[test]
fn pull_handles_from_different_encoders_are_merged_without_push_ids() {
    let (mut request, assignments) = fixture();
    let mut groups = split(&mut request, &assignments, 9).unwrap();
    complete(&mut groups);
    for group in &mut groups {
        let ProtoGenerateRequest::Vllm(child) = &mut group.request else {
            panic!()
        };
        let mut handles: serde_json::Value =
            serde_json::from_str(child.ec_transfer_params_json.as_ref().unwrap()).unwrap();
        handles.as_object_mut().unwrap().remove("ec_items");
        child.ec_transfer_params_json = Some(handles.to_string());
    }
    let ProtoGenerateRequest::Vllm(merged) = merge(&mut request, &groups, Some(9)).unwrap() else {
        panic!()
    };
    let handles: serde_json::Value =
        serde_json::from_str(merged.ec_transfer_params_json.as_ref().unwrap()).unwrap();
    assert!(handles.get("ec_items").is_none());
    assert_eq!(handles["a"]["size_bytes"], 128);
    assert_eq!(handles["b"]["size_bytes"], 128);
}

#[test]
fn incompatible_prompt_edits_leave_the_original_request_intact() {
    let (mut request, assignments) = fixture();
    let mut groups = split(&mut request, &assignments, 9).unwrap();
    complete(&mut groups);
    let ProtoGenerateRequest::Vllm(child) = &mut groups[0].request else {
        panic!()
    };
    let Some(vllm::generate_request::Input::Tokenized(input)) = child.input.as_mut() else {
        panic!()
    };
    input.input_ids[0] = 77;
    assert!(merge(&mut request, &groups, Some(9)).is_none());
    assert!(request.has_vllm_media_refs());
}

#[test]
fn single_encoder_and_mixed_modalities_keep_the_whole_prompt() {
    let (mut request, mut assignments) = fixture();
    assignments[0].worker = assignments[1].worker.clone();
    assert!(split(&mut request, &assignments, 9).is_none());
    let (mut request, assignments) = fixture();
    let ProtoGenerateRequest::Vllm(original) = &mut request else {
        panic!()
    };
    original.media_refs.as_mut().unwrap().items[1].modality = Modality::Video as i32;
    assert!(split(&mut request, &assignments, 9).is_none());
}

/// A group cut out of a whole copy of the request keeps the room of that
/// copy, a slot for every image and for every id: the count of what a split
/// copies into its groups.
#[test]
fn a_split_gives_each_group_room_for_its_own_images_alone() {
    let (mut request, assignments) = fixture();
    let groups = split(&mut request, &assignments, 9).unwrap();
    let (mut items, mut ids) = (0, 0);
    for group in &groups {
        let ProtoGenerateRequest::Vllm(child) = &group.request else {
            panic!()
        };
        items += child.media_refs.as_ref().unwrap().items.capacity();
        ids += match child.input.as_ref().unwrap() {
            vllm::generate_request::Input::Tokenized(input) => input.input_ids.capacity(),
            vllm::generate_request::Input::Text(_) => panic!(),
        };
    }
    // Three images over two encoders: one slot an image, and of the seven ids
    // each group's own (five and six), without the anchors of the other.
    assert_eq!((items, ids), (3, 11));
}

/// One split copies each image once and what is left of the request once a
/// group: a whole copy of the request for every encoder allocates more.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_split_copies_each_image_once_and_the_rest_once_a_group() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let mib = 1_u64 << 20;
    let (mut request, assignments) = fixture();
    let ProtoGenerateRequest::Vllm(original) = &mut request else {
        panic!()
    };
    original.request_id = "r".repeat(1 << 20);
    for item in &mut original.media_refs.as_mut().unwrap().items {
        item.url = "u".repeat(1 << 20);
    }
    let bytes = bytes_allocated_during(|| {
        assert_eq!(split(&mut request, &assignments, 9).unwrap().len(), 2);
    });
    // Three images of 1 MiB and 1 MiB of other fields over two encoders: the
    // images once and the other fields twice are 5 MiB, where two whole
    // copies of the request are 8 MiB.
    assert!(
        (5 * mib..5 * mib + (64 << 10)).contains(&bytes),
        "one split allocated {bytes} bytes"
    );
}

/// A merge leaves the references out of its copy of the request: the
/// identity it applies replaces them, so none of their urls is copied.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_merge_copies_none_of_the_reference_urls() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let (mut request, assignments) = fixture();
    let mut groups = split(&mut request, &assignments, 9).unwrap();
    complete(&mut groups);
    let ProtoGenerateRequest::Vllm(original) = &mut request else {
        panic!()
    };
    for item in &mut original.media_refs.as_mut().unwrap().items {
        item.url = "u".repeat(1 << 20);
    }
    let bytes = bytes_allocated_during(|| {
        assert!(merge(&mut request, &groups, Some(9)).is_some());
    });
    // Three references of 1 MiB: a whole copy of the request copies all
    // three, the merge none.
    assert!(bytes < 64 << 10, "one merge allocated {bytes} bytes");
    assert!(request.has_vllm_media_refs());
}

/// A split sets the prompt's ids and text aside around its one copy of the
/// request: each group allocates the ids it keeps, and no group the text.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_split_copies_the_ids_once_a_group_and_never_the_text() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let mib = 1_u64 << 20;
    let (mut request, assignments) = fixture();
    let ProtoGenerateRequest::Vllm(original) = &mut request else {
        panic!()
    };
    let Some(vllm::generate_request::Input::Tokenized(prompt)) = original.input.as_mut() else {
        panic!()
    };
    prompt.original_text = "t".repeat(1 << 20);
    let filler = (1 << 18) - prompt.input_ids.len();
    prompt.input_ids.extend(std::iter::repeat_n(11, filler));
    let bytes = bytes_allocated_during(|| {
        assert_eq!(split(&mut request, &assignments, 9).unwrap().len(), 2);
    });
    // 1 MiB of ids and 1 MiB of text over two encoders: each group keeps all
    // ids but the other's anchors, 2 MiB; a whole copy of the prompt adds
    // 1 MiB of ids and 1 MiB of text.
    assert!(
        (2 * mib - 64..2 * mib + (64 << 10)).contains(&bytes),
        "one split allocated {bytes} bytes"
    );
}

/// A merge reads the batched keys once, one step a key of the list, so its
/// steps grow with the keys alone. A tensor key that is not listed declines
/// the merge; a key the list repeats or that holds no tensor changes nothing.
#[test]
fn the_key_test_of_a_merge_grows_with_the_keys_alone() {
    let (request, assignments) = fixture();
    let answers = |keys: usize| {
        let mut groups = split(&mut request.clone(), &assignments, 9).unwrap();
        complete(&mut groups);
        for group in &mut groups {
            let ProtoGenerateRequest::Vllm(child) = &mut group.request else {
                panic!()
            };
            let mm = child.mm_inputs.as_mut().unwrap();
            let rows = mm.mm_hashes.len();
            for key in 0..keys {
                let key = format!("key{key}");
                mm.batched_keys.push(key.clone());
                mm.model_specific_tensors.insert(
                    key,
                    vllm::TensorData {
                        shape: vec![rows as u32, 1],
                        dtype: "int64".into(),
                        payload: Some(vllm::tensor_data::Payload::Inline(vec![0; rows * 8].into())),
                    },
                );
            }
        }
        groups
    };
    // One tensor key taken off the list declines the merge, of eight tensor
    // keys as of 65.
    let declined = |keys: usize| {
        let mut groups = answers(keys);
        for group in &mut groups {
            let ProtoGenerateRequest::Vllm(child) = &mut group.request else {
                panic!()
            };
            child.mm_inputs.as_mut().unwrap().batched_keys.pop();
        }
        KEY_TEST_STEPS.set(0);
        merge(&mut request.clone(), &groups, Some(9)).is_none() && KEY_TEST_STEPS.get() > 0
    };
    assert_eq!((declined(7), declined(64)), (true, true));
    let steps = |keys: usize| {
        let groups = answers(keys);
        KEY_TEST_STEPS.set(0);
        assert!(merge(&mut request.clone(), &groups, Some(9)).is_some());
        KEY_TEST_STEPS.get()
    };
    // The answers hold one key of their own beside the keys added here: every
    // key of the list takes one step.
    assert_eq!(
        (steps(7), steps(31), steps(32), steps(64), steps(512)),
        (8, 32, 33, 65, 513)
    );
    // A key the list repeats and a key of the list that holds no tensor are
    // passed over: the merged tensors read as without them.
    let tensors = |groups: &[ImageGroup]| {
        let Some(ProtoGenerateRequest::Vllm(merged)) = merge(&mut request.clone(), groups, Some(9))
        else {
            panic!()
        };
        merged.mm_inputs.unwrap().model_specific_tensors
    };
    let mut groups = answers(7);
    for group in &mut groups {
        let ProtoGenerateRequest::Vllm(child) = &mut group.request else {
            panic!()
        };
        let listed = &mut child.mm_inputs.as_mut().unwrap().batched_keys;
        listed.extend(["key0".to_owned(), "no tensor".to_owned()]);
    }
    assert_eq!(tensors(&groups), tensors(&answers(7)));
    assert_eq!(tensors(&groups).len(), 8);
}
