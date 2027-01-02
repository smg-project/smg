#[cfg(target_os = "linux")]
use std::path::Path;
use std::{mem::size_of, sync::Arc};

use llm_multimodal::{
    audio::DecodedAudio, AudioClip, AudioSource, ImageDetail, ImageFrame, VideoClip,
};
use ndarray::{ArrayD, IxDyn};

use super::*;
#[cfg(target_os = "linux")]
use crate::routers::grpc::proto_wrapper::write_tokenspeed_shm_with;

#[cfg(target_os = "linux")]
fn pending_tokenspeed_shm_assembly() -> (PendingTokenSpeedAssembly, std::path::PathBuf) {
    let handle = write_tokenspeed_shm_with(4, |output| {
        output.copy_from_slice(&[1, 2, 3, 4]);
        Ok(())
    })
    .unwrap();
    let path = Path::new("/dev/shm").join(&handle.name);
    let data = TokenSpeedMultimodalData {
        items: vec![TokenSpeedMultimodalItem {
            modality: TokenSpeedModality::Image,
            encoder_input: TokenSpeedTensor::shm(handle, vec![2], "bfloat16".to_string()),
            model_specific_tensors: HashMap::new(),
            placeholder_token_id: None,
            mm_placeholders: vec![],
            content_hash: vec![],
        }],
        shm_enabled: true,
        shm_min_bytes: 0,
    };
    (PendingTokenSpeedAssembly::new(data), path)
}

#[test]
#[cfg(target_os = "linux")]
fn pending_tokenspeed_assembly_cleans_shm_when_dropped() {
    let (pending, path) = pending_tokenspeed_shm_assembly();
    assert!(path.exists());

    drop(pending);

    assert!(!path.exists());
}

#[test]
#[cfg(target_os = "linux")]
fn pending_tokenspeed_assembly_transfers_shm_ownership() {
    let (pending, path) = pending_tokenspeed_shm_assembly();
    let data = pending.into_inner().unwrap();
    assert!(path.exists());

    cleanup_tokenspeed_items_encoder_shm(&data.items, None);

    assert!(!path.exists());
}

fn inline_image(payload: &'static [u8], hash: &str) -> Arc<ImageFrame> {
    Arc::new(ImageFrame::new(
        image::DynamicImage::new_rgb8(1, 1),
        bytes::Bytes::from_static(payload),
        ImageDetail::Auto,
        llm_multimodal::ImageSource::InlineBytes,
        hash.to_string(),
    ))
}

fn two_item_bindings(offsets: [usize; 2]) -> Vec<PromptBinding> {
    offsets
        .into_iter()
        .enumerate()
        .map(|(item, offset)| PromptBinding {
            item_index: item,
            prompt_ordinal: item,
            structural: PlaceholderRange { offset, length: 2 },
            patches: vec![PlaceholderRange { offset, length: 2 }],
        })
        .collect()
}

pub(crate) fn single_image_intermediate() -> PrecomputedMultimodalIntermediate {
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "patches_per_image".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![4],
            shape: vec![1],
        },
    );
    let preprocessed = PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(
            IxDyn(&[4, 2]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap()
        .into(),
        feature_token_counts: vec![4],
        item_sizes: vec![(1, 1)],
        model_specific,
    };
    PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Images(vec![inline_image(b"a", "hash-a")]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 10,
                length: 4,
            },
            patches: vec![PlaceholderRange {
                offset: 10,
                length: 4,
            }],
        }],
        placeholder_token_id: Some(151655),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_image"),
            HashMap::from([("patches_per_image".to_string(), FieldLayout::Batched)]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    }
}

#[test]
fn the_raw_file_transport_shares_each_frames_bytes_with_the_request() {
    let intermediate = single_image_intermediate();
    let MediaBatch::Images(frames) = &intermediate.media else {
        panic!("an image batch");
    };
    let raw = frames[0].raw_bytes.clone();
    let data = assemble_trtllm(intermediate).unwrap();
    assert_eq!(data.image_data.len(), 1);
    assert_eq!(data.image_data[0], raw);
    assert_eq!(
        data.image_data[0].as_ptr(),
        raw.as_ptr(),
        "the request copied the frame's bytes instead of sharing them"
    );
}

#[tokio::test]
async fn the_raw_file_transport_reencodes_low_detail_resized_frames_for_trtllm() {
    use std::num::NonZeroU32;

    use llm_multimodal::{
        AsyncMultiModalTracker, MediaConnector, MediaConnectorConfig, MediaContentPart,
        TrackedMedia,
    };

    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(1024, 768)
        .write_to(&mut png, image::ImageFormat::Png)
        .expect("encode png");
    let connector = MediaConnector::new(
        crate::server::http_client_builder(),
        MediaConnectorConfig::default(),
    )
    .expect("connector");
    let mut tracker = AsyncMultiModalTracker::new(Arc::new(connector))
        .with_low_detail_image_long_side(NonZeroU32::new(512));
    tracker
        .push_part(MediaContentPart::ImageData {
            data: png.into_inner(),
            mime_type: Some("image/png".into()),
            uuid: None,
            detail: Some(ImageDetail::Low),
        })
        .expect("push part");
    let mut output = tracker.finalize().await.expect("finalize");
    let Some(TrackedMedia::Image(frame)) = output
        .data
        .remove(&Modality::Image)
        .and_then(|mut items| items.pop())
    else {
        panic!("expected image frame");
    };
    let mut intermediate = single_image_intermediate();
    intermediate.media = MediaBatch::Images(vec![Arc::clone(&frame), Arc::clone(&frame)]);
    let data = assemble_trtllm(intermediate).expect("assemble trtllm");
    assert_eq!(data.image_data.len(), 2);
    assert_eq!(
        data.image_data[0].as_ptr(),
        data.image_data[1].as_ptr(),
        "repeated Arc<ImageFrame> slots must share one encoded PNG buffer"
    );
    assert_ne!(data.image_data[0].as_ptr(), frame.raw_bytes.as_ptr());
    let decoded = image::load_from_memory(&data.image_data[0]).expect("decode trtllm png");
    assert_eq!((decoded.width(), decoded.height()), (512, 384));
}

#[test]
fn vllm_assembly_partitions_mm_hashes_when_salt_is_set() {
    let base_assembly = VllmAssembly {
        encoder_dtype: "bfloat16".into(),
        device_normalizes: false,
        shm_enabled: false,
        shm_min_bytes: 0,
        mm_hash_salt: None,
    };
    let plain = assemble_vllm_batches_with(
        MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap(),
        &base_assembly,
    )
    .expect("plain vllm assembly");

    let mut fallback_intermediate =
        MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap();
    fallback_intermediate.set_mm_hash_salt("router-default");
    let fallback = assemble_vllm_batches_with(fallback_intermediate, &base_assembly)
        .expect("fallback vllm assembly");

    let kwargs_assembly = VllmAssembly {
        mm_hash_salt: Some(Cow::Borrowed("kwargs-min-pixels-65536")),
        ..base_assembly
    };
    let kwargs = assemble_vllm_batches_with(
        MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap(),
        &kwargs_assembly,
    )
    .expect("kwargs vllm assembly");

    assert_eq!(plain.mm_hashes, ["hash-a"]);
    assert_ne!(fallback.mm_hashes, plain.mm_hashes);
    assert_ne!(kwargs.mm_hashes, plain.mm_hashes);
    assert_ne!(kwargs.mm_hashes, fallback.mm_hashes);
}

#[test]
fn a_single_whole_item_moves_its_encoder_input_into_the_same_payload() {
    use crate::routers::grpc::proto_wrapper::TokenSpeedTensorStorage;

    let borrowed = assemble_tokenspeed(&single_image_intermediate(), None, false).unwrap();
    let mut taken = single_image_intermediate();
    assert!(take_whole_encoder_input(&mut taken).is_some());
    assert_eq!(taken.preprocessed.encoder_input.view().len(), 0);

    let options = vec![tokenspeed_assembly_options(Modality::Image, None, false)];
    let owned =
        assemble_tokenspeed_batches_owned(vec![single_image_intermediate()], options).unwrap();
    assert_eq!(owned.items.len(), 1);
    let (a, b) = (
        &borrowed.items[0].encoder_input,
        &owned.items[0].encoder_input,
    );
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.dtype, b.dtype);
    match (&a.storage, &b.storage) {
        (TokenSpeedTensorStorage::Inline(x), TokenSpeedTensorStorage::Inline(y)) => {
            assert_eq!(x, y);
            assert_eq!(x.len(), 16);
        }
        other => panic!("inline payloads expected, got {other:?}"),
    }
    assert_eq!(
        owned.items[0].mm_placeholders,
        borrowed.items[0].mm_placeholders
    );
    assert_eq!(owned.items[0].content_hash, borrowed.items[0].content_hash);
}

fn single_image_wire_intermediate() -> PrecomputedMultimodalIntermediate {
    use llm_multimodal::PixelNorm;
    let mut intermediate = single_image_intermediate();
    let bytes: Vec<u8> = [
        0x3f80u16, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100,
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    intermediate.preprocessed.encoder_input = EncoderInput::wire(
        bytes,
        EncoderDtype::BFloat16,
        vec![4, 2],
        PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 512,
        },
    )
    .expect("a wire of the shape's length");
    intermediate
}

#[test]
fn a_single_whole_wire_item_moves_its_own_bytes_into_the_payload() {
    use crate::routers::grpc::proto_wrapper::TokenSpeedTensorStorage;

    let wire_bytes = match &single_image_wire_intermediate().preprocessed.encoder_input {
        EncoderInput::Wire { bytes, .. } => bytes.clone(),
        other => panic!("a wire input expected, got {other:?}"),
    };
    let borrowed = assemble_tokenspeed(&single_image_wire_intermediate(), None, false).unwrap();
    let options = vec![tokenspeed_assembly_options(Modality::Image, None, false)];
    let owned =
        assemble_tokenspeed_batches_owned(vec![single_image_wire_intermediate()], options).unwrap();
    let (a, b) = (
        &borrowed.items[0].encoder_input,
        &owned.items[0].encoder_input,
    );
    assert_eq!(a.shape, vec![4, 2]);
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.dtype, "bfloat16");
    assert_eq!(a.dtype, b.dtype);
    match (&a.storage, &b.storage) {
        (TokenSpeedTensorStorage::Inline(x), TokenSpeedTensorStorage::Inline(y)) => {
            assert_eq!(
                x.as_slice(),
                wire_bytes.as_slice(),
                "the view-written item carries the wire's bytes"
            );
            assert_eq!(
                y.as_slice(),
                wire_bytes.as_slice(),
                "the moved item carries the wire's bytes"
            );
        }
        other => panic!("inline payloads expected, got {other:?}"),
    }
}

#[test]
fn the_items_of_a_wire_batch_view_its_allocation() {
    use crate::routers::grpc::proto_wrapper::TokenSpeedTensorStorage;

    fn inline(item: &TokenSpeedMultimodalItem) -> &[u8] {
        match &item.encoder_input.storage {
            TokenSpeedTensorStorage::Inline(bytes) => bytes.as_slice(),
            other => panic!("an inline payload expected, got {other:?}"),
        }
    }
    let wire = |shape: [usize; 2]| {
        let mut input = single_image_wire_intermediate().preprocessed.encoder_input;
        if let EncoderInput::Wire { shape: own, .. } = &mut input {
            *own = shape.to_vec();
        }
        input
    };
    let offsets = |input: EncoderInput, batched: bool, shm_enabled: bool| {
        let mut two = two_image_intermediate();
        two.preprocessed.encoder_input = input;
        if batched {
            two.field_layouts.encoder_input = FieldLayout::Batched;
        }
        let start = match two.preprocessed.encoder_input.view() {
            EncoderInputView::Wire { bytes, .. } => bytes.as_ptr(),
            _ => panic!("a wire input expected"),
        };
        let options = || {
            vec![TokenSpeedAssemblyOptions {
                shm_enabled,
                shm_min_bytes: usize::MAX,
                encoder_input_dtype: "bfloat16".into(),
                skip_pixel_values: false,
            }]
        };
        let written = assemble_tokenspeed_batches(std::slice::from_ref(&two), options()).unwrap();
        let owned = assemble_tokenspeed_batches_owned(vec![two], options()).unwrap();
        owned
            .items
            .iter()
            .zip(&written.items)
            .map(|(item, written)| {
                assert_eq!(item.encoder_input.shape, written.encoder_input.shape);
                assert_eq!(inline(item), inline(written));
                (0..16).find(|&offset| start.wrapping_add(offset) == inline(item).as_ptr())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(offsets(wire([4, 2]), false, false), [Some(0), Some(8)]);
    assert_eq!(offsets(wire([2, 4]), true, false), [Some(0), Some(8)]);
    let mut whole = wire([4, 2]);
    assert!(whole.share_wire(usize::MAX));
    assert_eq!(offsets(whole, false, false), [Some(0), Some(8)]);
    assert_eq!(offsets(wire([4, 2]), true, false), [None, None]);
    assert_eq!(offsets(wire([4, 2]), false, true), [None, None]);
    let mut twice = wire([8, 2]);
    if let EncoderInput::Wire { bytes, .. } = &mut twice {
        bytes.extend_from_within(..);
    }
    assert!(twice.share_wire(usize::MAX));
    let part = twice.split_axis0(&[4, 4]).unwrap().swap_remove(0);
    assert_eq!(offsets(part, false, false), [None, None]);
}

#[test]
fn a_batch_of_two_items_keeps_its_encoder_input() {
    let mut two = two_image_intermediate();
    assert!(take_whole_encoder_input(&mut two).is_none());
    assert_eq!(two.preprocessed.encoder_input.view().len(), 8);
}

fn two_image_intermediate() -> PrecomputedMultimodalIntermediate {
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "patches_per_image".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![2, 2],
            shape: vec![2],
        },
    );
    model_specific.insert(
        "image_grid_thw".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![1, 2, 3, 4, 5, 6],
            shape: vec![2, 3],
        },
    );

    let preprocessed = PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(
            IxDyn(&[4, 2]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap()
        .into(),
        feature_token_counts: vec![2, 2],
        item_sizes: vec![(1, 1), (1, 1)],
        model_specific,
    };

    let images = vec![inline_image(b"a", "hash-a"), inline_image(b"b", "hash-b")];

    PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Images(images),
        bindings: two_item_bindings([10, 20]),
        placeholder_token_id: Some(151655),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_image"),
            HashMap::from([
                ("patches_per_image".to_string(), FieldLayout::Batched),
                ("image_grid_thw".to_string(), FieldLayout::Batched),
            ]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    }
}

#[test]
fn assemble_tokenspeed_splits_image_items() {
    let intermediate = two_image_intermediate();
    let assembled = assemble_tokenspeed(&intermediate, None, false).unwrap();
    assert_eq!(assembled.items.len(), 2);

    let first = &assembled.items[0];
    assert_eq!(first.modality, TokenSpeedModality::Image);
    assert_eq!(first.encoder_input.shape, vec![2, 2]);
    assert_eq!(first.encoder_input.nbytes(), 4 * size_of::<u16>());
    assert_eq!(first.mm_placeholders, vec![(10, 2)]);
    assert_eq!(
        first.content_hash,
        hash_hex_strings(std::iter::once("hash-a"))
    );
    assert_eq!(
        first.model_specific_tensors["image_grid_thw"].shape,
        vec![1, 3]
    );
    assert_eq!(
        first.model_specific_tensors["patches_per_image"].shape,
        vec![1]
    );

    let second = &assembled.items[1];
    assert_eq!(second.encoder_input.shape, vec![2, 2]);
    assert_eq!(second.mm_placeholders, vec![(20, 2)]);
    assert_eq!(
        second.content_hash,
        hash_hex_strings(std::iter::once("hash-b"))
    );
    assert_eq!(
        second.model_specific_tensors["image_grid_thw"].shape,
        vec![1, 3]
    );
}

fn one_image_intermediate(
    structural_length: usize,
    patches: Vec<PlaceholderRange>,
) -> PrecomputedMultimodalIntermediate {
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "patches_per_image".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![2],
            shape: vec![1],
        },
    );

    PrecomputedMultimodalIntermediate {
        preprocessed: PreprocessedEncoderInputs {
            encoder_input: ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 2.0, 3.0, 4.0])
                .unwrap()
                .into(),
            feature_token_counts: vec![2],
            item_sizes: vec![(1, 1)],
            model_specific,
        },
        media: MediaBatch::Images(vec![inline_image(b"a", "hash-a")]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 10,
                length: structural_length,
            },
            patches,
        }],
        placeholder_token_id: Some(151655),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_image"),
            HashMap::from([("patches_per_image".to_string(), FieldLayout::Batched)]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    }
}

#[test]
fn a_patchless_item_is_rejected_when_its_range_misses_the_features() {
    let good = one_image_intermediate(2, vec![]);
    let assembled = assemble_tokenspeed(&good, None, false).unwrap();
    assert_eq!(assembled.items[0].mm_placeholders, vec![(10, 2)]);

    let bad = one_image_intermediate(3, vec![]);
    let error = assemble_tokenspeed(&bad, None, false)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("3 prompt positions for 2 encoder features"),
        "{error}"
    );
}

#[test]
fn a_patched_item_may_span_a_wider_structural_range() {
    let intermediate = one_image_intermediate(
        5,
        vec![PlaceholderRange {
            offset: 11,
            length: 2,
        }],
    );
    let assembled = assemble_tokenspeed(&intermediate, None, false).unwrap();
    assert_eq!(assembled.items[0].mm_placeholders, vec![(11, 2)]);
}

fn one_image_in_a_structural_layout(features: usize) -> PrecomputedMultimodalIntermediate {
    let mut offset = 10;
    let mut patches = Vec::new();
    for crop in 0..4 {
        patches.push(PlaceholderRange {
            offset: offset + 1,
            length: 81,
        });
        offset += 83 + usize::from(crop == 1);
    }
    patches.push(PlaceholderRange {
        offset: offset + 1,
        length: 169,
    });
    let mut intermediate = one_image_intermediate(504, patches);
    intermediate.preprocessed.feature_token_counts = vec![features];
    intermediate
}

#[test]
fn a_layouts_structural_tokens_are_not_reserved_positions() {
    let fits = one_image_in_a_structural_layout(493);
    assert!(validate_precomputed_batch(&fits).is_ok());
    assert_eq!(
        placeholders_for_bindings(&fits.bindings, false).unwrap(),
        vec![(10, 504)]
    );
    let runs = placeholders_for_bindings(&fits.bindings, true).unwrap();
    assert_eq!(runs.len(), 5);
    assert_eq!(
        runs.iter()
            .map(|&(_, length)| length as usize)
            .sum::<usize>(),
        493
    );

    let error = validate_precomputed_batch(&one_image_in_a_structural_layout(504))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reserves 493 prompt positions for 504 encoder features"),
        "{error}"
    );
}

#[test]
fn assemble_tokenspeed_v41_layouts_stay_inline_when_shm_disabled() {
    use crate::routers::grpc::proto_wrapper::TokenSpeedTensorStorage;

    // The ZMQ arm assembles with SHM off and must keep all payloads inline, even with
    // shm_min_bytes=0.
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "patches_per_image".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![2, 2],
            shape: vec![2],
        },
    );
    model_specific.insert(
        "types_per_image".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![3, 3],
            shape: vec![2],
        },
    );
    model_specific.insert(
        "vit_grid".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![1, 2, 3, 4, 5, 6],
            shape: vec![2, 3],
        },
    );
    model_specific.insert(
        "llm_grid".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![6, 5, 4, 3, 2, 1],
            shape: vec![2, 3],
        },
    );
    model_specific.insert(
        "types".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![0, 1, 0, 1, 0, 1],
            shape: vec![6],
        },
    );

    let preprocessed = PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(IxDyn(&[4, 2]), vec![1.0; 8])
            .unwrap()
            .into(),
        feature_token_counts: vec![2, 2],
        item_sizes: vec![(1, 1), (1, 1)],
        model_specific,
    };

    let images = vec![inline_image(b"a", "hash-a"), inline_image(b"b", "hash-b")];

    let intermediate = PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Images(images),
        bindings: two_item_bindings([10, 20]),
        placeholder_token_id: Some(129264),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_image"),
            HashMap::from([
                ("vit_grid".to_string(), FieldLayout::Batched),
                ("llm_grid".to_string(), FieldLayout::Batched),
                ("types".to_string(), FieldLayout::flat("types_per_image")),
                ("patches_per_image".to_string(), FieldLayout::Batched),
                ("types_per_image".to_string(), FieldLayout::Batched),
            ]),
        ),
        keep_on_cpu_keys: vec![
            "vit_grid".to_string(),
            "llm_grid".to_string(),
            "types".to_string(),
        ],
        encoder_input_key: Some("patches".to_string()),
        video_timestamps: None,
    };

    let assembled = assemble_tokenspeed_with_options(
        &intermediate,
        TokenSpeedAssemblyOptions {
            shm_enabled: false,
            shm_min_bytes: 0,
            encoder_input_dtype: "bfloat16".into(),
            skip_pixel_values: false,
        },
        Vec::new(),
    )
    .unwrap();

    assert_eq!(assembled.items.len(), 2);
    assert!(!assembled.shm_enabled);
    for item in &assembled.items {
        assert_eq!(item.encoder_input.shape, vec![2, 2]);
        assert!(matches!(
            item.encoder_input.storage,
            TokenSpeedTensorStorage::Inline(_)
        ));
        assert_eq!(item.model_specific_tensors["vit_grid"].shape, vec![1, 3]);
        assert_eq!(item.model_specific_tensors["llm_grid"].shape, vec![1, 3]);
        assert_eq!(item.model_specific_tensors["types"].shape, vec![3]);
        // Grid/type metadata must keep the exact integer wire dtype of
        // `model_specific_to_tensor_bytes`; casting to the encoder dtype would corrupt the values.
        for key in ["vit_grid", "llm_grid", "types"] {
            assert_eq!(item.model_specific_tensors[key].dtype, "uint32", "{key}");
        }
    }
}

#[test]
fn a_qwen3_vl_video_batch_assembles_with_its_own_sizes_key() {
    use llm_multimodal::{
        vision::Qwen3VLProcessor, ModelMetadata, ModelRegistry, PreProcessorConfig, Tokenizer,
        VideoClipOptions, VideoSource, VisionPreProcessor,
    };

    struct NoTokenizer;
    impl Tokenizer for NoTokenizer {
        fn token_to_id(&self, _token: &str) -> Option<u32> {
            None
        }
        fn id_to_token(&self, _id: u32) -> Option<String> {
            None
        }
        fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
            None
        }
    }

    let model_config = serde_json::json!({
        "model_type": "qwen3_vl",
        "image_token_id": 151655,
        "video_token_id": 151656,
    });
    let registry = ModelRegistry::new();
    let spec = registry
        .lookup(&ModelMetadata {
            model_id: "qwen3-vl",
            tokenizer: &NoTokenizer,
            config: &model_config,
        })
        .expect("the family's spec");

    let config = PreProcessorConfig::from_json(
        r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "size": {"shortest_edge": 4096, "longest_edge": 25165824}}"#,
    )
    .expect("preprocessor config");
    let processor = Qwen3VLProcessor::from_preprocessor_config(&config);
    let frames: Vec<image::DynamicImage> = (0..4u8)
        .map(|t| {
            image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(64, 64, |x, y| {
                image::Rgb([x as u8 * 4, y as u8 * 4, t * 60])
            }))
        })
        .collect();
    let preprocessed = processor
        .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
        .expect("video preprocess");
    let rows = preprocessed.encoder_input.shape()[0];
    let features = preprocessed.encoder_input.shape()[1];
    let tokens = preprocessed.feature_token_counts[0];
    assert_eq!(
        (rows, tokens),
        (32, 8),
        "4 frames of 64x64: 2 x 4 x 4 patches, merged 2x2"
    );

    let intermediate = PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Videos(vec![Arc::new(VideoClip::new(
            frames,
            bytes::Bytes::from_static(b"clip"),
            VideoSource::InlineBytes,
            "video-hash".to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 10,
                length: tokens,
            },
            patches: vec![],
        }],
        placeholder_token_id: Some(151656),
        field_layouts: spec.encoder_field_layouts_for(Modality::Video),
        keep_on_cpu_keys: spec.keep_on_cpu_keys_for(Modality::Video),
        encoder_input_key: spec.encoder_input_key_for(Modality::Video),
        video_timestamps: None,
    };

    validate_precomputed_batch(&intermediate)
        .expect("a video batch validates against the spec's video layout");
    let assembled = assemble_vllm(
        intermediate,
        &VllmAssembly {
            encoder_dtype: "bfloat16".into(),
            device_normalizes: false,
            shm_enabled: false,
            shm_min_bytes: 0,
            mm_hash_salt: None,
        },
    )
    .expect("vLLM assembly of a video batch");

    assert_eq!(assembled.modality, common::Modality::Video);
    assert_eq!(
        assembled.flat_keys,
        HashMap::from([("pixel_values".to_string(), "patches_per_video".to_string())])
    );
    for key in [
        "video_grid_thw",
        "patches_per_video",
        "video_second_per_grid",
    ] {
        assert!(
            assembled.batched_keys.iter().any(|k| k == key),
            "{key} is batched"
        );
        assert!(
            assembled.model_specific_tensors.contains_key(key),
            "{key} is sent"
        );
    }
    assert!(
        !assembled
            .batched_keys
            .iter()
            .any(|k| k.starts_with("image_")),
        "no image tensor is announced for a video batch: {:?}",
        assembled.batched_keys
    );
    assert_eq!(
        assembled.pixel_values_shape,
        vec![rows as u32, features as u32]
    );
    assert_eq!(assembled.mm_placeholders, vec![(10, tokens as u32)]);
}

#[test]
fn assemble_tokenspeed_splits_video_items() {
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "patches_per_video".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![2, 2],
            shape: vec![2],
        },
    );
    model_specific.insert(
        "video_grid_thw".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![1, 2, 3, 4, 5, 6],
            shape: vec![2, 3],
        },
    );

    let preprocessed = PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(
            IxDyn(&[4, 2]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap()
        .into(),
        feature_token_counts: vec![2, 2],
        item_sizes: vec![(1, 1), (1, 1)],
        model_specific,
    };

    let videos = vec![
        Arc::new(VideoClip::new(
            vec![image::DynamicImage::new_rgb8(1, 1)],
            bytes::Bytes::from_static(b"a"),
            llm_multimodal::VideoSource::InlineBytes,
            "video-hash-a".to_string(),
        )),
        Arc::new(VideoClip::new(
            vec![image::DynamicImage::new_rgb8(1, 1)],
            bytes::Bytes::from_static(b"b"),
            llm_multimodal::VideoSource::InlineBytes,
            "video-hash-b".to_string(),
        )),
    ];

    let intermediate = PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Videos(videos),
        bindings: two_item_bindings([30, 40]),
        placeholder_token_id: Some(151656),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_video"),
            HashMap::from([
                ("patches_per_video".to_string(), FieldLayout::Batched),
                ("video_grid_thw".to_string(), FieldLayout::Batched),
            ]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    };

    let assembled = assemble_tokenspeed(&intermediate, None, false).unwrap();
    assert_eq!(assembled.items.len(), 2);

    let first = &assembled.items[0];
    assert_eq!(first.modality, TokenSpeedModality::Video);
    assert_eq!(first.encoder_input.shape, vec![2, 2]);
    assert_eq!(first.encoder_input.nbytes(), 4 * size_of::<u16>());
    assert_eq!(first.mm_placeholders, vec![(30, 2)]);
    assert_eq!(
        first.content_hash,
        hash_hex_strings(std::iter::once("video-hash-a"))
    );
    assert_eq!(
        first.model_specific_tensors["video_grid_thw"].shape,
        vec![1, 3]
    );
    assert_eq!(
        first.model_specific_tensors["patches_per_video"].shape,
        vec![1]
    );

    let second = &assembled.items[1];
    assert_eq!(second.encoder_input.shape, vec![2, 2]);
    assert_eq!(second.mm_placeholders, vec![(40, 2)]);
    assert_eq!(
        second.content_hash,
        hash_hex_strings(std::iter::once("video-hash-b"))
    );
    assert_eq!(
        second.model_specific_tensors["video_grid_thw"].shape,
        vec![1, 3]
    );
}

fn one_video_intermediate(
    item_size: u32,
    prompt_positions: usize,
) -> PrecomputedMultimodalIntermediate {
    let model_specific = HashMap::from([(
        "patches_per_video".to_string(),
        ModelSpecificValue::UintTensor {
            data: vec![item_size],
            shape: vec![1],
        },
    )]);

    PrecomputedMultimodalIntermediate {
        preprocessed: PreprocessedEncoderInputs {
            encoder_input: ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 2.0, 3.0, 4.0])
                .unwrap()
                .into(),
            feature_token_counts: vec![2],
            item_sizes: vec![(1, 1)],
            model_specific,
        },
        media: MediaBatch::Videos(vec![Arc::new(VideoClip::new(
            vec![image::DynamicImage::new_rgb8(1, 1)],
            bytes::Bytes::from_static(b"a"),
            llm_multimodal::VideoSource::InlineBytes,
            "video-hash-a".to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 30,
                length: prompt_positions,
            },
            patches: vec![PlaceholderRange {
                offset: 30,
                length: prompt_positions,
            }],
        }],
        placeholder_token_id: Some(151656),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_video"),
            HashMap::from([("patches_per_video".to_string(), FieldLayout::Batched)]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    }
}

#[test]
fn a_prompt_that_reserves_more_room_than_the_media_fills_is_refused() {
    assert!(validate_precomputed_batch(&one_video_intermediate(2, 2)).is_ok());

    let error = validate_precomputed_batch(&one_video_intermediate(2, 3))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reserves 3 prompt positions for 2"),
        "{error}"
    );
}

fn intermediate_with_features(
    features: usize,
    prompt_positions: usize,
) -> PrecomputedMultimodalIntermediate {
    let mut intermediate = one_video_intermediate(2, prompt_positions);
    intermediate.preprocessed.feature_token_counts = vec![features];
    intermediate
}

#[test]
fn a_prompt_that_packs_several_features_into_each_position_is_sent() {
    for (features, reserved) in [(576, 144), (288, 144), (2, 2)] {
        assert!(
            validate_precomputed_batch(&intermediate_with_features(features, reserved)).is_ok(),
            "{reserved} positions for {features} features"
        );
    }

    let error = validate_precomputed_batch(&intermediate_with_features(500, 144))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reserves 144 prompt positions for 500"),
        "{error}"
    );
}

#[test]
fn media_the_engine_would_not_read_in_full_is_refused() {
    let error = validate_precomputed_batch(&one_video_intermediate(1, 2))
        .unwrap_err()
        .to_string();
    assert!(error.contains("cover 1 of 2 encoder rows"), "{error}");
}

#[test]
fn nemotron_audio_reaches_vllm_with_native_lengths_and_prompt_bindings() {
    use llm_multimodal::{ModelMetadata, ModelRegistry, PreProcessorConfig, Tokenizer};

    struct AudioTokenizer;
    impl Tokenizer for AudioTokenizer {
        fn token_to_id(&self, token: &str) -> Option<u32> {
            (token == "<|audio|>").then_some(131072)
        }
        fn id_to_token(&self, _id: u32) -> Option<String> {
            None
        }
        fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
            None
        }
    }

    let config = serde_json::json!({
        "model_type": "nemotron3_5_transcribe",
        "audio_config": {
            "preprocessor": {"sample_rate": 16000, "hop_length": 160, "n_fft": 512},
            "asr_encoder": {"subsampling_factor": 8}
        }
    });
    let registry = ModelRegistry::new();
    let metadata = ModelMetadata {
        model_id: "nemotron-transcribe",
        tokenizer: &AudioTokenizer,
        config: &config,
    };
    let spec = registry.lookup(&metadata).unwrap();
    let processor = spec
        .audio_processor(&config, &PreProcessorConfig::default())
        .unwrap()
        .unwrap();
    let audios: Vec<_> = [(1, "short"), (1440, "long")]
        .into_iter()
        .map(|(length, hash)| {
            Arc::new(AudioClip::new(
                bytes::Bytes::new(),
                DecodedAudio {
                    samples: vec![0.25; length],
                    sample_rate: 16000,
                },
                AudioSource::InlineBytes,
                hash.to_string(),
            ))
        })
        .collect();

    for device_normalizes in [false, true] {
        let preprocessed = processor.preprocess(&audios).unwrap();
        let bindings = preprocessed
            .feature_token_counts
            .iter()
            .enumerate()
            .map(|(item, &length)| PromptBinding {
                item_index: item,
                prompt_ordinal: item,
                structural: PlaceholderRange {
                    offset: 10 + item,
                    length,
                },
                patches: vec![],
            })
            .collect();
        let intermediate = PrecomputedMultimodalIntermediate {
            preprocessed,
            media: MediaBatch::Audios(audios.clone()),
            bindings,
            placeholder_token_id: Some(
                spec.placeholder_token_id(&metadata)
                    .unwrap()
                    .try_into()
                    .unwrap(),
            ),
            field_layouts: spec.encoder_field_layouts_for(Modality::Audio),
            keep_on_cpu_keys: spec.keep_on_cpu_keys_for(Modality::Audio),
            encoder_input_key: spec.encoder_input_key_for(Modality::Audio),
            video_timestamps: None,
        };
        validate_precomputed_batch(&intermediate).unwrap();
        let assembled = assemble_vllm(
            intermediate,
            &VllmAssembly {
                encoder_dtype: "bfloat16".into(),
                device_normalizes,
                shm_enabled: false,
                shm_min_bytes: 0,
                mm_hash_salt: None,
            },
        )
        .unwrap();
        assert_eq!(assembled.modality, common::Modality::Audio);
        assert_eq!(assembled.encoder_input_key.as_deref(), Some("audio_signal"));
        assert_eq!(assembled.pixel_values_shape, [2, 1440]);
        assert_eq!(assembled.pixel_values_dtype, "bfloat16");
        assert_eq!(assembled.pixel_values.len(), 2 * 1440 * size_of::<u16>());
        assert_eq!(assembled.mm_hashes, ["short", "long"]);
        assert_eq!(assembled.mm_placeholders, [(10, 1), (11, 2)]);
        assert_eq!(assembled.im_token_id, Some(131072));
        assert_eq!(assembled.keep_on_cpu_keys, ["audio_signal_length"]);
        assert!(assembled
            .batched_keys
            .iter()
            .any(|key| key == "audio_signal"));
        assert!(assembled
            .batched_keys
            .iter()
            .any(|key| key == "audio_signal_length"));
        let lengths = &assembled.model_specific_tensors["audio_signal_length"];
        assert_eq!(lengths.dtype, "int64");
        assert_eq!(lengths.shape, [2]);
        assert_eq!(
            lengths.data,
            [160i64.to_le_bytes(), 1440i64.to_le_bytes()].concat()
        );
    }
}

#[test]
fn assemble_tokenspeed_splits_audio_items_as_bfloat16_by_default() {
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "row_lengths".to_string(),
        ModelSpecificValue::IntTensor {
            data: vec![2, 2],
            shape: vec![2],
        },
    );

    let preprocessed = PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(
            IxDyn(&[4, 2]),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        )
        .unwrap()
        .into(),
        feature_token_counts: vec![2, 2],
        item_sizes: vec![(2, 2), (2, 2)],
        model_specific,
    };

    let audios = vec![
        Arc::new(AudioClip::new(
            bytes::Bytes::from_static(b"a"),
            DecodedAudio {
                samples: Vec::new(),
                sample_rate: 16_000,
            },
            AudioSource::InlineBytes,
            "audio-hash-a".to_string(),
        )),
        Arc::new(AudioClip::new(
            bytes::Bytes::from_static(b"b"),
            DecodedAudio {
                samples: Vec::new(),
                sample_rate: 16_000,
            },
            AudioSource::InlineBytes,
            "audio-hash-b".to_string(),
        )),
    ];

    let intermediate = PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Audios(audios),
        bindings: two_item_bindings([30, 40]),
        placeholder_token_id: Some(42),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("row_lengths"),
            HashMap::from([("row_lengths".to_string(), FieldLayout::Batched)]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    };

    let assembled = assemble_tokenspeed(&intermediate, None, false).unwrap();
    assert_eq!(assembled.items.len(), 2);

    let first = &assembled.items[0];
    assert_eq!(first.modality, TokenSpeedModality::Audio);
    assert_eq!(first.encoder_input.dtype, "bfloat16");
    assert_eq!(first.encoder_input.shape, vec![2, 2]);
    assert_eq!(first.encoder_input.nbytes(), 4 * size_of::<u16>());
    assert_eq!(first.mm_placeholders, vec![(30, 2)]);
    assert_eq!(
        first.content_hash,
        hash_hex_strings(std::iter::once("audio-hash-a"))
    );
    assert_eq!(first.model_specific_tensors["row_lengths"].shape, vec![1]);

    let second = &assembled.items[1];
    assert_eq!(second.encoder_input.dtype, "bfloat16");
    assert_eq!(second.encoder_input.shape, vec![2, 2]);
    assert_eq!(second.mm_placeholders, vec![(40, 2)]);
    assert_eq!(
        second.content_hash,
        hash_hex_strings(std::iter::once("audio-hash-b"))
    );
}

#[test]
fn tokenspeed_epd_items_and_hashes_follow_prompt_binding_order() {
    let one_item_inputs = || PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![1.0])
            .unwrap()
            .into(),
        feature_token_counts: vec![1],
        item_sizes: vec![(1, 1)],
        model_specific: HashMap::new(),
    };
    let image_batch = PrecomputedMultimodalIntermediate {
        preprocessed: one_item_inputs(),
        media: MediaBatch::Images(vec![inline_image(b"image", "image-hash")]),
        // Deliberately earlier by offset but later by explicit ordinal.
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 2,
            structural: PlaceholderRange {
                offset: 1,
                length: 1,
            },
            patches: vec![],
        }],
        placeholder_token_id: Some(10),
        field_layouts: EncoderFieldLayouts::default(),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    };
    let video_batch = PrecomputedMultimodalIntermediate {
        preprocessed: one_item_inputs(),
        media: MediaBatch::Videos(vec![Arc::new(VideoClip::new(
            vec![image::DynamicImage::new_rgb8(1, 1)],
            bytes::Bytes::from_static(b"video"),
            llm_multimodal::VideoSource::InlineBytes,
            "video-hash".to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 1,
            structural: PlaceholderRange {
                offset: 50,
                length: 1,
            },
            patches: vec![],
        }],
        placeholder_token_id: Some(30),
        field_layouts: EncoderFieldLayouts::default(),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    };
    let audio_batch = PrecomputedMultimodalIntermediate {
        preprocessed: one_item_inputs(),
        media: MediaBatch::Audios(vec![Arc::new(AudioClip::new(
            bytes::Bytes::from_static(b"audio"),
            DecodedAudio {
                samples: Vec::new(),
                sample_rate: 16_000,
            },
            AudioSource::InlineBytes,
            "audio-hash".to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 100,
                length: 1,
            },
            patches: vec![],
        }],
        placeholder_token_id: Some(20),
        field_layouts: EncoderFieldLayouts::default(),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    };
    let intermediate =
        MultimodalIntermediate::try_new(vec![image_batch, video_batch, audio_batch]).unwrap();
    let routing_hashes = encode_routing_hashes(&intermediate).unwrap();
    let assembled = assemble_tokenspeed_for_encode(&intermediate, None, false).unwrap();

    assert_eq!(assembled.items.len(), 3);
    assert_eq!(assembled.items[0].modality, TokenSpeedModality::Audio);
    assert_eq!(assembled.items[0].mm_placeholders, vec![(100, 1)]);
    assert_eq!(assembled.items[1].modality, TokenSpeedModality::Video);
    assert_eq!(assembled.items[1].mm_placeholders, vec![(50, 1)]);
    assert_eq!(assembled.items[2].modality, TokenSpeedModality::Image);
    assert_eq!(assembled.items[2].mm_placeholders, vec![(1, 1)]);
    assert_eq!(
        routing_hashes,
        assembled
            .items
            .iter()
            .map(|item| item.content_hash.clone())
            .collect::<Vec<_>>()
    );
}

#[test]
#[cfg(target_os = "linux")]
fn an_inline_encode_assembly_writes_no_shared_memory() {
    use openai_protocol::worker::{TransportMode, WorkerSpec};
    use smg_worker::identity::basic::Worker;

    use crate::routers::grpc::{
        backend_client::BasicWorkerBuilder,
        proto_wrapper::{mm_shm_dev_writable, TokenSpeedTensorStorage},
    };

    if !mm_shm_dev_writable() {
        return;
    }
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(WorkerSpec {
            multimodal_tensor_transport: Some(TransportMode::Shm),
            multimodal_shm_min_bytes: Some(0),
            ..WorkerSpec::new("grpc://encode:9000")
        })
        .build(),
    );
    let workers = WorkerSelection::Single {
        worker: worker.into(),
    };
    let intermediate = MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap();

    let inline = assemble_tokenspeed_for_encode(&intermediate, Some(&workers), true).unwrap();
    assert!(!inline.shm_enabled);
    assert!(matches!(
        inline.items[0].encoder_input.storage,
        TokenSpeedTensorStorage::Inline(_)
    ));

    let shared = assemble_tokenspeed_for_encode(&intermediate, Some(&workers), false).unwrap();
    assert!(matches!(
        shared.items[0].encoder_input.storage,
        TokenSpeedTensorStorage::Shm(_)
    ));
    cleanup_tokenspeed_items_encoder_shm(&shared.items, None);
}

#[test]
fn qwen_audio_batched_layout_slices_items_not_mel_bins() {
    let mut model_specific = HashMap::new();
    model_specific.insert(
        "feature_attention_mask".to_string(),
        ModelSpecificValue::int_2d(vec![1, 1, 1, 1, 1, 1, 0, 0], 2, 4),
    );
    model_specific.insert(
        "audio_feature_lengths".to_string(),
        ModelSpecificValue::int_1d(vec![4, 2]),
    );
    let preprocessed = PreprocessedEncoderInputs {
        encoder_input: ArrayD::from_shape_vec(
            IxDyn(&[2, 3, 4]),
            (0..24).map(|value| value as f32).collect(),
        )
        .unwrap()
        .into(),
        feature_token_counts: vec![1, 1],
        item_sizes: vec![(3, 4), (3, 2)],
        model_specific,
    };
    let layouts = EncoderFieldLayouts::new(
        FieldLayout::Batched,
        HashMap::from([
            ("feature_attention_mask".to_string(), FieldLayout::Batched),
            ("audio_feature_lengths".to_string(), FieldLayout::Batched),
        ]),
    );

    let second = encoder_input_for_item(
        &preprocessed,
        &layouts.encoder_input,
        1,
        &mut FlatItemSpans::default(),
    )
    .unwrap();
    assert_eq!(second.shape(), &[1, 3, 4]);
    assert_eq!(
        second.to_owned().flat_f32().into_owned(),
        (12..24).map(|v| v as f32).collect::<Vec<_>>()
    );

    let extras = serialize_model_specific_for_item(
        &preprocessed.model_specific,
        &layouts.model_specific,
        1,
        &mut FlatItemSpans::default(),
    )
    .unwrap();
    assert_eq!(extras["feature_attention_mask"].shape, vec![1, 4]);
    assert_eq!(extras["audio_feature_lengths"].shape, vec![1]);
}

#[test]
fn a_value_with_no_layout_reaches_every_item_whole() {
    let model_specific = HashMap::from([
        (
            "item_rows".to_string(),
            ModelSpecificValue::int_2d(vec![1, 2, 3, 4], 2, 2),
        ),
        (
            "shared_counts".to_string(),
            ModelSpecificValue::IntVec(vec![7, 9]),
        ),
    ]);
    let layouts = HashMap::from([("item_rows".to_string(), FieldLayout::Batched)]);
    let le_bytes =
        |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut flat_spans = FlatItemSpans::default();

    for item_index in 0..2 {
        let extras = serialize_model_specific_for_item(
            &model_specific,
            &layouts,
            item_index,
            &mut flat_spans,
        )
        .unwrap();
        let shared = &extras["shared_counts"];
        assert_eq!(shared.data, le_bytes(&[7, 9]));
        assert_eq!(shared.shape, vec![2]);
        assert_eq!(shared.dtype, "int64");
        let row = &extras["item_rows"];
        let first = 1 + 2 * item_index as i64;
        assert_eq!(row.data, le_bytes(&[first, first + 1]));
        assert_eq!(row.shape, vec![1, 2]);
    }
}

fn flat_sizes(sizes: Vec<i64>) -> HashMap<String, ModelSpecificValue> {
    HashMap::from([("sizes".to_string(), ModelSpecificValue::int_1d(sizes))])
}

#[test]
fn flat_spans_do_not_depend_on_the_order_of_the_asks() {
    let model_specific = flat_sizes(vec![3, 0, 5, 2]);
    let mut flat_spans = FlatItemSpans::default();
    let mut span = |item_index| flat_spans.span(&model_specific, "sizes", item_index);

    assert_eq!(span(2).unwrap(), (3, 5));
    assert_eq!(span(0).unwrap(), (0, 3));
    assert_eq!(span(3).unwrap(), (8, 2));
    assert_eq!(span(1).unwrap(), (3, 0));
    assert_eq!(
        span(4).unwrap_err().to_string(),
        "missing flat size for item 4"
    );
}

#[test]
fn flat_spans_refuse_a_bad_size_list_at_every_ask() {
    let missing = HashMap::new();
    let mut flat_spans = FlatItemSpans::default();
    for item_index in 0..2 {
        assert_eq!(
            flat_spans
                .span(&missing, "sizes", item_index)
                .unwrap_err()
                .to_string(),
            "missing flat sizes tensor sizes"
        );
    }

    let negative = flat_sizes(vec![2, -1]);
    assert_eq!(
        FlatItemSpans::default()
            .span(&negative, "sizes", 0)
            .unwrap_err()
            .to_string(),
        "invalid flat sizes tensor sizes"
    );
}

#[test]
fn flat_row_totals_refuse_only_the_items_behind_an_overflow() {
    let totals = FlatRowTotals::new(vec![usize::MAX - 1, 1, 7, 1]);

    assert_eq!(totals.span(0).unwrap(), (0, usize::MAX - 1));
    assert_eq!(totals.span(1).unwrap(), (usize::MAX - 1, 1));
    assert_eq!(totals.span(2).unwrap(), (usize::MAX, 7));
    assert_eq!(
        totals.span(3).unwrap_err().to_string(),
        "flat size offset overflow"
    );
    assert_eq!(
        totals.span(4).unwrap_err().to_string(),
        "missing flat size for item 4"
    );
}

#[test]
fn an_item_encodes_its_rows_as_a_copy_of_them_would() {
    use super::super::serialize::model_specific_to_tensor_bytes;

    let model_specific = HashMap::from([
        (
            "grid".to_string(),
            ModelSpecificValue::int_2d(vec![1, 2, 3, 4, 5, 6], 2, 3),
        ),
        (
            "pos".to_string(),
            ModelSpecificValue::Tensor {
                data: (0..16).map(|v| v as f32).collect(),
                shape: vec![2, 4, 2],
            },
        ),
        (
            "ids".to_string(),
            ModelSpecificValue::UintTensor {
                data: vec![8, 9],
                shape: vec![2],
            },
        ),
        ("ints".to_string(), ModelSpecificValue::IntVec(vec![10, 11])),
        (
            "uints".to_string(),
            ModelSpecificValue::UintVec(vec![12, 13]),
        ),
        (
            "floats".to_string(),
            ModelSpecificValue::FloatVec(vec![1.5, 2.5]),
        ),
        (
            "pairs".to_string(),
            ModelSpecificValue::TupleVec(vec![(1, 2), (3, 4)]),
        ),
        ("count".to_string(), ModelSpecificValue::Int(5)),
        ("sizes".to_string(), ModelSpecificValue::int_1d(vec![3, 1])),
        (
            "flat".to_string(),
            ModelSpecificValue::IntTensor {
                data: (0..8).collect(),
                shape: vec![4, 2],
            },
        ),
        (
            "shared".to_string(),
            ModelSpecificValue::IntVec(vec![7, 8, 9]),
        ),
    ]);
    let mut layouts: HashMap<String, FieldLayout> = model_specific
        .keys()
        .map(|key| (key.clone(), FieldLayout::Batched))
        .collect();
    layouts.insert(
        "flat".to_string(),
        FieldLayout::Flat {
            sizes_key: "sizes".to_string(),
        },
    );
    layouts.remove("shared");
    let mut flat_spans = FlatItemSpans::default();
    for (item_index, (start, len)) in [(0, 3), (3, 1)].into_iter().enumerate() {
        let item = serialize_model_specific_for_item(
            &model_specific,
            &layouts,
            item_index,
            &mut flat_spans,
        )
        .unwrap();
        let mut copied = HashMap::new();
        for (key, value) in &model_specific {
            let rows = match layouts.get(key) {
                Some(FieldLayout::Batched) => value.slice_first_dim(item_index, 1).unwrap(),
                Some(FieldLayout::Flat { .. }) => value.slice_first_dim(start, len).unwrap(),
                None => value.clone(),
            };
            if let Some(tensor) = model_specific_to_tensor_bytes(&rows) {
                copied.insert(key.clone(), tensor);
            }
        }
        let mut keys: Vec<&String> = item.keys().collect();
        keys.sort();
        let mut want: Vec<&String> = copied.keys().collect();
        want.sort();
        assert_eq!(keys, want, "item {item_index}");
        assert!(!item.contains_key("pairs") && !item.contains_key("count"));
        for key in keys {
            let (got, want) = (&item[key], &copied[key]);
            assert_eq!(
                (&got.data, &got.shape, &got.dtype),
                (&want.data, &want.shape, &want.dtype),
                "item {item_index} key {key}"
            );
        }
    }
    let grid = HashMap::from([("grid".to_string(), model_specific["grid"].clone())]);
    let err = serialize_model_specific_for_item(&grid, &layouts, 2, &mut FlatItemSpans::default())
        .unwrap_err();
    assert_eq!(
        format!("{err:#}"),
        "failed to slice model_specific tensor grid: tensor first-dimension slice 2..3 exceeds 2"
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn an_item_reads_its_rows_in_place() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let model_specific = HashMap::from([(
        "positions".to_string(),
        ModelSpecificValue::IntTensor {
            data: vec![7; 2 * 2520 * 2],
            shape: vec![2, 2520, 2],
        },
    )]);
    let layouts = HashMap::from([("positions".to_string(), FieldLayout::Batched)]);
    let mut handed = 0;
    let asked = bytes_allocated_during(|| {
        let item = serialize_model_specific_for_item(
            &model_specific,
            &layouts,
            1,
            &mut FlatItemSpans::default(),
        )
        .unwrap();
        handed = item["positions"].data.len() as u64;
    });
    assert_eq!(handed, 2520 * 2 * 8);
    assert!(
        asked < handed + handed / 2,
        "one item asked {asked} bytes to hand back {handed}"
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn flat_items_read_their_size_list_once_a_batch() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let bytes_for = |items: usize| {
        let model_specific = HashMap::from([
            (
                "sizes".to_string(),
                ModelSpecificValue::int_1d(vec![4; items]),
            ),
            (
                "flat".to_string(),
                ModelSpecificValue::IntTensor {
                    data: vec![7; items * 8],
                    shape: vec![items * 4, 2],
                },
            ),
        ]);
        let layouts = HashMap::from([
            ("sizes".to_string(), FieldLayout::Batched),
            (
                "flat".to_string(),
                FieldLayout::Flat {
                    sizes_key: "sizes".to_string(),
                },
            ),
        ]);
        bytes_allocated_during(|| {
            let mut flat_spans = FlatItemSpans::default();
            for item_index in 0..items {
                let item = serialize_model_specific_for_item(
                    &model_specific,
                    &layouts,
                    item_index,
                    &mut flat_spans,
                )
                .unwrap();
                assert_eq!(item["flat"].shape, vec![4, 2]);
            }
        })
    };

    let (small, medium, large) = (bytes_for(16), bytes_for(128), bytes_for(1024));
    assert!(
        medium <= small * 9 && large <= medium * 9,
        "16, 128 and 1,024 items allocated {small}, {medium} and {large} bytes"
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn flat_items_read_the_size_list_of_each_key_once_a_batch() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let bytes_for = |items: usize| {
        let model_specific = HashMap::from([
            (
                "input_sizes".to_string(),
                ModelSpecificValue::int_1d(vec![2; items]),
            ),
            (
                "field_sizes".to_string(),
                ModelSpecificValue::int_1d(vec![4; items]),
            ),
            (
                "flat".to_string(),
                ModelSpecificValue::IntTensor {
                    data: vec![7; items * 8],
                    shape: vec![items * 4, 2],
                },
            ),
        ]);
        let preprocessed = PreprocessedEncoderInputs {
            encoder_input: ArrayD::from_shape_vec(IxDyn(&[items * 2, 2]), vec![1.0; items * 4])
                .unwrap()
                .into(),
            feature_token_counts: vec![2; items],
            item_sizes: vec![(1, 1); items],
            model_specific,
        };
        let input_layout = FieldLayout::Flat {
            sizes_key: "input_sizes".to_string(),
        };
        let layouts = HashMap::from([
            ("input_sizes".to_string(), FieldLayout::Batched),
            ("field_sizes".to_string(), FieldLayout::Batched),
            (
                "flat".to_string(),
                FieldLayout::Flat {
                    sizes_key: "field_sizes".to_string(),
                },
            ),
        ]);
        bytes_allocated_during(|| {
            let mut flat_spans = FlatItemSpans::default();
            for item_index in 0..items {
                let input = encoder_input_for_item(
                    &preprocessed,
                    &input_layout,
                    item_index,
                    &mut flat_spans,
                )
                .unwrap();
                assert_eq!(input.shape()[0], 2);
                let item = serialize_model_specific_for_item(
                    &preprocessed.model_specific,
                    &layouts,
                    item_index,
                    &mut flat_spans,
                )
                .unwrap();
                assert_eq!(item["flat"].shape, vec![4, 2]);
            }
        })
    };

    let (small, medium, large) = (bytes_for(16), bytes_for(128), bytes_for(1024));
    assert!(
        medium <= small * 9 && large <= medium * 9,
        "16, 128 and 1,024 items allocated {small}, {medium} and {large} bytes"
    );
}

#[test]
fn vllm_layout_adapter_restores_legacy_primary_field_name() {
    let flat = EncoderFieldLayouts::new(
        FieldLayout::flat("patches_per_image"),
        HashMap::from([("image_grid_thw".to_string(), FieldLayout::Batched)]),
    );
    let (batched_keys, flat_keys) = vllm_field_layout_keys(&flat, "pixel_values");
    assert_eq!(batched_keys, vec!["image_grid_thw"]);
    assert_eq!(
        flat_keys.get("pixel_values").map(String::as_str),
        Some("patches_per_image")
    );

    let batched = EncoderFieldLayouts::default();
    let (batched_keys, flat_keys) = vllm_field_layout_keys(&batched, "pixel_values");
    assert_eq!(batched_keys, vec!["pixel_values"]);
    assert!(flat_keys.is_empty());
}

#[test]
fn vllm_layout_adapter_names_the_primary_tensor_by_the_spec_key() {
    let layouts = EncoderFieldLayouts::new(
        FieldLayout::flat("patches_per_image"),
        HashMap::from([
            ("vit_grid".to_string(), FieldLayout::Batched),
            ("types".to_string(), FieldLayout::flat("types_per_image")),
        ]),
    );
    let (batched_keys, flat_keys) = vllm_field_layout_keys(&layouts, "patches");
    assert_eq!(batched_keys, vec!["vit_grid"]);
    assert_eq!(
        flat_keys.get("patches").map(String::as_str),
        Some("patches_per_image")
    );
    assert_eq!(
        flat_keys.get("types").map(String::as_str),
        Some("types_per_image")
    );
    assert!(!flat_keys.contains_key("pixel_values"));
}

#[tokio::test]
async fn the_zmq_sglang_arm_assembles_the_grpc_paths_payload_and_the_wire_carries_it() {
    use std::time::Duration;

    use engine_zmq_client::{
        codec::decode_msgpack,
        mock_engine::{connect_to_frontend, sglang_ready_response},
        protocol::sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
        EngineId,
    };
    use smg_grpc_client::sglang_proto;

    use crate::routers::grpc::zmq_client::{EosTokenIds, ZmqEngineClient};

    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &handshake,
            &input,
            &output,
            1,
            "m".to_string(),
            EosTokenIds::default(),
            RuntimeType::Sglang,
            Duration::from_secs(10)
        ),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            sglang_ready_response()
        ),
    );
    let engine = engine.expect("mock scheduler");
    let client = BackendClient::Zmq(client.expect("adapter connect"));

    let intermediate = MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap();
    let MultimodalData::Sglang(assembled) = assemble_multimodal_data(intermediate, &client, None)
        .await
        .expect("the SGLang arm")
    else {
        panic!("the SGLang runtime over ZMQ assembles SGLang data");
    };
    assert_eq!(assembled.mm_placeholders, vec![(10, 4)]);
    assert_eq!(assembled.im_token_id, Some(151655));
    assert!(!assembled.pixel_values.is_empty());
    let pixel_values = assembled.pixel_values.clone();
    let pixel_values_shape = assembled.pixel_values_shape.clone();
    let grid = assembled.model_specific_tensors["patches_per_image"].clone();

    let mut input_ids: Vec<u32> = (1..=16).collect();
    for id in &mut input_ids[10..14] {
        *id = 151655;
    }
    let (mm_inputs, extra_mm_inputs) = assembled.into_protos();
    let request = sglang_proto::GenerateRequest {
        request_id: "mm-over-zmq".into(),
        extra_mm_inputs,
        tokenized: Some(sglang_proto::TokenizedInput {
            input_ids: input_ids.clone(),
            original_text: String::new(),
        }),
        mm_inputs: Some(Box::new(mm_inputs)),
        ..Default::default()
    };
    let BackendClient::Zmq(zmq) = &client else {
        panic!("built as the ZMQ backend above");
    };
    let (mut scheduler_input, _scheduler_output) = engine.split();
    let (sent, received) =
        tokio::join!(zmq.generate_sglang(request), scheduler_input.recv_frames());
    let _stream = sent.expect("the request is admitted and sent");
    let frames = received.expect("the scheduler receives the request");
    assert_eq!(
        SglangRequestType::from_frame(frames[0].as_ref()),
        Some(SglangRequestType::Add)
    );
    let decoded: TokenizedGenerateReqInput =
        decode_msgpack(frames[1].as_ref()).expect("the scheduler's own struct");
    assert_eq!(decoded.input_ids, input_ids);
    let media = decoded.mm_inputs.expect("the processor output");
    assert_eq!(media.im_token_id, Some(151655));
    assert_eq!(media.mm_items.len(), 1);
    let item = &media.mm_items[0];
    assert_eq!(item.offsets, Some(vec![(10, 13)]));
    let feature = item.feature.as_ref().expect("the pixel tensor");
    assert_eq!(feature.dtype, "float32");
    assert_eq!(
        feature
            .data
            .as_raw_view()
            .expect("a pixel tensor this small stays inline")
            .as_ref(),
        pixel_values.as_slice()
    );
    let widened = |shape: &[u32]| shape.iter().map(|&d| u64::from(d)).collect::<Vec<u64>>();
    assert_eq!(feature.shape, widened(&pixel_values_shape));
    let wire_grid = &item.model_specific_data["patches_per_image"];
    assert_eq!(wire_grid.dtype, grid.dtype);
    assert_eq!(wire_grid.shape, widened(&grid.shape));
    assert_eq!(
        wire_grid
            .data
            .as_raw_view()
            .expect("the grid stays inline")
            .as_ref(),
        grid.data.as_slice()
    );
}

#[test]
fn a_mixed_size_batch_is_refused_by_a_worker_that_normalizes_on_device() {
    use llm_multimodal::{vision::PixtralProcessor, ImageSource, VisionPreProcessor};

    let frame_of = |width: u32, height: u32, hash: String| {
        let image =
            image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
                image::Rgb([x as u8 * 5, y as u8 * 5, 7])
            }));
        let frame = Arc::new(ImageFrame::new(
            image.clone(),
            bytes::Bytes::from_static(b"bytes"),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            hash,
        ));
        (image, frame)
    };
    let processor = PixtralProcessor::new();
    let intermediate = |sizes: [(u32, u32); 2]| {
        let (images, frames): (Vec<_>, Vec<_>) = sizes
            .iter()
            .enumerate()
            .map(|(index, &(width, height))| frame_of(width, height, format!("hash-{index}")))
            .unzip();
        let preprocessed = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .expect("Pixtral preprocess");
        let bindings = preprocessed
            .feature_token_counts
            .iter()
            .enumerate()
            .map(|(item_index, &length)| PromptBinding {
                item_index,
                prompt_ordinal: item_index,
                structural: PlaceholderRange {
                    offset: 10 + 1000 * item_index,
                    length,
                },
                patches: vec![],
            })
            .collect();
        PrecomputedMultimodalIntermediate {
            preprocessed,
            media: MediaBatch::Images(frames),
            bindings,
            placeholder_token_id: Some(10),
            field_layouts: EncoderFieldLayouts::new(
                FieldLayout::Batched,
                HashMap::from([("image_sizes".to_string(), FieldLayout::Batched)]),
            ),
            keep_on_cpu_keys: vec![],
            encoder_input_key: None,
            video_timestamps: None,
        }
    };
    let normalizes_on_device = VllmAssembly {
        encoder_dtype: "bfloat16".into(),
        device_normalizes: true,
        shm_enabled: false,
        shm_min_bytes: 0,
        mm_hash_salt: None,
    };
    let normalizes_on_host = VllmAssembly {
        device_normalizes: false,
        ..normalizes_on_device.clone()
    };

    let error = assemble_vllm(intermediate([(32, 32), (48, 32)]), &normalizes_on_device)
        .expect_err("a batch the processor pads after normalizing has no bytes for the worker");
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<FloatsForDeviceNormalization>()),
        "{error:#}"
    );
    assert!(
        error.to_string().contains("mm_device_do_normalize"),
        "{error:#}"
    );

    let bytes = assemble_vllm(intermediate([(32, 32), (32, 32)]), &normalizes_on_device)
        .expect("a same-size batch is the pixels' own bytes");
    assert_eq!(bytes.pixel_values_dtype, "uint8");

    let floats = assemble_vllm(intermediate([(32, 32), (48, 32)]), &normalizes_on_host)
        .expect("a worker that normalizes on host takes the floats");
    assert_eq!(floats.pixel_values_dtype, "bfloat16");
}

/// DeepSeek V4.1's patches are the image's own bytes: a worker that normalizes on device takes
/// them as they are, and its image wire dtype asks for no float wire.
#[test]
fn deepseek_v41_images_reach_a_worker_that_normalizes_on_device_as_bytes() {
    use llm_multimodal::{
        vision::DeepseekV41Processor, EncoderInput, ImageSource, VisionPreProcessor,
    };

    let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(64, 48, |x, y| {
        image::Rgb([x as u8 * 3, y as u8 * 5, 7])
    }));
    let preprocessed = DeepseekV41Processor::new()
        .preprocess(&[&image])
        .expect("DeepSeek V4.1 preprocess");
    let EncoderInput::U8 { patches, .. } = &preprocessed.encoder_input else {
        panic!("DeepSeek V4.1 patches are pixel bytes");
    };
    let patches = patches.clone();
    let length = preprocessed.feature_token_counts[0];
    let intermediate = PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Images(vec![Arc::new(ImageFrame::new(
            image,
            bytes::Bytes::from_static(b"bytes"),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            "hash".to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange { offset: 10, length },
            patches: vec![],
        }],
        placeholder_token_id: Some(10),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_image"),
            HashMap::from([
                ("vit_grid".to_string(), FieldLayout::Batched),
                ("llm_grid".to_string(), FieldLayout::Batched),
                ("types".to_string(), FieldLayout::flat("types_per_image")),
                ("patches_per_image".to_string(), FieldLayout::Batched),
                ("types_per_image".to_string(), FieldLayout::Batched),
            ]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
        video_timestamps: None,
    };
    let normalizes_on_device = VllmAssembly {
        encoder_dtype: "bfloat16".into(),
        device_normalizes: true,
        shm_enabled: false,
        shm_min_bytes: 0,
        mm_hash_salt: None,
    };
    assert_eq!(normalizes_on_device.image_wire_dtype(), None);
    let assembled = assemble_vllm(intermediate, &normalizes_on_device)
        .expect("a worker that normalizes on device takes DeepSeek V4.1's bytes");
    assert_eq!(assembled.pixel_values_dtype, "uint8");
    assert_eq!(
        assembled.pixel_values.as_slice(),
        patches.as_slice().expect("standard layout")
    );
}

#[test]
fn sglang_assembly_honors_worker_dtype_for_all_batches() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    for (label, expected, width) in [
        (None, "float32", 4),
        (Some("bfloat16"), "bfloat16", 2),
        (Some("float16"), "float16", 2),
        (Some("float32"), "float32", 4),
        (Some("uint8"), "float32", 4),
        (Some("float64"), "float32", 4),
        (Some(""), "float32", 4),
    ] {
        let mut builder =
            BasicWorkerBuilder::new("http://sglang").runtime_type(RuntimeType::Sglang);
        if let Some(dtype) = label {
            builder = builder.label("multimodal_encoder_dtype", dtype);
        }
        let workers = WorkerSelection::Single {
            worker: Arc::new(builder.build()).into(),
        };
        let expected_image =
            assemble_sglang_with_dtype(single_image_intermediate(), expected).unwrap();
        let expected_video =
            assemble_sglang_with_dtype(one_video_intermediate(2, 2), expected).unwrap();
        let intermediate = MultimodalIntermediate::try_new(vec![
            single_image_intermediate(),
            one_video_intermediate(2, 2),
        ])
        .unwrap();
        let MultimodalData::Sglang(data) =
            assemble_sglang_data(intermediate, Some(&workers)).unwrap()
        else {
            panic!("SGLang data expected");
        };
        let (first, extra) = data.into_protos();
        assert_eq!(extra.len(), 1);
        for (batch, (reference, elements, grid)) in std::iter::once(first).chain(extra).zip([
            (expected_image, 8, "patches_per_image"),
            (expected_video, 4, "patches_per_video"),
        ]) {
            let pixels = batch.pixel_values.unwrap();
            assert_eq!(pixels.dtype, expected);
            assert_eq!(pixels.data.len(), elements * width);
            assert_eq!(pixels.data.as_ref(), reference.pixel_values.as_slice());
            assert_eq!(batch.model_specific_tensors[grid].dtype, "uint32");
        }
    }
}

fn compact_video_intermediate(
    grid_rows: &[[i64; 3]],
    second_per_grid: Option<Vec<f32>>,
    video_timestamps: Option<Vec<Option<Vec<f64>>>>,
) -> PrecomputedMultimodalIntermediate {
    let mut model_specific = HashMap::from([(
        "video_grid_thw".to_string(),
        ModelSpecificValue::IntTensor {
            data: grid_rows.iter().flat_map(|r| r.iter().copied()).collect(),
            shape: vec![grid_rows.len(), 3],
        },
    )]);
    if let Some(spg) = second_per_grid {
        let len = spg.len();
        model_specific.insert(
            "video_second_per_grid".to_string(),
            ModelSpecificValue::Tensor {
                data: spg,
                shape: vec![len],
            },
        );
    }
    let total_patches: usize = grid_rows
        .iter()
        .map(|r| (r[0].max(0) * r[1].max(0) * r[2].max(0)) as usize)
        .sum();
    let counts: Vec<usize> = grid_rows
        .iter()
        .map(|r| ((r[0].max(1) * r[1].max(1) * r[2].max(1)) as usize).max(1))
        .collect();
    let clips = (0..grid_rows.len())
        .map(|i| {
            Arc::new(VideoClip::new(
                vec![image::DynamicImage::new_rgb8(1, 1)],
                bytes::Bytes::from(format!("clip-{i}")),
                llm_multimodal::VideoSource::InlineBytes,
                format!("video-hash-{i}"),
            ))
        })
        .collect();
    let bindings = counts
        .iter()
        .enumerate()
        .map(|(item_index, &length)| PromptBinding {
            item_index,
            prompt_ordinal: item_index,
            structural: PlaceholderRange {
                offset: 10 + item_index * 100,
                length,
            },
            patches: vec![],
        })
        .collect();
    let rows = total_patches.max(1);
    PrecomputedMultimodalIntermediate {
        preprocessed: PreprocessedEncoderInputs {
            encoder_input: ArrayD::from_shape_vec(IxDyn(&[rows, 2]), vec![1.0; rows * 2])
                .unwrap()
                .into(),
            feature_token_counts: counts,
            item_sizes: vec![(1, 1); grid_rows.len()],
            model_specific,
        },
        media: MediaBatch::Videos(clips),
        bindings,
        placeholder_token_id: Some(151656),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_video"),
            HashMap::from([("video_grid_thw".to_string(), FieldLayout::Batched)]),
        ),
        keep_on_cpu_keys: vec!["video_grid_thw".to_string()],
        encoder_input_key: None,
        video_timestamps,
    }
}

#[test]
fn sglang_compact_video_timestamps_and_legacy_timing_contract() {
    let assemble = |batch, spec| {
        assemble_sglang_compact_batches(
            MultimodalIntermediate::try_new(vec![batch]).unwrap(),
            "bfloat16",
            spec,
            &[],
            1024 * 1024,
            |_| Ok(()),
        )
    };

    // Timestamped video forwards per-clip Option<Vec<f64>> and suppresses second_per_grid_ts.
    let timestamps = vec![Some(vec![0.25, 1.25]), None, Some(vec![0.5, 1.5, 2.5])];
    let compact = assemble(
        compact_video_intermediate(
            &[[2, 2, 2], [2, 2, 2], [3, 2, 2]],
            Some(vec![1.0, 1.0, 1.0]),
            Some(timestamps.clone()),
        ),
        "qwen3_vl",
    )
    .expect("timestamped video batch assembles");
    assert_eq!(compact.batches[0].video_timestamps, Some(timestamps));
    assert_eq!(compact.batches[0].second_per_grid_ts, None);

    // Non-timestamped video keeps video_timestamps=None and preserves second_per_grid_ts.
    let legacy = assemble(
        compact_video_intermediate(&[[2, 2, 2]], Some(vec![1.0]), None),
        "qwen_vl",
    )
    .expect("non-timestamped video batch assembles");
    assert_eq!(legacy.batches[0].video_timestamps, None);
    assert_eq!(
        legacy.batches[0].second_per_grid_ts,
        Some((vec![1.0], vec![1]))
    );

    for (name, grid, timestamps, expected_err) in [
        (
            "clip count mismatch",
            vec![[2, 2, 2], [2, 2, 2]],
            vec![Some(vec![0.0, 1.0])],
            "does not match video_grid_thw count",
        ),
        (
            "grid_t mismatch",
            vec![[2, 2, 2]],
            vec![Some(vec![0.0, 1.0, 2.0])],
            "does not match grid_t",
        ),
        (
            "non-positive grid_t",
            vec![[0, 2, 2]],
            vec![Some(vec![])],
            "invalid video_grid_thw temporal size",
        ),
        (
            "nan timestamp",
            vec![[2, 2, 2]],
            vec![Some(vec![0.0, f64::NAN])],
            "non-finite value",
        ),
        (
            "infinite timestamp",
            vec![[2, 2, 2]],
            vec![Some(vec![0.0, f64::INFINITY])],
            "non-finite value",
        ),
    ] {
        let err = assemble(
            compact_video_intermediate(&grid, None, Some(timestamps)),
            "qwen3_vl",
        )
        .expect_err(name);
        assert!(err.to_string().contains(expected_err), "{name}: {err:#}");
    }

    let mut image = single_image_intermediate();
    image.preprocessed.model_specific.insert(
        "image_grid_thw".to_string(),
        ModelSpecificValue::IntTensor {
            data: vec![1, 2, 2],
            shape: vec![1, 3],
        },
    );
    image.video_timestamps = Some(vec![Some(vec![0.0])]);
    let err = assemble(image, "qwen3_vl").expect_err("non-video batch rejected");
    assert!(
        err.to_string()
            .contains("non-video batch cannot carry video_timestamps"),
        "{err:#}"
    );
}

fn deepseek_v41_compact_intermediate(
    images: &[(u32, u32, &'static [u8], &str)],
) -> MultimodalIntermediate {
    use llm_multimodal::{vision::DeepseekV41Processor, ImageSource, VisionPreProcessor};

    let processor = DeepseekV41Processor::new();
    let decoded: Vec<image::DynamicImage> = images
        .iter()
        .map(|&(w, h, _, _)| {
            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                w,
                h,
                image::Rgb([32, 64, 96]),
            ))
        })
        .collect();
    let refs: Vec<&image::DynamicImage> = decoded.iter().collect();
    let preprocessed = processor
        .preprocess_wire(&refs, EncoderDtype::BFloat16)
        .expect("bf16 wire")
        .unwrap();
    let frames: Vec<Arc<ImageFrame>> = decoded
        .into_iter()
        .zip(images)
        .map(|(img, &(_, _, raw, hash))| {
            Arc::new(ImageFrame::new(
                img,
                bytes::Bytes::from_static(raw),
                ImageDetail::Auto,
                ImageSource::InlineBytes,
                hash.to_string(),
            ))
        })
        .collect();
    let mut offset = 10usize;
    let bindings: Vec<PromptBinding> = preprocessed
        .feature_token_counts
        .iter()
        .enumerate()
        .map(|(idx, &length)| {
            let binding = PromptBinding {
                item_index: idx,
                prompt_ordinal: idx,
                structural: PlaceholderRange { offset, length },
                patches: vec![],
            };
            offset += length + 1;
            binding
        })
        .collect();
    MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
        preprocessed,
        media: MediaBatch::Images(frames),
        bindings,
        placeholder_token_id: Some(129264),
        field_layouts: EncoderFieldLayouts::new(
            FieldLayout::flat("patches_per_image"),
            HashMap::from([
                ("vit_grid".to_string(), FieldLayout::Batched),
                ("llm_grid".to_string(), FieldLayout::Batched),
                ("types".to_string(), FieldLayout::flat("types_per_image")),
                ("patches_per_image".to_string(), FieldLayout::Batched),
                ("types_per_image".to_string(), FieldLayout::Batched),
            ]),
        ),
        keep_on_cpu_keys: vec![],
        encoder_input_key: Some("patches".to_string()),
        video_timestamps: None,
    }])
    .unwrap()
}

#[test]
fn sglang_compact_assembly_maps_deepseek_v41_vit_grid_and_validates_contract() {
    use llm_multimodal::vision::DeepseekV41Processor;

    let processor = DeepseekV41Processor::new();
    let p0 = processor.plan_image_grid(64, 48);
    let p1 = processor.plan_image_grid(100, 100);
    let total_patches = p0.n_vit_h * p0.n_vit_w + p1.n_vit_h * p1.n_vit_w;
    let expected_tokens = [
        p0.n_llm_h * (p0.n_llm_w + 1) + 2,
        p1.n_llm_h * (p1.n_llm_w + 1) + 2,
    ];

    let intermediate =
        deepseek_v41_compact_intermediate(&[(64, 48, b"img0", "h0"), (100, 100, b"img1", "h1")]);
    let compact = assemble_sglang_compact_batches(
        intermediate,
        "bfloat16",
        "deepseek_v41",
        &[],
        64 * 1024 * 1024,
        |_| Ok(()),
    )
    .expect("DeepSeek-V4.1 compact assembly succeeds");
    assert_eq!(compact.batches.len(), 1);
    let batch = &compact.batches[0];
    assert_eq!(batch.modality, "image");
    assert_eq!(batch.pixel_dtype, "bfloat16");
    assert_eq!(batch.pixel_shape, vec![total_patches as u32, 3, 14, 14]);
    assert_eq!(batch.pixel_nbytes, total_patches * 3 * 14 * 14 * 2);
    assert_eq!(
        batch.grid_thw,
        vec![
            [1, p0.n_vit_h as i64, p0.n_vit_w as i64],
            [1, p1.n_vit_h as i64, p1.n_vit_w as i64],
        ]
    );
    assert_eq!(
        batch.placeholder_lengths,
        expected_tokens.map(|n| n as u32).to_vec()
    );
    assert_eq!(
        compact.embedding_tokens,
        expected_tokens.iter().map(|&n| n as u64).sum::<u64>()
    );
    assert_eq!(batch.item_hashes.len(), 2);
    assert!(batch.second_per_grid_ts.is_none());
    assert!(compact.shm_guard.is_some() || compact.inline_pixels.is_some());

    // Missing vit_grid is refused.
    let mut missing_grid = deepseek_v41_compact_intermediate(&[(64, 48, b"img0", "h0")])
        .into_batches()
        .pop()
        .unwrap();
    missing_grid.preprocessed.model_specific.remove("vit_grid");
    let err = assemble_sglang_compact_batches(
        MultimodalIntermediate::try_new(vec![missing_grid]).unwrap(),
        "bfloat16",
        "deepseek_v41",
        &[],
        64 * 1024 * 1024,
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(err.to_string().contains("vit_grid"), "{err}");

    // Mismatched patches_per_image is refused.
    let mut bad_patches = deepseek_v41_compact_intermediate(&[(64, 48, b"img0", "h0")])
        .into_batches()
        .pop()
        .unwrap();
    bad_patches.preprocessed.model_specific.insert(
        "patches_per_image".to_string(),
        ModelSpecificValue::int_1d(vec![1]),
    );
    let err = assemble_sglang_compact_batches(
        MultimodalIntermediate::try_new(vec![bad_patches]).unwrap(),
        "bfloat16",
        "deepseek_v41",
        &[],
        64 * 1024 * 1024,
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(err.to_string().contains("patches_per_image"), "{err}");

    // Zero vit_grid dimension is refused.
    let mut zero_dim = deepseek_v41_compact_intermediate(&[(64, 48, b"img0", "h0")])
        .into_batches()
        .pop()
        .unwrap();
    zero_dim.preprocessed.model_specific.insert(
        "vit_grid".to_string(),
        ModelSpecificValue::IntTensor {
            data: vec![0, 45],
            shape: vec![1, 2],
        },
    );
    let err = assemble_sglang_compact_batches(
        MultimodalIntermediate::try_new(vec![zero_dim]).unwrap(),
        "bfloat16",
        "deepseek_v41",
        &[],
        64 * 1024 * 1024,
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(err.to_string().contains("vit_grid dimensions"), "{err}");

    // Video batch under deepseek_v41 is refused.
    let err = assemble_sglang_compact_batches(
        MultimodalIntermediate::try_new(vec![one_video_intermediate(2, 2)]).unwrap(),
        "bfloat16",
        "deepseek_v41",
        &[],
        64 * 1024 * 1024,
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(err.to_string().contains("image modality only"), "{err}");
}

#[test]
fn vllm_worker_accepts_intermediate_matches_assembly_pixel_rules() {
    use llm_multimodal::PixelNorm;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let worker = |rt: RuntimeType, labels: &[(&str, &str)]| {
        let mut b = BasicWorkerBuilder::new("grpc://127.0.0.1:9001").runtime_type(rt);
        for (k, v) in labels {
            b = b.label(*k, *v);
        }
        b.build()
    };

    let dev_vllm = worker(RuntimeType::Vllm, &[("mm_device_do_normalize", "true")]);
    let host_vllm_bf16 = worker(
        RuntimeType::Vllm,
        &[("multimodal_encoder_dtype", "bfloat16")],
    );
    let host_vllm_f16 = worker(
        RuntimeType::Vllm,
        &[("multimodal_encoder_dtype", "float16")],
    );
    let sglang = worker(RuntimeType::Sglang, &[]);

    let norm = PixelNorm {
        scale: 1.0 / 255.0,
        offset: [0.0; 3],
        divisor: [1.0; 3],
        channel_block: 1,
    };
    let float_img = MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap();
    let mut u8_batch = single_image_intermediate();
    u8_batch.preprocessed.encoder_input = EncoderInput::U8 {
        patches: ArrayD::from_shape_vec(IxDyn(&[1, 3]), vec![10, 20, 30]).unwrap(),
        norm,
    };
    let u8_img = MultimodalIntermediate::try_new(vec![u8_batch]).unwrap();
    let mut bf16_batch = single_image_intermediate();
    bf16_batch.preprocessed.encoder_input =
        EncoderInput::wire(vec![0u8; 6], EncoderDtype::BFloat16, vec![1, 3], norm).unwrap();
    let bf16_img = MultimodalIntermediate::try_new(vec![bf16_batch]).unwrap();

    assert!(!worker_accepts_intermediate(&dev_vllm, &float_img));
    assert!(worker_accepts_intermediate(&dev_vllm, &u8_img));
    assert!(!worker_accepts_intermediate(&dev_vllm, &bf16_img));
    assert!(worker_accepts_intermediate(&host_vllm_bf16, &float_img));
    assert!(worker_accepts_intermediate(&host_vllm_bf16, &bf16_img));
    assert!(!worker_accepts_intermediate(&host_vllm_f16, &bf16_img));
    assert!(worker_accepts_intermediate(&sglang, &float_img));
}
