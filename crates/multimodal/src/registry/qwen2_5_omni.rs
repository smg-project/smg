use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    media::FrameSampling,
    registry::{
        layouts::grid_patch_layouts_for, qwen3_omni::Qwen3OmniSpec, qwen_vl::loader_frame_sampling,
        ModalityHooks, ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult,
    },
    types::{EncoderFieldLayouts, Modality, PromptReplacement, TokenId},
    vision::{
        processors::qwen2_vl::{DEFAULT_VIDEO_MAX_PIXELS, DEFAULT_VIDEO_MIN_PIXELS},
        PreProcessorConfig, Qwen2VLProcessor, VisionPreProcessor,
    },
};

/// The anchors the family's chat template writes once per item, answered
/// when the tokenizer cannot name the id the thinker config gives under
/// `image_token_index`, `video_token_index` or `audio_token_index`.
const IMAGE_TOKEN: &str = "<|IMAGE|>";
const VIDEO_TOKEN: &str = "<|VIDEO|>";
const AUDIO_TOKEN: &str = "<|AUDIO|>";

pub(super) struct Qwen25OmniSpec;

impl ModelProcessorSpec for Qwen25OmniSpec {
    fn name(&self) -> &'static str {
        "qwen2_5_omni"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata.config_model_type() == Some("qwen2_5_omni")
    }

    /// The three anchors are the single tokens the serving engine's prompt
    /// updates expand, so a worker can expand each itself. Images and video
    /// are prepared here on the Qwen2-VL processor; audio has no processor
    /// here, so its replacements are refused and it stays the worker's.
    fn hooks(&self, modality: Modality) -> Option<ModalityHooks> {
        Some(match modality {
            Modality::Image => ModalityHooks {
                placeholder: |metadata| {
                    Qwen3OmniSpec::token(metadata, "image_token_index", IMAGE_TOKEN)
                },
                placeholder_id: |metadata| Qwen3OmniSpec::token_id(metadata, "image_token_index"),
                replacements: |metadata, preprocessed, _, _| {
                    Self::replacements(metadata, preprocessed, Modality::Image)
                },
                layouts: || grid_patch_layouts_for(Modality::Image),
                keep_on_cpu: &["image_grid_thw"],
                encoder_input_key: None,
                worker_expandable: true,
            },
            Modality::Video => ModalityHooks {
                placeholder: |metadata| {
                    Qwen3OmniSpec::token(metadata, "video_token_index", VIDEO_TOKEN)
                },
                placeholder_id: |metadata| Qwen3OmniSpec::token_id(metadata, "video_token_index"),
                replacements: |metadata, preprocessed, _, _| {
                    Self::replacements(metadata, preprocessed, Modality::Video)
                },
                layouts: || grid_patch_layouts_for(Modality::Video),
                keep_on_cpu: &["video_grid_thw"],
                encoder_input_key: None,
                worker_expandable: true,
            },
            Modality::Audio => ModalityHooks {
                placeholder: |metadata| {
                    Qwen3OmniSpec::token(metadata, "audio_token_index", AUDIO_TOKEN)
                },
                placeholder_id: |metadata| Qwen3OmniSpec::token_id(metadata, "audio_token_index"),
                replacements: |_, _, _, _| {
                    Err(ModelRegistryError::unsupported(
                        "qwen2_5_omni",
                        Modality::Audio,
                    ))
                },
                layouts: EncoderFieldLayouts::default,
                keep_on_cpu: &[],
                encoder_input_key: None,
                worker_expandable: true,
            },
            Modality::ImageEmbeds => return None,
        })
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        self.placeholder_token_for(metadata, Modality::Image)
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        self.placeholder_token_id_for(metadata, Modality::Image)
    }

    /// No per-request count of the family's own, as for `qwen3_omni`: the
    /// three stay declared without a bound, so the engine's advertised limit,
    /// else the deployment's, is the one a request meets.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([
            (Modality::Image, usize::MAX),
            (Modality::Video, usize::MAX),
            (Modality::Audio, usize::MAX),
        ]))
    }

    /// The checkpoint ships one `preprocessor_config.json`, the image
    /// processor's, with the image pixel bounds. The family's composite
    /// processor hands its video processor a size of its own at call time
    /// (128 to 768 merged patches of 28 x 28 pixels per frame) over what that
    /// processor read from the file, so a clip is sized within those bounds.
    fn vision_processor(
        &self,
        _model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        let processor = match modality {
            Modality::Video if preprocessor_config.is_image_only_processor_type() => {
                let video_config = PreProcessorConfig {
                    min_pixels: Some(DEFAULT_VIDEO_MIN_PIXELS),
                    max_pixels: Some(DEFAULT_VIDEO_MAX_PIXELS),
                    ..preprocessor_config.clone()
                };
                Qwen2VLProcessor::from_config_for(&video_config, modality)
            }
            Modality::Image | Modality::Video => {
                Qwen2VLProcessor::from_config_for(preprocessor_config, modality)
            }
            _ => return Err(ModelRegistryError::unsupported(self.name(), modality)),
        };
        processor
            .validate()
            .map_err(|error| ModelRegistryError::InvalidPreprocessorConfig {
                spec: self.name(),
                modality,
                reason: error.to_string(),
            })?;
        Ok(Box::new(processor))
    }

    /// The Qwen2-VL line's video loader, as for `qwen3_omni`.
    fn video_frame_sampling(&self) -> FrameSampling {
        loader_frame_sampling()
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        self.prompt_replacements_for(metadata, preprocessed, Modality::Image)
    }
}

impl Qwen25OmniSpec {
    /// One anchor an item, repeated once a merged patch of its grid.
    fn replacements(
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let (field, fallback) = match modality {
            Modality::Video => ("video_token_index", VIDEO_TOKEN),
            _ => ("image_token_index", IMAGE_TOKEN),
        };
        Qwen3OmniSpec::replacements(metadata, preprocessed, modality, field, fallback)
    }
}

#[cfg(test)]
mod tests {
    use image::DynamicImage;
    use serde_json::json;

    use super::*;
    use crate::{
        registry::{test_helpers::*, ModelRegistry},
        types::ImageSize,
        vision::processor::VideoClipOptions,
    };

    fn omni_config() -> Value {
        json!({
            "model_type": "qwen2_5_omni",
            "thinker_config": {
                "audio_token_index": 151646,
                "image_token_index": 151655,
                "video_token_index": 151656
            }
        })
    }

    fn omni_tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[
            (AUDIO_TOKEN, 151646),
            (IMAGE_TOKEN, 151655),
            (VIDEO_TOKEN, 151656),
        ])
    }

    /// The family is found by its model type alone, under any served name,
    /// and reads its three anchors from the thinker config; each may be
    /// expanded by a worker.
    #[test]
    fn the_omni_model_type_resolves_to_its_spec_and_thinker_anchors() {
        let tokenizer = omni_tokenizer();
        let config = omni_config();
        let metadata = ModelMetadata {
            model_id: "served-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("a spec for the family");
        assert_eq!(spec.name(), "qwen2_5_omni");
        for (modality, token, id) in [
            (Modality::Image, IMAGE_TOKEN, 151655),
            (Modality::Video, VIDEO_TOKEN, 151656),
            (Modality::Audio, AUDIO_TOKEN, 151646),
        ] {
            assert_eq!(
                spec.placeholder_token_for(&metadata, modality).unwrap(),
                token
            );
            assert_eq!(
                spec.placeholder_token_id_for(&metadata, modality).unwrap(),
                id
            );
            assert!(spec.worker_expandable(modality), "{modality}");
        }
        spec.validate_media_request(
            &metadata,
            &[
                (Modality::Image, 2),
                (Modality::Video, 1),
                (Modality::Audio, 1),
            ],
        )
        .expect("all three are declared");

        let other = json!({"model_type": "qwen2_5_vl"});
        let near = ModelMetadata {
            model_id: "served-model",
            tokenizer: &tokenizer,
            config: &other,
        };
        assert_ne!(
            registry.lookup(&near).map(|spec| spec.name()),
            Some("qwen2_5_omni")
        );
    }

    /// An image takes the bounds of the one config; a clip takes the per-frame
    /// bounds the composite processor hands its video processor: two
    /// 1000 x 800 frames are one temporal group of a 48 x 60 grid, 720
    /// tokens, where the image bounds would give 58 x 72, 1,044 tokens.
    #[test]
    fn a_clip_is_sized_by_the_video_bounds_and_an_image_by_the_config() {
        let config = PreProcessorConfig {
            image_processor_type: Some("Qwen2VLImageProcessor".to_string()),
            min_pixels: Some(3136),
            max_pixels: Some(12_845_056),
            merge_size: Some(2),
            temporal_patch_size: Some(2),
            ..PreProcessorConfig::default()
        };
        let model_config = omni_config();
        let image = Qwen25OmniSpec
            .vision_processor(&model_config, &config, Modality::Image)
            .expect("an image processor");
        let picture = DynamicImage::new_rgb8(512, 512);
        let inputs = image.preprocess(&[&picture]).expect("an image");
        assert_eq!(inputs.feature_token_counts, vec![324]);

        let video = Qwen25OmniSpec
            .vision_processor(&model_config, &config, Modality::Video)
            .expect("a video processor");
        let frames: Vec<DynamicImage> = (0..2).map(|_| DynamicImage::new_rgb8(1000, 800)).collect();
        let clip = VideoClipOptions {
            sample_fps: 2.0,
            max_long_side_pixel: None,
        };
        let inputs = video.preprocess_video(&frames, &clip).expect("a clip");
        assert_eq!(inputs.feature_token_counts, vec![720]);
    }

    /// Audio is declared for the worker and has no processor here: its
    /// replacements are refused and no audio processor is built.
    #[test]
    fn audio_is_left_to_the_worker() {
        let tokenizer = omni_tokenizer();
        let config = omni_config();
        let metadata = ModelMetadata {
            model_id: "served-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let preprocessed = test_preprocessed_with_tokens(&[], &[]);
        assert!(matches!(
            Qwen25OmniSpec.prompt_replacements_for(&metadata, &preprocessed, Modality::Audio),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
        assert!(Qwen25OmniSpec
            .audio_processor(&config, &PreProcessorConfig::default())
            .expect("no error")
            .is_none());
    }

    #[test]
    fn a_clip_expands_the_video_token_to_its_count() {
        let tokenizer = omni_tokenizer();
        let config = omni_config();
        let metadata = ModelMetadata {
            model_id: "served-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let preprocessed = test_preprocessed_with_tokens(&[ImageSize::new(64, 64)], &[4]);
        let replacements = Qwen25OmniSpec
            .prompt_replacements_for(&metadata, &preprocessed, Modality::Video)
            .unwrap();
        assert_eq!(replacements[0].tokens, vec![151656; 4]);
    }
}
