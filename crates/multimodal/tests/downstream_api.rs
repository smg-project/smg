//! Public operations used by vLLM's Rust frontend must remain callable outside
//! this crate, even when SMG itself has no caller for them.

use llm_multimodal::{
    hasher::hash_video_with_config, vision::transforms::stack_batch, EncoderInput, FrameSampling,
    ModelMetadata, PreProcessorConfig, VideoFetchConfig,
};

#[test]
fn vllm_frontend_operations_are_public() {
    let _ = stack_batch;
    let _ = (PreProcessorConfig::CLIP_MEAN, PreProcessorConfig::CLIP_STD);
    let _ = PreProcessorConfig::get_patch_size;
    let _ = PreProcessorConfig::get_image_mean;
    let _ = PreProcessorConfig::get_image_std;
    let _ = PreProcessorConfig::get_rescale_factor;
    let _ = ModelMetadata::token_id;
    let _ = ModelMetadata::config_u32;
    let _ = ModelMetadata::encode_plain;
    let _ = ModelMetadata::config_model_type;
    let _ = EncoderInput::into_f32;
}

#[test]
fn caller_uuid_distinguishes_loader_rate_from_default_sample_rate() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::UpTo { max_frames: 8 },
        ..VideoFetchConfig::default()
    };
    assert_ne!(
        hash_video_with_config(b"caller-video-uuid", &cfg),
        hash_video_with_config(
            b"caller-video-uuid",
            &VideoFetchConfig {
                loader_fps: Some(cfg.sample_fps),
                ..cfg
            },
        ),
    );
}
