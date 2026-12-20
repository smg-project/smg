use std::sync::Arc;

use crate::{encoder_inputs::PreprocessedEncoderInputs, error::TransformError, types::AudioClip};

/// Audio preprocessing contract for a model family.
pub trait AudioPreProcessor: Send + Sync {
    fn preprocess(
        &self,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs, TransformError>;
}
