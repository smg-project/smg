use std::sync::Arc;

use crate::{encoder_inputs::PreprocessedEncoderInputs, error::TransformError, types::AudioClip};

pub trait AudioPreProcessor: Send + Sync {
    fn preprocess(
        &self,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs, TransformError>;
}
