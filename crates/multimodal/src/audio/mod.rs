//! Audio preprocessing implementations.

use std::{collections::TryReserveError, fmt::Display};

use crate::error::TransformError;

pub(crate) mod decode;
pub(crate) mod processor;
pub(crate) mod processors;
pub(crate) mod transforms;

pub use decode::{decode_audio_mono_f32, DecodedAudio};
pub use processor::AudioPreProcessor;
pub use processors::{
    InklingAudioEncoderParams, InklingAudioProcessor, MuseSparkAudioConfigError,
    MuseSparkAudioParams, MuseSparkAudioProcessor, NemotronTranscribeAudioParams,
    NemotronTranscribeAudioProcessor, NemotronTranscribeConfigError, ParakeetAudioParams,
    ParakeetAudioProcessor, ParakeetConfigError, Qwen3AudioParams, Qwen3AudioProcessor,
    MUSE_SPARK_AUDIO_SAMPLES_PER_TOKEN, MUSE_SPARK_AUDIO_SAMPLE_RATE,
    MUSE_SPARK_SAMPLES_PER_AUDIO_KEY, NEMOTRON_AUDIO_LENGTH_KEY, NEMOTRON_MAX_PADDED_AUDIO_BYTES,
};

/// The error for an audio buffer whose storage the allocator refuses: the
/// allocator's refusal, not a fault of the clip, under the text `what`.
fn reserve_refused(what: impl Display, error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("{what}: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_reservation_keeps_its_text_and_is_no_fault_of_the_clip() {
        // A capacity past isize::MAX bytes is refused before the allocator is
        // asked.
        let error = Vec::<f32>::new().try_reserve_exact(usize::MAX).unwrap_err();
        let message = format!("failed to allocate the audio pad: {error}");
        let refused = reserve_refused("failed to allocate the audio pad", error);

        assert_eq!(
            refused.to_string(),
            TransformError::ShapeError(message.clone()).to_string()
        );
        assert!(matches!(refused, TransformError::ReserveRefused(text) if text == message));
    }
}
