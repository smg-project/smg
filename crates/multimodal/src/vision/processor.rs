use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
};

use image::DynamicImage;

use super::transforms::TransformError;
pub use crate::encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs};
use crate::{
    encoder_inputs::EncoderDtype,
    types::{RgbFrameRef, VideoSamplingInfo},
};

fn dim_for_ndim(
    ndim: usize,
    axis_4d: usize,
    axis_5d: usize,
    shape: &[usize],
) -> Result<usize, TransformError> {
    match ndim {
        4 => Ok(shape[axis_4d]),
        5 => Ok(shape[axis_5d]),
        _ => Err(TransformError::InvalidShape {
            expected: format!("4D or 5D encoder_input tensor, got {ndim}D"),
            actual: shape.to_vec(),
        }),
    }
}

impl PreprocessedEncoderInputs {
    /// The processed images' height; an error unless the encoder input is a 4D or 5D tensor.
    pub fn height(&self) -> Result<usize, TransformError> {
        dim_for_ndim(self.encoder_input.ndim(), 2, 3, self.encoder_input.shape())
    }

    /// The processed images' width; an error unless the encoder input is a 4D or 5D tensor.
    pub fn width(&self) -> Result<usize, TransformError> {
        dim_for_ndim(self.encoder_input.ndim(), 3, 4, self.encoder_input.shape())
    }
}

/// Request-scoped inputs to one image preprocessing call, beside the configuration the processor
/// resolved at construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionPreprocessingContext {
    /// Context tokens left for the call's images: context length less prompt text tokens; `None`
    /// sizes each image as if it were alone. The call's images share it, so a caller that sets it
    /// passes all of a request's images in one call.
    pub token_budget: Option<usize>,
}

/// What a video preprocessor reads about one clip besides its frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoClipOptions {
    pub sample_fps: f64,
    /// The frames are already scaled except on native SGLang MiniMax, which applies Pillow here.
    pub max_long_side_pixel: Option<u32>,
}

impl VideoClipOptions {
    /// A clip sampled at `sample_fps` with no long-side cap.
    pub fn sampled_at(sample_fps: f64) -> Self {
        Self {
            sample_fps,
            max_long_side_pixel: None,
        }
    }
}

/// A video processor allocation to admit before its memory is used.
pub enum VideoBuffer {
    /// Scalar elements in the patch tensor. The caller accounts for wire and assembly copies.
    OutputElements(usize),
    ScratchBytes(usize),
}

/// A caller's reservation for additional memory held during video preprocessing.
pub type VideoMemoryReservation = Arc<dyn Fn(VideoBuffer) -> Result<(), String> + Send + Sync>;

struct VideoMemory {
    reserve: VideoMemoryReservation,
    output_elements: Cell<usize>,
    scratch_bytes: Cell<usize>,
}

thread_local! {
    static VIDEO_MEMORY: RefCell<Option<Rc<VideoMemory>>> = const { RefCell::new(None) };
}

struct RestoreVideoMemory(Option<Rc<VideoMemory>>);

impl Drop for RestoreVideoMemory {
    fn drop(&mut self) {
        VIDEO_MEMORY.replace(self.0.take());
    }
}

/// Callers also install `None` for ordinary clips, since Rayon can run a nested job on this thread.
pub fn with_video_memory_reservation<T>(
    reservation: Option<VideoMemoryReservation>,
    work: impl FnOnce() -> T,
) -> T {
    let memory = reservation.map(|reserve| {
        Rc::new(VideoMemory {
            reserve,
            output_elements: Cell::new(0),
            scratch_bytes: Cell::new(0),
        })
    });
    let _restore = RestoreVideoMemory(VIDEO_MEMORY.replace(memory));
    work()
}

/// A fallback can reuse the reservation after the first attempt drops its buffers.
pub(super) fn reserve_video_buffer(buffer: VideoBuffer) -> Result<(), TransformError> {
    let Some(memory) = VIDEO_MEMORY.with(|current| current.borrow().clone()) else {
        return Ok(());
    };
    let (count, charged, new_buffer): (_, _, fn(usize) -> VideoBuffer) = match buffer {
        VideoBuffer::OutputElements(count) => {
            (count, &memory.output_elements, VideoBuffer::OutputElements)
        }
        VideoBuffer::ScratchBytes(count) => {
            (count, &memory.scratch_bytes, VideoBuffer::ScratchBytes)
        }
    };
    let additional = count.saturating_sub(charged.get());
    if additional > 0 {
        (memory.reserve)(new_buffer(additional)).map_err(TransformError::CpuBudgetExhausted)?;
        charged.set(charged.get().max(count));
    }
    Ok(())
}

/// Trait for model-specific vision preprocessors.
pub trait VisionPreProcessor: Send + Sync {
    /// Opt in only when resize, padding and normalization are independent of other images; an
    /// output field layout alone does not guarantee this.
    fn supports_per_image_preprocessing(&self) -> bool {
        false
    }

    /// Whether this processor can split a BF16 batch into independently preprocessed images with
    /// their metadata.
    fn supports_bf16_batch_cache(&self) -> bool {
        false
    }

    /// Whether this processor emits raw pixel bytes rather than normalized floats
    /// ([`EncoderInput::U8`](crate::encoder_inputs::EncoderInput::U8)).
    fn emits_pixel_bytes(&self) -> bool {
        false
    }

    /// A frame for a processor that keeps alpha is decoded under TransparencyPolicy::KeepAlpha
    /// whatever the destination engine's own rule.
    fn keeps_alpha(&self) -> bool {
        false
    }

    /// Default normalization mean for this model family.
    fn default_mean(&self) -> [f64; 3];

    /// Default normalization std for this model family.
    fn default_std(&self) -> [f64; 3];

    /// Preprocess a batch of images.
    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError>;

    /// [`preprocess`](Self::preprocess) under a request's context.
    fn preprocess_with_context(
        &self,
        images: &[&DynamicImage],
        _context: &VisionPreprocessingContext,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess(images)
    }

    /// `None` when the processor cannot write `dtype` in one pass, leaving the caller `preprocess`;
    /// a `Wire` carries the bytes `preprocess` followed by a write in `dtype` would produce, except
    /// in `float32` for a processor whose own documentation names its rounding gap from the wire.
    fn preprocess_wire(
        &self,
        _images: &[&DynamicImage],
        _dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        None
    }

    /// Preprocess one decoded video clip represented as sampled frames.
    fn preprocess_video(
        &self,
        _frames: &[DynamicImage],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Err(TransformError::ShapeError(format!(
            "{} does not support video preprocessing",
            self.model_name()
        )))
    }

    /// Preprocess one decoded video clip represented as borrowed RGB frame buffers.
    fn preprocess_video_rgb(
        &self,
        _frames: &[RgbFrameRef<'_>],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Err(TransformError::ShapeError(format!(
            "{} does not support video preprocessing",
            self.model_name()
        )))
    }

    /// [`preprocess_video_rgb`](Self::preprocess_video_rgb) given how the clip's frames were
    /// sampled from the source, for a processor whose outputs carry their source indices or times.
    fn preprocess_video_rgb_sampled(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
        _sampling: Option<&VideoSamplingInfo>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_video_rgb(frames, clip)
    }

    /// [`preprocess_video`](Self::preprocess_video) for a clip whose decoder
    /// reported how its frames were sampled from the source, as
    /// [`preprocess_video_rgb_sampled`](Self::preprocess_video_rgb_sampled) is
    /// for borrowed RGB frames. The default ignores `sampling`.
    fn preprocess_video_sampled(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
        _sampling: Option<&VideoSamplingInfo>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_video(frames, clip)
    }

    /// Calculate the number of vision tokens for a given image size.
    ///
    /// Used to insert placeholder tokens before processing. A size its resize
    /// rule refuses is the error preprocessing reports, never zero or one from
    /// other settings; pixel-layout refusals (not passed here) are reported by
    /// preprocessing. The arithmetic itself cannot fail.
    ///
    /// # Arguments
    /// * `width` - Image width after preprocessing
    /// * `height` - Image height after preprocessing
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError>;

    /// Video vision tokens for `frames` frames of `width`x`height`, or `None` when unsupported.
    /// Checks geometry and decoder limits only; callers enforce memory reservations separately.
    fn calculate_video_num_tokens(
        &self,
        _width: u32,
        _height: u32,
        _frames: usize,
    ) -> Option<Result<usize, TransformError>> {
        None
    }

    /// Managed SGLang compact encoding requires an estimate before allocating image tensors.
    fn image_input_elements(&self, _width: u32, _height: u32) -> Option<usize> {
        None
    }

    /// Effective `(patch_size, downsample_ratio)` for startup geometry checks when applicable.
    fn patch_downsample_geometry(&self) -> Option<(usize, usize)> {
        None
    }

    /// Get the model family name for identification.
    fn model_name(&self) -> &'static str;

    /// The one size every image is resized to, or `None` when the size depends on the image.
    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array4;

    use super::*;

    #[test]
    fn video_reservation_keeps_peak_and_restores_after_unwind() {
        use std::{
            panic::{catch_unwind, AssertUnwindSafe},
            sync::atomic::{AtomicUsize, Ordering},
        };

        let charged = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&charged);
        with_video_memory_reservation(
            Some(Arc::new(move |buffer| {
                let bytes = match buffer {
                    VideoBuffer::OutputElements(elements) => elements * 2,
                    VideoBuffer::ScratchBytes(bytes) => bytes,
                };
                observed.fetch_add(bytes, Ordering::Relaxed);
                Ok(())
            })),
            || {
                reserve_video_buffer(VideoBuffer::OutputElements(10)).unwrap();
                reserve_video_buffer(VideoBuffer::ScratchBytes(7)).unwrap();

                let panic = catch_unwind(AssertUnwindSafe(|| {
                    with_video_memory_reservation(None, || {
                        reserve_video_buffer(VideoBuffer::OutputElements(99)).unwrap();
                        panic!("simulated clip failure");
                    });
                }));
                assert!(panic.is_err());

                reserve_video_buffer(VideoBuffer::ScratchBytes(7)).unwrap();
                reserve_video_buffer(VideoBuffer::OutputElements(10)).unwrap();
                reserve_video_buffer(VideoBuffer::OutputElements(13)).unwrap();
                assert_eq!(charged.load(Ordering::Relaxed), 33);
            },
        );
        reserve_video_buffer(VideoBuffer::OutputElements(99)).unwrap();
        assert_eq!(charged.load(Ordering::Relaxed), 33);
    }

    #[test]
    fn test_preprocessed_encoder_inputs_geometry_accessors() {
        let encoder_input = Array4::<f32>::zeros((2, 3, 336, 336));
        let inputs = PreprocessedEncoderInputs::new(
            encoder_input,
            vec![576, 576],
            vec![(640, 480), (800, 600)],
        );

        assert_eq!(inputs.height().unwrap(), 336);
        assert_eq!(inputs.width().unwrap(), 336);
    }
}
