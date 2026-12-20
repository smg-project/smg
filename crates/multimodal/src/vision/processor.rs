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
    pub fn height(&self) -> Result<usize, TransformError> {
        dim_for_ndim(self.encoder_input.ndim(), 2, 3, self.encoder_input.shape())
    }

    pub fn width(&self) -> Result<usize, TransformError> {
        dim_for_ndim(self.encoder_input.ndim(), 3, 4, self.encoder_input.shape())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionPreprocessingContext {
    /// Context tokens left for the call's images: context length less prompt text tokens; `None`
    /// sizes each image as if it were alone.
    pub token_budget: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoClipOptions {
    pub sample_fps: f64,
    /// The frames are already scaled except on native SGLang MiniMax, which applies Pillow here.
    pub max_long_side_pixel: Option<u32>,
}

impl VideoClipOptions {
    pub fn sampled_at(sample_fps: f64) -> Self {
        Self {
            sample_fps,
            max_long_side_pixel: None,
        }
    }
}

pub enum VideoBuffer {
    /// Scalar elements in the patch tensor. The caller accounts for wire and assembly copies.
    OutputElements(usize),
    ScratchBytes(usize),
}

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

    fn supports_bf16_batch_cache(&self) -> bool {
        false
    }

    fn emits_pixel_bytes(&self) -> bool {
        false
    }

    /// A frame for a processor that keeps alpha is decoded under TransparencyPolicy::KeepAlpha
    /// whatever the destination engine's own rule.
    fn keeps_alpha(&self) -> bool {
        false
    }

    fn default_mean(&self) -> [f64; 3];

    fn default_std(&self) -> [f64; 3];

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError>;

    fn preprocess_with_context(
        &self,
        images: &[&DynamicImage],
        _context: &VisionPreprocessingContext,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess(images)
    }

    /// `None` when it cannot; the bytes a `Wire` carries are those `preprocess` followed by a write
    /// in `dtype` would produce.
    fn preprocess_wire(
        &self,
        _images: &[&DynamicImage],
        _dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        None
    }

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

    fn preprocess_video_rgb_sampled(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
        _sampling: Option<&VideoSamplingInfo>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_video_rgb(frames, clip)
    }

    /// Calculate the number of vision tokens for a given image size.
    ///
    /// This is used to determine how many placeholder tokens to insert
    /// in the text input before the image has been fully processed. A size
    /// its resize rule refuses is the error the preprocessing reports for it,
    /// never a count of zero or one taken from other settings; the arithmetic
    /// itself cannot fail.
    ///
    /// # Arguments
    /// * `width` - Image width after preprocessing
    /// * `height` - Image height after preprocessing
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError>;

    /// Managed SGLang compact encoding requires an estimate before allocating image tensors.
    fn image_input_elements(&self, _width: u32, _height: u32) -> Option<usize> {
        None
    }

    fn model_name(&self) -> &'static str;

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
