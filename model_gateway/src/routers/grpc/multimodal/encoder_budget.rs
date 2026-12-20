//! An engine never schedules an item above its encoder budget and the request hangs silently, so
//! the pipeline refuses such precomputed items itself.

use std::{fmt, sync::Arc};

use llm_multimodal::{
    EncoderDtype, ImageFrame, MediaConnectorError, MediaItemInfo, Modality, TransformError,
    VisionPreProcessor,
};
use smg_worker::identity::basic::Worker;

use super::capability::media_facts;
use crate::routers::common::snapshot::WorkerRegistry;

/// The vLLM servicer's `GetServerInfo.mm_encoder_budget`, in feature tokens.
const MM_ENCODER_BUDGET_LABEL: &str = "mm_encoder_budget";

pub(crate) const ITEM_OVER_ENCODER_BUDGET_CODE: &str = "multimodal_item_too_large";

fn worker_encoder_budget(worker: &dyn Worker) -> Option<usize> {
    worker
        .metadata()
        .spec
        .labels
        .get(MM_ENCODER_BUDGET_LABEL)
        .and_then(|label| label.trim().parse::<usize>().ok())
        .filter(|&budget| budget > 0)
}

/// Health is ignored so a health flap does not move a model's bound request to request; `None`
/// leaves an item's size to the engine.
pub(crate) fn engine_encoder_budget(registry: &WorkerRegistry, model_id: &str) -> Option<usize> {
    media_facts(registry, model_id, |facts| facts.encoder_budget)
}

pub(super) fn encoder_budget_over(workers: &[Arc<dyn Worker>]) -> Option<usize> {
    workers
        .iter()
        .filter_map(|worker| worker_encoder_budget(worker.as_ref()))
        .min()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ItemOverEncoderBudget {
    pub(crate) modality: Modality,
    /// The item's place among the request's items of its modality, from 1.
    pub(crate) position: usize,
    pub(crate) count: usize,
    pub(crate) feature_tokens: usize,
    pub(crate) sampled_frames: Option<usize>,
    pub(crate) budget: usize,
}

impl ItemOverEncoderBudget {
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error
            .chain()
            .any(|cause| cause.downcast_ref::<Self>().is_some())
    }
}

impl fmt::Display for ItemOverEncoderBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} item {} of {} is {} feature tokens",
            self.modality, self.position, self.count, self.feature_tokens
        )?;
        if let Some(frames) = self.sampled_frames {
            write!(f, " ({frames} sampled frames)")?;
        }
        write!(
            f,
            ", above the {}-token encoder budget the engine can place for one item; {}",
            self.budget,
            match self.modality {
                Modality::Video => "sample fewer frames (a lower fps) or send a shorter clip",
                Modality::Audio => "send a shorter clip",
                _ => "send a smaller image",
            }
        )
    }
}

impl std::error::Error for ItemOverEncoderBudget {}

pub(crate) fn check_item_feature_budget(
    modality: Modality,
    feature_token_counts: &[usize],
    items: &[MediaItemInfo],
    budget: Option<usize>,
) -> Result<(), ItemOverEncoderBudget> {
    let Some(budget) = budget else {
        return Ok(());
    };
    match feature_token_counts
        .iter()
        .position(|&tokens| tokens > budget)
    {
        None => Ok(()),
        Some(index) => Err(ItemOverEncoderBudget {
            modality,
            position: index + 1,
            count: feature_token_counts.len(),
            feature_tokens: feature_token_counts[index],
            sampled_frames: items
                .get(index)
                .and_then(|item| item.video_sampling.as_ref())
                .map(|sampling| sampling.frame_indices.len()),
            budget,
        }),
    }
}

/// A size the processor's rule refuses is not counted: the first one, in request order, is handed
/// back, so the caller refuses it in the preprocessing's own words.
pub(crate) fn check_image_size_feature_budget(
    processor: &dyn VisionPreProcessor,
    images: &[Arc<ImageFrame>],
    budget: Option<usize>,
) -> Result<Option<TransformError>, ItemOverEncoderBudget> {
    let mut refused = None;
    for (index, image) in images.iter().enumerate() {
        let size = image.size();
        match processor.calculate_num_tokens(size.width, size.height) {
            Ok(feature_tokens) => {
                if let Some(budget) = budget.filter(|budget| feature_tokens > *budget) {
                    return Err(ItemOverEncoderBudget {
                        modality: Modality::Image,
                        position: index + 1,
                        count: images.len(),
                        feature_tokens,
                        sampled_frames: None,
                        budget,
                    });
                }
            }
            Err(error) if refused.is_none() && size.width != 0 && size.height != 0 => {
                refused = Some(error);
            }
            Err(_) => {}
        }
    }
    Ok(refused)
}

/// The longest message the gRPC framing carries: its length prefix is four bytes, and tonic
/// refuses a longer one on whichever side encodes it (`Cannot return body with more than 4GB`).
pub(crate) const WIRE_MESSAGE_CAP: usize = u32::MAX as usize;

pub(crate) fn check_image_wire_cap(
    processor: &dyn VisionPreProcessor,
    images: &[Arc<ImageFrame>],
    wire_dtype: Option<EncoderDtype>,
    cap: Option<usize>,
) -> Result<(), MediaConnectorError> {
    let Some(cap) = cap else {
        return Ok(());
    };
    let element_size = wire_dtype.map_or_else(
        || if processor.emits_pixel_bytes() { 1 } else { 2 },
        EncoderDtype::element_size,
    );
    let bytes = images
        .iter()
        .filter_map(|image| {
            let size = image.size();
            processor.image_input_elements(size.width, size.height)
        })
        .fold(0usize, |total, elements| {
            total.saturating_add(elements.saturating_mul(element_size))
        });
    if bytes > cap {
        return Err(MediaConnectorError::PixelsOverWireCap { bytes, limit: cap });
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/encoder_budget/tests.rs"]
mod tests;
