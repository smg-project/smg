//! Chat, Messages and `count_tokens` share [`resolve_media`] so they reject the same media
//! before rendering. Resolution fetches and preprocesses no media.

use std::sync::Arc;

use axum::response::Response;
use llm_multimodal::{MediaPartOrder, Modality};
use llm_tokenizer::{
    chat_template::ChatTemplateContentFormat,
    registry::TokenizerEntry,
    traits::{MediaHandling, Tokenizer},
};
use openai_protocol::worker::MmProcessingMode;
use smg_worker::identity::basic::WorkerType;
use tracing::{error, warn};

use crate::{
    observability::metrics::Metrics,
    routers::{
        error,
        grpc::{
            context::SharedComponents,
            multimodal::{
                self, invalid_multimodal_request, MediaPlan, MultimodalComponents,
                MultimodalModelConfig, PlaceholderTokens,
            },
            utils::reported,
        },
    },
};

pub(crate) struct ResolvedMedia {
    /// Without media, `MediaFirst` (`Authored` for `TemplateText`) leaves text order unchanged.
    pub(crate) media_order: MediaPartOrder,
    pub(crate) media: Option<MediaContext>,
}

impl ResolvedMedia {
    pub(crate) fn placeholders(&self) -> Option<&PlaceholderTokens> {
        self.media.as_ref().map(|media| &media.placeholders)
    }
}

pub(crate) struct MediaContext {
    pub(crate) plan: MediaPlan,
    pub(crate) placeholders: PlaceholderTokens,
    pub(crate) components: Arc<MultimodalComponents>,
    pub(crate) tokenizer_id: String,
    pub(crate) tokenizer_source: String,
    /// Retained across rendering so evicting `tokenizer_id` cannot fail the request.
    pub(crate) model_config: Option<Arc<MultimodalModelConfig>>,
}

pub(crate) fn resolve_empty_media(
    model_id: &str,
    tokenizer: &dyn Tokenizer,
    record_media: bool,
) -> ResolvedMedia {
    if record_media {
        Metrics::record_mm_request_images(model_id, "none", 0);
    }
    let media_order =
        if tokenizer.renderer_capabilities().media_handling == MediaHandling::TemplateText {
            MediaPartOrder::Authored
        } else {
            MediaPartOrder::MediaFirst
        };
    ResolvedMedia {
        media_order,
        media: None,
    }
}

/// Set `record_media` for chat and Messages (including `max_tokens: 0`); clear it for
/// `count_tokens`. Uses the caller's single [`TokenizerEntry`] snapshot without re-reading
/// `tokenizer_registry`.
pub(crate) async fn resolve_media(
    components: &SharedComponents,
    model_id: &str,
    tokenizer_entry: TokenizerEntry,
    stage: &'static str,
    plan: impl FnOnce() -> MediaPlan,
    record_media: bool,
    has_tools: bool,
) -> Result<ResolvedMedia, Response> {
    let TokenizerEntry {
        id: tokenizer_id,
        source: tokenizer_source,
        tokenizer,
        ..
    } = tokenizer_entry;
    let record = |plan: &MediaPlan| {
        for &modality in plan.modalities() {
            Metrics::record_mm_request_media(
                model_id,
                modality,
                plan.count(modality),
                &plan.source_counts(modality),
            );
        }
        Metrics::record_mm_request_images(
            model_id,
            plan.source_class(),
            plan.count(Modality::Image),
        );
    };
    let media_handling = tokenizer.renderer_capabilities().media_handling;
    if media_handling == MediaHandling::TemplateText {
        if record_media {
            record(&plan());
        }
        return Ok(ResolvedMedia {
            media_order: MediaPartOrder::Authored,
            media: None,
        });
    }
    let plan = plan();
    if record_media {
        record(&plan);
    }
    if media_handling == MediaHandling::TextOnly && !plan.is_empty() {
        return Err(error::bad_request(
            "multimodal_not_supported",
            "The Python chat renderer supports text messages only",
        ));
    }
    let router_processes = components
        .multimodal
        .as_ref()
        .is_some_and(|mm_components| mm_components.processing == MmProcessingMode::Router);
    let pixels_go_to = components
        .multimodal
        .as_ref()
        .map_or(WorkerType::Regular, |mm_components| {
            mm_components.pixels_go_to
        });
    multimodal::ensure_model_accepts_media(
        &components.worker_registry,
        model_id,
        &plan,
        router_processes,
        pixels_go_to,
    )?;
    if plan.is_empty() {
        return Ok(ResolvedMedia {
            media_order: MediaPartOrder::MediaFirst,
            media: None,
        });
    }
    let Some(mm_components) = components.multimodal.as_ref() else {
        error!(
            function = stage,
            "Multimodal content detected but multimodal components not initialized"
        );
        return Err(error::bad_request(
            "multimodal_not_supported",
            "Multimodal content detected but multimodal processing is not available",
        ));
    };

    // Drop the limits before the order lookup. This future is inlined into the boxed route and
    // stage futures per request, and its largest state already holds the prepared placeholders.
    let (placeholders, model_config) = {
        let engine_limits = multimodal::engine_item_limits(&components.worker_registry, model_id);
        multimodal::prepare_placeholder_tokens(
            &plan,
            model_id,
            tokenizer.as_ref(),
            mm_components,
            &tokenizer_id,
            &tokenizer_source,
            &engine_limits,
            |format| multimodal::fleet_reads_format(&components.worker_registry, model_id, format),
        )
        .await
    }
    .map_err(|e| {
        if multimodal::RequestRefusal::is(&e) {
            warn!(
                function = stage,
                model = %model_id,
                error = %format!("{e:#}"),
                "Failed to prepare the multimodal prompt plan"
            );
            return reported(invalid_multimodal_request(e));
        }
        error!(
            function = stage,
            model = %model_id,
            error = %format!("{e:#}"),
            "Failed to prepare the multimodal prompt plan"
        );
        multimodal::config_unavailable_response(&e).unwrap_or_else(|| {
            if multimodal::DeploymentFault::is(&e) {
                multimodal::preparation_fault_response()
            } else {
                invalid_multimodal_request(e)
            }
        })
    })?;
    // Without a usable spec, a parts template can write the engine's placeholders itself.
    // A string template relies on the gateway, which has no anchors for the worker's media.
    if placeholders.is_worker_only()
        && tokenizer.chat_template_content_format_for_request(has_tools)
            == ChatTemplateContentFormat::String
    {
        let modalities = plan
            .modalities()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(error::bad_request(
            "multimodal_not_supported",
            format!(
                "{modalities} input is not supported by model '{model_id}': its chat template \
                 takes text content only and the gateway writes no media placeholder for this \
                 model"
            ),
        ));
    }
    let media_order = multimodal::resolve_media_part_order(
        model_id,
        tokenizer.as_ref(),
        mm_components,
        &model_config,
    );

    Ok(ResolvedMedia {
        media_order,
        media: Some(MediaContext {
            plan,
            placeholders,
            components: Arc::clone(mm_components),
            tokenizer_id,
            tokenizer_source,
            model_config: Some(model_config),
        }),
    })
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/resolve/tests.rs"]
mod tests;
