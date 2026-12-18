//! Chat, Messages and `count_tokens` share [`resolve_media`] so they reject the same media
//! before rendering. Resolution fetches and preprocesses no media.

use std::sync::Arc;

use axum::response::Response;
use llm_multimodal::{MediaPartOrder, Modality};
use llm_tokenizer::{
    chat_template::ChatTemplateContentFormat,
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
    /// Config resolved with `placeholders`; retained across rendering so a concurrent tokenizer
    /// supersede evicting `tokenizer_id` cannot fail an in-flight request.
    pub(crate) model_config: Option<Arc<MultimodalModelConfig>>,
}

/// Resolve the caller's media plan, placeholders and part order before rendering.
/// Set `record_media` for chat and Messages (including `max_tokens: 0`). Clear it for
/// `count_tokens`. When set, media counts once before any refusal or limit here.
/// `stage` names the caller in logs. Pass the renderer's `has_tools` to check the same template.
///
/// `TemplateText` preserves authored order and calls `plan` only for metrics. It returns no plan.
/// Otherwise an empty plan skips registry lookups. With a usable spec, placeholder preparation
/// applies the engine's advertised per-request limits before any media fetch.
pub(crate) async fn resolve_media(
    components: &SharedComponents,
    model_id: &str,
    tokenizer: &dyn Tokenizer,
    stage: &'static str,
    plan: impl FnOnce() -> MediaPlan,
    record_media: bool,
    has_tools: bool,
) -> Result<ResolvedMedia, Response> {
    let record = |plan: &MediaPlan| {
        for &modality in plan.modalities() {
            Metrics::record_mm_request_media(
                model_id,
                modality,
                plan.count(modality),
                &plan.source_counts(modality),
            );
        }
        // Classify by all media, including non-images. Record zero under `none` for no media.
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
    // Check declared parts before fetching, decoding or sending media. See
    // `ensure_model_accepts_media` for the pixel destination and engine capability rules.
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
    // Bound straight from the lookup: a named `Option` moved from here would
    // keep its slot in this future beside `entry` across both awaits below.
    let Some(entry) = components
        .tokenizer_registry
        .get_by_name(model_id)
        .or_else(|| components.tokenizer_registry.get_by_id(model_id))
    else {
        error!(
            function = stage,
            model = %model_id,
            "Tokenizer entry not found for multimodal processing"
        );
        return Err(error::bad_request(
            "multimodal_config_missing",
            format!("Tokenizer not found for model: {model_id}"),
        ));
    };

    // Drop the limits before the order lookup. This future is inlined into the boxed route and
    // stage futures per request, and its largest state already holds the prepared placeholders.
    let (placeholders, model_config) = {
        let engine_limits = multimodal::engine_item_limits(&components.worker_registry, model_id);
        multimodal::prepare_placeholder_tokens(
            &plan,
            model_id,
            tokenizer,
            mm_components,
            &entry.id,
            &entry.source,
            &engine_limits,
            |format| multimodal::fleet_reads_format(&components.worker_registry, model_id, format),
        )
        .await
    }
    .map_err(|e| {
        // Only `RequestRefusal` warrants marking the response as reported, even among 400s.
        if multimodal::RequestRefusal::is(&e) {
            warn!(
                function = stage,
                model = %model_id,
                error = %format!("{e:#}"),
                "Failed to prepare the multimodal prompt plan"
            );
            return reported(invalid_multimodal_request(e));
        }
        // Log the full chain for the file, token or hub details omitted from generic 5xx responses.
        error!(
            function = stage,
            model = %model_id,
            error = %format!("{e:#}"),
            "Failed to prepare the multimodal prompt plan"
        );
        // Unclassified failures get 400 even for local setup errors (see `DeploymentFault`).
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
    let media_order =
        multimodal::resolve_media_part_order(model_id, tokenizer, mm_components, &model_config);

    Ok(ResolvedMedia {
        media_order,
        media: Some(MediaContext {
            plan,
            placeholders,
            components: Arc::clone(mm_components),
            tokenizer_id: entry.id,
            tokenizer_source: entry.source,
            model_config: Some(model_config),
        }),
    })
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/resolve/tests.rs"]
mod tests;
