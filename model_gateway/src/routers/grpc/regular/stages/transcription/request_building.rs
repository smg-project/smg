use async_trait::async_trait;
use axum::response::Response;
use openai_protocol::profile::ProviderProfile;
use smg_grpc_client::FormatSetAside;

use crate::routers::{
    error,
    grpc::{
        common::stages::BuildStage,
        context::{
            stage_output, BuildOutput, ExecutionPlanKind, PlanSettings, PreparationOutput,
            RequestContext,
        },
        regular::stages::chat::build_chat_backed_plan,
        spec::{ResponseSpec, TranscriptionResponseSpec},
    },
};

/// Transcription is Regular-only (never built under PD/EPD), so the plan is a single request with
/// no PD metadata.
pub(crate) struct TranscriptionRequestBuildingStage;

impl TranscriptionRequestBuildingStage {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl BuildStage for TranscriptionRequestBuildingStage {
    async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
        let prep = stage_output(
            ctx.state.preparation.take(),
            "TranscriptionRequestBuildingStage::build",
        )?;

        let PreparationOutput::Transcription {
            token_ids,
            processed_messages,
            chat_request,
            format,
            family,
        } = prep
        else {
            debug_assert!(false, "pipeline guarantees Transcription variant");
            return Err(error::internal_error(
                "wrong_preparation_type",
                "Expected Transcription preparation output",
            ));
        };

        let provider = ctx
            .state
            .provider
            .unwrap_or_else(|| ProviderProfile::for_model(&chat_request.model));
        let (plan, stamp) = build_chat_backed_plan(
            ctx,
            &chat_request,
            provider,
            processed_messages.text,
            processed_messages.generation_prompt,
            processed_messages.continued_final_message,
            token_ids,
            None,
            FormatSetAside::default(),
            None,
            false,
            Vec::new(),
            false,
            "transcription-",
            PlanSettings {
                inject_pd_metadata: false,
                plan_kind: ExecutionPlanKind::Single,
            },
        )
        .await?;

        Ok(BuildOutput {
            plan,
            spec: ResponseSpec::Transcription(TranscriptionResponseSpec { format, family }),
            stamp,
        })
    }

    fn name(&self) -> &'static str {
        "TranscriptionRequestBuilding"
    }

    #[cfg(test)]
    fn signature(&self) -> String {
        "TranscriptionRequestBuildingStage".to_string()
    }
}
