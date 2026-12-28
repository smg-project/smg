use super::*;
use crate::routers::grpc::mode::Mode;

impl RequestPipeline {
    fn signature(&self) -> String {
        format!(
            "{}|encode={}|{}",
            self.stages.worker_selection.signature(),
            self.stages.encode.is_some(),
            self.stages.request_building.signature(),
        )
    }
}

/// Hand-transcribed on purpose: do not regenerate from `build()` output, or this guards nothing.
fn golden(endpoint: Endpoint, mode: Mode) -> (String, &'static str) {
    const REGULAR: &str = metrics_labels::BACKEND_REGULAR;
    const PD: &str = metrics_labels::BACKEND_PD;
    let (selection, inject, plan, backend) = match mode {
        Mode::Regular => ("Regular", "false", "Single", REGULAR),
        Mode::PrefillDecode => ("PrefillDecode", "true", "PrefillDecode", PD),
        Mode::EncodePrefillDecode => ("EncodePrefillDecode", "false", "EncodePrefillDecode", PD),
    };
    let encode = matches!(mode, Mode::EncodePrefillDecode);
    let build = match endpoint {
        Endpoint::Chat => format!(
            "ChatGenerateRequestBuildingStage(ChatRequestBuildingStage(inject_pd_metadata={inject}, {plan}), GenerateRequestBuildingStage(inject_pd_metadata={inject}, {plan}))"
        ),
        Endpoint::Messages => {
            format!("MessageRequestBuildingStage(inject_pd_metadata={inject}, {plan})")
        }
        Endpoint::Completion => {
            format!("CompletionRequestBuildingStage(inject_pd_metadata={inject}, {plan})")
        }
        Endpoint::Embeddings | Endpoint::Classify => {
            "EmbeddingRequestBuildingStage".to_string()
        }
        Endpoint::Transcription => "TranscriptionRequestBuildingStage".to_string(),
        Endpoint::Decisions => "DecisionsRequestBuildingStage".to_string(),
    };
    (
        format!("WorkerSelectionStage({selection})|encode={encode}|{build}"),
        backend,
    )
}

fn assert_parity(endpoint: Endpoint, mode: Mode, deps: &PipelineDeps) {
    let (expected_sig, expected_backend) = golden(endpoint, mode);
    let built = RequestPipeline::build(endpoint, mode, deps)
        .unwrap_or_else(|| panic!("build({endpoint:?}, {mode:?}) should be valid"));
    assert_eq!(
        built.signature(),
        expected_sig,
        "construction parity for {endpoint:?}/{mode:?}"
    );
    assert_eq!(
        built.backend_type, expected_backend,
        "backend_type parity for {endpoint:?}/{mode:?}"
    );
    assert_eq!(built.mode, mode, "mode parity for {endpoint:?}/{mode:?}");
}

#[test]
fn build_matches_frozen_goldens() {
    let deps = PipelineDeps::test_default();

    for endpoint in [Endpoint::Chat, Endpoint::Messages, Endpoint::Completion] {
        for mode in [
            Mode::Regular,
            Mode::PrefillDecode,
            Mode::EncodePrefillDecode,
        ] {
            assert_parity(endpoint, mode, &deps);
        }
    }

    for endpoint in [
        Endpoint::Embeddings,
        Endpoint::Classify,
        Endpoint::Transcription,
        Endpoint::Decisions,
    ] {
        assert!(
            RequestPipeline::build(endpoint, Mode::PrefillDecode, &deps).is_none(),
            "{endpoint:?} PD must be invalid"
        );
        assert!(
            RequestPipeline::build(endpoint, Mode::EncodePrefillDecode, &deps).is_none(),
            "{endpoint:?} EPD must be invalid"
        );
        assert_parity(endpoint, Mode::Regular, &deps);
    }
}
