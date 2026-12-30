use super::*;

#[test]
fn every_side_and_phase_has_its_own_code_and_words() {
    let table = [
        (
            PdSide::Prefill,
            SidePhase::Start,
            "prefill_worker_failed_to_start",
        ),
        (
            PdSide::Decode,
            SidePhase::Start,
            "decode_worker_failed_to_start",
        ),
        (PdSide::Prefill, SidePhase::Silent, "prefill_worker_silent"),
        (PdSide::Decode, SidePhase::Silent, "decode_worker_silent"),
        (PdSide::Prefill, SidePhase::Stream, "prefill_stream_error"),
        (PdSide::Decode, SidePhase::Stream, "decode_stream_error"),
    ];
    let mut codes = Vec::new();
    for side in [PdSide::Prefill, PdSide::Decode] {
        for phase in [SidePhase::Start, SidePhase::Silent, SidePhase::Stream] {
            let expected = table
                .iter()
                .find(|(s, p, _)| *s == side && *p == phase)
                .map(|(_, _, code)| *code)
                .expect("every side and phase is in the table");
            let code = side.code(phase);
            assert_eq!(code, expected);
            assert!(
                code.starts_with(side.name()),
                "{code} names {}",
                side.name()
            );
            let words = side.description(phase);
            assert!(
                words.to_ascii_lowercase().starts_with(side.name()),
                "{words:?} names {}",
                side.name()
            );
            codes.push(code);
        }
    }
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes.len(), 6, "six distinct codes");
}

#[tokio::test]
async fn the_answer_is_the_shared_envelope_under_the_failures_own_status() {
    let response = PdSide::Decode.answer(
        SidePhase::Start,
        StatusCode::SERVICE_UNAVAILABLE,
        "the engine is busy",
    );
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response
            .headers()
            .get(error::HEADER_X_SMG_ERROR_CODE)
            .and_then(|value| value.to_str().ok()),
        Some("decode_worker_failed_to_start")
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(body["error"]["code"], "decode_worker_failed_to_start");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(
        body["error"]["message"],
        "Decode worker failed to start: the engine is busy"
    );
}

#[tokio::test]
async fn a_deregistered_response_names_its_side_and_deregistration_or_replacement() {
    use smg_worker::identity::basic::WorkerType;

    use crate::routers::grpc::{
        backend_client::BasicWorkerBuilder, utils::error_reason_for_response,
    };

    for (side, worker_type, code, message) in [
        (
            PdSide::Decode,
            WorkerType::Decode,
            "decode_worker_failed_to_start",
            "Decode worker failed to start: selected decode worker was deregistered or replaced",
        ),
        (
            PdSide::Prefill,
            WorkerType::Prefill,
            "prefill_worker_failed_to_start",
            "Prefill worker failed to start: selected prefill worker was deregistered or replaced",
        ),
    ] {
        let worker = BasicWorkerBuilder::new("http://127.0.0.1:9001")
            .worker_type(worker_type)
            .build();
        let response = deregistered_response(side, &worker);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let reason = error_reason_for_response(&response);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(body["error"]["code"], code);
        assert_eq!(body["error"]["message"], message);
        assert_eq!(reason, metrics_labels::REASON_NO_AVAILABLE_WORKERS);
    }
}
