use super::*;

#[test]
fn test_softmax_basic() {
    let logits = vec![1.0, 2.0, 3.0];
    let probs = ClassifyResponseProcessingStage::softmax(&logits);

    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);

    assert!(probs[2] > probs[1]);
    assert!(probs[1] > probs[0]);
}

#[test]
fn test_softmax_empty() {
    let probs = ClassifyResponseProcessingStage::softmax(&[]);
    assert!(probs.is_empty());
}

#[test]
fn test_softmax_single() {
    let probs = ClassifyResponseProcessingStage::softmax(&[5.0]);
    assert_eq!(probs.len(), 1);
    assert!((probs[0] - 1.0).abs() < 1e-6);
}

#[test]
fn test_softmax_numerical_stability() {
    // Large values that would overflow without max subtraction
    let logits = vec![1000.0, 1001.0, 1002.0];
    let probs = ClassifyResponseProcessingStage::softmax(&logits);

    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert!(probs[2] > probs[1]);
}

#[test]
fn test_argmax() {
    assert_eq!(ClassifyResponseProcessingStage::argmax(&[0.1, 0.7, 0.2]), 1);
    assert_eq!(
        ClassifyResponseProcessingStage::argmax(&[0.9, 0.05, 0.05]),
        0
    );
    assert_eq!(ClassifyResponseProcessingStage::argmax(&[0.1, 0.1, 0.8]), 2);
}

#[test]
fn test_argmax_tie_takes_the_first_class() {
    let probs = ClassifyResponseProcessingStage::softmax(&[0.5, 3.0, 3.0]);
    assert_eq!(ClassifyResponseProcessingStage::argmax(&probs), 1);
}

#[test]
fn test_argmax_uniform_takes_the_first_class() {
    assert_eq!(ClassifyResponseProcessingStage::argmax(&[0.25; 4]), 0);
}

#[test]
fn test_argmax_nan_row_takes_the_first_class() {
    let probs = ClassifyResponseProcessingStage::softmax(&[1.0, f32::NAN, 0.5]);
    assert!(probs.iter().all(|p| p.is_nan()));
    assert_eq!(ClassifyResponseProcessingStage::argmax(&probs), 0);
}

#[test]
fn test_get_label_with_mapping() {
    let mut id2label = HashMap::new();
    id2label.insert(0, "negative".to_string());
    id2label.insert(1, "positive".to_string());

    assert_eq!(
        ClassifyResponseProcessingStage::get_label(Some(&id2label), 0),
        "negative"
    );
    assert_eq!(
        ClassifyResponseProcessingStage::get_label(Some(&id2label), 1),
        "positive"
    );
    assert_eq!(
        ClassifyResponseProcessingStage::get_label(Some(&id2label), 2),
        "LABEL_2"
    ); // Fallback for unknown
}

#[test]
fn test_get_label_without_mapping() {
    let id2label = HashMap::new();
    assert_eq!(
        ClassifyResponseProcessingStage::get_label(Some(&id2label), 0),
        "LABEL_0"
    );
    assert_eq!(
        ClassifyResponseProcessingStage::get_label(Some(&id2label), 5),
        "LABEL_5"
    );
    assert_eq!(
        ClassifyResponseProcessingStage::get_label(None, 0),
        "LABEL_0"
    );
}

#[tokio::test]
async fn classify_response_uses_requested_models_id2label_on_multi_model_worker() {
    use std::sync::Arc;

    use openai_protocol::{
        model_card::ModelCard,
        worker::{ConnectionMode, RuntimeType, WorkerModels},
    };
    use smg_grpc_client::vllm_proto;
    use smg_worker::identity::basic::Worker;

    use crate::routers::{
        common::{
            attempt_ledger::AttemptLedger,
            placement::{PipelinePin, Stated, WireConstraint},
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::stages::{cache_partition::CachePartitionDemand, ContextRequirements},
            context::{DispatchMetadata, ResponseState, RoutingSnapshot},
            proto_wrapper::ProtoEmbedComplete,
        },
    };

    let run = |worker: Arc<dyn Worker>, model_id: &str| {
        let model_id = model_id.to_owned();
        async move {
            let mut ctx = DispatchContext {
                root_request_id: None,
                request_id: None,
                cache_trace: None,
                attempt: 0,
                ledger: AttemptLedger::default(),
                tried: Vec::new(),
                model_id: model_id.clone(),
                dispatch_model: model_id.clone(),
                streaming: false,
                created: 0,
                headers: None,
                caller: None,
                rate_limit_cell: None,
                routing: RoutingSnapshot {
                    context_requirements: ContextRequirements::default(),
                    routing_text: None,
                    prefill_image_prefix: None,
                    rid: None,
                    cache_namespace: None,
                    needs_vision: false,
                    decode_needs_vision: false,
                    language_model_reads_grids: false,
                    cache_partition: CachePartitionDemand::default(),
                    runtime_pin: None,
                    compiled_reading: false,
                },
                wire: WireConstraint {
                    runtime: RuntimeType::Vllm,
                    connection: ConnectionMode::Grpc,
                    requires_media_refs: false,
                    pipeline: PipelinePin::Any,
                    hints: false,
                    detail: false,
                },
                constraint_decided_on: None,
                tokenizer: None,
                workers: Some(WorkerSelection::Single {
                    worker: worker.into(),
                }),
                pd_stated: Stated::nothing(),
                sticky_key: None,
                clients: None,
                encode_outputs: None,
                encode_watch: None,
                multimodal_inflight: None,
                dispatch: Some(DispatchMetadata {
                    request_id: "req-1".to_owned(),
                    model: model_id,
                    created: 0,
                    weight_version: None,
                    selection: None,
                }),
                load_guards: None,
                pd_prefill_guard: None,
                response: ResponseState {
                    execution_result: Some(ExecutionResult::Embedding {
                        responses: vec![ProtoEmbedComplete::Vllm(vllm_proto::EmbedResponse {
                            embedding: vec![2.0, 1.0],
                            prompt_tokens: 4,
                            ..Default::default()
                        })],
                    }),
                    ..Default::default()
                },
            };
            ClassifyResponseProcessingStage::new()
                .process(&mut ctx, ResponseSpec::Classify)
                .await
                .unwrap();
            let Some(FinalResponse::Classify(resp)) = ctx.response.final_response else {
                panic!("expected Classify response");
            };
            resp.data[0].label.clone()
        }
    };

    let multi: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://clf-multi:9000")
            .models(WorkerModels::from(vec![
                ModelCard::new("model-a")
                    .with_id2label(HashMap::from([(0, "negative".to_owned())])),
                ModelCard::new("model-b")
                    .with_alias("alias-b")
                    .with_id2label(HashMap::from([(0, "spam".to_owned())])),
            ]))
            .build(),
    );
    assert_eq!(run(Arc::clone(&multi), "model-a").await, "negative");
    assert_eq!(run(Arc::clone(&multi), "model-b").await, "spam");
    assert_eq!(run(Arc::clone(&multi), "alias-b").await, "spam");
    assert_eq!(run(Arc::clone(&multi), "unmatched").await, "LABEL_0");

    let single: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://clf-single:9000")
            .model(
                ModelCard::new("model-a")
                    .with_id2label(HashMap::from([(0, "negative".to_owned())])),
            )
            .build(),
    );
    assert_eq!(run(single, "unknown").await, "negative");
}
