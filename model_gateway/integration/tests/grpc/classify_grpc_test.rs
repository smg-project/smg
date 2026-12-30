use mock_worker::config::SchedulerWire;
use openai_protocol::classify::ClassifyResponse;
use serde_json::json;
use smg::{middleware::TenantRequestMeta, tenant::TenantKey};
use smg_worker::identity::basic::RuntimeType;

use super::{read, router_over_mock_worker};

const MODEL: &str = "classify-grpc-test-model";

const INPUT: &str = "Hello world test token system user assistant . Hello";

const PROBS: [f32; 8] = [
    0.124_512_225,
    0.124_633_88,
    0.124_755_64,
    0.124_877_54,
    0.125_243_93,
    0.125_366_3,
    0.125_488_79,
    0.125_121_68,
];

const LABEL: &str = "LABEL_6";

const PROMPT_TOKENS: u32 = 9;

#[tokio::test]
async fn a_classify_answer_has_the_class_of_the_mock_engines_vector_on_each_wire() {
    let tenant = TenantRequestMeta::new(TenantKey::new("classify-grpc-test-tenant"));
    for (wire, runtime) in [
        (SchedulerWire::Vllm, RuntimeType::Vllm),
        (SchedulerWire::Sglang, RuntimeType::Sglang),
    ] {
        let router = router_over_mock_worker(wire, runtime, MODEL).await;
        let request = serde_json::from_value(json!({"model": MODEL, "input": INPUT})).unwrap();
        let body = read(router.route_classify(None, &tenant, request, MODEL)).await;
        let answer: ClassifyResponse = serde_json::from_str(&body).unwrap();
        let [class] = answer.data.as_slice() else {
            panic!("{wire:?}: one class is wanted: {body}");
        };
        assert_eq!(
            (class.label.as_str(), class.num_classes, class.probs.len()),
            (LABEL, 8, PROBS.len()),
            "{wire:?}: {body}"
        );
        for (got, want) in class.probs.iter().zip(PROBS) {
            assert!((got - want).abs() < 1e-6, "{wire:?}: {body}");
        }
        assert_eq!(
            answer.usage.prompt_tokens, PROMPT_TOKENS,
            "{wire:?}: {body}"
        );
    }
}
