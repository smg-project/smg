use serde_json::json;

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[test]
fn both_budget_spellings_reach_each_http_runtime_in_its_native_field() {
    let top = json!({"thinking_token_budget":0,"custom_params":{"other":1}});
    let nested = json!({"custom_params":{"thinking_budget":0,"other":1}});
    let prefill = BasicWorkerBuilder::new("http://prefill")
        .runtime_type(RuntimeType::Sglang)
        .build();
    for input in [&top, &nested] {
        let sent = serde_json::to_vec(input).unwrap();
        for (runtime, expected) in [
            (RuntimeType::Sglang, &nested),
            (RuntimeType::Vllm, &top),
            (RuntimeType::Trtllm, &top),
            (RuntimeType::Generic, input),
        ] {
            let worker = BasicWorkerBuilder::new("http://worker")
                .runtime_type(runtime)
                .build();
            let bytes = prepare_regular(sent.clone(), Some(0), &worker).unwrap();
            assert_eq!(
                &serde_json::from_slice::<Value>(&bytes).unwrap(),
                expected,
                "{runtime:?}"
            );
            let mut prefill_body = RawBody::parse(&sent).unwrap();
            let mut decode_body = prefill_body.clone();
            prepare_pair(
                Some(0),
                (&mut prefill_body, &prefill),
                (&mut decode_body, &worker),
            )
            .unwrap();
            assert_eq!(serde_json::to_value(&prefill_body).unwrap(), nested);
            assert_eq!(&serde_json::to_value(&decode_body).unwrap(), expected);
        }
    }
}
