use serde_json::json;
use tonic::Code;

use super::*;

fn model_info(role: &str, connector: &str) -> VllmModelInfo {
    VllmModelInfo {
        ec_role: role.to_string(),
        ec_connector: connector.to_string(),
        ..Default::default()
    }
}

fn pixel_carrying_batch(hashes: &[&str]) -> vllm::MultimodalInputs {
    vllm::MultimodalInputs {
        pixel_values: Some(vllm::TensorData::default()),
        mm_hashes: hashes.iter().map(|h| (*h).to_string()).collect(),
        ..Default::default()
    }
}

fn pixel_less_batch(hashes: &[&str]) -> vllm::MultimodalInputs {
    vllm::MultimodalInputs {
        pixel_values: None,
        mm_hashes: hashes.iter().map(|h| (*h).to_string()).collect(),
        ..Default::default()
    }
}

fn req_with(
    primary: Option<vllm::MultimodalInputs>,
    extra: Vec<vllm::MultimodalInputs>,
) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        mm_inputs: primary,
        extra_mm_inputs: extra,
        ..Default::default()
    }
}

#[test]
fn pixel_carrying_and_text_requests_short_circuit_without_consumer_or_params() {
    let non_consumer = model_info("", "");
    let empty_req = req_with(None, Vec::new());
    check_consumer_handoff(&empty_req, &non_consumer, &Value::Null).unwrap();

    let single = req_with(Some(pixel_carrying_batch(&["h1", "h2"])), Vec::new());
    check_consumer_handoff(&single, &non_consumer, &Value::Null).unwrap();

    let multi = req_with(
        Some(pixel_carrying_batch(&["h1"])),
        vec![
            pixel_carrying_batch(&["h2", "h3"]),
            pixel_carrying_batch(&[]),
        ],
    );
    check_consumer_handoff(&multi, &non_consumer, &json!({})).unwrap();
}

#[test]
fn pixel_less_requests_require_consumer_role_and_non_empty_object_params() {
    let mixed = req_with(
        Some(pixel_carrying_batch(&["ok"])),
        vec![pixel_less_batch(&["h1"])],
    );
    let params = json!({"ec_items": [{"mm_hash": "h1", "transfer_id": "t1"}]});

    for role in ["", "ec_producer"] {
        let err = check_consumer_handoff(&mixed, &model_info(role, MOONCAKE_CONNECTOR), &params)
            .unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument);
        assert_eq!(err.message(), HANDLES_SHORT);
    }

    let consumer = model_info("ec_consumer", MOONCAKE_CONNECTOR);
    for bad_params in [Value::Null, json!({}), json!([])] {
        let err = check_consumer_handoff(&mixed, &consumer, &bad_params).unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument);
    }

    check_consumer_handoff(&mixed, &consumer, &params).unwrap();
    check_consumer_handoff(&mixed, &model_info("ec_both", MOONCAKE_CONNECTOR), &params).unwrap();
}

#[test]
fn cpu_connector_validates_every_pixel_less_hash_across_primary_and_extra_batches() {
    let model = model_info("ec_consumer", CPU_CONNECTOR);
    let empty_hashes = req_with(Some(pixel_less_batch(&[])), Vec::new());
    assert_eq!(
        check_consumer_handoff(
            &empty_hashes,
            &model,
            &json!({"h1": {"peer_host": "10.0.0.1", "peer_port": 5600}}),
        )
        .unwrap_err()
        .code(),
        Code::InvalidArgument
    );

    let req = req_with(
        Some(pixel_less_batch(&["h1", "h1"])),
        vec![pixel_less_batch(&["h2"])],
    );
    for bad in [
        json!({"h1": {"peer_host": "10.0.0.1", "peer_port": 5600}}),
        json!({"h1": {"peer_host": "", "peer_port": 5600}, "h2": {"peer_host": "10.0.0.2", "peer_port": 5601}}),
        json!({"h1": {"peer_host": "10.0.0.1", "peer_port": 0}, "h2": {"peer_host": "10.0.0.2", "peer_port": 5601}}),
        json!({"h1": {"peer_host": "10.0.0.1", "peer_port": 65536}, "h2": {"peer_host": "10.0.0.2", "peer_port": 5601}}),
    ] {
        assert_eq!(
            check_consumer_handoff(&req, &model, &bad)
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
    }

    let ok = json!({
        "h1": {"peer_host": "10.0.0.1", "peer_port": 1},
        "h2": {"peer_host": "10.0.0.2", "peer_port": 65535},
    });
    check_consumer_handoff(&req, &model, &ok).unwrap();
}

#[test]
fn mooncake_connector_enforces_exact_duplicate_multiplicity_and_valid_transfer_ids() {
    let model = model_info("ec_consumer", MOONCAKE_CONNECTOR);
    let empty_hashes = req_with(Some(pixel_less_batch(&[])), Vec::new());
    assert_eq!(
        check_consumer_handoff(
            &empty_hashes,
            &model,
            &json!({"ec_items": [{"mm_hash": "h1", "transfer_id": "t1"}]}),
        )
        .unwrap_err()
        .code(),
        Code::InvalidArgument
    );

    let req = req_with(
        Some(pixel_less_batch(&["h1", "h2"])),
        vec![pixel_less_batch(&["h1"])],
    );
    for bad in [
        json!({"other": 1}),
        json!({"ec_items": "not-an-array"}),
        json!({"ec_items": []}),
        json!({"ec_items": [
            {"mm_hash": "h1", "transfer_id": "t1"},
            {"mm_hash": "h2", "transfer_id": "t2"},
        ]}),
        json!({"ec_items": [
            {"mm_hash": "h1", "transfer_id": "t1"},
            {"mm_hash": "h1", "transfer_id": ""},
            {"mm_hash": "h2", "transfer_id": "t2"},
        ]}),
        json!({"ec_items": [
            {"mm_hash": "h1", "transfer_id": "t1"},
            {"mm_hash": "h1", "transfer_id": 123},
            {"mm_hash": "h2", "transfer_id": "t2"},
        ]}),
        json!({"ec_items": [
            {"mm_hash": "h1", "transfer_id": "t1"},
            {"transfer_id": "t2"},
            {"mm_hash": "h2", "transfer_id": "t3"},
        ]}),
    ] {
        assert_eq!(
            check_consumer_handoff(&req, &model, &bad)
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
    }

    let ok = json!({"ec_items": [
        {"mm_hash": "extra", "transfer_id": "t0"},
        {"mm_hash": "h1", "transfer_id": "t1"},
        {"mm_hash": "h2", "transfer_id": "t2"},
        {"mm_hash": "h1", "transfer_id": "t3"},
    ]});
    check_consumer_handoff(&req, &model, &ok).unwrap();

    // Empty-string hash matches when backed by a non-empty transfer_id (parity with base).
    let empty_str_hash = req_with(Some(pixel_less_batch(&[""])), Vec::new());
    check_consumer_handoff(
        &empty_str_hash,
        &model,
        &json!({"ec_items": [{"mm_hash": "", "transfer_id": "t1"}]}),
    )
    .unwrap();
}

#[test]
fn non_mooncake_non_cpu_connector_accepts_any_non_empty_params_object() {
    let model = model_info("ec_consumer", "CustomECConnector");
    let empty_hashes = req_with(Some(pixel_less_batch(&[])), Vec::new());
    check_consumer_handoff(&empty_hashes, &model, &json!({"custom": true})).unwrap();

    let non_empty_hashes = req_with(Some(pixel_less_batch(&["h1", "h2"])), Vec::new());
    check_consumer_handoff(&non_empty_hashes, &model, &json!({"custom": true})).unwrap();

    assert_eq!(
        check_consumer_handoff(&non_empty_hashes, &model, &json!({}))
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}

#[test]
fn mooncake_connector_large_handoff_preserves_exact_multiplicity() {
    let model = model_info("ec_consumer", MOONCAKE_CONNECTOR);
    let primary_hashes: Vec<String> = (0..256).map(|i| format!("h{i}")).collect();
    let extra_hashes: Vec<String> = (0..256).map(|i| format!("h{}", i % 128)).collect();
    let req = vllm::GenerateRequest {
        mm_inputs: Some(vllm::MultimodalInputs {
            pixel_values: None,
            mm_hashes: primary_hashes.clone(),
            ..Default::default()
        }),
        extra_mm_inputs: vec![vllm::MultimodalInputs {
            pixel_values: None,
            mm_hashes: extra_hashes.clone(),
            ..Default::default()
        }],
        ..Default::default()
    };

    let mut items: Vec<Value> = primary_hashes
        .iter()
        .chain(extra_hashes.iter())
        .rev()
        .enumerate()
        .map(|(i, h)| json!({"mm_hash": h, "transfer_id": format!("t{i}")}))
        .collect();
    check_consumer_handoff(&req, &model, &json!({"ec_items": items})).unwrap();

    // Drop one item (one copy of a duplicated hash) -> must reject.
    items.pop();
    assert_eq!(
        check_consumer_handoff(&req, &model, &json!({"ec_items": items}))
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}
