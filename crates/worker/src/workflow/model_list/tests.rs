//! Preservation and validation of upstream model objects.

use super::*;

/// Duplicate metadata follows the first identity entry; oversized caches are
/// omitted without losing the identity used to register the worker.
#[test]
fn model_metadata_cache_is_bounded_and_first_wins() {
    use serde_json::json;
    let models: ModelsResponse = serde_json::from_value(json!({"data": [
        {"id": "served", "root": "first", "max_model_len": 4096},
        {"id": "served", "root": "second", "max_model_len": 8192}
    ]}))
    .unwrap();
    let mut labels = HashMap::new();
    models.record_model_objects(&mut labels);
    let cached: serde_json::Value = serde_json::from_str(&labels[MODEL_OBJECTS_LABEL]).unwrap();
    assert_eq!(cached["served"]["root"], "first");
    assert_eq!(cached["served"]["max_model_len"], 4096);
    let oversized: ModelsResponse = serde_json::from_value(json!({"data": [
        {"id": "served", "extra": "x".repeat(MAX_MODEL_OBJECTS_BYTES)}
    ]}))
    .unwrap();
    oversized.record_model_objects(&mut labels);
    assert!(!labels.contains_key(MODEL_OBJECTS_LABEL));
    assert_eq!(oversized.data[0].id.as_deref(), Some("served"));
}

/// Engines may supply only one identity field; filtering empty siblings
/// must preserve those partial objects without inventing missing fields.
#[test]
fn model_metadata_preserves_each_supported_partial_identity() {
    use serde_json::json;

    for entry in [
        json!({"id": "served"}),
        json!({"owned_by": "vllm"}),
        json!({"root": "org/checkpoint"}),
        json!({"max_model_len": 4096}),
    ] {
        let models: ModelsResponse =
            serde_json::from_value(json!({"data": [{}, entry.clone(), {}]})).unwrap();
        assert_eq!(models.data.len(), 1);
        assert_eq!(models.data[0].model_object, entry);
    }
}
