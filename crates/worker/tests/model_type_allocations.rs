//! Allocation pins for `ModelType` `Display` and `Serialize`.

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::fmt::Write as _;

use counting_alloc::calls_of;
use smg_worker::{inference_pool::InferencePoolKey, model_type::ModelType};

const SAMPLES: &[ModelType] = &[
    ModelType::empty(),
    ModelType::EMBED_MODEL,
    ModelType::LLM,
    ModelType::VISION_LLM,
    ModelType::FULL_LLM,
    ModelType::all(),
];

#[test]
fn display_and_serialize_perform_zero_heap_allocations() {
    let mut text = String::with_capacity(256);
    let mut json = Vec::with_capacity(256);

    for &mt in SAMPLES {
        text.clear();
        assert_eq!(
            calls_of(|| {
                write!(&mut text, "{mt}").unwrap();
            }),
            0,
            "Display must not allocate for {mt:?}"
        );
        let expected_names = mt.as_capability_names();
        let expected_text = if expected_names.is_empty() {
            "none".to_string()
        } else {
            expected_names.join(",")
        };
        assert_eq!(text, expected_text, "{mt:?}");

        json.clear();
        assert_eq!(
            calls_of(|| {
                serde_json::to_writer(&mut json, &mt).unwrap();
            }),
            0,
            "Serialize must not allocate for {mt:?}"
        );
        assert_eq!(
            std::str::from_utf8(&json).unwrap(),
            serde_json::to_string(&expected_names).unwrap(),
            "{mt:?}"
        );
    }
}

#[test]
fn inference_pool_key_deserialize_borrows_without_intermediate_string() {
    for (json, ns, name) in [
        ("\"prod/llama\"", "prod", "llama"),
        (
            "\"ml-serving/llama3-70b-instruct.prod.cluster\"",
            "ml-serving",
            "llama3-70b-instruct.prod.cluster",
        ),
    ] {
        let allocs = calls_of(|| {
            let key: InferencePoolKey = serde_json::from_str(json).unwrap();
            assert_eq!(key.namespace(), ns);
            assert_eq!(key.name(), name);
        });
        assert_eq!(
            allocs, 2,
            "deserializing {json} must allocate only namespace and name, not an intermediate String"
        );
    }
}
