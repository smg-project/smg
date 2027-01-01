//! Allocation pins for `ModelType` and `pd::encode::prepared_contract`.

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::fmt::Write as _;

use counting_alloc::calls_of;
use smg_worker::{
    model_type::ModelType,
    pd::{
        encode::prepared_contract,
        prepared_input::{PreparedInputCapability, LAYOUT, VERSION},
    },
    worker::WorkerType,
};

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

fn populated_capability(role: &str) -> PreparedInputCapability {
    let mut cap = PreparedInputCapability::default();
    cap.version = VERSION;
    cap.role = role.into();
    cap.model_revision = "revision-a".into();
    cap.processor_contract = "processor-a".into();
    cap.layout_contract = LAYOUT.into();
    cap.embedding_dtype = "float16".into();
    cap.kv_backend = "mooncake".into();
    cap.embedding_backend = "embeddings-a".into();
    cap.topology_contract = "single-host-tp1".into();
    cap.bootstrap_host = "10.0.0.1".into();
    cap.bootstrap_port = 8998;
    cap.receive_endpoint = "tcp://10.0.0.1:9000".into();
    cap.tp_size = 1;
    cap.ready = true;
    cap.supported_layouts = vec![LAYOUT.into()];
    cap
}

#[test]
fn prepared_contract_regular_and_decode_workers_do_not_allocate() {
    let encoder = populated_capability("encoder");
    let prefill = populated_capability("prefill");
    let decode = populated_capability("decode");

    for cap in [&encoder, &prefill, &decode] {
        for kind in [WorkerType::Regular, WorkerType::Decode] {
            let mut result = None;
            let calls = calls_of(|| {
                result = prepared_contract(cap, kind);
            });
            assert_eq!(result, None, "role={} kind={kind:?}", cap.role);
            assert_eq!(
                calls, 0,
                "role={} kind={kind:?} must not allocate",
                cap.role
            );
        }
    }
}

#[test]
fn prepared_contract_active_encode_and_prefill_preallocate_exact_contract_string() {
    let expected = "10:revision-a;11:processor-a;7:float16;12:embeddings-a;";
    for (role, kind) in [
        ("encoder", WorkerType::Encode),
        ("prefill", WorkerType::Prefill),
    ] {
        let cap = populated_capability(role);
        let mut contract = None;
        let calls = calls_of(|| {
            contract = prepared_contract(&cap, kind);
        });
        let text = contract.expect("valid capability must yield a contract");
        assert_eq!(text, expected, "kind={kind:?}");
        assert_eq!(
            text.capacity(),
            text.len(),
            "kind={kind:?} contract string should be preallocated to exact byte length"
        );
        // 10 non-empty String fields + Vec buffer + 1 Vec element String = 12 clone allocs + 1 output String.
        assert_eq!(
            calls, 13,
            "kind={kind:?} should allocate only the capability clone and one exact output string"
        );
    }
}
