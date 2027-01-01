#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use counting_alloc::calls_of;
use smg_worker::{
    pd::{
        encode::prepared_contract,
        prepared_input::{PreparedInputCapability, LAYOUT, VERSION},
    },
    worker::WorkerType,
};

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
fn regular_and_decode_workers_do_not_allocate() {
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
fn active_encode_and_prefill_preallocate_exact_contract_string() {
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
