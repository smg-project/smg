use std::sync::Arc;

use super::*;
use crate::{
    identity::builder::BasicWorkerBuilder,
    worker::{RuntimeType, WorkerType},
};

const ALL_MODES: [PdPairingMode; 3] = [
    PdPairingMode::Off,
    PdPairingMode::Lenient,
    PdPairingMode::Strict,
];

fn cap_json(cap: &PreparedInputCapability) -> String {
    serde_json::json!({
        "version": cap.version,
        "role": cap.role,
        "model_revision": cap.model_revision,
        "processor_contract": cap.processor_contract,
        "layout_contract": cap.layout_contract,
        "embedding_dtype": cap.embedding_dtype,
        "kv_backend": cap.kv_backend,
        "embedding_backend": cap.embedding_backend,
        "topology_contract": cap.topology_contract,
        "bootstrap_host": cap.bootstrap_host,
        "bootstrap_port": cap.bootstrap_port,
        "receive_endpoint": cap.receive_endpoint,
        "tp_size": cap.tp_size,
        "ready": cap.ready,
    })
    .to_string()
}

fn make_worker(
    url: &str,
    worker_type: WorkerType,
    runtime: RuntimeType,
    model_id: &str,
    pairing_key: Option<&str>,
    pairing_protocol: Option<&str>,
    cap: Option<&PreparedInputCapability>,
) -> Arc<dyn Worker> {
    let mut b: BasicWorkerBuilder = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .runtime_type(runtime)
        .label("model_id", model_id);
    if let Some(key) = pairing_key {
        b = b.label(PAIRING_KEY_LABEL, key);
    }
    if let Some(protocol) = pairing_protocol {
        b = b.label("pairing_protocol", protocol);
    }
    if let Some(cap) = cap {
        b = b.label(CAPABILITY_LABEL, cap_json(cap));
    }
    Arc::new(b.build())
}

fn make_cap(
    role: &str,
    model_rev: &str,
    embedding_backend: &str,
    kv_backend: &str,
) -> PreparedInputCapability {
    PreparedInputCapability {
        model_revision: model_rev.into(),
        embedding_backend: embedding_backend.into(),
        kv_backend: kv_backend.into(),
        ..capability(role)
    }
}

fn reference_pipeline_ready(
    encoders: &[&dyn Worker],
    prefills: &[&dyn Worker],
    decodes: &[&dyn Worker],
    mode: PdPairingMode,
) -> bool {
    encoders.iter().any(|&e| {
        prefills.iter().any(|&p| {
            decodes.iter().any(|&d| {
                pipeline_fits(e, p, d) && p.pd_pairing().mismatch(d.pd_pairing(), mode).is_none()
            })
        })
    })
}

fn as_refs(workers: &[Arc<dyn Worker>]) -> Vec<&dyn Worker> {
    workers.iter().map(Arc::as_ref).collect()
}

#[test]
fn pipeline_ready_matches_cubic_reference_across_empty_singleton_and_partial_pools() {
    let enc_a = make_worker(
        "grpc://e-a:1",
        WorkerType::Encode,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        None,
        Some(&make_cap("encoder", "rev-a", "emb-a", "kv-a")),
    );
    let pre_a = make_worker(
        "grpc://p-a:1",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        Some("proto-v1"),
        Some(&make_cap("prefill", "rev-a", "emb-a", "kv-a")),
    );
    let dec_a = make_worker(
        "grpc://d-a:1",
        WorkerType::Decode,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        Some("proto-v1"),
        Some(&make_cap("decode", "rev-a", "emb-other", "kv-a")),
    );

    let (e_a, p_a, d_a) = (enc_a.as_ref(), pre_a.as_ref(), dec_a.as_ref());

    for mode in ALL_MODES {
        for (es, ps, ds) in [
            (&[][..], &[][..], &[][..]),
            (&[][..], &[p_a][..], &[d_a][..]),
            (&[e_a][..], &[][..], &[d_a][..]),
            (&[e_a][..], &[p_a][..], &[][..]),
            (&[e_a][..], &[p_a][..], &[d_a][..]),
        ] {
            assert_eq!(
                pipeline_ready(es, ps, ds, mode),
                reference_pipeline_ready(es, ps, ds, mode),
                "mode={mode:?} lens=({},{},{})",
                es.len(),
                ps.len(),
                ds.len()
            );
        }
        assert!(pipeline_ready(&[e_a], &[p_a], &[d_a], mode));
    }

    // Split-prefill trap: p_only_e matches encoder only (wrong kv_backend), p_only_d matches
    // decode only (wrong embedding_backend). No single prefill bridges both sides.
    let pre_only_e = make_worker(
        "grpc://p-e:1",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        None,
        Some(&make_cap("prefill", "rev-a", "emb-a", "kv-b")),
    );
    let pre_only_d = make_worker(
        "grpc://p-d:1",
        WorkerType::Prefill,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        None,
        Some(&make_cap("prefill", "rev-a", "emb-b", "kv-a")),
    );
    for mode in ALL_MODES {
        assert!(!pipeline_ready(
            &[e_a],
            &[pre_only_e.as_ref(), pre_only_d.as_ref()],
            &[d_a],
            mode,
        ));
        assert!(pipeline_ready(
            &[e_a],
            &[pre_only_e.as_ref(), pre_only_d.as_ref(), p_a],
            &[d_a],
            mode,
        ));
    }

    // Disjoint models (rev-b) vs shared models (rev-a) and pairing-mode sensitivity.
    let enc_b = make_worker(
        "grpc://e-b:1",
        WorkerType::Encode,
        RuntimeType::Sglang,
        "model-b",
        Some("key-b"),
        None,
        Some(&make_cap("encoder", "rev-b", "emb-a", "kv-a")),
    );
    let dec_b = make_worker(
        "grpc://d-b:1",
        WorkerType::Decode,
        RuntimeType::Sglang,
        "model-b",
        Some("key-b"),
        None,
        Some(&make_cap("decode", "rev-b", "emb-a", "kv-a")),
    );
    let dec_one_sided = make_worker(
        "grpc://d-exp:1",
        WorkerType::Decode,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        None,
        Some(&make_cap("decode", "rev-a", "emb-a", "kv-a")),
    );
    for mode in ALL_MODES {
        assert!(!pipeline_ready(&[enc_b.as_ref()], &[p_a], &[d_a], mode));
        assert!(!pipeline_ready(&[e_a], &[p_a], &[dec_b.as_ref()], mode));
        assert_eq!(
            pipeline_ready(&[e_a], &[p_a], &[dec_one_sided.as_ref()], mode),
            reference_pipeline_ready(&[e_a], &[p_a], &[dec_one_sided.as_ref()], mode),
            "one-sided pairing_protocol mode={mode:?}"
        );
    }
    assert!(pipeline_ready(
        &[e_a],
        &[p_a],
        &[dec_one_sided.as_ref()],
        PdPairingMode::Lenient
    ));
    assert!(!pipeline_ready(
        &[e_a],
        &[p_a],
        &[dec_one_sided.as_ref()],
        PdPairingMode::Strict
    ));
}

#[test]
fn pipeline_ready_matches_cubic_reference_across_diverse_subsets() {
    let encoders = vec![
        make_worker(
            "grpc://e0:1",
            WorkerType::Encode,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("encoder", "rev-0", "emb-0", "kv-0")),
        ),
        make_worker(
            "grpc://e1:1",
            WorkerType::Encode,
            RuntimeType::Sglang,
            "m1",
            Some("k1"),
            None,
            Some(&make_cap("encoder", "rev-1", "emb-1", "kv-1")),
        ),
        make_worker(
            "grpc://e2:1",
            WorkerType::Encode,
            RuntimeType::Vllm,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("encoder", "rev-0", "emb-0", "kv-0")),
        ),
        make_worker(
            "grpc://e3:1",
            WorkerType::Encode,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            None,
        ),
        make_worker(
            "grpc://e4:1",
            WorkerType::Encode,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("encoder", "rev-0", "emb-1", "kv-0")),
        ),
    ];
    let prefills = vec![
        make_worker(
            "grpc://p0:1",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("prefill", "rev-0", "emb-0", "kv-0")),
        ),
        make_worker(
            "grpc://p1:1",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("prefill", "rev-0", "emb-0", "kv-1")),
        ),
        make_worker(
            "grpc://p2:1",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            "m0",
            Some("k1"),
            None,
            Some(&make_cap("prefill", "rev-0", "emb-1", "kv-0")),
        ),
        make_worker(
            "grpc://p3:1",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("prefill", "rev-0", "emb-0", "kv-0")),
        ),
        make_worker(
            "grpc://p4:1",
            WorkerType::Decode,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("prefill", "rev-0", "emb-0", "kv-0")),
        ),
        make_worker(
            "grpc://p5:1",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            "m1",
            Some("k1"),
            Some("proto-1"),
            Some(&make_cap("prefill", "rev-1", "emb-1", "kv-1")),
        ),
    ];
    let decodes = vec![
        make_worker(
            "grpc://d0:1",
            WorkerType::Decode,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("decode", "rev-0", "emb-x", "kv-0")),
        ),
        make_worker(
            "grpc://d1:1",
            WorkerType::Decode,
            RuntimeType::Sglang,
            "m0",
            Some("k1"),
            None,
            Some(&make_cap("decode", "rev-0", "emb-x", "kv-0")),
        ),
        make_worker(
            "grpc://d2:1",
            WorkerType::Decode,
            RuntimeType::Sglang,
            "m1",
            Some("k1"),
            None,
            Some(&make_cap("decode", "rev-1", "emb-x", "kv-1")),
        ),
        make_worker(
            "grpc://d3:1",
            WorkerType::Decode,
            RuntimeType::Vllm,
            "m0",
            Some("k0"),
            None,
            Some(&make_cap("decode", "rev-0", "emb-x", "kv-0")),
        ),
        make_worker(
            "grpc://d4:1",
            WorkerType::Decode,
            RuntimeType::Sglang,
            "m0",
            Some("k0"),
            Some("proto-1"),
            None,
        ),
    ];

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_mask = |bits: usize| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as usize) & ((1usize << bits) - 1)
    };
    fn select(pool: &[Arc<dyn Worker>], mask: usize) -> Vec<&dyn Worker> {
        pool.iter()
            .enumerate()
            .filter(|(i, _)| (mask & (1usize << i)) != 0)
            .map(|(_, w)| w.as_ref())
            .collect()
    }

    let mut saw_true = false;
    let mut saw_false = false;
    for _ in 0..200 {
        let es = select(&encoders, next_mask(encoders.len()));
        let ps = select(&prefills, next_mask(prefills.len()));
        let ds = select(&decodes, next_mask(decodes.len()));
        for mode in ALL_MODES {
            let actual = pipeline_ready(&es, &ps, &ds, mode);
            let expected = reference_pipeline_ready(&es, &ps, &ds, mode);
            assert_eq!(actual, expected, "mode={mode:?}");
            saw_true |= actual;
            saw_false |= !actual;
        }
    }
    assert!(saw_true && saw_false);
}

#[test]
fn pipeline_ready_handles_large_128_worker_fleet_unready_and_late_match() {
    const N: usize = 128;
    let enc_cap = make_cap("encoder", "rev-a", "emb-a", "kv-a");
    let pre_cap = make_cap("prefill", "rev-a", "emb-a", "kv-a");
    let bad_dec_cap = make_cap("decode", "rev-a", "emb-a", "kv-upgrade");
    let bad_enc_cap = make_cap("encoder", "rev-a", "emb-upgrade", "kv-a");
    let good_dec_cap = make_cap("decode", "rev-a", "emb-a", "kv-a");

    let encoders: Vec<Arc<dyn Worker>> = (0..N)
        .map(|i| {
            make_worker(
                &format!("grpc://e-{i}:1"),
                WorkerType::Encode,
                RuntimeType::Sglang,
                "model-a",
                Some("key-a"),
                None,
                Some(&enc_cap),
            )
        })
        .collect();
    let prefills: Vec<Arc<dyn Worker>> = (0..N)
        .map(|i| {
            make_worker(
                &format!("grpc://p-{i}:1"),
                WorkerType::Prefill,
                RuntimeType::Sglang,
                "model-a",
                Some("key-a"),
                None,
                Some(&pre_cap),
            )
        })
        .collect();
    let bad_decodes: Vec<Arc<dyn Worker>> = (0..N)
        .map(|i| {
            make_worker(
                &format!("grpc://d-bad-{i}:1"),
                WorkerType::Decode,
                RuntimeType::Sglang,
                "model-a",
                Some("key-a"),
                None,
                Some(&bad_dec_cap),
            )
        })
        .collect();
    let bad_encoders: Vec<Arc<dyn Worker>> = (0..N)
        .map(|i| {
            make_worker(
                &format!("grpc://e-bad-{i}:1"),
                WorkerType::Encode,
                RuntimeType::Sglang,
                "model-a",
                Some("key-a"),
                None,
                Some(&bad_enc_cap),
            )
        })
        .collect();

    let es = as_refs(&encoders);
    let ps = as_refs(&prefills);
    let bad_ds = as_refs(&bad_decodes);
    let bad_es = as_refs(&bad_encoders);

    assert!(!pipeline_ready(&es, &ps, &bad_ds, PdPairingMode::Lenient));
    assert!(!pipeline_ready(
        &bad_es,
        &ps,
        &bad_ds,
        PdPairingMode::Lenient
    ));

    let mut late_decodes = bad_decodes;
    late_decodes[N - 1] = make_worker(
        "grpc://d-good:1",
        WorkerType::Decode,
        RuntimeType::Sglang,
        "model-a",
        Some("key-a"),
        None,
        Some(&good_dec_cap),
    );
    let late_ds = as_refs(&late_decodes);
    assert!(pipeline_ready(&es, &ps, &late_ds, PdPairingMode::Lenient));
}
