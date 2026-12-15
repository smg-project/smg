//! The controller's pair rule beside the gateway's, over one fleet of
//! worker objects: the two read a worker's pairing facts the same way.

use std::sync::Arc;

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    pd::pairing::PdPairingMode,
    worker::{RuntimeType, WorkerType},
};

use crate::{
    document::spec::Pairing,
    engine::{WireModes, WorkerId},
    store::pairing::{mismatch, wire_mismatch, Member, PairingDescriptor},
    worker_host::{found::left_to_object, object::runtime},
};

const MODES: [(Pairing, PdPairingMode); 3] = [
    (Pairing::Off, PdPairingMode::Off),
    (Pairing::Lenient, PdPairingMode::Lenient),
    (Pairing::Strict, PdPairingMode::Strict),
];

/// Every worker of a grid over the facts a worker reports for pairing:
/// its runtime, protocol, transport, one layout fact, version and
/// prepared-input contract, each also left unreported.
fn fleet(kind: WorkerType) -> Vec<Arc<dyn Worker>> {
    let runtimes = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
    ];
    let some = |values: [&'static str; 2]| [None, Some(values[0]), Some(values[1])];
    let mut workers = Vec::new();
    for runtime in runtimes {
        for protocol in some(["p1", "p2"]) {
            for transport in some(["nixl", "mooncake"]) {
                for dtype in some(["fp8", "bf16"]) {
                    for version in some(["1", "2"]) {
                        for contract in [None, Some("c1")] {
                            let url = format!("http://w{}:8000", workers.len());
                            let mut builder = <BasicWorkerBuilder>::new(url)
                                .worker_type(kind)
                                .runtime_type(runtime);
                            let labels = [
                                ("pairing_protocol", protocol),
                                ("disaggregation_transfer_backend", transport),
                                ("kv_connector", transport),
                                ("kv_cache_dtype", dtype),
                                ("version", version),
                                ("sglang_prepared_key", contract),
                            ];
                            for (label, value) in labels {
                                if let Some(value) = value {
                                    builder = builder.label(label, value);
                                }
                            }
                            workers.push(Arc::new(builder.build()) as Arc<dyn Worker>);
                        }
                    }
                }
            }
        }
    }
    workers
}

/// What the controller's rule reads of a worker: its row's engine kind and
/// the descriptor the worker host lays for it.
fn descriptor(worker: &dyn Worker) -> Option<Arc<PairingDescriptor>> {
    left_to_object(None, worker)
}

fn engine_kind(worker: &dyn Worker) -> &'static str {
    let kind = worker.metadata().spec.runtime_type;
    runtime(if kind.is_specified() {
        kind.as_str()
    } else {
        ""
    })
}

#[test]
fn the_controller_pairs_a_fleet_as_the_gateway_does_under_every_mode() {
    let (prefills, decodes) = (fleet(WorkerType::Prefill), fleet(WorkerType::Decode));
    let read = |workers: &[Arc<dyn Worker>]| -> Vec<_> {
        workers
            .iter()
            .map(|worker| (engine_kind(worker.as_ref()), descriptor(worker.as_ref())))
            .collect()
    };
    let (prefill_rows, decode_rows) = (read(&prefills), read(&decodes));
    let mut parted = Vec::new();
    for (p, (prefill, (p_kind, p_row))) in prefills.iter().zip(&prefill_rows).enumerate() {
        for (d, (decode, (d_kind, d_row))) in decodes.iter().zip(&decode_rows).enumerate() {
            for (pairing, mode) in MODES {
                for wires in [WireModes::HTTP, WireModes::GRPC] {
                    let mine = Member::new(WorkerId(p as u64), wires, p_kind, p_row.as_deref());
                    let theirs = Member::new(WorkerId(d as u64), wires, d_kind, d_row.as_deref());
                    let offered = (prefill.pd_pairing(), decode.pd_pairing());
                    let (controller, gateway) = if wires == WireModes::HTTP {
                        let controller = mismatch(&mine, &theirs, pairing).is_some();
                        (controller, offered.0.mismatch(offered.1, mode).is_some())
                    } else {
                        let controller = wire_mismatch(&mine, &theirs, pairing).is_some();
                        let differs = offered.0.runtime_differs(offered.1);
                        (
                            controller,
                            differs || offered.0.mismatch(offered.1, mode).is_some(),
                        )
                    };
                    if controller != gateway {
                        parted.push((p, d, mode, wires, controller));
                    }
                }
            }
        }
    }
    assert!(
        parted.is_empty(),
        "{} verdicts part, first {:?}",
        parted.len(),
        parted.first()
    );
}
