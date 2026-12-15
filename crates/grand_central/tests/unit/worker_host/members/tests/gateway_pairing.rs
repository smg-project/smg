//! The controller's pair rule beside the gateway's, over one fleet of
//! worker objects: the two read a worker's pairing facts the same way.

use std::sync::Arc;

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    pd::pairing::{PairingMismatch, PdPairingMode},
    worker::{RuntimeType, WorkerType},
};

use crate::{
    document::spec::Pairing,
    engine::{WireModes, WorkerId},
    store::{
        pairing::{wire_mismatch, Member},
        WorkerFacts,
    },
    worker_host::{facts, found::left_to_object},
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

fn member(id: usize, row: &WorkerFacts, wires: WireModes) -> Member<'_> {
    Member::new(
        WorkerId(id as u64),
        wires,
        &row.engine_kind,
        row.pairing.as_deref(),
    )
}

#[test]
fn the_controller_pairs_a_fleet_as_the_gateway_does_under_every_mode() {
    let (prefills, decodes) = (fleet(WorkerType::Prefill), fleet(WorkerType::Decode));
    let read = |workers: &[Arc<dyn Worker>]| -> Vec<WorkerFacts> {
        workers
            .iter()
            .map(|worker| WorkerFacts {
                pairing: left_to_object(None, worker.as_ref()),
                ..facts(worker.as_ref(), None)
            })
            .collect()
    };
    let (prefill_rows, decode_rows) = (read(&prefills), read(&decodes));
    let mut parted = Vec::new();
    for (p, (prefill, prefill_row)) in prefills.iter().zip(&prefill_rows).enumerate() {
        for (d, (decode, decode_row)) in decodes.iter().zip(&decode_rows).enumerate() {
            for (pairing, mode) in MODES {
                let by_mode = prefill
                    .pd_pairing()
                    .mismatch(decode.pd_pairing(), mode)
                    .map(PairingMismatch::describe);
                for wires in [WireModes::HTTP, WireModes::GRPC] {
                    let controller = wire_mismatch(
                        &member(p, prefill_row, wires),
                        &member(d, decode_row, wires),
                        pairing,
                    )
                    .map(|component| component.to_string());
                    // The gateway's rule as `PdWire::mismatch` composes it (model_gateway's
                    // pair index): gRPC builds a pair's requests for one runtime.
                    let differs = wires == WireModes::GRPC
                        && prefill.pd_pairing().runtime_differs(decode.pd_pairing());
                    let gateway = if differs {
                        Some("runtime".to_owned())
                    } else {
                        by_mode.clone()
                    };
                    if controller != gateway {
                        parted.push((p, d, mode, wires, controller, gateway));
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
