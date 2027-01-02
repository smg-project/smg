//! The prepared-input capability of a worker and the rules by which an encoder, a prefill and a
//! decode form one pipeline.

#[doc(inline)]
pub use smg_worker_core::pd::prepared_input::*;

#[cfg(feature = "runtime")]
use crate::{identity::basic::Worker, settings::PdPairingMode, worker::WorkerType};

/// Whether `encoder` prepares input that a prefill or decode `worker` takes: each carries a
/// capability, the two run one runtime, and the capabilities agree for the worker's side.
#[cfg(feature = "runtime")]
pub fn compatible(encoder: &dyn Worker, worker: &dyn Worker) -> bool {
    let (Some(e), Some(w)) = (encoder.prepared_input(), worker.prepared_input()) else {
        return false;
    };
    serves(encoder, e, worker, w)
}

#[cfg(feature = "runtime")]
fn serves(
    encoder: &dyn Worker,
    e: &PreparedInputCapability,
    worker: &dyn Worker,
    w: &PreparedInputCapability,
) -> bool {
    let expected_role = match worker.worker_type() {
        WorkerType::Prefill => "prefill",
        WorkerType::Decode => "decode",
        _ => return false,
    };
    encoder.metadata().spec.runtime_type == worker.metadata().spec.runtime_type
        && e.serves(w, expected_role)
}

/// Whether an encoder, a prefill and a decode form one prepared-input pipeline: the encoder serves
/// the prefill, and the prefill and decode pass [`pd_pair_fits`].
#[cfg(feature = "runtime")]
pub fn pipeline_fits(encoder: &dyn Worker, prefill: &dyn Worker, decode: &dyn Worker) -> bool {
    // Only the prefill receives embeddings, so only its embedding backend must match the encoder's.
    compatible(encoder, prefill) && pd_pair_fits(prefill, decode)
}

/// Whether `prefill` and `decode` hold those roles, carry capabilities, run one runtime, and share
/// a prepared-input contract and KV backend.
#[cfg(feature = "runtime")]
pub fn pd_pair_fits(prefill: &dyn Worker, decode: &dyn Worker) -> bool {
    let (Some(p), Some(d)) = (prefill.prepared_input(), decode.prepared_input()) else {
        return false;
    };
    *prefill.worker_type() == WorkerType::Prefill
        && *decode.worker_type() == WorkerType::Decode
        && prefill.metadata().spec.runtime_type == decode.metadata().spec.runtime_type
        && p.pairs_pd(d)
}

/// The caller hands in the workers it admits, by side.
#[cfg(feature = "runtime")]
pub fn pipeline_ready(
    encoders: &[&dyn Worker],
    prefills: &[&dyn Worker],
    decodes: &[&dyn Worker],
    mode: PdPairingMode,
) -> bool {
    if encoders.is_empty() {
        return false;
    }
    if decodes.is_empty() {
        return false;
    }
    // `pipeline_fits(e, p, d)` factors through `p` into `compatible(e, p) && pd_pair_fits(p, d)`.
    prefills.iter().any(|&p| {
        encoders.iter().any(|&e| compatible(e, p))
            && decodes.iter().any(|&d| {
                pd_pair_fits(p, d) && p.pd_pairing().mismatch(d.pd_pairing(), mode).is_none()
            })
    })
}

#[cfg(test)]
#[cfg(feature = "runtime")]
mod tests {
    #[cfg(feature = "runtime")]
    mod pipeline_ready_parity;

    use super::*;

    fn capability(role: &str) -> PreparedInputCapability {
        let mut cap = PreparedInputCapability::default();
        cap.version = VERSION;
        cap.role = role.into();
        cap.model_revision = "revision-a".into();
        cap.processor_contract = "processor-a".into();
        cap.layout_contract = LAYOUT.into();
        cap.embedding_dtype = "float16".into();
        cap.kv_backend = "backend-a".into();
        cap.embedding_backend = "embeddings-a".into();
        cap.topology_contract = "single-host-tp1".into();
        cap.tp_size = 1;
        cap
    }

    mod workers {
        use std::sync::Arc;

        use super::*;
        use crate::{
            identity::builder::BasicWorkerBuilder,
            worker::{RuntimeType, WorkerType},
        };

        fn builder(url: &str) -> BasicWorkerBuilder {
            BasicWorkerBuilder::new(url)
        }

        fn label(capability: &PreparedInputCapability) -> String {
            serde_json::json!({
                "version": capability.version,
                "role": capability.role,
                "model_revision": capability.model_revision,
                "processor_contract": capability.processor_contract,
                "layout_contract": capability.layout_contract,
                "embedding_dtype": capability.embedding_dtype,
                "kv_backend": capability.kv_backend,
                "embedding_backend": capability.embedding_backend,
                "topology_contract": capability.topology_contract,
                "bootstrap_host": capability.bootstrap_host,
                "bootstrap_port": capability.bootstrap_port,
                "receive_endpoint": capability.receive_endpoint,
                "tp_size": capability.tp_size,
                "ready": capability.ready,
            })
            .to_string()
        }

        fn worker(
            url: &str,
            worker_type: WorkerType,
            capability: Option<&PreparedInputCapability>,
        ) -> Arc<dyn Worker> {
            let mut worker = builder(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Sglang)
                .label(PAIRING_KEY_LABEL, "key-a");
            if let Some(capability) = capability {
                worker = worker.label(CAPABILITY_LABEL, label(capability));
            }
            Arc::new(worker.build())
        }

        fn fleet() -> [Arc<dyn Worker>; 3] {
            [
                worker(
                    "grpc://e:1",
                    WorkerType::Encode,
                    Some(&capability("encoder")),
                ),
                worker(
                    "grpc://p:1",
                    WorkerType::Prefill,
                    Some(&capability("prefill")),
                ),
                worker(
                    "grpc://d:1",
                    WorkerType::Decode,
                    Some(&capability("decode")),
                ),
            ]
        }

        #[test]
        fn a_worker_holds_the_capability_of_its_labels_and_a_rebuilt_one_the_new() {
            let mut first = capability("prefill");
            first.bootstrap_host = "host-a".into();
            let mut second = capability("prefill");
            second.bootstrap_host = "host-b".into();
            let built = worker("grpc://p:1", WorkerType::Prefill, Some(&first));
            let rebuilt = worker("grpc://p:1", WorkerType::Prefill, Some(&second));
            let bare = worker("grpc://p:2", WorkerType::Prefill, None);
            assert_eq!(built.prepared_input(), Some(&first));
            assert_eq!(rebuilt.prepared_input(), Some(&second));
            assert_eq!(bare.prepared_input(), None);
            assert_eq!(built.pd_pairing(), rebuilt.pd_pairing());
            assert_eq!(built.pd_pairing(), bare.pd_pairing());
            assert_eq!(built.pd_pairing().key(), bare.pd_pairing().key());
        }

        #[test]
        fn an_encoder_serves_a_prefill_or_a_decode_of_its_runtime_alone() {
            let [encoder, prefill, decode] = fleet();
            assert!(compatible(encoder.as_ref(), prefill.as_ref()));
            assert!(compatible(encoder.as_ref(), decode.as_ref()));
            assert!(!compatible(encoder.as_ref(), encoder.as_ref()));
            assert!(!compatible(prefill.as_ref(), decode.as_ref()));
            let bare = worker("grpc://p:2", WorkerType::Prefill, None);
            assert!(!compatible(encoder.as_ref(), bare.as_ref()));
            assert!(!compatible(bare.as_ref(), prefill.as_ref()));
            let other_runtime: Arc<dyn Worker> = Arc::new(
                builder("grpc://p:3")
                    .worker_type(WorkerType::Prefill)
                    .runtime_type(RuntimeType::Vllm)
                    .label(CAPABILITY_LABEL, label(&capability("prefill")))
                    .build(),
            );
            assert!(!compatible(encoder.as_ref(), other_runtime.as_ref()));
        }

        #[test]
        fn a_pipeline_wants_one_cache_backend_and_a_pair_the_descriptors_take() {
            let [encoder, prefill, decode] = fleet();
            let (e, p, d) = (encoder.as_ref(), prefill.as_ref(), decode.as_ref());
            assert!(pipeline_fits(e, p, d));
            assert!(pipeline_ready(&[e], &[p], &[d], PdPairingMode::Lenient));
            assert!(pipeline_ready(&[e], &[p], &[d], PdPairingMode::Off));
            assert!(!pipeline_ready(&[], &[p], &[d], PdPairingMode::Off));
            assert!(!pipeline_ready(&[e], &[], &[d], PdPairingMode::Off));
            assert!(!pipeline_ready(&[e], &[p], &[], PdPairingMode::Off));

            let mut other_backend_cap = capability("decode");
            other_backend_cap.kv_backend = "backend-b".into();
            let other_backend = worker("grpc://d:2", WorkerType::Decode, Some(&other_backend_cap));
            assert!(compatible(e, other_backend.as_ref()));
            assert!(!pipeline_fits(e, p, other_backend.as_ref()));
            assert!(!pipeline_ready(
                &[e],
                &[p],
                &[other_backend.as_ref()],
                PdPairingMode::Off
            ));
            assert!(pipeline_ready(
                &[e],
                &[p],
                &[other_backend.as_ref(), d],
                PdPairingMode::Off
            ));

            let other_key: Arc<dyn Worker> = Arc::new(
                builder("grpc://d:3")
                    .worker_type(WorkerType::Decode)
                    .runtime_type(RuntimeType::Sglang)
                    .label(PAIRING_KEY_LABEL, "key-b")
                    .label(CAPABILITY_LABEL, label(&capability("decode")))
                    .build(),
            );
            assert!(pipeline_fits(e, p, other_key.as_ref()));
            assert!(!pipeline_ready(
                &[e],
                &[p],
                &[other_key.as_ref()],
                PdPairingMode::Off
            ));
        }

        #[test]
        fn a_pd_pair_fits_without_an_encoder_when_contracts_and_kv_backend_match() {
            let [encoder, prefill, decode] = fleet();
            let (e, p, d) = (encoder.as_ref(), prefill.as_ref(), decode.as_ref());

            assert!(pd_pair_fits(p, d));
            assert!(!pd_pair_fits(e, d));
            assert!(!pd_pair_fits(d, p));
            assert!(!pipeline_fits(e, d, p));

            let bare = worker("grpc://d:bare", WorkerType::Decode, None);
            assert!(!pd_pair_fits(p, bare.as_ref()));

            let c_dec = label(&capability("decode"));
            let other_runtime: Arc<dyn Worker> = Arc::new(
                builder("grpc://d:vllm")
                    .worker_type(WorkerType::Decode)
                    .runtime_type(RuntimeType::Vllm)
                    .label(PAIRING_KEY_LABEL, "key-a")
                    .label(CAPABILITY_LABEL, c_dec)
                    .build(),
            );
            assert!(!pd_pair_fits(p, other_runtime.as_ref()));
        }
    }
}
