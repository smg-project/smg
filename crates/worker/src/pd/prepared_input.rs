//! The prepared-input capability of a worker: what an encoder, a prefill or
//! a decode worker reports of the contract under which the encoder prepares
//! a request's media for the pair, and the rules by which three such
//! workers form one pipeline.
//!
//! The capability arrives as one worker label ([`CAPABILITY_LABEL`]), a JSON
//! object the worker's servicer writes. It holds facts of one worker (a
//! role, a bootstrap address, a receive endpoint), so it is no part of the
//! pairing descriptor, whose equality groups the prefill workers of a pair
//! index. A worker holds it beside that descriptor, parsed once when the
//! worker is built, and `Worker::prepared_input` reads it: nothing on a
//! request path parses the label.

use std::collections::HashMap;

use serde::Deserialize;

#[cfg(feature = "runtime")]
use crate::{identity::basic::Worker, settings::PdPairingMode, worker::WorkerType};

/// The label a worker's prepared-input capability arrives in, as one JSON
/// object.
pub const CAPABILITY_LABEL: &str = "sglang_prepared";

/// The label of the prepared-input key a prefill and a decode must share;
/// the pairing descriptor reads it.
pub const PAIRING_KEY_LABEL: &str = "sglang_prepared_key";

/// The version of the prepared-input contract the pair rule takes.
pub const VERSION: u32 = 1;

/// The layout contract the pair rule takes: the form in which a prefill
/// hands the prepared layout on.
pub const LAYOUT: &str = "sglang_native_manifest_v1";

/// Whether `topology_contract` names the single-host topology of `tp_size`
/// ranks: one, two, four or eight.
pub fn is_valid_topology(tp_size: u32, topology_contract: &str) -> bool {
    matches!(
        (tp_size, topology_contract),
        (1, "single-host-tp1")
            | (2, "single-host-tp2")
            | (4, "single-host-tp4")
            | (8, "single-host-tp8")
    )
}

/// What one worker reports of its side of a prepared-input pipeline: the
/// fields of the capability message its servicer writes into
/// [`CAPABILITY_LABEL`], under the same names and types and in the same
/// order. It is made from a label by [`Self::parse`] and [`Self::of`] and is
/// non-exhaustive, so a field the message gains later breaks no reader.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct PreparedInputCapability {
    /// The contract version the worker speaks ([`VERSION`]).
    pub version: u32,
    /// The side the worker takes: `encoder`, `prefill` or `decode`.
    pub role: String,
    /// The revision of the model the worker serves.
    pub model_revision: String,
    /// The contract of the media processor the worker runs.
    pub processor_contract: String,
    /// The layout contract the worker speaks ([`LAYOUT`]).
    pub layout_contract: String,
    /// The element type of the embeddings the worker writes or reads.
    pub embedding_dtype: String,
    /// The backend over which the worker moves the cache of a pair.
    pub kv_backend: String,
    /// The backend over which the worker moves embeddings.
    pub embedding_backend: String,
    /// The topology the worker runs in (see [`is_valid_topology`]).
    pub topology_contract: String,
    /// The host a prefill worker's bootstrap server listens on.
    pub bootstrap_host: String,
    /// The port of that bootstrap server.
    pub bootstrap_port: u32,
    /// The address at which the worker receives embeddings.
    pub receive_endpoint: String,
    /// The number of ranks the worker runs over.
    pub tp_size: u32,
    /// Whether the worker reported itself ready.
    pub ready: bool,
    /// Whether a prefill worker can run local vision encoding when encoders are unavailable.
    pub local_encode_fallback: bool,
}

impl PreparedInputCapability {
    /// The capability a label text holds; `None` for a text that holds
    /// none. A field the text leaves out reads as its empty value, a field
    /// this type does not know is passed over, and a known field of another
    /// type refuses the whole text.
    pub fn parse(label: &str) -> Option<Self> {
        serde_json::from_str(label).ok()
    }

    /// The capability among a worker's labels, where they carry one that
    /// parses.
    pub fn of(labels: &HashMap<String, String>) -> Option<Self> {
        Self::parse(labels.get(CAPABILITY_LABEL)?)
    }

    /// Equality of model/processor/layout/dtype/topology across roles.
    fn contracts_align(&self, other: &Self) -> bool {
        self.version == VERSION
            && other.version == VERSION
            && is_valid_topology(self.tp_size, &self.topology_contract)
            && is_valid_topology(other.tp_size, &other.topology_contract)
            && self.model_revision == other.model_revision
            && self.processor_contract == other.processor_contract
            && self.layout_contract == LAYOUT
            && other.layout_contract == LAYOUT
            && self.embedding_dtype == other.embedding_dtype
    }

    /// Whether this capability, an encoder's, and that of a `worker` on the
    /// side `expected_worker_role` (`prefill` or `decode`) agree: the
    /// version and the layout this crate pairs, a known topology and the
    /// named role on each side, one model revision, one processor contract
    /// and one embedding type, and one embedding backend unless the worker
    /// is a decode.
    pub fn serves(&self, worker: &Self, expected_worker_role: &str) -> bool {
        self.role == "encoder"
            && worker.role == expected_worker_role
            && self.contracts_align(worker)
            && (worker.role == "decode" || self.embedding_backend == worker.embedding_backend)
    }

    /// Whether this prefill capability supports local vision encoding fallback
    /// while remaining layout- and KV-compatible with `decode`.
    pub fn supports_local_encode(&self, decode: &Self) -> bool {
        self.role == "prefill"
            && self.local_encode_fallback
            && decode.role == "decode"
            && self.contracts_align(decode)
            && self.kv_backend == decode.kv_backend
    }
}

/// Whether `encoder` prepares input that a prefill or decode `worker`
/// takes: both carry a capability, both run one runtime, and the
/// capabilities agree for the worker's side.
#[cfg(feature = "runtime")]
pub fn compatible(encoder: &dyn Worker, worker: &dyn Worker) -> bool {
    let (Some(e), Some(w)) = (encoder.prepared_input(), worker.prepared_input()) else {
        return false;
    };
    serves(encoder, e, worker, w)
}

/// The pair rule between an encoder and a prefill or decode worker, with
/// the capability of each already read.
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

/// Whether an encoder, a prefill and a decode form one prepared-input
/// pipeline: the encoder serves both sides, and both sides move the cache
/// of the pair over one backend.
#[cfg(feature = "runtime")]
pub fn pipeline_fits(encoder: &dyn Worker, prefill: &dyn Worker, decode: &dyn Worker) -> bool {
    let (Some(e), Some(p), Some(d)) = (
        encoder.prepared_input(),
        prefill.prepared_input(),
        decode.prepared_input(),
    ) else {
        return false;
    };
    serves(encoder, e, prefill, p) && serves(encoder, e, decode, d) && p.kv_backend == d.kv_backend
}

/// Whether the given encoders, prefills and decodes hold one pipeline: an
/// encoder, a prefill and a decode that fit ([`pipeline_fits`]) and whose
/// pair the pairing descriptors do not refuse under `mode`. The caller
/// hands in the workers it admits, by side.
#[cfg(feature = "runtime")]
pub fn pipeline_ready(
    encoders: &[&dyn Worker],
    prefills: &[&dyn Worker],
    decodes: &[&dyn Worker],
    mode: PdPairingMode,
) -> bool {
    encoders.iter().any(|e| {
        prefills.iter().any(|p| {
            decodes.iter().any(|d| {
                pipeline_fits(*e, *p, *d) && p.pd_pairing().mismatch(d.pd_pairing(), mode).is_none()
            })
        })
    })
}

/// Whether `prefill` and `decode` form a compatible Managed P-local encode
/// fallback pair (Managed P advertising `local_encode_fallback` and agreeing
/// with Managed D on runtime, contract, and `kv_backend`).
#[cfg(feature = "runtime")]
pub fn local_encode_compatible(prefill: &dyn Worker, decode: &dyn Worker) -> bool {
    let (Some(p), Some(d)) = (prefill.prepared_input(), decode.prepared_input()) else {
        return false;
    };
    *prefill.worker_type() == WorkerType::Prefill
        && *decode.worker_type() == WorkerType::Decode
        && prefill.metadata().spec.runtime_type == decode.metadata().spec.runtime_type
        && p.supports_local_encode(d)
}

/// Whether `prefills` and `decodes` hold a compatible local-encode fallback
/// pair under [`local_encode_compatible`] and PD pairing `mode`.
#[cfg(feature = "runtime")]
pub fn local_encode_pipeline_ready(
    prefills: &[&dyn Worker],
    decodes: &[&dyn Worker],
    mode: PdPairingMode,
) -> bool {
    prefills.iter().any(|p| {
        decodes.iter().any(|d| {
            local_encode_compatible(*p, *d)
                && p.pd_pairing().mismatch(d.pd_pairing(), mode).is_none()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capability(role: &str) -> PreparedInputCapability {
        PreparedInputCapability {
            version: VERSION,
            role: role.into(),
            model_revision: "revision-a".into(),
            processor_contract: "processor-a".into(),
            layout_contract: LAYOUT.into(),
            embedding_dtype: "float16".into(),
            kv_backend: "backend-a".into(),
            embedding_backend: "embeddings-a".into(),
            topology_contract: "single-host-tp1".into(),
            tp_size: 1,
            ..Default::default()
        }
    }

    #[test]
    fn a_label_reads_as_the_fields_it_names_and_the_empty_value_of_the_rest() {
        let named = PreparedInputCapability::parse(
            r#"{"version":1,"role":"prefill","bootstrap_port":8998,"ready":true,"later":[1]}"#,
        );
        assert_eq!(
            named,
            Some(PreparedInputCapability {
                version: 1,
                role: "prefill".into(),
                bootstrap_port: 8998,
                ready: true,
                ..Default::default()
            })
        );
        assert_eq!(
            PreparedInputCapability::parse("{}"),
            Some(PreparedInputCapability::default())
        );
        for refused in [
            "",
            "prepared",
            r#"{"version":"1"}"#,
            r#"{"role":null}"#,
            r#"{"bootstrap_port":-1}"#,
            r#"{"tp_size":4294967296}"#,
            r#"{"ready":1}"#,
            r#"{"role":"prefill","role":"decode"}"#,
        ] {
            assert_eq!(PreparedInputCapability::parse(refused), None, "{refused}");
        }
    }

    #[test]
    fn the_labels_of_a_worker_give_its_capability_by_the_one_key() {
        let mut labels = HashMap::new();
        assert_eq!(PreparedInputCapability::of(&labels), None);
        labels.insert(PAIRING_KEY_LABEL.to_string(), "{}".to_string());
        assert_eq!(PreparedInputCapability::of(&labels), None);
        labels.insert(
            CAPABILITY_LABEL.to_string(),
            r#"{"role":"encoder"}"#.to_string(),
        );
        assert_eq!(
            PreparedInputCapability::of(&labels).map(|c| c.role),
            Some("encoder".to_string())
        );
        labels.insert(CAPABILITY_LABEL.to_string(), "not an object".to_string());
        assert_eq!(PreparedInputCapability::of(&labels), None);
    }

    #[test]
    fn the_pair_rule_refuses_each_fact_that_differs() {
        type Change = fn(&mut PreparedInputCapability);
        let encoder = capability("encoder");
        assert!(encoder.serves(&capability("prefill"), "prefill"));
        assert!(encoder.serves(&capability("decode"), "decode"));
        assert!(!encoder.serves(&capability("prefill"), "decode"));
        assert!(!capability("prefill").serves(&capability("prefill"), "prefill"));

        let changes: [(&str, Change); 8] = [
            ("version", |c| {
                c.version = 2;
            }),
            ("topology word", |c| {
                c.topology_contract = "single-host-tp2".into();
            }),
            ("rank count", |c| {
                c.tp_size = 3;
            }),
            ("model revision", |c| {
                c.model_revision = "revision-b".into();
            }),
            ("processor contract", |c| {
                c.processor_contract = "processor-b".into();
            }),
            ("layout", |c| {
                c.layout_contract = "another-layout".into();
            }),
            ("embedding type", |c| {
                c.embedding_dtype = "float32".into();
            }),
            ("embedding backend", |c| {
                c.embedding_backend = "embeddings-b".into();
            }),
        ];
        for (fact, change) in changes {
            for role in ["prefill", "decode"] {
                // A decode reads no embeddings: its embedding backend is free.
                let free = fact == "embedding backend" && role == "decode";
                let mut worker = capability(role);
                change(&mut worker);
                assert_eq!(encoder.serves(&worker, role), free, "{fact} of a {role}");
                let mut changed = capability("encoder");
                change(&mut changed);
                assert_eq!(
                    changed.serves(&capability(role), role),
                    free,
                    "{fact} of the encoder for a {role}"
                );
            }
        }

        // A topology of two ranks on both sides fits again: each side is
        // judged by its own pair of word and count.
        let two = |role: &str| PreparedInputCapability {
            tp_size: 2,
            topology_contract: "single-host-tp2".into(),
            ..capability(role)
        };
        assert!(two("encoder").serves(&two("prefill"), "prefill"));
        assert!(encoder.serves(&two("decode"), "decode"));
        // The facts of one worker alone are no part of the rule.
        let own = PreparedInputCapability {
            kv_backend: "backend-b".into(),
            bootstrap_host: "host-b".into(),
            bootstrap_port: 1,
            receive_endpoint: "host-b:2".into(),
            ready: true,
            ..capability("prefill")
        };
        assert!(encoder.serves(&own, "prefill"));
    }

    #[cfg(feature = "runtime")]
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
                "local_encode_fallback": capability.local_encode_fallback,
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
            let first = PreparedInputCapability {
                bootstrap_host: "host-a".into(),
                ..capability("prefill")
            };
            let second = PreparedInputCapability {
                bootstrap_host: "host-b".into(),
                ..capability("prefill")
            };
            let built = worker("grpc://p:1", WorkerType::Prefill, Some(&first));
            let rebuilt = worker("grpc://p:1", WorkerType::Prefill, Some(&second));
            let bare = worker("grpc://p:2", WorkerType::Prefill, None);
            assert_eq!(built.prepared_input(), Some(&first));
            assert_eq!(rebuilt.prepared_input(), Some(&second));
            assert_eq!(bare.prepared_input(), None);
            // The pairing descriptor reads none of it: workers whose
            // capabilities differ, or that carry none, stay one group.
            assert_eq!(built.pd_pairing(), rebuilt.pd_pairing());
            assert_eq!(built.pd_pairing(), bare.pd_pairing());
            assert_eq!(built.pd_pairing().key(), bare.pd_pairing().key());
        }

        #[test]
        fn an_encoder_serves_a_prefill_or_a_decode_of_its_runtime_alone() {
            let [encoder, prefill, decode] = fleet();
            assert!(compatible(encoder.as_ref(), prefill.as_ref()));
            assert!(compatible(encoder.as_ref(), decode.as_ref()));
            // An encoder is no side of a pair, and a prefill prepares none.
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

            let other_backend = worker(
                "grpc://d:2",
                WorkerType::Decode,
                Some(&PreparedInputCapability {
                    kv_backend: "backend-b".into(),
                    ..capability("decode")
                }),
            );
            assert!(compatible(e, other_backend.as_ref()));
            assert!(!pipeline_fits(e, p, other_backend.as_ref()));
            assert!(!pipeline_ready(
                &[e],
                &[p],
                &[other_backend.as_ref()],
                PdPairingMode::Off
            ));
            // One fitting decode among the admitted is enough.
            assert!(pipeline_ready(
                &[e],
                &[p],
                &[other_backend.as_ref(), d],
                PdPairingMode::Off
            ));

            // A pair the pairing descriptors refuse is no pipeline, though
            // the three capabilities fit.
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
        fn local_encode_fallback_pairs_only_with_capable_prefill_and_matching_decode() {
            let p_fallback_cap = PreparedInputCapability {
                local_encode_fallback: true,
                ..capability("prefill")
            };
            let [encoder, prefill_plain, decode] = fleet();
            let prefill_fallback = worker("grpc://p:9", WorkerType::Prefill, Some(&p_fallback_cap));

            // Normal E+P+D still pairs when P advertises local_encode_fallback.
            assert!(compatible(encoder.as_ref(), prefill_fallback.as_ref()));
            assert!(pipeline_fits(
                encoder.as_ref(),
                prefill_fallback.as_ref(),
                decode.as_ref()
            ));

            // Plain P without local_encode_fallback cannot locally encode.
            assert!(!local_encode_compatible(
                prefill_plain.as_ref(),
                decode.as_ref()
            ));
            assert!(!local_encode_pipeline_ready(
                &[prefill_plain.as_ref()],
                &[decode.as_ref()],
                PdPairingMode::Lenient
            ));

            // Fallback P pairs with compatible D.
            assert!(local_encode_compatible(
                prefill_fallback.as_ref(),
                decode.as_ref()
            ));
            assert!(local_encode_pipeline_ready(
                &[prefill_fallback.as_ref()],
                &[decode.as_ref()],
                PdPairingMode::Lenient
            ));

            // KV backend or pairing key mismatch rejects the fallback pair.
            let other_backend = worker(
                "grpc://d:9",
                WorkerType::Decode,
                Some(&PreparedInputCapability {
                    kv_backend: "nixl".into(),
                    ..capability("decode")
                }),
            );
            assert!(!local_encode_compatible(
                prefill_fallback.as_ref(),
                other_backend.as_ref()
            ));
            let other_key: Arc<dyn Worker> = Arc::new(
                builder("grpc://d:10")
                    .worker_type(WorkerType::Decode)
                    .runtime_type(RuntimeType::Sglang)
                    .label(PAIRING_KEY_LABEL, "key-other")
                    .label(CAPABILITY_LABEL, label(&capability("decode")))
                    .build(),
            );
            assert!(!local_encode_pipeline_ready(
                &[prefill_fallback.as_ref()],
                &[other_key.as_ref()],
                PdPairingMode::Off
            ));
        }
    }
}
