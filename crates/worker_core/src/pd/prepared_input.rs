//! The prepared-input capability of a worker and the rules by which an encoder, a prefill and a
//! decode form one pipeline.

use std::collections::HashMap;

use serde::Deserialize;

/// The label a worker's prepared-input capability arrives in, as one JSON object.
pub const CAPABILITY_LABEL: &str = "sglang_prepared";

/// The label of the prepared-input key a prefill and a decode must share; the pairing descriptor
/// reads it.
pub const PAIRING_KEY_LABEL: &str = "sglang_prepared_key";

/// The version of the prepared-input contract the pair rule takes.
pub const VERSION: u32 = 1;

/// The layout contract the pair rule takes: the form in which a prefill hands the prepared layout
/// on.
pub const LAYOUT: &str = "sglang_native_manifest_v1";

/// Compact layout contract negotiated when both prefill and decode workers advertise support for
/// little-endian token IDs, derived padding, and affine M-RoPE runs.
pub const LAYOUT_COMPACT: &str = "sglang_native_manifest_v2";

/// Whether `layout` names a prepared-input layout contract supported by this build.
pub fn is_supported_layout(layout: &str) -> bool {
    matches!(layout, LAYOUT | LAYOUT_COMPACT)
}

/// Whether `topology_contract` names the single-host topology of `tp_size` ranks: one, two, four or
/// eight.
pub fn is_valid_topology(tp_size: u32, topology_contract: &str) -> bool {
    matches!(
        (tp_size, topology_contract),
        (1, "single-host-tp1")
            | (2, "single-host-tp2")
            | (4, "single-host-tp4")
            | (8, "single-host-tp8")
    )
}

/// The fields of the capability message the worker's servicer writes into [`CAPABILITY_LABEL`],
/// under the same names, types and order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct PreparedInputCapability {
    pub version: u32,
    pub role: String,
    pub model_revision: String,
    pub processor_contract: String,
    pub layout_contract: String,
    pub embedding_dtype: String,
    pub kv_backend: String,
    pub embedding_backend: String,
    pub topology_contract: String,
    pub bootstrap_host: String,
    pub bootstrap_port: u32,
    pub receive_endpoint: String,
    pub tp_size: u32,
    pub ready: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_layouts: Vec<String>,
}

impl PreparedInputCapability {
    /// `None` for a text that holds none; a missing field reads as empty, an unknown field is
    /// ignored, and a known field of another type refuses the whole text.
    pub fn parse(label: &str) -> Option<Self> {
        serde_json::from_str(label).ok()
    }

    /// The capability among a worker's labels, where they carry one that parses.
    pub fn of(labels: &HashMap<String, String>) -> Option<Self> {
        Self::parse(labels.get(CAPABILITY_LABEL)?)
    }

    /// Whether this worker advertises support for `layout` either as its primary `layout_contract`
    /// or inside `supported_layouts`.
    pub fn supports_layout(&self, layout: &str) -> bool {
        self.layout_contract == layout || self.supported_layouts.iter().any(|item| item == layout)
    }

    /// Stable PD pairing key for [`PAIRING_KEY_LABEL`] so managed and unmanaged workers never mix
    /// even when pairing is off. Mooncake transfers KV across differing single-host TP sizes so
    /// its topology slot is normalized, and `supported_layouts` stays out so v1/v2 workers pair
    /// during rolling upgrades.
    pub fn pairing_key(&self) -> String {
        let topology = if self.kv_backend == "mooncake" {
            "single-host"
        } else {
            self.topology_contract.as_str()
        };
        serde_json::to_string(&(
            &self.model_revision,
            &self.processor_contract,
            &self.layout_contract,
            &self.embedding_dtype,
            &self.kv_backend,
            topology,
        ))
        .unwrap_or_default()
    }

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

    /// Whether this encoder capability serves `worker`'s on the side `expected_worker_role`: the
    /// contracts this crate pairs agree, and the embedding backend unless the worker is a decode.
    pub fn serves(&self, worker: &Self, expected_worker_role: &str) -> bool {
        self.role == "encoder"
            && worker.role == expected_worker_role
            && self.contracts_align(worker)
            && (worker.role == "decode" || self.embedding_backend == worker.embedding_backend)
    }

    #[doc(hidden)]
    pub fn pairs_pd(&self, decode: &Self) -> bool {
        self.role == "prefill"
            && decode.role == "decode"
            && self.contracts_align(decode)
            && self.kv_backend == decode.kv_backend
    }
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

        let two = |role: &str| PreparedInputCapability {
            tp_size: 2,
            topology_contract: "single-host-tp2".into(),
            ..capability(role)
        };
        assert!(two("encoder").serves(&two("prefill"), "prefill"));
        assert!(encoder.serves(&two("decode"), "decode"));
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

    #[test]
    fn pairs_pd_requires_roles_aligned_contracts_and_matching_kv_backend() {
        type Change = fn(&mut PreparedInputCapability);
        let prefill = capability("prefill");
        let decode = capability("decode");
        assert!(prefill.contracts_align(&decode));
        assert!(prefill.pairs_pd(&decode));
        assert!(!decode.pairs_pd(&prefill));
        assert!(!capability("encoder").pairs_pd(&decode));
        assert!(!prefill.pairs_pd(&capability("prefill")));

        // Embedding backend only governs E->P transfer; plain-text PD pairs ignore it.
        let different_embedding_backend = PreparedInputCapability {
            embedding_backend: "embeddings-b".into(),
            ..capability("decode")
        };
        assert!(prefill.pairs_pd(&different_embedding_backend));

        let changes: [(&str, Change); 8] = [
            ("version", |c| c.version = 2),
            ("topology word", |c| {
                c.topology_contract = "single-host-tp2".into();
            }),
            ("rank count", |c| c.tp_size = 3),
            ("model revision", |c| c.model_revision = "revision-b".into()),
            ("processor contract", |c| {
                c.processor_contract = "processor-b".into();
            }),
            ("layout", |c| c.layout_contract = "another-layout".into()),
            ("embedding type", |c| c.embedding_dtype = "float32".into()),
            ("kv backend", |c| c.kv_backend = "backend-b".into()),
        ];
        for (fact, change) in changes {
            let mut changed_decode = capability("decode");
            change(&mut changed_decode);
            assert!(
                !prefill.pairs_pd(&changed_decode),
                "mismatched {fact} on decode must reject PD pair"
            );
            let mut changed_prefill = capability("prefill");
            change(&mut changed_prefill);
            assert!(
                !changed_prefill.pairs_pd(&decode),
                "mismatched {fact} on prefill must reject PD pair"
            );
        }
    }

    #[test]
    fn supports_layout_checks_primary_and_advertised_layouts() {
        let legacy = capability("decode");
        assert!(legacy.supports_layout(LAYOUT));
        assert!(!legacy.supports_layout(LAYOUT_COMPACT));

        let compact = PreparedInputCapability {
            supported_layouts: vec![LAYOUT.into(), LAYOUT_COMPACT.into()],
            ..legacy
        };
        assert!(compact.supports_layout(LAYOUT));
        assert!(compact.supports_layout(LAYOUT_COMPACT));
        assert!(!compact.supports_layout("sglang_native_manifest_v99"));
    }

    #[test]
    fn pairing_key_distinguishes_contract_fields_and_normalizes_mooncake_topology() {
        type Change = fn(&mut PreparedInputCapability);
        let mooncake_tp1 = PreparedInputCapability {
            kv_backend: "mooncake".into(),
            ..capability("prefill")
        };
        assert_eq!(
            mooncake_tp1.pairing_key(),
            r#"["revision-a","processor-a","sglang_native_manifest_v1","float16","mooncake","single-host"]"#
        );

        let mooncake_tp4 = PreparedInputCapability {
            tp_size: 4,
            topology_contract: "single-host-tp4".into(),
            ..mooncake_tp1.clone()
        };
        assert_eq!(mooncake_tp1.pairing_key(), mooncake_tp4.pairing_key());

        let nixl_tp1 = PreparedInputCapability {
            kv_backend: "nixl".into(),
            ..capability("prefill")
        };
        let nixl_tp4 = PreparedInputCapability {
            tp_size: 4,
            topology_contract: "single-host-tp4".into(),
            ..nixl_tp1.clone()
        };
        assert_ne!(nixl_tp1.pairing_key(), nixl_tp4.pairing_key());
        assert_eq!(
            nixl_tp4.pairing_key(),
            r#"["revision-a","processor-a","sglang_native_manifest_v1","float16","nixl","single-host-tp4"]"#
        );

        let invariant = PreparedInputCapability {
            version: VERSION + 1,
            role: "decode".into(),
            embedding_backend: "embeddings-b".into(),
            bootstrap_host: "10.0.0.9".into(),
            bootstrap_port: 8998,
            receive_endpoint: "10.0.0.9:5000".into(),
            tp_size: 8,
            ready: true,
            supported_layouts: vec![LAYOUT.into(), LAYOUT_COMPACT.into()],
            ..nixl_tp1.clone()
        };
        assert_eq!(nixl_tp1.pairing_key(), invariant.pairing_key());

        let key_changes: [(&str, Change); 6] = [
            ("model revision", |c| c.model_revision = "revision-b".into()),
            ("processor contract", |c| {
                c.processor_contract = "processor-b".into();
            }),
            ("layout contract", |c| {
                c.layout_contract = LAYOUT_COMPACT.into();
            }),
            ("embedding dtype", |c| c.embedding_dtype = "float32".into()),
            ("kv backend", |c| c.kv_backend = "backend-b".into()),
            ("topology contract", |c| {
                c.topology_contract = "single-host-tp2".into();
            }),
        ];
        for (fact, change) in key_changes {
            let mut changed = nixl_tp1.clone();
            change(&mut changed);
            assert_ne!(
                nixl_tp1.pairing_key(),
                changed.pairing_key(),
                "changing {fact} must change pairing_key"
            );
        }
    }
}
