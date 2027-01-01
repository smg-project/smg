//! Labels of a worker's spec, and the flat map an engine's answer becomes.

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

pub use crate::inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL};
use crate::worker::WorkerSpec;

/// Which discovery provider owns the worker: `kubernetes`, `inference-pool`,
/// `file`, `slurm` or `consul`. A provider's registration carries it, and the
/// health checker reads it to tell a worker that discovery registers again
/// from one that nothing re-adds.
pub const DISCOVERY_PROVIDER_LABEL: &str = "smg.ai/discovery-provider";

/// Written by the gateway alone when discovered models replace declared ones (their shared
/// provider, empty for none), and kept across rebuilds, mesh peers, and echoed `PUT`s. A client's
/// value is never taken; a `PUT` omitting or changing the mark or models declares anew.
pub const DECLARED_PROVIDER_LABEL: &str = "smg.ai/declared-provider";

/// The set of shadow workers that a worker is in, by its name. Such a worker gets copies of the
/// requests of a rule with a `shadow` and never a client's request, whether or not a rule has one.
pub const SHADOW_LABEL: &str = "smg.ai/shadow";

/// The label that carries an engine's vision-input capability, as its model
/// info reports it. `"false"` on a multimodal architecture means the engine
/// runs without a vision encoder, so no pixel payload (image, video) may
/// reach it. A multimodal model reports `"true"`; a text-only model also
/// reports `"false"`. The label speaks for the vision encoder only: an engine
/// that still takes audio or pre-computed embeddings reports `"false"` too.
///
/// The label is tri-state. A `false` becomes a label only where the engine's
/// servicer computes the verdict itself; elsewhere a `false` cannot be told
/// from a default and is dropped. A servicer that carries no media to its
/// engine says so in its server info instead, and that deliberate `false` is
/// kept. An absent label reads as unknown, never as a refusal.
pub const SUPPORTS_VISION_LABEL: &str = "supports_vision";

/// The value is comma-separated, for example `cache_salt,extra_key`; an absent label means none.
pub const CACHE_PARTITION_FIELDS_LABEL: &str = "cache_partition_fields";

/// A JSON array: the peer endpoint of each attention-DP rank of the worker's engine, in rank order.
pub const PEER_PREFIX_ENDPOINTS_LABEL: &str = "peer_prefix_endpoints";
/// The label carries the digest an engine compares before it reads a prefix from a peer.
pub const PEER_PREFIX_IDENTITY_LABEL: &str = "peer_prefix_identity";

/// What a worker states of its engine's peer prefix sharing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerPrefix {
    /// The name a request gives this worker as the holder to read from.
    pub endpoint: Arc<str>,
    /// Two workers read from each other only where their identities are equal.
    pub identity: Arc<str>,
}

impl PeerPrefix {
    /// `None` for a worker that states no peer endpoint, and for one that stands for several ranks: a
    /// request could not name the rank that holds its prefix.
    #[doc(hidden)]
    pub fn of(spec: &WorkerSpec) -> Option<Self> {
        let identity = spec.labels.get(PEER_PREFIX_IDENTITY_LABEL)?;
        let listed = spec.labels.get(PEER_PREFIX_ENDPOINTS_LABEL)?;
        let endpoints: Vec<String> = serde_json::from_str(listed).ok()?;
        let alone = spec.dp_size.is_none_or(|ranks| ranks == 1);
        let rank = match (spec.dp_rank, endpoints.len()) {
            (Some(rank), ranks) if rank < ranks => rank,
            (None, 1) if alone => 0,
            _ => return None,
        };
        let endpoint = &endpoints[rank];
        let usable = !endpoint.is_empty() && !identity.is_empty();
        usable.then(|| Self {
            endpoint: endpoint.as_str().into(),
            identity: identity.as_str().into(),
        })
    }
}

/// The label carries the media processor a worker advertises (`GetServerInfo.mm_processor`); a
/// worker with no such label processes none.
pub const MM_PROCESSOR_LABEL: &str = "mm_processor";
/// `true` where the worker applies a reference's pixel limit and frame rate.
pub const MM_ITEM_HINTS_LABEL: &str = "mm_item_hints";
/// `true` where the worker applies a reference's image detail (`MediaRef.detail`).
pub const MM_ITEM_DETAIL_LABEL: &str = "mm_item_detail";

/// Comma-separated: the URL schemes a worker fetches a media reference by.
pub const MM_MEDIA_REF_SCHEMES_LABEL: &str = "mm_media_ref_schemes";

/// The schemes a worker states under [`MM_MEDIA_REF_SCHEMES_LABEL`], in lower case.
#[derive(Clone, Debug, Default)]
pub struct MediaRefSchemes(BTreeSet<Box<str>>);

impl MediaRefSchemes {
    #[doc(hidden)]
    pub fn of(spec: &WorkerSpec) -> Self {
        let listed = spec.labels.get(MM_MEDIA_REF_SCHEMES_LABEL);
        let listed = listed.map_or("", String::as_str).to_ascii_lowercase();
        let stated = listed.split(',').map(str::trim);
        let stated = stated.filter(|scheme| !scheme.is_empty());
        Self(stated.map(Box::from).collect())
    }

    /// Whether the worker states no scheme, and so takes every one.
    pub fn refuses_none(&self) -> bool {
        self.0.is_empty()
    }

    /// Asked in lower case.
    pub fn takes(&self, scheme: &str) -> bool {
        self.refuses_none() || self.0.contains(scheme)
    }

    /// In alphabetical order.
    pub fn stated(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(AsRef::as_ref)
    }
}

/// The [`MM_PROCESSOR_LABEL`] value of a worker that runs the gateway's own media pipeline in place
/// of the engine's processor.
pub const GATEWAY_PIPELINE_PROCESSOR: &str = "smg";

pub fn has_control_character(text: &str) -> bool {
    text.chars().any(char::is_control)
}

/// `Ok(None)` when neither `dp_size` nor `attn_dp_size` is present, the product when both appear,
/// `Err` when a value is not a positive integer whose product fits `usize`.
pub fn routing_dp_width_from_labels(
    labels: &HashMap<String, String>,
) -> Result<Option<usize>, String> {
    let width = |name: &str| {
        labels
            .get(name)
            .map(|value| {
                value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {name} in discovered metadata: {value}"))
            })
            .transpose()
    };
    let (dp_size, attn_dp_size) = (width("dp_size")?, width("attn_dp_size")?);
    if dp_size.is_none() && attn_dp_size.is_none() {
        return Ok(None);
    }
    dp_size
        .unwrap_or(1)
        .checked_mul(attn_dp_size.unwrap_or(1))
        .filter(|&total| total > 0)
        .map(Some)
        .ok_or_else(|| "DP sizes must be positive and their product must fit usize".to_string())
}

/// Booleans are emitted as `"true"` / `"false"` because consumers compare against them (e.g.
/// `is_generation == "false"` for embedding detection).
pub fn flat_labels<T: serde::Serialize>(value: &T) -> HashMap<String, String> {
    let mut labels = HashMap::new();
    if let Ok(serde_json::Value::Object(obj)) = serde_json::to_value(value) {
        for (key, val) in obj {
            match val {
                serde_json::Value::String(s) if !s.is_empty() && s != "null" => {
                    labels.insert(key, s);
                }
                serde_json::Value::Number(n) if n.as_f64().is_some_and(|v| v != 0.0) => {
                    let formatted = n
                        .as_i64()
                        .map(|i| i.to_string())
                        .unwrap_or_else(|| n.to_string());
                    labels.insert(key, formatted);
                }
                serde_json::Value::Bool(b) => {
                    labels.insert(key, b.to_string());
                }
                serde_json::Value::Array(arr) if !arr.is_empty() => {
                    if let Ok(s) = serde_json::to_string(&arr) {
                        labels.insert(key, s);
                    }
                }
                _ => {}
            }
        }
    }
    labels
}

#[cfg(test)]
mod tests {
    use serde::Serialize;

    use super::flat_labels;

    #[derive(Serialize)]
    struct Nested {
        inner: u32,
    }

    #[derive(Serialize)]
    struct Answer {
        name: &'static str,
        empty: &'static str,
        null_word: &'static str,
        count: u32,
        ratio: f64,
        zero: u32,
        on: bool,
        off: bool,
        list: Vec<&'static str>,
        no_list: Vec<&'static str>,
        absent: Option<u32>,
        nested: Nested,
    }

    #[test]
    fn a_flat_map_keeps_each_field_that_says_something() {
        let mut labels: Vec<(String, String)> = flat_labels(&Answer {
            name: "model",
            empty: "",
            null_word: "null",
            count: 3,
            ratio: 0.5,
            zero: 0,
            on: true,
            off: false,
            list: vec!["a", "b"],
            no_list: Vec::new(),
            absent: None,
            nested: Nested { inner: 1 },
        })
        .into_iter()
        .collect();
        labels.sort();
        let kept = [
            ("count", "3"),
            ("list", r#"["a","b"]"#),
            ("name", "model"),
            ("off", "false"),
            ("on", "true"),
            ("ratio", "0.5"),
        ];
        assert_eq!(
            labels,
            kept.map(|(key, value)| (key.to_string(), value.to_string()))
        );
    }
}
