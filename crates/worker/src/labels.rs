//! Labels of a worker's spec, and the flat map an engine's answer becomes.

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

pub use crate::inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL};
#[cfg(feature = "runtime")]
use crate::{
    identity::basic::{Worker, NIXL_CONNECTOR},
    pd::encode::{encode_handoff, EncodeHandoff},
    worker::{ConnectionMode, RuntimeType, WorkerSpec, WorkerType},
};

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

#[cfg(feature = "runtime")]
pub fn shadow_set(worker: &dyn Worker) -> Option<&str> {
    let labels = &worker.metadata().spec.labels;
    labels.get(SHADOW_LABEL).map(String::as_str)
}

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

/// SGLang recurrent-state radix-cache labels.
pub const USES_MAMBA_RADIX_CACHE_LABEL: &str = "uses_mamba_radix_cache";
pub const MAMBA_PATH_STATE_CAP_LABEL: &str = "mamba_path_state_cap";
pub const MAMBA_MAX_STATES_PER_PATH_LABEL: &str = "mamba_max_states_per_path";
pub const HYBRID_CACHE_CHECKPOINTS_LEVEL_LABEL: &str = "hybrid_cache_checkpoints_level";
pub const HYBRID_CACHE_CHECKPOINT_POLICY_LABEL: &str = "hybrid_cache_checkpoint_policy";

/// Recurrent-state cap spellings in precedence order when both come from the same source.
pub const MAMBA_STATE_CAP_LABELS: [&str; 2] =
    [MAMBA_PATH_STATE_CAP_LABEL, MAMBA_MAX_STATES_PER_PATH_LABEL];

const MAMBA_CACHE_LABELS: [&str; 5] = [
    USES_MAMBA_RADIX_CACHE_LABEL,
    MAMBA_PATH_STATE_CAP_LABEL,
    MAMBA_MAX_STATES_PER_PATH_LABEL,
    HYBRID_CACHE_CHECKPOINTS_LEVEL_LABEL,
    HYBRID_CACHE_CHECKPOINT_POLICY_LABEL,
];

fn parse_mamba_cap(value: &str) -> Option<i64> {
    value.parse::<i64>().ok().filter(|&n| n == -1 || n >= 1)
}

/// Whether groupless KV events follow SGLang's one-state-per-path leaf/branch rule.
pub fn infers_mamba_state_labels<'a>(get: impl Fn(&str) -> Option<&'a str>) -> bool {
    let policy = get(HYBRID_CACHE_CHECKPOINT_POLICY_LABEL);
    if get(USES_MAMBA_RADIX_CACHE_LABEL) != Some("true")
        || !matches!(policy, None | Some("decode") | Some("both"))
    {
        return false;
    }
    if let Some(cap) =
        get(MAMBA_PATH_STATE_CAP_LABEL).or_else(|| get(MAMBA_MAX_STATES_PER_PATH_LABEL))
    {
        return parse_mamba_cap(cap) == Some(1);
    }
    get(HYBRID_CACHE_CHECKPOINTS_LEVEL_LABEL) == Some("2") && policy != Some("both")
}

/// Whether groupless KV events on `worker` follow SGLang's one-state-per-path leaf/branch rule.
#[cfg(feature = "runtime")]
pub fn infers_mamba_state(worker: &dyn Worker) -> bool {
    let labels = &worker.metadata().spec.labels;
    infers_mamba_state_labels(|k| labels.get(k).map(String::as_str))
}

/// Validates one explicit recurrent-state cache label; unrecognized keys are allowed.
pub fn validate_mamba_cache_label(key: &str, value: &str) -> Result<(), &'static str> {
    match key {
        USES_MAMBA_RADIX_CACHE_LABEL if value != "true" && value != "false" => {
            Err("uses_mamba_radix_cache must be \"true\" or \"false\"")
        }
        MAMBA_PATH_STATE_CAP_LABEL if parse_mamba_cap(value).is_none() => {
            Err("mamba_path_state_cap must be -1 or a positive integer")
        }
        MAMBA_MAX_STATES_PER_PATH_LABEL if parse_mamba_cap(value).is_none() => {
            Err("mamba_max_states_per_path must be -1 or a positive integer")
        }
        HYBRID_CACHE_CHECKPOINTS_LEVEL_LABEL if value != "2" && value != "3" => {
            Err("hybrid_cache_checkpoints_level must be \"2\" or \"3\"")
        }
        HYBRID_CACHE_CHECKPOINT_POLICY_LABEL if !matches!(value, "both" | "prefill" | "decode") => {
            Err("hybrid_cache_checkpoint_policy must be \"both\", \"prefill\", or \"decode\"")
        }
        _ => Ok(()),
    }
}

/// Validates explicit recurrent-state cache labels; absent labels are allowed.
pub fn validate_mamba_cache_labels(labels: &HashMap<String, String>) -> Result<(), String> {
    for key in MAMBA_CACHE_LABELS {
        let Some(value) = labels.get(key) else {
            continue;
        };
        if let Err(why) = validate_mamba_cache_label(key, value) {
            if has_control_character(value) {
                return Err(format!("label '{key}' must not contain control characters"));
            }
            return Err(format!("label {why}, not {value:?}"));
        }
    }
    Ok(())
}

/// The value is comma-separated, for example `cache_salt,extra_key`; an absent label means none.
pub const CACHE_PARTITION_FIELDS_LABEL: &str = "cache_partition_fields";

#[cfg(feature = "runtime")]
pub fn cache_partition_fields(runtime: RuntimeType) -> &'static [&'static str] {
    match runtime {
        RuntimeType::Vllm => &["cache_salt"],
        RuntimeType::Sglang => &["cache_salt", "extra_key"],
        RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::TokenSpeed
        | RuntimeType::Unspecified
        | RuntimeType::Generic
        | RuntimeType::External => &[],
    }
}

/// Whether the worker and its gRPC wire both pass the salt and the extra key, respectively.
#[cfg(feature = "runtime")]
pub fn cache_partition_support(worker: &dyn Worker) -> (bool, bool) {
    let spec = &worker.metadata().spec;
    let Some(listed) = spec.labels.get(CACHE_PARTITION_FIELDS_LABEL) else {
        return (false, false);
    };
    let carried = cache_partition_fields(spec.runtime_type);
    let passes = |field: &str| {
        carried.contains(&field) && listed.split(',').any(|name| name.trim() == field)
    };
    (passes("cache_salt"), passes("extra_key"))
}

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

#[cfg(feature = "runtime")]
impl PeerPrefix {
    /// `None` for a worker that states no peer endpoint, and for one that stands for several ranks: a
    /// request could not name the rank that holds its prefix.
    pub(crate) fn of(spec: &WorkerSpec) -> Option<Self> {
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
    #[cfg(feature = "runtime")]
    pub(crate) fn of(spec: &WorkerSpec) -> Self {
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

/// Only vLLM counts: the SGLang wire carries a reference's URL alone.
#[cfg(feature = "runtime")]
fn applies_option(worker: &dyn Worker, label: &str) -> bool {
    let spec = &worker.metadata().spec;
    spec.runtime_type == RuntimeType::Vllm
        && spec.labels.get(label).is_some_and(|value| value == "true")
}

#[cfg(feature = "runtime")]
pub fn worker_applies_hints(worker: &dyn Worker) -> bool {
    applies_option(worker, MM_ITEM_HINTS_LABEL)
}

#[cfg(feature = "runtime")]
pub fn worker_applies_detail(worker: &dyn Worker) -> bool {
    applies_option(worker, MM_ITEM_DETAIL_LABEL)
}

/// Prepared inputs carry detail independently of direct media references.
#[cfg(feature = "runtime")]
pub fn worker_takes_item_detail(worker: &dyn Worker) -> bool {
    worker_applies_detail(worker)
        || (*worker.worker_type() == WorkerType::Encode
            && encode_handoff(worker.metadata().spec.runtime_type)
                == Some(EncodeHandoff::PreparedInput))
}

/// Only a `supports_vision=false` label says so: an absent label reads as vision-capable.
#[cfg(feature = "runtime")]
pub fn worker_language_model_only(worker: &dyn Worker) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get(SUPPORTS_VISION_LABEL)
        .is_some_and(|value| value == "false")
}

#[cfg(feature = "runtime")]
pub fn decode_takes_media_identity(worker: &dyn Worker) -> bool {
    worker.metadata().spec.runtime_type == RuntimeType::Vllm && worker_language_model_only(worker)
}

/// A NIXL handoff always asks the prefill for the media identity. A Mooncake pair asks only when
/// its prefill has an engine id, which a decode cannot answer for.
#[cfg(feature = "runtime")]
pub fn worker_takes_stripped_refs_side(worker: &dyn Worker) -> bool {
    decode_takes_media_identity(worker)
        && worker.metadata().spec.kv_connector.as_deref() == Some(NIXL_CONNECTOR)
}

/// Whether `worker` processes media references itself: a gRPC vLLM worker with any
/// [`MM_PROCESSOR_LABEL`], or a gRPC SGLang worker whose label is [`GATEWAY_PIPELINE_PROCESSOR`].
#[cfg(feature = "runtime")]
pub fn accepts_media_refs(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    *worker.connection_mode() == ConnectionMode::Grpc
        && spec
            .labels
            .get(MM_PROCESSOR_LABEL)
            .is_some_and(|value| match spec.runtime_type {
                RuntimeType::Vllm => !value.is_empty(),
                RuntimeType::Sglang => value
                    .trim()
                    .eq_ignore_ascii_case(GATEWAY_PIPELINE_PROCESSOR),
                _ => false,
            })
}

/// Whether `worker` processes media references with the gateway's own pipeline
/// ([`GATEWAY_PIPELINE_PROCESSOR`]) rather than the engine's.
#[cfg(feature = "runtime")]
pub fn runs_gateway_pipeline(worker: &dyn Worker) -> bool {
    accepts_media_refs(worker)
        && worker
            .metadata()
            .spec
            .labels
            .get(MM_PROCESSOR_LABEL)
            .is_some_and(|value| {
                value
                    .trim()
                    .eq_ignore_ascii_case(GATEWAY_PIPELINE_PROCESSOR)
            })
}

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
    use std::collections::HashMap;
    #[cfg(feature = "runtime")]
    use std::{collections::BTreeSet, sync::Arc};

    use serde::Serialize;

    #[cfg(feature = "runtime")]
    use super::{accepts_media_refs, infers_mamba_state, runs_gateway_pipeline};
    use super::{
        flat_labels, infers_mamba_state_labels, validate_mamba_cache_label,
        validate_mamba_cache_labels,
    };
    #[cfg(feature = "runtime")]
    use crate::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        worker::{ConnectionMode, RuntimeType},
    };

    /// The rows spell the label and the processor's name as words, `mm_processor` and `smg`, so the
    /// module's two constants are held to them.
    #[cfg(feature = "runtime")]
    #[test]
    fn a_worker_processes_media_by_reference_by_its_runtimes_rule() {
        use ConnectionMode::{Grpc, Http, Zmq};
        use RuntimeType::{Generic, Sglang, TokenSpeed, Unspecified, Vllm};
        let rows = [
            (Vllm, Grpc, None, false, false),
            (Vllm, Grpc, Some(""), false, false),
            (Vllm, Grpc, Some("inprocess"), true, false),
            (Vllm, Grpc, Some("redis"), true, false),
            (Vllm, Grpc, Some("smg"), true, true),
            (Vllm, Grpc, Some(" SMG "), true, true),
            (Vllm, Grpc, Some("smg2"), true, false),
            (Sglang, Grpc, None, false, false),
            (Sglang, Grpc, Some(""), false, false),
            (Sglang, Grpc, Some("inprocess"), false, false),
            (Sglang, Grpc, Some("smg"), true, true),
            (Sglang, Grpc, Some("\tSmg "), true, true),
            (TokenSpeed, Grpc, Some("smg"), false, false),
            (Generic, Grpc, Some("smg"), false, false),
            (Unspecified, Grpc, Some("smg"), false, false),
            (Vllm, Http, Some("smg"), false, false),
            (Sglang, Http, Some("smg"), false, false),
            (Vllm, Zmq, Some("smg"), false, false),
        ];
        for (runtime, wire, says, processes, pipeline) in rows {
            let built = <BasicWorkerBuilder>::new("grpc://worker:9000")
                .runtime_type(runtime)
                .connection_mode(wire);
            let built = match says {
                Some(says) => built.label("mm_processor", says),
                None => built,
            };
            let worker = built.build();
            let read = (accepts_media_refs(&worker), runs_gateway_pipeline(&worker));
            assert_eq!(
                read,
                (processes, pipeline),
                "{runtime:?} on {wire:?} under {says:?}"
            );
        }
    }

    #[cfg(feature = "runtime")]
    #[test]
    fn a_worker_s_url_schemes_are_read_when_it_is_built() {
        let rows = [
            (None, &[][..]),
            (Some(""), &[]),
            (Some(" , ,"), &[]),
            (Some("https"), &["https"]),
            (Some(" HTTPS, ,File ,data"), &["https", "file", "data"]),
        ];
        for (says, stated) in rows {
            let built = <BasicWorkerBuilder>::new("grpc://worker:9000");
            let built = match says {
                Some(says) => built.label("mm_media_ref_schemes", says),
                None => built,
            };
            let worker = built.build();
            let schemes = &worker.metadata().media_ref_schemes;
            let read: BTreeSet<_> = schemes.stated().collect();
            assert_eq!(read, stated.iter().copied().collect(), "{says:?}");
            assert_eq!(schemes.refuses_none(), stated.is_empty(), "{says:?}");
            for scheme in ["https", "file", "ftp", ""] {
                let taken = stated.is_empty() || stated.contains(&scheme);
                assert_eq!(schemes.takes(scheme), taken, "'{scheme}' under {says:?}");
            }
            let worker: Arc<dyn Worker> = Arc::new(worker);
            let again = <BasicWorkerBuilder>::carrying(&worker).label("mm_media_ref_schemes", "s3");
            let again = again.build();
            let schemes = &again.metadata().media_ref_schemes;
            assert!(schemes.takes("s3") && !schemes.takes("https"), "{says:?}");
        }
    }

    #[cfg(feature = "runtime")]
    #[test]
    fn a_worker_is_a_peer_only_where_a_request_can_name_its_rank() {
        let two = r#"["10.0.0.2:7100","10.0.0.2:7100/1"]"#;
        let one = r#"["10.0.0.2:7100"]"#;
        let rows = [
            (Some(one), Some("aa"), (None, 1), Some("10.0.0.2:7100")),
            (Some(two), Some("aa"), (Some(1), 2), Some("10.0.0.2:7100/1")),
            (Some(two), Some("aa"), (None, 1), None),
            (Some(two), Some("aa"), (Some(2), 3), None),
            (Some(two), Some("aa"), (None, 2), None),
            (Some(one), Some("aa"), (None, 2), None),
            (Some(one), None, (None, 1), None),
            (None, Some("aa"), (None, 1), None),
            (Some(r#"[""]"#), Some("aa"), (None, 1), None),
            (Some(one), Some(""), (None, 1), None),
            (Some("10.0.0.2:7100"), Some("aa"), (None, 1), None),
        ];
        for (endpoints, identity, (rank, ranks), named) in rows {
            let mut built = <BasicWorkerBuilder>::new("grpc://worker:9000");
            for (key, value) in [
                ("peer_prefix_endpoints", endpoints),
                ("peer_prefix_identity", identity),
            ] {
                if let Some(value) = value {
                    built = built.label(key, value);
                }
            }
            let built = match rank {
                Some(rank) => built.dp_config(rank, ranks),
                None if ranks > 1 => built.zmq_engine_group(ranks),
                None => built,
            };
            let worker = built.build();
            let peer = worker.metadata().peer_prefix.as_ref();
            let endpoint = peer.map(|peer| &*peer.endpoint);
            assert_eq!(endpoint, named, "{endpoints:?} at {rank:?} of {ranks}");
            assert!(peer.is_none_or(|peer| &*peer.identity == "aa"));
        }
    }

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

    #[test]
    fn mamba_state_inference_follows_cap_level_and_policy_rules() {
        let cases: &[(&[(&str, &str)], bool)] = &[
            (&[], false),
            (&[("mamba_path_state_cap", "1")], false),
            (&[("hybrid_cache_checkpoints_level", "2")], false),
            (
                &[
                    ("uses_mamba_radix_cache", "false"),
                    ("mamba_path_state_cap", "1"),
                ],
                false,
            ),
            (&[("uses_mamba_radix_cache", "true")], false),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "1"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "01"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "+1"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_max_states_per_path", "1"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "2"),
                    ("mamba_max_states_per_path", "1"),
                    ("hybrid_cache_checkpoints_level", "2"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "1"),
                    ("mamba_max_states_per_path", "-1"),
                    ("hybrid_cache_checkpoints_level", "3"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "-1"),
                    ("hybrid_cache_checkpoints_level", "2"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_max_states_per_path", "-1"),
                    ("hybrid_cache_checkpoints_level", "2"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("hybrid_cache_checkpoints_level", "2"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("hybrid_cache_checkpoints_level", "2"),
                    ("hybrid_cache_checkpoint_policy", "decode"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("hybrid_cache_checkpoints_level", "2"),
                    ("hybrid_cache_checkpoint_policy", "both"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("hybrid_cache_checkpoints_level", "3"),
                    ("hybrid_cache_checkpoint_policy", "decode"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "1"),
                    ("hybrid_cache_checkpoint_policy", "both"),
                ],
                true,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "1"),
                    ("hybrid_cache_checkpoint_policy", "prefill"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("hybrid_cache_checkpoints_level", "2"),
                    ("hybrid_cache_checkpoint_policy", "prefill"),
                ],
                false,
            ),
            (
                &[
                    ("uses_mamba_radix_cache", "true"),
                    ("mamba_path_state_cap", "1"),
                    ("hybrid_cache_checkpoint_policy", "other"),
                ],
                false,
            ),
        ];
        for &(pairs, expected) in cases {
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|&(k, v)| (k.to_string(), v.to_string()))
                .collect();
            assert_eq!(
                infers_mamba_state_labels(|k| map.get(k).map(String::as_str)),
                expected,
                "labels={pairs:?}"
            );
        }
    }

    #[test]
    fn mamba_cache_label_validation_accepts_valid_and_rejects_malformed() {
        assert_eq!(validate_mamba_cache_labels(&HashMap::new()), Ok(()));
        assert_eq!(
            validate_mamba_cache_label("unrelated_key", "anything"),
            Ok(())
        );

        for (key, val) in [
            ("uses_mamba_radix_cache", "true"),
            ("uses_mamba_radix_cache", "false"),
            ("mamba_path_state_cap", "-1"),
            ("mamba_path_state_cap", "1"),
            ("mamba_path_state_cap", "01"),
            ("mamba_path_state_cap", "+1"),
            ("mamba_path_state_cap", "4"),
            ("mamba_max_states_per_path", "-1"),
            ("mamba_max_states_per_path", "1"),
            ("mamba_max_states_per_path", "01"),
            ("mamba_max_states_per_path", "+1"),
            ("hybrid_cache_checkpoints_level", "2"),
            ("hybrid_cache_checkpoints_level", "3"),
            ("hybrid_cache_checkpoint_policy", "both"),
            ("hybrid_cache_checkpoint_policy", "prefill"),
            ("hybrid_cache_checkpoint_policy", "decode"),
        ] {
            assert_eq!(
                validate_mamba_cache_label(key, val),
                Ok(()),
                "{key}={val} should pass"
            );
            let map = HashMap::from([(key.to_string(), val.to_string())]);
            assert_eq!(
                validate_mamba_cache_labels(&map),
                Ok(()),
                "{key}={val} map should pass"
            );
        }

        for (key, bad) in [
            ("uses_mamba_radix_cache", "yes"),
            ("uses_mamba_radix_cache", "TRUE"),
            ("uses_mamba_radix_cache", ""),
            ("mamba_path_state_cap", "0"),
            ("mamba_path_state_cap", "-0"),
            ("mamba_path_state_cap", "-2"),
            ("mamba_path_state_cap", "two"),
            ("mamba_path_state_cap", "1.0"),
            ("mamba_max_states_per_path", "0"),
            ("mamba_max_states_per_path", "-2"),
            ("mamba_max_states_per_path", "one"),
            ("hybrid_cache_checkpoints_level", "1"),
            ("hybrid_cache_checkpoints_level", "4"),
            ("hybrid_cache_checkpoints_level", "02"),
            ("hybrid_cache_checkpoint_policy", "all"),
            ("hybrid_cache_checkpoint_policy", ""),
        ] {
            assert!(
                validate_mamba_cache_label(key, bad).is_err(),
                "{key}={bad:?} must fail"
            );
            let map = HashMap::from([(key.to_string(), bad.to_string())]);
            let err = validate_mamba_cache_labels(&map).expect_err("malformed map must fail");
            assert!(err.contains(key), "{key}={bad:?}: {err}");
        }

        for (key, bad) in [
            ("uses_mamba_radix_cache", "true\n"),
            ("mamba_path_state_cap", "1\r"),
            ("mamba_max_states_per_path", "1\0"),
            ("hybrid_cache_checkpoints_level", "2\n"),
            ("hybrid_cache_checkpoint_policy", "decode\t"),
        ] {
            let map = HashMap::from([(key.to_string(), bad.to_string())]);
            let err = validate_mamba_cache_labels(&map).expect_err("control char must fail");
            assert!(
                err.contains(key) && err.contains("control characters") && !err.contains(bad),
                "{key}={bad:?}: {err}"
            );
        }
    }

    #[cfg(feature = "runtime")]
    #[test]
    fn noncanonical_one_state_cap_spellings_enable_worker_inference() {
        for key in ["mamba_path_state_cap", "mamba_max_states_per_path"] {
            for val in ["1", "01", "+1"] {
                let labels = HashMap::from([
                    ("uses_mamba_radix_cache".to_string(), "true".to_string()),
                    (key.to_string(), val.to_string()),
                ]);
                assert_eq!(
                    validate_mamba_cache_labels(&labels),
                    Ok(()),
                    "{key}={val} should validate"
                );
                let worker = <BasicWorkerBuilder>::new("grpc://worker:9000")
                    .label("uses_mamba_radix_cache", "true")
                    .label(key, val)
                    .build();
                assert!(
                    infers_mamba_state(&worker),
                    "{key}={val} accepted by validator must enable inference"
                );
            }
            for val in ["2", "02", "+2", "-1"] {
                let worker = <BasicWorkerBuilder>::new("grpc://worker:9000")
                    .label("uses_mamba_radix_cache", "true")
                    .label(key, val)
                    .build();
                assert!(
                    !infers_mamba_state(&worker),
                    "{key}={val} must keep inference disabled"
                );
            }
        }
    }
}
