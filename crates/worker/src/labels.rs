//! Labels of a worker's spec: the names the worker's own code and its hosts
//! read, and the flat map an engine's answer becomes.

use std::collections::HashMap;

pub use crate::inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL};
#[cfg(feature = "runtime")]
use crate::{
    identity::basic::{Worker, NIXL_CONNECTOR},
    pd::encode::{encode_handoff, EncodeHandoff},
    worker::{ConnectionMode, RuntimeType, WorkerType},
};

/// Which discovery provider owns the worker: `kubernetes`, `inference-pool`,
/// `file`, `slurm` or `consul`. A provider's registration carries it, and the
/// health checker reads it to tell a worker that discovery registers again
/// from one that nothing re-adds.
pub const DISCOVERY_PROVIDER_LABEL: &str = "smg.ai/discovery-provider";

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

/// The prefix-cache partition fields that the worker's servicer gives to the
/// engine. The value is comma-separated, for example `cache_salt,extra_key`.
/// An absent label means none.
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

/// Explicit SGLang attention-DP group width label (`attn_dp_size > 1`).
pub const ATTN_DP_SIZE_LABEL: &str = "attn_dp_size";

/// Legacy SGLang boolean label placing all DP schedulers in one attention-DP group.
pub const ENABLE_DP_ATTENTION_LABEL: &str = "enable_dp_attention";

/// Reject malformed operator overrides at either administration endpoint.
/// Discovery may omit these labels and uses the runtime's own defaults.
pub fn validate_attention_dp_label(name: &str, value: &str) -> Result<(), &'static str> {
    match name {
        ATTN_DP_SIZE_LABEL if value.parse::<std::num::NonZeroU32>().is_err() => {
            Err("attn_dp_size must be a positive 32-bit integer")
        }
        ENABLE_DP_ATTENTION_LABEL if value.parse::<bool>().is_err() => {
            Err("enable_dp_attention must be true or false")
        }
        _ => Ok(()),
    }
}

/// The label that carries the media processor a worker advertises
/// (`GetServerInfo.mm_processor`): how it processes the media a request
/// hands it by reference. A worker with no such label processes none. The
/// rule that reads it is `accepts_media_refs`, in a build with the worker's
/// runtime.
pub const MM_PROCESSOR_LABEL: &str = "mm_processor";
/// `true` where the worker applies a reference's pixel limit and frame rate.
pub const MM_ITEM_HINTS_LABEL: &str = "mm_item_hints";
/// `true` where the worker applies a reference's image detail (`MediaRef.detail`).
pub const MM_ITEM_DETAIL_LABEL: &str = "mm_item_detail";

/// The [`MM_PROCESSOR_LABEL`] value of a worker that runs the gateway's own
/// media pipeline in place of the engine's processor (`runs_gateway_pipeline`
/// reads it, in a build with the worker's runtime). It expands a family's
/// anchor exactly as the gateway would, and takes image and video references,
/// never audio.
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

/// Whether `worker` can fetch and process media references itself: a worker
/// on the gRPC wire whose [`MM_PROCESSOR_LABEL`] says so, by its runtime's
/// rule. A vLLM worker processes them under any value that is not empty. An
/// SGLang worker processes them under [`GATEWAY_PIPELINE_PROCESSOR`] alone,
/// read trimmed and in any case. A worker of any other runtime, one on
/// another wire and one with no such label process none.
///
/// It is the rule for whoever states a worker's facts for a placement made
/// elsewhere, and a gateway's own selection reads a worker by it too: the
/// rule stands here alone. This crate's case of it spells the label and the
/// processor's name as words, which holds the two constants to them.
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

/// Whether `worker` processes media references with the gateway's own
/// pipeline ([`GATEWAY_PIPELINE_PROCESSOR`]) rather than the engine's: it
/// processes them at all ([`accepts_media_refs`]), and its label names that
/// pipeline, read trimmed and in any case.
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

/// Whether text contains a Unicode control character.
pub fn has_control_character(text: &str) -> bool {
    text.chars().any(char::is_control)
}

/// The routing data-parallel width an engine's normalized metadata labels
/// report (`dp_size`, `attn_dp_size`, or their product when both appear):
/// `Ok(None)` when neither label is present, or `Err` when a value is not a
/// positive integer whose product fits `usize`.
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
    let (dp_size, attn_dp_size) = (width("dp_size")?, width(ATTN_DP_SIZE_LABEL)?);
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

/// Serialize to flat label map, skipping nulls/zeros/empty.
///
/// Booleans are emitted as `"true"` / `"false"` so downstream consumers
/// (e.g. `is_generation == "false"` for embedding detection) work correctly.
pub fn flat_labels<T: serde::Serialize>(value: &T) -> HashMap<String, String> {
    let mut labels = HashMap::new();
    if let Ok(serde_json::Value::Object(obj)) = serde_json::to_value(value) {
        for (key, val) in obj {
            match val {
                serde_json::Value::String(s) if !s.is_empty() && s != "null" => {
                    labels.insert(key, s);
                }
                serde_json::Value::Number(n) if n.as_f64().is_some_and(|v| v != 0.0) => {
                    // Format integers without decimal point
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
    #[cfg(feature = "runtime")]
    use super::{accepts_media_refs, runs_gateway_pipeline};
    #[cfg(feature = "runtime")]
    use crate::{
        identity::builder::BasicWorkerBuilder,
        worker::{ConnectionMode, RuntimeType},
    };

    /// The rule for a worker's media by reference, a row a worker: its
    /// runtime, its wire and what its `mm_processor` label says, then
    /// whether it processes media by reference and whether by the gateway's
    /// own pipeline. A vLLM worker processes them under any value that is
    /// not empty, an SGLang worker under the gateway's processor alone,
    /// read trimmed and in any case, and no worker of another runtime. A
    /// worker off the gRPC wire processes none, whatever it advertises, and
    /// neither does one with no such label. Only a worker that processes
    /// them runs the gateway's pipeline.
    ///
    /// The rows spell the label and the processor's name as words,
    /// `mm_processor` and `smg`: the words a worker's server info carries.
    /// So the two constants of this module are held to them.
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

    /// A string, a whole number, a fraction, either boolean and a list each
    /// become a label. An empty string, the word `null`, a zero, an empty
    /// list, a null and a nested map become none.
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
