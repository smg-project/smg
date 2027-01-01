//! Labels of a worker's spec, and the flat map an engine's answer becomes.

#[doc(inline)]
pub use smg_worker_types::labels::*;

#[cfg(feature = "runtime")]
use crate::{
    identity::basic::{Worker, NIXL_CONNECTOR},
    pd::encode::{encode_handoff, EncodeHandoff},
    worker::{ConnectionMode, RuntimeType, WorkerType},
};

#[cfg(feature = "runtime")]
pub fn shadow_set(worker: &dyn Worker) -> Option<&str> {
    let labels = &worker.metadata().spec.labels;
    labels.get(SHADOW_LABEL).map(String::as_str)
}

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

#[cfg(test)]
#[cfg(feature = "runtime")]
mod tests {
    use std::{collections::BTreeSet, sync::Arc};

    use super::{accepts_media_refs, runs_gateway_pipeline};
    use crate::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        worker::{ConnectionMode, RuntimeType},
    };

    /// The rows spell the label and the processor's name as words, `mm_processor` and `smg`, so the
    /// module's two constants are held to them.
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
}
