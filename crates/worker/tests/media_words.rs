//! The worker's words on media, read of its labels, its runtime and its wire:
//! whether it processes media by reference, by which pipeline, and whether
//! it takes images.
#![cfg(feature = "test-util")]

use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    labels::{
        accepts_media_refs, runs_gateway_pipeline, worker_language_model_only,
        GATEWAY_PIPELINE_PROCESSOR, MM_PROCESSOR_LABEL, SUPPORTS_VISION_LABEL,
    },
    test_support::BasicWorkerBuilder,
};

fn worker(runtime: RuntimeType, mode: ConnectionMode, labels: &[(&str, &str)]) -> impl Worker {
    let mut builder = BasicWorkerBuilder::new("grpc://127.0.0.1:9000")
        .runtime_type(runtime)
        .connection_mode(mode);
    for &(key, value) in labels {
        builder = builder.label(key, value);
    }
    builder.build()
}

/// A gRPC vLLM worker processes references under any processor it names,
/// an SGLang one under the gateway's pipeline alone; no other runtime, wire
/// or missing label processes any.
#[test]
fn media_by_reference_is_the_runtimes_rule_on_the_grpc_wire_alone() {
    let gateway = format!(" {} ", GATEWAY_PIPELINE_PROCESSOR.to_uppercase());
    // (runtime, wire, label, by reference, by the gateway's pipeline)
    let cases = [
        (
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("engine"),
            true,
            false,
        ),
        (
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some(gateway.as_str()),
            true,
            true,
        ),
        (
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some(""),
            false,
            false,
        ),
        (RuntimeType::Vllm, ConnectionMode::Grpc, None, false, false),
        (
            RuntimeType::Vllm,
            ConnectionMode::Http,
            Some("engine"),
            false,
            false,
        ),
        (
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            Some(gateway.as_str()),
            true,
            true,
        ),
        (
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            Some("engine"),
            false,
            false,
        ),
        (
            RuntimeType::Sglang,
            ConnectionMode::Http,
            Some(gateway.as_str()),
            false,
            false,
        ),
        (
            RuntimeType::Trtllm,
            ConnectionMode::Grpc,
            Some(gateway.as_str()),
            false,
            false,
        ),
    ];
    for (runtime, mode, label, refs, pipeline) in cases {
        let labels: Vec<_> = label
            .map(|value| (MM_PROCESSOR_LABEL, value))
            .into_iter()
            .collect();
        let worker = worker(runtime, mode, &labels);
        assert_eq!(
            (accepts_media_refs(&worker), runs_gateway_pipeline(&worker)),
            (refs, pipeline),
            "{runtime:?} on {mode:?} under {label:?}"
        );
    }
}

/// Only a `supports_vision` label of `false` says a worker takes no images.
#[test]
fn a_worker_takes_images_unless_its_label_says_false() {
    for (label, images) in [
        (None, true),
        (Some("false"), false),
        (Some("true"), true),
        (Some("False"), true),
        (Some(""), true),
    ] {
        let labels: Vec<_> = label
            .map(|value| (SUPPORTS_VISION_LABEL, value))
            .into_iter()
            .collect();
        let worker = worker(RuntimeType::Vllm, ConnectionMode::Grpc, &labels);
        assert_eq!(!worker_language_model_only(&worker), images, "{label:?}");
    }
}
