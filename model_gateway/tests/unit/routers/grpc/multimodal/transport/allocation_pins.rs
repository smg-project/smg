//! Borrow cached dtype names so per-item defaults and overrides allocate nothing. A copy can
//! hide in benchmark noise, so `bytes_allocated_during` reads the executable allocator's
//! per-thread counter.

use std::sync::Arc;

use llm_multimodal::{EncoderDtype, Modality};
use openai_protocol::{model_card::ModelCard, worker::RuntimeType};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    test_support::no_health_check,
};

use super::{
    image_wire_facts_over, mm_encoder_input_dtype, mm_sglang_encoder_input_dtype,
    mm_vllm_encoder_input_dtype, DtypeOverrides,
};
use crate::routers::{
    common::snapshot::WorkerRegistry,
    grpc::{
        backend_client::BasicWorkerBuilder, context::WorkerSelection, mode::Mode,
        testing::bytes_allocated_during,
    },
};

const LABEL: &str = "bfloat16";

fn worker(url: &str, runtime: RuntimeType, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new("qwen3-vl"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(runtime)
        .health_config(no_health_check());
    for (key, value) in labels {
        builder = builder.label(*key, *value);
    }
    Arc::new(builder.build())
}

fn selection(url: &str, labels: &[(&str, &str)]) -> WorkerSelection {
    WorkerSelection::Single {
        worker: worker(url, RuntimeType::TokenSpeed, labels).into(),
    }
}

/// TokenSpeed copies the label once per assembly unless overridden. SGLang parses it in place.
#[test]
fn resolving_a_media_items_dtype_allocates_nothing_on_the_default_path() {
    let plain = selection("grpc://plain:8000", &[]);
    let labelled = selection(
        "grpc://labelled:8000",
        &[("multimodal_encoder_dtype", LABEL)],
    );
    // Exclude the one-time environment reads from the measurements.
    let _ = mm_encoder_input_dtype(Modality::Image, Some(&plain));
    let _ = mm_vllm_encoder_input_dtype(Some(&plain));
    let _ = mm_sglang_encoder_input_dtype(Some(&plain));
    // Match inherited overrides using the resolvers' own cells.
    let overrides = DtypeOverrides::from_env();
    let tokenspeed_override = overrides.image.or(overrides.default);
    // Measure the allocator's size class. The length check catches a stalled counter
    // that would otherwise make every zero-allocation check pass.
    let one_copy = bytes_allocated_during(|| drop(std::hint::black_box(LABEL.to_owned())));
    assert!(
        one_copy >= LABEL.len() as u64,
        "the counter reads this thread's allocations: one copy of {LABEL:?} read {one_copy} bytes"
    );
    let label_copy = if tokenspeed_override.is_some() {
        0
    } else {
        one_copy
    };

    let tokenspeed_default = bytes_allocated_during(|| {
        assert_eq!(
            mm_encoder_input_dtype(Modality::Image, Some(&plain)),
            tokenspeed_override.unwrap_or("bfloat16")
        );
    });
    let vllm_default = bytes_allocated_during(|| {
        assert_eq!(
            mm_vllm_encoder_input_dtype(Some(&plain)),
            overrides.vllm.unwrap_or("float32")
        );
    });
    let sglang_default = bytes_allocated_during(|| {
        assert_eq!(
            mm_sglang_encoder_input_dtype(Some(&plain)),
            EncoderDtype::Float32
        );
    });
    let sglang_label = bytes_allocated_during(|| {
        assert_eq!(
            mm_sglang_encoder_input_dtype(Some(&labelled)),
            EncoderDtype::BFloat16
        );
    });
    let tokenspeed_label = bytes_allocated_during(|| {
        assert_eq!(
            mm_encoder_input_dtype(Modality::Image, Some(&labelled)),
            tokenspeed_override.unwrap_or(LABEL)
        );
    });

    let read = [
        ("TokenSpeed, the default", tokenspeed_default),
        ("vLLM, the default", vllm_default),
        ("SGLang, the default", sglang_default),
        ("SGLang, a worker's label", sglang_label),
        ("TokenSpeed, a worker's label", tokenspeed_label),
    ];
    let pinned = [
        ("TokenSpeed, the default", 0),
        ("vLLM, the default", 0),
        ("SGLang, the default", 0),
        ("SGLang, a worker's label", 0),
        ("TokenSpeed, a worker's label", label_copy),
    ];
    assert_eq!(
        read, pinned,
        "bytes allocated per resolution (read, pinned)"
    );
}

/// Measure the in-place walk after the first read builds snapshots for the changed membership.
#[test]
fn the_pools_one_pass_dtype_read_allocates_nothing() {
    let registry = WorkerRegistry::new();
    for url in [
        "grpc://a:8000",
        "grpc://b:8000",
        "grpc://c:8000",
        "grpc://d:8000",
    ] {
        registry
            .register(worker(
                url,
                RuntimeType::TokenSpeed,
                &[("multimodal_encoder_dtype", LABEL)],
            ))
            .expect("register");
    }
    let pools = Mode::Regular.multimodal_wire_pools();
    let plain = DtypeOverrides::default();
    let walk = || image_wire_facts_over(&registry, "qwen3-vl", pools, Some(&plain), &|| false);
    assert_eq!(walk().dtype, Some(EncoderDtype::BFloat16));
    let bytes = bytes_allocated_during(|| {
        assert_eq!(walk().dtype, Some(EncoderDtype::BFloat16));
    });
    assert_eq!(bytes, 0, "the pools are walked in place");
}
