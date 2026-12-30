//! Microbenchmark for the `GET /workers` response path. Run: `cargo bench -p smg-gateway-benches
//! --bench workers_endpoint`.

use std::{collections::HashMap, hint::black_box, sync::Arc};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use openai_protocol::{
    model_card::ModelCard,
    model_type::ModelType,
    worker::{WorkerInfo, WorkerStatus},
};
use serde::Serialize;
use smg::routers::grpc::backend_client::BasicWorkerBuilder;
use smg_worker::identity::basic::{worker_to_info, Worker, WorkerType};

fn make_labels() -> HashMap<String, String> {
    let pairs = [
        ("tensor_parallel", "4"),
        ("pipeline_parallel", "1"),
        ("data_parallel", "1"),
        ("max_seq_len", "262144"),
        ("max_running_requests", "512"),
        ("is_generation", "true"),
        ("is_embedding", "false"),
        ("has_image_understanding", "true"),
        ("has_audio_understanding", "false"),
        ("load_balance_method", "round_robin"),
        ("weight_version", "default"),
        ("runtime_version", "0.0.0"),
        ("arch_family", "example_arch"),
        ("served_model_name", "example-org/example-model-v1"),
        (
            "model_path",
            "storage://example-bucket/models/example-model-v1",
        ),
        ("deploy_zone", "zone-a"),
    ];
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn make_model() -> ModelCard {
    let mut card = ModelCard::new("example-org/example-model-v1")
        .with_model_type(ModelType::VISION_LLM)
        .with_context_length(262_144)
        .with_tokenizer_path("example-org/example-model-tokenizer");
    card.hf_model_type = Some("example_arch".to_string());
    card.architectures = vec!["ExampleForCausalLM".to_string()];
    card
}

fn make_worker(i: usize) -> Arc<dyn Worker> {
    let worker_type = match i % 3 {
        0 => WorkerType::Prefill,
        1 => WorkerType::Decode,
        _ => WorkerType::Regular,
    };
    let worker =
        BasicWorkerBuilder::new(format!("http://worker-{i}.example.svc.cluster.local:30000"))
            .worker_type(worker_type)
            .status(WorkerStatus::Ready)
            .labels(make_labels())
            .model(make_model())
            .build();
    Arc::new(worker)
}

fn build_workers(n: usize) -> Vec<Arc<dyn Worker>> {
    (0..n).map(make_worker).collect()
}

/// Built from `worker_to_info` so every stage serializes the same fields.
fn deep_clone_info(w: &Arc<dyn Worker>) -> WorkerInfo {
    let mut info = worker_to_info(w);
    info.spec = Arc::new((*info.spec).clone()); // deep clone, then wrap
    info
}

#[derive(Serialize)]
struct Stats {
    prefill_count: usize,
    decode_count: usize,
    regular_count: usize,
}
const STATS: Stats = Stats {
    prefill_count: 0,
    decode_count: 0,
    regular_count: 0,
};

#[derive(Serialize)]
struct Body<'a> {
    workers: &'a [WorkerInfo],
    total: usize,
    stats: Stats,
}

fn serialize_value(infos: &[WorkerInfo]) -> Vec<u8> {
    let value = serde_json::json!({
        "workers": infos,
        "total": infos.len(),
        "stats": { "prefill_count": 0, "decode_count": 0, "regular_count": 0 }
    });
    serde_json::to_vec(&value).unwrap_or_default()
}

fn serialize_direct(infos: &[WorkerInfo]) -> Vec<u8> {
    serde_json::to_vec(&Body {
        workers: infos,
        total: infos.len(),
        stats: STATS,
    })
    .unwrap_or_default()
}

fn stage_original(workers: &[Arc<dyn Worker>]) -> Vec<u8> {
    let infos: Vec<WorkerInfo> = workers.iter().map(deep_clone_info).collect();
    serialize_value(&infos)
}

fn stage_direct_deepclone(workers: &[Arc<dyn Worker>]) -> Vec<u8> {
    let infos: Vec<WorkerInfo> = workers.iter().map(deep_clone_info).collect();
    serialize_direct(&infos)
}

fn stage_arc_direct(workers: &[Arc<dyn Worker>]) -> Vec<u8> {
    let infos: Vec<WorkerInfo> = workers.iter().map(worker_to_info).collect();
    serialize_direct(&infos)
}

fn bench_workers(c: &mut Criterion) {
    const N: usize = 2000;
    let workers = build_workers(N);

    let s1 = stage_original(&workers);
    let s2 = stage_direct_deepclone(&workers);
    let s3 = stage_arc_direct(&workers);
    let v1: serde_json::Value = serde_json::from_slice(&s1).unwrap_or_default();
    let v2: serde_json::Value = serde_json::from_slice(&s2).unwrap_or_default();
    let v3: serde_json::Value = serde_json::from_slice(&s3).unwrap_or_default();
    assert_eq!(v1, v2, "direct must match original");
    assert_eq!(v1, v3, "arc must match original");

    let mut group = c.benchmark_group("workers_endpoint");
    group.throughput(Throughput::Bytes(s3.len() as u64));
    group.bench_function("1_original_value_plus_deepclone", |b| {
        b.iter(|| black_box(stage_original(black_box(&workers))));
    });
    group.bench_function("2_serde_direct_plus_deepclone", |b| {
        b.iter(|| black_box(stage_direct_deepclone(black_box(&workers))));
    });
    group.bench_function("3_serde_direct_plus_arc", |b| {
        b.iter(|| black_box(stage_arc_direct(black_box(&workers))));
    });
    group.finish();
}

criterion_group!(benches, bench_workers);
criterion_main!(benches);
