use std::{
    collections::HashSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::engine::FixedFacts;
use smg_worker::{
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType, WorkerType},
    test_support::{no_health_check, worker_with_model_aliases},
};

use super::*;
use crate::routers::{
    common::place_request::{stated_facts, wire_number},
    grpc::backend_client::BasicWorkerBuilder,
};

fn worker_with_a_window(url: &str, model: &str, window: u32) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .models(vec![ModelCard::new(model).with_context_length(window)])
            .build(),
    )
}

fn a_regular_floor_of(window: u32) -> WindowFloor {
    WindowFloor {
        budget: Some(window),
        prefill: None,
    }
}

fn the_narrowest_window(model_id: &str) -> impl Fn(&[Arc<dyn Worker>]) -> WindowFloor + '_ {
    move |workers| WindowFloor {
        budget: workers
            .iter()
            .filter_map(|worker| worker.context_length(model_id))
            .min(),
        prefill: None,
    }
}

#[test]
fn a_refresh_that_changes_a_card_is_read_by_the_next_kept_answer() {
    let registry = WorkerRegistry::new();
    let worker = worker_with_a_window("grpc://127.0.0.1:8401", "qwen", 8_192);
    registry.register(Arc::clone(&worker)).unwrap();
    let floor = |snapshot: &ModelWorkerSnapshot| {
        snapshot.window_floor(
            RoutingPool::GrpcPipelineRegular,
            "qwen",
            the_narrowest_window("qwen"),
        )
    };
    let model = registry.model_routing_snapshot("qwen").unwrap();
    let global = registry.global_generation();
    assert_eq!(floor(&model), Some(a_regular_floor_of(8_192)));
    assert_eq!(floor(&global), Some(a_regular_floor_of(8_192)));

    assert!(registry.refresh_models(
        &worker,
        vec![ModelCard::new("qwen").with_context_length(4_096)],
    ));
    assert_eq!(floor(&model), Some(a_regular_floor_of(8_192)));
    assert_eq!(floor(&global), Some(a_regular_floor_of(8_192)));
    let model = registry.model_routing_snapshot("qwen").unwrap();
    assert_eq!(floor(&model), Some(a_regular_floor_of(4_096)));
    assert_eq!(
        floor(&registry.global_generation()),
        Some(a_regular_floor_of(4_096))
    );
}

fn the_reasoning_parser_named(
    readings: &AtomicUsize,
) -> impl Fn(&[Arc<dyn Worker>]) -> ModelLabels + '_ {
    move |workers| {
        readings.fetch_add(1, Ordering::Relaxed);
        ModelLabels {
            table: None,
            tool_parser: None,
            reasoning_parser: workers.iter().find_map(|worker| {
                let card = worker.models().into_iter().find(|card| card.id == "qwen")?;
                card.reasoning_parser
            }),
            grammar_start: GrammarStart::Unknown,
            vocabulary: TagVocabulary::Current,
        }
    }
}

#[test]
fn what_the_workers_say_together_is_read_once_for_a_membership() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8401")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("qwen").with_reasoning_parser("qwen3")])
            .build(),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let readings = AtomicUsize::new(0);
    let read = the_reasoning_parser_named(&readings);
    let parser = |snapshot: &ModelWorkerSnapshot, model_id: &str| {
        snapshot
            .labels(model_id, &read)
            .map(|labels| labels.reasoning_parser.clone())
    };
    let model = registry.model_routing_snapshot("qwen").unwrap();
    for _request in 0..3 {
        assert_eq!(parser(&model, "qwen"), Some(Some("qwen3".to_string())));
    }
    assert_eq!(readings.load(Ordering::Relaxed), 1);
    for _request in 0..2 {
        assert_eq!(parser(&model, "Qwen"), Some(Some("qwen3".to_string())));
    }
    assert_eq!(
        parser(&registry.get_routing_snapshot("nobody"), "nobody"),
        None
    );
    assert_eq!(readings.load(Ordering::Relaxed), 2);

    assert!(registry.refresh_models(
        &worker,
        vec![ModelCard::new("qwen").with_reasoning_parser("olmo3")],
    ));
    assert_eq!(parser(&model, "qwen"), Some(Some("qwen3".to_string())));
    let model = registry.model_routing_snapshot("qwen").unwrap();
    for _request in 0..3 {
        assert_eq!(parser(&model, "qwen"), Some(Some("olmo3".to_string())));
    }
    assert_eq!(readings.load(Ordering::Relaxed), 3);
}

fn the_spelling_read<'a>(
    spelling: &'a str,
    walked: &'a AtomicUsize,
) -> impl Fn(&[Arc<dyn Worker>]) -> ModelLabels + 'a {
    move |workers| {
        walked.fetch_add(workers.len(), Ordering::Relaxed);
        ModelLabels {
            table: None,
            tool_parser: None,
            reasoning_parser: Some(spelling.to_string()),
            grammar_start: GrammarStart::Unknown,
            vocabulary: TagVocabulary::Current,
        }
    }
}

#[test]
fn a_second_spelling_reads_its_labels_without_walking_the_workers() {
    let registry = WorkerRegistry::new();
    for at in 0..64 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 9000 + at))
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("qwen")
                .with_alias("q")
                .with_reasoning_parser("qwen3")])
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let walked = AtomicUsize::new(0);
    let parser = |snapshot: &ModelWorkerSnapshot, spelling: &str| {
        let read = the_spelling_read(spelling, &walked);
        let labels = snapshot.labels(spelling, &read).cloned();
        labels.unwrap_or_else(|| read(snapshot)).reasoning_parser
    };
    let model = registry.model_routing_snapshot("qwen").unwrap();
    for spelling in ["qwen", "q"] {
        assert_eq!(parser(&model, spelling).as_deref(), Some(spelling));
    }
    walked.store(0, Ordering::Relaxed);

    for spelling in ["q", "qwen", "q"] {
        assert_eq!(parser(&model, spelling).as_deref(), Some(spelling));
    }
    assert_eq!(walked.load(Ordering::Relaxed), 0, "workers walked");

    // The kept spellings are a fixed few, so what a client writes cannot grow the snapshot.
    let others = (KEPT_SPELLINGS - 2..KEPT_SPELLINGS).map(|at| format!("qwen-{at}"));
    for spelling in others {
        let read = the_spelling_read(&spelling, &walked);
        assert!(model.labels(&spelling, &read).is_some());
    }
    let past = the_spelling_read("qwen-past", &walked);
    assert!(model.labels("qwen-past", &past).is_none());
    assert!(model.labels("q", &past).is_some());
}

#[test]
fn a_refresh_publishes_the_snapshot_of_every_model_that_holds_the_worker() {
    let registry = WorkerRegistry::new();
    let cards = |window| {
        vec![
            ModelCard::new("qwen").with_context_length(window),
            ModelCard::new("llama").with_context_length(window),
        ]
    };
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8401")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .models(cards(8_192))
            .build(),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let floor = |model_id: &str| {
        registry
            .model_routing_snapshot(model_id)
            .unwrap()
            .window_floor(
                RoutingPool::GrpcPipelineRegular,
                model_id,
                the_narrowest_window(model_id),
            )
    };
    for model_id in ["qwen", "llama"] {
        assert_eq!(floor(model_id), Some(a_regular_floor_of(8_192)));
    }

    assert!(registry.refresh_models(&worker, cards(4_096)));
    for model_id in ["qwen", "llama"] {
        assert_eq!(
            floor(model_id),
            Some(a_regular_floor_of(4_096)),
            "{model_id}"
        );
    }
}

#[test]
fn a_pools_window_floor_is_kept_with_the_spelling_it_was_read_for() {
    let registry = WorkerRegistry::new();
    let card = |window| {
        ModelCard::new("qwen")
            .with_alias("qwen-latest")
            .with_context_length(window)
    };
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8401")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .models(vec![card(8_192)])
            .build(),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let snapshot = registry.model_routing_snapshot("qwen").unwrap();
    let pool = RoutingPool::GrpcPipelineRegular;
    assert_eq!(
        snapshot.window_floor(pool, "qwen", the_narrowest_window("qwen")),
        Some(a_regular_floor_of(8_192))
    );
    assert_eq!(
        snapshot.window_floor(pool, "qwen-latest", the_narrowest_window("qwen-latest")),
        None
    );
    assert_eq!(
        snapshot.window_floor(pool, "qwen", the_narrowest_window("qwen")),
        Some(a_regular_floor_of(8_192))
    );
    worker.set_models(vec![card(4_096)]);
    assert_eq!(worker.context_length("qwen"), Some(4_096));
    assert_eq!(
        snapshot.window_floor(pool, "qwen", the_narrowest_window("qwen")),
        Some(a_regular_floor_of(8_192))
    );
    for spelling in ["qwen", "qwen-latest"] {
        assert_eq!(
            snapshot.window_floor(
                RoutingPool::GrpcDecode,
                spelling,
                the_narrowest_window(spelling)
            ),
            Some(WindowFloor::default())
        );
    }
}

#[test]
fn a_refresh_that_repeats_the_cards_publishes_nothing() {
    let registry = WorkerRegistry::new();
    let worker = worker_with_a_window("grpc://127.0.0.1:8401", "qwen", 8_192);
    registry.register(Arc::clone(&worker)).unwrap();
    let model = registry.model_routing_snapshot("qwen").unwrap();
    let global = registry.global_generation();

    for window in [8_192, 4_096, 4_096] {
        let changed = worker.context_length("qwen") != Some(window);
        let model = registry.model_routing_snapshot("qwen").unwrap();
        let global = registry.global_generation();
        assert_eq!(
            registry.refresh_models(
                &worker,
                vec![ModelCard::new("qwen").with_context_length(window)],
            ),
            changed
        );
        assert_eq!(
            Arc::ptr_eq(&model, &registry.model_routing_snapshot("qwen").unwrap()),
            !changed
        );
        assert_eq!(
            Arc::ptr_eq(&global, &registry.global_generation()),
            !changed
        );
    }
    assert!(!Arc::ptr_eq(
        &model,
        &registry.model_routing_snapshot("qwen").unwrap()
    ));
    assert!(!Arc::ptr_eq(&global, &registry.global_generation()));
}

#[test]
fn a_refresh_keeps_the_list_its_order_and_its_handles() {
    let registry = WorkerRegistry::new();
    let workers = [
        "grpc://127.0.0.1:8401",
        "grpc://127.0.0.1:8402",
        "grpc://127.0.0.1:8403",
    ]
    .map(|url| worker_with_a_window(url, "qwen", 8_192));
    for worker in &workers {
        registry.register(Arc::clone(worker)).unwrap();
    }
    let list = registry.get_by_model("qwen");
    let fleet = registry.get_routing_workers();

    for (refreshed, card) in [
        (
            &workers[1],
            ModelCard::new("qwen").with_context_length(4_096),
        ),
        (
            &workers[0],
            ModelCard::new("llama").with_context_length(4_096),
        ),
    ] {
        let before = registry.model_routing_snapshot("qwen").unwrap();
        assert!(registry.refresh_models(refreshed, vec![card]));
        let after = registry.model_routing_snapshot("qwen").unwrap();
        assert!(!Arc::ptr_eq(&before, &after));
        assert!(Arc::ptr_eq(&list, &registry.get_by_model("qwen")));
        assert!(registry.get_by_model("llama").is_empty());
        let fleet_now = registry.get_routing_workers();
        assert_eq!(fleet.len(), fleet_now.len());
        assert!(fleet
            .iter()
            .zip(fleet_now.iter())
            .all(|(before, after)| Arc::ptr_eq(before, after)));
    }
    assert!(list
        .iter()
        .zip(&workers)
        .all(|(listed, registered)| Arc::ptr_eq(listed, registered)));
}

#[test]
fn a_pool_is_lent_with_the_wire_each_of_its_workers_is_on() {
    let registry = WorkerRegistry::new();
    let registered = [
        ("grpc://w:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://w:2", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("http://w:3", ConnectionMode::Http, RuntimeType::Vllm),
    ];
    for (url, connection, runtime) in registered {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("llama-3"))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(connection)
                    .runtime_type(runtime)
                    .health_config(no_health_check())
                    .build(),
            ))
            .unwrap();
    }
    let snapshot = registry.get_routing_snapshot("llama-3");
    let stated = |pool: RoutingPool| -> Vec<(String, u32)> {
        let lent = snapshot.lent(pool);
        assert!(Arc::ptr_eq(lent.workers, snapshot.pool(pool)));
        let facts = lent.facts.expect("one fact a worker");
        assert_eq!(facts.len(), lent.workers.len());
        assert_eq!(
            facts,
            &*stated_facts(lent.workers),
            "what the gateway states"
        );
        let wire_of = |(worker, facts): (&Arc<dyn Worker>, &FixedFacts)| {
            (worker.url().to_owned(), facts.demands.runtime)
        };
        let mut stated: Vec<_> = lent.workers.iter().zip(facts).map(wire_of).collect();
        stated.sort();
        stated
    };
    let on = |url: &str, runtime, connection| (url.to_owned(), wire_number(runtime, connection));
    assert_eq!(
        stated(RoutingPool::GrpcPipelineRegular),
        [
            on("grpc://w:1", RuntimeType::Sglang, ConnectionMode::Grpc),
            on("grpc://w:2", RuntimeType::Vllm, ConnectionMode::Grpc),
        ]
    );
    assert_eq!(
        stated(RoutingPool::HttpRegular),
        [on("http://w:3", RuntimeType::Vllm, ConnectionMode::Http)]
    );
    assert!(stated(RoutingPool::HttpPrefill).is_empty());

    let grpc = snapshot.lent(RoutingPool::GrpcPipelineRegular);
    let again = snapshot.lent(RoutingPool::GrpcPipelineRegular);
    let http = snapshot.lent(RoutingPool::HttpRegular);
    assert!(std::ptr::eq(grpc.cell, again.cell));
    assert!(std::ptr::eq(grpc.workers, again.workers));
    let at = |list: LentList<'_>| list.facts.map(<[FixedFacts]>::as_ptr);
    assert_eq!(at(grpc), at(again));
    assert!(!std::ptr::eq(grpc.cell, http.cell));
}

#[test]
fn routing_pool_reuses_uniform_model_snapshot() {
    let registry = WorkerRegistry::new();
    for url in ["http://worker1:8080", "http://worker2:8080"] {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("llama-3"))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .health_config(no_health_check())
                    .build(),
            ))
            .unwrap();
    }

    let all = registry.get_by_model("llama-3");
    let first = registry.get_routing_pool("llama-3", RoutingPool::HttpRegular);
    let second = registry.get_routing_pool("llama-3", RoutingPool::HttpRegular);

    assert!(Arc::ptr_eq(&all, &first));
    assert!(Arc::ptr_eq(&first, &second));
}

#[test]
fn routing_pool_is_cached_and_replaced_with_membership_snapshot() {
    let registry = WorkerRegistry::new();
    let http_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://worker1:8080")
                .model(ModelCard::new("llama-3"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .build(),
        ))
        .unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://worker2:8080")
                .model(ModelCard::new("llama-3"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        ))
        .unwrap();

    let first = registry.get_routing_pool("llama-3", RoutingPool::HttpRegular);
    let second = registry.get_routing_pool("llama-3", RoutingPool::HttpRegular);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].url(), "http://worker1:8080");
    assert!(Arc::ptr_eq(&first, &second));

    registry
        .transition_status(&http_id, WorkerStatus::NotReady)
        .unwrap();
    let after_health_change = registry.get_routing_pool("llama-3", RoutingPool::HttpRegular);
    assert!(Arc::ptr_eq(&first, &after_health_change));
    assert!(!after_health_change[0].is_available());

    registry.remove(&http_id).unwrap();
    let after_remove = registry.get_routing_pool("llama-3", RoutingPool::HttpRegular);
    assert!(after_remove.is_empty());
    assert!(!Arc::ptr_eq(&first, &after_remove));
    assert_eq!(first.len(), 1, "held snapshots remain immutable");
}

#[test]
fn wildcard_routing_pool_reuses_global_snapshot() {
    let registry = WorkerRegistry::new();
    let http_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .model(ModelCard::new("model-a"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    );
    let http_id = registry.register(http_worker.clone()).unwrap();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://worker2:8080")
                .model(ModelCard::new("model-b"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        ))
        .unwrap();

    let before = Arc::strong_count(&http_worker);
    let first = registry.get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpRegular);
    let after_first = Arc::strong_count(&http_worker);
    let second = registry.get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpRegular);

    assert_eq!(first.len(), 1);
    assert_eq!(first[0].url(), "http://worker1:8080");
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(after_first, before, "publication already built the pool");
    assert_eq!(Arc::strong_count(&http_worker), after_first);

    registry
        .transition_status(&http_id, WorkerStatus::NotReady)
        .unwrap();
    let after_health_change = registry.get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpRegular);
    assert!(Arc::ptr_eq(&first, &after_health_change));
    assert!(!after_health_change[0].is_available());

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker1:8080")
            .model(ModelCard::new("model-a"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    assert!(registry.replace(&http_id, replacement));
    let after_replace = registry.get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpRegular);
    assert!(after_replace.is_empty());
    assert!(!Arc::ptr_eq(&first, &after_replace));
    assert_eq!(
        registry
            .get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::GrpcPipelineRegular)
            .len(),
        2
    );
    assert_eq!(first.len(), 1, "held snapshots remain immutable");
}

#[test]
fn concurrent_global_snapshot_updates_preserve_all_workers() {
    let registry = Arc::new(WorkerRegistry::new());
    std::thread::scope(|scope| {
        for i in 0..8 {
            let registry = Arc::clone(&registry);
            scope.spawn(move || {
                registry
                    .register(Arc::new(
                        BasicWorkerBuilder::new(format!("http://worker{i}:8080"))
                            .worker_type(WorkerType::Regular)
                            .connection_mode(ConnectionMode::Http)
                            .health_config(no_health_check())
                            .build(),
                    ))
                    .unwrap();
            });
        }
    });

    let workers = registry.get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpRegular);
    assert_eq!(workers.len(), 8);
    assert_eq!(
        workers
            .iter()
            .map(|worker| worker.url())
            .collect::<HashSet<_>>()
            .len(),
        8
    );
}

/// The writer replaces the prefill worker before the decode worker, so generation(prefill) >=
/// generation(decode) in every real state; a torn pair must never be published.
#[test]
fn global_snapshot_never_publishes_a_torn_generation() {
    use std::sync::atomic::AtomicBool;

    fn pd_worker(url: &str, worker_type: WorkerType, generation: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("model"))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .label("generation", generation.to_string())
                .health_config(no_health_check())
                .build(),
        )
    }

    fn generation(pool: &[Arc<dyn Worker>]) -> usize {
        pool[0]
            .metadata()
            .spec
            .labels
            .get("generation")
            .and_then(|generation| generation.parse().ok())
            .expect("every test worker carries a generation label")
    }

    let registry = WorkerRegistry::new();
    registry.register_or_replace(pd_worker("grpc://prefill:1", WorkerType::Prefill, 0));
    registry.register_or_replace(pd_worker("grpc://decode:1", WorkerType::Decode, 0));

    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for generation in 1..=300 {
                registry.register_or_replace(pd_worker(
                    "grpc://prefill:1",
                    WorkerType::Prefill,
                    generation,
                ));
                registry.register_or_replace(pd_worker(
                    "grpc://decode:1",
                    WorkerType::Decode,
                    generation,
                ));
            }
            done.store(true, Ordering::Release);
        });
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                let snapshot = registry.get_routing_snapshot(UNKNOWN_MODEL_ID);
                let prefill = snapshot.pool(RoutingPool::GrpcPrefill);
                let decode = snapshot.pool(RoutingPool::GrpcDecode);
                if prefill.is_empty() || decode.is_empty() {
                    continue;
                }
                assert!(
                    generation(prefill) >= generation(decode),
                    "torn snapshot: decode generation passed prefill"
                );
            }
        });
    });
}

#[test]
fn routing_pools_filter_regular_workers_by_transport() {
    let registry = WorkerRegistry::new();
    let (sglang, tokenspeed) = (RuntimeType::Sglang, RuntimeType::TokenSpeed);
    let workers = [
        (
            "http://regular",
            WorkerType::Regular,
            ConnectionMode::Http,
            sglang,
        ),
        (
            "grpc://regular",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            sglang,
        ),
        (
            "zmq://regular",
            WorkerType::Regular,
            ConnectionMode::Zmq,
            sglang,
        ),
        (
            "http://prefill",
            WorkerType::Prefill,
            ConnectionMode::Http,
            sglang,
        ),
        (
            "grpc://prefill",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            sglang,
        ),
        (
            "zmq://prefill",
            WorkerType::Prefill,
            ConnectionMode::Zmq,
            sglang,
        ),
        (
            "zmq://ts-prefill",
            WorkerType::Prefill,
            ConnectionMode::Zmq,
            tokenspeed,
        ),
        (
            "http://decode",
            WorkerType::Decode,
            ConnectionMode::Http,
            sglang,
        ),
        (
            "grpc://decode",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            sglang,
        ),
        (
            "zmq://ts-decode",
            WorkerType::Decode,
            ConnectionMode::Zmq,
            tokenspeed,
        ),
        (
            "grpc://encode",
            WorkerType::Encode,
            ConnectionMode::Grpc,
            sglang,
        ),
        (
            "http://encode",
            WorkerType::Encode,
            ConnectionMode::Http,
            sglang,
        ),
        (
            "zmq://ts-encode",
            WorkerType::Encode,
            ConnectionMode::Zmq,
            tokenspeed,
        ),
    ];
    for (url, worker_type, connection_mode, runtime_type) in workers {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("model"))
                    .worker_type(worker_type)
                    .connection_mode(connection_mode)
                    .runtime_type(runtime_type)
                    .health_config(no_health_check())
                    .build(),
            ))
            .unwrap();
    }

    let urls = |pool| {
        registry
            .get_routing_pool("model", pool)
            .iter()
            .map(|worker| worker.url().to_string())
            .collect::<HashSet<_>>()
    };

    assert_eq!(
        urls(RoutingPool::HttpRegular),
        HashSet::from(["http://regular".to_string()])
    );
    assert_eq!(
        urls(RoutingPool::GrpcPipelineRegular),
        HashSet::from(["grpc://regular".to_string(), "zmq://regular".to_string()])
    );
    // The disaggregated pools hold gRPC workers and direct-ZMQ engines whose wire carries the
    // rendezvous and the encode request.
    assert_eq!(
        urls(RoutingPool::GrpcPrefill),
        HashSet::from(["grpc://prefill".to_string(), "zmq://ts-prefill".to_string()])
    );
    assert_eq!(
        urls(RoutingPool::GrpcDecode),
        HashSet::from(["grpc://decode".to_string(), "zmq://ts-decode".to_string()])
    );
    assert_eq!(
        urls(RoutingPool::GrpcEncode),
        HashSet::from(["grpc://encode".to_string(), "zmq://ts-encode".to_string()])
    );
    // The HTTP PD pools are HTTP-only: the router proxies plain HTTP to
    // the selected URL, so gRPC and ZMQ workers must never be selectable.
    assert_eq!(
        urls(RoutingPool::HttpPrefill),
        HashSet::from(["http://prefill".to_string()])
    );
    assert_eq!(
        urls(RoutingPool::HttpDecode),
        HashSet::from(["http://decode".to_string()])
    );
}

#[test]
fn routing_pool_alias_reuses_canonical_snapshot() {
    let registry = WorkerRegistry::new();
    registry
        .register(worker_with_model_aliases(
            "http://worker:8080",
            "canonical-model",
            &["model-alias"],
            WorkerType::Regular,
        ))
        .unwrap();

    let canonical = registry.get_routing_pool("canonical-model", RoutingPool::HttpRegular);
    let alias = registry.get_routing_pool("model-alias", RoutingPool::HttpRegular);
    assert!(Arc::ptr_eq(&canonical, &alias));
}

/// A ZMQ worker whose handshake driver is in flight, holding the socket
/// binds derived from `dir`. The handshake takes an OS-assigned loopback
/// port: the port derived from a temporary ipc path is a hash into a band
/// other listeners on the host may hold, and a collision there fails the
/// handshake bind after the data-plane sockets are already bound.
fn connecting_zmq_worker(dir: &std::path::Path) -> Arc<BasicWorker> {
    let worker = Arc::new(
        BasicWorkerBuilder::new(format!("ipc://{}", dir.join("ts0.ipc").display()))
            .connection_mode(ConnectionMode::Zmq)
            .zmq_handshake_address("tcp://127.0.0.1:0")
            .health_config(no_health_check())
            .build(),
    );
    assert!(
        !worker.zmq_health_check(),
        "worker is not ready until the handshake lands"
    );
    assert!(
        worker.zmq_connect_abort.load_full().is_some(),
        "probe must start the background handshake driver"
    );
    worker
}

/// A removed worker's ZMQ handshake driver must not outlive its registry entry: it holds the
/// worker's socket binds until it lands, which would fail a re-registration at the same URL.
#[tokio::test]
async fn remove_aborts_the_zmq_handshake_driver() {
    let dir = tempfile::tempdir().unwrap();
    let registry = WorkerRegistry::new();
    let worker = connecting_zmq_worker(dir.path());

    let id = registry
        .register(worker.clone() as Arc<dyn Worker>)
        .unwrap();
    registry.remove(&id).expect("worker removed");

    assert!(
        worker.zmq_connect_abort.load_full().is_none(),
        "removal must abort the in-flight handshake driver"
    );
}

#[tokio::test]
async fn replace_aborts_the_replaced_workers_zmq_handshake_driver() {
    let dir = tempfile::tempdir().unwrap();
    let registry = WorkerRegistry::new();
    let worker = connecting_zmq_worker(dir.path());
    let url = worker.url().to_string();

    let id = registry
        .register(worker.clone() as Arc<dyn Worker>)
        .unwrap();
    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Zmq)
            .health_config(no_health_check())
            .build(),
    );
    assert!(registry.replace(&id, replacement));

    assert!(
        worker.zmq_connect_abort.load_full().is_none(),
        "replacement must abort the replaced worker's handshake driver"
    );
}

#[test]
fn a_model_the_registry_never_saw_has_no_generation() {
    let registry = WorkerRegistry::new();
    registry
        .register(worker_with_a_window("grpc://127.0.0.1:8431", "qwen", 8_192))
        .unwrap();

    assert!(registry.model_routing_snapshot("qwen").is_some());
    assert!(registry.model_routing_snapshot("never-seen").is_none());
    assert!(registry.get_routing_snapshot("never-seen").is_empty());
}

#[test]
fn encode_columns_prepared_input_reads_do_not_grow_with_encoders() {
    let make_encoder = |url: &str, runtime: RuntimeType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .health_config(no_health_check())
                .model(ModelCard::new("qwen"))
                .build(),
        )
    };
    let reads = AtomicUsize::new(0);
    let offer = |worker: &dyn Worker| {
        reads.fetch_add(1, Ordering::Relaxed);
        let mut of = EncodeOffer::default();
        of.handoff = match worker.metadata().spec.runtime_type {
            RuntimeType::Sglang => EncodeHandoff::PreparedInput,
            _ => EncodeHandoff::Rendezvous,
        };
        of
    };
    for encoders in [4usize, 64] {
        let registry = WorkerRegistry::new();
        for at in 0..encoders {
            let url = format!("grpc://127.0.0.1:{}", 18_000 + at);
            registry
                .register(make_encoder(&url, RuntimeType::TokenSpeed))
                .unwrap();
        }
        reads.store(0, Ordering::Relaxed);
        let snap = registry.get_routing_snapshot("qwen");
        let cols = snap.encode_columns(false, false, offer);
        assert!(!cols.prepared_input, "encoders={encoders}");
        assert_eq!(reads.swap(0, Ordering::Relaxed), encoders);

        for _ in 0..32 {
            assert!(!snap.encode_columns(false, false, offer).prepared_input);
        }
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "encoders={encoders}: cached reads touch no worker"
        );

        let prep_id = registry
            .register(make_encoder("grpc://127.0.0.1:19999", RuntimeType::Sglang))
            .unwrap();
        let next = registry.get_routing_snapshot("qwen");
        assert!(next.encode_columns(false, false, offer).prepared_input);
        reads.store(0, Ordering::Relaxed);
        for _ in 0..32 {
            assert!(next.encode_columns(false, false, offer).prepared_input);
        }
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        registry.remove(&prep_id).expect("prepared encoder removed");
        let after = registry.get_routing_snapshot("qwen");
        assert!(!after.encode_columns(false, false, offer).prepared_input);
    }
}

#[derive(Debug)]
struct OpenPairAdmission;

impl smg_grand_central::engine::PairAdmission for OpenPairAdmission {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn ready_grpc_worker(url: &str, model: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
    ready_grpc_worker_models(url, &[model], worker_type)
}

fn ready_grpc_worker_models(
    url: &str,
    models: &[&str],
    worker_type: WorkerType,
) -> Arc<dyn Worker> {
    let cards: Vec<ModelCard> = models.iter().map(|&m| ModelCard::new(m)).collect();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .models(cards)
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    worker
}

#[test]
fn cold_list_on_request_path_takes_no_routing_summaries_lock_and_builds_no_summary() {
    use std::{sync::mpsc, thread, time::Duration};

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, PairLists, PlaceRequest, WorkerLists},
    };

    let registry = WorkerRegistry::new();
    let workers = [
        ready_grpc_worker("grpc://reg-1:8000", "llama-3", WorkerType::Regular),
        ready_grpc_worker("grpc://reg-2:8000", "llama-3", WorkerType::Regular),
        ready_grpc_worker("grpc://pre-1:8000", "llama-3", WorkerType::Prefill),
        ready_grpc_worker("grpc://dec-1:8000", "llama-3", WorkerType::Decode),
    ];
    for w in &workers {
        registry.register(Arc::clone(w)).expect("register worker");
    }

    let snapshot = registry.get_routing_snapshot("llama-3");
    let pairs = snapshot.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
    let runtimes: Vec<_> = workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();
    let counts_before: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.live_routing_summary_count())
        .collect();
    assert!(
        counts_before.iter().all(|&c| c > 0),
        "RoutingSnapshot::of must build summaries off the request path: {counts_before:?}"
    );

    let guards: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.lock_routing_summaries_for_test())
        .collect();
    let (tx, rx) = mpsc::channel();
    let snap_t = Arc::clone(&snapshot);
    let pairs_t = Arc::clone(&pairs);
    let handle = thread::spawn(move || {
        let single_spec =
            AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("preset"))
                .expect("validates");
        let pair_spec = AppliedSpec::validate(
            &PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset"),
        )
        .expect("validates");
        let single_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(single_spec)));
        let pair_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(pair_spec)));

        let reg_lent = snap_t.lent(RoutingPool::GrpcPipelineRegular);
        let reg_sum = reg_lent
            .summary()
            .expect("cold regular list must carry snapshot summary");
        assert!(Arc::ptr_eq(
            reg_sum,
            snap_t
                .routing()
                .pool_summary(RoutingPool::GrpcPipelineRegular)
                .expect("regular pool summary"),
        ));
        assert!(reg_sum.all_available());
        let single_req = PlaceRequest::of("llama-3", WorkerLists::Single(reg_lent));
        assert!(single_engine.place(&single_req).is_ok());

        let ([prefill_lent, decode_lent], classes) = pairs_t.lent();
        let prefill_sum = prefill_lent
            .summary()
            .expect("cold prefill list must carry snapshot summary");
        let decode_sum = decode_lent
            .summary()
            .expect("cold decode list must carry snapshot summary");
        assert!(Arc::ptr_eq(
            prefill_sum,
            snap_t
                .routing()
                .pool_summary(RoutingPool::GrpcPrefill)
                .expect("prefill pool summary"),
        ));
        assert!(Arc::ptr_eq(
            decode_sum,
            snap_t
                .routing()
                .pool_summary(RoutingPool::GrpcDecode)
                .expect("decode pool summary"),
        ));
        let pair_req = PlaceRequest::of(
            "llama-3",
            WorkerLists::Pair(PairLists::of(
                prefill_lent,
                decode_lent,
                classes,
                &OpenPairAdmission,
            )),
        );
        assert!(pair_engine.place(&pair_req).is_ok());

        tx.send(()).expect("send completion");
    });

    let completed = rx.recv_timeout(Duration::from_secs(2));
    drop(guards);
    handle.join().expect("request-path thread panicked");
    completed.expect("cold list on request path must not acquire routing_summaries lock");

    let counts_after: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.live_routing_summary_count())
        .collect();
    assert_eq!(
        counts_after, counts_before,
        "cold list on request path must build no new summary"
    );
}

#[test]
fn repeated_spec_reloads_on_unchanged_snapshot_keep_one_summary_per_worker() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, PairLists, PlaceRequest, WorkerLists},
    };

    let registry = WorkerRegistry::new();
    let workers = [
        ready_grpc_worker("grpc://r-1:8000", "llama-3", WorkerType::Regular),
        ready_grpc_worker_models(
            "grpc://r-2:8000",
            &["llama-3", "llama-3-chat"],
            WorkerType::Regular,
        ),
        ready_grpc_worker_models(
            "grpc://r-4:8000",
            &["m1", "m2", "m3", "m4"],
            WorkerType::Regular,
        ),
        ready_grpc_worker("grpc://p-1:8000", "llama-3", WorkerType::Prefill),
        ready_grpc_worker("grpc://d-1:8000", "llama-3", WorkerType::Decode),
    ];
    for w in &workers {
        registry.register(Arc::clone(w)).expect("register worker");
    }

    let snapshot = registry.get_routing_snapshot("llama-3");
    let runtimes: Vec<_> = workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();
    let steady_counts: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.live_routing_summary_count())
        .collect();
    assert_eq!(steady_counts, vec![2, 3, 5, 2, 2]);
    let steady_overflow: Vec<_> = runtimes
        .iter()
        .map(|rt| rt.routing_summary_overflow_len())
        .collect();
    assert_eq!(steady_overflow, vec![0, 0, 1, 0, 0]);

    let reg_summary = Arc::clone(
        snapshot
            .lent(RoutingPool::GrpcPipelineRegular)
            .summary()
            .expect("snapshot carries regular pool summary"),
    );
    let prefill_summary = Arc::clone(
        snapshot.pd_pairs(PdWire::Grpc, PdPairingMode::Off).lent().0[0]
            .summary()
            .expect("pair index carries prefill summary"),
    );

    let first_single = AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("preset"))
        .expect("validates");
    let first_pair = AppliedSpec::validate(
        &PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset"),
    )
    .expect("validates");
    let single_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(first_single)));
    let pair_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(first_pair)));

    let mut prev_cell = std::ptr::null();
    for gen in 1..=9u64 {
        if gen > 1 {
            let mut next_single = PolicySpec::preset("round_robin").expect("preset");
            next_single.generation = gen;
            single_engine
                .apply(AppliedSpec::validate(&next_single).expect("validates"))
                .expect("apply single reload");
            let mut next_pair =
                PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset");
            next_pair.generation = gen;
            pair_engine
                .apply(AppliedSpec::validate(&next_pair).expect("validates"))
                .expect("apply pair reload");
            registry.publish_again();
        }
        let current = registry.get_routing_snapshot("llama-3");
        let reg_lent = current.lent(RoutingPool::GrpcPipelineRegular);
        let cell_ptr: *const _ = reg_lent.cell;
        if gen > 1 {
            assert_ne!(
                cell_ptr, prev_cell,
                "publish_again must install a fresh ListCell"
            );
        }
        prev_cell = cell_ptr;
        assert!(Arc::ptr_eq(
            reg_lent.summary().expect("summary kept across reload"),
            &reg_summary,
        ));
        let single_req = PlaceRequest::of("llama-3", WorkerLists::Single(reg_lent));
        assert!(single_engine.place(&single_req).is_ok());

        let current_pairs = current.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
        let ([prefill_lent, decode_lent], classes) = current_pairs.lent();
        assert!(Arc::ptr_eq(
            prefill_lent
                .summary()
                .expect("prefill summary kept across reload"),
            &prefill_summary,
        ));
        let pair_req = PlaceRequest::of(
            "llama-3",
            WorkerLists::Pair(PairLists::of(
                prefill_lent,
                decode_lent,
                classes,
                &OpenPairAdmission,
            )),
        );
        assert!(pair_engine.place(&pair_req).is_ok());
    }

    for ((rt, expected), expected_overflow) in
        runtimes.iter().zip(steady_counts).zip(steady_overflow)
    {
        assert_eq!(
            rt.live_routing_summary_count(),
            expected,
            "spec reloads and publish_again must not attach additional summaries per worker"
        );
        assert_eq!(
            rt.routing_summary_overflow_len(),
            expected_overflow,
            "spec reloads and publish_again must not increase routing summary overflow"
        );
    }
}

#[test]
fn snapshot_pool_summaries_stay_correct_across_membership_changes() {
    let registry = WorkerRegistry::new();
    let w1 = ready_grpc_worker("grpc://mc-1:8000", "llama-3", WorkerType::Regular);
    let w2 = ready_grpc_worker("grpc://mc-2:8000", "llama-3", WorkerType::Regular);
    let rt1 = w1.runtime_state().expect("rt1");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");
    let snap1 = registry.get_routing_snapshot("llama-3");
    let sum1 = snap1
        .lent(RoutingPool::GrpcPipelineRegular)
        .summary()
        .expect("snap1 summary");
    assert_eq!(sum1.len(), 1);
    assert!(sum1.all_available());

    let id2 = registry.register(Arc::clone(&w2)).expect("register w2");
    let snap2 = registry.get_routing_snapshot("llama-3");
    let sum2 = snap2
        .lent(RoutingPool::GrpcPipelineRegular)
        .summary()
        .expect("snap2 summary");
    assert!(!Arc::ptr_eq(sum1, sum2));
    assert_eq!(sum2.len(), 2);
    assert!(sum2.all_available());

    assert!(w1.set_overloaded(true));
    assert!(!sum2.all_available());
    assert!(w1.set_overloaded(false));
    assert!(sum2.all_available());

    registry.remove(&id1).expect("remove w1");
    drop(snap1);
    drop(snap2);
    assert_eq!(rt1.live_routing_summary_count(), 0);

    let snap3 = registry.get_routing_snapshot("llama-3");
    let sum3 = snap3
        .lent(RoutingPool::GrpcPipelineRegular)
        .summary()
        .expect("snap3 summary");
    assert_eq!(sum3.len(), 1);
    assert!(sum3.all_available());

    registry.remove(&id2).expect("remove w2");
    let snap4 = registry.get_routing_snapshot("llama-3");
    assert!(snap4
        .lent(RoutingPool::GrpcPipelineRegular)
        .summary()
        .is_none());
}

#[test]
fn single_model_fleet_shares_routing_summaries_with_distinct_cells_and_served_models() {
    use smg_worker::model_card::ModelCard;

    let registry = WorkerRegistry::new();
    let w1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://sm-gw-1:8000")
            .model(ModelCard::new("llama-3").with_alias("llama-alias"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .build(),
    );
    w1.set_status(WorkerStatus::Ready);
    let rt1 = w1.runtime_state().expect("rt1");
    registry.register(Arc::clone(&w1)).expect("register w1");

    let model = registry.get_routing_snapshot("llama-3");
    let fleet = registry.global_generation();
    assert!(!Arc::ptr_eq(&model, &fleet));
    assert_eq!(
        rt1.live_routing_summary_count(),
        1,
        "single-model fleet must share RoutingSnapshot summaries"
    );

    let model_lent = model.lent(RoutingPool::GrpcPipelineRegular);
    let fleet_lent = fleet.lent(RoutingPool::GrpcPipelineRegular);
    assert!(!std::ptr::eq(model_lent.cell, fleet_lent.cell));
    assert!(Arc::ptr_eq(
        model_lent.summary().expect("model summary"),
        fleet_lent.summary().expect("fleet summary"),
    ));
    assert!(model.served_models.is_none());
    assert!(fleet.served_models.is_some());
    let served = format!("{:?}", registry.served_models());
    assert!(served.contains("llama-3") && served.contains("llama-alias"));

    registry.publish_again();
    assert_eq!(rt1.live_routing_summary_count(), 1);

    let w2 = ready_grpc_worker("grpc://sm-gw-2:8000", "other-model", WorkerType::Regular);
    let id2 = registry.register(w2).expect("register w2");
    assert_eq!(rt1.live_routing_summary_count(), 2);

    registry.remove(&id2).expect("remove w2");
    assert_eq!(rt1.live_routing_summary_count(), 1);
}

#[test]
fn single_model_fleet_churn_keeps_independent_admission_list_lifetimes() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, PairLists, PlaceRequest, WorkerLists},
        stages::StageRegistry,
    };

    let single_spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{"*":{"max_priority":100}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{
                "load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
                    "queues":[{"priority":0,"size":1,"timeout_ms":100}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("single wildcard spec");
    let pair_spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{"*":{"max_priority":100}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{
                "load_limits":{"prefill":[{"limit":2,"metrics":[{"name":"sent.requests"}]}],
                               "decode":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
                    "queues":[{"priority":0,"size":1,"timeout_ms":100}]}}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                         "profile":{"prefill":"p","decode":"p"},"admission":"batch"}]}"#,
    )
    .expect("pair wildcard spec");

    let catalog = StageRegistry::builtin().holding_requests();
    let single_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate_in(&single_spec, &catalog, &[]).expect("validates single"),
    )));
    let pair_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate_in(&pair_spec, &catalog, &[]).expect("validates pair"),
    )));

    let registry = WorkerRegistry::new();
    let http_w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://sm-life-http:8000")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    );
    http_w.set_status(WorkerStatus::Ready);
    let prefill_w = ready_grpc_worker("grpc://sm-life-p:8000", "m", WorkerType::Prefill);
    let decode_w = ready_grpc_worker("grpc://sm-life-d:8000", "m", WorkerType::Decode);
    for w in [&http_w, &prefill_w, &decode_w] {
        registry.register(Arc::clone(w)).expect("register m");
    }
    let http_rt = http_w.runtime_state().expect("http rt");
    let prefill_rt = prefill_w.runtime_state().expect("prefill rt");
    let decode_rt = decode_w.runtime_state().expect("decode rt");
    let model = registry.model_routing_snapshot("m").expect("model m");
    let model_http_weak_before = Arc::weak_count(model.pool(RoutingPool::HttpRegular));
    let model_prefill_weak_before = Arc::weak_count(model.pool(RoutingPool::GrpcPrefill));
    let model_decode_weak_before = Arc::weak_count(model.pool(RoutingPool::GrpcDecode));

    for round in 0..5 {
        let other = ready_grpc_worker(
            &format!("grpc://sm-life-other-{round}:8000"),
            "other",
            WorkerType::Regular,
        );
        let other_id = registry.register(other).expect("register other");
        registry.remove(&other_id).expect("remove other");

        let fleet = registry.global_generation();
        assert_eq!(http_rt.live_routing_summary_count(), 1);
        assert_eq!(prefill_rt.live_routing_summary_count(), 1);
        assert_eq!(decode_rt.live_routing_summary_count(), 1);

        let fleet_http = fleet.lent(RoutingPool::HttpRegular);
        assert!(Arc::ptr_eq(
            fleet_http.workers,
            model.pool(RoutingPool::HttpRegular)
        ));
        assert!(Arc::ptr_eq(
            fleet_http.summary().expect("fleet http summary"),
            model
                .routing()
                .pool_summary(RoutingPool::HttpRegular)
                .expect("model http summary"),
        ));
        let single_req = PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(fleet_http));
        assert!(single_engine.place(&single_req).is_ok());

        let pairs = fleet.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
        let ([prefill_lent, decode_lent], classes) = pairs.lent();
        assert!(Arc::ptr_eq(
            prefill_lent.workers,
            model.pool(RoutingPool::GrpcPrefill)
        ));
        assert!(Arc::ptr_eq(
            decode_lent.workers,
            model.pool(RoutingPool::GrpcDecode)
        ));
        assert!(Arc::ptr_eq(
            prefill_lent.summary().expect("fleet prefill summary"),
            model
                .routing()
                .pool_summary(RoutingPool::GrpcPrefill)
                .expect("model prefill summary"),
        ));
        assert!(Arc::ptr_eq(
            decode_lent.summary().expect("fleet decode summary"),
            model
                .routing()
                .pool_summary(RoutingPool::GrpcDecode)
                .expect("model decode summary"),
        ));
        let pair_req = PlaceRequest::of(
            UNKNOWN_MODEL_ID,
            WorkerLists::Pair(PairLists::of(
                prefill_lent,
                decode_lent,
                classes,
                &OpenPairAdmission,
            )),
        );
        assert!(pair_engine.place(&pair_req).is_ok());
    }

    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::HttpRegular)),
        model_http_weak_before + 1,
        "retired single-model fleet HTTP entries must prune instead of accumulating"
    );
    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::GrpcPrefill)),
        model_prefill_weak_before + 1,
        "retired single-model fleet PD prefill entries must prune instead of accumulating"
    );
    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::GrpcDecode)),
        model_decode_weak_before + 1,
        "retired single-model fleet PD decode entries must prune instead of accumulating"
    );

    registry.publish_again();
    let again = registry.global_generation();
    let again_http = again.lent(RoutingPool::HttpRegular);
    assert!(Arc::ptr_eq(
        again_http.workers,
        model.pool(RoutingPool::HttpRegular),
    ));
    assert!(single_engine
        .place(&PlaceRequest::of(
            UNKNOWN_MODEL_ID,
            WorkerLists::Single(again_http),
        ))
        .is_ok());
    let again_pairs = again.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
    let ([again_prefill, again_decode], again_classes) = again_pairs.lent();
    assert!(Arc::ptr_eq(
        again_prefill.workers,
        model.pool(RoutingPool::GrpcPrefill),
    ));
    assert!(Arc::ptr_eq(
        again_decode.workers,
        model.pool(RoutingPool::GrpcDecode),
    ));
    assert!(pair_engine
        .place(&PlaceRequest::of(
            UNKNOWN_MODEL_ID,
            WorkerLists::Pair(PairLists::of(
                again_prefill,
                again_decode,
                again_classes,
                &OpenPairAdmission,
            )),
        ))
        .is_ok());
    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::HttpRegular)),
        model_http_weak_before + 1
    );
    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::GrpcPrefill)),
        model_prefill_weak_before + 1
    );
    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::GrpcDecode)),
        model_decode_weak_before + 1
    );
}

#[test]
fn card_refresh_fallback_fleet_does_not_accumulate_admission_lists() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, PlaceRequest, WorkerLists},
        stages::StageRegistry,
    };

    let single_spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{"*":{"max_priority":100}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{
                "load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
                    "queues":[{"priority":0,"size":1,"timeout_ms":100}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("single wildcard spec");
    let catalog = StageRegistry::builtin().holding_requests();
    let single_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate_in(&single_spec, &catalog, &[]).expect("validates single"),
    )));

    let registry = WorkerRegistry::new();
    let http_w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://card-life-http:8000")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    );
    http_w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&http_w)).expect("register m");

    let model = registry.model_routing_snapshot("m").expect("model m");
    let weak_before = Arc::weak_count(model.pool(RoutingPool::HttpRegular));

    for round in 0..5 {
        assert!(registry.refresh_models(&http_w, vec![ModelCard::new("m"), ModelCard::new("n")]));
        let fallback_fleet = registry.global_generation();
        let lent = fallback_fleet.lent(RoutingPool::HttpRegular);
        assert!(Arc::ptr_eq(
            lent.workers,
            model.pool(RoutingPool::HttpRegular)
        ));
        let req = PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(lent));
        assert!(single_engine.place(&req).is_ok());
        drop(fallback_fleet);
        assert!(registry.refresh_models(&http_w, vec![ModelCard::new("m")]));
        let other = ready_grpc_worker(
            &format!("grpc://card-life-other-{round}:8000"),
            "other",
            WorkerType::Regular,
        );
        let other_id = registry.register(other).expect("register other");
        registry.remove(&other_id).expect("remove other");
    }

    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::HttpRegular)),
        weak_before + 1,
        "card-refresh fallback fleets must prune retired entries instead of accumulating"
    );
    let extra_http: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://card-life-http-extra:8000")
            .model(ModelCard::new("extra"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    );
    extra_http.set_status(WorkerStatus::Ready);
    registry.register(extra_http).expect("register extra http");
    let two_model = registry.global_generation();
    let req = PlaceRequest::of(
        UNKNOWN_MODEL_ID,
        WorkerLists::Single(two_model.lent(RoutingPool::HttpRegular)),
    );
    assert!(single_engine.place(&req).is_ok());
    assert_eq!(
        Arc::weak_count(model.pool(RoutingPool::HttpRegular)),
        weak_before,
        "retired fallback fleet entry must prune once another fleet staffs"
    );
}

#[test]
fn shared_fleet_lent_and_pd_pair_lists_clone_pool_arcs_without_copying() {
    let registry = WorkerRegistry::new();
    let http_w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://share-arc-http:8000")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    );
    http_w.set_status(WorkerStatus::Ready);
    let prefill_w = ready_grpc_worker("grpc://share-arc-p:8000", "m", WorkerType::Prefill);
    let decode_w = ready_grpc_worker("grpc://share-arc-d:8000", "m", WorkerType::Decode);
    for w in [http_w, prefill_w, decode_w] {
        registry.register(w).expect("register m");
    }

    let model = registry.model_routing_snapshot("m").expect("model m");
    let fleet = registry.global_generation();
    assert!(
        Arc::ptr_eq(
            fleet.lent(RoutingPool::HttpRegular).workers,
            model.pool(RoutingPool::HttpRegular),
        ),
        "single-model fleet lent() must clone the pool Arc in O(1), not copy the worker slice"
    );
    let pairs = fleet.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
    let ([prefill_lent, decode_lent], _) = pairs.lent();
    assert!(
        Arc::ptr_eq(prefill_lent.workers, model.pool(RoutingPool::GrpcPrefill))
            && Arc::ptr_eq(decode_lent.workers, model.pool(RoutingPool::GrpcDecode)),
        "single-model fleet PdPairIndex::lent() must clone pool Arcs in O(1), not copy worker slices"
    );
}
