use std::sync::Arc;

use openai_protocol::model_card::ModelCard;
use smg_worker::{identity::basic::Worker, registry::WorkerId};
use tokio::sync::broadcast;

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

const OPAQUE_PATH: &str = "/mnt/models";

/// A registry whose events are followed as the gateway's task follows them. Each test names its
/// own models: the table the parser reads is process-wide.
struct Fleet {
    registry: WorkerRegistry,
    events: broadcast::Receiver<WorkerEvent>,
    names: ServedNames,
}

impl Fleet {
    fn new() -> Self {
        let registry = WorkerRegistry::new();
        Self {
            events: registry.subscribe_events(),
            registry,
            names: ServedNames::default(),
        }
    }

    fn register(&mut self, worker: Arc<dyn Worker>) -> WorkerId {
        let id = self.registry.register(worker).expect("a new worker");
        self.follow();
        id
    }

    fn remove(&mut self, id: &WorkerId) {
        self.registry.remove(id).expect("a registered worker");
        self.follow();
    }

    fn follow(&mut self) {
        while let Ok(event) = self.events.try_recv() {
            let more = !self.events.is_empty();
            self.names.follow(&self.registry, Some(&event), more);
        }
    }
}

fn worker(url: &str, card: ModelCard, path: &str, runtime: RuntimeType) -> Arc<dyn Worker> {
    let builder = BasicWorkerBuilder::new(url)
        .model(card)
        .label("model_path", path)
        .runtime_type(runtime);
    Arc::new(builder.build())
}

fn loaded(url: &str, model: &str, path: &str, model_type: &str) -> Arc<dyn Worker> {
    let card = ModelCard::new(model).with_hf_model_type(model_type);
    worker(url, card, path, RuntimeType::Vllm)
}

#[test]
fn a_name_follows_its_checkpoint_until_the_last_worker_that_loaded_it_leaves() {
    const FOO: &str = "followed-checkpoint/foo";
    let mut fleet = Fleet::new();
    let first = fleet.register(loaded("grpc://first:1", FOO, OPAQUE_PATH, "kimi_k3"));
    let second = fleet.register(loaded("grpc://second:1", FOO, "org/Kimi-K3", "kimi_k3"));
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);

    fleet.remove(&first);
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);

    let other = loaded("grpc://second:1", FOO, "org/MiniMax-M3", "minimax_m3_vl");
    assert!(fleet.registry.replace(&second, other));
    fleet.follow();
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Minimax);

    fleet.remove(&second);
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Generic);
}

#[test]
fn a_checkpoint_reported_as_the_models_id_counts_too() {
    const FOO: &str = "followed-id/foo";
    let worker = BasicWorkerBuilder::new("grpc://first:1")
        .model(ModelCard::new(FOO))
        .label("model_id", "moonshotai/Kimi-K3")
        .runtime_type(RuntimeType::Trtllm)
        .build();
    Fleet::new().register(Arc::new(worker));
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
}

#[test]
fn a_rolling_update_changes_the_rules_once_every_worker_has_the_new_checkpoint() {
    for (foo, path, model_type) in [
        ("followed-update/typed", OPAQUE_PATH, "qwen3_moe"),
        ("followed-update/vllm-over-http", "Qwen/Qwen3-8B", ""),
        ("followed-update/silent", OPAQUE_PATH, ""),
    ] {
        let mut fleet = Fleet::new();
        let old = fleet.register(loaded("grpc://old:1", foo, path, model_type));
        fleet.register(loaded("grpc://new:1", foo, OPAQUE_PATH, "kimi_k3"));
        assert_eq!(ProviderProfile::for_model(foo), ProviderProfile::Generic);

        fleet.remove(&old);
        assert_eq!(ProviderProfile::for_model(foo), ProviderProfile::Kimi);
    }
}

#[test]
fn an_alias_follows_the_model_a_request_for_it_reaches() {
    const ALIAS: &str = "followed-alias/prod";
    let mut fleet = Fleet::new();
    let claims = |url: &str, model: &str| {
        let card = ModelCard::new(model).with_alias(ALIAS);
        worker(url, card, model, RuntimeType::Vllm)
    };
    let first = fleet.register(claims("grpc://first:1", "followed-alias/Kimi-K3"));
    fleet.register(claims("grpc://second:1", "followed-alias/MiniMax-M3"));
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);

    fleet.remove(&first);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Minimax);

    // A model of that very name takes the alias over for good.
    let third = fleet.register(loaded("grpc://third:1", ALIAS, OPAQUE_PATH, "llama"));
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Generic);
    fleet.remove(&third);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Generic);
}

#[test]
fn a_burst_of_events_is_read_once_after_the_last_of_them() {
    const FOO: &str = "followed-burst/foo";
    const ALIAS: &str = "followed-burst/prod";
    let registry = WorkerRegistry::new();
    let mut events = registry.subscribe_events();
    let mut names = ServedNames::default();
    let card = ModelCard::new(FOO).with_alias(ALIAS);
    registry.register(worker(
        "grpc://first:1",
        card,
        "org/Kimi-K3",
        RuntimeType::Vllm,
    ));
    let event = events.try_recv().expect("the registration's event");

    names.follow(&registry, Some(&event), true);
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Generic);
    // A policy change publishes the same fleet again.
    registry.publish_again();
    names.follow(&registry, None, false);
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);
}

#[test]
fn a_name_that_a_provider_serves_too_has_no_rules_from_a_checkpoint() {
    const FOO: &str = "followed-shared/foo";
    let mut fleet = Fleet::new();
    fleet.register(loaded("grpc://own:1", FOO, OPAQUE_PATH, "kimi_k3"));
    let card = ModelCard::new(FOO).with_hf_model_type("kimi_k3");
    let url = "https://provider:443";
    let provider = fleet.register(worker(url, card, "org/Kimi-K3", RuntimeType::External));
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Generic);
    fleet.remove(&provider);
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
}

#[test]
fn an_inventory_of_a_provider_takes_no_name_from_the_workers() {
    const FOO: &str = "followed-inventory/foo";
    const ALIAS: &str = "followed-inventory/prod";
    let mut fleet = Fleet::new();
    let card = ModelCard::new(FOO).with_alias(ALIAS);
    fleet.register(worker(
        "grpc://own:1",
        card,
        "org/Kimi-K3",
        RuntimeType::Vllm,
    ));
    let other = ModelCard::new("followed-inventory/other");
    let provider = worker("https://provider:443", other, "", RuntimeType::External);
    fleet.register(Arc::clone(&provider));
    let inventory = vec![ModelCard::new(ALIAS)];
    assert!(fleet.registry.refresh_models(&provider, inventory));
    fleet.names.follow(&fleet.registry, None, false);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);
}

#[test]
fn a_worker_without_cards_counts_under_the_name_in_its_label() {
    const FOO: &str = "followed-label/foo";
    let mut fleet = Fleet::new();
    fleet.register(loaded("grpc://own:1", FOO, OPAQUE_PATH, "kimi_k3"));
    for runtime in [RuntimeType::External, RuntimeType::Vllm] {
        let bare = BasicWorkerBuilder::new("http://bare:1")
            .label("model_id", FOO)
            .label("model_path", "/mnt/llama")
            .runtime_type(runtime);
        let bare = fleet.register(Arc::new(bare.build()));
        assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Generic);
        fleet.remove(&bare);
        assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
    }
}

#[test]
fn an_external_worker_leaves_its_names_to_the_provider() {
    const FOO: &str = "followed-external/foo";
    const ALIAS: &str = "followed-external/prod";
    const DATED: &str = "followed-external/prod-2026-12";
    // Another gateway of the same process served the name before.
    let mut before = Fleet::new();
    before.register(loaded("grpc://before:1", FOO, OPAQUE_PATH, "kimi_k3"));
    before.register(loaded("grpc://before:2", DATED, OPAQUE_PATH, "kimi_k3"));
    assert_eq!(ProviderProfile::for_model(FOO), ProviderProfile::Kimi);
    assert_eq!(ProviderProfile::for_model(DATED), ProviderProfile::Kimi);
    let mut fleet = Fleet::new();
    let card = ModelCard::new(FOO).with_hf_model_type("kimi_k3");
    let external = card.with_alias(ALIAS).with_alias(DATED);
    fleet.register(worker(
        "https://provider:443",
        external,
        "org/Kimi-K3",
        RuntimeType::External,
    ));
    let own = ModelCard::new("followed-external/MiniMax-M3").with_alias(ALIAS);
    fleet.register(worker("grpc://own:1", own, OPAQUE_PATH, RuntimeType::Vllm));
    for name in [FOO, ALIAS, DATED] {
        assert_eq!(
            ProviderProfile::for_model(name),
            ProviderProfile::Generic,
            "{name}"
        );
    }
}
