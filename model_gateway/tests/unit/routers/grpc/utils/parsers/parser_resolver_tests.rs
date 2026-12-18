use openai_protocol::model_card::ModelCard;
use smg_worker::identity::basic::WorkerType;

use super::*;
use crate::routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder};

fn registry_with_card(card: ModelCard) -> Arc<WorkerRegistry> {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = BasicWorkerBuilder::new("http://w1:8000")
        .model(card)
        .worker_type(WorkerType::Regular)
        .build();
    registry.register(Arc::new(worker));
    registry
}

/// A request's card names, resolved once in preparation, are what the later reads take: the
/// names as resolved then with the legacy flags behind them, and no second walk over the
/// model's workers (a card registered after the resolution does not move them); a read with
/// nothing resolved walks the cards as before.
#[test]
fn names_resolved_once_are_read_in_place_of_the_cards() {
    let registry = registry_with_card(ModelCard::new("m").with_tool_parser("json"));
    let resolver =
        ParserResolver::with_flags(Arc::clone(&registry), None, Some("qwen3".to_string()));
    let resolved = resolver.names("m").labels;
    assert_eq!(resolved.tool.as_deref(), Some("json"));
    let later = BasicWorkerBuilder::new("http://w2:8000")
        .model(ModelCard::new("m").with_tool_parser("alpha"))
        .worker_type(WorkerType::Regular)
        .build();
    registry.register(Arc::new(later));
    let read = resolver.names_for(Some(&resolved), "m");
    assert_eq!(read.labels, resolved);
    assert_eq!(read.flags, &resolver.flags);
    assert_eq!(
        resolver.names_for(None, "m").labels.tool.as_deref(),
        Some("alpha")
    );
}

#[test]
fn the_names_among_a_models_workers_are_the_registry_walks() {
    let registry = Arc::new(WorkerRegistry::new());
    let cards = [
        ModelCard::new("m")
            .with_tool_parser("zebra")
            .with_reasoning_parser("qwen3"),
        ModelCard::new("m").with_tool_parser("alpha"),
        ModelCard::new("other")
            .with_tool_parser("aardvark")
            .with_reasoning_parser("mistral"),
    ];
    for (i, card) in cards.into_iter().enumerate() {
        let worker = BasicWorkerBuilder::new(format!("http://w{i}:8000"))
            .model(card)
            .worker_type(WorkerType::Regular)
            .build();
        registry.register(Arc::new(worker));
    }
    let resolver =
        ParserResolver::with_flags(Arc::clone(&registry), None, Some("flag".to_string()));
    let workers = registry.get_by_model("m");
    let read = ParserResolver::card_names_among(&workers, "m");
    let among = resolver.names_of(read.clone());
    assert_eq!(among, resolver.names("m"));
    assert_eq!(
        among.labels,
        Names {
            table: None,
            tool: Some("alpha".to_string()),
            reasoning: Some("qwen3".to_string()),
        }
    );
    assert_eq!(among.flags, &resolver.flags);
    assert_eq!(
        ParserResolver::card_names_among(&workers, "other"),
        Names::default()
    );
    assert_eq!(
        ParserResolver::disabled().names_of(read).labels,
        Names::default()
    );
    // The slice is the stage's snapshot: a worker registered after it was
    // taken moves a registry walk's names, not the names read among it.
    let later = BasicWorkerBuilder::new("http://w3:8000")
        .model(ModelCard::new("m").with_tool_parser("aardvark"))
        .worker_type(WorkerType::Regular)
        .build();
    registry.register(Arc::new(later));
    assert_eq!(
        ParserResolver::card_names_among(&workers, "m")
            .tool
            .as_deref(),
        Some("alpha")
    );
    assert_eq!(resolver.names("m").labels.tool.as_deref(), Some("aardvark"));
}

/// The table the cards' facts mark is read in the same walk: by the card of the requested model
/// where a worker holds one (an architecture, a model type or a part of its id, each alone), by
/// the worker's own id where it holds none, and by nothing else; the first worker of the walk
/// that marks a table stands beside workers that mark none.
#[test]
fn the_table_the_cards_mark_is_read_by_the_models_card_or_the_workers_own_id() {
    use ::symphony::formats::Table;
    let worker = |url: &str, card: ModelCard| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(card)
                .worker_type(WorkerType::Regular)
                .build(),
        )
    };
    let marked = |workers: &[Arc<dyn Worker>], model: &str| {
        ParserResolver::card_names_among(workers, model).table
    };
    // The card of the requested model, by each fact alone.
    for card in [
        ModelCard::new("served").with_architectures(vec!["GptOssForCausalLM".to_string()]),
        ModelCard::new("served").with_hf_model_type("gpt_oss"),
        ModelCard::new("openai/gpt-oss-20b"),
    ] {
        let model = card.id.clone();
        assert_eq!(
            marked(&[worker("http://w0:8000", card)], &model),
            Some(Table::GptOss),
            "{model}"
        );
    }
    // A card found by an alias: its own id is read, not the request's spelling.
    assert_eq!(
        marked(
            &[worker(
                "http://w0:8000",
                ModelCard::new("openai/gpt-oss-20b").with_alias("served")
            )],
            "served"
        ),
        Some(Table::GptOss)
    );
    // No card of the requested model: the worker's own id, which is its first card's.
    let by_its_id = worker("http://w1:8000", ModelCard::new("my-gpt-oss-tune"));
    assert_eq!(
        marked(&[Arc::clone(&by_its_id)], "served"),
        Some(Table::GptOss)
    );
    // A worker of another model whose id holds no mark: what its card says of that other model
    // marks nothing for the requested one.
    let another = worker(
        "http://w2:8000",
        ModelCard::new("another").with_hf_model_type("gpt_oss"),
    );
    assert_eq!(marked(&[Arc::clone(&another)], "served"), None);
    assert_eq!(marked(&[another, by_its_id], "served"), Some(Table::GptOss));
    assert_eq!(marked(&[], "served"), None);
}

#[test]
fn conflicting_overrides_resolve_deterministically() {
    // Two same-model workers with different overrides: resolution must
    // not depend on registration/iteration order — the lexicographically
    // smallest name wins either way.
    for (first, second) in [("zebra", "alpha"), ("alpha", "zebra")] {
        let registry = Arc::new(WorkerRegistry::new());
        for (i, name) in [first, second].iter().enumerate() {
            let worker = BasicWorkerBuilder::new(format!("http://w{i}:8000"))
                .model(ModelCard::new("m").with_tool_parser(*name))
                .worker_type(WorkerType::Regular)
                .build();
            registry.register(Arc::new(worker));
        }
        let resolver = ParserResolver::with_flags(registry, None, None);
        assert_eq!(resolver.names("m").labels.tool.as_deref(), Some("alpha"));
    }
}
