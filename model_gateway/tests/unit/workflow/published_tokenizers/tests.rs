use std::sync::Arc;

use llm_multimodal::PreProcessorConfig;
use llm_tokenizer::{mock::MockTokenizer, TokenizerRegistry};

use super::{PublishedTokenizer, PublishedTokenizers};
use crate::routers::grpc::multimodal::MultimodalModelConfig;

fn bundle(id: &str, name: &str, source: &str, template: Option<&str>) -> Arc<PublishedTokenizer> {
    let mm = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type": "test"}),
        PreProcessorConfig::default(),
        None,
    ));
    Arc::new(PublishedTokenizer {
        id: id.to_owned(),
        name: name.to_owned(),
        config_source: source.to_owned(),
        source: source.to_owned(),
        tokenizer: Arc::new(MockTokenizer::default()),
        chat_template: template.map(str::to_owned),
        worker_owned: true,
        multimodal: Some(mm),
    })
}

#[tokio::test]
async fn publish_and_remove_serialize_against_registry_without_zombies() {
    let registry = Arc::new(TokenizerRegistry::new());
    let published = PublishedTokenizers::new(Arc::clone(&registry));

    let entry_a = bundle("id-a", "m", "/src/a", Some("/tpl/a.jinja"));
    assert!(!published.publish(Arc::clone(&entry_a)));
    assert!(published.get("m").is_none());

    let tok_a = Arc::clone(&entry_a.tokenizer);
    registry
        .load("id-a", "m", "/src/a", || async move { Ok(tok_a) })
        .await
        .unwrap();
    assert!(published.publish(Arc::clone(&entry_a)));

    let by_name = published.get("m").unwrap();
    let by_id = published.get("id-a").unwrap();
    assert!(Arc::ptr_eq(&by_name, &entry_a));
    assert!(Arc::ptr_eq(&by_id, &entry_a));
    assert_eq!(by_name.source, "/src/a");
    assert_eq!(by_name.config_source, "/src/a");
    assert_eq!(by_name.chat_template.as_deref(), Some("/tpl/a.jinja"));
    assert!(by_name.worker_owned);
    assert!(by_name.multimodal.is_some());

    let (removed_entry, removed_bundle) =
        published.remove_with(|r| r.remove_by_id("id-a")).unwrap();
    assert_eq!(removed_entry.id, "id-a");
    assert!(Arc::ptr_eq(&removed_bundle.unwrap(), &entry_a));
    assert!(published.get("m").is_none());
    assert!(published.get("id-a").is_none());
    assert!(!published.publish(entry_a));
}
