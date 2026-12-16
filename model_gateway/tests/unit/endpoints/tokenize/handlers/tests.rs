use super::*;

#[test]
fn test_get_tokenizer_empty_registry() {
    let workers = WorkerRegistry::new();
    let registry = Arc::new(TokenizerRegistry::new());
    let result = get_tokenizer(&workers, &registry, "any");
    match result {
        Err(e) => assert!(e.contains("No tokenizers available")),
        Ok(_) => panic!("Expected error"),
    }
}

/// Detokenize places each sequence as tokenize places each text: a short
/// one decodes in place, one at the bound on the blocking pool, and the
/// texts read the same.
#[tokio::test]
async fn detokenize_places_each_sequence_as_tokenize_places_each_text() {
    use crate::{
        app_context::testing::create_test_app_context,
        routers::grpc::testing::thread_recording_tokenizer,
    };

    let context = create_test_app_context();
    let (tokenizer, ran_on) = thread_recording_tokenizer();
    let loaded = tokenizer.clone();
    context
        .tokenizer_registry
        .load(
            "recording",
            "recording",
            "mock",
            || async move { Ok(loaded) },
        )
        .await
        .expect("the mock loads");
    let hello = tokenizer.token_to_id("Hello").expect("mock vocab");
    // Eight ids decode in place; 4,096 ids, 16 KiB at four bytes an id, reach
    // the bound of the pool.
    let lists = vec![vec![hello; 8], vec![hello; 4_096]];
    let expected: Vec<String> = lists
        .iter()
        .map(|ids| tokenizer.decode(ids, true).expect("known ids"))
        .collect();
    ran_on.lock().unwrap().clear();
    let here = std::thread::current().id();

    let request: DetokenizeRequest = serde_json::from_value(serde_json::json!({
        "model": "recording",
        "tokens": lists,
        "skip_special_tokens": true,
    }))
    .expect("a detokenize request");

    let response = detokenize(&context, request).await;

    assert_eq!(response.status(), StatusCode::OK);
    let threads = std::mem::take(&mut *ran_on.lock().unwrap());
    assert_eq!(threads.len(), 2, "each sequence decodes once");
    assert_eq!(threads[0], here, "a short sequence decodes in place");
    assert_ne!(
        threads[1], here,
        "a sequence at the bound decodes on the pool"
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the answer body");
    let answer: serde_json::Value = serde_json::from_slice(&body).expect("a JSON answer");
    assert_eq!(answer["text"], serde_json::json!(expected));
}
