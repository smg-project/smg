//! A vocabulary read on rayon's global pool would build that pool at the first load and keep its
//! threads idle for the process's life; the load reads on the rayon pool it runs on, else on one
//! it joins before it returns.
#![cfg(not(feature = "tokenizers-v1"))]

mod common;

use std::sync::{Arc, Mutex, PoisonError};

use llm_tokenizer::HuggingFaceTokenizer;

fn load() -> HuggingFaceTokenizer {
    HuggingFaceTokenizer::from_tokenizer(common::byte_level_bpe(
        &common::FEW_MERGES,
        &["<|endoftext|>"],
    ))
}

struct SeedThreads(Arc<Mutex<Vec<u64>>>);

impl tracing::Subscriber for SeedThreads {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Threads(Option<u64>);
        impl tracing::field::Visit for Threads {
            fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                if field.name() == "threads" {
                    self.0 = Some(value);
                }
            }
            fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
        }
        if event
            .metadata()
            .fields()
            .field("covers_short_entries")
            .is_none()
        {
            return;
        }
        let mut threads = Threads(None);
        event.record(&mut threads);
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(threads.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn a_load_builds_no_global_thread_pool() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::set_global_default(SeedThreads(Arc::clone(&seen)))
        .expect("the process's first subscriber");
    drop(load());
    assert_eq!(
        std::mem::take(&mut *seen.lock().unwrap_or_else(PoisonError::into_inner)),
        [4],
        "a plain thread's load reads on four threads of its own"
    );
    let callers = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("a two-thread pool");
    drop(callers.install(load));
    drop(callers);
    assert_eq!(
        std::mem::take(&mut *seen.lock().unwrap_or_else(PoisonError::into_inner)),
        [2],
        "a pool worker's load reads on that pool"
    );
    assert!(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .is_ok(),
        "the load built rayon's global thread pool"
    );
}
