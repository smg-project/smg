//! Samples history record counts only from stores that count without a query (the memory backend);
//! Postgres, Redis and Oracle set nothing.

use std::{sync::Arc, time::Duration};

use metrics::{describe_gauge, gauge};

use crate::app_context::AppContext;

pub(crate) const RECORDS: &str = "smg_history_memory_records";

const SAMPLE_EVERY: Duration = Duration::from_secs(10);

pub(crate) fn describe() {
    describe_gauge!(
        RECORDS,
        "Records the in-memory history backend holds, by kind (responses, conversations, items); sampled every 10 s, memory backend only"
    );
}

pub(crate) fn sample(context: &AppContext) {
    let counts = [
        ("responses", context.response_storage.stored_record_count()),
        (
            "conversations",
            context.conversation_storage.stored_record_count(),
        ),
        (
            "items",
            context.conversation_item_storage.stored_record_count(),
        ),
    ];
    for (kind, count) in counts {
        if let Some(count) = count {
            gauge!(RECORDS, "kind" => kind).set(count as f64);
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "a sampler for the life of the process; nothing waits for it at shutdown"
)]
pub(crate) fn spawn_sampler(context: Arc<AppContext>) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(SAMPLE_EVERY);
        loop {
            tick.tick().await;
            sample(&context);
        }
    });
}
