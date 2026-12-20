//! Linux controller and gateway processes with HTTP mock workers.
//! Run `cargo build -p smg -p mock-worker`, then
//! `cargo test -p smg-grand-central --features controller,discovery --test faults -- --include-ignored --test-threads=1`.
#![cfg(target_os = "linux")]
#![expect(
    clippy::expect_used,
    reason = "the cases' helpers run inside the test; a failure there is the test's failure"
)]

use std::future::Future;

use tokio::time::{self, Instant};

#[expect(dead_code, reason = "the fault cases do not measure process memory")]
#[path = "../common/net.rs"]
mod net;
#[path = "../common/pair.rs"]
mod pair;
#[expect(
    dead_code,
    reason = "the bed starts its replicas on addresses of their own over a lease file"
)]
#[path = "../common/replicas.rs"]
mod replicas;

mod bed;
#[cfg(feature = "discovery")]
mod join_leave;
mod leader_killed;
mod leader_paused;
mod load;
mod many_gateways;
mod worker_churn;

// Tokio polls the reply first when both it and the timer are ready.
async fn by_deadline<T>(deadline: Instant, reply: impl Future<Output = T>) -> Option<T> {
    if Instant::now() > deadline {
        return None;
    }
    time::timeout_at(deadline, reply)
        .await
        .ok()
        .filter(|_| Instant::now() <= deadline)
}
