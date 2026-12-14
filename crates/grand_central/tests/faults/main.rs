//! Linux controller and gateway processes with HTTP mock workers.
//! Run `cargo build -p smg -p mock-worker`, then
//! `cargo test -p smg-grand-central --features controller --test faults -- --include-ignored --test-threads=1`.
#![cfg(target_os = "linux")]
#![expect(
    clippy::expect_used,
    reason = "the cases' helpers run inside the test; a failure there is the test's failure"
)]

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
mod leader_killed;
mod load;
mod worker_churn;
