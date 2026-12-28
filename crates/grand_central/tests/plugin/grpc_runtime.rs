//! Each case lowers a limit of the process, so the cases live in a binary of their own and take
//! turns.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::sync::{Mutex, PoisonError};

use rustix::process::{getrlimit, setrlimit, Resource, Rlimit};
use smg_grand_central::plugins::{grpc::Runtime, shared::OpenDecisions};

static LIMITS: Mutex<()> = Mutex::new(());

#[test]
fn a_runtime_that_cannot_be_built_is_the_constructors_error() {
    let _turn = LIMITS.lock().unwrap_or_else(PoisonError::into_inner);
    let decisions = OpenDecisions::new();
    let before = getrlimit(Resource::Nofile);
    // No descriptor is left to open, and an event loop opens two.
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: Some(0),
            maximum: before.maximum,
        },
    )
    .expect("the limit is lowered");
    let built = Runtime::new(&decisions);
    setrlimit(Resource::Nofile, before).expect("the limit is put back");
    assert!(
        built.is_err(),
        "the constructor returned a runtime whose I/O thread has no event loop"
    );
    Runtime::new(&decisions).expect("a runtime");
}

#[cfg(target_os = "linux")]
#[test]
#[expect(
    clippy::print_stdout,
    reason = "a run the limit does not hold in reports it on stdout under --nocapture"
)]
fn a_thread_that_cannot_start_is_the_constructors_error_inside_an_async_caller() {
    let _turn = LIMITS.lock().unwrap_or_else(PoisonError::into_inner);
    let decisions = OpenDecisions::new();
    let caller = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("the caller's loop");
    let before = getrlimit(Resource::Nproc);
    let built = caller.block_on(async {
        setrlimit(
            Resource::Nproc,
            Rlimit {
                current: Some(1),
                maximum: before.maximum,
            },
        )
        .expect("the limit is lowered");
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Runtime::new(&decisions).map(|_| ())
        }));
        setrlimit(Resource::Nproc, before).expect("the limit is put back");
        built
    });
    if matches!(built, Ok(Ok(()))) {
        println!(
            "a thread that cannot start: this run asserted another lawful world: \
             the thread limit does not hold for this user"
        );
        return;
    }
    assert!(
        matches!(built, Ok(Err(_))),
        "inside an async context the constructor returned no error: it panicked"
    );
}
