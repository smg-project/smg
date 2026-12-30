use super::*;
use crate::observability::logging::test_support::every_line;

fn at_once<T>(reading: impl Future<Output = T>) -> T {
    reading
        .now_or_never()
        .expect("a reading that never awaits ends on its first poll")
}

#[test]
fn a_panics_payload_of_either_text_kind_is_its_message() {
    let caught: Result<(), _> = at_once(isolated(async {
        std::panic::panic_any("a static message")
    }));
    assert_eq!(caught.expect_err("the panic").message(), "a static message");
    let caught: Result<(), _> = at_once(isolated(async {
        std::panic::panic_any(format!("built {}", 1))
    }));
    assert_eq!(caught.expect_err("the panic").message(), "built 1");
    let caught: Result<(), _> = at_once(isolated(async { std::panic::panic_any(7_u32) }));
    assert_eq!(caught.expect_err("the panic").message(), "unknown panic");
    let caught: Result<(), _> = at_once(isolated(async { spring_test_trap("MARK") }));
    let sprung = caught.expect_err("the trap");
    assert_eq!(
        sprung.message(),
        "the test trap sprang: the response carried `MARK`"
    );
}

/// The guard's future is the reading's future plus a few words, never a second copy of it: the
/// streaming paths box it, so its size is that allocation's.
#[test]
fn the_guard_holds_the_readings_future_once() {
    use std::mem::size_of_val;
    async fn reading(state: [u8; 4096]) -> usize {
        tokio::task::yield_now().await;
        state.len()
    }
    let bare = size_of_val(&reading([0; 4096]));
    let guarded = size_of_val(&isolated(reading([0; 4096])));
    assert!(
        guarded <= bare + 64,
        "the guard's future is {guarded} bytes around a reading of {bare}"
    );
}

#[tokio::test]
async fn a_future_that_panics_is_the_requests_failure_and_one_that_does_not_is_its_output() {
    let fine = isolated(async { 41 + 1 }).await;
    assert_eq!(fine.expect("the output"), 42);
    let caught = isolated(async {
        tokio::task::yield_now().await;
        let bytes = "model output";
        let _ = &bytes[..usize::MAX];
    })
    .await;
    let panicked = caught.expect_err("the panic").read_by(Some("qwen3"));
    assert!(
        panicked.message().contains("out of bounds"),
        "{}",
        panicked.message()
    );
    assert_eq!(
        panicked.to_string(),
        "the gateway's reader of the response panicked"
    );
}

#[tokio::test]
async fn a_panics_message_is_logged_at_debug_only() {
    let logs = every_line();
    let quoting = "begin <= end (4 <= 2) when slicing `call `my private prompt` now`";

    let caught: Result<(), _> = isolated(async { std::panic::panic_any(quoting) }).await;
    caught.expect_err("the panic").record("req_1", "a-model");
    let failed = tokio::task::spawn_blocking(move || std::panic::panic_any(quoting)).await;
    assert_eq!(
        unfinished(&failed.expect_err("the panic")),
        "the task panicked"
    );

    assert!(logs.contain("The response's reader panicked"));
    logs.assert_only_debug_quotes("my private prompt");
}
