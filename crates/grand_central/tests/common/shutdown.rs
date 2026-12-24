use tokio::sync::oneshot;

/// Share one shutdown future type across calls to `Controller::serve` so rustc
/// compiles its listener loop once per test binary for these cases.
pub(crate) async fn requested(stopped: oneshot::Receiver<()>) {
    let _ = stopped.await;
}
