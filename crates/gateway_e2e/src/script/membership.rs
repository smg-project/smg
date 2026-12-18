//! The membership steps: starting and registering a later worker, taking a
//! worker off the gateway's list, killing, restarting and replacing a worker.

use anyhow::Result;
use tokio::task::JoinSet;

use super::beside_open;
use crate::bed::Bed;

/// Starts a worker stated for later and registers it on the bed.
pub(super) async fn join(name: &str, bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    beside_open(open, bed.join_worker(name)).await?
}

/// Removes a worker from the gateways' lists while leaving its process as is.
pub(super) async fn leave(name: &str, bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    beside_open(open, bed.leave_worker(name)).await?
}

/// Ends a worker process abruptly without removing it from the gateways.
pub(super) async fn kill(name: &str, bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    beside_open(open, bed.kill_worker(name)).await?
}

/// Ends a worker process and starts it again on the same ports.
pub(super) async fn restart(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    beside_open(open, bed.restart_worker(name)).await?
}

/// Removes a worker, restarts its process on the same ports, and registers it again.
pub(super) async fn replace(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    beside_open(open, bed.replace_worker(name)).await?
}
