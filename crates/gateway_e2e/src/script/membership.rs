//! The membership steps: starting and registering a later worker, taking a
//! worker off the gateway's list, and restarting a worker on its ports.

use tokio::task::JoinSet;

use super::{beside_open, Failure};
use crate::bed::Bed;

/// Starts a worker stated for later and registers it on the gateways.
pub(super) async fn join(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.join_worker(name))
        .await?
        .map_err(Failure::Harness)
}

/// Removes a worker from the gateways' lists while keeping its process running.
pub(super) async fn leave(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.leave_worker(name))
        .await?
        .map_err(Failure::Harness)
}

/// Ends a worker process and starts it again on the same ports.
pub(super) async fn restart(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.restart_worker(name))
        .await?
        .map_err(Failure::Harness)
}
