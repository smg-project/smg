//! The membership steps: starting and registering a later worker, taking a
//! worker off the gateway's list, and restarting a worker on its ports.

#[cfg(test)]
use std::time::Duration;

use tokio::task::JoinSet;

use super::{beside_open, Failure};
use crate::bed::{membership::MembershipMismatch, Bed};

fn classify(error: anyhow::Error) -> Failure {
    if error.chain().any(|cause| cause.is::<MembershipMismatch>()) {
        Failure::Behavior(error)
    } else {
        Failure::Harness(error)
    }
}

/// Starts a worker stated for later and registers it on the gateways.
pub(super) async fn join(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.join_worker(name))
        .await?
        .map_err(classify)
}

#[cfg(test)]
pub(super) async fn join_within(
    name: &str,
    within: Duration,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.join_worker_within(name, within))
        .await?
        .map_err(classify)
}

/// Removes a worker from the gateways' lists while keeping its process running.
pub(super) async fn leave(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.leave_worker(name))
        .await?
        .map_err(classify)
}

#[cfg(test)]
pub(super) async fn leave_within(
    name: &str,
    within: Duration,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.leave_worker_within(name, within))
        .await?
        .map_err(classify)
}

/// Ends a worker process and starts it again on the same ports.
pub(super) async fn restart(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.restart_worker(name))
        .await?
        .map_err(classify)
}

#[cfg(test)]
pub(super) async fn restart_within(
    name: &str,
    within: Duration,
    bed: &mut Bed,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    beside_open(open, bed.restart_worker_within(name, within))
        .await?
        .map_err(classify)
}
