use anyhow::Result;
use tokio::task::JoinSet;

use super::beside_open;
use crate::bed::Bed;

pub(super) async fn join(name: &str, bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    beside_open(open, bed.join_worker(name)).await?
}

pub(super) async fn leave(name: &str, bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    beside_open(open, bed.leave_worker(name)).await?
}

pub(super) async fn kill(name: &str, bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    if bed.controller_name() == Some(name) {
        return beside_open(open, bed.kill_controller()).await?;
    }
    beside_open(open, bed.kill_worker(name)).await?
}

pub(super) async fn resume(bed: &mut Bed, open: &mut JoinSet<Result<()>>) -> Result<()> {
    beside_open(open, bed.resume_controller()).await?
}

pub(super) async fn restart(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    if bed.controller_name() == Some(name) {
        return beside_open(open, bed.restart_controller()).await?;
    }
    beside_open(open, bed.restart_worker(name)).await?
}

pub(super) async fn replace(
    name: &str,
    bed: &mut Bed,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    beside_open(open, bed.replace_worker(name)).await?
}
