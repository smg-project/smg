//! The `fault` step: arms or clears a worker's `/admin/fault/{worker}/fail` hook.

use anyhow::Result;
use reqwest::Client;

use crate::{bed::Bed, cell::FaultStep};

/// Arms or clears the step's fault hook on its mock worker.
pub(super) async fn run(fault: &FaultStep, bed: &Bed, client: &Client) -> Result<()> {
    bed.set_fault(client, bed.worker(&fault.worker)?, &fault.query())
        .await
}

#[cfg(test)]
#[path = "../../tests/unit/script/fault/tests.rs"]
mod tests;
