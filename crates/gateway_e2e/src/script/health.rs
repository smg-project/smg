//! The `health` step: whether a mock worker's health check answers as serving.

use anyhow::Result;
use reqwest::Client;

use crate::{bed::Bed, cell::Health};

/// Makes the step's worker answer its health check as the step states from now on.
pub(super) async fn run(health: &Health, bed: &Bed, client: &Client) -> Result<()> {
    let worker = bed.worker(&health.worker)?;
    bed.set_serving(client, worker, health.serving).await
}
