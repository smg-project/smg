//! The `state_load` step: a load a mock worker states in its reports.

use anyhow::Result;
use reqwest::Client;
use serde_json::Value;

use crate::{bed::Bed, cell::StateLoad};

/// Makes the step's worker state the step's load from now on.
pub(super) async fn run(state: &StateLoad, bed: &Bed, client: &Client) -> Result<()> {
    let worker = bed.worker(&state.worker)?;
    let load = Value::Object(state.load.clone());
    bed.state_load(client, worker, &load).await
}
