use anyhow::Result;
use reqwest::Client;
use serde_json::Value;

use crate::{bed::Bed, cell::StateLoad};

pub(super) async fn run(state: &StateLoad, bed: &Bed, client: &Client) -> Result<()> {
    let worker = bed.worker(&state.worker)?;
    let load = Value::Object(state.load.clone());
    bed.state_load(client, worker, &load).await
}
