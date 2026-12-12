//! The `until` step: a pause that ends when a condition holds.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use anyhow::{bail, Result};
use reqwest::Client;
use tokio::{
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{beside_open, fill, page_beside, POLL};
use crate::{
    bed::{Bed, Load},
    cell::LoadRead,
    metrics::{self, Metric, Sample},
};

/// Waits until the gateway's last read of a worker's load report is the
/// one the step names.
pub(super) async fn until_reads(
    want: &LoadRead,
    within_ms: u64,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let worker = bed.worker(&want.worker)?.clone();
    let mut last = None;
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    // The step's time bounds every read and every pause: a report read
    // after it does not end the wait.
    let reads = async {
        loop {
            last = beside_open(open, bed.load_read(client, &worker)).await??;
            if last.is_some_and(|load| holds(want, load)) && Instant::now() < deadline {
                return Ok::<(), anyhow::Error>(());
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(within, reads).await {
        Ok(read) => read,
        Err(_) => {
            let last = last.map_or_else(
                || "no report".to_string(),
                |load| format!("{} running and {} waiting", load.running, load.waiting),
            );
            bail!(
                "within {} ms the gateway did not read the report the step names of `{}`: it last read {last}",
                within_ms,
                want.worker
            )
        }
    }
}

/// The count of requests ever held, over every admission and band: it
/// rises once for each request at its hold, and never falls.
const EVER_HELD: &str = "smg_policy_admission_requests_total";

/// What [`EVER_HELD`] reads on a page, with no sample read as none held.
pub(super) fn held_so_far(page: &[Sample]) -> f64 {
    let held = BTreeMap::from([("result".to_string(), "held".to_string())]);
    metrics::sum(page, EVER_HELD, &held).unwrap_or(0.0)
}

/// Waits until a series of the gateway's metrics page holds the value the
/// step names. Behind a held send it first waits for [`EVER_HELD`] to rise
/// by the send's requests from what it read before them (`rise`), and reads
/// the series on later pages alone. An open request that has failed fails
/// the step at once.
pub(super) async fn until_metric(
    want: &Metric,
    within_ms: u64,
    mut rise: Option<(f64, u64)>,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    let mut last = None;
    let reads = async {
        loop {
            let page = page_beside(open, client, bed).await?;
            // A page renders the held gauge before the counts, so the page
            // that first counts the requests held may show them in no queue
            // yet: the condition is read on later pages alone.
            if let Some((before, held)) = rise {
                let now = held_so_far(&page);
                if now >= before + held as f64 {
                    rise = None;
                    last = None;
                    continue;
                }
                last = Some(format!(
                    "{EVER_HELD}{{result=\"held\"}} read {before} before the {held} held \
                     requests of the step before, and {now} now"
                ));
            } else {
                last = metrics::series(want, &page, &|text| fill(text, None, bed));
                if last.is_none() && Instant::now() < deadline {
                    return Ok::<(), anyhow::Error>(());
                }
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(within, reads).await {
        Ok(read) => read,
        Err(_) => bail!(
            "within {within_ms} ms {}",
            last.unwrap_or_else(|| "the series did not hold".to_string())
        ),
    }
}

/// Whether a load is the one a step waits for.
fn holds(want: &LoadRead, load: Load) -> bool {
    want.running.is_none_or(|bound| bound.holds(load.running))
        && want.waiting.is_none_or(|bound| bound.holds(load.waiting))
}

#[cfg(test)]
#[path = "../../tests/unit/script/until/tests.rs"]
mod tests;
