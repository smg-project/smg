//! The `until` step: a wait until the gateway reads a worker's load report,
//! or until a series of its metrics page holds a value.

use std::time::{Duration, Instant};

use anyhow::anyhow;
use reqwest::Client;
use tokio::{
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{beside_open, fill, held_so_far, page_beside, Failure, EVER_HELD, POLL};
use crate::{
    bed::{Bed, Load},
    cell::{Condition, LoadRead, ReportRead, Until},
    metrics::{self, Metric},
};

/// Waits for the step's condition. A wait for a metric takes from `held`
/// the count of requests held that a held send left there.
pub(super) async fn run(
    until: &Until,
    held: &mut Option<(f64, u64)>,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    match &until.condition {
        Condition::ReportRead(ReportRead::Worker(want)) => {
            until_reads(want, until.within_ms, bed, client, open).await
        }
        Condition::Metric(want) => {
            let rise = held.take();
            until_metric(want, until.within_ms, rise, bed, client, open).await
        }
        Condition::ReportRead(ReportRead::Every) => Err(Failure::Harness(anyhow!(
            "`report_read: every` is not supported yet"
        ))),
        unbuilt => Err(Failure::Harness(anyhow!(
            "`{}` is not supported yet",
            unbuilt.word()
        ))),
    }
}

/// Waits until the gateway's last read of a worker's load report is the
/// one the step names.
async fn until_reads(
    want: &LoadRead,
    within_ms: u64,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    let worker = bed.worker(&want.worker).map_err(Failure::Harness)?.clone();
    let mut last = None;
    let mut observed = false;
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    // The step's time bounds every read and every pause: a report read
    // after it does not end the wait.
    let reads = async {
        loop {
            last = beside_open(open, bed.load_read(client, &worker))
                .await?
                .map_err(Failure::Harness)?;
            observed = true;
            if last.is_some_and(|load| holds(want, load)) && Instant::now() < deadline {
                return Ok::<(), Failure>(());
            }
            bed.all_alive().map_err(Failure::Harness)?;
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
            let error = anyhow!(
                "within {} ms the gateway did not read the report the step names of `{}`: it last read {last}",
                within_ms,
                want.worker
            );
            if observed {
                Err(Failure::Behavior(error))
            } else {
                Err(Failure::Harness(error))
            }
        }
    }
}

/// Waits until a series of the named metrics page (or of every gateway's page
/// under `of: each`) holds the value the step names. Behind a held send it
/// first waits for [`EVER_HELD`] to rise by the send's requests from what it
/// read before them (`rise`), and reads the series on later pages alone. An
/// open request that has failed fails the step at once.
async fn until_metric(
    want: &Metric,
    within_ms: u64,
    mut rise: Option<(f64, u64)>,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<(), Failure>>,
) -> Result<(), Failure> {
    let of = match &want.of {
        None => None,
        Some(None) => return Err(Failure::Harness(anyhow!("{}", metrics::null_of()))),
        Some(Some(of)) => Some(of.as_str()),
    };
    let each = of == Some(metrics::EACH_GATEWAY);
    if each && rise.is_some() {
        return Err(Failure::Harness(anyhow!(
            "a held send waits for one gateway's page, not `{}`",
            metrics::EACH_GATEWAY
        )));
    }
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    let mut last = None;
    let reads = async {
        loop {
            if each {
                let gateways = bed.gateway_names();
                if gateways.is_empty() {
                    return Err(Failure::Harness(anyhow!("the bed has no gateway")));
                }
                let mut mismatch = None;
                for name in &gateways {
                    let page = page_beside(open, client, bed, Some(name)).await?;
                    if let Some(finding) =
                        metrics::series(want, &page, &|text| fill(text, None, bed))
                    {
                        mismatch = Some(format!("`{name}`: {finding}"));
                        break;
                    }
                }
                last = mismatch;
                if last.is_none() && Instant::now() < deadline {
                    return Ok::<(), Failure>(());
                }
            } else {
                let page = page_beside(open, client, bed, of).await?;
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
                    last = metrics::series(want, &page, &|text| fill(text, None, bed)).map(
                        |finding| match of {
                            Some(name) => format!("`{name}`: {finding}"),
                            None => finding,
                        },
                    );
                    if last.is_none() && Instant::now() < deadline {
                        return Ok::<(), Failure>(());
                    }
                }
            }
            bed.all_alive().map_err(Failure::Harness)?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(within, reads).await {
        Ok(read) => read,
        Err(_) => match last {
            Some(reason) => Err(Failure::Behavior(anyhow!("within {within_ms} ms {reason}"))),
            None => Err(Failure::Harness(anyhow!(
                "within {within_ms} ms the series did not hold"
            ))),
        },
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
