use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use reqwest::Client;
use tokio::{
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{beside_open, fill, held_so_far, page_beside, EVER_HELD, POLL};
use crate::{
    bed::{Bed, Load},
    cell::{Condition, LoadRead, ReportRead, Until, WorkerCount},
    http,
    metrics::{self, Metric},
};

pub(super) async fn run(
    until: &Until,
    held: &mut Option<(f64, u64)>,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    match &until.condition {
        Condition::ReportRead(ReportRead::Worker(want)) => {
            until_reads(want, until.within_ms, bed, client, open).await
        }
        Condition::Metric(want) => {
            let rise = held.take();
            until_metric(want, until.within_ms, rise, bed, client, open).await
        }
        Condition::Ready(of) => until_ready(of, until.within_ms, bed, client, open).await,
        Condition::Aborts(want) => until_aborts(want, until.within_ms, bed, client, open).await,
        Condition::ReportRead(ReportRead::Every) => {
            bail!("`report_read: every` is not supported yet")
        }
        unbuilt => bail!("`{}` is not supported yet", unbuilt.word()),
    }
}

async fn until_reads(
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
            last = beside_open(open, bed.load_read(client, want.of.as_deref(), &worker)).await??;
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

async fn until_metric(
    want: &Metric,
    within_ms: u64,
    mut rise: Option<(f64, u64)>,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let of = match &want.of {
        None => None,
        Some(None) => bail!("{}", metrics::null_of()),
        Some(Some(of)) => Some(of.as_str()),
    };
    let each = of == Some(metrics::EACH_GATEWAY);
    if each && rise.is_some() {
        bail!(
            "a held send waits for one gateway's page, not `{}`",
            metrics::EACH_GATEWAY
        );
    }
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    let mut last = None;
    let reads = async {
        loop {
            if each {
                let gateways = bed.gateway_names();
                if gateways.is_empty() {
                    bail!("the bed has no gateway");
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
                    return Ok::<(), anyhow::Error>(());
                }
            } else {
                let page = page_beside(open, client, bed, of).await?;
                // A page renders the held gauge before the counts, so the page that first counts
                // the requests held may show them in no queue yet: the condition is read on later
                // pages alone.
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
                        return Ok::<(), anyhow::Error>(());
                    }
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

async fn until_ready(
    of: &str,
    within_ms: u64,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let gateways = match of {
        metrics::EACH_GATEWAY => bed.gateway_names(),
        name => vec![name.to_string()],
    };
    let (mut asked, mut last) = (of, None);
    let reads = async {
        loop {
            for name in &gateways {
                asked = name;
                let readiness = format!("{}/readiness", bed.gateway(Some(name))?);
                match beside_open(open, http::get_text(client, &readiness)).await? {
                    Ok(_) => last = last.take().filter(|(unready, _)| *unready != name),
                    Err(error) => {
                        last = Some((name, format!("{error:#}")));
                        break;
                    }
                }
            }
            if last.is_none() {
                return Ok::<(), anyhow::Error>(());
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(Duration::from_millis(within_ms), reads).await {
        Ok(read) => read,
        Err(_) => match last {
            Some((name, error)) => bail!("within {within_ms} ms `{name}` was not ready: {error}"),
            None => bail!("within {within_ms} ms `{asked}` did not answer its readiness route"),
        },
    }
}

async fn until_aborts(
    want: &WorkerCount,
    within_ms: u64,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let worker = bed.worker(&want.worker)?.clone();
    let (mut last, within) = (None, Duration::from_millis(within_ms));
    let deadline = Instant::now() + within;
    let res = timeout(within, async {
        loop {
            let n = beside_open(open, bed.aborts(client, &worker)).await??;
            last = Some(n);
            if want.count.holds(n) && Instant::now() < deadline {
                return Ok::<(), anyhow::Error>(());
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    })
    .await;
    let (w, c) = (&want.worker, want.count);
    let got = last.map_or_else(|| "none".into(), |n| n.to_string());
    res.unwrap_or_else(|_| {
        bail!("within {within_ms} ms `{w}` did not record {c} abort(s): last {got}")
    })
}

fn holds(want: &LoadRead, load: Load) -> bool {
    want.running.is_none_or(|bound| bound.holds(load.running))
        && want.waiting.is_none_or(|bound| bound.holds(load.waiting))
}

#[cfg(test)]
#[path = "../../tests/unit/script/until/tests.rs"]
mod tests;
