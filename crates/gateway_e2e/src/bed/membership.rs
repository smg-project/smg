//! Dynamic worker membership on a running bed: `join`, `leave` and `restart`
//! for in-process gateways.

use std::{
    fmt, slice,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use reqwest::Client;
use serde_json::{json, Value};
use tokio::time::{sleep, timeout_at};

use super::{gateway::all_healthy, rows, try_again, worker::mock_worker, Bed, POLL, START_TIMEOUT};
use crate::http;

/// How long a gateway may take to show a joined, removed or restarted worker.
const MEMBERSHIP_TIMEOUT: Duration = Duration::from_secs(30);
/// How long one `/workers` poll may take before it is treated as a failed
/// observation rather than letting a stalled read sit until the wait expires.
const LIST_READ_TIMEOUT: Duration = Duration::from_secs(2);

/// An observed membership mismatch: the gateway answered with valid `/workers`
/// lists, and the waited condition never held before the deadline.
#[derive(Debug)]
pub(crate) struct MembershipMismatch(String);

impl fmt::Display for MembershipMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MembershipMismatch {}

impl Bed {
    /// Starts a worker stated for later and registers it on every gateway via
    /// `POST /workers`, waiting until each lists it as healthy.
    pub async fn join_worker(&mut self, name: &str) -> Result<()> {
        self.join_worker_within(name, MEMBERSHIP_TIMEOUT).await
    }

    pub(crate) async fn join_worker_within(&mut self, name: &str, within: Duration) -> Result<()> {
        self.start_later(name).await?;
        let url = self.worker(name)?.url.clone();
        let client = self.client.clone();
        let gateways = self.gateway_urls();
        for gateway in &gateways {
            http::post_json(
                &client,
                &format!("{gateway}/workers"),
                &json!({ "url": url }),
            )
            .await
            .with_context(|| format!("registering `{name}` on {gateway}"))?;
        }
        let deadline = Instant::now() + within;
        for gateway in &gateways {
            let expired = format!(
                "within {} s {gateway} did not list `{name}` ({url}) as healthy",
                within.as_secs()
            );
            self.until_listed(&client, gateway, &url, deadline, &expired, |list| {
                all_healthy(list, slice::from_ref(&url))
            })
            .await?;
        }
        self.worker_mut(name)?.listed = true;
        Ok(())
    }

    /// Removes a worker from every gateway via `DELETE /workers/{id}`, waiting
    /// until each drops it from `GET /workers`. Its process keeps running.
    pub async fn leave_worker(&mut self, name: &str) -> Result<()> {
        self.leave_worker_within(name, MEMBERSHIP_TIMEOUT).await
    }

    pub(crate) async fn leave_worker_within(&mut self, name: &str, within: Duration) -> Result<()> {
        let url = self.worker(name)?.url.clone();
        let client = self.client.clone();
        let gateways = self.gateway_urls();
        for gateway in &gateways {
            let list = http::get_json(&client, &format!("{gateway}/workers")).await?;
            let id = worker_id_of(&list, &url)
                .with_context(|| format!("{gateway} does not list `{name}` ({url})"))?;
            http::delete(&client, &format!("{gateway}/workers/{id}"))
                .await
                .with_context(|| format!("removing `{name}` ({id}) from {gateway}"))?;
        }
        let deadline = Instant::now() + within;
        for gateway in &gateways {
            let expired = format!(
                "within {} s {gateway} still listed `{name}` ({url})",
                within.as_secs()
            );
            self.until_listed(&client, gateway, &url, deadline, &expired, |list| {
                absent(list, &url)
            })
            .await?;
        }
        self.worker_mut(name)?.listed = false;
        Ok(())
    }

    /// Ends a worker process and starts it again on the same ports, preserving
    /// its earlier received count and receipts for expectations.
    pub async fn restart_worker(&mut self, name: &str) -> Result<()> {
        self.restart_worker_within(name, MEMBERSHIP_TIMEOUT).await
    }

    pub(crate) async fn restart_worker_within(
        &mut self,
        name: &str,
        within: Duration,
    ) -> Result<()> {
        let client = self.client.clone();
        let worker = self.worker(name)?.clone();
        let prior_receipts = self.receipts(&client, &worker).await?;
        let total = self.received(&client, &worker).await?;
        ensure!(
            u64::try_from(prior_receipts.len()).ok() == Some(total),
            "worker `{name}` reported {total} received requests before restart, \
             but {} receipt(s) were available",
            prior_receipts.len()
        );
        let program = worker.place.program();
        self.stop_program(&program).await?;
        let slot = self.worker_mut(name)?;
        slot.prior_received = total;
        slot.prior_receipts = prior_receipts;
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            let dir = self.dir.clone();
            let command = mock_worker(
                &self.paths.mock_worker,
                &worker.place.spec,
                worker.place.ports,
            );
            self.spawn(program.clone(), command, &dir).await?;
            match self.wait_worker(&worker, deadline).await {
                Ok(()) => break,
                Err(error) if try_again(&error, tries, deadline) => {
                    self.stop_program(&program).await?;
                    sleep(POLL).await;
                    tries += 1;
                }
                Err(error) => return Err(error),
            }
        }
        if worker.listed {
            let deadline = Instant::now() + within;
            for gateway in self.gateway_urls() {
                let expired = format!(
                    "within {} s {gateway} did not list restarted `{name}` ({}) as healthy",
                    within.as_secs(),
                    worker.url
                );
                self.until_listed(&client, &gateway, &worker.url, deadline, &expired, |list| {
                    all_healthy(list, slice::from_ref(&worker.url))
                })
                .await?;
            }
        }
        Ok(())
    }

    fn gateway_urls(&self) -> Vec<String> {
        self.gateways
            .iter()
            .map(|gateway| gateway.url.clone())
            .collect()
    }

    async fn until_listed(
        &mut self,
        client: &Client,
        gateway: &str,
        url: &str,
        deadline: Instant,
        expired: &str,
        holds: impl Fn(&str) -> bool,
    ) -> Result<()> {
        self.until_listed_with(
            client,
            gateway,
            url,
            deadline,
            LIST_READ_TIMEOUT,
            expired,
            holds,
        )
        .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the test seam adds only the per-read observation timeout"
    )]
    async fn until_listed_with(
        &mut self,
        client: &Client,
        gateway: &str,
        url: &str,
        deadline: Instant,
        read_timeout: Duration,
        expired: &str,
        holds: impl Fn(&str) -> bool,
    ) -> Result<()> {
        let endpoint = format!("{gateway}/workers");
        let deadline = tokio::time::Instant::from_std(deadline);
        let mut last_observed: Option<String> = None;
        let mut last_failed: Option<String> = None;
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break;
            }
            let had_observed = last_observed.is_some();
            let read_cutoff = if had_observed && last_failed.is_none() {
                now + read_timeout
            } else {
                (now + read_timeout).min(deadline)
            };
            match timeout_at(read_cutoff, http::get_text(client, &endpoint)).await {
                Ok(Ok(list)) => {
                    let in_time = tokio::time::Instant::now() < deadline;
                    match valid_workers(&list) {
                        Ok(workers) => {
                            if holds(&list) {
                                if in_time {
                                    return Ok(());
                                }
                                bail!(
                                    "{expired}; condition held only after the deadline\n{}",
                                    self.program_tails()
                                );
                            }
                            if in_time || had_observed {
                                last_observed = Some(row_detail(&workers, url));
                            } else {
                                last_failed.get_or_insert_with(|| {
                                    "no `/workers` read finished before the deadline".to_string()
                                });
                            }
                        }
                        Err(detail) => last_failed = Some(detail),
                    }
                }
                Ok(Err(error)) => last_failed = Some(format!("{error:#}")),
                Err(_) => {
                    let at_deadline = tokio::time::Instant::now() >= deadline;
                    if at_deadline && last_failed.is_some() {
                        break;
                    }
                    let detail = if at_deadline && !had_observed {
                        "no `/workers` read finished before the deadline".to_string()
                    } else {
                        format!("reading `/workers` did not answer within {read_timeout:?}")
                    };
                    last_failed = Some(detail);
                }
            }
            self.all_alive()?;
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            sleep(POLL.min(remaining)).await;
        }
        self.all_alive()?;
        if let Some(detail) = last_failed {
            let listed =
                last_observed.map_or_else(String::new, |row| format!("; it last listed: {row}"));
            bail!(
                "{expired}; a `/workers` read failed: {detail}{listed}\n{}",
                self.program_tails()
            );
        }
        match last_observed {
            Some(detail) => Err(MembershipMismatch(format!(
                "{expired}; it last listed: {detail}\n{}",
                self.program_tails()
            ))
            .into()),
            None => bail!(
                "{expired}; it last listed: no answer\n{}",
                self.program_tails()
            ),
        }
    }
}

fn valid_workers(list: &str) -> std::result::Result<Vec<Value>, String> {
    let unexpected = || {
        let head: String = list.chars().take(200).collect();
        format!("unexpected `{head}`")
    };
    let mut parsed = serde_json::from_str::<Value>(list).map_err(|_| unexpected())?;
    let workers = parsed
        .get_mut("workers")
        .and_then(Value::as_array_mut)
        .ok_or_else(unexpected)?;
    if workers
        .iter()
        .all(|row| row.is_object() && row["url"].is_string() && row["is_healthy"].is_boolean())
    {
        Ok(std::mem::take(workers))
    } else {
        Err(unexpected())
    }
}

fn row_detail(workers: &[Value], url: &str) -> String {
    workers
        .iter()
        .find(|row| same_url(row, url))
        .map_or_else(|| "absent".to_string(), Value::to_string)
}

#[cfg(test)]
fn last_row(list: &str, url: &str) -> String {
    match valid_workers(list) {
        Ok(workers) => row_detail(&workers, url),
        Err(detail) => detail,
    }
}

fn same_url(row: &Value, url: &str) -> bool {
    let url = url.trim_end_matches('/');
    row["url"].as_str().map(|value| value.trim_end_matches('/')) == Some(url)
}

fn worker_id_of(list: &Value, url: &str) -> Option<String> {
    rows(list)
        .find(|row| same_url(row, url))
        .and_then(|row| row["id"].as_str())
        .map(str::to_string)
}

fn absent(list: &str, url: &str) -> bool {
    serde_json::from_str::<Value>(list)
        .ok()
        .and_then(|list| {
            list["workers"]
                .as_array()
                .map(|workers| !workers.iter().any(|row| same_url(row, url)))
        })
        .unwrap_or(false)
}

#[cfg(test)]
#[path = "../../tests/unit/bed/membership/tests.rs"]
mod tests;
