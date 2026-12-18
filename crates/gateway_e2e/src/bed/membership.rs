//! Dynamic worker membership on a running bed: `join`, `leave` and `restart`
//! for in-process gateways.

use std::{
    slice,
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

impl Bed {
    /// Starts a worker stated for later and registers it on every gateway via
    /// `POST /workers`, waiting until each lists it as healthy.
    pub async fn join_worker(&mut self, name: &str) -> Result<()> {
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
        let deadline = Instant::now() + MEMBERSHIP_TIMEOUT;
        for gateway in &gateways {
            let expired = format!(
                "within {} s {gateway} did not list `{name}` ({url}) as healthy",
                MEMBERSHIP_TIMEOUT.as_secs()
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
        let deadline = Instant::now() + MEMBERSHIP_TIMEOUT;
        for gateway in &gateways {
            let expired = format!(
                "within {} s {gateway} still listed `{name}` ({url})",
                MEMBERSHIP_TIMEOUT.as_secs()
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
            let deadline = Instant::now() + MEMBERSHIP_TIMEOUT;
            for gateway in self.gateway_urls() {
                let expired = format!(
                    "within {} s {gateway} did not list restarted `{name}` ({}) as healthy",
                    MEMBERSHIP_TIMEOUT.as_secs(),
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
        let endpoint = format!("{gateway}/workers");
        let mut last = None;
        let waited = timeout_at(deadline.into(), async {
            loop {
                match http::get_text(client, &endpoint).await {
                    Ok(list) if holds(&list) => return Ok(()),
                    Ok(list) => last = Some(last_row(&list, url)),
                    Err(error) => last = Some(format!("{error:#}")),
                }
                self.all_alive()?;
                sleep(POLL).await;
            }
        })
        .await;
        waited.unwrap_or_else(|_| {
            let detail = last.unwrap_or_else(|| "no answer".to_string());
            bail!(
                "{expired}; it last listed: {detail}\n{}",
                self.program_tails()
            )
        })
    }
}

fn last_row(list: &str, url: &str) -> String {
    let parsed = serde_json::from_str::<Value>(list).ok();
    let Some(workers) = parsed.as_ref().and_then(|v| v["workers"].as_array()) else {
        let head: String = list.chars().take(200).collect();
        return format!("unexpected `{head}`");
    };
    workers
        .iter()
        .find(|row| same_url(row, url))
        .map_or_else(|| "absent".to_string(), Value::to_string)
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
