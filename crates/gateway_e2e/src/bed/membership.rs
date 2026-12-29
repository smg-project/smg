use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use reqwest::Client;
use serde_json::{json, Value};
use tokio::time::{sleep, timeout_at};

use super::{rows, try_again, worker::mock_worker, Bed, Worker, POLL, START_TIMEOUT};
use crate::{cell::Role, http, script::MODEL};

const MEMBERSHIP_TIMEOUT: Duration = Duration::from_secs(30);

impl Bed {
    pub async fn join_worker(&mut self, name: &str) -> Result<()> {
        self.start_later(name).await?;
        self.register_worker(name, None).await
    }

    pub async fn leave_worker(&mut self, name: &str) -> Result<()> {
        self.deregister_worker(name).await.map(|_| ())
    }

    pub async fn kill_worker(&mut self, name: &str) -> Result<()> {
        self.stop_worker_process(name).await
    }

    pub async fn restart_worker(&mut self, name: &str) -> Result<()> {
        let listed = self.worker(name)?.listed;
        self.stop_worker_process(name).await?;
        self.spawn_worker_process(name).await?;
        if listed {
            self.wait_gateways_healthy(name, None, "restarted").await?;
        }
        Ok(())
    }

    pub async fn replace_worker(&mut self, name: &str) -> Result<()> {
        let old_ids = self.deregister_worker(name).await?;
        self.stop_worker_process(name).await?;
        let prior = self.worker(name)?.prior_received;
        let worker = self.worker_mut(name)?;
        worker.prior_received_at_replace = prior;
        worker.replaced_at = Some(Instant::now());
        self.spawn_worker_process(name).await?;
        self.register_worker(name, Some(&old_ids)).await
    }

    async fn register_worker(
        &mut self,
        name: &str,
        old_ids: Option<&[(String, String)]>,
    ) -> Result<()> {
        let worker = self.worker(name)?;
        let url = worker.url.clone();
        let role = worker.role();
        let bootstrap_port = worker.place.bootstrap_port;
        let spec = &worker.place.spec;
        // The gateway asks a provider for its models only with a key.
        let provided = spec.is_provider().then(|| {
            let model = spec.mock_flag_value("--model");
            model.unwrap_or(MODEL).to_owned()
        });
        if self.controller.is_some() {
            let workers: Vec<&Worker> = self
                .workers
                .iter()
                .filter(|worker| worker.listed || worker.name == name)
                .collect();
            self.publish_controller_workers(&workers)?;
        } else {
            let mut body = json!({ "url": url });
            if role != Role::Single {
                body["worker_type"] = json!(role.as_str());
            }
            if let Some(port) = bootstrap_port {
                body["bootstrap_port"] = json!(port);
            }
            if let Some(model) = provided {
                body["runtime_type"] = json!("external");
                body["models"] = json!([{ "id": model, "provider": "openai" }]);
            }
            let client = self.client.clone();
            for gateway in self.gateway_urls() {
                http::post_json(&client, &format!("{gateway}/workers"), &body)
                    .await
                    .with_context(|| format!("registering `{name}` on {gateway}"))?;
            }
        }
        let kind = if old_ids.is_some() {
            "replaced"
        } else {
            "joined"
        };
        self.wait_gateways_healthy(name, old_ids, kind).await?;
        self.worker_mut(name)?.listed = true;
        Ok(())
    }

    async fn deregister_worker(&mut self, name: &str) -> Result<Vec<(String, String)>> {
        let url = self.worker(name)?.url.clone();
        let client = self.client.clone();
        let gateways = self.gateway_urls();
        let mut ids = Vec::with_capacity(gateways.len());
        for gateway in &gateways {
            let list = http::get_json(&client, &format!("{gateway}/workers")).await?;
            let id = worker_id_of(&list, &url)
                .with_context(|| format!("{gateway} does not list `{name}` ({url})"))?;
            ids.push((gateway.clone(), id));
        }
        if self.controller.is_some() {
            let workers: Vec<&Worker> = self
                .workers
                .iter()
                .filter(|worker| worker.listed && worker.name != name)
                .collect();
            self.publish_controller_workers(&workers)?;
        } else {
            for (gateway, id) in &ids {
                http::delete(&client, &format!("{gateway}/workers/{id}"))
                    .await
                    .with_context(|| format!("removing `{name}` ({id}) from {gateway}"))?;
            }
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
        Ok(ids)
    }

    async fn stop_worker_process(&mut self, name: &str) -> Result<()> {
        let worker = self.worker(name)?.clone();
        if !worker.alive {
            return Ok(());
        }
        let client = self.client.clone();
        let prior_receipts = self.receipts(&client, &worker).await?;
        let (total, aborts, prior_calls) = self.counters(&client, &worker).await?;
        let epd_prefill = worker.role() == Role::Prefill
            && (self.workers.iter().any(|w| w.role() == Role::Encode)
                || self.later.iter().any(|p| p.spec.role() == Role::Encode));
        let cur = &prior_receipts[worker.prior_receipts.len()..];
        let (expected, available) = if epd_prefill {
            ensure!(
                (1..).zip(cur).all(|(seq, r)| r.seq == seq),
                "worker `{name}` has a gap in its receipt sequence before stopping"
            );
            (total.saturating_sub(worker.prior_received), cur.len())
        } else {
            (total, prior_receipts.len())
        };
        ensure!(
            worker.role() == Role::Encode
                || u64::try_from(available).is_ok_and(|n| {
                    if epd_prefill {
                        n >= expected
                    } else {
                        n == expected
                    }
                }),
            "worker `{name}` reported {expected} received requests before stopping, \
             but {available} receipt(s) were available"
        );
        let program = worker.place.program();
        let (at, running) = self.signal_program(&program)?;
        // Commit before awaiting reap so cancelling beside an open request keeps the snapshot.
        let entry = self.worker_mut(name)?;
        entry.prior_received = total;
        entry.prior_aborts = aborts;
        entry.prior_receipts = prior_receipts;
        entry.prior_calls = prior_calls;
        entry.alive = false;
        self.reap_program(at, running).await
    }

    async fn spawn_worker_process(&mut self, name: &str) -> Result<()> {
        let worker = self.worker(name)?.clone();
        let program = worker.place.program();
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            let dir = self.dir.clone();
            let command = mock_worker(
                &self.paths.mock_worker,
                &dir,
                &worker.place.spec,
                worker.place.ports,
                worker.place.bootstrap_port,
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
        self.worker_mut(name)?.alive = true;
        Ok(())
    }

    async fn wait_gateways_healthy(
        &mut self,
        name: &str,
        old_ids: Option<&[(String, String)]>,
        kind: &str,
    ) -> Result<()> {
        let url = self.worker(name)?.url.clone();
        let grpc = url.starts_with("grpc:");
        let client = self.client.clone();
        let deadline = Instant::now() + MEMBERSHIP_TIMEOUT;
        for gateway in self.gateway_urls() {
            let old_id = old_ids.and_then(|ids| {
                ids.iter()
                    .find(|(gw, _)| gw == &gateway)
                    .map(|(_, id)| id.as_str())
            });
            let expired = match old_id {
                Some(old) => format!(
                    "within {} s {gateway} did not list {kind} `{name}` ({url}) as healthy with a new id (previous `{old}`)",
                    MEMBERSHIP_TIMEOUT.as_secs()
                ),
                None => format!(
                    "within {} s {gateway} did not list {kind} `{name}` ({url}) as healthy",
                    MEMBERSHIP_TIMEOUT.as_secs()
                ),
            };
            self.until_listed(&client, &gateway, &url, deadline, &expired, |list| {
                healthy_row(list, &url, old_id)
            })
            .await?;
            if grpc {
                self.until_readiness(&client, &gateway, deadline).await?;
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

    async fn until_readiness(
        &mut self,
        client: &Client,
        gateway: &str,
        deadline: Instant,
    ) -> Result<()> {
        let endpoint = format!("{gateway}/readiness");
        let mut last = None;
        let waited = timeout_at(deadline.into(), async {
            loop {
                match http::get_text(client, &endpoint).await {
                    Ok(_) => return Ok(()),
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
                "within {} s {endpoint} did not answer ready: {detail}\n{}",
                MEMBERSHIP_TIMEOUT.as_secs(),
                self.program_tails()
            )
        })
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

fn healthy_row(list: &str, url: &str, old_id: Option<&str>) -> bool {
    serde_json::from_str::<Value>(list).is_ok_and(|list| {
        rows(&list).any(|row| {
            same_url(row, url)
                && row["is_healthy"] == true
                && row["stalled"].is_null()
                && old_id.is_none_or(|old| row["id"].as_str().is_some_and(|id| id != old))
        })
    })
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
