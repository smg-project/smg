//! Read the running window independently of model discovery.

use std::{collections::HashMap, num::NonZeroU32, sync::Arc, time::Duration};

use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_with::{serde_as, DisplayFromStr, PickFirst};
use tonic::Code;
use tracing::warn;

use crate::{
    identity::basic::{
        try_http_client, ConnectionMode, RunningWindow, RuntimeType, Worker, WorkerRuntime,
    },
    labels::flat_labels,
    registry::{event::WorkerSignal, Generation, WorkerRegistry},
    runtime::WindowLabels,
    worker::WorkerLoadResponse,
    workflow::{dp_info_from_labels, http_base_url, DP_WIDTH_LABELS},
};

const MAX_SERVER_INFO_BYTES: usize = 1024 * 1024;

pub(super) async fn after_probe(worker: &dyn Worker, revision: u64, passed: bool) {
    let Some(runtime) = worker.runtime_state() else {
        return;
    };
    if !passed {
        runtime.invalidate_engine_window(revision);
        return;
    }
    let Some(previous) = runtime.window_read_due(revision) else {
        return;
    };
    let timeout = Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
    let error = match tokio::time::timeout(timeout, read(worker, previous)).await {
        Ok(Ok(info)) => {
            if runtime.record_engine_window(revision, info.answer, info.ranks, info.labels) {
                warn!(
                    worker = worker.redacted_url(),
                    "Worker has no running window. Decode requests have room"
                );
            }
            return;
        }
        Ok(Err(error)) => error,
        Err(_) => format!("timed out after {}s", timeout.as_secs()),
    };
    if runtime.retry_engine_window(revision) {
        warn!(
            worker_url = %worker.redacted_url(),
            %error,
            "Could not read the running window, will retry on the next passing probe"
        );
    }
}

/// The monitor splits one poll into rank order. A missing or silent rank
/// leaves the whole answer provisional, even on a worker pinned to one rank.
pub(crate) fn polled_ranks(members: &[(Arc<dyn Worker>, Option<WorkerLoadResponse>)]) -> usize {
    if members.len() < 2 {
        return 0;
    }
    for (rank, (worker, report)) in members.iter().enumerate() {
        let Some([load]) = report.as_ref().map(|r| r.loads.as_slice()) else {
            return 0;
        };
        if worker.dp_rank() != Some(rank)
            || usize::try_from(load.dp_rank) != Ok(rank)
            || load.worker.is_some()
            || load.max_running_requests <= 0
        {
            return 0;
        }
    }
    members.len()
}

fn reported_ranks(report: &WorkerLoadResponse) -> usize {
    report
        .loads
        .len()
        .max(usize::try_from(report.dp_rank_count).unwrap_or(0))
}

pub(crate) fn on_load_report<G: Generation>(
    registry: &WorkerRegistry<G>,
    worker: &Arc<dyn Worker>,
    runtime: &WorkerRuntime,
    report: &WorkerLoadResponse,
    polled: usize,
) {
    let Some(revision) = runtime.awaiting_load_window() else {
        return;
    };
    if !report.ranks_are_dp_ranks() {
        return;
    }
    let Some(worker_id) = registry.get_id_by_url(worker.url()) else {
        return;
    };
    let changed = registry.apply_if_revision(&worker_id, revision, |current| {
        let changed = Arc::ptr_eq(current, worker)
            && runtime.observe_load_window(revision, reported_ranks(report), |ranks, labels| {
                load_window(worker.as_ref(), report, ranks, labels, polled)
            });
        (changed, None)
    });
    if let Some((true, _)) = changed {
        let _ = registry
            .connect_signal_sender()
            .send(WorkerSignal::WindowChanged(worker_id));
    }
}

#[derive(Debug)]
struct ServerWindow {
    answer: Option<RunningWindow>,
    ranks: usize,
    labels: WindowLabels,
}

async fn read(worker: &dyn Worker, previous: WindowLabels) -> Result<ServerWindow, String> {
    let connection = match worker.connection_mode() {
        ConnectionMode::Http => None,
        ConnectionMode::Grpc | ConnectionMode::Zmq => Some(
            worker
                .engine_connection()
                .await
                .map_err(|_| "engine connection failed")?
                .ok_or("no engine connection")?,
        ),
    };
    let labels = if let Some(engine) = connection.as_ref() {
        match engine.server_labels().await {
            Ok(labels) => Some(labels),
            Err(status) if status.code() == Code::Unimplemented => None,
            Err(status) => return Err(format!("GetServerInfo failed with {}", status.code())),
        }
    } else {
        http_labels(worker).await?
    };
    let mut supported = labels.is_some();
    let mut labels = labels.unwrap_or_default();
    if let Some(size) = labels.remove("data_parallel_size") {
        labels.entry("dp_size".to_owned()).or_insert(size);
    }
    // Only multiply the dimensions the engine reported together. A
    // registered width can describe a split of those same schedulers.
    let ranks = dp_info_from_labels(&labels)
        .map_err(|_| "invalid DP width in server info")?
        .map_or(1, |info| info.dp_size)
        .max(worker.dp_size().unwrap_or(1));
    let registered = &worker.metadata().spec.labels;
    for key in DP_WIDTH_LABELS {
        if let Some(value) = registered.get(key) {
            labels.insert(key.to_owned(), value.clone());
        }
    }
    let width = previous.attention_width(&labels, worker.dp_size().unwrap_or(ranks));
    let mut ranks = ranks.max(usize::try_from(width).map_err(|_| "invalid attention width")?);
    let labels = WindowLabels::read(&labels, width)
        .map_err(|key| format!("invalid {key} in server info"))?;
    let mut window = labels.for_worker(worker.dp_rank().is_some());
    let labels = labels.for_loads(previous);
    if ranks > 1 {
        if let RunningWindow::Reported(n) = window {
            window = RunningWindow::Provisional(n);
        }
    }
    if window == RunningWindow::Unreported {
        if let Some(engine) = connection {
            match engine.get_loads().await {
                Ok(report) if report.ranks_are_dp_ranks() => {
                    supported = true;
                    ranks = ranks.max(reported_ranks(&report));
                    window = load_window(worker, &report, ranks, Some(labels), 0)
                        .unwrap_or(RunningWindow::Unreported);
                }
                Ok(_) => {}
                Err(status) if status.code() == Code::Unimplemented => {}
                Err(status) => return Err(format!("GetLoads failed with {}", status.code())),
            }
        }
    }
    Ok(ServerWindow {
        answer: supported.then_some(window),
        ranks,
        labels,
    })
}

fn load_window(
    worker: &dyn Worker,
    report: &WorkerLoadResponse,
    ranks: usize,
    labels: Option<WindowLabels>,
    polled: usize,
) -> Option<RunningWindow> {
    let positive = |value| u32::try_from(value).ok().and_then(NonZeroU32::new);
    let limits = report
        .loads
        .iter()
        .filter_map(|load| positive(load.max_running_requests));
    let complete = labels.is_some()
        && (polled >= ranks
            || (report.lists_every_rank()
                && report.loads.len() >= ranks
                && report.names_dp_ranks(report.loads.len())
                && limits.clone().count() == report.loads.len()));
    let scoped = |count| {
        if complete {
            RunningWindow::Reported(count)
        } else {
            RunningWindow::Provisional(count)
        }
    };
    if let Some(rank) = worker.dp_rank() {
        let load = report
            .loads
            .iter()
            .find(|load| usize::try_from(load.dp_rank) == Ok(rank))?;
        let limit = positive(load.max_running_requests)?;
        let limit = match labels {
            Some(labels) => labels.load_count(limit, true),
            None => {
                // Before server info arrives, the report could be the engine total.
                let width = WindowLabels::EMPTY.attention_width(
                    &worker.metadata().spec.labels,
                    worker.dp_size().unwrap_or(1),
                );
                WindowLabels::rank_limit(limit, width)
            }
        };
        return Some(scoped(limit));
    }
    if worker.metadata().spec.runtime_type == RuntimeType::Trtllm {
        if !complete {
            return None;
        }
        let total = limits.fold(0u32, |sum, n| sum.saturating_add(n.get()));
        return NonZeroU32::new(total).map(RunningWindow::Reported);
    }
    Some(scoped(
        labels
            .unwrap_or(WindowLabels::EMPTY)
            .load_count(limits.min()?, false),
    ))
}

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum WindowLabel {
    Number(u64),
    Text(String),
}

#[serde_as]
#[derive(Deserialize, Serialize)]
struct ServerInfo {
    max_num_seqs: Option<WindowLabel>,
    max_running_requests: Option<WindowLabel>,
    #[serde_as(as = "Option<PickFirst<(_, DisplayFromStr)>>")]
    attn_dp_size: Option<u64>,
    #[serde_as(as = "Option<PickFirst<(_, DisplayFromStr)>>")]
    dp_size: Option<u64>,
    #[serde_as(as = "Option<PickFirst<(_, DisplayFromStr)>>")]
    data_parallel_size: Option<u64>,
    #[serde_as(as = "Option<PickFirst<(_, DisplayFromStr)>>")]
    enable_dp_attention: Option<bool>,
}

async fn http_labels(worker: &dyn Worker) -> Result<Option<HashMap<String, String>>, String> {
    let client = try_http_client(worker)?;
    let base = http_base_url(worker.http_base_url());
    for path in ["server_info", "get_server_info"] {
        let mut request = client.get(format!("{base}/{path}"));
        if let Some(key) = worker.api_key() {
            request = request.bearer_auth(key);
        }
        let mut response = request
            .send()
            .await
            .map_err(|error| error.without_url().to_string())?;
        if response.status() == StatusCode::NOT_FOUND {
            continue;
        }
        if !response.status().is_success() {
            return Err(format!("/{path} returned {}", response.status()));
        }
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| error.without_url().to_string())?
        {
            if chunk.len() > MAX_SERVER_INFO_BYTES - body.len() {
                return Err(format!("/{path} exceeds {MAX_SERVER_INFO_BYTES} bytes"));
            }
            body.extend_from_slice(&chunk);
        }
        let info: ServerInfo =
            serde_json::from_slice(&body).map_err(|_| format!("invalid /{path} response"))?;
        return Ok(Some(flat_labels(&info)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests;
