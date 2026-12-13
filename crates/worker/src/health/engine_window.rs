//! Read the running window independently of model discovery.

use std::{collections::HashMap, num::NonZeroU32, sync::Arc, time::Duration};

use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_with::{serde_as, DisplayFromStr, PickFirst};
use tokio::time::{timeout, Instant};
use tonic::Code;
use tracing::warn;

use crate::{
    identity::basic::{
        try_http_client, ConnectionMode, RunningWindow, RuntimeType, Worker, WorkerRuntime,
    },
    labels::flat_labels,
    registry::{event::WorkerSignal, Generation, WorkerRegistry},
    runtime::{LoadCount, RankCount, WindowLabels},
    value_bounds,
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
    let Some(previous) = runtime.begin_window_read(revision) else {
        return;
    };
    let error = match read(worker, previous).await {
        Ok(ServerWindow {
            failed: None,
            answer,
            load,
            ranks,
            labels,
        }) => {
            if runtime.record_engine_window(revision, answer, load, ranks, labels) {
                warn!(
                    worker = worker.redacted_url(),
                    "Worker has no running window. Decode requests have room"
                );
            }
            return;
        }
        Ok(ServerWindow {
            failed: Some(error),
            ranks,
            labels,
            ..
        }) => {
            runtime.record_window_shape(revision, ranks, labels);
            error
        }
        Err(error) => error,
    };
    if !runtime.retry_engine_window(revision) {
        return;
    }
    if runtime.awaiting_window() {
        warn!(
            worker_url = %worker.redacted_url(),
            %error,
            "Could not read the running window, will retry after a passing probe"
        );
    } else {
        warn!(
            worker_url = %worker.redacted_url(),
            %error,
            "Could not read the engine loads, the latest load report set the running window"
        );
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Report {
    Push,
    Poll,
    Split(usize),
}

/// The monitor splits one poll into rank order. A missing or silent rank
/// leaves the whole answer provisional, even on a worker pinned to one rank.
pub(crate) fn poll_scope(members: &[(Arc<dyn Worker>, Option<WorkerLoadResponse>)]) -> Report {
    if members.len() < 2 {
        return Report::Poll;
    }
    for (rank, (worker, report)) in members.iter().enumerate() {
        let Some([load]) = report.as_ref().map(|r| r.loads.as_slice()) else {
            return Report::Poll;
        };
        if worker.dp_rank() != Some(rank)
            || usize::try_from(load.dp_rank) != Ok(rank)
            || load.worker.is_some()
            || load.max_running_requests <= 0
        {
            return Report::Poll;
        }
    }
    Report::Split(members.len())
}

impl Report {
    fn ranks(self, report: &WorkerLoadResponse) -> RankCount {
        // Pushes count only the ranks heard from. A partial poll can
        // list rank one alone, which still requires at least two ranks.
        let declared = match self {
            Self::Push => 0,
            Self::Poll => usize::try_from(report.dp_rank_count).unwrap_or(0),
            Self::Split(ranks) => ranks,
        };
        let seen = report
            .loads
            .iter()
            .filter_map(|load| usize::try_from(load.dp_rank).ok())
            .max()
            .map_or(0, |rank| rank + 1);
        RankCount::new(declared, seen)
    }
}

pub(crate) fn on_load_report<G: Generation>(
    registry: &WorkerRegistry<G>,
    worker: &Arc<dyn Worker>,
    runtime: &WorkerRuntime,
    report: &WorkerLoadResponse,
    source: Report,
) {
    let Some(revision) = runtime.load_window_revision() else {
        return;
    };
    if !report.ranks_are_dp_ranks() {
        return;
    }
    let Some(worker_id) = registry.get_id_by_url(worker.url()) else {
        return;
    };
    let mut ranks = source.ranks(report);
    ranks.include(RankCount::new(worker.dp_size().unwrap_or(0), 0));
    let changed = registry.apply_if_revision(&worker_id, revision, |current| {
        let changed = Arc::ptr_eq(current, worker)
            && runtime.observe_load_window(revision, ranks, |ranks| {
                load_count(worker.as_ref(), report, ranks, source)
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
    /// The load fallback's reading and the ranks it covered in full.
    load: Option<(LoadCount, Option<usize>)>,
    ranks: RankCount,
    labels: WindowLabels,
    /// The load fallback failed: the read is retried, keeping only the width.
    failed: Option<String>,
}

async fn read(worker: &dyn Worker, previous: WindowLabels) -> Result<ServerWindow, String> {
    let budget = Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
    let started = Instant::now();
    let server_info = async {
        if *worker.connection_mode() == ConnectionMode::Http {
            return Ok((http_labels(worker).await?, None));
        }
        let engine = worker
            .engine_connection()
            .await
            .map_err(|_| "engine connection failed")?
            .ok_or("no engine connection")?;
        let labels = match engine.server_labels().await {
            Ok(labels) => Some(labels),
            Err(status) if status.code() == Code::Unimplemented => None,
            Err(status) => return Err(format!("GetServerInfo failed with {}", status.code())),
        };
        Ok((labels, Some(engine)))
    };
    let (labels, connection) = timeout(budget, server_info)
        .await
        .map_err(|_| format!("timed out after {}s", budget.as_secs()))??;
    let info = server_window(worker, previous, labels)?;
    if info.answer.and_then(RunningWindow::count).is_some() {
        return Ok(info);
    }
    let Some(engine) = connection else {
        return Ok(info);
    };
    let remaining = budget.saturating_sub(started.elapsed());
    let loads = match timeout(remaining, engine.get_loads()).await {
        Ok(result) => result.map_err(|status| status.code()),
        Err(_) => Err(Code::DeadlineExceeded),
    };
    Ok(info.with_loads(worker, loads))
}

fn server_window(
    worker: &dyn Worker,
    previous: WindowLabels,
    labels: Option<HashMap<String, String>>,
) -> Result<ServerWindow, String> {
    let supported = labels.is_some();
    let mut labels = labels.unwrap_or_default();
    if let Some(size) = labels.remove("data_parallel_size") {
        labels.entry("dp_size".to_owned()).or_insert(size);
    }
    // Only multiply the dimensions the engine reported together. A
    // registered width can describe a split of those same schedulers.
    let mut ranks = dp_info_from_labels(&labels)
        .map_err(|_| "invalid DP width in server info")?
        .map_or(0, |info| info.dp_size)
        .max(worker.dp_size().unwrap_or(0));
    let registered = &worker.metadata().spec.labels;
    for key in DP_WIDTH_LABELS {
        if let Some(value) = registered.get(key) {
            labels.insert(key.to_owned(), value.clone());
        }
    }
    let width = previous.attention_width(&labels, worker.dp_size().unwrap_or(ranks));
    if width > 1 {
        ranks = ranks.max(usize::try_from(width).map_err(|_| "invalid attention width")?);
    }
    let labels = WindowLabels::read(&labels, width, None)
        .map_err(|key| format!("invalid {key} in server info"))?;
    let mut window = labels.for_worker(worker.dp_rank().is_some());
    let labels = labels.for_loads(previous);
    if ranks > 1 {
        if let RunningWindow::Reported(n) = window {
            window = RunningWindow::Provisional(n);
        }
    }
    Ok(ServerWindow {
        answer: supported.then_some(window),
        load: None,
        ranks: RankCount::new(ranks, 0),
        labels,
        failed: None,
    })
}

impl ServerWindow {
    fn with_loads(mut self, worker: &dyn Worker, loads: Result<WorkerLoadResponse, Code>) -> Self {
        let mut report = match loads {
            Ok(report) if report.ranks_are_dp_ranks() => report,
            Err(code) if code != Code::Unimplemented => {
                self.failed = Some(format!("GetLoads failed with {code}"));
                return self;
            }
            _ => return self,
        };
        value_bounds::bound_ranks(&mut report.loads, worker.dp_rank(), true);
        self.ranks.include(Report::Poll.ranks(&report));
        let ranks = self.ranks.confirmed();
        let sample = load_count(worker, &report, ranks, Report::Poll);
        self.load = sample.map(|(count, complete)| (count, ranks.filter(|_| complete)));
        self.answer = Some(
            sample.map_or(RunningWindow::Unreported, |(count, complete)| {
                count.window(Some(self.labels), complete)
            }),
        );
        self
    }
}

fn load_count(
    worker: &dyn Worker,
    report: &WorkerLoadResponse,
    ranks: Option<usize>,
    source: Report,
) -> Option<(LoadCount, bool)> {
    let positive = |value| u32::try_from(value).ok().and_then(NonZeroU32::new);
    let limits = report
        .loads
        .iter()
        .filter_map(|load| positive(load.max_running_requests));
    let complete = ranks.is_some_and(|ranks| {
        matches!(source, Report::Split(n) if n == ranks)
            || (report.lists_every_rank()
                && report.loads.len() == ranks
                && report.names_dp_ranks(ranks)
                && limits.clone().count() == ranks)
    });
    let count = if let Some(rank) = worker.dp_rank() {
        let load = report
            .loads
            .iter()
            .find(|load| usize::try_from(load.dp_rank) == Ok(rank))?;
        let count = positive(load.max_running_requests)?;
        let width = WindowLabels::EMPTY.attention_width(
            &worker.metadata().spec.labels,
            worker.dp_size().unwrap_or(1),
        );
        LoadCount::Rank { count, width }
    } else if worker.metadata().spec.runtime_type == RuntimeType::Trtllm {
        if !complete {
            return None;
        }
        let total = limits.fold(0u32, |sum, n| sum.saturating_add(n.get()));
        LoadCount::Total(NonZeroU32::new(total)?)
    } else {
        LoadCount::Minimum(limits.min()?)
    };
    Some((count, complete))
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
