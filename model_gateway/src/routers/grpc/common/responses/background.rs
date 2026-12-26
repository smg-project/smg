//! Gateways share one record per response id in the same store, even with `store: false`; the store
//! refuses conditional writes once any gateway closes the record.

use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    panic::AssertUnwindSafe,
    sync::Arc,
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    http::StatusCode,
    response::Response,
};
use futures::{future::BoxFuture, FutureExt};
use openai_protocol::responses::{ResponseStatus, ResponsesRequest, ResponsesResponse};
use parking_lot::Mutex;
use serde_json::{json, Value};
use smg_data_connector::{
    current_request_context, with_request_context, ConditionalStore,
    RequestContext as StorageRequestContext, ResponseId, ResponseStorage, ResponseStorageError,
    StorageFailure, StoredResponse, TERMINAL_RESPONSE_STATUSES,
};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use super::ResponsesContext;
use crate::routers::{
    common::{
        json_response,
        persistence_utils::{self, build_stored_response, extract_input_items},
        sse::{sse_channel, SseSender},
    },
    error,
    grpc::utils::isolation::panic_message,
};

async fn under_context<F: Future>(
    request_context: Option<StorageRequestContext>,
    fut: F,
) -> F::Output {
    match request_context {
        Some(ctx) => with_request_context(ctx, fut).await,
        None => fut.await,
    }
}

const CANCEL_SETTLE: Duration = Duration::from_secs(5);

pub(crate) const STATUS_WATCH: Duration = Duration::from_secs(2);

/// On storage errors, retry for this many watch intervals (60 s by default) so a brief outage
/// doesn't strand a response in `in_progress` while the gateway still holds the result.
const TERMINAL_WRITE_RETRIES: u32 = 30;

pub(crate) fn terminal_write_window(watch: Duration) -> Duration {
    watch.saturating_mul(TERMINAL_WRITE_RETRIES)
}

/// Match the public API's roughly ten-minute polling window after a `store: false` response ends.
pub(crate) const UNSTORED_RETENTION: Duration = Duration::from_secs(10 * 60);

/// The gateway and the store's conditional writes must agree on which statuses close a record.
pub(crate) fn is_terminal(status: &str) -> bool {
    TERMINAL_RESPONSE_STATUSES.contains(&status)
}

fn is_result(status: &str) -> bool {
    persistence_utils::is_result_status(status)
}

fn output_ids(raw: &Value) -> impl Iterator<Item = &str> {
    let items = raw["output"].as_array().into_iter().flatten();
    items.filter_map(|i| i["id"].as_str().filter(|id| !id.is_empty()))
}

/// Only the work itself writes `completed`, `incomplete`, or `failed` with output item ids;
/// an external close rewrites the open record, whose `output` is empty.
fn is_own_terminal(raw: &Value) -> bool {
    let status = raw["status"].as_str().unwrap_or("");
    is_result(status) || (status == "failed" && output_ids(raw).next().is_some())
}

fn is_own_commit(stored: &Value, raw: &Value) -> bool {
    stored["store"] == false
        && stored["status"] == raw["status"]
        && output_ids(stored).eq(output_ids(raw))
        && (is_own_terminal(raw) || (raw["error"].is_object() && stored["error"] == raw["error"]))
}

pub(crate) struct BackgroundResponses {
    running: Mutex<HashMap<String, Entry>>,
    max_in_flight: usize,
}

struct Entry {
    cancel: CancellationToken,
    finished: watch::Receiver<bool>,
}

impl BackgroundResponses {
    /// A limit of zero runs even `background: true` requests in the foreground.
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            running: Mutex::new(HashMap::new()),
            max_in_flight,
        }
    }

    pub fn enabled(&self) -> bool {
        self.max_in_flight > 0
    }

    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    pub fn in_flight(&self) -> usize {
        self.running.lock().len()
    }

    /// Returns `None` at capacity. Hold the slot until the task ends.
    pub fn admit(self: &Arc<Self>, id: &str) -> Option<BackgroundSlot> {
        let cancel = CancellationToken::new();
        let (finished_tx, finished) = watch::channel(false);
        {
            let mut running = self.running.lock();
            if running.len() >= self.max_in_flight {
                return None;
            }
            running.insert(
                id.to_string(),
                Entry {
                    cancel: cancel.clone(),
                    finished,
                },
            );
        }
        Some(BackgroundSlot {
            registry: Arc::clone(self),
            id: id.to_string(),
            cancel,
            finished: finished_tx,
        })
    }

    /// Returns `None` if no task runs here under `id`. The receiver turns `true` when the slot
    /// drops, after registry removal. Check the store for the outcome of the terminal write.
    pub fn cancel(&self, id: &str) -> Option<watch::Receiver<bool>> {
        let running = self.running.lock();
        let entry = running.get(id)?;
        entry.cancel.cancel();
        Some(entry.finished.clone())
    }
}

pub(crate) struct BackgroundSlot {
    registry: Arc<BackgroundResponses>,
    id: String,
    cancel: CancellationToken,
    finished: watch::Sender<bool>,
}

impl BackgroundSlot {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
    }
}

impl Drop for BackgroundSlot {
    fn drop(&mut self) {
        self.registry.running.lock().remove(&self.id);
        self.finished.send_replace(true);
    }
}

pub(crate) fn limit_reached(max_in_flight: usize) -> Response {
    error::too_many_requests(
        "background_responses_limit_reached",
        format!(
            "This gateway already runs its maximum of {max_in_flight} background responses; retry later or run the request without 'background'."
        ),
    )
}

pub(crate) fn queued_response(id: &str, request: &ResponsesRequest) -> ResponsesResponse {
    ResponsesResponse::builder(id, &request.model)
        .copy_from_request(request)
        .created_at(chrono::Utc::now().timestamp())
        .status(ResponseStatus::Queued)
        .background(true)
        .build()
}

pub(crate) async fn store_record(
    storage: &Arc<dyn ResponseStorage>,
    response: &ResponsesResponse,
    request: &ResponsesRequest,
    tenant: Option<&str>,
    request_context: Option<StorageRequestContext>,
) -> Result<(), ResponseStorageError> {
    let mut raw = serde_json::to_value(response)?;
    super::utils::exact_sampling_numbers(&mut raw, response);
    let mut stored = build_stored_response(raw, request);
    stored.input = Value::Array(
        extract_input_items(&request.input).map_err(ResponseStorageError::StorageError)?,
    );
    stored.tenant = tenant.map(str::to_string);
    let store = async { storage.store_response(stored).await.map(|_| ()) };
    under_context(request_context, store).await
}

pub(crate) fn with_status(mut raw: Value, status: &str, error: Option<Value>) -> Value {
    let terminal = is_terminal(status);
    if let Some(object) = raw.as_object_mut() {
        object.insert("status".into(), json!(status));
        if terminal && object.get("completed_at").is_none_or(Value::is_null) {
            object.insert("completed_at".into(), json!(chrono::Utc::now().timestamp()));
        }
        if let Some(error) = error {
            object.insert("error".into(), error);
        }
    }
    raw
}

#[derive(Debug)]
pub(crate) enum Transition {
    Moved(Value),
    Terminal(Value),
    Missing,
}

async fn set_stored_status(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    error: Option<Value>,
    request_context: Option<StorageRequestContext>,
) -> Result<Transition, ResponseStorageError> {
    transition(storage, id, request_context, |raw| {
        with_status(raw, status, error)
    })
    .await
}

pub(crate) async fn finish_unstored(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    mut raw: Value,
    request_context: Option<StorageRequestContext>,
) {
    raw["store"] = json!(false);
    let status = raw["status"].as_str().unwrap_or("");
    let mut wrote_at = None;
    let write = |_| {
        wrote_at.get_or_insert_with(tokio::time::Instant::now);
        raw.clone()
    };
    let ctx = request_context.clone();
    // The run's close still follows this write, so only a timeout or an outage is retried here.
    let transient = |e: &ResponseStorageError| e.is_unavailable();
    match retry_transition(storage, id, status, ctx, STATUS_WATCH, transient, write).await {
        Ok(Transition::Moved(_)) => debug!(
            response_id = %id,
            "Unstored background response finished; its record is kept for the polling window"
        ),
        Ok(Transition::Terminal(stored)) if wrote_at.is_some() && is_own_commit(&stored, &raw) => {
            let left =
                UNSTORED_RETENTION.saturating_sub(wrote_at.map_or(Duration::ZERO, |t| t.elapsed()));
            retire_unstored(storage, request_context, id, &stored, left);
            debug!(response_id = %id, "Unstored background response committed earlier");
        }
        Ok(Transition::Terminal(stored)) => debug!(
            response_id = %id,
            stored = stored["status"].as_str().unwrap_or(""),
            "Background response record had already been closed; the result is not stored"
        ),
        Ok(Transition::Missing) => {
            warn!(response_id = %id, "No record under the background response id to finish");
        }
        Err(e) => warn!(
            response_id = %id,
            error = %e,
            "Failed to store the terminal object of the background response"
        ),
    }
}

/// A single conditional write prevents a late update if any gateway closed the record after the
/// read.
async fn transition(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    request_context: Option<StorageRequestContext>,
    next: impl FnOnce(Value) -> Value,
) -> Result<Transition, ResponseStorageError> {
    let update = async {
        let response_id = ResponseId::from(id);
        let Some(stored) = storage.get_response(&response_id).await? else {
            return Ok(Transition::Missing);
        };
        if is_terminal(stored.raw_response["status"].as_str().unwrap_or("")) {
            return Ok(Transition::Terminal(stored.raw_response));
        }
        let raw = next(stored.raw_response);
        match storage
            .update_response_object_if_open(&response_id, raw.clone())
            .await?
        {
            ConditionalStore::Stored => Ok(Transition::Moved(raw)),
            ConditionalStore::Closed(current) => Ok(Transition::Terminal(current.raw_response)),
            ConditionalStore::Missing => Ok(Transition::Missing),
        }
    };
    let transition: Result<Transition, ResponseStorageError> =
        under_context(request_context.clone(), update).await;
    let transition = transition?;
    if let Transition::Moved(raw) = &transition {
        retire_unstored(storage, request_context, id, raw, UNSTORED_RETENTION);
    }
    Ok(transition)
}

type RetireKey = (usize, String);

#[derive(Clone)]
struct RetirePlan {
    retire_at: tokio::time::Instant,
    context: Option<StorageRequestContext>,
}

/// Active timers by `(store handle address, id)`; `Retiring` keeps the `Arc` until `Drop`.
static RETIRING: Mutex<BTreeMap<RetireKey, watch::Sender<RetirePlan>>> =
    Mutex::new(BTreeMap::new());

struct Retiring {
    storage: Arc<dyn ResponseStorage>,
    key: RetireKey,
}

impl Retiring {
    fn claim(
        storage: &Arc<dyn ResponseStorage>,
        id: &str,
        retire_at: tokio::time::Instant,
        context: Option<StorageRequestContext>,
    ) -> Option<(Self, watch::Receiver<RetirePlan>)> {
        let key = (Arc::as_ptr(storage).addr(), id.to_string());
        let mut map = RETIRING.lock();
        if let Some(tx) = map.get(&key) {
            tx.send_if_modified(|plan| {
                let mut changed = false;
                if retire_at < plan.retire_at {
                    plan.retire_at = retire_at;
                    changed = true;
                }
                if is_more_complete_context(plan.context.as_ref(), context.as_ref()) {
                    plan.context.clone_from(&context);
                    changed = true;
                }
                changed
            });
            return None;
        }
        let (tx, rx) = watch::channel(RetirePlan { retire_at, context });
        map.insert(key.clone(), tx);
        Some((
            Self {
                storage: Arc::clone(storage),
                key,
            },
            rx,
        ))
    }
}

impl Drop for Retiring {
    fn drop(&mut self) {
        RETIRING.lock().remove(&self.key);
    }
}

fn is_more_complete_context(
    current: Option<&StorageRequestContext>,
    candidate: Option<&StorageRequestContext>,
) -> bool {
    let Some(candidate) = candidate.filter(|c| !c.data().is_empty()) else {
        return false;
    };
    let Some(current) = current.filter(|c| !c.data().is_empty()) else {
        return true;
    };
    candidate.data().len() > current.data().len()
        && current
            .data()
            .iter()
            .all(|(k, v)| candidate.data().get(k) == Some(v))
}

/// What remains of the polling window by `completed_at`: whole seconds on the closing gateway's
/// wall clock. The extra second covers truncation, not skew between gateways' clocks.
fn window_left(raw: &Value) -> Duration {
    let Some(closed_at) = raw["completed_at"].as_i64() else {
        return UNSTORED_RETENTION;
    };
    let elapsed = chrono::Utc::now()
        .timestamp()
        .saturating_sub(closed_at.saturating_add(1));
    UNSTORED_RETENTION.saturating_sub(Duration::from_secs(u64::try_from(elapsed).unwrap_or(0)))
}

fn retire_observed(
    storage: &Arc<dyn ResponseStorage>,
    ctx: Option<StorageRequestContext>,
    id: &str,
    raw: &Value,
) {
    retire_unstored(storage, ctx, id, raw, window_left(raw));
}

/// If the gateway exits during the polling window, cleanup depends on the store's deadline
/// or [`sweep_unstored`].
#[expect(
    clippy::disallowed_methods,
    reason = "the record of an unstored background response outlives its request by the polling window; the task holds only the storage handle"
)]
fn retire_unstored(
    storage: &Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    id: &str,
    raw: &Value,
    after: Duration,
) {
    if raw["store"].as_bool().unwrap_or(true) || !is_terminal(raw["status"].as_str().unwrap_or(""))
    {
        return;
    }
    let retire_at = tokio::time::Instant::now() + after;
    let request_context = request_context.or_else(current_request_context);
    let Some((retiring, mut plan_rx)) = Retiring::claim(storage, id, retire_at, request_context)
    else {
        return;
    };
    tokio::spawn(async move {
        let (storage, id) = (&retiring.storage, &retiring.key.1);
        let mut retire_at = plan_rx.borrow_and_update().retire_at;
        let mut expiry_set_at: Option<tokio::time::Instant> = None;
        let mut last_expire_returned = true;
        loop {
            if expiry_set_at.is_none_or(|set_at| retire_at < set_at) {
                let (at, returned) = expire_with_retry(storage, id, &mut plan_rx).await;
                retire_at = at;
                last_expire_returned = returned;
                expiry_set_at = Some(retire_at);
            }
            tokio::select! {
                biased;
                changed = plan_rx.wait_for(|p| p.retire_at < retire_at) => {
                    if let Ok(plan) = changed {
                        retire_at = plan.retire_at;
                        continue;
                    }
                    break;
                }
                () = tokio::time::sleep_until(retire_at) => break,
            }
        }
        let delete = delete_with_retry(storage, id, &plan_rx);
        if last_expire_returned {
            delete.await;
        } else {
            let expire_overdue = expire_overdue_once(storage, id, &plan_rx);
            tokio::join!(delete, expire_overdue);
        }
    });
}

/// Returns the deadline worked to and whether the last expire call returned before it (`false`
/// when overdue before a call ran or `timeout_at` cut the call off at `retire_at`).
async fn expire_with_retry(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    plan_rx: &mut watch::Receiver<RetirePlan>,
) -> (tokio::time::Instant, bool) {
    let (mut backoff, mut attempts) = (STATUS_WATCH, 0u32);
    loop {
        let plan = plan_rx.borrow_and_update().clone();
        let retire_at = plan.retire_at;
        let now = tokio::time::Instant::now();
        if now >= retire_at {
            return (retire_at, false);
        }
        let left = retire_at.saturating_duration_since(now);
        let expire = async { storage.expire_response(&ResponseId::from(id), left).await };
        let outcome = tokio::select! {
            biased;
            changed = plan_rx.wait_for(|p| p.retire_at < retire_at) => {
                if changed.is_ok() {
                    continue;
                }
                return (retire_at, false);
            }
            outcome = tokio::time::timeout_at(
                retire_at,
                under_context(plan.context, expire),
            ) => outcome,
        };
        match outcome {
            Ok(Ok(())) => {
                if attempts > 0 {
                    debug!(response_id = %id, attempts, "Set the store's deadline on the unstored background response record after retry");
                }
                return (retire_at, true);
            }
            Ok(Err(e))
                if e.is_unavailable() && tokio::time::Instant::now() + backoff < retire_at =>
            {
                if attempts == 0 {
                    warn!(response_id = %id, error = %e, "Failed to set the store's deadline on the unstored background response record; retrying");
                } else {
                    debug!(response_id = %id, attempts, error = %e, "Store deadline retry still failing");
                }
                attempts += 1;
                tokio::select! {
                    biased;
                    changed = plan_rx.wait_for(|p| p.retire_at < retire_at) => {
                        if changed.is_err() {
                            return (retire_at, true);
                        }
                    }
                    () = tokio::time::sleep(backoff) => {
                        backoff = backoff.saturating_mul(2).min(Duration::from_secs(60));
                    }
                }
            }
            Ok(Err(e)) => {
                warn!(response_id = %id, error = %e, "Failed to set the store's deadline on the unstored background response record; only this gateway's timer retires it");
                return (retire_at, true);
            }
            Err(_) => {
                warn!(response_id = %id, "Store deadline call reached retirement deadline; proceeding to delete");
                return (retire_at, false);
            }
        }
    }
}

async fn expire_overdue_once(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    plan_rx: &watch::Receiver<RetirePlan>,
) {
    let bound = terminal_write_window(STATUS_WATCH);
    let ctx = plan_rx.borrow().context.clone();
    let call = async {
        storage
            .expire_response(&ResponseId::from(id), Duration::ZERO)
            .await
    };
    match tokio::time::timeout(bound, under_context(ctx, call)).await {
        Ok(Ok(())) => debug!(response_id = %id, "Set zero-TTL deadline on overdue unstored record"),
        Ok(Err(e)) => {
            warn!(response_id = %id, error = %e, "Failed to set zero-TTL deadline on overdue unstored record");
        }
        Err(_) => {
            warn!(response_id = %id, "Zero-TTL deadline call timed out on overdue unstored record");
        }
    }
}

async fn delete_with_retry(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    plan_rx: &watch::Receiver<RetirePlan>,
) {
    let delete_until = tokio::time::Instant::now() + terminal_write_window(STATUS_WATCH);
    let (mut backoff, mut attempts) = (STATUS_WATCH, 0u32);
    loop {
        let ctx = plan_rx.borrow().context.clone();
        let delete = async { storage.delete_response(&ResponseId::from(id)).await };
        match under_context(ctx, delete).await {
            Ok(()) => {
                debug!(response_id = %id, attempts, "Unstored background response record retired after its polling window");
                return;
            }
            Err(e)
                if e.is_unavailable() && tokio::time::Instant::now() + backoff < delete_until =>
            {
                if attempts == 0 {
                    warn!(response_id = %id, error = %e, "Failed to retire the unstored background response record; retrying");
                } else {
                    debug!(response_id = %id, attempts, error = %e, "Retire delete still failing");
                }
                attempts += 1;
                tokio::time::sleep(backoff).await;
                backoff = backoff.saturating_mul(2).min(Duration::from_secs(60));
            }
            Err(e) => {
                warn!(response_id = %id, error = %e, "Failed to retire the unstored background response record");
                return;
            }
        }
    }
}

/// Remove expired `store: false` records a gateway may have left behind when it stopped.
/// Return the count, or zero on error or if the store can't query the response object.
async fn sweep_unstored(storage: &Arc<dyn ResponseStorage>) -> usize {
    let window =
        chrono::Duration::seconds(i64::try_from(UNSTORED_RETENTION.as_secs()).unwrap_or(i64::MAX));
    match storage
        .delete_unstored_older_than(chrono::Utc::now() - window)
        .await
    {
        Ok(0) => 0,
        Ok(deleted) => {
            info!(
                deleted,
                "Retired the unstored background response records left past their polling window"
            );
            deleted
        }
        Err(e) => {
            warn!(error = %e, "Failed to sweep the unstored background response records");
            0
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "a periodic sweep over the store for the gateway's lifetime; nothing waits on it at shutdown"
)]
pub(crate) fn spawn_unstored_sweeper(
    storage: Arc<dyn ResponseStorage>,
    repeat: bool,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            sweep_unstored(&storage).await;
            if !repeat {
                return;
            }
            tokio::time::sleep(UNSTORED_RETENTION).await;
        }
    })
}

async fn transition_retrying(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    request_context: Option<StorageRequestContext>,
    every: Duration,
    retry: fn(&ResponseStorageError) -> bool,
    next: impl FnMut(Value) -> Value,
) -> Result<Transition, ResponseStorageError> {
    let ctx = request_context.clone();
    let outcome = retry_transition(storage, id, status, ctx, every, retry, next).await;
    if let Ok(Transition::Terminal(raw)) = &outcome {
        retire_observed(storage, request_context, id, raw);
    }
    outcome
}

async fn retry_transition(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    request_context: Option<StorageRequestContext>,
    every: Duration,
    retry: fn(&ResponseStorageError) -> bool,
    mut next: impl FnMut(Value) -> Value,
) -> Result<Transition, ResponseStorageError> {
    let deadline = tokio::time::Instant::now() + terminal_write_window(every);
    let mut attempts = 0u32;
    loop {
        match transition(storage, id, request_context.clone(), &mut next).await {
            Ok(transition) => return Ok(transition),
            Err(e) if retry(&e) && tokio::time::Instant::now() < deadline => {
                if attempts == 0 {
                    warn!(
                        response_id = %id,
                        status,
                        error = %e,
                        "Failed to write the background response record; retrying while the store is unreachable"
                    );
                } else {
                    debug!(response_id = %id, status, attempts, error = %e, "The terminal write still fails");
                }
                attempts += 1;
                tokio::time::sleep(every).await;
            }
            Err(e) => return Err(e),
        }
    }
}

async fn close(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    error: Option<Value>,
    request_context: Option<StorageRequestContext>,
) -> Result<Transition, ResponseStorageError> {
    let ctx = request_context.clone();
    let outcome = set_stored_status(storage, id, status, error, ctx).await;
    match &outcome {
        Ok(Transition::Moved(_)) => {}
        Ok(Transition::Terminal(raw)) => {
            retire_observed(storage, request_context, id, raw);
            debug!(
                response_id = %id,
                status,
                stored = raw["status"].as_str().unwrap_or(""),
                "Background response record had already been closed"
            );
        }
        Ok(Transition::Missing) => {
            warn!(response_id = %id, status, "No record to close under the background response id");
        }
        Err(e) => warn!(
            response_id = %id,
            status,
            error = %e,
            "Failed to close the background response record"
        ),
    }
    outcome
}

async fn close_retrying(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    error: Option<Value>,
    request_context: Option<StorageRequestContext>,
    every: Duration,
) {
    let write = |raw| with_status(raw, status, error.clone());
    match transition_retrying(storage, id, status, request_context, every, |_| true, write).await {
        Ok(Transition::Moved(_)) => {}
        Ok(Transition::Terminal(raw)) => debug!(
            response_id = %id,
            status,
            stored = raw["status"].as_str().unwrap_or(""),
            "Background response record had already been closed"
        ),
        Ok(Transition::Missing) => {
            warn!(response_id = %id, status, "No record to close under the background response id");
        }
        Err(e) => warn!(
            response_id = %id,
            status,
            error = %e,
            "Failed to close the background response record; the store stayed unreachable for the whole retry window"
        ),
    }
}

fn non_empty_error_code(response: &Response) -> Option<String> {
    let code = error::extract_error_code_from_response(response);
    (!code.is_empty()).then(|| code.to_string())
}

pub(crate) async fn error_object(response: Response) -> Value {
    let status = response.status();
    let ext_code = non_empty_error_code(&response);
    let body = to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap_or_default();
    error_object_from(status, ext_code.as_deref(), &body)
}

fn error_object_from(status: StatusCode, ext_code: Option<&str>, body: &[u8]) -> Value {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let error = &parsed["error"];
    let code = ext_code
        .or_else(|| error["code"].as_str().filter(|s| !s.is_empty()))
        .map(str::to_string)
        .unwrap_or_else(|| {
            if status.is_client_error() {
                "invalid_request_error".to_string()
            } else {
                "server_error".to_string()
            }
        });
    let message = error["message"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| format!("The response failed with HTTP {status}"));
    json!({ "code": code, "message": message })
}

pub(crate) async fn split_error(response: Response) -> (Value, Response) {
    let ext_code = non_empty_error_code(&response);
    let (parts, body) = response.into_parts();
    let bytes = to_bytes(body, 1 << 20).await.unwrap_or_default();
    let error = error_object_from(parts.status, ext_code.as_deref(), &bytes);
    (error, Response::from_parts(parts, Body::from(bytes)))
}

pub(crate) async fn close_before_stream(
    storage: &Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    id: &str,
    response: Response,
) -> Response {
    if response.status().is_success() {
        return response;
    }
    let (error, response) = split_error(response).await;
    info!(response_id = %id, status = %response.status(), "Background stream failed before it opened");
    if close(
        storage,
        id,
        "failed",
        Some(error.clone()),
        request_context.clone(),
    )
    .await
    .is_err()
    {
        // No run follows to close the record. Retry separately so the client needn't wait.
        let storage = storage.clone();
        let id = id.to_string();
        #[expect(
            clippy::disallowed_methods,
            reason = "the error answer must not wait for the store; the task ends with the close, within the terminal write window"
        )]
        let _closing = tokio::spawn(async move {
            close_retrying(
                &storage,
                &id,
                "failed",
                Some(error),
                request_context,
                STATUS_WATCH,
            )
            .await;
        });
    }
    response
}

pub(crate) type BackgroundWork = Box<
    dyn for<'a> FnOnce(
            &'a ResponsesContext,
            Arc<ResponsesRequest>,
        ) -> BoxFuture<'a, Result<ResponsesResponse, Response>>
        + Send,
>;

#[expect(
    clippy::disallowed_methods,
    reason = "a background response outlives its request by design; the registry bounds how many run and the slot is released when the task ends"
)]
pub(crate) fn spawn(
    ctx: ResponsesContext,
    slot: BackgroundSlot,
    request: Arc<ResponsesRequest>,
    work: BackgroundWork,
) {
    tokio::spawn(async move {
        let storage = ctx.response_storage.clone();
        let request_context = ctx.request_context.clone();
        drive(storage, request_context, slot, async {
            match work(&ctx, request).await {
                Ok(_) => Ok(()),
                Err(response) => Err(error_object(response).await),
            }
        })
        .await;
    });
}

/// The work handles its own persistence and returns `Err(error)` on failure before storage.
pub(crate) async fn drive<F>(
    storage: Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    slot: BackgroundSlot,
    work: F,
) where
    F: Future<Output = Result<(), Value>>,
{
    drive_watching(storage, request_context, slot, work, STATUS_WATCH).await;
}

async fn drive_watching<F>(
    storage: Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    slot: BackgroundSlot,
    work: F,
    watch: Duration,
) where
    F: Future<Output = Result<(), Value>>,
{
    let id = slot.id().to_string();
    let token = slot.cancel_token();
    // The watch can learn the record exists even if this write fails. If the record never
    // appears (no history backend or deletion before startup), let work run without recreating it.
    let record_seen = match set_stored_status(
        &storage,
        &id,
        "in_progress",
        None,
        request_context.clone(),
    )
    .await
    {
        Ok(Transition::Moved(_)) => true,
        Ok(Transition::Terminal(raw)) => {
            info!(
                response_id = %id,
                status = raw["status"].as_str().unwrap_or(""),
                "Background response was closed before its work started"
            );
            retire_observed(&storage, request_context, &id, &raw);
            drop(slot);
            return;
        }
        Ok(Transition::Missing) => {
            warn!(response_id = %id, "No record stored under the background response id; its work runs and its result is not stored");
            false
        }
        Err(e) => {
            warn!(response_id = %id, error = %e, "Failed to mark the background response in progress");
            false
        }
    };
    let closed_elsewhere =
        watch_stored_status(&storage, &id, request_context.clone(), watch, record_seen);
    let work = AssertUnwindSafe(work).catch_unwind();
    tokio::select! {
        biased;
        () = token.cancelled() => {
            info!(response_id = %id, "Background response cancelled");
            close_retrying(&storage, &id, "cancelled", None, request_context, watch).await;
        }
        (status, own_terminal) = closed_elsewhere => {
            if own_terminal {
                warn!(response_id = %id, status = %status, "Background response stored its result but its work did not end within the terminal write window; the work is dropped");
            } else {
                info!(response_id = %id, status = %status, "Background response was closed elsewhere; its work is dropped");
            }
        }
        outcome = work => match outcome {
            Ok(Ok(())) => {
                // Even successful work can leave the record open if persistence failed.
                let error = json!({
                    "code": "server_error",
                    "message": "The response ended without a stored result",
                });
                let write = |raw| with_status(raw, "failed", Some(error.clone()));
                match transition_retrying(&storage, &id, "failed", request_context, watch, |_| true, write)
                    .await
                {
                    Ok(Transition::Terminal(_)) => debug!(response_id = %id, "Background response finished"),
                    Ok(Transition::Moved(_)) => {
                        warn!(response_id = %id, "Background response ended without a stored result; marked failed");
                    }
                    Ok(Transition::Missing) => {
                        info!(response_id = %id, "Background response ended with no record under its id (deleted while it ran); its result is not stored");
                    }
                    Err(e) => warn!(
                        response_id = %id,
                        error = %e,
                        "Failed to read the background response record back; the store stayed unreachable for the whole retry window"
                    ),
                }
            }
            Ok(Err(error)) => {
                info!(response_id = %id, error = %error, "Background response failed");
                close_retrying(&storage, &id, "failed", Some(error), request_context, watch).await;
            }
            Err(panic) => {
                let message = panic_message(panic.as_ref());
                warn!(response_id = %id, panic = %message, "Background response task panicked");
                let error = json!({
                    "code": "server_error",
                    "message": format!("The response's task panicked: {message}"),
                });
                close_retrying(&storage, &id, "failed", Some(error), request_context, watch).await;
            }
        },
    }
    drop(slot);
}

pub(crate) const DELETED: &str = "deleted";

/// Linking conversation items takes at least two more store round trips, so return a result status
/// only after [`terminal_write_window`] has elapsed since the first read of a result.
async fn watch_stored_status(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    request_context: Option<StorageRequestContext>,
    every: Duration,
    mut record_seen: bool,
) -> (String, bool) {
    let mut result_read_at: Option<tokio::time::Instant> = None;
    loop {
        tokio::time::sleep(every).await;
        let read = async { storage.get_response(&ResponseId::from(id)).await };
        let stored = under_context(request_context.clone(), read).await;
        match stored {
            Ok(Some(stored)) => {
                record_seen = true;
                let status = stored.raw_response["status"].as_str().unwrap_or("");
                if is_terminal(status) {
                    let raw = &stored.raw_response;
                    retire_observed(storage, request_context.clone(), id, raw);
                    if !is_own_terminal(raw) {
                        return (status.to_string(), false);
                    }
                    let read_at = *result_read_at.get_or_insert_with(tokio::time::Instant::now);
                    if read_at.elapsed() >= terminal_write_window(every) {
                        return (status.to_string(), true);
                    }
                }
            }
            Ok(None) if record_seen => {
                return (DELETED.to_string(), false);
            }
            Ok(None) => {
                debug!(response_id = %id, "Background response record not found while its work runs");
            }
            Err(e) => {
                debug!(response_id = %id, error = %e, "Failed to read the background response record");
            }
        }
    }
}

pub(crate) struct BackgroundStream {
    slot: BackgroundSlot,
}

impl BackgroundStream {
    pub fn new(slot: BackgroundSlot) -> Self {
        Self { slot }
    }

    pub fn id(&self) -> &str {
        self.slot.id()
    }

    /// A sender that relays events to `client` and keeps draining them after the client leaves, so
    /// the work can finish and store its result.
    #[expect(
        clippy::disallowed_methods,
        reason = "the relay lives exactly as long as the stream's task holds its sender"
    )]
    pub fn detach(client: SseSender) -> SseSender {
        let (tx, mut rx) = sse_channel();
        tokio::spawn(async move {
            let mut client = Some(client);
            while let Some(event) = rx.recv().await {
                if let Some(sender) = client.as_ref() {
                    if sender.send(event).await.is_err() {
                        client = None;
                    }
                }
            }
        });
        tx
    }

    /// Box `work` once before creating the task so each stage of the future doesn't reserve space
    /// for the entire work value.
    pub fn run<F>(
        self,
        storage: Arc<dyn ResponseStorage>,
        request_context: Option<StorageRequestContext>,
        work: F,
    ) -> impl Future<Output = ()>
    where
        F: Future<Output = Result<(), Value>>,
    {
        drive(storage, request_context, self.slot, Box::pin(work))
    }
}

pub(crate) async fn cancel(
    ctx: &ResponsesContext,
    tenant: Option<&str>,
    response_id: &str,
) -> Response {
    let request_context = ctx.request_context.clone().or_else(current_request_context);
    cancel_with(
        &ctx.background,
        &ctx.response_storage,
        request_context,
        tenant,
        response_id,
    )
    .await
}

async fn cancel_with(
    registry: &BackgroundResponses,
    storage: &Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    tenant: Option<&str>,
    response_id: &str,
) -> Response {
    // Check visibility before touching the registry.
    match visible_record(storage, request_context.clone(), tenant, response_id).await {
        Ok(Some(stored)) => {
            retire_observed(
                storage,
                request_context.clone(),
                response_id,
                &stored.raw_response,
            );
        }
        Ok(None) => return response_not_found(response_id),
        Err(response) => return response,
    }

    if let Some(mut finished) = registry.cancel(response_id) {
        let settled = tokio::time::timeout(CANCEL_SETTLE, async {
            while !*finished.borrow_and_update() {
                if finished.changed().await.is_err() {
                    break;
                }
            }
        })
        .await;
        if settled.is_err() {
            warn!(
                response_id,
                "Background response did not settle after its cancel; answering from the store"
            );
        }
    }

    let stored = match visible_record(storage, request_context.clone(), tenant, response_id).await {
        Ok(Some(stored)) => stored,
        Ok(None) => return response_not_found(response_id),
        Err(response) => return response,
    };
    let raw = stored.raw_response;
    let background = raw["background"].as_bool().unwrap_or(false);
    let ctx = request_context.clone();
    match raw["status"].as_str().unwrap_or("unknown") {
        "queued" | "in_progress" if background => {
            match set_stored_status(storage, response_id, "cancelled", None, ctx).await {
                Ok(Transition::Moved(raw)) => {
                    info!(
                        response_id,
                        "Background response closed as cancelled; no task runs it on this gateway"
                    );
                    json_response(&raw)
                }
                Ok(Transition::Terminal(raw)) => {
                    retire_observed(storage, request_context, response_id, &raw);
                    answer_for_closed(raw)
                }
                Ok(Transition::Missing) => error::not_found(
                    "response_not_found",
                    format!("Response with id '{response_id}' not found"),
                ),
                Err(e) => error::storage_failure(
                    "cancel_response_failed",
                    "Failed to cancel response",
                    &e,
                ),
            }
        }
        _ => {
            retire_observed(storage, request_context, response_id, &raw);
            answer_for_closed(raw)
        }
    }
}

async fn visible_record(
    storage: &Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    tenant: Option<&str>,
    id: &str,
) -> Result<Option<StoredResponse>, Response> {
    let read = async { storage.get_response(&ResponseId::from(id)).await };
    let stored = under_context(request_context, read).await;
    match stored {
        Ok(stored) => Ok(stored.filter(|stored| stored.is_visible_to(tenant))),
        Err(e) => Err(error::storage_failure(
            "retrieve_response_failed",
            "Failed to retrieve response",
            &e,
        )),
    }
}

fn response_not_found(id: &str) -> Response {
    error::not_found(
        "response_not_found",
        format!("Response with id '{id}' not found"),
    )
}

fn answer_for_closed(raw: Value) -> Response {
    match raw["status"].as_str().unwrap_or("unknown") {
        "cancelled" => json_response(&raw),
        "completed" | "incomplete" => error::bad_request(
            "response_already_completed",
            "Cannot cancel completed response",
        ),
        "failed" => error::bad_request("response_already_failed", "Cannot cancel failed response"),
        _ => error::bad_request(
            "cancellation_not_supported",
            "Only responses created with 'background': true can be cancelled.",
        ),
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/background/tests.rs"]
mod tests;
