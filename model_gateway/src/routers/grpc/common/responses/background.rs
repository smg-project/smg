//! Background mode of `POST /v1/responses` (`background: true`).
//!
//! The gateway stores a `queued` response before generation. Non-streaming clients get it
//! immediately and can poll `GET /v1/responses/{id}` through `in_progress` to a terminal status.
//! With `stream: true`, `response.queued` follows `response.created`. Disconnecting leaves the
//! work running (see [`BackgroundStream::detach`]).
//!
//! Gateways share one record per response id in the same store, even with `store: false`.
//! `ResponseStorage::update_response_object_if_open` changes the object alone.
//! `ResponseStorage::store_response_if_open` persists a retained result as a whole row.
//! The store refuses both conditional writes once any gateway closes the record.

use std::{
    collections::{BTreeSet, HashMap},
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
    with_request_context, ConditionalStore, RequestContext as StorageRequestContext, ResponseId,
    ResponseStorage, ResponseStorageError, StorageFailure, StoredResponse,
    TERMINAL_RESPONSE_STATUSES,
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

/// Pass the request context, when present, so storage can identify the tenant and request.
async fn under_context<F: Future>(
    request_context: Option<StorageRequestContext>,
    fut: F,
) -> F::Output {
    match request_context {
        Some(ctx) => with_request_context(ctx, fut).await,
        None => fut.await,
    }
}

/// Maximum wait for a local task's terminal write before cancel answers from the store.
const CANCEL_SETTLE: Duration = Duration::from_secs(5);

/// Poll interval for detecting a cancellation on another gateway sharing the store.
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

/// Only the work itself writes `completed` or `incomplete`. Persistence uses the same test
/// to recognize its own earlier result.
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

/// The in-flight background responses of this gateway.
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

/// A registered background response; dropping it frees its place.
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

// Records

/// The queued response echoes request parameters but has no output or usage.
pub(crate) fn queued_response(id: &str, request: &ResponsesRequest) -> ResponsesResponse {
    ResponsesResponse::builder(id, &request.model)
        .copy_from_request(request)
        .created_at(chrono::Utc::now().timestamp())
        .status(ResponseStatus::Queued)
        .background(true)
        .build()
}

/// Include the same input items as the terminal record so the caller can fetch both the
/// tenant-scoped response and its `input_items` from the first poll.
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
    /// The object this write stored.
    Moved(Value),
    /// The existing terminal object, whether found on read or during the write.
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

/// For `store: false`, write the terminal object only if the record is open. Keep its input
/// items for polling through [`UNSTORED_RETENTION`]. Nothing goes into conversations or history.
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
    match transition_retrying(storage, id, status, ctx, STATUS_WATCH, transient, write).await {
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

/// A single conditional write prevents a late update if any gateway closed the record
/// after the read. The gateway that closes a `store: false` record schedules deletion
/// after [`UNSTORED_RETENTION`].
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

/// The `store: false` records this gateway's timers retire, by store and id. A run schedules
/// wherever it finds its record closed, and each record keeps the one timer it got first.
static RETIRING: Mutex<BTreeSet<(usize, String)>> = Mutex::new(BTreeSet::new());

/// A timer's place in [`RETIRING`]. It holds the store, so the address names no other store.
struct Retiring {
    storage: Arc<dyn ResponseStorage>,
    key: (usize, String),
}

impl Drop for Retiring {
    fn drop(&mut self) {
        RETIRING.lock().remove(&self.key);
    }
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
    let key = (Arc::as_ptr(storage).addr(), id.to_string());
    if !RETIRING.lock().insert(key.clone()) {
        return;
    }
    let retiring = Retiring {
        storage: Arc::clone(storage),
        key,
    };
    tokio::spawn(async move {
        let (storage, id) = (&retiring.storage, &retiring.key.1);
        let expire = async {
            storage
                .expire_response(&ResponseId::from(id.as_str()), after)
                .await
        };
        let expired = under_context(request_context.clone(), expire).await;
        // Stores without deadlines return Ok by default. A deadline error leaves only our timer.
        if let Err(e) = expired {
            warn!(
                response_id = %id,
                error = %e,
                "Failed to set the store's deadline on the unstored background response record; only this gateway's timer retires it"
            );
        }
        tokio::time::sleep(after).await;
        let delete = async {
            storage
                .delete_response(&ResponseId::from(id.as_str()))
                .await
        };
        let deleted = under_context(request_context, delete).await;
        match deleted {
            Ok(()) => debug!(
                response_id = %id,
                "Unstored background response record retired after its polling window"
            ),
            Err(e) => warn!(
                response_id = %id,
                error = %e,
                "Failed to retire the unstored background response record"
            ),
        }
    });
}

/// The window left to a record found closed, from its own `completed_at`: a late read adds none.
fn window_left(raw: &Value) -> Duration {
    let closed_at = raw["completed_at"].as_i64();
    let closed_at = closed_at.and_then(|at| chrono::DateTime::from_timestamp(at, 0));
    let age = closed_at.and_then(|at| (chrono::Utc::now() - at).to_std().ok());
    UNSTORED_RETENTION.saturating_sub(age.unwrap_or_default())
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

/// Sweep at startup even with background mode off to catch records left by a previous process.
/// Enable `repeat` in background mode to sweep once per polling window for new records.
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

/// Retry the storage errors `retry` accepts within [`terminal_write_window`], waiting `every`
/// between attempts. Warn on the first retry. The caller logs the outcome.
async fn transition_retrying(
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

/// Try a terminal status once and return the outcome so the caller can retry.
async fn close(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    error: Option<Value>,
    request_context: Option<StorageRequestContext>,
) -> Result<Transition, ResponseStorageError> {
    let outcome = set_stored_status(storage, id, status, error, request_context).await;
    match &outcome {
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
            "Failed to close the background response record"
        ),
    }
    outcome
}

/// A run's close retries every storage error. A record it finds closed gets its expiry here.
async fn close_or_retire(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    status: &str,
    request_context: Option<StorageRequestContext>,
    every: Duration,
    next: impl FnMut(Value) -> Value,
) -> Result<Transition, ResponseStorageError> {
    let ctx = request_context.clone();
    let closed = transition_retrying(storage, id, status, ctx, every, |_| true, next).await;
    if let Ok(Transition::Terminal(raw)) = &closed {
        retire_unstored(storage, request_context, id, raw, window_left(raw));
    }
    closed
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
    match close_or_retire(storage, id, status, request_context, every, write).await {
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

pub(crate) async fn error_object(response: Response) -> Value {
    let status = response.status();
    let body = to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap_or_default();
    error_object_from(status, &body)
}

/// Fall back to HTTP status for each missing code or message in the gateway's error envelope.
fn error_object_from(status: StatusCode, body: &[u8]) -> Value {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let error = &parsed["error"];
    let code = error["code"]
        .as_str()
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

/// If a plain error precedes the stream, try to mark the open record `failed` and return
/// the error to the client. Read the body once for both uses. Success passes through unchanged.
pub(crate) async fn close_before_stream(
    storage: &Arc<dyn ResponseStorage>,
    request_context: Option<StorageRequestContext>,
    id: &str,
    response: Response,
) -> Response {
    if response.status().is_success() {
        return response;
    }
    let (parts, body) = response.into_parts();
    let bytes = to_bytes(body, 1 << 20).await.unwrap_or_default();
    let error = error_object_from(parts.status, &bytes);
    info!(response_id = %id, status = %parts.status, "Background stream failed before it opened");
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
    Response::from_parts(parts, Body::from(bytes))
}

// Running the work

pub(crate) type BackgroundWork = Box<
    dyn for<'a> FnOnce(
            &'a ResponsesContext,
            Arc<ResponsesRequest>,
        ) -> BoxFuture<'a, Result<ResponsesResponse, Response>>
        + Send,
>;

/// The task owns the context. See [`drive`] for the work's persistence duties.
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

/// Try to mark the record `in_progress` before polling `work`. Skip work on a known closed record.
/// The work handles its own persistence and returns `Err(error)` on failure before storage.
/// Try to close an open record as `failed` with that error, or with a server error on panic
/// or success without a stored result. Local cancellation drops the work and its engine stream
/// and attempts to record `cancelled`.
///
/// Poll every [`STATUS_WATCH`] while work runs. A remote close or an observed deletion stops
/// the work without writing the record back. See `watch_stored_status` for the exception
/// that lets work finish linking conversation items after storing its own result.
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
            retire_unstored(&storage, request_context, &id, &raw, window_left(&raw));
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
                match close_or_retire(&storage, &id, "failed", request_context, watch, write)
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

/// Watch result for a previously seen record removed by `DELETE /v1/responses/{id}` on any
/// gateway sharing the store.
pub(crate) const DELETED: &str = "deleted";

/// Return [`DELETED`] only if a record seen at the start of the run or on a watch tick disappears.
/// Retry read errors on the next tick. Return terminal statuses immediately unless [`is_own_terminal`]
/// identifies the work's own result. Linking conversation items takes at least two more store
/// round trips. Keep watching for deletion and return a result status only after
/// [`terminal_write_window`] has elapsed since the first read of a result.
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
                    retire_unstored(storage, request_context.clone(), id, raw, window_left(raw));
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

/// The stream task holds the slot for its pre-stored id until it ends.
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

    /// Keep draining events after the client disconnects so work can finish and store its result.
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

    /// Run the stream under [`drive`]. On cancellation the stream ends without a terminal
    /// event, as the public API's streams do. Box `work` once before creating the task so each
    /// stage of the future doesn't reserve space for the entire work value.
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

/// Handle `POST /v1/responses/{id}/cancel`. Another tenant's id looks missing and its task
/// is untouched. Signal a local task and wait up to `CANCEL_SETTLE` before rereading.
/// If a background record is still `queued` or `in_progress`, try to mark it `cancelled`
/// even if its task runs on another gateway or was lost on restart. Return an existing
/// `cancelled` object. Otherwise refuse closed records and foreground requests.
pub(crate) async fn cancel(
    ctx: &ResponsesContext,
    tenant: Option<&str>,
    response_id: &str,
) -> Response {
    cancel_with(
        &ctx.background,
        &ctx.response_storage,
        ctx.request_context.clone(),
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
        Ok(Some(_)) => {}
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
    match raw["status"].as_str().unwrap_or("unknown") {
        "queued" | "in_progress" if background => {
            match set_stored_status(storage, response_id, "cancelled", None, request_context).await
            {
                Ok(Transition::Moved(raw)) => {
                    info!(
                        response_id,
                        "Background response closed as cancelled; no task runs it on this gateway"
                    );
                    json_response(&raw)
                }
                Ok(Transition::Terminal(raw)) => answer_for_closed(raw),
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
        _ => answer_for_closed(raw),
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
