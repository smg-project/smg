use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use axum::response::IntoResponse;
use smg_data_connector::{MemoryResponseStorage, ResponseStorageError};
use tokio::sync::oneshot;

use super::*;
use crate::routers::grpc::common::responses::test_support::{
    completed_response, response_storage_over,
};

fn request() -> ResponsesRequest {
    serde_json::from_value(json!({
        "model": "m",
        "input": "write a story",
        "background": true,
        "max_output_tokens": 64,
        "user": "user-1"
    }))
    .unwrap()
}

fn storage() -> Arc<dyn ResponseStorage> {
    Arc::new(MemoryResponseStorage::new())
}

async fn stored_status(storage: &Arc<dyn ResponseStorage>, id: &str) -> Value {
    stored_raw(storage, id).await["status"].clone()
}

async fn stored_raw(storage: &Arc<dyn ResponseStorage>, id: &str) -> Value {
    storage
        .get_response(&ResponseId::from(id))
        .await
        .unwrap()
        .map(|s| s.raw_response)
        .unwrap_or(Value::Null)
}

async fn store_queued(storage: &Arc<dyn ResponseStorage>, id: &str) -> ResponsesRequest {
    store_queued_for(storage, id, None).await
}

async fn store_queued_for(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    tenant: Option<&str>,
) -> ResponsesRequest {
    let request = request();
    store_record(
        storage,
        &queued_response(id, &request),
        &request,
        tenant,
        None,
    )
    .await
    .unwrap();
    request
}

async fn wait_for_status(storage: &Arc<dyn ResponseStorage>, id: &str, status: &str) {
    for _ in 0..400 {
        if stored_status(storage, id).await == status {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("the record never reached {status}");
}

struct DropFlag(Option<oneshot::Sender<()>>);
impl Drop for DropFlag {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

fn pending_work() -> (
    impl Future<Output = Result<(), Value>>,
    oneshot::Receiver<()>,
) {
    let (dropped_tx, dropped_rx) = oneshot::channel::<()>();
    let flag = DropFlag(Some(dropped_tx));
    let work = async move {
        let _flag = flag;
        std::future::pending::<()>().await;
        Ok(())
    };
    (work, dropped_rx)
}

async fn the_delete_ends_the_run(
    storage: &Arc<dyn ResponseStorage>,
    id: &str,
    run: tokio::task::JoinHandle<()>,
    dropped_rx: oneshot::Receiver<()>,
    registry: &BackgroundResponses,
) {
    storage
        .delete_response(&ResponseId::from(id))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .expect("the run ends once its record is gone")
        .unwrap();
    dropped_rx.await.expect("the work was dropped");
    assert_eq!(
        stored_raw(storage, id).await,
        Value::Null,
        "nothing is written under the deleted {id}"
    );
    assert_eq!(registry.in_flight(), 0);
}

struct CountingStorage {
    inner: MemoryResponseStorage,
    stores: AtomicUsize,
}

impl CountingStorage {
    fn new() -> Self {
        Self {
            inner: MemoryResponseStorage::new(),
            stores: AtomicUsize::new(0),
        }
    }

    fn stores(&self) -> usize {
        self.stores.load(Ordering::SeqCst)
    }
}

response_storage_over! {
    CountingStorage.inner;
    passes get_response, delete_response, list_identifier_responses, delete_identifier_responses;
    async fn store_response(
        &self,
        response: StoredResponse,
    ) -> Result<ResponseId, ResponseStorageError> {
        self.stores.fetch_add(1, Ordering::SeqCst);
        self.inner.store_response(response).await
    }

    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> Result<ConditionalStore, ResponseStorageError> {
        let outcome = self.inner.store_response_if_open(response).await?;
        if matches!(outcome, ConditionalStore::Stored) {
            self.stores.fetch_add(1, Ordering::SeqCst);
        }
        Ok(outcome)
    }

    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: Value,
    ) -> Result<ConditionalStore, ResponseStorageError> {
        let outcome = self
            .inner
            .update_response_object_if_open(id, raw_response)
            .await?;
        if matches!(outcome, ConditionalStore::Stored) {
            self.stores.fetch_add(1, Ordering::SeqCst);
        }
        Ok(outcome)
    }
}

struct FlakyStorage {
    inner: MemoryResponseStorage,
    failures_left: AtomicUsize,
    calls: AtomicUsize,
    stores_landed: AtomicUsize,
    hides_records: AtomicBool,
    reads_fail: AtomicBool,
}

impl FlakyStorage {
    fn new() -> Self {
        Self {
            inner: MemoryResponseStorage::new(),
            failures_left: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            stores_landed: AtomicUsize::new(0),
            hides_records: AtomicBool::new(false),
            reads_fail: AtomicBool::new(false),
        }
    }

    fn hide_records(&self) {
        self.hides_records.store(true, Ordering::SeqCst);
    }

    fn fail_reads(&self) {
        self.reads_fail.store(true, Ordering::SeqCst);
    }

    fn fail_next(&self, failures: usize) {
        self.failures_left.store(failures, Ordering::SeqCst);
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn stores_landed(&self) -> usize {
        self.stores_landed.load(Ordering::SeqCst)
    }

    fn unreachable(&self) -> Result<(), ResponseStorageError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let left = self.failures_left.load(Ordering::SeqCst);
        if left > 0 {
            self.failures_left.store(left - 1, Ordering::SeqCst);
            return Err(ResponseStorageError::Unavailable(
                "connection refused".to_string(),
            ));
        }
        Ok(())
    }
}

response_storage_over! {
    FlakyStorage.inner;
    passes delete_response, list_identifier_responses, delete_identifier_responses;
    async fn store_response(
        &self,
        response: StoredResponse,
    ) -> Result<ResponseId, ResponseStorageError> {
        self.unreachable()?;
        self.stores_landed.fetch_add(1, Ordering::SeqCst);
        self.inner.store_response(response).await
    }

    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> Result<Option<StoredResponse>, ResponseStorageError> {
        self.unreachable()?;
        if self.reads_fail.load(Ordering::SeqCst) {
            return Err(ResponseStorageError::Timeout("read timed out".to_string()));
        }
        if self.hides_records.load(Ordering::SeqCst) {
            return Ok(None);
        }
        self.inner.get_response(response_id).await
    }
}

struct GatedStorage {
    inner: Arc<CountingStorage>,
    reached: tokio::sync::Notify,
    gate: tokio::sync::Notify,
}

response_storage_over! {
    GatedStorage.inner;
    passes store_response, get_response, delete_response, list_identifier_responses, delete_identifier_responses;
    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> Result<ConditionalStore, ResponseStorageError> {
        self.reached.notify_one();
        self.gate.notified().await;
        self.inner.store_response_if_open(response).await
    }

    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: Value,
    ) -> Result<ConditionalStore, ResponseStorageError> {
        self.reached.notify_one();
        self.gate.notified().await;
        self.inner
            .update_response_object_if_open(id, raw_response)
            .await
    }
}

fn completed_after_queued(id: &str, request: &ResponsesRequest) -> ResponsesResponse {
    let mut raw = serde_json::to_value(queued_response(id, request)).unwrap();
    raw["status"] = json!("completed");
    serde_json::from_value(raw).unwrap()
}

#[tokio::test]
async fn a_run_that_ends_while_the_store_is_unreachable_is_closed_once_the_store_returns() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    // The store refuses the next three calls: the in_progress write, then the terminal close's
    // read; a work that stored nothing returns at once.
    flaky.fail_next(3);
    drive_watching(
        storage.clone(),
        None,
        slot,
        async { Ok(()) },
        Duration::from_millis(10),
    )
    .await;
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(
        raw["status"], "failed",
        "the record is closed once the store answers again"
    );
    assert_eq!(raw["error"]["code"], "server_error");
    assert!(
        flaky.calls() > 3,
        "the close was retried: {} calls",
        flaky.calls()
    );
}

#[tokio::test(start_paused = true)]
async fn a_background_result_that_finds_the_store_unreachable_is_stored_once_it_returns() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    let request = store_queued(&storage, "resp_1").await;
    let response = completed_after_queued("resp_1", &request);
    // Two refused calls: the is_closed read and the first persist.
    flaky.fail_next(2);
    super::super::utils::persist_response_if_needed(
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        storage.clone(),
        std::borrow::Cow::Borrowed(&response),
        &request,
        None,
        None,
    )
    .await
    .expect("nothing is reported to the caller here");
    assert_eq!(
        stored_status(&storage, "resp_1").await,
        "completed",
        "the result landed after the retry"
    );
    assert!(
        flaky.calls() > 2,
        "the persist was retried: {} calls",
        flaky.calls()
    );
}

#[tokio::test(start_paused = true)]
async fn an_error_before_the_stream_opens_outlasts_a_store_outage() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    store_queued(&storage, "resp_1").await;
    // The store refuses the first close's read and the first retry.
    flaky.fail_next(2);
    let answer = close_before_stream(
        &storage,
        None,
        "resp_1",
        error::bad_request("bad_input", "the request was refused"),
    )
    .await;
    assert_eq!(
        answer.status(),
        StatusCode::BAD_REQUEST,
        "the answer is kept"
    );
    // Poll the store underneath the fault injection, so the test's own
    // reads do not use up the failures meant for the close and its retry.
    let mut raw = Value::Null;
    for _ in 0..2000 {
        if let Ok(Some(stored)) = flaky.inner.get_response(&ResponseId::from("resp_1")).await {
            if stored.raw_response["status"] == "failed" {
                raw = stored.raw_response;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        raw["status"], "failed",
        "the record is closed once the store answers again"
    );
    assert_eq!(raw["error"]["code"], "bad_input");
    assert_eq!(
        flaky.failures_left.load(Ordering::SeqCst),
        0,
        "the close's first read and its first retry met the injected failures"
    );
    assert!(
        flaky.calls() > 2,
        "the close was retried: {} calls",
        flaky.calls()
    );
}

#[tokio::test(start_paused = true)]
async fn a_background_result_is_not_stored_over_a_record_closed_while_the_store_was_away() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    let request = store_queued(&storage, "resp_1").await;
    let response = completed_after_queued("resp_1", &request);
    set_stored_status(&storage, "resp_1", "cancelled", None, None)
        .await
        .unwrap();
    let landed_before = flaky.stores_landed();
    flaky.fail_next(2);
    super::super::utils::persist_response_if_needed(
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        storage.clone(),
        std::borrow::Cow::Borrowed(&response),
        &request,
        None,
        None,
    )
    .await
    .expect("nothing is reported to the caller here");
    assert_eq!(
        stored_status(&storage, "resp_1").await,
        "cancelled",
        "the cancel wins"
    );
    assert_eq!(
        flaky.stores_landed(),
        landed_before,
        "no late result was written"
    );
}

#[tokio::test]
async fn the_queued_record_carries_the_callers_tenant() {
    let storage = storage();
    store_queued_for(&storage, "resp_t", Some("header:tenant-a")).await;
    let stored = storage
        .get_response(&ResponseId::from("resp_t"))
        .await
        .unwrap()
        .expect("stored");
    assert_eq!(stored.tenant.as_deref(), Some("header:tenant-a"));
    store_queued(&storage, "resp_n").await;
    assert_eq!(
        storage
            .get_response(&ResponseId::from("resp_n"))
            .await
            .unwrap()
            .unwrap()
            .tenant,
        None
    );
}

#[tokio::test]
async fn a_cancel_from_another_tenant_answers_not_found_and_stops_nothing() {
    let storage = storage();
    store_queued_for(&storage, "resp_1", Some("header:tenant-a")).await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let token = slot.cancel_token();

    for caller in [Some("header:tenant-b"), None] {
        let answer = cancel_with(&registry, &storage, None, caller, "resp_1").await;
        assert_eq!(answer.status(), StatusCode::NOT_FOUND, "{caller:?}");
        assert!(!token.is_cancelled(), "{caller:?}: the run is untouched");
        assert_eq!(stored_status(&storage, "resp_1").await, "queued");
    }
    let missing = cancel_with(
        &registry,
        &storage,
        None,
        Some("header:tenant-b"),
        "resp_404",
    )
    .await;
    assert_eq!(
        missing.status(),
        StatusCode::NOT_FOUND,
        "the same answer as an unknown id"
    );

    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let owner = tokio::spawn(async move {
        token.cancelled().await;
        drop(slot);
    });
    let answer = cancel_with(&registry, &storage, None, Some("header:tenant-a"), "resp_1").await;
    owner.await.unwrap();
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(stored_status(&storage, "resp_1").await, "cancelled");
}

#[tokio::test]
async fn a_terminal_write_that_loses_the_race_to_a_close_elsewhere_is_refused() {
    let counting = Arc::new(CountingStorage::new());
    let direct: Arc<dyn ResponseStorage> = counting.clone();
    store_queued(&direct, "resp_1").await;
    set_stored_status(&direct, "resp_1", "in_progress", None, None)
        .await
        .unwrap();
    let gated = Arc::new(GatedStorage {
        inner: counting.clone(),
        reached: tokio::sync::Notify::new(),
        gate: tokio::sync::Notify::new(),
    });
    let through_gate: Arc<dyn ResponseStorage> = gated.clone();
    let writes = counting.stores();

    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let x = tokio::spawn(async move {
        set_stored_status(&through_gate, "resp_1", "completed", None, None)
            .await
            .unwrap()
    });
    gated.reached.notified().await;

    let Transition::Moved(raw) = set_stored_status(&direct, "resp_1", "cancelled", None, None)
        .await
        .unwrap()
    else {
        panic!("the open record is cancelled");
    };
    assert_eq!(raw["status"], "cancelled");

    gated.gate.notify_one();
    let Transition::Terminal(raw) = x.await.unwrap() else {
        panic!("the late terminal write is refused");
    };
    assert_eq!(raw["status"], "cancelled");
    assert_eq!(stored_status(&direct, "resp_1").await, "cancelled");
    assert_eq!(
        counting.stores(),
        writes + 1,
        "cancelled was written once; completed never"
    );
}

#[test]
fn the_registry_admits_up_to_its_cap_and_frees_a_dropped_slot() {
    let registry = Arc::new(BackgroundResponses::new(2));
    assert!(registry.enabled());
    let first = registry.admit("resp_1").expect("first");
    let second = registry.admit("resp_2").expect("second");
    assert!(registry.admit("resp_3").is_none(), "cap reached");
    assert_eq!(registry.in_flight(), 2);
    drop(first);
    assert_eq!(registry.in_flight(), 1);
    let third = registry.admit("resp_3").expect("freed place");
    drop((second, third));
    assert_eq!(registry.in_flight(), 0);
    assert!(!BackgroundResponses::new(0).enabled());
}

#[tokio::test]
async fn cancel_fires_the_token_and_the_receiver_settles_when_the_slot_drops() {
    let registry = Arc::new(BackgroundResponses::new(8));
    assert!(registry.cancel("resp_unknown").is_none());
    let slot = registry.admit("resp_1").unwrap();
    let token = slot.cancel_token();
    let mut finished = registry.cancel("resp_1").expect("running here");
    assert!(token.is_cancelled());
    assert!(!*finished.borrow());
    drop(slot);
    finished.changed().await.unwrap();
    assert!(*finished.borrow());
    assert!(registry.cancel("resp_1").is_none(), "left the registry");
}

#[test]
fn the_queued_object_has_the_public_shape() {
    let response = queued_response("resp_q", &request());
    let wire = serde_json::to_value(&response).unwrap();
    assert_eq!(wire["id"], "resp_q");
    assert_eq!(wire["status"], "queued");
    assert_eq!(wire["background"], true);
    assert_eq!(wire["output"], json!([]));
    assert_eq!(wire["usage"], Value::Null);
    assert_eq!(wire["completed_at"], Value::Null);
    assert_eq!(wire["max_output_tokens"], 64);
    assert_eq!(wire["model"], "m");
}

#[test]
fn with_status_stamps_terminal_states_and_carries_an_error() {
    let raw = json!({"id": "resp_1", "status": "queued", "completed_at": null, "error": null});
    let in_progress = with_status(raw.clone(), "in_progress", None);
    assert_eq!(in_progress["status"], "in_progress");
    assert_eq!(in_progress["completed_at"], Value::Null);
    let cancelled = with_status(raw.clone(), "cancelled", None);
    assert_eq!(cancelled["status"], "cancelled");
    assert!(cancelled["completed_at"].is_i64());
    let failed = with_status(raw, "failed", Some(json!({"code": "x", "message": "y"})));
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["error"]["code"], "x");
}

#[tokio::test]
async fn the_queued_record_is_stored_before_the_work_and_moves_through_its_states() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let stored = storage
        .get_response(&ResponseId::from("resp_1"))
        .await
        .unwrap()
        .expect("pollable at once");
    assert_eq!(stored.raw_response["status"], "queued");
    assert_eq!(stored.input[0]["content"][0]["text"], "write a story");
    assert_eq!(stored.safety_identifier.as_deref(), Some("user-1"));

    let Transition::Moved(raw) = set_stored_status(&storage, "resp_1", "in_progress", None, None)
        .await
        .unwrap()
    else {
        panic!("a queued record moves to in_progress");
    };
    assert_eq!(raw["status"], "in_progress");
    assert_eq!(stored_status(&storage, "resp_1").await, "in_progress");
    assert!(matches!(
        set_stored_status(&storage, "resp_404", "cancelled", None, None)
            .await
            .unwrap(),
        Transition::Missing
    ));
}

#[tokio::test]
async fn a_terminal_record_is_never_rewritten() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let Transition::Moved(raw) = set_stored_status(&storage, "resp_1", "cancelled", None, None)
        .await
        .unwrap()
    else {
        panic!("a queued record is cancelled");
    };
    assert_eq!(raw["status"], "cancelled");

    for status in ["failed", "in_progress", "completed", "cancelled"] {
        let error = (status == "failed").then(|| json!({"code": "x", "message": "y"}));
        let Transition::Terminal(raw) = set_stored_status(&storage, "resp_1", status, error, None)
            .await
            .unwrap()
        else {
            panic!("a cancelled record stays cancelled on {status}");
        };
        assert_eq!(raw["status"], "cancelled");
    }
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "cancelled");
    assert!(raw["error"].is_null(), "{raw}");
    assert!(matches!(
        set_stored_status(&storage, "resp_404", "completed", None, None)
            .await
            .unwrap(),
        Transition::Missing
    ));
}

#[tokio::test]
async fn a_cancel_marks_the_record_cancelled_and_drops_the_work() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (work, dropped_rx) = pending_work();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive(storage.clone(), None, slot, work));
    wait_for_status(&storage, "resp_1", "in_progress").await;
    let mut finished = registry.cancel("resp_1").expect("running");
    task.await.unwrap();
    dropped_rx.await.expect("the work was dropped");
    assert!(*finished.borrow_and_update());
    assert_eq!(stored_status(&storage, "resp_1").await, "cancelled");
    assert_eq!(registry.in_flight(), 0);
}

#[tokio::test]
async fn a_record_deleted_while_the_work_runs_drops_the_work_and_stays_deleted() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (work, dropped_rx) = pending_work();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(
        storage.clone(),
        None,
        slot,
        work,
        Duration::from_millis(10),
    ));
    wait_for_status(&storage, "resp_1", "in_progress").await;
    the_delete_ends_the_run(&storage, "resp_1", task, dropped_rx, &registry).await;
}

#[tokio::test]
async fn a_run_over_a_store_that_never_shows_its_record_reaches_its_end() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    store_queued(&storage, "resp_1").await;
    flaky.hide_records();
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (done_tx, done_rx) = oneshot::channel::<()>();
    let work = async move {
        // Longer than several watch ticks: a watch that read the missing
        // record as a deletion would drop this before it ends.
        tokio::time::sleep(Duration::from_millis(80)).await;
        let _ = done_tx.send(());
        Ok(())
    };
    drive_watching(storage.clone(), None, slot, work, Duration::from_millis(10)).await;
    done_rx.await.expect("the work ran to its end");
    assert_eq!(registry.in_flight(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_run_that_started_during_a_store_blip_still_ends_when_its_record_is_deleted() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (work, dropped_rx) = pending_work();
    flaky.fail_next(1);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(
        storage.clone(),
        None,
        slot,
        work,
        Duration::from_millis(10),
    ));
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert!(
        flaky.calls() > 2,
        "the watch read the record: {} calls",
        flaky.calls()
    );
    the_delete_ends_the_run(&storage, "resp_1", task, dropped_rx, &registry).await;
}

#[tokio::test]
async fn a_record_that_is_gone_reads_closed_and_an_unreadable_store_does_not() {
    let storage = storage();
    store_queued(&storage, "resp_open").await;
    assert!(matches!(
        set_stored_status(&storage, "resp_open", "in_progress", None, None)
            .await
            .unwrap(),
        Transition::Moved(_)
    ));
    set_stored_status(&storage, "resp_open", "cancelled", None, None)
        .await
        .unwrap();
    assert!(matches!(
        set_stored_status(&storage, "resp_open", "completed", None, None)
            .await
            .unwrap(),
        Transition::Terminal(_)
    ));
    assert!(
        matches!(
            set_stored_status(&storage, "resp_gone", "completed", None, None)
                .await
                .unwrap(),
            Transition::Missing
        ),
        "a missing record is closed: nothing is written under it"
    );

    let flaky = Arc::new(FlakyStorage::new());
    let flaky_storage: Arc<dyn ResponseStorage> = flaky.clone();
    store_queued(&flaky_storage, "resp_1").await;
    flaky.fail_next(1);
    assert!(
        set_stored_status(&flaky_storage, "resp_1", "in_progress", None, None)
            .await
            .is_err(),
        "a store that cannot be read refuses the write and decides nothing"
    );
    assert!(matches!(
        set_stored_status(&flaky_storage, "resp_1", "in_progress", None, None)
            .await
            .unwrap(),
        Transition::Moved(_)
    ));
}

#[tokio::test]
async fn a_failed_work_leaves_a_failed_record_with_its_error() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    drive(storage.clone(), None, slot, async {
        Err(json!({"code": "model_not_found", "message": "no such model"}))
    })
    .await;
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "failed");
    assert_eq!(raw["error"]["code"], "model_not_found");
    assert!(raw["completed_at"].is_i64());
}

#[tokio::test]
async fn a_work_that_stored_its_result_is_left_as_it_ended() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let store = storage.clone();
    drive(storage.clone(), None, slot, async move {
        set_stored_status(&store, "resp_1", "completed", None, None)
            .await
            .unwrap();
        Ok(())
    })
    .await;
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "completed");
    assert!(raw["error"].is_null(), "{raw}");
}

#[tokio::test]
async fn a_work_that_ends_without_a_stored_result_leaves_a_failed_record() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    drive(storage.clone(), None, slot, async { Ok(()) }).await;
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "failed");
    assert_eq!(raw["error"]["code"], "server_error");
    assert!(raw["completed_at"].is_i64());
    assert_eq!(registry.in_flight(), 0);
}

fn explode() -> Result<(), Value> {
    panic!("the transform exploded")
}

#[tokio::test]
async fn a_panicking_work_leaves_a_failed_record() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    drive(storage.clone(), None, slot, async { explode() }).await;
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "failed");
    assert_eq!(raw["error"]["code"], "server_error");
    assert!(
        raw["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("the transform exploded")),
        "{raw}"
    );
    assert_eq!(
        registry.in_flight(),
        0,
        "the slot is released after a panic"
    );
}

#[tokio::test]
async fn a_cancel_on_a_gateway_that_does_not_run_the_response_closes_it_once_and_stops_the_owner() {
    let counting = Arc::new(CountingStorage::new());
    let storage: Arc<dyn ResponseStorage> = counting.clone();
    store_queued(&storage, "resp_1").await;
    let owner = Arc::new(BackgroundResponses::new(4));
    let other = Arc::new(BackgroundResponses::new(4));
    let slot = owner.admit("resp_1").unwrap();
    let (work, dropped_rx) = pending_work();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(
        storage.clone(),
        None,
        slot,
        work,
        Duration::from_millis(20),
    ));
    wait_for_status(&storage, "resp_1", "in_progress").await;

    assert!(other.cancel("resp_1").is_none());
    let writes = counting.stores();
    let Transition::Moved(raw) = set_stored_status(&storage, "resp_1", "cancelled", None, None)
        .await
        .unwrap()
    else {
        panic!("the in-flight record is closed");
    };
    assert_eq!(raw["status"], "cancelled");

    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("the owner stops within its watch interval")
        .unwrap();
    dropped_rx.await.expect("the work was dropped");
    assert_eq!(stored_status(&storage, "resp_1").await, "cancelled");
    assert_eq!(counting.stores(), writes + 1, "cancelled was written once");
    assert_eq!(owner.in_flight(), 0);
}

#[tokio::test]
async fn a_record_closed_before_the_work_starts_is_not_run() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    set_stored_status(&storage, "resp_1", "cancelled", None, None)
        .await
        .unwrap();
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (dropped_tx, dropped_rx) = oneshot::channel::<()>();
    let flag = DropFlag(Some(dropped_tx));
    drive(storage.clone(), None, slot, async move {
        let _flag = flag;
        explode()
    })
    .await;
    dropped_rx.await.expect("the work was dropped unrun");
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "cancelled");
    assert!(raw["error"].is_null(), "{raw}");
    assert_eq!(registry.in_flight(), 0);
}

#[tokio::test]
async fn an_error_before_the_stream_opens_closes_the_record_and_keeps_the_answer() {
    let storage = storage();
    store_queued(&storage, "resp_1").await;
    let answer = close_before_stream(
        &storage,
        None,
        "resp_1",
        error::not_found("response_not_found", "no such previous response"),
    )
    .await;
    assert_eq!(answer.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(answer.into_body(), 1 << 20).await.unwrap();
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed["error"]["code"], "response_not_found");
    let raw = stored_raw(&storage, "resp_1").await;
    assert_eq!(raw["status"], "failed");
    assert_eq!(raw["error"]["code"], "response_not_found");
    assert_eq!(raw["error"]["message"], "no such previous response");

    store_queued(&storage, "resp_2").await;
    let answer = close_before_stream(
        &storage,
        None,
        "resp_2",
        (StatusCode::OK, "event: response.created").into_response(),
    )
    .await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(stored_status(&storage, "resp_2").await, "queued");
}

#[tokio::test]
async fn the_error_object_is_read_from_the_error_answer() {
    let response = error::bad_request("convert_request_failed", "bad input");
    let error = error_object(response).await;
    assert_eq!(error["code"], "convert_request_failed");
    assert_eq!(error["message"], "bad input");
    let plain = (StatusCode::BAD_GATEWAY, "upstream gone").into_response();
    let error = error_object(plain).await;
    assert_eq!(error["code"], "server_error");
}

#[test]
fn the_cancel_answer_follows_the_stored_status() {
    let cancelled = answer_for_closed(json!({"status": "cancelled", "background": true}));
    assert_eq!(cancelled.status(), StatusCode::OK);
    for status in ["completed", "incomplete", "failed", "in_progress"] {
        let answer = answer_for_closed(json!({"status": status}));
        assert_eq!(answer.status(), StatusCode::BAD_REQUEST, "{status}");
    }
}

fn unstored_request() -> ResponsesRequest {
    serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "background": true,
        "store": false,
        "max_output_tokens": 64
    }))
    .unwrap()
}

#[tokio::test]
async fn the_sweeper_runs_once_with_background_mode_off() {
    let storage = storage();
    let mut left = StoredResponse::new(None);
    left.id = ResponseId::from("resp_left");
    left.raw_response = json!({
        "id": "resp_left",
        "store": false,
        "status": "completed",
        "completed_at": chrono::Utc::now().timestamp() - 3 * UNSTORED_RETENTION.as_secs() as i64,
    });
    storage.store_response(left).await.unwrap();

    spawn_unstored_sweeper(Arc::clone(&storage), false)
        .await
        .expect("the one-shot sweeper ends");

    assert!(storage
        .get_response(&ResponseId::from("resp_left"))
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn the_sweep_retires_the_unstored_records_left_past_their_window() {
    use smg_data_connector::{MemoryResponseStorage, StoredResponse};

    let storage: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
    let now = chrono::Utc::now().timestamp();
    let past = now - i64::try_from(UNSTORED_RETENTION.as_secs()).unwrap() - 60;
    for (id, raw) in [
        (
            "resp_old_unstored",
            json!({"status": "completed", "store": false, "completed_at": past}),
        ),
        (
            "resp_fresh_unstored",
            json!({"status": "completed", "store": false, "completed_at": now}),
        ),
        (
            "resp_old_stored",
            json!({"status": "completed", "store": true, "completed_at": past}),
        ),
        (
            "resp_old_running_unstored",
            json!({"status": "in_progress", "store": false}),
        ),
    ] {
        let mut stored = StoredResponse::new(None);
        stored.id = ResponseId::from(id);
        stored.raw_response = raw;
        storage.store_response(stored).await.unwrap();
    }

    assert_eq!(sweep_unstored(&storage).await, 1);

    assert!(storage
        .get_response(&ResponseId::from("resp_old_unstored"))
        .await
        .unwrap()
        .is_none());
    for kept in [
        "resp_fresh_unstored",
        "resp_old_stored",
        "resp_old_running_unstored",
    ] {
        assert!(
            storage
                .get_response(&ResponseId::from(kept))
                .await
                .unwrap()
                .is_some(),
            "{kept}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn an_unstored_background_response_is_polled_through_its_window_then_retired() {
    let storage = storage();
    let request = unstored_request();
    store_record(
        &storage,
        &queued_response("resp_u", &request),
        &request,
        None,
        None,
    )
    .await
    .unwrap();
    let raw = stored_raw(&storage, "resp_u").await;
    assert_eq!(raw["status"], "queued");
    assert_eq!(raw["background"], true);
    assert_eq!(raw["store"], false);

    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    let store = storage.clone();
    drive(storage.clone(), None, slot, async move {
        finish_unstored(
            &store,
            "resp_u",
            serde_json::to_value(completed_response("resp_u", &unstored_request())).unwrap(),
            None,
        )
        .await;
        Ok(())
    })
    .await;
    let stored = storage
        .get_response(&ResponseId::from("resp_u"))
        .await
        .unwrap()
        .expect("the result is polled from the record");
    assert_eq!(
        stored.raw_response["status"], "completed",
        "{}",
        stored.raw_response
    );
    assert_eq!(stored.raw_response["store"], false);
    assert_eq!(
        stored.raw_response["output"][0]["content"][0]["text"],
        "hello"
    );
    assert_eq!(stored.input[0]["content"][0]["text"], "hi");
    assert_eq!(registry.in_flight(), 0);

    tokio::time::sleep(UNSTORED_RETENTION - Duration::from_secs(1)).await;
    assert_eq!(
        stored_status(&storage, "resp_u").await,
        "completed",
        "polled inside the window"
    );
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        stored_raw(&storage, "resp_u").await,
        Value::Null,
        "retired after the window"
    );
}

#[tokio::test(start_paused = true)]
async fn a_closed_unstored_record_is_retired_and_every_other_record_is_kept() {
    let storage = storage();
    let request = unstored_request();
    for id in ["resp_cancelled", "resp_running"] {
        store_record(
            &storage,
            &queued_response(id, &request),
            &request,
            None,
            None,
        )
        .await
        .unwrap();
    }
    store_queued(&storage, "resp_stored").await;

    for id in ["resp_cancelled", "resp_stored"] {
        let Transition::Moved(raw) = set_stored_status(&storage, id, "cancelled", None, None)
            .await
            .unwrap()
        else {
            panic!("{id} is closed");
        };
        assert_eq!(raw["status"], "cancelled");
    }
    assert!(matches!(
        set_stored_status(&storage, "resp_running", "in_progress", None, None)
            .await
            .unwrap(),
        Transition::Moved(_)
    ));
    finish_unstored(
        &storage,
        "resp_cancelled",
        serde_json::to_value(completed_response("resp_cancelled", &request)).unwrap(),
        None,
    )
    .await;
    assert_eq!(stored_status(&storage, "resp_cancelled").await, "cancelled");

    tokio::time::sleep(UNSTORED_RETENTION + Duration::from_secs(1)).await;
    assert_eq!(
        stored_raw(&storage, "resp_cancelled").await,
        Value::Null,
        "the closed unstored record is retired"
    );
    assert_eq!(
        stored_status(&storage, "resp_running").await,
        "in_progress",
        "a record still running is kept"
    );
    assert_eq!(
        stored_status(&storage, "resp_stored").await,
        "cancelled",
        "a stored record is kept"
    );
}

#[tokio::test]
async fn a_work_finishes_its_linking_after_the_watch_reads_its_own_result() {
    let storage = storage();
    let request = store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (gate_tx, gate_rx) = oneshot::channel::<()>();
    let (linked_tx, linked_rx) = oneshot::channel::<()>();
    let work = {
        let storage = storage.clone();
        async move {
            store_record(
                &storage,
                &completed_after_queued("resp_1", &request),
                &request,
                None,
                None,
            )
            .await
            .unwrap();
            if gate_rx.await.is_ok() {
                let _ = linked_tx.send(());
            }
            Ok(())
        }
    };
    let watch = Duration::from_millis(20);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(storage.clone(), None, slot, work, watch));
    wait_for_status(&storage, "resp_1", "completed").await;
    tokio::time::sleep(watch * 4).await;
    let _ = gate_tx.send(());
    task.await.unwrap();
    assert!(
        linked_rx.await.is_ok(),
        "the linking after the result's write ran to its end"
    );
    assert_eq!(stored_status(&storage, "resp_1").await, "completed");
    assert_eq!(registry.in_flight(), 0);
}

#[tokio::test]
async fn a_work_that_never_ends_after_its_result_is_dropped_at_the_windows_end() {
    let storage = storage();
    let request = store_queued(&storage, "resp_1").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_1").unwrap();
    let (dropped_tx, dropped_rx) = oneshot::channel::<()>();
    let flag = DropFlag(Some(dropped_tx));
    let work = {
        let storage = storage.clone();
        async move {
            let _flag = flag;
            store_record(
                &storage,
                &completed_after_queued("resp_1", &request),
                &request,
                None,
                None,
            )
            .await
            .unwrap();
            std::future::pending::<()>().await;
            Ok(())
        }
    };
    let watch = Duration::from_millis(10);
    let started = tokio::time::Instant::now();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(storage.clone(), None, slot, work, watch));
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("the run ends at the window's end")
        .unwrap();
    dropped_rx.await.expect("the work was dropped");
    assert!(
        started.elapsed() >= terminal_write_window(watch),
        "dropped no sooner than the window: {:?}",
        started.elapsed()
    );
    assert_eq!(stored_status(&storage, "resp_1").await, "completed");
    assert_eq!(registry.in_flight(), 0);
}

struct ReadFailingStorage(Arc<CountingStorage>);

response_storage_over! {
    ReadFailingStorage.0;
    passes store_response, store_response_if_open, update_response_object_if_open, delete_response, list_identifier_responses, delete_identifier_responses;
    async fn get_response(
        &self,
        _response_id: &ResponseId,
    ) -> Result<Option<StoredResponse>, ResponseStorageError> {
        Err(ResponseStorageError::Timeout("read timed out".to_string()))
    }
}

#[tokio::test(start_paused = true)]
async fn a_late_result_is_refused_by_the_store_while_the_record_cannot_be_read() {
    let counting = Arc::new(CountingStorage::new());
    let direct: Arc<dyn ResponseStorage> = counting.clone();
    let storage: Arc<dyn ResponseStorage> = Arc::new(ReadFailingStorage(counting.clone()));
    let request = store_queued(&direct, "resp_1").await;
    let response = completed_after_queued("resp_1", &request);
    set_stored_status(&direct, "resp_1", "cancelled", None, None)
        .await
        .unwrap();
    let writes = counting.stores();
    super::super::utils::persist_response_if_needed(
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        storage.clone(),
        std::borrow::Cow::Borrowed(&response),
        &request,
        None,
        None,
    )
    .await
    .expect("nothing is reported to the caller here");
    assert_eq!(
        stored_status(&direct, "resp_1").await,
        "cancelled",
        "the cancel wins"
    );
    assert_eq!(counting.stores(), writes, "no late result was written");

    direct
        .delete_response(&ResponseId::from("resp_1"))
        .await
        .unwrap();
    super::super::utils::persist_response_if_needed(
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        storage,
        std::borrow::Cow::Borrowed(&response),
        &request,
        None,
        None,
    )
    .await
    .expect("nothing is reported to the caller here");
    assert_eq!(
        stored_raw(&direct, "resp_1").await,
        Value::Null,
        "the delete holds"
    );
    assert_eq!(
        counting.stores(),
        writes,
        "nothing was written under the deleted id"
    );
}

#[tokio::test(start_paused = true)]
async fn a_record_that_cannot_be_read_takes_no_late_result_without_an_atomic_check() {
    let flaky = Arc::new(FlakyStorage::new());
    let storage: Arc<dyn ResponseStorage> = flaky.clone();
    let request = store_queued(&storage, "resp_1").await;
    let response = completed_after_queued("resp_1", &request);
    set_stored_status(&storage, "resp_1", "cancelled", None, None)
        .await
        .unwrap();
    let landed_before = flaky.stores_landed();
    let calls_before = flaky.calls();
    flaky.fail_reads();
    super::super::utils::persist_response_if_needed(
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        storage,
        std::borrow::Cow::Borrowed(&response),
        &request,
        None,
        None,
    )
    .await
    .expect("nothing is reported to the caller here");
    assert_eq!(
        flaky.stores_landed(),
        landed_before,
        "no late result was written over the record that could not be read"
    );
    assert!(
        flaky.calls() - calls_before > TERMINAL_WRITE_RETRIES as usize,
        "the read was retried for the terminal write window: {} calls",
        flaky.calls() - calls_before
    );
    let stored = flaky
        .inner
        .get_response(&ResponseId::from("resp_1"))
        .await
        .unwrap()
        .expect("the record is still there");
    assert_eq!(stored.raw_response["status"], "cancelled");
}

async fn work_holding<const N: usize>() -> Result<(), Value> {
    let room = [0u8; N];
    tokio::task::yield_now().await;
    std::hint::black_box(&room);
    Ok(())
}

fn stream_task_size<F>(work: F) -> usize
where
    F: Future<Output = Result<(), Value>>,
{
    let registry = Arc::new(BackgroundResponses::new(1));
    let slot = registry.admit("resp_1").unwrap();
    let task = BackgroundStream::new(slot).run(storage(), None, work);
    size_of_val(&task)
}

#[test]
fn a_streams_task_holds_its_work_once() {
    let (small, large) = (work_holding::<1024>(), work_holding::<8192>());
    assert!(size_of_val(&large) >= 8192);
    assert_eq!(
        stream_task_size(small),
        stream_task_size(large),
        "the task of a streamed background response does not grow with its work"
    );
}

fn failed_response_with_output(id: &str, request: &ResponsesRequest) -> ResponsesResponse {
    let mut response = completed_response(id, request);
    response.status = ResponseStatus::Failed;
    response.error = Some(json!({
        "code": "model_not_found",
        "message": "Model not found",
    }));
    response
}

#[tokio::test]
async fn a_work_finishes_its_linking_after_the_watch_reads_its_own_failed_result() {
    let storage = storage();
    let request = store_queued(&storage, "resp_failed_own").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_failed_own").unwrap();
    let (gate_tx, gate_rx) = oneshot::channel::<()>();
    let (linked_tx, linked_rx) = oneshot::channel::<()>();
    let work = {
        let storage = storage.clone();
        async move {
            store_record(
                &storage,
                &failed_response_with_output("resp_failed_own", &request),
                &request,
                None,
                None,
            )
            .await
            .unwrap();
            if gate_rx.await.is_ok() {
                let _ = linked_tx.send(());
            }
            Ok(())
        }
    };
    let watch = Duration::from_millis(20);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(storage.clone(), None, slot, work, watch));
    wait_for_status(&storage, "resp_failed_own", "failed").await;
    tokio::time::sleep(watch * 4).await;
    let _ = gate_tx.send(());
    task.await.unwrap();
    assert!(
        linked_rx.await.is_ok(),
        "linking after the run's own failed write with output items must run to completion"
    );
    assert_eq!(stored_status(&storage, "resp_failed_own").await, "failed");
    assert_eq!(registry.in_flight(), 0);

    store_queued(&storage, "resp_failed_ext").await;
    let slot = registry.admit("resp_failed_ext").unwrap();
    let (work, dropped_rx) = pending_work();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(storage.clone(), None, slot, work, watch));
    wait_for_status(&storage, "resp_failed_ext", "in_progress").await;
    set_stored_status(
        &storage,
        "resp_failed_ext",
        "failed",
        Some(json!({"code": "server_error", "message": "closed elsewhere"})),
        None,
    )
    .await
    .unwrap();
    let started = tokio::time::Instant::now();
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("external failed close ends the run")
        .unwrap();
    dropped_rx.await.expect("work dropped");
    assert!(
        started.elapsed() < terminal_write_window(watch),
        "external failed close without output items must drop before the linking window: {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn a_work_that_never_ends_after_its_own_failed_result_is_dropped_at_the_windows_end() {
    let storage = storage();
    let request = store_queued(&storage, "resp_failed_hang").await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_failed_hang").unwrap();
    let (dropped_tx, dropped_rx) = oneshot::channel::<()>();
    let flag = DropFlag(Some(dropped_tx));
    let work = {
        let storage = storage.clone();
        async move {
            let _flag = flag;
            store_record(
                &storage,
                &failed_response_with_output("resp_failed_hang", &request),
                &request,
                None,
                None,
            )
            .await
            .unwrap();
            std::future::pending::<()>().await;
            Ok(())
        }
    };
    let watch = Duration::from_millis(10);
    let started = tokio::time::Instant::now();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let task = tokio::spawn(drive_watching(storage.clone(), None, slot, work, watch));
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("the run ends at the window's end")
        .unwrap();
    dropped_rx.await.expect("the work was dropped");
    assert!(
        started.elapsed() >= terminal_write_window(watch),
        "dropped no sooner than the window: {:?}",
        started.elapsed()
    );
    assert_eq!(stored_status(&storage, "resp_failed_hang").await, "failed");
    assert_eq!(registry.in_flight(), 0);
}

enum WriteAction {
    Fail(ResponseStorageError),
    FailGated {
        reached: oneshot::Sender<()>,
        release: oneshot::Receiver<()>,
    },
    CommitThenTimeout(Duration),
    CloseExternallyThenForward(String),
}

enum ExpireAction {
    Fail(ResponseStorageError),
    Delay(Duration),
}

struct ScriptedUnstoredStorage {
    inner: MemoryResponseStorage,
    read_failures: AtomicUsize,
    read_calls: AtomicUsize,
    fail_read_on_call: AtomicUsize,
    write_actions: Mutex<std::collections::VecDeque<WriteAction>>,
    update_attempts: AtomicUsize,
    reject_output_writes: AtomicBool,
    rejected_attempts: AtomicUsize,
    expirations: Mutex<Vec<(String, Duration)>>,
    expire_actions: Mutex<std::collections::VecDeque<ExpireAction>>,
    expire_attempts: AtomicUsize,
    delete_failures: AtomicUsize,
    expire_contexts: Mutex<Vec<Option<String>>>,
    delete_contexts: Mutex<Vec<Option<String>>>,
    deadlines: Arc<Mutex<HashMap<String, tokio::time::Instant>>>,
}

impl ScriptedUnstoredStorage {
    fn new() -> Self {
        Self {
            inner: MemoryResponseStorage::new(),
            read_failures: AtomicUsize::new(0),
            read_calls: AtomicUsize::new(0),
            fail_read_on_call: AtomicUsize::new(0),
            write_actions: Mutex::new(std::collections::VecDeque::new()),
            update_attempts: AtomicUsize::new(0),
            reject_output_writes: AtomicBool::new(false),
            rejected_attempts: AtomicUsize::new(0),
            expirations: Mutex::new(Vec::new()),
            expire_actions: Mutex::new(std::collections::VecDeque::new()),
            expire_attempts: AtomicUsize::new(0),
            delete_failures: AtomicUsize::new(0),
            expire_contexts: Mutex::new(Vec::new()),
            delete_contexts: Mutex::new(Vec::new()),
            deadlines: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn share_backend(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            deadlines: Arc::clone(&self.deadlines),
            ..Self::new()
        }
    }

    fn fail_reads(&self, count: usize) {
        self.read_failures.store(count, Ordering::SeqCst);
    }

    fn fail_read_on_nth_call(&self, n: usize) {
        self.read_calls.store(0, Ordering::SeqCst);
        self.fail_read_on_call.store(n, Ordering::SeqCst);
    }

    fn fail_deletes(&self, count: usize) {
        self.delete_failures.store(count, Ordering::SeqCst);
    }

    fn push_write_action(&self, action: WriteAction) {
        self.write_actions.lock().push_back(action);
    }

    fn push_expire_action(&self, action: ExpireAction) {
        self.expire_actions.lock().push_back(action);
    }

    fn reject_output_writes(&self) {
        self.reject_output_writes.store(true, Ordering::SeqCst);
    }

    fn update_attempts(&self) -> usize {
        self.update_attempts.load(Ordering::SeqCst)
    }

    fn rejected_attempts(&self) -> usize {
        self.rejected_attempts.load(Ordering::SeqCst)
    }

    fn expire_attempts(&self) -> usize {
        self.expire_attempts.load(Ordering::SeqCst)
    }

    fn expirations(&self) -> Vec<(String, Duration)> {
        self.expirations.lock().clone()
    }

    fn deadline(&self, id: &str) -> Option<tokio::time::Instant> {
        self.deadlines.lock().get(id).copied()
    }
}

response_storage_over! {
    ScriptedUnstoredStorage.inner;
    passes store_response, store_response_if_open, list_identifier_responses, delete_identifier_responses;
    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> Result<Option<StoredResponse>, ResponseStorageError> {
        let call = self.read_calls.fetch_add(1, Ordering::SeqCst) + 1;
        let target = self.fail_read_on_call.load(Ordering::SeqCst);
        if target > 0 && call == target {
            self.fail_read_on_call.store(0, Ordering::SeqCst);
            return Err(ResponseStorageError::Unavailable(
                "injected read failure".to_string(),
            ));
        }
        let left = self.read_failures.load(Ordering::SeqCst);
        if left > 0 {
            self.read_failures.store(left - 1, Ordering::SeqCst);
            return Err(ResponseStorageError::Unavailable(
                "read connection refused".to_string(),
            ));
        }
        self.inner.get_response(response_id).await
    }

    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: Value,
    ) -> Result<ConditionalStore, ResponseStorageError> {
        self.update_attempts.fetch_add(1, Ordering::SeqCst);
        if self.reject_output_writes.load(Ordering::SeqCst)
            && raw_response["output"]
                .as_array()
                .is_some_and(|items| !items.is_empty())
        {
            self.rejected_attempts.fetch_add(1, Ordering::SeqCst);
            return Err(ResponseStorageError::Rejected(
                "hook rejected generated output".to_string(),
            ));
        }
        let action = self.write_actions.lock().pop_front();
        match action {
            Some(WriteAction::Fail(err)) => Err(err),
            Some(WriteAction::FailGated { reached, release }) => {
                let _ = reached.send(());
                let _ = release.await;
                Err(ResponseStorageError::Unavailable(
                    "connection refused".to_string(),
                ))
            }
            Some(WriteAction::CommitThenTimeout(delay)) => {
                let _ = self
                    .inner
                    .update_response_object_if_open(id, raw_response)
                    .await?;
                tokio::time::sleep(delay).await;
                Err(ResponseStorageError::Timeout(
                    "index refresh timed out".to_string(),
                ))
            }
            Some(WriteAction::CloseExternallyThenForward(status)) => {
                if let Some(existing) = self.inner.get_response(id).await? {
                    let closed = with_status(existing.raw_response, &status, None);
                    let _ = self.inner.update_response_object_if_open(id, closed).await?;
                }
                self.inner.update_response_object_if_open(id, raw_response).await
            }
            None => self.inner.update_response_object_if_open(id, raw_response).await,
        }
    }

    async fn expire_response(
        &self,
        response_id: &ResponseId,
        after: Duration,
    ) -> Result<(), ResponseStorageError> {
        self.expire_attempts.fetch_add(1, Ordering::SeqCst);
        self.expire_contexts.lock().push(
            current_request_context().and_then(|ctx| ctx.get("x-tenant").map(str::to_string)),
        );
        let action = self.expire_actions.lock().pop_front();
        match action {
            Some(ExpireAction::Fail(err)) => return Err(err),
            Some(ExpireAction::Delay(delay)) => tokio::time::sleep(delay).await,
            None => {}
        }
        let requested = tokio::time::Instant::now() + after;
        {
            let mut deadlines = self.deadlines.lock();
            let entry = deadlines.entry(response_id.0.clone()).or_insert(requested);
            if requested < *entry {
                *entry = requested;
            }
        }
        self.expirations.lock().push((response_id.0.clone(), after));
        self.inner.expire_response(response_id, after).await
    }

    async fn delete_response(
        &self,
        response_id: &ResponseId,
    ) -> Result<(), ResponseStorageError> {
        self.delete_contexts.lock().push(
            current_request_context().and_then(|ctx| ctx.get("x-tenant").map(str::to_string)),
        );
        let left = self.delete_failures.load(Ordering::SeqCst);
        if left > 0 {
            self.delete_failures.store(left - 1, Ordering::SeqCst);
            return Err(ResponseStorageError::Unavailable(
                "delete connection refused".to_string(),
            ));
        }
        self.inner.delete_response(response_id).await
    }
}

async fn queue_unstored(scripted: &Arc<ScriptedUnstoredStorage>) -> Arc<dyn ResponseStorage> {
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    let request = unstored_request();
    let queued = queued_response("resp_u", &request);
    store_record(&storage, &queued, &request, None, None)
        .await
        .unwrap();
    storage
}

async fn drive_unstored<F>(scripted: &Arc<ScriptedUnstoredStorage>, work: F)
where
    F: Future<Output = Result<(), Value>>,
{
    let storage = queue_unstored(scripted).await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    drive(storage, None, slot, work).await;
}

async fn finish_as(scripted: Arc<ScriptedUnstoredStorage>, status: &str) {
    let storage: Arc<dyn ResponseStorage> = scripted;
    let queued = serde_json::to_value(queued_response("resp_u", &unstored_request())).unwrap();
    let error = (status == "failed").then(|| json!({"code": "stream_error", "message": "broke"}));
    finish_unstored(&storage, "resp_u", with_status(queued, status, error), None).await;
}

fn lose_next_answer(scripted: &ScriptedUnstoredStorage) {
    scripted.push_write_action(WriteAction::CommitThenTimeout(Duration::from_secs(5)));
}

async fn expires_once(scripted: &Arc<ScriptedUnstoredStorage>, status: &str, after: Duration) {
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    tokio::task::yield_now().await;
    assert!(scripted.write_actions.lock().is_empty());
    let asked = scripted.expirations();
    assert_eq!(asked.len(), 1, "{asked:?}");
    assert_eq!(asked[0].0, "resp_u");
    assert!(
        asked[0].1 <= after && asked[0].1 + Duration::from_secs(2) >= after,
        "expected expiry within 2 s of {after:?}, got {:?}",
        asked[0].1
    );
    let deadline = scripted.deadline("resp_u").expect("deadline recorded");
    tokio::time::sleep_until(deadline - Duration::from_secs(1)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, status);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_closed_before_its_work_starts_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    lose_next_answer(&scripted);
    let cancelled = set_stored_status(&storage, "resp_u", "cancelled", None, None).await;
    assert!(cancelled.is_err());
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    drive(storage, None, slot, async { Ok(()) }).await;
    expires_once(&scripted, "cancelled", UNSTORED_RETENTION).await;
}

async fn dropped_at_its_write(status: &str, hold: Duration) -> Arc<ScriptedUnstoredStorage> {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let (returned_tx, returned_rx) = oneshot::channel::<()>();
    let work = {
        let scripted = scripted.clone();
        async move {
            scripted.push_write_action(WriteAction::CommitThenTimeout(hold));
            finish_as(scripted, status).await;
            let _ = returned_tx.send(());
            Ok(())
        }
    };
    drive_unstored(&scripted, work).await;
    assert!(returned_rx.await.is_err());
    scripted
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_the_watch_reads_closed_gets_its_expiry() {
    let scripted = dropped_at_its_write("failed", Duration::from_secs(5)).await;
    expires_once(&scripted, "failed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_the_watch_gives_up_on_gets_its_expiry() {
    let scripted = dropped_at_its_write("completed", Duration::from_secs(120)).await;
    expires_once(&scripted, "completed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_the_watch_read_closed_before_an_outage_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let store = scripted.clone();
    let work = async move {
        store.push_write_action(WriteAction::CommitThenTimeout(Duration::from_secs(3)));
        let outage = async {
            tokio::time::sleep(Duration::from_millis(2500)).await;
            store.fail_reads(usize::MAX);
        };
        tokio::join!(finish_as(store.clone(), "completed"), outage);
        Ok(())
    };
    drive_unstored(&scripted, work).await;
    scripted.fail_reads(0);
    expires_once(&scripted, "completed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_a_retried_close_reads_closed_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let store = scripted.clone();
    let work = async move {
        lose_next_answer(&store);
        Err(json!({"code": "tool_loop_error", "message": "broke"}))
    };
    drive_unstored(&scripted, work).await;
    expires_once(&scripted, "failed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_the_retried_fallback_reads_closed_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let store = scripted.clone();
    let work = async move {
        lose_next_answer(&store);
        Ok(())
    };
    drive_unstored(&scripted, work).await;
    expires_once(&scripted, "failed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_the_fallback_finds_closed_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let store = scripted.clone();
    let work = async move {
        store.push_write_action(WriteAction::CommitThenTimeout(Duration::from_secs(1)));
        let storage: Arc<dyn ResponseStorage> = store;
        let _lost = set_stored_status(&storage, "resp_u", "completed", None, None).await;
        Ok(())
    };
    drive_unstored(&scripted, work).await;
    expires_once(&scripted, "completed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_cancelled_without_a_run_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = BackgroundResponses::new(4);

    lose_next_answer(&scripted);
    let first = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
    tokio::task::yield_now().await;
    assert!(scripted.expirations().is_empty());

    let retry = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(retry.status(), StatusCode::OK);
    expires_once(&scripted, "cancelled", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_cancelled_concurrently_without_a_run_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = BackgroundResponses::new(4);

    scripted.push_write_action(WriteAction::CloseExternallyThenForward(
        "cancelled".to_string(),
    ));
    let answer = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(answer.status(), StatusCode::OK);
    expires_once(&scripted, "cancelled", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_cancelled_without_a_run_retires_on_first_visible_read_before_second_read_fails(
) {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = BackgroundResponses::new(4);

    lose_next_answer(&scripted);
    let first = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(first.status(), StatusCode::SERVICE_UNAVAILABLE);
    tokio::task::yield_now().await;
    assert!(scripted.expirations().is_empty());

    scripted.fail_read_on_nth_call(2);
    let retry = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(retry.status(), StatusCode::SERVICE_UNAVAILABLE);
    expires_once(&scripted, "cancelled", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_cancel_retirement_preserves_task_local_request_context() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = BackgroundResponses::new(4);

    lose_next_answer(&scripted);
    let _ = set_stored_status(&storage, "resp_u", "cancelled", None, None).await;
    let mut ctx = StorageRequestContext::new();
    ctx.set("x-tenant", "alpha");
    let answer =
        with_request_context(ctx, cancel_with(&registry, &storage, None, None, "resp_u")).await;
    assert_eq!(answer.status(), StatusCode::OK);
    tokio::time::sleep(UNSTORED_RETENTION + Duration::from_secs(1)).await;
    assert_eq!(
        *scripted.expire_contexts.lock(),
        vec![Some("alpha".to_string())]
    );
    assert_eq!(
        *scripted.delete_contexts.lock(),
        vec![Some("alpha".to_string())]
    );
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_closed_before_stream_failure_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    lose_next_answer(&scripted);
    assert!(
        set_stored_status(&storage, "resp_u", "cancelled", None, None)
            .await
            .is_err()
    );
    let response = close_before_stream(
        &storage,
        None,
        "resp_u",
        error::internal_error("boom", "boom"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    expires_once(&scripted, "cancelled", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_closed_by_its_own_work_gets_one_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let store = scripted.clone();
    let work = async move {
        finish_as(store, "completed").await;
        Ok(())
    };
    drive_unstored(&scripted, work).await;
    expires_once(&scripted, "completed", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_its_work_found_committed_tightens_its_expiry_to_the_write() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let started = tokio::time::Instant::now();
    let store = scripted.clone();
    let work = async move {
        lose_next_answer(&store);
        finish_as(store, "completed").await;
        Ok(())
    };
    drive_unstored(&scripted, work).await;
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;
    let tightened = UNSTORED_RETENTION - Duration::from_secs(5) - STATUS_WATCH;
    let asked = scripted.expirations();
    assert_eq!(asked.len(), 2, "{asked:?}");
    assert_eq!(asked[0].0, "resp_u");
    assert!(
        asked[0].1 <= UNSTORED_RETENTION
            && asked[0].1 + Duration::from_secs(2) >= UNSTORED_RETENTION,
        "expected first expiry near {UNSTORED_RETENTION:?}, got {:?}",
        asked[0].1
    );
    assert_eq!(asked[1], ("resp_u".to_string(), tightened));
    let expected_deadline = started + UNSTORED_RETENTION;
    assert_eq!(scripted.deadline("resp_u"), Some(expected_deadline));
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    tokio::time::sleep_until(expected_deadline - Duration::from_secs(1)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_cancelled_while_running_gets_one_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let run_storage = Arc::clone(&storage);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the background run task before finishing"
    )]
    let run = tokio::spawn(async move {
        drive(run_storage, None, slot, async move {
            let _ = started_tx.send(());
            std::future::pending::<Result<(), Value>>().await
        })
        .await;
    });
    started_rx.await.unwrap();
    let answer = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(answer.status(), StatusCode::OK);
    run.await.unwrap();
    expires_once(&scripted, "cancelled", UNSTORED_RETENTION).await;
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_observed_late_without_a_deadline_uses_completed_at_window() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    lose_next_answer(&scripted);
    let nine_min_ago = chrono::Utc::now().timestamp() - 9 * 60;
    let _ = transition(&storage, "resp_u", None, |mut raw| {
        raw["completed_at"] = json!(nine_min_ago);
        with_status(raw, "cancelled", None)
    })
    .await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    drive(storage.clone(), None, slot, async { Ok(()) }).await;
    tokio::task::yield_now().await;
    let asked = scripted.expirations();
    assert_eq!(asked.len(), 1, "{asked:?}");
    assert!(
        asked[0].1 <= Duration::from_secs(61) && asked[0].1 > Duration::from_secs(30),
        "expected remaining ~61 s window, got {:?}",
        asked[0].1
    );
    tokio::time::sleep(asked[0].1 + Duration::from_secs(1)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);

    let overdue = Arc::new(ScriptedUnstoredStorage::new());
    let o_storage = queue_unstored(&overdue).await;
    lose_next_answer(&overdue);
    let eleven_min_ago = chrono::Utc::now().timestamp() - 11 * 60;
    let _ = transition(&o_storage, "resp_u", None, |mut raw| {
        raw["completed_at"] = json!(eleven_min_ago);
        with_status(raw, "cancelled", None)
    })
    .await;
    let slot2 = registry.admit("resp_u").unwrap();
    drive(o_storage.clone(), None, slot2, async { Ok(()) }).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(
        overdue.expirations(),
        [("resp_u".to_string(), Duration::ZERO)]
    );
    assert_eq!(stored_raw(&o_storage, "resp_u").await, Value::Null);

    for (id, raw, min_s, max_s) in [
        (
            "resp_edge_60",
            json!({"store": false, "status": "cancelled", "completed_at": chrono::Utc::now().timestamp() - 60}),
            530,
            541,
        ),
        (
            "resp_edge_none",
            json!({"store": false, "status": "cancelled"}),
            600,
            600,
        ),
        (
            "resp_edge_future",
            json!({"store": false, "status": "cancelled", "completed_at": chrono::Utc::now().timestamp() + 60}),
            600,
            600,
        ),
    ] {
        let edge = Arc::new(ScriptedUnstoredStorage::new());
        let e_storage: Arc<dyn ResponseStorage> = edge.clone();
        retire_observed(&e_storage, None, id, &raw);
        tokio::task::yield_now().await;
        let asked = edge.expirations();
        assert_eq!(asked.len(), 1, "{id}: {asked:?}");
        assert!(
            (min_s..=max_s).contains(&asked[0].1.as_secs()),
            "{id}: got {:?}",
            asked[0].1
        );
    }
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_slow_expire_does_not_delay_deletion_past_retire_at() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let closed = json!({"store": false, "status": "cancelled"});
    scripted.push_expire_action(ExpireAction::Delay(Duration::from_secs(120)));
    retire_unstored(&storage, None, "resp_u", &closed, Duration::from_secs(10));
    tokio::time::sleep(Duration::from_secs(9)).await;
    assert!(stored_raw(&storage, "resp_u").await.is_object());
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_retries_transient_expire_failures_until_recovery() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    for err in [
        ResponseStorageError::Unavailable("blip 1".to_string()),
        ResponseStorageError::Timeout("blip 2".to_string()),
        ResponseStorageError::Unavailable("blip 3".to_string()),
    ] {
        scripted.push_expire_action(ExpireAction::Fail(err));
    }
    let closed = json!({"store": false, "status": "completed"});
    retire_unstored(&storage, None, "resp_u", &closed, UNSTORED_RETENTION);
    tokio::time::sleep(Duration::from_secs(15)).await;
    assert_eq!(scripted.expire_attempts(), 4);
    let remaining = UNSTORED_RETENTION - Duration::from_secs(14);
    assert_eq!(scripted.expirations(), [("resp_u".to_string(), remaining)]);
    let deadline = scripted.deadline("resp_u").expect("deadline recorded");
    tokio::time::sleep_until(deadline - Duration::from_secs(1)).await;
    assert!(stored_raw(&storage, "resp_u").await.is_object());
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_stops_retrying_permanent_expire_error_and_still_deletes() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    scripted.push_expire_action(ExpireAction::Fail(ResponseStorageError::StorageError(
        "wrongtype".to_string(),
    )));
    let closed = json!({"store": false, "status": "cancelled"});
    retire_unstored(&storage, None, "resp_u", &closed, UNSTORED_RETENTION);
    tokio::time::sleep(UNSTORED_RETENTION - Duration::from_secs(1)).await;
    assert_eq!(scripted.expire_attempts(), 1);
    assert!(stored_raw(&storage, "resp_u").await.is_object());
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_caps_expire_retries_before_retire_at_and_still_deletes() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    for _ in 0..32 {
        scripted.push_expire_action(ExpireAction::Fail(ResponseStorageError::Unavailable(
            "still down".to_string(),
        )));
    }
    let closed = json!({"store": false, "status": "cancelled"});
    retire_unstored(&storage, None, "resp_u", &closed, UNSTORED_RETENTION);
    tokio::time::sleep(UNSTORED_RETENTION - Duration::from_secs(1)).await;
    assert_eq!(scripted.expire_attempts(), 14);
    assert!(stored_raw(&storage, "resp_u").await.is_object());
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
    tokio::time::sleep(Duration::from_secs(120)).await;
    assert_eq!(scripted.expire_attempts(), 14);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_retries_transient_delete_failures_after_window() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    scripted.fail_deletes(2);
    let closed = json!({"store": false, "status": "cancelled"});
    retire_unstored(&storage, None, "resp_u", &closed, Duration::from_secs(10));
    tokio::time::sleep(Duration::from_secs(11)).await;
    assert!(stored_raw(&storage, "resp_u").await.is_object());
    tokio::time::sleep(Duration::from_secs(10)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_overdue_starts_delete_immediately_and_bounds_delayed_zero_ttl_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    lose_next_answer(&scripted);
    let eleven_min_ago = chrono::Utc::now().timestamp() - 11 * 60;
    let _ = transition(&storage, "resp_u", None, |mut raw| {
        raw["completed_at"] = json!(eleven_min_ago);
        with_status(raw, "cancelled", None)
    })
    .await;
    scripted.push_expire_action(ExpireAction::Delay(Duration::from_secs(5)));
    scripted.fail_deletes(usize::MAX);
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    drive(storage.clone(), None, slot, async { Ok(()) }).await;
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;
    assert_eq!(scripted.delete_contexts.lock().len(), 1);
    assert!(scripted.expirations().is_empty());

    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(
        scripted.expirations(),
        [("resp_u".to_string(), Duration::ZERO)]
    );
    assert!(scripted.deadline("resp_u").is_some());
    assert!(stored_raw(&storage, "resp_u").await.is_object());

    // A hung overdue zero-TTL expiry is still bounded and releases its timer slot.
    let hung = Arc::new(ScriptedUnstoredStorage::new());
    let h_storage = queue_unstored(&hung).await;
    let closed = json!({"store": false, "status": "cancelled"});
    hung.push_expire_action(ExpireAction::Delay(Duration::from_secs(120)));
    hung.fail_deletes(usize::MAX);
    retire_unstored(&h_storage, None, "resp_u", &closed, Duration::ZERO);
    tokio::time::sleep(terminal_write_window(STATUS_WATCH) + Duration::from_secs(2)).await;
    assert!(hung.expirations().is_empty());
    retire_unstored(&h_storage, None, "resp_u", &closed, Duration::ZERO);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(hung.expirations(), [("resp_u".to_string(), Duration::ZERO)]);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_tightened_to_overdue_during_retry_backoff_runs_zero_ttl_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let closed = json!({"store": false, "status": "cancelled"});
    scripted.push_expire_action(ExpireAction::Fail(ResponseStorageError::Unavailable(
        "blip".to_string(),
    )));
    scripted.push_expire_action(ExpireAction::Delay(Duration::from_secs(5)));
    scripted.fail_deletes(usize::MAX);
    retire_unstored(&storage, None, "resp_u", &closed, UNSTORED_RETENTION);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(scripted.expire_attempts(), 1);
    assert!(scripted.expirations().is_empty());

    retire_unstored(&storage, None, "resp_u", &closed, Duration::ZERO);
    tokio::task::yield_now().await;
    tokio::task::yield_now().await;
    assert_eq!(scripted.delete_contexts.lock().len(), 1);
    assert!(scripted.expirations().is_empty());

    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(
        scripted.expirations(),
        [("resp_u".to_string(), Duration::ZERO)]
    );
    assert!(scripted.deadline("resp_u").is_some());
}

struct OnDrop<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_cancelled_and_dropped_during_settle_still_gets_its_expiry() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let run_storage = Arc::clone(&storage);
    let work_scripted = Arc::clone(&scripted);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the background run task before finishing"
    )]
    let run = tokio::spawn(async move {
        drive(run_storage, None, slot, async move {
            let on_cancel = Arc::clone(&work_scripted);
            let _arm = OnDrop(Some(move || on_cancel.fail_reads(usize::MAX)));
            work_scripted
                .push_write_action(WriteAction::CommitThenTimeout(Duration::from_secs(120)));
            let _ = started_tx.send(());
            finish_as(work_scripted, "completed").await;
            Ok(())
        })
        .await;
    });

    started_rx.await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    assert!(scripted.expirations().is_empty());

    let dropped = tokio::time::timeout(
        Duration::from_millis(100),
        cancel_with(&registry, &storage, None, None, "resp_u"),
    )
    .await;
    assert!(dropped.is_err());

    run.await.unwrap();
    scripted.fail_reads(0);
    let asked = scripted.expirations();
    assert_eq!(asked.len(), 1, "{asked:?}");
    let deadline = scripted.deadline("resp_u").expect("deadline recorded");
    tokio::time::sleep_until(deadline - Duration::from_secs(1)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_local_run_supplies_missing_context_without_extending_deadline() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let mut run_ctx = StorageRequestContext::new();
    run_ctx.set("x-tenant", "run-tenant");
    let run_storage = Arc::clone(&storage);
    let work_scripted = Arc::clone(&scripted);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the background run task before finishing"
    )]
    let run = tokio::spawn(async move {
        drive(run_storage, Some(run_ctx), slot, async move {
            let on_cancel = Arc::clone(&work_scripted);
            let _arm = OnDrop(Some(move || on_cancel.fail_reads(3)));
            work_scripted
                .push_write_action(WriteAction::CommitThenTimeout(Duration::from_secs(120)));
            let _ = started_tx.send(());
            finish_as(work_scripted, "completed").await;
            Ok(())
        })
        .await;
    });

    started_rx.await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    assert!(scripted.expirations().is_empty());

    let answer = cancel_with(&registry, &storage, None, None, "resp_u").await;
    assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
    tokio::task::yield_now().await;
    let claimed_deadline = scripted.deadline("resp_u").expect("cancel claimed timer");
    assert_eq!(*scripted.expire_contexts.lock(), vec![None]);

    run.await.unwrap();
    assert_eq!(scripted.deadline("resp_u"), Some(claimed_deadline));
    assert_eq!(scripted.expirations().len(), 1);

    tokio::time::sleep_until(claimed_deadline - Duration::from_secs(1)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
    assert_eq!(
        *scripted.delete_contexts.lock(),
        vec![Some("run-tenant".to_string())]
    );
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_local_run_upgrades_partial_cancel_context_on_successful_settlement() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage = queue_unstored(&scripted).await;
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    let (started_tx, started_rx) = oneshot::channel::<()>();
    let mut run_ctx = StorageRequestContext::new();
    run_ctx.set("x-user", "u1");
    run_ctx.set("x-tenant", "run-tenant");
    let run_storage = Arc::clone(&storage);
    let work_scripted = Arc::clone(&scripted);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the background run task before finishing"
    )]
    let run = tokio::spawn(async move {
        drive(run_storage, Some(run_ctx), slot, async move {
            let on_cancel = Arc::clone(&work_scripted);
            let _arm = OnDrop(Some(move || on_cancel.fail_reads(1)));
            work_scripted
                .push_write_action(WriteAction::CommitThenTimeout(Duration::from_secs(120)));
            let _ = started_tx.send(());
            finish_as(work_scripted, "completed").await;
            Ok(())
        })
        .await;
    });

    started_rx.await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    assert!(scripted.expirations().is_empty());

    let mut cancel_ctx = StorageRequestContext::new();
    cancel_ctx.set("x-user", "u1");
    let before_cancel = tokio::time::Instant::now();
    let answer = with_request_context(
        cancel_ctx,
        cancel_with(&registry, &storage, None, None, "resp_u"),
    )
    .await;
    assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
    assert!(before_cancel.elapsed() < CANCEL_SETTLE);
    run.await.unwrap();

    let claimed_deadline = scripted.deadline("resp_u").expect("cancel claimed timer");
    assert_eq!(*scripted.expire_contexts.lock(), vec![None]);
    assert_eq!(scripted.expirations().len(), 1);
    assert!(claimed_deadline <= before_cancel + UNSTORED_RETENTION + Duration::from_secs(1));

    tokio::time::sleep_until(claimed_deadline - Duration::from_secs(1)).await;
    assert_eq!(stored_status(&storage, "resp_u").await, "completed");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(stored_raw(&storage, "resp_u").await, Value::Null);
    assert_eq!(
        *scripted.delete_contexts.lock(),
        vec![Some("run-tenant".to_string())]
    );

    // An incompatible superset with a different value for an existing key must not replace it.
    let mismatch = Arc::new(ScriptedUnstoredStorage::new());
    let m_storage = queue_unstored(&mismatch).await;
    let closed = json!({"store": false, "status": "cancelled"});
    let mut first = StorageRequestContext::new();
    first.set("x-user", "u1");
    let mut conflicting = StorageRequestContext::new();
    conflicting.set("x-user", "u2");
    conflicting.set("x-tenant", "wrong-tenant");
    retire_unstored(
        &m_storage,
        Some(first),
        "resp_u",
        &closed,
        Duration::from_secs(10),
    );
    retire_unstored(
        &m_storage,
        Some(conflicting),
        "resp_u",
        &closed,
        Duration::from_secs(20),
    );
    tokio::time::sleep(Duration::from_secs(11)).await;
    assert_eq!(*mismatch.delete_contexts.lock(), vec![None]);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_read_closed_late_never_extends_shared_deadline() {
    let closer = Arc::new(ScriptedUnstoredStorage::new());
    let reader = Arc::new(closer.share_backend());
    let closing: Arc<dyn ResponseStorage> = closer.clone();
    let reading: Arc<dyn ResponseStorage> = reader.clone();

    let request = unstored_request();
    let queued = queued_response("resp_u", &request);
    store_record(&closing, &queued, &request, None, None)
        .await
        .unwrap();
    let nine_min_ago = chrono::Utc::now().timestamp() - 9 * 60;
    let closed = transition(&closing, "resp_u", None, |mut raw| {
        raw["completed_at"] = json!(nine_min_ago);
        with_status(raw, "cancelled", None)
    })
    .await
    .unwrap();
    assert!(matches!(closed, Transition::Moved(_)));
    tokio::task::yield_now().await;
    let first_deadline = closer.deadline("resp_u").expect("closer set deadline");

    tokio::time::sleep(Duration::from_secs(9 * 60)).await;
    reader.push_expire_action(ExpireAction::Delay(Duration::from_secs(30)));
    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u").unwrap();
    drive(reading.clone(), None, slot, async { Ok(()) }).await;
    tokio::time::sleep(Duration::from_secs(35)).await;

    assert_eq!(
        closer.expirations(),
        [("resp_u".to_string(), UNSTORED_RETENTION)]
    );
    let reader_asked = reader.expirations();
    assert_eq!(reader_asked.len(), 1, "{reader_asked:?}");
    assert_eq!(reader_asked[0].0, "resp_u");
    assert!(
        reader_asked[0].1 <= Duration::from_secs(61) && reader_asked[0].1 > Duration::from_secs(30),
        "expected remaining ~61 s window, got {:?}",
        reader_asked[0].1
    );
    assert_eq!(reader.deadline("resp_u"), Some(first_deadline));
    tokio::time::sleep(Duration::from_secs(26)).await;
    assert_eq!(stored_raw(&reading, "resp_u").await, Value::Null);
}

#[tokio::test(start_paused = true)]
async fn an_unstored_record_gets_a_timer_again_after_its_timer_ended() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    let closed = json!({"store": false, "status": "cancelled"});
    for asked in 1..=2 {
        retire_unstored(&storage, None, "resp_u", &closed, Duration::ZERO);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(scripted.expirations().len(), asked);
    }
}

#[tokio::test(start_paused = true)]
async fn an_unstored_failed_background_response_retries_transient_store_errors() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    let request = unstored_request();
    store_record(
        &storage,
        &queued_response("resp_u_fail", &request),
        &request,
        None,
        None,
    )
    .await
    .unwrap();

    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u_fail").unwrap();
    let scripted_work = scripted.clone();
    let store_work = storage.clone();
    let req_work = request.clone();
    let before = Arc::new(AtomicUsize::new(0));
    let before_work = before.clone();
    drive(storage.clone(), None, slot, async move {
        before_work.store(scripted_work.update_attempts(), Ordering::SeqCst);
        scripted_work.push_write_action(WriteAction::Fail(ResponseStorageError::Unavailable(
            "connection refused".to_string(),
        )));
        scripted_work.push_write_action(WriteAction::Fail(ResponseStorageError::Timeout(
            "write timed out".to_string(),
        )));
        let failed = failed_response_with_output("resp_u_fail", &req_work);
        super::super::utils::persist_response_if_needed(
            Arc::new(smg_data_connector::MemoryConversationStorage::new()),
            Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
            store_work,
            std::borrow::Cow::Owned(failed),
            &req_work,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            scripted_work.update_attempts() - before_work.load(Ordering::SeqCst),
            3,
            "finish_unstored must make 3 conditional-write attempts across 2 transient failures"
        );
        Ok(())
    })
    .await;

    let raw = stored_raw(&storage, "resp_u_fail").await;
    assert_eq!(raw["status"], "failed", "{raw}");
    assert_eq!(
        raw["error"]["code"], "model_not_found",
        "unstored background response must preserve the original error after retrying transient store errors: {raw}"
    );
    assert_eq!(raw["store"], false, "{raw}");
    assert_eq!(
        scripted.update_attempts() - before.load(Ordering::SeqCst),
        3,
        "drive fallback must not rewrite after finish_unstored succeeded"
    );
    assert_eq!(registry.in_flight(), 0);

    tokio::time::sleep(UNSTORED_RETENTION + Duration::from_secs(1)).await;
    assert_eq!(
        stored_raw(&storage, "resp_u_fail").await,
        Value::Null,
        "retried unstored record is retired after its polling window"
    );

    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    store_record(
        &storage,
        &queued_response("resp_u_cancel", &request),
        &request,
        None,
        None,
    )
    .await
    .unwrap();
    let (reached_tx, reached_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    scripted.push_write_action(WriteAction::FailGated {
        reached: reached_tx,
        release: release_rx,
    });
    let raw_failed =
        serde_json::to_value(failed_response_with_output("resp_u_cancel", &request)).unwrap();
    let finish_store = storage.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let finish_task = tokio::spawn(async move {
        finish_unstored(&finish_store, "resp_u_cancel", raw_failed, None).await;
    });
    reached_rx
        .await
        .expect("attempt 1 reaches update_response_object_if_open while record is open");
    assert_eq!(scripted.update_attempts(), 1);
    let inner_store: Arc<dyn ResponseStorage> = Arc::new(scripted.inner.clone());
    assert_eq!(stored_status(&inner_store, "resp_u_cancel").await, "queued");
    let _ = set_stored_status(&inner_store, "resp_u_cancel", "cancelled", None, None)
        .await
        .unwrap();
    let _ = release_tx.send(());
    finish_task.await.unwrap();
    tokio::task::yield_now().await;
    assert!(
        scripted.expirations().is_empty(),
        "a record cancelled between attempts keeps its closer's deadline: {:?}",
        scripted.expirations()
    );
    assert_eq!(
        stored_status(&storage, "resp_u_cancel").await,
        "cancelled",
        "retried finish_unstored must not overwrite a record cancelled between attempts"
    );
    assert_eq!(
        scripted.update_attempts(),
        1,
        "retry must stop on reading cancelled without a second conditional write"
    );
}

#[tokio::test(start_paused = true)]
async fn finish_unstored_does_not_retry_rejected_writes() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    scripted.reject_output_writes();
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    let request = unstored_request();
    store_record(
        &storage,
        &queued_response("resp_u_reject", &request),
        &request,
        None,
        None,
    )
    .await
    .unwrap();

    let registry = Arc::new(BackgroundResponses::new(4));
    let slot = registry.admit("resp_u_reject").unwrap();
    let store_work = storage.clone();
    let req_work = request.clone();
    let started = tokio::time::Instant::now();
    drive(storage.clone(), None, slot, async move {
        let failed = failed_response_with_output("resp_u_reject", &req_work);
        super::super::utils::persist_response_if_needed(
            Arc::new(smg_data_connector::MemoryConversationStorage::new()),
            Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
            store_work,
            std::borrow::Cow::Owned(failed),
            &req_work,
            None,
            None,
        )
        .await
        .unwrap();
        Ok(())
    })
    .await;

    assert_eq!(
        scripted.rejected_attempts(),
        1,
        "a storage-hook refusal must be submitted only once"
    );
    assert!(
        started.elapsed() < STATUS_WATCH,
        "a storage-hook refusal must not block through the retry window: {:?}",
        started.elapsed()
    );
    let raw = stored_raw(&storage, "resp_u_reject").await;
    assert_eq!(raw["status"], "failed", "{raw}");
    assert_eq!(raw["error"]["code"], "server_error", "{raw}");
    assert_eq!(registry.in_flight(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_close_retries_a_storage_error_that_is_not_an_outage() {
    let error = json!({"code": "model_not_found", "message": "Model not found"});
    let mut closed = Vec::new();
    for (id, outcome) in [
        ("resp_close_failed", Err(error)),
        ("resp_close_no_result", Ok(())),
    ] {
        let scripted = Arc::new(ScriptedUnstoredStorage::new());
        let storage: Arc<dyn ResponseStorage> = scripted.clone();
        store_queued(&storage, id).await;
        let registry = Arc::new(BackgroundResponses::new(4));
        let slot = registry.admit(id).unwrap();
        drive(storage.clone(), None, slot, async move {
            scripted.push_write_action(WriteAction::Fail(ResponseStorageError::StorageError(
                "statement failed".to_string(),
            )));
            outcome
        })
        .await;
        let raw = stored_raw(&storage, id).await;
        closed.push((raw["status"].clone(), raw["error"]["code"].clone()));
    }
    assert_eq!(
        closed,
        [
            (json!("failed"), json!("model_not_found")),
            (json!("failed"), json!("server_error")),
        ],
        "a failed work's close and the close of a work without a stored result both retry"
    );
}

#[tokio::test(start_paused = true)]
async fn finish_unstored_schedules_remaining_expiry_after_commit_then_timeout() {
    let scripted = Arc::new(ScriptedUnstoredStorage::new());
    let storage: Arc<dyn ResponseStorage> = scripted.clone();
    let request = unstored_request();
    store_record(
        &storage,
        &queued_response("resp_u_commit_timeout", &request),
        &request,
        None,
        None,
    )
    .await
    .unwrap();

    // Initial read fails; retry 1 commits the full result and times out during index refresh;
    // retry 2 reads Terminal and must schedule expiry for the remaining polling window.
    let timeout_delay = Duration::from_secs(5);
    scripted.fail_reads(1);
    scripted.push_write_action(WriteAction::CommitThenTimeout(timeout_delay));
    let completed =
        serde_json::to_value(completed_response("resp_u_commit_timeout", &request)).unwrap();
    finish_unstored(&storage, "resp_u_commit_timeout", completed, None).await;
    tokio::task::yield_now().await;

    assert_eq!(scripted.update_attempts(), 1);
    let expected_remaining = UNSTORED_RETENTION - timeout_delay - STATUS_WATCH;
    assert_eq!(
        scripted.expirations(),
        vec![("resp_u_commit_timeout".to_string(), expected_remaining)],
        "committed retry must schedule store expiry for the remaining polling window"
    );
    let raw = stored_raw(&storage, "resp_u_commit_timeout").await;
    assert_eq!(raw["status"], "completed", "{raw}");
    assert_eq!(raw["store"], false, "{raw}");

    tokio::time::sleep(expected_remaining - Duration::from_secs(1)).await;
    assert_eq!(
        stored_status(&storage, "resp_u_commit_timeout").await,
        "completed",
        "record stays pollable through the remaining polling window"
    );
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        stored_raw(&storage, "resp_u_commit_timeout").await,
        Value::Null,
        "record is retired once the remaining polling window elapses"
    );

    store_record(
        &storage,
        &queued_response("resp_u_ext_cancel", &request),
        &request,
        None,
        None,
    )
    .await
    .unwrap();
    let inner_store: Arc<dyn ResponseStorage> = Arc::new(scripted.inner.clone());
    let _ = set_stored_status(&inner_store, "resp_u_ext_cancel", "cancelled", None, None)
        .await
        .unwrap();
    let completed_cancel =
        serde_json::to_value(completed_response("resp_u_ext_cancel", &request)).unwrap();
    finish_unstored(&storage, "resp_u_ext_cancel", completed_cancel, None).await;
    tokio::task::yield_now().await;
    assert_eq!(
        scripted.expirations().len(),
        1,
        "external close must not reschedule store expiry"
    );
}

#[tokio::test]
async fn error_object_and_close_before_stream_preserve_gateway_error_code_without_json_body() {
    let mut response = Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .body(Body::from("worker pool unavailable"))
        .unwrap();
    error::attach_gateway_error_code(&mut response, "no_available_workers");
    let obj = error_object(response).await;
    assert_eq!(obj["code"], "no_available_workers", "{obj}");
    assert_eq!(
        obj["message"], "The response failed with HTTP 503 Service Unavailable",
        "{obj}"
    );

    let storage = storage();
    store_queued(&storage, "resp_ext_code").await;
    let mut response = Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .body(Body::from("worker pool unavailable"))
        .unwrap();
    error::attach_gateway_error_code(&mut response, "no_available_workers");
    let answer = close_before_stream(&storage, None, "resp_ext_code", response).await;
    assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&answer),
        "no_available_workers"
    );
    let raw = stored_raw(&storage, "resp_ext_code").await;
    assert_eq!(raw["status"], "failed", "{raw}");
    assert_eq!(raw["error"]["code"], "no_available_workers", "{raw}");
}

#[tokio::test]
async fn split_error_rebuilds_response_preserving_gateway_code_and_body() {
    let mut response = Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .header("x-test-header", "kept")
        .body(Body::from("worker pool unavailable"))
        .unwrap();
    error::attach_gateway_error_code(&mut response, "no_available_workers");

    let (err, rebuilt) = split_error(response).await;
    assert_eq!(err["code"], "no_available_workers", "{err}");
    assert_eq!(
        err["message"], "The response failed with HTTP 503 Service Unavailable",
        "{err}"
    );
    assert_eq!(rebuilt.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(rebuilt.headers()["x-test-header"], "kept");
    assert_eq!(
        error::extract_error_code_from_response(&rebuilt),
        "no_available_workers"
    );
    let body = to_bytes(rebuilt.into_body(), 1 << 20).await.unwrap();
    assert_eq!(body.as_ref(), b"worker pool unavailable");
}
