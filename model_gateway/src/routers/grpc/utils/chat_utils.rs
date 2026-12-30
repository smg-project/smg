//! Chat message processing, tool constraints, and shared utilities for gRPC routers.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::{Arc, OnceLock},
    time::Duration,
};

use anyhow::anyhow;
use axum::{
    http::{header::RETRY_AFTER, HeaderValue},
    response::Response,
};
use bytes::Bytes;
use llm_multimodal::{MediaPartOrder, Modality};
use llm_tokenizer::{
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateParams, IndexedMessageError, PreparedTools,
        TemplateFailure, TemplateRefusal, ThinkingKeyName,
    },
    traits::{
        ChatTemplateOutput, ControlSpan, Encoding, PromptEncoding, Tokenizer,
        ToolCallArgumentsPolicy,
    },
    StopRules, StopSequenceConfig, StopSequenceDecoder,
};
use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent},
    common::{ContentPart, FunctionCallResponse, ResponseFormat, StringOrArray, Tool, ToolChoice},
    generate::GenerateFinishReason,
    profile::ProviderProfile,
    responses::ReasoningEffort,
    UNKNOWN_MODEL_ID,
};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::{sync::Semaphore, task::yield_now};
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, error, warn};

use super::{
    isolation::unfinished,
    prepared_tools::{prepare_tools_with_calls, ForcedCalls},
};
use crate::{
    middleware::ReportedRefusal,
    observability::log_throttle::KeyedLogThrottle,
    routers::{
        common::sse,
        error,
        grpc::{
            context::{RequestContext, RequestInput, SharedComponents},
            multimodal::{anchor_rendered_markers, PlaceholderTokens},
            regular::stages::reading,
            ProcessedMessages,
        },
    },
    workflow::TokenizerLoadFailure,
};

/// Type alias for the SSE channel sender used across streaming endpoints.
///
/// Re-exports the bounded [`crate::routers::common::sse::SseSender`] so the gRPC
/// streaming paths share one definition with the rest of the gateway and cannot
/// drift back to an unbounded channel. Bounded => `send` is async and applies
/// backpressure to a slow client.
pub(crate) type SseSender = sse::SseSender;

/// The body of an SSE error event, `{"error":{"message":...,"type":...}}`
/// (with a `code` when the failure has one of its own), serialized straight
/// into its frame: the message is written through `Display` into the JSON
/// escaper, so the frame is the one allocation.
#[derive(Serialize)]
#[serde(bound = "M: fmt::Display")]
struct SseErrorFrame<'a, M: fmt::Display> {
    error: SseErrorBody<'a, M>,
}

#[derive(Serialize)]
#[serde(bound = "M: fmt::Display")]
struct SseErrorBody<'a, M: fmt::Display> {
    #[serde(serialize_with = "serialize_display")]
    message: M,
    #[serde(rename = "type")]
    error_type: &'a str,
    /// The code the HTTP answer to the same failure carries, for a failure
    /// that has one (`constraint_failed`, `reader_panicked`); absent
    /// otherwise, so the frames clients have been reading do not change.
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<&'a str>,
}

fn serialize_display<M: fmt::Display, S: serde::Serializer>(
    message: &M,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(message)
}

/// Send an SSE error event with a typed error body:
/// `data: {"error":{"message":"...","type":"..."}}\n\n`, the message
/// JSON-escaped (quotes, newlines, control characters).
///
/// `async` because the sender is bounded: awaits if the buffer is full so the
/// terminal error frame still applies backpressure rather than being dropped.
pub(crate) async fn send_error_sse(tx: &SseSender, message: impl fmt::Display, error_type: &str) {
    send_error_sse_with_code(tx, message, error_type, None).await;
}

/// [`send_error_sse`] with the failure's own `code` in the body when it has
/// one: `data: {"error":{"message":"...","type":"...","code":"..."}}\n\n`.
pub(crate) async fn send_error_sse_with_code(
    tx: &SseSender,
    message: impl fmt::Display,
    error_type: &str,
    code: Option<&str>,
) {
    const PREFIX: &[u8] = b"data: ";
    let mut frame = Vec::with_capacity(256);
    frame.extend_from_slice(PREFIX);
    let body = SseErrorFrame {
        error: SseErrorBody {
            message,
            error_type,
            code,
        },
    };
    // Unreachable in practice: a `Vec` writer never fails, and serde_json
    // panics (as `to_string` did) on a `Display` that errors rather than
    // returning the error; the fallback keeps the frame well-formed should
    // either ever change.
    if serde_json::to_writer(&mut frame, &body).is_err() {
        frame.truncate(PREFIX.len());
        frame.extend_from_slice(
            br#"{"error":{"message":"the error message could not be serialized","type":"internal_error"}}"#,
        );
    }
    frame.extend_from_slice(b"\n\n");
    let _ = tx.send(Ok(Bytes::from(frame))).await;
}

/// Resolve tokenizer from registry and cache it in request context.
///
/// This is a helper to avoid duplicating tokenizer resolution logic across
/// preparation stages (chat, generate, embedding).
///
/// Returns the tokenizer Arc, which is also cached in `ctx.state.tokenizer`.
pub(crate) fn resolve_tokenizer(
    ctx: &mut RequestContext,
    stage_name: &str,
) -> Result<Arc<dyn Tokenizer>, Box<Response>> {
    let model_id = ctx.input.model_id.as_str();
    if ctx.input.model_resolved
        && model_id != UNKNOWN_MODEL_ID
        && !ctx
            .components
            .worker_registry
            .contains_canonical_model(model_id)
    {
        debug!(function = %stage_name, model = %model_id, "Unknown model");
        return Err(Box::new(error::model_not_found(model_id)));
    }

    let tokenizer = ctx
        .components
        .tokenizer_registry
        .get(model_id)
        .ok_or_else(|| {
            let served = ctx
                .components
                .worker_registry
                .contains_canonical_model(model_id);
            let failure = ctx.components.tokenizer_load_failures.get(model_id);
            Box::new(missing_tokenizer_response(
                stage_name,
                model_id,
                served,
                ctx.components.tokenizer_autoload,
                failure.as_ref(),
            ))
        })?;

    // Cache tokenizer in context for reuse in response processing stage
    ctx.state.tokenizer = Some(tokenizer.clone());

    Ok(tokenizer)
}

/// Lines per second the tokenizer-window WARN admits per model, and the
/// models the throttle tracks: the allowance of the worker-selection
/// refusal line, for the same reason (a client retrying at once through the
/// window is one condition, not a line per request).
const TOKENIZER_NOT_READY_LINES_PER_SECOND: u32 = 10;
const TOKENIZER_NOT_READY_LOG_MODELS: usize = 64;

static TOKENIZER_NOT_READY_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    TOKENIZER_NOT_READY_LINES_PER_SECOND,
    Duration::from_secs(1),
    TOKENIZER_NOT_READY_LOG_MODELS,
);

/// The client-visible code of [`tokenizer_not_ready`].
pub(crate) const TOKENIZER_NOT_READY_CODE: &str = "tokenizer_not_ready";

/// Seconds a client is asked to wait before retrying through the window: a
/// tokenizer registration takes a fraction of a second on a warm cache.
const TOKENIZER_NOT_READY_RETRY_AFTER_SECS: u32 = 1;

/// The 503 for a served model whose tokenizer the gateway has not registered
/// yet: the window between a worker turning healthy and the end of its
/// tokenizer load, which `/readiness` reports as not ready ("tokenizer not
/// yet registered"). A planned, transient state, so the answer is the
/// retryable class with a `Retry-After`, like a pool with no available
/// worker, not a 500. One WARN per request, capped per model at
/// [`TOKENIZER_NOT_READY_LINES_PER_SECOND`] a second (the overflow is counted
/// as `suppressed` on the next admitted line); the response is marked
/// [`ReportedRefusal`], so the pipeline's and the access log's lines for it
/// stay at DEBUG (three ERROR lines per request were the storm of the 500).
/// A served model whose tokenizer load was skipped or failed for good is
/// answered [`tokenizer_load_failed`] instead.
pub(crate) fn tokenizer_not_ready(function: &str, model_id: &str) -> Response {
    let mut response = error::service_unavailable(
        TOKENIZER_NOT_READY_CODE,
        format!("Tokenizer for model '{model_id}' is not registered yet; retry shortly"),
    );
    response.headers_mut().insert(
        RETRY_AFTER,
        HeaderValue::from(TOKENIZER_NOT_READY_RETRY_AFTER_SECS),
    );
    response.extensions_mut().insert(ReportedRefusal);
    if let Some(admitted) = TOKENIZER_NOT_READY_LOG.admit(model_id) {
        warn!(
            function = %function,
            model = %model_id,
            suppressed = admitted.suppressed,
            "Tokenizer not yet registered for a served model"
        );
    }
    response
}

/// The client-visible code of [`tokenizer_load_failed`].
pub(crate) const TOKENIZER_LOAD_FAILED_CODE: &str = "tokenizer_load_failed";

/// The 503 for a served model whose tokenizer the gateway will not register
/// on its own: its load was skipped (no path to load it from) or failed for
/// good, or its tokenizer was removed, as the registration recorded for the
/// model (a load in flight is pending, not this). The envelope
/// of [`tokenizer_not_ready`] without the `Retry-After`: a retry changes
/// nothing until a tokenizer registers for the model (a worker re-registering
/// with a usable path, an operator's `POST /v1/tokenizers`), which clears
/// the record. The message names the reason class, not the path or the
/// error: the gateway's log has those, in the one line written when the
/// model entered the state, not per request. Marked [`ReportedRefusal`], so
/// the pipeline's and the access log's lines for it stay at DEBUG.
pub(crate) fn tokenizer_load_failed(
    function: &str,
    model_id: &str,
    failure: &TokenizerLoadFailure,
) -> Response {
    debug!(
        function = %function,
        model = %model_id,
        reason = failure.reason(),
        "Tokenizer load failed for a served model"
    );
    let mut response = error::service_unavailable(
        TOKENIZER_LOAD_FAILED_CODE,
        format!(
            "Tokenizer for model '{model_id}' could not be loaded: {}",
            failure.reason()
        ),
    );
    response.extensions_mut().insert(ReportedRefusal);
    response
}

/// The error for a model without a registered tokenizer: a model nobody
/// serves is the client's mistake (404); a served model whose tokenizer load
/// was skipped or failed for good, or whose tokenizer was removed, gets none
/// on its own (503 without a retry hint, [`tokenizer_load_failed`]); a
/// served model whose tokenizer the
/// gateway is still loading is not ready yet (503 with a `Retry-After`, the
/// state `/readiness` reports); a served model with no tokenizer when the
/// gateway does not load tokenizers itself (`--disable-tokenizer-autoload`)
/// is a gateway fault (500): nothing will register one.
pub(crate) fn missing_tokenizer_response(
    function: &str,
    model_id: &str,
    served: bool,
    tokenizer_autoload: bool,
    failure: Option<&TokenizerLoadFailure>,
) -> Response {
    if !served {
        debug!(function = %function, model = %model_id, "Unknown model");
        return error::model_not_found(model_id);
    }
    if let Some(failure) = failure {
        return tokenizer_load_failed(function, model_id, failure);
    }
    if tokenizer_autoload {
        return tokenizer_not_ready(function, model_id);
    }
    error!(
        function = %function,
        model = %model_id,
        "Tokenizer not found for model"
    );
    error::internal_error(
        "tokenizer_not_found",
        format!("Tokenizer not found for model: {model_id}"),
    )
}

/// Below this input size (in bytes) a prompt is tokenized on the runtime
/// thread that holds the request; from this size up the encode runs on the
/// blocking pool, bounded by [`encode_permits`], so no worker is held for
/// longer than about one request's own share of work: a single prompt by its
/// own size, a batch (a completion with several prompts, as text or as ids, a
/// tokenize call, a Decisions request's prompts and label probes) by what the
/// call has already encoded or decoded in place, through [`InPlaceBudget`]. A
/// prompt of ids counts its ids' bytes, four each. An input under the
/// break-even size ([`OFFLOAD_BREAK_EVEN_BYTES`]) never takes the pool: once
/// the call's share is spent it yields the worker instead.
///
/// The bound is where the encode outweighs its offload. An offloaded encode
/// costs the request a round trip through the pool: the pool thread's wake,
/// the request task re-scheduled through the inject queue when the encode
/// ends, and the parked worker those wakes notify. On the gateway's CPU bed
/// (the repository's `gateway-perf` cells: eight runtime threads, 500 chat
/// requests per second against scripted engines) the round trip costs the
/// same whatever the prompt's length: about 55 k instructions, 3.7 context
/// switches and, on a virtual machine, 0.25 ms of CPU time per request more
/// than the same encode in place, and the first token leaves 0.2 ms later.
/// The encode itself costs about 70 k instructions and 10-20 us per
/// kilobyte of prompt with a byte-level BPE tokenizer: from one kilobyte up
/// the work outweighs the trip in instructions, and at 16 KiB (about 3,000
/// tokens, 0.2-0.3 ms) it still holds a worker for no longer than one short
/// request's own CPU time (0.3 ms). Above that the pool takes it. The
/// earlier bound of 512 bytes charged the round trip to every ordinary
/// conversation: a system prompt and a few turns render to 1-10 KiB.
const ENCODE_OFFLOAD_MIN_BYTES: usize = 16 * 1024;

/// Below this input size the pool's round trip costs more than the work it
/// would move (the measurement above: a trip is about 55 k instructions, an
/// encode about 70 k per kilobyte), so such an input never takes the pool:
/// when the call's in-place share is spent it yields the worker once instead
/// and starts the next share.
const OFFLOAD_BREAK_EVEN_BYTES: usize = 1024;

/// Bounds how many CPU-bound encodes run concurrently on the blocking pool.
/// tokio's blocking pool is otherwise unbounded (grows to 512 threads), so under
/// a burst of large prompts the offloaded encodes would oversubscribe the CPU
/// and starve the very request runtime this offload is meant to protect. Sized
/// to the host's available parallelism.
fn encode_permits() -> &'static Semaphore {
    static SEM: OnceLock<Semaphore> = OnceLock::new();
    SEM.get_or_init(|| {
        let n = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        Semaphore::new(n)
    })
}

/// Whether a prompt of `len` bytes is encoded on the blocking pool: at or above
/// [`ENCODE_OFFLOAD_MIN_BYTES`]; a shorter one runs inline, so the offload's
/// round trip does not dominate it. The one rule [`offload`] and
/// [`encode_blocking`] read.
fn offloads(len: usize) -> bool {
    len >= ENCODE_OFFLOAD_MIN_BYTES
}

/// Run CPU-bound tokenizer work, an encode or a decode, off the async worker
/// threads so it cannot stall the runtime, bounded by [`encode_permits`] so
/// concurrent offloaded jobs cannot oversubscribe the CPU. Inputs below the
/// threshold ([`offloads`]) run inline to avoid the offload round-trip
/// dominating.
async fn offload<T, F>(len: usize, work: F) -> anyhow::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> anyhow::Result<T> + Send + 'static,
{
    if !offloads(len) {
        return work();
    }
    pool(work).await
}

/// Run `work` on the blocking pool behind the [`encode_permits`].
async fn pool<T, F>(work: F) -> anyhow::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> anyhow::Result<T> + Send + 'static,
{
    pool_on(encode_permits(), work).await
}

/// Run `work` on the blocking pool behind one of `permits`. The permit rides
/// in the blocking closure, held until the work ends whatever happens to this
/// future: a pass ended by another input's error, or dropped by a client
/// gone, still counts its running jobs against the bound. A job the pool has
/// not begun when this future is dropped is taken off the pool: the pool
/// thread that reaches it drops it, and its permit, without running it. A
/// job that panics fails the call with [`POOL_JOB_PANICKED`].
async fn pool_on<T, F>(permits: &'static Semaphore, work: F) -> anyhow::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> anyhow::Result<T> + Send + 'static,
{
    let permit = permits
        .acquire()
        .await
        .map_err(|e| anyhow!("encode semaphore closed: {e}"))?;
    AbortOnDropHandle::new(tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work()
    }))
    .await
    .map_err(|e| {
        if e.is_panic() {
            anyhow!(panicked_on_pool(&e))
        } else {
            anyhow!("tokenizer task failed: {e}")
        }
    })?
}

/// The error a job on the blocking pool that panicked fails with, an
/// encode's or a render's: one fixed sentence, so nothing the panic said
/// reaches an answer.
const POOL_JOB_PANICKED: &str = "tokenizer task failed: the job panicked";

/// The error of a job on the blocking pool that panicked: the fixed
/// [`POOL_JOB_PANICKED`], with one ERROR line and `failed` at DEBUG.
fn panicked_on_pool(failed: &tokio::task::JoinError) -> &'static str {
    error!(
        error = unfinished(failed),
        "A job on the blocking pool panicked"
    );
    debug!(error = %failed, "Blocking pool panic text");
    POOL_JOB_PANICKED
}

/// Tokenize `text` through the offload policy of [`offload`]: a prompt below
/// the threshold ([`offloads`]) encodes in place, from the caller's own text;
/// one at or above it is lent to the blocking task, which outlives a borrow:
/// the text moves into the task and comes back with its encoding, so the task
/// reads the caller's own bytes and the prompt is not copied. A failed encode
/// hands the text back as well; a pool that fails itself (a task that
/// panicked) leaves `text` empty.
pub(crate) async fn encode_blocking(
    tokenizer: Arc<dyn Tokenizer>,
    text: &mut String,
    add_special_tokens: bool,
) -> anyhow::Result<Encoding> {
    if !offloads(text.len()) {
        return tokenizer.encode(text, add_special_tokens);
    }
    let lent = std::mem::take(text);
    let (encoding, lent) = pool(move || {
        let encoding = tokenizer.encode(&lent, add_special_tokens);
        Ok((encoding, lent))
    })
    .await?;
    *text = lent;
    encoding
}

/// What one call has encoded or decoded on the runtime thread since it last
/// yielded it: the call's share. A call places its inputs one after another
/// against it, so it holds a worker for about one input at the bound before
/// it lets go: an input that would take the share over the bound goes to the
/// pool if it is worth the trip ([`OFFLOAD_BREAK_EVEN_BYTES`]), and a smaller
/// one has the call yield the worker once and start the next share.
#[derive(Default)]
pub(crate) struct InPlaceBudget {
    in_place: usize,
}

/// Where an input of a call runs, by [`InPlaceBudget::place`].
enum Placement {
    /// On the calling thread, within the share.
    InPlace,
    /// On the blocking pool.
    Pool,
    /// On the calling thread, once the call has yielded it: the share is spent.
    AfterYield,
}

impl InPlaceBudget {
    /// Where an input of `len` bytes runs, the share charged when in place.
    fn place(&mut self, len: usize) -> Placement {
        if offloads(len) {
            return Placement::Pool;
        }
        let total = self.in_place + len;
        if !offloads(total) {
            self.in_place = total;
            Placement::InPlace
        } else if len >= OFFLOAD_BREAK_EVEN_BYTES {
            Placement::Pool
        } else {
            Placement::AfterYield
        }
    }

    /// The next share, opened by an input of `len` bytes after the yield.
    fn next_share(&mut self, len: usize) {
        self.in_place = len;
    }
}

/// Tokenize one `text` of a call's sequence through the offload policy, the
/// call's [`InPlaceBudget`] placing it: in place from the caller's own text,
/// as [`encode_blocking`] does below the bound; on the pool from one copy; or
/// in place once the call has yielded the worker. A call that holds several
/// inputs at once places them in one pass with [`encode_texts_blocking`].
pub(crate) async fn encode_blocking_in_batch(
    tokenizer: Arc<dyn Tokenizer>,
    text: &str,
    add_special_tokens: bool,
    budget: &mut InPlaceBudget,
) -> anyhow::Result<Encoding> {
    match budget.place(text.len()) {
        Placement::InPlace => tokenizer.encode(text, add_special_tokens),
        Placement::AfterYield => {
            yield_now().await;
            budget.next_share(text.len());
            tokenizer.encode(text, add_special_tokens)
        }
        Placement::Pool => {
            let text = text.to_string();
            pool(move || tokenizer.encode(&text, add_special_tokens)).await
        }
    }
}

/// Decode one list of `ids` of a call's sequence as
/// [`encode_blocking_in_batch`] encodes a text, the call's [`InPlaceBudget`]
/// placing it at four bytes an id, as [`decode_ids_blocking`] counts a list:
/// in place, in place once the call has yielded the worker, or on the pool,
/// which takes the list itself.
pub(crate) async fn decode_blocking_in_batch(
    tokenizer: Arc<dyn Tokenizer>,
    ids: Vec<u32>,
    skip_special_tokens: bool,
    budget: &mut InPlaceBudget,
) -> anyhow::Result<String> {
    let len = ids.len() * size_of::<u32>();
    match budget.place(len) {
        Placement::InPlace => tokenizer.decode(&ids, skip_special_tokens),
        Placement::AfterYield => {
            yield_now().await;
            budget.next_share(len);
            tokenizer.decode(&ids, skip_special_tokens)
        }
        Placement::Pool => pool(move || tokenizer.decode(&ids, skip_special_tokens)).await,
    }
}

/// Tokenize a call's `texts` as one pass over them: each is placed once by
/// the call's [`InPlaceBudget`]; the texts in place are encoded one after
/// another on the calling thread, the call yielding the worker once per spent
/// share, and the texts worth the trip run on the pool beside them, started
/// with the pass's first poll and joined at its end. A text on the pool is
/// lent to its job and comes back with its encoding, as [`encode_blocking`]
/// lends one, so no text is copied; a pass that fails may leave a lent text
/// empty. The encodings in the texts' order.
pub(crate) async fn encode_texts_blocking(
    tokenizer: Arc<dyn Tokenizer>,
    texts: &mut [String],
    add_special_tokens: bool,
) -> anyhow::Result<Vec<Encoding>> {
    let outputs = place_all(
        texts.iter_mut(),
        |text| text.len(),
        |text| Ok((tokenizer.encode(text.as_str(), add_special_tokens)?, None)),
        |text| {
            let (tokenizer, lent) = (tokenizer.clone(), std::mem::take(text));
            Box::new(move || Ok((tokenizer.encode(&lent, add_special_tokens)?, Some(lent))))
        },
    )
    .await?;
    Ok(texts
        .iter_mut()
        .zip(outputs)
        .map(|(text, (encoding, lent))| {
            if let Some(lent) = lent {
                *text = lent;
            }
            encoding
        })
        .collect())
}

/// Decode a call's prompts given as ids, `lists`, as one pass over them, as
/// [`encode_texts_blocking`] does for texts: a prompt of ids leaves the worker
/// thread at the same size a text prompt does, four bytes an id. The texts in
/// the lists' order.
pub(crate) async fn decode_ids_blocking(
    tokenizer: Arc<dyn Tokenizer>,
    lists: Vec<Vec<u32>>,
    skip_special_tokens: bool,
) -> anyhow::Result<Vec<String>> {
    place_all(
        lists,
        |ids| ids.len() * size_of::<u32>(),
        |ids| tokenizer.decode(ids, skip_special_tokens),
        |ids| {
            let tokenizer = tokenizer.clone();
            Box::new(move || tokenizer.decode(&ids, skip_special_tokens))
        },
    )
    .await
}

/// The pool's job for an input a call does not run in place.
type PoolJob<T> = Box<dyn FnOnce() -> anyhow::Result<T> + Send + 'static>;

/// One pass of a call over its `inputs` through the offload policy: `len` is
/// an input's bytes for the budget, `in_place` runs one on the calling
/// thread, `job` makes the pool's job of one. The pass is planned first, every
/// input placed and the pool's jobs made; then the pool's join and the
/// in-place pass run together, the join polled first, so the pool's jobs
/// start on the pass's first poll and the in-place inputs run one after
/// another, the call yielding the worker once per spent share. The outputs in
/// the inputs' order; the first error ends the pass, and a pool job already
/// running finishes on its thread, its permit held until then ([`pool_on`]).
async fn place_all<I, T>(
    inputs: impl IntoIterator<Item = I>,
    len: impl Fn(&I) -> usize,
    in_place: impl Fn(&I) -> anyhow::Result<T>,
    job: impl Fn(I) -> PoolJob<T>,
) -> anyhow::Result<Vec<T>>
where
    T: Send + 'static,
{
    let mut budget = InPlaceBudget::default();
    let mut outputs: Vec<Option<T>> = Vec::new();
    // The in-place inputs in order, each with whether the call yields before it.
    let mut placed = Vec::new();
    let mut pooled = Vec::new();
    for (index, input) in inputs.into_iter().enumerate() {
        let len = len(&input);
        match budget.place(len) {
            Placement::InPlace => placed.push((index, input, false)),
            Placement::AfterYield => {
                budget.next_share(len);
                placed.push((index, input, true));
            }
            Placement::Pool => {
                let job = job(input);
                pooled.push(async move { pool(job).await.map(|output| (index, output)) });
            }
        }
        outputs.push(None);
    }
    let in_place_pass = async {
        let mut done = Vec::with_capacity(placed.len());
        for (index, input, yields_first) in placed {
            if yields_first {
                yield_now().await;
            }
            done.push((index, in_place(&input)?));
        }
        anyhow::Ok(done)
    };
    let (from_pool, from_here) =
        futures::future::try_join(futures::future::try_join_all(pooled), in_place_pass).await?;
    for (index, output) in from_pool.into_iter().chain(from_here) {
        outputs[index] = Some(output);
    }
    outputs
        .into_iter()
        .map(|output| output.ok_or_else(|| anyhow!("an input of the pass was left unplaced")))
        .collect()
}

/// Tokenize a rendered chat prompt the way its renderer said to: a deferred
/// encode runs as the job the renderer prepared, anything else encodes `text`,
/// lent as [`encode_blocking`] takes it. Both take the same offload policy.
pub(crate) async fn encode_prompt_blocking(
    tokenizer: Arc<dyn Tokenizer>,
    text: &mut String,
    encoding: PromptEncoding,
) -> anyhow::Result<Encoding> {
    match encoding {
        PromptEncoding::FromText => encode_blocking(tokenizer, text, false).await,
        PromptEncoding::Deferred(job) => offload(text.len(), move || job.run()).await,
    }
}

/// Format assistant tool-call arguments for chat templates: JSON strings are parsed into objects
/// and missing, null, or blank arguments become `{}` under both policies. Under
/// [`ToolCallArgumentsPolicy::GlmObjectFallback`], other non-object values are wrapped as
/// `{"arguments": value}` with a warning so GLM renderers always receive an object. Edits the
/// template copy only.
pub(crate) fn process_tool_call_arguments(messages: &mut [Value], policy: ToolCallArgumentsPolicy) {
    for msg in messages {
        // One walk of the turn's few fields finds its role and its tool
        // calls: a keyed lookup hashes its key, and most turns of a
        // conversation hold no call.
        let Some(fields) = msg.as_object_mut() else {
            continue;
        };
        let (mut assistant, mut tool_calls) = (false, None);
        for (key, value) in fields.iter_mut() {
            match key.as_str() {
                "role" => assistant = value.as_str() == Some("assistant"),
                "tool_calls" => tool_calls = value.as_array_mut(),
                _ => {}
            }
        }
        let (true, Some(tool_calls)) = (assistant, tool_calls) else {
            continue;
        };
        for call in tool_calls {
            let Some(function) = call.get_mut("function").and_then(Value::as_object_mut) else {
                continue;
            };
            match policy {
                ToolCallArgumentsPolicy::GlmObjectFallback => {
                    let (mut tool, mut arguments) = ("", None);
                    for (key, value) in function.iter_mut() {
                        match key.as_str() {
                            "name" => tool = value.as_str().unwrap_or(""),
                            "arguments" => arguments = Some(value),
                            _ => {}
                        }
                    }
                    match arguments {
                        Some(Value::Object(_)) => {}
                        Some(arguments @ Value::String(_)) => {
                            normalize_glm_tool_arguments(tool, arguments);
                        }
                        Some(arguments @ Value::Null) => *arguments = json!({}),
                        Some(other) => {
                            tracing::warn!(
                                tool,
                                "tool call arguments in history are not a JSON object; wrapped \
                                 under arguments key"
                            );
                            *other = wrap_glm_tool_argument(other.take());
                        }
                        None => {
                            function.insert("arguments".to_string(), json!({}));
                        }
                    }
                }
                ToolCallArgumentsPolicy::StrictJson => {
                    let arguments = match function.get("arguments") {
                        Some(Value::Object(_)) => continue,
                        Some(Value::String(text)) => {
                            arguments_object(function.get("name").and_then(Value::as_str), text)
                        }
                        _ => json!({}),
                    };
                    if let Some(existing) = function.get_mut("arguments") {
                        *existing = arguments;
                    } else {
                        function.insert("arguments".to_string(), arguments);
                    }
                }
            }
        }
    }
}

fn wrap_glm_tool_argument(value: Value) -> Value {
    Value::Object(serde_json::Map::from_iter([(
        "arguments".to_owned(),
        value,
    )]))
}

fn normalize_glm_tool_arguments(tool: &str, arguments: &mut Value) {
    let Value::String(text) = arguments else {
        return;
    };
    if text.trim().is_empty() {
        *arguments = json!({});
        return;
    }
    let starts_with_brace = text
        .bytes()
        .find(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        == Some(b'{');
    let parsed = starts_with_brace.then(|| serde_json::from_str::<Value>(text));
    *arguments = match parsed {
        Some(Ok(object @ Value::Object(_))) => object,
        Some(Err(error)) => {
            tracing::warn!(
                tool,
                bytes = text.len(),
                %error,
                "tool call arguments in history are not valid JSON; wrapped under arguments key"
            );
            wrap_glm_tool_argument(Value::String(std::mem::take(text)))
        }
        None | Some(Ok(_)) => {
            tracing::warn!(
                tool,
                bytes = text.len(),
                "tool call arguments in history are not a JSON object; wrapped under arguments key"
            );
            wrap_glm_tool_argument(Value::String(std::mem::take(text)))
        }
    };
}

/// The object an `arguments` text holds, read as the engines read it: empty
/// text is a call without arguments; text that is not JSON, or JSON that is
/// not an object, is an empty object too, with a warning. A malformed
/// `arguments` text lives in the conversation's history, so refusing it
/// would fail every later turn of that conversation.
fn arguments_object(tool: Option<&str>, text: &str) -> Value {
    if text.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(text) {
        Ok(object @ Value::Object(_)) => object,
        Ok(_) => {
            tracing::warn!(
                tool,
                bytes = text.len(),
                "tool call arguments in history are JSON but not an object; rendered as an \
                 empty object"
            );
            json!({})
        }
        Err(error) => {
            tracing::warn!(
                tool,
                bytes = text.len(),
                %error,
                "tool call arguments in history are not valid JSON; rendered as an empty object"
            );
            json!({})
        }
    }
}

/// Process messages based on content format for ANY message type
#[cfg(test)]
pub(crate) fn process_content_format(
    messages: &[ChatMessage],
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
) -> Result<Vec<Value>, PromptError> {
    process_content_format_with_order(
        messages,
        content_format,
        placeholder_tokens,
        MediaPartOrder::MediaFirst,
    )
}

pub(super) const REASONING_EFFORT_KEY: &str = "reasoning_effort";
pub(super) const TOOL_CHOICE_KEY: &str = "tool_choice";
const RESPONSE_FORMAT_KEY: &str = "response_format";

/// The template kwarg both prompt paths tell the tool choice through: the
/// chat value as sent, so a renderer reads one shape under
/// `/v1/chat/completions`, `/v1/messages` and `count_tokens`.
pub(crate) fn insert_tool_choice_kwarg(
    kwargs: &mut HashMap<String, Value>,
    tool_choice: &ToolChoice,
) {
    if let Ok(value) = serde_json::to_value(tool_choice) {
        kwargs.insert(TOOL_CHOICE_KEY.to_string(), value);
    }
}

/// Merge request-level reasoning, tool, and output-format controls with any
/// request `chat_template_kwargs`, forwarding each verbatim. The chat template
/// owns interpretation (level→value mapping, `tool_choice`/`response_format`
/// rendering, defaulting, and validation); an explicit `chat_template_kwargs`
/// entry wins, except for `reasoning_effort`: the request-level effort
/// (`thinking.effort`, else the top-level field) owns the key, as the
/// engine's own server renders it, written over an entry as the request's
/// provider profile hands it to the template
/// (`ProviderProfile::template_reasoning_effort`, given the thinking
/// preference the prompt renders with: the template's own `thinking_mode`
/// switch among the kwargs where the template reads that key, `thinking_key`
/// being the tokenizer's detected thinking key as the backed plan gates its
/// mode kwargs, else the typed toggle or the profile's reading of the effort),
/// and the entry removed when the profile hands the template none; where the
/// template takes the effort in three tiers alone (`clamps_effort`, asked only
/// for an effort outside those tiers), the value it is handed is
/// [`clamped_effort`]. A control the renderer never reads (`reads`: the
/// tokenizer's [`Tokenizer::template_reads`]) is left out: it could not reach
/// the prompt, and a `response_format` carries a schema the copy into the
/// kwarg walks node by node.
fn build_chat_template_kwargs(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    thinking_key: Option<ThinkingKeyName>,
    reads: impl Fn(&str) -> bool,
    clamps_effort: &dyn Fn() -> bool,
) -> HashMap<String, Value> {
    let request_kwargs = request
        .chat_template_kwargs
        .as_ref()
        .map_or(0, HashMap::len);
    let explicit = matches!(thinking_key, Some(ThinkingKeyName::ThinkingMode))
        .then(|| provider.thinking_from_template_kwargs(request.chat_template_kwargs.as_ref()))
        .flatten();
    let reasoning_effort = provider.template_reasoning_effort(
        request.effective_reasoning_effort(),
        explicit.or_else(|| request.template_thinking_for(provider)),
    );
    let tool_choice = request
        .tool_choice
        .as_ref()
        .filter(|_| reads(TOOL_CHOICE_KEY));
    let response_format = request
        .response_format
        .as_ref()
        .filter(|_| reads(RESPONSE_FORMAT_KEY));
    // A plain request (no tool choice, no response format, no kwargs, no
    // effort), or one whose controls the template never reads, renders with
    // no kwargs at all: its map stays unallocated.
    let mut combined = if tool_choice.is_some()
        || response_format.is_some()
        || request_kwargs > 0
        || reasoning_effort.is_some()
    {
        HashMap::with_capacity(3 + request_kwargs)
    } else {
        HashMap::new()
    };
    if let Some(tool_choice) = tool_choice {
        insert_tool_choice_kwarg(&mut combined, tool_choice);
    }
    if let Some(response_format) = response_format {
        if let Ok(value) = serde_json::to_value(response_format) {
            combined.insert(RESPONSE_FORMAT_KEY.to_string(), value);
        }
    }
    if let Some(template_kwargs) = &request.chat_template_kwargs {
        combined.extend(template_kwargs.clone());
    }
    if request.effective_reasoning_effort().is_some() {
        match reasoning_effort {
            Some(reasoning_effort) => {
                let reasoning_effort = match clamped_effort(reasoning_effort) {
                    Some(tier) if clamps_effort() => tier,
                    _ => reasoning_effort,
                };
                combined.insert(
                    REASONING_EFFORT_KEY.to_string(),
                    Value::String(reasoning_effort.to_string()),
                );
            }
            None => {
                combined.remove(REASONING_EFFORT_KEY);
            }
        }
    }
    combined
}

/// The tier a template that knows `low`, `medium` and `high` alone is handed
/// for `effort`, `None` where `effort` is one of those three: the outer tiers
/// clamp inward (`none` and `minimal` to `low`, `xhigh` and `max` to `high`),
/// and a value outside the tiers is the `medium` default.
fn clamped_effort(effort: &str) -> Option<&'static str> {
    let tier = match ReasoningEffort::parse(effort) {
        Some(ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High) => {
            return None;
        }
        Some(ReasoningEffort::None | ReasoningEffort::Minimal) => ReasoningEffort::Low,
        Some(ReasoningEffort::Xhigh | ReasoningEffort::Max) => ReasoningEffort::High,
        None => ReasoningEffort::Medium,
    };
    Some(tier.as_str())
}

/// The thinking preference the prompt is rendered with: the typed toggle,
/// else the effective effort as the request's provider profile reads it
/// (`ChatCompletionRequest::template_thinking_for`, with the profile the
/// preparation stage derived once for the request).
fn resolve_template_thinking(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
) -> Option<bool> {
    request.template_thinking_for(provider)
}

/// Validate content sent to a model template, using the tool declarations
/// that the template will receive; `media` says how the caller's road lists
/// the request's media.
pub(crate) fn validate_chat_template_content_parts(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    media: MediaListing,
) -> Result<(), String> {
    validate_chat_parts(
        &request.messages,
        Some((
            request.tools.as_deref().unwrap_or_default(),
            provider.supports_chat_tool_references_for(request),
        )),
        media,
    )
}

/// Validate content against the canonical model's tool-reference contract, ignoring any
/// resolved-target override recorded on `request.profile_rewrites`.
pub(crate) fn validate_canonical_chat_template_content_parts(
    request: &ChatCompletionRequest,
    canonical: ProviderProfile,
    media: MediaListing,
) -> Result<(), String> {
    validate_chat_parts(
        &request.messages,
        Some((
            request.tools.as_deref().unwrap_or_default(),
            canonical.supports_chat_tool_references(&request.model),
        )),
        media,
    )
}

/// Validate gRPC chat content outside the regular template preparation path:
/// the door of the plain render ([`process_chat_messages_with_encoding`]) and
/// of a builder that lists no media ahead of it.
pub(crate) fn validate_chat_content_parts(messages: &[ChatMessage]) -> Result<(), String> {
    validate_chat_parts(messages, None, MediaListing::AsRendered)
}

/// How the road a chat request takes lists its media for the placeholders of
/// its prompt, which decides the roles the door takes a media part in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MediaListing {
    /// As the rendered prompt holds them
    /// (`multimodal::media_plan_chat_as_rendered`): a media part is taken in
    /// every role whose media the plan lists.
    AsRendered,
    /// In request order: a renderer may move a system, developer or root
    /// message, and a media part of one would then be bound to the
    /// placeholder of another, so the door keeps media to user and tool
    /// messages.
    RequestOrder,
}

impl MediaListing {
    /// The roles a media part is taken in, as the refusal names them.
    fn taking_roles(self) -> &'static str {
        match self {
            Self::AsRendered => "user, tool, system, developer and root",
            Self::RequestOrder => "user and tool",
        }
    }
}

/// Reject unsupported parts and permit a homogeneous list of declared Flash
/// tool references only in a tool message sent to the model template.
fn validate_chat_parts(
    messages: &[ChatMessage],
    template_tools: Option<(&[Tool], bool)>,
    media: MediaListing,
) -> Result<(), String> {
    let mut declared = DeclaredFunctions::of(template_tools.map_or(&[][..], |(tools, _)| tools));
    let allow_tool_references = template_tools.is_some_and(|(_, allow)| allow);
    for message in messages {
        let content = match message {
            ChatMessage::System { content, .. }
            | ChatMessage::Root { content, .. }
            | ChatMessage::User { content, .. }
            | ChatMessage::Tool { content, .. }
            | ChatMessage::Developer { content, .. } => Some(content),
            ChatMessage::Assistant { content, .. } => content.as_ref(),
            ChatMessage::Function { .. } => None,
        };
        let assistant = matches!(message, ChatMessage::Assistant { .. });
        // The roles whose content this door keeps to text: a media part
        // there is refused here, before any fetch, in this door's own
        // sentence. The plan lists no media of an assistant message, so such
        // a part would reach no prompt on any road, or stand one too many
        // against the anchors of a template that renders it. A system,
        // developer or root part is refused where the road lists media in
        // request order ([`MediaListing::RequestOrder`]). The binding carries
        // the role's article for the sentence.
        let in_request_order = media == MediaListing::RequestOrder;
        let text_only_role = match message {
            ChatMessage::System { .. } => in_request_order.then_some("a system"),
            ChatMessage::Developer { .. } => in_request_order.then_some("a developer"),
            ChatMessage::Assistant { .. } => Some("an assistant"),
            ChatMessage::Root { .. } => in_request_order.then_some("a root"),
            ChatMessage::User { .. } | ChatMessage::Tool { .. } | ChatMessage::Function { .. } => {
                None
            }
        };
        if let Some(MessageContent::Parts(parts)) = content {
            for part in parts {
                match part {
                    ContentPart::Unknown(fields) => {
                        let type_name = fields
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("<missing>");
                        if allow_tool_references
                            && type_name == "tool_reference"
                            && matches!(message, ChatMessage::Tool { .. })
                        {
                            validate_tool_references(parts, &mut declared)?;
                            break;
                        }
                        return Err(format!(
                            "Unsupported chat content part type {type_name:?} for gRPC backends"
                        ));
                    }
                    ContentPart::Refusal { .. } if !assistant => {
                        return Err(
                            "Unsupported chat content part type \"refusal\" outside an assistant \
                             message for gRPC backends"
                                .to_string(),
                        );
                    }
                    _ => {
                        if let (Some(kind), Some(role)) = (media_part_type(part), text_only_role) {
                            return Err(format!(
                                "Unsupported chat content part type {kind:?} in {role} message \
                                 for gRPC backends: media parts are taken in {} messages",
                                media.taking_roles()
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The wire name (`type`) of a media content part; `None` for any other part.
fn media_part_type(part: &ContentPart) -> Option<&'static str> {
    match part {
        ContentPart::ImageUrl { .. } => Some("image_url"),
        ContentPart::AudioUrl { .. } => Some("audio_url"),
        ContentPart::InputAudio { .. } => Some("input_audio"),
        ContentPart::VideoUrl { .. } => Some("video_url"),
        ContentPart::Text { .. } | ContentPart::Refusal { .. } | ContentPart::Unknown(_) => None,
    }
}

/// The tool references of a request that scan its declarations: an ordinary
/// request holds a handful, and a scan for each costs less than gathering
/// every declared name.
const SCANNED_TOOL_REFERENCES: usize = 8;

/// Whether the function tools of a request declare a name, asked once for
/// each tool reference of the request.
///
/// The first [`SCANNED_TOOL_REFERENCES`] questions scan the declarations;
/// from the next on the names are gathered once into a set. A request so
/// reads its declarations at most `SCANNED_TOOL_REFERENCES + 1` times over,
/// whatever the count of its references and of the messages that hold them.
struct DeclaredFunctions<'a> {
    tools: &'a [Tool],
    asked: usize,
    names: Option<HashSet<&'a str>>,
}

impl<'a> DeclaredFunctions<'a> {
    fn of(tools: &'a [Tool]) -> Self {
        Self {
            tools,
            asked: 0,
            names: None,
        }
    }

    fn holds(&mut self, name: &str) -> bool {
        let tools = self.tools;
        if self.asked < SCANNED_TOOL_REFERENCES {
            self.asked += 1;
            return function_names(tools).any(|declared| declared == name);
        }
        self.names
            .get_or_insert_with(|| function_names(tools).collect())
            .contains(name)
    }
}

/// The names of the function tools among `tools`, in their order.
fn function_names(tools: &[Tool]) -> impl Iterator<Item = &str> {
    tools.iter().filter_map(|tool| {
        #[cfg(test)]
        count_declaration_read();
        (tool.tool_type == "function").then_some(tool.function.name.as_str())
    })
}

#[cfg(test)]
thread_local! {
    /// The tool declarations this thread read to answer tool references: the
    /// work a unit test counts, with the harness running each test on a
    /// thread of its own.
    static DECLARATIONS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one tool declaration read on this thread.
#[cfg(test)]
fn count_declaration_read() {
    DECLARATIONS_READ.with(|count| count.set(count.get() + 1));
}

/// The tool declarations this thread read to answer tool references so far.
#[cfg(test)]
fn declarations_read() -> u64 {
    DECLARATIONS_READ.with(std::cell::Cell::get)
}

/// The template selects the reference path by the first block and emits only
/// matching tools. Refuse mixed lists and unknown names before they can lose
/// content in that rendering.
fn validate_tool_references(
    parts: &[ContentPart],
    declared: &mut DeclaredFunctions<'_>,
) -> Result<(), String> {
    for part in parts {
        let fields = match part {
            ContentPart::Unknown(fields)
                if fields.get("type").and_then(Value::as_str) == Some("tool_reference") =>
            {
                fields
            }
            _ => return Err("tool_reference content must contain only tool references".into()),
        };
        let name = fields.get("name").and_then(Value::as_str);
        if !name.is_some_and(|name| declared.holds(name)) {
            return Err(
                "tool_reference.name must name a function available to the template".into(),
            );
        }
    }
    Ok(())
}

/// The content the engine's chat utils hand a template for a message without
/// one (`null` or absent, as a tool-call-only assistant turn comes): the empty
/// string under the string format, the empty parts list under the OpenAI
/// format. The engine converts every message's content before it copies the
/// tool calls or the reasoning beside it, so a turn carrying either converts
/// the same way.
pub(crate) fn empty_content(content_format: ChatTemplateContentFormat) -> Value {
    match content_format {
        ChatTemplateContentFormat::String => Value::String(String::new()),
        ChatTemplateContentFormat::OpenAI => Value::Array(Vec::new()),
    }
}

/// Media text shorter than this stays in the template value: such a message
/// is serialized whole.
const MEDIA_TEXT_LEFT_OUT: usize = 64 << 10;

/// The template value of `message` with the text of each media part (a URL,
/// a `data:` URL, base64 audio) left empty, for a template value whose
/// content transform drops that text: megabytes the value would otherwise
/// copy. The value is built part by part, so each text is copied once, into
/// the value. `None` where the media text is short, or shorter than the
/// message's other text.
fn without_media_text(message: &ChatMessage) -> Option<serde_json::Result<Value>> {
    let content = match message {
        ChatMessage::System { content, .. }
        | ChatMessage::User { content, .. }
        | ChatMessage::Tool { content, .. }
        | ChatMessage::Developer { content, .. }
        | ChatMessage::Root { content, .. } => content,
        ChatMessage::Assistant { .. } | ChatMessage::Function { .. } => return None,
    };
    let MessageContent::Parts(parts) = content else {
        return None;
    };
    let (mut media, mut text) = (0, 0);
    for part in parts {
        match part {
            ContentPart::ImageUrl { image_url } => media += image_url.url.len(),
            ContentPart::AudioUrl { audio_url } => media += audio_url.url.len(),
            ContentPart::VideoUrl { video_url } => media += video_url.url.len(),
            ContentPart::InputAudio { input_audio } => media += input_audio.data.len(),
            _ => text += part.text().map_or(0, str::len),
        }
    }
    if media < MEDIA_TEXT_LEFT_OUT.max(text) {
        return None;
    }
    // The message with an empty parts list: every other field is named (no
    // rest pattern), so a field a role gains fails to compile here instead of
    // leaving the value.
    let content = MessageContent::Parts(Vec::new());
    let shell = match message {
        ChatMessage::System {
            content: _,
            name,
            ext,
        } => ChatMessage::System {
            content,
            name: name.clone(),
            ext: ext.clone(),
        },
        ChatMessage::User {
            content: _,
            name,
            ext,
        } => ChatMessage::User {
            content,
            name: name.clone(),
            ext: ext.clone(),
        },
        ChatMessage::Tool {
            content: _,
            tool_call_id,
        } => ChatMessage::Tool {
            content,
            tool_call_id: tool_call_id.clone(),
        },
        ChatMessage::Developer {
            content: _,
            name,
            ext,
        } => ChatMessage::Developer {
            content,
            name: name.clone(),
            ext: ext.clone(),
        },
        ChatMessage::Root {
            content: _,
            name,
            current_date,
            current_location,
        } => ChatMessage::Root {
            content,
            name: name.clone(),
            current_date: current_date.clone(),
            current_location: current_location.clone(),
        },
        ChatMessage::Assistant { .. } | ChatMessage::Function { .. } => return None,
    };
    Some(light_value(&shell, parts))
}

/// `shell` as a template value, its empty parts list then filled from
/// `parts`: a media part as a copy whose text is left empty (the text is
/// shared, so the copy is small), every other part as it stands.
fn light_value(shell: &ChatMessage, parts: &[ContentPart]) -> serde_json::Result<Value> {
    let mut value = serde_json::to_value(shell)?;
    let parts = parts
        .iter()
        .map(|part| {
            let mut light = match part {
                ContentPart::ImageUrl { .. }
                | ContentPart::AudioUrl { .. }
                | ContentPart::VideoUrl { .. }
                | ContentPart::InputAudio { .. } => part.clone(),
                _ => return serde_json::to_value(part),
            };
            match &mut light {
                ContentPart::ImageUrl { image_url } => image_url.url = Arc::default(),
                ContentPart::AudioUrl { audio_url } => audio_url.url = Arc::default(),
                ContentPart::VideoUrl { video_url } => video_url.url = Arc::default(),
                ContentPart::InputAudio { input_audio } => input_audio.data = Arc::default(),
                _ => {}
            }
            serde_json::to_value(&light)
        })
        .collect::<serde_json::Result<Vec<_>>>()?;
    if let Some(content) = value.get_mut("content") {
        *content = Value::Array(parts);
    }
    Ok(value)
}

/// What the table that reads a model says of an assistant turn with calls, as
/// the model's chat template takes one: the answer of a caller that holds the
/// workers' cards, given once for both facts since one decision of the table
/// holds them. The default is the answer of every table that names neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CallTurns {
    /// The key under which the template takes the thought of such a turn
    /// (`Format::thought_key_beside_calls`); `None` where it takes the key
    /// every template is handed.
    pub(crate) thought_key: Option<&'static str>,
    /// Whether the template writes the first call of a message and no other
    /// (`Format::one_call_a_message`).
    pub(crate) one_call_a_message: bool,
}

/// Whether `msgs` has a multi-call turn safe to split: no continued multi-call turn, no media in
/// its run, every tool in its run names one of its calls, and none lies outside until reissued.
pub(crate) fn can_split_by_template(msgs: &[Value], anchors: &[ControlSpan], cont: bool) -> bool {
    let media =
        |p: &Value| modality_for_chat_part(p["type"].as_str().unwrap_or_default()).is_some();
    let (mut several, mut current, mut past) = (false, None::<HashSet<&str>>, HashSet::new());
    for (i, v) in msgs.iter().enumerate() {
        if v["role"] == "tool" {
            let id = v["tool_call_id"].as_str();
            if id.is_some_and(|id| past.contains(id)) {
                return false;
            }
            if let Some(cs) = &current {
                let parts = v["content"].as_array().map_or(&[][..], Vec::as_slice);
                if id.is_none_or(|id| !cs.contains(id))
                    || anchors.iter().any(|s| s.message == i)
                    || parts.iter().any(media)
                {
                    return false;
                }
            }
            continue;
        }
        past.extend(current.take().into_iter().flatten());
        if v["role"] == "assistant" {
            let calls = v["tool_calls"].as_array().map_or(&[][..], Vec::as_slice);
            for id in calls.iter().filter_map(|c| c["id"].as_str()) {
                past.remove(id);
            }
            if calls.len() > 1 {
                several = true;
                current = Some(calls.iter().filter_map(|c| c["id"].as_str()).collect());
            }
        }
    }
    several && !(cont && current.is_some() && msgs.last().is_some_and(|v| v["role"] == "assistant"))
}

type SplitIndexMap = Option<Vec<Option<usize>>>;

#[expect(
    clippy::too_many_arguments,
    reason = "chat render inputs and table asker"
)]
fn process_content_format_keyed(
    messages: &[ChatMessage],
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    call_turns: &dyn Fn() -> CallTurns,
    message_index_map: Option<&[Option<usize>]>,
    anchors: &mut Vec<ControlSpan>,
    keep_empty_tool_calls: bool,
) -> Result<(Vec<Value>, SplitIndexMap), PromptError> {
    // The transform below writes a media part without its text under the
    // OpenAI format, and under the string format wherever the template has
    // placeholders: there the text stays out of the value from the start.
    let drops_media_text =
        matches!(content_format, ChatTemplateContentFormat::OpenAI) || placeholder_tokens.is_some();
    // What the model's table says of a turn with calls is asked once a walk,
    // by the first turn that needs it: a history of such turns pays one ask.
    let table = std::cell::OnceCell::new();
    let mut several_calls = false;
    let values = messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            let light = drops_media_text
                .then(|| without_media_text(message))
                .flatten();
            let mut message_json = light
                .unwrap_or_else(|| serde_json::to_value(message))
                .map_err(|e| format!("Failed to serialize message: {e}"))?;

            if let Some(obj) = message_json.as_object_mut() {
                // The engines' chat utils build an assistant turn for the
                // template from its content, tool calls, reasoning and name. A
                // replayed refusal, audio reference or deprecated function call
                // is kept for an upstream and left out here, so the prompt is
                // the one the engine itself renders. The message's own fields
                // say what its JSON form holds, here and below: a turn of plain
                // text pays no keyed lookup.
                if matches!(
                    message,
                    ChatMessage::Assistant { refusal, audio, function_call, .. }
                        if refusal.is_some() || audio.is_some() || function_call.is_some()
                ) {
                    for key in ["refusal", "audio", "function_call"] {
                        obj.remove(key);
                    }
                }

                // skip_serializing_none omits content when None (a tool-call-only
                // assistant turn, the OpenAI shape), and a function result with
                // `content: null` keeps its null on the wire. The engine's chat
                // utils hand such a turn to the template as empty content in the
                // template's own format, never as none, which a template that
                // tests, splits or concatenates every message's content cannot
                // take.
                if matches!(
                    message,
                    ChatMessage::Assistant { content: None, .. }
                        | ChatMessage::Function { content: None, .. }
                ) {
                    obj.insert("content".to_string(), empty_content(content_format));
                }

                // Only a list of parts is transformed.
                let parts = match message {
                    ChatMessage::System { content, .. }
                    | ChatMessage::Root { content, .. }
                    | ChatMessage::User { content, .. }
                    | ChatMessage::Tool { content, .. }
                    | ChatMessage::Developer { content, .. } => {
                        matches!(content, MessageContent::Parts(_))
                    }
                    ChatMessage::Assistant { content, .. } => {
                        matches!(content, Some(MessageContent::Parts(_)))
                    }
                    ChatMessage::Function { .. } => false,
                };
                if parts {
                    if let Some(content_value) = obj.get_mut("content") {
                        transform_content_field(
                            content_value,
                            content_format,
                            placeholder_tokens,
                            media_order,
                            index,
                            anchors,
                        )?;
                    }
                }

                // A table may name the key under which its model's template
                // reads the thought of a turn with calls
                // (`Format::thought_key_beside_calls`): the thought is handed
                // there where the turn hands no content, since such a template
                // refuses a content beside that key. The message's own fields
                // are read first: only a turn that holds calls and a thought
                // looks its content up and asks for the key.
                if let ChatMessage::Assistant {
                    tool_calls: Some(calls),
                    reasoning,
                    ..
                } = message
                {
                    if calls.is_empty() && !keep_empty_tool_calls {
                        // Templates testing `'tool_calls' in m` take `[]` as a call turn;
                        // renderers whose tool-result order clears on `[]` keep it.
                        obj.shift_remove("tool_calls");
                    }
                    several_calls |= calls.len() > 1;
                    let thought_beside_calls = !calls.is_empty()
                        && reasoning
                            .text
                            .as_deref()
                            .is_some_and(|text| !text.is_empty());
                    hand_thought_beside_calls(obj, thought_beside_calls, &table, call_turns);
                }
            }

            Ok(message_json)
        })
        .collect::<Result<Vec<Value>, PromptError>>()?;

    // A table may say its model's template writes the first call of a message
    // and no other (`Format::one_call_a_message`): a turn of several calls is
    // then handed as one message a call. Only a walk that met such a turn
    // asks.
    if several_calls && table.get_or_init(call_turns).one_call_a_message {
        return Ok(one_call_a_message_mapped(
            values,
            content_format,
            message_index_map,
            anchors,
        ));
    }
    Ok((values, None))
}

/// Hands the thought of `turn`, an assistant turn the template is handed, under
/// the key the table that reads the model names for it
/// (`Format::thought_key_beside_calls`), where the turn holds calls and a
/// thought (`thought_beside_calls`, read from the turn's own fields by the
/// caller) and hands no content, since such a template refuses a content
/// beside that key. The table is asked once a walk at most (`table`).
pub(crate) fn hand_thought_beside_calls(
    turn: &mut serde_json::Map<String, Value>,
    thought_beside_calls: bool,
    table: &std::cell::OnceCell<CallTurns>,
    call_turns: &dyn Fn() -> CallTurns,
) {
    let key = (thought_beside_calls && hands_no_content(turn.get("content")))
        .then(|| table.get_or_init(call_turns).thought_key)
        .flatten();
    if let Some((key, thought)) = key.and_then(|key| Some((key, turn.remove("reasoning_content")?)))
    {
        turn.insert(key.to_string(), thought);
    }
}

/// `values`, the messages a template is handed, with every assistant turn of
/// several calls handed as one message a call, in the order of the calls, for
/// a template that writes the first call of a message and no other
/// (`Format::one_call_a_message`). The first message keeps what the turn holds
/// beside its calls; each later one holds its call and empty content. Of the
/// tool messages right behind the turn, each follows the message of the call
/// it names; one that names no call of the turn follows them all, in order.
/// Each of `anchors` must index `values`, and on return indexes the messages
/// handed back: for a split turn its first, which keeps the content.
pub(crate) fn one_call_a_message(
    values: Vec<Value>,
    content_format: ChatTemplateContentFormat,
    anchors: &mut [ControlSpan],
) -> Vec<Value> {
    one_call_a_message_mapped(values, content_format, None, anchors).0
}

fn one_call_a_message_mapped(
    values: Vec<Value>,
    content_format: ChatTemplateContentFormat,
    orig_map: Option<&[Option<usize>]>,
    anchors: &mut [ControlSpan],
) -> (Vec<Value>, SplitIndexMap) {
    let role_is =
        |value: &Value, role: &str| value.get("role").and_then(Value::as_str) == Some(role);
    let mut split = Vec::with_capacity(values.len() + 1);
    let mut mapped = orig_map.map(|m| Vec::with_capacity(m.len() + 1));
    let mut first_split = (!anchors.is_empty()).then(|| vec![usize::MAX; values.len()]);
    let mut push = |msg: Value, src_idx: usize| {
        if let Some(first_split) = &mut first_split {
            first_split[src_idx] = first_split[src_idx].min(split.len());
        }
        split.push(msg);
        if let (Some(out), Some(src)) = (&mut mapped, orig_map) {
            out.push(src.get(src_idx).copied().flatten());
        }
    };
    let mut values = values.into_iter().enumerate().peekable();
    while let Some((idx, mut turn)) = values.next() {
        let assistant = role_is(&turn, "assistant");
        let later = match turn.get_mut("tool_calls") {
            Some(Value::Array(handed)) if assistant && handed.len() > 1 => handed.split_off(1),
            _ => {
                push(turn, idx);
                continue;
            }
        };
        // The tool messages right behind the turn, each under the id it names.
        // Under each id stand the places of its results, in their order, so
        // that a call finds them without a walk of every result of the turn;
        // the first call of an id takes every result that names it.
        let mut results = Vec::new();
        while let Some((ridx, result)) = values.next_if(|(_, next)| role_is(next, "tool")) {
            results.push((ridx, Some(result)));
        }
        let seats: Vec<Option<Vec<usize>>> = {
            let mut named: HashMap<&str, Vec<usize>> = HashMap::new();
            for (place, (_, result)) in results.iter().enumerate() {
                if let Some(id) = result
                    .as_ref()
                    .and_then(|result| result.get("tool_call_id")?.as_str())
                {
                    named.entry(id).or_default().push(place);
                }
            }
            std::iter::once(&turn["tool_calls"][0])
                .chain(&later)
                .map(|call| named.remove(call.get("id")?.as_str()?))
                .collect()
        };
        let later = later.into_iter().map(|call| {
            json!({
                "role": "assistant",
                "content": empty_content(content_format),
                "tool_calls": [call],
            })
        });
        for (places, message) in seats.into_iter().zip(std::iter::once(turn).chain(later)) {
            push(message, idx);
            for place in places.into_iter().flatten() {
                #[cfg(test)]
                count_result_read();
                if let Some((ridx, slot)) = results.get_mut(place) {
                    if let Some(msg) = slot.take() {
                        push(msg, *ridx);
                    }
                }
            }
        }
        for (ridx, slot) in results {
            if let Some(msg) = slot {
                push(msg, ridx);
            }
        }
    }
    if let Some(first_split) = first_split {
        for anchor in anchors {
            anchor.message = first_split[anchor.message];
        }
    }
    (split, mapped)
}

#[cfg(test)]
thread_local! {
    /// The results of a turn of several calls this thread read to seat each
    /// behind its call: the work a unit test counts, with the harness running
    /// each test on a thread of its own.
    static RESULTS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one result read on this thread.
#[cfg(test)]
fn count_result_read() {
    RESULTS_READ.with(|count| count.set(count.get() + 1));
}

/// The results this thread read to seat each behind its call so far.
#[cfg(test)]
fn results_read() -> u64 {
    RESULTS_READ.with(std::cell::Cell::get)
}

/// [`process_content_format_keyed`] for a caller that holds no table's answer
/// on a turn with calls.
#[cfg(test)]
pub(crate) fn process_content_format_with_order(
    messages: &[ChatMessage],
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
) -> Result<Vec<Value>, PromptError> {
    process_content_format_keyed(
        messages,
        content_format,
        placeholder_tokens,
        media_order,
        &CallTurns::default,
        None,
        &mut Vec::new(),
        false,
    )
    .map(|(values, _)| values)
}

/// Whether the value a turn hands the template as its content is none by a
/// template's own truth test: the empty text or the empty list, which a turn
/// without content is handed. A text of blanks and a list of parts are a
/// content there.
fn hands_no_content(content: Option<&Value>) -> bool {
    match content {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.is_empty(),
        Some(Value::Array(parts)) => parts.is_empty(),
        Some(_) => false,
    }
}

/// Joins the parts of one message for a string template. `true` marks a placeholder the gateway
/// writes: its place goes to `anchors`, so the renderer tells it from the same text typed by a user.
pub(crate) fn join_parts(
    parts: &[(&str, bool)],
    message: usize,
    anchors: &mut Vec<ControlSpan>,
) -> String {
    let mut text = String::with_capacity(parts.iter().map(|(part, _)| part.len() + 1).sum());
    for (at, (part, placeholder)) in parts.iter().enumerate() {
        if at > 0 {
            text.push('\n');
        }
        let start = text.len();
        text.push_str(part);
        if *placeholder {
            let range = start..text.len();
            anchors.push(ControlSpan { message, range });
        }
    }
    text
}

/// Transform a single content field based on content format.
///
/// For `String` templates, every media URL is replaced with its
/// modality-specific structural anchor when placeholders are configured. The
/// public preprocessing bindings do not have model metadata, so their legacy
/// `None` path continues to omit media parts.
///
/// Where a message's media goes relative to its text is the template's
/// business when the template takes parts (`OpenAI` format): it walks them
/// and writes each anchor where its part sits, so the parts reach it in the
/// request's order, as the engine's own server hands them to such a
/// template. A template that takes one string per message cannot place them
/// itself; there the media is written before the text by default (the
/// engine's own server's placement for such a template) and a renderer
/// whose string form is positional opts into the request's order
/// (`MediaPartOrder::Authored`).
fn transform_content_field(
    content_value: &mut Value,
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    message: usize,
    anchors: &mut Vec<ControlSpan>,
) -> Result<(), PromptError> {
    let Value::Array(content_array) = content_value else {
        return Ok(()); // Not multimodal, keep as-is
    };

    match content_format {
        ChatTemplateContentFormat::String => {
            // Replace media parts with placeholders. The default order builds
            // separate media/text buckets for the front placement; the
            // authored order appends each rendered part as it is encountered.
            // The lists borrow the parts from the message's own values and the
            // template's placeholders; the join copies each part once.
            let mut media_parts: Vec<(&str, bool)> = Vec::new();
            let mut text_parts: Vec<(&str, bool)> = Vec::new();
            let mut authored_parts: Vec<(&str, bool)> = Vec::new();
            for part in content_array {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                match obj.get("type").and_then(|t| t.as_str()) {
                    // A refusal part is the turn's text, as the engines' own
                    // servers render it.
                    Some(type_name @ ("text" | "refusal")) => {
                        if let Some(t) = obj.get(type_name).and_then(|t| t.as_str()) {
                            match media_order {
                                MediaPartOrder::MediaFirst => text_parts.push((t, false)),
                                MediaPartOrder::Authored => authored_parts.push((t, false)),
                            }
                        }
                    }
                    Some(type_name @ ("image_url" | "video_url" | "audio_url" | "input_audio")) => {
                        let modality = modality_for_chat_part(type_name).ok_or_else(|| {
                            format!("unsupported media content part type: {type_name}")
                        })?;
                        let Some(tokens) = placeholder_tokens else {
                            continue;
                        };
                        // Media for a model whose template takes one
                        // string per message and has no placeholder for
                        // it: the request asks what the model does not
                        // take.
                        let placeholder = tokens.get(modality).ok_or_else(|| {
                            PromptError::Refused(format!(
                                "missing {modality} placeholder for string-format chat template"
                            ))
                        })?;
                        match media_order {
                            MediaPartOrder::MediaFirst => {
                                media_parts.push((placeholder, true));
                            }
                            MediaPartOrder::Authored => {
                                authored_parts.push((placeholder, true));
                            }
                        }
                    }
                    _ => {}
                }
            }

            let ordered: Vec<(&str, bool)> = match media_order {
                MediaPartOrder::MediaFirst => media_parts.into_iter().chain(text_parts).collect(),
                MediaPartOrder::Authored => authored_parts,
            };
            if !ordered.is_empty() {
                *content_value = Value::String(join_parts(&ordered, message, anchors));
            }
        }
        ChatTemplateContentFormat::OpenAI => {
            // Replace media URLs with simple type placeholders. The parts keep
            // the request's order whatever `media_order` says: the template
            // walks them and writes each anchor where its part sits (a text
            // part before an image renders before it), which is how the
            // engine's own server hands them to such a template. A refusal
            // part becomes a text part, as that server hands it over. Each
            // such part is replaced where it sits; every other part, a text
            // part above all, stays in the message's value uncopied.
            for part in content_array {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let placeholder = match obj.get("type").and_then(Value::as_str) {
                    Some("image_url") => json!({"type": "image"}),
                    Some("video_url") => json!({"type": "video"}),
                    Some("audio_url" | "input_audio") => json!({"type": "audio"}),
                    Some("refusal") => match obj.get("refusal") {
                        Some(refusal) => json!({"type": "text", "text": refusal}),
                        None => continue,
                    },
                    _ => continue,
                };
                *part = placeholder;
            }
        }
    }

    Ok(())
}

/// A popped assistant message's prefill: its string content, or its text parts joined in order.
fn prefill_text(content: Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text),
        Value::Array(parts) => Some(
            parts
                .iter()
                .filter_map(|part| part.get("text")?.as_str())
                .collect(),
        ),
        _ => None,
    }
}

fn modality_for_chat_part(type_name: &str) -> Option<Modality> {
    match type_name {
        "image_url" | "image" => Some(Modality::Image),
        "audio_url" | "input_audio" | "audio" => Some(Modality::Audio),
        "video_url" | "video" => Some(Modality::Video),
        _ => None,
    }
}

/// Filter tools based on tool_choice (generic helper)
///
/// Returns filtered tools if filtering is needed, otherwise returns None.
/// Used for constraint generation.
pub(crate) fn filter_tools_by_tool_choice(
    tools: &[Tool],
    tool_choice: Option<&ToolChoice>,
) -> Option<Vec<Tool>> {
    tool_choice.and_then(|choice| choice.narrow_tools(tools))
}

/// Filter ChatCompletionRequest by tool_choice
///
/// Returns a reference to the original request if no filtering needed,
/// otherwise returns a cloned request with filtered tools.
///
/// Note: Tool existence is validated earlier in ChatCompletionRequest::validate(),
/// so this function assumes tool_choice references valid tools.
pub(crate) fn filter_chat_request_by_tool_choice(
    body: &ChatCompletionRequest,
) -> std::borrow::Cow<'_, ChatCompletionRequest> {
    if let Some(tools) = &body.tools {
        if let Some(filtered_tools) = filter_tools_by_tool_choice(tools, body.tool_choice.as_ref())
        {
            let mut filtered_body = body.clone();
            filtered_body.tools = Some(filtered_tools.into());
            return std::borrow::Cow::Owned(filtered_body);
        }
    }

    // No filtering needed - return original request
    std::borrow::Cow::Borrowed(body)
}

/// The request whose tools the template renders. A named `tool_choice`
/// renders every tool, as the engine's own server renders it (the named call
/// is forced by the tool constraint, built from `callable_tools`); an
/// `allowed_tools` choice renders its subset; any other request renders as
/// it is. Under `none` the tools stay declared, as the engine's own server
/// declares them (its prompt keeps the definitions and the choice reaches the
/// template as a kwarg, `build_chat_template_kwargs`): the model answers the
/// same prompt whichever way the choice is set, so a session that toggles the
/// choice between turns keeps its prefix. A call the model writes anyway is
/// withheld from the response by the format reader. The
/// Responses API keeps withholding the request's function tools under `none`
/// (`regular::responses::conversions::chat_tools`, for its replayed tool-loop
/// histories), so the same request renders a different prompt through it: a
/// divergence kept until that API's rule is decided on its own. A model whose
/// contract fixes its prompt's tools renders those instead
/// ([`ProviderProfile::prompt_tools`]: DeepSeek's API lists only the tools the
/// choice lets the model call).
pub fn request_as_rendered(
    request: &ChatCompletionRequest,
) -> std::borrow::Cow<'_, ChatCompletionRequest> {
    request_as_rendered_for(request, ProviderProfile::for_model(&request.model))
}

/// [`request_as_rendered`] under `provider`, the model's profile the caller
/// derived already.
pub(crate) fn request_as_rendered_for(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
) -> std::borrow::Cow<'_, ChatCompletionRequest> {
    let declared = request.tools.as_deref().unwrap_or_default();
    if let Some(listed) = provider.prompt_tools(declared, request.tool_choice.as_ref()) {
        let mut rendered = request.clone();
        rendered.tools = (!listed.is_empty()).then(|| listed.into());
        return std::borrow::Cow::Owned(rendered);
    }
    match request.tool_choice {
        Some(ToolChoice::Function { .. }) => std::borrow::Cow::Borrowed(request),
        _ => filter_chat_request_by_tool_choice(request),
    }
}

/// Why a request's conversation or input did not become a prompt.
///
/// [`Self::Refused`] is a cause the request itself brings and its client can
/// fix: media for a template with no placeholder for it, a block or a document
/// source the route does not take, a response format the renderer does not
/// take with the request's other fields, a conversation the model's template
/// rejects via `raise_exception` or `IndexedMessageError` (unless unmapped), or an
/// invalid generate input. A stage writes one WARN and marks it reported.
///
/// [`Self::TemplateFailed`] is a render the model's chat template failed on
/// its own account, whatever the request holds ([`TemplateFailure`]): the
/// template is not there to render, or its source alone asks the engine for
/// another template, a filter, a test or a function that is not there. A
/// template is its deployment's to fix, so this one cause is answered in the
/// server's class ([`Self::answer`]) and a broken template alerts instead of
/// reading as its clients' mistakes. A render job that panicked on the
/// blocking pool takes this variant too, under its fixed text: the fault is
/// the gateway's, whatever the request holds.
///
/// Every other cause is [`Self::Failed`], which is also what a bare message
/// converts into: a failure nobody typed as the request's is the
/// deployment's, and the stage keeps its ERROR line for it. Its answer keeps
/// the 400 it had, because a request can be the cause of these: a render
/// that stops on a value (a `chat_template_kwargs` entry of a kind the
/// template does not expect, or one that takes the name of a function it
/// calls), a continuation the render cannot make, a tool the template cannot
/// be handed. A template that breaks on some values fails the same way, and
/// the render does not tell the two apart.
#[derive(Debug)]
pub enum PromptError {
    Refused(String),
    TemplateFailed(String),
    Failed(String),
}

impl PromptError {
    /// Whether the request itself is at fault.
    pub fn is_refusal(&self) -> bool {
        matches!(self, Self::Refused(_))
    }

    /// Whether the model's chat template failed on its own account, or a
    /// render job panicked on the blocking pool: the causes answered in the
    /// server's class.
    pub fn is_template_failure(&self) -> bool {
        matches!(self, Self::TemplateFailed(_))
    }

    /// WARN for a refusal, ERROR for any other failure. A template may quote the request in its own
    /// text, so above DEBUG only the text's length shows.
    pub(crate) fn log(&self, function: &'static str, failed: &'static str) {
        let error_bytes = self.to_string().len();
        if self.is_refusal() {
            warn!(function, error_bytes, "{failed}");
        } else {
            let template_failure = self.is_template_failure();
            error!(function, error_bytes, template_failure, "{failed}");
        }
        debug!(function, error = %self, "Prompt error text");
    }

    /// A template render's failure: a template refusal or an `IndexedMessageError`
    /// is `Refused`, a template-owned failure is `TemplateFailed`, and any other
    /// render check is `Failed`. Only [`Self::of_render_mapped`] keeps an indexed
    /// error `Failed`, when its map has no caller item for the message.
    pub(crate) fn of_render(error: &anyhow::Error) -> Self {
        Self::of_render_mapped(error, None)
    }

    /// Like [`Self::of_render`], translating an `IndexedMessageError` via `message_index_map`
    /// and omitting the index (keeping `Failed`) when no caller item matches.
    pub(crate) fn of_render_mapped(
        error: &anyhow::Error,
        message_index_map: Option<&[Option<usize>]>,
    ) -> Self {
        let indexed = IndexedMessageError::find(error);
        let (message, is_client_indexed) = match (message_index_map, indexed) {
            (Some(map), Some(indexed)) => {
                debug_assert!(indexed.index() < map.len());
                let mapped = map.get(indexed.index()).copied().flatten();
                debug!(chat_index = indexed.index(), input_index = ?mapped, "Remapped error index");
                let text = indexed.format_with_index(mapped);
                (
                    format!("Failed to apply chat template: {text}"),
                    mapped.is_some(),
                )
            }
            (None, Some(_)) => (format!("Failed to apply chat template: {error}"), true),
            _ => (format!("Failed to apply chat template: {error}"), false),
        };
        if TemplateRefusal::is(error) || is_client_indexed {
            Self::Refused(message)
        } else if TemplateFailure::is(error) {
            Self::TemplateFailed(message)
        } else {
            Self::Failed(message)
        }
    }

    /// The answer to the client, under the failure's own text: a 500
    /// `chat_template_render_failed` for the template's own failure and a
    /// render job that panicked, the 400
    /// `process_messages_failed` for every other cause. The one mapping for
    /// the chat stage, the Messages stage and the token count, so the three
    /// answer a conversation alike.
    pub(crate) fn answer(self) -> Response {
        match self {
            Self::TemplateFailed(message) => {
                error::internal_error("chat_template_render_failed", message)
            }
            Self::Refused(message) | Self::Failed(message) => {
                error::bad_request("process_messages_failed", message)
            }
        }
    }
}

impl fmt::Display for PromptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Refused(message) | Self::TemplateFailed(message) | Self::Failed(message)) = self;
        f.write_str(message)
    }
}

impl From<String> for PromptError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

impl From<PromptError> for String {
    fn from(error: PromptError) -> Self {
        let (PromptError::Refused(message)
        | PromptError::TemplateFailed(message)
        | PromptError::Failed(message)) = error;
        message
    }
}

/// Process chat messages and apply template (shared by both routers)
/// Requires HuggingFace tokenizer with chat template support
///
/// Returns the flat prompt only. A renderer that must encode the prompt itself
/// (Kimi-K3) cannot be honored through this entry point; the gRPC pipeline
/// uses `render_chat_blocking` and encodes what it
/// returns, and a caller outside it takes
/// [`process_chat_messages_with_encoding`].
pub fn process_chat_messages(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    image_placeholder: Option<&str>,
) -> Result<ProcessedMessages, String> {
    let (processed, encoding) =
        process_chat_messages_with_encoding(request, tokenizer, image_placeholder)?;
    if matches!(encoding, PromptEncoding::Deferred(_)) {
        static WARNED: OnceLock<()> = OnceLock::new();
        WARNED.get_or_init(|| {
            tracing::warn!(
                "the tokenizer's renderer encodes prompts itself; a flat encode of \
                 ProcessedMessages.text may not reproduce its token ids (marker strings \
                 in message text, BPE merges across attribute-piece boundaries)"
            );
        });
    }
    Ok(processed)
}

/// [`process_chat_messages`] with how the tokenize step must encode the
/// prompt: [`PromptEncoding::FromText`] for every flat renderer, or the
/// deferred encode a segment-aware renderer prepared, whose ids are the
/// prompt the gateway sends.
pub fn process_chat_messages_with_encoding(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    image_placeholder: Option<&str>,
) -> Result<(ProcessedMessages, PromptEncoding), String> {
    // Bindings call this entry point without the gRPC preparation stage.
    validate_chat_content_parts(&request.messages)?;
    let placeholder_tokens = image_placeholder.map(|token| {
        let mut placeholders = PlaceholderTokens::default();
        placeholders.insert(Modality::Image, token.to_string());
        placeholders
    });
    process_chat_messages_with_placeholders(
        request,
        tokenizer,
        placeholder_tokens.as_ref(),
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .map_err(String::from)
}

/// Render the chat prompt. The second element says how the tokenize step must
/// encode it: [`PromptEncoding::FromText`] for every flat renderer, or the
/// deferred encode a segment-aware renderer prepared. The caller holds no
/// worker's cards: what the model's template takes of a turn with calls and
/// of a tool with no description is read from the table that reads the
/// model's name alone.
pub(crate) fn process_chat_messages_with_placeholders(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
) -> Result<(ProcessedMessages, PromptEncoding), PromptError> {
    process_chat_messages_with_kept_calls(
        request,
        tokenizer,
        placeholder_tokens,
        media_order,
        provider,
        &|| reading::call_turns_of_model(&request.model),
        &|| reading::needs_tool_descriptions_of_model(&request.model),
        &|| false,
    )
    .map(|(processed, encoding, _)| (processed, encoding))
}

/// `tools` with the empty text as the description of each that holds none,
/// where one holds none and the template the model's table names joins every
/// description to a text (`needs_tool_descriptions`, asked only then); `None`
/// where the tools reach the template as declared. The chat and the Messages
/// renders share it.
pub(crate) fn described_tools(
    tools: Option<&[Tool]>,
    needs_tool_descriptions: &dyn Fn() -> bool,
) -> Option<Vec<Tool>> {
    tools
        .filter(|tools| tools.iter().any(|tool| tool.function.description.is_none()))
        .filter(|_| needs_tool_descriptions())
        .map(with_empty_descriptions)
}

/// `tools` with the empty text as the description of each that holds none.
fn with_empty_descriptions(tools: &[Tool]) -> Vec<Tool> {
    tools
        .iter()
        .cloned()
        .map(|mut tool| {
            if tool.function.description.is_none() {
                tool.function.description = Some(String::new());
            }
            tool
        })
        .collect()
}

/// The least text in a request's messages, in bytes, whose render takes the
/// blocking pool.
///
/// A render copies the messages' text into the prompt and holds the thread it
/// runs on for that long: 0.12 ms at 1 MiB and 10.6 ms at 16 MiB of one
/// message (a short template, release build, measured 2026-12-01). The pool's
/// round trip costs the render 16 us at 16 KiB (five times the render), 53 us
/// at 1 MiB (44 percent) and 1.07 ms at 16 MiB (10 percent): under this bound
/// a render holds its thread for about 10 ms at most and stays in place.
const RENDER_OFFLOAD_MIN_BYTES: usize = 16 * 1024 * 1024;

/// The bytes of text a render copies from the messages, summed without
/// rendering: every text of a message a client fills. That is the content,
/// the name and the id a tool result answers, and of an assistant turn its
/// refusal, its reasoning, its tool calls and its deprecated function call
/// (each call's id, name and arguments). The render copies each of them as it
/// serializes the message, also the refusal and the function call it then
/// leaves out of the prompt. The audio reference, a provider's extension
/// fields and the date and the location of a root message are not read.
fn message_text_bytes(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|message| match message {
            ChatMessage::System { content, name, .. }
            | ChatMessage::User { content, name, .. }
            | ChatMessage::Developer { content, name, .. }
            | ChatMessage::Root { content, name, .. } => {
                content_text_bytes(content) + name.as_ref().map_or(0, String::len)
            }
            ChatMessage::Tool {
                content,
                tool_call_id,
            } => content_text_bytes(content) + tool_call_id.len(),
            ChatMessage::Assistant {
                content,
                refusal,
                name,
                tool_calls,
                function_call,
                reasoning,
                ..
            } => {
                content.as_ref().map_or(0, content_text_bytes)
                    + refusal.as_ref().map_or(0, String::len)
                    + name.as_ref().map_or(0, String::len)
                    + reasoning.text.as_ref().map_or(0, String::len)
                    + tool_calls.as_deref().map_or(0, |calls| {
                        calls
                            .iter()
                            .map(|call| call.id.len() + call_text_bytes(&call.function))
                            .sum::<usize>()
                    })
                    + function_call.as_deref().map_or(0, call_text_bytes)
            }
            ChatMessage::Function { content, name } => {
                content.as_ref().map_or(0, String::len) + name.len()
            }
        })
        .sum()
}

/// The bytes of text in one message's content.
fn content_text_bytes(content: &MessageContent) -> usize {
    match content {
        MessageContent::Text(text) => text.len(),
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|part| part.text().map_or(0, str::len))
            .sum(),
    }
}

/// The bytes of a call's name and arguments.
fn call_text_bytes(call: &FunctionCallResponse) -> usize {
    call.name.len() + call.arguments.as_ref().map_or(0, String::len)
}

type ChatRenderResult = (ProcessedMessages, PromptEncoding, Option<Arc<ForcedCalls>>);

enum ChatRender {
    Ready(ChatRenderResult),
    Python(PreparedChat),
}

impl ChatRender {
    async fn finish(
        self,
        tokenizer: &dyn Tokenizer,
        placeholder_tokens: Option<&PlaceholderTokens>,
        message_index_map: Option<&[Option<usize>]>,
    ) -> Result<ChatRenderResult, PromptError> {
        match self {
            Self::Ready(result) => Ok(result),
            Self::Python(prepared) => {
                let renderer = tokenizer.python_chat_renderer().ok_or_else(|| {
                    PromptError::TemplateFailed("Python chat renderer is unavailable".into())
                })?;
                let index_map = prepared.split_index_map.as_deref().or(message_index_map);
                let rendered = renderer
                    .render(
                        &prepared.messages,
                        prepared.params(),
                        prepared.assistant_prefix.as_deref(),
                    )
                    .await
                    .map_err(|error| PromptError::of_render_mapped(&error, index_map))?;
                Ok(finish_chat_render(
                    placeholder_tokens,
                    rendered,
                    prepared.forced_calls,
                ))
            }
        }
    }
}

pub(crate) enum ChatRenderInput<'a, 'r> {
    /// The caller needs the visible tools after rendering, for the constraint.
    Prompt(&'r mut std::borrow::Cow<'a, ChatCompletionRequest>),
    /// Render the same conversation without the assistant generation header.
    History,
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn render_chat_for_request<'a>(
    components: &Arc<SharedComponents>,
    input: &RequestInput,
    request: &'a Arc<ChatCompletionRequest>,
    render: ChatRenderInput<'a, '_>,
    tokenizer: &Arc<dyn Tokenizer>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
) -> Result<ChatRenderResult, PromptError> {
    render_chat_blocking(
        request,
        render,
        tokenizer,
        placeholder_tokens,
        media_order,
        provider,
        input.message_index_map.as_ref(),
        &|| reading::call_turns(components, &input.model_id, &request.model),
        &|| reading::needs_tool_descriptions(components, &input.model_id, &request.model),
        &|| reading::clamps_effort(components, &input.model_id, &request.model),
        || {
            let owned = || {
                (
                    Arc::clone(components),
                    input.model_id.clone(),
                    Arc::clone(request),
                )
            };
            let (registry, model, asked) = owned();
            let call_turns = move || reading::call_turns(&registry, &model, &asked.model);
            let (registry, model, asked) = owned();
            let needs_tool_descriptions =
                move || reading::needs_tool_descriptions(&registry, &model, &asked.model);
            let (registry, model, asked) = owned();
            let clamps_effort = move || reading::clamps_effort(&registry, &model, &asked.model);
            (call_turns, needs_tool_descriptions, clamps_effort)
        },
    )
    .await
}

/// Render in place under [`RENDER_OFFLOAD_MIN_BYTES`] of message text. From
/// there on, run the Rust preparation and rendering on the blocking pool
/// behind the [`encode_permits`]. A Python render is awaited on the request
/// task after preparation. For [`ChatRenderInput::Prompt`] the caller has
/// already selected the visible tools. The request itself is shared with the job, a narrowed copy is
/// lent to it and handed back with the render, and neither is copied. The
/// job runs inside the span the request's task is in, so a line the render
/// logs names its request as a render in place does. A render that panics
/// on the pool fails the render with the fixed text a pooled encode that
/// panics fails with ([`POOL_JOB_PANICKED`]; each stage answers it under its
/// own code), where one in place goes on unwinding in the request's task; a
/// job the pool ends before it ran (a runtime that shuts down) took the lent
/// copy with it: the request is narrowed again and rendered in place.
///
/// `call_turns`, `needs_tool_descriptions` and `clamps_effort` are the three
/// askers of the render, borrowed from the request's task: a render in place
/// is handed them as they are. A job on the pool borrows nothing of that
/// task, so `owned_askers` makes the same three over handles of their own; it
/// is called from the bound on alone, and the job asks what it made where a
/// render in place asks the borrowed three: each once at most.
#[expect(
    clippy::too_many_arguments,
    reason = "the arguments of the render it wraps, and its three askers once more for the pool"
)]
pub(crate) async fn render_chat_blocking<'a, T, D, E>(
    request: &'a Arc<ChatCompletionRequest>,
    render: ChatRenderInput<'a, '_>,
    tokenizer: &Arc<dyn Tokenizer>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
    message_index_map: Option<&Arc<Vec<Option<usize>>>>,
    call_turns: &(dyn Fn() -> CallTurns + Sync),
    needs_tool_descriptions: &(dyn Fn() -> bool + Sync),
    clamps_effort: &(dyn Fn() -> bool + Sync),
    owned_askers: impl FnOnce() -> (T, D, E),
) -> Result<ChatRenderResult, PromptError>
where
    T: Fn() -> CallTurns + Send + 'static,
    D: Fn() -> bool + Send + 'static,
    E: Fn() -> bool + Send + 'static,
{
    let mut view = match render {
        ChatRenderInput::Prompt(rendered) => Some(rendered),
        ChatRenderInput::History => None,
    };
    let history = view.is_none();
    let rendered = view
        .as_deref()
        .map_or_else(|| request.as_ref(), std::borrow::Cow::as_ref);
    let index_slice = message_index_map.map(|map| map.as_slice());
    if message_text_bytes(&rendered.messages) < RENDER_OFFLOAD_MIN_BYTES {
        return render_or_prepare_chat(
            rendered,
            history,
            &**tokenizer,
            placeholder_tokens,
            media_order,
            provider,
            index_slice,
            call_turns,
            needs_tool_descriptions,
            clamps_effort,
        )?
        .finish(tokenizer.as_ref(), placeholder_tokens, index_slice)
        .await;
    }
    let narrowed = view.as_deref_mut().and_then(|rendered| {
        match std::mem::replace(rendered, std::borrow::Cow::Borrowed(&**request)) {
            std::borrow::Cow::Owned(narrowed) => Some(narrowed),
            std::borrow::Cow::Borrowed(_) => None,
        }
    });
    let (shared, on_pool, placeholders, index_map_on_pool) = (
        Arc::clone(request),
        Arc::clone(tokenizer),
        placeholder_tokens.cloned(),
        message_index_map.cloned(),
    );
    let (turns_on_pool, descriptions_on_pool, effort_on_pool) = owned_askers();
    // The semaphore is never closed, so a permit is always handed.
    let permit = encode_permits().acquire().await.ok();
    let span = tracing::Span::current();
    // A request that leaves takes a job the pool has not begun off the pool,
    // its permit with it; a job that runs ends by itself.
    let job = AbortOnDropHandle::new(tokio::task::spawn_blocking(move || {
        let _entered = span.enter();
        let _permit = permit;
        let render = render_or_prepare_chat(
            narrowed.as_ref().unwrap_or(&*shared),
            history,
            &*on_pool,
            placeholders.as_ref(),
            media_order,
            provider,
            index_map_on_pool.as_deref().map(Vec::as_slice),
            &turns_on_pool,
            &descriptions_on_pool,
            &effort_on_pool,
        );
        (render, narrowed)
    }));
    let render = match job.await {
        Ok((render, narrowed)) => {
            if let (Some(rendered), Some(narrowed)) = (view, narrowed) {
                *rendered = std::borrow::Cow::Owned(narrowed);
            }
            render
        }
        Err(failed) => match failed {
            // A job that panicked fails the render with the fixed text a
            // pooled encode fails with, and the request is answered in the
            // server's class, as a pooled encode that panicked is.
            failed if failed.is_panic() => Err(PromptError::TemplateFailed(
                panicked_on_pool(&failed).to_owned(),
            )),
            _ => {
                let rendered = if let Some(rendered) = view {
                    *rendered = request_as_rendered_for(request, provider);
                    &**rendered
                } else {
                    request.as_ref()
                };
                render_or_prepare_chat(
                    rendered,
                    history,
                    &**tokenizer,
                    placeholder_tokens,
                    media_order,
                    provider,
                    index_slice,
                    call_turns,
                    needs_tool_descriptions,
                    clamps_effort,
                )
            }
        },
    }?;
    render
        .finish(tokenizer.as_ref(), placeholder_tokens, index_slice)
        .await
}

#[expect(
    clippy::too_many_arguments,
    reason = "the arguments of the render, and the three askers of the table that reads the model"
)]
fn render_or_prepare_chat(
    request: &ChatCompletionRequest,
    history: bool,
    tokenizer: &dyn Tokenizer,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
    message_index_map: Option<&[Option<usize>]>,
    call_turns: &dyn Fn() -> CallTurns,
    needs_tool_descriptions: &dyn Fn() -> bool,
    clamps_effort: &dyn Fn() -> bool,
) -> Result<ChatRender, PromptError> {
    let mut anchors = Vec::new();
    // Narrow the history on the same thread as its render. A large request
    // must not be copied on the async executor just to drop the header.
    let narrowed;
    let request = if history {
        narrowed = request_as_rendered_for(request, provider);
        narrowed.as_ref()
    } else {
        request
    };
    let mut prepared = prepare_chat_template(
        request,
        tokenizer,
        placeholder_tokens,
        media_order,
        provider,
        message_index_map,
        call_turns,
        needs_tool_descriptions,
        clamps_effort,
        &mut anchors,
    )?;
    if history {
        prepared.add_generation_prompt = false;
    }
    if tokenizer.python_chat_renderer().is_some() {
        return Ok(ChatRender::Python(prepared));
    }
    prepared
        .render_sync(tokenizer, placeholder_tokens, message_index_map, &anchors)
        .map(ChatRender::Ready)
}

/// [`process_chat_messages_with_placeholders`] with what the prepared set of
/// the request's tools keeps for its forced calls (`prepared_tools`), where
/// the table keeps the set: the chat preparation hands it to the constraint
/// of a forced call over that very list, which then walks no tools.
/// `call_turns` answers what the table that reads the model says of an
/// assistant turn with calls ([`CallTurns`]): the key under which its
/// template takes the thought of such a turn, and whether that template
/// writes the first call of a message and no other, so that a turn of several
/// calls is handed as one message a call, each followed by its results. It is
/// asked once a request at most, and only where the history holds a turn with
/// calls, a thought and no content, or a turn with several calls. A caller
/// that holds no worker's cards (the bindings, through the two public
/// functions) answers by the table that reads the model's name alone, and
/// the default for a model no table reads.
/// `needs_tool_descriptions` answers whether that template joins the
/// description of every declared tool to a text
/// (`Format::needs_tool_descriptions`); it is asked only for a request that
/// declares a tool with no description, which is then handed with the empty
/// text. A caller that holds no worker's cards answers by the table that
/// reads the model's name alone, and no for a model no table reads.
/// `clamps_effort` answers whether that template takes the reasoning effort
/// in three tiers alone, `low`, `medium` and `high` (the gpt-oss table's); it
/// is asked only for an effort outside those tiers, which then reaches the
/// template clamped to them. A caller that holds no worker's cards says no,
/// and the effort reaches the template as the provider profile hands it on.
#[expect(
    clippy::too_many_arguments,
    reason = "the arguments of the render, and the three askers of the table that reads the model"
)]
pub(crate) fn process_chat_messages_with_kept_calls(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
    call_turns: &dyn Fn() -> CallTurns,
    needs_tool_descriptions: &dyn Fn() -> bool,
    clamps_effort: &dyn Fn() -> bool,
) -> Result<ChatRenderResult, PromptError> {
    let mut anchors = Vec::new();
    prepare_chat_template(
        request,
        tokenizer,
        placeholder_tokens,
        media_order,
        provider,
        None,
        call_turns,
        needs_tool_descriptions,
        clamps_effort,
        &mut anchors,
    )?
    .render_sync(tokenizer, placeholder_tokens, None, &anchors)
}

struct PreparedChat {
    messages: Vec<Value>,
    split_index_map: Option<Vec<Option<usize>>>,
    tools: Option<Arc<PreparedTools>>,
    forced_calls: Option<Arc<ForcedCalls>>,
    kwargs: HashMap<String, Value>,
    thinking: Option<bool>,
    add_generation_prompt: bool,
    continue_final_message: bool,
    assistant_prefix: Option<String>,
}

impl PreparedChat {
    fn params(&self) -> ChatTemplateParams<'_> {
        ChatTemplateParams {
            add_generation_prompt: self.add_generation_prompt,
            continue_final_message: self.continue_final_message,
            tools: self.tools.as_deref().map(PreparedTools::tools),
            prepared_tools: self.tools.as_deref(),
            template_kwargs: (!self.kwargs.is_empty()).then_some(&self.kwargs),
            thinking: self.thinking,
            ..Default::default()
        }
    }

    fn render_sync(
        mut self,
        tokenizer: &dyn Tokenizer,
        placeholder_tokens: Option<&PlaceholderTokens>,
        message_index_map: Option<&[Option<usize>]>,
        anchors: &[ControlSpan],
    ) -> Result<ChatRenderResult, PromptError> {
        let index_map = self.split_index_map.as_deref().or(message_index_map);
        let rendered = tokenizer
            .apply_chat_template_with_encoding_and_controls(
                std::mem::take(&mut self.messages),
                self.params(),
                self.assistant_prefix.as_deref(),
                anchors,
            )
            .map_err(|error| PromptError::of_render_mapped(&error, index_map))?;
        Ok(finish_chat_render(
            placeholder_tokens,
            rendered,
            self.forced_calls,
        ))
    }
}

/// `anchors` stay out of [`PreparedChat`], which a request's future holds across a Python render.
#[expect(
    clippy::too_many_arguments,
    reason = "the arguments of the render, and the three askers of the table that reads the model"
)]
fn prepare_chat_template(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
    message_index_map: Option<&[Option<usize>]>,
    call_turns: &dyn Fn() -> CallTurns,
    needs_tool_descriptions: &dyn Fn() -> bool,
    clamps_effort: &dyn Fn() -> bool,
    anchors: &mut Vec<ControlSpan>,
) -> Result<PreparedChat, PromptError> {
    let has_tools = request.tools.is_some();
    let content_format = tokenizer.chat_template_content_format_for_request(has_tools);
    let (mut messages, mut split_index_map) = process_content_format_keyed(
        &request.messages,
        content_format,
        placeholder_tokens,
        media_order,
        call_turns,
        message_index_map,
        anchors,
        tokenizer.keeps_empty_tool_calls(),
    )?;
    if tokenizer.one_call_a_message(request.tools.as_deref().map(<[_]>::len))
        && can_split_by_template(&messages, anchors, request.continues_final_assistant())
    {
        (messages, split_index_map) =
            one_call_a_message_mapped(messages, content_format, message_index_map, anchors);
    }
    let capabilities = tokenizer.renderer_capabilities();
    if let Some(policy) = capabilities
        .tool_call_arguments_policies
        .normalization(has_tools, capabilities.raw_tool_call_arguments)
    {
        process_tool_call_arguments(&mut messages, policy);
    }

    // Supply the empty description where the selected template requires one.
    let described = described_tools(request.tools.as_deref(), needs_tool_descriptions);
    let (tools, forced_calls) = described
        .as_deref()
        .or(request.tools.as_deref())
        .map(prepare_tools_with_calls)
        .transpose()?
        .unzip();
    let mut kwargs = build_chat_template_kwargs(
        request,
        provider,
        tokenizer.thinking_key_name(),
        |name| tokenizer.template_reads(name),
        clamps_effort,
    );
    if tokenizer
        .python_chat_renderer()
        .is_some_and(|renderer| !renderer.declares(REASONING_EFFORT_KEY))
    {
        // Forward explicit template kwargs. The request's API-level effort
        // becomes a Python kwarg only when the method declares it.
        if let Some(effort) = request
            .chat_template_kwargs
            .as_ref()
            .and_then(|args| args.get(REASONING_EFFORT_KEY))
        {
            kwargs.insert(REASONING_EFFORT_KEY.to_string(), effort.clone());
        } else {
            kwargs.remove(REASONING_EFFORT_KEY);
        }
    }

    if matches!(
        request.response_format,
        Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    ) {
        let continuation = kwargs
            .get("continue_final_message")
            .and_then(Value::as_bool)
            .unwrap_or(request.continue_final_message);
        let assistant_prefix = messages
            .last()
            .filter(|message| continuation && message["role"] == "assistant")
            .and_then(|message| message["content"].as_str());
        capabilities
            .validate_json_response(request.separate_reasoning, assistant_prefix)
            .map_err(|error| PromptError::Refused(error.to_string()))?;
    }

    // A continued assistant turn stays in the conversation when the
    // renderer can keep it open. Otherwise append its text after the header.
    let continues = request.continues_final_assistant();
    let native_continuation = continues && capabilities.native_assistant_continuation;
    let assistant_prefix = if continues && !native_continuation {
        if let Some(map) = &mut split_index_map {
            map.pop();
        }
        messages.pop().and_then(|mut message| {
            message
                .get_mut("content")
                .map(Value::take)
                .and_then(prefill_text)
        })
    } else {
        None
    };
    Ok(PreparedChat {
        messages,
        split_index_map,
        tools,
        forced_calls: forced_calls.flatten(),
        kwargs,
        thinking: resolve_template_thinking(request, provider),
        add_generation_prompt: if continues {
            !native_continuation
        } else {
            request.adds_generation_prompt()
        },
        continue_final_message: native_continuation,
        assistant_prefix,
    })
}

fn finish_chat_render(
    placeholder_tokens: Option<&PlaceholderTokens>,
    rendered: ChatTemplateOutput,
    forced_calls: Option<Arc<ForcedCalls>>,
) -> ChatRenderResult {
    let text = anchor_rendered_markers(placeholder_tokens, &rendered.encoding, rendered.text);
    (
        ProcessedMessages {
            text,
            unbilled_prompt_tokens: rendered.unbilled_prompt_tokens,
            continued_final_message: rendered.continued_final_message,
            generation_prompt: rendered.generation_prompt,
        },
        rendered.encoding,
        forced_calls,
    )
}

/// The stop rules of a request, built once: its stop strings (visible when `no_stop_trim`,
/// hidden otherwise), the tokenizer's end-of-sequence ids (unless `ignore_eos`) and its stop
/// token ids. A stream whose request asks several choices copies them into each choice's
/// decoder ([`StopSequenceDecoder::with_rules`]) instead of compiling them per choice.
pub fn stop_rules(
    tokenizer: &Arc<dyn Tokenizer>,
    stop: Option<&StringOrArray>,
    stop_token_ids: Option<&Vec<u32>>,
    no_stop_trim: bool,
    ignore_eos: bool,
) -> StopRules {
    let stop_sequences: Vec<String> = match stop {
        Some(StringOrArray::String(s)) => vec![s.clone()],
        Some(StringOrArray::Array(arr)) => arr.clone(),
        None => vec![],
    };
    let mut config = StopSequenceConfig::default();
    // The stop strings are visible when no_stop_trim is set, hidden otherwise.
    if no_stop_trim {
        config.visible_stop_sequences = stop_sequences;
    } else {
        config.stop_sequences = stop_sequences;
    }

    // Collect stop token IDs: EOS from tokenizer (unless ignore_eos) + user-provided.
    // EOS tokens come from generation_config.json and are stripped at the token ID
    // level before decoding, matching vllm/sglang behavior.
    // When ignore_eos=true, EOS tokens are not added — the backend continues past EOS.
    let eos_ids = if ignore_eos {
        &[] as &[u32]
    } else {
        tokenizer.eos_token_ids()
    };
    for &token_id in eos_ids
        .iter()
        .chain(stop_token_ids.map(|ids| ids.as_slice()).unwrap_or_default())
    {
        config = if no_stop_trim {
            config.with_visible_stop_token(token_id)
        } else {
            config.with_stop_token(token_id)
        };
    }
    StopRules::new(config)
}

/// Create a StopSequenceDecoder from stop parameters: the request's rules
/// ([`stop_rules`]) and a decode state of its own.
pub fn create_stop_decoder(
    tokenizer: &Arc<dyn Tokenizer>,
    stop: Option<&StringOrArray>,
    stop_token_ids: Option<&Vec<u32>>,
    skip_special_tokens: bool,
    no_stop_trim: bool,
    ignore_eos: bool,
) -> StopSequenceDecoder {
    StopSequenceDecoder::with_rules(
        tokenizer.clone(),
        stop_rules(tokenizer, stop, stop_token_ids, no_stop_trim, ignore_eos),
        skip_special_tokens,
    )
}

/// A model family whose call ids are numbered by the call's place in the
/// conversation; every other
/// model's ids are minted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallIdFamily {
    KimiK2,
    KimiK3,
}

impl CallIdFamily {
    /// The family `model` names, read from the name.
    pub(crate) fn of(model: &str) -> Option<Self> {
        // Case-insensitive substring checks without allocation.
        let names = |word: &[u8]| {
            model
                .as_bytes()
                .windows(word.len())
                .any(|window| window.eq_ignore_ascii_case(word))
        };
        if !names(b"kimi") {
            return None;
        }
        Some(if names(b"k3") {
            Self::KimiK3
        } else {
            Self::KimiK2
        })
    }

    /// The id of the call to `tool_name`, the `tool_index`-th of its message,
    /// after `history_count` calls in the conversation's earlier messages.
    pub(crate) fn id(self, tool_name: &str, tool_index: usize, history_count: usize) -> String {
        match self {
            // Kimi-K3 (XTML) opaque format: {name}_{global_index}.
            Self::KimiK3 => format!("{tool_name}_{}", history_count + tool_index),
            // Kimi-K2 format: functions.{name}:{global_index}.
            Self::KimiK2 => format!("functions.{}:{}", tool_name, history_count + tool_index),
        }
    }
}

/// The completion API's finish reason from the engine's: a local stop beats
/// the engine's reason (which is "length" when stop strings are enforced
/// gateway-side rather than by the backend); the API's words `stop`,
/// `length` and `content_filter` pass, and so do the engines' own signals
/// `abort`, `error` and `failed`, which the chat paths pass through too and
/// clients read as the failure they are; each as a plain word or as a JSON
/// object's `type`. Anything else (an empty reason, an unmapped type, an
/// unrecognized word) is `stop`, logged once with the raw value. One table
/// for the streamed and the non-streamed completion.
pub(crate) fn completion_finish_reason(local_stop: bool, engine: &str) -> &'static str {
    if local_stop {
        return "stop";
    }
    let known = |word: &str| -> Option<&'static str> {
        match word {
            "stop" => Some("stop"),
            "length" => Some("length"),
            "content_filter" => Some("content_filter"),
            "abort" => Some("abort"),
            "error" => Some("error"),
            "failed" => Some("failed"),
            _ => None,
        }
    };
    if let Some(reason) = known(engine) {
        return reason;
    }
    if let Ok(json) = serde_json::from_str::<Value>(engine) {
        if let Some(reason) = json.get("type").and_then(Value::as_str).and_then(known) {
            return reason;
        }
    }
    if !engine.is_empty() {
        warn!(
            unexpected_finish_reason = engine,
            "Unrecognized finish_reason from backend, defaulting to stop"
        );
    }
    "stop"
}

/// Parse finish_reason string into GenerateFinishReason enum
///
/// Uses serde to deserialize the finish_reason, which handles all tagged variants automatically.
/// The GenerateFinishReason enum is tagged with `#[serde(tag = "type", rename_all = "lowercase")]`,
/// so it expects JSON objects like:
/// - `{"type":"stop"}` -> Stop
/// - `{"type":"length","length":100}` -> Length { length: 100 }
/// - Any other JSON -> Other(...)
///
/// For backward compatibility, also handles simple string "stop" -> Stop
pub(crate) fn parse_finish_reason(
    reason_str: &str,
    completion_tokens: u32,
) -> GenerateFinishReason {
    if reason_str == "stop" {
        return GenerateFinishReason::Stop {
            finish_type: openai_protocol::generate::GenerateFinishType::Stop,
        };
    }

    if reason_str == "length" {
        return GenerateFinishReason::Length {
            finish_type: openai_protocol::generate::GenerateFinishType::Length,
            length: completion_tokens,
        };
    }

    match serde_json::from_str::<GenerateFinishReason>(reason_str) {
        Ok(finish_reason) => finish_reason,
        Err(_) => match serde_json::from_str::<Value>(reason_str) {
            Ok(json_value) => GenerateFinishReason::Other(json_value),
            Err(_) => GenerateFinishReason::Other(Value::String(reason_str.to_string())),
        },
    }
}

#[cfg(test)]
pub(crate) use tests::{prompt_ids, tekken_with_string_template, ONE_CALL_TEMPLATE, PERMIT_CASES};

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/chat_utils/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/chat_utils/glm_history_tests.rs"]
mod glm_history_tests;
