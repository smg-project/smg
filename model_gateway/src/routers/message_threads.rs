//! Process-local threads for the Messages route (beta).
//! Send the whole conversation with `thread.type` set to `create`. For `continue`, set
//! `thread.previous_message_id` to the ID of the answer to continue from, repeat the
//! [`fixed_fields`] and send only the messages since that answer.
//! This route allows forks from the same answer without a `thread_already_continued` error.
//!
//! [`MessageThreads::resolve`] builds a plain request before routing. If it returns
//! a turn, pass it and the response to [`MessageThreads::stored`] after routing.
//! Each turn fits the Responses history schema in one [`StoredResponse`] keyed by
//! answer ID and linked to its parent by `previous_response_id`.
//!
//! Storage is best effort, as in the public API. An error, unreadable answer,
//! refused write, stream cut before `message_stop` or eviction can leave a turn unavailable.
//! On 404 `thread_not_found`, replay the whole conversation as a new `create`,
//! as the public SDKs' thread helper does automatically.

use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use axum::{
    body::{to_bytes, Body, Bytes},
    http::{header, HeaderValue, StatusCode},
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use openai_protocol::messages::{
    ContentBlock, ContentBlockDelta, CreateMessageRequest, ErrorDetails, ErrorEnvelope,
    ErrorResponse, InputContent, InputContentBlock, InputMessage, Message, MessageDelta,
    MessageDeltaUsage, MessageStreamEvent, MessageThread, Role, SystemContent, Tool,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use smg_data_connector::{
    visible_chain, MemoryConfig, MemoryResponseStorage, ResponseId, ResponseStorage,
    ResponseStorageError, StoredResponse,
};
use tracing::{debug, warn};

use crate::{
    middleware::{
        messages_error_type,
        request_id::{is_acceptable_inbound_id, REQUEST_ID},
    },
    observability::metrics::Metrics,
    routers::{
        common::sse_rechunk::{find_frame_end, DELIMITER_OVERLAP},
        error as route_error,
    },
};

/// Byte cap for buffered answers and retained stream content, well above the route's own replies.
const ANSWER_LIMIT: usize = 64 << 20;

/// A stored turn's `input` holds only the messages it adds, plus `system`, `tools` and
/// fixed fields on the create turn. The answer goes in `raw_response`.
#[derive(Deserialize)]
struct TurnInput {
    #[serde(default)]
    system: Option<SystemContent>,
    #[serde(default)]
    tools: Option<Vec<Tool>>,
    messages: Vec<InputMessage>,
    #[serde(default)]
    fixed: Map<String, Value>,
}

impl TurnInput {
    fn record(request: &CreateMessageRequest, root: bool) -> Value {
        if root {
            json!({
                "system": request.system,
                "tools": request.tools,
                "messages": request.messages,
                "fixed": fixed_fields(request),
            })
        } else {
            json!({ "messages": request.messages })
        }
    }
}

/// Continuations must match the create turn's fixed fields by name and JSON value.
/// Compare all of `other` (including beta fields) and skip top-level nulls. Sampling fields,
/// `max_tokens`, `stop_sequences`, `metadata`, `stream`, `service_tier` and `rid` may vary.
fn fixed_fields(request: &CreateMessageRequest) -> Map<String, Value> {
    let mut fixed = Map::new();
    let mut keep = |name: &str, value: Value| {
        if !value.is_null() {
            fixed.insert(name.to_string(), value);
        }
    };
    keep("model", Value::String(request.model.clone()));
    keep("tool_choice", json_of(&request.tool_choice));
    keep("thinking", json_of(&request.thinking));
    keep("mcp_servers", json_of(&request.mcp_servers));
    keep("container", json_of(&request.container));
    keep("output_config", json_of(&request.output_config));
    keep("output_format", json_of(&request.output_format));
    for (name, value) in &request.other {
        keep(name, value.clone());
    }
    fixed
}

fn json_of<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

fn differing(stored: &Map<String, Value>, sent: &Map<String, Value>) -> Vec<String> {
    let mut names: Vec<&String> = stored
        .keys()
        .chain(sent.keys())
        .filter(|name| stored.get(*name) != sent.get(*name))
        .collect();
    names.sort();
    names.dedup();
    names.into_iter().cloned().collect()
}

/// Text, `tool_use`, thinking and server-tool blocks share their wire format
/// with assistant input blocks.
fn answer_message(answer: &Value) -> Result<InputMessage, Refusal> {
    let content = answer
        .get("content")
        .ok_or_else(|| Refusal::NotFound("a stored answer has no content".to_string()))?;
    let blocks = Vec::<InputContentBlock>::deserialize(content).map_err(|error| {
        Refusal::NotFound(format!("a stored answer's content is no input: {error}"))
    })?;
    Ok(InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(blocks),
    })
}

enum Refusal {
    /// Only the log gets the reason. The public API's 404 omits it.
    NotFound(String),
    /// Sorted names of the fixed fields the request changed.
    Mismatch(Vec<String>),
}

impl Refusal {
    fn outcome(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "not_found",
            Self::Mismatch(_) => "mismatch",
        }
    }

    fn into_response(self, previous_message_id: &str) -> Response {
        match self {
            Self::NotFound(why) => {
                debug!(previous_message_id, why = %why, "message thread: continue refused");
                refused(
                    StatusCode::NOT_FOUND,
                    "thread_not_found",
                    format!(
                        "thread: no thread can be continued from `{previous_message_id}`; \
                         send the whole conversation in a new create request"
                    ),
                )
            }
            Self::Mismatch(names) => refused(
                StatusCode::BAD_REQUEST,
                "thread_fingerprint_mismatch",
                format!(
                    "thread: the request changes {}: a continue request repeats the create \
                     request's fixed fields and sends the new messages only",
                    names.join(", ")
                ),
            ),
        }
    }
}

/// Keep `details.error_code` in sync with the header and metric label from `create_error`.
/// The envelope layer fills in the request ID.
fn refused(status: StatusCode, code: &str, message: String) -> Response {
    let mut response = route_error::create_error(status, code, message.as_str());
    let error = ErrorResponse {
        error_type: messages_error_type(status).to_string(),
        message,
        details: Some(ErrorDetails {
            error_code: code.to_string(),
            unsupported: None,
        }),
    };
    let body = serde_json::to_vec(&ErrorEnvelope::new(error, "")).unwrap_or_default();
    *response.body_mut() = Body::from(body);
    response
}

enum Written {
    Kept,
    /// Serialized answer with the fresh ID used after a collision.
    Reissued(Bytes),
    Refused,
}

/// A fresh message id, as the request-id layer mints them.
fn fresh_message_id() -> String {
    format!(
        "msg_{}",
        uuid::Uuid::new_v7(uuid::Timestamp::now(uuid::NoContext)).simple()
    )
}

fn fresh_thread_token() -> String {
    format!(
        "thr_{}",
        uuid::Uuid::new_v7(uuid::Timestamp::now(uuid::NoContext)).simple()
    )
}

pub(crate) struct ThreadTurn {
    op: &'static str,
    trace: Option<String>,
    record: TurnRecord,
    streamed: bool,
}

impl ThreadTurn {
    /// The client's original `rid`, if supplied, for tracing and deriving a routing key
    /// from its lineage when the routing-key override applies.
    pub(crate) fn trace(&self) -> Option<&str> {
        self.trace.as_deref()
    }
}

/// Capture the turn's input before adding history so each message is stored once.
struct TurnRecord {
    previous: Option<ResponseId>,
    input: Value,
    model: String,
    tenant: Option<String>,
    thread: String,
}

impl TurnRecord {
    fn record(self, id: ResponseId, answer: Value) -> StoredResponse {
        let mut record = StoredResponse::new(self.previous);
        record.id = id;
        record.input = self.input;
        record.model = Some(self.model);
        record.raw_response = answer;
        record.tenant = self.tenant;
        record.conversation_id = Some(self.thread);
        record
    }

    /// Leave `input` unset so a continuation that reads it fails with 404.
    fn reservation(&self, id: ResponseId, message: &Message) -> StoredResponse {
        let mut record = StoredResponse::new(self.previous.clone());
        record.id = id;
        record.model = Some(self.model.clone());
        record.raw_response = serde_json::to_value(message).unwrap_or(Value::Null);
        record.tenant.clone_from(&self.tenant);
        record.conversation_id = Some(self.thread.clone());
        record
    }
}

pub(crate) struct MessageThreads {
    store: MemoryResponseStorage,
    max_turns: usize,
    answer_limit: usize,
}

impl MessageThreads {
    /// [`MemoryConfig::default`] allows 10,000 turns with one day of retention per turn.
    pub(crate) fn new() -> Self {
        Self::from_config(&MemoryConfig::default())
    }

    /// On each write, evict oldest first to meet the `memory` limits. Use the turn limit
    /// (`max_responses`) as the read depth to avoid cutting off an intact thread's root.
    /// `retention_secs` counts from each turn's write. Setting it to 3,600 stays within
    /// the public API's limit of one hour after the thread's last use.
    pub(crate) fn from_config(config: &MemoryConfig) -> Self {
        Self {
            store: MemoryResponseStorage::with_config(config),
            max_turns: config.max_responses,
            answer_limit: ANSWER_LIMIT,
        }
    }

    /// Keep the default retention when limiting the store to `max_turns`.
    #[cfg(test)]
    fn bounded(max_turns: usize) -> Self {
        Self::from_config(&MemoryConfig {
            max_responses: max_turns,
            ..MemoryConfig::default()
        })
    }

    #[cfg(test)]
    fn kept(max_turns: usize, retention_secs: u64) -> Self {
        Self::from_config(&MemoryConfig {
            max_responses: max_turns,
            retention_secs: Some(retention_secs),
            ..MemoryConfig::default()
        })
    }

    /// The threads with answers bounded at `answer_limit` bytes.
    #[cfg(test)]
    fn limited(mut self, answer_limit: usize) -> Self {
        self.answer_limit = answer_limit;
        self
    }

    /// Strip `thread` if present. Continuations use the create turn's `system` and `tools`,
    /// each stored turn's messages and answer in order, then the new messages.
    /// Before running the model, return 404 `thread_not_found` if a turn is missing, evicted,
    /// unreadable or belongs to another tenant. Check fixed fields after reading the root input
    /// but before decoding answers. A 400 `thread_fingerprint_mismatch` lists any changes.
    /// A rebuilt request that breaks a rule gets the same 404 because the public API has
    /// no specific code for it. Replaying as `create` exposes the rule in a 400.
    pub(crate) async fn resolve(
        &self,
        mut request: CreateMessageRequest,
        tenant: Option<String>,
    ) -> Result<(CreateMessageRequest, Option<ThreadTurn>), Response> {
        let Some(thread) = request.thread.take() else {
            return Ok((request, None));
        };
        let streamed = request.is_stream();
        let model = request.model.clone();
        // Regular gRPC uses the request ID as the message ID. Mint a fresh `msg_` ID so
        // a repeated client `rid` cannot name a stored turn. The provider adapter clears `rid`.
        let trace = request.rid.replace(fresh_message_id());
        match thread {
            MessageThread::Create => {
                let record = TurnRecord {
                    previous: None,
                    input: TurnInput::record(&request, true),
                    model,
                    tenant,
                    thread: fresh_thread_token(),
                };
                Ok((
                    request,
                    Some(ThreadTurn {
                        op: "create",
                        trace,
                        record,
                        streamed,
                    }),
                ))
            }
            MessageThread::Continue {
                previous_message_id,
            } => {
                let input = TurnInput::record(&request, false);
                match self
                    .continue_from(&previous_message_id, tenant.as_deref(), &mut request)
                    .await
                {
                    Ok(thread) => {
                        let record = TurnRecord {
                            previous: Some(ResponseId::from(previous_message_id)),
                            input,
                            model,
                            tenant,
                            thread,
                        };
                        Ok((
                            request,
                            Some(ThreadTurn {
                                op: "continue",
                                trace,
                                record,
                                streamed,
                            }),
                        ))
                    }
                    Err(refusal) => {
                        Metrics::record_message_thread_turn("continue", refusal.outcome());
                        Err(refusal.into_response(&previous_message_id))
                    }
                }
            }
        }
    }

    /// Return the create turn's token for the new record.
    async fn continue_from(
        &self,
        id: &str,
        tenant: Option<&str>,
        request: &mut CreateMessageRequest,
    ) -> Result<String, Refusal> {
        let (thread, turns) = self.turns(id, tenant).await?;
        let root = TurnInput::deserialize(&turns[0].input)
            .map_err(|error| Refusal::NotFound(format!("the create turn is no turn: {error}")))?;
        let changed = differing(&root.fixed, &fixed_fields(request));
        if !changed.is_empty() {
            return Err(Refusal::Mismatch(changed));
        }
        let mut messages = root.messages;
        messages.push(answer_message(&turns[0].raw_response)?);
        for turn in &turns[1..] {
            let input = TurnInput::deserialize(&turn.input)
                .map_err(|error| Refusal::NotFound(format!("a stored turn is no turn: {error}")))?;
            messages.extend(input.messages);
            messages.push(answer_message(&turn.raw_response)?);
        }
        messages.append(&mut request.messages);
        request.system = root.system;
        request.tools = root.tools;
        request.messages = messages;
        if let Some(violation) = request.contract_violation() {
            return Err(Refusal::NotFound(format!(
                "the conversation does not take the new messages: {violation}"
            )));
        }
        Ok(thread)
    }

    /// Return tenant-visible turns, root first. Each must carry the root's `conversation_id`.
    /// A new root reusing an evicted root's ID has a fresh token, so old children get `NotFound`.
    async fn turns(
        &self,
        id: &str,
        tenant: Option<&str>,
    ) -> Result<(String, Vec<Arc<StoredResponse>>), Refusal> {
        let chain = match self
            .store
            .get_response_chain(&ResponseId::from(id), Some(self.max_turns))
            .await
        {
            Ok(chain) => chain.responses,
            Err(ResponseStorageError::ResponseNotFound(_)) => {
                return Err(Refusal::NotFound("no turn under the id".to_string()));
            }
            Err(error) => {
                return Err(Refusal::NotFound(format!("the store failed: {error}")));
            }
        };
        let turns = visible_chain(chain, tenant);
        let thread = match turns.first() {
            None => return Err(Refusal::NotFound("no turn under the id".to_string())),
            Some(root) if root.previous_response_id.is_some() => {
                return Err(Refusal::NotFound("the create turn is gone".to_string()));
            }
            Some(root) => root.conversation_id.clone(),
        };
        let same_thread =
            |turn: &Arc<StoredResponse>| turn.conversation_id == thread && thread.is_some();
        match thread {
            Some(thread) if turns.iter().all(same_thread) => Ok((thread, turns)),
            _ => Err(Refusal::NotFound("the create turn is gone".to_string())),
        }
    }

    /// Only 200 responses qualify for storage. If the answer ID is taken, try a fresh ID
    /// in both the reply and the record to avoid continuing another conversation.
    /// [`StreamedTurn`] does this as the client reads. For buffered responses, a read failure
    /// returns an error. Invalid JSON, a missing or invalid ID, or a failed reissue leaves
    /// the original body intact and the turn unstored.
    pub(crate) async fn stored(&self, turn: ThreadTurn, response: Response) -> Response {
        let mut response = response;
        // Echo the client's `rid` for SDKs only if it meets the inbound rule (1–128 visible
        // ASCII bytes) and the route set no `request-id`. The request ID layer preserves the
        // route's header because upstream support may need it.
        if let Some(value) = turn
            .trace
            .as_deref()
            .filter(|rid| is_acceptable_inbound_id(rid))
            .and_then(|rid| HeaderValue::from_str(rid).ok())
        {
            response.headers_mut().entry(&REQUEST_ID).or_insert(value);
        }
        let op = turn.op;
        if response.status() != StatusCode::OK {
            Metrics::record_message_thread_turn(op, "unstored");
            return response;
        }
        if turn.streamed {
            let (parts, body) = response.into_parts();
            let streamed =
                StreamedTurn::new(body, turn.record, op, self.store.clone(), self.answer_limit);
            return Response::from_parts(parts, Body::new(streamed));
        }
        let turn = turn.record;
        let (mut parts, body) = response.into_parts();
        let bytes = match to_bytes(body, self.answer_limit).await {
            Ok(bytes) => bytes,
            Err(error) => {
                warn!(%error, "message thread: the answer could not be read back");
                Metrics::record_message_thread_turn(op, "unstored");
                return route_error::internal_error(
                    "thread_answer_unreadable",
                    "The answer of a thread turn could not be read back",
                );
            }
        };
        let (outcome, bytes) = match serde_json::from_slice::<Value>(&bytes) {
            Ok(answer) => match self.store(turn, answer) {
                Written::Kept => ("stored", bytes),
                Written::Reissued(reissued) => {
                    parts.headers.remove(header::CONTENT_LENGTH);
                    ("reissued", reissued)
                }
                Written::Refused => ("unstored", bytes),
            },
            Err(error) => {
                warn!(%error, "message thread: the answer is not JSON, the turn is not stored");
                ("unstored", bytes)
            }
        };
        Metrics::record_message_thread_turn(op, outcome);
        Response::from_parts(parts, Body::from(bytes))
    }

    fn store(&self, turn: TurnRecord, answer: Value) -> Written {
        let Some(id) = answer
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(ResponseId::from)
        else {
            warn!("message thread: the answer has no id, the turn is not stored");
            return Written::Refused;
        };
        let record = turn.record(id, answer);
        let mut record = match self.store.store_response_if_absent(record) {
            Ok(_) => return Written::Kept,
            Err(record) => *record,
        };
        let fresh = fresh_message_id();
        debug!(
            taken = %record.id.0,
            fresh,
            "message thread: the answer's id is a stored turn's; reissued"
        );
        record.raw_response["id"] = Value::String(fresh.clone());
        record.id = ResponseId::from(fresh);
        let Ok(bytes) = serde_json::to_vec(&record.raw_response) else {
            return Written::Refused;
        };
        match self.store.store_response_if_absent(record) {
            Ok(_) => Written::Reissued(Bytes::from(bytes)),
            Err(record) => {
                warn!(
                    id = %record.id.0,
                    "message thread: the reissued write was refused, the turn is not stored"
                );
                Written::Refused
            }
        }
    }
}

/// Try to reserve the ID before forwarding `message_start`. Only a reissued
/// `message_start` changes the router's bytes.
/// At `message_stop`, try to replace the reservation with the whole answer, including
/// content blocks and the final `message_delta`. Release the reservation without storing a
/// partial answer on an unreadable event, error, early end or dropped body.
struct StreamedTurn {
    inner: Body,
    store: MemoryResponseStorage,
    turn: Option<TurnRecord>,
    op: &'static str,
    /// Buffer incomplete events in case `message_start` needs rewriting. Empty while passing.
    held: Vec<u8>,
    /// After `message_start`, keep partial events for parsing without delaying forwarding.
    carry: Vec<u8>,
    held_scanned: usize,
    carry_scanned: usize,
    /// Forward immediately after `message_start`, an opening error or exceeding [`EVENT_LIMIT`].
    passing: bool,
    place: Option<Place>,
    answer: Option<Assembled>,
    limit: usize,
    /// Count once even if the body is dropped after completion.
    outcome: Option<&'static str>,
    ended: bool,
}

/// Replacement and removal must match the reserved `Arc` by identity. Eviction can
/// free the ID for another turn while this stream is in flight.
struct Place {
    held: Arc<StoredResponse>,
    reissued: bool,
}

/// `retained` counts block start bytes plus the text, thinking, signature and tool input
/// appended by deltas. `blocks` and `partial_json` share block indices.
struct Assembled {
    message: Message,
    blocks: Vec<ContentBlock>,
    partial_json: Vec<String>,
    retained: usize,
}

/// An out-of-range block start rules out storing the answer. Truncation would change it.
const MAX_BLOCKS: usize = 1024;

/// If an incomplete event exceeds this many buffered bytes, even before `message_start`,
/// pass the bytes through unchanged and abandon storage.
const EVENT_LIMIT: usize = 1 << 20;

impl StreamedTurn {
    fn new(
        inner: Body,
        turn: TurnRecord,
        op: &'static str,
        store: MemoryResponseStorage,
        limit: usize,
    ) -> Self {
        Self {
            inner,
            store,
            op,
            turn: Some(turn),
            held: Vec::new(),
            carry: Vec::new(),
            held_scanned: 0,
            carry_scanned: 0,
            passing: false,
            place: None,
            answer: None,
            limit,
            outcome: None,
            ended: false,
        }
    }

    fn pass(&mut self, data: Bytes) -> Option<Bytes> {
        if self.passing {
            self.fold(&data);
            return Some(data);
        }
        self.held.extend_from_slice(&data);
        let mut out = Vec::new();
        while let Some(end) = event_end(&self.held, self.held_scanned) {
            self.held_scanned = 0;
            match parse_event(&self.held[..end]) {
                Ok(Some(MessageStreamEvent::MessageStart { message })) => {
                    let event: Vec<u8> = self.held.drain(..end).collect();
                    out.extend_from_slice(&self.start(message, &event));
                    self.passing = true;
                    let rest = std::mem::take(&mut self.held);
                    self.fold(&rest);
                    out.extend_from_slice(&rest);
                    break;
                }
                Ok(Some(MessageStreamEvent::Error { .. })) => {
                    self.passing = true;
                    out.append(&mut self.held);
                    break;
                }
                // Before `message_start`, even unreadable events pass through unrecorded.
                _ => out.extend(self.held.drain(..end)),
            }
        }
        self.held_scanned = self.held.len();
        if !self.passing && self.held.len() > EVENT_LIMIT {
            self.passing = true;
            out.append(&mut self.held);
            self.held_scanned = 0;
            self.decline("no event end within the size limit");
        }
        (!out.is_empty()).then(|| Bytes::from(out))
    }

    fn start(&mut self, mut message: Message, event: &[u8]) -> Vec<u8> {
        let Some(turn) = &self.turn else {
            return event.to_vec();
        };
        let place = turn.reservation(ResponseId::from(message.id.as_str()), &message);
        let mut reissued = false;
        let held = match self.store.store_response_if_absent(place) {
            Ok(held) => held,
            Err(_) => {
                let fresh = fresh_message_id();
                debug!(
                    taken = %message.id,
                    fresh,
                    "message thread: a streamed answer's id is a stored turn's; reissued"
                );
                message.id = fresh;
                let place = turn.reservation(ResponseId::from(message.id.as_str()), &message);
                let Ok(held) = self.store.store_response_if_absent(place) else {
                    return event.to_vec();
                };
                reissued = true;
                held
            }
        };
        let bytes = if reissued {
            match start_event(&message) {
                Some(bytes) => bytes,
                None => {
                    self.store.remove_response_if_held(&held);
                    return event.to_vec();
                }
            }
        } else {
            event.to_vec()
        };
        self.place = Some(Place { held, reissued });
        self.answer = Some(Assembled {
            message,
            blocks: Vec::new(),
            partial_json: Vec::new(),
            retained: 0,
        });
        bytes
    }

    fn fold(&mut self, data: &[u8]) {
        if self.place.is_none() {
            return;
        }
        self.carry.extend_from_slice(data);
        // Drain once so each event doesn't shift all subsequent bytes.
        let mut read = 0;
        while let Some(end) = event_end(&self.carry[read..], self.carry_scanned) {
            self.carry_scanned = 0;
            let parsed = parse_event(&self.carry[read..read + end]);
            read += end;
            match parsed {
                Ok(Some(event)) => self.apply(event, end),
                Ok(None) => {}
                Err(Unreadable) => self.decline("data this gateway cannot read"),
            }
            if self.place.is_none() {
                self.carry.clear();
                read = 0;
                break;
            }
        }
        if read > 0 {
            #[cfg(test)]
            tests::MOVED_BYTES.with(|cell| cell.set(cell.get() + self.carry.len() - read));
            self.carry.drain(..read);
        }
        self.carry_scanned = self.carry.len();
        if self.place.is_some() && self.carry.len() > EVENT_LIMIT {
            self.decline("no event end within the size limit");
            self.carry.clear();
            self.carry_scanned = 0;
        }
    }

    /// `event` folded into the answer; `size` is the bytes it arrived in.
    fn apply(&mut self, event: MessageStreamEvent, size: usize) {
        let Some(answer) = &mut self.answer else {
            return;
        };
        match event {
            MessageStreamEvent::ContentBlockStart {
                index,
                content_block,
            } => {
                if answer.start_block(index, content_block, size).is_err() {
                    self.decline("a content block past the bound on blocks");
                }
            }
            MessageStreamEvent::ContentBlockDelta { index, delta } => answer.delta(index, delta),
            MessageStreamEvent::ContentBlockStop { index } => {
                if answer.stop_block(index).is_err() {
                    self.decline("a tool call's input deltas are no JSON document");
                }
            }
            MessageStreamEvent::MessageDelta { delta, usage } => answer.message_delta(delta, usage),
            MessageStreamEvent::MessageStop => self.finish(),
            MessageStreamEvent::Error { .. } => self.give_up(),
            MessageStreamEvent::MessageStart { .. } | MessageStreamEvent::Ping => {}
        }
        if self
            .answer
            .as_ref()
            .is_some_and(|answer| answer.retained > self.limit)
        {
            self.decline("an answer over the size limit");
        }
    }

    fn finish(&mut self) {
        let (Some(place), Some(turn), Some(mut answer)) =
            (self.place.take(), self.turn.take(), self.answer.take())
        else {
            return;
        };
        answer.message.content = answer.blocks;
        let value = match serde_json::to_value(&answer.message) {
            Ok(value) => value,
            Err(error) => {
                warn!(%error, "message thread: the streamed answer does not serialize, the turn is not stored");
                self.store.remove_response_if_held(&place.held);
                self.count("unstored");
                return;
            }
        };
        let id = place.held.id.clone();
        if self
            .store
            .replace_response_if_held(&place.held, turn.record(id, value))
        {
            self.count(if place.reissued { "reissued" } else { "stored" });
        } else {
            warn!(
                id = %place.held.id.0,
                "message thread: the streamed answer's place was dropped by the store's bounds, the turn is not stored"
            );
            self.count("unstored");
        }
    }

    fn give_up(&mut self) {
        if let Some(place) = self.place.take() {
            self.store.remove_response_if_held(&place.held);
        }
        self.answer = None;
        self.count("unstored");
    }

    fn decline(&mut self, why: &'static str) {
        warn!(why, "message thread: the streamed turn is not stored");
        self.give_up();
    }

    fn count(&mut self, outcome: &'static str) {
        if self.outcome.is_none() {
            self.outcome = Some(outcome);
            Metrics::record_message_thread_turn(self.op, outcome);
        }
    }
}

impl Drop for StreamedTurn {
    fn drop(&mut self) {
        self.give_up();
    }
}

impl HttpBody for StreamedTurn {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        // `Body` is `Unpin`, and so is everything else held here.
        let this = self.get_mut();
        loop {
            if this.ended {
                return Poll::Ready(None);
            }
            match Pin::new(&mut this.inner).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => match frame.into_data() {
                    Ok(data) => {
                        if let Some(out) = this.pass(data) {
                            return Poll::Ready(Some(Ok(Frame::data(out))));
                        }
                    }
                    Err(frame) => return Poll::Ready(Some(Ok(frame))),
                },
                Poll::Ready(None) => {
                    this.ended = true;
                    this.give_up();
                    let held = std::mem::take(&mut this.held);
                    this.held_scanned = 0;
                    return if held.is_empty() {
                        Poll::Ready(None)
                    } else {
                        Poll::Ready(Some(Ok(Frame::data(Bytes::from(held)))))
                    };
                }
                Poll::Ready(Some(Err(error))) => {
                    this.ended = true;
                    this.give_up();
                    return Poll::Ready(Some(Err(error)));
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.ended || (self.inner.is_end_stream() && self.held.is_empty())
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::default()
    }
}

impl Assembled {
    /// Count the entire `size` in bytes, even for replacements. A start event may contain
    /// a whole block, including a server tool result or a block the gateway cannot interpret.
    fn start_block(
        &mut self,
        index: u32,
        block: ContentBlock,
        size: usize,
    ) -> Result<(), Unreadable> {
        let Some(index) = slot(index) else {
            return Err(Unreadable);
        };
        self.retained += size;
        while self.blocks.len() < index {
            self.blocks.push(ContentBlock::Text {
                text: String::new(),
                citations: None,
            });
            self.partial_json.push(String::new());
        }
        if index == self.blocks.len() {
            self.blocks.push(block);
            self.partial_json.push(String::new());
        } else {
            self.blocks[index] = block;
            self.partial_json[index].clear();
        }
        Ok(())
    }

    fn delta(&mut self, index: u32, delta: ContentBlockDelta) {
        let Some(index) = slot(index) else {
            return;
        };
        let (Some(block), Some(partial)) =
            (self.blocks.get_mut(index), self.partial_json.get_mut(index))
        else {
            return;
        };
        match (delta, block) {
            (ContentBlockDelta::TextDelta { text: more }, ContentBlock::Text { text, .. }) => {
                self.retained += more.len();
                text.push_str(&more);
            }
            (ContentBlockDelta::InputJsonDelta { partial_json }, _) => {
                self.retained += partial_json.len();
                partial.push_str(&partial_json);
            }
            (
                ContentBlockDelta::ThinkingDelta { thinking: more },
                ContentBlock::Thinking { thinking, .. },
            ) => {
                self.retained += more.len();
                thinking.push_str(&more);
            }
            (
                ContentBlockDelta::SignatureDelta { signature: more },
                ContentBlock::Thinking { signature, .. },
            ) => {
                self.retained += more.len();
                signature.push_str(&more);
            }
            (
                ContentBlockDelta::CitationsDelta { citation },
                ContentBlock::Text { citations, .. },
            ) => citations.get_or_insert_with(Vec::new).push(citation),
            _ => {}
        }
    }

    /// At block close, nonempty tool input deltas must form valid JSON or the answer is unreadable.
    fn stop_block(&mut self, index: u32) -> Result<(), Unreadable> {
        let Some(index) = slot(index) else {
            return Ok(());
        };
        let (Some(block), Some(partial)) =
            (self.blocks.get_mut(index), self.partial_json.get_mut(index))
        else {
            return Ok(());
        };
        if partial.is_empty() {
            return Ok(());
        }
        let Ok(value) = serde_json::from_str::<Value>(partial) else {
            return Err(Unreadable);
        };
        match block {
            ContentBlock::ToolUse { input, .. } | ContentBlock::ServerToolUse { input, .. } => {
                *input = value;
            }
            _ => {}
        }
        partial.clear();
        Ok(())
    }

    /// The final `message_delta`: the stop and the usage of the whole answer.
    fn message_delta(&mut self, delta: MessageDelta, usage: MessageDeltaUsage) {
        let message = &mut self.message;
        if delta.stop_reason.is_some() {
            message.stop_reason = delta.stop_reason;
        }
        if delta.stop_sequence.is_some() {
            message.stop_sequence = delta.stop_sequence;
        }
        if delta.stop_details.is_some() {
            message.stop_details = delta.stop_details;
        }
        if delta.container.is_some() {
            message.container = delta.container;
        }
        message.usage.output_tokens = usage.output_tokens;
        if let Some(input_tokens) = usage.input_tokens {
            message.usage.input_tokens = input_tokens;
        }
        if usage.cache_creation_input_tokens.is_some() {
            message.usage.cache_creation_input_tokens = usage.cache_creation_input_tokens;
        }
        if usage.cache_read_input_tokens.is_some() {
            message.usage.cache_read_input_tokens = usage.cache_read_input_tokens;
        }
        if usage.server_tool_use.is_some() {
            message.usage.server_tool_use = usage.server_tool_use;
        }
        if usage.output_tokens_details.is_some() {
            message.usage.output_tokens_details = usage.output_tokens_details;
        }
    }
}

fn slot(index: u32) -> Option<usize> {
    usize::try_from(index)
        .ok()
        .filter(|&index| index < MAX_BLOCKS)
}

/// Return the byte offset after the first complete event's blank line, if any, in all
/// three relay framings. Resume just before the previous scan end (`scanned`) to catch
/// a four-byte delimiter split across frames without rescanning the entire event.
fn event_end(buffer: &[u8], scanned: usize) -> Option<usize> {
    let from = scanned.saturating_sub(DELIMITER_OVERLAP);
    let end = find_frame_end(buffer, from);
    #[cfg(test)]
    tests::SCAN_POSITIONS.with(|cell| {
        let visited = end.map_or(buffer.len(), |(at, _)| at + 1);
        cell.set(cell.get() + visited.saturating_sub(from));
    });
    end.map(|(at, len)| at + len)
}

struct Unreadable;

/// A comment or keep-alive without data yields `Ok(None)`. Invalid UTF-8 or unknown event
/// data yields `Err`. Borrow the single data line in the common per-token case.
fn parse_event(block: &[u8]) -> Result<Option<MessageStreamEvent>, Unreadable> {
    let text = std::str::from_utf8(block).map_err(|_| Unreadable)?;
    let mut lines = text
        .split(['\r', '\n'])
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|rest| rest.strip_prefix(' ').unwrap_or(rest));
    let Some(first) = lines.next() else {
        return Ok(None);
    };
    let parsed = match lines.next() {
        None if first.trim().is_empty() => return Ok(None),
        None => serde_json::from_str(first),
        Some(second) => {
            let mut data = String::with_capacity(block.len());
            data.push_str(first);
            for line in std::iter::once(second).chain(lines) {
                data.push('\n');
                data.push_str(line);
            }
            serde_json::from_str(&data)
        }
    };
    parsed.map(Some).map_err(|_| Unreadable)
}

fn start_event(message: &Message) -> Option<Vec<u8>> {
    let data = serde_json::to_string(&MessageStreamEvent::MessageStart {
        message: message.clone(),
    })
    .ok()?;
    Some(format!("event: message_start\ndata: {data}\n\n").into_bytes())
}

#[cfg(test)]
#[path = "../../tests/unit/routers/message_threads/tests.rs"]
mod tests;
