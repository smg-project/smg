//! The recorder (`--record-upstream URL`, with `--record PATH`): a gRPC
//! worker that stands between a gateway and an engine. Every call that
//! reaches it, of any service and method, goes to the engine as the messages
//! it came in and the engine's answer comes back as the messages it sent: the
//! calls pass as raw messages, so no proto of this crate is applied to what
//! is handed through. Beside that, each `Generate` exchange of a scheduler
//! wire is read (vLLM, TokenSpeed, SGLang) and appended to the record file as
//! lines `--script` reads, one per choice the request asked: the prompt's
//! ids, the output ids
//! with the engine's cuts (`chunks`), the finish reason, the matched stop,
//! the counts, the sampled logprobs, the scores of the token ids a scoring
//! request asked, a refusal's status with the trailers
//! that say what kind of failure it is, and under `recorded`
//! what the request asked beyond its prompt. The gRPC workers of a process
//! keep the answers of `GetModelInfo` and `GetServerInfo` once each between
//! them, as the bytes of the message, in `PATH` with its extension replaced
//! by `info.jsonl` (one file they share, [`info_file`]); of a
//! server info answer's free-form maps it keeps what the gateway reads
//! ([`server_info`]). A `GetTokenizer` fetch that ends well goes there as
//! well, once a path: its chunks one behind the other, each behind its
//! length. One fetch waits for that at a time, up to the size a gateway
//! takes of a bundle; one that begins beside it, or grows past that size,
//! passes through and is not kept.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    future::Future,
    io::{ErrorKind, Write},
    path::PathBuf,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock, PoisonError, Weak,
    },
};

use axum::{extract::State, http::uri::PathAndQuery};
use bytes::{Buf, BufMut, Bytes};
use futures::{future::BoxFuture, Stream, StreamExt};
use prost::Message;
use serde_json::{json, Map, Value};
use smg_grpc_client::{
    engine_labels::ServerInfo, sglang_proto as sg, tokenizer_bundle::MAX_STREAM_BUNDLE_SIZE,
    tokenspeed_proto as ts, vllm_proto as vllm,
};
use tokio::net::TcpListener;
use tonic::{
    codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder},
    metadata::KeyAndValueRef,
    transport::{Channel, Endpoint, Server},
    Code, Request, Response, Status, Streaming,
};

use crate::{
    config::Config,
    replay::{append_owner_only, f32_json},
    script::{self, Refusal},
};

/// A message as its bytes, in either direction.
#[derive(Clone, Copy, Default)]
struct Raw;

impl Codec for Raw {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = Self;
    type Decoder = Self;

    fn encoder(&mut self) -> Self {
        Self
    }

    fn decoder(&mut self) -> Self {
        Self
    }
}

impl Encoder for Raw {
    type Item = Bytes;
    type Error = Status;

    fn encode(&mut self, item: Bytes, dst: &mut EncodeBuf<'_>) -> Result<(), Status> {
        dst.put(item);
        Ok(())
    }
}

impl Decoder for Raw {
    type Item = Bytes;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        Ok(Some(src.copy_to_bytes(src.remaining())))
    }
}

/// The scheduler wire a `Generate` call speaks, by its service's package.
#[derive(Clone, Copy)]
enum Wire {
    Vllm,
    TokenSpeed,
    Sglang,
}

impl Wire {
    fn name(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::TokenSpeed => "tokenspeed",
            Self::Sglang => "sglang",
        }
    }
}

/// What the recorder keeps of a call, by its path.
#[derive(Clone, Copy)]
enum Kept {
    Generate(Wire),
    ModelInfo,
    ServerInfo(Wire),
    Tokenizer,
    Nothing,
}

fn kept(path: &str) -> Kept {
    let wire = if path.starts_with("/vllm.grpc.engine.") {
        Wire::Vllm
    } else if path.starts_with("/tokenspeed.grpc.scheduler.") {
        Wire::TokenSpeed
    } else if path.starts_with("/sglang.grpc.scheduler.") {
        Wire::Sglang
    } else if path == "/trtllm.TrtllmService/GetTokenizer" {
        // Of the TensorRT-LLM wire the tokenizer fetch alone is kept: its
        // chunks are the shared proto's, and a replay of this wire reads it.
        return Kept::Tokenizer;
    } else {
        return Kept::Nothing;
    };
    match path.rsplit('/').next() {
        Some("Generate") => Kept::Generate(wire),
        Some("GetModelInfo") => Kept::ModelInfo,
        Some("GetServerInfo") => Kept::ServerInfo(wire),
        Some("GetTokenizer") => Kept::Tokenizer,
        _ => Kept::Nothing,
    }
}

#[derive(Clone)]
struct Recorder {
    upstream: Channel,
    limit: usize,
    file: Arc<Mutex<File>>,
    info: Arc<InfoFile>,
}

/// An info file as the recorders of this process that write it share it:
/// the gRPC workers of a process take one ([`info_file`]), so a path is kept
/// once between them.
struct InfoFile {
    /// The file with the paths it holds a line of.
    kept: Mutex<(File, HashSet<String>)>,
    /// Whether a tokenizer fetch holds its chunks for the file: one does at
    /// a time, so the chunks that wait are those of one fetch.
    fetching: AtomicBool,
}

/// The info files the running recorders of this process write, by the path
/// their flags state: the workers of a process state one.
static INFO_FILES: OnceLock<Mutex<HashMap<PathBuf, Weak<InfoFile>>>> = OnceLock::new();

/// The info file at `path` as the recorders of this process share it: the
/// one a running recorder writes under that path, else a new one over
/// `opened`. A recorder that starts once the last of its path has stopped
/// starts with no path kept, as a new process does.
fn info_file(path: PathBuf, opened: File) -> Arc<InfoFile> {
    let mut files = INFO_FILES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    files.retain(|_, file| file.strong_count() > 0);
    if let Some(file) = files.get(&path).and_then(Weak::upgrade) {
        return file;
    }
    let file = Arc::new(InfoFile {
        kept: Mutex::new((opened, HashSet::new())),
        fetching: AtomicBool::new(false),
    });
    files.insert(path, Arc::downgrade(&file));
    file
}

/// Serve the recorder on `listener` until `shutdown` resolves.
pub(super) async fn serve(
    cfg: &Config,
    upstream: &str,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    let recorder = match open(cfg, upstream) {
        Ok(recorder) => recorder,
        Err(e) => {
            tracing::error!("recorder: {e}");
            return;
        }
    };
    let router = axum::Router::new().fallback(forward).with_state(recorder);
    if let Err(e) = Server::builder()
        .initial_stream_window_size(Some(16 * 1024 * 1024))
        .initial_connection_window_size(Some(64 * 1024 * 1024))
        .max_frame_size(Some(1024 * 1024))
        .add_routes(tonic::service::Routes::from(router))
        .serve_with_incoming_shutdown(super::connections(listener), shutdown)
        .await
    {
        tracing::error!("recorder stopped: {e}");
    }
}

/// The parts of a recorder as `cfg` states them: the engine's endpoint, the
/// record file and the info file behind its path. What a process checks once
/// before any worker starts ([`super::recorder_starts`]).
pub(super) fn parts(
    cfg: &Config,
    upstream: &str,
) -> Result<(Endpoint, File, PathBuf, File), String> {
    let path = cfg
        .replay
        .record
        .as_ref()
        .ok_or("--record-upstream needs --record PATH")?;
    // Both files hold what the session carried: the owner's alone, as a
    // capture file is.
    let append = |path: &std::path::Path| {
        append_owner_only(path).map_err(|e| format!("{}: {e}", path.display()))
    };
    // The address may carry a credential: the error names the flag alone.
    let upstream = Endpoint::from_shared(upstream.replacen("grpc://", "http://", 1))
        .map_err(|e| format!("--record-upstream: {e}"))?;
    // An address with no scheme parses, as a bare host and port, and then
    // fails every call with nothing recorded: refused before a file is made.
    if upstream.uri().scheme().is_none() {
        return Err(
            "--record-upstream needs a scheme: http://HOST:PORT or grpc://HOST:PORT".to_string(),
        );
    }
    let upstream = upstream
        .initial_stream_window_size(16 * 1024 * 1024)
        .initial_connection_window_size(64 * 1024 * 1024)
        .tcp_nodelay(true);
    let record = append(path)?;
    let info_path = path.with_extension("info.jsonl");
    let info = append(&info_path)?;
    Ok((upstream, record, info_path, info))
}

fn open(cfg: &Config, upstream: &str) -> Result<Recorder, String> {
    let (upstream, record, info_path, info) = parts(cfg, upstream)?;
    Ok(Recorder {
        upstream: upstream.connect_lazy(),
        limit: cfg.grpc_max_message_bytes,
        file: Arc::new(Mutex::new(record)),
        info: info_file(info_path, info),
    })
}

/// Every path lands here: the call as a stream of raw messages each way.
async fn forward(
    State(recorder): State<Recorder>,
    request: axum::extract::Request,
) -> axum::response::Response {
    let path = request
        .uri()
        .path_and_query()
        .cloned()
        .unwrap_or_else(|| PathAndQuery::from_static("/"));
    let limit = recorder.limit;
    let mut grpc =
        tonic::server::Grpc::new(Raw).apply_max_message_size_config(Some(limit), Some(limit));
    grpc.streaming(Call { recorder, path }, request)
        .await
        .map(axum::body::Body::new)
}

struct Call {
    recorder: Recorder,
    path: PathAndQuery,
}

type Answered = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send>>;

/// The headers of one hop: the recorder's own transport states them again.
const HOP: [&str; 5] = [
    "grpc-encoding",
    "grpc-accept-encoding",
    "content-type",
    "content-length",
    "te",
];

impl tonic::server::StreamingService<Bytes> for Call {
    type Response = Bytes;
    type ResponseStream = Answered;
    type Future = BoxFuture<'static, Result<Response<Answered>, Status>>;

    fn call(&mut self, request: Request<Streaming<Bytes>>) -> Self::Future {
        let recorder = self.recorder.clone();
        let path = self.path.clone();
        Box::pin(async move {
            let exchange = Arc::new(Exchange {
                kept: kept(path.path()),
                path: path.path().to_string(),
                recorder: recorder.clone(),
                tapped: Mutex::new(Tapped::default()),
            });
            let (mut metadata, _, incoming) = request.into_parts();
            for name in HOP {
                metadata.remove(name);
            }
            // The status of a request message that did not read: the caller
            // reads it in place of what the engine says to the cut request.
            let unread = Arc::new(Mutex::new(None::<Status>));
            let asked = Arc::clone(&exchange);
            let failed = Arc::clone(&unread);
            let mut outgoing = Request::new(incoming.scan((), move |(), message| {
                let message = match message {
                    Ok(bytes) => {
                        asked.asked(&bytes);
                        Some(bytes)
                    }
                    // The forwarded request ends here: behind a message that
                    // did not read (one over the size limit) the stream has
                    // nothing more to hand on, and every later read of it
                    // fails again.
                    Err(status) => {
                        tracing::warn!(
                            "recorder: {}: a request message did not read: {:?}: {}",
                            asked.path,
                            status.code(),
                            status.message()
                        );
                        *failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(status);
                        None
                    }
                };
                std::future::ready(message)
            }));
            *outgoing.metadata_mut() = metadata;
            let mut client = tonic::client::Grpc::new(recorder.upstream.clone())
                .max_decoding_message_size(recorder.limit)
                .max_encoding_message_size(recorder.limit);
            client
                .ready()
                .await
                .map_err(|e| Status::unavailable(format!("the recorder's upstream: {e}")))?;
            let answer = match client.streaming(outgoing, path, Raw).await {
                Ok(answer) => answer,
                Err(status) => {
                    let status = taken(&unread).unwrap_or_else(|| unreached(status));
                    exchange.refused(&status);
                    return Err(status);
                }
            };
            let (mut metadata, answered, _) = answer.into_parts();
            for name in HOP {
                metadata.remove(name);
            }
            let answered = futures::stream::unfold(Some(answered), move |answered| {
                let exchange = Arc::clone(&exchange);
                let unread = Arc::clone(&unread);
                async move {
                    let mut answered = answered?;
                    let ended = match answered.message().await {
                        Ok(Some(bytes)) => {
                            exchange.answered(&bytes);
                            return Some((Ok(bytes), Some(answered)));
                        }
                        Ok(None) => None,
                        // A failure of the transport behind the engine's
                        // headers reads as one ahead of them.
                        Err(status) => Some(unreached(status)),
                    };
                    if let Some(status) = taken(&unread).or(ended) {
                        exchange.refused(&status);
                        return Some((Err(status), None));
                    }
                    exchange.ended_well();
                    // The call ended well: the trailers the engine sent with
                    // its OK go on behind the last message. A status of the
                    // code OK is written as the trailers of a call that
                    // ended well, with its metadata.
                    let mut trailers = answered.trailers().await.ok().flatten()?;
                    for name in HOP.into_iter().chain(["grpc-status", "grpc-message"]) {
                        trailers.remove(name);
                    }
                    (!trailers.is_empty())
                        .then(|| (Err(Status::with_metadata(Code::Ok, "", trailers)), None))
                }
            });
            let mut response = Response::new(Box::pin(answered) as Answered);
            *response.metadata_mut() = metadata;
            Ok(response)
        })
    }
}

/// The status kept of a request message that did not read, taken once.
fn taken(unread: &Mutex<Option<Status>>) -> Option<Status> {
    unread.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// A status that ended a call, as the caller reads it. One the client made
/// of an error of the transport (the engine could not be reached, the
/// connection failed under the call, or the engine reset the call's stream)
/// carries that error as its source: it names the recorder's upstream ahead
/// of its words and keeps its code, the one a caller of the engine itself
/// reads (`UNAVAILABLE` for a failed connect, the code of its reason for a
/// reset). Every other status carries no source and passes as it is: one
/// read off the wire, one the client made of an answer that ended with no
/// gRPC status, and one it made of an answer it could not read: a message
/// over the recorder's size limit (`OUT_OF_RANGE`), one cut short or with
/// a compressed flag it could not follow (`INTERNAL`), an encoding it does
/// not take (`UNIMPLEMENTED`). The status of the transport stays the source
/// of the one handed on: that source is how the call knows it writes no line.
fn unreached(status: Status) -> Status {
    match std::error::Error::source(&status) {
        Some(_) => {
            let words = format!("the recorder's upstream: {}", status.message());
            let mut unreached = Status::new(status.code(), words);
            unreached.set_source(Arc::new(status));
            unreached
        }
        None => status,
    }
}

/// One call as the recorder saw it: written when the call is over, however
/// it ended (the engine's completion, a status, or the gateway letting go),
/// where it holds a request message that reads as a request of its wire:
/// a call that held none (the engine not reached, the request message not
/// read) writes no line, nor does one the transport ended with an error
/// (what the engine would have answered is not known).
struct Exchange {
    kept: Kept,
    path: String,
    recorder: Recorder,
    tapped: Mutex<Tapped>,
}

#[derive(Default)]
struct Tapped {
    request: Option<Bytes>,
    choices: BTreeMap<u32, Choice>,
    status: Option<Refusal>,
    /// The call ended with an error of the transport (a status with a
    /// source): what the engine would have answered is not known, and the
    /// call writes no line.
    lost: bool,
    /// A frame numbered a choice at or past [`CHOICES`]: nothing is kept of
    /// it but this.
    strayed: bool,
    /// The chunks of a tokenizer fetch so far, each behind its length.
    fetched: Vec<u8>,
    /// Whether this tokenizer fetch holds its chunks for the info file,
    /// settled at its first chunk.
    waits: Option<bool>,
}

/// The most choices a request asks: what a gateway sends at most.
const CHOICES: u32 = 128;

#[derive(Default)]
struct Choice {
    ids: Vec<u32>,
    chunks: Vec<usize>,
    logprobs: Vec<f32>,
    /// The prompt and the cached tokens the last chunk stated: what the line
    /// states where no completion came.
    counted: Option<(u32, u32)>,
    complete: Option<Completed>,
}

struct Completed {
    output_ids: Vec<u32>,
    finish_reason: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    matched_stop: Value,
    logprobs: Vec<f32>,
    scores: Option<(Vec<u32>, Vec<f32>)>,
}

/// The scores a completion of the SGLang wire carries for the token ids its
/// request asked, the ids and their logprobs: the one row of a prefill-only
/// scoring request. A completion with a row for each output token keeps none.
fn scores(logprobs: Option<&sg::OutputLogProbs>) -> Option<(Vec<u32>, Vec<f32>)> {
    match logprobs?.token_ids_logprobs.as_slice() {
        [row] => Some((row.token_ids.clone(), row.values.clone())),
        _ => None,
    }
}

/// The other two wires carry no scores row.
fn no_scores<T>(_: Option<&T>) -> Option<(Vec<u32>, Vec<f32>)> {
    None
}

/// One answer message of a `Generate` stream, read off its wire: the three
/// protos name these fields alike, and `$scores` reads the scores row of a
/// completion where the wire has one.
macro_rules! answered {
    ($proto:ident, $bytes:expr, $tapped:expr, $scores:expr) => {{
        use $proto::{generate_complete::MatchedStop, generate_response::Response as Piece};
        match $proto::GenerateResponse::decode($bytes)
            .ok()
            .and_then(|m| m.response)
        {
            Some(Piece::Chunk(chunk)) if chunk.index < CHOICES => {
                let choice = $tapped.choices.entry(chunk.index).or_default();
                choice.counted = Some((chunk.prompt_tokens, chunk.cached_tokens));
                choice.chunks.push(chunk.token_ids.len());
                choice.ids.extend(chunk.token_ids);
                if let Some(logprobs) = chunk.output_logprobs {
                    choice.logprobs.extend(logprobs.token_logprobs);
                }
            }
            Some(Piece::Complete(complete)) if complete.index < CHOICES => {
                let scores = $scores(complete.output_logprobs.as_ref());
                $tapped.choices.entry(complete.index).or_default().complete = Some(Completed {
                    output_ids: complete.output_ids,
                    finish_reason: complete.finish_reason,
                    prompt_tokens: complete.prompt_tokens,
                    completion_tokens: complete.completion_tokens,
                    cached_tokens: complete.cached_tokens,
                    matched_stop: match complete.matched_stop {
                        Some(MatchedStop::MatchedTokenId(id)) => json!(id),
                        Some(MatchedStop::MatchedStopStr(text)) => json!(text),
                        None => Value::Null,
                    },
                    logprobs: complete
                        .output_logprobs
                        .map(|logprobs| logprobs.token_logprobs)
                        .unwrap_or_default(),
                    scores,
                });
            }
            Some(_) => $tapped.strayed = true,
            None => {}
        }
    }};
}

/// One line of the info file: the path of an answer and its bytes in hex,
/// as `json!` writes the two. The line is written into one string of its
/// whole size, for an answer may be a tokenizer of some MiB; hex digits need
/// no escaping.
fn info_line(path: &str, bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    const AHEAD: &str = "{\"path\":";
    const BETWEEN: &str = ",\"answer_hex\":\"";
    const BEHIND: &str = "\"}\n";
    let path = Value::from(path).to_string();
    let mut line = String::with_capacity(
        AHEAD.len() + path.len() + BETWEEN.len() + 2 * bytes.len() + BEHIND.len(),
    );
    line.push_str(AHEAD);
    line.push_str(&path);
    line.push_str(BETWEEN);
    for byte in bytes {
        line.push(char::from(DIGITS[usize::from(byte >> 4)]));
        line.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    line.push_str(BEHIND);
    line
}

impl Exchange {
    fn tapped(&self) -> std::sync::MutexGuard<'_, Tapped> {
        self.tapped.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The info file with the paths it holds a line of.
    fn info(&self) -> std::sync::MutexGuard<'_, (File, HashSet<String>)> {
        self.recorder
            .info
            .kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// A message of the request: the first is the request of a unary or
    /// server-streaming call.
    fn asked(&self, bytes: &Bytes) {
        if matches!(self.kept, Kept::Generate(_)) {
            self.tapped().request.get_or_insert_with(|| bytes.clone());
        }
    }

    /// The status a call ended with: its code, its message and the trailers
    /// by which a worker says what kind of failure it reports (the ones
    /// named `smg-...`: whose fault a media failure is, a constraint the
    /// engine refused); the transport's own headers stay out.
    fn refused(&self, status: &Status) {
        let trailers = status
            .metadata()
            .iter()
            .filter_map(|entry| match entry {
                KeyAndValueRef::Ascii(name, value) if name.as_str().starts_with("smg-") => {
                    Some((name.as_str().to_string(), value.to_str().ok()?.to_string()))
                }
                _ => None,
            })
            .collect();
        let mut tapped = self.tapped();
        tapped.lost = std::error::Error::source(status).is_some();
        tapped.status = Some(Refusal {
            code: status.code() as i32,
            message: status.message().to_string(),
            trailers,
        });
    }

    /// A chunk of a tokenizer fetch: it waits behind its length until the
    /// call ends. Nothing waits once the info file holds a fetch of the
    /// path: that file keeps the first. One fetch waits at a time: one that
    /// begins while another waits passes through whole and is not kept, so
    /// the chunks held are those of one bundle. They are held up to
    /// [`MAX_STREAM_BUNDLE_SIZE`], what a gateway takes of a bundle: a fetch
    /// that grows past it holds nothing more, is not kept, and lets the next
    /// fetch wait.
    fn fetched(&self, bytes: &Bytes) {
        let settled = self.tapped().waits;
        let waits = settled.unwrap_or_else(|| {
            let held = self.info().1.contains(&self.path);
            let waits = !held && !self.recorder.info.fetching.swap(true, Ordering::AcqRel);
            self.tapped().waits = Some(waits);
            waits
        });
        if !waits {
            return;
        }
        let mut tapped = self.tapped();
        if tapped.fetched.len().saturating_add(bytes.len()) > MAX_STREAM_BUNDLE_SIZE {
            tapped.fetched = Vec::new();
            tapped.waits = Some(false);
            drop(tapped);
            self.recorder.info.fetching.store(false, Ordering::Release);
            tracing::warn!(
                "recorder: a tokenizer fetch above {MAX_STREAM_BUNDLE_SIZE} bytes is not kept"
            );
            return;
        }
        if prost::encode_length_delimiter(bytes.len(), &mut tapped.fetched).is_ok() {
            tapped.fetched.extend_from_slice(bytes);
        }
    }

    /// The call ended well. A tokenizer fetch goes to the info file whole,
    /// as the one answer of its path: its chunks, one behind the other. A
    /// fetch that a status ended, or that its caller let go, does not come
    /// here and is not kept.
    fn ended_well(&self) {
        if !matches!(self.kept, Kept::Tokenizer) {
            return;
        }
        let fetched = std::mem::take(&mut self.tapped().fetched);
        if !fetched.is_empty() {
            self.keep_info(&fetched);
        }
    }

    /// An info answer, the first of its path the info file took: one line of
    /// that file. A line the file took nothing of is written by the next
    /// answer of its path; one it took a part of is not written again, so no
    /// line follows a part of a line.
    fn keep_info(&self, bytes: &[u8]) {
        let held = self.info().1.contains(&self.path);
        if held {
            return;
        }
        // The line is built with the info file free: an answer may be a
        // tokenizer of some MiB, and other calls keep theirs meanwhile.
        let line = info_line(&self.path, bytes);
        let mut info = self.info();
        if info.1.contains(&self.path) {
            return;
        }
        // One write call a line, as a record line is written: a recorder
        // of another process may append through a handle of its own.
        let mut rest = line.as_bytes();
        while !rest.is_empty() {
            match info.0.write(rest) {
                Ok(0) => {
                    tracing::error!("recorder: the info file took no more of a line");
                    break;
                }
                Ok(taken) => rest = &rest[taken..],
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => {
                    tracing::error!("recorder: the info file: {e}");
                    break;
                }
            }
        }
        if rest.len() < line.len() {
            info.1.insert(self.path.clone());
        }
    }

    fn answered(&self, bytes: &Bytes) {
        match self.kept {
            Kept::Nothing => {}
            Kept::ModelInfo => self.keep_info(bytes),
            Kept::Tokenizer => self.fetched(bytes),
            Kept::ServerInfo(wire) => match server_info(wire, bytes) {
                Some(kept) => self.keep_info(&kept),
                None => tracing::error!(
                    "recorder: a server info answer that does not read as its wire's is not kept"
                ),
            },
            Kept::Generate(wire) => {
                let mut tapped = self.tapped();
                let bytes = bytes.clone();
                match wire {
                    Wire::Vllm => answered!(vllm, bytes, tapped, no_scores),
                    Wire::TokenSpeed => answered!(ts, bytes, tapped, no_scores),
                    Wire::Sglang => answered!(sg, bytes, tapped, scores),
                }
            }
        }
    }
}

/// A `GetServerInfo` answer as the info file keeps it. An engine hands two
/// free-form maps there, the arguments it was started with and its
/// scheduler's state, and a start argument may be a credential: of each map
/// the recorder keeps the entries the gateway reads as a label
/// ([`ServerInfo::to_labels`]) and no other, so a replay states the labels
/// the engine stated and the file holds no argument nobody reads. The vLLM
/// wire's answer has no such map and is kept as it came. `None` when the
/// bytes do not read as the wire's answer.
fn server_info(wire: Wire, bytes: &Bytes) -> Option<Vec<u8>> {
    macro_rules! read {
        ($proto:ident, $wire:ident) => {{
            let mut info = $proto::GetServerInfoResponse::decode(bytes.clone()).ok()?;
            info.server_args = read_entries(info.server_args.take(), |server_args| {
                ServerInfo::$wire(Box::new($proto::GetServerInfoResponse {
                    server_args,
                    ..Default::default()
                }))
                .to_labels()
            });
            info.scheduler_info = read_entries(info.scheduler_info.take(), |scheduler_info| {
                ServerInfo::$wire(Box::new($proto::GetServerInfoResponse {
                    scheduler_info,
                    ..Default::default()
                }))
                .to_labels()
            });
            info.encode_to_vec()
        }};
    }
    Some(match wire {
        Wire::Vllm => bytes.to_vec(),
        Wire::TokenSpeed => read!(ts, TokenSpeed),
        Wire::Sglang => read!(sg, Sglang),
    })
}

/// The entries of `map` that change what `labels` reads, each asked alone.
fn read_entries<L: PartialEq>(
    map: Option<prost_types::Struct>,
    labels: impl Fn(Option<prost_types::Struct>) -> L,
) -> Option<prost_types::Struct> {
    let mut map = map?;
    let unread = labels(None);
    map.fields.retain(|name, value| {
        let fields = [(name.clone(), value.clone())].into();
        labels(Some(prost_types::Struct { fields })) != unread
    });
    Some(map)
}

/// The prompt's ids of a `Generate` request and what it asks beyond them,
/// as the wire's own worker reads it at a replay; `None` when the bytes do
/// not read as the wire's request.
fn asked(wire: Wire, bytes: &Bytes) -> Option<(Vec<u32>, Value)> {
    let bytes = bytes.clone();
    Some(match wire {
        Wire::Vllm => {
            let request = vllm::GenerateRequest::decode(bytes).ok()?;
            let asked = super::vllm::asked(&request);
            let ids = match request.input {
                Some(vllm::generate_request::Input::Tokenized(tokenized)) => tokenized.input_ids,
                _ => Vec::new(),
            };
            (ids, asked)
        }
        Wire::TokenSpeed => {
            let request = ts::GenerateRequest::decode(bytes).ok()?;
            let asked = super::tokenspeed::asked(&request);
            (
                request.tokenized.map(|t| t.input_ids).unwrap_or_default(),
                asked,
            )
        }
        Wire::Sglang => {
            let request = sg::GenerateRequest::decode(bytes).ok()?;
            let asked = super::sglang::asked(&request);
            (super::sglang::recorded_prompt(request), asked)
        }
    })
}

impl Drop for Exchange {
    fn drop(&mut self) {
        // A tokenizer fetch that waited for the info file waits no longer,
        // kept or not: the next fetch may.
        if matches!(self.kept, Kept::Tokenizer) {
            let tapped = self
                .tapped
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            if tapped.waits == Some(true) {
                self.recorder.info.fetching.store(false, Ordering::Release);
            }
            return;
        }
        let Kept::Generate(wire) = self.kept else {
            return;
        };
        let tapped = self
            .tapped
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if tapped.lost {
            return;
        }
        let Some((input_ids, asked)) = tapped.request.take().and_then(|b| asked(wire, &b)) else {
            return;
        };
        // What the request asks beyond its prompt, folded as a replay folds
        // it: two requests of one prompt that ask alike share their key.
        let variant = script::ask_fold(&asked);
        // A line for each choice the request asked (up to the 128 a gateway
        // sends), whatever the call lived to deliver: the calls of one key
        // hold the same count of lines, so a replay hands each call its own.
        let choices = asked.get("n").and_then(Value::as_u64);
        let choices = choices.map_or(1, |n| n.clamp(1, u64::from(CHOICES)));
        for index in 0..u32::try_from(choices).unwrap_or(1) {
            tapped.choices.entry(index).or_default();
        }
        // A choice the engine numbered past the count asked gets no line: a
        // line more than its key's other calls hold would hand every later
        // call of the key its neighbour's answer.
        let stray = tapped
            .choices
            .split_off(&u32::try_from(choices).unwrap_or(1));
        if tapped.strayed || !stray.is_empty() {
            tracing::warn!(
                "recorder: the engine numbered a choice past the {choices} its request asked: \
                 that choice is not recorded"
            );
        }
        let mut lines = Vec::new();
        for (index, choice) in &tapped.choices {
            let complete = choice.complete.as_ref();
            // The chunks carried the output where one of them held a token;
            // else the completion did, were a chunk of no tokens ahead of it.
            let chunked = !choice.ids.is_empty();
            let output_ids = match complete {
                Some(complete) if !chunked => &complete.output_ids,
                _ => &choice.ids,
            };
            let logprobs = match complete {
                Some(complete) if !chunked => &complete.logprobs,
                _ => &choice.logprobs,
            };
            let mut line = Map::new();
            line.insert("input_ids".into(), json!(input_ids));
            if output_ids.is_empty() {
                line.insert("output_text".into(), json!(""));
            } else {
                line.insert("output_ids".into(), json!(output_ids));
            }
            // The cuts of every chunk seen, were it one of no tokens. A
            // streamed call that carried its output in the completion alone
            // states that it had none: a replay streams no chunk either.
            let alone = asked.get("stream") == Some(&json!(true)) && !output_ids.is_empty();
            if !choice.chunks.is_empty() || alone {
                line.insert("chunks".into(), json!(choice.chunks));
            }
            let finish_reason = match (complete, &tapped.status) {
                (Some(complete), _) => complete.finish_reason.as_str(),
                (None, Some(_)) => "error",
                (None, None) => "abort",
            };
            line.insert("finish_reason".into(), json!(finish_reason));
            if let Some(complete) = complete {
                if !complete.matched_stop.is_null() {
                    line.insert("matched_stop".into(), complete.matched_stop.clone());
                }
                line.insert("prompt_tokens".into(), json!(complete.prompt_tokens));
                line.insert("cached_tokens".into(), json!(complete.cached_tokens));
                line.insert(
                    "completion_tokens".into(),
                    json!(complete.completion_tokens),
                );
            } else if let Some((prompt_tokens, cached_tokens)) = choice.counted {
                // No completion came: the frames of the replay state what
                // the engine's last chunk stated.
                line.insert("prompt_tokens".into(), json!(prompt_tokens));
                line.insert("cached_tokens".into(), json!(cached_tokens));
            }
            if !logprobs.is_empty() && logprobs.len() == output_ids.len() {
                let logprobs: Vec<Value> = logprobs.iter().copied().map(f32_json).collect();
                line.insert("logprobs".into(), json!(logprobs));
            }
            // The scores of the token ids the request asked, in its order:
            // what a replay hands a scoring request back.
            if let Some((ids, values)) = complete.and_then(|c| c.scores.as_ref()) {
                if asked.get("token_ids_logprob") == Some(&json!(ids)) {
                    let values: Vec<Value> = values.iter().copied().map(f32_json).collect();
                    line.insert("token_id_logprobs".into(), json!(values));
                }
            }
            if let Some(refusal) = &tapped.status {
                let mut status = json!({ "code": refusal.code, "message": refusal.message });
                if !refusal.trailers.is_empty() {
                    let trailers: Map<String, Value> = refusal
                        .trailers
                        .iter()
                        .map(|(name, value)| (name.clone(), json!(value)))
                        .collect();
                    status["trailers"] = Value::Object(trailers);
                }
                line.insert("status".into(), status);
            }
            line.insert(
                "recorded".into(),
                json!({
                    "wire": wire.name(),
                    "index": index,
                    "variant": format!("{variant:016x}"),
                    "asked": asked,
                    "complete_ids": complete.map(|c| c.output_ids.len()),
                }),
            );
            lines.push(Value::Object(line).to_string());
        }
        let mut text = lines.join("\n");
        text.push('\n');
        let mut file = self
            .recorder
            .file
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Err(e) = file.write_all(text.as_bytes()) {
            tracing::error!("recorder: the record file: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use smg_grpc_client::engine_labels::ServerInfo as Gateway;

    use super::*;

    /// A call of `path` at a recorder whose two files stand under `dir`, in
    /// front of an engine no test reaches.
    fn exchange(dir: &Path, path: &str) -> Exchange {
        let mut cfg = Config::default();
        cfg.replay.record = Some(dir.join("session.jsonl"));
        Exchange {
            kept: kept(path),
            path: path.to_string(),
            recorder: open(&cfg, "http://127.0.0.1:9").expect("a recorder on two new files"),
            tapped: Mutex::default(),
        }
    }

    /// The one answer the info file under `dir` holds, as its bytes.
    fn kept_answer(dir: &Path) -> Vec<u8> {
        let info = std::fs::read_to_string(dir.join("session.info.jsonl")).expect("the info file");
        let line: Value = serde_json::from_str(info.trim_end()).expect("one line");
        let hex = line["answer_hex"].as_str().expect("the answer in hex");
        hex.as_bytes()
            .chunks(2)
            .map(|pair| {
                let pair = std::str::from_utf8(pair).expect("hex digits");
                u8::from_str_radix(pair, 16).expect("a byte in hex")
            })
            .collect()
    }

    /// The info file keeps of a server info answer the entries the gateway
    /// reads as labels and no other start argument: a key an engine was
    /// started with stays out of the file, and the labels read as before.
    #[tokio::test]
    async fn a_start_argument_nobody_reads_stays_out_of_the_info_file() {
        let text = |value: &str| prost_types::Value {
            kind: Some(prost_types::value::Kind::StringValue(value.to_string())),
        };
        let args = prost_types::Struct {
            fields: [
                ("api_key".to_string(), text("a-key-of-the-engine")),
                ("mm_processor".to_string(), text("a-processor")),
            ]
            .into(),
        };

        let dir = tempfile::tempdir().expect("temp dir");
        let whole = sg::GetServerInfoResponse {
            server_args: Some(args.clone()),
            scheduler_info: Some(args.clone()),
            sglang_version: "1.2.3".to_string(),
            ..Default::default()
        };
        exchange(
            dir.path(),
            "/sglang.grpc.scheduler.SglangScheduler/GetServerInfo",
        )
        .answered(&Bytes::from(whole.encode_to_vec()));
        let kept = sg::GetServerInfoResponse::decode(kept_answer(dir.path()).as_slice())
            .expect("the kept answer reads as the wire's");
        let names = |map: &Option<prost_types::Struct>| -> Vec<String> {
            map.iter()
                .flat_map(|map| map.fields.keys().cloned())
                .collect()
        };
        assert_eq!(names(&kept.server_args), ["mm_processor"]);
        assert!(names(&kept.scheduler_info).is_empty());
        assert_eq!(kept.sglang_version, "1.2.3");
        assert_eq!(
            Gateway::Sglang(Box::new(kept)).to_labels(),
            Gateway::Sglang(Box::new(whole)).to_labels(),
            "the gateway reads the kept answer as it reads the engine's"
        );

        let dir = tempfile::tempdir().expect("temp dir");
        let whole = ts::GetServerInfoResponse {
            server_args: Some(args),
            tokenspeed_version: "4.5.6".to_string(),
            ..Default::default()
        };
        exchange(
            dir.path(),
            "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/GetServerInfo",
        )
        .answered(&Bytes::from(whole.encode_to_vec()));
        let kept = ts::GetServerInfoResponse::decode(kept_answer(dir.path()).as_slice())
            .expect("the kept answer reads as the wire's");
        assert!(!names(&kept.server_args).contains(&"api_key".to_string()));
        assert_eq!(kept.tokenspeed_version, "4.5.6");
        assert_eq!(
            Gateway::TokenSpeed(Box::new(kept)).to_labels(),
            Gateway::TokenSpeed(Box::new(whole)).to_labels(),
            "the gateway reads the kept answer as it reads the engine's"
        );
    }

    /// The info file keeps of a TokenSpeed server info the scheduler entries
    /// the gateway reads as labels (the shared memory namespace and the cache
    /// trace epochs) and the engine's constrained decoding policy, and no
    /// scheduler entry nobody reads: the labels read as the engine's.
    #[tokio::test]
    async fn a_scheduler_entry_the_gateway_reads_stays_in_the_info_file() {
        use prost_types::value::Kind;

        let value = |kind: Kind| prost_types::Value { kind: Some(kind) };
        let text = |text: &str| value(Kind::StringValue(text.to_string()));
        let whole = ts::GetServerInfoResponse {
            scheduler_info: Some(prost_types::Struct {
                fields: [
                    ("shm_namespace_id".to_string(), text("a-namespace")),
                    (
                        "cache_trace_epochs".to_string(),
                        value(Kind::ListValue(prost_types::ListValue {
                            values: vec![text("epoch-1"), text("epoch-2")],
                        })),
                    ),
                    (
                        "waiting_requests".to_string(),
                        value(Kind::NumberValue(3.0)),
                    ),
                ]
                .into(),
            }),
            tokenspeed_version: "4.5.6".to_string(),
            constrained_decoding: "always".to_string(),
            ..Default::default()
        };

        let dir = tempfile::tempdir().expect("temp dir");
        exchange(
            dir.path(),
            "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/GetServerInfo",
        )
        .answered(&Bytes::from(whole.encode_to_vec()));
        let kept = ts::GetServerInfoResponse::decode(kept_answer(dir.path()).as_slice())
            .expect("the kept answer reads as the wire's");
        let mut names: Vec<&str> = kept
            .scheduler_info
            .iter()
            .flat_map(|map| map.fields.keys().map(String::as_str))
            .collect();
        names.sort_unstable();
        assert_eq!(names, ["cache_trace_epochs", "shm_namespace_id"]);
        assert_eq!(kept.constrained_decoding, "always");
        let labels = Gateway::TokenSpeed(Box::new(kept)).to_labels();
        assert_eq!(
            labels.get("shm_namespace_id").map(String::as_str),
            Some("a-namespace")
        );
        assert_eq!(
            labels.get("cache_trace_epochs").map(String::as_str),
            Some(r#"["epoch-1","epoch-2"]"#)
        );
        assert_eq!(
            labels,
            Gateway::TokenSpeed(Box::new(whole)).to_labels(),
            "the gateway reads the kept answer as it reads the engine's"
        );
    }

    /// A call the transport ended with an error writes no line: what the
    /// engine would have answered is not known. A status the engine sent
    /// still writes its line.
    #[tokio::test]
    async fn a_call_the_transport_broke_under_writes_no_line() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate";
        let request = |input_ids: Vec<u32>| {
            let request = ts::GenerateRequest {
                tokenized: Some(ts::TokenizedInput {
                    input_ids,
                    original_text: String::new(),
                }),
                ..Default::default()
            };
            Bytes::from(request.encode_to_vec())
        };
        let chunk = ts::GenerateResponse {
            response: Some(ts::generate_response::Response::Chunk(
                ts::GenerateStreamChunk {
                    token_ids: vec![5],
                    ..Default::default()
                },
            )),
            ..Default::default()
        };

        let broken = exchange(dir.path(), path);
        broken.asked(&request(vec![1, 2, 3]));
        broken.answered(&Bytes::from(chunk.encode_to_vec()));
        let reset = std::io::Error::new(ErrorKind::ConnectionReset, "connection reset");
        broken.refused(&unreached(Status::from_error(Box::new(reset))));
        drop(broken);

        let refused = exchange(dir.path(), path);
        refused.asked(&request(vec![4, 5]));
        refused.refused(&Status::invalid_argument(
            "a constraint the engine does not take",
        ));
        drop(refused);

        let record = std::fs::read_to_string(dir.path().join("session.jsonl")).unwrap_or_default();
        let lines: Vec<Value> = record
            .lines()
            .map(|line| serde_json::from_str(line).expect("a line of the record"))
            .collect();
        assert_eq!(
            lines.len(),
            1,
            "no line for the call the transport broke under"
        );
        assert_eq!(lines[0]["input_ids"], json!([4, 5]));
        assert_eq!(lines[0]["status"]["code"], json!(3));
    }

    /// A stream the engine resets with `NO_ERROR` behind its headers ends as
    /// an answer with no gRPC status: the client makes that status with no
    /// source, so the call keeps its line, read with the client's code.
    #[tokio::test]
    async fn a_no_error_reset_behind_the_headers_keeps_its_line() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let address = listener.local_addr().expect("its address");
        // An engine that writes the frames of HTTP/2 by hand: its settings,
        // the headers of an answer on the first stream, then the reset.
        #[expect(
            clippy::disallowed_methods,
            reason = "the engine task is aborted once the answer has ended"
        )]
        let engine = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("the client");
            let mut preface = [0u8; 24];
            socket.read_exact(&mut preface).await.expect("the preface");
            socket
                .write_all(&[0, 0, 0, 4, 0, 0, 0, 0, 0])
                .await
                .expect("the settings");
            loop {
                let mut head = [0u8; 9];
                socket.read_exact(&mut head).await.expect("a frame");
                let len = (usize::from(head[0]) << 16)
                    | (usize::from(head[1]) << 8)
                    | usize::from(head[2]);
                let mut payload = vec![0u8; len];
                socket.read_exact(&mut payload).await.expect("its payload");
                match (head[3], head[4]) {
                    (4, 0) => socket
                        .write_all(&[0, 0, 0, 4, 1, 0, 0, 0, 0])
                        .await
                        .expect("the settings ack"),
                    (1, _) => break,
                    _ => {}
                }
            }
            // `:status: 200` by its static index, then `content-type` by its
            // static name with the value written out.
            let mut block = vec![0x88, 0x0f, 0x10, 16];
            block.extend_from_slice(b"application/grpc");
            let len = u8::try_from(block.len()).expect("a short block");
            let mut frames = vec![0, 0, len, 1, 4, 0, 0, 0, 1];
            frames.extend_from_slice(&block);
            frames.extend_from_slice(&[0, 0, 4, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
            socket
                .write_all(&frames)
                .await
                .expect("the headers, the reset");
            let mut rest = Vec::new();
            let _ = socket.read_to_end(&mut rest).await;
        });

        let path = "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate";
        let request = ts::GenerateRequest {
            tokenized: Some(ts::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            ..Default::default()
        };
        let request = Bytes::from(request.encode_to_vec());
        let channel = Endpoint::from_shared(format!("http://{address}"))
            .expect("an endpoint")
            .connect()
            .await
            .expect("a channel");
        let mut client = tonic::client::Grpc::new(channel);
        client.ready().await.expect("the client is ready");
        let mut answered = client
            .server_streaming(
                Request::new(request.clone()),
                PathAndQuery::from_static(path),
                Raw,
            )
            .await
            .expect("the headers of the answer")
            .into_inner();
        let status = tokio::time::timeout(std::time::Duration::from_secs(10), answered.message())
            .await
            .expect("the reset ends the answer")
            .expect_err("an answer with no gRPC status");
        engine.abort();
        assert!(std::error::Error::source(&status).is_none(), "{status:?}");

        let dir = tempfile::tempdir().expect("temp dir");
        let call = exchange(dir.path(), path);
        call.asked(&request);
        call.refused(&unreached(status));
        drop(call);
        let record = std::fs::read_to_string(dir.path().join("session.jsonl")).unwrap_or_default();
        assert_eq!(record.lines().count(), 1, "the call keeps its line");
        let line: Value = serde_json::from_str(record.trim_end()).expect("a line of the record");
        assert_eq!(line["status"]["code"], json!(2));
    }

    /// A frame that numbers a choice its request did not ask leaves no line
    /// (the calls of one key hold the same count of lines, on which the turn
    /// of a replay stands), and one numbered past the most a request asks
    /// leaves nothing at all.
    #[tokio::test]
    async fn a_choice_the_request_did_not_ask_gets_no_line() {
        let dir = tempfile::tempdir().expect("temp dir");
        let call = exchange(
            dir.path(),
            "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate",
        );
        let request = ts::GenerateRequest {
            tokenized: Some(ts::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            ..Default::default()
        };
        call.asked(&Bytes::from(request.encode_to_vec()));
        for index in [0, 7, 4_000_000] {
            let chunk = ts::GenerateStreamChunk {
                token_ids: vec![5],
                index,
                ..Default::default()
            };
            let frame = ts::GenerateResponse {
                response: Some(ts::generate_response::Response::Chunk(chunk)),
                ..Default::default()
            };
            call.answered(&Bytes::from(frame.encode_to_vec()));
        }
        assert_eq!(
            call.tapped().choices.keys().copied().collect::<Vec<_>>(),
            [0, 7],
            "no entry for a choice past the most a request asks"
        );
        drop(call);

        let record =
            std::fs::read_to_string(dir.path().join("session.jsonl")).expect("the record file");
        let indexes: Vec<u64> = record
            .lines()
            .map(|line| {
                let line: Value = serde_json::from_str(line).expect("a line of the record");
                line["recorded"]["index"].as_u64().expect("its index")
            })
            .collect();
        assert_eq!(indexes, [0], "one line: the choice the request asked");
    }

    /// An info answer whose line the file took nothing of is written by the
    /// next answer of its path, and the answers behind that one are not.
    #[tokio::test]
    async fn an_info_answer_the_file_did_not_take_is_written_by_the_next() {
        let dir = tempfile::tempdir().expect("temp dir");
        let call = exchange(
            dir.path(),
            "/sglang.grpc.scheduler.SglangScheduler/GetModelInfo",
        );
        // A handle that takes no write stands in for a file that refuses one.
        let refusing = File::open(dir.path().join("session.info.jsonl")).expect("read only");
        let hand = |handle: File| {
            let mut info = call.recorder.info.kept.lock().expect("the info file");
            std::mem::replace(&mut info.0, handle)
        };
        let taking = hand(refusing);
        call.keep_info(b"first");
        drop(hand(taking));
        call.keep_info(b"second");
        call.keep_info(b"third");
        assert_eq!(kept_answer(dir.path()), b"second", "one line, the second");
    }

    /// A line states that its call had no chunk only where the call was
    /// streamed and its completion alone carried output ids. Where no chunk
    /// came, a call that asked no stream and a streamed call whose
    /// completion holds no id write no cuts: a replay frames their answers
    /// as it frames any other.
    #[tokio::test]
    async fn a_unary_call_and_a_completion_of_no_ids_write_no_cuts() {
        use ts::generate_response::Response as Piece;
        for (stream, tokens) in [(false, 3), (true, 0)] {
            let dir = tempfile::tempdir().expect("temp dir");
            let call = exchange(
                dir.path(),
                "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate",
            );
            let request = ts::GenerateRequest {
                tokenized: Some(ts::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                stream,
                ..Default::default()
            };
            call.asked(&Bytes::from(request.encode_to_vec()));
            let output_ids: Vec<u32> = (7..7 + tokens).collect();
            // A finish reason a line cannot read by leaving it out, and one
            // token more than the ids.
            let complete = ts::GenerateResponse {
                response: Some(Piece::Complete(ts::GenerateComplete {
                    output_ids: output_ids.clone(),
                    finish_reason: "length".to_string(),
                    completion_tokens: tokens + 1,
                    ..Default::default()
                })),
                ..Default::default()
            };
            call.answered(&Bytes::from(complete.encode_to_vec()));
            drop(call);

            let record =
                std::fs::read_to_string(dir.path().join("session.jsonl")).expect("the record file");
            let line: Value = serde_json::from_str(record.trim_end()).expect("one line");
            let answer = script::Answer::parse(&line)
                .expect("a line the script reads")
                .answer;
            assert!(
                line.get("chunks").is_none(),
                "stream {stream}, {tokens} ids"
            );
            assert_eq!(answer.output_ids, output_ids);
            assert_eq!(answer.chunk_frames(), answer.token_frames());
            // The completion that came: one that was lost reads abort and
            // counts no ids. Its reason is the one it states, and the count
            // is of its ids, not of the tokens it reports.
            assert_eq!(answer.finish_reason, "length");
            assert_eq!(line["recorded"]["complete_ids"], json!(tokens));
        }
    }

    /// A streamed call whose chunks cut no token writes a line the script
    /// reads: the line keeps the completion's ids, and its cuts hold none of
    /// them, no cut for a completion alone and one for a chunk of no tokens
    /// ahead of it.
    #[tokio::test]
    async fn a_call_whose_chunks_cut_no_token_writes_a_line_the_script_reads() {
        use ts::generate_response::Response as Piece;
        for (empty_chunks, cuts) in [(0, vec![]), (1, vec![0])] {
            let dir = tempfile::tempdir().expect("temp dir");
            let call = exchange(
                dir.path(),
                "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate",
            );
            let request = ts::GenerateRequest {
                tokenized: Some(ts::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                stream: true,
                ..Default::default()
            };
            call.asked(&Bytes::from(request.encode_to_vec()));
            let frame = |response| ts::GenerateResponse {
                response: Some(response),
                ..Default::default()
            };
            for _ in 0..empty_chunks {
                let chunk = Piece::Chunk(ts::GenerateStreamChunk::default());
                call.answered(&Bytes::from(frame(chunk).encode_to_vec()));
            }
            let complete = Piece::Complete(ts::GenerateComplete {
                output_ids: vec![7, 8, 9],
                finish_reason: "stop".to_string(),
                completion_tokens: 3,
                ..Default::default()
            });
            call.answered(&Bytes::from(frame(complete).encode_to_vec()));
            drop(call);

            let record =
                std::fs::read_to_string(dir.path().join("session.jsonl")).expect("the record file");
            let line: Value = serde_json::from_str(record.trim_end()).expect("one line");
            let answer = script::Answer::parse(&line)
                .expect("a line the script reads")
                .answer;
            assert_eq!(
                answer.chunks,
                Some(cuts),
                "{empty_chunks} chunks of no tokens"
            );
            assert_eq!(answer.output_ids, [7, 8, 9]);
            assert_eq!(answer.chunk_frames().len(), empty_chunks);
            assert_eq!(answer.completion_tokens(), 3);
        }
    }

    /// The logprobs of a choice go into its line only where their count
    /// equals the count of its ids: where an engine sent logprobs with one
    /// chunk and none with the next, or with each chunk a count that does
    /// not sum to the count of the ids, the line holds the ids alone and the
    /// script reads it (a list shorter than the ids is one the script
    /// refuses).
    #[tokio::test]
    async fn logprobs_that_do_not_cover_the_ids_stay_out_of_the_line() {
        use ts::generate_response::Response as Piece;
        for (head, last, kept) in [
            (
                vec![-0.5, -1.0],
                Some(vec![-1.5]),
                Some(vec![-0.5, -1.0, -1.5]),
            ),
            (vec![-0.5, -1.0], None, None),
            // Each chunk gives logprobs and their counts do not sum to three.
            (vec![-0.5], Some(vec![-1.5]), None),
            (vec![-0.5, -1.0, -1.2], Some(vec![-1.5]), None),
        ] {
            let dir = tempfile::tempdir().expect("temp dir");
            let call = exchange(
                dir.path(),
                "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate",
            );
            let request = ts::GenerateRequest {
                tokenized: Some(ts::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                stream: true,
                ..Default::default()
            };
            call.asked(&Bytes::from(request.encode_to_vec()));
            let frame = |response| ts::GenerateResponse {
                response: Some(response),
                ..Default::default()
            };
            let first = Piece::Chunk(ts::GenerateStreamChunk {
                token_ids: vec![7, 8],
                output_logprobs: Some(ts::OutputLogProbs {
                    token_logprobs: head,
                    ..Default::default()
                }),
                ..Default::default()
            });
            call.answered(&Bytes::from(frame(first).encode_to_vec()));
            let second = Piece::Chunk(ts::GenerateStreamChunk {
                token_ids: vec![9],
                output_logprobs: last.map(|token_logprobs| ts::OutputLogProbs {
                    token_logprobs,
                    ..Default::default()
                }),
                ..Default::default()
            });
            call.answered(&Bytes::from(frame(second).encode_to_vec()));
            let complete = Piece::Complete(ts::GenerateComplete {
                finish_reason: "stop".to_string(),
                completion_tokens: 3,
                ..Default::default()
            });
            call.answered(&Bytes::from(frame(complete).encode_to_vec()));
            drop(call);

            let record =
                std::fs::read_to_string(dir.path().join("session.jsonl")).expect("the record file");
            let line: Value = serde_json::from_str(record.trim_end()).expect("one line");
            assert_eq!(line.get("logprobs").is_some(), kept.is_some(), "{line}");
            let answer = script::Answer::parse(&line)
                .expect("a line the script reads")
                .answer;
            assert_eq!(answer.output_ids, [7, 8, 9]);
            assert_eq!(answer.logprobs, kept);
        }
    }

    /// A decode request of the prepared-input road comes with its input ids
    /// cleared and its prompt in the layout its prefill side exported: its
    /// line holds the prompt ids of that layout, under the key a replaying
    /// decode worker looks up, also where the request states ids of its own.
    /// Every other request holds its own ids, as each worker that serves it
    /// looks it up: one with no control (no worker reads a layout beside
    /// it), a prefill worker's (a control and no layout), and one a decode
    /// worker refuses (a layout of another request, bytes that read as none,
    /// a layout above the byte bound of the road).
    #[tokio::test]
    async fn a_prepared_decode_writes_the_prompt_ids_of_its_layout() {
        use prost::encoding::bytes as bytes_field;
        use sg::generate_response::Response as Piece;
        use smg_grpc_client::sglang_managed::{proto as epd, Limits, LAYOUT, VERSION};
        let start = epd::PrefillStart {
            version: VERSION,
            timeout_ms: 120_000,
            binding: Some(epd::InputBinding {
                prefill_rid: "call-p".to_string(),
                decode_rid: "call-d".to_string(),
                bootstrap: Some(epd::Bootstrap {
                    host: "127.0.0.1".to_string(),
                    port: 8998,
                    room: 7,
                }),
                layout_contract: LAYOUT.to_string(),
                processor_contract: "processor-1".to_string(),
                model_revision: "weights-1".to_string(),
            }),
            ..Default::default()
        };
        let control = start.encode_to_vec();
        let layout = epd::PreparedDecodeInput {
            version: start.version,
            binding: start.binding,
            unpadded_ids: vec![1, 2, 3],
            ..Default::default()
        }
        .encode_to_vec();
        let unbound = epd::PreparedDecodeInput {
            unpadded_ids: vec![1, 2, 3],
            ..Default::default()
        }
        .encode_to_vec();
        // A field no reader knows fills the layout past the bound.
        let mut large = layout.clone();
        let fill = vec![0_u8; Limits::default().manifest_bytes];
        bytes_field::encode(1000, &fill, &mut large);
        for (control, own, layout, held) in [
            (control.clone(), vec![], layout.clone(), vec![1, 2, 3]),
            (control.clone(), vec![4, 5], layout.clone(), vec![1, 2, 3]),
            (Vec::new(), vec![4, 5], layout, vec![4, 5]),
            (control.clone(), vec![4, 5], Vec::new(), vec![4, 5]),
            (control.clone(), vec![4, 5], unbound, vec![4, 5]),
            (control.clone(), vec![4, 5], vec![0xff], vec![4, 5]),
            (control, vec![4, 5], large, vec![4, 5]),
            (Vec::new(), vec![4, 5], Vec::new(), vec![4, 5]),
        ] {
            let dir = tempfile::tempdir().expect("temp dir");
            let call = exchange(
                dir.path(),
                "/sglang.grpc.scheduler.SglangScheduler/Generate",
            );
            let request = sg::GenerateRequest {
                request_id: "call-d".to_string(),
                tokenized: Some(sg::TokenizedInput {
                    input_ids: own,
                    original_text: String::new(),
                }),
                sampling_params: Some(sg::SamplingParams::default()),
                prepared_control: control,
                prepared_input: layout,
                ..Default::default()
            };
            call.asked(&Bytes::from(request.encode_to_vec()));
            let complete = Piece::Complete(sg::GenerateComplete {
                output_ids: vec![7, 8, 9],
                ..Default::default()
            });
            let frame = sg::GenerateResponse {
                response: Some(complete),
                ..Default::default()
            };
            call.answered(&Bytes::from(frame.encode_to_vec()));
            drop(call);

            let record =
                std::fs::read_to_string(dir.path().join("session.jsonl")).expect("the record file");
            let line: Value = serde_json::from_str(record.trim_end()).expect("one line");
            assert_eq!(line["input_ids"], json!(held), "the prompt ids of the line");
            let key = script::Answer::parse(&line)
                .expect("a line the script reads")
                .key
                .expect("a line with input ids has a key");
            assert!(
                key.starts_with(&script::script_key(&held)),
                "the key a replay of the prompt {held:?} looks up, got {key}"
            );
        }
    }

    /// The chunks the info file under `dir` holds of a tokenizer fetch, as
    /// a replay reads them: one behind the other, each behind its length.
    fn kept_chunks(dir: &Path) -> Vec<smg_grpc_client::common_proto::GetTokenizerChunk> {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let kept = kept_answer(dir);
        let mut rest = kept.as_slice();
        let mut chunks = Vec::new();
        while !rest.is_empty() {
            chunks.push(GetTokenizerChunk::decode_length_delimited(&mut rest).expect("a chunk"));
        }
        chunks
    }

    /// A later call of the path of `call` at the same recorder.
    fn again(call: &Exchange) -> Exchange {
        Exchange {
            kept: call.kept,
            path: call.path.clone(),
            recorder: call.recorder.clone(),
            tapped: Mutex::default(),
        }
    }

    /// A tokenizer fetch that ended well is one line of the info file on
    /// every wire: its chunks as the engine sent them. The file keeps the
    /// first: a later fetch of the path adds nothing.
    #[tokio::test]
    async fn a_tokenizer_fetch_that_ended_well_is_kept_once() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let chunk = |data: &[u8], sha256: &str| GetTokenizerChunk {
            data: data.to_vec(),
            sha256: sha256.to_string(),
        };
        for path in [
            "/vllm.grpc.engine.VllmEngine/GetTokenizer",
            "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/GetTokenizer",
            "/sglang.grpc.scheduler.SglangScheduler/GetTokenizer",
            "/trtllm.TrtllmService/GetTokenizer",
        ] {
            let dir = tempfile::tempdir().expect("temp dir");
            let call = exchange(dir.path(), path);
            let sent = [
                chunk(b"the first chunk, ", ""),
                chunk(b"the last chunk", "a-fingerprint"),
            ];
            for chunk in &sent {
                call.answered(&Bytes::from(chunk.encode_to_vec()));
            }
            call.ended_well();
            assert_eq!(kept_chunks(dir.path()), sent, "{path}");

            let later = again(&call);
            later.answered(&Bytes::from(
                chunk(b"another bundle", "another").encode_to_vec(),
            ));
            later.ended_well();
            assert_eq!(kept_chunks(dir.path()), sent, "{path}: the first stays");
        }
    }

    /// A tokenizer fetch that did not end well leaves no line: one a status
    /// ended behind its first chunk, and one its caller let go.
    #[tokio::test]
    async fn a_tokenizer_fetch_that_did_not_end_well_is_not_kept() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let first = GetTokenizerChunk {
            data: b"the first chunk".to_vec(),
            sha256: String::new(),
        };
        let first = Bytes::from(first.encode_to_vec());
        let dir = tempfile::tempdir().expect("temp dir");
        let refused = exchange(dir.path(), "/vllm.grpc.engine.VllmEngine/GetTokenizer");
        let let_go = again(&refused);
        refused.answered(&first);
        refused.refused(&Status::out_of_range("a chunk over the size limit"));
        drop(refused);
        let_go.answered(&first);
        assert!(!let_go.tapped().fetched.is_empty(), "the next fetch waits");
        drop(let_go);
        let info = std::fs::read_to_string(dir.path().join("session.info.jsonl"));
        assert_eq!(info.expect("the info file"), "", "no line");
    }

    /// One tokenizer fetch waits for the info file at a time: a second that
    /// begins while the first is in flight holds no chunk, also behind the
    /// end of the first, and is not kept; a fetch that begins with none in
    /// flight is kept whole.
    #[tokio::test]
    async fn one_tokenizer_fetch_waits_at_a_time() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let chunk = |data: &[u8]| {
            let chunk = GetTokenizerChunk {
                data: data.to_vec(),
                sha256: String::new(),
            };
            Bytes::from(chunk.encode_to_vec())
        };
        let dir = tempfile::tempdir().expect("temp dir");
        let first = exchange(dir.path(), "/vllm.grpc.engine.VllmEngine/GetTokenizer");
        let second = again(&first);
        let third = again(&first);
        first.answered(&chunk(b"the first fetch"));
        second.answered(&chunk(b"the second fetch, "));
        assert!(second.tapped().fetched.is_empty(), "beside the first");
        drop(first);
        second.answered(&chunk(b"its last chunk"));
        assert!(second.tapped().fetched.is_empty(), "behind the first");
        second.ended_well();
        drop(second);
        let info = std::fs::read_to_string(dir.path().join("session.info.jsonl"));
        assert_eq!(info.expect("the info file"), "", "no line");

        third.answered(&chunk(b"the third fetch"));
        third.ended_well();
        let kept: Vec<Vec<u8>> = kept_chunks(dir.path())
            .into_iter()
            .map(|chunk| chunk.data)
            .collect();
        assert_eq!(kept, [b"the third fetch".to_vec()]);
    }

    /// The workers of a recorder share the one waiting slot: a fetch that
    /// begins on one worker while a fetch of another worker waits holds no
    /// chunk and is not kept, and the file takes the one that waited, once.
    #[tokio::test]
    async fn one_tokenizer_fetch_waits_at_a_time_between_the_workers() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let chunk = |data: &[u8]| {
            let chunk = GetTokenizerChunk {
                data: data.to_vec(),
                sha256: String::new(),
            };
            Bytes::from(chunk.encode_to_vec())
        };
        let dir = tempfile::tempdir().expect("temp dir");
        let path = "/vllm.grpc.engine.VllmEngine/GetTokenizer";
        // Two recorders opened on one folder, as two gRPC workers open it.
        let first = exchange(dir.path(), path);
        let second = exchange(dir.path(), path);
        first.answered(&chunk(b"the fetch of the first worker"));
        second.answered(&chunk(b"the fetch of the second worker"));
        assert!(
            second.tapped().fetched.is_empty(),
            "beside the first worker"
        );
        second.ended_well();
        drop(second);
        first.ended_well();
        drop(first);
        let kept: Vec<Vec<u8>> = kept_chunks(dir.path())
            .into_iter()
            .map(|chunk| chunk.data)
            .collect();
        assert_eq!(kept, [b"the fetch of the first worker".to_vec()]);
    }

    /// The recorders that run side by side share one info file; one that
    /// starts once the last of its path has stopped shares nothing with
    /// them: it starts with no path kept and writes the fetch once more.
    #[tokio::test]
    async fn a_recorder_behind_the_last_of_its_path_starts_with_no_path_kept() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let chunk = GetTokenizerChunk {
            data: b"a fetch".to_vec(),
            sha256: String::new(),
        };
        let chunk = Bytes::from(chunk.encode_to_vec());
        let dir = tempfile::tempdir().expect("temp dir");
        let path = "/vllm.grpc.engine.VllmEngine/GetTokenizer";
        let first = exchange(dir.path(), path);
        let beside = exchange(dir.path(), path);
        assert!(Arc::ptr_eq(&first.recorder.info, &beside.recorder.info));
        first.answered(&chunk);
        first.ended_well();
        assert!(beside.info().1.contains(path), "kept between the two");
        drop((first, beside));
        // Both have stopped: the next recorder of the path starts anew.
        let later = exchange(dir.path(), path);
        assert!(later.info().1.is_empty(), "no path is kept");
        later.answered(&chunk);
        later.ended_well();
        drop(later);
        let info =
            std::fs::read_to_string(dir.path().join("session.info.jsonl")).expect("the info file");
        assert_eq!(info.lines().count(), 2, "the fetch once more");
    }

    /// A fetch that grows past what a gateway takes of a bundle is not kept:
    /// it holds nothing from there on and leaves no line where it ends well,
    /// and the next fetch waits in its place. The sum under the bound is the
    /// bytes held, each piece behind its length, and the piece that comes in
    /// as it is encoded: a piece that fills the bound to the byte is still
    /// held, and one of a byte more is not. A gateway sums the data of the
    /// pieces alone: the recorder refuses a little sooner than a gateway
    /// does, and keeps nothing a gateway refuses.
    #[tokio::test]
    async fn a_tokenizer_fetch_past_the_bundle_bound_is_not_kept() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let chunk = |data: Vec<u8>| {
            let chunk = GetTokenizerChunk {
                data,
                sha256: String::new(),
            };
            Bytes::from(chunk.encode_to_vec())
        };
        let dir = tempfile::tempdir().expect("temp dir");
        let large = exchange(dir.path(), "/vllm.grpc.engine.VllmEngine/GetTokenizer");
        let next = again(&large);
        let piece = chunk(vec![7; 1 << 20]);
        for _ in 0..MAX_STREAM_BUNDLE_SIZE / piece.len() {
            large.answered(&piece);
        }
        let held = large.tapped().fetched.len();
        let room = MAX_STREAM_BUNDLE_SIZE - held;
        let last = chunk(vec![7; room - (piece.len() - (1 << 20))]);
        assert_eq!(last.len(), room, "a piece of exactly the room left");
        large.answered(&last);
        assert_eq!(
            large.tapped().fetched.len(),
            held + prost::length_delimiter_len(room) + room,
            "held at the bound, behind its length"
        );
        // Back to the whole pieces: a piece of one byte more than the room
        // crosses the bound from under it, where the bytes held alone do
        // not tell.
        large.tapped().fetched.truncate(held);
        let over = chunk(vec![7; room + 1 - (piece.len() - (1 << 20))]);
        assert_eq!(over.len(), room + 1, "a piece of one byte past the room");
        large.answered(&over);
        assert!(large.tapped().fetched.is_empty(), "past the bound");
        next.answered(&chunk(b"the next fetch".to_vec()));
        large.answered(&piece);
        large.ended_well();
        next.ended_well();
        let kept: Vec<Vec<u8>> = kept_chunks(dir.path())
            .into_iter()
            .map(|chunk| chunk.data)
            .collect();
        assert_eq!(kept, [b"the next fetch".to_vec()]);
    }

    /// The size of the line of a tokenizer fetch: two bytes a byte of its
    /// chunks (the file keeps an answer as hex) and the line around them.
    #[tokio::test]
    async fn a_kept_tokenizer_fetch_takes_two_bytes_a_byte() {
        use smg_grpc_client::common_proto::GetTokenizerChunk;

        let path = "/vllm.grpc.engine.VllmEngine/GetTokenizer";
        let dir = tempfile::tempdir().expect("temp dir");
        let call = exchange(dir.path(), path);
        let mut framed = 0;
        for sha256 in [String::new(), "f".repeat(64)] {
            let chunk = GetTokenizerChunk {
                data: vec![7; 1 << 20],
                sha256,
            };
            let bytes = Bytes::from(chunk.encode_to_vec());
            framed += prost::length_delimiter_len(bytes.len()) + bytes.len();
            call.answered(&bytes);
        }
        call.ended_well();
        let line = std::fs::read(dir.path().join("session.info.jsonl")).expect("the info file");
        let around = format!("{}\n", json!({ "path": path, "answer_hex": "" })).len();
        assert_eq!(line.len(), 2 * framed + around, "the line of a 2 MiB fetch");
        assert_eq!(line.len(), 4_194_533, "in bytes");
    }

    #[test]
    fn an_info_line_reads_as_the_json_of_its_path_and_hex() {
        let bytes: Vec<u8> = (0..=u8::MAX).collect();
        let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        for path in [
            "/vllm.grpc.engine.VllmEngine/GetTokenizer",
            "/a \"quoted\" service\\GetModelInfo",
        ] {
            assert_eq!(
                info_line(path, &bytes),
                format!("{}\n", json!({ "path": path, "answer_hex": hex })),
                "{path}: every byte value, as the line was written before"
            );
        }
    }
}
