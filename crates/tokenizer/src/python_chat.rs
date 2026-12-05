//! The chat renderer of a checkpoint whose tokenizer keeps its own Python `apply_chat_template`:
//! one python3 process a loaded tokenizer, spoken to in frames over its pipes behind the template
//! call. The exchange stands on the standard library: one thread a process reads its frames, and a
//! render waits for its reply under a deadline, so any thread may render, inside a runtime or not.

mod child;
mod frame;

use std::{
    collections::{HashMap, HashSet, VecDeque},
    io::{self, Read, Write},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, RecvTimeoutError},
        Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use self::frame::{read_frame, write_frame, MAX_FRAME_BYTES};
use crate::{
    chat_template::{ChatTemplateParams, TemplateFailure, ThinkingKeyName},
    traits::{ChatTemplateOutput, PromptEncoding},
};

/// The longest wait before another start of a process that failed to start.
const MAX_RESTART_BACKOFF: Duration = Duration::from_secs(60);

/// The renders that may wait at once for a busy process, counted across every renderer; the next
/// one answers at once. A waiter holds its thread, and whatever its caller holds around the
/// render, so the bound is half the default blocking budget of a runtime: every other blocking
/// call keeps the other half.
static WAITERS: Waiters = Waiters::new(256);

/// A count of waiting renders under a bound.
struct Waiters {
    count: AtomicUsize,
    bound: usize,
}

impl Waiters {
    const fn new(bound: usize) -> Self {
        Self {
            count: AtomicUsize::new(0),
            bound,
        }
    }

    /// One more waiter, where fewer than the bound wait.
    fn enter(&self) -> bool {
        self.count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < self.bound).then_some(count + 1)
            })
            .is_ok()
    }

    fn leave(&self) {
        self.count.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy, Debug)]
struct Timing {
    /// From the start of a process to its ready frame.
    startup: Duration,
    /// After the first failed start of a replacement; each later one doubles the wait, up to
    /// [`MAX_RESTART_BACKOFF`].
    restart_backoff: Duration,
    /// The longest wait for the process, and again for its reply; a process past it is ended and
    /// replaced.
    exchange: Duration,
}

const DEFAULT_TIMING: Timing = Timing {
    startup: Duration::from_secs(60),
    restart_backoff: Duration::from_secs(1),
    exchange: Duration::from_secs(30),
};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct NoCustomRenderer(pub(crate) String);

#[derive(Debug, thiserror::Error)]
enum RenderError {
    /// The process stayed busy until the deadline, or as many renders as the bound already wait.
    #[error("the Python chat renderer has no free process")]
    Busy,
    /// The request passes the frame bound; no process saw it.
    #[error("the conversation passes the size bound of the Python chat renderer")]
    TooLarge,
    /// The process did not answer inside the bound; it is replaced.
    #[error("Python chat renderer timed out waiting for a reply")]
    TimedOut,
    /// The checkpoint's method refused the conversation.
    #[error("{0}")]
    Refused(String),
    /// The checkpoint's method answered something that is not prompt text; the process serves on.
    #[error("{0}")]
    InvalidOutput(String),
    /// The process broke its frames, exited, or is being replaced.
    #[error("Python chat renderer is unavailable")]
    Broken,
    /// No process runs since a start failed for this reason; the first render past the restart
    /// wait tries again.
    #[error("could not start the Python chat renderer: {0}")]
    StartFailed(String),
}

impl RenderError {
    /// The request's own errors are plain, so the caller answers them as the request's; the
    /// renderer's are a [`TemplateFailure`], the template's whatever the request holds, and a
    /// transient one where a later render may find a process that answers.
    fn into_error(self) -> anyhow::Error {
        match self {
            Self::TooLarge | Self::Refused(_) => anyhow!(self),
            Self::InvalidOutput(_) => TemplateFailure::new(self.to_string()).into(),
            Self::Busy | Self::TimedOut | Self::Broken | Self::StartFailed(_) => {
                TemplateFailure::transient(self.to_string()).into()
            }
        }
    }
}

#[derive(Debug)]
enum StartError {
    /// The checkpoint's tokenizer keeps the base method: there is nothing to render with.
    NoCustomRenderer(String),
    /// The reason a process did not come to its ready frame.
    Failed(String),
}

/// One conversation to render. `kwargs` holds the keys the method takes: the names it declares,
/// and every other key where it takes `**kwargs`.
#[derive(Serialize)]
struct RenderRequest<'a> {
    messages: &'a [Value],
    tools: Option<&'a [Value]>,
    documents: Option<&'a [Value]>,
    add_generation_prompt: bool,
    continue_final_message: bool,
    thinking: Option<bool>,
    kwargs: HashMap<&'a str, &'a Value>,
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Reply {
    Ready(Signature),
    Rendered { prompt: String },
    Error { message: String },
    InvalidOutput { message: String },
    Unsupported { message: String },
}

/// The keywords the method takes, as its process reports them in its ready frame.
#[derive(Deserialize, PartialEq, Eq)]
struct Signature {
    /// The names it declares.
    parameters: HashSet<String>,
    /// Whether it also takes any other keyword (`**kwargs`).
    any_keyword: bool,
}

/// The pipes of a started process and what ends it when dropped.
struct Channel {
    writer: Box<dyn Write + Send>,
    reader: Box<dyn Read + Send>,
    guard: Box<dyn Send>,
}

/// Starts processes for one checkpoint.
trait Launch: Send + Sync + 'static {
    fn launch(&self) -> io::Result<Channel>;
}

/// A started process. Its thread writes each request and reads its reply; dropping the process
/// ends it, which also ends a thread blocked on its pipes.
struct Process {
    requests: mpsc::Sender<Vec<u8>>,
    replies: mpsc::Receiver<io::Result<Reply>>,
    _guard: Box<dyn Send>,
}

impl Process {
    fn start(launch: &dyn Launch, startup: Duration) -> Result<(Self, Signature), StartError> {
        let failed = |error: io::Error| StartError::Failed(error.to_string());
        let Channel {
            writer,
            reader,
            guard,
        } = launch.launch().map_err(failed)?;
        let (requests, jobs) = mpsc::channel();
        let (answers, replies) = mpsc::channel();
        let process = Self {
            requests,
            replies,
            _guard: guard,
        };
        thread::Builder::new()
            .name("python-chat".to_string())
            .spawn(move || serve(writer, reader, &jobs, &answers))
            .map_err(failed)?;
        match process.replies.recv_timeout(startup) {
            Ok(Ok(Reply::Ready(signature))) => Ok((process, signature)),
            Ok(Ok(Reply::Unsupported { message })) => Err(StartError::NoCustomRenderer(message)),
            Ok(Ok(Reply::Error { message })) => Err(StartError::Failed(message)),
            Ok(Ok(_)) => Err(StartError::Failed("no ready frame".to_string())),
            Ok(Err(error)) => Err(failed(error)),
            Err(RecvTimeoutError::Timeout) => {
                Err(StartError::Failed("no ready frame in time".to_string()))
            }
            Err(RecvTimeoutError::Disconnected) => Err(StartError::Failed(
                "the process ended before its ready frame".to_string(),
            )),
        }
    }

    fn exchange(&self, payload: Vec<u8>, bound: Duration) -> Result<Reply, RenderError> {
        self.requests
            .send(payload)
            .map_err(|_| RenderError::Broken)?;
        match self.replies.recv_timeout(bound) {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => Err(RenderError::Broken),
            Err(RecvTimeoutError::Timeout) => Err(RenderError::TimedOut),
        }
    }
}

/// The thread of a process: its ready frame, then one reply for each request, until the process
/// is dropped or breaks its frames.
fn serve(
    mut writer: Box<dyn Write + Send>,
    mut reader: Box<dyn Read + Send>,
    jobs: &mpsc::Receiver<Vec<u8>>,
    answers: &mpsc::Sender<io::Result<Reply>>,
) {
    if answers.send(read_reply(&mut reader)).is_err() {
        return;
    }
    while let Ok(payload) = jobs.recv() {
        let reply = write_frame(&mut writer, &payload).and_then(|()| read_reply(&mut reader));
        let broken = reply.is_err();
        if answers.send(reply).is_err() || broken {
            return;
        }
    }
}

fn read_reply(reader: &mut impl Read) -> io::Result<Reply> {
    let payload = read_frame(reader, MAX_FRAME_BYTES)?;
    serde_json::from_slice(&payload).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

struct State {
    /// The process; none from a break until a render starts the next one.
    process: Option<Process>,
    /// Whether a render holds the process (or starts the next one).
    busy: bool,
    /// The tickets of the waiting renders, in arrival order.
    queue: VecDeque<u64>,
    next_ticket: u64,
    /// The earliest start of the next process, and the wait after a failed one.
    retry_at: Instant,
    backoff: Duration,
    /// The reason the last start failed, until a start succeeds.
    start_failure: Option<String>,
}

struct Shared {
    state: Mutex<State>,
    freed: Condvar,
    launch: Box<dyn Launch>,
    /// The keywords the method takes, as the first process that started reported them.
    signature: OnceLock<Signature>,
    timing: Timing,
    waiters: &'static Waiters,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The process for one render: at once where it is free and nobody waits, else in arrival
    /// order behind the render that holds it, as one of the bounded waiters, until `deadline`.
    /// Where the process broke or failed to start, the first render past the restart wait starts
    /// the next one; a render inside the wait answers at once.
    fn take(&self, deadline: Instant) -> Result<Process, RenderError> {
        let mut state = self.state();
        if state.busy || !state.queue.is_empty() {
            if !self.waiters.enter() {
                return Err(RenderError::Busy);
            }
            let ticket = state.next_ticket;
            state.next_ticket += 1;
            state.queue.push_back(ticket);
            while state.busy || state.queue.front() != Some(&ticket) {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    state.queue.retain(|waiting| *waiting != ticket);
                    drop(state);
                    self.waiters.leave();
                    self.freed.notify_all();
                    return Err(RenderError::Busy);
                }
                state = self
                    .freed
                    .wait_timeout(state, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            state.queue.pop_front();
            self.waiters.leave();
        }
        if let Some(process) = state.process.take() {
            state.busy = true;
            return Ok(process);
        }
        if Instant::now() < state.retry_at {
            let error = state
                .start_failure
                .clone()
                .map_or(RenderError::Broken, RenderError::StartFailed);
            drop(state);
            self.freed.notify_all();
            return Err(error);
        }
        state.busy = true;
        drop(state);
        self.restart()
    }

    /// Starts the next process for the render that holds the state; a failed start waits twice
    /// as long as the one before it before the next try, up to [`MAX_RESTART_BACKOFF`].
    /// The first process that starts names the keywords; a later one must name the same.
    fn restart(&self) -> Result<Process, RenderError> {
        let reason = match Process::start(&*self.launch, self.timing.startup) {
            Ok((process, signature))
                if self.signature.get().is_none_or(|known| *known == signature) =>
            {
                let _ = self.signature.set(signature);
                let mut state = self.state();
                state.backoff = Duration::ZERO;
                state.start_failure = None;
                return Ok(process);
            }
            Ok(_) => "the process declares other parameters than the first one".to_string(),
            Err(StartError::NoCustomRenderer(reason) | StartError::Failed(reason)) => reason,
        };
        tracing::warn!(%reason, "could not start the Python chat renderer");
        {
            let mut state = self.state();
            state.backoff = (state.backoff * 2)
                .max(self.timing.restart_backoff)
                .min(MAX_RESTART_BACKOFF);
            state.retry_at = Instant::now() + state.backoff;
            state.start_failure = Some(reason.clone());
        }
        self.give_back(None);
        Err(RenderError::StartFailed(reason))
    }

    /// Ends a render: its process goes back, or, where it broke, the next one waits for a render
    /// past the restart wait.
    fn give_back(&self, process: Option<Process>) {
        {
            let mut state = self.state();
            state.busy = false;
            if process.is_none() && state.backoff.is_zero() {
                state.retry_at = Instant::now() + self.timing.restart_backoff;
            }
            state.process = process;
        }
        self.freed.notify_all();
    }
}

/// A loaded AutoTokenizer with a custom `apply_chat_template`. The process runs one render at a
/// time; a render owns it until the reply is read or the process is ended, so no render reads the
/// reply of another.
pub(crate) struct PythonChatRenderer {
    shared: Arc<Shared>,
}

impl PythonChatRenderer {
    /// Starts the process of `checkpoint` on a blocking thread.
    pub(crate) async fn load(checkpoint: &Path) -> Result<Self> {
        let checkpoint = checkpoint.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let launch = child::PythonLaunch::new(&checkpoint);
            Self::start(Box::new(launch), DEFAULT_TIMING, &WAITERS)
        })
        .await?
    }

    /// Starts the first process. One that fails to start leaves the renderer with no process yet:
    /// a render inside the restart wait answers the reason, and the first one past it tries again.
    fn start(launch: Box<dyn Launch>, timing: Timing, waiters: &'static Waiters) -> Result<Self> {
        let mut state = State {
            process: None,
            busy: false,
            queue: VecDeque::new(),
            next_ticket: 0,
            retry_at: Instant::now(),
            backoff: Duration::ZERO,
            start_failure: None,
        };
        let known = OnceLock::new();
        match Process::start(&*launch, timing.startup) {
            Ok((process, signature)) => {
                state.process = Some(process);
                let _ = known.set(signature);
            }
            Err(StartError::NoCustomRenderer(message)) => {
                return Err(NoCustomRenderer(message).into())
            }
            Err(StartError::Failed(reason)) => {
                tracing::warn!(%reason, "could not start the Python chat renderer");
                state.backoff = timing.restart_backoff;
                state.retry_at = Instant::now() + timing.restart_backoff;
                state.start_failure = Some(reason);
            }
        }
        Ok(Self {
            shared: Arc::new(Shared {
                state: Mutex::new(state),
                freed: Condvar::new(),
                launch,
                signature: known,
                timing,
                waiters,
            }),
        })
    }

    /// Whether a process has started and reported the method's keywords; behind a failed first
    /// start, not until a later render starts one.
    pub(crate) fn started(&self) -> bool {
        self.shared.signature.get().is_some()
    }

    /// The method's keywords. The chat stage prepares a request by them before it renders, so
    /// where no process has reported them yet (a failed start), ONE wait for the process with the
    /// start's bound: behind a start that runs, until it ends; past the restart wait, this read
    /// takes the start, as a render would; inside the wait, none.
    fn names(&self) -> Option<&Signature> {
        let shared = &self.shared;
        if shared.signature.get().is_none() {
            if let Ok(process) = blocking(|| shared.take(Instant::now() + shared.timing.startup)) {
                shared.give_back(Some(process));
            }
        }
        shared.signature.get()
    }

    /// Whether the Python method declares a keyword. `**kwargs` alone is insufficient for
    /// synthesized controls: some tokenizers reject unknown keys.
    pub(crate) fn declares(&self, name: &str) -> bool {
        self.names()
            .is_some_and(|signature| signature.parameters.contains(name))
    }

    /// Whether the method takes the keyword `name` of a request: a name it declares, or any name
    /// where it takes `**kwargs`. A render asks only behind the start that reported them.
    fn takes(&self, name: &str) -> bool {
        self.shared
            .signature
            .get()
            .is_some_and(|signature| signature.any_keyword || signature.parameters.contains(name))
    }

    pub(crate) fn thinking_key(&self) -> Option<ThinkingKeyName> {
        let signature = self.names()?;
        [ThinkingKeyName::Thinking, ThinkingKeyName::EnableThinking]
            .into_iter()
            .find(|key| signature.parameters.contains(key.as_kwarg()))
    }

    /// Render a single text conversation using the loaded Python tokenizer.
    pub(crate) fn render(
        &self,
        messages: &[Value],
        params: ChatTemplateParams<'_>,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        let mut text =
            blocking(|| self.render_request(messages, &params)).map_err(RenderError::into_error)?;
        if let Some(prefix) = assistant_prefix {
            text.push_str(prefix);
        }
        Ok(ChatTemplateOutput {
            text,
            encoding: PromptEncoding::FromText,
            unbilled_prompt_tokens: 0,
            continued_final_message: params.continue_final_message,
            generation_prompt: params.add_generation_prompt && !params.continue_final_message,
        })
    }

    /// The request of one render, with the keywords of `params` the method takes, and the length
    /// of its frame.
    fn request<'a>(
        &self,
        messages: &'a [Value],
        params: &ChatTemplateParams<'a>,
    ) -> Result<(RenderRequest<'a>, usize), RenderError> {
        let kwargs = params
            .template_kwargs
            .into_iter()
            .flatten()
            .filter(|(name, _)| self.takes(name))
            .map(|(name, value)| (name.as_str(), value))
            .collect();
        let request = RenderRequest {
            messages,
            tools: params.tools,
            documents: params.documents,
            add_generation_prompt: params.add_generation_prompt,
            continue_final_message: params.continue_final_message,
            thinking: params.thinking,
            kwargs,
        };
        let size = frame_size(&request)?;
        Ok((request, size))
    }

    fn render_request(
        &self,
        messages: &[Value],
        params: &ChatTemplateParams<'_>,
    ) -> Result<String, RenderError> {
        let shared = &self.shared;
        // The keywords come with the first process that starts: a request is built ahead of the
        // wait for the process where they are known, behind the start that reports them else.
        let known = match shared.signature.get() {
            Some(_) => Some(self.request(messages, params)?),
            None => None,
        };
        let process = shared.take(Instant::now() + shared.timing.exchange)?;
        let (request, size) = match known.map_or_else(|| self.request(messages, params), Ok) {
            Ok(built) => built,
            Err(error) => {
                shared.give_back(Some(process));
                return Err(error);
            }
        };
        let mut payload = Vec::with_capacity(size);
        if let Err(error) = serde_json::to_writer(&mut payload, &request) {
            shared.give_back(Some(process));
            return Err(RenderError::Refused(error.to_string()));
        }
        let (kept, result) = match process.exchange(payload, shared.timing.exchange) {
            Ok(Reply::Rendered { prompt }) => (Some(process), Ok(prompt)),
            Ok(Reply::Error { message }) => (Some(process), Err(RenderError::Refused(message))),
            Ok(Reply::InvalidOutput { message }) => {
                (Some(process), Err(RenderError::InvalidOutput(message)))
            }
            Ok(_) => (None, Err(RenderError::Broken)),
            Err(error) => (None, Err(error)),
        };
        shared.give_back(kept);
        result
    }
}

/// Runs `wait`, which blocks on the process, where a thread may block: a worker of a multi-thread
/// runtime first hands its other tasks to another thread; any other thread just waits.
fn blocking<R>(wait: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(wait)
        }
        _ => wait(),
    }
}

/// The length of a request's frame, counted without keeping its bytes; the count stops past
/// [`MAX_FRAME_BYTES`] and answers [`RenderError::TooLarge`].
fn frame_size(request: &RenderRequest<'_>) -> Result<usize, RenderError> {
    struct Count(usize);
    impl Write for Count {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len();
            if self.0 > MAX_FRAME_BYTES {
                return Err(io::Error::other("past the frame bound"));
            }
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    match serde_json::to_writer(&mut count, request) {
        Ok(()) => Ok(count.0),
        Err(_) if count.0 > MAX_FRAME_BYTES => Err(RenderError::TooLarge),
        Err(e) => Err(RenderError::Refused(e.to_string())),
    }
}

#[cfg(test)]
mod tests;
