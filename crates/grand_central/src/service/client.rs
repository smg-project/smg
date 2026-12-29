use std::{
    future::{poll_fn, Future},
    pin::pin,
    task::Poll,
    time::Duration,
};

use prost::Message as _;
use tokio::sync::mpsc;
use tonic::{
    codegen::tokio_stream::{wrappers::ReceiverStream, Stream},
    metadata::AsciiMetadataValue,
    service::{interceptor::InterceptedService, Interceptor},
    transport::{Channel, Endpoint},
    Request, Status, Streaming,
};

use crate::service::{
    proto::{
        controller_frame, decide_answer, gateway_frame, grand_central_client::GrandCentralClient,
        Busy, Completed, ControllerFrame, DecideAnswer, DecideRequest, Decision, Dispatched,
        EncodePlaced, GatewayFrame, Hello, LeaderInfo, LeaderRequest, Released, VetoAssertion,
        WatchWorkersRequest, Welcome, WorkerEvent,
    },
    protocol::{
        frame_ranges::{
            MAX_FRAME, MAX_REQUEST_ID, MAX_TRIED_ENGINES as WIRE_MAX_TRIED_ENGINES, VETOES_MAX,
        },
        HTTP2_CONNECTION_WINDOW, HTTP2_MAX_FRAME_SIZE, HTTP2_STREAM_WINDOW, PRINCIPAL_ENTRY,
        PROTOCOL_FLOOR, PROTOCOL_VERSION, WATCH_CAUGHT_UP,
    },
};

mod link;
mod pushes;
pub(crate) mod wire;

#[cfg(test)]
pub(crate) use link::FRAME_QUEUE;
pub use link::{DecisionUnavailable, Link, SessionGone, SpecPushes};
pub(crate) use link::{DeferredClose, Kept};
pub use pushes::apply_pushes;
pub(crate) use pushes::PushReader;

use crate::service::proto::{FlushWorkerCacheRequest, FlushWorkerCacheResponse};
pub use crate::service::protocol::{ANSWER_WAIT, KEEPALIVE, MAX_FLUSH_WORKERS};

const SESSION_QUEUE: usize = 16;

/// The bytes one block hash takes in a frame: a fixed 64 bits of a packed list.
const HASH: usize = 8;

/// Maximum encoded byte length of one `DecideRequest` frame.
pub const MAX_DECIDE_FRAME_BYTES: usize = MAX_FRAME;

/// Maximum representative worker IDs carried in `DecideRequest.tried_engines`.
pub const MAX_TRIED_ENGINES: usize = WIRE_MAX_TRIED_ENGINES;

pub(crate) const MAX_HASHES: usize = MAX_FRAME / HASH;

const DEMANDS_PROTOCOL: u32 = 2;

pub(crate) fn reads_demands(protocol: u32) -> bool {
    (DEMANDS_PROTOCOL..=PROTOCOL_VERSION).contains(&protocol)
}

const NAMES_PROTOCOL: u32 = 3;

pub(crate) fn reads_names(protocol: u32) -> bool {
    (NAMES_PROTOCOL..=PROTOCOL_VERSION).contains(&protocol)
}

const MIRROR_PROTOCOL: u32 = 4;

pub(crate) fn reads_mirror(protocol: u32) -> bool {
    (MIRROR_PROTOCOL..=PROTOCOL_VERSION).contains(&protocol)
}

type Stub = GrandCentralClient<InterceptedService<Channel, Principal>>;

/// Why a call of the client failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("the address is not a URI: {0}")]
    Address(String),
    #[error("the gateway id is no metadata value: {0:?}")]
    GatewayId(String),
    #[error("the connection failed: {0}")]
    Connect(#[source] tonic::transport::Error),
    #[error("no answer within {wait:?}: {what}")]
    NoAnswer {
        what: &'static str,
        /// The bound it ran out under.
        wait: Duration,
    },
    #[error("the call ended with a status: {0}")]
    Status(#[source] Box<Status>),
    #[error("the replica does not lead; it names the leader at {0:?}")]
    NotLeader(String),
    #[error("the session answered the hello with no welcome: {0}")]
    NoWelcome(String),
    #[error("the welcome carried an invalid principal: {0}")]
    InvalidPrincipal(String),
    /// A `Leader` answer, a session frame or a decide answer came under a term below the client's
    /// floor, and was refused whatever it carried (a `NotLeader`'s address is not read).
    #[error("an answer's term {term} is below the floor {floor}")]
    BelowFloor {
        /// The term the answer came under.
        term: u64,
        floor: u64,
    },
    /// An ask's request id is outside the call's range, and nothing was sent. A caller whose key
    /// is longer sends a digest of it, never a cut: a cut key can be two requests'.
    #[error("a request id of {0} bytes is outside the call's range of 1 to {most} bytes", most = MAX_REQUEST_ID)]
    RequestId(usize),
    #[error("a DecideRequest of {0} bytes is over the call's limit of {limit} bytes with no block hash to cut", limit = MAX_FRAME)]
    TooLarge(usize),
    #[error("an ask's {0} is out of its range in this protocol version")]
    OutOfRange(&'static str),
    #[error("the link's report queue was full")]
    FrameQueueFull,
    #[error("the link has ended")]
    LinkEnded,
    #[error("the link was dialed again")]
    Redialed,
    /// The decide stream has no credit left: nothing was sent, and the stream stands.
    #[error("the decide stream has no credit left: nothing was sent")]
    NoCredit,
    #[error("the decide stream answered an ask with no answer to it: {0}")]
    NoDecision(String),
    #[error("no runtime for the blocking client: {0}")]
    Runtime(#[source] std::io::Error),
}

impl From<Status> for Error {
    fn from(status: Status) -> Self {
        Self::Status(Box::new(status))
    }
}

/// Why [`Link::veto`] took no veto.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum VetoRefused {
    #[error("a veto names its kind: KIND_UNSPECIFIED is none")]
    NoKind,
    #[error(
        "the link holds {} vetoes, the most a controller keeps for one gateway",
        VETOES_MAX
    )]
    Full,
}

#[derive(Clone, Debug)]
struct Principal(Option<AsciiMetadataValue>);

impl Principal {
    fn of(gateway_id: &str) -> Result<Self, Error> {
        gateway_id
            .parse()
            .map(|value| Self(Some(value)))
            .map_err(|_| Error::GatewayId(gateway_id.to_owned()))
    }
}

impl Interceptor for Principal {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        if let Some(value) = self.0.clone() {
            request.metadata_mut().insert(PRINCIPAL_ENTRY, value);
        }
        Ok(request)
    }
}

/// Each report reads the controller's later frames first and while waiting for room: unread frames
/// fill the stream's window, so the controller reads no report meanwhile.
#[derive(Debug)]
struct Session {
    frames: mpsc::Sender<GatewayFrame>,
    answers: Streaming<ControllerFrame>,
    /// The number of the last frame queued: the hello's is 1.
    seq: u64,
    ended: Option<Status>,
}

impl Session {
    async fn open(
        stub: &mut Stub,
        gateway_id: &str,
        floor: u64,
        wait: Duration,
    ) -> Result<(Self, Welcome, u64), Error> {
        let (frames, queued) = mpsc::channel(SESSION_QUEUE);
        frames
            .send(hello(gateway_id, floor, 0, Vec::new()))
            .await
            .map_err(|_| Error::NoWelcome("the session's queue is closed".to_owned()))?;
        let (answers, welcome, term, _) =
            Self::welcomed(stub, ReceiverStream::new(queued), floor, wait).await?;
        Ok((
            Self {
                frames,
                answers,
                seq: 1,
                ended: None,
            },
            welcome,
            term,
        ))
    }

    async fn welcomed(
        stub: &mut Stub,
        frames: impl Stream<Item = GatewayFrame> + Send + 'static,
        floor: u64,
        wait: Duration,
    ) -> Result<(Streaming<ControllerFrame>, Welcome, u64, Option<u32>), Error> {
        let opened = async {
            let mut answers = stub.session(frames).await?.into_inner();
            let first = answers.message().await?;
            Ok::<_, Status>((answers, first))
        };
        let (answers, first) = answered("the session's welcome", wait, opened).await??;
        match first.map(|frame| read_under(floor, frame)).transpose()? {
            Some(ControllerFrame {
                term,
                gateways,
                frame: Some(controller_frame::Frame::Welcome(welcome)),
                ..
            }) => Ok((answers, welcome, term, gateways)),
            Some(ControllerFrame {
                frame: Some(controller_frame::Frame::NotLeader(not_leader)),
                ..
            }) => Err(Error::NotLeader(not_leader.leader_address)),
            other => Err(Error::NoWelcome(format!("{other:?}"))),
        }
    }

    async fn send(
        &mut self,
        floor: &mut u64,
        frame: gateway_frame::Frame,
        wait: Duration,
    ) -> Result<(), Error> {
        if let Some(status) = &self.ended {
            return Err(status.clone().into());
        }
        let Self {
            frames,
            answers,
            seq,
            ended,
        } = self;
        let queued = async {
            let mut waited = pin!(frames.reserve());
            loop {
                tokio::select! {
                    biased;
                    next = answers.message() => {
                        *ended = ended_by(floor, next)?;
                        if ended.is_some() {
                            return Ok(false);
                        }
                    }
                    room = &mut waited => {
                        let Ok(room) = room else {
                            return Ok(false);
                        };
                        room.send(numbered(*seq + 1, *floor, frame));
                        *seq += 1;
                        return Ok::<_, Error>(true);
                    }
                }
            }
        };
        if answered("the session's queue", wait, queued).await?? {
            return Ok(());
        }
        Err(self.end(floor, wait).await?.into())
    }

    async fn end(&mut self, floor: &mut u64, wait: Duration) -> Result<Status, Error> {
        if let Some(status) = &self.ended {
            return Ok(status.clone());
        }
        let ended = async {
            loop {
                if let Some(status) = ended_by(floor, self.answers.message().await)? {
                    return Ok::<_, Error>(status);
                }
            }
        };
        let status = answered("the session's end", wait, ended).await??;
        self.ended = Some(status.clone());
        Ok(status)
    }
}

fn ended_by(
    floor: &mut u64,
    next: Result<Option<ControllerFrame>, Status>,
) -> Result<Option<Status>, Error> {
    match next {
        Ok(Some(frame)) => {
            let term = read_under(*floor, frame)?.term;
            *floor = (*floor).max(term);
            Ok(None)
        }
        Ok(None) => Ok(Some(Status::ok("the session's stream ended"))),
        Err(status) => Ok(Some(status)),
    }
}

fn read_under(floor: u64, frame: ControllerFrame) -> Result<ControllerFrame, Error> {
    if frame.term < floor {
        return Err(Error::BelowFloor {
            term: frame.term,
            floor,
        });
    }
    Ok(frame)
}

fn numbered(seq: u64, floor: u64, frame: gateway_frame::Frame) -> GatewayFrame {
    GatewayFrame {
        seq,
        term_floor: floor,
        frame: Some(frame),
    }
}

/// `vetoes` is the whole standing list: the controller lifts one it leaves out.
fn hello(
    gateway_id: &str,
    floor: u64,
    generation: u64,
    vetoes: Vec<VetoAssertion>,
) -> GatewayFrame {
    GatewayFrame {
        seq: 1,
        term_floor: floor,
        frame: Some(gateway_frame::Frame::Hello(Hello {
            gateway_id: gateway_id.to_owned(),
            protocol_min: PROTOCOL_FLOOR,
            protocol_max: PROTOCOL_VERSION,
            term_seen: floor,
            generation,
            veto_count: u32::try_from(vetoes.len()).unwrap_or(u32::MAX),
            vetoes,
            version: env!("CARGO_PKG_VERSION").to_owned(),
            ..Hello::default()
        })),
    }
}

async fn answered<T>(
    what: &'static str,
    wait: Duration,
    step: impl Future<Output = T>,
) -> Result<T, Error> {
    tokio::time::timeout(wait, step)
        .await
        .map_err(|_| Error::NoAnswer { what, wait })
}

async fn ask_leader(stub: &mut Stub, wait: Duration) -> Result<LeaderInfo, Error> {
    let request = LeaderRequest {
        model: String::new(),
    };
    Ok(answered("the Leader ask", wait, stub.leader(request))
        .await??
        .into_inner())
}

async fn dial_leader(
    dial: impl Future<Output = Result<Channel, tonic::transport::Error>>,
    gateway_id: Option<&str>,
    connect_wait: Duration,
    wait: Duration,
) -> Result<(Stub, u64, u32), Error> {
    let p = gateway_id.map(Principal::of).transpose()?;
    let channel = answered("the dial", connect_wait, dial)
        .await?
        .map_err(Error::Connect)?;
    let mut stub = GrandCentralClient::with_interceptor(channel, p.unwrap_or(Principal(None)));
    let leader = ask_leader(&mut stub, wait).await?;
    Ok((stub, leader.term, leader.protocol_max))
}

fn require_mtls(welcome: &Welcome, subject: &str) -> Result<(), Error> {
    use super::proto::principal::Method;
    Err(Error::InvalidPrincipal(match welcome.principal.as_ref() {
        None => "missing principal".to_owned(),
        Some(p) if p.method != i32::from(Method::Mtls) => {
            let got = Method::try_from(p.method).map_or("unknown", |m| m.as_str_name());
            format!("expected METHOD_MTLS, got {got} ({})", p.method)
        }
        Some(p) if p.subject != subject => format!("expected {subject:?}, got {:?}", p.subject),
        Some(_) => return Ok(()),
    }))
}

/// What the controller answered one ask.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a caller answers each case, and a new case must stop its build"
)]
#[expect(
    clippy::large_enum_variant,
    reason = "returned once per ask; boxing Decision would break the public enum"
)]
pub enum Answer {
    Decision(Decision, Option<EncodePlaced>),
    Busy(Busy),
}

#[derive(Debug)]
struct Decide {
    requests: mpsc::Sender<DecideRequest>,
    answers: Streaming<DecideAnswer>,
    /// The asks the stream may still send: an ask spends one, a `Credit`
    /// frame adds its window, and the controller takes none back.
    credit: u32,
}

impl Decide {
    /// A controller refuses the open where no session of the gateway stands.
    async fn open(stub: &mut Stub, window: u32, wait: Duration) -> Result<Self, Error> {
        let (requests, queued) = mpsc::channel(1);
        let answers = Self::opened(stub, ReceiverStream::new(queued), wait).await?;
        Ok(Self {
            requests,
            answers,
            credit: window,
        })
    }

    async fn opened(
        stub: &mut Stub,
        requests: impl Stream<Item = DecideRequest> + Send + 'static,
        wait: Duration,
    ) -> Result<Streaming<DecideAnswer>, Error> {
        Ok(
            answered("the decide stream's open", wait, stub.decide(requests))
                .await??
                .into_inner(),
        )
    }

    async fn send(
        &mut self,
        floor: &mut u64,
        request: DecideRequest,
        wait: Duration,
    ) -> Result<(), Error> {
        if self.credit == 0 {
            self.held(floor).await?;
        }
        if self.credit == 0 {
            return Err(Error::NoCredit);
        }
        let queued = self.requests.send(request);
        match answered("the decide stream's queue", wait, queued).await? {
            Ok(()) => {
                self.credit -= 1;
                Ok(())
            }
            Err(_) => Err(self.ended(floor, wait).await),
        }
    }

    async fn held(&mut self, floor: &mut u64) -> Result<(), Error> {
        loop {
            let polled = {
                let mut next = pin!(self.answers.message());
                poll_fn(|context| Poll::Ready(next.as_mut().poll(context))).await
            };
            let frame = match polled {
                Poll::Ready(Ok(Some(frame))) => frame,
                Poll::Ready(Ok(None)) => return Err(clean_end()),
                Poll::Ready(Err(status)) => return Err(status.into()),
                Poll::Pending => return Ok(()),
            };
            if let Some(unasked) = self.read(floor, frame)? {
                return Err(Error::NoDecision(format!("{unasked:?}")));
            }
        }
    }

    fn read(
        &mut self,
        floor: &mut u64,
        frame: DecideAnswer,
    ) -> Result<Option<DecideAnswer>, Error> {
        if frame.term < *floor {
            return Err(Error::BelowFloor {
                term: frame.term,
                floor: *floor,
            });
        }
        *floor = frame.term;
        if let Some(decide_answer::Answer::Credit(credit)) = &frame.answer {
            self.credit = self.credit.saturating_add(credit.window);
            return Ok(None);
        }
        Ok(Some(frame))
    }

    async fn answer(
        &mut self,
        floor: &mut u64,
        id: &[u8],
        wait: Duration,
    ) -> Result<Answer, Error> {
        let read = async {
            loop {
                let Some(frame) = self.answers.message().await? else {
                    return Err(clean_end());
                };
                let Some(frame) = self.read(floor, frame)? else {
                    continue;
                };
                if frame.request_id != id {
                    return Err(Error::NoDecision(format!("{frame:?}")));
                }
                return match frame.answer {
                    Some(decide_answer::Answer::Decision(decision)) => {
                        Ok(Answer::Decision(decision, frame.encode))
                    }
                    Some(decide_answer::Answer::Busy(busy)) => Ok(Answer::Busy(busy)),
                    _ => Err(Error::NoDecision(format!(
                        "an answer of no kind this client reads, under the term {}",
                        frame.term
                    ))),
                };
            }
        };
        answered("the decision", wait, read).await?
    }

    async fn ended(&mut self, floor: &mut u64, wait: Duration) -> Error {
        let ended = async {
            loop {
                match self.answers.message().await {
                    Ok(Some(frame)) => {
                        self.read(floor, frame)?;
                    }
                    Ok(None) => return Ok(clean_end()),
                    Err(status) => return Ok::<_, Error>(status.into()),
                }
            }
        };
        match answered("the decide stream's end", wait, ended).await {
            Ok(Ok(error) | Err(error)) | Err(error) => error,
        }
    }
}

pub(crate) fn plain(uri: String) -> Result<Endpoint, Error> {
    Endpoint::from_shared(uri).map_err(|error| Error::Address(error.to_string()))
}

fn kept_alive(endpoint: Endpoint) -> Endpoint {
    endpoint
        .http2_keep_alive_interval(KEEPALIVE)
        .keep_alive_timeout(ANSWER_WAIT)
        .keep_alive_while_idle(true)
        .initial_stream_window_size(Some(HTTP2_STREAM_WINDOW))
        .initial_connection_window_size(Some(HTTP2_CONNECTION_WINDOW))
        .max_frame_size(Some(HTTP2_MAX_FRAME_SIZE))
}

fn clean_end() -> Error {
    Status::ok("the decide stream ended").into()
}

/// A frame over the size loses whole block hashes at its tail, since a controller reads the list
/// from its head; no other field is dropped for size.
fn fit(request: &mut DecideRequest) -> Result<usize, Error> {
    let id = request.request_id.len();
    if !(1..=MAX_REQUEST_ID).contains(&id) {
        return Err(Error::RequestId(id));
    }
    let size = request.encoded_len();
    if size <= MAX_FRAME {
        return Ok(0);
    }
    let held = request
        .facts
        .as_ref()
        .map_or(0, |facts| facts.block_hashes.len());
    // A cut also shrinks the lengths written before the list by less than one hash, so one hash
    // fewer than the bytes over ask for is the least that can fit.
    let mut kept = held.saturating_sub((size - MAX_FRAME).div_ceil(HASH) - 1);
    loop {
        if let Some(facts) = &mut request.facts {
            facts.block_hashes.truncate(kept);
        }
        if request.encoded_len() <= MAX_FRAME {
            return Ok(held - kept);
        }
        kept = kept.checked_sub(1).ok_or(Error::TooLarge(size))?;
    }
}

/// A watch of the controller's workers, open on either client's channel ([`Client::watch_workers`],
/// [`Link::watch_workers`]).
#[derive(Debug)]
pub struct Watch {
    events: Streaming<WorkerEvent>,
    caught_up: bool,
}

impl Watch {
    async fn open(
        stub: &mut Stub,
        request: WatchWorkersRequest,
        wait: Duration,
    ) -> Result<Self, Error> {
        let response = answered("the watch's open", wait, stub.watch_workers(request)).await??;
        let caught_up = response.metadata().get(WATCH_CAUGHT_UP).is_some();
        Ok(Self {
            events: response.into_inner(),
            caught_up,
        })
    }

    pub(crate) fn caught_up(&self) -> bool {
        self.caught_up
    }

    /// This wait holds no bound of the client's; a silent peer ends it through the channel's
    /// keepalive ([`KEEPALIVE`]), which an endpoint handed to [`Client::connect_with`] must set.
    pub async fn next(&mut self) -> Result<Option<WorkerEvent>, Error> {
        Ok(self.events.message().await?)
    }
}

async fn flush_worker_cache(
    stub: &mut Stub,
    request: FlushWorkerCacheRequest,
    wait: Duration,
) -> Result<FlushWorkerCacheResponse, Error> {
    let mut rpc = Request::new(request);
    rpc.set_timeout(wait);
    let r = answered("the cache flush", wait, stub.flush_worker_cache(rpc)).await??;
    Ok(r.into_inner())
}

/// One gateway's side of the protocol over one channel.
#[derive(Debug)]
pub struct Client {
    gateway_id: String,
    stub: Stub,
    wait: Duration,
    session: Session,
    welcome: Welcome,
    decide: Option<Decide>,
    floor: u64,
    cut: usize,
}

impl Client {
    /// Dials `address`, a URI such as `http://127.0.0.1:30100`, in the clear, as the gateway
    /// `gateway_id`: [`Client::connect_with`] over a plain endpoint.
    pub async fn connect(address: &str, gateway_id: &str) -> Result<Self, Error> {
        let endpoint = kept_alive(plain(address.to_owned())?);
        Self::connect_with(endpoint, gateway_id).await
    }

    /// Dials `endpoint` as the gateway `gateway_id`, takes the term floor from the replica's
    /// `Leader` answer and opens the gateway's session.
    pub async fn connect_with(endpoint: Endpoint, gateway_id: &str) -> Result<Self, Error> {
        Self::connect_within(endpoint, gateway_id, ANSWER_WAIT).await
    }

    async fn connect_within(
        endpoint: Endpoint,
        gateway_id: &str,
        wait: Duration,
    ) -> Result<Self, Error> {
        Box::pin(Self::over(endpoint.connect(), gateway_id, wait)).await
    }

    async fn over(
        dial: impl Future<Output = Result<Channel, tonic::transport::Error>>,
        gateway_id: &str,
        wait: Duration,
    ) -> Result<Self, Error> {
        let (mut stub, floor, _) = dial_leader(dial, Some(gateway_id), wait, wait).await?;
        let (session, welcome, term) = Session::open(&mut stub, gateway_id, floor, wait).await?;
        Ok(Self {
            gateway_id: gateway_id.to_owned(),
            stub,
            wait,
            session,
            welcome,
            decide: None,
            floor: floor.max(term),
            cut: 0,
        })
    }

    /// Asks the replica who leads, within the client's bound.
    pub async fn leader(&mut self) -> Result<LeaderInfo, Error> {
        let info = ask_leader(&mut self.stub, self.wait).await?;
        if info.term < self.floor {
            return Err(Error::BelowFloor {
                term: info.term,
                floor: self.floor,
            });
        }
        self.floor = info.term;
        Ok(info)
    }

    /// Reports a request this gateway sent to a worker: one `Dispatched` frame on the session,
    /// numbered after the last and stating the term floor.
    pub async fn dispatched(&mut self, report: Dispatched) -> Result<(), Error> {
        self.report(gateway_frame::Frame::Dispatched(report)).await
    }

    /// Reports how a request ended on a worker: one `Completed` frame, sent as
    /// [`Client::dispatched`] sends its own.
    pub async fn completed(&mut self, report: Completed) -> Result<(), Error> {
        self.report(gateway_frame::Frame::Completed(report)).await
    }

    /// Gives a lease or a ticket up: one `Released` frame, sent as [`Client::dispatched`] sends its
    /// own.
    pub async fn released(&mut self, report: Released) -> Result<(), Error> {
        self.report(gateway_frame::Frame::Released(report)).await
    }

    async fn report(&mut self, frame: gateway_frame::Frame) -> Result<(), Error> {
        self.session.send(&mut self.floor, frame, self.wait).await
    }

    /// State a hard demand only where [`Client::welcome`] chose protocol 2 or later, as an older
    /// controller would decide among the workers the demand rules out. A `mirror` ask below
    /// protocol 4 is refused unsent with [`Error::OutOfRange`].
    pub async fn decide(&mut self, mut request: DecideRequest) -> Result<Answer, Error> {
        if request.mirror && !reads_mirror(self.welcome.protocol) {
            return Err(Error::OutOfRange("mirror"));
        }
        let native_tried = request.demands.as_ref().is_some_and(|d| d.native_realtime)
            && request.facts.as_ref().is_some_and(|f| !f.tried.is_empty());
        if !self.welcome.supports_tried_engines
            && (!request.tried_engines.is_empty() || native_tried)
        {
            return Err(Error::OutOfRange("tried_engines"));
        }
        let cut = fit(&mut request)?;
        let wait = self.wait;
        // The stream is the ask's own while it is asked: an ask that ends
        // in an error, or is dropped, puts none back.
        let mut stream = match self.decide.take() {
            Some(stream) => stream,
            None => {
                let window = self.welcome.decide_window;
                Decide::open(&mut self.stub, window, wait).await?
            }
        };
        let id = request.request_id.clone();
        if let Err(refused) = stream.send(&mut self.floor, request, wait).await {
            if matches!(refused, Error::NoCredit) {
                self.decide = Some(stream);
            }
            return Err(refused);
        }
        self.cut += cut;
        let answer = stream.answer(&mut self.floor, &id, wait).await?;
        self.decide = Some(stream);
        Ok(answer)
    }

    /// An event's term is the one its place was written under, so it is not held to the client's
    /// floor.
    pub async fn watch_workers(&mut self, request: WatchWorkersRequest) -> Result<Watch, Error> {
        Watch::open(&mut self.stub, request, self.wait).await
    }

    /// Purges controller sent-prefix trees and predictors for `request`'s workers.
    pub async fn flush_worker_cache(
        &mut self,
        request: FlushWorkerCacheRequest,
    ) -> Result<FlushWorkerCacheResponse, Error> {
        flush_worker_cache(&mut self.stub, request, self.wait).await
    }

    /// Waits, within the client's bound, for the status the controller ended the session with; once
    /// read, each later call returns that status again.
    pub async fn session_end(&mut self) -> Result<Status, Error> {
        self.session.end(&mut self.floor, self.wait).await
    }

    /// The welcome that answered the session's hello.
    pub fn welcome(&self) -> &Welcome {
        &self.welcome
    }

    /// The block hashes the client cut from the tails of the asks it sent, each cut to fit its ask
    /// in a frame ([`Client::decide`]).
    pub fn hashes_cut(&self) -> usize {
        self.cut
    }

    /// The gateway this client speaks as.
    pub fn gateway_id(&self) -> &str {
        &self.gateway_id
    }

    /// The term floor: the highest term an answer named so far.
    pub fn term_floor(&self) -> u64 {
        self.floor
    }
}

/// The client for a caller that runs no runtime.
pub mod blocking {
    use std::{future::Future, io};

    use tokio::runtime::{Builder, Runtime};
    use tonic::{transport::Endpoint, Status};

    use super::{Answer, Error};
    use crate::service::proto::{
        Completed, DecideRequest, Dispatched, LeaderInfo, Released, Welcome,
    };

    /// The runtime is this client's alone, so a call must come from a thread that runs no runtime;
    /// a report made just before the drop may never leave.
    #[derive(Debug)]
    pub struct Client {
        // Declared before the runtime: its drop comes first, on a runtime
        // that still runs. No case holds the order.
        inner: super::Client,
        runtime: Background,
    }

    impl Client {
        /// [`super::Client::connect`].
        pub fn connect(address: &str, gateway_id: &str) -> Result<Self, Error> {
            Self::driven(super::Client::connect(address, gateway_id))
        }

        /// [`super::Client::connect_with`].
        pub fn connect_with(endpoint: Endpoint, gateway_id: &str) -> Result<Self, Error> {
            Self::driven(super::Client::connect_with(endpoint, gateway_id))
        }

        pub(super) fn driven(
            connect: impl Future<Output = Result<super::Client, Error>>,
        ) -> Result<Self, Error> {
            let runtime = Background::start()?;
            let inner = runtime.drive(connect)?;
            Ok(Self { inner, runtime })
        }

        /// [`super::Client::leader`].
        pub fn leader(&mut self) -> Result<LeaderInfo, Error> {
            self.runtime.drive(self.inner.leader())
        }

        /// [`super::Client::dispatched`].
        pub fn dispatched(&mut self, report: Dispatched) -> Result<(), Error> {
            self.runtime.drive(self.inner.dispatched(report))
        }

        /// [`super::Client::completed`].
        pub fn completed(&mut self, report: Completed) -> Result<(), Error> {
            self.runtime.drive(self.inner.completed(report))
        }

        /// [`super::Client::released`].
        pub fn released(&mut self, report: Released) -> Result<(), Error> {
            self.runtime.drive(self.inner.released(report))
        }

        /// [`super::Client::session_end`].
        pub fn session_end(&mut self) -> Result<Status, Error> {
            self.runtime.drive(self.inner.session_end())
        }

        /// [`super::Client::decide`].
        pub fn decide(&mut self, request: DecideRequest) -> Result<Answer, Error> {
            self.runtime.drive(self.inner.decide(request))
        }

        /// [`super::Client::watch_workers`].
        pub fn watch_workers(
            &mut self,
            request: super::WatchWorkersRequest,
        ) -> Result<super::Watch, Error> {
            self.runtime.drive(self.inner.watch_workers(request))
        }

        /// [`super::Watch::next`] of a watch this client opened, on the client's runtime.
        pub fn next_of(
            &mut self,
            watch: &mut super::Watch,
        ) -> Result<Option<super::WorkerEvent>, Error> {
            self.runtime.drive(watch.next())
        }

        /// [`super::Client::welcome`].
        pub fn welcome(&self) -> &Welcome {
            self.inner.welcome()
        }

        /// [`super::Client::hashes_cut`].
        pub fn hashes_cut(&self) -> usize {
            self.inner.hashes_cut()
        }

        /// [`super::Client::gateway_id`].
        pub fn gateway_id(&self) -> &str {
            self.inner.gateway_id()
        }

        /// [`super::Client::term_floor`].
        pub fn term_floor(&self) -> u64 {
            self.inner.term_floor()
        }
    }

    /// Its drop shuts the runtime down in the background: a name lookup still running would hold a
    /// waiting drop for as long as the lookup lasts.
    #[derive(Debug)]
    pub(super) struct Background(Option<Runtime>);

    impl Background {
        pub(super) fn start() -> Result<Self, Error> {
            Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .map(|runtime| Self(Some(runtime)))
                .map_err(Error::Runtime)
        }

        pub(super) fn drive<T>(
            &self,
            call: impl Future<Output = Result<T, Error>>,
        ) -> Result<T, Error> {
            match &self.0 {
                Some(runtime) => runtime.block_on(call),
                None => Err(Error::Runtime(io::Error::other("the runtime is shut down"))),
            }
        }
    }

    impl Drop for Background {
        fn drop(&mut self) {
            if let Some(runtime) = self.0.take() {
                runtime.shutdown_background();
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/service/client/tests.rs"]
pub(crate) mod tests;
