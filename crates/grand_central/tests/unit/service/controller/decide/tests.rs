use std::{
    future::{poll_fn, Future},
    net::SocketAddr,
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicU32, Ordering},
        mpsc as std_mpsc, Arc,
    },
    task::{Context, Poll, Waker},
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
    task::{
        coop::{consume_budget, has_budget_remaining, unconstrained},
        spawn_blocking, yield_now, JoinSet,
    },
    time::{sleep, timeout},
};
use tonic::{
    client::Grpc,
    codegen::{
        http::uri::PathAndQuery,
        tokio_stream::{wrappers::ReceiverStream, Stream, StreamExt},
    },
    transport::{server::TcpIncoming, Channel, Error, Server},
    Code, Request, Status, Streaming,
};
use tonic_prost::ProstCodec;

use super::{serve, Answers, Streams, CLOSING, MAX_STREAMS, NO_SESSION, WINDOW};
use crate::{
    document::PolicySpec,
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::{
            config::Scope,
            decision_slots::{
                tests::{
                    busy,
                    encode::{encode_plan_in, frame_of, member_of, ENCODED, PUSHING},
                    fleet, followed, frame, frame_for, gone, hearing, holding_requests,
                    holding_with, lease_of, outcome, picked, pins_of, preset, settled, unserved,
                    Script, Step, BUDGET, PATIENCE,
                },
                Clock, DecideStats, DecisionSlots, Job, Reads,
            },
            election::{ElectionObservation, Leadership, LeasePlace},
            frame_loads,
            gateways::{tests::PATIENT, SessionPlace},
            principal::{tests::told, Layer, ENTRY},
            replication::journaled_at,
            service::{Service, Shared},
            session::GRACE_PERIOD,
            watch_workers::tests::Woken,
            wire::{Checked, Decided, MAX_FRAME},
        },
        elector::{Elector, TickOutcome},
        proto::{self, busy::Reason, decide_answer::Answer, decision::Outcome, identity::Form},
        protocol::TAKES_TICKETS,
    },
    stages::StageRegistry,
    store::MemoryStore,
    tracking::lease::{LeaseId, ReleaseReason, DISPATCH_TTL},
};

const ID: &str = "controller-0";
const ADDRESS: &str = "10.0.0.7:30100";
const IDENTITY: &str = "controller-0@10.0.0.7:30100";
const NAME: &str = "gateway-a";
const OTHER: &str = "gateway-b";
/// The answers a `Credit` frame follows.
const HALF: u32 = WINDOW / 2;
const MS: Duration = Duration::from_millis(1);

impl Streams {
    /// One more open stream of `gateway`, as a `Decide` call takes its
    /// place: for a case of another module that counts the open streams.
    /// The place goes back at the drop of what this returns.
    pub(crate) fn opened(self: &Arc<Self>, gateway: crate::store::GatewayId) -> impl Sized {
        self.place(gateway).expect("a place under the cap")
    }
}

/// The inbound side of a stream a case polls by hand.
type Frames = mpsc::Sender<Result<proto::DecideRequest, Status>>;

/// A stream a case polls by hand, over frames of the case's own.
type ByHand = Answers<ReceiverStream<Result<proto::DecideRequest, Status>>>;

/// A gateway listener that takes identities as told, over a candidate
/// that leads under term 1, the deciders' fleet under the `random`
/// preset as generation 1, and deciders on the case's clock.
struct Bed {
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    /// The listeners' close, in the case's hand as the serve's drain
    /// holds it: the state holds its receiver.
    stop: watch::Sender<bool>,
    shared: Arc<Shared>,
    /// The store the bed's own `journaled_at` made, which the state holds.
    store: Arc<MemoryStore>,
    script: Arc<Script>,
    /// The members serving the cases' model in the single role, ready.
    workers: Vec<WorkerId>,
    addr: SocketAddr,
    /// Aborted at its drop, at the case's end.
    _serving: JoinSet<Result<(), Error>>,
}

/// The bed most cases stand on: two deciders behind queues of eight,
/// the build's cap of streams, a clock that stands still.
async fn bed() -> Bed {
    bed_with((2, 8), None, []).await
}

/// `deciders` deciders behind queues of `depth`, `cap` streams a
/// gateway (the build's with none), and a clock whose reads by a
/// decider run `steps`: a stream's own reads show the hour the script
/// shows and take no step.
async fn bed_with(
    (deciders, depth): (usize, usize),
    cap: Option<u32>,
    steps: impl IntoIterator<Item = Step>,
) -> Bed {
    let start =
        |reads: &Reads| DecisionSlots::start(deciders, depth, reads).expect("the deciders start");
    bed_over(start, deciders, cap, steps).await
}

/// [`bed_with`] over the deciders `start` makes of what they read.
async fn bed_over(
    start: impl FnOnce(&Reads) -> DecisionSlots,
    deciders: usize,
    cap: Option<u32>,
    steps: impl IntoIterator<Item = Step>,
) -> Bed {
    let (store, feed) = journaled_at(&LeasePlace::Process, 0, deciders);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let mut elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    // The election's report tells the store the term of each take: a
    // lease is minted under the store's own term.
    store.set_term(1);
    let (standing, stood) = watch::channel(ElectionObservation {
        holder: IDENTITY.to_owned(),
        term: 1,
        looked: true,
    });
    let script = Arc::new(Script {
        taken,
        steps: Mutex::new(steps.into_iter().collect()),
        shown: Mutex::new(Duration::ZERO),
        readers: Mutex::default(),
    });
    let clock: Clock = {
        let script = Arc::clone(&script);
        Arc::new(move || {
            let decider = thread::current()
                .name()
                .is_some_and(|name| name.starts_with("decide-"));
            if decider {
                script.read()
            } else {
                script.taken + *script.shown.lock()
            }
        })
    };
    // One holder for the service's calls, the store's word to the engine
    // and the bed's own deciders, as a replica has one.
    let (store, feed, objects, loads) = followed((store, feed));
    // The bed's own deciders read through a reader over the feed's log, as
    // the state's deciders do.
    let log = Arc::clone(&feed.log);
    // The listeners' close is the case's to say: the bed keeps its
    // sender, and the state its receiver.
    let (stop, stopped) = watch::channel(false);
    let (looks, _unsaid, role, lag) = unserved(stood.clone());
    let mut shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (looks, stopped, role, lag),
        (Arc::clone(&store), feed, Arc::clone(&objects), loads),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        deciders,
    )
    .expect("the deciders start");
    // The fleet is written through the holder, as a registration's is.
    let (workers, _sides) = fleet(&store, &objects);
    let reads = Reads {
        objects,
        loads: frame_loads::tests::silent(),
        store: Arc::clone(&store),
        lead: Leadership::new(ID.to_owned(), ADDRESS.to_owned(), &elector, stood, log),
        clock,
        counts: Arc::default(),
    };
    shared.deciders = start(&reads);
    if let Some(cap) = cap {
        shared.streams = Arc::new(Streams::new(cap));
    }
    let shared = Arc::new(shared);
    let service = Service::new(vec![Scope::Gateway], Arc::clone(&shared));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(service.routes(Layer::AsTold))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    Bed {
        elector,
        standing,
        stop,
        shared,
        store,
        script,
        workers,
        addr,
        _serving: serving,
    }
}

impl Bed {
    /// How many `Busy` answers the controller counted for `reason`.
    fn busied(&self, reason: Reason) -> u64 {
        self.counts().busy[reason as usize].load(Ordering::Relaxed)
    }

    fn counts(&self) -> &DecideStats {
        self.shared.deciders.counts()
    }

    /// The hour the case's clock shows.
    fn now(&self) -> Instant {
        self.script.taken + *self.script.shown.lock()
    }

    /// The case's clock shows the take plus `offset` from here on.
    fn at(&self, offset: Duration) {
        *self.script.shown.lock() = offset;
    }

    /// A session of the gateway `name` takes its seat at the clock's
    /// hour, under `term`.
    fn welcomed(&self, name: &str, term: u64) -> SessionPlace {
        self.shared
            .gateways
            .welcome(told(name).gateway(), name, term, self.now())
            .expect("the table takes the Hello")
    }

    /// The candidate takes its lease again at the clock's hour, under
    /// `term`, and the election publishes the look and tells the store
    /// the term.
    fn takes(&mut self, term: u64) {
        let tick = self.elector.tick(self.now()).expect("the take");
        assert_eq!(tick, TickOutcome::Acquired { term });
        self.store.set_term(term);
        self.standing.send_replace(ElectionObservation {
            holder: IDENTITY.to_owned(),
            term,
            looked: true,
        });
    }

    /// One `Decide` stream of the gateway `name` that sends frames of
    /// the case's kind, or the status its open was refused with.
    async fn open_with<F>(&self, name: &'static str) -> Result<Opened<F>, Status>
    where
        F: prost::Message + Send + 'static,
    {
        let channel = Channel::from_shared(format!("http://{}", self.addr))
            .expect("a uri")
            .connect()
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4 * WINDOW as usize);
        let mut request = Request::new(ReceiverStream::new(sent));
        request
            .metadata_mut()
            .insert(ENTRY, name.parse().expect("an ASCII value"));
        let mut call = Grpc::new(channel);
        call.ready().await.expect("the channel is ready");
        let answers = call
            .streaming(
                request,
                PathAndQuery::from_static("/smg.policy.v1.GrandCentral/Decide"),
                ProstCodec::<F, proto::DecideAnswer>::default(),
            )
            .await?
            .into_inner();
        Ok(Opened {
            frames: Some(frames),
            answers,
        })
    }

    async fn open(&self, name: &'static str) -> Result<Opened, Status> {
        self.open_with(name).await
    }

    /// The stream a present gateway opens.
    async fn opened(&self, name: &'static str) -> Opened {
        match self.open(name).await {
            Ok(stream) => stream,
            Err(status) => panic!("a present gateway's stream opens: {status:?}"),
        }
    }

    /// The status the open of a stream of `name` is refused with, as
    /// its code and its words.
    async fn refused(&self, name: &'static str) -> (Code, String) {
        match self.open(name).await {
            Ok(_) => panic!("the stream's open is refused"),
            Err(status) => (status.code(), status.message().to_owned()),
        }
    }

    /// `stream` takes one request and answers it with a member of the
    /// fleet under `term`.
    async fn decides(&self, stream: &mut Opened, id: u8, term: u64) {
        stream.send(frame(id, u64::from(id))).await;
        let answer = stream.answer().await;
        assert_eq!(
            (answer.request_id.as_slice(), answer.term),
            (&[id][..], term)
        );
        assert!(self.workers.contains(&picked(&answer)), "{answer:?}");
    }
}

/// One `Decide` stream, from the gateway's side.
struct Opened<F = proto::DecideRequest> {
    /// `None` once the gateway closed its side.
    frames: Option<mpsc::Sender<F>>,
    answers: Streaming<proto::DecideAnswer>,
}

impl<F> Opened<F> {
    async fn send(&self, frame: F) {
        let frames = self.frames.as_ref().expect("the gateway's side is open");
        assert!(frames.send(frame).await.is_ok(), "the stream takes a frame");
    }

    /// The gateway closes its side.
    fn close(&mut self) {
        self.frames = None;
    }

    /// The stream's next within the case's patience: an answer, `None`
    /// at its clean end, or the status it ended with.
    async fn next(&mut self) -> Result<Option<proto::DecideAnswer>, Status> {
        timeout(PATIENCE, self.answers.message())
            .await
            .expect("the stream's next within the case's patience")
    }

    async fn answer(&mut self) -> proto::DecideAnswer {
        self.next()
            .await
            .expect("an answer, not a status")
            .expect("an answer, not the stream's end")
    }

    /// The status the stream ended with, as its code and its words.
    async fn status(&mut self) -> (Code, String) {
        let status = self.next().await.expect_err("the stream's last status");
        (status.code(), status.message().to_owned())
    }
}

/// A frame of the case's own bytes: `facts` is the bytes a request's
/// `RequestFacts` is decoded from.
#[derive(Clone, PartialEq, prost::Message)]
struct Odd {
    #[prost(string, tag = "2")]
    facts: String,
}

/// The grant of a `Credit` frame, which carries no request's id.
fn granted(answer: &proto::DecideAnswer) -> u32 {
    assert!(answer.request_id.is_empty(), "{answer:?}");
    match &answer.answer {
        Some(Answer::Credit(credit)) => credit.window,
        other => panic!("a Credit: {other:?}"),
    }
}

/// A frame of `size` bytes as encoded: block hashes by eights, and a
/// tenant's key for the rest.
fn sized(id: u8, size: usize) -> proto::DecideRequest {
    use prost::Message as _;

    let key = |len: usize| proto::Identity {
        form: Some(Form::Plain("t".repeat(len))),
    };
    let mut frame = frame(id, u64::from(id));
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = vec![7; (size - 1024) / 8];
    facts.tenant = Some(key(200));
    let short = size - frame.encoded_len();
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.tenant = Some(key(200 + short));
    assert_eq!(frame.encoded_len(), size);
    frame
}

/// A request's id out of a count.
fn nth(count: u32) -> u8 {
    u8::try_from(count).expect("an id of one byte")
}

/// A hold for a decider's read of the clock: the step, the end the
/// case hears the decider on, and the end it lets the read go on by.
fn hold() -> (Step, std_mpsc::Receiver<()>, std_mpsc::SyncSender<()>) {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    (Step::Hold { reached, go }, at_read, release)
}

/// Waits, off the runtime's thread, for a decider to reach its hold.
async fn held(at_read: std_mpsc::Receiver<()>) {
    spawn_blocking(move || at_read.recv_timeout(PATIENCE))
        .await
        .expect("the wait ends")
        .expect("a decider reached its hold");
}

#[tokio::test]
async fn a_present_gateways_requests_are_decided_in_their_order_under_the_leaders_term() {
    // A queue that holds the case's burst whole.
    let bed = bed_with((2, 16), None, []).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // Sixteen requests of one model before the first answer is read.
    for (id, seed) in (1..=16).zip(100..) {
        stream.send(frame(id, seed)).await;
    }
    for id in 1..=16 {
        let answer = stream.answer().await;
        assert_eq!((answer.request_id.as_slice(), answer.term), (&[id][..], 1));
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    }
}

#[tokio::test]
async fn a_stream_is_refused_at_its_open_where_no_session_of_its_gateway_stands() {
    let bed = bed().await;
    // The cap the controller starts with is the one its Welcome tells.
    assert_eq!(bed.shared.streams.cap, MAX_STREAMS);
    // Another gateway's session is not this one's.
    let _other = bed.welcomed(OTHER, 1);
    assert_eq!(
        bed.refused(NAME).await,
        (
            Code::FailedPrecondition,
            "no session of this gateway stands on this controller: a decide stream is a present gateway's (say Hello on a Session stream first)"
                .to_owned()
        )
    );
    let mut theirs = bed.opened(OTHER).await;
    bed.decides(&mut theirs, 1, 1).await;
}

#[tokio::test]
async fn a_session_that_ends_and_one_that_follows_inside_the_grace_period_change_nothing_for_a_stream(
) {
    let bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let mut early = bed.opened(NAME).await;
    // The session ends; a nanosecond of its gateway's period is left.
    seat.end(bed.now());
    bed.at(GRACE_PERIOD - Duration::from_nanos(1));
    let mut late = bed.opened(NAME).await;
    bed.decides(&mut early, 1, 1).await;
    bed.decides(&mut late, 2, 1).await;
    // A new session takes its seat inside the period, and the clock
    // runs far past the first one's end: the presence never ended.
    let _seat = bed.welcomed(NAME, 1);
    bed.at(GRACE_PERIOD * 3);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 0);
    bed.decides(&mut early, 3, 1).await;
    bed.decides(&mut late, 4, 1).await;
}

#[tokio::test]
async fn no_stream_opens_past_the_grace_period_and_an_open_one_ends_at_the_sweep() {
    let bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    // The period is over with no sweep passed: presence is read from
    // the clock.
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    assert_eq!(bed.refused(NAME).await, no_session);
    // No decision asks the table: the open stream decides until the
    // sweep lets its gateway go, and ends in the same words.
    bed.decides(&mut stream, 1, 1).await;
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(stream.status().await, no_session);
    // A new Hello is a new presence.
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    bed.decides(&mut stream, 2, 1).await;
}

/// The listeners' close ends an open stream: a gateway that holds its
/// streams open does not hold a drain to its grace period.
#[tokio::test]
async fn an_open_stream_ends_at_the_listeners_close() {
    let closing = (Code::Unavailable, CLOSING.to_owned());
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut asked = bed.opened(NAME).await;
    let mut idle = bed.opened(NAME).await;
    bed.decides(&mut asked, 1, 1).await;
    // The word wakes a stream that waits for its next frame and one
    // that read none.
    bed.stop.send_replace(true);
    assert_eq!(asked.status().await, closing);
    assert_eq!(idle.status().await, closing);
    // A stream that opens after the word is refused in the same words.
    assert_eq!(bed.refused(NAME).await, closing);
}

/// Under no lead a stream holds no place, and ends at the listeners'
/// close the same.
#[tokio::test]
async fn a_stream_under_no_lead_ends_at_the_listeners_close() {
    let mut bed = bed().await;
    assert!(bed.elector.release().expect("the release"));
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    assert_eq!(busy(&stream.answer().await), Reason::NotLeader);
    bed.stop.send_replace(true);
    let closing = (Code::Unavailable, CLOSING.to_owned());
    assert_eq!(stream.status().await, closing);
}

/// The close's sender goes with the serve. Where the serve is gone with
/// no word said, an open stream is woken and ends in the close's words:
/// one that waits for its next frame, and one that read none.
#[tokio::test]
async fn an_open_stream_ends_where_the_serve_is_gone_with_no_close_said() {
    let closing = (Code::Unavailable, CLOSING.to_owned());
    let mut bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut asked = bed.opened(NAME).await;
    let mut idle = bed.opened(NAME).await;
    bed.decides(&mut asked, 1, 1).await;
    // The state's receiver is of the sender that goes: another takes
    // its place in the bed.
    drop(std::mem::replace(&mut bed.stop, watch::channel(false).0));
    assert_eq!(asked.status().await, closing);
    assert_eq!(idle.status().await, closing);
}

/// At a take every gone gateway's period starts again, and a stream's
/// open may be the table's first read under the new term.
#[tokio::test]
async fn a_stream_opened_right_after_a_take_finds_its_gateway_present() {
    let mut bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let mut open = bed.opened(NAME).await;
    seat.end(bed.now());
    // The replica gives its lease up, and the gateway's period passes
    // while it does not lead: an open stream is told, and stands.
    assert!(bed.elector.release().expect("the release"));
    bed.at(GRACE_PERIOD + Duration::from_secs(1));
    open.send(frame(1, 1)).await;
    let answer = open.answer().await;
    assert_eq!((busy(&answer), answer.term), (Reason::NotLeader, 1));
    // It takes the lease again: no sweep and no Hello read the table
    // since.
    bed.takes(2);
    let mut new = bed.opened(NAME).await;
    bed.decides(&mut open, 2, 2).await;
    bed.decides(&mut new, 3, 2).await;
    // The open stream asked the table at its first request under the
    // new term and asks no more: the period passes again with no
    // sweep, a new stream is refused, and the open one decides.
    bed.at(GRACE_PERIOD * 2 + Duration::from_secs(2));
    assert_eq!(bed.refused(NAME).await.0, Code::FailedPrecondition);
    bed.decides(&mut open, 4, 2).await;
}

#[tokio::test]
async fn a_credit_frame_gives_back_half_a_window_each_time_that_many_answers_left() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // Three half windows: half a window past what the stream started
    // with.
    for half in 0..3 {
        for count in 1..=HALF {
            bed.decides(&mut stream, nth(half * HALF + count), 1).await;
        }
        let credit = stream.answer().await;
        assert_eq!((granted(&credit), credit.term), (HALF, 1));
    }
    bed.decides(&mut stream, 255, 1).await;
}

/// The window never leaks: a stream flooded a window past its credit is
/// answered for every request, and has its whole window after.
#[tokio::test]
async fn a_stream_flooded_past_its_credit_is_told_at_once_and_has_its_whole_window_after() {
    // One decider behind a queue that holds a window, held at its first
    // read of the clock.
    let (step, at_read, release) = hold();
    let bed = bed_with((1, WINDOW as usize), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // Two windows at once: the decider holds the first request, its
    // queue the first window's rest, and the second window finds no
    // credit.
    for count in 0..2 * WINDOW {
        stream.send(frame(nth(count), 1)).await;
    }
    held(at_read).await;
    // The second window is answered while the decider is held, in the
    // order it was sent, and spends nothing.
    for count in WINDOW..2 * WINDOW {
        let answer = stream.answer().await;
        assert_eq!(
            (busy(&answer), answer.request_id.as_slice(), answer.term),
            (Reason::NoCredit, &[nth(count)][..], 1)
        );
    }
    assert_eq!(bed.busied(Reason::NoCredit), u64::from(WINDOW));
    release.send(()).expect("the decider waits for the case");
    // The first window's answers in their order, a Credit frame behind
    // each half of them: the refused window gave no credit back.
    for count in 0..WINDOW {
        let answer = stream.answer().await;
        assert_eq!(answer.request_id, [nth(count)]);
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        if (count + 1) % HALF == 0 {
            let credit = stream.answer().await;
            assert_eq!((granted(&credit), credit.term), (HALF, 1));
        }
    }
    // The window is whole: another one, sent at once, is decided to its
    // last request.
    for count in 0..WINDOW {
        stream.send(frame(nth(count), 2)).await;
    }
    let mut decided = 0;
    while decided < WINDOW {
        let answer = stream.answer().await;
        if answer.request_id.is_empty() {
            assert_eq!(granted(&answer), HALF);
            continue;
        }
        assert_eq!(answer.request_id, [nth(decided)]);
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        decided += 1;
    }
}

/// A replica that does not lead has no table to ask: a stream opens
/// there, is told on each request, and takes its place in the table at
/// the first request the replica would decide.
#[tokio::test]
async fn a_stream_opened_where_the_replica_does_not_lead_takes_its_place_once_it_leads() {
    let mut bed = bed().await;
    assert!(bed.elector.release().expect("the release"));
    // No session stands, and none could: both streams open.
    let mut absent = bed.opened(NAME).await;
    let mut present = bed.opened(OTHER).await;
    for stream in [&mut absent, &mut present] {
        stream.send(frame(1, 1)).await;
        let answer = stream.answer().await;
        assert_eq!(
            (busy(&answer), answer.request_id.as_slice(), answer.term),
            (Reason::NotLeader, &[1][..], 1)
        );
    }
    // The replica takes the lead, and one of the two gateways says its
    // Hello.
    bed.takes(2);
    let seat = bed.welcomed(OTHER, 2);
    bed.decides(&mut present, 2, 2).await;
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    absent.send(frame(2, 2)).await;
    assert_eq!(absent.status().await, no_session);
    // The place a stream took is its gateway's presence, and ends with
    // it.
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(present.status().await, no_session);
}

/// A gateway let go while its stream's first request under a term is
/// with its decider: the stream ends at the sweep, not at that answer.
#[tokio::test]
async fn a_place_taken_at_a_request_ends_its_stream_while_the_request_is_decided() {
    let (step, at_read, release) = hold();
    let mut bed = bed_with((1, 8), None, [step]).await;
    assert!(bed.elector.release().expect("the release"));
    // Opened under no lead, the stream holds no place.
    let mut stream = bed.opened(NAME).await;
    bed.takes(2);
    let seat = bed.welcomed(NAME, 2);
    // Its first request takes the place and waits at its decider.
    stream.send(frame(1, 1)).await;
    held(at_read).await;
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    assert_eq!(stream.status().await, no_session);
    release.send(()).expect("the decider waits for the case");
}

/// A stream that holds no place in the table asks it at the receipt of
/// the first request that spends a credit under a term, whatever budget
/// the request states. A nanosecond inside its gateway's period the
/// request is decided. At the period's end a request that states no
/// budget ends its stream in an open's words.
#[tokio::test]
async fn an_unplaced_streams_first_request_under_a_term_asks_the_table_at_its_receipt() {
    let mut bed = bed().await;
    assert!(bed.elector.release().expect("the release"));
    // Opened under no lead, neither stream holds a place in the table.
    let mut inside = bed.opened(NAME).await;
    let mut past = bed.opened(NAME).await;
    bed.takes(2);
    let seat = bed.welcomed(NAME, 2);
    seat.end(bed.now());
    bed.at(GRACE_PERIOD - Duration::from_nanos(1));
    bed.decides(&mut inside, 1, 2).await;
    bed.at(GRACE_PERIOD);
    // A request that brings no budget asks the table ahead of the check
    // of its budget.
    let mut none = frame(1, 1);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    past.send(none).await;
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    assert_eq!(past.status().await, no_session);
}

/// A stream of the gateway `NAME` that a case polls by hand, beside its
/// inbound side, which the case keeps open.
fn by_hand(bed: &Bed) -> (Frames, impl Stream<Item = super::Out> + Unpin) {
    let (frames, inbound) = mpsc::channel(1);
    match serve(
        Arc::clone(&bed.shared),
        &told(NAME),
        ReceiverStream::new(inbound),
    ) {
        Ok(stream) => (frames, stream),
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    }
}

/// Polls `stream`, which sleeps, under one waker and then under
/// another: how often the second was woken is read at `Woken`.
fn slept_under_two<S: Stream + Unpin>(stream: &mut S) -> Arc<Woken> {
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
    }
    let [_, (second, _)] = wakers;
    second
}

/// Either end wakes a sleeping stream under the waker it was last
/// polled under: a stream polled under another one holds that one.
#[tokio::test]
async fn an_end_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let bed = bed().await;
    // The sweep lets the gateway go.
    let seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let second = slept_under_two(&mut stream);
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(second.wakes(), 1);
    // The listeners close, under a new presence.
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let second = slept_under_two(&mut stream);
    bed.stop.send_replace(true);
    assert_eq!(second.wakes(), 1);
}

/// Polls `stream`, which sleeps, under `waker`, behind what spends the
/// budget of the task's poll it is called in.
fn refused_by_the_budget<S: Stream + Unpin>(stream: &mut S, waker: &Waker) {
    // More units than a task's budget holds.
    let mut spent = pin!(async {
        for _ in 0..1_024 {
            consume_budget().await;
        }
    });
    let mut idle = Context::from_waker(Waker::noop());
    assert!(spent.as_mut().poll(&mut idle).is_pending());
    assert!(!has_budget_remaining());
    let mut cx = Context::from_waker(waker);
    assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
}

/// Polls `stream`, which sleeps, under `waker` in a poll of the case's
/// task that spent its budget first. The task then yields, as the runtime
/// makes one that spent its budget.
async fn polled_with_no_budget<S: Stream + Unpin>(stream: &mut S, waker: &Waker) {
    poll_fn(|_| {
        refused_by_the_budget(&mut *stream, waker);
        Poll::Ready(())
    })
    .await;
    yield_now().await;
}

/// What `stream` answers at its next poll behind one that spent its
/// task's budget, in the same poll of the case's task. That next poll
/// runs outside the budget, ahead of the wake the runtime owes a side it
/// refused.
async fn next_ahead_of_the_runtimes_wake<S: Stream + Unpin>(
    stream: &mut S,
    waker: &Waker,
) -> Poll<Option<S::Item>> {
    poll_fn(|_| {
        refused_by_the_budget(&mut *stream, waker);
        let mut cx = Context::from_waker(waker);
        let mut next = pin!(unconstrained(poll_fn(|cx| {
            Pin::new(&mut *stream).poll_next(cx)
        })));
        Poll::Ready(next.as_mut().poll(&mut cx))
    })
    .await
}

/// Polls `stream`, which sleeps, in a poll of the case's task that spent
/// its budget first, then in the task's next poll under the same
/// waker, as the runtime polls a task it made yield.
async fn slept_with_no_budget<S: Stream + Unpin>(stream: &mut S) -> Arc<Woken> {
    let (woken, waker) = Woken::waker();
    polled_with_no_budget(stream, &waker).await;
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
    woken
}

/// Either end wakes a stream that slept with its task's budget spent:
/// the runtime refuses a budgeted wait before it registers a waker, and
/// a stream's two waits run outside the budget.
#[tokio::test]
async fn an_end_wakes_a_stream_that_slept_with_its_tasks_budget_spent() {
    let bed = bed().await;
    // The sweep lets the gateway go. The budget's own wakes came first.
    let seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(woken.wakes(), before + 1);
    // The listeners close, under a new presence.
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    bed.stop.send_replace(true);
    assert_eq!(woken.wakes(), before + 1);
}

/// A request that brings no budget: the stream answers it itself, in the
/// poll that reads it.
fn no_budget(id: u8) -> proto::DecideRequest {
    let mut none = frame(id, u64::from(id));
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    none
}

/// The stream's next at one poll under a waker nobody reads: the `Busy`
/// for a budget gone at arrival that answers request `id`.
fn told_at_once<S: Stream<Item = super::Out> + Unpin>(stream: &mut S, id: u8) {
    let mut cx = Context::from_waker(Waker::noop());
    match Pin::new(&mut *stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(
            (busy(&answer), answer.request_id.as_slice()),
            (Reason::BudgetGoneOnArrival, &[id][..])
        ),
        other => panic!("the stream's own answer at this poll: {other:?}"),
    }
}

/// A frame wakes a sleeping stream under the waker it was last polled
/// under, once, and the stream reads the frame at its next poll.
#[tokio::test]
async fn a_frame_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    let [(first, _), (second, _)] = &wakers;
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert_eq!((first.wakes(), second.wakes()), (0, 1));
    told_at_once(&mut stream, 1);
}

/// A decider's answer wakes a sleeping stream under the waker it was last
/// polled under, once, and the answer leaves at the stream's next poll.
#[tokio::test]
async fn an_answer_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    // The first poll hands the request to its decider, which the case
    // holds at its first read: the stream sleeps under both wakers.
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    let [(first, _), (second, waker)] = &wakers;
    held(at_read).await;
    assert_eq!((first.wakes(), second.wakes()), (0, 0));
    release.send(()).expect("the decider waits for the case");
    let answered = async {
        while second.wakes() == 0 {
            sleep(MS).await;
        }
    };
    assert!(
        timeout(PATIENCE, answered).await.is_ok(),
        "the answer's wake"
    );
    assert_eq!((first.wakes(), second.wakes()), (0, 1));
    let mut cx = Context::from_waker(waker);
    match Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(answer))) => {
            assert_eq!(answer.request_id, [1]);
            assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        }
        other => panic!("the decision at this poll: {other:?}"),
    }
}

/// A frame wakes a stream that slept with its task's budget spent. The
/// runtime refused the read of the gateway's side before it registered a
/// waker, and woke the stream for it. So the stream's next poll asks that
/// side again.
#[tokio::test]
async fn a_frame_wakes_a_stream_that_slept_with_its_tasks_budget_spent() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert_eq!(woken.wakes(), before + 1);
    told_at_once(&mut stream, 1);
}

/// An answer wakes a stream whose request the runtime's budget held back
/// a poll. The poll that spent the budget was refused the read of the
/// gateway's side. The next poll reads the request and hands it on, and
/// its decider's answer wakes the stream.
#[tokio::test]
async fn an_answer_wakes_a_stream_whose_request_a_spent_budget_held_back() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    // The second of the two polls hands the request to its decider, which
    // the case holds at its first read.
    let woken = slept_with_no_budget(&mut stream).await;
    held(at_read).await;
    let before = woken.wakes();
    release.send(()).expect("the decider waits for the case");
    let answered = async {
        while woken.wakes() == before {
            sleep(MS).await;
        }
    };
    assert!(
        timeout(PATIENCE, answered).await.is_ok(),
        "the answer's wake"
    );
    assert_eq!(woken.wakes(), before + 1);
    let mut cx = Context::from_waker(Waker::noop());
    match Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(answer.request_id, [1]),
        other => panic!("the decision at this poll: {other:?}"),
    }
}

/// The gateway's side, counting how often the stream asks it.
struct Counted<S>(S, Arc<AtomicU32>);

impl<S: Stream + Unpin> Stream for Counted<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        self.1.fetch_add(1, Ordering::Relaxed);
        Pin::new(&mut self.0).poll_next(cx)
    }
}

/// A sleeping stream polled again asks its gateway's side nothing: the
/// side holds the stream's waker and woke nothing. The transport polls a
/// stream again behind every answer and every frame it sends. A frame's
/// wake has the side asked once more, and a frame the stream answered
/// itself leaves the side to ask at the next poll, with no wake between.
#[tokio::test]
async fn a_stream_polled_again_asks_no_side_that_woke_nothing() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, inbound) = mpsc::channel::<Result<proto::DecideRequest, Status>>(4);
    let asked = Arc::new(AtomicU32::new(0));
    let inbound = Counted(ReceiverStream::new(inbound), Arc::clone(&asked));
    let mut stream = match serve(Arc::clone(&bed.shared), &told(NAME), inbound) {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    let asked = || asked.load(Ordering::Relaxed);
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    // The stream sleeps: its first poll asked the side once, and three
    // more polls ask it nothing.
    for _ in 0..4 {
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    assert_eq!((asked(), woken.wakes()), (1, 0));
    // Two frames at once wake it once. The first is the stream's own to
    // answer: the side is asked for it alone, and left with the second.
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert!(frames.try_send(Ok(no_budget(2))).is_ok());
    assert_eq!(woken.wakes(), 1);
    told_at_once(&mut stream, 1);
    assert_eq!(asked(), 2);
    // No wake came since: the next poll asks the side all the same.
    told_at_once(&mut stream, 2);
    assert_eq!((asked(), woken.wakes()), (3, 1));
    // The side is empty: one poll leaves it pending, and one more asks it
    // nothing.
    for _ in 0..2 {
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    assert_eq!(asked(), 4);
}

/// A sleeping stream polled again with its task's budget spent asks
/// neither side. The runtime refuses a side asked there and wakes the
/// stream for it, and no wake comes. The queue of answers holds the
/// stream's waker as the gateway's side does.
#[tokio::test]
async fn a_sleeping_stream_polled_with_its_tasks_budget_spent_asks_neither_side() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let (woken, waker) = Woken::waker();
    // Both sides are refused at the first poll and wake the stream. The
    // second poll leaves each pending under its waker.
    polled_with_no_budget(&mut stream, &waker).await;
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    let before = woken.wakes();
    assert!(before > 0, "the runtime's refusal wakes the stream");
    polled_with_no_budget(&mut stream, &waker).await;
    assert_eq!(woken.wakes(), before);
}

/// A frame the runtime's budget hid is read at the stream's next poll,
/// ahead of the wake the runtime owes for it. The poll that spent its
/// task's budget was refused the gateway's side, and a side refused holds
/// no waker. So it stays to ask, as it does at every poll on main.
#[tokio::test]
async fn a_frame_a_spent_budget_hid_is_read_at_the_next_poll_ahead_of_the_runtimes_wake() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    let (_woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    match next_ahead_of_the_runtimes_wake(&mut stream, &waker).await {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(
            (busy(&answer), answer.request_id.as_slice()),
            (Reason::BudgetGoneOnArrival, &[1][..])
        ),
        other => panic!("the stream's own answer at this poll: {other:?}"),
    }
}

/// A decision the runtime's budget hid leaves at the stream's next poll,
/// ahead of the wake the runtime owes for it. The queue of answers stays
/// to ask there, as the gateway's side does.
#[tokio::test]
async fn a_decision_a_spent_budget_hid_leaves_at_the_next_poll_ahead_of_the_runtimes_wake() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    // The request is with its decider, which the case holds at its first
    // read, and the stream sleeps until the answer wakes it.
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    let answered = async {
        while woken.wakes() == 0 {
            sleep(MS).await;
        }
    };
    assert!(
        timeout(PATIENCE, answered).await.is_ok(),
        "the answer's wake"
    );
    match next_ahead_of_the_runtimes_wake(&mut stream, &waker).await {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(answer.request_id, [1]),
        other => panic!("the decision at this poll: {other:?}"),
    }
}

/// A second answer that waits in a stream's queue leaves at the stream's
/// next poll. It woke nothing: the first answer took the queue's waker.
/// So the queue behind an answer is asked again, with no wake between.
#[tokio::test]
async fn a_second_answer_in_the_queue_leaves_at_the_next_poll_with_no_wake_between() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, inbound) = mpsc::channel(2);
    let mut stream = match serve(
        Arc::clone(&bed.shared),
        &told(NAME),
        ReceiverStream::new(inbound),
    ) {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    // One poll hands both requests to their decider, which the case holds
    // at its first read: the stream sleeps.
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    assert!(frames.try_send(Ok(frame(2, 2))).is_ok());
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    let both = async {
        while stream.decided.len() < 2 {
            sleep(MS).await;
        }
    };
    assert!(timeout(PATIENCE, both).await.is_ok(), "the two answers");
    assert_eq!(woken.wakes(), 1);
    for id in [1, 2] {
        match Pin::new(&mut stream).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(answer))) => assert_eq!(answer.request_id, [id]),
            other => panic!("the decision at this poll: {other:?}"),
        }
    }
    assert_eq!(woken.wakes(), 1);
}

/// Under no lead a request spends a credit as any other, and its
/// answer gives it back.
#[tokio::test]
async fn a_stream_under_no_lead_is_told_past_its_window_and_keeps_its_credit() {
    let mut bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    assert!(bed.elector.release().expect("the release"));
    for half in 0..3 {
        for count in 1..=HALF {
            let id = nth(half * HALF + count);
            stream.send(frame(id, 1)).await;
            let answer = stream.answer().await;
            assert_eq!(
                (busy(&answer), answer.request_id.as_slice()),
                (Reason::NotLeader, &[id][..])
            );
        }
        assert_eq!(granted(&stream.answer().await), HALF);
    }
}

#[tokio::test]
async fn a_request_its_deciders_full_queue_refuses_is_answered_busy_at_once_and_its_credit_comes_back(
) {
    // One decider behind a queue of one, held at its first read.
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 1), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    held(at_read).await;
    // The decider holds the first; the queue takes the second and has
    // no place for the third.
    stream.send(frame(2, 2)).await;
    stream.send(frame(3, 3)).await;
    let answer = stream.answer().await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice(), answer.term),
        (Reason::QueueDepth, &[3][..], 1)
    );
    assert_eq!(bed.busied(Reason::QueueDepth), 1);
    release.send(()).expect("the decider waits for the case");
    for id in [1, 2] {
        let answer = stream.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    }
    // The refused request spent a credit as the two decided did: the
    // Credit frame follows the half window's last answer, three of
    // which left above.
    for count in 4..=HALF {
        bed.decides(&mut stream, nth(count), 1).await;
    }
    assert_eq!(granted(&stream.answer().await), HALF);
}

/// Where the replica does not lead, the stream tells a request itself
/// and hands it to no decider: it is told while the one decider is
/// held, and the full queue behind that one is never asked.
#[tokio::test]
async fn a_request_read_under_no_lead_is_told_by_the_stream_and_reaches_no_decider() {
    // One decider behind a queue of one, held at its first read.
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 1), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    held(at_read).await;
    // The queue takes the second. A request with no budget is the
    // stream's own to answer: its answer says the second was read.
    stream.send(frame(2, 2)).await;
    let mut none = frame(3, 3);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    stream.send(none).await;
    assert_eq!(busy(&stream.answer().await), Reason::BudgetGoneOnArrival);
    // The clock passes the renew deadline. A request handed over now
    // would come back for the queue's depth.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    stream.send(frame(4, 4)).await;
    let answer = stream.answer().await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice(), answer.term),
        (Reason::NotLeader, &[4][..], 1)
    );
    assert_eq!(bed.busied(Reason::QueueDepth), 0);
    // Released, the decider finds the fence closed for the two it held.
    release.send(()).expect("the decider waits for the case");
    for id in [1, 2] {
        let answer = stream.answer().await;
        assert_eq!(
            (busy(&answer), answer.request_id.as_slice()),
            (Reason::NotLeader, &[id][..])
        );
    }
    assert_eq!(bed.busied(Reason::NotLeader), 3);
}

#[tokio::test]
async fn a_budget_that_is_gone_and_a_replica_that_does_not_lead_are_told_on_the_stream_and_it_stands(
) {
    // The decider's first read of the clock is a whole budget past the
    // first frame's receipt.
    let mut bed = bed_with((2, 8), None, [Step::At(BUDGET)]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    let answer = stream.answer().await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice(), answer.term),
        (Reason::BudgetGoneOnArrival, &[1][..], 1)
    );
    // A request that brings no budget has none left at its receipt.
    let mut none = frame(2, 2);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    stream.send(none).await;
    assert_eq!(busy(&stream.answer().await), Reason::BudgetGoneOnArrival);
    // Told by the stream itself: the request took no place of a queue,
    // and no decider read its clock for it.
    assert_eq!(bed.script.readers.lock().len(), 1);
    bed.decides(&mut stream, 3, 1).await;

    // The replica gives its lease up: Busy under the term it led under,
    // then under the term the election saw another replica hold.
    assert!(bed.elector.release().expect("the release"));
    stream.send(frame(4, 4)).await;
    let answer = stream.answer().await;
    assert_eq!((busy(&answer), answer.term), (Reason::NotLeader, 1));
    bed.standing.send_replace(ElectionObservation {
        holder: "controller-1@10.0.0.8:30100".to_owned(),
        term: 4,
        looked: true,
    });
    stream.send(frame(5, 5)).await;
    let answer = stream.answer().await;
    assert_eq!((busy(&answer), answer.term), (Reason::NotLeader, 4));
    // Each was counted at its reason, by the decider or by the stream.
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), 2);
    assert_eq!(bed.busied(Reason::NotLeader), 2);
}

/// A decision made is older work than an answer of the stream's own:
/// it leaves first.
#[tokio::test]
async fn a_decision_made_leaves_before_an_answer_of_the_streams_own() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let gateway = told(NAME);
    let (frames, inbound) = mpsc::channel::<Result<proto::DecideRequest, Status>>(4);
    let mut stream = match serve(
        Arc::clone(&bed.shared),
        &gateway,
        ReceiverStream::new(inbound),
    ) {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    // One poll hands the first request to its decider, which the case
    // holds at its first read: no answer is there yet.
    frames
        .send(Ok(frame(1, 1)))
        .await
        .expect("the stream's side is open");
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    // The one decider answers a request of the case's own after it:
    // the first one's answer waits in the stream's queue by then.
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(frame(2, 2)).expect("a frame the record holds"),
        gateway: gateway.gateway(),
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let other = timeout(PATIENCE, answers.recv()).await;
    assert!(matches!(other, Ok(Some(_))), "{other:?}");
    // A request that brings no budget is the stream's own to answer,
    // and it is read in the same poll that finds the decision.
    let mut none = frame(3, 3);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    frames
        .send(Ok(none))
        .await
        .expect("the stream's side is open");
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    let first = next().await;
    assert_eq!(first.request_id, [1]);
    assert!(bed.workers.contains(&picked(&first)), "{first:?}");
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice()),
        (Reason::BudgetGoneOnArrival, &[3][..])
    );
}

/// A stream of the gateway `NAME` that a case polls by hand, with the
/// decisions of its requests 1 and 2 waiting in its queue. One poll
/// hands both to the bed's one decider, held at its first read. Let
/// go, it decides both under the open fence of term 1 and answers a
/// request of the case's own behind them: both wait in the queue by
/// then. The inbound side comes back with the stream, and the case
/// keeps it open.
async fn two_queued(
    bed: &Bed,
    at_read: std_mpsc::Receiver<()>,
    release: &std_mpsc::SyncSender<()>,
) -> (Frames, ByHand) {
    two_queued_of(bed, at_read, release, |id| frame(id, 1)).await
}

/// [`two_queued`], with the frame of each of the two requests made by
/// `made` from its id.
async fn two_queued_of(
    bed: &Bed,
    at_read: std_mpsc::Receiver<()>,
    release: &std_mpsc::SyncSender<()>,
    made: impl Fn(u8) -> proto::DecideRequest,
) -> (Frames, ByHand) {
    let gateway = told(NAME);
    let (frames, inbound) = mpsc::channel(4);
    let mut stream = match serve(
        Arc::clone(&bed.shared),
        &gateway,
        ReceiverStream::new(inbound),
    ) {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    for id in [1, 2] {
        frames
            .send(Ok(made(id)))
            .await
            .expect("the stream's side is open");
    }
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(frame(3, 3)).expect("a frame the record holds"),
        gateway: gateway.gateway(),
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let other = timeout(PATIENCE, answers.recv()).await;
    assert!(matches!(other, Ok(Some(_))), "{other:?}");
    (frames, stream)
}

/// A decision waits in its stream's queue for as long as its gateway
/// reads nothing, so the fence is read where one is sent, and the term
/// it must show is the decision's own. One made inside the renew
/// deadline and sent past it leaves as `Busy` for the leader that is
/// elsewhere, and so does one sent once the replica leads under the
/// next term. Each is counted at that reason.
#[tokio::test]
async fn a_decision_leaves_as_busy_once_the_fence_no_longer_shows_its_term() {
    let (step, at_read, release) = hold();
    let mut bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    // The clock passes the renew deadline before the stream is polled
    // again: the fence shows no term.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let first = next().await;
    assert_eq!(
        (busy(&first), first.request_id.as_slice(), first.term),
        (Reason::NotLeader, &[1][..], 1)
    );
    // The replica gives its lease up and takes it again under term 2:
    // the fence shows a term, and not the second decision's.
    assert!(bed.elector.release().expect("the release"));
    bed.takes(2);
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::NotLeader, &[2][..], 2)
    );
    assert_eq!(bed.busied(Reason::NotLeader), 2);
}

/// A decision its stream stops for the fence keeps no lease. A lease
/// stands on file while its decision waits in the queue, its engine
/// told of the issue, and a decision that leaves keeps its own. The
/// stream that stops one hands its lease's release where it would send
/// it. With no decider at work the lease is off the file at that send,
/// the engine that issued it told once, as of a lease whose answer
/// never left.
#[tokio::test]
async fn a_decision_stopped_for_the_fence_gives_its_lease_up_at_the_send() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let store: &MemoryStore = bed.store.as_ref();
    // Two leases of the stream's decisions and the case's own.
    assert_eq!(store.live(gateway), 3);
    assert_eq!(*heard.lock(), [(id(1), None), (id(2), None), (id(3), None)]);
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    // The first leaves under the open fence, its lease under its term,
    // and the lease stands.
    let first = next().await;
    let lease = lease_of(&first);
    assert_eq!((first.term, lease.term, lease.id), (1, 1, id(1)));
    assert_eq!(store.live(gateway), 3);
    // The clock passes the renew deadline before the second is sent:
    // the fence shows no term.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::NotLeader, &[2][..], 1)
    );
    // The lease's release was handed at the send: its file's decider
    // applies it as it leaves its work, or this read does.
    settled(|| store.get(gateway, LeaseId(id(2))).is_none()).await;
    assert_eq!(store.live(gateway), 2);
    let abandoned = (id(2), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned]);
}

/// The word is for a request whose stream ended (the contract's field).
/// Said while the earlier answer waits in an open stream's queue, it
/// ends the lease all the same, and nothing holds that answer back: it
/// leaves with the ended lease, which no dispatch can name. The send's
/// fence reads the term and the span alone, and no read there could
/// call back an answer that left before the repeat was read.
#[tokio::test]
async fn an_answer_queued_before_its_request_is_asked_again_leaves_with_the_ended_lease() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 3);
    // Request 1 again, as on a second stream of its gateway, while the
    // answer to its first ask waits in the open stream's queue.
    let mut repeat = frame(1, 1);
    repeat.again = true;
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(repeat).expect("a frame the record holds"),
        gateway,
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let anew = timeout(PATIENCE, answers.recv()).await;
    let leased = matches!(anew, Ok(Some(Decided::Decision { lease: Some(_), .. })));
    assert!(leased, "{anew:?}");
    // The word ended the first ask's lease, its engine told ahead of
    // the repeat's own lease: one lease of the request is on file.
    let ended = (id(1), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [ended, (id(4), None)]);
    assert!(store.get(gateway, LeaseId(id(1))).is_none());
    assert_eq!(store.live(gateway), 3);
    // The queued answer leaves all the same, with the ended lease.
    let first = match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    let lease = lease_of(&first);
    assert_eq!((first.request_id.as_slice(), lease.id), (&[1][..], id(1)));
    assert!(store.get(gateway, LeaseId(id(1))).is_none());
    assert_eq!(store.live(gateway), 3);
}

/// A stream that ends gives up the lease of each decision still in
/// its queue: no gateway will read one. Both leave the file at the
/// stream's drop, and the engine that issued them is told once of
/// each, as of a lease whose answer never left. A lease that another
/// stream's decision holds stands.
#[tokio::test]
async fn a_stream_that_ends_gives_up_the_leases_of_the_decisions_in_its_queue() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let store: &MemoryStore = bed.store.as_ref();
    // Two leases of the stream's decisions and the case's own.
    assert_eq!(store.live(gateway), 3);
    drop(stream);
    // Their releases were handed at the drop: the file's decider
    // applies them as it leaves its work, or this read does.
    settled(|| store.live(gateway) == 1).await;
    let abandoned = |count| (id(count), Some(ReleaseReason::Abandoned));
    assert_eq!(heard.lock()[3..], [abandoned(1), abandoned(2)]);
    assert!(store.get(gateway, LeaseId(id(3))).is_some());
    // Both answers are counted as dropped for a stream that is gone.
    assert_eq!(bed.counts().dropped_gone.load(Ordering::Relaxed), 2);
}

/// A request asked again behind its stream's end finds the lease of
/// its queued answer given up already. The stream's word is applied
/// ahead of the search: the engine hears of that lease once, the
/// repeat ends none, and one lease stands for the request.
#[tokio::test]
async fn a_request_asked_again_behind_its_streams_end_finds_no_lease_to_end() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    drop(stream);
    let mut repeat = frame(1, 1);
    repeat.again = true;
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(repeat).expect("a frame the record holds"),
        gateway,
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let anew = timeout(PATIENCE, answers.recv()).await;
    assert!(matches!(anew, Ok(Some(_))), "{anew:?}");
    let abandoned = |count| (id(count), Some(ReleaseReason::Abandoned));
    let told = [abandoned(1), abandoned(2), (id(4), None)];
    assert_eq!(heard.lock()[3..], told);
    // The repeat found no lease that waits: `none` is counted, not `ended`.
    let again = bed.counts().again.each_ref();
    assert_eq!(again.map(|count| count.load(Ordering::Relaxed)), [1, 0]);
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(gateway), 2);
}

/// A stream's end gives its hand back, as a session's end does. With
/// more than one decider a file that holds a lease keeps its decider's
/// watch, and a hand leaves its frame there for that decider's next
/// look. The stream's last look applies it in place: the engine has
/// heard of both leases by the time the stream is gone.
#[tokio::test]
async fn a_stream_that_ends_at_a_watched_file_applies_its_releases_as_it_leaves() {
    let (step, at_read, release) = hold();
    let bed = bed_with((2, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, stream) = two_queued(&bed, at_read, &release).await;
    // Three leases stand on the decider's file, so it keeps its watch
    // there. The watch can start ahead of the case's own request: the
    // case goes on once the decider has left that work too.
    let store = Arc::clone(&bed.store);
    settled(|| store.watches() == 1 && store.working() == 0).await;
    let issued: Vec<u64> = heard.lock().iter().map(|&(id, _)| id).collect();
    assert_eq!(issued.len(), 3);
    drop(stream);
    let abandoned = Some(ReleaseReason::Abandoned);
    let told = [(issued[0], abandoned), (issued[1], abandoned)];
    assert_eq!(heard.lock()[3..], told);
}

/// A lease tells what its dispatch span has left where its stream
/// sends it, and under a millisecond is none to hand over. A decision
/// sent with a millisecond of the span left leaves with its lease,
/// which tells that millisecond. One sent a microsecond later leaves
/// as the `Busy` a late decision is told, its lease given up as a late
/// decision's. The count of decisions that ended while they were made
/// stands: this one was made in time.
#[tokio::test]
async fn a_decision_sent_past_its_leases_span_leaves_as_busy_and_gives_the_lease_up() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    let later = bed.store.apply(hearing(&heard, 2));
    later.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = two_queued(&bed, at_read, &release).await;
    let gateway = told(NAME).gateway();
    let id = |count: u64| 1 << 32 | count;
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    bed.at(DISPATCH_TTL - MS);
    let first = next().await;
    let lease = lease_of(&first);
    assert_eq!((lease.id, lease.dispatch_ttl_ms), (id(1), 1));
    bed.at(DISPATCH_TTL - MS + Duration::from_micros(1));
    let second = next().await;
    assert_eq!(
        (busy(&second), second.request_id.as_slice(), second.term),
        (Reason::BudgetGoneOnArrival, &[2][..], 1)
    );
    let store: &MemoryStore = bed.store.as_ref();
    // The lease's release was handed at the send: its file's decider
    // applies it as it leaves its work, or this read does.
    settled(|| store.get(gateway, LeaseId(id(2))).is_none()).await;
    assert_eq!(store.live(gateway), 2);
    let late = (id(2), Some(ReleaseReason::LateDecision));
    assert_eq!(heard.lock()[3..], [late]);
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), 1);
    assert_eq!(bed.counts().outlasted.load(Ordering::Relaxed), 0);
}

/// A decision sent with under a millisecond of its lease's dispatch span
/// left gives its key's claim back with the lease: that is no span to
/// hand over. Under a sessions rule the decisions of two new keys each
/// claimed a worker. The one sent with a millisecond left keeps its claim
/// for its dispatch. The one sent a microsecond later leaves as `Busy`.
/// Its stream hands its release to its file at the send, and its key
/// holds no pin once that release is applied.
#[tokio::test]
async fn a_decision_sent_with_under_a_millisecond_of_its_span_takes_its_keys_claim_back() {
    use crate::engine::sticky_sessions::SessionVerdict;
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let ruled = bed.store.apply(preset("manual", 2));
    ruled.expect("a later generation");
    let _seat = bed.welcomed(NAME, 1);
    let keyed = |id: u8| {
        let mut frame = frame(id, 1);
        let facts = frame.facts.as_mut();
        facts.expect("the case's frame has facts").session_key = Some(proto::Identity {
            form: Some(Form::Hash(u64::from(id))),
        });
        frame
    };
    let (_frames, mut stream) = two_queued_of(&bed, at_read, &release, keyed).await;
    let gateway = told(NAME).gateway();
    let store: &MemoryStore = bed.store.as_ref();
    // Both decisions wait in the queue: each lease is on file, and each
    // key holds its decision's claim.
    let filed = |count: u64| {
        let filed = store.get(gateway, LeaseId(1 << 32 | count));
        filed.expect("the lease is on file").lease
    };
    let (first, second) = (filed(1), filed(2));
    let pins = |session| pins_of(&bed.store, session);
    let claim = |verdict: SessionVerdict| {
        let SessionVerdict::Claimed(worker) = verdict else {
            panic!("a new key's decision claims its worker: {verdict:?}");
        };
        Some([worker, WorkerId(0)])
    };
    let claims = (claim(first.session_verdict), claim(second.session_verdict));
    assert_eq!((pins(first.session), pins(second.session)), claims);
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    bed.at(DISPATCH_TTL - MS);
    assert_eq!(lease_of(&next().await).id, first.id.0);
    bed.at(DISPATCH_TTL - MS + Duration::from_micros(1));
    assert_eq!(busy(&next().await), Reason::BudgetGoneOnArrival);
    // The lease's release was handed at the send: its file's decider
    // applies it as it leaves its work, or this read does.
    settled(|| store.get(gateway, second.id).is_none()).await;
    assert_eq!(pins(first.session), claims.0, "a millisecond left");
    assert_eq!(pins(second.session), Some([WorkerId(0); 2]), "given up");
}

/// The controller stops for a deciding thread that ended. Until it has,
/// a request for that thread's models is the gateway's to decide: told
/// at once with no reason, counted by its cause, on a stream that
/// stands.
#[tokio::test]
async fn a_request_whose_deciders_thread_ended_is_answered_busy_with_no_reason_and_counted() {
    let bed = bed_over(gone, 1, None, []).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    for id in 1..=HALF {
        stream.send(frame(nth(id), 1)).await;
        let answer = stream.answer().await;
        assert_eq!(
            (busy(&answer), answer.request_id.as_slice(), answer.term),
            (Reason::Unspecified, &[nth(id)][..], 1)
        );
    }
    // Each spent a credit, and the half window's Credit frame follows.
    assert_eq!(granted(&stream.answer().await), HALF);
    assert_eq!(bed.counts().gone.load(Ordering::Relaxed), u64::from(HALF));
    assert_eq!(bed.busied(Reason::Unspecified), u64::from(HALF));
}

#[tokio::test]
async fn a_gateway_holds_its_cap_of_streams_and_a_stream_that_is_gone_gives_its_place_back() {
    let bed = bed_with((2, 8), Some(2), []).await;
    let _seat = bed.welcomed(NAME, 1);
    let _other = bed.welcomed(OTHER, 1);
    let first = bed.opened(NAME).await;
    let mut second = bed.opened(NAME).await;
    let past_the_cap = (
        Code::ResourceExhausted,
        "the gateway holds its cap of 2 decide streams on this controller".to_owned(),
    );
    assert_eq!(bed.refused(NAME).await, past_the_cap);
    // The cap is each gateway's own.
    let mut theirs = bed.opened(OTHER).await;
    // The controller gives the place back when it sees the stream gone:
    // within two seconds here, and every try before is refused the same.
    drop(first);
    let mut again = None;
    for _try in 0..400 {
        match bed.open(NAME).await {
            Ok(stream) => {
                again = Some(stream);
                break;
            }
            Err(status) => assert_eq!(status.code(), Code::ResourceExhausted),
        }
        sleep(Duration::from_millis(5)).await;
    }
    let mut again = again.expect("the place of the stream that is gone");
    assert_eq!(bed.refused(NAME).await, past_the_cap);
    bed.decides(&mut second, 1, 1).await;
    bed.decides(&mut theirs, 2, 1).await;
    bed.decides(&mut again, 3, 1).await;
}

/// A gateway's last stream gives its place back too: its row leaves the
/// table of open streams, and the next stream takes the place.
#[tokio::test]
async fn a_gateways_last_stream_gives_its_place_back_and_its_row_leaves_the_table() {
    let bed = bed_with((2, 8), Some(1), []).await;
    let _seat = bed.welcomed(NAME, 1);
    let first = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open.lock().len(), 1);
    // The controller sees the stream gone within two seconds here, and
    // every try before is refused for the cap.
    drop(first);
    let mut again = None;
    for _try in 0..400 {
        match bed.open(NAME).await {
            Ok(stream) => {
                again = Some(stream);
                break;
            }
            Err(status) => assert_eq!(status.code(), Code::ResourceExhausted),
        }
        sleep(Duration::from_millis(5)).await;
    }
    drop(again.expect("the place of the gateway's one stream"));
    let mut rows = usize::MAX;
    for _try in 0..400 {
        rows = bed.shared.streams.open.lock().len();
        if rows == 0 {
            break;
        }
        sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rows, 0, "a gateway with no stream open keeps no row");
}

/// A request told its budget is gone spent a credit and gets it back: a
/// stream of such requests is never told it has no credit.
#[tokio::test]
async fn a_request_told_its_budget_is_gone_gets_its_credit_back() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    let mut back = 0;
    for count in 1..=3 * HALF {
        let mut frame = frame(nth(count), 1);
        frame
            .facts
            .as_mut()
            .expect("the case's frame has facts")
            .budget_micros = 0;
        stream.send(frame).await;
        let answer = loop {
            let answer = stream.answer().await;
            match &answer.answer {
                Some(Answer::Credit(credit)) => back += credit.window,
                _ => break answer,
            }
        };
        assert_eq!(
            busy(&answer),
            Reason::BudgetGoneOnArrival,
            "request {count}"
        );
    }
    // Half a window came back after each half but the last, whose grant
    // follows the last answer.
    assert_eq!(back, WINDOW);
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), u64::from(3 * HALF));
}

/// A stream placed under one term asks the table again at its first
/// request under the next: where an open is refused there, that request
/// ends the stream in the open's words.
#[tokio::test]
async fn a_placed_stream_asks_the_table_again_at_its_first_request_under_the_next_term() {
    let mut bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let mut open = bed.opened(NAME).await;
    bed.decides(&mut open, 1, 1).await;
    seat.end(bed.now());
    // The replica gives its lease up and takes it again under term 2.
    // The gone gateway's period starts again at the table's first read
    // under that term, a pass of the sweep here, which lets nobody go.
    assert!(bed.elector.release().expect("the release"));
    bed.at(GRACE_PERIOD + Duration::from_secs(1));
    bed.takes(2);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 0);
    // That period passes too, with no sweep and no Hello: an open is
    // refused, and the placed stream's first request under term 2 asks
    // the table as that open did.
    bed.at(GRACE_PERIOD * 2 + Duration::from_secs(2));
    let refused = bed.refused(NAME).await;
    assert_eq!(refused.0, Code::FailedPrecondition);
    open.send(frame(2, 2)).await;
    assert_eq!(open.status().await, refused);
}

#[tokio::test]
async fn a_request_out_of_its_range_ends_the_stream_by_its_fields_name_and_a_prompt_as_text_does_not(
) {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    let mut odd = frame(1, 1);
    odd.facts
        .as_mut()
        .expect("the case's frame has facts")
        .phase = 99;
    stream.send(odd).await;
    assert_eq!(
        stream.status().await,
        (
            Code::InvalidArgument,
            "facts.phase is out of its range in this protocol version".to_owned()
        )
    );
    // A prompt as text is no field out of its range: the build has no
    // decision for it yet, its request is answered Busy with no reason,
    // and the stream stands.
    let mut stream = bed.opened(NAME).await;
    let mut text = frame(2, 2);
    text.facts
        .as_mut()
        .expect("the case's frame has facts")
        .prompt_text = b"a prompt".to_vec();
    stream.send(text).await;
    let answer = stream.answer().await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice()),
        (Reason::Unspecified, &[2][..])
    );
    bed.decides(&mut stream, 3, 1).await;
}

/// A ticket out of its range ends the stream by the field's name, as any
/// field of a frame does. No ticket has the number 0, and a frame that
/// asks a lease's decode side holds none.
#[tokio::test]
async fn a_ticket_out_of_its_range_ends_the_stream_by_its_fields_name() {
    for (ticket, decode_of) in [(0, None), (FIRST, Some(1 << 32 | 9))] {
        let bed = bed().await;
        let _seat = bed.welcomed(NAME, 1);
        let mut stream = bed.opened(NAME).await;
        let mut odd = frame(1, 1);
        (odd.ticket, odd.decode_of) = (Some(ticket), decode_of);
        stream.send(odd).await;
        let refused = "ticket is out of its range in this protocol version";
        assert_eq!(
            stream.status().await,
            (Code::InvalidArgument, refused.to_owned()),
            "{ticket} beside {decode_of:?}"
        );
    }
}

/// An encode request crosses the stream whole. A frame of the encode
/// phase that carries its items is answered its pair's pick, a lease a
/// side of the pair and each item's encoder beside them, as the wire
/// carries the three. A frame of another phase that carries items is out
/// of the field's range: it ends the stream by the field's name, and is
/// never decided without its items.
#[tokio::test]
async fn an_encode_requests_frame_is_answered_its_items_encoders_on_the_stream() {
    let bed = bed().await;
    let store = &bed.store;
    let later = encode_plan_in(&StageRegistry::builtin(), 2, ["random"; 3]);
    store.apply(later).expect("a later generation");
    let objects = &bed.shared.objects;
    let member = |name: &str, role| member_of(store, objects, ENCODED, name, role, PUSHING);
    let p = member("ep0", Role::Prefill);
    let d = member("ed0", Role::Decode);
    let e = member("ee0", Role::Encode);
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream
        .send(frame_of(ENCODED, 1, 2, WireModes::NONE, None))
        .await;
    let answer = stream.answer().await;
    assert_eq!((answer.request_id.as_slice(), answer.term), (&[1][..], 1));
    let Some(Answer::Decision(decision)) = &answer.answer else {
        panic!("a decision: {answer:?}");
    };
    let Some(Outcome::Pick(pick)) = &decision.outcome else {
        panic!("a pick: {answer:?}");
    };
    let decode = |target: &proto::Target| target.pair.as_ref().map(|pair| pair.decode_id);
    let named: Vec<_> = pick.targets.iter().map(|at| (at.id, decode(at))).collect();
    assert_eq!(named, [(p.0, Some(d.0))]);
    assert_eq!(
        decision.leases.len(),
        2,
        "a lease a side, none for an encoder"
    );
    let placed = answer.encode.as_ref().expect("where the items go");
    let encoders: Vec<u64> = placed.encoders.iter().map(|encoder| encoder.id).collect();
    assert_eq!((encoders, placed.one), (vec![e.0, e.0], false));

    let mut odd = frame_of(ENCODED, 2, 1, WireModes::NONE, None);
    odd.facts
        .as_mut()
        .expect("the case's frame has facts")
        .phase = proto::Phase::Prefill.into();
    stream.send(odd).await;
    assert_eq!(
        stream.status().await,
        (
            Code::InvalidArgument,
            "encode is out of its range in this protocol version".to_owned()
        )
    );
}

/// An answer carries its request's id back, and the id is its request's
/// key: the contract holds it to 1 to 256 bytes. One at the bound is
/// answered like any other; one byte more, and an empty one, end the
/// stream by the field's name. A frame is checked before the reader says
/// anything of its own: a stream with no credit left is refused the same
/// way, and no Busy carries the long id back.
#[tokio::test]
async fn a_request_id_out_of_its_range_ends_the_stream_and_no_answer_carries_it() {
    let refused = (
        Code::InvalidArgument,
        "request_id is out of its range in this protocol version".to_owned(),
    );
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // The range by its numbers, never by the constant: 256 bytes are
    // carried back and 257 end the stream.
    let mut longest = frame(1, 1);
    longest.request_id = vec![7; 256];
    stream.send(longest).await;
    let answer = stream.answer().await;
    assert_eq!(answer.request_id, vec![7; 256]);
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    let mut past = frame(2, 2);
    past.request_id = vec![7; 257];
    stream.send(past.clone()).await;
    assert_eq!(stream.status().await, refused);
    let mut stream = bed.opened(NAME).await;
    let mut keyless = frame(3, 3);
    keyless.request_id = Vec::new();
    stream.send(keyless).await;
    assert_eq!(stream.status().await, refused);
    // No credit left: one decider held at its first read of the clock,
    // a window in flight behind it, then the long id.
    let (step, at_read, release) = hold();
    let bed = bed_with((1, WINDOW as usize), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    for count in 0..WINDOW {
        stream.send(frame(nth(count), 1)).await;
    }
    held(at_read).await;
    stream.send(past).await;
    assert_eq!(stream.status().await, refused);
    assert_eq!(bed.busied(Reason::NoCredit), 0);
    release.send(()).expect("the decider waits for the case");
}

/// A `DecideRequest` is at most [`MAX_FRAME`] bytes as received: one at
/// the bound is decided, and one byte more ends the stream before it
/// is read, by the transport's limit on this call. A window and a
/// decider's queue hold frames by the place, so this is what bounds
/// their bytes.
#[tokio::test]
async fn a_frame_past_the_calls_bound_ends_the_stream_and_one_at_the_bound_is_decided() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // The bound by its numbers, never by the constant: 65,536 bytes
    // are decided and one byte more ends the stream.
    stream.send(sized(1, 65_536)).await;
    let answer = stream.answer().await;
    assert_eq!(answer.request_id, [1]);
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    stream.send(sized(2, 65_537)).await;
    let (code, message) = stream.status().await;
    assert_eq!(code, Code::ResourceExhausted, "{message}");
    assert!(
        message.starts_with("a DecideRequest is over the transport's limit: ")
            && message.contains("65537")
            && message.contains("65536"),
        "{message}"
    );
}

/// The bound is the frame's as received. A frame padded with a field
/// this build does not know reads to a few bytes, and is held to the
/// bound all the same: at it the frame is answered, and one byte more
/// ends the stream.
#[tokio::test]
async fn a_frame_padded_with_a_field_this_build_does_not_know_is_held_to_the_bound() {
    /// A `DecideRequest`'s id, and a field no `DecideRequest` names.
    #[derive(Clone, PartialEq, prost::Message)]
    struct Padded {
        #[prost(bytes = "vec", tag = "1")]
        request_id: Vec<u8>,
        #[prost(bytes = "vec", tag = "1000")]
        pad: Vec<u8>,
    }
    // Three bytes of the id, two of the pad's tag, three of its length.
    let padded = |id: u8, size: usize| {
        let frame = Padded {
            request_id: vec![id],
            pad: vec![0; size - 8],
        };
        assert_eq!(prost::Message::encoded_len(&frame), size);
        frame
    };
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = match bed.open_with::<Padded>(NAME).await {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    // A frame that states no budget has none: answered at the stream.
    stream.send(padded(1, 65_536)).await;
    let answer = stream.answer().await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice()),
        (Reason::BudgetGoneOnArrival, &[1][..])
    );
    stream.send(padded(2, 65_537)).await;
    let (code, message) = stream.status().await;
    assert_eq!(code, Code::ResourceExhausted, "{message}");
    assert!(
        message.starts_with("a DecideRequest is over the transport's limit: ")
            && message.contains("65537"),
        "{message}"
    );
}

/// A frame's headers are as many as a view names at most, 256: an empty
/// header is two bytes as encoded and a record of its own as read, so
/// their count is what bounds them in a place. 256 are decided, and one
/// more ends the stream by the list's path.
#[tokio::test]
async fn a_frame_of_more_headers_than_a_view_names_ends_the_stream() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    let headers = |id, count: usize| {
        let mut frame = frame(id, 1);
        frame
            .facts
            .as_mut()
            .expect("the case's frame has facts")
            .headers = vec![proto::Header::default(); count];
        frame
    };
    stream.send(headers(1, 256)).await;
    let answer = stream.answer().await;
    assert_eq!(answer.request_id, [1]);
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    stream.send(headers(2, 257)).await;
    assert_eq!(
        stream.status().await,
        (
            Code::InvalidArgument,
            "facts.headers is out of its range in this protocol version".to_owned()
        )
    );
}

/// What a window of the largest frames holds resident: one decider held
/// at its first read of the clock, the window behind it, and one frame
/// more, whose `Busy` for no credit says the window was read. A
/// measurement for the Numbers table, run by name with `--ignored`: it
/// prints, and asserts only that the window is decided once the decider
/// goes on.
#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn rss_with_a_window_of_the_largest_frames_behind_a_held_decider() {
    use std::io::Write as _;

    /// `VmRSS` of this process, in KiB; `0` where `/proc` has no answer.
    fn vm_rss_kib() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| {
                status.lines().find_map(|line| {
                    line.strip_prefix("VmRSS:")
                        .and_then(|rest| rest.trim().split(' ').next())
                        .and_then(|kib| kib.parse().ok())
                })
            })
            .unwrap_or(0)
    }

    let (step, at_read, release) = hold();
    let bed = bed_with((1, WINDOW as usize), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    let before = vm_rss_kib();
    for count in 0..WINDOW {
        stream.send(sized(nth(count), MAX_FRAME)).await;
    }
    held(at_read).await;
    stream.send(frame(nth(WINDOW), 1)).await;
    assert_eq!(busy(&stream.answer().await), Reason::NoCredit);
    let with_window = vm_rss_kib();
    let mut out = std::io::stdout();
    writeln!(out, "RSS_BEFORE_KIB {before}").expect("stdout");
    writeln!(out, "RSS_WINDOW_HELD_KIB {with_window}").expect("stdout");
    release.send(()).expect("the decider waits for the case");
    let mut decided = 0;
    while decided < WINDOW {
        let answer = stream.answer().await;
        if !answer.request_id.is_empty() {
            assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
            decided += 1;
        }
    }
}

/// A frame the stream cannot read ends it with a status: one over the
/// transport's limit, and one no request decodes from.
#[tokio::test]
async fn a_frame_a_decide_stream_cannot_read_ends_it_with_a_status() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    // Five MiB: far over the call's bound, refused at its length as a
    // frame one byte over is.
    let mut stream = bed.opened(NAME).await;
    let model = "m".repeat(5 * 1024 * 1024);
    stream.send(frame_for(&model, 1, 1)).await;
    let (code, message) = stream.status().await;
    assert_eq!(code, Code::ResourceExhausted, "{message}");
    assert!(
        message.starts_with("a DecideRequest is over the transport's limit: ")
            && message.contains("65536"),
        "{message}"
    );
    // No `RequestFacts` decodes from this byte: the transport's own
    // status, which is INTERNAL for a message its codec could not
    // decode.
    let mut stream = match bed.open_with::<Odd>(NAME).await {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    stream
        .send(Odd {
            facts: "\u{f}".to_owned(),
        })
        .await;
    let (code, message) = stream.status().await;
    assert_eq!(code, Code::Internal, "{message}");
    assert!(!message.is_empty());
}

#[tokio::test]
async fn a_stream_ends_cleanly_once_its_gateway_closed_its_side_and_every_request_is_answered() {
    // One decider, held at its first read.
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    for id in 1..=3 {
        stream.send(frame(id, 1)).await;
    }
    held(at_read).await;
    // The close reaches the controller while the decider is held. No
    // line below waits on it: the pause only lets an end that came
    // ahead of the answers show.
    stream.close();
    sleep(Duration::from_millis(50)).await;
    release.send(()).expect("the decider waits for the case");
    for id in 1..=3 {
        let answer = stream.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    }
    assert!(matches!(stream.next().await, Ok(None)));
}

#[tokio::test]
async fn a_stream_decides_for_the_gateway_its_principal_names() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let _other = bed.welcomed(OTHER, 1);
    let vetoed = bed.workers[0];
    let until = bed.now() + Duration::from_secs(60);
    bed.store
        .gateway_veto(told(NAME).gateway(), vetoed, Some(until));
    let mut own = bed.opened(NAME).await;
    let mut theirs = bed.opened(OTHER).await;
    let mut picks = Vec::new();
    for (id, seed) in (1..=48).zip(1..) {
        own.send(frame(id, seed)).await;
        assert_ne!(picked(&own.answer().await), vetoed, "seed {seed}");
        theirs.send(frame(id, seed)).await;
        picks.push(picked(&theirs.answer().await));
    }
    // The veto is the stating gateway's alone.
    assert!(picks.contains(&vetoed), "{picks:?}");
}

/// A stream reads off its gateway's row whether the gateway takes tickets.
/// The case's document holds requests. Each request here finds no room,
/// and says that its host holds requests. It is shed under the
/// admission's name while the session's `Hello` has said no version, and
/// over a session that speaks an older one.
///
/// Over a session that speaks the first version that takes tickets, it is
/// answered a queue ticket under the leader's term. Each frame reads the
/// row's word. So a session that replaces another under the same term is
/// read by the same stream's next frame: one that speaks an older
/// version, and then one that takes tickets again.
#[tokio::test]
async fn a_stream_reads_whether_its_gateway_takes_tickets_off_its_sessions_version() {
    let bed = bed().await;
    bed.store
        .apply(holding_requests(2))
        .expect("above the bed's generation");
    let held = |id: u8| {
        let mut frame = frame(id, u64::from(id));
        frame.facts.as_mut().expect("the frame's facts").priority = -100;
        frame.holds_requests = true;
        frame
    };
    let shed_by = |answer: &proto::DecideAnswer| match outcome(answer) {
        Outcome::Shed(shed) => shed.emptied_by.clone(),
        other => panic!("a shed: {other:?}"),
    };
    let seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // One send a worker: the fleet's three singles take three requests.
    for id in 1..=3 {
        stream.send(held(id)).await;
        let answer = stream.answer().await;
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    }
    stream.send(held(4)).await;
    assert_eq!(shed_by(&stream.answer().await), "admission", "no word yet");

    seat.said(TAKES_TICKETS, "");
    stream.send(held(5)).await;
    let answer = stream.answer().await;
    let Outcome::Queue(queue) = outcome(&answer) else {
        panic!("a ticket over a session that takes one: {answer:?}");
    };
    assert_eq!(queue.ticket, 1 << LeaseId::MINTED_UNDER | 1, "term 1");

    // A session that replaces that one under the same term is read by
    // the same stream's next frame: no word yet, then an older version.
    let replaced = bed.welcomed(NAME, 1);
    stream.send(held(6)).await;
    assert_eq!(shed_by(&stream.answer().await), "admission", "replaced");
    replaced.said(TAKES_TICKETS - 1, "");
    stream.send(held(7)).await;
    assert_eq!(shed_by(&stream.answer().await), "admission", "an older one");
    // The session that replaces it in turn takes tickets, and the stream
    // is answered one again.
    let again = bed.welcomed(NAME, 1);
    again.said(TAKES_TICKETS, "");
    stream.send(held(8)).await;
    let answer = stream.answer().await;
    let ticketed = matches!(outcome(&answer), Outcome::Queue(_));
    assert!(ticketed, "a ticket again: {answer:?}");

    let other = bed.welcomed(OTHER, 1);
    other.said(TAKES_TICKETS - 1, "");
    let mut older = bed.opened(OTHER).await;
    older.send(held(9)).await;
    assert_eq!(shed_by(&older.answer().await), "admission", "an older one");
}

/// The first ticket the bed's file mints under term 1.
const FIRST: u64 = 1 << LeaseId::MINTED_UNDER | 1;

/// The bed's document from here on: every band under zero is held, under
/// one line whose whole limit is under a request's part. The first
/// request of such a band takes the idle line whole ([`filled`]), and
/// each one behind it takes a ticket.
fn holds_every_request(bed: &Bed) {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 2;
    let lines = serde_json::json!([{ "used": { "sent.requests": 8 }, "capacity": 1 }]);
    let spec = holding_with(document, lines, StageRegistry::builtin());
    bed.store.apply(spec).expect("above the bed's generation");
}

/// The frame of request `id` in a held band, which states `ticket`.
fn held_frame(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame(id, u64::from(id));
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// One request of a held band takes the bed's idle line whole, through
/// the bed's decider, which reads the clock twice for it. The lease its
/// pick is filed keeps the booking for the case.
async fn filled(bed: &Bed) {
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(held_frame(9, None)).expect("a frame the record holds"),
        gateway: told(NAME).gateway(),
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    let filler = timeout(PATIENCE, answers.recv()).await;
    let leased = matches!(filler, Ok(Some(Decided::Decision { lease: Some(_), .. })));
    assert!(leased, "the idle line's room: {filler:?}");
}

/// The ticket request `id` is answered where the bed's decider is asked
/// with `ticket`: a case reads the file of tickets by it. A ticket on file
/// is answered again, and any other request takes the file's next number.
async fn asked_with(bed: &Bed, id: u8, ticket: u64) -> u64 {
    let (sender, mut answers) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(held_frame(id, Some(ticket))).expect("a frame the record holds"),
        gateway: told(NAME).gateway(),
        received: bed.now(),
        answers: sender,
    };
    assert!(bed.shared.deciders.submit(job).is_none());
    match timeout(PATIENCE, answers.recv()).await {
        Ok(Some(decided)) => match outcome(&decided.frame()) {
            Outcome::Queue(queue) => queue.ticket,
            other => panic!("a queue answer: {other:?}"),
        },
        other => panic!("a queue answer: {other:?}"),
    }
}

/// A held frame's answer that its stream stops for the fence leaves as
/// `Busy`, which names no number. The ticket it minted is given up at
/// that send, as a lease is. The answer that left before it told its
/// gateway a ticket, and that one stands.
#[tokio::test]
async fn a_held_answer_stopped_for_the_fence_gives_its_ticket_up_at_the_send() {
    let (step, at_read, release) = hold();
    // The filler's two reads of the clock, then the hold.
    let filler = [Duration::ZERO, Duration::ZERO].map(Step::At);
    let bed = bed_with((1, 8), None, filler.into_iter().chain([step])).await;
    holds_every_request(&bed);
    let seat = bed.welcomed(NAME, 1);
    seat.said(TAKES_TICKETS, "");
    filled(&bed).await;
    let made = |id| held_frame(id, None);
    let (_frames, mut stream) = two_queued_of(&bed, at_read, &release, made).await;
    let mut next = async || match timeout(PATIENCE, stream.next()).await {
        Ok(Some(Ok(answer))) => answer,
        other => panic!("an answer within the case's patience: {other:?}"),
    };
    // The first leaves under the open fence, with its ticket.
    let first = next().await;
    let Outcome::Queue(queue) = outcome(&first) else {
        panic!("a ticket: {first:?}");
    };
    assert_eq!(queue.ticket, FIRST);
    // The clock passes the renew deadline before the second is sent.
    bed.at(PATIENT.renew_deadline + Duration::from_secs(1));
    let second = next().await;
    assert_eq!(busy(&second), Reason::NotLeader);
    // The clock is set back, and each ticket is asked of the file.
    bed.at(Duration::ZERO);
    assert_eq!(asked_with(&bed, 1, FIRST).await, FIRST, "a heard ticket");
    let anew = asked_with(&bed, 2, FIRST + 1).await;
    assert_eq!(anew, FIRST + 2, "the unheard ticket was given up");
}

/// A stream that ends gives up the ticket of each queue answer still in
/// its queue, as it gives up a lease: no gateway will read the number.
/// Asked with it, each request is a new arrival.
#[tokio::test]
async fn a_stream_that_ends_gives_up_the_tickets_of_the_answers_in_its_queue() {
    let (step, at_read, release) = hold();
    // The filler's two reads of the clock, then the hold.
    let filler = [Duration::ZERO, Duration::ZERO].map(Step::At);
    let bed = bed_with((1, 8), None, filler.into_iter().chain([step])).await;
    holds_every_request(&bed);
    let seat = bed.welcomed(NAME, 1);
    seat.said(TAKES_TICKETS, "");
    filled(&bed).await;
    let made = |id| held_frame(id, None);
    let (_frames, stream) = two_queued_of(&bed, at_read, &release, made).await;
    drop(stream);
    assert_eq!(asked_with(&bed, 1, FIRST).await, FIRST + 2);
    assert_eq!(asked_with(&bed, 2, FIRST + 1).await, FIRST + 3);
}
