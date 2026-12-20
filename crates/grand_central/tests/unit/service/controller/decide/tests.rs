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
                Clock, DecideCounter, DecisionSlots, Job, Reads,
            },
            frame_loads,
            gateways::{tests::PATIENT, SessionPlace},
            principal::{tests::told, Layer, ENTRY},
            replication::{
                election::{ElectionObservation, Leadership, LeasePlace},
                journaled_at,
            },
            service::{Service, Shared},
            session::GRACE_PERIOD,
            wire::{Checked, Decided, MAX_FRAME},
            workers::watch_workers::tests::Woken,
        },
        elector::{Elector, TickOutcome},
        proto::{self, busy::Reason, decide_answer::Answer, decision::Outcome, identity::Form},
        protocol::TAKES_TICKETS,
    },
    stages::StageRegistry,
    store::MemoryStore,
    tracking::lease::{LeaseId, ReleaseReason, DISPATCH_TTL},
};

mod dropped_answers;
mod leases;
mod tickets;
mod wakes;
mod would_refuse;

const ID: &str = "controller-0";
const ADDRESS: &str = "10.0.0.7:30100";
const IDENTITY: &str = "controller-0@10.0.0.7:30100";
const NAME: &str = "gateway-a";
const OTHER: &str = "gateway-b";
const HALF: u32 = WINDOW / 2;
const MS: Duration = Duration::from_millis(1);

impl Streams {
    /// Borrows a stream place until drop for tests of the open-stream count.
    pub(crate) fn opened(self: &Arc<Self>, gateway: crate::store::GatewayId) -> impl Sized {
        self.place(gateway).expect("a place under the cap")
    }
}

type Frames = mpsc::Sender<Result<proto::DecideRequest, Status>>;

type ByHand = Answers<ReceiverStream<Result<proto::DecideRequest, Status>>>;

/// A loopback listener that takes gateway identities as told and uses the test clock.
struct Bed {
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    /// The test owns the close sender so it can signal drain or drop it.
    stop: watch::Sender<bool>,
    shared: Arc<Shared>,
    store: Arc<MemoryStore>,
    script: Arc<Script>,
    workers: Vec<WorkerId>,
    addr: SocketAddr,
    _serving: JoinSet<Result<(), Error>>,
}

async fn bed() -> Bed {
    bed_with((2, 8), None, []).await
}

/// Only decider reads advance the clock script. Stream reads see the time it shows.
async fn bed_with(
    (deciders, depth): (usize, usize),
    cap: Option<u32>,
    steps: impl IntoIterator<Item = Step>,
) -> Bed {
    let start =
        |reads: &Reads| DecisionSlots::start(deciders, depth, reads).expect("the deciders start");
    bed_over(start, deciders, cap, steps).await
}

async fn bed_over(
    start: impl FnOnce(&Reads) -> DecisionSlots,
    deciders: usize,
    cap: Option<u32>,
    steps: impl IntoIterator<Item = Step>,
) -> Bed {
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, deciders);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let mut elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    // The store must see the election term before it mints leases.
    store.set_term(1);
    let (standing, stood) = watch::channel(ElectionObservation {
        holder: IDENTITY.to_owned(),
        term: 1,
        looked: true,
        takeovers: [0; 2],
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
    // Share the same followed worker objects between the store, service and deciders.
    let (store, log, feed, objects, loads) = followed((store, log, feed));
    let (stop, stopped) = watch::channel(false);
    let (looks, _unsaid, role, lag) = unserved(stood.clone());
    let mut shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (looks, stopped, role, lag),
        (
            Arc::clone(&store),
            Arc::clone(&log),
            feed,
            Arc::clone(&objects),
            loads,
        ),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        deciders,
    )
    .expect("the deciders start");
    let (workers, _sides) = fleet(&store, &objects);
    let reads = Reads {
        objects,
        loads: frame_loads::tests::silent(),
        store: Arc::clone(&store),
        // Use the store log for the deciders' leadership reads, as the service does.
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
    fn busied(&self, reason: Reason) -> u64 {
        self.count(DecideCounter::Busy(reason as usize))
    }

    fn count(&self, key: DecideCounter) -> u64 {
        self.shared.deciders.counts().count(key)
    }

    fn now(&self) -> Instant {
        self.script.taken + *self.script.shown.lock()
    }

    fn at(&self, offset: Duration) {
        *self.script.shown.lock() = offset;
    }

    fn welcomed(&self, name: &str, term: u64) -> SessionPlace {
        self.shared
            .gateways
            .welcome(told(name).gateway(), name, term, self.now())
            .expect("the table takes the Hello")
    }

    fn takes(&mut self, term: u64) {
        let tick = self.elector.tick(self.now()).expect("the take");
        assert_eq!(tick, TickOutcome::Acquired { term });
        self.store.set_term(term);
        self.standing.send_replace(ElectionObservation {
            holder: IDENTITY.to_owned(),
            term,
            looked: true,
            takeovers: [0; 2],
        });
    }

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

    async fn opened(&self, name: &'static str) -> Opened {
        match self.open(name).await {
            Ok(stream) => stream,
            Err(status) => panic!("a present gateway's stream opens: {status:?}"),
        }
    }

    async fn refused(&self, name: &'static str) -> (Code, String) {
        match self.open(name).await {
            Ok(_) => panic!("the stream's open is refused"),
            Err(status) => (status.code(), status.message().to_owned()),
        }
    }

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

struct Opened<F = proto::DecideRequest> {
    frames: Option<mpsc::Sender<F>>,
    answers: Streaming<proto::DecideAnswer>,
}

impl<F> Opened<F> {
    async fn send(&self, frame: F) {
        let frames = self.frames.as_ref().expect("the gateway's side is open");
        assert!(frames.send(frame).await.is_ok(), "the stream takes a frame");
    }

    fn close(&mut self) {
        self.frames = None;
    }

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

    async fn status(&mut self) -> (Code, String) {
        let status = self.next().await.expect_err("the stream's last status");
        (status.code(), status.message().to_owned())
    }
}

#[derive(Clone, PartialEq, prost::Message)]
struct Odd {
    #[prost(string, tag = "2")]
    facts: String,
}

fn granted(answer: &proto::DecideAnswer) -> u32 {
    assert!(answer.request_id.is_empty(), "{answer:?}");
    match &answer.answer {
        Some(Answer::Credit(credit)) => credit.window,
        other => panic!("a Credit: {other:?}"),
    }
}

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

fn nth(count: u32) -> u8 {
    u8::try_from(count).expect("an id of one byte")
}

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
    // A queue deep enough to hold the case's burst of 16 requests whole.
    let bed = bed_with((2, 16), None, []).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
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
    seat.end(bed.now());
    bed.at(GRACE_PERIOD - Duration::from_nanos(1));
    let mut late = bed.opened(NAME).await;
    bed.decides(&mut early, 1, 1).await;
    bed.decides(&mut late, 2, 1).await;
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
    // Opening checks grace against the clock, even before a sweep.
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    assert_eq!(bed.refused(NAME).await, no_session);
    // Within the term, an open stream decides until the sweep removes its gateway.
    bed.decides(&mut stream, 1, 1).await;
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(stream.status().await, no_session);
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    bed.decides(&mut stream, 2, 1).await;
}

/// Listener close ends open streams so they cannot delay drain to its grace deadline.
#[tokio::test]
async fn an_open_stream_ends_at_the_listeners_close() {
    let closing = (Code::Unavailable, CLOSING.to_owned());
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut asked = bed.opened(NAME).await;
    let mut idle = bed.opened(NAME).await;
    bed.decides(&mut asked, 1, 1).await;
    // Cover both a stream waiting for its next frame and one that has read none.
    bed.stop.send_replace(true);
    assert_eq!(asked.status().await, closing);
    assert_eq!(idle.status().await, closing);
    assert_eq!(bed.refused(NAME).await, closing);
}

/// Listener close also wakes a stream without a gateway presence handle.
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

/// Dropping the serve's close sender wakes both a used and an idle stream.
#[tokio::test]
async fn an_open_stream_ends_where_the_serve_is_gone_with_no_close_said() {
    let closing = (Code::Unavailable, CLOSING.to_owned());
    let mut bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut asked = bed.opened(NAME).await;
    let mut idle = bed.opened(NAME).await;
    bed.decides(&mut asked, 1, 1).await;
    drop(std::mem::replace(&mut bed.stop, watch::channel(false).0));
    assert_eq!(asked.status().await, closing);
    assert_eq!(idle.status().await, closing);
}

/// A new term restarts grace for gone gateways, even if opening a stream first reads the table.
#[tokio::test]
async fn a_stream_opened_right_after_a_take_finds_its_gateway_present() {
    let mut bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let mut open = bed.opened(NAME).await;
    seat.end(bed.now());
    assert!(bed.elector.release().expect("the release"));
    bed.at(GRACE_PERIOD + Duration::from_secs(1));
    open.send(frame(1, 1)).await;
    let answer = open.answer().await;
    assert_eq!((busy(&answer), answer.term), (Reason::NotLeader, 1));
    bed.takes(2);
    let mut new = bed.opened(NAME).await;
    bed.decides(&mut open, 2, 2).await;
    bed.decides(&mut new, 3, 2).await;
    // The first credit-spending request checks presence in the new term. Later requests
    // in that term rely on the sweep.
    bed.at(GRACE_PERIOD * 2 + Duration::from_secs(2));
    assert_eq!(bed.refused(NAME).await.0, Code::FailedPrecondition);
    bed.decides(&mut open, 4, 2).await;
}

#[tokio::test]
async fn a_credit_frame_gives_back_half_a_window_each_time_that_many_answers_left() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    for half in 0..3 {
        for count in 1..=HALF {
            bed.decides(&mut stream, nth(half * HALF + count), 1).await;
        }
        let credit = stream.answer().await;
        assert_eq!((granted(&credit), credit.term), (HALF, 1));
    }
    bed.decides(&mut stream, 255, 1).await;
}

#[tokio::test]
async fn a_stream_flooded_past_its_credit_is_told_at_once_and_has_its_whole_window_after() {
    // The held decider and its queue keep a full window in flight.
    let (step, at_read, release) = hold();
    let bed = bed_with((1, WINDOW as usize), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    for count in 0..2 * WINDOW {
        stream.send(frame(nth(count), 1)).await;
    }
    held(at_read).await;
    // The over-credit answers must leave in send order while the decider is held.
    for count in WINDOW..2 * WINDOW {
        let answer = stream.answer().await;
        assert_eq!(
            (busy(&answer), answer.request_id.as_slice(), answer.term),
            (Reason::NoCredit, &[nth(count)][..], 1)
        );
    }
    assert_eq!(bed.busied(Reason::NoCredit), u64::from(WINDOW));
    release.send(()).expect("the decider waits for the case");
    // Only the first window earned grants.
    for count in 0..WINDOW {
        let answer = stream.answer().await;
        assert_eq!(answer.request_id, [nth(count)]);
        assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        if (count + 1) % HALF == 0 {
            let credit = stream.answer().await;
            assert_eq!((granted(&credit), credit.term), (HALF, 1));
        }
    }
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

/// A follower opens streams without consulting the presence table.
#[tokio::test]
async fn a_stream_opened_where_the_replica_does_not_lead_takes_its_place_once_it_leads() {
    let mut bed = bed().await;
    assert!(bed.elector.release().expect("the release"));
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
    bed.takes(2);
    let seat = bed.welcomed(OTHER, 2);
    bed.decides(&mut present, 2, 2).await;
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    absent.send(frame(2, 2)).await;
    assert_eq!(absent.status().await, no_session);
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(present.status().await, no_session);
}

/// The sweep must close the stream before its in-flight decision answers.
#[tokio::test]
async fn a_place_taken_at_a_request_ends_its_stream_while_the_request_is_decided() {
    let (step, at_read, release) = hold();
    let mut bed = bed_with((1, 8), None, [step]).await;
    assert!(bed.elector.release().expect("the release"));
    let mut stream = bed.opened(NAME).await;
    bed.takes(2);
    let seat = bed.welcomed(NAME, 2);
    stream.send(frame(1, 1)).await;
    held(at_read).await;
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    assert_eq!(stream.status().await, no_session);
    release.send(()).expect("the decider waits for the case");
}

/// Check presence on the term's first credit-spending request, even with zero budget.
#[tokio::test]
async fn an_unplaced_streams_first_request_under_a_term_asks_the_table_at_its_receipt() {
    let mut bed = bed().await;
    assert!(bed.elector.release().expect("the release"));
    let mut inside = bed.opened(NAME).await;
    let mut past = bed.opened(NAME).await;
    bed.takes(2);
    let seat = bed.welcomed(NAME, 2);
    seat.end(bed.now());
    bed.at(GRACE_PERIOD - Duration::from_nanos(1));
    bed.decides(&mut inside, 1, 2).await;
    bed.at(GRACE_PERIOD);
    let mut none = frame(1, 1);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    past.send(none).await;
    let no_session = (Code::FailedPrecondition, NO_SESSION.to_owned());
    assert_eq!(past.status().await, no_session);
}

/// The caller keeps the inbound sender open while polling the stream by hand.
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

/// A single poll with a no-op waker must produce the arrival-budget Busy.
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

/// NotLeader replies return spent credit.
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
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 1), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    held(at_read).await;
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
    // Queue-depth refusals count toward the half-window grant.
    for count in 4..=HALF {
        bed.decides(&mut stream, nth(count), 1).await;
    }
    assert_eq!(granted(&stream.answer().await), HALF);
}

/// The decider is held and its queue full, so a request handed to it would come back QueueDepth.
#[tokio::test]
async fn a_request_read_under_no_lead_is_told_by_the_stream_and_reaches_no_decider() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 1), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    held(at_read).await;
    // The zero-budget answer proves the second frame reached the decider queue.
    stream.send(frame(2, 2)).await;
    let mut none = frame(3, 3);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    stream.send(none).await;
    assert_eq!(busy(&stream.answer().await), Reason::BudgetGoneOnArrival);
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
    // Advance a full budget between receipt of the first frame and its decider's first read.
    let mut bed = bed_with((2, 8), None, [Step::At(BUDGET)]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    stream.send(frame(1, 1)).await;
    let answer = stream.answer().await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice(), answer.term),
        (Reason::BudgetGoneOnArrival, &[1][..], 1)
    );
    let mut none = frame(2, 2);
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    stream.send(none).await;
    assert_eq!(busy(&stream.answer().await), Reason::BudgetGoneOnArrival);
    // The zero-budget frame bypassed the queue and the decider's clock.
    assert_eq!(bed.script.readers.lock().len(), 1);
    bed.decides(&mut stream, 3, 1).await;

    assert!(bed.elector.release().expect("the release"));
    stream.send(frame(4, 4)).await;
    let answer = stream.answer().await;
    assert_eq!((busy(&answer), answer.term), (Reason::NotLeader, 1));
    bed.standing.send_replace(ElectionObservation {
        holder: "controller-1@10.0.0.8:30100".to_owned(),
        term: 4,
        looked: true,
        takeovers: [0; 2],
    });
    stream.send(frame(5, 5)).await;
    let answer = stream.answer().await;
    assert_eq!((busy(&answer), answer.term), (Reason::NotLeader, 4));
    // Each was counted at its reason, by the decider or by the stream.
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), 2);
    assert_eq!(bed.busied(Reason::NotLeader), 2);
}

/// A queued decision is older work than an answer made in the same poll.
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
    frames
        .send(Ok(frame(1, 1)))
        .await
        .expect("the stream's side is open");
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    // An answer to this direct job proves the earlier decision reached the stream's queue.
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
    // The zero-budget request makes a stream-local answer ready in the poll that sees the decision.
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

/// Returns a hand-polled stream with two decisions queued and its inbound side still open.
/// A direct job on the same decider proves both earlier decisions reached the stream's queue.
async fn two_queued(
    bed: &Bed,
    at_read: std_mpsc::Receiver<()>,
    release: &std_mpsc::SyncSender<()>,
) -> (Frames, ByHand) {
    two_queued_of(bed, at_read, release, |id| frame(id, 1)).await
}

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

/// Until the controller stops for a dead decider, the gateway must decide these requests itself.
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
    assert_eq!(granted(&stream.answer().await), HALF);
    assert_eq!(bed.count(DecideCounter::DeciderGone), u64::from(HALF));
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
    let mut theirs = bed.opened(OTHER).await;
    // Retry until the controller sees the close and gives the place back.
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

#[tokio::test]
async fn a_gateways_last_stream_gives_its_place_back_and_its_row_leaves_the_table() {
    let bed = bed_with((2, 8), Some(1), []).await;
    let _seat = bed.welcomed(NAME, 1);
    let first = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open.lock().len(), 1);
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
    // The last half's grant follows the last answer and goes unread, so two halves come back.
    assert_eq!(back, WINDOW);
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), u64::from(3 * HALF));
}

/// In a new term, the first request can end the stream with the same status as a refused open.
#[tokio::test]
async fn a_placed_stream_asks_the_table_again_at_its_first_request_under_the_next_term() {
    let mut bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let mut open = bed.opened(NAME).await;
    bed.decides(&mut open, 1, 1).await;
    seat.end(bed.now());
    // The sweep is the first table read in term 2 and restarts the gone gateway's grace.
    assert!(bed.elector.release().expect("the release"));
    bed.at(GRACE_PERIOD + Duration::from_secs(1));
    bed.takes(2);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 0);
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
    // Text prompts are in range and get a reasonless Busy on the open stream.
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

/// Ticket zero is invalid, and a request for a lease's decode side cannot carry a ticket.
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

/// Items on any phase other than encode end the stream instead of being silently dropped.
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

/// Validate request IDs before the stream can echo one in a Busy, even with no credit left.
#[tokio::test]
async fn a_request_id_out_of_its_range_ends_the_stream_and_no_answer_carries_it() {
    let refused = (
        Code::InvalidArgument,
        "request_id is out of its range in this protocol version".to_owned(),
    );
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // Use literal ID lengths to pin the wire contract independently of the constant.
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
    // The held decider keeps all credit spent when the oversized ID arrives.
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

/// Windows and decider queues count frames, so the transport's cap on a frame bounds their bytes.
#[tokio::test]
async fn a_frame_past_the_calls_bound_ends_the_stream_and_one_at_the_bound_is_decided() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    // Use literal frame sizes to pin the transport limit independently of the constant.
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

/// Unknown fields count toward the received size even when the decoded frame is small.
#[tokio::test]
async fn a_frame_padded_with_a_field_this_build_does_not_know_is_held_to_the_bound() {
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
    // With no facts the frame states no budget, so the stream answers it at receipt.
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

/// A separate header cap limits decoded records because an empty header takes only two wire bytes.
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

/// Prints RSS once a `NoCredit` shows a window of the largest frames is held behind the decider.
/// Asserts only that the window is decided once the decider goes on.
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

#[tokio::test]
async fn a_frame_a_decide_stream_cannot_read_ends_it_with_a_status() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    // Five MiB hits the transport's length check before decoding.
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
    // A codec error uses the transport's INTERNAL status.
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
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let mut stream = bed.opened(NAME).await;
    for id in 1..=3 {
        stream.send(frame(id, 1)).await;
    }
    held(at_read).await;
    // The pause gives a premature end time to surface while the decider is held.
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

/// Each credit-spending request under the leader uses the current session's ticket capability.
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
    assert_eq!(queue.ticket >> LeaseId::MINTED_UNDER, 1, "term 1");

    let replaced = bed.welcomed(NAME, 1);
    stream.send(held(6)).await;
    assert_eq!(shed_by(&stream.answer().await), "admission", "replaced");
    replaced.said(TAKES_TICKETS - 1, "");
    stream.send(held(7)).await;
    assert_eq!(shed_by(&stream.answer().await), "admission", "an older one");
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

/// A ticket's number under term 1: the term over a count of one.
const FIRST: u64 = 1 << LeaseId::MINTED_UNDER | 1;
