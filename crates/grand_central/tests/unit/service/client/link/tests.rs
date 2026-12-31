mod leases;

use std::{
    cell::{Cell, RefCell},
    future::Future,
    mem,
    panic::panic_any,
    pin::{pin, Pin},
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll, Wake, Waker},
};

use prost::{length_delimiter_len, Message as _};
use rustc_hash::FxHashSet;
use tokio::{
    sync::Notify,
    task::JoinHandle,
    time::{advance, timeout},
};
use tokio_stream::{wrappers::UnboundedReceiverStream, Stream, StreamExt};
use tonic::Status;

use super::{session::SessionPlace, *};
use crate::{
    document::spec::MAX_HEADERS,
    service::{
        client::{numbered, tests::sized, GrandCentralClient, Principal, MAX_FRAME},
        proto::{
            busy, controller_frame, decide_answer, decision, released, Completed, ControllerFrame,
            Credit, DecideAnswer, EncodeItems, GatewayFrame, GatewayVeto, HashKind, HashingPush,
            Header, HelloPage, Identity, Lease, LeaseAssertion, ModelHashing, NotLeader,
            Phase as FramePhase, Principal as Echoed, Queue, Released, RequestFacts, Side, SpecAck,
            Target,
        },
        protocol::frame_ranges::VETOES_MAX,
    },
    tracking::lease::REMEMBERED_FOR,
};

mod asked_again;
mod breaker_tells;
mod channel_sends;
mod counts;
mod detached_open;
mod documents;
mod h2_windows;
mod sessions;
mod shared_drop;
mod tells;
mod vetoes;

const WAIT: Duration = Duration::from_secs(5);
const LEADER_TERM: u64 = 3;
const WELCOME_TERM: u64 = 4;
const ASKS: u8 = 64;
const GRACE: Duration = Duration::from_secs(10);
const GATEWAY: &str = "gateway";
const NOWHERE: &str = "http://127.0.0.1:1";

type Edit = fn(&mut RequestFacts);

pub(crate) struct Peer {
    pub(crate) link: Link,
    pub(crate) reports: Pin<Box<dyn Stream<Item = GatewayFrame>>>,
    pub(crate) requests: Pin<Box<dyn Stream<Item = DecideRequest>>>,
    controller: Option<mpsc::UnboundedSender<Result<ControllerFrame, Status>>>,
    decide: Option<mpsc::UnboundedSender<Result<DecideAnswer, Status>>>,
    readers: [JoinHandle<()>; 2],
    floor: u64,
}

impl Peer {
    pub(crate) fn new(window: u32) -> Self {
        Self::over(window, Endpoint::from_static(NOWHERE))
    }

    pub(crate) fn hashing(window: u32, hashing: Vec<ModelHashing>) -> Self {
        let link = Link::idle();
        let told = Welcome {
            hashing,
            ..welcome(window, Duration::ZERO)
        };
        Self::session(link, Endpoint::from_static(NOWHERE), told)
    }

    /// A peer whose welcome chose the protocol version `protocol`.
    pub(crate) fn speaking(window: u32, protocol: u32) -> Self {
        let link = Link::idle();
        let told = Welcome {
            protocol,
            ..welcome(window, Duration::ZERO)
        };
        Self::session(link, Endpoint::from_static(NOWHERE), told)
    }

    pub(crate) fn patient(window: u32) -> Self {
        let link = Link::idle();
        Self::session(link, Endpoint::from_static(NOWHERE), welcome(window, GRACE))
    }

    pub(crate) fn older(window: u32) -> Self {
        let link = Link::idle();
        let told = welcome(window, GRACE);
        let offered = told.protocol;
        Self::stating(link, Endpoint::from_static(NOWHERE), told, offered, None)
    }

    pub(crate) fn grace() -> Duration {
        GRACE
    }

    fn over(window: u32, endpoint: Endpoint) -> Self {
        let link = Link::idle();
        Self::session(link, endpoint, welcome(window, Duration::ZERO))
    }

    fn session(link: Link, endpoint: Endpoint, told: Welcome) -> Self {
        let offered = told.protocol;
        Self::offered(link, endpoint, told, offered)
    }

    /// The welcome states a count of 0, as a controller that holds none yet writes it.
    pub(crate) fn offered(link: Link, endpoint: Endpoint, told: Welcome, offered: u32) -> Self {
        Self::stating(link, endpoint, told, offered, Some(0))
    }

    fn stating(
        link: Link,
        endpoint: Endpoint,
        told: Welcome,
        offered: u32,
        gateways: Option<u32>,
    ) -> Self {
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        let (controller, session) = mpsc::unbounded_channel();
        let (decide, decisions) = mpsc::unbounded_channel();
        let shared = &link.shared;
        let (seat, floor) = shared.seat(stub(endpoint), LEADER_TERM, report, request);
        let number = seat.session();
        let first = shared.hello(GATEWAY, floor, offered);
        let reports = Box::pin(shared.session_frames(number, first, reports));
        let requests = Box::pin(shared.decide_requests(number, requests));
        shared.welcomed(number, WELCOME_TERM.max(floor), gateways, &told.hashing);
        let readers = shared
            .start(
                number,
                told,
                WELCOME_TERM.max(floor),
                UnboundedReceiverStream::new(session),
                UnboundedReceiverStream::new(decisions),
            )
            .expect("the seated session starts");
        drop(seat);
        Self {
            link,
            reports,
            requests,
            controller: Some(controller),
            decide: Some(decide),
            readers,
            floor,
        }
    }

    pub(crate) fn redial(&mut self, window: u32) -> Self {
        let link = self.link.clone();
        let next = Self::session(link, Endpoint::from_static(NOWHERE), welcome(window, GRACE));
        mem::replace(self, next)
    }

    pub(crate) fn redial_over(
        &self,
        window: u32,
        session: mpsc::UnboundedReceiver<Result<ControllerFrame, Status>>,
        decisions: mpsc::UnboundedReceiver<Result<DecideAnswer, Status>>,
    ) -> Option<[JoinHandle<()>; 2]> {
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        let shared = &self.link.shared;
        let (seat, floor) = shared.seat(
            stub(Endpoint::from_static(NOWHERE)),
            LEADER_TERM,
            report,
            request,
        );
        let number = seat.session();
        let told = welcome(window, GRACE);
        let first = shared.hello(GATEWAY, floor, told.protocol);
        let _reports = shared.session_frames(number, first, reports);
        let _requests = shared.decide_requests(number, requests);
        shared.welcomed(number, WELCOME_TERM.max(floor), Some(0), &told.hashing);
        shared.start(
            number,
            told,
            WELCOME_TERM.max(floor),
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(decisions),
        )
    }

    pub(crate) fn redial_speaking(&mut self, window: u32, protocol: u32) -> Self {
        let told = Welcome {
            protocol,
            ..welcome(window, GRACE)
        };
        let next = Self::session(self.link.clone(), Endpoint::from_static(NOWHERE), told);
        mem::replace(self, next)
    }

    pub(crate) fn redial_as(&mut self, window: u32, subject: Option<&str>) -> Self {
        let told = Welcome {
            principal: subject.map(echoed),
            ..welcome(window, GRACE)
        };
        let next = Self::session(self.link.clone(), Endpoint::from_static(NOWHERE), told);
        mem::replace(self, next)
    }

    pub(crate) fn ahead_of_a_welcome<T>(
        link: &Link,
        during: impl FnOnce() -> T,
    ) -> (T, Vec<GatewayFrame>) {
        let (seat, mut frames) = opening(link);
        let answered = during();
        let mut sent = Vec::new();
        while let Poll::Ready(Some(frame)) = poll(pin!(frames.next())) {
            sent.push(frame);
        }
        drop(seat);
        (answered, sent)
    }

    pub(crate) async fn end_session(&mut self) {
        let link = self.link.clone();
        closes(&link, || drop(self.controller.take())).await;
    }

    pub(crate) fn close_controller(&mut self) {
        self.controller = None;
    }

    pub(crate) fn close_streams(&mut self) {
        self.controller = None;
        self.decide = None;
    }

    pub(crate) fn end_now(&self) {
        let (session, _) = self.link.shared.standing_session().expect("session stands");
        self.link.shared.read_session(
            session,
            ControllerFrame {
                term: self.link.term_floor(),
                frame: Some(controller_frame::Frame::NotLeader(NotLeader::default())),
                ..ControllerFrame::default()
            },
        );
    }

    pub(crate) fn controller(&self, term: u64, frame: Option<controller_frame::Frame>) {
        self.counting(term, 0, frame);
    }

    pub(crate) fn counting(
        &self,
        term: u64,
        gateways: u32,
        frame: Option<controller_frame::Frame>,
    ) {
        self.framed(term, Some(gateways), frame);
    }

    /// [`Self::controller`] as a controller of a build before the count of
    /// gateways writes the frame: its envelope states no count at all.
    pub(crate) fn plain(&self, term: u64, frame: Option<controller_frame::Frame>) {
        self.framed(term, None, frame);
    }

    fn framed(&self, term: u64, gateways: Option<u32>, frame: Option<controller_frame::Frame>) {
        self.controller
            .as_ref()
            .expect("the controller stream is open")
            .send(Ok(ControllerFrame {
                term,
                gateways,
                frame,
                ..ControllerFrame::default()
            }))
            .expect("the session reader takes the frame");
    }

    pub(crate) fn answer(&self, id: u8, term: u64, answer: decide_answer::Answer) {
        self.answer_beside(id, term, answer, None);
    }

    pub(crate) fn answer_beside(
        &self,
        id: u8,
        term: u64,
        answer: decide_answer::Answer,
        encode: Option<EncodePlaced>,
    ) {
        self.decide
            .as_ref()
            .expect("the decide stream is open")
            .send(Ok(DecideAnswer {
                request_id: if id == 0 { Vec::new() } else { vec![id] },
                term,
                answer: Some(answer),
                encode,
            }))
            .expect("the decide reader takes the frame");
    }

    fn credit(&self, term: u64, window: u32) {
        self.answer(0, term, decide_answer::Answer::Credit(Credit { window }));
    }

    async fn at_term(&self, term: u64) {
        within(async {
            while self.link.term_floor() < term {
                tokio::task::yield_now().await;
            }
            assert_eq!(self.link.term_floor(), term);
        })
        .await;
    }

    pub(crate) async fn read_hello(&mut self) {
        let first = within(self.reports.next()).await.expect("the hello");
        assert_eq!((first.seq, first.term_floor), (1, self.floor));
        assert!(matches!(first.frame, Some(gateway_frame::Frame::Hello(_))));
    }

    async fn readers_end(readers: [JoinHandle<()>; 2]) {
        for reader in readers {
            within(reader).await.expect("the reader ends cleanly");
        }
    }

    pub(crate) async fn join_panicked_controller(self, expected: &str) {
        self.join_panicked_pair(true, expected).await;
    }

    pub(crate) async fn join_panicked_decide(self, expected: &str) {
        self.join_panicked_pair(false, expected).await;
    }

    async fn join_panicked_pair(self, controller_failed: bool, expected: &str) {
        let [controller, decide] = self.readers;
        let (failed, sibling) = if controller_failed {
            (controller, decide)
        } else {
            (decide, controller)
        };
        let err = within(failed)
            .await
            .expect_err("failing reader must resume original panic");
        assert!(err.is_panic(), "failing reader must end by panic");
        let payload = err.into_panic();
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        assert_eq!(msg, Some(expected), "failing reader panic payload");
        within(sibling)
            .await
            .expect("sibling reader must exit normally");
        drop((self.controller, self.decide));
    }
}

async fn within<T>(future: impl Future<Output = T>) -> T {
    timeout(WAIT, future).await.expect("the wait ends in time")
}

pub(crate) fn poll<T>(future: Pin<&mut impl Future<Output = T>>) -> Poll<T> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

struct FnWaker<F: Fn() + Send + Sync> {
    ran: AtomicBool,
    done: Notify,
    f: F,
}

impl<F: Fn() + Send + Sync + 'static> Wake for FnWaker<F> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        (self.f)();
        self.done.notify_one();
    }
}

fn fn_waker<F: Fn() + Send + Sync + 'static>(f: F) -> (Arc<FnWaker<F>>, Waker) {
    let state = Arc::new(FnWaker {
        ran: AtomicBool::new(false),
        done: Notify::new(),
        f,
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

struct PanicWaker {
    msg: &'static str,
    ran: AtomicBool,
}

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        panic_any(self.msg);
    }
}

fn panic_waker(msg: &'static str) -> (Arc<PanicWaker>, Waker) {
    let state = Arc::new(PanicWaker {
        msg,
        ran: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

fn panic_str(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
}

pub(crate) fn key_of(link: &Link, worker: WorkerId) -> u64 {
    link.shared.keys.lock().of(worker.0)
}

async fn closes(link: &Link, end: impl FnOnce()) {
    let mut closed = pin!(link.closed());
    assert!(poll(closed.as_mut()).is_pending());
    tokio::join!(biased; within(closed), async { end() });
    assert!(poll(pin!(link.closed())).is_ready());
}

fn welcome(window: u32, grace: Duration) -> Welcome {
    Welcome {
        decide_window: window,
        grace_period_ms: u32::try_from(grace.as_millis()).expect("a grace period in range"),
        principal: Some(echoed(GATEWAY)),
        ..Welcome::default()
    }
}

fn echoed(subject: &str) -> Echoed {
    Echoed {
        subject: subject.to_owned(),
        ..Echoed::default()
    }
}

fn stub(endpoint: Endpoint) -> Stub {
    let principal = Principal::of(GATEWAY).expect("a gateway id");
    GrandCentralClient::with_interceptor(endpoint.connect_lazy(), principal)
}

fn seated(link: &Link) -> SessionPlace<'_> {
    let (report, _) = mpsc::channel(FRAME_QUEUE);
    let (request, _) = mpsc::unbounded_channel();
    let endpoint = Endpoint::from_static(NOWHERE);
    let shared = &link.shared;
    let (seat, _) = shared.seat(stub(endpoint), LEADER_TERM, report, request);
    seat
}

fn gone(lease: u64) -> gateway_frame::Frame {
    release(lease, Side::Single, released::Reason::ClientGone)
}

fn completed(lease: u64) -> gateway_frame::Frame {
    gateway_frame::Frame::Completed(Completed {
        lease_id: lease,
        side: Side::Single.into(),
        ..Completed::default()
    })
}

fn request(id: u8) -> DecideRequest {
    DecideRequest {
        request_id: vec![id],
        ..DecideRequest::default()
    }
}

fn release(lease: u64, side: Side, reason: released::Reason) -> gateway_frame::Frame {
    gateway_frame::Frame::Released(Released {
        what: Some(released::What::LeaseId(lease)),
        reason: reason.into(),
        side: side.into(),
    })
}

fn decision(lease: u64, sides: &[Side]) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        leases: sides
            .iter()
            .map(|&side| Lease {
                id: lease,
                side: side.into(),
                ..Lease::default()
            })
            .collect(),
        ..Decision::default()
    })
}

#[tokio::test]
async fn reports_are_numbered_and_stamped_as_they_leave_the_queue() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    assert_eq!(peer.link.term_floor(), WELCOME_TERM);
    for id in [7, 3] {
        let link = peer.link.clone();
        std::thread::spawn(move || {
            link.queue_frame(release(id, Side::Single, released::Reason::ClientGone));
        })
        .join()
        .expect("the caller returns");
    }

    peer.controller(5, None);
    peer.at_term(5).await;
    let first = within(peer.reports.next()).await.expect("the first report");
    assert_eq!((first.seq, first.term_floor), (2, 5));
    assert_eq!(
        first.frame,
        Some(release(7, Side::Single, released::Reason::ClientGone))
    );

    peer.credit(6, 1);
    peer.at_term(6).await;
    let second = within(peer.reports.next())
        .await
        .expect("the second report");
    assert_eq!((second.seq, second.term_floor), (3, 6));
    assert_eq!(
        second.frame,
        Some(release(3, Side::Single, released::Reason::ClientGone))
    );
}

#[tokio::test]
async fn a_full_report_queue_ends_the_session() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let mut asked = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    let report = release(7, Side::Single, released::Reason::ClientGone);
    for _ in 0..65_536 {
        peer.link.queue_frame(report.clone());
    }
    assert!(peer.link.stands());
    closes(&peer.link, || {
        peer.link.queue_frame(report);
        assert!(!peer.link.stands());
        assert!(matches!(
            peer.link.ended().as_deref(),
            Some(Error::FrameQueueFull)
        ));
    })
    .await;
    assert!(matches!(
        within(asked).await,
        Err(DecisionUnavailable::Ended)
    ));
    assert_eq!(within(peer.reports.next()).await, None);
    assert_eq!(within(peer.requests.next()).await, None);
    Peer::readers_end(peer.readers).await;
}

#[tokio::test]
async fn asks_spend_credit_and_credit_frames_add_to_it() {
    let mut peer = Peer::new(1);
    assert_eq!(peer.link.welcome().decide_window, 1);
    assert!(matches!(
        peer.link.ask(DecideRequest::default(), WAIT).await,
        Err(DecisionUnavailable::Unsent(Error::RequestId(0)))
    ));
    let mut too_large = request(4);
    too_large.facts = Some(RequestFacts {
        model: "m".repeat(64 * 1024),
        ..RequestFacts::default()
    });
    assert!(matches!(
        peer.link.ask(too_large, WAIT).await,
        Err(DecisionUnavailable::Unsent(Error::TooLarge(_)))
    ));
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());

    let mut first = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(first.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    assert!(matches!(
        poll(Box::pin(peer.link.ask(request(2), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::NoCredit))
    ));
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());

    let busy = Busy {
        reason: busy::Reason::QueueDepth.into(),
        retry_after_micros: 125,
    };
    peer.answer(1, 4, decide_answer::Answer::Busy(busy));
    assert!(matches!(within(first).await, Err(DecisionUnavailable::Busy(told)) if told == busy));
    assert!(matches!(
        peer.link.ask(request(2), WAIT).await,
        Err(DecisionUnavailable::NoCredit)
    ));
    peer.credit(5, 1);
    peer.credit(6, 1);
    peer.at_term(6).await;

    assert_eq!(peer.link.hashes_cut(), 0, "no cut frame was queued");
    let mut large = request(2);
    let blocks: Vec<_> = (0..8192).collect();
    large.facts = Some(RequestFacts {
        block_hashes: blocks.clone(),
        ..RequestFacts::default()
    });
    let mut second = Box::pin(peer.link.ask(large, WAIT));
    let mut third = Box::pin(peer.link.ask(request(3), WAIT));
    assert!(poll(second.as_mut()).is_pending());
    assert!(poll(third.as_mut()).is_pending());
    let fitted = within(peer.requests.next()).await.expect("a fitted ask");
    assert_eq!(fitted.request_id, [2]);
    let fitted = fitted.facts.expect("the fitted ask's facts").block_hashes;
    assert!(!fitted.is_empty() && fitted.len() < blocks.len() && blocks.starts_with(&fitted));
    assert_eq!(peer.link.hashes_cut(), blocks.len() - fitted.len());
    assert_eq!(within(peer.requests.next()).await, Some(request(3)));
    assert!(matches!(
        peer.link.ask(request(4), WAIT).await,
        Err(DecisionUnavailable::NoCredit)
    ));
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
}

#[tokio::test]
async fn an_ask_out_of_the_calls_ranges_sends_nothing_and_the_link_stands() {
    let mut peer = Peer::new(1);
    let edits: [(&str, Edit); 4] = [
        ("facts.phase", |facts| facts.phase = 99),
        ("facts.hash_kind", |facts| facts.hash_kind = 99),
        ("facts.headers", |facts| {
            facts.headers = vec![Header::default(); MAX_HEADERS + 1];
        }),
        ("facts.headers.name", |facts| {
            facts.headers = vec![Header {
                name: 256,
                ..Header::default()
            }];
        }),
    ];
    for (field, edit) in edits {
        let mut wrong = request(1);
        let mut facts = RequestFacts::default();
        edit(&mut facts);
        wrong.facts = Some(facts);
        let refused = peer.link.ask(wrong, WAIT).await;
        assert!(
            matches!(refused, Err(DecisionUnavailable::Unsent(Error::OutOfRange(named))) if named == field),
            "{field}: {refused:?}"
        );
    }
    let wrong = DecideRequest {
        decode_of: Some(0),
        ..request(1)
    };
    let refused = peer.link.ask(wrong, WAIT).await;
    assert!(
        matches!(
            refused,
            Err(DecisionUnavailable::Unsent(Error::OutOfRange("decode_of")))
        ),
        "{refused:?}"
    );
    let no_number = DecideRequest {
        ticket: Some(0),
        ..request(1)
    };
    let beside_a_decode = DecideRequest {
        ticket: Some(7),
        decode_of: Some(9),
        ..request(1)
    };
    for wrong in [no_number, beside_a_decode] {
        let refused = peer.link.ask(wrong, WAIT).await;
        assert!(
            matches!(
                refused,
                Err(DecisionUnavailable::Unsent(Error::OutOfRange("ticket")))
            ),
            "{refused:?}"
        );
    }
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    assert!(peer.link.stands() && peer.link.ended().is_none());
    let mut asked = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
}

fn with_items(phase: FramePhase, keys: usize) -> DecideRequest {
    DecideRequest {
        facts: Some(RequestFacts {
            phase: phase.into(),
            ..RequestFacts::default()
        }),
        encode: Some(EncodeItems {
            keys: vec![Identity::default(); keys],
            ..EncodeItems::default()
        }),
        ..request(1)
    }
}

#[tokio::test]
async fn an_ask_out_of_the_items_ranges_sends_nothing_and_the_link_stands() {
    let mut peer = Peer::new(1);
    let wrong = [
        (
            "encode.keys",
            with_items(FramePhase::Encode, frame_ranges::MAX_ITEMS + 1),
        ),
        ("encode", with_items(FramePhase::Prefill, 1)),
        ("encode", with_items(FramePhase::Unspecified, 0)),
        (
            "encode",
            DecideRequest {
                facts: None,
                ..with_items(FramePhase::Encode, 1)
            },
        ),
        (
            "encode",
            DecideRequest {
                decode_of: Some(7),
                ..with_items(FramePhase::Encode, 1)
            },
        ),
    ];
    for (field, wrong) in wrong {
        let refused = peer.link.ask(wrong, WAIT).await;
        assert!(
            matches!(refused, Err(DecisionUnavailable::Unsent(Error::OutOfRange(named))) if named == field),
            "{field}: {refused:?}"
        );
    }
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    assert!(peer.link.stands() && peer.link.ended().is_none());
    let whole = with_items(FramePhase::Encode, frame_ranges::MAX_ITEMS);
    let mut asked = Box::pin(peer.link.ask(whole.clone(), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(whole));
}

fn demanding(phase: FramePhase, demands: Demands) -> DecideRequest {
    DecideRequest {
        facts: Some(RequestFacts {
            phase: phase.into(),
            ..RequestFacts::default()
        }),
        demands: Some(demands),
        ..request(1)
    }
}

#[tokio::test]
async fn an_ask_whose_demand_is_out_of_range_or_unread_sends_nothing_and_the_link_stands() {
    use crate::service::protocol::PROTOCOL_VERSION;

    let runtime = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let mut peer = Peer::speaking(1, 2);
    let wrong = [
        (
            "demands.decoding",
            demanding(
                FramePhase::Single,
                Demands {
                    decoding: 256,
                    ..runtime
                },
            ),
        ),
        (
            "demands.references",
            demanding(
                FramePhase::Prefill,
                Demands {
                    references: 4,
                    ..runtime
                },
            ),
        ),
        (
            "demands.decoding",
            DecideRequest {
                demands: Some(Demands {
                    decoding: 256,
                    ..runtime
                }),
                ..with_items(FramePhase::Encode, 1)
            },
        ),
    ];
    for (field, wrong) in wrong {
        let refused = peer.link.ask(wrong.clone(), WAIT).await;
        assert!(
            matches!(refused, Err(DecisionUnavailable::Unsent(Error::OutOfRange(named))) if named == field),
            "{field}: {wrong:?}: {refused:?}"
        );
    }
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    assert!(peer.link.stands() && peer.link.ended().is_none());
    let whole = demanding(FramePhase::Single, runtime);
    let mut asked = Box::pin(peer.link.ask(whole.clone(), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(whole));

    let mut peer = Peer::speaking(8, 2);
    let sent = [
        demanding(FramePhase::Prefill, runtime),
        demanding(FramePhase::Decode, runtime),
        DecideRequest {
            decode_of: Some(7),
            ..demanding(FramePhase::Single, runtime)
        },
        DecideRequest {
            decode_of: Some(7),
            ..demanding(FramePhase::Encode, runtime)
        },
        DecideRequest {
            demands: Some(runtime),
            ..with_items(FramePhase::Encode, 1)
        },
        demanding(FramePhase::Encode, runtime),
        DecideRequest {
            named_worker: Some(0),
            ..demanding(FramePhase::Single, runtime)
        },
        DecideRequest {
            named_worker: Some(0),
            ..demanding(FramePhase::Prefill, runtime)
        },
    ];
    for (id, frame) in (1_u8..).zip(sent) {
        let frame = DecideRequest {
            request_id: vec![id],
            ..frame
        };
        let mut asked = Box::pin(peer.link.ask(frame.clone(), WAIT));
        assert!(poll(asked.as_mut()).is_pending(), "{frame:?}");
        assert_eq!(within(peer.requests.next()).await, Some(frame));
    }

    for protocol in [0, 1, PROTOCOL_VERSION + 1] {
        let mut peer = Peer::speaking(1, protocol);
        let none = Demands::default();
        for part in [
            runtime,
            Demands {
                vision: true,
                ..none
            },
            Demands {
                references: 1,
                ..none
            },
            Demands {
                input_window: 1,
                ..none
            },
            Demands {
                output_window: 1,
                ..none
            },
            Demands {
                decoding: 1,
                ..none
            },
        ] {
            let unread = demanding(FramePhase::Single, part);
            let refused = peer.link.ask(unread, WAIT).await;
            assert!(
                matches!(
                    refused,
                    Err(DecisionUnavailable::Unsent(Error::OutOfRange("demands")))
                ),
                "protocol {protocol}: {part:?}: {refused:?}"
            );
        }
        let named = DecideRequest {
            decode_of: Some(7),
            ..demanding(FramePhase::Prefill, Demands::default())
        };
        let refused = peer.link.ask(named, WAIT).await;
        assert!(
            matches!(
                refused,
                Err(DecisionUnavailable::Unsent(Error::OutOfRange("decode_of")))
            ),
            "protocol {protocol}: {refused:?}"
        );
        assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
        assert!(peer.link.stands() && peer.link.ended().is_none());
        let none = demanding(FramePhase::Single, Demands::default());
        let mut asked = Box::pin(peer.link.ask(none.clone(), WAIT));
        assert!(poll(asked.as_mut()).is_pending());
        assert_eq!(within(peer.requests.next()).await, Some(none));
    }
}

#[tokio::test]
async fn an_ask_states_its_named_profile_to_a_session_that_reads_one() {
    let naming = |id: u8, name: &[u8]| DecideRequest {
        named_profile: name.to_vec(),
        ..request(id)
    };
    let mut peer = Peer::speaking(1, 3);
    let refused = peer.link.ask(naming(1, &[b'n'; 257]), WAIT).await;
    assert!(
        matches!(
            refused,
            Err(DecisionUnavailable::Unsent(Error::OutOfRange(
                "named_profile"
            )))
        ),
        "{refused:?}"
    );
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    assert!(peer.link.stands() && peer.link.ended().is_none());
    let whole = naming(1, &[b'n'; 256]);
    let mut asked = Box::pin(peer.link.ask(whole.clone(), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(whole));

    for protocol in [0, 1, 2] {
        let mut peer = Peer::speaking(1, protocol);
        let mut asked = Box::pin(peer.link.ask(naming(1, b"turns"), WAIT));
        assert!(poll(asked.as_mut()).is_pending(), "protocol {protocol}");
        let sent = within(peer.requests.next()).await;
        assert_eq!(sent, Some(request(1)), "protocol {protocol}: no name");
    }
}

#[tokio::test]
async fn a_mirror_ask_is_refused_unsent_below_protocol_four_and_out_of_range() {
    let mirror = |id: u8| DecideRequest {
        mirror: true,
        ..request(id)
    };
    for protocol in [3, 2, 1, 0] {
        let mut peer = Peer::speaking(1, protocol);
        let refused = peer.link.ask(mirror(1), WAIT).await;
        assert!(
            matches!(
                refused,
                Err(DecisionUnavailable::Unsent(Error::OutOfRange("mirror")))
            ),
            "protocol {protocol}: {refused:?}"
        );
        assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
        assert!(peer.link.stands() && peer.link.ended().is_none());
    }

    let mut peer = Peer::speaking(1, 4);
    let invalid = [
        DecideRequest {
            decode_later: true,
            ..mirror(2)
        },
        DecideRequest {
            decode_of: Some(7),
            ..mirror(3)
        },
        DecideRequest {
            ticket: Some(9),
            ..mirror(4)
        },
        DecideRequest {
            named_profile: b"next".to_vec(),
            ..mirror(5)
        },
        DecideRequest {
            facts: Some(RequestFacts {
                phase: FramePhase::Prefill.into(),
                ..RequestFacts::default()
            }),
            ..mirror(6)
        },
    ];
    for frame in invalid {
        let refused = peer.link.ask(frame, WAIT).await;
        assert!(
            matches!(
                refused,
                Err(DecisionUnavailable::Unsent(Error::OutOfRange("mirror")))
            ),
            "{refused:?}"
        );
    }
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());

    let valid = mirror(7);
    let mut asked = Box::pin(peer.link.ask(valid.clone(), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(valid));
}

#[tokio::test(start_paused = true)]
async fn a_mirror_ask_after_reconnect_does_not_consume_a_live_retry_marker() {
    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;
    let mirror = |id: u8| DecideRequest {
        mirror: true,
        ..request(id)
    };

    // Unanswered live ask (id 20) and unanswered mirror ask (id 21) when the stream drops.
    let mut live_dropped = Box::pin(peer.link.ask(request(20), WAIT));
    assert!(poll(live_dropped.as_mut()).is_pending());
    let _ = within(peer.requests.next()).await;
    let mut mirror_dropped = Box::pin(peer.link.ask(mirror(21), WAIT));
    assert!(poll(mirror_dropped.as_mut()).is_pending());
    let _ = within(peer.requests.next()).await;
    peer.decide.take();
    assert!(matches!(
        within(live_dropped).await,
        Err(DecisionUnavailable::Ended)
    ));
    assert!(matches!(
        within(mirror_dropped).await,
        Err(DecisionUnavailable::Ended)
    ));

    // Reconnect on protocol 4: a mirror ask reusing id 20 must not consume the live retry marker.
    let _prev = peer.redial_speaking(4, 4);
    peer.read_hello().await;
    let mut mirror_first = Box::pin(peer.link.ask(mirror(20), WAIT));
    assert!(poll(mirror_first.as_mut()).is_pending());
    let sent_mirror = within(peer.requests.next()).await.expect("mirror sent");
    assert!(sent_mirror.mirror && !sent_mirror.again);
    peer.answer(
        20,
        WELCOME_TERM,
        decide_answer::Answer::Decision(Decision::default()),
    );
    let _ = within(mirror_first).await;

    let mut live_retry = Box::pin(peer.link.ask(request(20), WAIT));
    assert!(poll(live_retry.as_mut()).is_pending());
    let sent_live = within(peer.requests.next()).await.expect("live retry sent");
    assert!(
        sent_live.again,
        "live retry after mirror must still carry again"
    );

    // A live ask reusing id 21 from the dropped mirror ask must not get a spurious again.
    let mut live_fresh = Box::pin(peer.link.ask(request(21), WAIT));
    assert!(poll(live_fresh.as_mut()).is_pending());
    let sent_fresh = within(peer.requests.next()).await.expect("fresh live sent");
    assert!(
        !sent_fresh.again,
        "dropped mirror ask must not leave a retry marker for live requests"
    );
}

#[tokio::test(start_paused = true)]
async fn a_mirror_lease_is_not_restored_in_hello_and_leaves_live_pins_intact() {
    use crate::service::{
        proto::{Dispatched, Pick},
        protocol::PROTOCOL_VERSION,
    };

    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;
    let link = peer.link.clone();
    let session = link.session().expect("open session");

    // 1. Live decision for session_key 77 -> worker 501 (lease 10), dispatched.
    let mut live_ask = Box::pin(link.ask(request(30), WAIT));
    assert!(poll(live_ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(30)));
    let live_decision = Decision {
        leases: vec![Lease {
            id: 10,
            side: Side::Single.into(),
            session_key: 77,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: 501,
                dp_rank: 0,
                ..Target::default()
            }],
        })),
        ..Decision::default()
    };
    peer.answer(
        30,
        WELCOME_TERM,
        decide_answer::Answer::Decision(live_decision),
    );
    let _ = within(live_ask).await.expect("live decision");
    let dispatched = |lease_id| {
        gateway_frame::Frame::Dispatched(Dispatched {
            lease_id,
            target_index: 0,
            side: Side::Single.into(),
            since_decision_micros: 10,
        })
    };
    assert_eq!(
        link.queue_dispatched_on_session(session, dispatched(10)),
        Ok(())
    );
    let _ = within(peer.reports.next())
        .await
        .expect("live dispatch sent");

    // 2. Mirror decision for the SAME session_key 77 -> shadow worker 602 (lease 11), dispatched.
    let mirror_req = DecideRequest {
        mirror: true,
        ..request(31)
    };
    let mut mirror_ask = Box::pin(link.ask(mirror_req.clone(), WAIT));
    assert!(poll(mirror_ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(mirror_req));
    let mirror_decision = Decision {
        leases: vec![Lease {
            id: 11,
            side: Side::Single.into(),
            session_key: 77,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: 602,
                dp_rank: 0,
                ..Target::default()
            }],
        })),
        ..Decision::default()
    };
    peer.answer(
        31,
        WELCOME_TERM,
        decide_answer::Answer::Decision(mirror_decision),
    );
    let _ = within(mirror_ask).await.expect("mirror decision");
    assert_eq!(
        link.queue_dispatched_on_session(session, dispatched(11)),
        Ok(())
    );
    let sent_mirror_disp = within(peer.reports.next())
        .await
        .expect("mirror dispatch still forwarded on open session");
    assert!(matches!(
        sent_mirror_disp.frame,
        Some(gateway_frame::Frame::Dispatched(ref d)) if d.lease_id == 11
    ));

    // 3. Reconnect Hello pages list live lease 10 normally (chosen = false) and mirror lease 11 as
    // chosen with session_key = 0 (so a same-leader reconnect reconciles it while a new leader
    // reads and never restores it as live), and keep pin 77 pointing to live worker 501.
    let hello_frames = link.shared.hello(GATEWAY, LEADER_TERM, PROTOCOL_VERSION);
    let mut lease_rows: Vec<(u64, bool, u64)> = hello_frames
        .iter()
        .filter_map(|f| match &f.frame {
            Some(gateway_frame::Frame::HelloPage(page)) => {
                Some(page.leases.iter().filter_map(|l| {
                    l.lease
                        .as_ref()
                        .map(|lease| (lease.id, l.chosen, lease.session_key))
                }))
            }
            _ => None,
        })
        .flatten()
        .collect();
    lease_rows.sort_unstable();
    assert_eq!(
        lease_rows,
        vec![(10, false, 77), (11, true, 0)],
        "HelloPage must list live lease 10 normally and mirror lease 11 as chosen with session_key 0"
    );
    let pin_workers: Vec<u64> = hello_frames
        .iter()
        .filter_map(|f| match &f.frame {
            Some(gateway_frame::Frame::HelloPage(page)) => Some(
                page.pins
                    .iter()
                    .filter(|p| p.key == 77)
                    .map(|p| p.worker_id),
            ),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        pin_workers,
        vec![501],
        "mirror dispatch must not overwrite live pin 77 -> 501"
    );
}

#[tokio::test(start_paused = true)]
async fn a_mirror_completion_queued_before_reconnect_is_replayed_and_hello_still_omits_mirror() {
    use crate::service::proto::{Dispatched, Pick};

    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;
    let link = peer.link.clone();
    let session = link.session().expect("open session");

    let mirror_req = DecideRequest {
        mirror: true,
        ..request(40)
    };
    let mut ask = Box::pin(link.ask(mirror_req.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(mirror_req));
    let decision = Decision {
        leases: vec![Lease {
            id: 21,
            side: Side::Single.into(),
            session_key: 77,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: 602,
                dp_rank: 0,
                ..Target::default()
            }],
        })),
        ..Decision::default()
    };
    peer.answer(40, WELCOME_TERM, decide_answer::Answer::Decision(decision));
    let _ = within(ask).await.expect("mirror decision");

    let disp = gateway_frame::Frame::Dispatched(Dispatched {
        lease_id: 21,
        target_index: 0,
        side: Side::Single.into(),
        since_decision_micros: 10,
    });
    assert_eq!(link.queue_dispatched_on_session(session, disp), Ok(()));
    let _ = within(peer.reports.next()).await.expect("dispatch sent");

    // Queue Completed (with `single = false`, as `Link`'s public report path sends) while the peer
    // stops reading, then drop the session and reconnect.
    link.shared.report(completed(21), false);
    let old = peer.redial_speaking(4, 4);
    drop(old);
    let hello_frame = within(peer.reports.next()).await.expect("reconnect Hello");
    assert!(
        matches!(
            hello_frame.frame,
            Some(gateway_frame::Frame::Hello(ref h)) if h.lease_count == 0 && h.pin_count == 0
        ),
        "Hello must omit mirror leases and pins, got {hello_frame:?}"
    );

    // The unread mirror Completed report must replay on the new session (converted to
    // Released(Expired) when late) so the controller does not strand the shadow worker.
    let replayed = within(peer.reports.next())
        .await
        .expect("unread mirror completion must replay after reconnect");
    assert!(
        matches!(
            replayed.frame,
            Some(gateway_frame::Frame::Released(ref r))
                if matches!(r.what, Some(released::What::LeaseId(21)))
        ),
        "expected replayed Released(21), got {replayed:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_link_holding_only_a_running_mirror_lists_it_chosen_on_reconnect_hello() {
    use crate::service::proto::{Dispatched, Pick};

    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;
    let link = peer.link.clone();
    let session = link.session().expect("open session");

    let mirror_req = DecideRequest {
        mirror: true,
        ..request(41)
    };
    let mut ask = Box::pin(link.ask(mirror_req.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(mirror_req));
    let decision = Decision {
        leases: vec![Lease {
            id: 22,
            side: Side::Single.into(),
            session_key: 88,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: 602,
                dp_rank: 0,
                ..Target::default()
            }],
        })),
        ..Decision::default()
    };
    peer.answer(41, WELCOME_TERM, decide_answer::Answer::Decision(decision));
    let _ = within(ask).await.expect("mirror decision");
    let disp = gateway_frame::Frame::Dispatched(Dispatched {
        lease_id: 22,
        target_index: 0,
        side: Side::Single.into(),
        since_decision_micros: 10,
    });
    assert_eq!(link.queue_dispatched_on_session(session, disp), Ok(()));
    let _ = within(peer.reports.next()).await.expect("dispatch sent");

    // Reconnect while ONLY the running mirror lease is held (no live leases, pins, or tickets).
    let old = peer.redial_speaking(4, 4);
    drop(old);
    let hello_frame = within(peer.reports.next()).await.expect("reconnect Hello");
    assert!(
        matches!(
            hello_frame.frame,
            Some(gateway_frame::Frame::Hello(ref h)) if h.resume && h.lease_count == 1 && h.pin_count == 0
        ),
        "mirror-only reconnect Hello must list the running mirror instead of claiming empty inventory, got {hello_frame:?}"
    );
    let page_frame = within(peer.reports.next()).await.expect("HelloPage");
    assert!(
        matches!(
            page_frame.frame,
            Some(gateway_frame::Frame::HelloPage(ref p))
                if p.last
                    && p.leases.len() == 1
                    && p.leases[0].chosen
                    && p.leases[0].dispatched
                    && p.leases[0].lease.is_some_and(|l| l.id == 22 && l.session_key == 0)
        ),
        "HelloPage must list mirror lease 22 as chosen with session_key 0, got {page_frame:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn an_ask_hands_where_an_encode_requests_items_go() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let encoder = |id| Target {
        id,
        ..Target::default()
    };
    let placed = EncodePlaced {
        encoders: vec![encoder(9), encoder(4)],
        one: false,
        overload_lifted: true,
    };
    let pair = [Side::Prefill, Side::Decode];
    let mut asked = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    peer.answer_beside(1, WELCOME_TERM, decision(8, &pair), Some(placed.clone()));
    let (told, beside) = within(asked).await.expect("the ask's own answer");
    assert_eq!(told.leases.len(), 2);
    assert_eq!(beside, Some(placed.clone()));

    let mut plain = Box::pin(peer.link.ask(request(2), WAIT));
    assert!(poll(plain.as_mut()).is_pending());
    peer.answer(2, WELCOME_TERM, decision(9, &[Side::Single]));
    assert!(matches!(within(plain).await, Ok((_, None))));

    assert!(matches!(
        peer.link.ask(request(3), Duration::ZERO).await,
        Err(DecisionUnavailable::Late)
    ));
    peer.answer_beside(3, WELCOME_TERM, decision(7, &pair), Some(placed));
    assert_eq!(
        within(peer.reports.next()).await.expect("a release").frame,
        Some(release(
            7,
            Side::Unspecified,
            released::Reason::LateDecision
        ))
    );
}

#[tokio::test]
async fn sixty_four_asks_take_their_own_answers_in_reverse_order() {
    let mut peer = Peer::new(u32::from(ASKS));
    let mut asks: Vec<_> = (1..=ASKS)
        .map(|id| Box::pin(peer.link.ask(request(id), WAIT)))
        .collect();
    for ask in &mut asks {
        assert!(poll(ask.as_mut()).is_pending());
    }
    for id in 1..=ASKS {
        assert_eq!(within(peer.requests.next()).await, Some(request(id)));
    }
    for id in (1..=ASKS).rev() {
        peer.answer(id, 4, decision(u64::from(id), &[Side::Single]));
    }
    for (id, ask) in (1..=ASKS).zip(asks) {
        let (answer, _) = within(ask).await.expect("the ask gets a decision");
        assert_eq!(answer.leases[0].id, u64::from(id));
    }
}

#[tokio::test]
async fn a_concurrent_ask_with_the_same_id_sends_nothing() {
    let mut peer = Peer::new(1);
    let mut first = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(first.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    for credit in [0, 1] {
        peer.credit(u64::from(5 + credit), credit);
        peer.at_term(u64::from(5 + credit)).await;
        assert!(matches!(
            poll(Box::pin(peer.link.ask(request(1), WAIT)).as_mut()),
            Poll::Ready(Err(DecisionUnavailable::InFlight))
        ));
        assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    }
    peer.answer(1, 6, decision(11, &[Side::Single]));
    let (first, _) = within(first).await.expect("the original ask is answered");
    assert_eq!(first.leases[0].id, 11);
    let mut again = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(again.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
}

#[tokio::test(start_paused = true)]
async fn the_budget_ends_the_wait_and_the_id_stays_taken_until_its_answer() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let budget = Duration::from_secs(1);
    let step = Duration::from_millis(1);
    let mut first = Box::pin(peer.link.ask(request(1), budget));
    assert!(poll(first.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    advance(budget - step).await;
    assert!(poll(first.as_mut()).is_pending());
    advance(2 * step).await;
    assert!(matches!(
        within(first).await,
        Err(DecisionUnavailable::Late)
    ));

    assert!(matches!(
        poll(Box::pin(peer.link.ask(request(1), budget)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::InFlight))
    ));
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    peer.answer(1, 5, decision(7, &[Side::Single]));
    assert_eq!(
        within(peer.reports.next()).await.expect("a release").frame,
        Some(release(7, Side::Single, released::Reason::LateDecision))
    );
    let mut again = Box::pin(peer.link.ask(request(1), budget));
    assert!(poll(again.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    peer.answer(1, 5, decision(8, &[Side::Single]));
    let (again, _) = within(again).await.expect("the second ask's own answer");
    assert_eq!(again.leases[0].id, 8);

    assert!(matches!(
        poll(Box::pin(peer.link.ask(request(2), Duration::ZERO)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::Late))
    ));
    assert_eq!(within(peer.requests.next()).await, Some(request(2)));
}

#[tokio::test(start_paused = true)]
async fn a_queue_no_asker_reads_is_given_up_by_its_ticket() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let budget = Duration::from_secs(1);
    let queued = |ticket| {
        let queue = Queue {
            ticket,
            max_wait_micros: 1,
        };
        decide_answer::Answer::Decision(Decision {
            outcome: Some(decision::Outcome::Queue(queue)),
            ..Decision::default()
        })
    };
    let answers = [queued(9), queued(0), decision(7, &[Side::Single])];
    for (id, answer) in (1..).zip(answers) {
        let late = within(peer.link.ask(request(id), budget)).await;
        assert!(matches!(late, Err(DecisionUnavailable::Late)), "{late:?}");
        assert_eq!(within(peer.requests.next()).await, Some(request(id)));
        peer.answer(id, 5, answer);
    }
    let given_up = gateway_frame::Frame::Released(Released {
        what: Some(released::What::Ticket(9)),
        reason: released::Reason::LateDecision.into(),
        side: Side::Unspecified.into(),
    });
    let late = release(7, Side::Single, released::Reason::LateDecision);
    for said in [given_up, late] {
        let report = within(peer.reports.next()).await.expect("a release");
        assert_eq!(report.frame, Some(said));
    }
}

#[tokio::test(start_paused = true)]
async fn a_budget_past_the_clocks_range_waits_with_no_bound() {
    let mut peer = Peer::new(1);
    let mut asked = Box::pin(peer.link.ask(request(1), Duration::MAX));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    advance(Duration::from_secs(86_400)).await;
    assert!(poll(asked.as_mut()).is_pending());
    peer.answer(1, 5, decision(7, &[Side::Single]));
    let (answer, _) = within(asked).await.expect("the ask's own answer");
    assert_eq!(answer.leases[0].id, 7);
}

#[tokio::test]
async fn a_wait_with_no_bound_ends_where_its_session_does() {
    let mut peer = Peer::new(1);
    let link = peer.link.clone();
    let mut asked = Box::pin(link.ask(request(1), Duration::MAX));
    assert!(poll(asked.as_mut()).is_pending());
    closes(&link, || drop(peer.decide.take())).await;
    assert!(matches!(
        within(asked).await,
        Err(DecisionUnavailable::Ended)
    ));
    Peer::readers_end(peer.readers).await;
}

#[tokio::test]
async fn answers_without_an_ask_release_each_lease_and_drop_busy() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;

    assert!(matches!(
        peer.link.ask(request(1), Duration::ZERO).await,
        Err(DecisionUnavailable::Late)
    ));
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    peer.answer(1, 4, decision(7, &[Side::Prefill, Side::Decode]));
    assert_eq!(
        within(peer.reports.next()).await.expect("a release").frame,
        Some(release(
            7,
            Side::Unspecified,
            released::Reason::LateDecision
        ))
    );

    let mut dropped = Box::pin(peer.link.ask(request(2), WAIT));
    assert!(poll(dropped.as_mut()).is_pending());
    drop(dropped);
    assert_eq!(within(peer.requests.next()).await, Some(request(2)));
    assert!(matches!(
        poll(Box::pin(peer.link.ask(request(2), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::InFlight))
    ));
    peer.answer(2, 4, decision(8, &[Side::Single]));

    let mut closed = peer
        .link
        .shared
        .begin(request(3), None, 0)
        .expect("the ask is sent");
    closed.answer.close();
    assert_eq!(within(peer.requests.next()).await, Some(request(3)));
    peer.answer(3, 4, decision(9, &[Side::Single]));

    let mut queued = Box::pin(peer.link.ask(request(4), WAIT));
    assert!(poll(queued.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(4)));
    peer.answer(4, 4, decision(10, &[Side::Single]));
    peer.answer(2, 5, decide_answer::Answer::Busy(Busy::default()));
    peer.at_term(5).await;
    drop(queued);
    for id in [8, 9, 10] {
        assert_eq!(
            within(peer.reports.next()).await.expect("a release").frame,
            Some(release(id, Side::Single, released::Reason::LateDecision))
        );
    }
    assert!(poll(Box::pin(peer.reports.next()).as_mut()).is_pending());
    assert!(peer.link.stands());
}

#[tokio::test]
async fn both_streams_raise_the_floor_and_are_fenced_below_it() {
    for stale_session in [true, false] {
        let peer = Peer::new(1);
        peer.controller(5, None);
        peer.at_term(5).await;
        peer.answer(1, 6, decide_answer::Answer::Busy(Busy::default()));
        peer.at_term(6).await;
        let mut asked = Box::pin(peer.link.ask(request(1), WAIT));
        assert!(poll(asked.as_mut()).is_pending());
        closes(&peer.link, || {
            if stale_session {
                peer.controller(5, None);
            } else {
                peer.answer(1, 5, decision(7, &[Side::Single]));
            }
        })
        .await;
        assert!(matches!(
            within(asked).await,
            Err(DecisionUnavailable::Ended)
        ));
        assert!(!peer.link.stands());
        assert_eq!(peer.link.term_floor(), 6);
        assert!(matches!(
            peer.link.ended().as_deref(),
            Some(Error::BelowFloor { term: 5, floor: 6 })
        ));
    }
}

#[tokio::test]
async fn either_stream_end_ends_every_waiter_and_refuses_new_work() {
    for session in [true, false] {
        for clean in [true, false] {
            check_end(session, Some(clean)).await;
        }
        check_end(session, None).await;
    }
}

#[tokio::test]
async fn a_closed_queue_leaves_the_end_to_its_reader() {
    for session in [false, true] {
        let peer = Peer::new(2);
        let mut asked = pin!(peer.link.ask(request(1), WAIT));
        assert!(poll(asked.as_mut()).is_pending());
        if session {
            drop(peer.reports);
            peer.link.queue_frame(gone(7));
        } else {
            drop(peer.requests);
            for _ in 0..2 {
                assert!(matches!(
                    peer.link.ask(request(2), WAIT).await,
                    Err(DecisionUnavailable::Ended)
                ));
            }
        }
        assert!(peer.link.stands(), "the reader has seen no end");
        assert!(peer.link.ended().is_none());
        assert!(poll(asked.as_mut()).is_pending());

        let status = Status::unavailable("the stream was reset");
        if session {
            peer.controller
                .expect("the controller stream is open")
                .send(Err(status))
                .expect("the session reader takes the status");
        } else {
            peer.decide
                .expect("the decide stream is open")
                .send(Err(status))
                .expect("the decide reader takes the status");
        }
        assert!(matches!(
            within(asked).await,
            Err(DecisionUnavailable::Ended)
        ));
        Peer::readers_end(peer.readers).await;
        assert!(matches!(
            peer.link.ended().as_deref(),
            Some(Error::Status(status))
                if status.code() == Code::Unavailable
                    && status.message() == "the stream was reset"
        ));
    }
}

async fn check_end(session: bool, closed: Option<bool>) {
    let mut peer = Peer::new(2);
    let link = peer.link.clone();
    let mut first = Box::pin(link.ask(request(1), WAIT));
    let mut second = Box::pin(link.ask(request(2), WAIT));
    assert!(poll(first.as_mut()).is_pending());
    assert!(poll(second.as_mut()).is_pending());
    let end = || match (session, closed) {
        (true, Some(true)) => drop(peer.controller.take()),
        (false, Some(true)) => drop(peer.decide.take()),
        (true, Some(false)) => peer
            .controller
            .as_ref()
            .expect("the controller stream is open")
            .send(Err(Status::unavailable("session ended")))
            .expect("the session reader takes the status"),
        (false, Some(false)) => peer
            .decide
            .as_ref()
            .expect("the decide stream is open")
            .send(Err(Status::unavailable("decide ended")))
            .expect("the decide reader takes the status"),
        (true, None) => peer.controller(
            5,
            Some(controller_frame::Frame::NotLeader(NotLeader {
                leader_address: "replica-b:9000".to_owned(),
                ..NotLeader::default()
            })),
        ),
        (false, None) => peer.answer(
            1,
            5,
            decide_answer::Answer::Busy(Busy {
                reason: busy::Reason::NotLeader.into(),
                ..Busy::default()
            }),
        ),
    };
    closes(&link, end).await;
    assert!(matches!(
        within(first).await,
        Err(DecisionUnavailable::Ended)
    ));
    assert!(matches!(
        within(second).await,
        Err(DecisionUnavailable::Ended)
    ));
    Peer::readers_end(peer.readers).await;
    assert!(!peer.link.stands());
    let ended = peer.link.ended().expect("an ended link says why");
    let said = match (session, closed, &*ended) {
        (_, Some(clean), Error::Status(status)) => {
            let (code, message) = match (clean, session) {
                (true, true) => (Code::Ok, SESSION_ENDED),
                (true, false) => (Code::Ok, DECIDE_ENDED),
                (false, true) => (Code::Unavailable, "session ended"),
                (false, false) => (Code::Unavailable, "decide ended"),
            };
            status.code() == code && status.message() == message
        }
        (true, None, Error::NotLeader(address)) => address == "replica-b:9000",
        (false, None, Error::NotLeader(address)) => address.is_empty(),
        _ => false,
    };
    assert!(said, "session {session}, closed {closed:?}: {ended:?}");
    assert!(matches!(
        poll(Box::pin(peer.link.ask(request(3), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::Ended))
    ));
    assert!(matches!(
        peer.link.ask(DecideRequest::default(), WAIT).await,
        Err(DecisionUnavailable::Ended)
    ));
    peer.link.queue_frame(gone(7));
    assert_eq!(peer.link.frames_dropped(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_link_watch_open_has_the_answer_bound() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let peer = Peer::over(1, endpoint);
    let open = peer.link.watch_workers(WatchWorkersRequest::default());
    let opened = timeout(3 * WAIT, open)
        .await
        .expect("the watch's open ends inside its room");
    assert!(
        matches!(
            opened,
            Err(Error::NoAnswer {
                what: "the watch's open",
                wait: WAIT
            })
        ),
        "{opened:?}"
    );
    assert!(peer.link.stands());
}

#[tokio::test]
async fn an_ended_link_lets_its_channel_go_and_refuses_a_watch() {
    use tokio::io::AsyncReadExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let peer = Peer::over(1, endpoint);
    let link = peer.link.clone();
    let (accepted, unanswered) = {
        let open = pin!(link.watch_workers(WatchWorkersRequest::default()));
        tokio::join!(
            timeout(WAIT, listener.accept()),
            timeout(Duration::from_millis(200), open)
        )
    };
    assert!(unanswered.is_err(), "the listener answers nothing");
    let (mut connection, _) = accepted
        .expect("the channel dials inside the wait")
        .expect("the channel dialed the listener");

    closes(&link, || peer.controller(LEADER_TERM - 1, None)).await;
    let mut sent = Vec::new();
    let closed = timeout(WAIT, connection.read_to_end(&mut sent)).await;
    assert!(
        closed.is_ok(),
        "the connection stays open behind an ended link"
    );
    let refused = link.watch_workers(WatchWorkersRequest::default()).await;
    assert!(matches!(refused, Err(Error::LinkEnded)), "{refused:?}");
}

#[tokio::test]
async fn dropping_the_last_clone_closes_both_streams_and_stops_both_readers() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    drop(peer.link);
    assert!(link.stands());
    link.queue_frame(gone(7));
    assert!(matches!(
        link.ask(request(1), Duration::ZERO).await,
        Err(DecisionUnavailable::Late)
    ));
    drop(link);

    assert_eq!(within(peer.reports.next()).await, None);
    assert_eq!(within(peer.requests.next()).await, None);
    Peer::readers_end(peer.readers).await;
}

#[tokio::test]
async fn reports_made_with_no_session_ride_the_next_one_in_their_order() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let held = peer.link.clone();
    peer.end_session().await;
    assert!(!held.stands());
    held.queue_frame(gone(7));
    held.queue_frame(gone(3));

    drop(peer.redial(1));
    assert!(held.stands() && held.ended().is_none());
    peer.read_hello().await;
    held.queue_frame(gone(9));
    for (seq, lease) in [(2, 7), (3, 3), (4, 9)] {
        let said = within(peer.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(gone(lease))));
    }
    assert_eq!(held.frames_dropped(), 0);
}

/// The controller reads a completion as an outcome of the instant it arrives, so one that waited
/// past the grace period goes as an expired release.
#[tokio::test(start_paused = true)]
async fn a_completion_that_waited_past_the_grace_period_is_said_as_an_expired_release() {
    let step = Duration::from_millis(1);
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(completed(1));
    link.queue_frame(gone(2));
    advance(step).await;
    link.queue_frame(completed(3));
    advance(GRACE - step).await;

    drop(peer.redial(1));
    peer.read_hello().await;
    let expired = release(1, Side::Single, released::Reason::Expired);
    for said in [expired, gone(2), completed(3)] {
        let report = within(peer.reports.next()).await.expect("a report");
        assert_eq!(report.frame, Some(said));
    }
    assert_eq!(link.frames_dropped(), 0);
}

#[tokio::test]
async fn a_line_past_its_bound_drops_its_oldest_and_counts_it() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    let bound = u64::try_from(LINE).expect("the bound fits");
    for lease in 0..=bound {
        link.queue_frame(gone(lease));
    }
    assert_eq!(link.frames_dropped(), 1);

    drop(peer.redial(1));
    link.queue_frame(gone(bound + 1));
    assert!(link.stands());
    peer.read_hello().await;
    let oldest = within(peer.reports.next()).await.expect("a report");
    assert_eq!(oldest.frame, Some(gone(1)));
    assert_eq!(link.frames_dropped(), 1);
}

/// A full queue ends the session, and the report that met it is the next session's first.
#[tokio::test]
async fn a_report_that_meets_a_full_queue_waits_for_the_next_session() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    closes(&link, || link.queue_frame(gone(8))).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));

    drop(peer.redial(1));
    peer.read_hello().await;
    let first = within(peer.reports.next()).await.expect("a report");
    assert_eq!(first.frame, Some(gone(8)));
    assert_eq!(link.frames_dropped(), 0);
}

fn told(id: u64) -> gateway_frame::Frame {
    completed(id | (1 << 63))
}

async fn sent(peer: &mut Peer, count: usize) -> Vec<Option<gateway_frame::Frame>> {
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let next = within(peer.reports.next()).await.expect("a frame");
        frames.push(next.frame);
    }
    frames
}

async fn stated(peer: &mut Peer) -> u64 {
    let first = within(peer.reports.next()).await.expect("the hello");
    match first.frame {
        Some(gateway_frame::Frame::Hello(hello)) => Some(hello.generation),
        _ => None,
    }
    .expect("the first frame is a hello")
}

#[tokio::test]
async fn a_link_with_only_an_acknowledged_generation_does_not_guess_the_settings() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    peer.link.spec_ack(7, Ok(()));
    drop(peer.redial(1));
    let first = within(peer.reports.next()).await.expect("the next hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame must be a hello");
    };
    assert_eq!(hello.generation, 7);
    assert!(hello.settings_digest.is_empty());
}

const BREAKER: gateway_veto::Kind = gateway_veto::Kind::Breaker;
const HALF_MINUTE: Duration = Duration::from_secs(30);

fn opening(link: &Link) -> (SessionPlace<'_>, Pin<Box<dyn Stream<Item = GatewayFrame>>>) {
    opening_under(link, 0)
}

fn opening_under(
    link: &Link,
    offered: u32,
) -> (SessionPlace<'_>, Pin<Box<dyn Stream<Item = GatewayFrame>>>) {
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (request, _) = mpsc::unbounded_channel();
    let endpoint = Endpoint::from_static(NOWHERE);
    let shared = &link.shared;
    let (seat, floor) = shared.seat(stub(endpoint), LEADER_TERM, report, request);
    let first = shared.hello(GATEWAY, floor, offered);
    let frames = Box::pin(shared.session_frames(seat.session(), first, reports));
    (seat, frames)
}

fn listed(first: Option<GatewayFrame>) -> Vec<(u64, gateway_veto::Kind, u32)> {
    let Some(gateway_frame::Frame::Hello(hello)) = first.and_then(|first| first.frame) else {
        panic!("the session's first frame is no hello");
    };
    assert_eq!(
        usize::try_from(hello.veto_count).ok(),
        Some(hello.vetoes.len())
    );
    let mut listed: Vec<_> = hello
        .vetoes
        .iter()
        .map(|veto| (veto.worker_id, veto.kind(), veto.remaining_micros))
        .collect();
    listed.sort_unstable();
    listed
}

fn again(id: u8) -> DecideRequest {
    DecideRequest {
        again: true,
        ..request(id)
    }
}

#[tokio::test(start_paused = true)]
async fn a_link_bears_the_key_of_the_subject_its_welcome_echoes() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let link = Link::idle();
    assert_eq!(link.gateway(), None);
    let dialed = link.redial(endpoint.clone(), "gateway-a").await;
    assert!(matches!(dialed, Err(Error::NoAnswer { .. })), "{dialed:?}");
    assert_eq!(link.gateway(), None, "no session started");

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let (own, other) = (gateway_id(GATEWAY), gateway_id("gateway-b"));
    assert_ne!(own, other);
    assert_ne!(own, GatewayId::LOCAL);
    assert_eq!(link.gateway(), Some(own));
    let dialed = link.redial(endpoint, "gateway-b").await;
    assert!(matches!(dialed, Err(Error::NoAnswer { .. })), "{dialed:?}");
    assert!(link.stands(), "a dial that failed lets no session go");
    assert_eq!(link.gateway(), Some(own), "the standing session's key");

    drop(peer.redial_as(1, Some("gateway-b")));
    assert_eq!(link.gateway(), Some(other), "the next session's subject");
    drop(peer.redial_as(1, Some("")));
    assert_eq!(link.gateway(), None, "a principal with no subject");
    drop(peer.redial_as(1, Some(GATEWAY)));
    assert_eq!(link.gateway(), Some(own));
    drop(peer.redial_as(1, None));
    assert_eq!(link.gateway(), None, "a welcome that echoes no principal");
}

#[tokio::test]
async fn a_hashing_push_takes_the_place_of_the_block_sizes_its_welcome_told() {
    let of = |model: &str, block_size, kind: HashKind| ModelHashing {
        model: model.to_owned(),
        block_size,
        kind: kind.into(),
        seed_rule: String::new(),
    };
    let pushed = |term, models| ControllerFrame {
        term,
        frame: Some(controller_frame::Frame::Hashing(HashingPush { models })),
        ..ControllerFrame::default()
    };
    let mut peer = Peer::hashing(
        1,
        vec![
            of("kept", 256, HashKind::Token),
            of("gone", 16, HashKind::Unspecified),
            of("text-only", 64, HashKind::Text),
            of("zero", 0, HashKind::Token),
            of("", 32, HashKind::Token),
        ],
    );
    let link = peer.link.clone();
    let told = |model| link.hashing_block_size(model);
    assert_eq!(
        (told("kept"), told("gone"), told("text-only"), told("zero")),
        (Some(256), Some(16), None, None)
    );
    let first = link.shared.state().session;

    link.shared.read_session(
        first,
        pushed(
            WELCOME_TERM,
            vec![
                of("kept", 64, HashKind::Token),
                of("new", 32, HashKind::Unspecified),
            ],
        ),
    );
    assert_eq!(
        (told("kept"), told("gone"), told("new")),
        (Some(64), None, Some(32))
    );
    link.shared
        .read_session(first, pushed(WELCOME_TERM + 1, Vec::new()));
    assert_eq!((told("kept"), told("new")), (None, None));

    // Below-floor push must end the session without overwriting told sizes.
    link.shared.read_session(
        first,
        pushed(WELCOME_TERM + 2, vec![of("kept", 128, HashKind::Token)]),
    );
    assert_eq!(told("kept"), Some(128));
    link.shared.read_session(
        first,
        pushed(WELCOME_TERM, vec![of("kept", 16, HashKind::Token)]),
    );
    assert_eq!(told("kept"), Some(128));
    assert!(!link.stands());

    drop(peer.redial(1));
    assert_eq!(told("kept"), None);
    link.shared.read_session(
        first,
        pushed(WELCOME_TERM + 3, vec![of("kept", 64, HashKind::Token)]),
    );
    assert_eq!(told("kept"), None);
    assert!(link.stands());
}

thread_local! {
    static AT_THE_MAKING: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AT_THE_CLOSE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(super) fn run_at_the_making() {
    if let Some(step) = AT_THE_MAKING.with(RefCell::take) {
        step();
    }
}

pub(super) fn run_at_the_close() {
    if let Some(step) = AT_THE_CLOSE.with(RefCell::take) {
        step();
    }
}

fn taken_at_the_making(link: &Link) -> Rc<Cell<Option<bool>>> {
    const TICK: Duration = Duration::from_millis(1);
    let (taken, lock) = (Rc::new(Cell::new(None)), link.clone());
    let told = Rc::clone(&taken);
    let step = move || {
        let taker = std::thread::spawn(move || drop(lock.shared.state()));
        let mut waited = Duration::ZERO;
        while !taker.is_finished() && waited < WAIT {
            std::thread::sleep(TICK);
            waited += TICK;
        }
        told.set(Some(taker.is_finished()));
    };
    AT_THE_MAKING.with(|at| *at.borrow_mut() = Some(Box::new(step)));
    taken
}

#[tokio::test]
async fn a_links_block_sizes_are_made_with_its_lock_free() {
    let sized = |block_size| {
        vec![ModelHashing {
            model: "model".to_owned(),
            block_size,
            ..ModelHashing::default()
        }]
    };
    let link = Link::idle();
    let taken = taken_at_the_making(&link);
    let told = Welcome {
        hashing: sized(16),
        ..welcome(1, Duration::ZERO)
    };
    let _peer = Peer::session(link.clone(), Endpoint::from_static(NOWHERE), told);
    assert_eq!(taken.get(), Some(true), "welcome built outside lock");
    assert_eq!(link.hashing_block_size("model"), Some(16));

    let taken = taken_at_the_making(&link);
    let first = link.shared.state().session;
    let push = ControllerFrame {
        term: WELCOME_TERM,
        frame: Some(controller_frame::Frame::Hashing(HashingPush {
            models: sized(64),
        })),
        ..ControllerFrame::default()
    };
    link.shared.read_session(first, push);
    assert_eq!(taken.get(), Some(true), "push built outside lock");
    assert_eq!(link.hashing_block_size("model"), Some(64));
}

#[tokio::test]
async fn dispatched_on_session_records_known_lease_and_rejects_full_or_stale_without_replay() {
    use crate::service::{
        client::SessionGone,
        proto::{Dispatched, Pick},
        protocol::PROTOCOL_VERSION,
    };

    let frame = |lease_id| {
        gateway_frame::Frame::Dispatched(Dispatched {
            lease_id,
            target_index: 0,
            side: Side::Single.into(),
            since_decision_micros: 0,
        })
    };

    let idle = Link::idle();
    assert_eq!(
        idle.queue_dispatched_on_session(1, frame(1)),
        Err(SessionGone::Closed)
    );

    let mut peer = Peer::speaking(2, PROTOCOL_VERSION);
    let link = peer.link.clone();
    let first = link.session().expect("first session");
    peer.read_hello().await;

    // Register a known lease with a session key so record_dispatched records both lease and pin.
    let mut ask = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    let decision = Decision {
        leases: vec![Lease {
            id: 10,
            side: Side::Single.into(),
            session_key: 77,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: 501,
                dp_rank: 1,
                ..Target::default()
            }],
        })),
        ..Decision::default()
    };
    peer.answer(1, WELCOME_TERM, decide_answer::Answer::Decision(decision));
    let _ = within(ask).await.expect("decision arrives");

    assert_eq!(link.queue_dispatched_on_session(first, frame(10)), Ok(()));
    let sent = within(peer.reports.next()).await.expect("dispatched frame");
    assert!(matches!(
        sent.frame,
        Some(gateway_frame::Frame::Dispatched(ref d)) if d.lease_id == 10
    ));
    let hello_frames = link.shared.hello(GATEWAY, LEADER_TERM, PROTOCOL_VERSION);
    let has_dispatched_lease = hello_frames.iter().any(|f| match &f.frame {
        Some(gateway_frame::Frame::HelloPage(page)) => page.leases.iter().any(|l| {
            l.lease.as_ref().is_some_and(|lease| lease.id == 10)
                && l.dispatched
                && l.worker_id == 501
        }),
        _ => false,
    });
    let has_pin = hello_frames.iter().any(|f| match &f.frame {
        Some(gateway_frame::Frame::HelloPage(page)) => page
            .pins
            .iter()
            .any(|p| p.key == 77 && p.worker_id == 501 && p.dp_rank == 1),
        _ => false,
    });
    assert!(
        has_dispatched_lease,
        "known lease must be marked dispatched"
    );
    assert!(has_pin, "known lease dispatch must record its session pin");

    // Replacing the session makes `first` stale; the frame must be rejected, not queued.
    let _old = peer.redial(2);
    peer.read_hello().await;
    let second = link.session().expect("second session");
    assert_ne!(first, second);
    assert_eq!(
        link.queue_dispatched_on_session(first, frame(11)),
        Err(SessionGone::Changed)
    );

    // A full report channel closes the session with FrameQueueFull and drops the frame without replay.
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    closes(&link, || {
        assert_eq!(
            link.queue_dispatched_on_session(second, frame(99)),
            Err(SessionGone::Closed)
        );
    })
    .await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    drop(peer.redial(2));
    peer.read_hello().await;
    let mut next_report = Box::pin(peer.reports.next());
    assert!(
        poll(next_report.as_mut()).is_pending(),
        "rejected Dispatched must not replay after redial"
    );
}

#[tokio::test]
async fn tried_engines_ask_respects_welcome_capability_and_in_range_guards() {
    use crate::service::{
        proto::Demands,
        protocol::{frame_ranges::MAX_TRIED_ENGINES, PROTOCOL_VERSION},
    };

    let native_with_tried = |id, tried| DecideRequest {
        demands: Some(Demands {
            native_realtime: true,
            ..Demands::default()
        }),
        tried_engines: tried,
        ..request(id)
    };

    // Welcome with supports_tried_engines == false refuses unsent and keeps the link standing.
    let link = Link::idle();
    let told = Welcome {
        protocol: PROTOCOL_VERSION,
        supports_tried_engines: false,
        ..welcome(2, Duration::ZERO)
    };
    let mut peer = Peer::session(link.clone(), Endpoint::from_static(NOWHERE), told);
    let refused = link.ask(native_with_tried(1, vec![42]), WAIT).await;
    assert!(
        matches!(
            refused,
            Err(DecisionUnavailable::Unsent(Error::OutOfRange(
                "tried_engines"
            )))
        ),
        "unsupported welcome must reject tried_engines unsent: {refused:?}"
    );
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    assert!(link.stands() && link.ended().is_none());

    // Welcome with supports_tried_engines == true forwards valid tried_engines unchanged.
    let link_ok = Link::idle();
    let told_ok = Welcome {
        protocol: PROTOCOL_VERSION,
        supports_tried_engines: true,
        ..welcome(4, Duration::ZERO)
    };
    let mut peer_ok = Peer::session(link_ok.clone(), Endpoint::from_static(NOWHERE), told_ok);
    let valid = native_with_tried(2, vec![42, 99]);
    let mut ask = Box::pin(link_ok.ask(valid.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    assert_eq!(within(peer_ok.requests.next()).await, Some(valid));

    // Each client-side in_range violation is refused unsent without tearing down the link.
    let invalid_cases = [
        native_with_tried(3, (1..=(MAX_TRIED_ENGINES as u64 + 1)).collect()),
        DecideRequest {
            tried_engines: vec![42],
            ..request(4)
        },
        DecideRequest {
            facts: Some(RequestFacts {
                phase: FramePhase::Prefill.into(),
                ..RequestFacts::default()
            }),
            ..native_with_tried(5, vec![42])
        },
        DecideRequest {
            facts: Some(RequestFacts {
                phase: FramePhase::Encode.into(),
                ..RequestFacts::default()
            }),
            encode: Some(EncodeItems {
                keys: vec![Identity::default()],
                ..EncodeItems::default()
            }),
            ..native_with_tried(6, vec![42])
        },
        DecideRequest {
            decode_of: Some(9),
            ..native_with_tried(7, vec![42])
        },
        DecideRequest {
            decode_later: true,
            ..native_with_tried(8, vec![42])
        },
    ];
    for wrong in invalid_cases {
        let refused = link_ok.ask(wrong, WAIT).await;
        assert!(
            matches!(
                refused,
                Err(DecisionUnavailable::Unsent(Error::OutOfRange(
                    "tried_engines"
                )))
            ),
            "invalid tried_engines frame must fail unsent: {refused:?}"
        );
    }
    assert!(poll(Box::pin(peer_ok.requests.next()).as_mut()).is_pending());
    assert!(link_ok.stands() && link_ok.ended().is_none());
}
