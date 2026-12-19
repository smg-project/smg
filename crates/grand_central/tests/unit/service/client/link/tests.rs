// The leases a link holds for its host, and the pages its hello sends.
mod leases;

use std::{
    cell::{Cell, RefCell},
    future::Future,
    mem,
    pin::{pin, Pin},
    rc::Rc,
    task::{Context, Poll, Waker},
};

use prost::{length_delimiter_len, Message as _};
use rustc_hash::FxHashSet;
use tokio::{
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
            Credit, DecideAnswer, EncodeItems, GatewayFrame, GatewayVeto, HashingPush, Header,
            HelloPage, Identity, Lease, LeaseAssertion, ModelHashing, NotLeader,
            Phase as FramePhase, Principal as Echoed, Queue, Released, RequestFacts, Side, SpecAck,
            Target,
        },
        protocol::frame_ranges::VETOES_MAX,
    },
    tracking::lease::REMEMBERED_FOR,
};

mod asked_again;
mod breaker_tells;
mod counts;
mod documents;
mod sessions;
mod tells;
mod vetoes;

const WAIT: Duration = Duration::from_secs(5);
const LEADER_TERM: u64 = 3;
const WELCOME_TERM: u64 = 4;
const ASKS: u8 = 64;
/// The grace period a patient peer's welcome tells.
const GRACE: Duration = Duration::from_secs(10);
const GATEWAY: &str = "gateway";
/// An address no test dials.
const NOWHERE: &str = "http://127.0.0.1:1";

/// One change of a request's facts.
type Edit = fn(&mut RequestFacts);

pub(crate) struct Peer {
    pub(crate) link: Link,
    pub(crate) reports: Pin<Box<dyn Stream<Item = GatewayFrame>>>,
    pub(crate) requests: Pin<Box<dyn Stream<Item = DecideRequest>>>,
    controller: Option<mpsc::UnboundedSender<Result<ControllerFrame, Status>>>,
    decide: Option<mpsc::UnboundedSender<Result<DecideAnswer, Status>>>,
    readers: [JoinHandle<()>; 2],
    // The floor the session's hello states.
    floor: u64,
}

impl Peer {
    pub(crate) fn new(window: u32) -> Self {
        Self::over(window, Endpoint::from_static(NOWHERE))
    }

    /// A peer whose welcome carries the given `hashing` list.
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

    /// A peer whose welcome tells a grace period.
    pub(crate) fn patient(window: u32) -> Self {
        let link = Link::idle();
        Self::session(link, Endpoint::from_static(NOWHERE), welcome(window, GRACE))
    }

    /// A patient peer of a build before the count of gateways: neither its
    /// welcome nor a frame it sends by [`Self::plain`] states a count at
    /// all.
    pub(crate) fn older(window: u32) -> Self {
        let link = Link::idle();
        let told = welcome(window, GRACE);
        let offered = told.protocol;
        Self::stating(link, Endpoint::from_static(NOWHERE), told, offered, None)
    }

    /// The grace period that a patient peer's welcome tells.
    pub(crate) fn grace() -> Duration {
        GRACE
    }

    fn over(window: u32, endpoint: Endpoint) -> Self {
        let link = Link::idle();
        Self::session(link, endpoint, welcome(window, Duration::ZERO))
    }

    /// Opens the next session of `link` as a redial does past its
    /// dial, and holds the controller's ends of it. The replica's `Leader`
    /// answer offers the version its welcome picks.
    fn session(link: Link, endpoint: Endpoint, told: Welcome) -> Self {
        let offered = told.protocol;
        Self::offered(link, endpoint, told, offered)
    }

    /// As [`Self::session`], at a replica whose `Leader` answer offers the
    /// protocol version `offered` as its newest, whatever its welcome
    /// picks: behind one address the two can be replicas of two builds.
    /// The welcome states a count of 0, as a controller that holds none
    /// yet writes it.
    pub(crate) fn offered(link: Link, endpoint: Endpoint, told: Welcome, offered: u32) -> Self {
        Self::stating(link, endpoint, told, offered, Some(0))
    }

    /// As [`Self::offered`], under a welcome whose envelope states
    /// `gateways`: a count that can be 0, or no count at all, as a
    /// controller of a build before the field writes it.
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
        shared.welcomed(number, WELCOME_TERM.max(floor), gateways);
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

    /// The link's next session, under a patient welcome. Answers the
    /// peer of the session before it.
    pub(crate) fn redial(&mut self, window: u32) -> Self {
        let link = self.link.clone();
        let next = Self::session(link, Endpoint::from_static(NOWHERE), welcome(window, GRACE));
        mem::replace(self, next)
    }

    /// The link's next session as [`Self::redial`] opens it, under a
    /// welcome that chose the protocol version `protocol`.
    pub(crate) fn redial_speaking(&mut self, window: u32, protocol: u32) -> Self {
        let told = Welcome {
            protocol,
            ..welcome(window, GRACE)
        };
        let next = Self::session(self.link.clone(), Endpoint::from_static(NOWHERE), told);
        mem::replace(self, next)
    }

    /// The link's next session as [`Self::redial`] opens it, under a
    /// welcome that echoes `subject` as its principal's, or no principal.
    pub(crate) fn redial_as(&mut self, window: u32, subject: Option<&str>) -> Self {
        let told = Welcome {
            principal: subject.map(echoed),
            ..welcome(window, GRACE)
        };
        let next = Self::session(self.link.clone(), Endpoint::from_static(NOWHERE), told);
        mem::replace(self, next)
    }

    /// What `link`'s next session sends while `during` runs and its
    /// welcome has not come, the hello first, beside what `during`
    /// answers. The session is seated as [`opening`] seats it, and let go
    /// behind the call: no peer of it is kept.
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

    /// Ends the session by its stream's clean end, and waits for the
    /// link to read it.
    pub(crate) async fn end_session(&mut self) {
        let link = self.link.clone();
        closes(&link, || drop(self.controller.take())).await;
    }

    pub(crate) fn controller(&self, term: u64, frame: Option<controller_frame::Frame>) {
        self.counting(term, 0, frame);
    }

    /// [`Self::controller`], where the frame's envelope states `gateways`
    /// as the controller's count of them. The peer writes the field on
    /// every frame, a 0 too, as a controller that states its count does.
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

    /// [`Self::answer`] with where an encode request's items go beside
    /// the answer (`DecideAnswer.encode`).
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
}

async fn within<T>(future: impl Future<Output = T>) -> T {
    timeout(WAIT, future).await.expect("the wait ends in time")
}

pub(crate) fn poll<T>(future: Pin<&mut impl Future<Output = T>>) -> Poll<T> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

/// The key the link's pages state beside `worker`: the one its keeper told
/// of that worker's row, and 0 where it told none.
pub(crate) fn key_of(link: &Link, worker: WorkerId) -> u64 {
    link.shared.keys.lock().of(worker.0)
}

async fn closes(link: &Link, end: impl FnOnce()) {
    let mut closed = pin!(link.closed());
    assert!(poll(closed.as_mut()).is_pending());
    tokio::join!(biased; within(closed), async { end() });
    assert!(poll(pin!(link.closed())).is_ready());
}

/// A welcome that grants `window` asks and tells `grace` as its grace
/// period. It echoes its session's principal, as a controller's does: the
/// name these cases dial as ([`GATEWAY`]).
fn welcome(window: u32, grace: Duration) -> Welcome {
    Welcome {
        decide_window: window,
        grace_period_ms: u32::try_from(grace.as_millis()).expect("a grace period in range"),
        principal: Some(echoed(GATEWAY)),
        ..Welcome::default()
    }
}

/// The principal a welcome echoes for a session of `subject`.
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

/// Seats a session on `link` whose welcome has not come.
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

/// A frame out of the ranges the controller's check reads would end the
/// stream for every caller: the link's door refuses it by the field,
/// sends nothing, spends no credit and stands.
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
    // A decode call that names lease 0 is refused here too, by its field.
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
    // So is a ticket of 0, and a ticket on a decode call's frame.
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
    // The window of one is whole: the next ask is sent.
    let mut asked = Box::pin(peer.link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
}

/// An ask under the id 1 that states `keys` items on a frame of
/// `phase`.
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

/// The items of an encode request have ranges the controller's check
/// reads too: more keys than the contract bounds, and items on a frame
/// of another phase, on one that states no facts, or beside a lease's
/// decode side. The link's door refuses each by its field, sends
/// nothing, spends no credit and stands. A frame at the bound is sent
/// as it is.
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
    // The window of one is whole: a frame at the bound is sent.
    let whole = with_items(FramePhase::Encode, frame_ranges::MAX_ITEMS);
    let mut asked = Box::pin(peer.link.ask(whole.clone(), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(whole));
}

/// An ask under the id 1 whose frame states `demands` at `phase`.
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

/// A demand's ranges are the controller's check's too, and a demand
/// goes to no controller that reads none. Over a session on protocol 2
/// the link's door refuses, by its name, a part of a demand out of its
/// range, on an encode request's frame as on any other. Over a session
/// on protocol 1, one whose welcome states none, or one on a version the
/// hello did not offer, it refuses every stated demand by `demands`:
/// each of the six parts, stated alone. It refuses a frame that names a
/// decode call's lease there too, by `decode_of`: such a controller may
/// predate that word.
///
/// Each refusal sends nothing, spends no credit and leaves the link
/// standing. Over protocol 2 a demand is sent as it is on a frame of
/// every kind. A message with no part demands nothing, and is sent
/// over any.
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
    // The window of one is whole: a single request's demand is sent.
    let whole = demanding(FramePhase::Single, runtime);
    let mut asked = Box::pin(peer.link.ask(whole.clone(), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(whole));

    // A frame of each other kind states its demand. The kinds are a
    // pair's or a side's alone, a decode call, whatever phase its facts
    // state, and a frame that names its worker. An encode request's frame
    // is sent too, and so is a frame of the encode phase that states no
    // list of items.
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

    // A welcome that states no version, one on 1, and one on a version
    // the hello did not offer.
    for protocol in [0, 1, PROTOCOL_VERSION + 1] {
        let mut peer = Peer::speaking(1, protocol);
        // Each part alone states a demand, and none goes out.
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
        // A frame that names a decode call's lease, and states no demand.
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
        // A message with no part demands nothing: it is sent as it is.
        let none = demanding(FramePhase::Single, Demands::default());
        let mut asked = Box::pin(peer.link.ask(none.clone(), WAIT));
        assert!(poll(asked.as_mut()).is_pending());
        assert_eq!(within(peer.requests.next()).await, Some(none));
    }
}

/// The range of the profile a frame's request names is the controller's
/// check's too: the link's door refuses a name over 256 bytes by its
/// field, sends nothing, spends no credit and stands. A session on
/// protocol 3 is sent a name as it is, the longest one too. A session on
/// an older protocol, or one whose welcome states none, is sent the frame
/// with no name: such a controller reads none, and decides the request by
/// its binding's own profile.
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
    // The window of one is whole: the longest name is sent.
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

/// An encode request's answer says where its items go beside its
/// decision: the ask hands both, the encoders in their order, and an
/// ask of any other request hands nothing beside its decision. Such an
/// answer that comes behind its asker gives back its pair's leases, as
/// any late decision does.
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

    // The first ask's answer is still due. A second ask under its id
    // would take that answer for its own: it is refused, unsent.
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
    // The answer freed the id: the next ask under it goes out, and
    // the answer it gets is its own.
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

/// A queue that no asker reads is given up by its ticket, as a pick is
/// given back by its lease: the ticket would keep its place in its
/// controller's order with no request on it. A queue that names no ticket
/// says nothing: the release of a later answer is the next word.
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

/// A budget past the clock's range sets no deadline: the ask waits
/// however far the clock moves, and takes its answer.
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

/// A wait with no deadline still ends where its session does: the ask
/// answers that the session ended.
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
    // A pair is given back whole, in one frame that names no side.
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
    // The dropped ask's answer is still due: its id stays taken.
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
            // The report waits for the link's next session.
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

/// Ends a link by one stream's clean end, by its status or by the
/// controller's word that it leads no more, and reads what the waiters
/// and the link say of it.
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
    // The link keeps why it ended: a stream's status whole, and the
    // leader's address where the session named one.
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
    // A report made now waits for the link's next session.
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

/// An ended link holds no channel. The connection its channel made
/// closes at the link's end though a clone of the link still stands,
/// and a watch asked of the ended link is refused with no dial.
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
    // The first call on the channel dials it. The listener takes the
    // connection and answers nothing, so the call is left once the
    // connection stands.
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

/// A request in flight holds a clone of the link. What it reports
/// while no session stands waits, and rides the next session ahead of
/// what is reported after.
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

/// The link drops no report by its age: a line that waited well past
/// the grace period is sent whole. The controller would read a
/// completion as an outcome of the instant it arrives, so one that
/// waited past the grace period goes as an expired release.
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

/// A line holds half of a session's queue. Past that it drops its
/// oldest report, and the session that takes a full line has room for
/// the reports made while it sends it.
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
    // No frame is read yet: the session's queue holds the whole line.
    link.queue_frame(gone(bound + 1));
    assert!(link.stands());
    peer.read_hello().await;
    let oldest = within(peer.reports.next()).await.expect("a report");
    assert_eq!(oldest.frame, Some(gone(1)));
    assert_eq!(link.frames_dropped(), 1);
}

/// A full queue ends the session, and the report that met it is the
/// next session's first.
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

/// The tell of a request its host placed itself: a completion under an id
/// of the host's own ([`Link::tell`]).
fn told(id: u64) -> gateway_frame::Frame {
    completed(id | (1 << 63))
}

/// The next `count` frames the session sends, in their order.
async fn sent(peer: &mut Peer, count: usize) -> Vec<Option<gateway_frame::Frame>> {
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let next = within(peer.reports.next()).await.expect("a frame");
        frames.push(next.frame);
    }
    frames
}

/// The generation a session's hello states, read off its first frame.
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

/// Seats a session on `link` whose welcome has not come, as a redial does
/// past its dial, and answers its seat beside the frames it sends: its
/// hello first, then its queue.
fn opening(link: &Link) -> (SessionPlace<'_>, Pin<Box<dyn Stream<Item = GatewayFrame>>>) {
    opening_under(link, 0)
}

/// [`opening`] at a replica whose `Leader` answer offers the protocol
/// version `offered` as its newest.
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

/// The vetoes a hello lists, each by its worker, its kind and the
/// microseconds it has left, in the workers' order. The hello's count is
/// its list's length.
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

/// `request(id)` with the word of an ask sent again.
fn again(id: u8) -> DecideRequest {
    DecideRequest {
        again: true,
        ..request(id)
    }
}

/// A link reads the key of the gateway it is at its controller off the
/// welcome it keeps: the store's key of the subject that welcome echoes,
/// as a controller makes it of a call's principal. A link that never
/// dialed reads none, and a dial that fails moves none, under any name:
/// the dial here reaches a listener that answers nothing. So a link in
/// session keeps its session's key through such a dial under another
/// name. A session welcomed under another subject moves the key. A
/// welcome that echoes no principal, or one with no subject, reads none.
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

/// A `HashingPush` takes the place of the sizes its session's welcome told, whole: a model it
/// lists reads its new size, a model it omits reads none, and an empty push leaves no size. A
/// push its reader held across its session's end tells the next session nothing.
#[tokio::test]
async fn a_hashing_push_takes_the_place_of_the_block_sizes_its_welcome_told() {
    let of = |model: &str, block_size| ModelHashing {
        model: model.to_owned(),
        block_size,
        ..ModelHashing::default()
    };
    let pushed = |models| ControllerFrame {
        term: WELCOME_TERM,
        frame: Some(controller_frame::Frame::Hashing(HashingPush { models })),
        ..ControllerFrame::default()
    };
    let mut peer = Peer::hashing(1, vec![of("kept", 256), of("gone", 16)]);
    let link = peer.link.clone();
    let told = |model| link.hashing_block_size(model);
    assert_eq!((told("kept"), told("gone")), (Some(256), Some(16)));
    let first = link.shared.state().session;

    link.shared
        .read_session(first, pushed(vec![of("kept", 64), of("new", 32)]));
    assert_eq!(
        (told("kept"), told("gone"), told("new")),
        (Some(64), None, Some(32))
    );
    link.shared.read_session(first, pushed(Vec::new()));
    assert_eq!((told("kept"), told("new")), (None, None));

    drop(peer.redial(1));
    link.shared
        .read_session(first, pushed(vec![of("kept", 64)]));
    assert_eq!(told("kept"), None);
    assert!(link.stands());
}

thread_local! {
    /// A case's step, run once in this thread's next making of the block sizes a controller told.
    static AT_THE_MAKING: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Runs and takes away the case's step: the link calls it where it makes the block sizes of a
/// welcome or of a push (`session::hashing_of`).
pub(super) fn run_at_the_making() {
    if let Some(step) = AT_THE_MAKING.with(RefCell::take) {
        step();
    }
}

/// Whether another thread took the lock of `link` in this thread's next making of block sizes.
/// The making's step starts a thread that takes the lock, and waits for it [`WAIT`] at the most:
/// a making under the lock keeps that thread out until it ends. `None` until a making ran.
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

/// A session's start makes its welcome's block sizes, and the reader a push's, while the link's
/// lock is free: every ask and the reader of every answer take that lock, and a list near the
/// frame's bound takes milliseconds to make.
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
    let free = "another thread takes the link's lock while the sizes are made";
    assert_eq!(taken.get(), Some(true), "a welcome's: {free}");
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
    assert_eq!(taken.get(), Some(true), "a push's: {free}");
    assert_eq!(link.hashing_block_size("model"), Some(64));
}
