// The leases a link holds for its host, and the pages its hello sends.
mod leases;

use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};

use tokio::time::{advance, timeout};

use super::*;
use crate::{
    document::spec::MAX_HEADERS,
    service::{
        client::{tests::sized, GrandCentralClient, Principal, MAX_FRAME},
        proto::{
            busy, controller_frame, decide_answer, released, Completed, Credit, EncodeItems,
            Header, Identity, Lease, NotLeader, Phase as FramePhase, Principal as Echoed, Queue,
            Released, RequestFacts, Side, Target,
        },
    },
};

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

    /// A peer whose welcome chose the protocol version `protocol`.
    pub(crate) fn speaking(window: u32, protocol: u32) -> Self {
        let link = Link {
            shared: Shared::new(),
        };
        let told = Welcome {
            protocol,
            ..welcome(window, Duration::ZERO)
        };
        Self::session(link, Endpoint::from_static(NOWHERE), told)
    }

    /// A peer whose welcome tells a grace period.
    pub(crate) fn patient(window: u32) -> Self {
        let link = Link {
            shared: Shared::new(),
        };
        Self::session(link, Endpoint::from_static(NOWHERE), welcome(window, GRACE))
    }

    fn over(window: u32, endpoint: Endpoint) -> Self {
        let link = Link {
            shared: Shared::new(),
        };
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
    pub(crate) fn offered(link: Link, endpoint: Endpoint, told: Welcome, offered: u32) -> Self {
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        let (controller, session) = mpsc::unbounded_channel();
        let (decide, decisions) = mpsc::unbounded_channel();
        let shared = &link.shared;
        let (seat, floor) = shared.seat(stub(endpoint), LEADER_TERM, report, request);
        let number = seat.session;
        let first = shared.hello(GATEWAY, floor, offered);
        let reports = Box::pin(shared.session_frames(number, first, reports));
        let requests = Box::pin(shared.decide_requests(number, requests));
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
        self.controller
            .as_ref()
            .expect("the controller stream is open")
            .send(Ok(ControllerFrame {
                term,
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

/// A tell with no session to take it is dropped: it waits in no line, so
/// the next session's first report is the one a lease said.
#[tokio::test]
async fn a_tell_with_no_session_is_dropped() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.tell(told(1));
    link.queue_frame(gone(7));

    drop(peer.redial(1));
    peer.read_hello().await;
    assert_eq!(sent(&mut peer, 1).await, [Some(gone(7))]);
    assert!(poll(pin!(peer.reports.next())).is_pending());
    assert_eq!(
        link.frames_dropped(),
        0,
        "a dropped tell is counted nowhere"
    );
}

/// A tell takes no slot of the half of a session's queue the reports
/// keep: one slot under half it is taken, at half it is dropped, and the
/// report behind it is taken.
#[tokio::test]
async fn a_tell_gives_way_where_the_queue_holds_half_its_bound() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let under = FRAME_QUEUE / 2 - 1;
    for _ in 0..under {
        link.queue_frame(gone(7));
    }
    link.tell(told(1));
    link.tell(told(2));
    link.queue_frame(gone(9));

    let reports = sent(&mut peer, under).await;
    assert!(reports.iter().all(|report| *report == Some(gone(7))));
    assert_eq!(sent(&mut peer, 2).await, [Some(told(1)), Some(gone(9))]);
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

/// A tell that meets a full queue ends no session and pushes no report
/// out: every report the queue held leaves it.
#[tokio::test]
async fn a_tell_that_meets_a_full_queue_ends_no_session() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    link.tell(told(1));
    assert!(link.stands() && link.ended().is_none());

    let reports = sent(&mut peer, FRAME_QUEUE).await;
    assert!(reports.iter().all(|report| *report == Some(gone(7))));
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

/// A tell that meets a queue whose stream is gone is dropped too, where
/// a report waits for the next session: the link has seen no end yet.
#[tokio::test]
async fn a_tell_that_meets_a_closed_queue_is_dropped() {
    let peer = Peer::new(1);
    let link = peer.link.clone();
    drop(peer.reports);
    link.tell(told(1));
    link.queue_frame(gone(7));
    assert!(link.stands(), "the reader has seen no end");

    let patient = welcome(1, GRACE);
    let mut next = Peer::session(link.clone(), Endpoint::from_static(NOWHERE), patient);
    next.read_hello().await;
    assert_eq!(sent(&mut next, 1).await, [Some(gone(7))]);
    assert!(poll(pin!(next.reports.next())).is_pending());
}

/// A session whose open fails, or whose dial is dropped, takes no
/// report with it and holds no wait: the line stands for the session
/// after.
#[tokio::test]
async fn a_session_that_fails_to_open_takes_no_report_from_the_line() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(gone(7));

    // The dial reached a leader, and it is dropped ahead of a welcome.
    let failed = seated(&link);
    assert!(!link.stands());
    assert!(poll(pin!(link.closed())).is_pending());
    link.queue_frame(gone(3));
    drop(failed);
    assert!(poll(pin!(link.closed())).is_ready());
    link.queue_frame(gone(9));

    drop(peer.redial(1));
    peer.read_hello().await;
    for lease in [7, 3, 9] {
        let said = within(peer.reports.next()).await.expect("a report");
        assert_eq!(said.frame, Some(gone(lease)));
    }
    assert_eq!(link.frames_dropped(), 0);
}

/// A session can start with its frame stream gone: the call was reset
/// behind its welcome. Its queue refuses the waiting reports, and they
/// keep their place in the line for the session after.
#[tokio::test]
async fn a_session_whose_stream_is_gone_at_its_start_leaves_the_line_standing() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.queue_frame(gone(7));
    link.queue_frame(gone(3));

    // The welcome comes for a session whose report queue has no reader.
    let seat = seated(&link);
    let (controller, session) = mpsc::unbounded_channel();
    let (decide, decisions) = mpsc::unbounded_channel();
    let readers = link
        .shared
        .start(
            seat.session,
            welcome(1, GRACE),
            WELCOME_TERM,
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(decisions),
        )
        .expect("the seated session starts");
    drop(seat);
    assert!(link.stands());
    // A report made on that session waits behind them.
    link.queue_frame(gone(9));

    drop(peer.redial(1));
    Peer::readers_end(readers).await;
    drop((controller, decide));
    peer.read_hello().await;
    for lease in [7, 3, 9] {
        let said = within(peer.reports.next()).await.expect("a report");
        assert_eq!(said.frame, Some(gone(lease)));
    }
    assert_eq!(link.frames_dropped(), 0);
}

/// A redial over a session that stands lets it go, as the controller
/// does at the next hello: its waiters end, and its streams send no
/// more.
#[tokio::test]
async fn a_session_that_stands_is_let_go_by_the_next_one() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut asked = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    link.queue_frame(gone(7));

    let mut closed = pin!(link.closed());
    assert!(poll(closed.as_mut()).is_pending());
    let mut first = peer.redial(1);
    within(closed).await;
    assert!(matches!(
        within(asked).await,
        Err(DecisionUnavailable::Ended)
    ));
    assert!(link.stands() && link.ended().is_none());
    // The ask and the report sat in the first session's queues: its
    // streams end ahead of them.
    assert_eq!(within(first.reports.next()).await, None);
    assert_eq!(within(first.requests.next()).await, None);
    Peer::readers_end(first.readers).await;
    peer.read_hello().await;
    link.queue_frame(gone(9));
    let said = within(peer.reports.next()).await.expect("a report");
    assert_eq!((said.seq, said.frame), (2, Some(gone(9))));

    // Until the next welcome the link says why the session ended, and
    // its floor does not fall to the dialed leader's.
    let next = seated(&link);
    assert!(matches!(link.ended().as_deref(), Some(Error::Redialed)));
    assert_eq!(link.term_floor(), WELCOME_TERM);
    drop(next);
    assert!(!link.stands());
}

/// An asker and a reader of a session can outlast it. What they do
/// then reaches nothing of the session after: not an ask under the
/// same id, not its credit, not its floor, not its end. That ask says
/// one thing of the session before it: it is sent again.
#[tokio::test]
async fn what_an_ended_session_left_behind_reaches_nothing_of_the_next() {
    let mut peer = Peer::patient(1);
    let link = peer.link.clone();
    let mut stale = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(stale.as_mut()).is_pending());
    let first = link.shared.state.lock().session;
    peer.end_session().await;

    drop(peer.redial(1));
    let mut asked = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(asked.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(again(1)));

    // The first session's asker leaves, and its readers read on.
    drop(stale);
    let late = |answer| DecideAnswer {
        request_id: vec![1],
        term: WELCOME_TERM,
        answer: Some(answer),
        encode: None,
    };
    let shared = &link.shared;
    shared.read_decide(first, late(decision(7, &[Side::Single])));
    let credit = decide_answer::Answer::Credit(Credit { window: 8 });
    shared.read_decide(first, late(credit));
    let above = ControllerFrame {
        term: WELCOME_TERM + 1,
        ..ControllerFrame::default()
    };
    shared.read_session(first, above);
    Shared::end(shared.state.lock(), first, Error::LinkEnded);
    assert!(link.stands() && link.ended().is_none());
    assert_eq!(link.term_floor(), WELCOME_TERM);
    assert!(poll(asked.as_mut()).is_pending());
    assert!(matches!(
        poll(Box::pin(link.ask(request(2), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::NoCredit))
    ));

    peer.answer(1, WELCOME_TERM, decision(8, &[Side::Single]));
    let (own, _) = within(asked).await.expect("the ask's own answer");
    assert_eq!(own.leases[0].id, 8);
}

/// Two dials at once open their sessions one after the other. A later
/// dial's hello then leaves after the earlier one's welcome, and the
/// controller keeps the session the link keeps.
#[tokio::test(start_paused = true)]
async fn two_dials_at_once_take_their_turns() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let peer = Peer::new(1);
    let link = peer.link.clone();
    let started = Instant::now();
    let (first, second) = tokio::join!(
        link.redial(endpoint.clone(), GATEWAY),
        link.redial(endpoint, GATEWAY)
    );
    // Each dial waits out its own answer bound: side by side they
    // would end together.
    assert!(matches!(first, Err(Error::NoAnswer { .. })), "{first:?}");
    assert!(matches!(second, Err(Error::NoAnswer { .. })), "{second:?}");
    assert_eq!(started.elapsed(), 2 * ANSWER_WAIT);
    // A dial that reached no leader let no session go.
    assert!(link.stands());
}

fn pushed(generation: u64, document: &str) -> controller_frame::Frame {
    controller_frame::Frame::Spec(SpecPush {
        generation,
        document: document.as_bytes().to_vec(),
        format: "yaml".to_owned(),
        ..SpecPush::default()
    })
}

/// The holder's answer to the push of `generation`: taken where
/// `refusal` is empty.
fn acked(generation: u64, refusal: &str) -> gateway_frame::Frame {
    gateway_frame::Frame::SpecAck(SpecAck {
        generation,
        accepted: refusal.is_empty(),
        error: refusal.to_owned(),
    })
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

/// A controller pushes its document over the session. The holder reads
/// the last push, and its answer rides the session that stands.
#[tokio::test]
async fn a_pushed_document_reaches_the_holder_and_its_answer_rides_the_session() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let mut pushes = peer.link.spec_pushes();
    assert!(poll(pin!(pushes.next())).is_pending());

    peer.controller(WELCOME_TERM, Some(pushed(7, "first")));
    let push = within(pushes.next()).await.expect("a push");
    assert_eq!(
        (push.generation, push.document.as_slice()),
        (7, &b"first"[..])
    );
    peer.link.spec_ack(7, Ok(()));
    let said = within(peer.reports.next()).await.expect("the answer");
    assert_eq!(said.frame, Some(acked(7, "")));

    // Two pushes between two reads: the holder reads the later one.
    peer.controller(WELCOME_TERM, Some(pushed(8, "second")));
    peer.controller(WELCOME_TERM + 1, Some(pushed(9, "third")));
    peer.at_term(WELCOME_TERM + 1).await;
    let push = within(pushes.next()).await.expect("a push");
    assert_eq!(push.generation, 9);
    assert!(poll(pin!(pushes.next())).is_pending());
    peer.link.spec_ack(9, Err("no such stage".to_owned()));
    let said = within(peer.reports.next()).await.expect("the answer");
    assert_eq!(said.frame, Some(acked(9, "no such stage")));

    // A reader that comes late reads the last push first.
    let mut late = peer.link.spec_pushes();
    let push = within(late.next()).await.expect("the last push");
    assert_eq!(push.generation, 9);
}

/// Every hello of the link states the generation its holder took last.
/// A refused push moves nothing.
#[tokio::test]
async fn a_hello_states_the_generation_the_holder_took_last() {
    let mut peer = Peer::patient(1);
    assert_eq!(stated(&mut peer).await, 0);
    peer.link.spec_ack(7, Ok(()));
    peer.link.spec_ack(8, Err("no such stage".to_owned()));

    drop(peer.redial(1));
    assert_eq!(stated(&mut peer).await, 7);
}

/// An answer made with no session standing is not sent and does not
/// wait: the next hello states what the holder runs.
#[tokio::test]
async fn an_answer_with_no_session_does_not_wait_for_the_next_one() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.spec_ack(7, Ok(()));
    link.queue_frame(gone(3));

    drop(peer.redial(1));
    assert_eq!(stated(&mut peer).await, 7);
    let said = within(peer.reports.next()).await.expect("a report");
    assert_eq!(said.frame, Some(gone(3)));
    assert_eq!(link.frames_dropped(), 0);
}

/// An answer that meets a full queue ends the session, as a report
/// does. The next hello states the generation.
#[tokio::test]
async fn an_answer_that_meets_a_full_queue_ends_the_session() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    closes(&link, || link.spec_ack(7, Ok(()))).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));

    drop(peer.redial(1));
    assert_eq!(stated(&mut peer).await, 7);
}

const BREAKER: gateway_veto::Kind = gateway_veto::Kind::Breaker;
const LIVENESS: gateway_veto::Kind = gateway_veto::Kind::Liveness;
const HALF_MINUTE: Duration = Duration::from_secs(30);

/// A veto frame as the link says it: a length of zero is a lift.
fn veto_frame(worker: u64, kind: gateway_veto::Kind, for_micros: u32) -> gateway_frame::Frame {
    gateway_frame::Frame::Veto(GatewayVeto {
        worker_id: worker,
        kind: kind.into(),
        for_micros,
        clear: for_micros == 0,
    })
}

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
    let frames = Box::pin(shared.session_frames(seat.session, first, reports));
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

/// A veto rides the session that stands, as one frame with its length. A
/// length of zero lifts it, kept or not. A length past the frame's field
/// is said as the field's most, and one under a microsecond as one. The
/// kind that is none is refused, and nothing is sent.
#[tokio::test]
async fn a_veto_rides_the_session_that_stands_and_a_zero_length_lifts_it() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();

    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    let frame = veto_frame(7, BREAKER, 30_000_000);
    assert_eq!((said.seq, said.frame), (2, Some(frame)));

    let two_hours = Duration::from_secs(7_200);
    link.veto(WorkerId(7), LIVENESS, two_hours).expect("a veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, LIVENESS, u32::MAX)));

    // A length under a microsecond is no lift: zero alone lifts.
    link.veto(WorkerId(7), BREAKER, Duration::from_nanos(1))
        .expect("a veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 1)));

    link.veto(WorkerId(7), BREAKER, Duration::ZERO)
        .expect("a lift");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 0)));
    link.veto(WorkerId(9), BREAKER, Duration::ZERO)
        .expect("a lift of a veto the link does not hold");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(9, BREAKER, 0)));

    let none = gateway_veto::Kind::Unspecified;
    let refused = link.veto(WorkerId(7), none, HALF_MINUTE);
    assert_eq!(refused, Err(VetoRefused::NoKind));
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

/// Every hello of the link lists the vetoes that stand, whole, each with
/// the time it has left. A lifted veto and one whose end passed are in no
/// list. A veto said again stands until the later call's end. No veto
/// waits in the line.
#[tokio::test(start_paused = true)]
async fn every_hello_lists_the_vetoes_that_stand_with_the_time_each_has_left() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let ten_seconds = Duration::from_secs(10);
    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto");
    link.veto(WorkerId(7), LIVENESS, ten_seconds)
        .expect("a veto");
    link.veto(WorkerId(8), BREAKER, HALF_MINUTE)
        .expect("a veto");
    link.veto(WorkerId(9), BREAKER, Duration::from_secs(5))
        .expect("a veto");
    link.veto(WorkerId(8), BREAKER, Duration::ZERO)
        .expect("a lift");
    advance(Duration::from_secs(6)).await;
    link.veto(WorkerId(7), LIVENESS, ten_seconds)
        .expect("a veto said again");

    drop(peer.redial(1));
    let first = within(peer.reports.next()).await;
    let stand = [(7, BREAKER, 24_000_000), (7, LIVENESS, 10_000_000)];
    assert_eq!(listed(first), stand);
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

/// A veto writes the link's table first and finds a queue second. Said
/// with no session, it is sent nowhere and the next hello lists it. Said
/// between a hello's build and its welcome, it follows that hello as a
/// frame. Where that open then fails, the next hello lists it.
#[tokio::test(start_paused = true)]
async fn a_veto_said_ahead_of_a_welcome_follows_the_hello_and_the_next_hello_lists_it() {
    let link = Link {
        shared: Shared::new(),
    };
    link.veto(WorkerId(5), BREAKER, HALF_MINUTE)
        .expect("a veto with no session");

    let (seat, mut frames) = opening(&link);
    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto ahead of the welcome");
    let first = within(frames.next()).await;
    assert_eq!(listed(first), [(5, BREAKER, 30_000_000)]);
    let said = within(frames.next()).await.expect("a frame");
    let frame = veto_frame(7, BREAKER, 30_000_000);
    assert_eq!((said.seq, said.frame), (2, Some(frame)));
    assert!(poll(pin!(frames.next())).is_pending());

    // The open fails: the session is let go with what it queued.
    drop(seat);
    advance(Duration::from_secs(10)).await;
    let (_seat, mut frames) = opening(&link);
    let first = within(frames.next()).await;
    let stand = [(5, BREAKER, 20_000_000), (7, BREAKER, 20_000_000)];
    assert_eq!(listed(first), stand);
}

/// The link holds as many vetoes that stand as a controller keeps for one
/// gateway, and refuses one more: no hello of the link lists more than
/// the controller takes. A veto of a kind that stands and a lift are never
/// refused so. A lift makes room, and so does an end that passed.
#[tokio::test(start_paused = true)]
async fn the_link_holds_no_more_vetoes_than_a_controller_keeps_for_one_gateway() {
    let link = Link {
        shared: Shared::new(),
    };
    let most = u64::try_from(VETOES_MAX).expect("a bound in range");
    for worker in 0..most {
        link.veto(WorkerId(worker), BREAKER, HALF_MINUTE)
            .expect("a veto inside the bound");
    }
    let refused = link.veto(WorkerId(most), BREAKER, HALF_MINUTE);
    assert_eq!(refused, Err(VetoRefused::Full));
    link.veto(WorkerId(3), BREAKER, Duration::from_secs(60))
        .expect("a veto of a kind that stands");
    link.veto(WorkerId(most), BREAKER, Duration::ZERO)
        .expect("a lift");
    let (seat, mut frames) = opening(&link);
    assert_eq!(listed(within(frames.next()).await).len(), VETOES_MAX);
    drop(seat);

    link.veto(WorkerId(4), BREAKER, Duration::ZERO)
        .expect("a lift");
    link.veto(WorkerId(most), BREAKER, HALF_MINUTE)
        .expect("the lift made room");
    let refused = link.veto(WorkerId(most + 1), BREAKER, HALF_MINUTE);
    assert_eq!(refused, Err(VetoRefused::Full));

    advance(Duration::from_secs(31)).await;
    link.veto(WorkerId(most + 1), BREAKER, HALF_MINUTE)
        .expect("the vetoes whose end passed made room");
    let (_seat, mut frames) = opening(&link);
    let stand = [(3, BREAKER, 29_000_000), (most + 1, BREAKER, 30_000_000)];
    assert_eq!(listed(within(frames.next()).await), stand);
}

/// A veto that meets a full queue ends the session, as a report does, and
/// the next hello lists it.
#[tokio::test]
async fn a_veto_that_meets_a_full_queue_ends_the_session_and_the_next_hello_lists_it() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    let said = || {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("a veto the link keeps");
    };
    closes(&link, said).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    drop(peer.redial(1));
    let stand: Vec<_> = listed(within(peer.reports.next()).await)
        .into_iter()
        .map(|(worker, kind, _)| (worker, kind))
        .collect();
    assert_eq!(stand, [(7, BREAKER)]);
}

/// A session whose welcome has not come takes vetoes while its queue keeps
/// the line's room. So every report that waited leaves at its start,
/// behind the most vetoes it took. One veto more lets the session go: its
/// dial fails by the full queue's name, and the next hello lists the veto.
#[tokio::test]
async fn vetoes_ahead_of_a_welcome_leave_the_room_the_line_starts_with() {
    let link = Link {
        shared: Shared::new(),
    };
    for lease in 0..LINE {
        link.queue_frame(gone(u64::try_from(lease).expect("a lease in range")));
    }
    let (seat, _frames) = opening(&link);
    for _ in 0..FRAME_QUEUE - LINE {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("a veto the seated session takes");
    }
    let (_controller, session) = mpsc::unbounded_channel();
    let (_decide, decisions) = mpsc::unbounded_channel();
    let started = link.shared.start(
        seat.session,
        welcome(1, Duration::ZERO),
        WELCOME_TERM,
        UnboundedReceiverStream::new(session),
        UnboundedReceiverStream::new(decisions),
    );
    assert!(started.is_some());
    assert!(link.shared.state.lock().line.is_empty());
    drop(seat);

    let link = Link {
        shared: Shared::new(),
    };
    let (seat, _frames) = opening(&link);
    for _ in 0..=FRAME_QUEUE - LINE {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("a veto the link keeps");
    }
    assert!(!link.shared.state.lock().holds(seat.session));
    let why = link.shared.unstarted(seat.session);
    assert!(matches!(why, Error::FrameQueueFull), "{why:?}");
    drop(seat);
    let (_seat, mut frames) = opening(&link);
    let stand: Vec<_> = listed(within(frames.next()).await)
        .into_iter()
        .map(|(worker, kind, _)| (worker, kind))
        .collect();
    assert_eq!(stand, [(7, BREAKER)]);
}

/// `request(id)` with the word of an ask sent again.
fn again(id: u8) -> DecideRequest {
    DecideRequest {
        again: true,
        ..request(id)
    }
}

/// A session's end leaves two asks with no answer read: one whose asker
/// reads the end, and one whose asker left ahead of its answer. The next
/// ask the link sends under each says so, once. An ask whose answer was
/// read, or released as late, says nothing. Neither does an ask over the
/// session that carried the first one: it is in flight there.
#[tokio::test]
async fn an_ask_a_sessions_end_left_unanswered_says_again_once() {
    let mut peer = Peer::patient(8);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut waits = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(waits.as_mut()).is_pending());
    let mut leaves = Box::pin(link.ask(request(2), WAIT));
    assert!(poll(leaves.as_mut()).is_pending());
    drop(leaves);
    let mut read = Box::pin(link.ask(request(3), WAIT));
    assert!(poll(read.as_mut()).is_pending());
    peer.answer(3, 5, decision(30, &[Side::Single]));
    within(read).await.expect("the answer of the third ask");
    let mut late = Box::pin(link.ask(request(4), WAIT));
    assert!(poll(late.as_mut()).is_pending());
    drop(late);
    peer.answer(4, 5, decision(40, &[Side::Single]));
    assert_eq!(
        within(peer.reports.next()).await.expect("a release").frame,
        Some(release(40, Side::Single, released::Reason::LateDecision))
    );
    assert!(matches!(
        poll(Box::pin(link.ask(request(2), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::InFlight))
    ));
    for id in 1..=4 {
        assert_eq!(within(peer.requests.next()).await, Some(request(id)));
    }

    peer.end_session().await;
    assert!(matches!(
        within(waits).await,
        Err(DecisionUnavailable::Ended)
    ));
    drop(peer.redial(8));
    let mut asks = Vec::new();
    for id in 1..=4 {
        let mut ask = Box::pin(link.ask(request(id), WAIT));
        assert!(poll(ask.as_mut()).is_pending());
        asks.push(ask);
    }
    for sent in [again(1), again(2), request(3), request(4)] {
        assert_eq!(within(peer.requests.next()).await, Some(sent));
    }

    // Once: the ask after the one that said the word says nothing.
    peer.answer(1, 5, decision(10, &[Side::Single]));
    within(asks.remove(0))
        .await
        .expect("the answer of the ask sent again");
    let mut after = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(after.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
}

/// The link keeps a bounded count of the ids a session's end left
/// unanswered: one end that leaves one more than the bound leaves one id
/// with no word. An ask the session refuses keeps its id's word for the
/// next one.
#[tokio::test]
async fn the_link_keeps_a_bounded_count_of_unanswered_ids_and_a_refused_ask_keeps_its_word() {
    let asks = UNANSWERED + 1;
    let window = u32::try_from(asks).expect("a window in range");
    let wide = |number: usize| DecideRequest {
        request_id: number.to_be_bytes().to_vec(),
        ..request(1)
    };
    let mut peer = Peer::patient(window);
    let link = peer.link.clone();
    for number in 0..asks {
        // Each asker leaves ahead of its answer.
        drop(
            link.shared
                .begin(wide(number), None, 0)
                .expect("an ask the session takes"),
        );
    }
    peer.end_session().await;

    // A session with no credit refuses each ask, and sends none.
    drop(peer.redial(0));
    for number in 0..asks {
        let refused = link.shared.begin(wide(number), None, 0);
        assert!(matches!(refused, Err(DecisionUnavailable::NoCredit)));
    }
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    peer.end_session().await;

    drop(peer.redial(window));
    let mut said = 0;
    for number in 0..asks {
        drop(
            link.shared
                .begin(wide(number), None, 0)
                .expect("an ask the next session takes"),
        );
        let sent = within(peer.requests.next()).await.expect("its frame");
        said += usize::from(sent.again);
    }
    assert_eq!(said, UNANSWERED);
}

/// The word of an ask sent again is two bytes of its frame. An ask whose
/// frame is as large as the call takes without them loses its last block
/// hash for the word, and the cut is counted: the peer reads a frame
/// within the call's size. With no hash to cut the ask is refused, nothing
/// is sent, and its id keeps the word for the next ask under it.
#[tokio::test]
async fn an_ask_sent_again_is_fitted_to_the_calls_size_with_its_word() {
    let (holds, bare) = (sized(1, 4_000, MAX_FRAME), sized(2, 0, MAX_FRAME));
    let mut peer = Peer::patient(2);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut first = Vec::new();
    for whole in [&holds, &bare] {
        let mut ask = Box::pin(link.ask(whole.clone(), WAIT));
        assert!(poll(ask.as_mut()).is_pending());
        assert_eq!(within(peer.requests.next()).await.as_ref(), Some(whole));
        first.push(ask);
    }
    assert_eq!(link.hashes_cut(), 0, "a frame at the size goes whole");
    peer.end_session().await;
    for ask in first {
        assert!(matches!(within(ask).await, Err(DecisionUnavailable::Ended)));
    }

    drop(peer.redial(2));
    let mut cut = DecideRequest {
        again: true,
        ..holds.clone()
    };
    if let Some(facts) = &mut cut.facts {
        facts.block_hashes.pop();
    }
    let mut ask = Box::pin(link.ask(holds, WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = within(peer.requests.next())
        .await
        .expect("the ask sent again");
    assert!(sent.encoded_len() <= MAX_FRAME, "{}", sent.encoded_len());
    assert_eq!(sent, cut, "the last hash pays for the word");
    assert_eq!(link.hashes_cut(), 1);

    let small = DecideRequest {
        facts: None,
        ..bare.clone()
    };
    let refused = link.ask(bare, WAIT).await;
    assert!(
        matches!(refused, Err(DecisionUnavailable::Unsent(Error::TooLarge(size))) if size == MAX_FRAME + 2),
        "{refused:?}"
    );
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    let mut ask = Box::pin(link.ask(small.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = within(peer.requests.next()).await;
    let said = DecideRequest {
        again: true,
        ..small
    };
    assert_eq!(sent, Some(said), "the refused ask's id kept the word");
}

/// A breaker's open window is said once. The crate's own saying of it
/// sends one frame, and a second reading of that window's end sends none:
/// the same end, one inside the grain of the breaker's clock, or an
/// earlier one. Another worker's window is its own. A later end is another
/// window's and is said. A veto the link holds to a later end stands as it
/// is. The word that turns the saying on reaches every clone. The link's
/// next session is seated with no veto of the breaker's kind: its hello
/// lists none, and a window still open is said again there.
#[tokio::test(start_paused = true)]
async fn a_breakers_window_is_said_once_and_a_later_window_again() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    assert!(!link.says_breaker_vetoes(), "a link that was not told");
    peer.link.say_breaker_vetoes();
    assert!(link.says_breaker_vetoes(), "a clone hears the word");
    let (session, _) = link.standing_session().expect("a session stands");

    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));
    link.veto_window(WorkerId(7), HALF_MINUTE + WINDOW_GRAIN, &[], session);
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    link.veto_window(WorkerId(7), Duration::from_secs(29), &[], session);
    assert!(poll(pin!(peer.reports.next())).is_pending(), "one frame");

    link.veto_window(WorkerId(8), HALF_MINUTE, &[], session);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(8, BREAKER, 30_000_000)));

    link.veto(WorkerId(9), BREAKER, Duration::from_secs(60))
        .expect("a host's own veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(9, BREAKER, 60_000_000)));
    link.veto_window(WorkerId(9), HALF_MINUTE, &[], session);
    assert!(poll(pin!(peer.reports.next())).is_pending(), "a later end");

    // The window passed, and the breaker opened again.
    advance(Duration::from_secs(31)).await;
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));

    drop(peer.redial(1));
    let first = within(peer.reports.next()).await;
    assert!(listed(first).is_empty(), "none of the breaker's kind");
    let (next, _) = link.standing_session().expect("a session stands");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], next);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));
}

/// On a link that says its breaker's vetoes itself, a veto of the
/// breaker's kind stands for one session: that session's welcome counted
/// it, and the next welcome can name another gateway. The next session is
/// seated with none, the crate's own or one the host said itself. Its
/// hello lists the host's veto of the other kind alone, and the link
/// bears no other. A link that was not told keeps every veto of its host
/// through a redial.
#[tokio::test(start_paused = true)]
async fn a_veto_of_the_breakers_kind_ends_with_its_session_where_the_crate_says_them() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.veto(WorkerId(8), BREAKER, HALF_MINUTE)
        .expect("a host's veto");
    link.veto(WorkerId(9), LIVENESS, HALF_MINUTE)
        .expect("a host's veto");
    drop(peer.redial(1));
    let first = within(peer.reports.next()).await;
    let both = [(8, BREAKER, 30_000_000), (9, LIVENESS, 30_000_000)];
    assert_eq!(listed(first), both, "a link that was not told");

    link.say_breaker_vetoes();
    let (session, _) = link.standing_session().expect("a session stands");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    assert!(link.vetoed(WorkerId(7)), "the crate's own saying");
    drop(peer.redial_as(1, Some("gateway-b")));
    let first = within(peer.reports.next()).await;
    assert_eq!(listed(first), [(9, LIVENESS, 30_000_000)]);
    assert!(!link.vetoed(WorkerId(7)), "the crate's own saying");
    assert!(!link.vetoed(WorkerId(8)), "the host's veto of that kind");
    assert!(
        link.vetoed(WorkerId(9)),
        "the host's veto of the other kind"
    );
}

/// The crate's saying is counted and said under one session. A window's
/// veto counted under a session that was let go since is said nowhere and
/// kept nowhere. Ahead of the next session's welcome its queue takes no
/// frame behind the hello: that welcome can name a gateway the count did
/// not read. Behind the welcome the old count is not said either. No
/// session stands in between, so none is there to count under. A count
/// under the session that stands is said.
#[tokio::test(start_paused = true)]
async fn a_window_counted_under_one_session_is_not_said_under_the_next() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.say_breaker_vetoes();
    let own = gateway_id(GATEWAY);
    let (counted, gateway) = link.standing_session().expect("a session stands");
    assert_eq!(gateway, Some(own));

    // The link is dialed again: its next session is seated, and that
    // session's welcome has not come.
    let (seat, mut frames) = opening(&link);
    assert_eq!(link.standing_session(), None, "no session stands");
    assert_eq!(link.gateway(), Some(own), "the last welcome is kept");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], counted);
    assert!(!link.vetoed(WorkerId(7)), "nothing is kept");
    let first = within(frames.next()).await;
    assert!(listed(first).is_empty(), "the hello lists none");
    assert!(poll(pin!(frames.next())).is_pending(), "the hello alone");
    drop(seat);

    // The next session is welcomed under another subject.
    drop(peer.redial_as(1, Some("gateway-b")));
    peer.read_hello().await;
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], counted);
    assert!(!link.vetoed(WorkerId(7)), "nothing is kept");
    assert!(poll(pin!(peer.reports.next())).is_pending(), "no frame");

    let (stands, gateway) = link.standing_session().expect("a session stands");
    assert_eq!(gateway, Some(gateway_id("gateway-b")));
    assert_ne!(stands, counted, "another session");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], stands);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));
}

/// The link's list of a veto's kinds is the contract's: every kind the
/// contract names but the unspecified one, in the contract's order. A kind
/// the contract gains fails here until the list holds it, so every read
/// of whether a worker is vetoed asks it too.
#[test]
fn the_links_kinds_of_a_veto_are_the_contracts() {
    let named: Vec<gateway_veto::Kind> = (0..=i32::from(u8::MAX))
        .filter_map(|number| gateway_veto::Kind::try_from(number).ok())
        .filter(|kind| *kind != gateway_veto::Kind::Unspecified)
        .collect();
    assert_eq!(named, VETO_KINDS);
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

/// The link reads which workers bear a veto of its own, of any kind: one
/// whose window the crate said and one the host vetoed itself, of either
/// kind, each until its end. A veto its host lifted and one whose end
/// passed are none. A window's veto is said beside workers that bear
/// none, and not beside one that bears a veto of either kind: the write
/// tests them itself.
#[tokio::test(start_paused = true)]
async fn the_link_reads_which_workers_bear_a_veto_of_any_kind() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let (session, _) = link.standing_session().expect("a session stands");
    assert!(!link.vetoed(WorkerId(7)), "no veto was said");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    let minute = Duration::from_secs(60);
    link.veto(WorkerId(8), BREAKER, minute)
        .expect("a host's veto");
    link.veto(WorkerId(9), LIVENESS, minute)
        .expect("a host's veto");
    assert!(link.vetoed(WorkerId(7)), "the crate's own saying");
    assert!(link.vetoed(WorkerId(8)), "the host's own veto");
    assert!(
        link.vetoed(WorkerId(9)),
        "the host's veto of the other kind"
    );
    link.veto(WorkerId(8), BREAKER, Duration::ZERO)
        .expect("a lift");
    assert!(!link.vetoed(WorkerId(8)), "a lifted veto");
    // Beside a worker that bears a veto nothing is said, of either kind,
    // and beside ones that bear none it is.
    for _ in 0..4 {
        within(peer.reports.next())
            .await
            .expect("a frame said above");
    }
    let shorter = Duration::from_secs(20);
    let beside = [WorkerId(8), WorkerId(7)];
    link.veto_window(WorkerId(10), shorter, &beside, session);
    assert!(!link.vetoed(WorkerId(10)), "beside a vetoed worker");
    assert!(poll(pin!(peer.reports.next())).is_pending(), "no frame");
    let beside = [WorkerId(8), WorkerId(9)];
    link.veto_window(WorkerId(10), shorter, &beside, session);
    assert!(
        !link.vetoed(WorkerId(10)),
        "beside a worker of the other kind"
    );
    assert!(poll(pin!(peer.reports.next())).is_pending(), "no frame");
    let beside = [WorkerId(8), WorkerId(11)];
    link.veto_window(WorkerId(10), HALF_MINUTE, &beside, session);
    assert!(link.vetoed(WorkerId(10)), "beside free workers");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(10, BREAKER, 30_000_000)));
    advance(Duration::from_secs(31)).await;
    assert!(!link.vetoed(WorkerId(7)), "the window passed");
}
