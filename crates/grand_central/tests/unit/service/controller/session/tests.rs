use std::{
    io,
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use axum::body::Bytes;
use http_body_util::StreamBody;
use parking_lot::Mutex;
use prost::Message as _;
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
    task::JoinSet,
    time::timeout,
};
use tonic::{
    client::Grpc,
    codec::Codec as _,
    codegen::{
        http::uri::PathAndQuery,
        tokio_stream::{wrappers::ReceiverStream, Stream as _},
    },
    transport::{server::TcpIncoming, Channel, Error, Server},
    Code, Request, Status, Streaming,
};
use tonic_prost::ProstCodec;

use super::{
    floor, handed_on, judge, refusal, release, serve, spoken, tell_turns, Answers, Frames,
    GRACE_PERIOD, HELLO_DEADLINE, LEADER_POLL, LISTED_MAX, OUT_QUEUE, PAGES_DEADLINES, PRESENT_MAX,
    RELEASE_MAX,
};
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        in_process::Turned,
        view::{fingerprint, Role, Session, WireModes, WorkerId},
    },
    service::{
        controller::{
            config::Scope,
            decision_slots::tests::{followed, ready, unserved},
            floor::{FLOORS_SPENT_MAX, FLOOR_BELIEVED, FLOOR_REACH},
            gateways::{
                tests::{lease, PATIENT},
                Gateways, Refused, SpecAnswer, ANSWER_ERROR_MAX, KINDS_MAX,
            },
            hello_pages::{
                tests::{keyed_document, page, pin, single},
                LEASES_MAX,
            },
            lifecycle::tests::{a_completed, a_dispatched, a_released, worker},
            policy::generations::{tests::switched, Format},
            principal::{tests::told, Layer, ENTRY},
            replication::{
                election::{tests::Said, ElectionObservation, LeasePlace},
                journaled_at,
            },
            service::{Service, Shared},
            PROTOCOL_FLOOR, PROTOCOL_VERSION,
        },
        elector::{ElectionSettings, Elector, TickOutcome},
        proto::{
            self, completed::Class, controller_frame, gateway_frame::Frame,
            grand_central_client::GrandCentralClient,
        },
        protocol::{frame_ranges::VETOES_MAX, settings_digest, SpecState, PAGE_NAMED},
    },
    store::{identity, LeaseState, LookOutcome, MemoryStore},
    tests::logs::CapturedLogs,
    tracking::lease::LeaseId,
};

mod counts;
mod floors;
mod gateway_failures;
mod generations;
mod named;
mod pages;
mod stopped_gateways;
mod turns;
mod vetoes;

const ID: &str = "controller-0";
const ADDRESS: &str = "10.0.0.7:30100";
const IDENTITY: &str = "controller-0@10.0.0.7:30100";
const GATEWAY: &str = "gateway-a";

/// A gateway listener that takes identities as told, served over one
/// candidate's fence, with the election's writer in the case's hand.
struct Bed {
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    shared: Arc<Shared>,
    /// The store the bed's own `journaled_at` made, which the state holds.
    store: Arc<MemoryStore>,
    addr: SocketAddr,
    /// Aborted at its drop, at the case's end.
    _serving: JoinSet<Result<(), Error>>,
}

async fn bed(settings: ElectionSettings) -> Bed {
    bed_with(settings, None, None).await
}

/// The same; with a `table`, the presence table is built with that grace
/// period and that ceiling of rows, in place of the shared state's stock
/// numbers.
async fn bed_with(
    settings: ElectionSettings,
    table: Option<(Duration, usize)>,
    hello_deadline: Option<Duration>,
) -> Bed {
    let elector = Elector::alone(IDENTITY, settings).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let journal = followed(journaled_at(&LeasePlace::Process, 0, 2));
    let store = Arc::clone(&journal.0);
    let mut shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        unserved(stood),
        journal,
        (
            Arc::new(crate::stages::StageRegistry::builtin()),
            &LeasePlace::Process,
        ),
        2,
    )
    .expect("the deciders start");
    if let Some((grace, ceiling)) = table {
        shared.gateways = Arc::new(Gateways::new(
            grace,
            ceiling,
            elector.fence(),
            Arc::clone(&store),
        ));
    }
    if let Some(hello_deadline) = hello_deadline {
        shared.hello_deadline = hello_deadline;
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
        shared,
        store,
        addr,
        _serving: serving,
    }
}

impl Bed {
    /// The candidate leads now under `term`, by a take or a renewal, and
    /// the election publishes the look. The bed's candidate is alone
    /// over its own lease: its first take leads at once.
    fn leads(&mut self, term: u64) {
        let now = Instant::now();
        if self.elector.is_holder() || self.elector.observed().is_some() {
            let tick = self.elector.tick(now).expect("a step");
            assert!(
                tick == TickOutcome::Acquired { term } || tick == TickOutcome::Renewed { term },
                "{tick:?}"
            );
        } else {
            self.elector.lead_at(now);
            assert_eq!(self.elector.fence().leader_term(now), Some(term));
        }
        self.step(IDENTITY, term);
    }

    /// One step of the election as a session sees it: the look is
    /// published.
    fn step(&self, holder: &str, term: u64) {
        self.standing.send_replace(ElectionObservation {
            holder: holder.to_owned(),
            term,
            looked: true,
            takeovers: [0; 2],
        });
    }

    /// Whether the gateway is present at `now`.
    fn present(&self, now: Instant) -> bool {
        let gateway = told(GATEWAY).gateway();
        self.shared.gateways.presence(gateway, now).is_some()
    }
}

/// One `Session` stream of [`GATEWAY`], from the gateway's side.
struct Opened<F = proto::GatewayFrame> {
    frames: mpsc::Sender<F>,
    answers: Streaming<proto::ControllerFrame>,
}

/// A frame of the case's own bytes. A `Hello` rides it as it rides a
/// frame, and `dispatched` is the bytes the frame's `Dispatched` is
/// decoded from.
#[derive(Clone, PartialEq, prost::Message)]
struct Odd {
    #[prost(message, optional, tag = "3")]
    hello: Option<proto::Hello>,
    #[prost(string, tag = "5")]
    dispatched: String,
}

/// One `Session` stream of [`GATEWAY`] that sends frames of the case's
/// own bytes.
async fn open_odd(addr: SocketAddr) -> Opened<Odd> {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    let (frames, sent) = mpsc::channel(8);
    let mut request = Request::new(ReceiverStream::new(sent));
    request
        .metadata_mut()
        .insert(ENTRY, GATEWAY.parse().expect("an ASCII value"));
    let mut call = Grpc::new(channel);
    call.ready().await.expect("the channel is ready");
    let answers = call
        .streaming(
            request,
            PathAndQuery::from_static("/smg.policy.v1.GrandCentral/Session"),
            ProstCodec::<Odd, proto::ControllerFrame>::default(),
        )
        .await
        .expect("the stream opens")
        .into_inner();
    Opened { frames, answers }
}

async fn open(addr: SocketAddr) -> Opened {
    open_as(addr, GATEWAY).await
}

/// One `Session` stream of the gateway `name`.
async fn open_as(addr: SocketAddr, name: &'static str) -> Opened {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    let (frames, sent) = mpsc::channel(8);
    let mut request = Request::new(ReceiverStream::new(sent));
    request
        .metadata_mut()
        .insert(ENTRY, name.parse().expect("an ASCII value"));
    let answers = GrandCentralClient::new(channel)
        .session(request)
        .await
        .expect("the stream opens")
        .into_inner();
    Opened { frames, answers }
}

impl<F> Opened<F> {
    async fn send(&self, frame: F) {
        self.frames
            .send(frame)
            .await
            .expect("the stream takes the frame");
    }

    /// The next answer or the stream's end, bounded.
    async fn next(&mut self) -> Result<Option<proto::ControllerFrame>, Status> {
        timeout(Duration::from_secs(20), self.answers.message())
            .await
            .expect("an answer or the stream's end within 20 s")
    }

    async fn frame(&mut self) -> proto::ControllerFrame {
        self.next()
            .await
            .expect("a frame, not a status")
            .expect("a frame, not the stream's end")
    }

    /// The status the stream ends with, as its code and message.
    async fn status(&mut self) -> (Code, String) {
        let status = self
            .next()
            .await
            .expect_err("the stream ends with a status");
        (status.code(), status.message().to_owned())
    }
}

impl Opened {
    /// Says `Hello` and takes the `Welcome`, which carries `term`.
    async fn welcomed(&mut self, term: u64) -> proto::Welcome {
        self.welcomed_as(GATEWAY, term).await
    }

    /// The same, of the gateway `name`.
    async fn welcomed_as(&mut self, name: &str, term: u64) -> proto::Welcome {
        self.send(hello(name)).await;
        let answer = self.frame().await;
        assert_eq!(answer.term, term, "{answer:?}");
        match answer.frame {
            Some(controller_frame::Frame::Welcome(welcome)) => welcome,
            other => panic!("a Welcome answers a Hello: {other:?}"),
        }
    }
}

fn frame(term_floor: u64, kind: Option<Frame>) -> proto::GatewayFrame {
    proto::GatewayFrame {
        seq: 0,
        term_floor,
        frame: kind,
    }
}

fn hello(gateway_id: &str) -> proto::GatewayFrame {
    frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: gateway_id.to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            version: "1.0.0-test".to_owned(),
            ..proto::Hello::default()
        })),
    )
}

fn not_leader(seq: u64, term: u64, leader_address: &str) -> proto::ControllerFrame {
    proto::ControllerFrame {
        seq,
        term,
        frame: Some(controller_frame::Frame::NotLeader(proto::NotLeader {
            leader_address: leader_address.to_owned(),
            successor_id: String::new(),
        })),
        // A replica that does not lead states a count of 0.
        gateways: Some(0),
    }
}

#[tokio::test]
async fn a_hello_is_welcomed_under_the_fences_term_and_the_gateway_is_present() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    assert!(!bed.present(Instant::now()));

    let mut session = open(bed.addr).await;
    session.send(hello(GATEWAY)).await;
    assert_eq!(
        session.frame().await,
        proto::ControllerFrame {
            seq: 1,
            term: 1,
            frame: Some(controller_frame::Frame::Welcome(proto::Welcome {
                protocol: PROTOCOL_VERSION,
                generation: 0,
                controller_id: ID.to_owned(),
                principal: Some(proto::Principal {
                    subject: GATEWAY.to_owned(),
                    scope: proto::principal::Scope::Gateway.into(),
                    method: proto::principal::Method::AsTold.into(),
                    role: String::new(),
                }),
                needs: None,
                hashing: Vec::new(),
                decide_window: 128,
                max_decide_streams: 256,
                grace_period_ms: 10_000,
                dispatch_ttl_ms: 5_000,
                leader_poll_ms: 1_000,
                leases_restored: 0,
                pins_restored: 0,
                vetoes_restored: 0,
            })),
            // No count of gateways yet: the replica took the lead inside
            // this grace period. The 0 is written on the frame.
            gateways: Some(0),
        }
    );
    assert_eq!(GRACE_PERIOD, Duration::from_secs(10));
    assert_eq!(LEADER_POLL, Duration::from_secs(1));
    // Present from the Welcome, however long the session stands.
    assert!(bed.present(Instant::now()));
    assert!(bed.present(Instant::now() + 100 * GRACE_PERIOD));
}

/// A `Welcome` tells the grace period of the table its session stands
/// in: a table built with half the stock period tells its own, and so
/// does one built with twice the stock period.
#[tokio::test]
async fn a_welcome_tells_the_grace_period_of_its_sessions_table() {
    for grace in [GRACE_PERIOD / 2, GRACE_PERIOD * 2] {
        let mut bed = bed_with(PATIENT, Some((grace, PRESENT_MAX)), None).await;
        bed.leads(1);
        let mut session = open(bed.addr).await;
        let welcome = session.welcomed(1).await;
        assert_eq!(u128::from(welcome.grace_period_ms), grace.as_millis());
    }
}

/// This build speaks its own protocol version and the one before it. A
/// hello is welcomed on the newest version its range shares with them,
/// and a range that shares none has no version to speak. A gateway
/// that offers the older version alone is welcomed on it, by the
/// welcome a hello of this build's own version reads but for that
/// number. The version before the older one is spoken no more: a range
/// that ends at it shares none.
#[tokio::test]
async fn a_hello_is_welcomed_on_the_newest_version_its_range_shares_with_this_build() {
    assert_eq!((PROTOCOL_FLOOR, PROTOCOL_VERSION), (2, 3));
    let ranges = [
        (2, 2, 2),
        (2, 3, 3),
        (3, 3, 3),
        (3, 9, 3),
        (0, 2, 2),
        (1, 2, 2),
        (0, 9, 3),
    ];
    for (min, max, chosen) in ranges {
        assert_eq!(spoken(min, max), Some(chosen), "{min} to {max}");
    }
    let none = [
        (0, 0),
        (1, 1),
        (0, 1),
        (4, 5),
        (4, 2),
        (3, 2),
        (u32::MAX, u32::MAX),
    ];
    for (min, max) in none {
        assert_eq!(spoken(min, max), None, "{min} to {max}");
    }

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut welcomes = Vec::new();
    for (min, max) in [(3, 3), (2, 2), (2, 3)] {
        let mut session = open(bed.addr).await;
        let mut offered = hello(GATEWAY);
        if let Some(Frame::Hello(hello)) = offered.frame.as_mut() {
            (hello.protocol_min, hello.protocol_max) = (min, max);
        }
        session.send(offered).await;
        let welcome = match session.frame().await.frame {
            Some(controller_frame::Frame::Welcome(welcome)) => Some(welcome),
            _ => None,
        };
        welcomes.push(welcome.expect("the hello is welcomed"));
    }
    let [own, older, both] = &welcomes[..] else {
        panic!("three welcomes");
    };
    assert_eq!((own.protocol, older.protocol, both.protocol), (3, 2, 3));
    let numbered = proto::Welcome {
        protocol: own.protocol,
        ..older.clone()
    };
    assert_eq!(
        &numbered, own,
        "the older welcome differs in its number alone"
    );
    assert_eq!(both, own);
}

/// Three streams no session stands on: none makes the gateway present.
#[tokio::test]
async fn a_stream_begins_with_a_hello_of_its_own_gateway_in_a_version_this_build_speaks() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);

    let mut session = open(bed.addr).await;
    session
        .send(frame(
            0,
            Some(Frame::Dispatched(proto::Dispatched::default())),
        ))
        .await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "no session stands on this stream: Hello is the first frame, Dispatched came first"
                .to_owned()
        )
    );

    let mut session = open(bed.addr).await;
    session.send(hello("gateway-b")).await;
    assert_eq!(
        session.status().await,
        (
            Code::Unauthenticated,
            "Hello names a gateway id that is not its call's principal".to_owned()
        )
    );

    let mut session = open(bed.addr).await;
    let mut ahead = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = ahead.frame.as_mut() {
        hello.protocol_min = PROTOCOL_VERSION + 1;
        hello.protocol_max = PROTOCOL_VERSION + 2;
    }
    session.send(ahead).await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "no protocol version in common: the gateway speaks 4 to 5, this controller 2 to 3"
                .to_owned()
        )
    );

    // The version this build spoke two numbers ago: a gateway that offers
    // it alone upgrades before its controller.
    let mut session = open(bed.addr).await;
    let mut behind = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = behind.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (1, 1);
    }
    session.send(behind).await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "no protocol version in common: the gateway speaks 1 to 1, this controller 2 to 3"
                .to_owned()
        )
    );

    assert!(!bed.present(Instant::now()));
}

#[tokio::test]
async fn a_replica_that_does_not_lead_answers_a_hello_with_not_leader_and_the_leader_it_knows() {
    let bed = bed(PATIENT).await;
    bed.step("controller-1@10.0.0.8:30100", 4);

    let mut session = open(bed.addr).await;
    session.send(hello(GATEWAY)).await;
    assert_eq!(session.frame().await, not_leader(1, 4, "10.0.0.8:30100"));
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "this controller does not lead: find the leader through Leader".to_owned()
        )
    );
    assert!(!bed.present(Instant::now()));
}

/// A replica that does not lead reads no page. A Hello that counts a
/// lease is answered `NotLeader` where its first page is owed, with no
/// wait for that page: the case hands none and moves no clock.
#[tokio::test(start_paused = true)]
async fn a_replica_that_does_not_lead_answers_a_counting_hello_ahead_of_its_pages() {
    let bed = bed(PATIENT).await;
    bed.step("controller-1@10.0.0.8:30100", 4);
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: 1,
        ..said
    };
    let mut refused = Driven::over(&bed.shared);
    refused.begins(0);
    refused.hand(&frame(0, Some(Frame::Hello(counts))));
    let mut told = Vec::new();
    for _ in 0..4 {
        if let Poll::Ready(Some(answer)) = refused.poll() {
            told.push(answer.map_err(|ended| ended.code()));
        }
    }
    let sent_on = not_leader(1, 4, "10.0.0.8:30100");
    assert_eq!(told, [Ok(sent_on), Err(Code::FailedPrecondition)]);
    assert!(!bed.present(Instant::now()));
}

#[tokio::test]
async fn a_kind_no_step_serves_yet_is_refused_by_its_name() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let kinds = [
        (
            Frame::HelloPage(proto::HelloPage::default()),
            Code::Unimplemented,
            "HelloPage is not served behind a Welcome: a gateway's pages follow a Hello that counts them, on protocol 3",
        ),
        (
            Frame::Hello(proto::Hello::default()),
            Code::FailedPrecondition,
            "a session stands on this stream: a second Hello needs a new stream",
        ),
    ];
    for (kind, code, message) in kinds {
        let mut session = open(bed.addr).await;
        session.welcomed(1).await;
        session.send(frame(0, Some(kind))).await;
        assert_eq!(session.status().await, (code, message.to_owned()));
    }
}

const ENDED: &str = "this controller no longer leads: find the leader through Leader";

/// Past the renew deadline with no renewal the fence is closed by the
/// clock alone. The session learns at its next frame: a `NotLeader`
/// precedes the status, under the term the replica still knows, and
/// names nobody, since the record still names this replica.
#[tokio::test]
async fn past_the_renew_deadline_the_session_ends_with_not_leader_at_its_next_frame() {
    let settings = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_secs(1),
    };
    let mut bed = bed(settings).await;
    // The stream first, the take after it, and the Hello inside the
    // take's renew deadline. A host that holds the case past it has
    // the Hello answered NotLeader, which is no verdict on a session:
    // the take and the Hello are made again, on a new stream.
    let mut tries = 0;
    let mut session = loop {
        let mut session = open(bed.addr).await;
        bed.leads(1);
        session.send(hello(GATEWAY)).await;
        match session.frame().await.frame {
            Some(controller_frame::Frame::Welcome(_)) => break session,
            // The host held the case past the deadline: again.
            Some(controller_frame::Frame::NotLeader(_)) => {}
            other => panic!("a Welcome or a NotLeader answers the Hello: {other:?}"),
        }
        tries += 1;
        assert!(
            tries < 20,
            "the host held the case past its deadline twenty times"
        );
    };

    tokio::time::sleep(settings.renew_deadline + Duration::from_millis(20)).await;
    session.send(frame(1, None)).await;
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
}

/// A session with no frame in flight learns of a closed fence at the
/// election's next step.
#[tokio::test]
async fn a_fence_that_closed_ends_an_idle_session_at_the_elections_next_step() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up: the fence is closed, and the next look
    // sees a free lease.
    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
}

#[tokio::test]
async fn a_take_under_a_later_term_ends_the_session_welcomed_under_the_earlier_one() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    assert!(bed.elector.release().expect("the release"));
    bed.leads(2);
    assert_eq!(
        session.status().await,
        (
            Code::Aborted,
            "this controller leads under term 2 now and welcomed the session under term 1: say Hello again"
                .to_owned()
        )
    );

    // The gateway says Hello again, on a new stream, under the term
    // that stands.
    let mut again = open(bed.addr).await;
    again.welcomed(2).await;
}

#[tokio::test]
async fn a_second_session_ends_the_first_and_the_last_streams_end_starts_the_grace_period() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut first = open(bed.addr).await;
    first.welcomed(1).await;
    let mut second = open(bed.addr).await;
    second.welcomed(1).await;
    assert_eq!(
        first.status().await,
        (
            Code::Aborted,
            "a newer session of this gateway took this one's place".to_owned()
        )
    );
    // The superseded stream's end is not the gateway's: no period runs.
    assert!(bed.present(Instant::now() + 100 * GRACE_PERIOD));

    // The standing stream's end is: the gateway stays present for the
    // grace period, and no longer.
    drop(second);
    let started = Instant::now();
    while bed.present(Instant::now() + GRACE_PERIOD) {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the stream's end started no grace period in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(bed.present(Instant::now()));
}

/// A session takes its seat under its principal's subject. A gateway whose
/// row the table holds under that name is welcomed again and takes the
/// earlier seat's place: under another name the table would refuse it as
/// another subject's. Two gateways show it, each under its own name.
#[tokio::test]
async fn a_session_takes_its_seat_under_its_principals_subject() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    for name in [GATEWAY, "gateway-b"] {
        // The gateway's row as the table seats it itself, under its own
        // name.
        let gateway = told(name).gateway();
        let earlier = bed
            .shared
            .gateways
            .welcome(gateway, name, 1, Instant::now())
            .expect("the table seats the gateway");
        assert!(!earlier.replaced());

        let mut session = open_as(bed.addr, name).await;
        session.welcomed_as(name, 1).await;
        assert!(
            earlier.replaced(),
            "the session of {name} took the earlier seat's place"
        );
    }
}

/// A `Hello` past the ceiling of present gateways is refused by name,
/// and the gateway that is present is not disturbed.
#[tokio::test]
async fn a_hello_past_the_ceiling_of_present_gateways_is_refused_by_name() {
    // The shared state builds its own table under the stock ceiling.
    let stock = bed(PATIENT).await;
    assert_eq!(stock.shared.gateways.ceiling(), PRESENT_MAX);
    assert_eq!(stock.shared.hello_deadline, HELLO_DEADLINE);

    let mut bed = bed_with(PATIENT, Some((GRACE_PERIOD, 1)), None).await;
    bed.leads(1);
    let mut first = open(bed.addr).await;
    first.welcomed(1).await;

    let mut second = open_as(bed.addr, "gateway-b").await;
    second.send(hello("gateway-b")).await;
    assert_eq!(
        second.status().await,
        (
            Code::ResourceExhausted,
            "the controller holds its ceiling of 1 present gateways: say Hello again later"
                .to_owned()
        )
    );
    assert!(bed.present(Instant::now()), "the present gateway stands");
    // The gateway that is present says Hello again and is welcomed.
    let mut again = open(bed.addr).await;
    again.welcomed(1).await;
}

/// A stream that says no Hello is ended at its deadline.
#[tokio::test]
async fn a_stream_that_says_no_hello_is_ended_at_its_deadline() {
    let mut bed = bed_with(PATIENT, None, Some(Duration::from_millis(50))).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    assert_eq!(
        session.status().await,
        (
            Code::DeadlineExceeded,
            "no Hello came within 50ms of the stream's open".to_owned()
        )
    );
    assert!(!bed.present(Instant::now()));
    assert_eq!(HELLO_DEADLINE, Duration::from_secs(5));
}

/// One `Session` stream of [`GATEWAY`] with no listener under it. The
/// case feeds the stream the session reads and polls the session itself,
/// so the case says at which poll a frame stands.
struct Driven {
    frames: mpsc::Sender<Result<http_body::Frame<Bytes>, Status>>,
    answers: Frames,
}

impl Driven {
    fn over(shared: &Arc<Shared>) -> Self {
        let (frames, sent) = mpsc::channel(1);
        let inbound = Streaming::new_request(
            ProstCodec::<proto::ControllerFrame, proto::GatewayFrame>::default().decoder(),
            StreamBody::new(ReceiverStream::new(sent)),
            None,
            None,
        );
        Self {
            frames,
            answers: serve(Arc::clone(shared), told(GATEWAY), inbound),
        }
    }

    /// `frame` stands in the stream from here, as the wire frames it: no
    /// poll is made.
    fn hand(&self, frame: &proto::GatewayFrame) {
        let size = u32::try_from(frame.encoded_len()).expect("a small frame");
        let mut bytes = vec![0];
        bytes.extend_from_slice(&size.to_be_bytes());
        frame.encode(&mut bytes).expect("a vector takes it");
        self.frames
            .try_send(Ok(http_body::Frame::data(Bytes::from(bytes))))
            .expect("the stream takes the frame");
    }

    /// One poll of the session: what it answers at this instant, with no
    /// turn of the runtime.
    fn poll(&mut self) -> Poll<Option<Result<proto::ControllerFrame, Status>>> {
        Pin::new(&mut self.answers).poll_next(&mut Context::from_waker(Waker::noop()))
    }

    /// The session's wait begins: one poll, at which nothing stands. Its
    /// deadline is made at this poll.
    fn begins(&mut self, run: usize) {
        assert!(self.poll().is_pending(), "run {run}: nothing stands");
    }

    /// The session's next poll ends its stream by the deadline's word: the
    /// deadline had ended and no frame stood.
    fn ends_silent(&mut self, run: usize) {
        match self.poll() {
            Poll::Ready(Some(Err(ended))) => assert_eq!(
                (ended.code(), ended.message()),
                (
                    Code::DeadlineExceeded,
                    "no Hello came within 5s of the stream's open"
                ),
                "run {run}"
            ),
            other => panic!("run {run}: the deadline's word was not said: {other:?}"),
        }
    }
}

#[tokio::test]
async fn a_gateway_settings_mismatch_warns_once_and_leaves_with_its_session() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let logs = CapturedLogs::start();
    let metrics = bed.shared.metrics();
    let breaker = Default::default();
    let before = settings_digest(SpecState::Unapplied, &breaker, &[]);
    applied(&bed, &spec(false));
    let (generation, spec) = bed.shared.generations.standing();
    let matching = settings_digest(SpecState::Running(spec), &breaker, &[]);
    assert_ne!(generation, 0);
    assert_ne!(before, matching);
    // A gateway that accepted no push yet states no spec, and the push behind the Welcome
    // settles it; a digest that is not 32 bytes long is skipped. One that refused a push runs
    // its own spec, which matches where the controller came back to that spec.
    let other = settings_digest(SpecState::Running(None), &breaker, &[]);
    for (accepted, digest, count) in [
        (generation, Vec::new(), 0),
        (generation, matching.clone(), 0),
        (0, before.clone(), 0),
        (0, matching, 0),
        (0, other, 1),
        (generation, before[..31].to_vec(), 0),
        (generation, before, 1),
    ] {
        let mut frame = hello(GATEWAY);
        let Some(Frame::Hello(said)) = frame.frame.as_mut() else {
            panic!("the first frame is a Hello");
        };
        said.generation = accepted;
        said.settings_digest = digest;
        let mut stream = Driven::over(&bed.shared);
        stream.hand(&frame);
        assert!(matches!(
            stream.poll(),
            Poll::Ready(Some(Ok(proto::ControllerFrame {
                frame: Some(controller_frame::Frame::Welcome(welcome)),
                ..
            }))) if welcome.generation == generation
        ));
        assert_eq!(metrics.settings_mismatches(), count);
        drop(stream);
        assert_eq!(metrics.settings_mismatches(), 0);
    }
    let text = logs.text();
    let warnings: Vec<_> = text
        .lines()
        .filter(|line| line.contains("settings differ"))
        .collect();
    // One warning for each session that differs.
    assert_eq!(warnings.len(), 2, "{text}");
    assert!(warnings
        .iter()
        .all(|line| line.contains(GATEWAY) && line.contains("WARN")));
}

#[tokio::test]
async fn a_standby_that_applied_nothing_is_compared_without_the_spec() {
    let bed = bed(PATIENT).await;
    applied(&bed, &spec(false));
    let fresh = bed.shared.replica_digest(0);
    let hello = |seq| proto::ReplicaHello {
        replica_id: "standby-0".to_owned(),
        last_applied_seq: seq,
        settings_digest: fresh.clone(),
        ..proto::ReplicaHello::default()
    };
    assert!(bed.shared.compare_replica(&hello(0)).is_none());
    assert!(bed.shared.compare_replica(&hello(3)).is_some());
}

/// How many times a case of a late poll runs its sessions. A wait that
/// names no order draws the branch it polls first among its three at each
/// poll.
const LATE_POLLS: usize = 64;

/// What a case of a late poll moves the paused clock by, between two polls
/// of a session: past the deadline that session's first poll made.
const PAST_THE_DEADLINE: Duration = HELLO_DEADLINE.saturating_add(Duration::from_millis(1));

/// A Hello that stands in the stream at the poll that finds the deadline
/// ended is read, and its gateway is welcomed. The case polls two sessions
/// itself: once each, so that both waits begin and both deadlines are
/// made. It hands the Hello to one stream and moves the paused clock past
/// the deadline with no poll between. The silent session's next poll ends
/// it by the deadline's word, so the deadline has ended; the other's next
/// poll finds its Hello beside that end. A wait that names no order takes
/// either there, so [`LATE_POLLS`] pairs are run and each Hello is read.
#[tokio::test(start_paused = true)]
async fn a_hello_that_stands_at_a_late_poll_is_read_ahead_of_its_deadline() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    for run in 0..LATE_POLLS {
        let (mut silent, mut said) = (Driven::over(&bed.shared), Driven::over(&bed.shared));
        silent.begins(run);
        said.begins(run);
        said.hand(&hello(GATEWAY));
        tokio::time::advance(PAST_THE_DEADLINE).await;
        silent.ends_silent(run);
        match said.poll() {
            Poll::Ready(Some(Ok(proto::ControllerFrame {
                frame: Some(controller_frame::Frame::Welcome(_)),
                ..
            }))) => {}
            other => panic!("run {run}: a Hello stood and was not read: {other:?}"),
        }
    }
}

/// A deadline that ended closes a silent stream whatever step stands
/// beside it: the stream is ended by the deadline's word, so steps that
/// keep coming hold no silent stream open. The lease is given up; each
/// session is polled once, the election publishes its look, and the paused
/// clock passes the deadline with no poll between. The case's own receiver
/// of the steps, marked where the session's is, shows the step unheard,
/// and the fence reads closed: a wait that hears the step first tells the
/// stream that its replica does not lead. A wait that names no order says
/// either word, so [`LATE_POLLS`] sessions are run and each is ended by
/// the deadline's.
#[tokio::test(start_paused = true)]
async fn a_deadline_that_ended_closes_a_silent_stream_whatever_step_stands() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    assert!(bed.elector.release().expect("the release"));
    for run in 0..LATE_POLLS {
        let mut silent = Driven::over(&bed.shared);
        let mut unheard = bed.shared.steps();
        unheard.mark_unchanged();
        silent.begins(run);
        bed.step("", 1);
        tokio::time::advance(PAST_THE_DEADLINE).await;
        assert!(
            matches!(unheard.has_changed(), Ok(true)),
            "run {run}: a step stands"
        );
        assert_eq!(bed.shared.leading(Instant::now()), None, "run {run}");
        silent.ends_silent(run);
    }
}

/// A stream that said no Hello yet ends at the step that finds the
/// fence closed, as a Hello under a closed fence does: the drain's
/// give-up is such a step.
#[tokio::test]
async fn a_silent_stream_ends_at_the_step_that_finds_the_fence_closed() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    // A step that finds the fence open changes nothing.
    bed.leads(1);
    // The lease is given up and the election publishes its look.
    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(session.frame().await, not_leader(1, 1, ""));
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "this controller does not lead: find the leader through Leader".to_owned()
        )
    );
}

/// One frame of each kind of the lifecycle, applied in order by the
/// session to its own gateway's leases. The dispatch is dated between
/// the case's two reads of the clock, around the session.
#[tokio::test]
async fn the_lifecycles_three_frames_are_applied_by_the_session() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    let t0 = Instant::now();
    let served = worker(&store, "http://a:8000");
    // The store's term is the led one, as a leader's is: an id made by
    // hand is of a term before it, and names its file by its block.
    store.set_term(1);
    for id in 1..=3 {
        store.issue(lease(gateway, id, t0)).expect("a lease");
    }

    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session
        .send(frame(1, Some(Frame::Dispatched(a_dispatched(1)))))
        .await;
    session
        .send(frame(1, Some(Frame::Completed(a_completed(2, served)))))
        .await;
    session
        .send(frame(1, Some(Frame::Released(a_released(3)))))
        .await;
    // A second Hello is refused by name: the three before it were read
    // in order and none ended the session.
    session.send(hello(GATEWAY)).await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "a session stands on this stream: a second Hello needs a new stream".to_owned()
        )
    );
    let behind = Instant::now();
    let state = |id: u64| MemoryStore::get(&store, gateway, LeaseId(id)).map(|record| record.state);
    assert!(
        matches!(state(1), Some(LeaseState::Dispatched { at }) if t0 <= at && at <= behind),
        "{:?}",
        state(1)
    );
    assert_eq!(state(2), None);
    assert_eq!(state(3), None);
}

/// The bound on a session's failed ends under own ids is heard once. The
/// first failed end it keeps from a breaker writes one line, with the
/// gateway and the worker, and a later one writes none. Such an end has
/// no answer in the stream, and the session stands behind it.
#[tokio::test]
async fn a_sessions_bound_on_its_failed_ends_under_own_ids_logs_one_line() {
    // The subscriber of the Welcome's log case, for the same reason.
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    let sent = u64::from(CircuitBreakerConfig::DEFAULT.failure_threshold) + 2;
    for count in 1..=sent {
        let failed = proto::Completed {
            status: 500,
            class: Class::ServerError.into(),
            ..a_completed(LeaseId::OWN | count, served)
        };
        session.send(frame(1, Some(Frame::Completed(failed)))).await;
    }
    // A second Hello is refused by name: the ends before it were read in
    // order and none ended the session.
    session.send(hello(GATEWAY)).await;
    assert_eq!(session.status().await.0, Code::FailedPrecondition);

    let logged = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    let line = "a gateway's failed ends under its own ids met their bound for a worker";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
    let named = format!("gateway=gateway-a worker={}", served.0);
    assert!(logged.contains(&named), "{logged}");
    let object = objects.object_of(served).expect("the worker's object");
    assert!(
        object.routing_state().can_execute,
        "failed ends of one session open no breaker"
    );
}

/// The session's rule holds for the lifecycle: a frame under a closed
/// fence is not applied.
#[tokio::test]
async fn a_lifecycle_frame_under_a_closed_fence_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    store
        .issue(lease(gateway, 1, Instant::now()))
        .expect("a lease");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    assert!(bed.elector.release().expect("the release"));
    session
        .send(frame(1, Some(Frame::Released(a_released(1)))))
        .await;
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert_eq!(
        MemoryStore::get(&store, gateway, LeaseId(1)).map(|record| record.state),
        Some(LeaseState::ISSUED),
        "a fenced replica releases nothing"
    );
}

/// A session that was replaced applies no frame, whichever arm the
/// loop's turn took.
#[tokio::test]
async fn a_replaced_sessions_frame_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    let served = worker(&store, "http://a:8000");
    let now = Instant::now();
    // A lease each frame ends where it is applied, under the led term.
    store.set_term(1);
    for id in 1..=3 {
        store.issue(lease(gateway, id, now)).expect("a lease");
    }
    let state = |id: u64| MemoryStore::get(&store, gateway, LeaseId(id)).map(|record| record.state);
    let seat = bed
        .shared
        .gateways
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a seat");
    let (sender, _out) = mpsc::channel(OUT_QUEUE);
    let mut answers = Answers::over(sender, &bed.shared.gateways);

    // While its seat stands the session's frame is applied.
    let report = frame(1, Some(Frame::Completed(a_completed(1, served))));
    assert!(judge(
        &bed.shared,
        GATEWAY,
        &mut bed.shared.hand(gateway),
        1,
        &seat,
        &report,
        &mut answers
    )
    .await
    .is_none());
    assert_eq!(state(1), None, "the frame ended its lease");

    let newer = bed
        .shared
        .gateways
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a seat");
    let late = frame(1, Some(Frame::Completed(a_completed(2, served))));
    let status = judge(
        &bed.shared,
        GATEWAY,
        &mut bed.shared.hand(gateway),
        1,
        &seat,
        &late,
        &mut answers,
    )
    .await
    .expect("the replaced session ends");
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::Aborted,
            "a newer session of this gateway took this one's place"
        )
    );
    assert_eq!(
        state(2),
        Some(LeaseState::ISSUED),
        "a replaced session writes nothing"
    );

    // The session that replaced it was never told: its frame is applied.
    let report = frame(1, Some(Frame::Completed(a_completed(3, served))));
    assert!(judge(
        &bed.shared,
        GATEWAY,
        &mut bed.shared.hand(gateway),
        1,
        &newer,
        &report,
        &mut answers
    )
    .await
    .is_none());
    assert_eq!(state(3), None, "the frame ended its lease");
}

/// And for the floor: a lifecycle frame whose floor is above the term
/// is refused before its arm.
#[tokio::test]
async fn a_lifecycle_frame_under_a_floor_above_the_term_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    store
        .issue(lease(gateway, 1, Instant::now()))
        .expect("a lease");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    session
        .send(frame(2, Some(Frame::Released(a_released(1)))))
        .await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "the gateway's term floor 2 is above this controller's term 1".to_owned()
        )
    );
    assert_eq!(
        MemoryStore::get(&store, gateway, LeaseId(1)).map(|record| record.state),
        Some(LeaseState::ISSUED),
        "a frame the floor refuses is not applied"
    );
}

/// A frame of each of the lifecycle's three kinds that reads wrong ends
/// its session by its field's name.
#[tokio::test]
async fn a_lifecycle_frame_that_reads_wrong_ends_the_session_by_its_fields_name() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let wrong = [
        (
            Frame::Dispatched(proto::Dispatched::default()),
            "Dispatched.side is 0, which names none this version knows",
        ),
        (
            Frame::Completed(proto::Completed::default()),
            "Completed.side is 0, which names none this version knows",
        ),
        (
            Frame::Released(proto::Released::default()),
            "Released.what names neither a lease nor a ticket",
        ),
    ];
    for (kind, named) in wrong {
        let mut session = open(bed.addr).await;
        session.welcomed(1).await;
        session.send(frame(1, Some(kind))).await;
        assert_eq!(
            session.status().await,
            (Code::InvalidArgument, named.to_owned())
        );
    }
}

/// A session hands back as it ends: a frame its hand left at a watched
/// file is applied before the session's status leaves, while the file's
/// decider waits. The case keeps the file's watch itself and no decider
/// of its bed is sent a job: its next look finds no frame in the ring.
#[tokio::test]
async fn a_sessions_end_applies_its_frame_at_a_watched_file_while_its_decider_waits() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    for id in 1..=2 {
        store
            .issue(lease(gateway, id, Instant::now()))
            .expect("a lease");
    }
    // The case's thread acts as no decider: its place is at the first
    // file, the one an id made by hand names.
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet, "a lease on file");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session
        .send(frame(1, Some(Frame::Released(a_released(1)))))
        .await;
    session.send(hello(GATEWAY)).await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "a session stands on this stream: a second Hello needs a new stream".to_owned()
        )
    );
    assert_eq!(place.look(), LookOutcome::Quiet, "no frame waited");
    assert_eq!(
        MemoryStore::get(&store, gateway, LeaseId(1)).map(|record| record.state),
        None,
        "the release was applied"
    );
}

#[test]
fn a_hello_the_table_refused_is_answered_by_its_reason() {
    let collides = refusal(Refused::AnotherSubject);
    assert_eq!(collides.code(), Code::AlreadyExists);
    assert_eq!(
        collides.message(),
        "Hello's gateway id collides with another present gateway's in the controller's key: use another id"
    );
    let exhausted = refusal(Refused::Exhausted);
    assert_eq!(exhausted.code(), Code::ResourceExhausted);
    assert_eq!(
        exhausted.message(),
        "the controller cannot start another session"
    );
    let full = refusal(Refused::Full { ceiling: 7 });
    assert_eq!(full.code(), Code::ResourceExhausted);
    assert_eq!(
        full.message(),
        "the controller holds its ceiling of 7 present gateways: say Hello again later"
    );
    let closed = refusal(Refused::Stepped {
        read: 1,
        shown: None,
    });
    assert_eq!(closed.code(), Code::FailedPrecondition);
    assert_eq!(
        closed.message(),
        "this controller does not lead: find the leader through Leader"
    );
    let later = refusal(Refused::Stepped {
        read: 1,
        shown: Some(2),
    });
    assert_eq!(later.code(), Code::Aborted);
    assert_eq!(
        later.message(),
        "this controller leads under term 2 now and read this Hello under term 1: say Hello again"
    );
}

/// A frame the stream cannot read ends it with a status, before the
/// `Welcome` and after it: one over the transport's limit, and one no
/// frame decodes from.
#[tokio::test]
async fn a_frame_the_stream_cannot_read_ends_it_with_a_status() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    // Over the transport's 4 MiB a message.
    let mut over = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = over.frame.as_mut() {
        hello.version = "v".repeat(5 * 1024 * 1024);
    }
    let over_the_limit = |(code, message): (Code, String)| {
        assert_eq!(code, Code::ResourceExhausted, "{message}");
        assert!(
            message.starts_with("a Session frame is over the transport's limit: ")
                && message.contains("4194304"),
            "{message}"
        );
    };
    // No `Dispatched` decodes from this byte.
    let odd = Odd {
        hello: None,
        dispatched: "\u{f}".to_owned(),
    };
    // The transport's own status, which is INTERNAL for a message its
    // codec could not decode.
    let undecoded = |(code, message): (Code, String)| {
        assert_eq!(code, Code::Internal, "{message}");
        assert!(!message.is_empty());
    };

    // As the first frame: no session, and the gateway is not present.
    let mut session = open(bed.addr).await;
    session.send(over.clone()).await;
    over_the_limit(session.status().await);
    let mut session = open_odd(bed.addr).await;
    session.send(odd.clone()).await;
    undecoded(session.status().await);
    assert!(!bed.present(Instant::now()));

    // After the Welcome.
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session.send(over).await;
    over_the_limit(session.status().await);
    let mut session = open_odd(bed.addr).await;
    let said = match hello(GATEWAY).frame {
        Some(Frame::Hello(hello)) => hello,
        other => panic!("a Hello: {other:?}"),
    };
    session
        .send(Odd {
            hello: Some(said),
            dispatched: String::new(),
        })
        .await;
    assert!(matches!(
        session.frame().await.frame,
        Some(controller_frame::Frame::Welcome(_))
    ));
    session.send(odd).await;
    undecoded(session.status().await);
}

/// The lines a case's own subscriber wrote.
#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The Welcome's log line reads a peer's release string through its
/// bound: the one place a peer's own text reaches the log.
#[tokio::test]
async fn the_welcomes_log_line_reads_a_forged_release_string_as_the_fixed_word() {
    // A subscriber of the case's own keeps the lines of this thread,
    // the session's among them. A second one stays registered beside
    // it: with one alone a line is on or off by the thread that
    // reaches it first, and a case beside this one reaches it under
    // none.
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    let mut forged = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = forged.frame.as_mut() {
        hello.version = "1.0\nERROR forged".to_owned();
    }
    session.send(forged).await;
    assert!(matches!(
        session.frame().await.frame,
        Some(controller_frame::Frame::Welcome(_))
    ));

    let logged = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    assert!(logged.contains("a gateway is welcomed"), "{logged}");
    assert!(logged.contains("version=(unreadable)"), "{logged}");
    assert!(!logged.contains("forged"), "{logged}");
}

/// The log reads a peer's release string only when it is a short run of
/// visible ASCII: no line end, no control byte and no length of the
/// peer's choosing reaches a log line.
#[test]
fn the_log_reads_a_peers_release_string_only_when_it_is_short_and_visible() {
    assert_eq!(release("1.16.0-dev+590cd998"), "1.16.0-dev+590cd998");
    assert_eq!(release(""), "");
    let longest = "v".repeat(RELEASE_MAX);
    assert_eq!(release(&longest), longest);
    let over = "v".repeat(RELEASE_MAX + 1);
    for unread in [
        "1.0\nERROR forged",
        "1.0 beta",
        "1.0\u{7}",
        "1.0\u{e9}",
        over.as_str(),
    ] {
        assert_eq!(release(unread), "(unreadable)", "{unread:?}");
    }
}

/// A minute, in the contract's microseconds.
const MINUTE: u32 = 60_000_000;

fn veto(worker: WorkerId, kind: i32, for_micros: u32, clear: bool) -> proto::GatewayFrame {
    frame(
        0,
        Some(Frame::Veto(proto::GatewayVeto {
            worker_id: worker.0,
            kind,
            for_micros,
            clear,
        })),
    )
}

/// Whether the store shows the gateway's veto on `worker` now.
fn vetoed(bed: &Bed, worker: WorkerId) -> bool {
    let gateway = told(GATEWAY).gateway();
    bed.store.vetoed(gateway, worker, Instant::now())
}

/// Waits, bounded, until the store shows the veto as `stands`.
async fn shows(bed: &Bed, worker: WorkerId, stands: bool) {
    let started = Instant::now();
    while vetoed(bed, worker) != stands {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the store shows the veto as {stands} within 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// The table's lock asks the seat's question again: a veto frame of a
/// session replaced after `judge` asked ends it by the seat's own
/// status and writes nothing.
#[tokio::test]
async fn a_veto_frame_of_a_session_replaced_since_the_question_ends_it_the_same_way() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let w = worker(&bed.store, "http://a:8000");
    let now = Instant::now();
    let seat = bed
        .shared
        .gateways
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a seat");
    let _newer = bed
        .shared
        .gateways
        .welcome(gateway, GATEWAY, 1, now)
        .expect("a seat");
    // Past the question `judge` asks: the arm itself, as for a frame
    // asked about before the newer session's `Welcome`.
    let frame = proto::GatewayVeto {
        worker_id: w.0,
        kind: 1,
        for_micros: MINUTE,
        clear: false,
    };
    let status = super::vetoed(&seat, &frame, now).expect("the replaced session ends");
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::Aborted,
            "a newer session of this gateway took this one's place"
        )
    );
    assert!(!vetoed(&bed, w), "a replaced session writes no veto");
}

/// The policy spec a case applies through the controller's own door: its
/// first document, or a second one that differs from it.
fn spec(second: bool) -> String {
    if second {
        switched(Some(false), Some(false))
    } else {
        switched(None, None)
    }
}

/// `document` applied as the controller's next generation.
fn applied(bed: &Bed, document: &str) {
    bed.shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("the document validates");
}

#[tokio::test]
async fn a_welcome_lists_each_models_block_size_of_record() {
    use crate::worker_host::tests::block_size_of_record;

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let tables = bed
        .shared
        .objects
        .kv_tables()
        .expect("the bed's objects keep KV tables");
    block_size_of_record(&tables, "model-b", Some(256));
    block_size_of_record(&tables, "model-a", Some(64));

    let mut session = open(bed.addr).await;
    let welcome = session.welcomed(1).await;
    assert_eq!(
        welcome.hashing,
        vec![
            proto::ModelHashing {
                model: "model-a".to_owned(),
                block_size: 64,
                kind: proto::HashKind::Token.into(),
                seed_rule: String::new(),
            },
            proto::ModelHashing {
                model: "model-b".to_owned(),
                block_size: 256,
                kind: proto::HashKind::Token.into(),
                seed_rule: String::new(),
            },
        ]
    );
}

/// The transport refuses a frame over 4 MiB: a list that would pass it is cut, in a `Welcome` and
/// in a `HashingPush`, and each still reaches a reader that takes 4 MiB a message at the most.
#[tokio::test]
async fn a_welcome_and_a_push_bound_hashing_within_the_session_frame_limit() {
    use prost::Message as _;

    use crate::worker_host::tests::block_size_of_record;

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let tables = bed
        .shared
        .objects
        .kv_tables()
        .expect("the bed's objects keep KV tables");
    let total = 17_000usize;
    let pad = "a".repeat(247);
    for i in 0..total {
        let model = format!("m-{i:06}-{pad}");
        block_size_of_record(&tables, &model, Some(256));
    }

    let mut session = open(bed.addr).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcomed)) = &welcome.frame else {
        panic!("a Welcome answers a Hello: {welcome:?}");
    };
    assert!(!welcomed.hashing.is_empty());
    assert!(welcomed.hashing.len() < total);
    assert!(welcome.encoded_len() <= 4 * 1024 * 1024);

    block_size_of_record(&tables, "m-000000", Some(16));
    bed.shared.gateways.sweep(Instant::now());
    let push = session.frame().await;
    let Some(controller_frame::Frame::Hashing(pushed)) = &push.frame else {
        panic!("a size that moved is told: {push:?}");
    };
    assert_eq!(pushed.models[0].model, "m-000000");
    assert!(pushed.models.len() < total);
    assert!(push.encoded_len() <= 4 * 1024 * 1024);
}

/// Model a link that reads counts but has taken no document, so it states no generation.
fn reading(name: &str) -> proto::GatewayFrame {
    let mut said = hello(name);
    if let Some(Frame::Hello(hello)) = said.frame.as_mut() {
        hello.reads_counts = true;
    }
    said
}

/// The frame that tells `models` as the block sizes of record, in the bed's first grace period,
/// where a frame states a count of 0.
fn sizes_told(seq: u64, models: &[(&str, u32)]) -> proto::ControllerFrame {
    let models = models
        .iter()
        .map(|&(model, block_size)| proto::ModelHashing {
            model: model.to_owned(),
            block_size,
            kind: proto::HashKind::Token.into(),
            seed_rule: String::new(),
        });
    proto::ControllerFrame {
        seq,
        term: 1,
        gateways: Some(0),
        frame: Some(controller_frame::Frame::Hashing(proto::HashingPush {
            models: models.collect(),
        })),
    }
}

/// A size of record that moves behind a `Welcome` is told at the sweep's next pass, the list
/// whole: a size learned, one corrected, and one dropped, which leaves the list empty. A pass
/// that finds no size moved tells nothing, and neither does one behind a `Welcome` that stated
/// the move already. A gateway that does not say it reads its frames is told none.
#[tokio::test]
async fn a_block_size_that_moves_behind_a_welcome_is_told_at_the_sweeps_next_pass() {
    use crate::worker_host::tests::block_size_of_record;

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let tables = bed
        .shared
        .objects
        .kv_tables()
        .expect("the bed's objects keep KV tables");
    let pass = || bed.shared.gateways.sweep(Instant::now());

    let mut session = open(bed.addr).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert!(
        matches!(&welcome.frame, Some(controller_frame::Frame::Welcome(welcome)) if welcome.hashing.is_empty()),
        "{welcome:?}"
    );
    let mut unread = open_as(bed.addr, "gateway-b").await;
    unread.welcomed_as("gateway-b", 1).await;

    block_size_of_record(&tables, "model-b", Some(64));
    block_size_of_record(&tables, "model-a", Some(256));
    // Welcomed behind the move and ahead of the pass that finds it: its welcome states the sizes.
    let mut late = open_as(bed.addr, "gateway-c").await;
    late.send(reading("gateway-c")).await;
    let welcome = late.frame().await;
    assert!(
        matches!(&welcome.frame, Some(controller_frame::Frame::Welcome(welcome)) if welcome.hashing.len() == 2),
        "{welcome:?}"
    );
    pass();
    let learned = [("model-a", 256), ("model-b", 64)];
    assert_eq!(session.frame().await, sizes_told(2, &learned));

    // A pass that finds no size moved tells nothing: each session's next frame bears its next
    // number, the late one's too, which the pass above told nothing.
    pass();
    block_size_of_record(&tables, "model-a", None);
    block_size_of_record(&tables, "model-a", Some(16));
    pass();
    let corrected = [("model-a", 16), ("model-b", 64)];
    assert_eq!(session.frame().await, sizes_told(3, &corrected));
    assert_eq!(late.frame().await, sizes_told(2, &corrected));

    block_size_of_record(&tables, "model-a", None);
    block_size_of_record(&tables, "model-b", None);
    pass();
    assert_eq!(session.frame().await, sizes_told(4, &[]));

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(unread.frame().await, not_leader(2, 1, ""));
}

/// A model whose last events subscription ends with no block size of record moved no size: the
/// pass behind it wakes no session, and the session's next frame bears its next number.
#[tokio::test]
async fn a_model_that_leaves_with_no_block_size_of_record_tells_no_gateway() {
    use crate::worker_host::tests::block_size_of_record;

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let tables = bed
        .shared
        .objects
        .kv_tables()
        .expect("the bed's objects keep KV tables");
    let mut session = open(bed.addr).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert!(
        matches!(&welcome.frame, Some(controller_frame::Frame::Welcome(_))),
        "{welcome:?}"
    );
    let resized = bed.shared.gateways.resized();

    block_size_of_record(&tables, "model-a", None);
    bed.shared.gateways.sweep(Instant::now());
    let woken = resized.has_changed().expect("the sweep stands");
    assert!(
        !woken,
        "a model that had no size of record left: no size moved"
    );

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
}
