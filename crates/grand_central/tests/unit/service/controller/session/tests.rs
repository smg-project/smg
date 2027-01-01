use std::{
    io,
    net::SocketAddr,
    pin::Pin,
    sync::{mpsc as sync_mpsc, Arc},
    task::{Context, Poll, Waker},
    thread,
    time::{Duration, Instant},
};

use axum::body::Bytes;
use http_body_util::StreamBody;
use parking_lot::Mutex;
use prost::Message as _;
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::{
    net::TcpListener,
    runtime::Builder,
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
            policy::generations::{
                tests::{switched, LEAST_LOAD},
                Format,
            },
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
    tests::logs::{subscribe, CapturedLogs},
    tracking::lease::LeaseId,
};

mod block_sizes;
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

/// A grace period that outlasts a stalled test and ends inside a [`PATIENT`] lease.
const LONG_GRACE: Duration = Duration::from_secs(600);

struct Bed {
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    shared: Arc<Shared>,
    store: Arc<MemoryStore>,
    addr: SocketAddr,
    _serving: JoinSet<Result<(), Error>>,
}

async fn bed(settings: ElectionSettings) -> Bed {
    bed_with(settings, None, None).await
}

async fn bed_with(
    settings: ElectionSettings,
    table: Option<(Duration, usize)>,
    hello_deadline: Option<Duration>,
) -> Bed {
    bed_with_catalog(
        settings,
        table,
        hello_deadline,
        crate::stages::StageRegistry::builtin(),
    )
    .await
}

async fn bed_with_catalog(
    settings: ElectionSettings,
    table: Option<(Duration, usize)>,
    hello_deadline: Option<Duration>,
    catalog: crate::stages::StageRegistry,
) -> Bed {
    let mut elector = Elector::alone(IDENTITY, settings).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let journal = followed(journaled_at(&LeasePlace::Process, 0, 2));
    let store = Arc::clone(&journal.0);
    let mut shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        unserved(stood),
        journal,
        (Arc::new(catalog), &LeasePlace::Process),
        2,
    )
    .expect("the deciders start");
    if let Some((grace, ceiling)) = table {
        let gateways = Gateways::new(grace, ceiling, elector.fence(), Arc::clone(&store));
        shared.gateways = Arc::new(
            gateways
                .reading(shared.objects.kv_tables())
                .watching(Arc::clone(shared.objects.registry())),
        );
    }
    if let Some(hello_deadline) = hello_deadline {
        shared.hello_deadline = hello_deadline;
    }
    let objects = Arc::clone(&shared.objects);
    elector.before_stamp(move || objects.clear_reported_running_windows());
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

    fn step(&self, holder: &str, term: u64) {
        self.standing.send_replace(ElectionObservation {
            holder: holder.to_owned(),
            term,
            looked: true,
            takeovers: [0; 2],
        });
    }

    fn present(&self, now: Instant) -> bool {
        let gateway = told(GATEWAY).gateway();
        self.shared.gateways.presence(gateway, now).is_some()
    }
}

struct Opened<F = proto::GatewayFrame> {
    frames: mpsc::Sender<F>,
    answers: Streaming<proto::ControllerFrame>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Odd {
    #[prost(message, optional, tag = "3")]
    hello: Option<proto::Hello>,
    #[prost(string, tag = "5")]
    dispatched: String,
}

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

    async fn status(&mut self) -> (Code, String) {
        let status = self
            .next()
            .await
            .expect_err("the stream ends with a status");
        (status.code(), status.message().to_owned())
    }
}

impl Opened {
    async fn welcomed(&mut self, term: u64) -> proto::Welcome {
        self.welcomed_as(GATEWAY, term).await
    }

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
        // A replica that does not lead states a count of 0 and omits serving_window.
        gateways: Some(0),
        serving_window: None,
    }
}

#[tokio::test]
async fn a_hello_is_welcomed_under_the_fences_term_and_the_gateway_is_present() {
    let mut bed = bed(PATIENT).await;
    // Ahead of the take: a look behind it would start the grace period before the Hello comes.
    assert!(!bed.present(Instant::now()));
    bed.leads(1);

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
                decide_window: 1_024,
                max_decide_streams: 256,
                grace_period_ms: 10_000,
                dispatch_ttl_ms: 5_000,
                leader_poll_ms: 1_000,
                leases_restored: 0,
                pins_restored: 0,
                vetoes_restored: 0,
                supports_tried_engines: false,
            })),
            gateways: Some(0),
            serving_window: Some(0),
        }
    );
    assert_eq!(GRACE_PERIOD, Duration::from_secs(10));
    assert_eq!(LEADER_POLL, Duration::from_secs(1));
    assert!(bed.present(Instant::now()));
    assert!(bed.present(Instant::now() + 100 * GRACE_PERIOD));
}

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

#[tokio::test]
async fn a_hello_is_welcomed_on_the_newest_version_its_range_shares_with_this_build() {
    assert_eq!((PROTOCOL_FLOOR, PROTOCOL_VERSION), (3, 4));
    let ranges = [
        (3, 3, 3),
        (3, 4, 4),
        (4, 4, 4),
        (4, 9, 4),
        (0, 3, 3),
        (2, 3, 3),
        (0, 9, 4),
    ];
    for (min, max, chosen) in ranges {
        assert_eq!(spoken(min, max), Some(chosen), "{min} to {max}");
    }
    let none = [
        (0, 0),
        (1, 1),
        (2, 2),
        (0, 2),
        (5, 6),
        (5, 3),
        (4, 3),
        (u32::MAX, u32::MAX),
    ];
    for (min, max) in none {
        assert_eq!(spoken(min, max), None, "{min} to {max}");
    }

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut welcomes = Vec::new();
    for (min, max) in [(4, 4), (3, 3), (3, 4)] {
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
    assert_eq!((own.protocol, older.protocol, both.protocol), (4, 3, 4));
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
            "no protocol version in common: the gateway speaks 5 to 6, this controller 3 to 4"
                .to_owned()
        )
    );

    let mut session = open(bed.addr).await;
    let mut behind = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = behind.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (2, 2);
    }
    session.send(behind).await;
    assert_eq!(
        session.status().await,
        (
            Code::FailedPrecondition,
            "no protocol version in common: the gateway speaks 2 to 2, this controller 3 to 4"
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

#[tokio::test]
async fn past_the_renew_deadline_the_session_ends_with_not_leader_at_its_next_frame() {
    let settings = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_secs(1),
    };
    let mut bed = bed(settings).await;
    // The stream is opened first, then the take, and the Hello must land inside the take's renew
    // deadline; if the host holds the case past it, the Hello gets NotLeader and the take and Hello
    // are redone on a new stream.
    let mut tries = 0;
    let mut session = loop {
        let mut session = open(bed.addr).await;
        bed.leads(1);
        session.send(hello(GATEWAY)).await;
        match session.frame().await.frame {
            Some(controller_frame::Frame::Welcome(_)) => break session,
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

#[tokio::test]
async fn a_fence_that_closed_ends_an_idle_session_at_the_elections_next_step() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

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
    assert!(bed.present(Instant::now() + 100 * GRACE_PERIOD));

    let started = Instant::now();
    drop(second);
    while bed.present(Instant::now() + GRACE_PERIOD) {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the stream's end started no grace period in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    // The stream ended behind `started`, so its period covers this instant however late the look.
    assert!(bed.present(started + GRACE_PERIOD - Duration::from_nanos(1)));
}

#[tokio::test]
async fn a_session_takes_its_seat_under_its_principals_subject() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    for name in [GATEWAY, "gateway-b"] {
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

#[tokio::test]
async fn a_hello_past_the_ceiling_of_present_gateways_is_refused_by_name() {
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
    let mut again = open(bed.addr).await;
    again.welcomed(1).await;
}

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

    fn hand(&self, frame: &proto::GatewayFrame) {
        let size = u32::try_from(frame.encoded_len()).expect("a small frame");
        let mut bytes = vec![0];
        bytes.extend_from_slice(&size.to_be_bytes());
        frame.encode(&mut bytes).expect("a vector takes it");
        self.frames
            .try_send(Ok(http_body::Frame::data(Bytes::from(bytes))))
            .expect("the stream takes the frame");
    }

    fn poll(&mut self) -> Poll<Option<Result<proto::ControllerFrame, Status>>> {
        Pin::new(&mut self.answers).poll_next(&mut Context::from_waker(Waker::noop()))
    }

    fn begins(&mut self, run: usize) {
        assert!(self.poll().is_pending(), "run {run}: nothing stands");
    }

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
async fn a_connected_session_waits_in_told_without_spinning() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let shared = Arc::clone(&bed.shared);
    let (tx, rx) = sync_mpsc::channel();
    // Drive the stream on its own thread so a non-yielding `told` arm fails at the timeout
    // instead of starving the single-threaded test runtime.
    let driver = thread::spawn(move || {
        let rt = Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("a driver runtime");
        let _entered = rt.enter();
        let mut stream = Driven::over(&shared);
        stream.hand(&hello(GATEWAY));
        let welcomed = matches!(
            stream.poll(),
            Poll::Ready(Some(Ok(proto::ControllerFrame {
                frame: Some(controller_frame::Frame::Welcome(_)),
                ..
            })))
        );
        let idle = stream.poll().is_pending();
        shared.turned_of(told(GATEWAY).gateway()).tell(7);
        let woke = matches!(
            stream.poll(),
            Poll::Ready(Some(Ok(proto::ControllerFrame {
                frame: Some(controller_frame::Frame::Turns(turns)),
                ..
            }))) if turns.tickets == [7]
        );
        let parked_again = stream.poll().is_pending();
        let _ = tx.send((welcomed, idle, woke, parked_again));
    });
    let (welcomed, idle, woke, parked_again) = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("a welcomed session waits in told instead of spinning");
    driver.join().expect("the driver thread ended");
    assert!(welcomed, "the first poll delivers Welcome");
    assert!(idle, "with no wake given, the session loop stays pending");
    assert!(woke, "one wake delivers the queued turn");
    assert!(parked_again, "behind the turn, the session parks again");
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
    assert_eq!(warnings.len(), 2, "{text}");
    assert!(warnings
        .iter()
        .all(|line| line.contains(GATEWAY) && line.contains("WARN")));
}

fn hello_with(generation: u64, settings_digest: Vec<u8>) -> proto::GatewayFrame {
    let mut frame = hello(GATEWAY);
    let Some(Frame::Hello(said)) = frame.frame.as_mut() else {
        panic!("the first frame is a Hello");
    };
    said.generation = generation;
    said.settings_digest = settings_digest;
    frame
}

fn spec_ack(generation: u64, accepted: bool, error: &str) -> proto::GatewayFrame {
    frame(
        0,
        Some(Frame::SpecAck(proto::SpecAck {
            generation,
            accepted,
            error: error.to_owned(),
        })),
    )
}

fn assert_welcomed_and_pushed(stream: &mut Driven, generation: u64) {
    assert!(matches!(
        stream.poll(),
        Poll::Ready(Some(Ok(proto::ControllerFrame {
            frame: Some(controller_frame::Frame::Welcome(welcome)),
            ..
        }))) if welcome.generation == generation
    ));
    assert!(matches!(
        stream.poll(),
        Poll::Ready(Some(Ok(proto::ControllerFrame {
            frame: Some(controller_frame::Frame::Spec(push)),
            ..
        }))) if push.generation == generation
    ));
    assert!(stream.poll().is_pending());
}

#[tokio::test]
async fn a_gateway_spec_mismatch_clears_when_the_gateway_accepts_the_pushed_spec() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let metrics = bed.shared.metrics();
    let breaker = CircuitBreakerConfig::default();
    applied(&bed, &spec(false));
    let (gen1, first_digest) = bed.shared.generations.standing();
    applied(&bed, &spec(true));
    let (gen2, second_digest) = bed.shared.generations.standing();
    assert_eq!((gen1, gen2), (1, 2));
    assert_ne!(first_digest, second_digest);

    let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[]);
    let mut stream = Driven::over(&bed.shared);
    stream.hand(&hello_with(gen1, stale));
    assert_welcomed_and_pushed(&mut stream, gen2);
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.hand(&spec_ack(gen1, true, ""));
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.hand(&spec_ack(gen2, false, "refused"));
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.hand(&spec_ack(gen2, true, ""));
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);

    drop(stream);
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_gateway_non_spec_mismatch_stays_after_accepting_the_pushed_spec() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let metrics = bed.shared.metrics();
    let breaker = CircuitBreakerConfig::default();
    let other_breaker = CircuitBreakerConfig {
        failure_threshold: breaker.failure_threshold + 1,
        ..breaker
    };
    applied(&bed, &spec(false));
    let (gen1, first_digest) = bed.shared.generations.standing();
    applied(&bed, &spec(true));
    let (gen2, _) = bed.shared.generations.standing();

    let wrong = settings_digest(SpecState::Running(first_digest), &other_breaker, &[]);
    let mut stream = Driven::over(&bed.shared);
    stream.hand(&hello_with(gen1, wrong));
    assert_welcomed_and_pushed(&mut stream, gen2);
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.hand(&spec_ack(gen2, true, ""));
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 1);

    drop(stream);
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_gateway_spec_mismatch_waits_for_a_later_standing_generation_to_be_accepted() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let metrics = bed.shared.metrics();
    let breaker = CircuitBreakerConfig::default();
    applied(&bed, &spec(false));
    let (gen1, first_digest) = bed.shared.generations.standing();
    applied(&bed, &spec(true));
    let (gen2, _) = bed.shared.generations.standing();

    let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[]);
    let mut stream = Driven::over(&bed.shared);
    stream.hand(&hello_with(gen1, stale));
    assert_welcomed_and_pushed(&mut stream, gen2);
    assert_eq!(metrics.settings_mismatches(), 1);

    applied(&bed, LEAST_LOAD);
    let (gen3, _) = bed.shared.generations.standing();
    assert_eq!(gen3, 3);

    stream.hand(&spec_ack(gen2, true, ""));
    let mut pushed = Vec::new();
    while let Poll::Ready(Some(Ok(frame))) = stream.poll() {
        if let Some(controller_frame::Frame::Spec(push)) = frame.frame {
            pushed.push(push.generation);
        }
    }
    assert_eq!(pushed, [gen3]);
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.hand(&spec_ack(gen3, true, ""));
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);

    drop(stream);
    assert_eq!(metrics.settings_mismatches(), 0);
}

#[tokio::test]
async fn a_gateway_mismatch_on_an_initially_unknown_spec_clears_once_the_controller_enters_it() {
    let breaker = CircuitBreakerConfig::default();
    let other_breaker = CircuitBreakerConfig {
        failure_threshold: breaker.failure_threshold + 1,
        ..breaker
    };
    let read = Format::Yaml.read(LEAST_LOAD.as_bytes()).expect("valid");
    let unknown_digest = AppliedSpec::validate(&read).expect("valid").digest();

    for (peer_breaker, expected_after) in [(breaker, 0), (other_breaker, 1)] {
        let mut bed = bed(PATIENT).await;
        bed.leads(1);
        let metrics = bed.shared.metrics();
        applied(&bed, &spec(false));
        let (gen1, _) = bed.shared.generations.standing();

        let unknown = settings_digest(SpecState::Running(unknown_digest), &peer_breaker, &[]);
        let mut stream = Driven::over(&bed.shared);
        stream.hand(&hello_with(0, unknown));
        assert_welcomed_and_pushed(&mut stream, gen1);
        assert_eq!(metrics.settings_mismatches(), 1);

        stream.hand(&spec_ack(gen1, false, "refused"));
        assert!(stream.poll().is_pending());
        assert_eq!(metrics.settings_mismatches(), 1);

        applied(&bed, LEAST_LOAD);
        let (gen2, _) = bed.shared.generations.standing();
        assert_eq!(gen2, 2);

        let mut pushed = Vec::new();
        while let Poll::Ready(Some(Ok(frame))) = stream.poll() {
            if let Some(controller_frame::Frame::Spec(push)) = frame.frame {
                pushed.push(push.generation);
            }
        }
        assert_eq!(pushed, [gen2]);

        stream.hand(&spec_ack(gen2, true, ""));
        assert!(stream.poll().is_pending());
        assert_eq!(metrics.settings_mismatches(), expected_after);

        drop(stream);
        assert_eq!(metrics.settings_mismatches(), 0);
    }
}

#[tokio::test]
async fn a_gateway_spec_mismatch_logs_classification_and_clear() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let logs = CapturedLogs::start();
    let metrics = bed.shared.metrics();
    let breaker = CircuitBreakerConfig::default();
    applied(&bed, &spec(false));
    let (gen1, first_digest) = bed.shared.generations.standing();
    applied(&bed, &spec(true));
    let (gen2, _) = bed.shared.generations.standing();

    let stale = settings_digest(SpecState::Running(first_digest), &breaker, &[]);
    let mut stream = Driven::over(&bed.shared);
    stream.hand(&hello_with(gen1, stale));
    assert_welcomed_and_pushed(&mut stream, gen2);
    assert_eq!(metrics.settings_mismatches(), 1);

    stream.hand(&spec_ack(gen2, true, ""));
    assert!(stream.poll().is_pending());
    assert_eq!(metrics.settings_mismatches(), 0);

    let text = logs.text();
    assert!(
        text.lines()
            .any(|line| line.contains("settings differ") && line.contains("spec_only=true")),
        "{text}"
    );
    assert!(
        text.lines()
            .any(|line| line.contains("mismatch cleared") && line.contains(GATEWAY)),
        "{text}"
    );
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

const LATE_POLLS: usize = 64;

const PAST_THE_DEADLINE: Duration = HELLO_DEADLINE.saturating_add(Duration::from_millis(1));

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

#[tokio::test]
async fn a_silent_stream_ends_at_the_step_that_finds_the_fence_closed() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    bed.leads(1);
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

#[tokio::test]
async fn a_sessions_bound_on_its_failed_ends_under_own_ids_logs_one_line() {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _kept = subscribe(subscriber);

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

#[tokio::test]
async fn a_replaced_sessions_frame_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    let served = worker(&store, "http://a:8000");
    let now = Instant::now();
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

#[tokio::test]
async fn a_frame_the_stream_cannot_read_ends_it_with_a_status() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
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
    let odd = Odd {
        hello: None,
        dispatched: "\u{f}".to_owned(),
    };
    let undecoded = |(code, message): (Code, String)| {
        assert_eq!(code, Code::Internal, "{message}");
        assert!(!message.is_empty());
    };

    let mut session = open(bed.addr).await;
    session.send(over.clone()).await;
    over_the_limit(session.status().await);
    let mut session = open_odd(bed.addr).await;
    session.send(odd.clone()).await;
    undecoded(session.status().await);
    assert!(!bed.present(Instant::now()));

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

#[tokio::test]
async fn the_welcomes_log_line_reads_a_forged_release_string_as_the_fixed_word() {
    // A subscriber of the case's own keeps the lines of this thread.
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _kept = subscribe(subscriber);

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

fn vetoed(bed: &Bed, worker: WorkerId) -> bool {
    let gateway = told(GATEWAY).gateway();
    bed.store.vetoed(gateway, worker, Instant::now())
}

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

fn spec(second: bool) -> String {
    if second {
        switched(Some(false), Some(false))
    } else {
        switched(None, None)
    }
}

fn applied(bed: &Bed, document: &str) {
    bed.shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("the document validates");
}
