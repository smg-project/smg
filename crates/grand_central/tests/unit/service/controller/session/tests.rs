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
            election::{tests::Said, ElectionObservation, LeasePlace},
            floor::{FLOORS_SPENT_MAX, FLOOR_BELIEVED, FLOOR_REACH},
            gateways::{
                tests::{lease, PATIENT},
                Gateways, Refused, SpecAnswer, ANSWER_ERROR_MAX, KINDS_MAX,
            },
            generations::{tests::switched, Format},
            hello_pages::{
                tests::{keyed_document, page, pin, single},
                LEASES_MAX,
            },
            lifecycle::tests::{a_completed, a_dispatched, a_released, worker},
            principal::{tests::told, Layer, ENTRY},
            replication::journaled_at,
            service::{Service, Shared},
            PROTOCOL_FLOOR, PROTOCOL_VERSION,
        },
        elector::{ElectionSettings, Elector, TickOutcome},
        proto::{
            self, completed::Class, controller_frame, gateway_frame::Frame,
            grand_central_client::GrandCentralClient,
        },
        protocol::{frame_ranges::VETOES_MAX, PAGE_NAMED},
    },
    store::{identity, LeaseState, LookOutcome, MemoryStore},
    tracking::lease::LeaseId,
};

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
async fn a_floor_above_the_term_is_refused_at_the_hello_and_at_a_frame() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let refusal = (
        Code::FailedPrecondition,
        "the gateway's term floor 2 is above this controller's term 1".to_owned(),
    );

    let mut session = open(bed.addr).await;
    let mut high = hello(GATEWAY);
    high.term_floor = 2;
    session.send(high).await;
    assert_eq!(session.status().await, refusal);
    assert!(!bed.present(Instant::now()));

    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    // A floor at the term is a report and nothing else: the session
    // stands, and the frame after it is the one that is answered.
    session.send(frame(1, None)).await;
    session.send(frame(2, None)).await;
    assert_eq!(session.status().await, refusal);
}

/// The floor's word. A believed floor above the term is said to the
/// election once a rising floor, at a later frame or at a `Hello`, and
/// the refusal reads as before. A floor at the term says nothing. One
/// past the believed range is refused by its field's name and says
/// nothing.
#[tokio::test]
async fn a_floor_above_the_term_is_said_to_the_election_once_a_rising_floor() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    let refused = |floor: u64| {
        (
            Code::FailedPrecondition,
            format!("the gateway's term floor {floor} is above this controller's term 1"),
        )
    };
    let hello_under = |floor: u64| {
        let mut hello = hello(GATEWAY);
        hello.term_floor = floor;
        hello
    };

    // At a frame after the Welcome. The frame before it, at the term,
    // says nothing.
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session.send(frame(1, None)).await;
    session.send(frame(3, None)).await;
    assert_eq!(session.status().await, refused(3));
    assert_eq!(said.terms(), [3]);

    // At a Hello: the same floor is said no second time, a higher one
    // is, and a lower one after it is refused and not said.
    let mut session = open(bed.addr).await;
    session.send(hello_under(3)).await;
    assert_eq!(session.status().await, refused(3));
    assert!(said.terms().is_empty());
    let mut session = open(bed.addr).await;
    session.send(hello_under(5)).await;
    assert_eq!(session.status().await, refused(5));
    let mut session = open(bed.addr).await;
    session.send(hello_under(4)).await;
    assert_eq!(session.status().await, refused(4));
    assert_eq!(said.terms(), [5]);

    // Past the believed range, at a Hello and at a later frame: the
    // field's name, and no word.
    let far = 2 + FLOOR_BELIEVED;
    let unbelieved = (
        Code::InvalidArgument,
        format!(
            "term_floor is {far}: a floor is believed up to {FLOOR_BELIEVED} above this controller's term 1"
        ),
    );
    let mut session = open(bed.addr).await;
    session.send(hello_under(far)).await;
    assert_eq!(session.status().await, unbelieved);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    session.send(frame(far, None)).await;
    assert_eq!(session.status().await, unbelieved);
    assert!(said.terms().is_empty());
}

/// The word's log line: one a rising floor, with the gateway, the floor
/// and the term.
#[tokio::test]
async fn the_floors_word_logs_one_line_a_rising_floor() {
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
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    for _ in 0..2 {
        let mut session = open(bed.addr).await;
        let mut high = hello(GATEWAY);
        high.term_floor = 3;
        session.send(high).await;
        assert_eq!(session.status().await.0, Code::FailedPrecondition);
    }
    assert_eq!(said.terms(), [3]);

    let logged = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    let line = "a gateway's term floor is above this controller's term";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
    assert!(
        logged.contains("gateway=gateway-a floor=3 term=1"),
        "{logged}"
    );
}

/// A gateway's floor leaves a fresh leader's list unproven. The
/// election's own thread takes the first lead over no row, which starts
/// the list unproven. A gateway that remembers a term of the run before
/// says it at its `Hello`: the leader leaves the lease and takes it again
/// above the floor. That take proved no row: the word and its first bound
/// stand, and the gateway's watch, which resumes from a position of the
/// run before, is held under the new term.
#[tokio::test]
async fn a_floor_that_makes_a_fresh_leader_take_again_leaves_its_list_unproven() {
    /// Waits until the store of `shared` entered `term` and its replica
    /// leads under it: the take's report tells the store the take, then
    /// its term.
    async fn leads_under(shared: &Shared, store: &MemoryStore, term: u64) {
        let begun = Instant::now();
        while store.term() != term || shared.leading(Instant::now()) != Some(term) {
            let waited = begun.elapsed();
            assert!(waited < Duration::from_secs(5), "no lead under {term}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    let Bed {
        elector,
        standing,
        shared,
        store,
        addr,
        _serving,
    } = bed(PATIENT).await;
    let mut running = shared.elect(elector, standing).expect("a thread");
    leads_under(&shared, &store, 1).await;
    let first = Instant::now();
    assert!(store.list_unproven(first), "the first take found no row");

    let mut session = open(addr).await;
    let mut high = hello(GATEWAY);
    high.term_floor = 5;
    session.send(high).await;
    let refusal = "the gateway's term floor 5 is above this controller's term 1";
    assert_eq!(
        session.status().await,
        (Code::FailedPrecondition, refusal.to_owned())
    );
    leads_under(&shared, &store, 6).await;
    // The word stands, and its bound is the first take's: that take came
    // ahead of `first`.
    assert!(store.list_unproven(Instant::now()), "a take proved no row");
    assert!(!store.list_unproven(first + MemoryStore::UNPROVEN_FOR));

    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    let mut resumed = Request::new(proto::WatchWorkersRequest {
        resume_seq: 1_000,
        resume_term: 5,
        ..Default::default()
    });
    resumed
        .metadata_mut()
        .insert(ENTRY, GATEWAY.parse().expect("an ASCII value"));
    let mut client = GrandCentralClient::new(channel);
    let opened = client.watch_workers(resumed).await;
    let mut watch = opened.expect("the watch opens").into_inner();
    let heard = timeout(Duration::from_millis(200), watch.message()).await;
    assert!(heard.is_err(), "a held watch tells nothing: {heard:?}");

    running.stop();
    timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

/// The floors one process says spend a budget of terms. Fifteen of
/// the whole believed range fit, each above the term the one before it
/// left and each with its take's term. The sixteenth is past the
/// budget: refused in the same words, it says nothing, and the log
/// says so once.
#[tokio::test]
async fn a_floor_past_the_budget_of_terms_is_refused_as_before_and_says_nothing() {
    // The subscriber of the Welcome's log case, for the same reason.
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

    let bed = bed(PATIENT).await;
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    let mut term = 1;
    for _ in 1..FLOORS_SPENT_MAX / FLOOR_BELIEVED {
        let high = term + FLOOR_BELIEVED;
        let status = floor(&bed.shared, GATEWAY, high, term).expect("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(said.terms(), [high]);
        term = high + 1;
    }
    let high = term + FLOOR_BELIEVED;
    for _ in 0..2 {
        let status = floor(&bed.shared, GATEWAY, high, term).expect("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            format!("the gateway's term floor {high} is above this controller's term {term}")
        );
    }
    assert!(said.terms().is_empty());

    let logged = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    let line = "this process has too few terms left for a gateway's floor";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
}

/// The floors of every process move the lease to the reach and no
/// further: a floor whose take would land past it is refused in the
/// same words, it says nothing, and the log says so once.
#[tokio::test]
async fn a_floor_past_the_reach_is_refused_as_before_and_says_nothing() {
    // The subscriber of the Welcome's log case, for the same reason.
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

    let bed = bed(PATIENT).await;
    let (door, said) = Said::door();
    bed.shared.floors.open(door);
    // The last floor a word moves the lease for: its take is the reach.
    let term = FLOOR_REACH - 2;
    let status = floor(&bed.shared, GATEWAY, FLOOR_REACH - 1, term).expect("refused");
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert_eq!(said.terms(), [FLOOR_REACH - 1]);
    let term = FLOOR_REACH;
    for high in [term + 1, term + 2] {
        let status = floor(&bed.shared, GATEWAY, high, term).expect("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            format!("the gateway's term floor {high} is above this controller's term {term}")
        );
    }
    assert!(said.terms().is_empty());

    let logged = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    let line = "a gateway's term floor is past the terms a floor may move the lease to";
    assert_eq!(logged.matches(line).count(), 1, "{logged}");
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

/// A `Hello` of the gateway on protocol 3 that counts `leases` on its
/// pages.
fn counting(leases: u32) -> proto::GatewayFrame {
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: leases,
        ..said
    };
    frame(0, Some(Frame::Hello(counts)))
}

/// One page of `leases` behind such a `Hello`, under the floor `floor`.
fn paged(floor: u64, leases: Vec<proto::LeaseAssertion>, last: bool) -> proto::GatewayFrame {
    frame(floor, Some(Frame::HelloPage(page(leases, last))))
}

/// A leader that issued none of a gateway's leases learns them from the
/// pages behind its `Hello`. The `Welcome` waits for the last page and
/// counts what stands. A dispatched lease is on file, booked on its
/// worker, and a later frame finds it; one that waited is filed by its
/// own `Dispatched`.
#[tokio::test]
async fn a_new_leader_restores_the_leases_its_gateways_pages_list_ahead_of_its_welcome() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    // The store's term is the led one: the listed ids are of a term
    // before it, an earlier leader's.
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let said = |id: u64, dispatched: bool| proto::LeaseAssertion {
        worker_id: served.0,
        dispatched,
        ..single(id)
    };
    let load = || objects.object_of(served).expect("its object").load();
    let state =
        |id: u64| MemoryStore::get(&bed.store, gateway, LeaseId(id)).map(|record| record.state);
    assert_eq!(load(), 0);

    let mut session = open(bed.addr).await;
    session.send(counting(3)).await;
    session.send(paged(0, vec![said(1, true)], false)).await;
    let early = timeout(Duration::from_millis(200), session.answers.message()).await;
    assert!(early.is_err(), "no Welcome ahead of the last page");
    assert_eq!(state(1), None, "and no lease ahead of it");
    session
        .send(paged(0, vec![said(2, true), said(3, false)], true))
        .await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((answer.seq, answer.term), (1, 1));
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (3, 0));
    for id in [1, 2] {
        assert!(
            matches!(state(id), Some(LeaseState::Dispatched { .. })),
            "{:?}",
            state(id)
        );
    }
    assert_eq!(state(3), None, "it waits for its dispatch");
    assert_eq!(load(), 2, "each dispatched lease books its worker");
    assert_eq!(MemoryStore::live(&bed.store, gateway), 2);

    session
        .send(frame(1, Some(Frame::Completed(a_completed(1, served)))))
        .await;
    session
        .send(frame(1, Some(Frame::Dispatched(a_dispatched(3)))))
        .await;
    // A second Hello is refused by name: the two before it were read.
    session.send(hello(GATEWAY)).await;
    assert_eq!(session.status().await.0, Code::FailedPrecondition);
    assert_eq!(state(1), None, "its end found the lease");
    assert!(matches!(state(3), Some(LeaseState::Dispatched { .. })));
    assert_eq!(load(), 2);
}

/// A leader that took none of a gateway's decisions learns its session
/// pins from the pages too, behind the leases. The `Welcome` counts the
/// pins that stand, and the session table holds each key on its page's
/// worker. A pin on a worker this replica does not list is read and not
/// restored.
#[tokio::test]
async fn a_new_leader_restores_the_pins_its_gateways_pages_list_behind_the_leases() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let running = AppliedSpec::validate(&keyed_document(600, 60)).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: 1,
        pin_count: 3,
        ..said
    };
    let listed = proto::HelloPage {
        pins: vec![
            pin(41, served.0, 30),
            pin(42, served.0 + 1, 30),
            pin(43, served.0, 5),
        ],
        ..page(
            vec![proto::LeaseAssertion {
                worker_id: served.0,
                dispatched: true,
                ..single(1)
            }],
            true,
        )
    };

    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(counts)))).await;
    session.send(frame(0, Some(Frame::HelloPage(listed)))).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (1, 2));
    let pinned = |key: u64| {
        let key = Session::from_raw(key);
        MemoryStore::with_snapshot(&bed.store, |world| {
            world.spec().engine().sessions().pins(key)
        })
    };
    assert_eq!(pinned(41), Some([served, WorkerId(0)]));
    assert_eq!(pinned(42), None, "on a worker that is not listed");
    assert_eq!(pinned(43), Some([served, WorkerId(0)]));
}

/// A controller that starts anew numbers its workers anew: no page of the
/// run before names a worker it lists by that worker's id. Each row of a
/// page states the fingerprint of its worker's registration key beside
/// the id, and the controller reads the row on the worker it registered
/// under that key. The `Welcome` counts the lease and the pin, the lease
/// books that worker, and the session's key is pinned on it. A row that
/// states no key, as a gateway of a build before the field does, names a
/// worker this controller does not list.
#[tokio::test]
async fn a_controller_started_anew_restores_a_lease_and_a_pin_by_their_workers_key() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let running = AppliedSpec::validate(&keyed_document(600, 60)).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    // The id the run before gave the worker, and its key's fingerprint.
    let key = "http://a:8000";
    let (was, worker_key) = (identity(key, 77), fingerprint(key.as_bytes()));
    assert!(was != served && !bed.store.holds(was));
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        lease_count: 2,
        pin_count: 2,
        ..said
    };
    let lease = |id: u64, worker_key: u64| proto::LeaseAssertion {
        worker_id: was.0,
        worker_key,
        dispatched: true,
        ..single(id)
    };
    let pinned = |session: u64, worker_key: u64| proto::Pin {
        worker_key,
        ..pin(session, was.0, 30)
    };
    let listed = proto::HelloPage {
        pins: vec![pinned(41, worker_key), pinned(42, 0)],
        ..page(vec![lease(1, worker_key), lease(2, 0)], true)
    };

    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(counts)))).await;
    session.send(frame(0, Some(Frame::HelloPage(listed)))).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (1, 1));
    let filed = |id: u64| {
        let record = MemoryStore::get(&bed.store, gateway, LeaseId(id));
        record.map(|record| (record.target, record.state))
    };
    assert!(
        matches!(filed(1), Some((target, LeaseState::Dispatched { .. })) if target == served),
        "{:?}",
        filed(1)
    );
    assert_eq!(filed(2), None, "it states no key");
    let load = objects.object_of(served).expect("its object").load();
    assert_eq!(load, 1, "the lease books the worker of its key");
    let pins = |key: u64| {
        let key = Session::from_raw(key);
        MemoryStore::with_snapshot(&bed.store, |world| {
            world.spec().engine().sessions().pins(key)
        })
    };
    assert_eq!(pins(41), Some([served, WorkerId(0)]));
    assert_eq!(pins(42), None, "it states no key");
}

/// A stream that is let go once its pages are restored, ahead of its
/// `Welcome`, leaves those leases on file: its gateway's dial read no
/// welcome inside its wait. The gateway's next hello pages the same leases.
/// Its `Welcome` counts them as held, and each still books its worker
/// once.
#[tokio::test]
async fn a_stream_let_go_ahead_of_its_welcome_leaves_its_restored_leases_for_the_next_hello() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let pages = || {
        let said = |id: u64| proto::LeaseAssertion {
            worker_id: served.0,
            dispatched: true,
            ..single(id)
        };
        paged(0, vec![said(1), said(2)], true)
    };
    let load = || objects.object_of(served).expect("its object").load();
    let state =
        |id: u64| MemoryStore::get(&bed.store, gateway, LeaseId(id)).map(|record| record.state);
    let on_file = || {
        [1, 2]
            .into_iter()
            .all(|id| matches!(state(id), Some(LeaseState::Dispatched { .. })))
    };

    // The first stream reads no frame: its gateway's wait for the welcome
    // ran out, and it lets the stream go behind the restore.
    let gone = open(bed.addr).await;
    gone.send(counting(2)).await;
    gone.send(pages()).await;
    let restored = async {
        while !on_file() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    };
    timeout(Duration::from_secs(5), restored)
        .await
        .expect("the pages are restored");
    drop(gone);

    let mut session = open(bed.addr).await;
    session.send(counting(2)).await;
    session.send(pages()).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the last page: {answer:?}");
    };
    assert_eq!((welcome.leases_restored, welcome.pins_restored), (2, 0));
    assert!(on_file(), "the leases stand as the first stream left them");
    assert_eq!(load(), 2, "each lease books its worker once");
    assert_eq!(MemoryStore::live(&bed.store, gateway), 2);
}

/// What ends a stream that owes its pages: a frame of another kind, a
/// wait past the deadline, a `Hello` that counts past the bound, a page
/// that reads wrong and a floor above the term on a page. None makes a
/// session, and none restores a lease.
#[tokio::test]
async fn a_stream_that_owes_its_pages_is_ended_by_name_and_restores_nothing() {
    let mut bed = bed_with(PATIENT, None, Some(Duration::from_secs(1))).await;
    bed.leads(1);
    bed.store.set_term(1);
    let gateway = told(GATEWAY).gateway();
    let objects = Arc::clone(&bed.shared.objects);
    let served = ready(
        &bed.store,
        &objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let said = |id: u64| proto::LeaseAssertion {
        worker_id: served.0,
        dispatched: true,
        ..single(id)
    };
    let nameless = proto::LeaseAssertion {
        worker_id: 0,
        ..said(2)
    };
    let dispatched = frame(0, Some(Frame::Dispatched(a_dispatched(1))));
    let past = format!(
        "Hello counts {} leases and 0 pins: a Hello counts {LEASES_MAX} of each at most",
        LEASES_MAX + 1
    );
    let owed: [(u32, Vec<proto::GatewayFrame>, Code, &str); 5] = [
        (
            1,
            vec![dispatched],
            Code::FailedPrecondition,
            "a Hello that counts a lease or a pin is followed by its pages: Dispatched came",
        ),
        (
            2,
            vec![paged(0, vec![said(1)], false)],
            Code::DeadlineExceeded,
            "no HelloPage came within 1s of the frame before it, or within six times that of its Hello",
        ),
        (LEASES_MAX + 1, Vec::new(), Code::ResourceExhausted, &past),
        (
            2,
            vec![paged(0, vec![said(1), nameless], true)],
            Code::InvalidArgument,
            "HelloPage.leases[1].worker_id is 0, which names none",
        ),
        (
            1,
            vec![paged(7, vec![said(1)], true)],
            Code::FailedPrecondition,
            "the gateway's term floor 7 is above this controller's term 1",
        ),
    ];
    for (count, frames, code, why) in owed {
        let mut session = open(bed.addr).await;
        session.send(counting(count)).await;
        for frame in frames {
            session.send(frame).await;
        }
        assert_eq!(session.status().await, (code, why.to_owned()));
        // The page that reads wrong alone is refused in words that begin
        // with the page's name: a link tells a refusal of its pages from
        // one behind them by that word.
        let named = why.starts_with(PAGE_NAMED);
        assert_eq!(named, code == Code::InvalidArgument, "{why}");
        assert!(!bed.present(Instant::now()), "{why}");
        assert_eq!(MemoryStore::live(&bed.store, gateway), 0, "{why}");
    }
}

/// A stream that waits for its pages reads the election's steps, as one
/// that waits for its `Hello` does: it ends at the step that finds the
/// fence closed.
#[tokio::test]
async fn a_stream_that_waits_for_its_pages_ends_at_the_step_that_finds_the_fence_closed() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.send(counting(1)).await;
    // The Hello is read, and the session waits for a page.
    tokio::time::sleep(Duration::from_millis(100)).await;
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

/// The pages of a `Hello` come within six of its deadlines in all. A
/// stream that hands one page inside each deadline is read on until that
/// time ends. The wait for its next page ends there, short of that page's
/// own deadline, and no gateway is welcomed. A page may list one pin
/// alone, so without the bound a stream could owe its pages for as long
/// as it counted pins.
#[tokio::test(start_paused = true)]
async fn a_stream_that_drips_its_pages_is_ended_by_their_whole_wait() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    assert_eq!(HELLO_DEADLINE * PAGES_DEADLINES, Duration::from_secs(30));
    let Some(Frame::Hello(said)) = hello(GATEWAY).frame else {
        panic!("a Hello");
    };
    let counts = proto::Hello {
        pin_count: 64,
        ..said
    };
    let one_pin = proto::HelloPage {
        pins: vec![proto::Pin::default()],
        ..proto::HelloPage::default()
    };
    let one_pin = frame(0, Some(Frame::HelloPage(one_pin)));
    let mut dripped = Driven::over(&bed.shared);
    dripped.begins(0);
    dripped.hand(&frame(0, Some(Frame::Hello(counts))));
    assert!(dripped.poll().is_pending(), "the Hello is read");
    // Seven pages, each four seconds behind the frame before it: inside
    // its own deadline, and the seventh at 28 seconds.
    for page in 1..=7 {
        tokio::time::advance(Duration::from_secs(4)).await;
        dripped.hand(&one_pin);
        assert!(dripped.poll().is_pending(), "page {page} is read");
    }
    // The eighth page's own deadline would end at 33 seconds. Its wait
    // ends at 30, with the pages' wait in all.
    tokio::time::advance(Duration::from_millis(1_999)).await;
    assert!(
        dripped.poll().is_pending(),
        "the pages' wait has a millisecond left"
    );
    tokio::time::advance(Duration::from_millis(1)).await;
    match dripped.poll() {
        Poll::Ready(Some(Err(ended))) => assert_eq!(
            (ended.code(), ended.message()),
            (
                Code::DeadlineExceeded,
                "no HelloPage came within 5s of the frame before it, or within six times that of its Hello"
            )
        ),
        other => panic!("the pages' whole wait did not end the stream: {other:?}"),
    }
    assert!(!bed.present(Instant::now()));
}

/// A session of the protocol before owes no page, whatever its `Hello`
/// counts: it is welcomed at once, with no lease restored, as a controller
/// of that protocol answers. A page it sends behind its `Welcome` ends it,
/// as that controller ends it.
#[tokio::test]
async fn a_session_of_the_protocol_before_is_asked_for_no_page() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let Some(Frame::Hello(said)) = counting(4).frame else {
        panic!("a Hello");
    };
    let older = proto::Hello {
        protocol_min: PROTOCOL_FLOOR,
        protocol_max: PROTOCOL_FLOOR,
        ..said
    };
    let mut session = open(bed.addr).await;
    session.send(frame(0, Some(Frame::Hello(older)))).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers the Hello: {answer:?}");
    };
    assert_eq!(
        (welcome.protocol, welcome.leases_restored),
        (PROTOCOL_FLOOR, 0)
    );
    session.send(paged(1, vec![single(1)], true)).await;
    assert_eq!(session.status().await.0, Code::Unimplemented);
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
    for count in 1..=7 {
        let failed = proto::Completed {
            status: 500,
            class: Class::ServerError.into(),
            ..a_completed(LeaseId::OWN | count, served)
        };
        session.send(frame(1, Some(Frame::Completed(failed)))).await;
    }
    // A second Hello is refused by name: the seven before it were read in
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
        "seven failed ends of one session open no breaker"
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
    let mut answers = Answers { sender, seq: 0 };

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

/// The tickets a `Turns` frame of `frame` names, with the frame's term.
fn turns_of(frame: proto::ControllerFrame) -> (u64, Vec<u64>) {
    match frame.frame {
        Some(controller_frame::Frame::Turns(turns)) => (frame.term, turns.tickets),
        other => panic!("a Turns frame: {other:?}"),
    }
}

/// The turns the engine lists for a session's gateway are told on the
/// session as `Turns`, in the order they were listed and under the
/// session's term. A list that grew while no session stood is told where
/// one starts. A frame names 1,024 tickets at most, and a longer list
/// goes on in the frame behind it.
#[tokio::test]
async fn a_session_tells_the_turns_listed_for_its_gateway() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    turns.tell(7);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    let ahead = turns_of(session.frame().await);
    assert_eq!(ahead, (1, vec![7]), "listed ahead of the session");

    turns.tell(8);
    turns.tell(9);
    assert_eq!(turns_of(session.frame().await), (1, vec![8, 9]));

    for id in 100..1_130 {
        turns.tell(id);
    }
    let (_, first) = turns_of(session.frame().await);
    let (_, rest) = turns_of(session.frame().await);
    assert_eq!((first.len(), rest.len()), (1_024, 6));
    assert_eq!(
        (first[0], first[1_023], rest[0], rest[5]),
        (100, 1_123, 1_124, 1_129)
    );
}

/// A session that a newer one replaced tells no turn: a frame on its
/// stream may reach no reader. Woken by its gateway's list, it leaves the
/// list as it stands and says the list's word again, so the session in
/// its place tells the list. A session that stands is not turned away,
/// and says no word.
#[tokio::test]
async fn a_replaced_session_leaves_its_gateways_turns_to_the_one_in_its_place() {
    let turns = Turned::default();
    turns.tell(7);
    // The replaced session is woken: the list's word is spent.
    turns.told().await;
    assert!(handed_on(Some(&turns), true));
    let said = timeout(Duration::from_secs(5), turns.told()).await;
    said.expect("the word is said again for the newer session");
    assert_eq!(turns.take(), [7], "the list stands");

    assert!(!handed_on(Some(&turns), false), "a session that stands");
    let silent = timeout(Duration::from_millis(50), turns.told()).await;
    assert!(silent.is_err(), "no word where the session tells the list");
}

/// A session that a newer one replaces between its wake and its take
/// takes no turn off the list. It was woken by the list, and its seat
/// stood at its first question. A newer session then took the seat and
/// the gateway's list. The older one asks its seat again where it takes
/// the list, under the list's lock: it takes nothing, writes no frame and
/// says the list's word again. The newer session tells the turn.
#[tokio::test]
async fn a_session_replaced_behind_its_wake_takes_no_turn_off_the_list() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let now = Instant::now();
    let welcome = || bed.shared.gateways.welcome(gateway, GATEWAY, 1, now);
    let seat = welcome().expect("a seat");
    let turns = bed.shared.turned_of(gateway);
    turns.tell(7);
    turns.told().await;
    assert!(!handed_on(Some(&turns), seat.replaced()), "its seat stands");

    let newer = welcome().expect("a seat");
    let theirs = bed.shared.turned_of(gateway);
    let (sender, mut written) = mpsc::channel(OUT_QUEUE);
    let mut answers = Answers { sender, seq: 0 };
    let stands = tell_turns(Some(&turns), || seat.replaced(), 1, &mut answers).await;
    assert!(!stands, "the seat is asked again where the list is taken");
    assert!(written.try_recv().is_err(), "no frame on its stream");

    let said = timeout(Duration::from_secs(5), theirs.told()).await;
    said.expect("the word is said again for the newer session");
    let stands = tell_turns(Some(&theirs), || newer.replaced(), 1, &mut answers).await;
    assert!(stands, "the newer session's seat");
    let frame = written.try_recv().expect("a frame").expect("no status");
    assert_eq!(turns_of(frame), (1, vec![7]), "the turn, told once");
}

/// A session that speaks a version older than the first that takes
/// tickets is told no turn. What the engine lists for its gateway stays
/// listed.
#[tokio::test]
async fn a_session_of_an_older_version_is_told_no_turn() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    turns.tell(7);
    let mut session = open(bed.addr).await;
    let mut offered = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = offered.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (2, 2);
    }
    session.send(offered).await;
    let welcome = session.frame().await;
    let welcomed = matches!(welcome.frame, Some(controller_frame::Frame::Welcome(_)));
    assert!(welcomed, "{welcome:?}");
    let silent = timeout(Duration::from_millis(100), session.answers.message()).await;
    assert!(silent.is_err(), "no frame behind the Welcome: {silent:?}");
    assert_eq!(turns.take(), [7], "it stays listed");
}

/// A replica that leads no more tells no turn. A turn listed behind a
/// fence that closed ends the session as a frame would: the `NotLeader`
/// goes first, and the ticket stays listed.
#[tokio::test]
async fn a_turn_listed_under_a_closed_fence_is_not_told() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up and no step is published: the session
    // learns of the closed fence at the turn alone.
    assert!(bed.elector.release().expect("the release"));
    turns.tell(7);
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert_eq!(turns.take(), [7], "it stays listed");
}

/// A hand given back stays a hand of its gateway: the frame it hands
/// next reaches that gateway's lease.
#[tokio::test]
async fn a_hand_given_back_hands_on_for_its_gateway() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    store
        .issue(lease(gateway, 1, Instant::now()))
        .expect("a lease");
    let mut hand = bed.shared.hand(gateway);
    hand.back();
    hand.released(&a_released(1)).expect("the frame reads");
    assert_eq!(
        MemoryStore::get(&store, gateway, LeaseId(1)).map(|record| record.state),
        None,
        "the release reached the gateway's lease"
    );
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

const NO_KIND: &str = "GatewayVeto names no kind: KIND_UNSPECIFIED is not a veto";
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

/// The frame's arm: a duration sets its kind's veto, `clear` or a zero
/// duration lifts it, and a veto of no kind ends the session by name.
#[tokio::test]
async fn a_veto_frame_sets_its_kinds_veto_and_a_clear_or_a_zero_duration_lifts_it() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.vetoes_restored, 0);

    session.send(veto(w, 1, MINUTE, false)).await;
    shows(&bed, w, true).await;
    session.send(veto(w, 1, MINUTE, true)).await;
    shows(&bed, w, false).await;
    // A kind this build has no name for, lifted by a zero duration.
    session.send(veto(w, 9, MINUTE, false)).await;
    shows(&bed, w, true).await;
    session.send(veto(w, 9, 0, false)).await;
    shows(&bed, w, false).await;

    session.send(veto(w, 0, MINUTE, false)).await;
    assert_eq!(
        session.status().await,
        (Code::InvalidArgument, NO_KIND.to_owned())
    );
    assert!(!vetoed(&bed, w), "a veto of no kind is not kept");
}

/// A frame that meets a closed fence is not applied: the session ends
/// with its `NotLeader` and the store shows no veto.
#[tokio::test]
async fn a_veto_that_meets_a_closed_fence_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up and no step is published: the frame itself
    // meets the fence.
    assert!(bed.elector.release().expect("the release"));
    session.send(veto(w, 1, MINUTE, false)).await;
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert!(!vetoed(&bed, w));
}

/// A gateway's vetoes ride its `Hello` and are held before the
/// `Welcome` leaves. A list that miscounts, or holds a veto of no kind,
/// refuses the `Hello` whole.
#[tokio::test]
async fn a_hellos_vetoes_are_held_before_the_welcome_and_a_malformed_list_refuses_it() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let assertion = |worker: WorkerId, kind: i32, remaining_micros: u32| proto::VetoAssertion {
        worker_id: worker.0,
        kind,
        remaining_micros,
    };
    let listing = |veto_count: u32, vetoes: Vec<proto::VetoAssertion>| {
        frame(
            0,
            Some(Frame::Hello(proto::Hello {
                gateway_id: GATEWAY.to_owned(),
                protocol_min: PROTOCOL_VERSION,
                protocol_max: PROTOCOL_VERSION,
                veto_count,
                vetoes,
                ..proto::Hello::default()
            })),
        )
    };

    // One veto more than a list holds, and one kind more than a worker
    // holds: each is one more than a ceiling of the controller's.
    let over = u32::try_from(LISTED_MAX + 1).expect("a small number");
    let long = (0..u64::from(over))
        .map(|n| assertion(WorkerId(1_000 + n), 1, MINUTE))
        .collect();
    let kinds = i32::try_from(KINDS_MAX + 1).expect("a small number");
    let many = (1..=kinds).map(|kind| assertion(w, kind, MINUTE)).collect();
    let refused = [
        (
            listing(2, vec![assertion(w, 1, MINUTE)]),
            Code::InvalidArgument,
            "Hello counts 2 vetoes and lists 1".to_owned(),
        ),
        (
            listing(2, vec![assertion(w, 1, MINUTE), assertion(w, 0, MINUTE)]),
            Code::InvalidArgument,
            "Hello lists a veto of no kind: KIND_UNSPECIFIED is not a veto".to_owned(),
        ),
        (
            listing(over, long),
            Code::ResourceExhausted,
            format!("Hello lists {over} vetoes: a list holds {LISTED_MAX} at most"),
        ),
        (
            listing(u32::try_from(kinds).expect("a small number"), many),
            Code::ResourceExhausted,
            format!("Hello lists more than {KINDS_MAX} kinds of veto on one worker"),
        ),
    ];
    for (hello, code, message) in refused {
        let mut session = open(bed.addr).await;
        session.send(hello).await;
        assert_eq!(session.status().await, (code, message));
        assert!(!vetoed(&bed, w), "nothing of a refused list is applied");
        assert!(!bed.present(Instant::now()), "and no presence is made");
    }

    // One veto the controller holds, one on a worker it holds no row
    // for, one with nothing remaining.
    let mut session = open(bed.addr).await;
    let list = vec![
        assertion(w, 1, MINUTE),
        assertion(WorkerId(77), 1, MINUTE),
        assertion(w, 2, 0),
    ];
    session.send(listing(3, list)).await;
    let welcome = match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    };
    assert_eq!(welcome.vetoes_restored, 1);
    // No wait: the veto was held before the Welcome left.
    assert!(vetoed(&bed, w));
}

/// A `Hello` of [`GATEWAY`] that lists `vetoes`, counted right.
fn hello_listing(vetoes: Vec<proto::VetoAssertion>) -> proto::GatewayFrame {
    frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            veto_count: u32::try_from(vetoes.len()).expect("a small number"),
            vetoes,
            ..proto::Hello::default()
        })),
    )
}

/// An entry with nothing remaining is no veto: it takes no place among
/// a worker's kinds. A ceiling of kinds that stand and one more that
/// ran out are a list the controller holds.
#[tokio::test]
async fn a_hellos_entry_with_nothing_remaining_takes_no_place_among_a_workers_kinds() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    let mut vetoes: Vec<proto::VetoAssertion> = (1..=kinds)
        .map(|kind| proto::VetoAssertion {
            worker_id: w.0,
            kind,
            remaining_micros: MINUTE,
        })
        .collect();
    vetoes.push(proto::VetoAssertion {
        worker_id: w.0,
        kind: kinds + 1,
        remaining_micros: 0,
    });
    let mut session = open(bed.addr).await;
    session.send(hello_listing(vetoes)).await;
    let welcome = match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    };
    assert_eq!(
        usize::try_from(welcome.vetoes_restored).ok(),
        Some(KINDS_MAX)
    );
}

/// A gateway holds a ceiling of vetoes, what its `Hello` lists whole:
/// the frame that would set one more ends the session by name, and
/// nothing of it is written.
#[tokio::test]
async fn a_veto_of_one_more_than_a_gateway_holds_ends_the_session_by_name() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    let vetoes: Vec<proto::VetoAssertion> = (0..VETOES_MAX / KINDS_MAX)
        .flat_map(|n| {
            let w = worker(&bed.store, &format!("http://w{n}:8000"));
            (1..=kinds).map(move |kind| proto::VetoAssertion {
                worker_id: w.0,
                kind,
                remaining_micros: MINUTE,
            })
        })
        .collect();
    let one_more = worker(&bed.store, "http://one-more:8000");
    let mut session = open(bed.addr).await;
    session.send(hello_listing(vetoes)).await;
    let welcome = match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    };
    assert_eq!(
        usize::try_from(welcome.vetoes_restored).ok(),
        Some(VETOES_MAX)
    );

    session.send(veto(one_more, 1, MINUTE, false)).await;
    assert_eq!(
        session.status().await,
        (
            Code::ResourceExhausted,
            format!("GatewayVeto would stand one veto more than the {VETOES_MAX} a gateway holds")
        )
    );
    assert!(!vetoed(&bed, one_more), "the refused veto is not written");
}

/// A worker holds a ceiling of kinds for one gateway: the frame that
/// would set one more ends the session by name, and what stands stays.
#[tokio::test]
async fn a_veto_of_one_kind_more_than_a_worker_holds_ends_the_session_by_name() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    for kind in 1..=kinds {
        session.send(veto(w, kind, MINUTE, false)).await;
    }
    session.send(veto(w, kinds + 1, MINUTE, false)).await;
    assert_eq!(
        session.status().await,
        (
            Code::ResourceExhausted,
            format!(
                "GatewayVeto would stand one kind more than the {KINDS_MAX} a worker holds for one gateway"
            )
        )
    );
    assert!(vetoed(&bed, w), "the kinds that stood stand");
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

/// The session's next frame is the push of `generation` over `document`,
/// numbered `seq` under term 1.
async fn pushed(session: &mut Opened, seq: u64, generation: u64, document: &str) {
    let answer = session.frame().await;
    assert_eq!((answer.seq, answer.term), (seq, 1), "{answer:?}");
    let Some(controller_frame::Frame::Spec(push)) = answer.frame else {
        panic!("a SpecPush is the next frame: {answer:?}");
    };
    assert_eq!(push.generation, generation);
    assert_eq!(push.document, document.as_bytes());
    assert_eq!(push.format, "yaml");
    assert!(!push.digest.is_empty());
    assert_eq!(push.needs, None);
}

/// The welcome states the generation the store runs, and that generation's
/// document follows it. A hello that states the same number is pushed the
/// document all the same: a controller that starts again counts anew, so a
/// number names no document across two starts.
#[tokio::test]
async fn a_welcome_states_the_generation_in_force_and_its_document_follows() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let first = spec(false);
    applied(&bed, &first);

    let mut session = open(bed.addr).await;
    let mut said = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = said.frame.as_mut() {
        hello.generation = 1;
    }
    session.send(said).await;
    let answer = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcome)) = answer.frame else {
        panic!("a Welcome answers a Hello: {answer:?}");
    };
    assert_eq!(welcome.generation, 1);
    pushed(&mut session, 2, 1, &first).await;
}

/// A session welcomed where the store runs no document is pushed nothing
/// behind its welcome. Each generation that enters while it stands is
/// pushed, in the order they entered.
#[tokio::test]
async fn a_standing_session_is_pushed_each_generation_that_enters() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.generation, 0);

    // The frames are numbered in a row: the first push is the session's
    // second frame, so nothing left between the welcome and it.
    let (first, second) = (spec(false), spec(true));
    applied(&bed, &first);
    pushed(&mut session, 2, 1, &first).await;
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;
}

/// A `SpecAck` ends nothing, taken or refused. The gateway's row keeps the
/// last one its standing session said, its reason cut to
/// [`ANSWER_ERROR_MAX`] bytes on a character's boundary, and the gateway's
/// next session starts with none.
#[tokio::test]
async fn a_spec_ack_is_kept_with_the_seat_and_ends_nothing() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (first, second) = (spec(false), spec(true));
    applied(&bed, &first);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    pushed(&mut session, 2, 1, &first).await;
    assert_eq!(bed.shared.gateways.answers(), []);

    let ack = |accepted: bool, error: &str| {
        let ack = proto::SpecAck {
            generation: 1,
            accepted,
            error: error.to_owned(),
        };
        frame(0, Some(Frame::SpecAck(ack)))
    };
    session.send(ack(true, "")).await;
    // A reason longer than the row keeps, with a character of two bytes
    // across the cut: the kept text ends ahead of that character.
    let long = format!("{}\u{e9} and more", "x".repeat(ANSWER_ERROR_MAX - 1));
    session.send(ack(false, &long)).await;
    let kept = SpecAnswer {
        generation: 1,
        accepted: false,
        error: "x".repeat(ANSWER_ERROR_MAX - 1),
    };
    // A session's frames are read in their order: the row shows the
    // second answer once both were read.
    let shown = async {
        while bed.shared.gateways.answers() != [(GATEWAY.to_owned(), kept.clone())] {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(Duration::from_secs(20), shown)
        .await
        .expect("the row shows the session's last answer");

    // The session stands behind both answers: the next generation is its
    // next frame.
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;

    // The gateway's next session has answered nothing yet.
    let mut again = open(bed.addr).await;
    again.welcomed(1).await;
    assert_eq!(bed.shared.gateways.answers(), []);
}

/// A generation that enters while the fence stands closed is not pushed:
/// the wake asks the fence first, and the session ends as at an election's
/// step, its `NotLeader` ahead of the status.
#[tokio::test]
async fn a_generation_that_enters_under_a_closed_fence_ends_the_session() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up and no step is published: the wake is the
    // session's first word of it.
    assert!(bed.elector.release().expect("the release"));
    applied(&bed, &spec(false));
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
}

/// A session welcomed where the store runs a generation whose bytes the
/// door does not hold is pushed nothing behind its welcome, which states
/// the generation. When a source shows the door that document, the door
/// keeps its bytes and the session is pushed them. Shown once more, the
/// document tells nothing: the session's next frame is the next
/// generation's push.
#[tokio::test]
async fn a_session_welcomed_ahead_of_its_documents_bytes_is_pushed_them_when_they_arrive() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let (first, second) = (spec(false), spec(true));
    // The store takes the document by its own entry, which passes no door.
    let mut running: PolicySpec = serde_yaml::from_str(&first).expect("a document");
    running.generation = 1;
    let running = AppliedSpec::validate(&running).expect("a valid document");
    bed.store.apply(running).expect("above the unbound start");

    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.generation, 1);

    // The frames are numbered in a row: the push is the session's second
    // frame, so nothing left between the welcome and it.
    applied(&bed, &first);
    pushed(&mut session, 2, 1, &first).await;
    applied(&bed, &first);
    applied(&bed, &second);
    pushed(&mut session, 3, 2, &second).await;
}
