use std::{
    convert::Infallible,
    future::{ready, Ready},
    iter::repeat,
    net::{Ipv4Addr, SocketAddr},
    pin::Pin,
    sync::mpsc,
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    response::Response,
    Router,
};
use prost::Message as _;
use tokio::{
    net::TcpListener,
    sync::mpsc::{unbounded_channel, UnboundedReceiver},
    task::{yield_now, JoinSet},
    time::{sleep, timeout},
};
use tonic::{
    codegen::tokio_stream::{iter, once, pending, Stream, StreamExt},
    server::{Grpc, StreamingService, UnaryService},
    service::{Interceptor, Routes},
    transport::{server::TcpIncoming, Endpoint, Server},
    Code, Request, Status, Streaming,
};

#[cfg(feature = "controller")]
pub(crate) use super::link::tests::key_of;
pub(crate) use super::link::tests::{poll, Peer};
use super::{
    blocking, controller_frame, decide_answer, fit, gateway_frame, hello, numbered, Answer, Busy,
    Client, ControllerFrame, Decide, DecideAnswer, DecideRequest, Decision, Error, GatewayFrame,
    GrandCentralClient, Link, Principal, Session, Stub, Welcome, ANSWER_WAIT, MAX_FRAME,
    MAX_REQUEST_ID, PRINCIPAL_ENTRY, PROTOCOL_FLOOR, PROTOCOL_VERSION,
};
use crate::service::proto::{
    busy, Completed, Credit, Dispatched, EncodePlaced, HashKind, LeaderInfo, LeaderRequest,
    ModelHashing, NotLeader, Released, RequestFacts, Target, VetoAssertion,
};

pub(super) mod h2_windows;

const SHORT: Duration = Duration::from_millis(300);
const ROOM: Duration = Duration::from_secs(10);

#[test]
fn every_call_states_the_gateway_in_one_metadata_entry() {
    let mut principal = Principal::of("gateway-1").expect("a plain id");
    let mut request = Request::new(());
    request
        .metadata_mut()
        .insert(PRINCIPAL_ENTRY, "another".parse().expect("a value"));
    let request = principal.call(request).expect("the entry is stated");
    let stated: Vec<&str> = request
        .metadata()
        .get_all(PRINCIPAL_ENTRY)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .collect();
    assert_eq!(stated, ["gateway-1"], "one entry, the client's own");
}

#[test]
fn an_id_no_metadata_entry_carries_is_refused_before_the_dial() {
    // Nothing listens at the address: a dial would fail by another name.
    let refused = blocking::Client::connect("http://127.0.0.1:9", "gate\nway");
    assert!(
        matches!(&refused, Err(Error::GatewayId(id)) if id == "gate\nway"),
        "{refused:?}"
    );
}

#[test]
fn the_hello_is_the_first_frame_and_states_the_floor_twice() {
    let standing = vec![VetoAssertion {
        worker_id: 9,
        kind: 1,
        remaining_micros: 5,
    }];
    let frame = hello("gateway-1", 7, 3, standing.clone());
    assert_eq!((frame.seq, frame.term_floor), (1, 7), "{frame:?}");
    let hello = match frame.frame {
        Some(gateway_frame::Frame::Hello(hello)) => Some(hello),
        _ => None,
    }
    .expect("the first frame is a hello");
    assert_eq!(hello.gateway_id, "gateway-1");
    assert_eq!(hello.term_seen, 7);
    assert_eq!(hello.generation, 3);
    assert_eq!(
        (hello.protocol_min, hello.protocol_max),
        (PROTOCOL_FLOOR, PROTOCOL_VERSION)
    );
    assert!(!hello.reads_counts, "{hello:?}");
    assert_eq!((hello.veto_count, hello.vetoes), (1, standing));
}

async fn answering(
    body: fn() -> Body,
) -> (SocketAddr, JoinSet<Result<(), tonic::transport::Error>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let answer = Router::new().fallback(move || async move {
        Response::builder()
            .header("content-type", "application/grpc")
            .body(body())
            .expect("a response")
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    (address, serving)
}

fn headers_alone() -> Body {
    Body::from_stream(pending::<Result<Bytes, Infallible>>())
}

fn one_message() -> Body {
    let message = once(Ok::<_, Infallible>(Bytes::from_static(&[0; 5])));
    Body::from_stream(message.chain(pending()))
}

fn welcome_under(term: u64) -> Body {
    one_frame(term, controller_frame::Frame::Welcome(Welcome::default()))
}

fn not_leader_under(term: u64) -> Body {
    let named = NotLeader {
        leader_address: "http://127.0.0.1:9".to_owned(),
        ..NotLeader::default()
    };
    one_frame(term, controller_frame::Frame::NotLeader(named))
}

fn one_frame(term: u64, frame: controller_frame::Frame) -> Body {
    frames(vec![under(term, Some(frame))])
}

fn under(term: u64, frame: Option<controller_frame::Frame>) -> ControllerFrame {
    ControllerFrame {
        term,
        frame,
        ..ControllerFrame::default()
    }
}

fn frames(frames: Vec<ControllerFrame>) -> Body {
    let messages = frames.into_iter().map(|frame| {
        // A message on the wire: its flag, its length, its bytes.
        let length = u32::try_from(frame.encoded_len()).expect("a short frame");
        let mut message = vec![0];
        message.extend(length.to_be_bytes());
        message.extend(frame.encode_to_vec());
        Ok::<_, Infallible>(Bytes::from(message))
    });
    Body::from_stream(iter(messages).chain(pending()))
}

fn welcome() -> controller_frame::Frame {
    controller_frame::Frame::Welcome(Welcome::default())
}

fn not_leader() -> controller_frame::Frame {
    controller_frame::Frame::NotLeader(NotLeader::default())
}

async fn mute() -> (SocketAddr, JoinSet<()>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let mut serving = JoinSet::new();
    serving.spawn(async move {
        let mut held = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            held.push(socket);
        }
    });
    (address, serving)
}

fn ran_out<T>(ended: &Result<T, Error>, what: &str, wait: Duration) -> bool {
    matches!(
        ended,
        Err(Error::NoAnswer { what: named, wait: bound }) if *named == what && *bound == wait
    )
}

async fn stub(address: SocketAddr) -> Stub {
    let channel = Endpoint::from_shared(format!("http://{address}"))
        .expect("a URI")
        .connect()
        .await
        .expect("the dial");
    let principal = Principal::of("gateway-1").expect("a plain id");
    GrandCentralClient::with_interceptor(channel, principal)
}

async fn stalled_open(address: SocketAddr, ends: &'static str) {
    let mut stub = stub(address).await;
    let opened = timeout(ROOM, Session::open(&mut stub, "gateway-1", 0, SHORT))
        .await
        .expect(ends);
    assert!(
        ran_out(&opened, "the session's welcome", SHORT),
        "{opened:?}"
    );
}

async fn stalled_ask(address: SocketAddr, ends: &'static str) {
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let asked = timeout(ROOM, Client::connect_within(endpoint, "gateway-1", SHORT))
        .await
        .expect(ends);
    assert!(ran_out(&asked, "the Leader ask", SHORT), "{asked:?}");
}

#[derive(Clone, Copy)]
struct Leads(fn() -> LeaderInfo);

impl UnaryService<LeaderRequest> for Leads {
    type Response = LeaderInfo;
    type Future = Ready<Result<tonic::Response<Self::Response>, Status>>;

    fn call(&mut self, _request: Request<LeaderRequest>) -> Self::Future {
        ready(Ok(tonic::Response::new((self.0)())))
    }
}

async fn leading(
    answer: fn() -> LeaderInfo,
) -> (SocketAddr, JoinSet<Result<(), tonic::transport::Error>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let answer = Router::new().fallback(move |request: axum::extract::Request| async move {
        Grpc::new(tonic_prost::ProstCodec::<LeaderInfo, LeaderRequest>::default())
            .unary(Leads(answer), request)
            .await
            .map(Body::new)
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    (address, serving)
}

#[tokio::test]
async fn a_leader_answer_below_the_clients_floor_is_refused() {
    let (deciding, _deciding) = deciding(|| (Vec::new(), None)).await;
    let (stream, _stub) = stream(deciding, 0).await;
    let (mut client, _welcoming) = holding(stream, ROOM).await;
    let (leading, _leading) = leading(|| LeaderInfo {
        term: 7,
        address: "old".to_owned(),
        ..LeaderInfo::default()
    })
    .await;
    client.stub = stub(leading).await;
    client.floor = 8;

    let refused = client.leader().await;

    assert!(
        matches!(refused, Err(Error::BelowFloor { term: 7, floor: 8 })),
        "a stale leader answer is refused: {refused:?}"
    );
    assert_eq!(
        client.term_floor(),
        8,
        "the floor remains at its high-water mark"
    );
}

#[tokio::test]
async fn a_welcome_that_never_comes_ends_the_wait_at_its_bound() {
    assert_eq!(ANSWER_WAIT, Duration::from_secs(5));
    let (address, _serving) = answering(headers_alone).await;
    stalled_open(
        address,
        "the client's own bound ends the wait for the welcome",
    )
    .await;
}

#[tokio::test]
async fn a_session_call_nothing_answers_ends_the_wait_at_its_bound() {
    let (address, _serving) = mute().await;
    stalled_open(
        address,
        "the client's own bound ends a session call nothing answers",
    )
    .await;
}

#[tokio::test]
async fn a_leader_ask_nothing_answers_ends_at_its_bound() {
    let (address, _serving) = mute().await;
    stalled_ask(
        address,
        "the client's own bound ends a Leader ask nothing answers",
    )
    .await;
}

#[tokio::test]
async fn a_leader_ask_whose_headers_came_alone_ends_at_its_bound() {
    let (address, _serving) = answering(headers_alone).await;
    stalled_ask(
        address,
        "the client's own bound ends a Leader ask whose headers came alone",
    )
    .await;
}

#[tokio::test]
async fn a_leader_ask_whose_answer_never_ends_ends_at_its_bound() {
    let (address, _serving) = answering(one_message).await;
    stalled_ask(
        address,
        "the client's own bound ends a Leader ask whose answer never ends",
    )
    .await;
}

#[tokio::test]
async fn an_endpoints_own_time_out_ends_a_leader_ask_as_a_status() {
    let (address, _serving) = mute().await;
    let endpoint = Endpoint::from_shared(format!("http://{address}"))
        .expect("a URI")
        .timeout(SHORT);
    let asked = timeout(
        ROOM / 2,
        Client::connect_within(endpoint, "gateway-1", ROOM),
    )
    .await
    .expect("the endpoint's own time-out ends a Leader ask nothing answers");
    assert!(matches!(asked, Err(Error::Status(_))), "{asked:?}");
}

#[tokio::test]
async fn a_dial_that_never_ends_ends_at_its_bound() {
    let dialed = timeout(
        ROOM,
        Client::over(std::future::pending(), "gateway-1", SHORT),
    )
    .await
    .expect("the client's own bound ends a dial that never ends");
    assert!(ran_out(&dialed, "the dial", SHORT), "{dialed:?}");
}

#[tokio::test]
async fn a_first_frame_that_is_no_welcome_ends_the_open_with_no_wait() {
    let (address, _serving) = answering(one_message).await;
    let mut stub = stub(address).await;
    let opened = timeout(ROOM / 2, Session::open(&mut stub, "gateway-1", 0, ROOM))
        .await
        .expect("a first frame that is no welcome ends the open with no wait for more");
    assert!(
        matches!(&opened, Err(Error::NoWelcome(why)) if why.contains("frame: None")),
        "{opened:?}"
    );
}

#[tokio::test]
async fn a_welcome_under_a_term_below_the_floor_is_refused() {
    let (address, _serving) = answering(|| welcome_under(6)).await;
    let mut stub = stub(address).await;
    let opened = Session::open(&mut stub, "gateway-1", 7, ROOM).await;
    assert!(
        matches!(opened, Err(Error::BelowFloor { term: 6, floor: 7 })),
        "{opened:?}"
    );
}

#[tokio::test]
async fn a_not_leader_under_a_term_below_the_floor_is_refused_unread() {
    let (address, _serving) = answering(|| not_leader_under(6)).await;
    let mut stub = stub(address).await;
    let opened = Session::open(&mut stub, "gateway-1", 7, ROOM).await;
    assert!(
        matches!(opened, Err(Error::BelowFloor { term: 6, floor: 7 })),
        "{opened:?}"
    );
}

#[tokio::test]
async fn a_welcome_under_the_floors_own_term_opens_the_session() {
    let (address, _serving) = answering(|| welcome_under(7)).await;
    let mut stub = stub(address).await;
    let opened = Session::open(&mut stub, "gateway-1", 7, ROOM).await;
    assert!(matches!(opened, Ok((_, _, 7))), "{opened:?}");
}

#[tokio::test]
async fn a_welcome_under_a_term_above_the_floor_opens_the_session() {
    let (address, _serving) = answering(|| welcome_under(8)).await;
    let mut stub = stub(address).await;
    let opened = Session::open(&mut stub, "gateway-1", 7, ROOM).await;
    assert!(matches!(opened, Ok((_, _, 8))), "{opened:?}");
}

#[test]
fn a_blocking_connect_that_fails_does_not_wait_for_a_lookup_it_started() {
    let (release, held) = mpsc::channel::<()>();
    let (told, ended) = mpsc::channel();
    let connecting = std::thread::spawn(move || {
        let dial = async move {
            let _lookup = tokio::task::spawn_blocking(move || held.recv());
            std::future::pending().await
        };
        let ended = blocking::Client::driven(Client::over(dial, "gateway-1", SHORT));
        told.send(ended.map(|_| ()))
    });
    let ended = ended
        .recv_timeout(ROOM)
        .expect("a failed connect returns while its lookup still runs");
    assert!(ran_out(&ended, "the dial", SHORT), "{ended:?}");
    drop(release);
    connecting
        .join()
        .expect("the connecting thread ends")
        .expect("the case took the connect's end");
}

#[test]
fn the_blocking_plain_form_ends_a_stalled_ask_at_the_named_bound() {
    let peers = tokio::runtime::Runtime::new().expect("a runtime");
    let (address, _serving) = peers.block_on(answering(headers_alone));
    let (told, asked) = mpsc::channel();
    std::thread::spawn(move || {
        let asked = blocking::Client::connect(&format!("http://{address}"), "gateway-1");
        told.send(asked.map(|_| ()))
    });
    let asked = asked
        .recv_timeout(ROOM)
        .expect("the named bound ends the blocking plain form's stalled ask");
    assert!(ran_out(&asked, "the Leader ask", ANSWER_WAIT), "{asked:?}");
}

#[test]
fn a_report_is_numbered_as_told_and_states_the_floor() {
    let report = gateway_frame::Frame::Dispatched(Dispatched::default());
    let frame = numbered(2, 7, report);
    assert_eq!((frame.seq, frame.term_floor), (2, 7), "{frame:?}");
    assert!(
        matches!(frame.frame, Some(gateway_frame::Frame::Dispatched(_))),
        "{frame:?}"
    );
}

#[tokio::test]
async fn a_first_frame_that_carries_nothing_below_the_floor_is_refused() {
    let (address, _serving) = answering(|| frames(vec![under(6, None)])).await;
    let mut stub = stub(address).await;
    let opened = Session::open(&mut stub, "gateway-1", 7, ROOM).await;
    assert!(
        matches!(opened, Err(Error::BelowFloor { term: 6, floor: 7 })),
        "{opened:?}"
    );
}

#[tokio::test]
async fn a_frame_after_the_welcome_below_the_floor_is_refused() {
    let (address, _serving) = answering(|| {
        frames(vec![
            under(7, Some(welcome())),
            under(6, Some(not_leader())),
        ])
    })
    .await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 7, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 7;
    let ended = session.end(&mut floor, ROOM).await;
    assert!(
        matches!(ended, Err(Error::BelowFloor { term: 6, floor: 7 })),
        "{ended:?}"
    );
}

#[tokio::test]
async fn a_frame_after_the_welcome_raises_the_floor_and_an_open_session_ends_the_wait() {
    let (address, _serving) = answering(|| {
        frames(vec![
            under(7, Some(welcome())),
            under(8, Some(not_leader())),
        ])
    })
    .await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 7, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 7;
    let ended = timeout(ROOM, session.end(&mut floor, SHORT))
        .await
        .expect("the client's own bound ends the wait for the session's end");
    assert!(ran_out(&ended, "the session's end", SHORT), "{ended:?}");
    assert_eq!(floor, 8, "the frame's term raised the floor");
}

#[tokio::test]
async fn a_report_into_a_session_whose_peer_stopped_reading_ends_at_its_bound() {
    let (address, _serving) = answering(|| welcome_under(0)).await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 0;
    let waited: Result<(), Error> = timeout(ROOM * 2, async {
        loop {
            let report = gateway_frame::Frame::Completed(Completed {
                lease_id: u64::MAX,
                served: u64::MAX,
                ttft_micros: u32::MAX,
                tokens_in: u32::MAX,
                tokens_out: u32::MAX,
                duration_micros: u32::MAX,
                ..Completed::default()
            });
            session.send(&mut floor, report, SHORT).await?;
        }
    })
    .await
    .expect("a peer that reads nothing leaves a report waiting for room");
    assert!(ran_out(&waited, "the session's queue", SHORT), "{waited:?}");
}

struct Ends(fn() -> Result<(), Status>);

impl StreamingService<GatewayFrame> for Ends {
    type Response = ControllerFrame;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<ControllerFrame, Status>> + Send>>;
    type Future = Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

    fn call(&mut self, _request: Request<Streaming<GatewayFrame>>) -> Self::Future {
        let end = (self.0)().err().map(Err);
        let answers = iter([Ok(under(0, Some(welcome())))]).chain(iter(end));
        ready(Ok(tonic::Response::new(Box::pin(answers))))
    }
}

async fn ending(
    end: fn() -> Result<(), Status>,
) -> (SocketAddr, JoinSet<Result<(), tonic::transport::Error>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let answer = Router::new().fallback(move |request: axum::extract::Request| async move {
        Grpc::new(tonic_prost::ProstCodec::<ControllerFrame, GatewayFrame>::default())
            .streaming(Ends(end), request)
            .await
            .map(Body::new)
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    (address, serving)
}

async fn keeping() -> (
    SocketAddr,
    JoinSet<Result<(), tonic::transport::Error>>,
    UnboundedReceiver<GatewayFrame>,
) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let (keep, kept) = unbounded_channel();
    let (call, mut calls) = unbounded_channel::<Body>();
    let answer = Router::new().fallback(move |request: axum::extract::Request| {
        let _ = call.send(request.into_body());
        async {
            Response::builder()
                .header("content-type", "application/grpc")
                .body(welcome_under(0))
                .expect("a response")
        }
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    serving.spawn(async move {
        while let Some(sent) = calls.recv().await {
            let mut sent = sent.into_data_stream();
            let mut bytes = Vec::new();
            while let Some(Ok(chunk)) = sent.next().await {
                bytes.extend(chunk);
                while let Some(length) = bytes.get(1..5) {
                    let length = u32::from_be_bytes(length.try_into().expect("four bytes"));
                    let end = 5 + usize::try_from(length).expect("a short frame");
                    let Some(message) = bytes.get(5..end) else {
                        break;
                    };
                    let frame = GatewayFrame::decode(message).expect("a gateway's frame");
                    let _ = keep.send(frame);
                    bytes.drain(..end);
                }
            }
        }
        Ok(())
    });
    (address, serving, kept)
}

#[tokio::test]
async fn an_ended_sessions_status_is_told_again_at_each_ask() {
    let (address, _serving) =
        ending(|| Err(Status::invalid_argument("the frame reads wrong"))).await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 0;
    for ask in ["the first ask", "a second ask"] {
        let ended = session
            .end(&mut floor, ROOM)
            .await
            .expect("the stream's end is read");
        assert_eq!(
            ended.code(),
            Code::InvalidArgument,
            "{ask} reads the status the stream ended with: {ended:?}"
        );
    }
    let report = gateway_frame::Frame::Released(Released::default());
    let reported = session.send(&mut floor, report, ROOM).await;
    assert!(
        matches!(&reported, Err(Error::Status(status)) if status.code() == Code::InvalidArgument),
        "a report into the ended session tells the status it ended with: {reported:?}"
    );
    assert_eq!(session.seq, 1, "a refused report takes no number");
}

#[tokio::test]
async fn a_clean_end_is_told_as_an_ok_status_at_each_ask() {
    let (address, _serving) = ending(|| Ok(())).await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 0;
    for ask in ["the first ask", "a second ask"] {
        let ended = session
            .end(&mut floor, ROOM)
            .await
            .expect("the stream's end is read");
        assert_eq!(ended.code(), Code::Ok, "{ask} reads a clean end: {ended:?}");
    }
    let report = gateway_frame::Frame::Released(Released::default());
    let reported = session.send(&mut floor, report, ROOM).await;
    assert!(
        matches!(&reported, Err(Error::Status(status)) if status.code() == Code::Ok),
        "a report into a cleanly ended session tells its Ok status: {reported:?}"
    );
}

#[tokio::test]
async fn the_reference_client_sends_no_digest_for_settings_it_does_not_know() {
    let (address, _serving, mut kept) = keeping().await;
    let mut stub = stub(address).await;
    let (_session, ..) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    let first = timeout(ROOM, kept.recv())
        .await
        .expect("the peer reads the hello")
        .expect("the session stands");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame must be a hello");
    };
    assert!(hello.settings_digest.is_empty());
}

#[tokio::test]
async fn each_report_is_numbered_after_the_last_and_states_the_floor_of_its_minute() {
    let (address, _serving, mut kept) = keeping().await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    for mut floor in [0, 0, 9] {
        let report = gateway_frame::Frame::Dispatched(Dispatched::default());
        session
            .send(&mut floor, report, ROOM)
            .await
            .expect("the report is queued");
    }
    let mut read = Vec::new();
    while read.len() < 4 {
        let frame = timeout(ROOM, kept.recv())
            .await
            .expect("the peer reads the session's frames")
            .expect("the peer keeps each frame");
        read.push((frame.seq, frame.term_floor));
    }
    assert_eq!(
        read,
        [(1, 0), (2, 0), (3, 0), (4, 9)],
        "the hello, then each report numbered after the last and stating the floor of its minute"
    );
}

#[tokio::test]
async fn a_report_after_a_kept_end_is_refused_while_the_queue_still_takes_frames() {
    let (address, _serving, mut kept) = keeping().await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 0;
    let ends = [
        (
            Status::invalid_argument("the frame reads wrong"),
            Code::InvalidArgument,
        ),
        (Status::ok("the session's stream ended"), Code::Ok),
    ];
    for (ended, code) in ends {
        session.ended = Some(ended);
        let report = gateway_frame::Frame::Released(Released::default());
        let reported = session.send(&mut floor, report, ROOM).await;
        assert!(
            matches!(&reported, Err(Error::Status(status)) if status.code() == code),
            "a report after a kept end tells its status and queues nothing: {reported:?}"
        );
        assert_eq!(session.seq, 1, "a refused report takes no number");
    }
    session.ended = None;
    let report = gateway_frame::Frame::Dispatched(Dispatched::default());
    session
        .send(&mut floor, report, ROOM)
        .await
        .expect("the report is queued");
    let mut read = Vec::new();
    for _ in 0..2 {
        let frame = timeout(ROOM, kept.recv())
            .await
            .expect("the peer reads a frame")
            .expect("the peer keeps each frame");
        read.push((frame.seq, frame.frame));
    }
    assert!(
        matches!(
            read.as_slice(),
            [
                (1, Some(gateway_frame::Frame::Hello(_))),
                (2, Some(gateway_frame::Frame::Dispatched(_)))
            ]
        ),
        "no refused report reached the peer: {read:?}"
    );
}

#[tokio::test]
async fn a_report_reads_the_frames_that_came_behind_the_welcome() {
    let (address, _serving) = answering(|| {
        frames(vec![
            under(7, Some(welcome())),
            under(8, None),
            under(9, None),
        ])
    })
    .await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 7, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 7;
    timeout(ROOM, async {
        while floor < 9 {
            let report = gateway_frame::Frame::Dispatched(Dispatched::default());
            session
                .send(&mut floor, report, ROOM)
                .await
                .expect("the report is queued");
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a report reads the frames behind the welcome");
    assert!(session.ended.is_none(), "the stream stands");
}

#[tokio::test]
async fn a_report_that_reads_a_frame_below_the_floor_is_not_queued() {
    let (address, _serving) = answering(|| {
        frames(vec![
            under(7, Some(welcome())),
            under(6, Some(not_leader())),
        ])
    })
    .await;
    let mut stub = stub(address).await;
    let (mut session, ..) = Session::open(&mut stub, "gateway-1", 7, ROOM)
        .await
        .expect("the welcome opens the session");
    let mut floor = 7;
    let (refused, before) = timeout(ROOM, async {
        loop {
            let report = gateway_frame::Frame::Dispatched(Dispatched::default());
            let before = session.seq;
            if let Err(refused) = session.send(&mut floor, report, ROOM).await {
                return (refused, before);
            }
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a report reads the frame behind the welcome");
    assert!(
        matches!(refused, Error::BelowFloor { term: 6, floor: 7 }),
        "{refused:?}"
    );
    assert_eq!(session.seq, before, "a refused report takes no number");
}

fn leads_under_four() -> LeaderInfo {
    LeaderInfo {
        term: 4,
        ..LeaderInfo::default()
    }
}

async fn refusing_decide() -> (SocketAddr, JoinSet<Result<(), tonic::transport::Error>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let answer = Router::new().fallback(|request: axum::extract::Request| async move {
        let call = request.uri().path().rsplit('/').next().map(str::to_owned);
        let grpc = Response::builder().header("content-type", "application/grpc");
        match call.as_deref() {
            Some("Leader") => {
                let codec = tonic_prost::ProstCodec::<LeaderInfo, LeaderRequest>::default();
                Grpc::new(codec)
                    .unary(Leads(leads_under_four), request)
                    .await
                    .map(Body::new)
            }
            Some("Session") => {
                let first = ControllerFrame {
                    gateways: Some(4),
                    ..under(4, Some(welcome()))
                };
                grpc.body(frames(vec![first])).expect("a response")
            }
            // `RESOURCE_EXHAUSTED`, in an answer of headers alone.
            _ => grpc
                .header("grpc-status", "8")
                .body(Body::empty())
                .expect("a response"),
        }
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    (address, serving)
}

#[tokio::test]
async fn a_link_keeps_the_count_of_a_welcome_whose_decide_stream_is_refused() {
    let (address, _serving) = refusing_decide().await;
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let link = Link::idle();
    let dialed = link.redial(endpoint, "gateway-1").await;
    assert!(
        matches!(&dialed, Err(Error::Status(status)) if status.code() == Code::ResourceExhausted),
        "{dialed:?}"
    );
    assert!(!link.stands(), "no session started");
    assert_eq!(link.serving_bounds().borrow().0, 4, "the welcome's count");
    assert_eq!(link.term_floor(), 4, "under the welcome's term");
}

#[test]
fn the_blocking_runtimes_drop_does_not_wait_for_a_task_it_still_runs() {
    let (release, held) = mpsc::channel::<()>();
    let (told, dropped) = mpsc::channel();
    let dropping = std::thread::spawn(move || {
        let runtime = blocking::Background::start()?;
        runtime.drive(async move {
            drop(tokio::task::spawn_blocking(move || held.recv()));
            Ok(())
        })?;
        drop(runtime);
        told.send(())
            .map_err(|_| Error::NoWelcome("the case left".to_owned()))
    });
    dropped
        .recv_timeout(ROOM)
        .expect("the runtime's drop returns while its task still runs");
    drop(release);
    dropping
        .join()
        .expect("the dropping thread ends")
        .expect("the case took the drop's end");
}

type End = Option<Result<(), Status>>;

type Script = fn() -> (Vec<DecideAnswer>, End);

#[derive(Clone, Copy)]
struct Decides(Script, Option<Duration>);

impl StreamingService<DecideRequest> for Decides {
    type Response = DecideAnswer;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<DecideAnswer, Status>> + Send>>;
    type Future = Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

    fn call(&mut self, _request: Request<Streaming<DecideRequest>>) -> Self::Future {
        let (frames, end) = (self.0)();
        let frames = iter(frames.into_iter().map(Ok));
        let answers: Self::ResponseStream = match (self.1, end) {
            (Some(drip), _) => {
                let credits = iter(repeat(())).then(move |()| async move {
                    sleep(drip).await;
                    Ok::<_, Status>(told(0, b"", credit(1)))
                });
                Box::pin(frames.chain(credits))
            }
            (None, None) => Box::pin(frames.chain(pending())),
            (None, Some(end)) => Box::pin(frames.chain(iter(end.err().map(Err)))),
        };
        ready(Ok(tonic::Response::new(answers)))
    }
}

async fn deciding(script: Script) -> (SocketAddr, JoinSet<Result<(), tonic::transport::Error>>) {
    peer(Decides(script, None)).await
}

async fn peer(decides: Decides) -> (SocketAddr, JoinSet<Result<(), tonic::transport::Error>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let answer = Router::new().fallback(move |request: axum::extract::Request| async move {
        Grpc::new(tonic_prost::ProstCodec::<DecideAnswer, DecideRequest>::default())
            .streaming(decides, request)
            .await
            .map(Body::new)
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    (address, serving)
}

fn told(term: u64, id: &[u8], answer: impl Into<Option<decide_answer::Answer>>) -> DecideAnswer {
    DecideAnswer {
        request_id: id.to_vec(),
        term,
        answer: answer.into(),
        encode: None,
    }
}

fn decision() -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision::default())
}

fn credit(window: u32) -> decide_answer::Answer {
    decide_answer::Answer::Credit(Credit { window })
}

fn ask(id: &[u8]) -> DecideRequest {
    DecideRequest {
        request_id: id.to_vec(),
        ..DecideRequest::default()
    }
}

async fn stream(address: SocketAddr, window: u32) -> (Decide, Stub) {
    let mut stub = stub(address).await;
    let stream = Decide::open(&mut stub, window, ROOM)
        .await
        .expect("the stream opens");
    (stream, stub)
}

async fn asked(stream: &mut Decide, floor: &mut u64, id: &[u8]) -> Result<Answer, Error> {
    stream.send(floor, ask(id), ROOM).await?;
    stream.answer(floor, id, ROOM).await
}

#[tokio::test]
async fn a_credit_on_the_way_to_an_answer_adds_its_window() {
    let (address, _serving) = deciding(|| {
        (
            vec![told(1, b"", credit(5)), told(1, b"a", decision())],
            None,
        )
    })
    .await;
    let (mut stream, _stub) = stream(address, 3).await;
    let mut floor = 0;
    stream
        .send(&mut floor, ask(b"a"), ROOM)
        .await
        .expect("the ask is queued");
    assert_eq!(
        stream.credit, 2,
        "the ask spent one of the stream's credits"
    );
    let answer = stream.answer(&mut floor, b"a", ROOM).await;
    assert!(
        matches!(&answer, Ok(Answer::Decision(told, None)) if *told == Decision::default()),
        "{answer:?}"
    );
    assert_eq!(
        stream.credit, 7,
        "the credit frame added its window to the credit the stream held"
    );
    assert_eq!(floor, 1, "a frame's term raises the floor");
}

#[tokio::test]
async fn an_answer_hands_where_an_encode_requests_items_go() {
    fn placed() -> EncodePlaced {
        let encoder = |id| Target {
            id,
            ..Target::default()
        };
        EncodePlaced {
            encoders: vec![encoder(9), encoder(4)],
            one: false,
            overload_lifted: true,
        }
    }
    let (address, _serving) = deciding(|| {
        let frame = DecideAnswer {
            encode: Some(placed()),
            ..told(1, b"a", decision())
        };
        (vec![frame], None)
    })
    .await;
    let (mut stream, _stub) = stream(address, 1).await;
    let answer = asked(&mut stream, &mut 0, b"a").await;
    assert!(
        matches!(&answer, Ok(Answer::Decision(_, Some(told))) if *told == placed()),
        "{answer:?}"
    );
}

#[tokio::test]
async fn an_ask_with_no_credit_is_refused_at_the_door_and_queues_nothing() {
    let (address, _serving) = deciding(|| (Vec::new(), None)).await;
    let (mut stream, _stub) = stream(address, 0).await;
    let refused = stream.send(&mut 0, ask(b"a"), ROOM).await;
    assert!(
        matches!(refused, Err(Error::NoCredit)),
        "an ask with no credit is refused at the door: {refused:?}"
    );
    assert_eq!(
        stream.requests.capacity(),
        1,
        "the queue's one place is free"
    );
}

#[tokio::test]
async fn credit_the_stream_already_holds_is_read_at_the_door() {
    let (address, _serving) = deciding(|| (vec![told(0, b"", credit(2))], None)).await;
    let (mut stream, _stub) = stream(address, 0).await;
    let mut floor = 0;
    let queued = timeout(ROOM, async {
        loop {
            match stream.send(&mut floor, ask(b"a"), SHORT).await {
                Err(Error::NoCredit) => yield_now().await,
                queued => break queued,
            }
        }
    })
    .await
    .expect("the credit frame comes and the door reads it");
    queued.expect("the ask is queued on the credit the frame brought");
    assert_eq!(stream.credit, 1, "two came and the ask spent one");
}

#[tokio::test]
async fn an_answer_no_ask_stands_for_is_no_decision_at_the_door() {
    let (address, _serving) = deciding(|| (vec![told(0, b"a", decision())], None)).await;
    let (mut stream, _stub) = stream(address, 0).await;
    let read = timeout(ROOM, async {
        loop {
            match stream.send(&mut 0, ask(b"b"), SHORT).await {
                Err(Error::NoCredit) => yield_now().await,
                read => break read,
            }
        }
    })
    .await
    .expect("the answer comes and the door reads it");
    assert!(
        matches!(read, Err(Error::NoDecision(_))),
        "an answer no ask stands for is no decision: {read:?}"
    );
}

#[tokio::test]
async fn an_answer_or_a_credit_under_a_term_below_the_floor_is_refused() {
    let scripts: [Script; 2] = [
        || (vec![told(3, b"a", decision())], None),
        || (vec![told(3, b"", credit(9))], None),
    ];
    for script in scripts {
        let (address, _serving) = deciding(script).await;
        let (mut stream, _stub) = stream(address, 1).await;
        let mut floor = 5;
        let refused = asked(&mut stream, &mut floor, b"a").await;
        assert!(
            matches!(refused, Err(Error::BelowFloor { term: 3, floor: 5 })),
            "a frame below the floor is refused: {refused:?}"
        );
        assert_eq!(
            (floor, stream.credit),
            (5, 0),
            "a refused frame moves neither the floor nor the credit"
        );
    }
}

#[tokio::test]
async fn a_busy_is_handed_out_as_it_came_and_its_term_raises_the_floor() {
    let (address, _serving) = deciding(|| {
        let busy = Busy {
            reason: busy::Reason::NotLeader.into(),
            retry_after_micros: 7,
        };
        let busy = decide_answer::Answer::Busy(busy);
        (vec![told(9, b"a", busy)], None)
    })
    .await;
    let (mut stream, _stub) = stream(address, 1).await;
    let mut floor = 5;
    let answer = asked(&mut stream, &mut floor, b"a").await;
    assert!(
        matches!(&answer, Ok(Answer::Busy(busy))
            if busy.reason() == busy::Reason::NotLeader && busy.retry_after_micros == 7),
        "{answer:?}"
    );
    assert_eq!(floor, 9);
}

#[tokio::test]
async fn an_answer_that_is_not_the_asks_own_is_no_decision() {
    let scripts: [Script; 2] = [
        || (vec![told(1, b"b", decision())], None),
        || (vec![told(1, b"a", None::<decide_answer::Answer>)], None),
    ];
    for script in scripts {
        let (address, _serving) = deciding(script).await;
        let (mut stream, _stub) = stream(address, 1).await;
        let answer = asked(&mut stream, &mut 0, b"a").await;
        assert!(
            matches!(answer, Err(Error::NoDecision(_))),
            "an answer that is not the ask's own is no decision: {answer:?}"
        );
    }
}

#[tokio::test]
async fn an_ask_on_a_stream_that_ended_tells_the_status_it_ended_with() {
    let scripts: [(Script, Code); 2] = [
        (
            || {
                let closed = Status::unavailable("the listeners closed");
                (Vec::new(), Some(Err(closed)))
            },
            Code::Unavailable,
        ),
        (|| (Vec::new(), Some(Ok(()))), Code::Ok),
    ];
    for (script, code) in scripts {
        let (address, _serving) = deciding(script).await;
        let (mut stream, _stub) = stream(address, 1).await;
        let answer = asked(&mut stream, &mut 0, b"a").await;
        assert!(
            matches!(&answer, Err(Error::Status(status)) if status.code() == code),
            "an ask on an ended stream tells its status: {answer:?}"
        );
    }
}

#[tokio::test]
async fn an_ask_into_a_queue_the_streams_end_closed_tells_that_end_and_spends_nothing() {
    let (address, _serving) = deciding(|| {
        let closed = Status::unavailable("the listeners closed");
        (Vec::new(), Some(Err(closed)))
    })
    .await;
    let (mut stream, _stub) = stream(address, 1).await;
    timeout(ROOM, async {
        while !stream.requests.is_closed() {
            yield_now().await;
        }
    })
    .await
    .expect("the connection drops an ended call's queue");
    let refused = stream.send(&mut 0, ask(b"a"), ROOM).await;
    assert!(
        matches!(&refused, Err(Error::Status(status)) if status.code() == Code::Unavailable),
        "an ask into a closed queue tells the stream's end: {refused:?}"
    );
    assert_eq!(
        stream.credit, 1,
        "an ask the closed queue refused spent nothing"
    );
}

#[tokio::test]
async fn an_ask_no_answer_comes_for_ends_at_the_clients_bound() {
    let (address, _serving) = deciding(|| (Vec::new(), None)).await;
    let (mut stream, _stub) = stream(address, 1).await;
    let mut floor = 0;
    stream
        .send(&mut floor, ask(b"a"), ROOM)
        .await
        .expect("the ask is queued");
    let waited = timeout(ROOM, stream.answer(&mut floor, b"a", SHORT))
        .await
        .expect("the client's own bound ends the wait for a decision");
    assert!(ran_out(&waited, "the decision", SHORT), "{waited:?}");
}

#[tokio::test]
async fn a_decide_call_nothing_answers_ends_its_open_at_the_bound() {
    let (address, _serving) = mute().await;
    let mut stub = stub(address).await;
    let opened = timeout(ROOM, Decide::open(&mut stub, 1, SHORT))
        .await
        .expect("the client's own bound ends an open nothing answers");
    assert!(
        ran_out(&opened, "the decide stream's open", SHORT),
        "{opened:?}"
    );
}

#[tokio::test]
async fn an_ask_into_a_stream_whose_peer_stopped_reading_ends_at_its_bound() {
    let (address, _serving) = answering(headers_alone).await;
    let (mut stream, _stub) = stream(address, u32::MAX).await;
    let waited: Result<(), Error> = timeout(ROOM * 2, async {
        loop {
            let ask = sized(1, 4_000, MAX_FRAME);
            stream.send(&mut 0, ask, SHORT).await?;
        }
    })
    .await
    .expect("a peer that reads nothing leaves an ask waiting for room");
    assert!(
        ran_out(&waited, "the decide stream's queue", SHORT),
        "{waited:?}"
    );
}

pub(crate) fn sized(id: usize, hashes: usize, size: usize) -> DecideRequest {
    let mut request = DecideRequest {
        request_id: vec![7; id],
        facts: Some(RequestFacts {
            block_hashes: (0u64..).take(hashes).collect(),
            ..RequestFacts::default()
        }),
        constraints: None,
        again: false,
        ..Default::default()
    };
    // A longer name is written with a longer length: fill, then mend.
    let mut name = size - request.encoded_len();
    for _ in 0..4 {
        let facts = request.facts.as_mut().expect("the ask states facts");
        facts.model = "m".repeat(name);
        let now = request.encoded_len();
        if now == size {
            return request;
        }
        name = name + size - now;
    }
    panic!("no ask of {hashes} hashes is {size} bytes as encoded");
}

fn hashes(request: &DecideRequest) -> &[u64] {
    request
        .facts
        .as_ref()
        .map_or(&[], |facts| &facts.block_hashes)
}

#[test]
fn an_id_outside_the_calls_range_is_refused_at_the_door() {
    assert_eq!((MAX_REQUEST_ID, MAX_FRAME), (256, 65_536));
    for (id, taken) in [(0, false), (1, true), (256, true), (257, false)] {
        match fit(&mut ask(&vec![7; id])) {
            Ok(0) => assert!(taken, "an id of {id} bytes is in the range"),
            Err(Error::RequestId(told)) => assert!(!taken && told == id, "{id}: {told}"),
            other => panic!("an id of {id} bytes: {other:?}"),
        }
    }
}

#[test]
fn a_frame_at_the_bound_keeps_its_hashes_and_one_past_it_loses_its_last() {
    let mut whole = sized(1, 4_000, MAX_FRAME);
    assert_eq!(fit(&mut whole).expect("a frame at the bound"), 0);
    assert_eq!(hashes(&whole).len(), 4_000);
    // The bytes over, and the hashes they cost: eight bytes a hash.
    for (over, cut) in [(1, 1), (8, 1), (9, 2), (17, 3)] {
        let mut request = sized(1, 4_000, MAX_FRAME + over);
        let fitted = fit(&mut request).expect("hashes to cut");
        assert_eq!(fitted, cut, "{over} bytes over");
        assert!(request.encoded_len() <= MAX_FRAME, "{over} bytes over");
        let head: Vec<u64> = (0u64..).take(4_000 - cut).collect();
        assert_eq!(hashes(&request), head, "the head stays and the tail goes");
        assert!(request
            .facts
            .is_some_and(|facts| facts.model.len() > 30_000));
    }
}

#[test]
fn a_cut_that_shortens_the_lists_length_takes_one_hash_fewer() {
    // 2,048 hashes are 16,384 bytes, the least a three-byte length counts; with one hash fewer the
    // length takes two bytes, so one hash pays for nine bytes over.
    let mut request = sized(1, 2_048, MAX_FRAME + 9);
    let fitted = fit(&mut request).expect("hashes to cut");
    assert_eq!(fitted, 1, "one hash pays for nine bytes over");
    assert_eq!(request.encoded_len(), MAX_FRAME);
}

#[test]
fn a_frame_past_the_bound_with_no_hash_left_is_the_callers_error() {
    // A lone hash and its list take ten bytes off a frame eleven over.
    for held in [0, 1] {
        let mut request = sized(1, held, MAX_FRAME + 11);
        let refused = fit(&mut request);
        assert!(
            matches!(refused, Err(Error::TooLarge(size)) if size == MAX_FRAME + 11),
            "{held} hashes: {refused:?}"
        );
    }
}

async fn holding(
    stream: Decide,
    wait: Duration,
) -> (Client, JoinSet<Result<(), tonic::transport::Error>>) {
    let (address, serving) = answering(|| welcome_under(0)).await;
    let mut stub = stub(address).await;
    let (session, welcome, _) = Session::open(&mut stub, "gateway-1", 0, ROOM)
        .await
        .expect("the welcome opens the session");
    let client = Client {
        gateway_id: "gateway-1".to_owned(),
        stub,
        wait,
        session,
        welcome,
        decide: Some(stream),
        floor: 0,
        cut: 0,
    };
    (client, serving)
}

#[tokio::test]
async fn an_ask_the_door_refuses_keeps_the_stream_and_one_that_fails_drops_it() {
    let (address, _serving) = deciding(|| (Vec::new(), None)).await;
    let (stream, _stub) = stream(address, 0).await;
    let (mut client, _welcoming) = holding(stream, SHORT).await;

    let unnamed = client.decide(ask(b"")).await;
    assert!(matches!(unnamed, Err(Error::RequestId(0))), "{unnamed:?}");
    let refused = client.decide(sized(1, 4_000, MAX_FRAME + 1)).await;
    assert!(matches!(refused, Err(Error::NoCredit)), "{refused:?}");
    assert_eq!(client.hashes_cut(), 0, "no cut frame was queued");
    let stream = client
        .decide
        .as_mut()
        .expect("an ask the door refused leaves the stream where it stood");
    stream.credit = 1;

    let waited = timeout(ROOM, client.decide(sized(1, 4_000, MAX_FRAME + 1)))
        .await
        .expect("the client's own bound ends the ask");
    assert!(ran_out(&waited, "the decision", SHORT), "{waited:?}");
    assert_eq!(client.hashes_cut(), 1, "the queued ask's cut is counted");
    assert!(
        client.decide.is_none(),
        "an ask that failed drops the stream"
    );
}

#[tokio::test]
async fn a_second_ask_rides_the_stream_the_first_left_and_its_credit() {
    let (address, _serving) = deciding(|| {
        let answers = vec![told(0, b"a", decision()), told(0, b"b", decision())];
        (answers, None)
    })
    .await;
    let (stream, _stub) = stream(address, 2).await;
    let (mut client, _welcoming) = holding(stream, ROOM).await;

    for id in [b"a", b"b"] {
        let answer = client.decide(ask(id)).await;
        assert!(
            matches!(answer, Ok(Answer::Decision(..))),
            "a second ask rides the stream the first one left: {answer:?}"
        );
    }
    let refused = client.decide(ask(b"c")).await;
    assert!(
        matches!(refused, Err(Error::NoCredit)),
        "the credit two asks spent binds the third: {refused:?}"
    );
}

#[tokio::test]
async fn a_serial_client_refuses_mirror_below_protocol_four_without_spending_credit() {
    let (address, _serving) = deciding(|| (vec![told(0, b"live", decision())], None)).await;
    let (decide_stream, _stub) = stream(address, 1).await;
    let (mut client, _welcoming) = holding(decide_stream, ROOM).await;
    client.welcome.protocol = 3;

    let mirror = DecideRequest {
        mirror: true,
        ..ask(b"copy")
    };
    let refused = client.decide(mirror.clone()).await;
    assert!(
        matches!(refused, Err(Error::OutOfRange("mirror"))),
        "protocol 3 must refuse mirror unsent: {refused:?}"
    );
    assert_eq!(
        client.decide.as_ref().expect("stream kept").credit,
        1,
        "refused mirror spends no credit"
    );
    let live = client.decide(ask(b"live")).await;
    assert!(
        matches!(live, Ok(Answer::Decision(..))),
        "live ask still uses the intact credit: {live:?}"
    );

    #[derive(Clone)]
    struct Capturing;
    impl StreamingService<DecideRequest> for Capturing {
        type Response = DecideAnswer;
        type ResponseStream = Pin<Box<dyn Stream<Item = Result<DecideAnswer, Status>> + Send>>;
        type Future = Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

        fn call(&mut self, request: Request<Streaming<DecideRequest>>) -> Self::Future {
            let answers = iter([request.into_inner()])
                .then(|mut inbound| async move {
                    let frame = inbound
                        .message()
                        .await
                        .expect("stream ok")
                        .expect("request frame");
                    if frame.request_id == b"copy" && frame.mirror {
                        Ok(told(0, b"copy", decision()))
                    } else {
                        Err(Status::invalid_argument(format!(
                            "expected mirror=true id=copy, got mirror={} id={:?}",
                            frame.mirror, frame.request_id
                        )))
                    }
                })
                .chain(pending());
            ready(Ok(tonic::Response::new(Box::pin(answers))))
        }
    }
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address4 = listener.local_addr().expect("its address");
    let app = Router::new().fallback(move |request: axum::extract::Request| async move {
        Grpc::new(tonic_prost::ProstCodec::<DecideAnswer, DecideRequest>::default())
            .streaming(Capturing, request)
            .await
            .map(Body::new)
    });
    let mut serving4 = JoinSet::new();
    serving4.spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let (stream4, _stub4) = stream(address4, 1).await;
    let (mut client4, _welcoming4) = holding(stream4, ROOM).await;
    client4.welcome.protocol = 4;
    let allowed = client4.decide(mirror).await;
    assert!(
        matches!(allowed, Ok(Answer::Decision(..))),
        "protocol 4 sends mirror=true with id=copy: {allowed:?}"
    );
    drop(serving4);
}

#[tokio::test]
async fn an_end_the_door_finds_is_told_and_drops_the_stream() {
    let scripts: [(Script, Code); 2] = [
        (
            || {
                let closed = Status::unavailable("the listeners closed");
                (Vec::new(), Some(Err(closed)))
            },
            Code::Unavailable,
        ),
        (|| (Vec::new(), Some(Ok(()))), Code::Ok),
    ];
    for (script, code) in scripts {
        let (address, _serving) = deciding(script).await;
        let (stream, _stub) = stream(address, 0).await;
        let (mut client, _welcoming) = holding(stream, ROOM).await;
        let found = timeout(ROOM, async {
            loop {
                match client.decide(ask(b"a")).await {
                    Err(Error::NoCredit) => yield_now().await,
                    found => break found,
                }
            }
        })
        .await
        .expect("the stream's end comes and the door reads it");
        assert!(
            matches!(&found, Err(Error::Status(status)) if status.code() == code),
            "the door tells the end it found: {found:?}"
        );
        assert!(
            client.decide.is_none(),
            "an end found at the door drops the stream"
        );
    }
}

#[tokio::test]
async fn a_new_stream_opens_at_the_welcomes_window_and_its_answer_raises_the_clients_floor() {
    let (address, _serving) = deciding(|| (vec![told(4, b"a", decision())], None)).await;
    let (stream, stub) = stream(address, 0).await;
    let (mut client, _welcoming) = holding(stream, ROOM).await;
    client.stub = stub;
    client.decide = None;
    client.welcome.decide_window = 3;

    let answer = client.decide(ask(b"a")).await;
    assert!(matches!(answer, Ok(Answer::Decision(..))), "{answer:?}");
    let credit = client.decide.as_ref().map(|stream| stream.credit);
    assert_eq!(
        credit,
        Some(2),
        "a new stream opens at the welcome's window"
    );
    assert_eq!(
        client.floor, 4,
        "an answer's term raises the client's own floor"
    );
}

#[tokio::test]
async fn a_trickle_of_credit_frames_does_not_outlast_the_answers_bound() {
    let (address, _serving) = peer(Decides(|| (Vec::new(), None), Some(SHORT / 6))).await;
    let (mut stream, _stub) = stream(address, 1).await;
    let mut floor = 0;
    stream
        .send(&mut floor, ask(b"a"), ROOM)
        .await
        .expect("the ask is queued");
    let waited = timeout(ROOM, stream.answer(&mut floor, b"a", SHORT))
        .await
        .expect("a trickle of credit frames does not outlast the answer's bound");
    assert!(ran_out(&waited, "the decision", SHORT), "{waited:?}");
}

#[tokio::test]
async fn a_frame_below_the_floor_on_the_way_to_a_streams_end_is_refused() {
    let (address, _serving) = deciding(|| {
        let closed = Status::unavailable("the listeners closed");
        (vec![told(1, b"", credit(1))], Some(Err(closed)))
    })
    .await;
    let (mut stream, _stub) = stream(address, 1).await;
    timeout(ROOM, async {
        while !stream.requests.is_closed() {
            yield_now().await;
        }
    })
    .await
    .expect("the connection drops an ended call's queue");
    let refused = stream.send(&mut 2, ask(b"a"), ROOM).await;
    assert!(
        matches!(refused, Err(Error::BelowFloor { term: 1, floor: 2 })),
        "a frame below the floor is refused on the way to a stream's end: {refused:?}"
    );
}

#[tokio::test]
async fn a_failed_decide_open_still_applies_and_clears_welcome_hashing() {
    struct FixedLeader(LeaderInfo);
    impl UnaryService<LeaderRequest> for FixedLeader {
        type Response = LeaderInfo;
        type Future = Ready<Result<tonic::Response<Self::Response>, Status>>;

        fn call(&mut self, _request: Request<LeaderRequest>) -> Self::Future {
            ready(Ok(tonic::Response::new(self.0.clone())))
        }
    }

    async fn serve(
        term: u64,
        hashing: Vec<ModelHashing>,
    ) -> (Endpoint, JoinSet<Result<(), tonic::transport::Error>>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("a listener");
        let address = listener.local_addr().expect("its address");
        let answer = Router::new().fallback(move |request: axum::extract::Request| {
            let hashing = hashing.clone();
            async move {
                match request.uri().path().rsplit('/').next() {
                    Some("Leader") => {
                        let info = LeaderInfo {
                            term,
                            protocol_max: PROTOCOL_VERSION,
                            ..LeaderInfo::default()
                        };
                        Grpc::new(tonic_prost::ProstCodec::<LeaderInfo, LeaderRequest>::default())
                            .unary(FixedLeader(info), request)
                            .await
                            .map(Body::new)
                    }
                    Some("Session") => {
                        let welcome = Welcome {
                            hashing,
                            ..Welcome::default()
                        };
                        Response::builder()
                            .header("content-type", "application/grpc")
                            .body(one_frame(term, controller_frame::Frame::Welcome(welcome)))
                            .expect("a response")
                    }
                    _ => Status::unavailable("decide refused").into_http::<Body>(),
                }
            }
        });
        let mut serving = JoinSet::new();
        serving.spawn(
            Server::builder()
                .add_routes(Routes::from(answer))
                .serve_with_incoming(TcpIncoming::from(listener)),
        );
        let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
        (endpoint, serving)
    }

    let sized = |block_size| {
        vec![ModelHashing {
            model: "model-a".to_owned(),
            block_size,
            kind: HashKind::Token.into(),
            seed_rule: String::new(),
        }]
    };
    let peer = Peer::hashing(1, sized(256));
    let link = peer.link.clone();
    assert_eq!(link.hashing_block_size("model-a"), Some(256));

    let (updated, _serving1) = serve(10, sized(64)).await;
    let err = link.redial(updated, "gateway-1").await;
    assert!(err.is_err(), "decide open should fail: {err:?}");
    assert!(!link.stands());
    assert_eq!(
        link.hashing_block_size("model-a"),
        Some(64),
        "accepted Welcome.hashing must stand even if Decide fails to open"
    );

    let (cleared, _serving2) = serve(11, Vec::new()).await;
    let err = link.redial(cleared, "gateway-1").await;
    assert!(err.is_err(), "decide open should fail: {err:?}");
    assert_eq!(
        link.hashing_block_size("model-a"),
        None,
        "an empty Welcome.hashing must clear obsolete sizes even if Decide fails to open"
    );
}

#[tokio::test]
async fn client_decide_rejects_tried_engines_when_welcome_lacks_support() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    use crate::service::proto::Demands;

    struct FixedLeader(LeaderInfo);
    impl UnaryService<LeaderRequest> for FixedLeader {
        type Response = LeaderInfo;
        type Future = Ready<Result<tonic::Response<Self::Response>, Status>>;

        fn call(&mut self, _request: Request<LeaderRequest>) -> Self::Future {
            ready(Ok(tonic::Response::new(self.0.clone())))
        }
    }

    let decide_hit = Arc::new(AtomicBool::new(false));
    let decide_hit_srv = Arc::clone(&decide_hit);
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a listener");
    let address = listener.local_addr().expect("its address");
    let answer = Router::new().fallback(move |request: axum::extract::Request| {
        let decide_hit = Arc::clone(&decide_hit_srv);
        async move {
            match request.uri().path().rsplit('/').next() {
                Some("Leader") => {
                    let info = LeaderInfo {
                        term: 1,
                        protocol_max: PROTOCOL_VERSION,
                        ..LeaderInfo::default()
                    };
                    Grpc::new(tonic_prost::ProstCodec::<LeaderInfo, LeaderRequest>::default())
                        .unary(FixedLeader(info), request)
                        .await
                        .map(Body::new)
                }
                Some("Session") => {
                    let welcome = Welcome {
                        supports_tried_engines: false,
                        ..Welcome::default()
                    };
                    Response::builder()
                        .header("content-type", "application/grpc")
                        .body(one_frame(1, controller_frame::Frame::Welcome(welcome)))
                        .expect("a response")
                }
                _ => {
                    decide_hit.store(true, Ordering::SeqCst);
                    Status::unavailable("decide must not be opened").into_http::<Body>()
                }
            }
        }
    });
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(Routes::from(answer))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    let endpoint = Endpoint::from_shared(format!("http://{address}")).expect("a URI");
    let mut client = Client::connect_within(endpoint, "gateway-1", ROOM)
        .await
        .expect("connected");
    let mut req = ask(b"rt");
    req.demands = Some(Demands {
        native_realtime: true,
        ..Demands::default()
    });
    req.tried_engines = vec![1];
    let err = client.decide(req).await;
    assert!(
        matches!(err, Err(Error::OutOfRange("tried_engines"))),
        "expected local OutOfRange(\"tried_engines\"), got {err:?}"
    );
    assert!(
        !decide_hit.load(Ordering::SeqCst),
        "Decide RPC must not open when Welcome.supports_tried_engines is false"
    );
}
