//! A `grpcs://` worker through the client's own channel: a mock engine behind a listener that
//! accepts under the peer rules, dialled by a router's certificate.
#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a test program: a fixture that cannot be made is the test's failure"
)]

use std::{
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{Context, Poll},
    time::Duration,
};

use futures::StreamExt;
use smg_grpc_client::{
    connect_channel_with_tls, connect_refusal, dial_failure_without_peer, is_transport_failure,
    peer_refusal, set_tls_dial, tokenspeed_encoder_proto, vllm_proto as proto, Channel,
    TokenSpeedEncoderClient, VllmEngineClient, TLS_ALPN,
};
use smg_peer_tls::{
    refusal_of,
    testing::{check_dates_ahead, lines, Authority, Pair, ENGINE, GATEWAY, ROUTER},
    Acceptor, Connector, Live, Names, Refusal, Reloaded, POST_QUANTUM, RETIRE_GRACE,
};
use smg_worker::worker::{EngineDial, GrpcDialRefusal};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::mpsc,
    time::timeout,
};
use tokio_rustls::{rustls::NamedGroup, server::TlsStream};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{transport::server::Connected, Code, Request, Status};

mod common;
use common::{generate_request, spawn_mock_over, MockState};

const ENGINES: &str = "spiffe://example/engine/{model}";

const DIAL: Duration = Duration::from_secs(5);

struct Accepted {
    stream: TlsStream<TcpStream>,
    _live: Live,
}

impl Connected for Accepted {
    type ConnectInfo = ();

    fn connect_info(&self) -> Self::ConnectInfo {}
}

impl AsyncRead for Accepted {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for Accepted {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

/// What the engine's listener made of each connection, in order: the key exchange group of a
/// handshake that passed, or the engine's reason for refusing the client.
type Handshakes = Arc<Mutex<Vec<Result<Option<NamedGroup>, Option<Refusal>>>>>;

struct Engine {
    url: String,
    state: Arc<MockState>,
    handshakes: Handshakes,
    held: Arc<Held>,
}

/// The connections the engine took and answers nothing on, as on a network that drops its packets.
#[derive(Default)]
struct Held {
    on: AtomicBool,
    sockets: Mutex<Vec<TcpStream>>,
}

impl Engine {
    async fn start(acceptor: Acceptor) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let url = format!(
            "grpcs://{}",
            listener.local_addr().expect("the bound address")
        );
        let handshakes = Handshakes::default();
        let held = Arc::new(Held::default());
        let holds = Arc::clone(&held);
        let (accepted, incoming) = mpsc::channel::<io::Result<Accepted>>(16);
        let seen = Arc::clone(&handshakes);
        #[expect(
            clippy::disallowed_methods,
            reason = "mock engine's listener; lives until the test process exits"
        )]
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                if holds.on.load(Ordering::Acquire) {
                    holds
                        .sockets
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(socket);
                    continue;
                }
                let (acceptor, accepted, seen) =
                    (acceptor.clone(), accepted.clone(), Arc::clone(&seen));
                #[expect(
                    clippy::disallowed_methods,
                    reason = "one handshake of the mock engine"
                )]
                tokio::spawn(async move {
                    let handshake = acceptor.accept(socket).await;
                    let outcome = match &handshake {
                        Ok((stream, _)) => Ok(stream
                            .get_ref()
                            .1
                            .negotiated_key_exchange_group()
                            .map(|group| group.name())),
                        Err(error) => Err(refusal_of(error)),
                    };
                    seen.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(outcome);
                    if let Ok((stream, live)) = handshake {
                        let _ = accepted
                            .send(Ok(Accepted {
                                stream,
                                _live: live,
                            }))
                            .await;
                    }
                });
            }
        });
        Self {
            url,
            state: spawn_mock_over(ReceiverStream::new(incoming)),
            handshakes,
            held,
        }
    }

    fn hold_new_connections(&self) {
        self.held.on.store(true, Ordering::Release);
    }

    fn held(&self) -> usize {
        self.held
            .sockets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    fn answer_new_connections(&self) {
        self.held.on.store(false, Ordering::Release);
        self.held
            .sockets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    async fn handshake(&self, nth: usize) -> Result<Option<NamedGroup>, Option<Refusal>> {
        for _ in 0..500 {
            let seen = self
                .handshakes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(nth)
                .copied();
            if let Some(outcome) = seen {
                return outcome;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the engine saw no handshake number {nth}");
    }
}

async fn router_and_engine() -> (Pair, Engine, Connector) {
    let pair = Pair::new();
    let engine = Engine::start(pair.acceptor(&[ROUTER])).await;
    let dial = pair.connector(&[ENGINES]);
    (pair, engine, dial)
}

async fn refused_dial(url: &str, tls: &Connector) -> Status {
    let Err(error) = connect_channel_with_tls(url, DIAL, tls).await else {
        panic!("the dial passed");
    };
    Status::from_error(error)
}

/// Whether the dial under the call refused the peer, as the worker crate reads it of a status.
fn refused_at_the_dial(status: &Status) -> bool {
    std::iter::successors(std::error::Error::source(status), |error| error.source())
        .any(|error| error.is::<GrpcDialRefusal>())
}

fn stub(channel: &Channel) -> proto::vllm_engine_client::VllmEngineClient<Channel> {
    proto::vllm_engine_client::VllmEngineClient::new(channel.clone())
}

/// The mock answers this call `UNIMPLEMENTED`: an answer of the worker's own.
async fn reaches_the_worker(channel: &Channel) -> Result<(), Status> {
    match stub(channel)
        .health_check(Request::new(proto::HealthCheckRequest::default()))
        .await
    {
        Err(status) if status.code() == Code::Unimplemented => Ok(()),
        Err(status) => Err(status),
        Ok(_) => panic!("the mock answered a health check"),
    }
}

#[tokio::test]
async fn a_grpcs_worker_serves_a_streamed_call() {
    let (pair, engine, dial) = router_and_engine().await;
    assert_eq!(TLS_ALPN, [b"h2"]);
    set_tls_dial(dial).expect("the process's one dial");
    assert!(
        set_tls_dial(pair.connector(&[ENGINES])).is_err(),
        "the dial is set once"
    );

    let client = VllmEngineClient::connect(&engine.url)
        .await
        .expect("a dial under TLS");
    let peer = client.channel().tls_peer().expect("a peer under TLS");
    assert_eq!(peer.serial, pair.listener.serial);
    assert_eq!(peer.uri_name.as_deref(), Some(ENGINE));
    assert_eq!(peer.model.as_deref(), Some("org/model-a"));
    assert_eq!(client.channel().tls_refusal(), None);

    let mut stream = client
        .generate(generate_request("tls-1"))
        .await
        .expect("a stream");
    let tx = engine.state.lock_tx().take().expect("the open stream");
    for _ in 0..3 {
        tx.send(Ok(proto::GenerateResponse::default()))
            .await
            .expect("the stream is read");
        assert!(matches!(stream.next().await, Some(Ok(_))));
    }
    drop(tx);
    assert!(stream.next().await.is_none(), "the stream ends");
    stream.mark_completed();
    assert_eq!(
        engine
            .state
            .last_generated()
            .map(|request| request.request_id),
        Some("tls-1".to_owned())
    );
    assert_eq!(pair.dialer_trust.live_connections(), 1);
    assert_eq!(pair.listener_trust.live_connections(), 1);

    let encode = |models: &'static [&'static str]| {
        let client = TokenSpeedEncoderClient::connect_cached_for(
            &engine.url,
            models,
            &EngineDial::default(),
        );
        async move {
            client
                .expect("a pooled channel")
                .encode(tokenspeed_encoder_proto::EncodeRequest::default())
                .await
        }
    };
    for call in 0..5 {
        let status = encode(&["org/model-b"])
            .await
            .expect_err("a call to an encoder of another model");
        assert_eq!(
            peer_refusal(&status),
            Some(Refusal::WrongName),
            "call {call}: {status:?}"
        );
    }
    for call in 0..5 {
        let status = encode(&["model-a", "org/model-a"])
            .await
            .expect_err("the mock serves no encoder");
        assert_eq!(
            status.code(),
            Code::Unimplemented,
            "call {call}: {status:?}"
        );
    }
    let unbound = TokenSpeedEncoderClient::connect_cached(&engine.url)
        .await
        .expect("a pooled channel");
    let status = unbound
        .encode(tokenspeed_encoder_proto::EncodeRequest::default())
        .await
        .expect_err("the mock serves no encoder");
    assert_eq!(status.code(), Code::Unimplemented, "{status:?}");
    assert!(encode(&["org/model-b"])
        .await
        .is_err_and(|status| peer_refusal(&status) == Some(Refusal::WrongName)));
    TokenSpeedEncoderClient::forget_cached(&engine.url);

    let (plain, state) = common::spawn_mock().await.expect("a plain mock");
    let client = VllmEngineClient::connect(&plain)
        .await
        .expect("a plain dial");
    assert_eq!(client.channel().tls_peer(), None);
    let stream = client
        .generate(generate_request("plain-1"))
        .await
        .expect("a stream");
    stream.mark_completed();
    assert!(state.last_generated().is_some());
}

#[tokio::test]
async fn the_error_of_a_connect_this_side_refused_says_why() {
    let (pair, engine, dial) = router_and_engine().await;
    pair.dialer_files
        .put("deny.txt", &lines(&[&pair.listener.serial]));
    pair.dialer_trust.reload();
    let Err(refused) = connect_channel_with_tls(&engine.url, DIAL, &dial).await else {
        panic!("the dial of a denied engine passed");
    };
    assert_eq!(connect_refusal(refused.as_ref()), Some(Refusal::Denied));

    let nobody = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("grpcs://{}", nobody.local_addr().expect("the port"));
    drop(nobody);
    let Err(unreachable) = connect_channel_with_tls(&url, DIAL, &dial).await else {
        panic!("the dial of a port nobody listens on passed");
    };
    assert_eq!(connect_refusal(unreachable.as_ref()), None);
}

#[tokio::test]
async fn a_grpcs_worker_with_the_wrong_role_is_refused_at_the_handshake() {
    let (pair, engine, dial) = router_and_engine().await;
    let address = engine.url.trim_start_matches("grpcs://");

    for names in [
        vec![GATEWAY],
        vec!["spiffe://example/engine/org/model-b"],
        vec!["spiffe://other/engine/{model}"],
    ] {
        let status = refused_dial(&engine.url, &pair.connector(&names)).await;
        assert_eq!(peer_refusal(&status), Some(Refusal::WrongName), "{names:?}");
        assert_eq!(
            status.message(),
            format!("{address}: the peer is refused: wrong_name")
        );
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("the peer is refused: wrong_name")
        );
    }

    pair.dialer_files
        .put("deny.txt", &lines(&[&pair.listener.serial]));
    pair.dialer_trust.reload();
    let status = refused_dial(&engine.url, &dial).await;
    assert_eq!(peer_refusal(&status), Some(Refusal::Denied));

    pair.dialer_files.put("deny.txt", "");
    pair.dialer_files
        .put("allow.txt", &lines(&[&pair.dialer.serial]));
    pair.dialer_trust.reload();
    let status = refused_dial(&engine.url, &dial).await;
    assert_eq!(peer_refusal(&status), Some(Refusal::NotAllowed));

    assert!(
        engine.state.last_generated().is_none(),
        "no call reached the engine"
    );
    assert_eq!(pair.dialer_trust.live_connections(), 0);

    pair.dialer_files.put(
        "allow.txt",
        &lines(&[&pair.dialer.serial, &pair.listener.serial]),
    );
    pair.dialer_trust.reload();
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel)
        .await
        .expect("a call on a worker that passes");
}

#[tokio::test]
async fn an_engine_that_refuses_the_router_serves_it_no_call() {
    let pair = Pair::new();
    let engine = Engine::start(pair.acceptor(&[GATEWAY])).await;
    let dialled = connect_channel_with_tls(&engine.url, DIAL, &pair.connector(&[ENGINES])).await;
    assert_eq!(engine.handshake(0).await, Err(Some(Refusal::WrongName)));
    if let Ok(channel) = dialled {
        let status = reaches_the_worker(&channel)
            .await
            .expect_err("a call on a connection the engine refused");
        assert!(
            is_transport_failure(&status) || status.code() == Code::Unavailable,
            "{status:?}"
        );
        assert_eq!(
            peer_refusal(&status),
            None,
            "the refusal is the engine's, not this side's"
        );
    }
    assert_eq!(pair.listener_trust.live_connections(), 0);
}

#[tokio::test]
async fn the_hybrid_group_is_agreed_with_the_feature_on() {
    let (_pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel).await.expect("a call");
    let expected = if POST_QUANTUM {
        NamedGroup::X25519MLKEM768
    } else {
        NamedGroup::X25519
    };
    assert_eq!(engine.handshake(0).await, Ok(Some(expected)));
}

#[tokio::test]
async fn a_worker_that_no_longer_passes_loses_its_connection_and_its_call() {
    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    let mut stream = stub(&channel)
        .generate(Request::new(generate_request("revoked-1")))
        .await
        .expect("a stream")
        .into_inner();
    let tx = engine.state.lock_tx().take().expect("the open stream");
    tx.send(Ok(proto::GenerateResponse::default()))
        .await
        .expect("the stream is read");
    assert!(matches!(stream.next().await, Some(Ok(_))));

    pair.dialer_files
        .put("deny.txt", &lines(&[&pair.listener.serial]));
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 1
        }
    );
    assert_eq!(channel.tls_refusal(), Some(Refusal::Denied));
    let ended = timeout(DIAL, stream.next())
        .await
        .expect("the call ends with its connection");
    let Some(Err(status)) = ended else {
        panic!("the stream went on: {ended:?}");
    };
    assert_eq!(status.code(), Code::Unavailable, "{status:?}");
    assert_eq!(status.message(), "the peer is refused: denied");
    assert_eq!(peer_refusal(&status), Some(Refusal::Denied));
    assert!(!refused_at_the_dial(&status), "the call was in flight");
    assert_eq!(channel.tls_refusal(), Some(Refusal::Denied));
    assert_eq!(pair.dialer_trust.live_connections(), 0);

    for _ in 0..2 {
        let status = reaches_the_worker(&channel)
            .await
            .expect_err("a call on a denied worker");
        assert_eq!(status.code(), Code::Unavailable, "{status:?}");
        assert_eq!(peer_refusal(&status), Some(Refusal::Denied));
        assert!(refused_at_the_dial(&status), "{status:?}");
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("the peer is refused: denied")
        );
        assert_eq!(channel.tls_refusal(), Some(Refusal::Denied));
    }

    pair.dialer_files.put("deny.txt", "");
    pair.dialer_trust.reload();
    reaches_the_worker(&channel)
        .await
        .expect("a call once the worker passes again");
    assert_eq!(channel.tls_refusal(), None);
    assert_eq!(
        channel.tls_peer().map(|peer| peer.serial.clone()),
        Some(pair.listener.serial.clone())
    );
    assert_eq!(pair.dialer_trust.live_connections(), 1);
}

#[tokio::test]
async fn an_engine_named_for_another_model_is_refused_at_the_dial() {
    let pair = Pair::new();
    let engine = Engine::start(pair.acceptor(&[ROUTER])).await;
    let dial = pair.connector(&[ENGINES]);
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    assert_eq!(
        channel.tls_peer().and_then(|peer| peer.model.clone()),
        Some("org/model-a".to_owned())
    );

    channel.bind_models(["org/model-a", "model-a"]);
    reaches_the_worker(&channel)
        .await
        .expect("a call to the engine of the worker's model");
    assert_eq!(channel.tls_refusal(), None);
    assert_eq!(pair.dialer_trust.live_connections(), 1);

    channel.bind_models(["org/model-b"]);
    assert_eq!(channel.tls_refusal(), Some(Refusal::WrongName));
    for _ in 0..2 {
        let status = reaches_the_worker(&channel)
            .await
            .expect_err("a call to an engine of another model");
        assert_eq!(status.code(), Code::Unavailable, "{status:?}");
        assert_eq!(peer_refusal(&status), Some(Refusal::WrongName));
        assert!(refused_at_the_dial(&status), "{status:?}");
        assert_eq!(
            dial_failure_without_peer(&status),
            Some(
                "the peer is refused: wrong_name: its certificate names the model \
                 \"org/model-a\", not this worker's"
            )
        );
        assert_eq!(channel.tls_refusal(), Some(Refusal::WrongName));
    }

    channel.bind_models(["org/model-b", "org/model-a"]);
    reaches_the_worker(&channel)
        .await
        .expect("a call once the worker is bound to the engine's model");
    assert_eq!(channel.tls_refusal(), None);
    assert_eq!(
        channel.bound_models().as_deref(),
        Some(&["org/model-b".to_owned(), "org/model-a".to_owned()][..])
    );

    channel.bind_models(Vec::<String>::new());
    assert_eq!(channel.tls_refusal(), Some(Refusal::WrongName));
    let status = reaches_the_worker(&channel)
        .await
        .expect_err("a call of a worker registered for no model");
    assert_eq!(peer_refusal(&status), Some(Refusal::WrongName));
}

#[tokio::test]
async fn a_worker_that_still_passes_keeps_its_connection_until_the_channel_is_dropped() {
    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel).await.expect("a call");

    pair.dialer_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );
    reaches_the_worker(&channel)
        .await
        .expect("a call on the same connection");
    assert_eq!(engine.handshake(0).await.map(|_| ()), Ok(()));
    assert_eq!(
        engine
            .handshakes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len(),
        1,
        "no second dial"
    );

    drop(channel);
    for _ in 0..500 {
        if pair.dialer_trust.live_connections() == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the dropped channel's connection stayed on the list");
}

#[tokio::test]
async fn a_router_that_renews_its_certificate_dials_again_and_ends_no_call() {
    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    let mut stream = stub(&channel)
        .generate(Request::new(generate_request("renewed-1")))
        .await
        .expect("a stream")
        .into_inner();
    let tx = engine.state.lock_tx().take().expect("the open stream");
    tx.send(Ok(proto::GenerateResponse::default()))
        .await
        .expect("the stream is read");
    assert!(matches!(stream.next().await, Some(Ok(_))));

    let renewed = pair.authority.issue(ROUTER);
    pair.listener_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &renewed.serial]));
    pair.listener_trust.reload();
    pair.dialer_files.put("key.pem", &renewed.key_pem);
    pair.dialer_files.put("chain.pem", &renewed.chain_pem);
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );
    assert_eq!(channel.tls_refusal(), None);

    reaches_the_worker(&channel)
        .await
        .expect("a call after the renewal");
    assert_eq!(engine.handshake(1).await.map(|_| ()), Ok(()), "no new dial");
    assert_eq!(channel.tls_refusal(), None);

    tx.send(Ok(proto::GenerateResponse::default()))
        .await
        .expect("the stream is read");
    assert!(matches!(stream.next().await, Some(Ok(_))));
    drop(tx);
    let ended = timeout(DIAL, stream.next())
        .await
        .expect("the call ends with its stream");
    assert!(ended.is_none(), "the call ended in a failure: {ended:?}");

    drop(stream);
    for _ in 0..500 {
        if pair.dialer_trust.live_connections() == 1 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the retired connection outlived its last call");
}

#[tokio::test]
async fn a_router_whose_new_certificate_the_engine_does_not_admit_yet_keeps_its_connection() {
    const REDIAL: Duration = Duration::from_secs(5);

    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel).await.expect("a call");
    assert_eq!(engine.handshake(0).await.map(drop), Ok(()));

    let renewed = pair.authority.issue(ROUTER);
    pair.dialer_files.put("key.pem", &renewed.key_pem);
    pair.dialer_files.put("chain.pem", &renewed.chain_pem);
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );

    let refused = tokio::time::Instant::now();
    reaches_the_worker(&channel)
        .await
        .expect("a call while the engine does not admit the new certificate");
    // The call started the dial, so the pause began before this instant, and after `refused`.
    let dial_started_by = tokio::time::Instant::now();
    assert_eq!(engine.handshake(1).await, Err(Some(Refusal::NotAllowed)));
    assert_eq!(channel.tls_refusal(), None);
    for call in 0..5 {
        reaches_the_worker(&channel)
            .await
            .unwrap_or_else(|status| panic!("call {call}: {status:?}"));
    }
    if refused.elapsed() < REDIAL {
        let dials = engine
            .handshakes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        assert_eq!(dials, 2, "a call dialled inside the pause");
    }

    // The wait runs from an instant after the dial's start, so it ends after the pause however long
    // the machine stalled this test in between.
    pair.listener_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &renewed.serial]));
    pair.listener_trust.reload();
    tokio::time::sleep_until(dial_started_by + REDIAL).await;
    reaches_the_worker(&channel)
        .await
        .expect("a call once the engine admits the new certificate");
    assert_eq!(engine.handshake(2).await.map(drop), Ok(()));
    assert_eq!(channel.tls_refusal(), None);

    for _ in 0..500 {
        if pair.dialer_trust.live_connections() == 1 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the connection of before the renewal stayed on the list");
}

#[tokio::test]
async fn a_router_that_renewed_waits_for_no_dial_while_new_connections_hang() {
    const REDIAL: Duration = Duration::from_secs(5);
    const AT_ONCE: Duration = Duration::from_secs(1);

    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel).await.expect("a call");
    assert_eq!(engine.handshake(0).await.map(drop), Ok(()));

    let renewed = pair.authority.issue(ROUTER);
    pair.listener_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &renewed.serial]));
    pair.listener_trust.reload();
    engine.hold_new_connections();
    pair.dialer_files.put("key.pem", &renewed.key_pem);
    pair.dialer_files.put("chain.pem", &renewed.chain_pem);
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );

    for call in 0..5 {
        let started = tokio::time::Instant::now();
        reaches_the_worker(&channel)
            .await
            .unwrap_or_else(|status| panic!("call {call}: {status:?}"));
        let took = started.elapsed();
        assert!(took < AT_ONCE, "call {call} waited {took:?} for a dial");
    }
    let dial_started_by = tokio::time::Instant::now();
    for _ in 0..500 {
        if engine.held() >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(engine.held(), 1, "the dials under the new certificate");
    assert_eq!(channel.tls_refusal(), None);

    engine.answer_new_connections();
    tokio::time::sleep_until(dial_started_by + REDIAL).await;
    let started = tokio::time::Instant::now();
    reaches_the_worker(&channel)
        .await
        .expect("a call once the engine answers again");
    assert!(started.elapsed() < AT_ONCE);
    assert_eq!(engine.handshake(1).await.map(drop), Ok(()));
    assert_eq!(channel.tls_refusal(), None);

    for _ in 0..500 {
        if pair.dialer_trust.live_connections() == 1 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the connection of before the renewal stayed on the list");
}

#[tokio::test]
async fn a_router_that_renewed_keeps_to_no_connection_of_an_engine_it_refuses_now() {
    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel).await.expect("a call");

    let engines = pair.authority.issue(ENGINE);
    let renewed = pair.authority.issue(ROUTER);
    pair.listener_files.put("key.pem", &engines.key_pem);
    pair.listener_files.put("chain.pem", &engines.chain_pem);
    pair.listener_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &renewed.serial]));
    pair.listener_trust.reload();
    pair.dialer_files.put("key.pem", &renewed.key_pem);
    pair.dialer_files.put("chain.pem", &renewed.chain_pem);
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );
    assert_eq!(channel.tls_refusal(), None);

    reaches_the_worker(&channel)
        .await
        .expect("a call on the connection of before");
    for _ in 0..500 {
        if channel.tls_refusal().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(channel.tls_refusal(), Some(Refusal::NotAllowed));

    let status = reaches_the_worker(&channel)
        .await
        .expect_err("a call kept to the connection of an engine this side refuses");
    assert_eq!(peer_refusal(&status), Some(Refusal::NotAllowed));
}

#[tokio::test]
async fn a_router_whose_first_certificate_ran_out_keeps_to_no_connection_of_before() {
    const LIFE: Duration = Duration::from_secs(5);

    let authority = Authority::new();
    let issued = tokio::time::Instant::now();
    let first = authority.issue_for(ROUTER, LIFE);
    let engines = authority.issue(ENGINE);
    let pair = Pair::of(authority, first, engines);
    let engine = Engine::start(pair.acceptor(&[ROUTER])).await;
    let dial = pair.connector(&[ENGINES]);
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    reaches_the_worker(&channel).await.expect("a call");

    let renewed = pair.authority.issue(ROUTER);
    pair.dialer_files.put("key.pem", &renewed.key_pem);
    pair.dialer_files.put("chain.pem", &renewed.chain_pem);
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );

    // Its dates are whole seconds, so one second past its life is past its end.
    tokio::time::sleep_until(issued + LIFE + Duration::from_millis(1100)).await;

    // The mock engine checks no dates of its own and still serves the connection of before: a call
    // that kept to it would pass.
    let lost = reaches_the_worker(&channel).await;
    assert!(
        lost.is_err(),
        "a call kept to the connection of a certificate out of date"
    );
    assert_eq!(engine.handshake(1).await, Err(Some(Refusal::NotAllowed)));

    pair.listener_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &renewed.serial]));
    pair.listener_trust.reload();
    reaches_the_worker(&channel)
        .await
        .expect("a call once the engine admits the new certificate");
    assert_eq!(engine.handshake(2).await.map(drop), Ok(()));
    assert_eq!(channel.tls_refusal(), None);
}

#[tokio::test]
async fn an_engine_whose_certificate_ran_out_of_date_is_dialled_again_and_not_refused() {
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let (pair, engine, dial) = router_and_engine().await;
    let channel = connect_channel_with_tls(&engine.url, DIAL, &dial)
        .await
        .expect("a dial that passes");
    let mut stream = stub(&channel)
        .generate(Request::new(generate_request("expired-1")))
        .await
        .expect("a stream")
        .into_inner();
    let tx = engine.state.lock_tx().take().expect("the open stream");
    tx.send(Ok(proto::GenerateResponse::default()))
        .await
        .expect("the stream is read");
    assert!(matches!(stream.next().await, Some(Ok(_))));

    check_dates_ahead(&pair.dialer_trust, OUT_OF_DATE);
    assert_eq!(channel.tls_refusal(), None);
    assert_eq!(pair.dialer_trust.live_connections(), 1);

    reaches_the_worker(&channel)
        .await
        .expect("a call after the certificate ran out of date");
    assert_eq!(engine.handshake(1).await.map(|_| ()), Ok(()), "no new dial");
    tx.send(Ok(proto::GenerateResponse::default()))
        .await
        .expect("the stream is read");
    assert!(
        matches!(stream.next().await, Some(Ok(_))),
        "the call in flight ended with the retirement"
    );

    check_dates_ahead(&pair.dialer_trust, OUT_OF_DATE + RETIRE_GRACE);
    let ended = timeout(DIAL, stream.next())
        .await
        .expect("the call ends with its connection");
    let Some(Err(status)) = ended else {
        panic!("the stream went on: {ended:?}");
    };
    assert_eq!(status.code(), Code::Unavailable, "{status:?}");
    assert_eq!(peer_refusal(&status), Some(Refusal::NotInDate));
    assert_eq!(channel.tls_refusal(), None, "the worker is not refused");

    check_dates_ahead(&pair.dialer_trust, OUT_OF_DATE + 2 * RETIRE_GRACE);
    assert_eq!(channel.tls_refusal(), None, "the worker is not refused");
    reaches_the_worker(&channel)
        .await
        .expect("a call after the connection closed");
    assert_eq!(engine.handshake(2).await.map(|_| ()), Ok(()), "no new dial");
}

#[tokio::test]
async fn a_tls_dial_to_a_silent_peer_fails_at_the_connect_timeout() {
    let pair = Pair::new();
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the bound address");
    #[expect(clippy::disallowed_methods, reason = "a peer that holds its sockets")]
    let silent = tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            held.push(socket);
        }
    });
    let within = Duration::from_millis(300);
    let dialled = timeout(
        DIAL,
        connect_channel_with_tls(
            &format!("grpcs://{address}"),
            within,
            &pair.connector(&[ENGINES]),
        ),
    )
    .await
    .expect("the dial ends at its own timeout");
    let Err(error) = dialled else {
        panic!("a silent peer was dialled");
    };
    assert_eq!(
        error.to_string(),
        format!("no connection to {address} within {within:?}")
    );
    silent.abort();
}

#[tokio::test]
async fn a_tls_peer_that_agrees_on_no_h2_fails_the_dial() {
    let pair = Pair::new();
    let no_alpn = pair
        .listener_trust
        .acceptor(Names::one_of([ROUTER]).expect("names"), &[])
        .expect("an acceptor");
    let engine = Engine::start(no_alpn).await;
    let status = refused_dial(&engine.url, &pair.connector(&[ENGINES])).await;
    assert!(
        status
            .message()
            .ends_with(": the TLS handshake agreed on no HTTP/2 (ALPN h2)"),
        "{status:?}"
    );
    assert_eq!(peer_refusal(&status), None);
}
