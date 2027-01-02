//! Observe the gateway's last payload owner separately from the peer's receive stream.

use smg_grpc_client::h2::{
    self,
    server::{Connection, SendResponse},
    RecvStream,
};

use super::{super::super::holds, *};
use crate::{
    middleware::TenantRequestMeta,
    routers::{
        common::{snapshot::WorkerRegistryExt, test_support::fast_retry_config},
        RouterTrait,
    },
    tenant::TenantKey,
};

type Peer = Connection<TcpStream, Bytes>;

/// Keep the same HTTP/2 connection running even when the gateway send is gone.
async fn drive<T>(conn: &mut Peer, work: impl Future<Output = T>) -> T {
    tokio::select! {
        result = work => result,
        closed = poll_fn(|cx| conn.poll_closed(cx)) => panic!("peer closed: {closed:?}"),
    }
}

fn h2_client() -> reqwest::Client {
    crate::server::worker_client_builder()
        .no_proxy()
        .http2_prior_knowledge()
        .build()
        .unwrap()
}

async fn connected() -> (reqwest::Client, String, Peer) {
    let Wire { listener, url, .. } = Wire::bind().await;
    let client = h2_client();
    // SETTINGS must precede the measured POST. The GET completes on this connection first.
    let peer = async {
        let (socket, _) = listener.accept().await.unwrap();
        let mut conn = h2::server::Builder::new()
            .initial_window_size(0)
            .handshake::<_, Bytes>(socket)
            .await
            .unwrap();
        let (warm, mut reply) = conn.accept().await.unwrap().unwrap();
        assert_eq!(warm.method(), http::Method::GET);
        assert!(warm.body().is_end_stream());
        reply.send_response(http::Response::new(()), true).unwrap();
        conn
    };
    let mut get = pin!(client.get(&url).send());
    let mut conn = tokio::select! {
        conn = peer => conn,
        result = &mut get => panic!("warm-up ended before the peer answered: {result:?}"),
    };
    let head = drive(&mut conn, get).await.unwrap();
    assert_eq!(head.version(), http::Version::HTTP_2);
    assert_eq!(head.status(), 200);
    drop(head);
    (client, url, conn)
}

#[derive(Clone, Copy, Debug)]
enum End {
    ReadFirst,
    EarlyResponse,
    CancelAtZero,
    CancelAfterByte,
}

async fn accept_post<T: std::fmt::Debug>(
    conn: &mut Peer,
    send: impl Future<Output = T>,
) -> (http::Request<RecvStream>, SendResponse<Bytes>) {
    let (request, reply) = tokio::select! {
        request = conn.accept() => request.unwrap().unwrap(),
        result = send => panic!("POST ended before headers: {result:?}"),
    };
    assert_eq!(request.method(), http::Method::POST);
    (request, reply)
}

fn assert_length(request: &http::Request<RecvStream>, len: Option<usize>) {
    if let Some(len) = len {
        assert_eq!(request.headers()["content-length"], len.to_string());
    } else {
        assert!(!request.headers().contains_key("content-length"));
    }
}

async fn first_byte(conn: &mut Peer, recv: &mut RecvStream) {
    // Hyper hands the frame to h2, but h2 cannot finish sending it.
    conn.set_initial_window_size(1).unwrap();
    assert_eq!(blocked_byte(conn, recv).await, 42);
}

async fn blocked_byte(conn: &mut Peer, recv: &mut RecvStream) -> u8 {
    let first = drive(conn, recv.data()).await.unwrap().unwrap();
    assert_eq!(first.len(), 1);
    assert!(!recv.is_end_stream());
    assert!(poll!(pin!(recv.data())).is_pending());
    first[0]
}

async fn finish(conn: &mut Peer, recv: &mut RecvStream, len: usize) -> Result<(), h2::Error> {
    finish_remaining(conn, recv, std::iter::repeat_n(42, len - 1)).await
}

async fn finish_remaining(
    conn: &mut Peer,
    recv: &mut RecvStream,
    mut expected: impl Iterator<Item = u8>,
) -> Result<(), h2::Error> {
    conn.set_initial_window_size(65_535).unwrap();
    recv.flow_control().release_capacity(1).unwrap();
    drive(conn, async {
        while let Some(frame) = recv.data().await {
            let bytes = frame?;
            assert!(
                expected
                    .by_ref()
                    .take(bytes.len())
                    .eq(bytes.iter().copied()),
                "wrong or extra DATA"
            );
            recv.flow_control().release_capacity(bytes.len()).unwrap();
        }
        assert_eq!(expected.next(), None, "premature end of upload");
        Ok(())
    })
    .await
}

async fn typed_upload(len: usize, end: End) {
    let (client, url, mut conn) = connected().await;
    let router = router_with_client(&url, client);
    let winner = typed_selection(&router);
    let gate = gate(&winner);
    let post = bound_post(&router, &winner, None);
    let mut send = Box::pin(post.send(vec![42; len], || {}));
    let (request, mut reply) = accept_post(&mut conn, &mut send).await;
    assert_eq!(request.uri().path(), "/generate");
    assert_eq!(request.headers()["content-type"], "application/json");
    assert_length(&request, Some(len));
    let mut recv = request.into_body();
    stop(&router, &url, gate);
    if len == 0 {
        assert!(recv.is_end_stream());
    } else {
        assert!(poll!(pin!(recv.data())).is_pending());
    }
    match end {
        End::ReadFirst => {
            first_byte(&mut conn, &mut recv).await;
            finish(&mut conn, &mut recv, len).await.unwrap();
            assert_eq!(gate.state(), Stopped, "waiting for headers");
            reply.send_response(http::Response::new(()), true).unwrap();
            let head = drive(&mut conn, send).await.unwrap();
            assert_eq!(head.status(), 200);
            assert_eq!(gate.state(), Stopped, "head alone");
            drop(head);
        }
        End::EarlyResponse => {
            reply.send_response(http::Response::new(()), true).unwrap();
            let head = drive(&mut conn, send).await.unwrap();
            assert_eq!(head.status(), 200);
            drop(head);
            if len != 0 {
                assert_eq!(gate.state(), Stopped, "no credit");
                first_byte(&mut conn, &mut recv).await;
                assert_eq!(gate.state(), Stopped, "partially sent");
                finish(&mut conn, &mut recv, len).await.unwrap();
            }
        }
        End::CancelAtZero => {
            drop(send);
            assert_eq!(gate.state(), Stopped, "client still owns blocked DATA");
            let reason = drive(&mut conn, poll_fn(|cx| reply.poll_reset(cx)))
                .await
                .unwrap();
            assert_eq!(reason, h2::Reason::CANCEL);
        }
        End::CancelAfterByte => {
            first_byte(&mut conn, &mut recv).await;
            drop(send);
            assert_eq!(gate.state(), Stopped, "reset queued behind DATA");
            if let Err(error) = finish(&mut conn, &mut recv, len).await {
                assert_eq!(error.reason(), Some(h2::Reason::CANCEL));
            }
        }
    }
    assert_eq!(gate.state(), Drained);
}

#[tokio::test]
async fn transport_h2_typed_post_tracks_blocked_data() {
    // Cover each wire ending without sweeping payload sizes for every ending.
    for (len, end) in [
        (4, End::ReadFirst),
        (0, End::EarlyResponse),
        (4, End::EarlyResponse),
        (STREAM_UPSTREAM_BODY_OVER, End::EarlyResponse),
        (4, End::CancelAtZero),
        (STREAM_UPSTREAM_BODY_OVER, End::CancelAfterByte),
    ] {
        timeout(LIMIT, typed_upload(len, end))
            .await
            .unwrap_or_else(|_| panic!("typed POST timed out: {len} B, {end:?}"));
    }
}

/// Withhold the producer's only frame independently of the HTTP/2 window.
async fn pending_upload(cancel: bool) {
    let (client, url, mut conn) = connected().await;
    let router = router_with_client(&url, client);
    let winner = typed_selection(&router);
    let gate = gate(&winner);
    let post = bound_post(&router, &winner, None);
    let (entered, polled) = oneshot::channel();
    let (release, wait) = oneshot::channel();
    let (mut witness, dropped) = Witness::new(gate);
    witness.bytes = Bytes::from_static(&[42; 4]);
    let body = Body::from_stream(stream::once(async move {
        entered.send(()).unwrap();
        wait.await.unwrap();
        Ok::<Bytes, io::Error>(Bytes::from_owner(witness))
    }));
    let mut send = Box::pin(post.send_streamed(
        body,
        4,
        Arc::new(StreamProgress::new()),
        CountAtSend::default(),
    ));
    let (request, mut reply) = accept_post(&mut conn, &mut send).await;
    assert_length(&request, None);
    drive(&mut conn, polled).await.unwrap();
    stop(&router, &url, gate);
    if cancel {
        drop(send);
        let reason = drive(&mut conn, poll_fn(|cx| reply.poll_reset(cx)))
            .await
            .unwrap();
        assert_eq!(reason, h2::Reason::CANCEL);
    } else {
        reply.send_response(http::Response::new(()), true).unwrap();
        let head = drive(&mut conn, send).await.unwrap();
        assert_eq!(head.status(), 200);
        drop(head);
        assert_eq!(gate.state(), Stopped, "producer has not yielded");
        release.send(()).unwrap();
        let mut recv = request.into_body();
        first_byte(&mut conn, &mut recv).await;
        assert_eq!(gate.state(), Stopped, "partially sent");
        finish(&mut conn, &mut recv, 4).await.unwrap();
    }
    assert_eq!(drive(&mut conn, dropped).await.unwrap(), Stopped);
    assert_eq!(gate.state(), Drained);
}

#[tokio::test]
async fn transport_h2_pending_producer_survives_early_response_or_cancellation() {
    for cancel in [false, true] {
        timeout(LIMIT, pending_upload(cancel)).await.unwrap();
    }
}

async fn read_inline(socket: TcpStream) -> (Peer, SendResponse<Bytes>) {
    let mut conn = h2::server::handshake(socket).await.unwrap();
    let (request, reply) = conn.accept().await.unwrap().unwrap();
    assert_eq!(request.method(), http::Method::POST);
    let mut body = request.into_body();
    assert_eq!(drive(&mut conn, body.data()).await.unwrap().unwrap(), "abc");
    assert!(drive(&mut conn, body.data()).await.is_none());
    (conn, reply)
}

/// The H2 server normally acknowledges every accepted stream in GOAWAY.
/// Send last-stream-id zero instead: the peer read the upload but did not
/// process it, so Reqwest would replay a cloneable request on a new connection.
async fn goaway_before_headers(outcome: Retry) {
    let fenced = matches!(outcome, Retry::Fenced);
    let wire = Wire::bind().await;
    let router = router_with_client(&wire.url, h2_client());
    let winner = typed_selection(&router);
    let gate = gate(&winner);
    let post = bound_post(&router, &winner, None);
    let starts = Cell::new(0);
    let mut send = pin!(with_rows(
        RESENDS,
        post.send(b"abc".to_vec(), || starts.set(starts.get() + 1))
    ));
    let first = async {
        let (socket, _) = wire.listener.accept().await.unwrap();
        let socket = socket.into_std().unwrap();
        let control = TcpStream::from_std(socket.try_clone().unwrap()).unwrap();
        let (conn, reply) = read_inline(TcpStream::from_std(socket).unwrap()).await;
        (conn, reply, control)
    };
    let (_conn, _reply, mut control) = tokio::select! {
        result = &mut send => panic!("send ended before GOAWAY: {result:?}"),
        peer = first => peer,
    };
    if fenced {
        stop(&router, &wire.url, gate);
    }
    // GOAWAY (type 7), last stream 0, NO_ERROR. Keep the socket open so
    // an ordinary connection close cannot masquerade as a protocol NACK.
    control
        .write_all(&[0, 0, 8, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        .await
        .unwrap();
    // A TCP accept can win before the client has sent its HTTP/2 preface.
    // Keep polling the send through the entire handshake and upload.
    let retry = async {
        let (socket, _) = wire.listener.accept().await.unwrap();
        assert!(!fenced, "a fenced attempt dialed again after GOAWAY");
        read_inline(socket).await
    };
    let (result, rows) = tokio::select! {
        biased;
        (mut conn, mut reply) = retry => {
            stop(&router, &wire.url, gate);
            reply.send_response(http::Response::new(()), true).unwrap();
            drive(&mut conn, send).await
        }
        result = &mut send => result,
    };
    assert_eq!(starts.get(), 1);
    assert_replay(outcome, &winner, result, &rows);
}

#[tokio::test]
async fn transport_goaway_retry_requires_fresh_admission() {
    for outcome in [Retry::Success, Retry::Fenced] {
        timeout(LIMIT, goaway_before_headers(outcome))
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn transport_h2_outer_retry_leaves_the_first_workers_upload_owned() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::test_support::tracked_http_gate;

    timeout(LIMIT, async {
        let (client_a, url_a, mut conn) = connected().await;
        let b = Wire::bind().await;
        let worker = |url: &str, client| {
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .http_client(Arc::new(client))
                .build()
        };
        let mut router = streaming_router(
            PolicyConfig::RoundRobin,
            1 << 20,
            vec![worker(&url_a, client_a)],
        );
        router.retry_config = fast_retry_config(2);
        let registry = &router.worker_registry;
        let gate_for = |url: &str| {
            let worker = registry.get_by_url(url).unwrap();
            let snapshot = registry.get_routing_snapshot("m");
            Arc::clone(tracked_http_gate(snapshot.routing(), &worker))
        };
        let gate_a = gate_for(&url_a);
        let caller = TenantRequestMeta::new(TenantKey::new("tenant"));
        let chat = router.route_chat(None, &caller, Arc::new(holds::asking("hello", false)), "m");
        let mut send = pin!(with_rows("smg_", chat));
        let (mut request, mut reply) = accept_post(&mut conn, &mut send).await;
        conn.set_initial_window_size(1).unwrap();
        let first = blocked_byte(&mut conn, request.body_mut()).await;

        // A answers before reading its upload. Keep driving A's connection, but
        // withhold all further stream credit while B gets a complete rendering.
        registry
            .register(Arc::new(worker(&b.url, client())))
            .unwrap();
        let gate_b = gate_for(&b.url);
        let head = http::Response::builder()
            .status(StatusCode::SERVICE_UNAVAILABLE)
            .header(CONTENT_TYPE, "application/json")
            .body(())
            .unwrap();
        reply
            .send_response(head, false)
            .unwrap()
            .send_data(Bytes::from_static(b"{}"), true)
            .unwrap();
        let mut second = drive(&mut conn, async {
            tokio::select! {
                incoming = b.read() => incoming,
                _ = &mut send => panic!("request ended before the outer retry reached B"),
            }
        })
        .await;
        assert!(second.head.starts_with("POST /v1/chat/completions "));
        let bytes = std::mem::take(&mut second.body);
        let rendered: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(rendered["model"], "m");
        assert_eq!(rendered["messages"][0]["content"], "hello");
        assert_length(&request, Some(bytes.len()));
        assert_eq!(first, bytes[0]);
        second.reply(200).await;
        // Keep the client alive so dropping its pool cannot finish the upload.
        stop(&router, &url_a, &gate_a);
        let _removed_a = registry.remove_by_url(&url_a).unwrap();
        let (answer, rows) = drive(&mut conn, send).await;
        assert_eq!(answer.status(), StatusCode::OK);
        assert_eq!(answer.into_body().collect().await.unwrap().to_bytes(), "ok");
        let retries = rows_of(&rows, "smg_worker_retries_total{");
        assert_eq!(retries.len(), 1, "{rows:?}");
        assert!(retries[0].ends_with(" 1"), "{retries:?}");
        assert_resends(&rows_of(&rows, RESENDS), 0);
        fence_http(registry, &b.url);
        assert_eq!(gate_b.state(), Drained);
        assert_eq!(gate_a.state(), Stopped, "only A's blocked DATA remains");
        finish_remaining(&mut conn, request.body_mut(), bytes.into_iter().skip(1))
            .await
            .unwrap();
        assert_eq!(gate_a.state(), Drained);
    })
    .await
    .unwrap();
}

async fn early_post(kind: Payload, retry: bool) {
    let (client, url, mut conn) = connected().await;
    let router = router_with_client(&url, client);
    let winner = typed_selection(&router);
    let gate = gate(&winner);
    let post = bound_post(&router, &winner, None);
    let starts = Cell::new(0);
    let start = || starts.set(starts.get() + 1);
    let mut send = pin!(with_rows(
        RESENDS,
        kind.send(post, &router, start, || Some(form()))
    ));
    let multipart = matches!(kind, Payload::Opaque);
    let first = if multipart { b'-' } else { b'a' };
    let (mut request, mut reply) = accept_post(&mut conn, &mut send).await;
    conn.set_initial_window_size(1).unwrap();
    if retry {
        // Fail before headers, after DATA. The next stream inherits the one-byte
        // window; only the gateway can rebuild the body on a fresh reservation.
        assert_eq!(blocked_byte(&mut conn, request.body_mut()).await, first);
        reply.send_reset(if multipart {
            h2::Reason::INTERNAL_ERROR
        } else {
            h2::Reason::REFUSED_STREAM
        });
        (request, reply) = accept_post(&mut conn, &mut send).await;
    }
    let byte = blocked_byte(&mut conn, request.body_mut()).await;
    assert_eq!(byte, first);
    assert_eq!(request.uri().path(), "/generate");
    if !multipart {
        assert_length(&request, matches!(kind, Payload::Inline).then_some(3));
    }
    stop(&router, &url, gate);
    reply.send_response(http::Response::new(()), true).unwrap();
    let (result, rows) = drive(&mut conn, send).await;
    assert_resends(&rows, usize::from(retry));
    let head = result.unwrap();
    assert_eq!(head.response.status(), 200);
    assert!(head.drain.is_some(), "{kind:?} needs its own admission");
    drop(head);
    assert_eq!(
        gate.state(),
        Stopped,
        "{kind:?}: only blocked upload remains"
    );

    let (head, mut recv) = request.into_parts();
    conn.set_initial_window_size(65_535).unwrap();
    recv.flow_control().release_capacity(1).unwrap();
    let mut body = vec![byte];
    while let Some(frame) = drive(&mut conn, recv.data()).await {
        let bytes = frame.unwrap();
        body.extend_from_slice(&bytes);
        recv.flow_control().release_capacity(bytes.len()).unwrap();
    }
    if multipart {
        assert_form_body(
            head.headers[CONTENT_TYPE].to_str().unwrap(),
            head.headers[CONTENT_LENGTH].to_str().unwrap(),
            &body,
        );
    } else {
        assert_eq!(body, b"abc");
    }
    assert_eq!(gate.state(), Drained, "{kind:?} finished");
    if !matches!(kind, Payload::Capped) {
        assert_eq!(starts.get(), 1);
    }
}

#[tokio::test]
async fn transport_h2_early_head_leaves_only_the_bound_post_upload() {
    for (kind, retry) in [
        (Payload::Capped, false),
        (Payload::Opaque, false),
        (Payload::Opaque, true),
        (Payload::Inline, true),
    ] {
        timeout(LIMIT, early_post(kind, retry))
            .await
            .unwrap_or_else(|_| panic!("early response timed out: {kind:?}, retry={retry}"));
    }
}

// A reset discards later queued DATA while the codec is still writing an earlier
// chunk. Use a bounded duplex peer so this cannot depend on OS socket capacity.
async fn blocked_reset(multipart: bool, end_response: bool) {
    const LEN: usize = 4096;
    let (router, selection, gate) = selected(LOCAL);
    let builder = client().post(LOCAL);
    let bytes = Bytes::from(vec![42; LEN]);
    let mut reserved = if multipart {
        let form = Form::new()
            .part(
                "file",
                reqwest::multipart::Part::stream_with_length(bytes.clone(), LEN as u64),
            )
            .text("model", "m");
        reserve_opaque(builder.multipart(form), &selection)
    } else {
        let mut first = reserve_head(builder, &selection).unwrap();
        let chunks = [bytes.clone(), bytes.clone(), bytes.clone()];
        let body = Body::from_stream(stream::iter(chunks.map(Ok::<_, io::Error>)));
        attach_capped(&mut first, body, 3 * LEN, Arc::new(StreamProgress::new()));
        first
    };
    let mut upload = reserved.request.body_mut().take().unwrap();
    let (io, mut peer) = tokio::io::duplex(1024);
    let (client, connection) = h2::client::handshake(io).await.unwrap();
    let exchange = async {
        let mut client = client.ready().await.unwrap();
        let request = http::Request::post(LOCAL).body(()).unwrap();
        let (response, mut send) = client.send_request(request, false).unwrap();
        let permit = reserved.handoff.take().unwrap().first_polled();
        stop(&router, LOCAL, &gate);
        while let Some(frame) = upload.frame().await {
            let data = frame.unwrap().into_data().unwrap();
            if data.len() == LEN {
                assert_eq!(data.as_ptr(), bytes.as_ptr());
            }
            send.send_data(data, false).unwrap();
        }
        drop(upload);

        // Read the client preface. Send SETTINGS and stop at the first large DATA
        // header. The codec cannot transfer its full payload to a 1 KiB pipe.
        let mut preface = [0; 24];
        peer.read_exact(&mut preface).await.unwrap();
        peer.write_all(&[0, 0, 0, 4, 0, 0, 0, 0, 0]).await.unwrap();
        loop {
            let mut header = [0; 9];
            peer.read_exact(&mut header).await.unwrap();
            let len = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
            if header[3] == 0 && len == LEN {
                break;
            }
            peer.read_exact(&mut vec![0; len]).await.unwrap();
        }
        // HPACK static index 8 is :status 200; then RST_STREAM(CANCEL) on stream 1.
        let flags = 4 | u8::from(end_response);
        peer.write_all(&[0, 0, 1, 1, flags, 0, 0, 0, 1, 0x88])
            .await
            .unwrap();
        let response = response.await.unwrap();
        assert_eq!(response.status(), 200);
        peer.write_all(&[0, 0, 4, 3, 0, 0, 0, 0, 1, 0, 0, 0, 8])
            .await
            .unwrap();
        assert_eq!(
            poll_fn(|cx| send.poll_reset(cx)).await.unwrap(),
            h2::Reason::CANCEL
        );
        drop(response);
        drop(send);
        drop(permit);
        assert_eq!(gate.state(), Stopped, "codec still owns the first DATA");
        let mut data = [0; LEN];
        peer.read_exact(&mut data).await.unwrap();
        assert_eq!(&data[..], bytes.as_ref());
        assert_eq!(
            gate.state(),
            Drained,
            "replay source is not an upload owner"
        );
    };
    tokio::select! {
        result = connection => panic!("h2 closed during reset: {result:?}"),
        () = exchange => {}
    }
}

#[tokio::test]
async fn transport_reset_cannot_release_blocked_data() {
    for multipart in [false, true] {
        for end_response in [false, true] {
            timeout(LIMIT, blocked_reset(multipart, end_response))
                .await
                .unwrap_or_else(|_| {
                    panic!("blocked reset: multipart={multipart}, end_response={end_response}")
                });
        }
    }
}
