//! Observe the gateway's last payload owner separately from the peer's receive stream.

use smg_grpc_client::h2::{
    self,
    server::{Connection, SendResponse},
    RecvStream,
};

use super::*;

/// Keep the same HTTP/2 connection running even when the gateway send is gone.
async fn drive<T>(conn: &mut Connection<TcpStream, Bytes>, work: impl Future<Output = T>) -> T {
    tokio::select! {
        result = work => result,
        closed = poll_fn(|cx| conn.poll_closed(cx)) => panic!("peer closed: {closed:?}"),
    }
}

async fn connected() -> (reqwest::Client, String, Connection<TcpStream, Bytes>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let client = crate::server::worker_client_builder()
        .no_proxy()
        .http2_prior_knowledge()
        .build()
        .unwrap();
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
enum Input {
    Sized(usize),
    PendingProducer,
}

impl Input {
    fn len(self) -> usize {
        match self {
            Self::Sized(len) => len,
            Self::PendingProducer => 1024,
        }
    }
}

const INPUTS: [Input; 6] = [
    Input::Sized(0),
    Input::Sized(4),
    Input::Sized(SIZES[0]),
    Input::Sized(SIZES[1]),
    Input::Sized(SIZES[2]),
    Input::PendingProducer,
];

#[derive(Clone, Copy, Debug)]
enum End {
    ReadFirst,
    EarlyResponse,
    Cancel,
}

async fn accept_post<T: std::fmt::Debug>(
    conn: &mut Connection<TcpStream, Bytes>,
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

async fn first_byte(conn: &mut Connection<TcpStream, Bytes>, recv: &mut RecvStream) {
    // Hyper hands the frame to h2, but h2 cannot finish sending it.
    conn.set_initial_window_size(1).unwrap();
    assert_eq!(blocked_byte(conn, recv).await, 42);
}

async fn blocked_byte(conn: &mut Connection<TcpStream, Bytes>, recv: &mut RecvStream) -> u8 {
    let first = drive(conn, recv.data()).await.unwrap().unwrap();
    assert_eq!(first.len(), 1);
    assert!(!recv.is_end_stream());
    assert!(poll!(pin!(recv.data())).is_pending());
    first[0]
}

async fn finish(
    conn: &mut Connection<TcpStream, Bytes>,
    recv: &mut RecvStream,
    len: usize,
) -> Result<(), h2::Error> {
    conn.set_initial_window_size(65_535).unwrap();
    recv.flow_control().release_capacity(1).unwrap();
    drive(conn, async {
        let mut remaining = len - 1;
        while let Some(frame) = recv.data().await {
            let bytes = frame?;
            assert!(bytes.iter().all(|&b| b == 42));
            remaining = remaining.checked_sub(bytes.len()).expect("extra DATA");
            recv.flow_control().release_capacity(bytes.len()).unwrap();
        }
        assert_eq!(remaining, 0, "premature end of upload");
        Ok(())
    })
    .await
}

/// Withhold the producer's only frame independently of the HTTP/2 window. The receiver
/// owns the payload, so cancellation drops it even if we never unblock the producer.
struct Producer {
    polled: oneshot::Receiver<()>,
    release: oneshot::Sender<()>,
}

fn prepare(
    builder: RequestBuilder,
    input: Input,
    bytes: Bytes,
    dispatch: TestSelection,
) -> (Reserved, Option<Producer>) {
    if let Input::Sized(_) = input {
        let mut reserved =
            reserve_head(builder.header(CONTENT_LENGTH, bytes.len()), &dispatch).unwrap();
        drop(reserved.attach_typed(bytes));
        return (reserved, None);
    }
    let (entered, polled) = oneshot::channel();
    let (release, wait) = oneshot::channel();
    let (payload, take) = oneshot::channel();
    let body = Body::from_stream(stream::once(async move {
        entered.send(()).unwrap();
        wait.await.unwrap();
        Ok::<Bytes, io::Error>(take.await.unwrap())
    }));
    let mut reserved = reserve_head(builder, &dispatch).unwrap();
    let progress = Arc::new(StreamProgress::new());
    attach_capped(&mut reserved, body, bytes.len(), progress);
    payload.send(bytes).unwrap();
    (reserved, Some(Producer { polled, release }))
}

async fn exchange(input: Input, end: End) {
    let (client, url, mut conn) = connected().await;
    let (router, dispatch, gate) = selected(&url);
    let len = input.len();
    let (mut witness, mut dropped) = Witness::new(&gate);
    witness.bytes = Bytes::from(vec![42; len]);
    let (reserved, mut producer) = prepare(
        client.post(&url),
        input,
        Bytes::from_owner(witness),
        dispatch,
    );
    let mut send = Box::pin(execute_reserved(reserved, || {}));
    let (request, mut reply) = accept_post(&mut conn, &mut send).await;
    assert_length(&request, matches!(input, Input::Sized(_)).then_some(len));
    let mut recv = request.into_body();
    if let Some(producer) = &mut producer {
        drive(&mut conn, &mut producer.polled).await.unwrap();
    }
    router.worker_registry.remove_by_url(&url).unwrap();
    assert_eq!(gate.state(), Stopped);
    if len == 0 {
        assert!(recv.is_end_stream());
    } else {
        assert!(poll!(pin!(recv.data())).is_pending());
        assert_eq!(dropped.try_recv(), Err(oneshot::error::TryRecvError::Empty));
    }

    if matches!(end, End::Cancel) {
        drop(send);
        let before_reset = gate.state();
        let reason = drive(&mut conn, poll_fn(|cx| reply.poll_reset(cx)))
            .await
            .unwrap();
        assert_eq!(reason, h2::Reason::CANCEL);
        let at_drop = dropped.await.unwrap();
        if len != 0 {
            assert_eq!(before_reset, Stopped);
            assert_eq!(at_drop, Stopped);
        }
        assert_eq!(gate.state(), Drained);
        return;
    }

    let early = matches!(end, End::EarlyResponse);
    let mut send = Some(send);
    if early {
        reply.send_response(http::Response::new(()), true).unwrap();
        let upstream = drive(&mut conn, send.take().unwrap()).await.unwrap();
        assert_eq!(upstream.response.status(), 200);
        drop(upstream);
    }
    let zero = gate.state();
    if let Some(producer) = producer {
        assert_eq!(zero, Stopped, "the capped producer has not yielded");
        producer.release.send(()).unwrap();
    }
    if len != 0 {
        assert_eq!(dropped.try_recv(), Err(oneshot::error::TryRecvError::Empty));
        assert_eq!(zero, Stopped, "{input:?}, {end:?} at zero credit");
        first_byte(&mut conn, &mut recv).await;
        assert_eq!(dropped.try_recv(), Err(oneshot::error::TryRecvError::Empty));
        assert_eq!(gate.state(), Stopped, "{input:?}, {end:?} after one byte");
        finish(&mut conn, &mut recv, len).await.unwrap();
    } else if early {
        assert_eq!(zero, Drained, "empty uploads need no fork");
    }
    if let Some(send) = send {
        assert_eq!(gate.state(), Stopped, "still waiting for headers");
        reply.send_response(http::Response::new(()), true).unwrap();
        let upstream = drive(&mut conn, send).await.unwrap();
        assert_eq!(upstream.response.status(), 200);
        drop(upstream);
    }
    let at_drop = drive(&mut conn, dropped).await.unwrap();
    if len != 0 {
        assert_eq!(at_drop, Stopped, "payload outlived its guard");
    }
    assert_eq!(gate.state(), Drained);
}

/// The H2 server normally acknowledges every accepted stream in GOAWAY.
/// Send last-stream-id zero instead: the peer read the upload but did not
/// process it, so Reqwest would replay a cloneable request on a new connection.
async fn goaway_before_headers(fenced: bool) {
    let wire = Wire::bind().await;
    let client = crate::server::worker_client_builder()
        .no_proxy()
        .http2_prior_knowledge()
        .build()
        .unwrap();
    let router = router_with_client(&wire.url, client);
    let winner = typed_selection(&router);
    let gate = gate(&winner);
    let post = winner
        .admit()
        .unwrap()
        .bind(&router, "/generate", None, None)
        .unwrap();
    let starts = Cell::new(0);
    let mut send = pin!(with_rows(
        RESENDS,
        post.send(b"abc".to_vec(), || starts.set(starts.get() + 1))
    ));
    let first = async {
        let (socket, _) = wire.listener.accept().await.unwrap();
        let socket = socket.into_std().unwrap();
        let control = TcpStream::from_std(socket.try_clone().unwrap()).unwrap();
        let mut conn = h2::server::handshake(TcpStream::from_std(socket).unwrap())
            .await
            .unwrap();
        let (request, reply) = conn.accept().await.unwrap().unwrap();
        let mut body = request.into_body();
        assert_eq!(drive(&mut conn, body.data()).await.unwrap().unwrap(), "abc");
        assert!(drive(&mut conn, body.data()).await.is_none());
        (conn, reply, control)
    };
    let (_conn, _reply, mut control) = tokio::select! {
        result = &mut send => panic!("send ended before GOAWAY: {result:?}"),
        peer = first => peer,
    };
    if fenced {
        router.worker_registry.remove_by_url(&wire.url).unwrap();
        assert_eq!(gate.state(), Stopped);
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
        let mut conn = h2::server::handshake(socket).await.unwrap();
        let (request, reply) = conn.accept().await.unwrap().unwrap();
        assert_eq!(request.method(), http::Method::POST);
        let mut body = request.into_body();
        assert_eq!(drive(&mut conn, body.data()).await.unwrap().unwrap(), "abc");
        assert!(drive(&mut conn, body.data()).await.is_none());
        (conn, reply)
    };
    let (result, rows) = tokio::select! {
        biased;
        (mut conn, mut reply) = retry => {
            router.worker_registry.remove_by_url(&wire.url).unwrap();
            assert_eq!(gate.state(), Stopped);
            reply.send_response(http::Response::new(()), true).unwrap();
            drive(&mut conn, send).await
        }
        result = &mut send => result,
    };
    assert_eq!(starts.get(), 1);
    assert_resends(&rows, usize::from(!fenced));
    if fenced {
        assert!(is_pre_response_transport_error(&result.unwrap_err()));
    } else {
        let head = result.unwrap();
        assert_eq!(head.response.status(), 200);
        assert_eq!(gate.state(), Stopped);
        drop(head);
    }
    assert_eq!(gate.state(), Drained);
}

#[tokio::test]
async fn transport_goaway_retry_requires_fresh_admission() {
    for fenced in [false, true] {
        timeout(LIMIT, goaway_before_headers(fenced)).await.unwrap();
    }
}

#[derive(Clone, Copy, Debug)]
enum TypedEnd {
    ReadFirst,
    EarlyResponse,
    CancelAtZero,
    CancelAfterByte,
}

// Unlike the owner probes above, send the actual Vec through placement, worker client
// binding, replay retention and production upload attachment. No test-owned payload.
async fn typed_exchange(len: usize, end: TypedEnd) {
    let (client, url, mut conn) = connected().await;
    let router = router_with_client(&url, client);
    let winner = typed_selection(&router);
    let gate = Arc::clone(gate(&winner));
    let post = winner
        .admit()
        .unwrap()
        .bind(&router, "/generate", None, None)
        .unwrap();
    let starts = Cell::new(0);
    let mut send = Box::pin(post.send(vec![42; len], || starts.set(starts.get() + 1)));
    let (request, mut reply) = accept_post(&mut conn, &mut send).await;
    assert_length(&request, Some(len));
    assert_eq!(request.uri().path(), "/generate");
    assert_eq!(request.headers()["content-type"], "application/json");
    assert_eq!(starts.get(), 1);
    let mut recv = request.into_body();
    router.worker_registry.remove_by_url(&url).unwrap();
    assert_eq!(gate.state(), Stopped);
    assert!(poll!(pin!(recv.data())).is_pending());

    if matches!(end, TypedEnd::CancelAtZero | TypedEnd::CancelAfterByte) {
        if matches!(end, TypedEnd::CancelAfterByte) {
            first_byte(&mut conn, &mut recv).await;
        }
        drop(send);
        assert_eq!(gate.state(), Stopped, "the client still owns blocked DATA");
        if matches!(end, TypedEnd::CancelAtZero) {
            let reset = drive(&mut conn, poll_fn(|cx| reply.poll_reset(cx)))
                .await
                .unwrap();
            assert_eq!(reset, h2::Reason::CANCEL);
        } else {
            // A reset can be queued *behind* DATA already handed to h2. Return
            // credit and let the client cancel or finish that DATA, without
            // tearing down the connection to force the payload owner to drop.
            if let Err(error) = finish(&mut conn, &mut recv, len).await {
                assert_eq!(error.reason(), Some(h2::Reason::CANCEL));
            }
        }
    } else {
        let mut send = Some(send);
        if matches!(end, TypedEnd::EarlyResponse) {
            reply.send_response(http::Response::new(()), true).unwrap();
            let head = drive(&mut conn, send.take().unwrap()).await.unwrap();
            assert_eq!(head.response.status(), 200);
            drop(head);
            assert_eq!(gate.state(), Stopped, "upload alone at zero credit");
        }
        first_byte(&mut conn, &mut recv).await;
        assert_eq!(gate.state(), Stopped, "unsent DATA after one byte");
        finish(&mut conn, &mut recv, len).await.unwrap();
        if let Some(send) = send {
            assert_eq!(gate.state(), Stopped, "still waiting for headers");
            reply.send_response(http::Response::new(()), true).unwrap();
            let head = drive(&mut conn, send).await.unwrap();
            assert_eq!(head.response.status(), 200);
            assert_eq!(gate.state(), Stopped, "head alone");
            drop(head);
        }
    }
    assert_eq!(gate.state(), Drained);
}

#[tokio::test]
async fn transport_h2_typed_post_tracks_blocked_data() {
    for len in [4, SIZES[0], SIZES[1], SIZES[2]] {
        for end in [
            TypedEnd::ReadFirst,
            TypedEnd::EarlyResponse,
            TypedEnd::CancelAtZero,
            TypedEnd::CancelAfterByte,
        ] {
            timeout(LIMIT, typed_exchange(len, end))
                .await
                .unwrap_or_else(|_| panic!("typed POST timed out: {len} B, {end:?}"));
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Post {
    Streamed,
    Form,
    RebuiltForm,
    RetriedInline,
}

async fn early_post(kind: Post) {
    let (client, url, mut conn) = connected().await;
    let router = router_with_client(&url, client);
    let winner = typed_selection(&router);
    let gate = gate(&winner);
    let post = winner
        .admit()
        .unwrap()
        .bind(&router, "/generate", None, None)
        .unwrap();
    let starts = Cell::new(0);
    let start = || starts.set(starts.get() + 1);
    let mut send = pin!(with_rows(RESENDS, async {
        match kind {
            Post::Streamed => {
                post.send_streamed(
                    Body::from("abc"),
                    router.max_payload_size,
                    Arc::new(StreamProgress::new()),
                    CountAtSend::default(),
                )
                .await
            }
            Post::Form | Post::RebuiltForm => post.send_form(form(), start, || Some(form())).await,
            Post::RetriedInline => post.send(b"abc".to_vec(), start).await,
        }
    }));
    let multipart = matches!(kind, Post::Form | Post::RebuiltForm);
    let retry = matches!(kind, Post::RebuiltForm | Post::RetriedInline);
    let first = if multipart { b'-' } else { b'a' };
    let (mut request, mut reply) = accept_post(&mut conn, &mut send).await;
    conn.set_initial_window_size(1).unwrap();
    if retry {
        // Fail before headers, after DATA. The next stream inherits the one-byte
        // window; only the gateway can rebuild the body on a fresh reservation.
        assert_eq!(blocked_byte(&mut conn, request.body_mut()).await, first);
        reply.send_reset(h2::Reason::INTERNAL_ERROR);
        (request, reply) = accept_post(&mut conn, &mut send).await;
    }
    let byte = blocked_byte(&mut conn, request.body_mut()).await;
    assert_eq!(byte, first);
    assert_eq!(request.uri().path(), "/generate");
    if !multipart {
        assert_length(&request, matches!(kind, Post::RetriedInline).then_some(3));
    }
    router.worker_registry.remove_by_url(&url).unwrap();
    assert_eq!(gate.state(), Stopped);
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
    if !matches!(kind, Post::Streamed) {
        assert_eq!(starts.get(), 1);
    }
}

#[tokio::test]
async fn transport_h2_early_head_leaves_only_the_bound_post_upload() {
    for kind in [
        Post::Streamed,
        Post::Form,
        Post::RebuiltForm,
        Post::RetriedInline,
    ] {
        timeout(LIMIT, early_post(kind))
            .await
            .unwrap_or_else(|_| panic!("early response timed out: {kind:?}"));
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
        let mut first = reserve_head(builder.multipart(form), &selection).unwrap();
        attach_opaque(&mut first);
        first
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
        router.worker_registry.remove_by_url(LOCAL).unwrap();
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

async fn exercise_uploads(end: End) {
    for input in INPUTS {
        timeout(LIMIT, exchange(input, end))
            .await
            .unwrap_or_else(|_| panic!("timed out: {input:?}, {end:?}"));
    }
}

#[tokio::test]
async fn transport_h2_zero_credit_then_complete() {
    exercise_uploads(End::ReadFirst).await;
}

#[tokio::test]
async fn transport_h2_early_response_while_upload_waits() {
    exercise_uploads(End::EarlyResponse).await;
}

#[tokio::test]
async fn transport_h2_cancel_while_upload_waits() {
    exercise_uploads(End::Cancel).await;
}
