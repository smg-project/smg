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
    let client = http_client_builder()
        .no_proxy()
        .http2_prior_knowledge()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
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
    len: Option<usize>,
) -> (http::Request<RecvStream>, SendResponse<Bytes>) {
    let (request, reply) = tokio::select! {
        request = conn.accept() => request.unwrap().unwrap(),
        result = send => panic!("POST ended before headers: {result:?}"),
    };
    assert_eq!(request.method(), http::Method::POST);
    if let Some(len) = len {
        assert_eq!(request.headers()["content-length"], len.to_string());
    } else {
        assert!(!request.headers().contains_key("content-length"));
    }
    (request, reply)
}

async fn first_byte(conn: &mut Connection<TcpStream, Bytes>, recv: &mut RecvStream) {
    // Hyper hands the frame to h2, but h2 cannot finish sending it.
    conn.set_initial_window_size(1).unwrap();
    let first = drive(conn, recv.data()).await.unwrap().unwrap();
    assert_eq!(first.as_ref(), &[42]);
    assert!(!recv.is_end_stream());
    assert!(poll!(pin!(recv.data())).is_pending());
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
    protect_bytes: bool,
) -> (Reserved, Option<Producer>) {
    if let Input::Sized(_) = input {
        let mut reserved =
            reserve_head(builder.header(CONTENT_LENGTH, bytes.len()), &dispatch).unwrap();
        if protect_bytes {
            drop(reserved.attach_typed(bytes));
        } else {
            // Unguarded control: preserve the original HTTP/1 framing and replay cutoff.
            *reserved.request.body_mut() = Some(if bytes.len() < STREAM_UPSTREAM_BODY_OVER {
                bytes.into()
            } else {
                reqwest::Body::wrap(Full::new(bytes))
            });
        }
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
    if protect_bytes {
        attach_capped(&mut reserved, body, bytes.len(), progress);
    } else {
        // Control: the producer alone owns the grant, not queued DATA.
        let capped = CappedBodyStream::new(body.into_data_stream(), bytes.len(), progress);
        let permit = reserved.handoff.as_ref().unwrap().fork_upload();
        *reserved.request.body_mut() = Some(reqwest::Body::wrap_stream(GuardedStream::new(
            capped, permit,
        )));
    }
    payload.send(bytes).unwrap();
    (reserved, Some(Producer { polled, release }))
}

#[expect(
    clippy::print_stderr,
    reason = "report the flow-control characterization at each ownership boundary"
)]
async fn exchange(input: Input, end: End, protect_bytes: bool) {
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
        protect_bytes,
    );
    let mut send = Box::pin(execute_reserved(reserved, || {}));
    let (request, mut reply) = accept_post(
        &mut conn,
        &mut send,
        matches!(input, Input::Sized(_)).then_some(len),
    )
    .await;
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
        eprintln!("{input:?} guarded={protect_bytes} cancelled: before reset={before_reset:?}, payload drop={at_drop:?}, reset={reason:?}");
        if protect_bytes && len != 0 {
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
        if protect_bytes || !early {
            assert_eq!(zero, Stopped);
        }
        first_byte(&mut conn, &mut recv).await;
        let partial = gate.state();
        assert_eq!(dropped.try_recv(), Err(oneshot::error::TryRecvError::Empty));
        eprintln!("{input:?} guarded={protect_bytes} {end:?}: credit 0={zero:?}, credit 1={partial:?}, pending={} B", len - 1);
        if protect_bytes || !early {
            assert_eq!(partial, Stopped);
        }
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
    if protect_bytes && len != 0 {
        assert_eq!(at_drop, Stopped, "payload outlived its guard");
    }
    assert_eq!(gate.state(), Drained);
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
    let (request, mut reply) = accept_post(&mut conn, &mut send, Some(len)).await;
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
async fn issue_9777_transport_h2_typed_post_tracks_blocked_data() {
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
async fn issue_9777_transport_reset_cannot_release_blocked_data() {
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

async fn compare(end: End) {
    for input in INPUTS {
        for protect in [false, true] {
            timeout(LIMIT, exchange(input, end, protect))
                .await
                .unwrap_or_else(|_| panic!("timed out: {input:?}, {end:?}, guarded={protect}"));
        }
    }
}

#[tokio::test]
async fn issue_9777_transport_h2_replay_source_does_not_own_the_attempt() {
    let client = client();
    for len in [0, 4, SIZES[0], SIZES[1], SIZES[2]] {
        let (router, dispatch, gate) = selected(LOCAL);
        let source = vec![42; len];
        let address = source.as_ptr();
        let mut reserved =
            reserve_head(client.post(LOCAL).header(CONTENT_LENGTH, len), &dispatch).unwrap();
        let replay = reserved.attach_typed(source);
        assert_eq!(replay.is_some(), len < STREAM_UPSTREAM_BODY_OVER);
        assert_eq!(
            reserved.request.headers()["content-length"],
            len.to_string()
        );
        assert_eq!(reserved.request.try_clone().is_some(), replay.is_some());
        let mut body = reserved.request.body_mut().take().unwrap();
        let permit = reserved.handoff.unwrap().first_polled();
        router.worker_registry.remove_by_url(LOCAL).unwrap();
        drop(permit);
        if len == 0 {
            assert_eq!(gate.state(), Drained);
            assert!(body.frame().await.is_none());
            continue;
        }
        let data = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(data.as_ptr(), address);
        assert_eq!(data.len(), len);
        assert!(body.frame().await.is_none());
        drop(body);
        assert_eq!(gate.state(), Stopped, "queued DATA outlives its body");
        let tail = data.slice(1..);
        drop(data);
        assert_eq!(gate.state(), Stopped, "a slice still owns the attempt");
        drop(tail);
        assert_eq!(gate.state(), Drained);
        if let Some(bytes) = replay {
            assert_eq!(bytes.as_ptr(), address);
            assert_eq!(bytes.len(), len);
            assert!(Arc::clone(&gate).try_reserve().is_none());
        }
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
#[expect(
    clippy::print_stderr,
    reason = "report incremental per-payload ownership cost"
)]
fn issue_9777_transport_h2_payload_owner_allocation() {
    use std::hint::black_box;

    use crate::routers::grpc::testing::bytes_allocated_during;

    let (_router, _, gate) = selected(LOCAL);
    let handoff = Arc::clone(&gate).try_reserve().unwrap();
    let measure = |len| {
        let bytes = Bytes::from(vec![42; len]);
        bytes_allocated_during(|| {
            drop(black_box(protected(bytes, Some(&handoff))));
        })
    };
    black_box(measure(4));
    assert_eq!(measure(0), 0);
    let small = measure(4);
    for len in [4, 1024, SIZES[0], SIZES[1], SIZES[2]] {
        let cost = measure(len);
        eprintln!("extra owner for {len} B: {cost} B");
        assert_eq!(cost, small, "ownership must not copy the payload");
    }
}

#[tokio::test]
async fn issue_9777_transport_h2_zero_credit_then_complete() {
    compare(End::ReadFirst).await;
}

#[tokio::test]
async fn issue_9777_transport_h2_early_response_while_upload_waits() {
    compare(End::EarlyResponse).await;
}

#[tokio::test]
async fn issue_9777_transport_h2_cancel_while_upload_waits() {
    compare(End::Cancel).await;
}
