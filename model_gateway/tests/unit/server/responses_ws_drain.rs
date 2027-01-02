use std::{convert::Infallible, net::SocketAddr, sync::Arc, time::Duration};

use axum::{
    body::{Body, Bytes},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use smg_worker::{
    dispatch::{
        DispatchGate,
        DrainState::{Drained, Stopped},
    },
    test_support::{ready_worker, tracked_http_gate},
};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot},
    task::yield_now,
    time::timeout,
};
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, Message},
    MaybeTlsStream, WebSocketStream,
};

use super::{build_app, health::ProbeState, AppState, AuthConfig};
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::{
        common::snapshot::{WorkerRegistry, WorkerRegistryExt},
        http::router::Router as HttpRouter,
    },
};

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;
type Arrival = (Value, oneshot::Sender<Response>);

async fn start_turn(
    socket: &mut Socket,
    arrivals: &mut mpsc::Receiver<Arrival>,
    registry: &WorkerRegistry,
    url: &str,
) -> (Arc<DispatchGate>, oneshot::Sender<Response>) {
    let worker = ready_worker(url, "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let create = json!({"type":"response.create","model":"m","input":"hello","store":false});
    socket
        .send(Message::Text(create.to_string().into()))
        .await
        .unwrap();
    let (body, head) = arrivals.recv().await.unwrap();
    assert_eq!(body["model"], "m");
    assert_eq!(body["stream"], true);
    assert_eq!(body["store"], false);
    assert!(arrivals.is_empty());
    let snapshot = registry.get_routing_snapshot("m");
    let gate = Arc::clone(tracked_http_gate(snapshot.routing(), &worker));
    smg_worker::test_support::fence_http(registry, url);
    registry.remove_by_url(url).unwrap();
    assert_eq!(gate.state(), Stopped);
    (gate, head)
}

async fn expect_event(socket: &mut Socket, expected: Value) {
    loop {
        match socket.next().await.unwrap().unwrap() {
            Message::Text(text) => {
                assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), expected);
                return;
            }
            Message::Ping(_) | Message::Pong(_) => continue,
            other => panic!("unexpected WebSocket message: {other:?}"),
        }
    }
}

async fn created(
    socket: &mut Socket,
    head: oneshot::Sender<Response>,
    id: &str,
) -> mpsc::Sender<Result<Bytes, Infallible>> {
    let (tx, rx) = mpsc::channel(1);
    let response = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap();
    head.send(response).unwrap();
    let event = json!({"type":"response.created","response":{"id":id}});
    tx.try_send(Ok(format!("data: {event}\n\n").into()))
        .unwrap();
    expect_event(socket, event).await;
    tx
}

async fn drained(gate: &DispatchGate) {
    while gate.state() != Drained {
        yield_now().await;
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the test owns and aborts both loopback servers"
)]
async fn two_turns(close_before_head: bool) {
    let (tx, mut arrivals) = mpsc::channel::<Arrival>(1);
    let worker = Router::new().route(
        "/v1/responses",
        post(move |Json(body): Json<Value>| {
            let tx = tx.clone();
            async move {
                let (head, response) = oneshot::channel();
                tx.send((body, head)).await.unwrap();
                response
                    .await
                    .unwrap_or_else(|_| StatusCode::SERVICE_UNAVAILABLE.into_response())
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let backend = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });

    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(
        RouterConfig {
            enable_responses_websocket: true,
            ..Default::default()
        },
        Arc::clone(&registry),
    );
    let state = Arc::new(AppState {
        router: Arc::new(HttpRouter::new(&context).await.unwrap()),
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context: Arc::clone(&context),
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });
    let app = build_app(
        state,
        AuthConfig::new(Some("fixture-key".into())),
        AuthConfig::new(None),
        None,
        1 << 20,
        vec![],
        vec![],
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    });
    let mut request = format!("ws://{address}/v1/responses")
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert(header::AUTHORIZATION, "Bearer fixture-key".parse().unwrap());
    let (mut socket, _) = connect_async(request).await.unwrap();

    let (first, head) = start_turn(&mut socket, &mut arrivals, &registry, &url).await;
    let input = created(&mut socket, head, "resp_1").await;
    assert_eq!(first.state(), Stopped);
    let event = json!({"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[]}});
    input
        .try_send(Ok(format!("data: {event}\n\n").into()))
        .unwrap();
    drop(input);
    expect_event(&mut socket, event).await;
    drained(&first).await;
    assert_eq!(context.inflight_tracker.upgraded_sessions(), 1);
    assert!(arrivals.is_empty());

    let (second, head) = start_turn(&mut socket, &mut arrivals, &registry, &url).await;
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(first.state(), Drained);
    // Withhold either the head or the rest of the stream until the gateway cancels it.
    let held = if close_before_head {
        Err(head)
    } else {
        Ok(created(&mut socket, head, "resp_2").await)
    };
    assert_eq!(second.state(), Stopped);
    socket.close(None).await.unwrap();
    drained(&second).await;
    assert!(arrivals.is_empty());
    drop(held);
    server.abort();
    backend.abort();
}

#[tokio::test]
async fn responses_websocket_releases_each_http_turn() {
    for close_before_head in [true, false] {
        timeout(Duration::from_secs(10), two_turns(close_before_head))
            .await
            .unwrap_or_else(|_| {
                panic!("socket turn timed out: close_before_head={close_before_head}")
            });
    }
}
