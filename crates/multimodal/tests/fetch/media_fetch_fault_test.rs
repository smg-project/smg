#![allow(clippy::expect_used)]

use std::{
    io::{ErrorKind, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::Duration,
};

use llm_multimodal::{
    ImageFetchConfig, MediaConnector, MediaConnectorConfig, MediaFault, MediaSource,
};

use crate::common;

fn serve_once(
    status: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
    declared: usize,
    header_delay: Duration,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        common::read_head(&mut stream);
        thread::sleep(header_delay);
        let headers = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {declared}\r\n\
             Connection: close\r\n\r\n"
        );
        let _ = stream.write_all(headers.as_bytes());
        let _ = stream.write_all(&body);
        let _ = stream.flush();
    });
    format!("http://127.0.0.1:{port}/picture.png")
}

async fn fault_of(url: String, fetch_timeout: Duration) -> (MediaFault, String) {
    let connector = MediaConnector::new(
        common::http_client_builder().no_proxy(),
        MediaConnectorConfig {
            fetch_timeout,
            allow_private_hosts: true,
            ..MediaConnectorConfig::default()
        },
    )
    .expect("media connector");
    let error = connector
        .fetch_image(MediaSource::Url(url.into()), ImageFetchConfig::default())
        .await
        .expect_err("the fetch fails");
    (error.fault(), error.to_string())
}

const BUDGET: Duration = Duration::from_secs(5);

#[tokio::test]
async fn a_host_that_answers_404_is_the_requests_fault() {
    let url = serve_once(
        "404 Not Found",
        "text/plain",
        b"missing".to_vec(),
        7,
        Duration::ZERO,
    );
    let (fault, message) = fault_of(url, BUDGET).await;
    assert_eq!(fault, MediaFault::Client, "{message}");
    assert!(message.contains("404"), "{message}");
}

#[tokio::test]
async fn a_host_that_cannot_be_resolved_is_the_requests_fault() {
    let (fault, message) = fault_of("http://media.invalid/picture.png".to_string(), BUDGET).await;
    assert_eq!(fault, MediaFault::Client, "{message}");
}

#[tokio::test]
async fn a_host_that_refuses_the_connection_is_the_requests_fault() {
    let refused = common::RefusedAddress::reserve();
    let (fault, message) = fault_of(
        format!("http://127.0.0.1:{}/picture.png", refused.port()),
        BUDGET,
    )
    .await;
    assert_eq!(fault, MediaFault::Client, "{message}");
}

#[test]
fn the_refused_address_holds_a_port_a_listener_may_bind_beside() {
    let refused = common::RefusedAddress::reserve();
    let socket = tokio::net::TcpSocket::new_v4().expect("a TCP socket");
    socket.set_reuseaddr(true).expect("address reuse");
    socket.bind(refused.addr()).expect(
        "only a port a bind owns takes this: a dial never picks such a port as its own source",
    );
}

#[test]
fn the_refused_address_refuses_connections_and_keeps_its_port() {
    let refused = common::RefusedAddress::reserve();
    let error = TcpStream::connect(refused.addr()).expect_err("nothing answers there");
    assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
    let taken = tokio::net::TcpSocket::new_v4()
        .expect("a TCP socket")
        .bind(refused.addr())
        .expect_err("the port is held");
    assert_eq!(taken.kind(), ErrorKind::AddrInUse, "{taken}");
    assert_eq!(refused.addr().port(), refused.port());
}

#[tokio::test]
async fn a_body_that_is_not_the_media_it_claims_to_be_is_the_requests_fault() {
    let url = serve_once("200 OK", "text/plain", b"hello".to_vec(), 5, Duration::ZERO);
    let (fault, message) = fault_of(url, BUDGET).await;
    assert_eq!(fault, MediaFault::Client, "{message}");
    assert!(message.contains("image decode error"), "{message}");
}

#[tokio::test]
async fn a_host_that_answers_5xx_is_the_hosts_fault_for_now() {
    let url = serve_once(
        "503 Service Unavailable",
        "text/plain",
        b"later".to_vec(),
        5,
        Duration::ZERO,
    );
    let (fault, message) = fault_of(url, BUDGET).await;
    assert_eq!(fault, MediaFault::Transient, "{message}");
    assert!(message.contains("503"), "{message}");
}

#[tokio::test]
async fn a_transfer_that_breaks_is_the_hosts_fault_for_now() {
    let url = serve_once("200 OK", "image/png", vec![0u8; 16], 4096, Duration::ZERO);
    let (fault, message) = fault_of(url, BUDGET).await;
    assert_eq!(fault, MediaFault::Transient, "{message}");
}

#[tokio::test]
async fn a_fetch_that_runs_out_of_its_budget_is_the_hosts_fault_for_now() {
    let url = serve_once(
        "200 OK",
        "image/png",
        vec![0u8; 16],
        16,
        Duration::from_secs(3),
    );
    let (fault, message) = fault_of(url, Duration::from_millis(300)).await;
    assert_eq!(fault, MediaFault::Transient, "{message}");
    assert!(message.contains("timed out"), "{message}");
}
