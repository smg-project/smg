#![allow(dead_code, clippy::allow_attributes)] // each test binary uses a subset of these helpers

pub mod counting_alloc;

use std::{
    io::{ErrorKind, Read},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    thread,
    time::{Duration, Instant},
};

use rustls::crypto::ring;

#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn http_client() -> reqwest::Client {
    let _ = ring::default_provider().install_default();
    reqwest::Client::new()
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn http_client_builder() -> reqwest::ClientBuilder {
    let _ = ring::default_provider().install_default();
    reqwest::Client::builder()
}

pub fn read_head(stream: &mut TcpStream) {
    let mut head = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let read = stream.read(&mut buf).unwrap_or(0);
        if read == 0 {
            break;
        }
        head.extend_from_slice(&buf[..read]);
        if head.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
}

/// Refuses connections on a port no other test is given: it holds a connection, not a listener.
#[must_use = "the address is refused only while this value lives"]
pub struct RefusedAddress {
    _connection: (TcpStream, TcpStream),
    addr: SocketAddr,
}

impl RefusedAddress {
    #[allow(clippy::expect_used)] // a fixture: a loopback socket the system cannot give is a test failure
    pub fn reserve() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback port of the system's choice");
        let addr = listener.local_addr().expect("the bound address");
        let dialed = TcpStream::connect(addr).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        drop(listener);
        // A child process forked before the drop holds a copy, which answers until its exec.
        let deadline = Instant::now() + Duration::from_secs(10);
        let error = loop {
            match TcpStream::connect_timeout(&addr, Duration::from_secs(1)) {
                Ok(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(1)),
                dial => break dial.expect_err("a copy of the listener still answers"),
            }
        };
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
        Self {
            _connection: (dialed, accepted),
            addr,
        }
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }
}
