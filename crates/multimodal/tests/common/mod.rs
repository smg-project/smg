//! Common test utilities for the multimodal integration tests.
#![allow(dead_code, clippy::allow_attributes)] // each test binary uses a subset of these helpers

pub mod counting_alloc;

use std::{
    io::Read,
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
};

use rustls::crypto::ring;

/// The tests' HTTP client for the media connectors. The library takes its
/// client from the caller; the tests build it here, with the process-level
/// TLS crypto provider installed first (reqwest's `rustls-no-provider`
/// client panics at build time without one; a provider installed earlier in
/// the process stays).
#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn http_client() -> reqwest::Client {
    let _ = ring::default_provider().install_default();
    reqwest::Client::new()
}

/// A builder for a client with settings of its own, the provider installed
/// the same way.
#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn http_client_builder() -> reqwest::ClientBuilder {
    let _ = ring::default_provider().install_default();
    reqwest::Client::builder()
}

/// Reads a request's head off `stream`, up to and including the blank line,
/// as the tests' one-shot servers do before they answer.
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

/// A loopback address that refuses every connection at once, as an
/// unreachable peer's port does, for as long as this value lives (the shape
/// of the gRPC client's `channel::testing::RefusedEndpoint`): it holds both
/// ends of a connection dialed from the port, where nothing has ever
/// listened. No bind to port 0 draws the port meanwhile. Keep the value in a
/// named binding: a `_` pattern or a temporary drops it.
#[must_use = "the address is refused only while this value lives"]
pub struct RefusedAddress {
    _connection: (TcpStream, TcpStream),
    addr: SocketAddr,
}

impl RefusedAddress {
    /// Reserve a loopback port of the system's choice, and refuse it.
    #[allow(clippy::expect_used)] // a fixture: a loopback socket the system cannot give is a test failure
    pub fn reserve() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback port of the system's choice");
        let listening = listener.local_addr().expect("the bound address");
        let dialed = TcpStream::connect(listening).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        let addr = dialed.local_addr().expect("the dialing end's address");
        Self {
            _connection: (dialed, accepted),
            addr,
        }
    }

    /// The address, `127.0.0.1:<port>`.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The port alone, for a URL built around it.
    pub fn port(&self) -> u16 {
        self.addr.port()
    }
}
