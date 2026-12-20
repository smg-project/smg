#![allow(dead_code, clippy::allow_attributes)] // each test binary uses a subset of these helpers

pub mod counting_alloc;

use std::{
    io::Read,
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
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

/// Refuses connections at once and keeps its port taken: it holds both ends of a connection to the
/// port, and nothing listens there. A dropped listener frees its port for another test's
/// stub. Keep it in a named binding.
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
        let listening = listener.local_addr().expect("the bound address");
        let dialed = TcpStream::connect(listening).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        let addr = dialed.local_addr().expect("the dialing end's address");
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
