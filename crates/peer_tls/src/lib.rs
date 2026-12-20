//! Mutual TLS by peer rules, for both ends of a connection, from one set of files
//! ([`PeerTlsFiles`]).
//!
//! TLS 1.3 only, with no session resumption. A new set of files is used from the next handshake on,
//! and every live connection is checked against it ([`PeerTrust::watch`]).
//!
//! ```no_run
//! # async fn example(tcp: tokio::net::TcpStream) -> Result<(), Box<dyn std::error::Error>> {
//! use smg_peer_tls::{Names, PeerTlsFiles, PeerTrust};
//!
//! let trust = PeerTrust::load(PeerTlsFiles {
//!     cert_chain: "/run/tls/chain.pem".into(),
//!     private_key: "/run/tls/key.pem".into(),
//!     roots: vec!["/run/trust/roots.pem".into()],
//!     deny_list: Some("/run/trust/deny.txt".into()),
//!     allow_list: None,
//! })?;
//! let _watch = trust.watch();
//! let dial = trust.connector(Names::one_of(["spiffe://example/engine/{model}"])?, &[b"h2"])?;
//! let (stream, live) = dial.connect(tcp).await?;
//! println!("connected to {:?}", live.peer());
//! # drop(stream);
//! # Ok(())
//! # }
//! ```

mod files;
mod handshake;
mod live;
mod name;
mod rule;
mod trust;
mod verify;
mod watch;

#[cfg(any(test, feature = "test-util"))]
pub mod testing;

use rustls::crypto::CryptoProvider;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub use crate::{
    files::PeerTlsFiles,
    handshake::{Acceptor, Connector},
    live::{Guarded, Live, Standing, RETIRE_GRACE},
    name::{NameRule, NameRuleError, Names},
    rule::{Peer, PeerSide, Refusal, START_AHEAD_ALLOWANCE},
    trust::{LoadError, PeerTrust, Reloaded, UNREADABLE_GRACE},
    verify::refusal_of,
    watch::{Watch, POLL_INTERVAL, RECHECK_INTERVAL, SETTLE},
};

/// Whether this build offers the hybrid key exchange `X25519MLKEM768` ahead of X25519. A build with
/// it and one without agree on X25519.
pub const POST_QUANTUM: bool = cfg!(feature = "post-quantum");

/// Handed to each builder, never installed as the process's default.
#[cfg(not(feature = "post-quantum"))]
fn provider() -> CryptoProvider {
    use rustls::crypto::ring::default_provider;

    default_provider()
}

#[cfg(feature = "post-quantum")]
fn provider() -> CryptoProvider {
    use rustls::crypto::aws_lc_rs::{default_provider, kx_group};

    CryptoProvider {
        kx_groups: vec![kx_group::X25519MLKEM768, kx_group::X25519],
        ..default_provider()
    }
}
