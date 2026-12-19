//! Mutual TLS by peer rules.
//!
//! A deployment that does not trust the network between its processes wants
//! two things of every connection: that it is encrypted, and that each side
//! knows which workload it talks to. This crate gives both ends of such a
//! connection from one set of files:
//!
//! - **the files** ([`PeerTlsFiles`]): this side's certificate chain and
//!   key, the trust roots, and optionally a deny list and an allow list of
//!   certificate serial numbers;
//! - **the rule** a peer passes ([`Refusal`] names each way to fail it): its
//!   chain ends at a trust root and is in date, its serial is not denied, it
//!   is allowed where an allow list is set, and its one URI name is one of
//!   the names set ([`Names`]). Workers are dialed by address, so the rule
//!   asks for no host name;
//! - **the two ends**: a [`Connector`] dials and an [`Acceptor`] accepts,
//!   TLS 1.3 only, with no session resumption;
//! - **the files changing** ([`PeerTrust::watch`], [`PeerTrust::reload`]): a
//!   new set is used from the next handshake on, with no restart, and every
//!   live connection is checked against it. A connection whose peer no
//!   longer passes is closed ([`Live::refused`]). The watch also checks the
//!   live connections every minute with no file changed. One whose peer's
//!   certificate ran out of date is retired ([`Live::retired`]): it takes
//!   no new work, finishes what it has, and is closed after
//!   [`RETIRE_GRACE`]. A stream that leaves the task of its connection, as
//!   an upgraded one does, is held to the rules itself ([`Live::guard`]).
//!
//! The `post-quantum` feature builds the configurations on aws-lc-rs and
//! offers the hybrid key exchange `X25519MLKEM768` first. Without it they
//! are built on ring.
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

/// The README's example, built with the crate's doc tests.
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

/// Whether this build's configurations offer the post-quantum hybrid key
/// exchange, `X25519MLKEM768`, ahead of X25519: the `post-quantum` feature.
/// Two builds with it agree on the hybrid group; a build with it and one
/// without agree on X25519.
pub const POST_QUANTUM: bool = cfg!(feature = "post-quantum");

/// The crypto provider of every configuration of this crate. It is handed
/// to each builder and never installed as the process's default.
#[cfg(not(feature = "post-quantum"))]
fn provider() -> CryptoProvider {
    use rustls::crypto::ring::default_provider;

    default_provider()
}

/// The crypto provider of every configuration of this crate: aws-lc-rs,
/// with the hybrid key exchange offered first and X25519 for a peer without
/// it. It is handed to each builder and never installed as the process's
/// default.
#[cfg(feature = "post-quantum")]
fn provider() -> CryptoProvider {
    use rustls::crypto::aws_lc_rs::{default_provider, kx_group};

    CryptoProvider {
        kx_groups: vec![kx_group::X25519MLKEM768, kx_group::X25519],
        ..default_provider()
    }
}
