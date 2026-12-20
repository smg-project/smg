//! The controller's bind installs the process crypto provider; this case has its own test target so
//! no earlier bind or client installs one first.

use std::{
    net::{Ipv4Addr, SocketAddr},
    time::Duration,
};

use rustls::crypto::CryptoProvider;
use smg_grand_central::service::controller::{Config, Controller, Listener, Scope};

fn loopback() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn listener(name: &str, scopes: &[Scope]) -> Listener {
    Listener::of(name.to_owned(), loopback(), scopes.to_vec(), None)
}

#[tokio::test]
async fn a_bind_installs_the_process_crypto_provider() {
    assert!(
        CryptoProvider::get_default().is_none(),
        "the process starts with no provider installed"
    );
    let mut config = Config::of(
        "test-controller".to_owned(),
        vec![
            listener("gateway", &[Scope::Gateway]),
            listener("control", &[Scope::Control]),
            listener("replication", &[Scope::Replication]),
        ],
        loopback(),
    );
    config.shutdown_settle = Duration::from_millis(100);
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = 2;
    let _controller = Controller::bind(config)
        .await
        .expect("the controller binds");
    assert!(
        CryptoProvider::get_default().is_some(),
        "the bind installed no crypto provider"
    );
}
