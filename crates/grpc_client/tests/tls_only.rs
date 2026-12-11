//! A process that dials its engines under TLS alone refuses a plain
//! endpoint where its channel is made, before any dial. The setting is the
//! process's and is not undone, so this case has a test program to itself.
#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a test program: a fixture that cannot be made is the test's failure"
)]

use std::time::Duration;

use smg_grpc_client::{connect_channel_with_timeout, connect_channel_with_tls, require_tls};
use smg_peer_tls::testing::{Pair, ENGINE};
use tokio::net::TcpListener;

const DIAL: Duration = Duration::from_secs(2);

#[tokio::test]
async fn a_plain_endpoint_is_refused_once_the_process_dials_under_tls_alone() {
    // A listener that takes each connection and says nothing.
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the bound address");
    #[expect(
        clippy::disallowed_methods,
        reason = "the listener's task; lives until the test process exits"
    )]
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            held.push(socket);
        }
    });

    connect_channel_with_timeout(&format!("grpc://{address}"), DIAL)
        .await
        .expect("a plain dial, before the process requires TLS");

    require_tls();
    for plain in [format!("grpc://{address}"), format!("http://{address}")] {
        let Err(refused) = connect_channel_with_timeout(&plain, DIAL).await else {
            panic!("{plain} was dialled by a process that requires TLS");
        };
        assert_eq!(
            refused.to_string(),
            format!(
                "{address}: the process dials its engines under TLS alone, and the endpoint is \
                 not grpcs:// (https://)"
            )
        );
    }

    // A grpcs:// endpoint passes the gate and is dialled: against this
    // listener the dial then fails for its handshake, not for its scheme.
    let pair = Pair::new();
    let Err(failed) = connect_channel_with_tls(
        &format!("grpcs://{address}"),
        Duration::from_millis(300),
        &pair.connector(&[ENGINE]),
    )
    .await
    else {
        panic!("a TLS handshake with a silent listener passed");
    };
    assert!(!failed.to_string().contains("under TLS alone"), "{failed}");
}
