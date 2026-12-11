//! A process that dials its engines under TLS alone refuses a plain
//! endpoint where its channel is made, before any dial. The setting is the
//! process's, as its dial is, so these cases have a test program to
//! themselves. The host that set the two takes them back together, and
//! the process may then set them again.

use std::time::Duration;

use smg_grpc_client::{
    connect_channel_with_timeout, connect_channel_with_tls, require_tls, set_tls_dial,
    unset_tls_dial, TlsDialAlreadySet,
};
use smg_peer_tls::testing::{Pair, ENGINE};
use tokio::net::TcpListener;

const DIAL: Duration = Duration::from_secs(2);

#[tokio::test]
async fn the_process_dials_under_tls_alone_until_its_host_takes_that_back() {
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

    // The process's dial is set once, and a second one is refused.
    set_tls_dial(pair.connector(&[ENGINE])).expect("the process's dial");
    assert_eq!(
        set_tls_dial(pair.connector(&[ENGINE])),
        Err(TlsDialAlreadySet)
    );

    // The host that set the dial and the requirement takes both back: a
    // plain endpoint is dialled again, a grpcs:// one has no dial, and a
    // next start sets its own.
    unset_tls_dial();
    connect_channel_with_timeout(&format!("grpc://{address}"), DIAL)
        .await
        .expect("a plain dial, once TLS is required no more");
    let Err(no_dial) = connect_channel_with_timeout(&format!("grpcs://{address}"), DIAL).await
    else {
        panic!("a grpcs:// endpoint was dialled with no dial set");
    };
    assert!(
        no_dial.to_string().contains("no TLS dial is set"),
        "{no_dial}"
    );
    set_tls_dial(pair.connector(&[ENGINE])).expect("the dial of the next start");
}
