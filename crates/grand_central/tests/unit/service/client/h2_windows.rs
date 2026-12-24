use std::{fmt::Debug, future::Future};

use tokio::{io::AsyncReadExt, net::TcpListener, time::timeout};

use super::{Client, Error, ROOM};
use crate::tests::h2_windows::{announced, PREFACE, SIZES};

const GATEWAY: &str = "gateway-a";

pub(crate) async fn dial_announced<T: Debug>(
    dial: impl Future<Output = Result<T, Error>>,
    listener: TcpListener,
) -> [u32; 3] {
    let heard = async {
        let (mut socket, _) = timeout(ROOM, listener.accept())
            .await
            .expect("the dial arrives within the case's patience")
            .expect("the dial arrives");
        let mut preface = [0; 24];
        timeout(ROOM, socket.read_exact(&mut preface))
            .await
            .expect("the dial's preface arrives within the case's patience")
            .expect("the dial's preface");
        assert_eq!(preface, PREFACE[..24]);
        announced(&mut socket, ROOM).await
    };
    let (sizes, dialed) = timeout(2 * ROOM, async { tokio::join!(heard, dial) })
        .await
        .expect("the dial and its listener end within the case's patience");
    assert!(
        matches!(
            dialed,
            Err(Error::Connect(_)
                | Error::Status(_)
                | Error::NoAnswer {
                    what: "the Leader ask",
                    ..
                })
        ),
        "an unanswered raw socket ends the dial in transport failure or Leader timeout: {dialed:?}"
    );
    sizes
}

#[tokio::test]
async fn a_clients_dial_announces_the_http2_windows_and_frame_size_the_protocol_sets() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    let address = format!("http://{addr}");
    assert_eq!(
        dial_announced(Client::connect(&address, GATEWAY), listener).await,
        SIZES
    );
}
