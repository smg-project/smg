use tokio::io::AsyncWriteExt;

use super::{bed::PATIENCE, timeout, valid, Controller, TcpStream};
use crate::tests::h2_windows::{announced, PREFACE, SIZES};

#[tokio::test]
async fn every_listener_announces_the_http2_windows_and_frame_size_the_protocol_sets() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let listeners: Vec<_> = controller
        .listeners
        .iter()
        .map(|bound| bound.addr)
        .collect();
    let mut read = Vec::new();
    let serve = controller.serve(async {
        for addr in listeners {
            let mut socket = TcpStream::connect(addr).await.expect("a listener accepts");
            socket
                .write_all(&PREFACE)
                .await
                .expect("the preface leaves");
            read.push(announced(&mut socket, PATIENCE).await);
        }
    });
    timeout(2 * PATIENCE, Box::pin(serve))
        .await
        .expect("the serve ends with its case")
        .expect("a serve that leaves by its signal");
    assert_eq!(
        read, [SIZES; 3],
        "the gateway, control and replication listeners"
    );
}
