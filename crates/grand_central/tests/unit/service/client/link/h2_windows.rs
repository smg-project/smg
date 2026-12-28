use tokio::net::TcpListener;

use super::{Link, ANSWER_WAIT, GATEWAY};
use crate::{
    service::client::{plain, tests::h2_windows::dial_announced},
    tests::h2_windows::SIZES,
};

#[tokio::test]
async fn a_links_dial_announces_the_http2_windows_and_frame_size_the_protocol_sets() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    let endpoint = plain(format!("http://{addr}")).expect("a plain endpoint");
    let link = Link::idle();
    assert_eq!(
        dial_announced(
            Box::pin(link.dial(endpoint, GATEWAY, false, ANSWER_WAIT)),
            listener,
        )
        .await,
        SIZES
    );
}
