use std::time::Duration;

use super::*;

fn armed_cleanup(addr: &str) -> PushCleanup {
    PushCleanup::new(&json!({
        "consumer_zmq": addr,
        "ec_items": [{"transfer_id": "t1"}],
    }))
}

#[test]
fn dropping_armed_push_cleanup_outside_runtime_does_not_panic() {
    drop(armed_cleanup("tcp://127.0.0.1:1"));

    std::thread::spawn(|| {
        drop(armed_cleanup("tcp://127.0.0.1:1"));
    })
    .join()
    .expect("plain thread drop must not panic");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build runtime");
    let cleanup = rt.block_on(async { armed_cleanup("tcp://127.0.0.1:1") });
    drop(rt);
    drop(cleanup);
}

#[test]
fn dropping_armed_push_cleanup_during_panic_unwind_outside_runtime_does_not_abort() {
    let result = std::panic::catch_unwind(|| {
        let _cleanup = armed_cleanup("tcp://127.0.0.1:1");
        panic!("simulated request unwind");
    });
    assert!(result.is_err(), "outer unwind must be caught without abort");
}

#[test]
fn disarmed_push_cleanup_outside_runtime_drops_cleanly() {
    let mut cleanup = armed_cleanup("tcp://127.0.0.1:1");
    cleanup.disarm();
    drop(cleanup);
}

#[tokio::test]
async fn inside_runtime_disarmed_cleanup_skips_spawn_and_armed_cleanup_releases() {
    use zeromq::{Socket, SocketRecv, SocketSend};

    let mut socket = zeromq::RepSocket::new();
    let addr = socket
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("bind loopback rep socket")
        .to_string();
    let port: u16 = addr
        .rsplit_once(':')
        .expect("addr has port")
        .1
        .parse()
        .expect("numeric port");

    let mut disarmed = armed_cleanup(&addr);
    disarmed.disarm();
    drop(disarmed);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), socket.recv())
            .await
            .is_err(),
        "disarmed PushCleanup must not send any control request"
    );

    let armed = armed_cleanup(&addr);
    drop(armed);

    let serve = async {
        let peers_msg = socket.recv().await.expect("recv peers");
        let peers_req: serde_json::Value =
            serde_json::from_slice(peers_msg.get(0).expect("peers frame")).expect("peers json");
        assert_eq!(peers_req["op"], "peers");
        socket
            .send(
                json!({"ok": true, "result": {"ports": [port]}})
                    .to_string()
                    .into(),
            )
            .await
            .expect("send peers reply");

        let cancel_msg = socket.recv().await.expect("recv cancel");
        let cancel_req: serde_json::Value =
            serde_json::from_slice(cancel_msg.get(0).expect("cancel frame")).expect("cancel json");
        assert_eq!(
            cancel_req,
            json!({"op": "cancel", "transfer_id": "t1", "reservation_id": ""})
        );
        socket
            .send(
                json!({"ok": true, "result": {"cancelled": true}})
                    .to_string()
                    .into(),
            )
            .await
            .expect("send cancel reply");
    };

    tokio::time::timeout(Duration::from_secs(5), serve)
        .await
        .expect("armed PushCleanup inside runtime must complete release");
}
