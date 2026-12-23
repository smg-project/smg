use std::{
    io::{Read, Write},
    sync::mpsc,
};

use super::*;
use crate::{
    bed::tests::{bed_of, with_admin},
    http,
};

#[tokio::test]
async fn fault_step_posts_to_the_workers_fail_route() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let admin = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let n = stream.read(&mut buf).unwrap();
        let head = String::from_utf8_lossy(&buf[..n]).into_owned();
        let resp = "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";
        stream.write_all(resp.as_bytes()).unwrap();
        tx.send(head).unwrap();
    });
    let mut bed = bed_of(&[("bad", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "bad", &admin, "http:7001");
    let step: FaultStep =
        serde_yaml::from_str("{ worker: bad, status: 503, after_tokens: 2, count: 1 }").unwrap();
    run(&step, &bed, &http::client().unwrap()).await.unwrap();
    let req = rx.recv().unwrap();
    assert!(
        req.starts_with(
            "POST /admin/fault/http:7001/fail?status=503&count=1&after_tokens=2 HTTP/1.1\r\n"
        ),
        "{req}"
    );
}
