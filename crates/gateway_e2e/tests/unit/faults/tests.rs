use super::*;
use crate::{
    bed::tests::{bed_of, with_admin},
    http,
};

#[test]
fn fault_step_validates_fields_and_builds_query() {
    let ok = |yaml: &str| -> FaultStep {
        let step: FaultStep = serde_yaml::from_str(yaml).unwrap();
        step.check(&|_| Ok(()), true).unwrap();
        step
    };
    assert_eq!(
        ok("{ worker: a, status: 503, count: 2 }").query(),
        "status=503&count=2"
    );
    assert_eq!(
        ok("{ worker: a, status: 500, after_tokens: 3, count: 1 }").query(),
        "status=500&count=1&after_tokens=3"
    );
    assert_eq!(
        ok("{ worker: a, finish: error, after_tokens: 2 }").query(),
        "after_tokens=2&finish=error"
    );
    assert_eq!(
        ok("{ worker: a, stall_ms: 5000, count: 1 }").query(),
        "count=1&stall_ms=5000"
    );
    assert_eq!(ok("{ worker: a, status: 0 }").query(), "status=0");

    let bad = |yaml: &str, realistic: bool, want: &str| {
        let step: FaultStep = serde_yaml::from_str(yaml).unwrap();
        let err = format!("{:#}", step.check(&|_| Ok(()), realistic).unwrap_err());
        assert!(err.contains(want), "{yaml}: {err}");
    };
    bad("{ worker: a, status: 503 }", false, "--engine realistic");
    bad("{ worker: a, status: 200 }", true, "400..=599");
    bad("{ worker: a, status: 503, count: 0 }", true, "at least 1");
    bad("{ worker: a, finish: abort }", true, "must be `error`");
    bad(
        "{ worker: a, after_tokens: 2 }",
        true,
        "needs `status` or `finish`",
    );
    bad("{ worker: a }", true, "sets no action");
    bad("{ worker: a, status: 0, count: 1 }", true, "clear takes no");
}

#[tokio::test]
async fn fault_step_posts_to_the_workers_fail_route() {
    use std::{
        io::{Read, Write},
        sync::mpsc,
    };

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
