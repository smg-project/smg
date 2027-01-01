use super::*;

#[test]
fn an_empty_query_sends_no_pair() {
    assert!(InputItemsQuery::default().pairs().is_empty());
}

#[test]
fn the_pairs_name_only_the_set_fields_in_the_public_order() {
    let query = InputItemsQuery {
        limit: Some(2),
        order: Some(InputItemsOrder::Asc),
        after: Some("msg_3".to_string()),
        include: vec!["a".to_string(), "b".to_string()],
    };
    assert_eq!(
        query.pairs(),
        vec![
            ("limit", "2".to_string()),
            ("order", "asc".to_string()),
            ("after", "msg_3".to_string()),
            ("include", "a".to_string()),
            ("include", "b".to_string()),
        ]
    );
    let after_only = InputItemsQuery {
        after: Some("msg_9".to_string()),
        ..InputItemsQuery::default()
    };
    assert_eq!(after_only.pairs(), vec![("after", "msg_9".to_string())]);
}

#[test]
fn response_path_encodes_reserved_bytes_and_rejects_empty_and_dot_segments() {
    assert_eq!(
        response_path("resp_1-a.b~Z0", "").unwrap(),
        "/v1/responses/resp_1-a.b~Z0"
    );
    assert_eq!(
        response_path("../admin?x=1#frag%20 \\é", "/cancel").unwrap(),
        "/v1/responses/..%2Fadmin%3Fx%3D1%23frag%2520%20%5C%C3%A9/cancel"
    );
    assert_eq!(
        response_path("%2e%2e", "").unwrap(),
        "/v1/responses/%252e%252e"
    );
    assert_eq!(
        response_path(".%2e", "/input_items").unwrap(),
        "/v1/responses/.%252e/input_items"
    );
    for invalid in ["", ".", ".."] {
        let err = response_path(invalid, "").expect_err("must reject empty/dot segment");
        assert!(matches!(err, SmgError::Stream(_)), "invalid={invalid:?}");
    }
}

#[tokio::test]
async fn response_endpoints_percent_encode_id_segment_over_loopback_http() {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        thread,
    };

    let response_json = serde_json::to_string(&ResponsesResponse::builder("resp_ok", "m").build())
        .expect("serialize sample response");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let expected_requests = 4usize;
    let body_for_server = response_json.clone();
    let server = thread::spawn(move || {
        let mut request_lines = Vec::with_capacity(expected_requests);
        for _ in 0..expected_requests {
            let (mut stream, _) = listener.accept().expect("accept client");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut line = String::new();
            reader.read_line(&mut line).expect("read request line");
            let mut content_len = 0usize;
            loop {
                let mut hdr = String::new();
                reader.read_line(&mut hdr).expect("read header");
                if hdr == "\r\n" || hdr.is_empty() {
                    break;
                }
                if let Some((name, val)) = hdr.split_once(':') {
                    if name.eq_ignore_ascii_case("content-length") {
                        content_len = val.trim().parse().unwrap_or(0);
                    }
                }
            }
            if content_len > 0 {
                let mut req_body = vec![0u8; content_len];
                reader.read_exact(&mut req_body).expect("read body");
            }
            request_lines.push(line.trim_end_matches(['\r', '\n']).to_owned());
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_for_server.len(),
                body_for_server
            );
            stream.write_all(resp.as_bytes()).expect("write response");
        }
        request_lines
    });

    let client = crate::SmgClient::new(
        crate::ClientConfig::new(format!("http://{addr}")).with_max_retries(0),
    )
    .expect("build client");
    let responses = client.responses();

    let tricky_id = "../admin?inject=1#frag%20";
    let encoded = "..%2Fadmin%3Finject%3D1%23frag%2520";

    let got = responses.get(tricky_id).await.expect("get succeeds");
    assert_eq!(got.id, "resp_ok");

    responses.delete(tricky_id).await.expect("delete succeeds");

    let cancelled = responses.cancel(tricky_id).await.expect("cancel succeeds");
    assert_eq!(cancelled.id, "resp_ok");

    let items = responses
        .list_input_items_page(
            tricky_id,
            &InputItemsQuery {
                limit: Some(5),
                ..InputItemsQuery::default()
            },
        )
        .await
        .expect("list_input_items_page succeeds");
    assert_eq!(items["id"], "resp_ok");

    for invalid in ["", ".", ".."] {
        assert!(matches!(
            responses.get(invalid).await,
            Err(SmgError::Stream(_))
        ));
        assert!(matches!(
            responses.delete(invalid).await,
            Err(SmgError::Stream(_))
        ));
        assert!(matches!(
            responses.cancel(invalid).await,
            Err(SmgError::Stream(_))
        ));
        assert!(matches!(
            responses.list_input_items(invalid).await,
            Err(SmgError::Stream(_))
        ));
    }

    let recorded = server.join().expect("server thread joined");
    assert_eq!(
        recorded,
        vec![
            format!("GET /v1/responses/{encoded} HTTP/1.1"),
            format!("DELETE /v1/responses/{encoded} HTTP/1.1"),
            format!("POST /v1/responses/{encoded}/cancel HTTP/1.1"),
            format!("GET /v1/responses/{encoded}/input_items?limit=5 HTTP/1.1"),
        ]
    );
}
