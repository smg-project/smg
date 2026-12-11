//! The generation requests that reached each worker, read through the admin API.

use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context as _;
use mock_worker::config::{Config, Role};
use serde_json::{json, Value};
use smg_grpc_client::tokenspeed_proto as ts;

mod common;
use common::{generate, get_json, start_admin, start_grpc, start_http};

#[tokio::test]
async fn receipts_follow_arrival_across_workers_and_page_by_one_sequence() -> anyhow::Result<()> {
    let (http_base, regular) = start_http(Config::default()).await?;
    let (grpc, prefill) = start_grpc(Config {
        role: Some(Role::Prefill),
        ..Config::default()
    })
    .await?;
    let (decode_base, decode) = start_http(Config {
        realistic: true,
        role: Some(Role::Decode),
        ..Config::default()
    })
    .await?;
    let port = start_admin(Config::default()).await?;
    let admin = format!("http://127.0.0.1:{port}/admin");
    let received = |worker: &str| format!("{admin}/received/{worker}");
    let http = common::http_client();

    let before = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    http.post(format!("{http_base}/generate"))
        .header("x-request-id", "gateway-first")
        .json(&json!({"rid": "first"}))
        .send()
        .await?
        .error_for_status()?;
    generate(
        &grpc,
        ts::GenerateRequest {
            request_id: "pair-7-prefill".into(),
            tokenized: Some(ts::TokenizedInput {
                input_ids: vec![1, 2],
                ..Default::default()
            }),
            kv_bootstrap_info: Some(ts::KvBootstrapInfo {
                bootstrap_host: "127.0.0.1".into(),
                bootstrap_port: 8998,
                bootstrap_room: 7,
            }),
            ..Default::default()
        },
    )
    .await?;
    let fault = format!("{admin}/fault/{decode}");
    http.post(format!("{fault}/pause"))
        .send()
        .await?
        .error_for_status()?;
    let pending = http
        .post(format!("{decode_base}/v1/messages"))
        .json(&json!({"rid": "pair-7", "bootstrap_room": 7, "max_tokens": 1, "stream": true}))
        .send()
        .await?
        .error_for_status()?;

    http.post(format!("{admin}/script/{regular}"))
        .json(&json!({"output_text": "scripted"}))
        .send()
        .await?
        .error_for_status()?;
    let answer: Value = http
        .post(format!("{http_base}/v1/completions"))
        .header("x-request-id", "header-only")
        .json(&json!({"prompt": "hello"}))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(answer["choices"][0]["text"], "scripted");

    // A rendezvous refusal reaches the generation path. An oversized body
    // stops at the HTTP extractor.
    let refused = http
        .post(format!("{decode_base}/v1/chat/completions"))
        .json(&json!({"rid": "no-room"}))
        .send()
        .await?;
    assert_eq!(refused.status(), 400);
    let oversized = http
        .post(format!("{decode_base}/generate"))
        .body(vec![b'x'; 2 * 1024 * 1024 + 1])
        .send()
        .await?;
    assert_eq!(oversized.status(), 413);
    let after = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();

    let all = get_json(&http, &received("all")).await?;
    http.post(format!("{fault}/resume"))
        .send()
        .await?
        .error_for_status()?;
    assert!(pending.text().await?.contains("event: message_stop"));
    let records = all["records"].as_array().context("the receipts")?;
    let expected = [
        (&regular, None, "first", Some("gateway-first")),
        (&prefill, Some("prefill"), "pair-7-prefill", None),
        (&decode, Some("decode"), "pair-7", None),
        (&regular, None, "", Some("header-only")),
        (&decode, Some("decode"), "no-room", None),
    ];
    assert_eq!(records.len(), expected.len());
    let mut previous = 0;
    for (record, (worker, role, id, header)) in records.iter().zip(expected) {
        let seq = record["seq"].as_u64().context("the sequence number")?;
        let arrived = record["arrived_unix_ns"]
            .as_u64()
            .context("the arrival time")?;
        assert!(seq > previous, "{record}");
        assert!((before..=after).contains(&u128::from(arrived)), "{record}");
        assert_eq!(
            *record,
            json!({
                "seq": seq, "arrived_unix_ns": arrived, "worker": worker,
                "role": role, "request_id": id, "x_request_id": header,
            })
        );
        previous = seq;
    }
    assert_eq!(all["next"], previous);

    for worker in [&regular, &prefill, &decode] {
        let page = get_json(&http, &received(worker)).await?;
        let own: Vec<_> = records
            .iter()
            .filter(|r| r["worker"] == worker.as_str())
            .collect();
        assert_eq!(page["records"], json!(own));
        let ops = get_json(&http, &format!("{admin}/ops/{worker}")).await?;
        assert_eq!(ops["requests"], json!(own.len()));
    }

    let first = &records[0]["seq"];
    let page = get_json(&http, &received(&format!("all?since={first}&limit=2"))).await?;
    assert_eq!(
        page,
        json!({"records": &records[1..3], "next": records[2]["seq"]})
    );
    let page = get_json(
        &http,
        &received(&format!("{regular}?since={first}&limit=1")),
    )
    .await?;
    assert_eq!(
        page,
        json!({"records": [records[3]], "next": records[3]["seq"]})
    );
    let empty = get_json(&http, &received(&format!("all?since={previous}"))).await?;
    assert_eq!(empty, json!({"records": [], "next": previous}));
    let zero = get_json(&http, &received(&format!("all?since={first}&limit=0"))).await?;
    assert_eq!(zero, json!({"records": [], "next": first}));
    let unknown = http.get(received("no-such-worker")).send().await?;
    assert_eq!(unknown.status(), 404);
    Ok(())
}
