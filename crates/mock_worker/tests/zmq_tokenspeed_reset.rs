mod common;

use std::{future::Future, sync::Arc, time::Duration};

use engine_zmq_client::{
    connect_handshake,
    protocol::tokenspeed::{
        request::TokenizedGenerateReqInput, sampling::SamplingParams as TokenSpeedSamplingParams,
    },
    TokenSpeedClient,
};
use futures::StreamExt;
use mock_worker::{
    admin,
    config::{Config, ZmqWire},
    engine::EngineParams,
    zmq,
};
use reqwest::StatusCode;
use tempfile::TempDir;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle, time::timeout};

const TIMEOUT: Duration = Duration::from_secs(15);

#[expect(
    clippy::disallowed_methods,
    reason = "test spawns one rank per case and awaits it before returning"
)]
fn spawn_rank(fut: impl Future<Output = ()> + Send + 'static) -> JoinHandle<()> {
    tokio::spawn(fut)
}

fn ipc_endpoints(dir: &TempDir) -> (String, String, String) {
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    (ep("hs.sock"), ep("in.sock"), ep("out.sock"))
}

fn ts_realistic_config(start_index: u32, max_running: usize, kv_pages: u64) -> Arc<Config> {
    Arc::new(Config {
        realistic: true,
        zmq_wire: ZmqWire::TokenSpeed,
        zmq_count: 1,
        zmq_start_index: start_index,
        context_length: 4096,
        output_tokens: 4,
        model_id: "mock-ts-realistic".into(),
        engine: EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * kv_pages,
            max_running,
            pass_time_scale: 0.05,
            global_l3_blocks: 0,
            ..EngineParams::default()
        },
        ..Config::default()
    })
}

fn ts_request(
    rid: &str,
    input_ids: Vec<u32>,
    max_new_tokens: Option<u32>,
) -> TokenizedGenerateReqInput {
    let mut sampling_params = TokenSpeedSamplingParams {
        max_new_tokens,
        ..TokenSpeedSamplingParams::default()
    };
    sampling_params.normalize();
    TokenizedGenerateReqInput {
        rid: rid.into(),
        input_ids,
        sampling_params,
        stream: true,
        ..TokenizedGenerateReqInput::default()
    }
}

// Isolated binary: POST /admin/reset clears every oracle-only engine in the process.
#[tokio::test]
async fn tokenspeed_realistic_cross_rank_oracle_retirement_and_admin_reset() {
    let dir0 = TempDir::new().expect("tempdir0");
    let dir1 = TempDir::new().expect("tempdir1");
    let (hs0, inp0, out0) = ipc_endpoints(&dir0);
    let (hs1, inp1, out1) = ipc_endpoints(&dir1);
    let (idx0, idx1) = (295u32, 296u32);
    let cfg0 = ts_realistic_config(idx0, 4, 64);
    let cfg1 = ts_realistic_config(idx1, 4, 64);

    let (stop0_tx, stop0_rx) = oneshot::channel::<()>();
    let (stop1_tx, stop1_rx) = oneshot::channel::<()>();
    let rank0 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg0),
        hs0.clone(),
        idx0,
        async move {
            let _ = stop0_rx.await;
        },
    ));
    let rank1 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg1),
        hs1.clone(),
        idx1,
        async move {
            let _ = stop1_rx.await;
        },
    ));

    let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
    let admin_addr = admin_listener.local_addr().expect("admin addr");
    let (admin_stop_tx, admin_stop_rx) = oneshot::channel::<()>();
    let admin_task = spawn_rank(admin::serve_with_listener_until(
        Arc::clone(&cfg0),
        admin_listener,
        async move {
            let _ = admin_stop_rx.await;
        },
    ));

    let t0 = timeout(TIMEOUT, connect_handshake(&hs0, 1, &inp0, &out0, TIMEOUT))
        .await
        .expect("hs0")
        .expect("hs0 ok");
    let t1 = timeout(TIMEOUT, connect_handshake(&hs1, 1, &inp1, &out1, TIMEOUT))
        .await
        .expect("hs1")
        .expect("hs1 ok");
    let c0 = TokenSpeedClient::new(t0);
    let c1 = TokenSpeedClient::new(t1);
    let http = common::http_client();
    let base = format!("http://{admin_addr}");

    async fn run_prompt(client: &TokenSpeedClient, rid: &str, prompt: Vec<u32>) -> u32 {
        let mut s = client
            .submit(ts_request(rid, prompt, Some(1)))
            .await
            .expect("submit");
        let mut cached = 0u32;
        let mut tokens = 0usize;
        let mut finish = None;
        timeout(TIMEOUT, async {
            while let Some(item) = s.next().await {
                let out = item.expect("output ok");
                tokens += out.output_ids.len();
                cached = out.cached_tokens;
                if let Some(reason) = out.finish_reason {
                    finish = Some(reason);
                    break;
                }
            }
        })
        .await
        .expect("prompt timeout");
        assert_eq!(tokens, 1, "{rid}: expected 1 generated token");
        assert_eq!(
            finish.as_deref(),
            Some("length"),
            "{rid}: expected length finish"
        );
        cached
    }

    async fn find_record(
        http: &reqwest::Client,
        base: &str,
        worker: &str,
        rid: &str,
    ) -> serde_json::Value {
        let body: serde_json::Value = http
            .get(format!("{base}/admin/requests?limit=500000"))
            .send()
            .await
            .expect("requests get")
            .json()
            .await
            .expect("requests json");
        body["records"]
            .as_array()
            .expect("records array")
            .iter()
            .find(|r| r["worker"] == worker && r["request_id"] == rid)
            .cloned()
            .unwrap_or_else(|| panic!("missing record for {worker}/{rid}"))
    }

    // 1. Live cross-rank oracle: 17-token prompt warmed on rank 0 gives oracle_tokens == 16 on rank 1.
    let p_oracle: Vec<u32> = (90_001..=90_017).collect();
    assert_eq!(run_prompt(&c0, "ts-oracle-warm", p_oracle.clone()).await, 0);
    assert_eq!(run_prompt(&c1, "ts-oracle-cold", p_oracle).await, 0);
    let rec = find_record(&http, &base, &format!("zmq:{idx1}"), "ts-oracle-cold").await;
    assert_eq!(rec["cached_tokens"], 0);
    assert_eq!(rec["oracle_tokens"], 16);

    // 2. Fleet-wide POST /admin/reset clears prefix caches, while /admin/fleet & per-worker routes stay excluded.
    let p_reset: Vec<u32> = (91_001..=91_017).collect();
    assert_eq!(run_prompt(&c1, "ts-reset-cold", p_reset.clone()).await, 0);
    assert_eq!(run_prompt(&c1, "ts-reset-warm", p_reset.clone()).await, 16);
    for (method, path) in [
        ("GET", format!("/admin/cache/zmq:{idx1}")),
        ("POST", format!("/admin/reset/zmq:{idx1}")),
        ("GET", format!("/admin/load/zmq:{idx1}")),
        ("GET", format!("/admin/script/zmq:{idx1}")),
    ] {
        let req = match method {
            "POST" => http.post(format!("{base}{path}")),
            _ => http.get(format!("{base}{path}")),
        };
        assert_eq!(
            req.send().await.expect("admin req").status(),
            StatusCode::NOT_FOUND,
            "{method} {path} must answer 404"
        );
    }
    assert_eq!(
        http.post(format!("{base}/admin/truth/zmq:{idx1}"))
            .json(&serde_json::json!({ "token_ids": [1, 2] }))
            .send()
            .await
            .expect("truth worker")
            .status(),
        StatusCode::NOT_FOUND
    );
    let fleet: serde_json::Value = http
        .get(format!("{base}/admin/fleet"))
        .send()
        .await
        .expect("fleet get")
        .json()
        .await
        .expect("fleet json");
    assert!(fleet["workers"]
        .as_array()
        .expect("workers")
        .iter()
        .all(|w| w["worker"] != format!("zmq:{idx0}") && w["worker"] != format!("zmq:{idx1}")));

    assert_eq!(
        http.post(format!("{base}/admin/reset"))
            .send()
            .await
            .expect("reset all")
            .status(),
        StatusCode::OK
    );
    assert_eq!(run_prompt(&c1, "ts-reset-after", p_reset).await, 0);

    // 3. After rank 0 drains and retires, it no longer contributes to the arrival-time oracle.
    let p_retire: Vec<u32> = (92_001..=92_017).collect();
    assert_eq!(run_prompt(&c0, "ts-retire-warm", p_retire.clone()).await, 0);
    let _ = stop0_tx.send(());
    timeout(TIMEOUT, rank0)
        .await
        .expect("rank0 stop")
        .expect("rank0 join");
    assert_eq!(run_prompt(&c1, "ts-retire-cold", p_retire).await, 0);
    let rec_after = find_record(&http, &base, &format!("zmq:{idx1}"), "ts-retire-cold").await;
    assert_eq!(rec_after["cached_tokens"], 0);
    assert_eq!(rec_after["oracle_tokens"], 0);

    let _ = admin_stop_tx.send(());
    timeout(TIMEOUT, admin_task)
        .await
        .expect("admin stop")
        .expect("admin join");
    let _ = stop1_tx.send(());
    timeout(TIMEOUT, rank1)
        .await
        .expect("rank1 stop")
        .expect("rank1 join");
}
