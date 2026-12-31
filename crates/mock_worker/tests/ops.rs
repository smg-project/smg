use std::{sync::Arc, time::Duration};

use anyhow::Context as _;
use futures::future::try_join_all;
use mock_worker::{
    config::{Config, Role},
    http::serve_with_listener,
};
use reqwest::{Client, Response};
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::Mutex};
use tonic_health::pb::{health_client::HealthClient, HealthCheckRequest};

mod common;
use common::{
    get_json, http_client, start_admin, start_grpc, start_http, unnamed_listener, wait_for_status,
};

// A fleet reset in another test would also clear the old listener's cache.
static FLEET_RESET: Mutex<()> = Mutex::const_new(());

async fn admin_url() -> anyhow::Result<String> {
    let port = start_admin(Config::default()).await?;
    Ok(format!("http://127.0.0.1:{port}/admin"))
}

async fn post(http: &Client, url: String) -> anyhow::Result<Value> {
    let response = http.post(url).send().await?.error_for_status()?;
    Ok(response.json().await?)
}

async fn set_serving(http: &Client, url: &str, serving: bool) -> anyhow::Result<()> {
    http.post(url)
        .json(&json!({"serving": serving}))
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(get_json(http, url).await?["serving"], serving);
    Ok(())
}

async fn assert_health(http: &Client, base: &str, status: u16, body: &str) -> anyhow::Result<()> {
    for path in ["health", "health_generate"] {
        let answer = http.get(format!("{base}/{path}")).send().await?;
        assert_eq!(answer.status(), status, "{base}/{path}");
        assert_eq!(answer.text().await?, body, "{base}/{path}");
    }
    Ok(())
}

async fn open_stream(http: &Client, base: &str) -> reqwest::Result<Response> {
    http.post(format!("{base}/v1/messages"))
        .json(&json!({"stream": true, "max_tokens": 1}))
        .timeout(Duration::from_secs(10))
        .send()
        .await?
        .error_for_status()
}

async fn cached_tokens(http: &Client, base: &str) -> anyhow::Result<u64> {
    let answer: Value = http
        .post(format!("{base}/v1/completions"))
        .json(&json!({"prompt": "cache ".repeat(32), "max_tokens": 1}))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    answer["usage"]["cached_tokens"]
        .as_u64()
        .context("cached tokens")
}

fn assert_concurrency(report: &Value, current: u64, peak: u64) {
    assert_eq!(report["in_flight"], current, "{report}");
    assert_eq!(report["peak_in_flight"], peak, "{report}");
}

fn calls(counted: &[(&str, u64)]) -> Value {
    let methods = [
        "get_loads",
        "get_tokenizer",
        "get_model_info",
        "get_server_info",
        "health",
        "subscribe_kv_events",
        "http_health",
        "http_load",
        "http_server_info",
        "http_model_info",
    ];
    let mut calls: serde_json::Map<String, Value> =
        methods.iter().map(|m| (m.to_string(), json!(0))).collect();
    for (method, count) in counted {
        calls.insert(method.to_string(), json!(count));
    }
    Value::Object(calls)
}

async fn calls_of(http: &Client, admin: &str, worker: &str) -> anyhow::Result<Value> {
    Ok(get_json(http, &format!("{admin}/ops/{worker}")).await?["calls"].clone())
}

async fn serve_on_canned_prefill(http: &Client, admin: &str) -> anyhow::Result<String> {
    let (base, worker) = start_http(Config {
        role: Some(Role::Prefill),
        ..Config::default()
    })
    .await?;
    let ops = format!("{admin}/ops/{worker}");
    let refused = http
        .post(format!("{base}/generate"))
        .json(&json!({}))
        .send()
        .await?;
    assert_eq!(refused.status(), 400);
    assert_concurrency(&get_json(http, &ops).await?, 0, 0);
    http.post(format!("{base}/generate"))
        .json(&json!({"bootstrap_room": 1}))
        .send()
        .await?
        .error_for_status()?;
    assert_concurrency(&get_json(http, &ops).await?, 0, 1);
    Ok(worker)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eight_open_answers_leave_a_peak_of_eight_after_they_finish() -> anyhow::Result<()> {
    let (base, worker) = start_http(Config {
        realistic: true,
        ..Config::default()
    })
    .await?;
    let admin = admin_url().await?;
    let ops = format!("{admin}/ops/{worker}");
    let fault = format!("{admin}/fault/{worker}");
    let http = http_client();
    let second = http_client();
    let initial = get_json(&http, &ops).await?;
    assert_concurrency(&initial, 0, 0);
    let before = initial["requests"].as_u64().context("arrivals")?;

    post(&http, format!("{fault}/pause")).await?;
    let clients = [&http, &second].into_iter().cycle().take(8);
    let streams = try_join_all(clients.map(|client| open_stream(client, &base))).await?;
    assert_concurrency(&get_json(&http, &ops).await?, 8, 8);
    let neighbour = serve_on_canned_prefill(&http, &admin).await?;
    post(&http, format!("{fault}/fail?status=503&count=1")).await?;
    let refused = http
        .post(format!("{base}/v1/completions"))
        .json(&json!({}))
        .timeout(Duration::from_secs(10))
        .send()
        .await?;
    assert_eq!(refused.status(), 503);
    let after_refusal = get_json(&http, &ops).await?;
    assert_eq!(after_refusal["requests"], before + 9);
    assert_concurrency(&after_refusal, 8, 8);

    post(&http, format!("{fault}/resume")).await?;
    for stream in streams {
        assert!(stream.text().await?.contains("event: message_stop"));
    }
    let done = get_json(&http, &ops).await?;
    assert_concurrency(&done, 0, 8);

    let neighbour_ops = format!("{admin}/ops/{neighbour}");
    let served = get_json(&http, &neighbour_ops).await?;
    let names = post(&http, format!("{admin}/reset/{neighbour}")).await?;
    assert_eq!(names["reset"], json!([neighbour]));
    let reset = get_json(&http, &neighbour_ops).await?;
    assert_concurrency(&reset, 0, 0);
    assert_eq!(reset["requests"], served["requests"]);
    assert_eq!(get_json(&http, &ops).await?, done);
    let all = get_json(&http, &format!("{admin}/ops/all")).await?;
    let workers = all["workers"].as_array().context("workers")?;
    assert!(workers.contains(&done));
    assert!(workers.contains(&reset));

    let unknown = http.post(format!("{admin}/reset/unknown")).send().await?;
    assert_eq!(unknown.status(), 404);

    let _reset = FLEET_RESET.lock().await;
    post(&http, format!("{fault}/pause")).await?;
    let first = open_stream(&http, &base).await?;
    let names = post(&http, format!("{admin}/reset")).await?;
    let reset_workers = names["reset"].as_array().context("reset workers")?;
    for name in [&worker, &neighbour] {
        let matches = reset_workers.iter().filter(|&item| item == name).count();
        assert_eq!(matches, 1, "{name}");
    }
    assert_concurrency(&get_json(&http, &ops).await?, 1, 1);
    let next = open_stream(&second, &base).await?;
    assert_concurrency(&get_json(&http, &ops).await?, 2, 2);
    post(&http, format!("{fault}/resume")).await?;
    assert!(first.text().await?.contains("event: message_stop"));
    assert!(next.text().await?.contains("event: message_stop"));
    assert_concurrency(&get_json(&http, &ops).await?, 0, 2);

    assert_eq!(cached_tokens(&http, &base).await?, 0);
    assert!(cached_tokens(&http, &base).await? > 0);
    let names = post(&http, format!("{admin}/reset/{worker}")).await?;
    assert_eq!(names["reset"], json!([worker]));
    assert_concurrency(&get_json(&http, &ops).await?, 0, 0);
    assert_eq!(cached_tokens(&http, &base).await?, 0);
    post(&http, format!("{admin}/reset/all")).await?;
    assert_concurrency(&get_json(&http, &ops).await?, 0, 0);
    Ok(())
}

#[tokio::test]
async fn only_the_first_listener_keeps_an_early_health_override() -> anyhow::Result<()> {
    let _no_fleet_reset = FLEET_RESET.lock().await;
    // The cache route reads the first engine registered under this name.
    let listener = unnamed_listener().await?;
    let port = listener.local_addr()?.port();
    let socket = listener.into_std()?;
    let base = format!("http://127.0.0.1:{port}");
    let admin = admin_url().await?;
    let ops = format!("{admin}/ops/http:{port}");
    let cache = format!("{admin}/cache/http:{port}");
    let fault = format!("{admin}/fault/http:{port}");
    let switch = format!("{admin}/serving/{port}");
    let http = http_client();
    set_serving(&http, &switch, false).await?;
    let first = TcpListener::from_std(socket.try_clone()?)?;
    let cfg = Config {
        realistic: true,
        ..Config::default()
    };
    let hold = async {
        assert_health(&http, &base, 503, "NOT_SERVING").await?;
        assert_eq!(get_json(&http, &switch).await?["serving"], false);
        assert_eq!(cached_tokens(&http, &base).await?, 0);
        post(&http, format!("{fault}/pause")).await?;
        open_stream(&http, &base)
            .await
            .context("open the first response")
    };
    let held = tokio::select! {
        () = serve_with_listener(Arc::new(cfg), first) => anyhow::bail!("first worker stopped"),
        stream = hold => stream?,
    };
    assert_concurrency(&get_json(&http, &ops).await?, 1, 1);

    let next = TcpListener::from_std(socket)?;
    let check = async {
        let replacement = http_client();
        assert_health(&replacement, &base, 200, "OK").await?;
        assert_eq!(get_json(&http, &switch).await?["serving"], true);
        let loads = get_json(&replacement, &format!("{base}/v1/loads")).await?;
        assert_eq!(loads["loads"][0]["num_running_reqs"], 0);
        assert_concurrency(&get_json(&http, &ops).await?, 0, 0);
        let warm = get_json(&http, &cache).await?;
        let blocks = warm["blocks"].as_array().context("cached blocks")?;
        assert!(!blocks.is_empty());
        let names = post(&http, format!("{admin}/reset/http:{port}")).await?;
        assert_eq!(names["reset"], json!([format!("http:{port}")]));
        post(&http, format!("{fault}/resume")).await?;
        assert!(held.text().await?.contains("event: message_stop"));
        assert_concurrency(&get_json(&http, &ops).await?, 0, 0);
        wait_for_status(&http, &cache, |s| s["blocks"] == json!([]))
            .await
            .context("the named reset clears the previous engine's cache")?;
        anyhow::Ok(())
    };
    tokio::select! {
        () = serve_with_listener(Arc::new(Config::default()), next) => anyhow::bail!("replacement stopped"),
        result = check => result,
    }
}

#[tokio::test]
async fn serving_switches_only_the_named_http_workers_health() -> anyhow::Result<()> {
    let (base, worker) = start_http(Config::default()).await?;
    let (other, _) = start_http(Config::default()).await?;
    let port = worker.strip_prefix("http:").context("HTTP worker port")?;
    let admin = admin_url().await?;
    let switch = format!("{admin}/serving/{port}");
    let ops = format!("{admin}/ops/{worker}");
    let http = http_client();
    let before = get_json(&http, &ops).await?;
    assert_health(&http, &base, 200, "OK").await?;
    for (serving, status, body) in [(false, 503, "NOT_SERVING"), (true, 200, "OK")] {
        set_serving(&http, &switch, serving).await?;
        assert_health(&http, &base, status, body).await?;
        assert_health(&http, &other, 200, "OK").await?;
    }
    // Only the six probes of the worker's own health count.
    let mut expected = before;
    let probes = expected["calls"]["http_health"]
        .as_u64()
        .context("health probes")?;
    expected["calls"]["http_health"] = json!(probes + 6);
    assert_eq!(get_json(&http, &ops).await?, expected);
    Ok(())
}

#[tokio::test]
async fn a_grpc_worker_counts_its_pulled_calls_apart_from_its_neighbour() -> anyhow::Result<()> {
    let admin = admin_url().await?;
    let http = http_client();
    let (client, worker) = start_grpc(Config::default()).await?;
    let (neighbour, neighbour_name) = start_grpc(Config::default()).await?;
    client.get_loads(vec![]).await?;
    client.get_model_info().await?;
    client.get_model_info().await?;
    let port = worker
        .strip_prefix("grpc:")
        .context("a gRPC worker's name")?;
    let channel = tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{port}"))?
        .connect()
        .await?;
    let probe = HealthCheckRequest {
        service: String::new(),
    };
    HealthClient::new(channel).check(probe).await?;
    neighbour.get_server_info().await?;
    assert_eq!(
        calls_of(&http, &admin, &worker).await?,
        calls(&[("get_loads", 1), ("get_model_info", 2), ("health", 1)])
    );
    assert_eq!(
        calls_of(&http, &admin, &neighbour_name).await?,
        calls(&[("get_server_info", 1)])
    );
    Ok(())
}

#[tokio::test]
async fn a_refused_kv_event_subscription_still_counts() -> anyhow::Result<()> {
    let admin = admin_url().await?;
    let (client, worker) = start_grpc(Config::default()).await?;
    let refused = client
        .subscribe_kv_events(0)
        .await
        .err()
        .context("a canned worker refuses KV events")?;
    assert_eq!(refused.code(), tonic::Code::Unimplemented);
    assert_eq!(
        calls_of(&http_client(), &admin, &worker).await?,
        calls(&[("subscribe_kv_events", 1)])
    );
    Ok(())
}

#[tokio::test]
async fn an_http_worker_counts_its_health_and_load_polls() -> anyhow::Result<()> {
    let admin = admin_url().await?;
    let http = http_client();
    // The start waits for the worker with one `/health`.
    let (base, worker) = start_http(Config::default()).await?;
    http.get(format!("{base}/health")).send().await?;
    http.get(format!("{base}/v1/loads"))
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(
        calls_of(&http, &admin, &worker).await?,
        calls(&[("http_health", 2), ("http_load", 1)])
    );
    Ok(())
}

#[tokio::test]
async fn tokenizer_bundle_streams_a_valid_archive_and_counts_get_tokenizer() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#)?;
    std::fs::write(dir.path().join("chat_template.jinja"), "{{ messages }}")?;
    let admin = admin_url().await?;
    let (client, worker) = start_grpc(Config {
        tokenizer_path: "/nonexistent/tokenizer".to_string(),
        tokenizer_bundle: Some(dir.path().to_path_buf()),
        ..Config::default()
    })
    .await?;
    let bundle = client
        .get_tokenizer()
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let extracted = smg_grpc_client::tokenizer_bundle::extract_bundle_to_tempdir(&bundle)
        .map_err(anyhow::Error::msg)?;
    assert!(extracted.path().join("tokenizer.json").is_file());
    assert!(extracted.path().join("chat_template.jinja").is_file());
    assert_eq!(
        calls_of(&http_client(), &admin, &worker).await?,
        calls(&[("get_tokenizer", 1)])
    );
    Ok(())
}

#[tokio::test]
async fn tokenizer_bundle_excludes_unrelated_files_and_weights() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#)?;
    std::fs::write(dir.path().join("chat_template.jinja"), "{{ messages }}")?;
    std::fs::write(dir.path().join("custom.tiktoken"), "a 0\n")?;
    std::fs::write(dir.path().join("sp.model"), "model")?;
    std::fs::create_dir(dir.path().join("tokenizer-compat"))?;
    std::fs::write(
        dir.path()
            .join("tokenizer-compat")
            .join("chat_template.jinja"),
        "compat:{{ messages }}",
    )?;
    std::fs::write(
        dir.path().join("tokenizer-compat").join("tokenizer.json"),
        "{}",
    )?;
    std::fs::write(dir.path().join("model.safetensors"), "weights")?;
    std::fs::write(dir.path().join("README.md"), "docs")?;
    for i in 0..50 {
        std::fs::write(dir.path().join(format!("extra_{i:02}.bin")), "noise")?;
    }
    let (client, _) = start_grpc(Config {
        tokenizer_bundle: Some(dir.path().to_path_buf()),
        ..Config::default()
    })
    .await?;
    let bundle = client
        .get_tokenizer()
        .await
        .map_err(anyhow::Error::from_boxed)?;
    let extracted = smg_grpc_client::tokenizer_bundle::extract_bundle_to_tempdir(&bundle)
        .map_err(anyhow::Error::msg)?;
    for included in [
        "tokenizer.json",
        "chat_template.jinja",
        "custom.tiktoken",
        "sp.model",
        "tokenizer-compat/chat_template.jinja",
    ] {
        assert!(extracted.path().join(included).is_file(), "{included}");
    }
    for excluded in [
        "model.safetensors",
        "README.md",
        "extra_00.bin",
        "tokenizer-compat/tokenizer.json",
    ] {
        assert!(!extracted.path().join(excluded).exists(), "{excluded}");
    }

    let only_weights = tempfile::tempdir()?;
    std::fs::write(only_weights.path().join("model.safetensors"), "weights")?;
    let (empty_client, _) = start_grpc(Config {
        tokenizer_bundle: Some(only_weights.path().to_path_buf()),
        ..Config::default()
    })
    .await?;
    let err = empty_client
        .get_tokenizer()
        .await
        .err()
        .context("directory without tokenizer files must fail")?;
    assert!(err.to_string().contains("no tokenizer files"), "{err}");
    Ok(())
}
