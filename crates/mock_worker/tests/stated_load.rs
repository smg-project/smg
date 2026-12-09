//! The loads a test states through the admin API, read on the workers' wires.

use std::{sync::Arc, time::Duration};

use anyhow::Context as _;
use engine_zmq_client::{
    connect_handshake, protocol::vllm::request::EngineCoreRequest, EngineCoreClient,
};
use futures::StreamExt;
use mock_worker::{
    config::{Config, Role},
    engine::EngineParams,
    zmq,
};
use serde_json::{json, Value};
use smg_grpc_client::common_proto::KvEventBatch;
use tokio::{sync::RwLock, time::timeout};

mod common;
use common::{http_running_settles_to, start_grpc, start_http};

// Only the case that writes to `all` needs the fleet to itself.
static FLEET: RwLock<()> = RwLock::const_new(());

async fn admin(cfg: Config) -> anyhow::Result<(reqwest::Client, String)> {
    let port = common::start_admin(cfg).await?;
    Ok((
        common::http_client(),
        format!("http://127.0.0.1:{port}/admin"),
    ))
}

async fn answer(request: reqwest::RequestBuilder) -> anyhow::Result<Value> {
    Ok(request.send().await?.error_for_status()?.json().await?)
}

/// Submits `request` to a ZMQ rank and reads its answer to the terminal
/// output.
async fn to_its_end(client: &EngineCoreClient, request: EngineCoreRequest) -> anyhow::Result<()> {
    let mut stream = client.submit(request).await?;
    timeout(Duration::from_secs(10), async {
        while let Some(output) = stream.next().await {
            if output?.finished() {
                return anyhow::Ok(());
            }
        }
        anyhow::bail!("the rank sent no terminal output")
    })
    .await?
}

#[tokio::test]
async fn a_canned_http_worker_reports_its_open_answers_between_statements() -> anyhow::Result<()> {
    let _fleet = FLEET.read().await;
    let cfg = Config {
        gen_delay: Duration::from_millis(500),
        ..Config::default()
    };
    let (http, admin) = admin(cfg.clone()).await?;
    let (base, worker) = start_http(cfg).await?;
    let url = format!("{admin}/load/{worker}");
    let loads = format!("{base}/v1/loads");
    let clear = json!({"worker": worker, "stated": null});
    assert_eq!(answer(http.get(&url)).await?, clear);
    let own = answer(http.get(&loads)).await?;
    let row = &own["loads"][0];
    assert_eq!(row["num_running_reqs"], 0);
    assert_eq!(row["max_total_num_tokens"], 1_000_000);
    assert!(row.get("num_resident_tokens").is_none());
    assert!(row.get("active_token_usage").is_none());
    assert!(row.get("values").is_none());

    let full = json!({
        "num_running_reqs": 7, "num_waiting_reqs": 3, "num_resident_tokens": 99,
        "token_usage": 0.875, "active_token_usage": 0.75,
        "values": [{"name": "age", "value": 6.5, "unit": "ms", "age_ms": 42}]
    });
    let stated = json!({"worker": worker, "stated": full});
    assert_eq!(answer(http.post(&url).json(&full)).await?, stated);
    assert_eq!(answer(http.get(&url)).await?, stated);
    let full_row = &answer(http.get(&loads)).await?["loads"][0];
    for (key, value) in full.as_object().unwrap() {
        assert_eq!(&full_row[key], value, "{key}");
    }
    assert_eq!(full_row["num_total_reqs"], 10);
    assert_eq!(full_row["utilization"], full["token_usage"]);

    // A gateway reads the row's counts in 32 bits: a stated total past them
    // is held to them, or the gateway would drop the whole poll.
    let most = json!({"num_running_reqs": i32::MAX, "num_waiting_reqs": 1});
    answer(http.post(&url).json(&most)).await?;
    let most_row = &answer(http.get(&loads)).await?["loads"][0];
    for key in ["num_running_reqs", "num_waiting_reqs", "num_total_reqs"] {
        serde_json::from_value::<i32>(most_row[key].clone()).context(key)?;
    }
    assert_eq!(most_row["num_total_reqs"], i32::MAX);

    answer(http.post(&url).json(&json!({"num_waiting_reqs": 4}))).await?;
    let request = http
        .post(format!("{base}/v1/completions"))
        .json(&json!({"prompt": "one open answer", "max_tokens": 1}));
    let (_, busy) = tokio::try_join!(answer(request), http_running_settles_to(&http, &base, 1))?;
    assert_eq!(busy["num_total_reqs"], 5);
    assert_eq!(busy["num_waiting_reqs"], 4);
    assert_eq!(busy["token_usage"], 0.0);
    assert!(busy.get("values").is_none());
    assert!(busy.get("num_resident_tokens").is_none());
    assert_eq!(answer(http.delete(&url)).await?, clear);
    assert_eq!(answer(http.get(&url)).await?, clear);
    assert_eq!(answer(http.get(&loads)).await?, own);
    Ok(())
}

#[tokio::test]
async fn a_realistic_http_workers_stated_load_survives_the_load_hooks() -> anyhow::Result<()> {
    let _fleet = FLEET.read().await;
    let cfg = Config {
        realistic: true,
        engine: EngineParams {
            kv_capacity_tokens: 12_288,
            ..Default::default()
        },
        ..Config::default()
    };
    let (http, admin) = admin(cfg.clone()).await?;
    let (base, worker) = start_http(cfg).await?;
    let url = format!("{admin}/load/{worker}");
    let fault = format!("{admin}/fault/{worker}");
    let loads = format!("{base}/v1/loads");
    let own = answer(http.get(&loads)).await?;
    assert_eq!(own["loads"][0]["max_total_num_tokens"], 12_288);

    answer(http.post(&url).json(&json!({"num_running_reqs": 21}))).await?;
    answer(http.post(format!("{fault}/load-lag?ms=60000"))).await?;
    answer(http.post(format!("{fault}/load-freeze?on=true"))).await?;
    let replacement = json!({"num_waiting_reqs": 5, "num_used_tokens": 77});
    answer(http.post(&url).json(&replacement)).await?;
    let row = &answer(http.get(&loads)).await?["loads"][0];
    assert_eq!(row["num_running_reqs"], 0);
    assert_eq!(row["num_waiting_reqs"], 5);
    assert_eq!(row["num_used_tokens"], 77);
    assert_eq!(row["max_total_num_tokens"], 12_288);
    let fleet = answer(http.get(format!("{admin}/fleet"))).await?;
    let truth = fleet["workers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["worker"] == worker)
        .context("the engine's fleet row")?;
    assert_eq!(truth["num_waiting_reqs"], 0);

    answer(http.post(format!("{fault}/load-fail?status=503"))).await?;
    let refused = http.get(&loads).send().await?;
    assert_eq!(refused.status(), 503);
    assert_eq!(refused.json::<Value>().await?["error"]["type"], "fault");
    answer(http.post(format!("{fault}/load-fail?status=0"))).await?;
    assert_eq!(answer(http.get(&loads)).await?["loads"][0], *row);
    answer(http.delete(&url)).await?;
    assert_eq!(answer(http.get(&loads)).await?, own);
    Ok(())
}

/// Wait for a batch of the requested kind on the live subscription.
async fn batch_where(
    stream: &mut tonic::Streaming<KvEventBatch>,
    wanted: impl Fn(&KvEventBatch) -> bool,
) -> anyhow::Result<KvEventBatch> {
    timeout(Duration::from_secs(10), async {
        while let Some(batch) = stream.message().await? {
            if wanted(&batch) {
                return Ok(batch);
            }
        }
        anyhow::bail!("the subscription ended before the batch")
    })
    .await?
}

#[tokio::test]
async fn each_grpc_rank_states_its_load_on_the_poll_and_the_open_stream() -> anyhow::Result<()> {
    let _fleet = FLEET.read().await;
    let cfg = Config {
        realistic: true,
        grpc_dp_size: 2,
        role: Some(Role::Encode),
        ..Config::default()
    };
    let (http, admin) = admin(cfg.clone()).await?;
    let (grpc, worker) = start_grpc(cfg).await?;
    let url = format!("{admin}/load/{worker}");
    let mut events = grpc.subscribe_kv_events_with_load_records(0).await?;
    let idle = batch_where(&mut events, |_| true)
        .await?
        .load
        .context("first record")?;
    assert!(idle.load_only);
    assert_eq!(idle.running_requests, 0);

    answer(http.post(&url).json(&json!({"num_running_reqs": 9}))).await?;
    let polled = grpc.get_loads(vec![]).await?;
    assert_eq!(polled.loads.len(), 2);
    assert!(polled.loads.iter().all(|row| row.num_running_reqs == 9));

    let body = json!({
        "num_waiting_reqs": 6, "num_waiting_uncached_tokens": 35,
        "num_used_tokens": 97, "max_total_num_tokens": 1024, "max_running_requests": 8,
        "token_usage": 0.75, "active_token_usage": 0.25,
        "values": [{"name": "queue_age", "value": 1.5, "unit": "ms", "age_ms": 13}],
        "ranks": [{"num_running_reqs": 3, "num_resident_tokens": 93},
                  {"num_running_reqs": 5, "num_used_tokens": 17, "values": []}]
    });
    assert_eq!(
        answer(http.post(&url).json(&body)).await?,
        json!({"worker": worker, "stated": body})
    );
    let polled = grpc.get_loads(vec![]).await?;
    assert_eq!(polled.dp_rank_count, 2);
    let rows = &polled.loads;
    assert_eq!(
        (
            rows[0].dp_rank,
            rows[0].num_running_reqs,
            rows[0].num_total_reqs
        ),
        (0, 3, 9)
    );
    assert_eq!(
        (
            rows[1].dp_rank,
            rows[1].num_running_reqs,
            rows[1].num_total_reqs
        ),
        (1, 5, 11)
    );
    assert_eq!((rows[0].num_used_tokens, rows[1].num_used_tokens), (97, 17));
    assert_eq!(
        (rows[0].num_resident_tokens, rows[1].num_resident_tokens),
        (Some(93), Some(0))
    );
    assert_eq!(rows[0].values.len(), 1);
    let value = &rows[0].values[0];
    assert_eq!(
        (
            value.name.as_str(),
            value.value,
            value.unit.as_str(),
            value.age_ms
        ),
        ("queue_age", 1.5, "ms", Some(13))
    );
    assert!(rows[1].values.is_empty());
    for row in rows {
        assert_eq!(row.token_usage, 0.75);
        assert_eq!(row.active_token_usage, Some(0.25));
    }
    // Each reset puts an event on the subscription opened before either POST.
    for row in rows {
        let rank = row.dp_rank;
        answer(http.post(format!("{admin}/reset/{worker}:r{rank}"))).await?;
        let batch = batch_where(&mut events, |b| {
            b.dp_rank == Some(rank) && !b.events.is_empty()
        })
        .await?;
        let record = batch.load.context("the event carries its rank's record")?;
        assert!(!record.load_only);
        assert_eq!(
            record.running_requests,
            u32::try_from(row.num_running_reqs)?
        );
        assert_eq!(record.waiting_requests, 6);
        assert_eq!(record.waiting_uncached_tokens, Some(35));
        assert_eq!(record.max_running_requests, 8);
        assert_eq!(record.token_usage, 0.75);
        assert_eq!(record.num_used_tokens, Some(row.num_used_tokens));
        assert_eq!(record.max_total_num_tokens, Some(1024));
        assert_eq!(record.active_token_usage, row.active_token_usage);
        assert_eq!(
            record.num_resident_tokens,
            row.num_resident_tokens.map(|n| n as u64)
        );
        assert_eq!(record.values, row.values);
    }

    answer(http.post(format!("{admin}/fault/{worker}:r1/load-mute?on=true"))).await?;
    answer(http.post(format!("{admin}/reset/{worker}:r1"))).await?;
    let muted = batch_where(&mut events, |b| {
        b.dp_rank == Some(1) && !b.events.is_empty()
    })
    .await?;
    assert!(muted.load.is_none());
    assert_eq!(grpc.get_loads(vec![]).await?.loads[1].num_running_reqs, 5);

    let mut records = grpc.subscribe_load_records().await?;
    let first = batch_where(&mut records, |b| b.dp_rank == Some(0)).await?;
    let full = first.load.context("rank 0's load-only record")?;
    assert!(full.load_only);
    assert_eq!(full.values, rows[0].values);
    assert_eq!(full.running_requests, 3);
    answer(http.delete(&url)).await?;
    let cleared = batch_where(&mut records, |b| {
        b.dp_rank == Some(0) && b.load.as_ref().is_some_and(|r| r.running_requests == 0)
    })
    .await?
    .load
    .context("rank 0's own load")?;
    assert_eq!(cleared.num_resident_tokens, Some(0));
    assert_eq!(cleared.active_token_usage, None);
    assert!(cleared.values.is_empty());
    Ok(())
}

#[tokio::test]
async fn all_replaces_and_clears_every_workers_statement() -> anyhow::Result<()> {
    let _fleet = FLEET.write().await;
    let (http, admin) = admin(Config::default()).await?;
    let (base, a) = start_http(Config {
        role: Some(Role::Prefill),
        ..Config::default()
    })
    .await?;
    let (grpc, b) = start_grpc(Config {
        role: Some(Role::Decode),
        ..Config::default()
    })
    .await?;
    let url = format!("{admin}/load/all");
    let body = json!({"num_waiting_uncached_tokens": 22});
    let set = answer(http.post(&url).json(&body)).await?;
    let workers = set["workers"].as_array().context("workers")?;
    for worker in [&a, &b] {
        assert!(workers.contains(&json!({"worker": worker, "stated": body})));
    }
    assert!(workers.iter().all(|row| row["stated"] == body));
    assert_eq!(answer(http.get(&url)).await?, set);
    let loads = format!("{base}/v1/loads");
    assert_eq!(
        answer(http.get(&loads)).await?["loads"][0]["num_waiting_uncached_tokens"],
        22
    );
    assert_eq!(
        grpc.get_loads(vec![]).await?.loads[0].num_waiting_uncached_tokens,
        22
    );
    let one = json!({"num_running_reqs": i32::MAX, "num_waiting_reqs": 1});
    answer(http.post(format!("{admin}/load/{b}")).json(&one)).await?;
    let row = &grpc.get_loads(vec![]).await?.loads[0];
    assert_eq!(row.num_total_reqs, i32::MAX);
    assert_eq!(row.num_waiting_uncached_tokens, 0);
    assert_eq!(
        answer(http.get(format!("{admin}/load/{a}"))).await?["stated"],
        body
    );
    let cleared = answer(http.delete(&url)).await?;
    let clear_rows = cleared["workers"].as_array().context("cleared workers")?;
    assert_eq!(clear_rows.len(), workers.len());
    assert!(clear_rows
        .iter()
        .all(|row| row.get("stated") == Some(&Value::Null)));
    assert_eq!(answer(http.get(&url)).await?, cleared);
    assert_eq!(
        answer(http.get(&loads)).await?["loads"][0]["num_waiting_uncached_tokens"],
        0
    );
    assert_eq!(
        grpc.get_loads(vec![]).await?.loads[0].num_waiting_uncached_tokens,
        0
    );
    Ok(())
}

#[tokio::test]
async fn a_bad_statement_names_the_field_and_keeps_the_previous_load() -> anyhow::Result<()> {
    let _fleet = FLEET.read().await;
    let (http, admin) = admin(Config::default()).await?;
    let (base, worker) = start_http(Config::default()).await?;
    let url = format!("{admin}/load/{worker}");
    let good = json!({"num_running_reqs": 7});
    let before = answer(http.post(&url).json(&good)).await?;
    for (bad, key) in [
        (json!({"unknown_load": 0}), "unknown_load"),
        (json!({"token_usage": "0.5"}), "token_usage"),
        (json!({"num_running_reqs": null}), "num_running_reqs"),
        (json!({"num_running_reqs": -1}), "num_running_reqs"),
        (json!({"num_resident_tokens": -1}), "num_resident_tokens"),
        (
            json!({"ranks": [{"num_waiting_reqs": -3}]}),
            "num_waiting_reqs",
        ),
        (
            json!({"num_waiting_reqs": 2147483648_i64}),
            "num_waiting_reqs",
        ),
        (json!({"values": {}}), "values"),
        (json!({"values": [{"name": 1, "value": 0}]}), "name"),
        (
            json!({"values": [{"name": "q", "value": 0, "age_ms": -1}]}),
            "age_ms",
        ),
        (
            json!({"values": [{"name": "q", "value": 0, "typo": 0}]}),
            "typo",
        ),
        (json!({"ranks": [{}, {}]}), "ranks"),
        (
            json!({"ranks": [{"num_used_tokens": false}]}),
            "num_used_tokens",
        ),
    ] {
        let refused = http.post(&url).json(&bad).send().await?;
        assert_eq!(refused.status(), 400, "{bad}");
        let message = refused.text().await?;
        assert!(message.contains(key), "{bad}: {message}");
    }
    assert_eq!(answer(http.get(&url)).await?, before);
    assert_eq!(
        answer(http.get(format!("{base}/v1/loads"))).await?["loads"][0]["num_running_reqs"],
        7
    );
    let missing = format!("{admin}/load/no-such-worker");
    for request in [
        http.post(&missing).json(&good),
        http.get(&missing),
        http.delete(&missing),
    ] {
        assert_eq!(request.send().await?.status(), 404);
    }
    Ok(())
}

/// A ZMQ rank states its load on its request outputs alone. A canned rank
/// sends no stats of its own until a test states its load; a realistic rank
/// sends its engine's, with the stated fields laid over them. Cleared, the
/// rank goes on reporting, its own counts now: a gateway keeps a rank's last
/// stats, and the stated ones must not stay. The gateway's client zeroes a
/// rank's counts once nothing of its own is in flight there, so the counts
/// are read while one scripted request is still held on the rank.
#[tokio::test]
async fn a_zmq_rank_states_its_stats_on_request_outputs() -> anyhow::Result<()> {
    let _fleet = FLEET.read().await;
    let (http, admin) = admin(Config::default()).await?;
    for (rank, realistic) in [(7, false), (8, true)] {
        let (_dir, handshake, input, output) = common::ipc_endpoints()?;
        let cfg = Config {
            realistic,
            ..Config::default()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the rank serves until the test drops its handles"
        )]
        let _rank = tokio::spawn(zmq::serve(Arc::new(cfg), handshake.clone(), rank));
        let transport =
            connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10)).await?;
        let client = EngineCoreClient::new(transport);
        let request = |id: &str| EngineCoreRequest {
            request_id: format!("{id}-{rank}"),
            data_parallel_rank: Some(rank),
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..Default::default()
        };
        to_its_end(&client, request("own")).await?;
        let own = client.engine_load(rank);
        assert_eq!(own.is_some(), realistic, "rank {rank}: its own stats");

        let stated = json!({"num_running_reqs": 7, "num_waiting_reqs": 19, "token_usage": 0.875});
        answer(http.post(format!("{admin}/load/zmq:{rank}")).json(&stated)).await?;
        // The first scripted answer holds its request open on the rank, and
        // the second answers the next request at once.
        let script = json!([{"output_ids": [23], "stall_ms": 60_000}, {"output_ids": [24]}]);
        answer(
            http.post(format!("{admin}/script/zmq:{rank}"))
                .json(&script),
        )
        .await?;
        let _held = client.submit(request("held")).await?;
        to_its_end(&client, request("stated")).await?;
        let stats = client
            .engine_load(rank)
            .context("the rank's scheduler stats")?;
        assert_eq!(
            (stats.num_running, stats.num_waiting, stats.kv_cache_usage),
            (7, 19, 0.875),
            "rank {rank}: the stated fields"
        );

        answer(http.delete(format!("{admin}/load/zmq:{rank}"))).await?;
        to_its_end(&client, request("cleared")).await?;
        let own = client
            .engine_load(rank)
            .context("the rank's own stats behind the clear")?;
        assert_eq!(own.num_waiting, 0, "rank {rank}: its own queue");
        assert!(
            own.kv_cache_usage < 0.875,
            "rank {rank}: its own usage, not the stated one"
        );
        if !realistic {
            assert_eq!(own.kv_cache_usage, 0.0, "a canned rank holds nothing");
            assert_eq!(own.num_running, 2, "the held request and this one");
        }
    }
    Ok(())
}

/// A rank that sends in steps (`--zmq-step-ms`) states what stands as each
/// step goes out. An answer's outputs are queued ahead of their steps and
/// its forwarder ends there, so a canned rank counts the request through
/// the step with its last output. Each load is stated ahead of a request of
/// its own and read behind that request's end, so that no timing turns the
/// case: the rank's unit cases take the steps one by one, with a load
/// stated between two of them. One scripted request is held open on the
/// rank, as the gateway's client zeroes a rank's counts once nothing of its
/// own is in flight there.
#[tokio::test]
async fn a_stepped_zmq_rank_counts_a_request_through_its_last_step() -> anyhow::Result<()> {
    let _fleet = FLEET.read().await;
    let (http, admin) = admin(Config::default()).await?;
    let rank = 9;
    let (_dir, handshake, input, output) = common::ipc_endpoints()?;
    let cfg = Config {
        zmq_step_ms: 20,
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the rank serves until the test drops its handles"
    )]
    let _rank = tokio::spawn(zmq::serve(Arc::new(cfg), handshake.clone(), rank));
    let transport =
        connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10)).await?;
    let client = EngineCoreClient::new(transport);
    let request = |id: &str| EngineCoreRequest {
        request_id: id.to_string(),
        data_parallel_rank: Some(rank),
        prompt_token_ids: Some(vec![1, 2, 3]),
        ..Default::default()
    };
    // The first scripted answer holds its request open on the rank. The
    // other two are three outputs each, all queued ahead of their steps.
    let script = json!([
        {"output_ids": [20], "stall_ms": 60_000},
        {"output_ids": [21, 22, 23]},
        {"output_ids": [24, 25, 26]},
    ]);
    answer(
        http.post(format!("{admin}/script/zmq:{rank}"))
            .json(&script),
    )
    .await?;
    let _held = client.submit(request("held")).await?;
    for (id, usage) in [("first", 0.25), ("second", 0.5)] {
        let stated = json!({"token_usage": usage});
        answer(http.post(format!("{admin}/load/zmq:{rank}")).json(&stated)).await?;
        to_its_end(&client, request(id)).await?;
        let stats = client
            .engine_load(rank)
            .context("the stats of the last step")?;
        assert_eq!(
            (stats.num_running, stats.kv_cache_usage),
            (2, usage),
            "{id}: the held request and this one, and the load stated ahead of it"
        );
    }
    Ok(())
}
