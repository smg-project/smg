use std::time::Duration;

use serde_json::json;

use super::*;
use crate::bed::{
    controller::Controller,
    tests::{bed_of, timed_out_behind_an_answer, writing},
    topology::WorkerPlace,
};

/// The gateway's worker list, in the shape the gateway answers it.
fn worker_list() -> Value {
    json!({
        "workers": [
            {
                "id": "a", "url": "http://127.0.0.1:7001", "is_healthy": true, "load": 0,
                "engine_load": { "dp_rank_count": 2, "loads": [
                    { "dp_rank": 0, "num_running_reqs": 1, "num_waiting_reqs": 3 },
                    { "dp_rank": 1, "num_running_reqs": 2, "num_waiting_reqs": 4 },
                ] },
            },
            { "id": "b", "url": "http://127.0.0.1:7002", "is_healthy": false, "load": 0 },
        ],
        "total": 2,
        "stats": { "prefill_count": 0, "decode_count": 0, "regular_count": 2 },
    })
}

#[test]
fn a_gateways_list_is_ready_when_it_names_every_worker_of_the_bed_as_healthy() {
    let list = worker_list().to_string();
    let urls =
        |urls: &[&str]| -> Vec<String> { urls.iter().map(|url| (*url).to_string()).collect() };
    assert!(all_healthy(&list, &urls(&["http://127.0.0.1:7001"])));
    // A worker the list names as not healthy.
    assert!(!all_healthy(
        &list,
        &urls(&["http://127.0.0.1:7001", "http://127.0.0.1:7002"])
    ));
    // A worker the list does not name: the list of another bed's gateway,
    // which answers on a port this bed's gateway could not bind.
    assert!(!all_healthy(&list, &urls(&["http://127.0.0.1:7003"])));
    assert!(!all_healthy("{}", &urls(&["http://127.0.0.1:7001"])));
    assert!(!all_healthy("not JSON", &urls(&["http://127.0.0.1:7001"])));
}

#[test]
fn a_workers_load_is_the_sum_over_the_ranks_of_its_last_report() {
    let list = worker_list();
    assert_eq!(
        load_of(&list, "http://127.0.0.1:7001"),
        Some(Load {
            running: 3,
            waiting: 7
        })
    );
    // A worker the gateway has read no report of, and a worker it does not list.
    assert_eq!(load_of(&list, "http://127.0.0.1:7002"), None);
    assert_eq!(load_of(&list, "http://127.0.0.1:7003"), None);
}

#[test]
fn a_grpc_workers_load_is_read_from_its_push_alone() {
    let read = |mode: &str, version: &str| {
        let list = json!({ "workers": [{
            "url": "http://127.0.0.1:7001", "connection_mode": mode,
            "engine_load": { "version": version, "loads": [{ "num_waiting_reqs": 5 }] },
        }] });
        load_of(&list, "http://127.0.0.1:7001").map(|load| load.waiting)
    };
    // (the worker's wire, the version of its last report, the read)
    let cases = [
        ("grpc", "pushed", Some(5)),
        ("grpc", "mock", None),
        ("http", "mock", Some(5)),
        ("http", "pushed", Some(5)),
    ];
    for (mode, version, want) in cases {
        assert_eq!(
            read(mode, version),
            want,
            "{mode} worker, `{version}` report"
        );
    }
}

#[test]
fn a_gateways_command_holds_one_attempt_where_its_cell_leaves_requests_to_it_open() {
    let bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    // The words of the gateway's command behind the harness's fixed ones,
    // for a cell of these steps ahead of a read send, and of these words.
    let words = |steps: &str, args: &str| -> Vec<String> {
        let text = format!(
            "
shows: A cell.
gateway: {{ args: [{args}] }}
workers: [{{ name: only }}]
script: [{steps}{{ send: {{ as: read }} }}]
expect: [{{ answers: {{ of: read, status: 200 }} }}]
"
        );
        let cell = cell::parse(&text).unwrap();
        let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
        let words: Vec<String> = command
            .as_std()
            .get_args()
            .map(|word| word.to_string_lossy().into_owned())
            .collect();
        let fixed = words.iter().position(|word| word == LOAD_READ_MS).unwrap();
        words[fixed + 1..].to_vec()
    };
    let workers = &["--worker-urls", "http://127.0.0.1:7001"][..];
    let log = &["--log-level", "debug"][..];
    // An open send to the gateway: the limit stands ahead of the workers'
    // addresses and of the cell's own words.
    assert_eq!(
        words("{ send: { as: held, open: true } }, ", "--log-level, debug"),
        [&["--retry-max-retries", "1"][..], workers, log].concat()
    );
    // A cell that reads every answer keeps the limit it names, and one
    // whose open requests go to a worker itself is given none.
    assert_eq!(
        words("", "--retry-max-retries, \"3\""),
        [workers, &["--retry-max-retries", "3"][..]].concat()
    );
    assert_eq!(
        words(
            "{ send: { as: held, to: only, open: true } }, ",
            "--log-level, debug"
        ),
        [workers, log].concat()
    );
}

#[test]
fn a_gateway_under_the_controller_dials_it_and_is_given_no_worker() {
    let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    bed.controller = Some(Controller {
        name: "lead".to_string(),
        address: "127.0.0.1:7200".to_string(),
        metrics: "http://127.0.0.1:7203/metrics".to_string(),
    });
    let text = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: read } }]
expect: [{ answers: { of: read, status: 200 } }]
";
    let cell = cell::parse(text).unwrap();
    let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
    let words: Vec<String> = command
        .as_std()
        .get_args()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    let address = words
        .iter()
        .position(|word| word == "--grand-central-address");
    assert_eq!(words[address.unwrap() + 1], "127.0.0.1:7200");
    for absent in ["--worker-urls", "--load-monitor-interval-ms"] {
        assert!(!words.iter().any(|word| word == absent), "{absent}");
    }
}

#[test]
fn a_gateway_is_reached_by_its_name_and_the_first_one_where_none_is_named() {
    let mut bed = bed_of(&[]);
    let gateway = |name: &str, port: u16| Gateway {
        name: name.to_string(),
        url: format!("http://127.0.0.1:{port}"),
        metrics: format!("http://127.0.0.1:{}/metrics", port + 1),
    };
    bed.gateways = vec![gateway("g1", 7000), gateway("g2", 7002)];
    assert_eq!(bed.gateway(None).unwrap(), "http://127.0.0.1:7000");
    assert_eq!(bed.gateway(Some("g1")).unwrap(), "http://127.0.0.1:7000");
    assert_eq!(bed.gateway(Some("g2")).unwrap(), "http://127.0.0.1:7002");
    let page = "http://127.0.0.1:7001/metrics";
    assert_eq!(bed.metrics_page(None).unwrap(), page);
    assert_eq!(
        bed.metrics_page(Some("g2")).unwrap(),
        "http://127.0.0.1:7003/metrics"
    );
    assert_eq!(bed.gateway_names(), ["g1", "g2"]);
    assert_eq!(bed.controller_name(), None);
    bed.controller = Some(Controller {
        name: "lead".to_string(),
        address: "127.0.0.1:7200".to_string(),
        metrics: "http://127.0.0.1:7203/metrics".to_string(),
    });
    assert_eq!(bed.controller_name(), Some("lead"));
    assert_eq!(
        bed.metrics_page(Some("lead")).unwrap(),
        "http://127.0.0.1:7203/metrics"
    );
    // A name that no gateway carries, and a bed with no gateway.
    let gone = bed.metrics_page(Some("g3")).unwrap_err().to_string();
    assert_eq!(gone, "the bed has no gateway `g3`");
    bed.gateways.clear();
    let none = bed.gateway(None).unwrap_err().to_string();
    assert_eq!(none, "the bed has no gateway");
}

#[test]
fn a_gateways_command_names_no_worker_that_starts_later() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: c, joins: later }").unwrap(),
        ports: (7003, 7004),
        bootstrap_port: None,
    }];
    let cell = cell::parse(
        "
shows: A cell.
workers: [{ name: a }]
script: [{ send: { as: read } }]
expect: [{ answers: { of: read, status: 200 } }]
",
    )
    .unwrap();
    let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
    let words: Vec<_> = command.as_std().get_args().collect();
    let urls = words.iter().position(|word| *word == "--worker-urls");
    assert_eq!(words[urls.unwrap() + 1..], ["http://127.0.0.1:7001"]);
}

/// It loads a gRPC worker's tokenizer after it lists the worker healthy.
#[tokio::test]
async fn a_gateway_of_grpc_workers_is_not_up_before_it_answers_ready() {
    let urls = ["grpc://127.0.0.1:7001".to_string()];
    let list = json!({ "workers": [{ "url": urls[0], "is_healthy": true }] }).to_string();
    let listed = format!(
        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{list}",
        list.len()
    );
    let busy = "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
    let mut bed = bed_of(&[]);
    let client = http::client().unwrap();
    // A gateway for each wait: only the first answer of one is the list.
    let refused = timed_out_behind_an_answer("/workers not ready", async |deadline| {
        let listed = listed.clone();
        let gateway = writing(move |number| match number {
            0 => listed.clone(),
            _ => busy.to_string(),
        });
        bed.until_serves(&client, &gateway, &urls, true, None, deadline)
            .await
    })
    .await;
    assert!(refused.contains("/readiness not ready"), "{refused}");
}

/// With debug logging on, a gateway is not up until its log records the hash
/// ring fill for every model's full worker count.
#[tokio::test]
async fn a_gateway_with_debug_logging_waits_for_its_hash_rings_to_fill() {
    let urls = [
        "http://127.0.0.1:7001".to_string(),
        "http://127.0.0.1:7002".to_string(),
    ];
    let list = json!({ "workers": [
        { "url": urls[0], "is_healthy": true, "model_id": "mock-model", "models": [{ "id": "mock-model" }] },
        { "url": urls[1], "is_healthy": true, "model_id": "mock-model", "models": [{ "id": "mock-model" }] },
    ] })
    .to_string();
    let gateway = writing(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{list}",
            list.len()
        )
    });
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("gateway.log");
    std::fs::write(
        &log,
        "2026-12-16 00:00:00 DEBUG smg::policies::kept_rings: Filled the hash ring model_id=\"mock-model\" workers=1 elapsed=1ms\n\
         2026-12-16 00:00:00 DEBUG smg::policies::kept_rings: Filled the hash ring model_id=\"mock-model\" workers=20 elapsed=1ms\n",
    )
    .unwrap();
    let mut bed = bed_of(&[]);
    let client = http::client().unwrap();
    let deadline = Instant::now() + Duration::from_millis(200);
    let waited = bed
        .until_serves(&client, &gateway, &urls, false, Some(&log), deadline)
        .await;
    let refused = format!("{:#}", waited.unwrap_err());
    assert!(
        refused.contains("Filled the hash ring model_id=\"mock-model\" workers=2 "),
        "{refused}"
    );
    // Logging only `unknown` does not satisfy the named model's ring.
    std::fs::write(
        &log,
        "2026-12-16 00:00:00 DEBUG smg::policies::kept_rings: Filled the hash ring model_id=\"unknown\" workers=2 elapsed=1ms\n",
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_millis(120);
    let waited = bed
        .until_serves(&client, &gateway, &urls, false, Some(&log), deadline)
        .await;
    let refused = format!("{:#}", waited.unwrap_err());
    assert!(
        refused.contains("Filled the hash ring model_id=\"mock-model\" workers=2 "),
        "{refused}"
    );
    // Both rings filled satisfies the wait.
    std::fs::write(
        &log,
        "2026-12-16 00:00:00 DEBUG smg::policies::kept_rings: Filled the hash ring model_id=\"mock-model\" workers=2 elapsed=1ms\n\
         2026-12-16 00:00:00 DEBUG smg::policies::kept_rings: Filled the hash ring model_id=\"unknown\" workers=2 elapsed=1ms\n",
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_millis(200);
    bed.until_serves(&client, &gateway, &urls, false, Some(&log), deadline)
        .await
        .unwrap();
}

#[test]
fn debug_ring_logs_reads_log_level_and_skips_json() {
    let args = |words: &[&str]| -> Vec<String> { words.iter().map(|s| (*s).to_string()).collect() };
    assert!(debug_ring_logs(&args(&["--log-level", "debug"])));
    assert!(debug_ring_logs(&args(&["--log-level=debug"])));
    assert!(!debug_ring_logs(&args(&[])));
    assert!(!debug_ring_logs(&args(&["--log-level", "info"])));
    assert!(!debug_ring_logs(&args(&[
        "--log-level",
        "debug",
        "--log-json"
    ])));
    assert!(!debug_ring_logs(&args(&[
        "--log-json",
        "--log-level=debug"
    ])));
}

#[test]
fn ring_targets_counts_each_model_and_the_modelless_ring() {
    let list = json!({ "workers": [
        { "url": "http://127.0.0.1:7001", "models": [{ "id": "m1" }, { "id": "m1" }] },
        { "url": "http://127.0.0.1:7002", "model_id": "m1" },
        { "url": "http://127.0.0.1:7003", "models": [] },
        { "url": "http://127.0.0.1:7999", "model_id": "other" },
    ] })
    .to_string();
    let urls = [
        "http://127.0.0.1:7001".to_string(),
        "http://127.0.0.1:7002".to_string(),
        "http://127.0.0.1:7003".to_string(),
    ];
    assert_eq!(
        ring_targets(&list, &urls),
        vec![("m1".to_string(), 3), ("unknown".to_string(), 3)]
    );
}

#[test]
fn a_gateway_with_debug_logging_drops_ambient_log_env_overrides() {
    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let make = |args: &str| {
        let cell = cell::parse(&format!(
            "
shows: A cell.
gateway: {{ args: [{args}] }}
workers: [{{ name: a }}]
script: [{{ send: {{ as: read }} }}]
expect: [{{ answers: {{ of: read, status: 200 }} }}]
"
        ))
        .unwrap();
        let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
        command
            .as_std()
            .get_envs()
            .filter(|(_, value)| value.is_none())
            .map(|(key, _)| key.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
    };
    let removed = make("--log-level, debug");
    for name in LOG_OVERRIDES {
        assert!(
            removed.iter().any(|key| key == name),
            "{name} in {removed:?}"
        );
    }
    assert!(make("").is_empty());
}

/// A gRPC worker's model info may name no tokenizer, so the gateway of a
/// cell with one is handed the harness's, among the harness's own words.
#[test]
fn a_gateway_of_grpc_workers_is_handed_the_harness_tokenizer() {
    let bed = bed_of(&[("a", "grpc://127.0.0.1:7001")]);
    let cell = cell::parse(
        "
shows: A cell.
workers: [{ name: a, wire: grpc }]
script: [{ send: { as: read } }]
expect: [{ answers: { of: read, status: 200 } }]
",
    )
    .unwrap();
    let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
    let words: Vec<_> = command.as_std().get_args().collect();
    let urls = words
        .iter()
        .position(|word| *word == "--worker-urls")
        .unwrap();
    assert_eq!(words[urls - 2..urls], ["--tokenizer-path", TOKENIZER]);
}

/// Every `--flag` `Bed::launch` sets, standalone or under a controller, is
/// refused when a cell repeats it in `gateway.args`.
#[test]
fn every_flag_the_bed_sets_for_the_gateway_is_refused_in_a_cell() {
    let base = "
shows: A cell.
workers: [{ name: a }]
script: [{ send: { as: read } }]
expect: [{ answers: { of: read, status: 200 } }]
";
    for (controller, header) in [
        (None, ""),
        (
            Some(Controller {
                name: "lead".to_string(),
                address: "127.0.0.1:7200".to_string(),
                metrics: "http://127.0.0.1:7203/metrics".to_string(),
            }),
            "controller: { replicas: [lead] }\n",
        ),
    ] {
        let yaml = format!("{header}{base}");
        let cell = cell::parse(&yaml).unwrap();
        let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
        bed.controller = controller;
        let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
        let flags: Vec<String> = command
            .as_std()
            .get_args()
            .filter_map(|word| word.to_str())
            .filter(|word| word.starts_with("--"))
            .map(str::to_string)
            .collect();
        assert!(!flags.is_empty());
        for flag in flags {
            let text = format!("gateway: {{ args: [{flag}] }}\n{yaml}");
            let refused = format!("{:#}", cell::parse(&text).expect_err(&flag));
            assert!(refused.contains(&flag), "{flag}: {refused}");
        }
    }
}

#[test]
fn a_pair_gateway_launches_in_pd_disaggregation_mode_with_role_urls_and_bootstrap_ports() {
    let mut bed = bed_of(&[
        ("p1", "http://127.0.0.1:7001"),
        ("p2", "http://127.0.0.1:7004"),
        ("d1", "http://127.0.0.1:7007"),
    ]);
    bed.workers[0].place.spec.role = Some(Some(cell::Role::Prefill));
    bed.workers[0].place.bootstrap_port = Some(7003);
    bed.workers[1].place.spec.role = Some(Some(cell::Role::Prefill));
    bed.workers[1].place.bootstrap_port = Some(7006);
    bed.workers[2].place.spec.role = Some(Some(cell::Role::Decode));
    let cell = cell::parse(
        "
shows: A pair cell.
workers:
  - { name: p1, role: prefill }
  - { name: p2, role: prefill }
  - { name: d1, role: decode }
script: [{ send: { as: read } }]
expect: [{ answers: { of: read, status: 200 } }]
",
    )
    .unwrap();
    let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
    let words: Vec<String> = command
        .as_std()
        .get_args()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    let fixed = words.iter().position(|word| word == LOAD_READ_MS).unwrap();
    assert_eq!(
        words[fixed + 1..],
        [
            "--pd-disaggregation",
            "--prefill",
            "http://127.0.0.1:7001",
            "7003",
            "--prefill",
            "http://127.0.0.1:7004",
            "7006",
            "--decode",
            "http://127.0.0.1:7007",
        ]
    );
    for flag in ["--pd-disaggregation", "--prefill", "--decode"] {
        let text = format!(
            "shows: A cell.\ngateway: {{ args: [{flag}] }}\nworkers: [{{ name: a }}]\n\
             script: [{{ send: {{ as: read }} }}]\nexpect: [{{ answers: {{ of: read, status: 200 }} }}]\n"
        );
        let refused = format!("{:#}", cell::parse(&text).expect_err(flag));
        let own = format!("`gateway.args` names `{flag}`: the harness sets it");
        assert!(refused.contains(&own), "{flag}: {refused}");
    }
}

#[test]
fn an_epd_gateway_launches_in_epd_disaggregation_mode_with_encode_prefill_and_decode_flags() {
    let mut bed = bed_of(&[
        ("e1", "grpc://127.0.0.1:7001"),
        ("e2", "grpc://127.0.0.1:7004"),
        ("p1", "grpc://127.0.0.1:7007"),
        ("d1", "grpc://127.0.0.1:7010"),
    ]);
    bed.workers[0].place.spec.role = Some(Some(cell::Role::Encode));
    bed.workers[0].place.bootstrap_port = Some(7003);
    bed.workers[1].place.spec.role = Some(Some(cell::Role::Encode));
    bed.workers[1].place.bootstrap_port = Some(7006);
    bed.workers[2].place.spec.role = Some(Some(cell::Role::Prefill));
    bed.workers[2].place.bootstrap_port = Some(7009);
    bed.workers[3].place.spec.role = Some(Some(cell::Role::Decode));
    let cell: cell::Cell = serde_yaml::from_str(
        "
shows: An EPD cell.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: e2, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script: [{ send: { as: read } }]
expect: [{ answers: { of: read, status: 200 } }]
",
    )
    .unwrap();
    let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
    let words: Vec<String> = command
        .as_std()
        .get_args()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    let tok = words.iter().position(|word| word == TOKENIZER).unwrap();
    assert_eq!(
        words[tok + 1..],
        [
            "--epd-disaggregation",
            "--encode",
            "grpc://127.0.0.1:7001",
            "7003",
            "--encode",
            "grpc://127.0.0.1:7004",
            "7006",
            "--prefill",
            "grpc://127.0.0.1:7007",
            "7009",
            "--decode",
            "grpc://127.0.0.1:7010",
        ]
    );
    let owned: Vec<&str> = owned_flags().into_iter().map(|(flag, _)| flag).collect();
    assert!(owned.contains(&"--epd-disaggregation"), "{owned:?}");
    assert!(owned.contains(&"--encode"), "{owned:?}");
}
