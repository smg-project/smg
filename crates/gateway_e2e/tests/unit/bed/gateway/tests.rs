use serde_json::json;

use super::*;
use crate::bed::tests::bed_of;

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
