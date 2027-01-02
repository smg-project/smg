use std::collections::HashMap;

use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

use super::*;
use crate::engine::in_process::task::tests::publish_reports_with_workers;

struct PeerSpec<'a> {
    url: &'a str,
    endpoint: &'a str,
    blocks: u32,
    labels: &'a [(&'a str, &'a str)],
}

fn load_report(
    running: i32,
    waiting: i32,
    token_usage: f64,
    active_token_usage: Option<f64>,
) -> WorkerLoadResponse {
    WorkerLoadResponse {
        timestamp: String::new(),
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: waiting.max(0).saturating_mul(256),
            token_usage,
            active_token_usage,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn bed_with_specs(peer_reads: Option<PeerReadSpec>, specs: &[PeerSpec<'_>]) -> Bed {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    let settings = IndexSpec {
        peer_reads,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), settings);
    let index = Arc::new(Index::default());
    let engine = Bed::engine(&document, &index);
    let applied = &engine.in_force().spec;
    let mut workers = HashMap::new();
    for spec in specs {
        let mut builder = <BasicWorkerBuilder>::new(spec.url)
            .models(vec![ModelCard::new(MODEL)])
            .health_config(no_health_check())
            .label("peer_prefix_endpoints", format!(r#"["{}"]"#, spec.endpoint))
            .label("peer_prefix_identity", "aa");
        for &(key, value) in spec.labels {
            builder = match key {
                "role" => builder.worker_type(WorkerType::Decode),
                _ => builder.label(key, value),
            };
        }
        let worker: Arc<dyn Worker> = Arc::new(builder.build());
        worker.set_status(WorkerStatus::Ready);
        let held = &prompt()[..(spec.blocks * BLOCK) as usize];
        let contents = compute_request_content_hashes(held, BLOCK as usize);
        let sequences = request_prefix_hashes(&contents);
        let stored: Vec<StoredBlock> = sequences
            .into_iter()
            .zip(contents)
            .map(|(seq_hash, content_hash)| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect();
        let number = index.chain.intern_worker(worker.url()).expect("a number");
        index
            .chain
            .apply_stored(number, &stored, None, &mut ChainBlockMap::new())
            .expect("blocks stored");
        index
            .peers
            .join(&*worker, || Some(number), || applied.peer_groups(&*worker));
        workers.insert(worker.url().to_owned(), worker);
    }
    Bed {
        engine,
        index,
        workers,
    }
}

fn peer_at(bed: &Bed, reader_url: &str, tokens: &[u32]) -> Option<(String, u32)> {
    let reader = bed.workers[reader_url].as_ref();
    let at = |addr: &str| bed.workers.get(addr).cloned();
    let peer = bed
        .engine
        .peer_source(reader, MODEL, tokens, HashSeeds::PLAIN, at)?;
    Some((peer.endpoint.to_string(), peer.tokens))
}

fn publish(bed: &Bed, reports: HashMap<String, WorkerLoadResponse>) {
    let list: Vec<Arc<dyn Worker>> = bed.workers.values().cloned().collect();
    publish_reports_with_workers(&bed.engine, &list, &reports);
}

#[test]
fn same_host_peer_is_preferred_over_remote_peers_at_equal_depth() {
    let remote_urls: Vec<String> = (0..10).map(|i| format!("grpc://node-r{i}:9000")).collect();
    let remote_eps: Vec<String> = (0..10).map(|i| format!("remote-{i}:7100")).collect();
    let mut specs = vec![
        PeerSpec {
            url: "grpc://node-a:9000",
            endpoint: "reader:7100",
            blocks: 0,
            labels: &[],
        },
        PeerSpec {
            url: "grpc://node-a:9001",
            endpoint: "local:7100",
            blocks: 40,
            labels: &[],
        },
    ];
    for (url, ep) in remote_urls.iter().zip(&remote_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 40,
            labels: &[],
        });
    }
    let bed = bed_with_specs(None, &specs);
    for _ in 0..32 {
        assert_eq!(
            peer_at(&bed, "grpc://node-a:9000", &prompt()),
            named("local:7100", 40)
        );
    }

    // A strictly deeper remote peer still wins over a shallower same-host peer.
    let deeper_remote = bed_with_specs(
        None,
        &[
            PeerSpec {
                url: "grpc://node-a:9000",
                endpoint: "reader:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://node-a:9001",
                endpoint: "local:7100",
                blocks: 40,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://node-b:9000",
                endpoint: "deep-remote:7100",
                blocks: 60,
                labels: &[],
            },
        ],
    );
    assert_eq!(
        peer_at(&deeper_remote, "grpc://node-a:9000", &prompt()),
        named("deep-remote:7100", 60)
    );
}

#[test]
fn lower_kv_and_lower_load_peer_is_preferred_at_equal_depth_and_locality() {
    let bed = bed_with_specs(
        None,
        &[
            PeerSpec {
                url: "grpc://node-r:9000",
                endpoint: "reader:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://node-a:9000",
                endpoint: "hot:7100",
                blocks: 40,
                labels: &[("role", "decode")],
            },
            PeerSpec {
                url: "grpc://node-b:9000",
                endpoint: "cool:7100",
                blocks: 40,
                labels: &[("role", "decode")],
            },
        ],
    );
    // Test both directions so no fixed tie-break hash can mask KV ranking.
    for (a_kv, b_kv, want) in [(0.75, 0.15, "cool:7100"), (0.15, 0.75, "hot:7100")] {
        publish(
            &bed,
            HashMap::from([
                (
                    "grpc://node-a:9000".to_owned(),
                    load_report(4, 0, 0.95, Some(a_kv)),
                ),
                (
                    "grpc://node-b:9000".to_owned(),
                    load_report(4, 0, 0.95, Some(b_kv)),
                ),
            ]),
        );
        for _ in 0..8 {
            assert_eq!(
                peer_at(&bed, "grpc://node-r:9000", &prompt()),
                named(want, 40),
                "a_kv={a_kv}, b_kv={b_kv}"
            );
        }
    }

    // Equal KV breaks ties by lower active load (running + queued) in both directions.
    for ((a_run, a_wait), (b_run, b_wait), want) in
        [((2, 0), (8, 3), "hot:7100"), ((8, 3), (2, 0), "cool:7100")]
    {
        publish(
            &bed,
            HashMap::from([
                (
                    "grpc://node-a:9000".to_owned(),
                    load_report(a_run, a_wait, 0.95, Some(0.30)),
                ),
                (
                    "grpc://node-b:9000".to_owned(),
                    load_report(b_run, b_wait, 0.95, Some(0.30)),
                ),
            ]),
        );
        for _ in 0..8 {
            assert_eq!(
                peer_at(&bed, "grpc://node-r:9000", &prompt()),
                named(want, 40),
                "a=({a_run},{a_wait}), b=({b_run},{b_wait})"
            );
        }
    }
}

#[test]
fn saturated_decode_peer_at_or_above_default_kv_ceiling_is_skipped() {
    let bed = bed_with_specs(
        None,
        &[
            PeerSpec {
                url: "grpc://node-r:9000",
                endpoint: "reader:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://node-a:9000",
                endpoint: "saturated:7100",
                blocks: 60,
                labels: &[("role", "decode")],
            },
            PeerSpec {
                url: "grpc://node-b:9000",
                endpoint: "cooler:7100",
                blocks: 40,
                labels: &[("role", "decode")],
            },
        ],
    );
    publish(
        &bed,
        HashMap::from([
            (
                "grpc://node-a:9000".to_owned(),
                load_report(10, 2, 0.98, Some(0.90)),
            ),
            (
                "grpc://node-b:9000".to_owned(),
                load_report(2, 0, 0.98, Some(0.20)),
            ),
        ]),
    );
    assert_eq!(
        peer_at(&bed, "grpc://node-r:9000", &prompt()),
        named("cooler:7100", 40),
        "90% active KV is skipped while 98% total / 20% active KV remains readable"
    );

    // When every holder is at or above the 90% active KV ceiling, return None.
    publish(
        &bed,
        HashMap::from([
            (
                "grpc://node-a:9000".to_owned(),
                load_report(10, 2, 0.98, Some(0.92)),
            ),
            (
                "grpc://node-b:9000".to_owned(),
                load_report(10, 1, 0.96, Some(0.90)),
            ),
        ]),
    );
    assert_eq!(peer_at(&bed, "grpc://node-r:9000", &prompt()), None);
}

#[test]
fn locality_label_prefers_same_node_peers_across_different_hosts_and_falls_back_cross_node() {
    let reads = PeerReadSpec {
        locality_label: Some("node".to_owned()),
        ..PeerReadSpec::default()
    };
    let remote_urls: Vec<String> = (0..8).map(|i| format!("grpc://10.0.1.{i}:9000")).collect();
    let remote_eps: Vec<String> = (0..8).map(|i| format!("remote-{i}:7100")).collect();
    let mut specs = vec![
        PeerSpec {
            url: "grpc://10.0.0.1:9000",
            endpoint: "reader:7100",
            blocks: 0,
            labels: &[("node", "gpu-node-1")],
        },
        PeerSpec {
            url: "grpc://10.0.0.2:9000",
            endpoint: "same-node-pod:7100",
            blocks: 40,
            labels: &[("node", "gpu-node-1")],
        },
    ];
    for (url, ep) in remote_urls.iter().zip(&remote_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 40,
            labels: &[("node", "gpu-node-2")],
        });
    }
    let bed = bed_with_specs(Some(reads.clone()), &specs);
    for _ in 0..32 {
        assert_eq!(
            peer_at(&bed, "grpc://10.0.0.1:9000", &prompt()),
            named("same-node-pod:7100", 40)
        );
    }

    // Unlike domain_label, locality_label still allows cross-node fallback when no same-node peer exists.
    let cross_only = bed_with_specs(
        Some(reads),
        &[
            PeerSpec {
                url: "grpc://10.0.0.1:9000",
                endpoint: "reader:7100",
                blocks: 0,
                labels: &[("node", "gpu-node-1")],
            },
            PeerSpec {
                url: "grpc://10.0.1.9:9000",
                endpoint: "other-node:7100",
                blocks: 40,
                labels: &[("node", "gpu-node-2")],
            },
        ],
    );
    assert_eq!(
        peer_at(&cross_only, "grpc://10.0.0.1:9000", &prompt()),
        named("other-node:7100", 40)
    );
}

#[test]
fn custom_max_source_kv_permille_retries_past_four_saturated_holders_and_keeps_unreported() {
    let reads = PeerReadSpec {
        max_source_kv_permille: 700,
        ..PeerReadSpec::default()
    };
    let sat_urls: Vec<String> = (0..4).map(|i| format!("grpc://sat-{i}:9000")).collect();
    let sat_eps: Vec<String> = (0..4).map(|i| format!("sat-{i}:7100")).collect();
    let mut specs = vec![
        PeerSpec {
            url: "grpc://reader:9000",
            endpoint: "reader:7100",
            blocks: 0,
            labels: &[],
        },
        PeerSpec {
            url: "grpc://cool:9000",
            endpoint: "cool:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
    ];
    for (url, ep) in sat_urls.iter().zip(&sat_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 60,
            labels: &[("role", "decode")],
        });
    }
    let bed = bed_with_specs(Some(reads.clone()), &specs);
    let mut reports: HashMap<String, WorkerLoadResponse> = sat_urls
        .iter()
        .map(|u| (u.clone(), load_report(8, 1, 0.75, Some(0.70))))
        .collect();
    reports.insert(
        "grpc://cool:9000".to_owned(),
        load_report(2, 0, 0.80, Some(0.69)),
    );
    publish(&bed, reports);
    assert_eq!(
        peer_at(&bed, "grpc://reader:9000", &prompt()),
        named("cool:7100", 40),
        "retries past 4 saturated peers at custom ceiling 700 and picks 690"
    );

    // An unreported peer is never skipped as saturated.
    let unreported = bed_with_specs(
        Some(reads),
        &[
            PeerSpec {
                url: "grpc://reader:9000",
                endpoint: "reader:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://sat:9000",
                endpoint: "sat:7100",
                blocks: 60,
                labels: &[("role", "decode")],
            },
            PeerSpec {
                url: "grpc://silent:9000",
                endpoint: "silent:7100",
                blocks: 40,
                labels: &[("role", "decode")],
            },
        ],
    );
    publish(
        &unreported,
        HashMap::from([(
            "grpc://sat:9000".to_owned(),
            load_report(8, 1, 0.90, Some(0.70)),
        )]),
    );
    assert_eq!(
        peer_at(&unreported, "grpc://reader:9000", &prompt()),
        named("silent:7100", 40)
    );
}

#[test]
fn skip_when_idle_skips_peer_reads_only_when_reader_reports_idle() {
    let reads = PeerReadSpec {
        skip_when_idle: true,
        ..PeerReadSpec::default()
    };
    let bed = bed_with_specs(
        Some(reads),
        &[
            PeerSpec {
                url: "grpc://prefill:9000",
                endpoint: "prefill:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://decode:9000",
                endpoint: "decode:7100",
                blocks: 60,
                labels: &[("role", "decode")],
            },
        ],
    );
    // Before any load report arrives, missing report does not gate peer reads.
    assert_eq!(
        peer_at(&bed, "grpc://prefill:9000", &prompt()),
        named("decode:7100", 60)
    );

    // Complete report showing running == 0 && waiting == 0 skips the peer read.
    publish(
        &bed,
        HashMap::from([(
            "grpc://prefill:9000".to_owned(),
            load_report(0, 0, 0.10, Some(0.0)),
        )]),
    );
    assert_eq!(peer_at(&bed, "grpc://prefill:9000", &prompt()), None);

    // Complete busy reports (including queued-only with positive waiting tokens) re-enable reads.
    let prefill = bed.workers["grpc://prefill:9000"].as_ref();
    for (running, waiting) in [(1, 0), (0, 1), (2, 3)] {
        publish(
            &bed,
            HashMap::from([(
                "grpc://prefill:9000".to_owned(),
                load_report(running, waiting, 0.25, Some(0.20)),
            )]),
        );
        let kept = bed.engine.loads.newest();
        let row = kept
            .as_deref()
            .and_then(|k| k.snapshot_for(1, None))
            .and_then(|s| s.scored_row_for(prefill))
            .expect("published load row");
        assert!(
            row.summary.queue_complete,
            "running={running}, waiting={waiting}"
        );
        assert_eq!(
            peer_at(&bed, "grpc://prefill:9000", &prompt()),
            named("decode:7100", 60),
            "running={running}, waiting={waiting}"
        );
    }

    // An unverified/incomplete idle report does not suppress peer reads.
    let mut unverified = load_report(0, 0, 0.0, Some(0.0));
    unverified.dp_rank_count_unverified = true;
    publish(
        &bed,
        HashMap::from([("grpc://prefill:9000".to_owned(), unverified)]),
    );
    assert_eq!(
        peer_at(&bed, "grpc://prefill:9000", &prompt()),
        named("decode:7100", 60)
    );
}

#[test]
fn idle_min_tokens_raises_threshold_only_while_reader_reports_idle() {
    let reads = PeerReadSpec {
        min_tokens: 32 * BLOCK,            // 2048 tokens when busy
        idle_min_tokens: Some(64 * BLOCK), // 4096 tokens when idle
        ..PeerReadSpec::default()
    };
    let bed = bed_with_specs(
        Some(reads),
        &[
            PeerSpec {
                url: "grpc://prefill:9000",
                endpoint: "prefill:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://decode-mid:9000",
                endpoint: "decode-mid:7100",
                blocks: 48, // 3072 tokens: >= 2048, < 4096
                labels: &[("role", "decode")],
            },
        ],
    );
    // Idle prefill skips the 3072-token read (< 4096 idle_min_tokens).
    publish(
        &bed,
        HashMap::from([(
            "grpc://prefill:9000".to_owned(),
            load_report(0, 0, 0.05, Some(0.0)),
        )]),
    );
    assert_eq!(peer_at(&bed, "grpc://prefill:9000", &prompt()), None);

    // Busy prefill accepts the 3072-token read (>= 2048 min_tokens).
    publish(
        &bed,
        HashMap::from([(
            "grpc://prefill:9000".to_owned(),
            load_report(1, 0, 0.20, Some(0.20)),
        )]),
    );
    assert_eq!(
        peer_at(&bed, "grpc://prefill:9000", &prompt()),
        named("decode-mid:7100", 48)
    );

    // Idle prefill still reads a large >= 4096-token prefix.
    let large_bed = bed_with_specs(
        Some(PeerReadSpec {
            min_tokens: 32 * BLOCK,
            idle_min_tokens: Some(64 * BLOCK),
            ..PeerReadSpec::default()
        }),
        &[
            PeerSpec {
                url: "grpc://prefill:9000",
                endpoint: "prefill:7100",
                blocks: 0,
                labels: &[],
            },
            PeerSpec {
                url: "grpc://decode-large:9000",
                endpoint: "decode-large:7100",
                blocks: 64, // 4096 tokens == idle_min_tokens
                labels: &[("role", "decode")],
            },
        ],
    );
    publish(
        &large_bed,
        HashMap::from([(
            "grpc://prefill:9000".to_owned(),
            load_report(0, 0, 0.05, Some(0.0)),
        )]),
    );
    assert_eq!(
        peer_at(&large_bed, "grpc://prefill:9000", &prompt()),
        named("decode-large:7100", 64)
    );
}

#[test]
fn unreported_holder_is_not_ranked_behind_reported_holder_under_ceiling() {
    let readers: Vec<String> = (0..16).map(|i| format!("grpc://reader-{i}:9000")).collect();
    let reader_eps: Vec<String> = (0..16).map(|i| format!("reader-{i}:7100")).collect();
    let mut specs = vec![
        PeerSpec {
            url: "grpc://hot-850:9000",
            endpoint: "hot-850:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
        PeerSpec {
            url: "grpc://unreported:9000",
            endpoint: "unreported:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
    ];
    for (url, ep) in readers.iter().zip(&reader_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 0,
            labels: &[],
        });
    }
    let bed = bed_with_specs(None, &specs);
    publish(
        &bed,
        HashMap::from([(
            "grpc://hot-850:9000".to_owned(),
            load_report(4, 0, 0.90, Some(0.85)),
        )]),
    );
    for reader in &readers {
        assert_eq!(
            peer_at(&bed, reader, &prompt()),
            named("unreported:7100", 40),
            "reader={reader}: unreported holder must not lose to 850‰ reported holder"
        );
    }
}

#[test]
fn distinct_readers_spread_across_equal_depth_holders_with_distinct_kv_reports() {
    let readers: Vec<String> = (0..32).map(|i| format!("grpc://reader-{i}:9000")).collect();
    let reader_eps: Vec<String> = (0..32).map(|i| format!("reader-{i}:7100")).collect();
    let mut specs = vec![
        PeerSpec {
            url: "grpc://peer-a:9000",
            endpoint: "a:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
        PeerSpec {
            url: "grpc://peer-b:9000",
            endpoint: "b:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
        PeerSpec {
            url: "grpc://peer-c:9000",
            endpoint: "c:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
    ];
    for (url, ep) in readers.iter().zip(&reader_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 0,
            labels: &[],
        });
    }
    let bed = bed_with_specs(None, &specs);
    publish(
        &bed,
        HashMap::from([
            (
                "grpc://peer-a:9000".to_owned(),
                load_report(4, 0, 0.50, Some(0.30)),
            ),
            (
                "grpc://peer-b:9000".to_owned(),
                load_report(5, 0, 0.50, Some(0.31)),
            ),
            (
                "grpc://peer-c:9000".to_owned(),
                load_report(6, 0, 0.50, Some(0.32)),
            ),
        ]),
    );
    let sticky = peer_at(&bed, &readers[0], &prompt()).expect("a holder");
    for _ in 0..16 {
        assert_eq!(peer_at(&bed, &readers[0], &prompt()), Some(sticky.clone()));
    }
    let mut seen: Vec<String> = readers
        .iter()
        .filter_map(|r| Some(peer_at(&bed, r, &prompt())?.0))
        .collect();
    assert_eq!(seen.len(), readers.len());
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen, ["a:7100", "b:7100", "c:7100"]);
}

#[test]
fn ten_deeper_saturated_holders_do_not_hide_a_shallower_eligible_holder() {
    let sat_urls: Vec<String> = (0..10).map(|i| format!("grpc://sat-{i}:9000")).collect();
    let sat_eps: Vec<String> = (0..10).map(|i| format!("sat-{i}:7100")).collect();
    let mut specs = vec![
        PeerSpec {
            url: "grpc://reader:9000",
            endpoint: "reader:7100",
            blocks: 0,
            labels: &[],
        },
        PeerSpec {
            url: "grpc://cool:9000",
            endpoint: "cool:7100",
            blocks: 40,
            labels: &[("role", "decode")],
        },
    ];
    for (url, ep) in sat_urls.iter().zip(&sat_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 60,
            labels: &[("role", "decode")],
        });
    }
    let bed = bed_with_specs(None, &specs);
    let mut reports: HashMap<String, WorkerLoadResponse> = sat_urls
        .iter()
        .map(|u| (u.clone(), load_report(8, 0, 0.96, Some(0.95))))
        .collect();
    reports.insert(
        "grpc://cool:9000".to_owned(),
        load_report(2, 0, 0.40, Some(0.20)),
    );
    publish(&bed, reports);
    assert_eq!(
        peer_at(&bed, "grpc://reader:9000", &prompt()),
        named("cool:7100", 40)
    );
}

#[test]
fn cool_holder_wins_even_among_ten_equally_deep_remote_holders() {
    let readers: Vec<String> = (0..16).map(|i| format!("grpc://reader-{i}:9000")).collect();
    let reader_eps: Vec<String> = (0..16).map(|i| format!("reader-{i}:7100")).collect();
    let hot_urls: Vec<String> = (0..9).map(|i| format!("grpc://hot-{i}:9000")).collect();
    let hot_eps: Vec<String> = (0..9).map(|i| format!("hot-{i}:7100")).collect();
    let mut specs = vec![PeerSpec {
        url: "grpc://cool:9000",
        endpoint: "cool:7100",
        blocks: 40,
        labels: &[("role", "decode")],
    }];
    for (url, ep) in hot_urls.iter().zip(&hot_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 40,
            labels: &[("role", "decode")],
        });
    }
    for (url, ep) in readers.iter().zip(&reader_eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 0,
            labels: &[],
        });
    }
    let bed = bed_with_specs(None, &specs);
    let mut reports: HashMap<String, WorkerLoadResponse> = hot_urls
        .iter()
        .map(|u| (u.clone(), load_report(8, 0, 0.85, Some(0.80))))
        .collect();
    reports.insert(
        "grpc://cool:9000".to_owned(),
        load_report(1, 0, 0.20, Some(0.10)),
    );
    publish(&bed, reports);
    for reader in &readers {
        assert_eq!(
            peer_at(&bed, reader, &prompt()),
            named("cool:7100", 40),
            "reader={reader}: cool holder must not be dropped before KV ranking"
        );
    }
}

#[test]
fn steady_state_peer_source_resolves_only_the_selected_holder() {
    let urls: Vec<String> = (0..12).map(|i| format!("grpc://peer-{i}:9000")).collect();
    let eps: Vec<String> = (0..12).map(|i| format!("peer-{i}:7100")).collect();
    let mut specs = vec![PeerSpec {
        url: "grpc://reader:9000",
        endpoint: "reader:7100",
        blocks: 0,
        labels: &[],
    }];
    for (url, ep) in urls.iter().zip(&eps) {
        specs.push(PeerSpec {
            url,
            endpoint: ep,
            blocks: 40,
            labels: &[("role", "decode")],
        });
    }
    let bed = bed_with_specs(None, &specs);
    let reports: HashMap<String, WorkerLoadResponse> = urls
        .iter()
        .enumerate()
        .map(|(i, u)| {
            let kv = if i < 4 {
                0.95
            } else if i < 10 {
                0.80
            } else {
                0.15
            };
            (u.clone(), load_report(2, 0, kv, Some(kv)))
        })
        .collect();
    publish(&bed, reports);
    let reader = bed.workers["grpc://reader:9000"].as_ref();
    let tokens = prompt();
    let warm = bed
        .engine
        .peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, |a| {
            bed.workers.get(a).cloned()
        });
    assert!(warm.is_some());

    let lookups = AtomicU64::new(0);
    let picked = bed
        .engine
        .peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, |a| {
            lookups.fetch_add(1, Ordering::Relaxed);
            bed.workers.get(a).cloned()
        });
    assert_eq!(picked, warm);
    assert_eq!(lookups.load(Ordering::Relaxed), 1);
}

#[test]
fn locality_index_includes_holders_registered_only_under_another_model_sharing_the_index() {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    document.index.insert(
        MODEL.into(),
        IndexSpec {
            peer_reads: Some(PeerReadSpec::default()),
            ..IndexSpec::default()
        },
    );
    document.index.insert(
        SECOND.into(),
        IndexSpec {
            peer_reads: Some(PeerReadSpec {
                locality_label: Some("node".to_owned()),
                ..PeerReadSpec::default()
            }),
            ..IndexSpec::default()
        },
    );
    let index = Arc::new(Index::default());
    let engine = Bed::engine(&document, &index);
    let applied = &engine.in_force().spec;
    let mut workers: HashMap<String, Arc<dyn Worker>> = HashMap::new();
    let add_worker = |workers: &mut HashMap<String, Arc<dyn Worker>>,
                      url: &str,
                      ep: &str,
                      cards: Vec<ModelCard>,
                      node: &str,
                      blocks: u32| {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .models(cards)
                .health_config(no_health_check())
                .label("peer_prefix_endpoints", format!(r#"["{ep}"]"#))
                .label("peer_prefix_identity", "aa")
                .label("node", node)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        let held = &prompt()[..(blocks * BLOCK) as usize];
        let contents = compute_request_content_hashes(held, BLOCK as usize);
        let sequences = request_prefix_hashes(&contents);
        let stored: Vec<StoredBlock> = sequences
            .into_iter()
            .zip(contents)
            .map(|(seq_hash, content_hash)| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect();
        let number = index.chain.intern_worker(worker.url()).expect("a number");
        index
            .chain
            .apply_stored(number, &stored, None, &mut ChainBlockMap::new())
            .expect("blocks stored");
        index
            .peers
            .join(&*worker, || Some(number), || applied.peer_groups(&*worker));
        workers.insert(worker.url().to_owned(), worker);
    };
    let reader_urls: Vec<String> = (0..16).map(|i| format!("grpc://10.0.0.{i}:9000")).collect();
    for (i, url) in reader_urls.iter().enumerate() {
        add_worker(
            &mut workers,
            url,
            &format!("reader-{i}:7100"),
            vec![ModelCard::new(MODEL), ModelCard::new(SECOND)],
            "gpu-node-1",
            0,
        );
    }
    add_worker(
        &mut workers,
        "grpc://10.0.0.99:9000",
        "local-a-only:7100",
        vec![ModelCard::new(MODEL)],
        "gpu-node-1",
        40,
    );
    for i in 0..10 {
        add_worker(
            &mut workers,
            &format!("grpc://10.0.1.{i}:9000"),
            &format!("remote-{i}:7100"),
            vec![ModelCard::new(MODEL)],
            "gpu-node-2",
            40,
        );
    }
    let at = |addr: &str| workers.get(addr).cloned();
    for url in &reader_urls {
        let reader = workers[url].as_ref();
        let got = engine
            .peer_source(reader, SECOND, &prompt(), HashSeeds::PLAIN, at)
            .map(|p| (p.endpoint.to_string(), p.tokens));
        assert_eq!(
            got,
            named("local-a-only:7100", 40),
            "reader={url}: A-only holder on same node must be indexed for B's locality_label"
        );
    }
}
