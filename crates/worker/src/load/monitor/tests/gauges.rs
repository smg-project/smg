use super::*;

fn failed_poll(monitor: &WorkerMonitor, worker: &Arc<dyn Worker>) {
    let engine = vec![(Arc::clone(worker), None)];
    let run = monitor.polls.lock().run;
    let members = std::slice::from_ref(worker);
    assert!(monitor.publish_polled(
        run,
        worker.model_id(),
        members,
        vec![PollAnswer::new(Instant::now(), 0, None, engine)]
    ));
}

fn gauge_line<'a>(rendered: &'a str, name: &str, url: &str, rank: i32) -> Option<&'a str> {
    let worker = format!("worker=\"{url}\"");
    let rank = format!("dp_rank=\"{rank}\"");
    rendered.lines().find(|line| {
        line.strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('{'))
            && line.contains(&worker)
            && line.contains(&rank)
    })
}

fn assert_core_gauges(rendered: &str, url: &str, rank: i32, expected: [(&str, &str); 5]) {
    for (name, suffix) in expected {
        let line = gauge_line(rendered, name, url, rank)
            .unwrap_or_else(|| panic!("missing {name} rank {rank}:\n{rendered}"));
        assert!(
            line.ends_with(suffix),
            "{name} rank {rank} expected suffix {suffix:?}, got: {line}"
        );
    }
}

#[tokio::test]
async fn a_failed_poll_clears_engine_gauges_when_a_report_leaves_scoring() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");

    let mut aged = PushedRecord::requests(4, 2)
        .token_usage(0.5)
        .cache_hit_rate(0.75);
    aged.age = KEPT_REPORT_LIFE;

    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &aged, Instant::now());
        monitor.flush_pushed();
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_some());

        failed_poll(&monitor, &worker);
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_none());
    });

    for name in [
        "smg_engine_running_requests",
        "smg_engine_waiting_requests",
        "smg_engine_waiting_uncached_tokens",
        "smg_engine_token_usage",
        "smg_engine_cache_hit_rate",
    ] {
        let line = gauge_line(&rendered, name, "http://w:1", 0)
            .unwrap_or_else(|| panic!("missing {name}:\n{rendered}"));
        assert!(
            line.ends_with(" -1"),
            "{name} stayed stale after report left scoring: {line}"
        );
    }
}

#[tokio::test]
async fn kept_report_holds_gauges_until_expiry_and_partial_push_restores_all_ranks() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");

    let mut busy = PushedRecord::requests(4, 2)
        .token_usage(0.5)
        .cache_hit_rate(0.75);
    busy.snapshot.num_waiting_uncached_tokens = 900;
    let kept_rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &busy, Instant::now());
        monitor.apply_pushed_load(&worker, 3, &PushedRecord::requests(1, 0), Instant::now());
        monitor.flush_pushed();

        failed_poll(&monitor, &worker);
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_some());
    });
    assert_core_gauges(
        &kept_rendered,
        "http://w:1",
        0,
        [
            ("smg_engine_running_requests", " 4"),
            ("smg_engine_waiting_requests", " 2"),
            ("smg_engine_waiting_uncached_tokens", " 900"),
            ("smg_engine_token_usage", " 0.5"),
            ("smg_engine_cache_hit_rate", " 0.75"),
        ],
    );
    assert!(running_series_of(&kept_rendered, 3).ends_with(" 1"));

    let expired_rendered = render_with_recorder(|| {
        monitor
            .load_state
            .backdate_sample_for_test("http://w:1", KEPT_REPORT_LIFE);
        failed_poll(&monitor, &worker);
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_none());
    });
    for rank in [0, 3] {
        assert_core_gauges(
            &expired_rendered,
            "http://w:1",
            rank,
            [
                ("smg_engine_running_requests", " -1"),
                ("smg_engine_waiting_requests", " -1"),
                ("smg_engine_waiting_uncached_tokens", " -1"),
                ("smg_engine_token_usage", " -1"),
                ("smg_engine_cache_hit_rate", " -1"),
            ],
        );
    }

    let recovered_rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(6, 0), Instant::now());
        monitor.flush_pushed();
    });
    assert!(running_series_of(&recovered_rendered, 0).ends_with(" 6"));
    assert!(running_series_of(&recovered_rendered, 3).ends_with(" 1"));
}

#[tokio::test]
async fn an_idle_report_clears_engine_gauges_on_the_first_failed_poll() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");

    let rendered = render_with_recorder(|| {
        polled(&monitor, &worker, answer_of(0, 0));
        failed_poll(&monitor, &worker);
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_none());
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn empty_polls_clear_and_never_leak_unpublished_pushed_gauges() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).expect("registered");
    let empty_of_two = WorkerLoadResponse {
        dp_rank_count: 2,
        ..Default::default()
    };

    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &pushed(4), Instant::now());
        monitor.flush_pushed();
        polled(&monitor, &worker, empty_of_two.clone());

        monitor.apply_pushed_load(&worker, 1, &pushed(5), Instant::now());
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.apply_pushed_load(&worker, 1, &pushed(6), Instant::now());
        registry.transition_status(&id, WorkerStatus::Ready);
        polled(&monitor, &worker, empty_of_two);
    });
    assert!(
        running_series_of(&rendered, 0).ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        gauge_line(&rendered, "smg_engine_running_requests", "http://w:1", 1).is_none(),
        "unpublished rank 1 never wrote a live gauge:\n{rendered}"
    );
}

#[tokio::test]
async fn lag_recovery_clears_scoring_gauges_so_subsequent_failures_do_not_freeze() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");

    let after_recover = render_with_recorder(|| {
        polled(&monitor, &worker, answer_of(0, 4));
        failed_poll(&monitor, &worker);
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_some());

        monitor.reconcile_from_registry();
        assert!(monitor
            .load_snapshot()
            .report_or_kept("http://w:1")
            .is_none());
        failed_poll(&monitor, &worker);
    });
    assert!(
        running_series(&after_recover).ends_with(" -1"),
        "{after_recover}"
    );

    let restored = render_with_recorder(|| {
        polled(&monitor, &worker, answer_of(0, 3));
    });
    assert!(running_series(&restored).ends_with(" 3"), "{restored}");
}

#[tokio::test]
async fn rank_pinned_workers_clear_only_their_own_rank_without_peer_phantoms() {
    let (registry, monitor) = build_monitor();
    let workers: Vec<Arc<dyn Worker>> = (0..4)
        .map(|rank| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://pinned:8000")
                    .dp_config(rank, 4)
                    .model(ModelCard::new("m"))
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).expect("registered");
            w
        })
        .collect();

    let rendered = render_with_recorder(|| {
        for (rank, worker) in workers.iter().enumerate() {
            polled(&monitor, worker, answer_of(rank as i32, 0));
            failed_poll(&monitor, worker);
        }
    });
    for rank in 0..4 {
        let url = format!("http://pinned:8000@{rank}");
        let own = gauge_line(&rendered, "smg_engine_running_requests", &url, rank)
            .unwrap_or_else(|| panic!("missing own rank {rank}:\n{rendered}"));
        assert!(own.ends_with(" -1"), "{own}");
        for peer in 0..4 {
            if peer != rank {
                assert!(
                    gauge_line(&rendered, "smg_engine_running_requests", &url, peer).is_none(),
                    "phantom peer rank {peer} under {url}:\n{rendered}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_shrinking_gateway_rollup_clears_dropped_ranks_and_handles_duplicates() {
    let (registry, monitor) = build_monitor();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://gw:8000")
            .dp_config(1, 4)
            .model(ModelCard::new("m"))
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("registered");

    let row = |dp_rank: i32, running: i32, downstream: &str| SchedulerLoadSnapshot {
        dp_rank,
        num_running_reqs: running,
        worker: Some(downstream.to_string()),
        ..Default::default()
    };
    let wide = WorkerLoadResponse {
        loads: vec![
            row(0, 5, "http://backend-a:8000"),
            row(0, 7, "http://backend-b:8000"),
            row(1, 3, "http://backend-c:8000"),
        ],
        ..Default::default()
    };
    let narrow = WorkerLoadResponse {
        loads: vec![row(1, 0, "http://backend-c:8000")],
        ..Default::default()
    };
    assert!(!wide.ranks_are_dp_ranks());
    assert!(!narrow.ranks_are_dp_ranks());

    let after_shrink = render_with_recorder(|| {
        polled(&monitor, &worker, wide);
        polled(&monitor, &worker, narrow);
    });
    assert!(
        gauge_line(
            &after_shrink,
            "smg_engine_running_requests",
            "http://gw:8000@1",
            0
        )
        .expect("rank 0")
        .ends_with(" -1"),
        "{after_shrink}"
    );
    assert!(
        gauge_line(
            &after_shrink,
            "smg_engine_running_requests",
            "http://gw:8000@1",
            1
        )
        .expect("rank 1")
        .ends_with(" 0"),
        "{after_shrink}"
    );
    assert!(
        gauge_line(
            &after_shrink,
            "smg_engine_running_requests",
            "http://gw:8000@1",
            2
        )
        .is_none(),
        "unseen peer rank 2 must not be created:\n{after_shrink}"
    );

    let after_fail = render_with_recorder(|| {
        failed_poll(&monitor, &worker);
    });
    assert!(
        gauge_line(
            &after_fail,
            "smg_engine_running_requests",
            "http://gw:8000@1",
            1
        )
        .expect("rank 1")
        .ends_with(" -1"),
        "{after_fail}"
    );
}

#[tokio::test]
async fn replacement_evictions_neither_shield_expired_nor_erase_flapping_successors() {
    for flush_old in [true, false] {
        let rendered = render_with_recorder(|| {
            let (registry, monitor) = build_monitor();
            let old = ready_worker("http://w:1", "m");
            let id = registry.register(Arc::clone(&old)).expect("registered");
            monitor.apply_pushed_load(&old, 0, &pushed(7), Instant::now());
            if flush_old {
                monitor.flush_pushed();
            }

            let next = ready_worker("http://w:1", "m");
            assert!(registry.replace(&id, Arc::clone(&next)));
            polled(&monitor, &next, answer_of(0, 0));
            failed_poll(&monitor, &next);
        });
        assert!(
            running_series(&rendered).ends_with(" -1"),
            "flush_old={flush_old}:\n{rendered}"
        );
    }

    let (registry, monitor) = build_monitor();
    let old = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&old)).expect("registered");
    let next = ready_worker("http://w:1", "m");
    let survived = render_with_recorder(|| {
        monitor.apply_pushed_load(&old, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        assert!(registry.replace(&id, Arc::clone(&next)));
        monitor.evict_worker_loads(&old);

        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.flush_pending_evictions();
        registry.transition_status(&id, WorkerStatus::Ready);
    });
    assert!(running_series(&survived).ends_with(" 9"), "{survived}");

    let cleared = render_with_recorder(|| {
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&next);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&cleared).ends_with(" -1"), "{cleared}");
}

#[tokio::test]
async fn a_flapping_successor_push_stays_queued_and_clears_on_later_failure() {
    let (registry, monitor) = build_monitor();
    let old = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&old)).expect("registered");
    let next = ready_worker("http://w:1", "m");
    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&old, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        assert!(registry.replace(&id, Arc::clone(&next)));
        monitor.apply_pushed_load(&next, 0, &PushedRecord::requests(0, 0), Instant::now());
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.flush_pushed();
        assert_eq!(monitor.pending_pushed_len(), 1);
        monitor.evict_worker_loads(&old);
        monitor.flush_pending_evictions();

        registry.transition_status(&id, WorkerStatus::Ready);
        monitor.flush_pushed();
        assert!(monitor.load_snapshot().report_or_kept_for(&next).is_some());
        failed_poll(&monitor, &next);
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_partial_fallback_poll_followed_by_failure_clears_every_rank() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");

    let after_partial = render_with_recorder(|| {
        for rank in [0, 1] {
            monitor.apply_pushed_load(&worker, rank, &pushed(4), Instant::now());
        }
        monitor.flush_pushed();
        let mut partial = answer_of(0, 0);
        partial.dp_rank_count = 2;
        polled(&monitor, &worker, partial);

        monitor.apply_pushed_load(&worker, 0, &pushed(2), Instant::now());
        monitor.flush_pushed();
    });
    assert!(
        running_series_of(&after_partial, 0).ends_with(" 2"),
        "{after_partial}"
    );
    assert!(
        running_series_of(&after_partial, 1).ends_with(" -1"),
        "{after_partial}"
    );

    let after_fail = render_with_recorder(|| {
        monitor
            .load_state
            .backdate_sample_for_test("http://w:1", KEPT_REPORT_LIFE);
        failed_poll(&monitor, &worker);
    });
    assert!(running_series_of(&after_fail, 0).ends_with(" -1"));
    assert!(
        gauge_line(&after_fail, "smg_engine_running_requests", "http://w:1", 1).is_none(),
        "excluded rank 1 must not be re-tracked across sibling pushes:\n{after_fail}"
    );
}

#[tokio::test]
async fn lag_recovery_and_clear_do_not_recreate_series_or_reintern_a_removed_worker() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::metrics::{
        series::{installed_or_default, WorkerSeriesRecorder},
        writers::is_interned,
    };

    let series = installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let render_series = || {
        let mut out = String::new();
        series.render_into(&mut out);
        out
    };

    metrics::with_local_recorder(&recorder, || {
        let (registry, monitor) = build_monitor();

        let url_recover = "http://removed-lag-recovery:8080";
        let worker = ready_worker(url_recover, "m");
        let id = registry.register(Arc::clone(&worker)).expect("registered");
        polled(&monitor, &worker, answer_of(0, 4));
        assert!(gauge_line(
            &render_series(),
            "smg_engine_running_requests",
            url_recover,
            0
        )
        .is_some_and(|l| l.ends_with(" 4")),);
        assert!(is_interned(url_recover));

        registry.remove(&id);
        assert!(series.is_retired(url_recover));
        assert!(!is_interned(url_recover));
        drop(worker);
        series.run_upkeep();
        assert!(!series.is_retired(url_recover));

        monitor.reconcile_from_registry();
        let after_recover = render_series();
        assert!(
            gauge_line(
                &after_recover,
                "smg_engine_running_requests",
                url_recover,
                0
            )
            .is_none(),
            "lag recovery recreated removed worker series:\n{after_recover}"
        );
        assert!(
            !is_interned(url_recover),
            "lag recovery re-interned removed worker URL"
        );

        let url_clear = "http://removed-clear-all:8080";
        let worker = ready_worker(url_clear, "m");
        let id = registry.register(Arc::clone(&worker)).expect("registered");
        polled(&monitor, &worker, answer_of(0, 5));
        registry.remove(&id);
        drop(worker);
        series.run_upkeep();
        assert!(!series.is_retired(url_clear));

        monitor.load_state.clear();
        let after_clear = render_series();
        assert!(
            gauge_line(&after_clear, "smg_engine_running_requests", url_clear, 0).is_none(),
            "clear recreated removed worker series:\n{after_clear}"
        );
        assert!(
            !is_interned(url_clear),
            "clear re-interned removed worker URL"
        );

        let url_evict = "http://removed-evict:8080";
        let worker = ready_worker(url_evict, "m");
        let id = registry.register(Arc::clone(&worker)).expect("registered");
        polled(&monitor, &worker, answer_of(0, 6));
        registry.remove(&id);
        assert!(!is_interned(url_evict));
        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
        let after_evict = render_series();
        assert!(
            gauge_line(&after_evict, "smg_engine_running_requests", url_evict, 0).is_none(),
            "eviction recreated removed worker series:\n{after_evict}"
        );
        assert!(
            !is_interned(url_evict),
            "eviction re-interned removed worker URL"
        );
    });
}

#[tokio::test]
async fn retired_answers_mirror_scoring_for_busy_and_idle_reports() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");

    let busy_rendered = render_with_recorder(|| {
        let outcome = LoadOutcome::report(Arc::new(answer_of(0, 5))).retired();
        monitor
            .load_state
            .publish(vec![(Arc::clone(&worker), outcome)]);
    });
    assert!(
        running_series(&busy_rendered).ends_with(" 5"),
        "{busy_rendered}"
    );

    let idle_rendered = render_with_recorder(|| {
        let outcome = LoadOutcome::report(Arc::new(answer_of(0, 0))).retired();
        monitor
            .load_state
            .publish(vec![(Arc::clone(&worker), outcome)]);
    });
    assert!(
        running_series(&idle_rendered).ends_with(" -1"),
        "{idle_rendered}"
    );
}

#[tokio::test]
async fn model_and_optional_field_changes_diff_without_phantom_series() {
    let (registry, monitor) = build_monitor();
    let multi = |models: &[&str]| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new("http://w:1")
            .models(
                models
                    .iter()
                    .map(|m| ModelCard::new(*m))
                    .collect::<Vec<_>>(),
            )
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let first = multi(&["a"]);
    let id = registry.register(Arc::clone(&first)).expect("registered");
    let mut wide = answer_of(0, 5);
    wide.loads[0].max_total_num_tokens = 2048;
    wide.loads[0].disagg_mode = Some("prefill".to_string());
    wide.loads[0].kv_transfer_latency_ms = Some(2.5);
    wide.loads[0].prefill_queue_reqs = Some(4);
    wide.loads.push(SchedulerLoadSnapshot {
        dp_rank: 1,
        num_running_reqs: 2,
        ..Default::default()
    });

    let second = multi(&["a", "b"]);
    let mut narrow = answer_of(0, 9);
    narrow.loads[0].disagg_mode = Some("prefill".to_string());
    narrow.loads[0].prefill_queue_reqs = Some(6);

    let after_replace = render_with_recorder(|| {
        polled(&monitor, &first, wide);
        assert!(registry.replace(&id, Arc::clone(&second)));
        polled(&monitor, &second, narrow);
    });
    assert!(
        running_series_under(&after_replace, "a").ends_with(" 9"),
        "{after_replace}"
    );
    assert!(
        running_series_under(&after_replace, "b").ends_with(" 9"),
        "{after_replace}"
    );
    assert!(
        after_replace.lines().any(|l| {
            l.starts_with("smg_engine_running_requests{")
                && l.contains("model=\"a\"")
                && l.contains("dp_rank=\"1\"")
                && l.ends_with(" -1")
        }),
        "dropped rank 1 on surviving model a must clear:\n{after_replace}"
    );
    assert!(
        !after_replace
            .lines()
            .any(|l| l.contains("model=\"b\"") && l.contains("dp_rank=\"1\"")),
        "newly added model b must not get a phantom -1 for dropped rank 1:\n{after_replace}"
    );
    assert!(
        series_with(
            &after_replace,
            "smg_engine_kv_capacity_tokens",
            "model=\"a\""
        )
        .ends_with(" -1"),
        "{after_replace}"
    );
    assert!(
        series_with(
            &after_replace,
            "smg_engine_pd_kv_transfer_latency_ms",
            "role=\"prefill\""
        )
        .ends_with(" -1"),
        "{after_replace}"
    );
    assert!(
        prefill_queue_series(&after_replace).ends_with(" 6"),
        "{after_replace}"
    );
}

#[tokio::test]
async fn annotated_rollup_aggregates_and_diffs_capacity_and_pd_series() {
    use crate::metrics::handles;

    let row = |worker: &str,
               dp_rank: i32,
               running: i32,
               waiting: i32,
               token_usage: f64,
               gen_throughput: f64,
               capacity: i32| SchedulerLoadSnapshot {
        worker: Some(worker.to_string()),
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        token_usage,
        gen_throughput,
        max_total_num_tokens: capacity,
        ..Default::default()
    };
    let with_pd = |mut snap: SchedulerLoadSnapshot,
                   mode: &str,
                   latency: Option<f64>,
                   speed: Option<f64>,
                   prefill_q: Option<i32>,
                   decode_q: Option<i32>| {
        snap.disagg_mode = Some(mode.to_string());
        snap.kv_transfer_latency_ms = latency;
        snap.kv_transfer_speed_gb_s = speed;
        snap.prefill_queue_reqs = prefill_q;
        snap.decode_queue_reqs = decode_q;
        snap
    };
    let full = WorkerLoadResponse {
        dp_rank_count: 3,
        loads: vec![
            with_pd(
                row("http://a:1", 0, 3, 1, 0.25, 40.0, 1000),
                "prefill",
                Some(2.0),
                Some(10.0),
                Some(4),
                Some(1),
            ),
            with_pd(
                row("http://b:1", 0, 9, 40, 0.75, 60.0, 3000),
                "prefill",
                Some(6.0),
                Some(20.0),
                Some(6),
                Some(3),
            ),
            with_pd(
                row("http://a:1", 1, 2, 8, 0.4, 25.0, 2000),
                "decode",
                None,
                None,
                None,
                Some(5),
            ),
        ],
        ..Default::default()
    };
    let partial = WorkerLoadResponse {
        dp_rank_count: 3,
        loads: vec![
            row("http://a:1", 0, 3, 1, 0.25, 40.0, 1000),
            row("http://b:1", 0, 9, 40, 0.75, 60.0, 0),
            with_pd(
                row("http://a:1", 1, 2, 8, 0.4, 25.0, 2000),
                "decode",
                None,
                None,
                None,
                Some(5),
            ),
        ],
        ..Default::default()
    };

    for keep in [false, true] {
        let rendered = render_with_recorder(|| {
            handles::force_on_this_thread(Some(keep));
            let (registry, monitor) = build_monitor();
            let gw = ready_worker("http://w:1", "m");
            registry.register(Arc::clone(&gw)).unwrap();
            polled(&monitor, &gw, full.clone());
            polled(&monitor, &gw, partial.clone());
            handles::force_on_this_thread(None);
        });
        assert!(
            gauge_line(&rendered, "smg_engine_gen_throughput", "http://w:1", 0)
                .is_some_and(|l| l.ends_with(" 100")),
            "keep={keep}:\n{rendered}"
        );
        assert!(
            gauge_line(&rendered, "smg_engine_token_usage", "http://w:1", 0)
                .is_some_and(|l| l.ends_with(" 0.5")),
            "keep={keep}:\n{rendered}"
        );
        assert!(
            gauge_line(&rendered, "smg_engine_kv_capacity_tokens", "http://w:1", 0)
                .is_some_and(|l| l.ends_with(" -1")),
            "keep={keep} full -> partial capacity must clear:\n{rendered}"
        );
        for pd_metric in [
            "smg_engine_pd_kv_transfer_latency_ms",
            "smg_engine_pd_kv_transfer_speed_gb_s",
            "smg_engine_pd_prefill_queue_reqs",
            "smg_engine_pd_decode_queue_reqs",
        ] {
            assert!(
                series_with(&rendered, pd_metric, "role=\"prefill\"").ends_with(" -1"),
                "keep={keep} metric={pd_metric}:\n{rendered}"
            );
        }
        assert!(
            !rendered.lines().any(|l| l.starts_with("smg_engine_pd_")
                && l.contains("dp_rank=\"0\"")
                && (l.contains("role=\"decode\"") || l.contains("role=\"null\""))),
            "keep={keep} must not create never-exported PD series:\n{rendered}"
        );
        assert!(
            gauge_line(&rendered, "smg_engine_kv_capacity_tokens", "http://w:1", 1)
                .is_some_and(|l| l.ends_with(" 2000")),
            "keep={keep}:\n{rendered}"
        );
        assert!(
            gauge_line(
                &rendered,
                "smg_engine_pd_decode_queue_reqs",
                "http://w:1",
                1
            )
            .is_some_and(|l| l.ends_with(" 5")),
            "keep={keep}:\n{rendered}"
        );
    }

    let partial_then_empty = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let gw = ready_worker("http://w:1", "m");
        registry.register(Arc::clone(&gw)).unwrap();
        polled(&monitor, &gw, partial.clone());
        polled(&monitor, &gw, WorkerLoadResponse::default());
    });
    assert!(
        gauge_line(
            &partial_then_empty,
            "smg_engine_kv_capacity_tokens",
            "http://w:1",
            0
        )
        .is_none(),
        "partial-only rollup must not emit a phantom capacity sentinel:\n{partial_then_empty}"
    );
    assert!(
        gauge_line(
            &partial_then_empty,
            "smg_engine_kv_capacity_tokens",
            "http://w:1",
            1
        )
        .is_some_and(|l| l.ends_with(" -1")),
        "{partial_then_empty}"
    );

    let multi_rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let gw: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w:1")
                .models(vec![ModelCard::new("a"), ModelCard::new("b")])
                .build(),
        );
        gw.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&gw)).unwrap();
        polled(&monitor, &gw, full);
        polled(&monitor, &gw, partial);
    });
    for model in ["a", "b"] {
        assert!(
            series_with(
                &multi_rendered,
                "smg_engine_gen_throughput",
                &format!("model=\"{model}\"")
            )
            .ends_with(" 100"),
            "model={model}:\n{multi_rendered}"
        );
        assert!(
            series_with(
                &multi_rendered,
                "smg_engine_kv_capacity_tokens",
                &format!("model=\"{model}\"")
            )
            .ends_with(" -1"),
            "model={model}:\n{multi_rendered}"
        );
    }
}

#[test]
fn arbitrary_pd_roles_do_not_intern_through_the_load_monitor() {
    use crate::metrics::{handles, writers::is_interned};

    for keep in [false, true] {
        let custom_roles: Vec<String> = (0..10)
            .map(|i| format!("pd-monitor-overflow-{keep}-{i}"))
            .collect();
        let mut loads: Vec<SchedulerLoadSnapshot> = custom_roles
            .iter()
            .enumerate()
            .map(|(i, mode)| SchedulerLoadSnapshot {
                worker: Some(format!("http://sub-{i}:1")),
                dp_rank: 0,
                num_running_reqs: 1,
                disagg_mode: Some(mode.clone()),
                prefill_queue_reqs: Some((i + 1) as i32),
                ..Default::default()
            })
            .collect();
        loads.push(SchedulerLoadSnapshot {
            worker: Some("http://sub-prefill:1".to_string()),
            dp_rank: 0,
            num_running_reqs: 1,
            disagg_mode: Some("prefill".to_string()),
            prefill_queue_reqs: Some(42),
            ..Default::default()
        });
        let rollup = WorkerLoadResponse {
            dp_rank_count: loads.len() as i32,
            loads,
            ..Default::default()
        };

        let mut cleared_rendered = String::new();
        let rendered = render_with_recorder(|| {
            handles::force_on_this_thread(Some(keep));
            let (registry, monitor) = build_monitor();
            let gw = ready_worker("http://w:1", "m");
            registry.register(Arc::clone(&gw)).unwrap();
            polled(&monitor, &gw, rollup.clone());
            polled(&monitor, &gw, rollup);
            handles::force_on_this_thread(None);
        });
        for (i, role) in custom_roles.iter().enumerate() {
            assert!(
                !is_interned(role),
                "keep={keep}: arbitrary PD role {role} leaked into STRING_INTERNER"
            );
            assert!(
                series_with(
                    &rendered,
                    "smg_engine_pd_prefill_queue_reqs",
                    &format!("role=\"{role}\"")
                )
                .ends_with(&format!(" {}", i + 1)),
                "keep={keep} role={role}:\n{rendered}"
            );
        }
        assert!(
            series_with(
                &rendered,
                "smg_engine_pd_prefill_queue_reqs",
                "role=\"prefill\""
            )
            .ends_with(" 42"),
            "keep={keep}:\n{rendered}"
        );

        let clear_role = format!("pd-monitor-clear-{keep}");
        let one = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                disagg_mode: Some(clear_role.clone()),
                prefill_queue_reqs: Some(7),
                ..Default::default()
            }],
            ..Default::default()
        };
        cleared_rendered.push_str(&render_with_recorder(|| {
            handles::force_on_this_thread(Some(keep));
            let (registry, monitor) = build_monitor();
            let gw = ready_worker("http://w:1", "m");
            registry.register(Arc::clone(&gw)).unwrap();
            polled(&monitor, &gw, one);
            polled(&monitor, &gw, WorkerLoadResponse::default());
            handles::force_on_this_thread(None);
        }));
        assert!(
            !is_interned(&clear_role),
            "keep={keep}: cleared arbitrary PD role {clear_role} leaked into STRING_INTERNER"
        );
        assert!(
            series_with(
                &cleared_rendered,
                "smg_engine_pd_prefill_queue_reqs",
                &format!("role=\"{clear_role}\"")
            )
            .ends_with(" -1"),
            "keep={keep}:\n{cleared_rendered}"
        );
    }
}
