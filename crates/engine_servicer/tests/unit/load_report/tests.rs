use super::*;

fn load(dp_rank: i32, running: i32, waiting: i32, usage: f64) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        token_usage: usage,
        ..Default::default()
    }
}

#[test]
fn a_ranks_figures_follow_the_snapshot_and_the_capacity() {
    let figures = RankFigures::of(&load(2, 3, 4, 0.25), 1_000);
    assert_eq!(
        (
            figures.dp_rank,
            figures.running,
            figures.waiting,
            figures.total
        ),
        (2, 3, 4, 7)
    );
    assert_eq!(figures.used_tokens, 250);
    assert_eq!(figures.usage, 0.25);
    assert_eq!(RankFigures::of(&load(0, 1, 1, 0.3334), 10).used_tokens, 3);
    assert_eq!(
        RankFigures::of(&load(0, i32::MAX, 1, 0.0), 10).total,
        i32::MAX
    );
    assert_eq!(
        RankFigures::of(&load(0, 0, 0, 2.0), i32::MAX).used_tokens,
        i32::MAX
    );
    assert_eq!(RankFigures::of(&load(0, 0, 0, -1.0), 10).used_tokens, 0);
    assert_eq!(RankFigures::of(&load(0, 0, 0, 0.5), 0).used_tokens, 0);
}

#[test]
fn rank_ids_count_from_zero() {
    assert_eq!(rank_ids(3).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(rank_ids(0).count(), 0);
}

#[test]
fn the_entries_list_the_asked_ranks_zero_fill_the_rest_in_order_and_aggregate_all() {
    let snapshot = vec![load(2, 3, 1, 0.5), load(0, 1, 0, 0.25)];
    let (entries, aggregate) = rank_entries(
        snapshot.clone(),
        |_| 1000,
        &[0, 1, 2],
        None,
        |load, figures| {
            (
                figures.dp_rank,
                figures.running,
                load.num_waiting_reqs,
                false,
            )
        },
        |rank, _| (rank, 0, 0, true),
    );
    assert_eq!(
        entries,
        vec![(0, 1, 0, false), (1, 0, 0, true), (2, 3, 1, false)]
    );
    assert_eq!(
        (aggregate.running, aggregate.waiting, aggregate.total),
        (4, 1, 5)
    );
    assert!(
        (aggregate.avg_usage - 0.25).abs() < 1e-9,
        "{}",
        aggregate.avg_usage
    );
    let (one, _) = rank_entries(
        snapshot.clone(),
        |_| 1000,
        &[0, 1, 2],
        Some(2),
        |_, f| f.dp_rank,
        |r, _| -r,
    );
    assert_eq!(one, vec![2]);
    let (silent, _) = rank_entries(
        snapshot,
        |_| 1000,
        &[0, 1, 2],
        Some(1),
        |_, f| f.dp_rank,
        |r, _| -r,
    );
    assert_eq!(silent, vec![-1]);
}

#[test]
fn the_mean_of_a_figure_over_the_entries_is_zero_with_none() {
    assert_eq!(mean(std::iter::empty()), 0.0);
    assert_eq!(mean([1.0, 2.0, 6.0].into_iter()), 3.0);
}

#[test]
fn the_aggregate_sums_the_ranks_and_averages_their_usage() {
    let aggregate = Aggregate::of([
        RankLoad {
            running: 1,
            waiting: 2,
            usage: 0.5,
        },
        RankLoad {
            running: 3,
            waiting: 4,
            usage: 0.25,
        },
    ]);
    assert_eq!(
        (aggregate.running, aggregate.waiting, aggregate.total),
        (4, 6, 10)
    );
    assert_eq!(aggregate.avg_usage, 0.375);
    let empty = Aggregate::of(std::iter::empty::<RankLoad>());
    let saturated = Aggregate::of([
        RankLoad {
            running: i32::MAX,
            waiting: i32::MAX,
            usage: 0.0,
        },
        RankLoad {
            running: 1,
            waiting: 1,
            usage: 0.0,
        },
    ]);
    assert_eq!(
        (saturated.running, saturated.waiting, saturated.total),
        (i32::MAX, i32::MAX, i32::MAX)
    );
    assert_eq!((empty.running, empty.waiting, empty.total), (0, 0, 0));
    assert_eq!(empty.avg_usage, 0.0);
}

#[test]
fn a_rank_read_alone_is_its_entry_of_the_full_answer() {
    let snapshot = vec![load(0, 1, 2, 0.5), load(2, 3, 4, 0.25)];
    let reported = |load: &SchedulerLoadSnapshot, figures: &RankFigures| {
        (
            figures.dp_rank,
            figures.max_total_num_tokens,
            Some((load.num_running_reqs, figures.waiting, figures.used_tokens)),
        )
    };
    let unreported = |rank: i32, max_total_num_tokens: i32| (rank, max_total_num_tokens, None);
    let capacity = |rank: i32| match rank {
        0 => 64_000,
        1 => 96_000,
        2 => 128_000,
        _ => 0,
    };
    let received_at = std::time::Instant::now();
    let measured_at = tokio::time::Instant::now();
    let reported_meta = ReportedSample {
        received_at,
        age: Duration::from_millis(25),
        measured_at,
    };
    for dp_rank in [None, Some(0), Some(1), Some(2), Some(3)] {
        let alone = rank_entry_with_status(
            |index| {
                snapshot
                    .iter()
                    .find(|load| u32::try_from(load.dp_rank) == Ok(index))
                    .cloned()
                    .map(|row| RankSample {
                        snapshot: row,
                        waiting_uncached_tokens: None,
                        reported: reported_meta,
                    })
            },
            capacity,
            &[0, 1, 2],
            dp_rank,
            |sample, figures| reported(&sample.snapshot, figures),
            unreported,
        );
        let (entries, _) = rank_entries(
            snapshot.clone(),
            capacity,
            &[0, 1, 2],
            dp_rank,
            reported,
            unreported,
        );
        assert_eq!(
            alone.map(|(entry, _)| entry),
            entries.first().copied(),
            "rank {dp_rank:?}"
        );
        assert_eq!(
            alone.map(|(_, meta)| meta),
            entries.first().map(|(_, _, figures)| {
                figures.is_some().then_some(SampleMeta {
                    reported: reported_meta,
                    usage_verified: true,
                })
            }),
            "sample meta for rank {dp_rank:?}"
        );
    }

    for (raw, expected_usage, expected_used, expected_verified) in [
        (1.0, 1.0, 1_000, true),
        (f64::NAN, 0.0, 0, false),
        (f64::NEG_INFINITY, 0.0, 0, false),
        (f64::INFINITY, 1.0, i32::MAX, false),
    ] {
        let entry = rank_entry_with_status(
            |_| {
                Some(RankSample {
                    snapshot: load(0, 1, 2, raw),
                    waiting_uncached_tokens: None,
                    reported: reported_meta,
                })
            },
            |_| 1_000,
            &[0],
            Some(0),
            |_, f| (f.usage, f.used_tokens),
            |_, _| (0.0, 0),
        );
        assert_eq!(
            entry,
            Some((
                (expected_usage, expected_used),
                Some(SampleMeta {
                    reported: reported_meta,
                    usage_verified: expected_verified,
                })
            ))
        );
    }

    // Push path (`LoadFromState::load_sample` + `record_with_queue`) must emit `dp_rank_count = 0`
    // for non-finite usage while preserving sample timing/age and `+Inf` overload saturation, and
    // emit `dp_rank_count = 1` for genuine finite `1.0` occupancy.
    use std::sync::Arc;

    use smg_grpc_client::{common_proto::EngineLoad, vllm_proto::SchedulerLoad};

    use crate::{
        engine_link::EngineLink,
        kv_events::{record_with_queue, LoadFromState, LoadSource, RankLoads},
    };

    struct PushProbe {
        raw: Option<f64>,
        meta: ReportedSample,
        engine: EngineLink,
    }
    impl RankLoads for PushProbe {
        fn rank_load_with_status(&self, dp_rank: Option<i32>) -> Option<(EngineLoad, Sample)> {
            let (entry, sample) = rank_entry_with_status(
                |_| {
                    self.raw.map(|raw| RankSample {
                        snapshot: load(0, 2, 1, raw),
                        waiting_uncached_tokens: None,
                        reported: self.meta,
                    })
                },
                |_| 1_000,
                &[0],
                dp_rank,
                |_, f| SchedulerLoad {
                    dp_rank: f.dp_rank,
                    num_running_reqs: f.running,
                    num_waiting_reqs: f.waiting,
                    num_used_tokens: f.used_tokens,
                    max_total_num_tokens: f.max_total_num_tokens,
                    token_usage: f.usage,
                    ..Default::default()
                },
                |r, cap| SchedulerLoad {
                    is_placeholder: true,
                    dp_rank: r,
                    max_total_num_tokens: cap,
                    ..Default::default()
                },
            )?;
            Some((record_with_queue(&entry, 0, sample), sample))
        }
        fn engine_link(&self) -> &EngineLink {
            &self.engine
        }
        fn rank_count(&self) -> usize {
            1
        }
    }

    for (raw, want_count, want_usage, want_used, want_age) in [
        (Some(1.0), Some(1), 1.0, Some(1_000), 25),
        (Some(f64::INFINITY), Some(0), 1.0, Some(i32::MAX), 25),
        (Some(f64::NAN), Some(0), 0.0, Some(0), 25),
        (Some(f64::NEG_INFINITY), Some(0), 0.0, Some(0), 25),
        (None, Some(0), 0.0, Some(0), 0),
    ] {
        let probe = Arc::new(PushProbe {
            raw,
            meta: reported_meta,
            engine: EngineLink::default(),
        });
        let pushed = LoadFromState(Arc::downgrade(&probe))
            .load_sample(Some(0))
            .expect("push sample");
        assert_eq!(pushed.record.dp_rank_count, want_count, "raw={raw:?}");
        assert_eq!(pushed.record.token_usage, want_usage, "raw={raw:?}");
        assert_eq!(pushed.record.num_used_tokens, want_used, "raw={raw:?}");
        assert_eq!(pushed.record.age_ms, want_age, "raw={raw:?}");
        assert_eq!(pushed.sampled_at, raw.map(|_| received_at));
        assert_eq!(pushed.measured_at, raw.map(|_| measured_at));
    }
}

#[test]
fn rank_entries_verified_rejects_placeholders_including_nonzero_lone_engine() {
    // A lone engine whose reported index is 1 triggers a zero-filled rank 0
    // placeholder, so the built answer (2 rows vs ranks=1) must stay unverified.
    let lone_nonzero = WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![load(1, 1, 0, 0.2)],
        ..Default::default()
    };
    let (entries, _, verified) = rank_entries_verified(
        lone_nonzero,
        |_| 1_000,
        &[0],
        None,
        |_, f| f.dp_rank,
        |r, _| -r,
    );
    assert_eq!(entries, vec![0, 1]);
    assert!(
        !verified,
        "placeholder rank 0 beside a non-zero lone engine must not be verified"
    );

    let received_at = std::time::Instant::now();
    let measured_at = tokio::time::Instant::now();
    let sample_meta = ReportedSample {
        received_at,
        age: Duration::from_millis(12),
        measured_at,
    };
    let snapshot = [load(1, 2, 0, 0.4)];
    let lookup = |index: u32| {
        snapshot
            .iter()
            .find(|row| u32::try_from(row.dp_rank) == Ok(index))
            .cloned()
            .map(|row| RankSample {
                snapshot: row,
                waiting_uncached_tokens: None,
                reported: sample_meta,
            })
    };
    assert_eq!(
        rank_entry_with_status(
            lookup,
            |_| 1_000,
            &[0, 1],
            Some(1),
            |_, f| f.dp_rank,
            |r, _| r
        ),
        Some((
            1,
            Some(SampleMeta {
                reported: sample_meta,
                usage_verified: true,
            })
        ))
    );
    assert_eq!(
        rank_entry_with_status(
            lookup,
            |_| 1_000,
            &[0, 1],
            Some(0),
            |_, f| f.dp_rank,
            |r, _| r
        ),
        Some((0, None))
    );
    assert_eq!(
        rank_entry_with_status(
            lookup,
            |_| 1_000,
            &[0, 1],
            Some(2),
            |_, f| f.dp_rank,
            |r, _| r
        ),
        None
    );
    assert_eq!(
        rank_entry_with_status(
            |_| None,
            |_| 1_000,
            &[1],
            Some(1),
            |_, f| f.dp_rank,
            |r, _| r
        ),
        Some((1, None))
    );
    assert_eq!(
        rank_entry_with_status(|_| None, |_| 1_000, &[1], None, |_, f| f.dp_rank, |r, _| r),
        Some((1, None))
    );
    assert_eq!(
        rank_entry_with_status(
            |_| None,
            |_| 1_000,
            &[1],
            Some(0),
            |_, f| f.dp_rank,
            |r, _| r
        ),
        None
    );
}

#[test]
fn rank_windows_keys_configured_and_handshake_limits_by_managed_rank_id() {
    use engine_zmq_client::{
        mock_engine::default_ready_response, protocol::handshake::EngineCoreReadyResponse, EngineId,
    };

    let lone = [ConnectedEngine {
        engine_id: EngineId::from_engine_index(1),
        ready_response: EngineCoreReadyResponse {
            data_parallel_rank: 0,
            max_num_seqs: 48,
            ..default_ready_response()
        },
    }];
    assert_eq!(rank_windows(&lone, 64, 1), BTreeMap::from([(1, 64)]));
    assert_eq!(rank_windows(&lone, 0, 1), BTreeMap::from([(1, 48)]));

    let duplicate = [
        ConnectedEngine {
            engine_id: EngineId::from(b"dup-a"),
            ready_response: EngineCoreReadyResponse {
                data_parallel_rank: 1,
                max_num_seqs: 32,
                ..default_ready_response()
            },
        },
        ConnectedEngine {
            engine_id: EngineId::from(b"dup-b"),
            ready_response: EngineCoreReadyResponse {
                data_parallel_rank: 1,
                max_num_seqs: 64,
                ..default_ready_response()
            },
        },
    ];
    assert_eq!(
        rank_windows(&duplicate[..1], 0, 1),
        BTreeMap::from([(1, 32)])
    );
    assert_eq!(rank_windows(&duplicate, 0, 1), BTreeMap::from([(1, 0)]));
    assert_eq!(rank_windows(&duplicate, 64, 2), BTreeMap::from([(1, 32)]));
    assert_eq!(rank_windows(&duplicate, 64, 1), BTreeMap::from([(1, 64)]));

    let indexed_first = [lone[0].clone(), duplicate[1].clone()];
    let opaque_first = [duplicate[1].clone(), lone[0].clone()];
    assert_eq!(
        rank_windows(&indexed_first, 0, 1),
        BTreeMap::from([(1, 48)])
    );
    assert_eq!(rank_windows(&opaque_first, 0, 1), BTreeMap::from([(1, 48)]));
}
