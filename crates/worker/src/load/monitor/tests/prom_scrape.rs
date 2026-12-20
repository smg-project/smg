use super::super::*;
use crate::test_support::WorkerMonitor;

#[test]
fn metric_derived_snapshot_has_no_absolute_token_data() {
    let resp = WorkerMonitor::single_rank(SchedulerLoadSnapshot {
        token_usage: 0.75,
        num_running_reqs: 3,
        ..Default::default()
    });
    assert!(!resp.has_absolute_token_data());
    assert_eq!(resp.total_used_tokens(), 0);
    assert_eq!(resp.effective_token_usage(), 0.75);
}

#[test]
fn real_snapshot_with_capacity_has_absolute_token_data() {
    let resp = WorkerMonitor::single_rank(SchedulerLoadSnapshot {
        max_total_num_tokens: 8192,
        num_used_tokens: 1024,
        ..Default::default()
    });
    assert!(resp.has_absolute_token_data());
    assert_eq!(resp.total_used_tokens(), 1024);
}

#[test]
fn fleet_rollup_is_not_dp_ranks() {
    // A gateway worker answers `/loads` with one entry per downstream worker, all at `dp_rank: 0`,
    // so keying by rank collapses them and the DP cache must reject the response.
    let fleet = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                worker: Some("http://a:8000".to_string()),
                max_total_num_tokens: 8192,
                num_used_tokens: 1024,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                worker: Some("http://b:8000".to_string()),
                max_total_num_tokens: 8192,
                num_used_tokens: 4096,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    assert!(fleet.has_absolute_token_data());
    assert!(!fleet.ranks_are_dp_ranks());
    assert_eq!(fleet.dp_rank_loads().len(), 1);

    let engine = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                max_total_num_tokens: 8192,
                num_used_tokens: 1024,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                max_total_num_tokens: 8192,
                num_used_tokens: 4096,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    assert!(engine.ranks_are_dp_ranks());
    assert_eq!(engine.dp_rank_loads().len(), 2);
}
