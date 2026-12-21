#[cfg(feature = "in-process")]
mod in_process {
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };

    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::{monitor::WorkerMonitor, state::LoadSnapshot},
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
        worker::{
            ConnectionMode, RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus,
        },
    };

    use super::super::*;
    use crate::{
        document::{spec::CostMargin, AppliedSpec, PolicySpec},
        engine::{
            records::{DecisionClock, Live, PoolRecords},
            view::Candidate,
            Filter,
        },
        stages::{
            cost_terms::{CostTerm, LoadField},
            filters::HasRoomRule,
            pickers::target_of,
            scorers::{LeastCost, LeastCostWithDispatches},
        },
        tracking::{
            dispatch_credit::{DispatchCredit, SentSettings},
            lease::{Lease, Side},
        },
    };

    fn make_grpc_worker(registry: &Arc<WorkerRegistry>, url: &str) -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        worker
    }

    fn send(ll: &LeastLoad, row: &Candidate, at_micros: u64, tokens: u32) {
        let lease = Lease {
            issued_micros: at_micros,
            tokens,
            ..Lease::default()
        };
        ll.on_dispatched(&lease, &target_of(row), Side::Single, 0);
    }

    fn reported_load(waiting_reqs: i32, waiting_tokens: i32, at: Instant) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(at),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: waiting_reqs,
                num_waiting_uncached_tokens: waiting_tokens,
                sampled_at: Some(at),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn placeholder_load(waiting_tokens: i32, at: Instant) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            sampled_at: Some(at),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: true,
                num_waiting_uncached_tokens: waiting_tokens,
                sampled_at: Some(at),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn write_rows(
        workers: &[Arc<dyn Worker>],
        loads: &Arc<LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) -> Vec<Candidate> {
        let spec = AppliedSpec::validate(&PolicySpec::preset("least_load").expect("preset"))
            .expect("valid");
        let records = PoolRecords::new(workers, &spec, clock);
        let live = Live::at(spec.engine(), clock, now, Some(loads), None);
        let mut rows = Vec::new();
        let (written, _) = records.write(workers, &live, &mut rows);
        written.to_vec()
    }

    #[test]
    fn placeholder_waiting_reconciles_via_max_and_stays_visible_across_gateways() {
        let registry = Arc::new(WorkerRegistry::new());
        let a = make_grpc_worker(&registry, "grpc://ph-a.invalid:50051");
        let b = make_grpc_worker(&registry, "grpc://ph-b.invalid:50051");
        let workers = [Arc::clone(&a), Arc::clone(&b)];
        let clock = DecisionClock::new();
        let base = Instant::now() + Duration::from_secs(5);
        let t_ph = base;
        let t_send = base + Duration::from_millis(50);
        let now = base + Duration::from_millis(100);

        let snap = |ph_tokens: i32, peer_tokens: i32, ph_at: Instant| {
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![
                    (a.url().to_owned(), placeholder_load(ph_tokens, ph_at)),
                    (b.url().to_owned(), reported_load(1, peer_tokens, now)),
                ],
                |url| registry.get_by_url(url),
            )
        };

        // Gateway A holds local credit of 4,000 overlapping the 4,000-token placeholder:
        // reconciled work is max(4000, 4000) = 4,000 < peer's 5,000 (not 8,000).
        let gw_a = LeastLoad::new(0.15, 1024, 2000.0);
        a.increment_load();
        let loads = snap(4_000, 5_000, t_ph);
        let rows = write_rows(&workers, &loads, &clock, now);
        send(&gw_a, &rows[0], clock.micros(t_send), 4_000);
        let mut scores = [0.0f32; 2];
        gw_a.score(&RequestFacts::default(), &rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "local credit overlapping placeholder must reconcile via max, not sum"
        );

        // Independent Gateway B holds zero local credit and still sees all 4,000 placeholder tokens.
        let gw_b = LeastLoad::new(0.15, 1024, 2000.0);
        let peer_lighter = snap(4_000, 2_000, t_ph);
        let mut peer_rows = write_rows(&workers, &peer_lighter, &clock, now);
        peer_rows[0].in_flight = 0;
        gw_b.score(&RequestFacts::default(), &peer_rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [0.0, 1.0],
            "independent gateway must still see placeholder waiting_uncached_tokens"
        );

        // Combined multi-gateway work: Gateway A holds 4,000, wire placeholder carries 7,000
        // (4,000 local + 3,000 from another gateway) -> max(4000, 7000) = 7,000.
        let combined_under = snap(7_000, 8_000, t_ph);
        let rows_under = write_rows(&workers, &combined_under, &clock, now);
        gw_a.score(&RequestFacts::default(), &rows_under, &[0, 1], &mut scores);
        assert_eq!(scores, [1.0, 0.0], "max(4000, 7000) = 7000 beats 8000");

        let combined_over = snap(7_000, 6_000, t_ph);
        let rows_over = write_rows(&workers, &combined_over, &clock, now);
        gw_a.score(&RequestFacts::default(), &rows_over, &[0, 1], &mut scores);
        assert_eq!(scores, [0.0, 1.0], "max(4000, 7000) = 7000 loses to 6000");

        // Fresh placeholder (t_ph > t_send) releases DispatchCredit while in_flight == 1:
        // unaccounted mean-request floor reconciles against placeholder instead of adding +1024.
        let fresh_snap = snap(4_000, 4_500, now);
        let fresh_rows = write_rows(&workers, &fresh_snap, &clock, now);
        gw_a.score(&RequestFacts::default(), &fresh_rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "released placeholder credit must not add unaccounted mean_prefill on top of 4000"
        );
    }

    #[tokio::test]
    async fn grouped_aged_placeholder_does_not_double_count_indexed_siblings_fresh_waiter() {
        let registry = Arc::new(WorkerRegistry::new());
        let grouped = make_grpc_worker(&registry, "grpc://grouped-a.invalid:50051");
        let peer = make_grpc_worker(&registry, "grpc://peer-b.invalid:50051");
        let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            1,
            false,
            false,
        ));
        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_secs(10);
        let t1 = t0 + Duration::from_secs(2);
        let t_send_b = t1 - Duration::from_millis(100);

        let opaque_placeholder = EngineLoad {
            waiting_uncached_tokens: Some(2_000),
            dp_rank_count: Some(0),
            age_ms: 2_000,
            ..Default::default()
        };
        let indexed_fresh = EngineLoad {
            waiting_requests: 1,
            waiting_uncached_tokens: Some(4_000),
            dp_rank_count: Some(2),
            age_ms: 0,
            ..Default::default()
        };
        let peer_load = EngineLoad {
            waiting_requests: 1,
            waiting_uncached_tokens: Some(7_000),
            dp_rank_count: Some(1),
            age_ms: 0,
            ..Default::default()
        };
        monitor.apply_pushed_load(&grouped, 0, &indexed_fresh, t1);
        monitor.apply_pushed_load(
            &grouped,
            1,
            &opaque_placeholder,
            t1 + Duration::from_millis(5),
        );
        monitor.apply_pushed_load(&peer, 0, &peer_load, t1);
        monitor.flush_pushed_for_test();

        grouped.increment_load();
        grouped.increment_load();
        let loads = monitor.load_snapshot();
        let rows = write_rows(&workers, &loads, &clock, t1 + Duration::from_millis(10));

        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        send(&ll, &rows[0], clock.micros(t0), 2_000);
        send(&ll, &rows[0], clock.micros(t_send_b), 4_000);

        let mut scores = [0.0f32; 2];
        ll.score(&RequestFacts::default(), &rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "grouped worker true work (4000 indexed + 2000 opaque = 6000) must beat peer's 7000"
        );
    }

    #[test]
    fn mixed_grouped_fresh_placeholder_keeps_reported_work_and_reconciles_sent_via_max() {
        let registry = Arc::new(WorkerRegistry::new());
        let grouped = make_grpc_worker(&registry, "grpc://mixed-b.invalid:50051");
        let peer = make_grpc_worker(&registry, "grpc://peer-c.invalid:50051");
        let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_secs(5);
        let t_send = t0 + Duration::from_millis(50);
        let t1 = t0 + Duration::from_millis(100);

        let mixed = WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            sampled_at: Some(t0),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_waiting_reqs: 1,
                    num_waiting_uncached_tokens: 2_000,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    is_placeholder: true,
                    num_waiting_uncached_tokens: 4_000,
                    sampled_at: Some(t1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        grouped.increment_load();
        grouped.increment_load();
        let ll = LeastLoad::new(0.15, 1024, 2000.0);

        // Reported rank holds 2,000; placeholder holds 4,000; retained local send is 4,000 ->
        // 2,000 + max(4,000, 4,000) = 6,000 (beats 7,000, loses to 5,000).
        let snap_7k = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), mixed.clone()),
                (peer.url().to_owned(), reported_load(1, 7_000, t1)),
            ],
            |url| registry.get_by_url(url),
        );
        let rows_7k = write_rows(&workers, &snap_7k, &clock, t1);
        send(&ll, &rows_7k[0], clock.micros(t_send), 4_000);
        let mut scores = [0.0f32; 2];
        ll.score(&RequestFacts::default(), &rows_7k, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "2000 + max(4000, 4000) = 6000 beats 7000"
        );

        let snap_5k = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), mixed),
                (peer.url().to_owned(), reported_load(1, 5_000, t1)),
            ],
            |url| registry.get_by_url(url),
        );
        let rows_5k = write_rows(&workers, &snap_5k, &clock, t1);
        ll.score(&RequestFacts::default(), &rows_5k, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [0.0, 1.0],
            "2000 + max(4000, 4000) = 6000 loses to 5000"
        );
    }

    #[test]
    fn has_room_and_least_cost_reconcile_placeholder_waiting_against_sent_tokens() {
        let registry = Arc::new(WorkerRegistry::new());
        let a = make_grpc_worker(&registry, "grpc://cost-a.invalid:50051");
        let b = make_grpc_worker(&registry, "grpc://cost-b.invalid:50051");
        let workers = [Arc::clone(&a), Arc::clone(&b)];
        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_secs(5);
        let t_send = t0 + Duration::from_millis(50);
        let now = t0 + Duration::from_millis(100);

        let loads = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (a.url().to_owned(), placeholder_load(4_000, t0)),
                (b.url().to_owned(), reported_load(1, 5_000, now)),
            ],
            |url| registry.get_by_url(url),
        );
        let rows = write_rows(&workers, &loads, &clock, now);
        let credit = Arc::new(DispatchCredit::new(SentSettings::default()));
        let lease = Lease {
            issued_micros: clock.micros(t_send),
            tokens: 4_000,
            ..Lease::default()
        };
        credit.dispatched(&lease, &target_of(&rows[0]), Side::Single, 0, || true);

        let terms = [
            (CostTerm::Load(LoadField::WaitingUncachedTokens), 1.0),
            (CostTerm::SentTokens, 1.0),
        ];
        let rule = HasRoomRule::new(&terms, 0.0, 0.0, 5_000.0, 0.0, Some(Arc::clone(&credit)));
        assert!(
            rule.keep(&RequestFacts::default(), &rows[0], &Default::default()),
            "reconciled 4000 tokens must fit inside 5000 capacity, not double-count to 8000"
        );

        let cost = LeastCost::new(Box::from(terms), CostMargin::default(), None);
        let scorer = LeastCostWithDispatches::new(cost, credit);
        let mut scores = [0.0f32; 2];
        scorer.score(&RequestFacts::default(), &rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "reconciled 4000 must beat reported 5000 in least-cost"
        );
    }

    #[test]
    fn in_process_least_load_toggles_placeholder_reconciliation_from_snapshot_flag() {
        let registry = Arc::new(WorkerRegistry::new());
        let a = make_grpc_worker(&registry, "grpc://ip-a.invalid:50051");
        let b = make_grpc_worker(&registry, "grpc://ip-b.invalid:50051");
        let workers = [Arc::clone(&a), Arc::clone(&b)];
        let clock = DecisionClock::new();
        let t0 = Instant::now() + Duration::from_secs(5);
        let t_send = t0 + Duration::from_millis(50);
        let now = t0 + Duration::from_millis(100);
        let spec = AppliedSpec::validate(&PolicySpec::preset("least_load").expect("preset"))
            .expect("valid");
        let records = PoolRecords::new(&workers, &spec, &clock);

        let ph_snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (a.url().to_owned(), placeholder_load(4_000, t0)),
                (b.url().to_owned(), reported_load(1, 5_000, now)),
            ],
            |url| registry.get_by_url(url),
        );
        let ph_live = Live::at(spec.engine(), &clock, now, Some(&ph_snap), None);
        assert!(!ph_live.no_placeholder_waiting());

        let rep_snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (a.url().to_owned(), reported_load(1, 4_000, t0)),
                (b.url().to_owned(), reported_load(1, 5_000, now)),
            ],
            |url| registry.get_by_url(url),
        );
        let rep_live = Live::at(spec.engine(), &clock, now, Some(&rep_snap), None);
        assert!(rep_live.no_placeholder_waiting());

        a.increment_load();
        let mut rows = Vec::new();
        let (ph_rows, _) = records.write(&workers, &ph_live, &mut rows);
        let ph_rows = ph_rows.to_vec();
        let (rep_rows, _) = records.write(&workers, &rep_live, &mut rows);
        let rep_rows = rep_rows.to_vec();

        let ll = LeastLoad::new(0.15, 1024, 2000.0);
        send(&ll, &ph_rows[0], clock.micros(t_send), 4_000);

        let mut scores = [0.0f32; 2];
        let ph_facts = RequestFacts {
            no_placeholder_waiting: ph_live.no_placeholder_waiting(),
            ..RequestFacts::default()
        };
        ll.score(&ph_facts, &ph_rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [1.0, 0.0],
            "placeholder snapshot reconciles 4000 via max < 5000"
        );

        let rep_facts = RequestFacts {
            no_placeholder_waiting: rep_live.no_placeholder_waiting(),
            ..RequestFacts::default()
        };
        ll.score(&rep_facts, &rep_rows, &[0, 1], &mut scores);
        assert_eq!(
            scores,
            [0.0, 1.0],
            "reported snapshot sums 4000 + 4000 = 8000 > 5000"
        );
    }
}
