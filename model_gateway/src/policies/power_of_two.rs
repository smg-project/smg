use std::{cmp::Ordering, sync::Arc};

use rand::RngExt;
use smg_worker::{identity::basic::Worker, load::state::LoadReceiver};

use super::{
    draw_eligible, get_healthy_worker_indices, LeastLoadPolicy, LoadBalancingPolicy,
    SelectWorkerInfo,
};
use crate::config::PowerOfTwoLoadMetric;

/// Power-of-two choices: sample two distinct healthy workers uniformly and score them like
/// [`LeastLoadPolicy`]; `LeastRequests` and `ResidentTokens` walk every eligible worker on every
/// pick.
#[derive(Debug)]
pub struct PowerOfTwoPolicy {
    scorer: LeastLoadPolicy,
    load_metric: PowerOfTwoLoadMetric,
}

impl PowerOfTwoPolicy {
    pub fn new() -> Self {
        Self::with_load_metric(PowerOfTwoLoadMetric::default())
    }

    pub fn with_load_metric(load_metric: PowerOfTwoLoadMetric) -> Self {
        Self {
            scorer: LeastLoadPolicy::new(),
            load_metric,
        }
    }
}

fn fewest_of_pair<'a>(workers: &[Arc<dyn Worker>], pair: &'a [usize; 2]) -> &'a [usize] {
    match workers[pair[0]].load().cmp(&workers[pair[1]].load()) {
        Ordering::Less => &pair[..1],
        Ordering::Greater => &pair[1..],
        Ordering::Equal => &pair[..],
    }
}

/// Each count is read once (a lower one starts the list over, an equal one joins it), so
/// concurrent dispatches cannot empty the result.
fn fewest_in_flight(workers: &[Arc<dyn Worker>], candidates: &[usize]) -> Vec<usize> {
    let mut fewest = usize::MAX;
    let mut ties = Vec::new();
    for &i in candidates {
        let load = workers[i].load();
        if load < fewest {
            fewest = load;
            ties.clear();
        }
        if load == fewest {
            ties.push(i);
        }
    }
    ties
}

impl LoadBalancingPolicy for PowerOfTwoPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        if let PowerOfTwoLoadMetric::ResidentTokens { request_tokens } = self.load_metric {
            let healthy = get_healthy_worker_indices(workers, info);
            return match healthy.as_slice() {
                [] => None,
                [only] => Some(*only),
                _ => self.scorer.select_min_resident_work(
                    workers,
                    &healthy,
                    info,
                    self.name(),
                    request_tokens,
                ),
            };
        }
        if self.load_metric == PowerOfTwoLoadMetric::LeastRequests {
            let healthy = get_healthy_worker_indices(workers, info);
            return match healthy.as_slice() {
                [] => None,
                [only] => Some(*only),
                _ => {
                    let fewest = fewest_in_flight(workers, &healthy);
                    self.scorer
                        .select_min_expected_wait(workers, &fewest, info, self.name())
                }
            };
        }

        let drawn = draw_eligible(workers, info, None).and_then(|first| {
            draw_eligible(workers, info, Some(first)).map(|second| [first, second])
        });
        let pair = match drawn {
            Some(pair) => pair,
            None => {
                let healthy = get_healthy_worker_indices(workers, info);
                match healthy.as_slice() {
                    [] => return None,
                    [only] => return Some(*only),
                    _ => {
                        let mut rng = rand::rng();
                        let idx1 = rng.random_range(0..healthy.len());
                        let idx2 =
                            (idx1 + 1 + rng.random_range(0..healthy.len() - 1)) % healthy.len();
                        [healthy[idx1], healthy[idx2]]
                    }
                }
            }
        };

        let candidates: &[usize] = if self.load_metric == PowerOfTwoLoadMetric::Requests {
            fewest_of_pair(workers, &pair)
        } else {
            &pair
        };
        self.scorer
            .select_min_expected_wait(workers, candidates, info, self.name())
    }

    fn hears_request_complete(&self) -> bool {
        self.scorer.hears_request_complete()
    }

    fn name(&self) -> &'static str {
        "power_of_two"
    }

    fn set_load_receiver(&self, rx: Option<LoadReceiver>) {
        self.scorer.set_load_receiver(rx);
    }

    fn needs_backend_loads(&self) -> bool {
        true
    }

    fn remove_worker(&self, url: &str) {
        self.scorer.remove_worker(url);
    }

    fn on_request_complete(&self, worker_url: &str) {
        self.scorer.on_request_complete(worker_url);
    }

    fn reconcile_in_flight(&self, worker_url: &str, in_flight: usize) {
        self.scorer.reconcile_in_flight(worker_url, in_flight);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Default for PowerOfTwoPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
    use smg_worker::load::state::{one_rank_load, one_rank_load_reqs_only, TestFeed};

    use super::*;
    use crate::policies::test_support::{fed_pair, make_worker};

    #[test]
    fn single_worker_always_selected() {
        let policy = PowerOfTwoPolicy::new();
        let workers = vec![make_worker("http://w1:8000")];
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn requires_backend_loads() {
        // The monitor only polls for policies that ask; a regression here
        // would leave the policy permanently on the dark-pair fallback.
        assert!(PowerOfTwoPolicy::new().needs_backend_loads());
    }

    #[test]
    fn a_worker_the_snapshot_dropped_is_scored_like_its_peers() {
        let (policy, feed, workers) = fed_pair(PowerOfTwoPolicy::new());
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load(100_000, 0.2, 100.0),
        );
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );

        loads.remove("http://a:8000");
        feed.publish(&loads);
        policy.remove_worker("http://a:8000");
        let mut seen = [false; 2];
        for _ in 0..50 {
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            seen[idx] = true;
        }
        assert!(
            seen == [true, true],
            "both workers must be picked once the stale snapshot is dropped, saw {seen:?}"
        );
    }

    #[test]
    fn a_new_report_releases_the_in_flight_credit() {
        let (policy, feed, workers) = fed_pair(PowerOfTwoPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(2000, 0.2, 100.0));
        feed.publish(&loads);

        let info = SelectWorkerInfo::default();
        assert_eq!(policy.select_worker(&workers, &info), Some(0));
        // a: (1000 + 1024)/100 = 20.28s vs b: 20.11s.
        assert_eq!(policy.select_worker(&workers, &info), Some(1));
        feed.publish(&loads);
        assert_eq!(policy.select_worker(&workers, &info), Some(0));
    }

    #[test]
    fn queue_length_steers_the_pair() {
        let (policy, feed, workers) = fed_pair(PowerOfTwoPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn waiting_reqs_estimate_when_backend_reports_no_queued_tokens() {
        // A backend exposing queue depth but not queued tokens must not be
        // read as idle: its queue is estimated at waiting_reqs · mean prefill.
        let (policy, feed, workers) = fed_pair(PowerOfTwoPolicy::new());
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load_reqs_only(8, 0.2, 100.0),
        );
        loads.insert(
            "http://b:8000".to_string(),
            one_rank_load_reqs_only(0, 0.2, 100.0),
        );
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn kv_pressure_steers_when_queues_empty() {
        let (policy, feed, workers) = fed_pair(PowerOfTwoPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.8, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn missing_snapshot_scored_by_drain_time_not_raw_count() {
        let policy = PowerOfTwoPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        for _ in 0..5 {
            b.increment_load();
        }
        let workers = vec![a, b];
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.9, 0.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn dark_pair_joins_shortest_queue() {
        let policy = PowerOfTwoPolicy::new();
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        for _ in 0..5 {
            a.increment_load();
        }
        for _ in 0..3 {
            b.increment_load();
        }
        let workers = vec![a, b];
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn the_load_poll_releases_a_pick_the_router_never_dispatched() {
        let policy = PowerOfTwoPolicy::new();
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        b.increment_load();
        let workers = vec![a, b];
        for _ in 0..50 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(0)
            );
            for _ in 0..2 {
                policy.reconcile_in_flight(workers[0].url(), workers[0].load());
            }
        }
    }

    #[test]
    fn cold_start_distribution_prefers_lower_in_flight() {
        // Three dark workers with in-flight 10/5/0: every pair containing w3
        // picks w3, the {w1,w2} pair picks w2, and w1 never wins.
        let policy = PowerOfTwoPolicy::new();
        let counts = {
            let w1 = make_worker("http://w1:8000");
            let w2 = make_worker("http://w2:8000");
            let w3 = make_worker("http://w3:8000");
            for _ in 0..10 {
                w1.increment_load();
            }
            for _ in 0..5 {
                w2.increment_load();
            }
            let workers = vec![w1, w2, w3];
            let mut counts = [0usize; 3];
            for _ in 0..300 {
                let idx = policy
                    .select_worker(&workers, &SelectWorkerInfo::default())
                    .unwrap();
                counts[idx] += 1;
                policy.on_request_complete(workers[idx].url());
            }
            counts
        };
        assert_eq!(counts[0], 0, "highest-loaded worker must never win a pair");
        assert!(
            counts[2] > counts[1],
            "idle worker wins most pairs: {counts:?}"
        );
    }

    #[test]
    fn inflight_credit_water_fills_identical_workers() {
        let (policy, feed, workers) = fed_pair(PowerOfTwoPolicy::new());
        let mut loads = HashMap::new();
        for url in ["http://a:8000", "http://b:8000"] {
            loads.insert(url.to_string(), one_rank_load(1000, 0.2, 100.0));
        }
        feed.publish(&loads);

        let mut seen = [false; 2];
        for _ in 0..2 {
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            seen[idx] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "consecutive picks must spread across equal workers, saw {seen:?}"
        );
    }

    fn holding(in_flight: &[usize]) -> Vec<Arc<dyn Worker>> {
        in_flight
            .iter()
            .enumerate()
            .map(|(i, &requests)| {
                let worker = make_worker(&format!("http://w{i}:8000"));
                (0..requests).for_each(|_| worker.increment_load());
                worker
            })
            .collect()
    }

    #[test]
    fn requests_metric_prefers_fewer_in_flight_over_a_lighter_report() {
        let workers = holding(&[5, 2]);
        let mut loads = HashMap::new();
        loads.insert("http://w0:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert(
            "http://w1:8000".to_string(),
            one_rank_load(50_000, 0.1, 100.0),
        );
        let info = SelectWorkerInfo::default();

        let expected_wait = PowerOfTwoPolicy::new();
        TestFeed::attached_to(|rx| expected_wait.set_load_receiver(rx)).publish(&loads);
        assert_eq!(expected_wait.select_worker(&workers, &info), Some(0));

        let requests = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::Requests);
        TestFeed::attached_to(|rx| requests.set_load_receiver(rx)).publish(&loads);
        for _ in 0..20 {
            assert_eq!(requests.select_worker(&workers, &info), Some(1));
        }
    }

    fn resident(running: i32, resident: i64) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: running,
                num_resident_tokens: Some(resident),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn resident_tokens(request_tokens: u64) -> PowerOfTwoPolicy {
        PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::ResidentTokens { request_tokens })
    }

    #[test]
    fn resident_tokens_takes_the_least_resident_work_over_every_worker() {
        let workers = holding(&[0, 0, 0, 0]);
        let mut loads = HashMap::new();
        for (i, (running, tokens)) in [(4, 900_000), (12, 100_000), (5, 800_000), (2, 950_000)]
            .into_iter()
            .enumerate()
        {
            loads.insert(format!("http://w{i}:8000"), resident(running, tokens));
        }
        let info = SelectWorkerInfo::default();

        let tokens_only = resident_tokens(0);
        TestFeed::attached_to(|rx| tokens_only.set_load_receiver(rx)).publish(&loads);
        assert_eq!(tokens_only.select_worker(&workers, &info), Some(1));

        let with_requests = resident_tokens(100_000);
        TestFeed::attached_to(|rx| with_requests.set_load_receiver(rx)).publish(&loads);
        assert_eq!(with_requests.select_worker(&workers, &info), Some(3));
    }

    #[test]
    fn resident_tokens_counts_the_picks_of_a_dark_burst() {
        for request_tokens in [0, 100_000] {
            let policy = resident_tokens(request_tokens);
            let workers = holding(&[0, 0, 0, 0]);
            let mut hits = [0usize; 4];
            for _ in 0..8 {
                hits[policy
                    .select_worker(&workers, &SelectWorkerInfo::default())
                    .unwrap()] += 1;
            }
            assert_eq!(hits, [2, 2, 2, 2], "request_tokens {request_tokens}");
        }
    }

    #[test]
    fn resident_tokens_counts_the_picks_on_a_dark_worker_beside_a_reporting_peer() {
        for _ in 0..20 {
            let policy = resident_tokens(100_000);
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            let workers = holding(&[0, 0, 0]);
            let mut loads = HashMap::new();
            loads.insert("http://w2:8000".to_string(), resident(0, 0));
            feed.publish(&loads);
            let mut hits = [0usize; 3];
            for _ in 0..8 {
                hits[policy
                    .select_worker(&workers, &SelectWorkerInfo::default())
                    .unwrap()] += 1;
            }
            assert!(hits[0] <= 1 && hits[1] <= 1, "{hits:?}");
        }
    }

    #[test]
    fn resident_tokens_reads_the_live_count_of_a_worker_whose_report_lacks_them() {
        let policy = resident_tokens(0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = holding(&[0, 1]);
        let mut loads = HashMap::new();
        for i in 0..2 {
            loads.insert(format!("http://w{i}:8000"), one_rank_load(0, 0.1, 100.0));
        }
        feed.publish(&loads);
        for _ in 0..8 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(0)
            );
        }
    }

    #[test]
    fn resident_tokens_scores_a_worker_without_the_count_from_its_peers() {
        // w1's report predates resident tokens: it scores as the best peer
        // plus its live requests, never as idle.
        let policy = resident_tokens(0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = holding(&[2, 2]);
        let mut loads = HashMap::new();
        loads.insert("http://w0:8000".to_string(), resident(2, 500_000));
        loads.insert("http://w1:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        for _ in 0..5 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(0)
            );
        }
        let mut one_of_two = resident(2, 1_000);
        one_of_two.dp_rank_count = 2;
        loads.insert("http://w1:8000".to_string(), one_of_two);
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn least_requests_takes_the_fewest_in_flight_over_every_worker() {
        let policy = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::LeastRequests);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = holding(&[4, 5, 1, 3]);
        let mut loads = HashMap::new();
        loads.insert("http://w0:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert(
            "http://w2:8000".to_string(),
            one_rank_load(50_000, 0.1, 100.0),
        );
        feed.publish(&loads);
        for _ in 0..20 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(2)
            );
        }
    }

    #[test]
    fn a_pick_draws_its_pair_uniformly_over_the_eligible_workers_and_never_a_vetoed_one() {
        let policy = PowerOfTwoPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        for vetoed in [2, 5] {
            workers[vetoed].set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }
        let mut wins = [0usize; 8];
        for _ in 0..6_000 {
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .expect("six workers are eligible");
            wins[idx] += 1;
        }
        assert_eq!(
            wins[2] + wins[5],
            0,
            "a not-ready worker won a pick: {wins:?}"
        );
        for (idx, &count) in wins.iter().enumerate() {
            if idx != 2 && idx != 5 {
                assert!(
                    (800..=1_200).contains(&count),
                    "worker {idx} won {count} of 6,000 picks, one in six expected: {wins:?}"
                );
            }
        }
    }

    #[test]
    fn a_pool_with_one_eligible_worker_picks_it_and_a_vetoed_pool_picks_nothing() {
        let policy = PowerOfTwoPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        for vetoed in [0, 1, 3] {
            workers[vetoed].set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }
        for _ in 0..20 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(2)
            );
        }
        workers[2].set_status(openai_protocol::worker::WorkerStatus::NotReady);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            None
        );
    }

    #[test]
    fn power_of_two_prices_decode_unaccounted_requests_by_active_kv_mean() {
        use smg_worker::identity::basic::WorkerType;

        use crate::routers::common::snapshot::test_support::worker_of;

        let policy = PowerOfTwoPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = ["http://d0:1", "http://d1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..5 {
            workers[0].increment_load();
        }
        for _ in 0..4 {
            workers[1].increment_load();
        }
        let decode_load = |running: i32, active: f64| WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: false,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: running,
                max_total_num_tokens: 1_000_000,
                token_usage: 0.9,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        };
        feed.publish_with_workers(
            &workers,
            &HashMap::from([
                (workers[0].url().to_owned(), decode_load(3, 0.45)),
                (workers[1].url().to_owned(), decode_load(4, 0.60)),
            ]),
        );
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1),
            "power_of_two must avoid decode worker with 450k reported plus 2 unaccounted (300k)"
        );

        // Narrowed pair [A, B] must exclude off-pair C (600k) from the active-KV mean:
        // A=(0, 0, 2), B=(4, 40k, 4), C=(4, 600k, 4) => compared mean is 10k, so A (20k) beats B (40k).
        let trio = ["http://da:1", "http://db:2", "http://dc:3"]
            .map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..2 {
            trio[0].increment_load();
        }
        for _ in 0..4 {
            trio[1].increment_load();
            trio[2].increment_load();
        }
        let trio_policy = PowerOfTwoPolicy::new();
        let trio_feed = TestFeed::attached_to(|rx| trio_policy.set_load_receiver(rx));
        trio_feed.publish_with_workers(
            &trio,
            &HashMap::from([
                (trio[0].url().to_owned(), decode_load(0, 0.0)),
                (trio[1].url().to_owned(), decode_load(4, 0.04)),
                (trio[2].url().to_owned(), decode_load(4, 0.60)),
            ]),
        );
        assert_eq!(
            trio_policy.scorer.select_min_expected_wait(
                &trio,
                &[0, 1],
                &SelectWorkerInfo::default(),
                "power_of_two"
            ),
            Some(0),
            "undrawn peer C must not inflate compared [A, B] mean from 10k to 80k"
        );
    }
}
