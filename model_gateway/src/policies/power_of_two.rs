//! Power-of-two choices load balancing policy

use std::{cmp::Ordering, sync::Arc};

use rand::RngExt;
use smg_worker::{identity::basic::Worker, load::state::LoadReceiver};

use super::{
    draw_eligible, get_healthy_worker_indices, LeastLoadPolicy, LoadBalancingPolicy,
    SelectWorkerInfo,
};
use crate::config::PowerOfTwoLoadMetric;

/// Power-of-two choices policy: sample two distinct healthy workers uniformly
/// and route to the one with the lower expected wait, scored exactly like
/// [`LeastLoadPolicy`] — `(queued_tokens + in-flight credit) / throughput`
/// plus the convex KV-pressure barrier. Least-load restricted to a random
/// pair: near-least-load quality at a cost that does not grow with the pool.
///
/// A pick draws its pair by rejection over the pool (`draw_eligible`): the
/// eligibility of the drawn workers alone is read, the pair's two loads are
/// scored, and nothing is allocated. A pool too thin for the draw (fewer
/// than two eligible workers, or most of them vetoed) is walked once instead,
/// which lists the eligible workers. The `LeastRequests` metric reads every
/// eligible worker's in-flight count by definition, so it walks every pick;
/// `ResidentTokens` scores every eligible worker, so it walks every pick too.
#[derive(Debug)]
pub struct PowerOfTwoPolicy {
    /// Expected-wait scorer shared with least-load: the load feed, the
    /// since-report dispatch credit and the scoring tunables.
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

/// The pair members with the fewest router in-flight requests: one of them,
/// or both when they tie. Each count is read once.
fn fewest_of_pair<'a>(workers: &[Arc<dyn Worker>], pair: &'a [usize; 2]) -> &'a [usize] {
    match workers[pair[0]].load().cmp(&workers[pair[1]].load()) {
        Ordering::Less => &pair[..1],
        Ordering::Greater => &pair[1..],
        Ordering::Equal => &pair[..],
    }
}

/// The candidates with the fewest router in-flight requests. Each count is read
/// once, in one pass (a lower count starts the list over, an equal one joins
/// it), so concurrent dispatches cannot empty the result.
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
            // The draw gave up: fewer than two eligible workers, or most of
            // the pool vetoed. Walk it once; a lone eligible worker is the
            // pick, and the pair comes from the list with an offset that
            // keeps the two apart.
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
        false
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
#[path = "../../tests/unit/policies/power_of_two/tests.rs"]
mod tests;
