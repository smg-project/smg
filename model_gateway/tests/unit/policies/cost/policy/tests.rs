use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use super::*;

fn sample_request() -> RequestInputs<'static> {
    RequestInputs {
        prompt_tokens: 128,
        block_size: 16,
        request_blocks: 8,
        avg_load: 1.0,
        prefix_hashes: None,
    }
}

fn build_candidates<'a>(urls: &'a [String], scores: &[f64]) -> Vec<CandidateInputs<'a>> {
    urls.iter()
        .zip(scores)
        .enumerate()
        .map(|(idx, (url, &effective_score))| CandidateInputs {
            idx,
            url: url.as_str(),
            device_blocks: effective_score,
            effective_score,
        })
        .collect()
}

#[derive(Debug)]
struct MinScoreFilter(f64);

impl WorkerFilter for MinScoreFilter {
    fn keep(&self, _request: &RequestInputs<'_>, candidate: &CandidateInputs<'_>) -> bool {
        candidate.effective_score >= self.0
    }
}

#[derive(Debug)]
struct MaxScoreFilter(f64);

impl WorkerFilter for MaxScoreFilter {
    fn keep(&self, _request: &RequestInputs<'_>, candidate: &CandidateInputs<'_>) -> bool {
        candidate.effective_score <= self.0
    }
}

#[derive(Debug)]
struct NegatedScoreScorer {
    calls: Arc<AtomicUsize>,
}

impl WorkerScorer for NegatedScoreScorer {
    fn score(
        &self,
        _request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        costs: &mut [f64],
    ) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        for (candidate, cost) in candidates.iter().zip(costs) {
            // Confirm buffer was freshly zeroed before scoring.
            assert_eq!(*cost, 0.0, "costs buffer must start at 0.0 on every call");
            *cost += -candidate.effective_score;
        }
    }
}

#[derive(Debug)]
struct PanickingScorer;

impl WorkerScorer for PanickingScorer {
    fn score(
        &self,
        _request: &RequestInputs<'_>,
        _candidates: &[CandidateInputs<'_>],
        costs: &mut [f64],
    ) {
        if let Some(first) = costs.first_mut() {
            *first = 42.0;
        }
        panic!("scorer panic for guard test");
    }
}

#[derive(Debug)]
struct MinCostFinalPicker;

impl WorkerPicker for MinCostFinalPicker {
    fn pick(
        &self,
        _request: &RequestInputs<'_>,
        _candidates: &[CandidateInputs<'_>],
        costs: &[f64],
    ) -> Pick {
        costs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(Pick::None, |(i, _)| Pick::Final(i))
    }
}

#[derive(Debug)]
struct TrackedGroupPicker {
    last_ptr: Arc<AtomicUsize>,
}

impl WorkerPicker for TrackedGroupPicker {
    fn pick(
        &self,
        _request: &RequestInputs<'_>,
        _candidates: &[CandidateInputs<'_>],
        costs: &[f64],
    ) -> Pick {
        let Some(&best) = costs.iter().min_by(|a, b| a.total_cmp(b)) else {
            return Pick::None;
        };
        let group: Vec<usize> = costs
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c == best).then_some(i))
            .collect();
        self.last_ptr
            .store(group.as_ptr() as usize, Ordering::Relaxed);
        Pick::Group(group)
    }
}

#[derive(Debug)]
struct AlwaysNonePicker;

impl WorkerPicker for AlwaysNonePicker {
    fn pick(
        &self,
        _request: &RequestInputs<'_>,
        _candidates: &[CandidateInputs<'_>],
        _costs: &[f64],
    ) -> Pick {
        Pick::None
    }
}

#[derive(Debug)]
struct ReentrantPicker {
    inner: WorkerSelectionPolicy,
}

impl WorkerPicker for ReentrantPicker {
    fn pick(
        &self,
        request: &RequestInputs<'_>,
        candidates: &[CandidateInputs<'_>],
        costs: &[f64],
    ) -> Pick {
        let inner_pick = self.inner.select(request, candidates);
        assert!(matches!(inner_pick, Pick::Final(_)));
        costs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(Pick::None, |(i, _)| Pick::Final(i))
    }
}

#[test]
fn select_no_filters_keeps_all_indices_and_reuses_costs_buffer() {
    let urls: Vec<String> = (0..4).map(|i| format!("http://w{i}:8000")).collect();
    let cands = build_candidates(&urls, &[1.0, 5.0, 3.0, 5.0]);
    let req = sample_request();

    let calls = Arc::new(AtomicUsize::new(0));
    let final_policy = WorkerSelectionPolicy::new(
        "test-final",
        Needs::default(),
        vec![],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::clone(&calls),
        })],
        Box::new(MinCostFinalPicker),
    );
    assert_eq!(final_policy.select(&req, &[]), Pick::None);
    assert_eq!(final_policy.select(&req, &cands), Pick::Final(1));
    let ptr_after_first = COSTS.with(|c| c.borrow().as_ptr() as usize);
    let cap_after_first = COSTS.with(|c| c.borrow().capacity());
    assert!(cap_after_first >= cands.len());

    // Second call must start with freshly zeroed costs and reuse the same TLS allocation.
    assert_eq!(final_policy.select(&req, &cands), Pick::Final(1));
    assert_eq!(
        COSTS.with(|c| c.borrow().as_ptr() as usize),
        ptr_after_first
    );
    assert_eq!(COSTS.with(|c| c.borrow().capacity()), cap_after_first);
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    let last_ptr = Arc::new(AtomicUsize::new(0));
    let group_policy = WorkerSelectionPolicy::new(
        "test-group",
        Needs::default(),
        vec![],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::clone(&calls),
        })],
        Box::new(TrackedGroupPicker {
            last_ptr: Arc::clone(&last_ptr),
        }),
    );
    match group_policy.select(&req, &cands) {
        Pick::Group(group) => {
            assert_eq!(group, vec![1, 3]);
            assert_eq!(
                group.as_ptr() as usize,
                last_ptr.load(Ordering::Relaxed),
                "unfiltered Pick::Group must return the picker's Vec without re-collecting"
            );
        }
        other => panic!("expected Pick::Group, got {other:?}"),
    }

    let none_policy = WorkerSelectionPolicy::new(
        "test-none",
        Needs::default(),
        vec![],
        vec![],
        Box::new(AlwaysNonePicker),
    );
    assert_eq!(none_policy.select(&req, &cands), Pick::None);
}

#[test]
fn select_all_candidates_kept_by_filters_preserves_indices_and_group_vec() {
    let urls: Vec<String> = (0..4).map(|i| format!("http://w{i}:8000")).collect();
    let cands = build_candidates(&urls, &[2.0, 6.0, 4.0, 6.0]);
    let req = sample_request();

    let calls = Arc::new(AtomicUsize::new(0));
    let last_ptr = Arc::new(AtomicUsize::new(0));
    let policy = WorkerSelectionPolicy::new(
        "test-all-kept",
        Needs::default(),
        vec![
            Box::new(MinScoreFilter(1.0)),
            Box::new(MaxScoreFilter(10.0)),
        ],
        vec![Box::new(NegatedScoreScorer { calls })],
        Box::new(TrackedGroupPicker {
            last_ptr: Arc::clone(&last_ptr),
        }),
    );
    match policy.select(&req, &cands) {
        Pick::Group(group) => {
            assert_eq!(group, vec![1, 3]);
            assert_eq!(
                group.as_ptr() as usize,
                last_ptr.load(Ordering::Relaxed),
                "all-kept Pick::Group must not re-allocate"
            );
        }
        other => panic!("expected Pick::Group, got {other:?}"),
    }
}

#[test]
fn select_remaps_indices_when_first_or_middle_candidates_are_rejected() {
    let urls: Vec<String> = (0..5).map(|i| format!("http://w{i}:8000")).collect();
    let req = sample_request();

    // First candidate (0) and candidate (3) rejected; best among kept [1, 2, 4] are 2 and 4.
    let cands_first_rejected = build_candidates(&urls, &[0.0, 2.0, 7.0, -1.0, 7.0]);
    let calls = Arc::new(AtomicUsize::new(0));
    let final_policy = WorkerSelectionPolicy::new(
        "test-filter-final",
        Needs::default(),
        vec![Box::new(MinScoreFilter(1.0))],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::clone(&calls),
        })],
        Box::new(MinCostFinalPicker),
    );
    assert_eq!(
        final_policy.select(&req, &cands_first_rejected),
        Pick::Final(2)
    );

    let last_ptr = Arc::new(AtomicUsize::new(0));
    let group_policy = WorkerSelectionPolicy::new(
        "test-filter-group",
        Needs::default(),
        vec![Box::new(MinScoreFilter(1.0))],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::clone(&calls),
        })],
        Box::new(TrackedGroupPicker {
            last_ptr: Arc::clone(&last_ptr),
        }),
    );
    match group_policy.select(&req, &cands_first_rejected) {
        Pick::Group(group) => {
            assert_eq!(group, vec![2, 4]);
            assert_eq!(
                group.as_ptr() as usize,
                last_ptr.load(Ordering::Relaxed),
                "filtered Pick::Group must remap in place without allocating a second Vec"
            );
        }
        other => panic!("expected Pick::Group, got {other:?}"),
    }

    // Middle candidates (1, 3) rejected; kept [0, 2, 4] with 0 and 4 tied for best.
    let cands_middle_rejected = build_candidates(&urls, &[8.0, 0.0, 3.0, 0.0, 8.0]);
    assert_eq!(
        final_policy.select(&req, &cands_middle_rejected),
        Pick::Final(0)
    );
    match group_policy.select(&req, &cands_middle_rejected) {
        Pick::Group(group) => {
            assert_eq!(group, vec![0, 4]);
            assert_eq!(group.as_ptr() as usize, last_ptr.load(Ordering::Relaxed));
        }
        other => panic!("expected Pick::Group, got {other:?}"),
    }

    // Filtered batch where picker itself returns Pick::None.
    let none_policy = WorkerSelectionPolicy::new(
        "test-filter-none",
        Needs::default(),
        vec![Box::new(MinScoreFilter(1.0))],
        vec![],
        Box::new(AlwaysNonePicker),
    );
    assert_eq!(none_policy.select(&req, &cands_middle_rejected), Pick::None);
}

#[test]
fn select_returns_none_when_all_candidates_rejected() {
    let urls: Vec<String> = (0..4).map(|i| format!("http://w{i}:8000")).collect();
    let cands = build_candidates(&urls, &[0.0, 0.5, -2.0, 0.9]);
    let req = sample_request();
    let calls = Arc::new(AtomicUsize::new(0));
    let policy = WorkerSelectionPolicy::new(
        "test-all-rejected",
        Needs::default(),
        vec![Box::new(MinScoreFilter(1.0))],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::clone(&calls),
        })],
        Box::new(MinCostFinalPicker),
    );
    assert_eq!(policy.select(&req, &cands), Pick::None);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn select_reuses_costs_up_to_cap_and_shrinks_over_cap() {
    // Dedicated thread ensures `COSTS` starts empty so capacity checks are deterministic.
    std::thread::spawn(|| {
        let req = sample_request();
        let policy = WorkerSelectionPolicy::new(
            "test-cap",
            Needs::default(),
            vec![],
            vec![Box::new(NegatedScoreScorer {
                calls: Arc::new(AtomicUsize::new(0)),
            })],
            Box::new(MinCostFinalPicker),
        );

        let urls_at_cap: Vec<String> = (0..MAX_REUSED_COSTS_CAP)
            .map(|i| format!("http://w{i}:8000"))
            .collect();
        let mut scores_at_cap = vec![1.0; MAX_REUSED_COSTS_CAP];
        scores_at_cap[MAX_REUSED_COSTS_CAP - 1] = 9.0;
        let cands_at_cap = build_candidates(&urls_at_cap, &scores_at_cap);
        assert_eq!(
            policy.select(&req, &cands_at_cap),
            Pick::Final(MAX_REUSED_COSTS_CAP - 1)
        );
        assert_eq!(
            COSTS.with(|c| c.borrow().capacity()),
            MAX_REUSED_COSTS_CAP,
            "at-cap buffer must be retained for reuse"
        );
        assert!(COSTS.with(|c| c.borrow().is_empty()));

        let over = MAX_REUSED_COSTS_CAP + 1;
        let urls_over: Vec<String> = (0..over).map(|i| format!("http://w{i}:8000")).collect();
        let mut scores_over = vec![1.0; over];
        scores_over[over - 1] = 9.0;
        let cands_over = build_candidates(&urls_over, &scores_over);
        assert_eq!(policy.select(&req, &cands_over), Pick::Final(over - 1));
        assert_eq!(
            COSTS.with(|c| c.borrow().capacity()),
            0,
            "over-cap buffer must be shrunk on return"
        );

        // Even if a scorer panics on an over-cap slice, CostsGuard::drop clears and shrinks TLS.
        let panic_policy = WorkerSelectionPolicy::new(
            "test-panic",
            Needs::default(),
            vec![],
            vec![Box::new(PanickingScorer)],
            Box::new(MinCostFinalPicker),
        );
        let res = catch_unwind(AssertUnwindSafe(|| panic_policy.select(&req, &cands_over)));
        assert!(res.is_err());
        assert_eq!(COSTS.with(|c| c.borrow().capacity()), 0);
        assert!(COSTS.with(|c| c.borrow().is_empty()));
    })
    .join()
    .expect("cap test thread");
}

#[test]
fn select_allows_reentrant_call_from_custom_picker_without_borrow_panic() {
    let urls: Vec<String> = (0..3).map(|i| format!("http://w{i}:8000")).collect();
    let cands = build_candidates(&urls, &[1.0, 4.0, 2.0]);
    let req = sample_request();
    let inner = WorkerSelectionPolicy::new(
        "inner",
        Needs::default(),
        vec![],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::new(AtomicUsize::new(0)),
        })],
        Box::new(MinCostFinalPicker),
    );
    let outer = WorkerSelectionPolicy::new(
        "outer",
        Needs::default(),
        vec![],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::new(AtomicUsize::new(0)),
        })],
        Box::new(ReentrantPicker { inner }),
    );
    assert_eq!(outer.select(&req, &cands), Pick::Final(1));
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn select_allocates_zero_bytes_on_warm_unfiltered_and_all_rejected_paths() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let probe = bytes_allocated_during(|| {
        drop(std::hint::black_box(Vec::<usize>::with_capacity(16)));
    });
    assert!(
        probe >= 16 * size_of::<usize>() as u64,
        "jemalloc thread.allocatedp probe must observe allocations, got {probe}"
    );

    let urls: Vec<String> = (0..16).map(|i| format!("http://w{i}:8000")).collect();
    let cands = build_candidates(&urls, &(1..=16).map(f64::from).collect::<Vec<_>>());
    let req = sample_request();

    let no_filter = WorkerSelectionPolicy::new(
        "alloc-no-filter",
        Needs::default(),
        vec![],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::new(AtomicUsize::new(0)),
        })],
        Box::new(MinCostFinalPicker),
    );
    // Warm the TLS costs buffer once.
    assert_eq!(no_filter.select(&req, &cands), Pick::Final(15));
    let bytes_no_filter = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert_eq!(
                std::hint::black_box(no_filter.select(&req, &cands)),
                Pick::Final(15)
            );
        }
    });
    assert_eq!(
        bytes_no_filter, 0,
        "warm no-filter select allocated {bytes_no_filter} bytes"
    );

    let all_kept = WorkerSelectionPolicy::new(
        "alloc-all-kept",
        Needs::default(),
        vec![Box::new(MinScoreFilter(1.0))],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::new(AtomicUsize::new(0)),
        })],
        Box::new(MinCostFinalPicker),
    );
    let bytes_all_kept = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert_eq!(
                std::hint::black_box(all_kept.select(&req, &cands)),
                Pick::Final(15)
            );
        }
    });
    assert_eq!(
        bytes_all_kept, 0,
        "warm all-kept select allocated {bytes_all_kept} bytes"
    );

    let all_rejected = WorkerSelectionPolicy::new(
        "alloc-all-rejected",
        Needs::default(),
        vec![Box::new(MinScoreFilter(100.0))],
        vec![],
        Box::new(MinCostFinalPicker),
    );
    let bytes_all_rejected = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert_eq!(
                std::hint::black_box(all_rejected.select(&req, &cands)),
                Pick::None
            );
        }
    });
    assert_eq!(
        bytes_all_rejected, 0,
        "all-rejected select allocated {bytes_all_rejected} bytes"
    );

    let last_ptr = Arc::new(AtomicUsize::new(0));
    let group_policy = WorkerSelectionPolicy::new(
        "alloc-group",
        Needs::default(),
        vec![Box::new(MinScoreFilter(1.0))],
        vec![Box::new(NegatedScoreScorer {
            calls: Arc::new(AtomicUsize::new(0)),
        })],
        Box::new(TrackedGroupPicker {
            last_ptr: Arc::clone(&last_ptr),
        }),
    );
    let direct_picker = TrackedGroupPicker { last_ptr };
    let direct_costs: Vec<f64> = cands.iter().map(|c| -c.effective_score).collect();
    // Warm both paths once, then verify `select` adds zero bytes beyond the picker's own Vec.
    assert_eq!(group_policy.select(&req, &cands), Pick::Group(vec![15]));
    let bytes_direct = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert_eq!(
                std::hint::black_box(direct_picker.pick(&req, &cands, &direct_costs)),
                Pick::Group(vec![15])
            );
        }
    });
    let bytes_group_select = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert_eq!(
                std::hint::black_box(group_policy.select(&req, &cands)),
                Pick::Group(vec![15])
            );
        }
    });
    assert_eq!(
        bytes_group_select,
        bytes_direct,
        "warm Pick::Group select added {} extra bytes over picker alone",
        bytes_group_select.saturating_sub(bytes_direct)
    );
}
