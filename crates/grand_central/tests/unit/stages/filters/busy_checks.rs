//! What each busy check answers of a worker's load report: one row a
//! filter as a profile writes it and a state of the report.

use super::*;
use crate::{
    document::{spec::PolicySpec, API_VERSION},
    engine::framework::Engine,
};

/// The view's report age limit in every row's document.
const MAX_REPORT_AGE_MS: u64 = 1_000;
const NOW_MICROS: u64 = 10_000_000;

const RULE: &str = "{ has-room: { used: { load.queued: 1 }, capacity_per_worker: 8 } }";

#[derive(Clone, Copy, Debug)]
enum Report {
    /// Sampled now, under every threshold of the rows: 2 queued, KV at 0.3.
    FreshUnder,
    /// Sampled now, over every threshold of the rows: 9 queued, KV at 0.9.
    FreshOver,
    Missing,
    /// The fresh report under the thresholds, sampled past the age limit.
    Stale,
}

#[derive(Debug, PartialEq, Eq)]
enum Answer {
    Keeps,
    Refuses,
}

impl Report {
    /// A ready worker whose host bits stand open, as the engine's records
    /// state a worker with no admission window and no overload veto.
    fn worker(self) -> Candidate {
        let under = LoadRow {
            running: 1,
            queued: 2,
            kv_usage_permille: 300,
            active_kv_permille: 300,
            ..LoadRow::default()
        };
        let over = LoadRow {
            queued: 9,
            kv_usage_permille: 900,
            active_kv_permille: 900,
            ..under
        };
        let (load, age_ms) = match self {
            Self::FreshUnder => (Some(under), 0),
            Self::FreshOver => (Some(over), 0),
            Self::Missing => (None, 0),
            Self::Stale => (Some(under), 2 * MAX_REPORT_AGE_MS),
        };
        Candidate {
            health: Health {
                healthy: true,
                ..Health::default()
            },
            has_capacity: true,
            has_room: true,
            load,
            load_sampled_at_micros: NOW_MICROS - age_ms * 1_000,
            ..Candidate::default()
        }
    }
}

/// The engine of one profile whose only filter is `written`.
fn profile_filtering(written: &str) -> Engine {
    let text = format!(
        "apiVersion: {API_VERSION}\nview:\n  max_report_age_ms: {MAX_REPORT_AGE_MS}\n\
         profiles:\n  default:\n    filter: [{written}]\n    pick: random\n"
    );
    let document: PolicySpec = serde_yaml::from_str(&text).expect("a well-formed document");
    document.validate().expect("the document builds")
}

#[test]
fn each_busy_check_answers_each_state_of_a_report_as_its_row_says() {
    use Answer::{Keeps, Refuses};
    use Report::{FreshOver, FreshUnder, Missing, Stale};
    let rows = [
        ("not-overloaded", FreshUnder, Keeps),
        ("not-overloaded", FreshOver, Keeps),
        ("not-overloaded", Missing, Keeps),
        ("not-overloaded", Stale, Keeps),
        ("has-capacity", FreshUnder, Keeps),
        ("has-capacity", FreshOver, Keeps),
        ("has-capacity", Missing, Keeps),
        ("has-capacity", Stale, Keeps),
        ("has-room", FreshUnder, Keeps),
        ("has-room", FreshOver, Keeps),
        ("has-room", Missing, Keeps),
        ("has-room", Stale, Keeps),
        (RULE, FreshUnder, Keeps),
        (RULE, FreshOver, Refuses),
        (RULE, Missing, Refuses),
        (RULE, Stale, Refuses),
    ];
    let facts = RequestFacts {
        now_micros: NOW_MICROS,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    for (written, report, answer) in rows {
        let engine = profile_filtering(written);
        let filters = &engine.profiles()[0].filters;
        assert_eq!(filters.len(), 1, "{written}");
        let filter = &filters[0];
        let expected_name = if written == RULE { "has-room" } else { written };
        assert_eq!(filter.name(), expected_name, "{written}");
        let worker = [report.worker()];
        let asked = if filter.keep(&facts, &worker[0], &cx) {
            Keeps
        } else {
            Refuses
        };
        let mut kept = vec![0];
        filter.retain(&facts, &worker, &cx, &mut kept);
        assert_eq!(kept.is_empty(), asked == Refuses, "{written} on {report:?}");
        assert_eq!(asked, answer, "{written} on {report:?}");
    }
}
