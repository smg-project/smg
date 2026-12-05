use std::{
    ops::Deref,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use parking_lot::Mutex;
use serde_json::json;

use crate::{
    document::{AppliedSpec, PolicySpec, SpecError, API_VERSION},
    engine::{
        decision, decision_engine::DecisionEngine, framework, Candidate, Constraints, Engine,
        Filter, LoadRow, Pair, PoolFacts, RequestFacts, Scorer, Scratch, Target, TieBand, WorkerId,
    },
    stages::{pickers, Lifecycle, StageRegistry, DEFAULT_MEAN_PREFILL_TOKENS},
    tracking::{
        decision_guard::DecisionGuard, rank_credit::tests::take_lane, CreditedDispatches,
        DispatchCounts, DispatchCredit, Lease, Membership, Side,
    },
};

const POOL: &str = "work";
const START: u64 = 91_300;
const DELAY: u32 = 47;
const TOKENS: u32 = 317;

fn one(tokens: u32) -> CreditedDispatches {
    CreditedDispatches {
        requests: 1,
        tokens: u64::from(tokens),
        ..CreditedDispatches::default()
    }
}

#[derive(Debug)]
struct AvoidSent(Arc<DispatchCredit>);

impl Lifecycle for AvoidSent {}

impl Scorer for AvoidSent {
    fn name(&self) -> &'static str {
        "avoid-sent"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let sent = self.0.pass(facts);
        for (&row, score) in kept.iter().zip(out) {
            *score = if sent.of(&candidates[row as usize]).requests == 0 {
                1.0
            } else {
                0.0
            };
        }
        TieBand::NORMALIZED
    }
}

type Readers = Arc<Mutex<Vec<Arc<DispatchCredit>>>>;

fn catalog() -> (StageRegistry, Readers) {
    let readers = Readers::default();
    let kept = Arc::clone(&readers);
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("avoid-sent", move |build| {
            let sent = build.dispatch_credit();
            kept.lock().push(Arc::clone(&sent));
            Ok(Box::new(AvoidSent(sent)))
        })
        .expect("a free name");
    (catalog, readers)
}

fn document(limit: Option<u32>) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": { "sent_ttl_ms": limit, "score": ["avoid-sent"], "pick": "best" }
        }
    }))
    .expect("a document")
}

fn built(limit: Option<u32>) -> (Engine, Arc<DispatchCredit>) {
    counting(document(limit))
}

/// The engine of `document` over the catalog with the registered reader,
/// and the count that reader was handed.
fn counting(document: PolicySpec) -> (Engine, Arc<DispatchCredit>) {
    let (catalog, readers) = catalog();
    let engine = document
        .validate_in(&catalog, &[])
        .expect("the profile validates");
    let sent = Arc::clone(&readers.lock()[0]);
    (engine, sent)
}

/// The report delay most cases set: five milliseconds, as a profile
/// writes it and as the count's clock reads it.
const REPORT_DELAY_MS: u32 = 5;
const REPORT_DELAY: u64 = 5_000;

/// [`document`] with a report delay of `delay` milliseconds on its profile.
fn delayed(limit: Option<u32>, delay: u32) -> PolicySpec {
    let mut document = document(limit);
    document
        .profiles
        .get_mut(POOL)
        .expect("the profile")
        .sent_report_delay_ms = Some(delay);
    document
}

fn row(id: u64, dp_rank: u16) -> Candidate {
    Candidate {
        id: WorkerId(id),
        dp_rank,
        ..Candidate::default()
    }
}

fn target(row: &Candidate) -> Target {
    Target {
        id: row.id,
        dp_rank: row.dp_rank,
        ..Target::default()
    }
}

fn send(engine: &Engine, row: &Candidate, issued_micros: u64, tokens: u32) {
    engine.on_dispatched(
        &Lease {
            issued_micros,
            tokens,
            ..Lease::default()
        },
        &target(row),
        Side::Single,
        DELAY,
    );
}

fn clock(now_micros: u64) -> RequestFacts<'static> {
    RequestFacts {
        now_micros,
        ..RequestFacts::default()
    }
}

#[test]
fn a_registered_scorer_reads_the_requests_and_tokens_sent_to_each_row() {
    let (engine, sent) = built(None);
    let a = row(101, 3);
    let b = row(103, a.dp_rank);
    send(&engine, &a, START, TOKENS);

    let facts = clock(START + 700);
    let reads = sent.pass(&facts);
    assert_eq!(reads.of(&a), one(TOKENS));
    assert_eq!(reads.of(&b), CreditedDispatches::default());
    assert_eq!(sent.read(&facts, &a), one(TOKENS));
}

#[test]
fn a_pass_keeps_one_tally_map_and_a_later_pass_reads_new_rows() {
    let (engine, sent) = built(None);
    let a = row(107, 3);
    let facts = clock(START + 700);
    let pass = sent.pass(&facts);
    send(&engine, &a, START, TOKENS);
    assert_eq!(pass.of(&a), CreditedDispatches::default());
    assert_eq!(sent.pass(&facts).of(&a), one(TOKENS));
}

#[test]
fn a_send_with_no_stated_size_counts_only_as_a_request() {
    let (engine, sent) = built(None);
    let a = row(109, 5);
    send(&engine, &a, START, 0);
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            unsized_requests: 1,
            ..one(0)
        }
    );
}

/// A send of text alone states no token count, and the count keeps its
/// bytes over four as an estimate. The documents' terms read the estimate
/// as the send's tokens, and the whole read states it apart from the
/// stated tokens, beside the count of such sends. A send that states a
/// token count is counted by it. A report that reflects a send takes its
/// estimate with it.
#[test]
fn a_send_of_text_alone_counts_by_its_bytes_over_four_in_the_documents_terms() {
    let (engine, sent) = built(None);
    let mut a = row(113, 5);
    let text = |issued_micros: u64, bytes: u32| {
        let lease = Lease {
            issued_micros,
            bytes,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target(&a), Side::Single, DELAY);
    };
    text(START, 404);
    text(START + 9, 39);
    send(&engine, &a, START + 20, TOKENS);
    send(&engine, &a, START + 30, 0);
    // 404 bytes are 101 tokens and 39 bytes are 9.
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            requests: 4,
            tokens: u64::from(TOKENS),
            unsized_requests: 3,
            estimated_tokens: 110,
        }
    );
    let counts = sent.pass(&clock(0)).counts(&a);
    assert_eq!(
        counts,
        DispatchCounts {
            requests: 4,
            tokens: u64::from(TOKENS) + 110,
        }
    );
    // A stage that reads the sends one by one is handed each with its
    // stated tokens: none for a send of text.
    assert_eq!(
        instants(&sent, &clock(0), &a),
        [
            (sent_at(START), 0),
            (sent_at(START + 9), 0),
            (sent_at(START + 20), TOKENS),
            (sent_at(START + 30), 0),
        ]
    );
    // A report that reflects the first send, the text of 404 bytes.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + u64::from(DELAY);
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            requests: 3,
            tokens: u64::from(TOKENS),
            unsized_requests: 2,
            estimated_tokens: 9,
        }
    );
    assert_eq!(
        sent.pass(&clock(0)).counts(&a).tokens,
        u64::from(TOKENS) + 9
    );
}

#[test]
fn a_send_of_no_stated_size_leaves_the_count_with_its_release() {
    let (engine, sent) = built(None);
    let mut a = row(179, 5);
    send(&engine, &a, START, 0);
    send(&engine, &a, START + 9, 0);
    send(&engine, &a, START + 20, TOKENS);
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            requests: 3,
            tokens: u64::from(TOKENS),
            unsized_requests: 2,
            estimated_tokens: 0,
        }
    );
    // A report that reflects the first two sends, each of no stated size.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + 9 + u64::from(DELAY);
    assert_eq!(sent.read(&clock(0), &a), one(TOKENS));
}

#[test]
fn a_folded_send_of_no_stated_size_leaves_that_count_with_its_fold() {
    let (engine, sent) = built(None);
    let mut a = row(181, 5);
    for _ in 0..300 {
        send(&engine, &a, START, 0);
    }
    for _ in 300..8201 {
        send(&engine, &a, START + 1, 13);
    }
    // Every send counts past the bound of 8,192, the ones of no stated
    // size among them.
    let every = CreditedDispatches {
        requests: 8201,
        tokens: 7901 * 13,
        unsized_requests: 300,
        estimated_tokens: 0,
    };
    assert_eq!(sent.read(&clock(0), &a), every);
    // The row's ten oldest stand in a fold from its first read with a
    // sample, each of no stated size. A report short of them takes none.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = sent_at(START) - 1;
    assert_eq!(sent.read(&clock(0), &a), every);
    // A report sampled at their instant takes the fold and the rest of
    // that instant: every send of no stated size.
    a.load_sampled_at_micros = sent_at(START);
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            requests: 7901,
            tokens: 7901 * 13,
            ..CreditedDispatches::default()
        }
    );
}

#[test]
fn a_busy_row_counts_every_send_past_the_bound_and_hands_its_newest_one_by_one() {
    let (engine, sent) = built(None);
    let a = row(111, 3);
    for _ in 0..8037 {
        send(&engine, &a, START, 13);
    }
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            requests: 8037,
            tokens: 8037 * 13,
            ..CreditedDispatches::default()
        }
    );
    for _ in 8037..8201 {
        send(&engine, &a, START + 1, 19);
    }
    let every = CreditedDispatches {
        requests: 8201,
        tokens: 8037 * 13 + 164 * 19,
        ..CreditedDispatches::default()
    };
    assert_eq!(sent.read(&clock(0), &a), every);
    // A stage that reads the sends one by one is handed the ones the
    // row's lanes hold. The read folds the row's oldest first, as a
    // release does: the ten oldest stand in a fold, which keeps no
    // instant and no size of each, and the read hands the other 8,191.
    let handed = instants(&sent, &clock(0), &a);
    assert_eq!(handed.len(), 8191);
    let newest = handed.iter().filter(|&&(_, tokens)| tokens == 19);
    assert_eq!(newest.count(), 164);
    assert_eq!(sent.read(&clock(0), &a), every, "the read takes none");
}

#[test]
fn the_row_report_ends_sends_at_its_sample_and_earlier() {
    let (engine, sent) = built(None);
    let mut a = row(113, 3);
    let at = START + u64::from(DELAY);
    send(&engine, &a, START, TOKENS);
    a.load_sampled_at_micros = at;
    let facts = clock(at + 400);
    assert_eq!(sent.read(&facts, &a), one(TOKENS));

    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = at - 1;
    assert_eq!(sent.read(&facts, &a), one(TOKENS));
    send(&engine, &a, START + 7, 293);
    a.load_sampled_at_micros = at;
    assert_eq!(sent.read(&facts, &a), one(293));
    a.load_sampled_at_micros = at + 8;
    assert_eq!(sent.read(&facts, &a), CreditedDispatches::default());
}

#[test]
fn the_limit_ends_sends_at_its_cutoff_and_earlier() {
    let (engine, sent) = built(Some(17));
    let mut a = row(127, 3);
    let at = START + u64::from(DELAY);
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = at - 1;
    send(&engine, &a, START - 2, 281);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START + 4, 331);

    assert_eq!(sent.read(&clock(at + 17_000), &a), one(331));
    a.load_sampled_at_micros = at + 4;
    assert_eq!(
        sent.read(&clock(at + 17_001), &a),
        CreditedDispatches::default()
    );
}

#[test]
fn a_report_sampled_sooner_than_the_delay_behind_a_send_leaves_it_counted() {
    let (engine, sent) = counting(delayed(None, REPORT_DELAY_MS));
    // One row is read whole and the other by its two numbers.
    let mut rows = [row(211, 3), row(223, 3)];
    for row in &mut rows {
        send(&engine, row, START, TOKENS);
        row.load = Some(LoadRow::default());
    }
    let sent_at = START + u64::from(DELAY);
    let facts = clock(sent_at + 9_000);
    // Three milliseconds behind the send, a microsecond short of the
    // delay, and the delay itself.
    for (behind, counted) in [(3_000, 1), (REPORT_DELAY - 1, 1), (REPORT_DELAY, 0)] {
        for row in &mut rows {
            row.load_sampled_at_micros = sent_at + behind;
        }
        assert_eq!(sent.read(&facts, &rows[0]).requests, counted, "{behind}");
        let numbers = sent.pass(&facts).counts(&rows[1]);
        assert_eq!(numbers.requests, counted, "{behind}");
    }
}

#[test]
fn a_delayed_report_ends_the_sends_its_delay_reaches_and_keeps_the_newer() {
    let (engine, sent) = counting(delayed(None, REPORT_DELAY_MS));
    let mut a = row(227, 3);
    send(&engine, &a, START, 281);
    send(&engine, &a, START + 4_000, TOKENS);
    // Six milliseconds behind the first send and two behind the second.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + u64::from(DELAY) + 6_000;
    assert_eq!(sent.read(&clock(0), &a), one(TOKENS));
}

#[test]
fn a_sample_earlier_on_the_clock_than_the_delay_ends_no_send() {
    let (engine, sent) = counting(delayed(None, REPORT_DELAY_MS));
    let mut a = row(229, 3);
    send(&engine, &a, 0, TOKENS);
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = REPORT_DELAY - 2_000;
    assert_eq!(sent.read(&clock(0), &a), one(TOKENS));
}

#[test]
fn the_limit_ends_a_send_whose_report_is_too_soon_for_the_delay() {
    let (engine, sent) = counting(delayed(Some(2), REPORT_DELAY_MS));
    let mut a = row(233, 3);
    send(&engine, &a, START, TOKENS);
    let sent_at = START + u64::from(DELAY);
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = sent_at + 1_000;
    assert_eq!(sent.read(&clock(sent_at + 1_999), &a), one(TOKENS));
    assert_eq!(
        sent.read(&clock(sent_at + 2_000), &a),
        CreditedDispatches::default()
    );
}

/// A later document's count under a delay no standing count has takes a
/// copy of the standing send, and its reads release its own entries alone.
/// The standing document ends a send nine milliseconds behind it and the
/// later one five: a read under the later delay ends the send in the copy,
/// and the standing count holds it still.
#[test]
fn a_read_under_a_later_documents_other_delay_ends_a_send_in_its_copy_alone() {
    let (standing, long) = counting(delayed(None, 9));
    let mut a = row(239, 3);
    send(&standing, &a, START, TOKENS);
    let (next, short) = counting(delayed(None, REPORT_DELAY_MS));
    next.succeed(&standing);
    let facts = clock(0);
    assert_eq!(short.read(&facts, &a), one(TOKENS), "a copy of the send");
    // Six milliseconds behind the send: under the delay of nine and past
    // the delay of five.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + u64::from(DELAY) + 6_000;
    assert_eq!(short.read(&facts, &a), CreditedDispatches::default());
    assert_eq!(long.read(&facts, &a), one(TOKENS), "its own entries");
}

/// Under the same two settings a later document's count shares the standing
/// count's entries. A send the later engine records is read through the
/// standing count, and a send that a read of one releases has left the
/// other.
#[test]
fn a_later_count_under_the_standing_settings_shares_the_standing_entries() {
    let (standing, stood) = counting(delayed(None, REPORT_DELAY_MS));
    let mut a = row(281, 3);
    send(&standing, &a, START, TOKENS);
    let (next, later) = counting(delayed(None, REPORT_DELAY_MS));
    next.succeed(&standing);
    send(&next, &a, START, TOKENS);
    let facts = clock(0);
    assert_eq!(stood.read(&facts, &a).requests, 2, "the later engine's too");
    // A report past the delay, read through the later count alone.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = sent_at(START) + REPORT_DELAY;
    assert_eq!(later.read(&facts, &a), CreditedDispatches::default());
    assert_eq!(stood.credits().held(a.id), 0, "let go for both");
}

/// A copy holds each send at its instant and its size, a send of text alone
/// with its estimate, in the lane of the standing row that held it: the
/// later count reads what the standing count reads, and hands the sends
/// lane by lane as that one does. It then lets go what its own shorter
/// limit ends, and the standing count, under no limit, holds every send
/// still.
#[test]
fn a_copy_holds_each_send_at_its_instant_and_size_and_reads_under_its_own_limit() {
    let (standing, stood) = built(None);
    let a = row(283, 3);
    take_lane(0);
    send(&standing, &a, START, TOKENS);
    send(&standing, &a, START + 5_000, 0);
    take_lane(1);
    let text = Lease {
        issued_micros: START + 9,
        bytes: 404,
        ..Lease::default()
    };
    standing.on_dispatched(&text, &target(&a), Side::Single, DELAY);
    let (next, later) = built(Some(2));
    next.succeed(&standing);
    // At the clock's start no limit applies. 404 bytes are 101 tokens.
    let facts = clock(0);
    let whole = CreditedDispatches {
        requests: 3,
        tokens: u64::from(TOKENS),
        unsized_requests: 2,
        estimated_tokens: 101,
    };
    assert_eq!(later.read(&facts, &a), whole);
    // The first lane's two, then the second lane's one.
    let lane_by_lane = [
        (sent_at(START), TOKENS),
        (sent_at(START + 5_000), 0),
        (sent_at(START + 9), 0),
    ];
    assert_eq!(instants(&stood, &facts, &a), lane_by_lane);
    assert_eq!(instants(&later, &facts, &a), lane_by_lane);
    // One millisecond behind the last send and six behind the others: the
    // limit of two ends those.
    let now = clock(sent_at(START + 5_000) + 1_000);
    let last = CreditedDispatches {
        unsized_requests: 1,
        ..one(0)
    };
    assert_eq!(later.read(&now, &a), last);
    assert_eq!(
        stood.read(&now, &a),
        whole,
        "under no limit, its own entries"
    );
}

/// [`document`] with a second profile, `rest`: the engine and the counts
/// its two profiles read, `work` under the time limit `limits[0]` and
/// `rest` under `limits[1]`.
fn two_counts(limits: [Option<u32>; 2]) -> (Engine, [Arc<DispatchCredit>; 2]) {
    let stages = json!({ "score": ["avoid-sent"], "pick": "best" });
    let profile = |limit: Option<u32>| {
        let mut profile = stages.clone();
        profile["sent_ttl_ms"] = json!(limit);
        profile
    };
    let document = json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": { "work": profile(limits[0]), "rest": profile(limits[1]) },
        "bindings": [
            { "match": { "model": "m" }, "profile": "work" },
            { "match": { "model": "*" }, "profile": "rest" }
        ]
    });
    let document: PolicySpec = serde_json::from_value(document).expect("a document");
    let (catalog, readers) = catalog();
    let engine = document.validate_in(&catalog, &[]);
    let engine = engine.expect("the profiles validate");
    let readers = readers.lock();
    let under = |limit: Option<u32>| {
        let mut counts = readers.iter();
        let count = counts.find(|count| count.settings.ttl_ms == limit);
        Arc::clone(count.expect("a count under the limit"))
    };
    let counts = limits.map(under);
    (engine, counts)
}

/// A copy takes each rank from the standing count that holds the most
/// there. `work` counts a send for one millisecond and `rest` until a
/// report. `work` has let go its send to the first worker, past its limit,
/// and `rest` its send to the second, at that worker's report. A later
/// count under another limit holds both sends, each once.
#[test]
fn a_copy_takes_each_rank_from_the_standing_count_that_holds_the_most() {
    let (standing, [work, rest]) = two_counts([Some(1), None]);
    let (a, mut b) = (row(293, 3), row(307, 3));
    for to in [&a, &b] {
        send(&standing, to, START, TOKENS);
    }
    // Two milliseconds behind the sends, `work` reads the first worker.
    let later = clock(sent_at(START) + 2_000);
    assert_eq!(work.read(&later, &a), CreditedDispatches::default());
    // `rest` reads the second under a report sampled at its send.
    b.load = Some(LoadRow::default());
    b.load_sampled_at_micros = sent_at(START);
    assert_eq!(rest.read(&clock(0), &b), CreditedDispatches::default());
    let (next, copy) = built(Some(43));
    next.succeed(&standing);
    let held = [&a, &b].map(|to| copy.credits().held(to.id));
    assert_eq!(held, [1, 1], "each from the count that holds it");
}

/// A later count starts empty where no count stands, and what it held until
/// the call is let go.
#[test]
fn a_later_count_starts_empty_where_no_count_stands() {
    let unread = json!({
        "apiVersion": API_VERSION,
        "profiles": { "work": { "pick": "random" } }
    });
    let unread: PolicySpec = serde_json::from_value(unread).expect("a document");
    let standing = unread.validate().expect("a valid document");
    assert!(standing.sent_credits.is_empty(), "no stage reads the sends");
    let (next, sent) = built(None);
    let a = row(311, 3);
    send(&next, &a, START, TOKENS);
    next.succeed(&standing);
    assert_eq!(sent.read(&clock(0), &a), CreditedDispatches::default());
}

#[test]
fn a_delay_longer_than_a_u32_of_microseconds_holds_to_its_end() {
    // 705 microseconds past the most a `u32` of microseconds holds.
    const LONG_MS: u32 = 4_294_968;
    let (engine, sent) = counting(delayed(None, LONG_MS));
    let mut a = row(241, 3);
    send(&engine, &a, START, TOKENS);
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + u64::from(DELAY) + u64::from(LONG_MS) * 1000 - 1;
    assert_eq!(sent.read(&clock(0), &a), one(TOKENS));
    a.load_sampled_at_micros += 1;
    assert_eq!(sent.read(&clock(0), &a), CreditedDispatches::default());
}

/// What [`DispatchCreditPass::sends`](super::DispatchCreditPass::sends)
/// hands of `row` under `facts`: each send's instant and its stated tokens,
/// in the order handed.
fn instants(sent: &DispatchCredit, facts: &RequestFacts<'_>, row: &Candidate) -> Vec<(u64, u32)> {
    let mut handed = Vec::new();
    let each = |at_micros, tokens| handed.push((at_micros, tokens));
    sent.pass(facts).sends(row, each);
    handed
}

/// The instant the count keeps of a send whose lease was issued at
/// `issued_micros`: [`send`] reports it [`DELAY`] microseconds later.
fn sent_at(issued_micros: u64) -> u64 {
    issued_micros + u64::from(DELAY)
}

/// Of a row under its bound, the sends a stage reads one by one are the
/// sends the two numbers count, to the send, across a release: each with
/// its own instant and its stated tokens, none for a send of no stated
/// size. A report ends the sends it reaches for both reads, and the read
/// of the instants lets them go itself. Each rank of a worker hands its
/// own sends, and a row the count holds nothing of hands nothing.
#[test]
fn the_instants_read_are_the_sends_the_two_numbers_count_across_a_release() {
    let (engine, sent) = built(None);
    let mut a = row(251, 3);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START + 1, 0);
    send(&engine, &a, START + 20, 293);
    // Another rank of the worker holds a send of its own.
    let other = row(a.id.0, 7);
    send(&engine, &other, START + 40, 17);
    let facts = clock(0);
    let all = [
        (sent_at(START), TOKENS),
        (sent_at(START + 1), 0),
        (sent_at(START + 20), 293),
    ];
    assert_eq!(instants(&sent, &facts, &a), all);
    let others = [(sent_at(START + 40), 17)];
    assert_eq!(instants(&sent, &facts, &other), others);
    let counts = DispatchCounts {
        requests: 3,
        tokens: u64::from(TOKENS) + 293,
    };
    assert_eq!(sent.pass(&facts).counts(&a), counts);
    // A sample instant on a row that holds no report ends nothing.
    a.load_sampled_at_micros = sent_at(START + 1);
    assert_eq!(instants(&sent, &facts, &a), all);
    // A report that reflects the first two sends: the read of the
    // instants lets them go, with no other read ahead of it.
    a.load = Some(LoadRow::default());
    assert_eq!(instants(&sent, &facts, &a), all[2..]);
    assert_eq!(sent.credits().held_at(a.id, a.dp_rank), 1);
    let counts = DispatchCounts {
        requests: 1,
        tokens: 293,
    };
    assert_eq!(sent.pass(&facts).counts(&a), counts);
    assert!(instants(&sent, &facts, &row(257, 3)).is_empty());
}

/// The read of the instants follows the pass's rule, as the totals do.
/// Under a report delay a report sampled sooner behind a send leaves the
/// send handed, and one sampled the delay behind it ends it. The profile's
/// time limit ends a send that no report reaches.
#[test]
fn the_instants_follow_the_profiles_report_delay_and_its_time_limit() {
    let (engine, sent) = counting(delayed(None, REPORT_DELAY_MS));
    let mut a = row(263, 3);
    send(&engine, &a, START, TOKENS);
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = sent_at(START) + REPORT_DELAY - 1;
    assert_eq!(instants(&sent, &clock(0), &a), [(sent_at(START), TOKENS)]);
    a.load_sampled_at_micros += 1;
    assert!(instants(&sent, &clock(0), &a).is_empty());

    let (engine, sent) = built(Some(2));
    let a = row(269, 3);
    send(&engine, &a, START, TOKENS);
    let within = clock(sent_at(START) + 1_999);
    assert_eq!(instants(&sent, &within, &a), [(sent_at(START), TOKENS)]);
    assert!(instants(&sent, &clock(sent_at(START) + 2_000), &a).is_empty());
}

/// The sends come lane by lane as the count keeps them, oldest first
/// within a lane. Two threads' sends are not merged by instant, so a stage
/// that wants one order sorts.
#[test]
fn the_instants_come_lane_by_lane_and_oldest_first_within_a_lane() {
    let (engine, sent) = built(None);
    let a = row(271, 3);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            take_lane(0);
            // The later send is recorded first: its lane keeps the two by
            // instant.
            send(&engine, &a, START + 30, 13);
            send(&engine, &a, START, 11);
        });
        first.join().expect("the first lane's sends");
        let second = scope.spawn(|| {
            take_lane(1);
            send(&engine, &a, START + 20, 17);
        });
        second.join().expect("the second lane's send");
    });
    let handed = [
        (sent_at(START), 11),
        (sent_at(START + 30), 13),
        (sent_at(START + 20), 17),
    ];
    assert_eq!(instants(&sent, &clock(0), &a), handed);
}

/// A send reported while the instants are read is not lost. The read holds
/// every lane of the row while it calls, so the send's record waits and
/// lands behind the read: the read hands the sends that stood before it,
/// and the next read hands the new one too. The read stays in its first
/// call until the sender's thread runs, and a thousand turns of the
/// scheduler more: the send is under way while the read runs and has not
/// landed when the read goes on.
#[test]
fn a_send_reported_while_the_instants_are_read_lands_behind_the_read() {
    let (engine, sent) = built(None);
    let a = row(277, 3);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START + 3, 281);
    let entry = sent.credits().tally.load().get(&(a.id, a.dp_rank)).cloned();
    let entry = entry.expect("the row's entry");
    let facts = clock(0);
    let (started, landed) = (AtomicBool::new(false), AtomicBool::new(false));
    let (mut read, mut held, mut waited) = (Vec::new(), true, true);
    std::thread::scope(|scope| {
        let mut sender = None;
        sent.pass(&facts).sends(&a, |at_micros, tokens| {
            held &= entry.lanes_held_for_test();
            // The first call starts a send to the row on another thread.
            sender.get_or_insert_with(|| {
                let sender = scope.spawn(|| {
                    started.store(true, Ordering::Release);
                    send(&engine, &a, START + 9, 331);
                    landed.store(true, Ordering::Release);
                });
                while !started.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                (0..1_000).for_each(|_| std::thread::yield_now());
                sender
            });
            waited &= !landed.load(Ordering::Acquire);
            read.push((at_micros, tokens));
        });
    });
    assert!(held, "the read holds every lane of the row while it calls");
    assert!(waited, "the send has not landed while the read runs");
    let before = [(sent_at(START), TOKENS), (sent_at(START + 3), 281)];
    assert_eq!(read, before);
    let mut all = instants(&sent, &facts, &a);
    all.sort_unstable();
    assert_eq!(all[..2], before);
    assert_eq!(all[2..], [(sent_at(START + 9), 331)]);
    assert_eq!(sent.pass(&facts).counts(&a).requests, 3);
}

#[test]
fn the_two_number_read_says_the_requests_and_stated_tokens_of_the_whole_read() {
    let (engine, sent) = built(None);
    let a = row(331, 3);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START + 1, 0);
    send(&engine, &a, START + 2, 293);

    let facts = clock(START + 700);
    let reads = sent.pass(&facts);
    let whole = reads.of(&a);
    assert_eq!(whole.unsized_requests, 1);
    let counts = DispatchCounts {
        requests: 3,
        tokens: u64::from(TOKENS) + 293,
    };
    assert_eq!(reads.counts(&a), counts);
    assert_eq!(
        (whole.requests, whole.tokens),
        (counts.requests, counts.tokens)
    );
    assert_eq!(
        reads.counts(&row(337, a.dp_rank)),
        DispatchCounts::default()
    );
}

#[test]
fn the_two_number_read_releases_the_sends_a_report_reflects() {
    let (engine, sent) = built(None);
    let mut a = row(347, 3);
    let at = START + u64::from(DELAY);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START + 7, 293);
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = at;

    // No other read ran first: this one releases the send the report
    // reflects, and the whole read finds it gone.
    let facts = clock(at + 400);
    let later = DispatchCounts {
        requests: 1,
        tokens: 293,
    };
    assert_eq!(sent.pass(&facts).counts(&a), later);
    assert_eq!(sent.read(&facts, &a), one(293));
}

#[test]
fn a_release_leaves_a_later_send_of_no_stated_size_in_the_read_that_ran_it() {
    let (engine, sent) = built(None);
    let mut a = row(353, 5);
    send(&engine, &a, START, 0);
    send(&engine, &a, START + 9, 0);
    // A report that reflects the first send: the read that releases it
    // still counts the second, and counts it as of no stated size.
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + u64::from(DELAY);
    assert_eq!(
        sent.read(&clock(0), &a),
        CreditedDispatches {
            requests: 1,
            tokens: 0,
            unsized_requests: 1,
            estimated_tokens: 0,
        }
    );
}

#[test]
fn the_two_number_read_counts_no_send_past_the_time_limit() {
    let (engine, sent) = built(Some(17));
    let a = row(349, 3);
    let at = START + u64::from(DELAY);
    send(&engine, &a, START, TOKENS);

    let held = DispatchCounts {
        requests: 1,
        tokens: u64::from(TOKENS),
    };
    assert_eq!(sent.pass(&clock(at + 16_999)).counts(&a), held);
    assert_eq!(
        sent.pass(&clock(at + 17_000)).counts(&a),
        DispatchCounts::default()
    );
}

#[test]
fn an_unset_limit_uses_the_report_alone() {
    let (engine, sent) = built(None);
    let mut a = row(131, 3);
    let facts = clock(START + 7_300_000);
    send(&engine, &a, START, TOKENS);
    assert_eq!(sent.read(&facts, &a), one(TOKENS));
    a.load = Some(LoadRow::default());
    a.load_sampled_at_micros = START + u64::from(DELAY);
    assert_eq!(sent.read(&facts, &a), CreditedDispatches::default());
}

#[test]
fn a_clock_at_zero_or_before_the_limit_does_not_age_sends() {
    let (engine, sent) = built(Some(19));
    let a = row(137, 3);
    send(&engine, &a, 71, TOKENS);
    assert_eq!(sent.read(&clock(0), &a), one(TOKENS));
    assert_eq!(sent.read(&clock(271), &a), one(TOKENS));
}

#[test]
fn removing_a_worker_clears_its_ranks_sends() {
    let (engine, sent) = built(None);
    let a = row(139, 3);
    let other_rank = row(a.id.0, 7);
    let b = row(149, 3);
    for candidate in [&a, &other_rank, &b] {
        send(&engine, candidate, START, TOKENS);
    }
    engine.on_membership(&Membership::Removed(a.id));
    let facts = clock(0);
    let reads = sent.pass(&facts);
    assert_eq!(reads.of(&a), CreditedDispatches::default());
    assert_eq!(reads.of(&other_rank), CreditedDispatches::default());
    assert_eq!(reads.of(&b), one(TOKENS));
}

#[test]
fn a_join_drops_the_sends_told_behind_its_ids_removal() {
    let (engine, sent) = built(None);
    let a = row(139, 3);
    let b = row(149, 3);
    engine.on_membership(&Membership::Removed(a.id));
    // A request placed ahead of the removal tells its dispatch behind it.
    for candidate in [&a, &b] {
        send(&engine, candidate, START, TOKENS);
    }
    engine.on_membership(&Membership::Added(a.id));
    let facts = clock(0);
    let reads = sent.pass(&facts);
    assert_eq!(reads.of(&a), CreditedDispatches::default());
    assert_eq!(reads.of(&b), one(TOKENS));
}

/// Every word of a count that follows another reads and writes the entries
/// of the count it follows, and none of its own: a send, each of the two
/// passes' reads, the reads of a dump and a worker's removal.
#[cfg(feature = "in-process")]
#[test]
fn every_word_of_a_count_that_follows_goes_to_the_entries_of_the_count_it_follows() {
    use super::{ReportedSends, SentSettings};

    let settings = SentSettings::default();
    let followed = Arc::new(DispatchCredit::new(settings));
    let follows = DispatchCredit::new(settings);
    follows.follow(&followed);
    let reporting = |id: u64| Candidate {
        load: Some(LoadRow::default()),
        load_sampled_at_micros: START - 1,
        ..row(id, 3)
    };
    let (a, b) = (reporting(211), reporting(223));
    let lease = Lease {
        issued_micros: START,
        tokens: TOKENS,
        ..Lease::default()
    };
    let facts = clock(START + 700);

    // A send said to the count that follows is held by the count followed.
    follows.dispatched(&lease, &target(&a), Side::Single, DELAY, || true);
    assert!(follows.credits.tally.load().is_empty(), "none of its own");
    assert_eq!(followed.read(&facts, &a), one(TOKENS));

    // A send said to the count followed is read through the one that
    // follows, by each of its passes and by a dump.
    followed.dispatched(&lease, &target(&b), Side::Single, DELAY, || true);
    assert_eq!(follows.read(&facts, &b), one(TOKENS));
    assert_eq!(follows.pass(&facts).counts(&b).requests, 1);
    assert_eq!(follows.reads_unlimited().reported(&b).requests, 1);
    assert_eq!(follows.credits().held(b.id), 1);
    assert_eq!(follows.credits().held_at(b.id, b.dp_rank), 1);

    // A removal told to the count that follows lets the worker's sends go
    // from the count followed.
    follows.membership(&Membership::Removed(a.id));
    assert_eq!(followed.read(&facts, &a), CreditedDispatches::default());
    assert_eq!(followed.read(&facts, &b), one(TOKENS));
}

#[cfg_attr(
    not(feature = "in-process"),
    expect(
        dead_code,
        reason = "the cases that read it are built under `in-process`"
    )
)]
fn validated(document: &PolicySpec, catalog: &StageRegistry) -> AppliedSpec {
    let digest = document.digest().expect("a digest");
    AppliedSpec::validate_digested(document, digest, catalog, &[]).expect("the policy validates")
}

/// The first target of a held decision, as the candidate a reader is asked
/// of, whichever engine decided it.
#[cfg_attr(
    not(feature = "in-process"),
    expect(
        dead_code,
        reason = "the cases that read it are built under `in-process`"
    )
)]
fn chosen<D: Deref<Target: DecisionEngine>>(decision: &DecisionGuard<D>) -> Candidate {
    let target = decision
        .decision()
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a pick");
    row(target.id.0, target.dp_rank)
}

#[test]
fn each_side_of_a_pair_credits_its_own_rank() {
    let (engine, sent) = built(None);
    let prefill = row(151, 3);
    let decode = row(157, 7);
    let target = Target {
        pair: Some(Pair {
            decode_id: decode.id,
            decode_dp_rank: decode.dp_rank,
            ..Pair::default()
        }),
        ..target(&prefill)
    };
    let mut lease = Lease {
        issued_micros: START,
        tokens: TOKENS,
        ..Lease::default()
    };
    let facts = clock(0);
    engine.on_dispatched(&lease, &target, Side::Decode, DELAY);
    assert_eq!(sent.read(&facts, &decode), one(TOKENS));
    assert_eq!(sent.read(&facts, &prefill), CreditedDispatches::default());
    lease.tokens = 349;
    engine.on_dispatched(&lease, &target, Side::Prefill, DELAY);
    assert_eq!(sent.read(&facts, &prefill), one(349));
    assert_eq!(sent.read(&facts, &decode), one(TOKENS));
    assert_eq!(
        sent.read(&facts, &row(decode.id.0, 3)),
        CreditedDispatches::default()
    );
}

#[test]
fn a_profiles_limit_does_not_end_another_profiles_sends() {
    let (catalog, readers) = catalog();
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "profiles": {
            "brief": { "sent_ttl_ms": 23, "score": ["avoid-sent"], "pick": "best" },
            "long": { "sent_ttl_ms": 3719, "score": ["avoid-sent"], "pick": "best" }
        },
        "bindings": [{ "match": { "model": "*" }, "profiles": { "single": "brief" } }]
    }))
    .expect("a document");
    let engine = document.validate_in(&catalog, &[]).expect("validates");
    let a = row(163, 3);
    send(&engine, &a, START, TOKENS);
    let facts = clock(START + 29_000);
    let readers = readers.lock();
    assert_eq!(readers[0].read(&facts, &a), CreditedDispatches::default());
    assert_eq!(readers[1].read(&facts, &a), one(TOKENS));
}

#[test]
fn two_scorers_in_one_profile_share_one_tally() {
    let (catalog, readers) = catalog();
    let mut document = document(None);
    document
        .profiles
        .get_mut("work")
        .expect("the profile")
        .score
        .push("avoid-sent".into());
    let engine = document.validate_in(&catalog, &[]).expect("validates");
    let readers = readers.lock();
    assert!(Arc::ptr_eq(&readers[0], &readers[1]));
    let a = row(167, 3);
    send(&engine, &a, START, TOKENS);
    assert_eq!(readers[1].read(&clock(0), &a), one(TOKENS));
}

/// A profile of `least-load` under `name`, with the registered reader
/// beside it where `reader` says so.
fn load_document(name: &str, limit: Option<u32>, reader: bool) -> PolicySpec {
    let score = if reader {
        json!(["least-load", "avoid-sent"])
    } else {
        json!(["least-load"])
    };
    serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": { (name): { "sent_ttl_ms": limit, "score": score, "pick": "best" } }
    }))
    .expect("a document")
}

fn load_engine(name: &str, limit: Option<u32>) -> Engine {
    load_document(name, limit, false)
        .validate()
        .expect("the profile validates")
}

/// Two rows with equal reports, sampled ahead of every send of a case.
fn reporting() -> [Candidate; 2] {
    [(0, 191), (1, 193)].map(|(position, id)| Candidate {
        position,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: START - 1,
        ..row(id, 3)
    })
}

/// The scores of `rows` in a decision at `now_micros`, in the rows' order.
fn scores(engine: &Engine, rows: &[Candidate; 2], now_micros: u64) -> [f32; 2] {
    let pool = PoolFacts {
        pool_size: 2,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &clock(now_micros),
        &pool,
        rows,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("the rows route");
    let top = &pick.trace.top[..usize::from(pick.trace.top_len)];
    rows.each_ref().map(|row| {
        let scored = top.iter().find(|(id, _)| *id == row.id);
        scored.expect("each row is scored").1
    })
}

#[test]
fn least_load_reads_its_profiles_count_and_keeps_none_of_its_own() {
    let engine = load_engine(POOL, None);
    assert_eq!(engine.sent_credits.len(), 1);
    let rows = reporting();
    let lease = Lease {
        issued_micros: START,
        tokens: TOKENS,
        ..Lease::default()
    };
    // The counts alone hear this send: a stage with a tally of its own
    // would score the two rows alike.
    engine.dispatched_sent(&lease, &target(&rows[0]), Side::Single, DELAY, || true);
    let [sent_to, other] = scores(&engine, &rows, START + 700);
    assert!(sent_to < other, "{sent_to} against {other}");
}

#[test]
fn least_load_and_a_reader_share_one_count_and_a_send_is_counted_once() {
    let (catalog, readers) = catalog();
    let engine = load_document(POOL, None, true)
        .validate_in(&catalog, &[])
        .expect("the profile validates");
    assert_eq!(engine.sent_credits.len(), 1);
    assert!(Arc::ptr_eq(&engine.sent_credits[0], &readers.lock()[0]));
    let rows = reporting();
    send(&engine, &rows[0], START, TOKENS);
    assert_eq!(
        engine.sent_credits[0].read(&clock(0), &rows[0]),
        one(TOKENS)
    );
}

#[test]
fn least_load_prices_a_send_of_no_stated_size_at_its_mean() {
    let mut document = load_document(POOL, None, false);
    document.profiles.get_mut(POOL).expect("the profile").score =
        vec![
            serde_json::from_value(json!({ "least-load": { "mean_prefill_tokens": 701 } }))
                .expect("a stage"),
        ];
    let engine = document.validate().expect("the profile validates");
    let rows = reporting();
    send(&engine, &rows[0], START, 0);
    send(&engine, &rows[1], START, 701);
    let sent = &engine.sent_credits[0];
    assert_eq!(
        sent.read(&clock(0), &rows[0]),
        CreditedDispatches {
            unsized_requests: 1,
            ..one(0)
        }
    );
    let [unsized_send, stated] = scores(&engine, &rows, START + 700);
    assert_eq!(unsized_send, stated);
    send(&engine, &rows[1], START, 1);
    let [unsized_send, stated] = scores(&engine, &rows, START + 700);
    assert!(stated < unsized_send, "{stated} against {unsized_send}");
}

/// A send of text alone states no size to `least-load` either. The stage
/// prices it at its mean prefill and adds nothing for the text's bytes,
/// which the count keeps apart for the documents' terms.
#[test]
fn least_load_prices_a_send_of_text_alone_at_its_mean() {
    let mut document = load_document(POOL, None, false);
    document.profiles.get_mut(POOL).expect("the profile").score =
        vec![
            serde_json::from_value(json!({ "least-load": { "mean_prefill_tokens": 701 } }))
                .expect("a stage"),
        ];
    let engine = document.validate().expect("the profile validates");
    let rows = reporting();
    // 404 bytes of text: 101 by the bytes over four.
    let text = Lease {
        issued_micros: START,
        bytes: 404,
        ..Lease::default()
    };
    engine.on_dispatched(&text, &target(&rows[0]), Side::Single, DELAY);
    send(&engine, &rows[1], START, 701);
    assert_eq!(
        engine.sent_credits[0].read(&clock(0), &rows[0]),
        CreditedDispatches {
            unsized_requests: 1,
            estimated_tokens: 101,
            ..one(0)
        }
    );
    let [text_send, stated] = scores(&engine, &rows, START + 700);
    assert_eq!(text_send, stated);
}

#[test]
fn the_profiles_limit_ends_least_loads_credit() {
    let limited = load_engine(POOL, Some(17));
    let unlimited = load_engine(POOL, None);
    let rows = reporting();
    for engine in [&limited, &unlimited] {
        send(engine, &rows[0], START, TOKENS);
    }
    let ends = START + u64::from(DELAY) + 17_000;
    let [sent_to, other] = scores(&limited, &rows, ends - 1);
    assert!(sent_to < other, "{sent_to} against {other}");
    let [sent_to, other] = scores(&limited, &rows, ends);
    assert_eq!(sent_to, other);
    // With no limit the credit stands until a report reflects the send.
    let [sent_to, other] = scores(&unlimited, &rows, ends + 7_300_000);
    assert!(sent_to < other, "{sent_to} against {other}");
    let reflected = rows.map(|row| Candidate {
        load_sampled_at_micros: START + u64::from(DELAY),
        ..row
    });
    let [sent_to, other] = scores(&unlimited, &reflected, ends + 7_300_000);
    assert_eq!(sent_to, other);
}

/// [`load_engine`] under the report delay and the time limit `limit`.
fn delayed_load_engine(limit: Option<u32>) -> Engine {
    let mut document = load_document(POOL, limit, false);
    document
        .profiles
        .get_mut(POOL)
        .expect("the profile")
        .sent_report_delay_ms = Some(REPORT_DELAY_MS);
    document.validate().expect("the profile validates")
}

/// [`reporting`]'s rows, their reports sampled `behind` microseconds after
/// the send [`send`] makes of a lease issued at [`START`].
fn sampled(behind: u64) -> [Candidate; 2] {
    reporting().map(|row| Candidate {
        load_sampled_at_micros: START + u64::from(DELAY) + behind,
        ..row
    })
}

#[test]
fn the_profiles_report_delay_keeps_least_loads_credit_past_a_report_sampled_sooner() {
    let delayed = delayed_load_engine(None);
    let plain = load_engine(POOL, None);
    let rows = reporting();
    for engine in [&delayed, &plain] {
        send(engine, &rows[0], START, TOKENS);
    }
    let now = START + u64::from(DELAY) + 9_000;
    // A report three milliseconds behind the send reflects it where the
    // profile sets no delay, and leaves the credit under a delay of five.
    let [sent_to, other] = scores(&plain, &sampled(3_000), now);
    assert_eq!(sent_to, other);
    let [sent_to, other] = scores(&delayed, &sampled(3_000), now);
    assert!(sent_to < other, "{sent_to} against {other}");
    // A report five behind it ends the credit.
    let [sent_to, other] = scores(&delayed, &sampled(REPORT_DELAY), now);
    assert_eq!(sent_to, other);
}

#[test]
fn least_load_under_a_limit_and_a_delay_follows_both() {
    let engine = delayed_load_engine(Some(20));
    send(&engine, &reporting()[0], START, TOKENS);
    let sent_at = START + u64::from(DELAY);
    // A report three milliseconds behind the send: the delay keeps the
    // credit.
    let [sent_to, other] = scores(&engine, &sampled(3_000), sent_at + 4_000);
    assert!(sent_to < other, "{sent_to} against {other}");
    // The limit ends it at twenty, under the same report.
    let [sent_to, other] = scores(&engine, &sampled(3_000), sent_at + 19_999);
    assert!(sent_to < other, "{sent_to} against {other}");
    let [sent_to, other] = scores(&engine, &sampled(3_000), sent_at + 20_000);
    assert_eq!(sent_to, other);
}

#[test]
fn a_new_documents_least_load_keeps_the_sends_of_the_standing_one() {
    let standing = load_engine(POOL, None);
    let rows = reporting();
    send(&standing, &rows[0], START, TOKENS);
    let next = load_engine(POOL, None);
    next.succeed(&standing);
    let [sent_to, other] = scores(&next, &rows, START + 700);
    assert!(sent_to < other, "{sent_to} against {other}");
}

#[test]
fn least_load_under_a_new_profile_name_keeps_the_sends_under_its_settings() {
    let standing = load_engine(POOL, None);
    let rows = reporting();
    send(&standing, &rows[0], START, TOKENS);
    let next = load_engine("renamed", None);
    next.succeed(&standing);
    let [sent_to, other] = scores(&next, &rows, START + 700);
    assert!(sent_to < other, "{sent_to} against {other}");
}

#[test]
fn presence_is_asked_only_where_a_send_enters_a_rank() {
    let (engine, sent) = built(None);
    let a = row(197, 3);
    let lease = Lease {
        issued_micros: START,
        tokens: TOKENS,
        ..Lease::default()
    };
    // A rank the count does not know is asked for, and a row that left
    // enters none.
    engine.dispatched_sent(&lease, &target(&a), Side::Single, DELAY, || false);
    assert!(!sent.credits().tally.load().contains_key(&(a.id, a.dp_rank)));
    engine.dispatched_sent(&lease, &target(&a), Side::Single, DELAY, || true);
    // A rank it knows takes the send unasked.
    engine.dispatched_sent(&lease, &target(&a), Side::Single, DELAY, || {
        panic!("a known rank was asked for")
    });
    assert_eq!(sent.read(&clock(0), &a).requests, 2);
}

#[test]
fn a_limit_is_taken_where_least_load_reads_the_sends() {
    assert_eq!(load_engine(POOL, Some(71)).sent_credits.len(), 1);
}

#[test]
fn a_zero_limit_is_refused_at_the_profiles_field() {
    let (catalog, _) = catalog();
    assert_eq!(
        document(Some(0)).validate_in(&catalog, &[]).err(),
        Some(SpecError::BadField {
            path: "profiles.work.sent_ttl_ms".into(),
            value: "0".into(),
            reason: "above zero",
        })
    );
}

#[test]
fn a_limit_without_a_reader_is_refused_at_the_profiles_field() {
    let mut document = PolicySpec::preset("random").expect("a preset");
    document
        .profiles
        .get_mut("random")
        .expect("the profile")
        .sent_ttl_ms = Some(71);
    assert_eq!(
        document.validate().err(),
        Some(SpecError::BadField {
            path: "profiles.random.sent_ttl_ms".into(),
            value: "71".into(),
            reason: "a limit any stage of this profile reads",
        })
    );
}

#[test]
fn a_zero_report_delay_is_refused_at_the_profiles_field() {
    let (catalog, _) = catalog();
    assert_eq!(
        delayed(None, 0).validate_in(&catalog, &[]).err(),
        Some(SpecError::BadField {
            path: "profiles.work.sent_report_delay_ms".into(),
            value: "0".into(),
            reason: "above zero",
        })
    );
}

#[test]
fn a_report_delay_without_a_reader_is_refused_at_the_profiles_field() {
    let mut document = PolicySpec::preset("random").expect("a preset");
    document
        .profiles
        .get_mut("random")
        .expect("the profile")
        .sent_report_delay_ms = Some(71);
    assert_eq!(
        document.validate().err(),
        Some(SpecError::BadField {
            path: "profiles.random.sent_report_delay_ms".into(),
            value: "71".into(),
            reason: "a delay any stage of this profile reads",
        })
    );
}

#[test]
fn a_document_with_no_reader_keeps_no_send_tallies() {
    let engine = PolicySpec::preset("random")
        .expect("a preset")
        .validate()
        .expect("a valid document");
    assert!(engine.sent_credits.is_empty());
    send(&engine, &row(173, 3), START, TOKENS);
    assert!(engine.sent_credits.is_empty());
}

#[test]
fn an_unset_limit_leaves_a_documents_canonical_form_and_digest_intact() {
    let canonical = format!(
        r#"{{"apiVersion":"{API_VERSION}","generation":0,"profiles":{{"work":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}}}},"bindings":[]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&canonical).expect("an existing document");
    assert_eq!(
        serde_json::to_string(&document).expect("the form"),
        canonical
    );
    assert_eq!(
        document.digest().expect("a digest").to_string(),
        "sha256:5d615ed114ca79046283cd72596dd3428baa2ec110170a5bb72ea4bc525b1ade"
    );
}

#[test]
fn a_written_report_delay_stands_in_a_documents_canonical_form() {
    let canonical = format!(
        r#"{{"apiVersion":"{API_VERSION}","generation":0,"profiles":{{"work":{{"filter":["healthy"],"score":["least-load"],"pick":"best","sent_report_delay_ms":5}}}},"bindings":[]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&canonical).expect("a document");
    assert_eq!(
        serde_json::to_string(&document).expect("the form"),
        canonical
    );
    let profile = document.profiles.get(POOL).expect("the profile");
    assert_eq!(profile.sent_report_delay_ms, Some(5));
}

/// Holds `sent` to a report delay of nine milliseconds, over the two
/// sends [`send`] made `row` at [`START`]: the count a stage's factory was
/// handed is under its profile's delay, whichever kind of stage asked.
fn held_to_a_delay_of_nine(sent: &DispatchCredit, row: &Candidate) {
    let sent_at = START + u64::from(DELAY);
    let reported = |behind: u64| Candidate {
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_at + behind,
        ..*row
    };
    let facts = clock(sent_at + 9_700);
    assert_eq!(sent.read(&facts, &reported(8_999)).requests, 2);
    assert_eq!(sent.read(&facts, &reported(9_000)).requests, 0);
}

/// Keeps the rows its profile sent fewer than `most` requests.
#[derive(Debug)]
struct SentUnder {
    sent: Arc<DispatchCredit>,
    most: u32,
}

impl Filter for SentUnder {
    fn name(&self) -> &'static str {
        "sent-under"
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        self.sent.read(facts, candidate).requests < self.most
    }
}

/// A registered filter holds its profile's count of sends, as a registered
/// scorer does. The count is made where the filter's factory asks for it,
/// ahead of any scorer, so the profile's limit has its reader.
#[test]
fn a_registered_filter_reads_the_sends_of_its_profile() {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Most {
        requests: u32,
    }

    let readers = Readers::default();
    let kept = Arc::clone(&readers);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("sent-under", move |build| {
            let Most { requests } = build.params()?;
            let sent = build.dispatch_credit();
            kept.lock().push(Arc::clone(&sent));
            Ok(Box::new(SentUnder {
                sent,
                most: requests,
            }))
        })
        .expect("a free name");
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": {
                "sent_ttl_ms": 24_001,
                "sent_report_delay_ms": 9,
                "filter": [{ "sent-under": { "requests": 2 } }],
                "pick": "random"
            }
        }
    }))
    .expect("a document");
    let engine = document
        .validate_in(&catalog, &[])
        .expect("the filter reads the sends the limit ages");
    assert_eq!(engine.sent_credits.len(), 1);

    let a = row(127, 3);
    let b = row(131, a.dp_rank);
    let facts = clock(START + 700);
    let filter = &engine.profiles()[0].filters[0];
    let keeps = |row: &Candidate| filter.keep(&facts, row, &Constraints::default());
    send(&engine, &a, START, TOKENS);
    assert!(keeps(&a) && keeps(&b), "one send is under two");
    send(&engine, &a, START, TOKENS);
    assert!(!keeps(&a), "two sends are not under two");
    assert!(keeps(&b), "another row's sends are its own");
    // The count the factory was handed is the one the engine feeds.
    assert_eq!(
        readers.lock()[0].read(&facts, &a),
        CreditedDispatches {
            requests: 2,
            tokens: 2 * u64::from(TOKENS),
            ..CreditedDispatches::default()
        }
    );
    held_to_a_delay_of_nine(&readers.lock()[0], &a);
}

/// Picks the kept row its profile sent the fewest requests, the first of
/// them at a tie.
#[derive(Debug)]
struct LeastSent {
    sent: Arc<DispatchCredit>,
}

impl Lifecycle for LeastSent {}

impl framework::Picker for LeastSent {
    fn name(&self) -> &'static str {
        "least-sent"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut decision::Targets,
    ) {
        let sent = |row: &&u32| self.sent.read(facts, &candidates[**row as usize]).requests;
        if let Some(&row) = kept.iter().min_by_key(sent) {
            out.push(pickers::target_of(&candidates[row as usize]));
        }
    }
}

/// A registered picker holds its profile's count of sends, as a registered
/// filter does. A profile whose only reader of sends is its picker keeps
/// its limit: the picker is built ahead of the limit's check. The count its
/// factory was handed is the profile's own, the one the engine feeds.
#[test]
fn a_registered_picker_reads_the_sends_of_its_profile() {
    let readers = Readers::default();
    let kept = Arc::clone(&readers);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker_with("least-sent", move |build| {
            let sent = build.dispatch_credit();
            kept.lock().push(Arc::clone(&sent));
            Ok(Box::new(LeastSent { sent }))
        })
        .expect("a free name");
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": {
                "sent_ttl_ms": 24_001,
                "sent_report_delay_ms": 9,
                "filter": ["healthy"],
                "score": ["least-requests"],
                "pick": "least-sent"
            }
        }
    }))
    .expect("a document");
    let engine = document
        .validate_in(&catalog, &[])
        .expect("the picker reads the sends the limit ages");
    assert_eq!(engine.sent_credits.len(), 1);

    let a = row(127, 3);
    let facts = clock(START + 700);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START, TOKENS);
    assert_eq!(
        readers.lock()[0].read(&facts, &a),
        CreditedDispatches {
            requests: 2,
            tokens: 2 * u64::from(TOKENS),
            ..CreditedDispatches::default()
        }
    );
    held_to_a_delay_of_nine(&readers.lock()[0], &a);
}

/// [`document`] under a profile whose `prefix-affinity` writes the uncached
/// credit, beside a `least-load` whose mean prefill is `floor` where one
/// is written.
fn credited(floor: Option<u32>) -> PolicySpec {
    let load = match floor {
        Some(floor) => json!({ "least-load": { "mean_prefill_tokens": floor } }),
        None => json!("least-load"),
    };
    let prefix = json!({ "prefix-affinity": { "spill": { "uncached_credit": true } } });
    serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": { "score": ["avoid-sent", prefix, load], "pick": "best" }
        }
    }))
    .expect("a document")
}

/// One send of `tokens` to `row` on `side`, whose decision says the worker
/// holds `held` tokens of the prompt.
fn send_held(engine: &Engine, row: &Candidate, side: Side, tokens: u32, held: u32) {
    let lease = Lease {
        issued_micros: START,
        tokens,
        ..Lease::default()
    };
    engine.dispatched_held(&lease, &target(row), side, DELAY, || true, || held);
}

/// Under a profile whose `prefix-affinity` writes the uncached credit a
/// send to a worker that holds part of the prompt counts what is left to
/// prefill: the tokens stated less the tokens held, never under the mean
/// prefill of the profile's `least-load` and never over the tokens stated,
/// as the classic policy credits a pick on a holder. A send whose decision
/// states no holding counts whole.
#[test]
fn under_the_uncached_credit_a_send_to_a_holder_counts_what_is_left_to_prefill() {
    let (engine, sent) = counting(credited(Some(100)));
    assert!(sent.credits_remainder());
    let facts = clock(START + 700);
    // The worker, the tokens stated, the tokens held and the tokens counted.
    let sends = [
        (401, 1_000, 600, 400),
        (409, 1_000, 950, 100),
        (419, 1_000, 2_000, 100),
        (421, 60, 30, 60),
        (431, 1_000, 0, 1_000),
    ];
    for (id, tokens, held, counted) in sends {
        let worker = row(id, 3);
        send_held(&engine, &worker, Side::Single, tokens, held);
        assert_eq!(
            sent.read(&facts, &worker),
            one(counted),
            "{tokens} stated, {held} held"
        );
    }
}

/// A decode's send counts whole under the word: a decode worker prefills
/// nothing. A send of no stated size counts as it did too, as a request
/// each reader prices.
#[test]
fn under_the_uncached_credit_a_decodes_send_and_an_unsized_one_count_as_they_did() {
    let (engine, sent) = counting(credited(Some(100)));
    let facts = clock(START + 700);
    let (decode, plain) = (row(433, 3), row(439, 3));
    send_held(&engine, &decode, Side::Decode, 1_000, 600);
    assert_eq!(sent.read(&facts, &decode), one(1_000));
    send_held(&engine, &plain, Side::Single, 0, 600);
    assert_eq!(
        sent.read(&facts, &plain),
        CreditedDispatches {
            unsized_requests: 1,
            ..one(0)
        }
    );
}

/// The least a send to a holder counts is the mean prefill the profile's
/// `least-load` writes, and that parameter's default where it writes none.
#[test]
fn the_uncached_credits_floor_is_the_mean_prefill_of_the_profiles_least_load() {
    for (written, floor) in [(Some(100), 100), (None, DEFAULT_MEAN_PREFILL_TOKENS)] {
        let (engine, sent) = counting(credited(written));
        let worker = row(443, 3);
        send_held(&engine, &worker, Side::Single, 5_000, 4_999);
        assert_eq!(sent.read(&clock(START + 700), &worker), one(floor));
    }
}

/// A profile that does not write the word counts a send whole whatever
/// its worker holds, and its engine never asks what the worker holds: one
/// count is told in line, and two counts that both count whole are told
/// with no holding read.
#[test]
fn a_profile_without_the_uncached_credit_counts_a_send_whole_and_asks_no_holding() {
    let lease = Lease {
        issued_micros: START,
        tokens: 1_000,
        ..Lease::default()
    };
    let facts = clock(START + 700);
    let worker = row(449, 3);
    let unasked = || -> u32 { panic!("no count credits a remainder") };

    let (engine, sent) = built(None);
    assert!(!sent.credits_remainder());
    engine.dispatched_held(
        &lease,
        &target(&worker),
        Side::Single,
        DELAY,
        || true,
        unasked,
    );
    assert_eq!(sent.read(&facts, &worker), one(1_000));

    let (engine, counts) = two_counts([Some(60_000), None]);
    engine.dispatched_held(
        &lease,
        &target(&worker),
        Side::Single,
        DELAY,
        || true,
        unasked,
    );
    for count in &counts {
        assert_eq!(count.read(&facts, &worker), one(1_000));
    }
}

/// Two profiles that differ in the word read two counts, and each send is
/// told to both: the profile that writes the word counts what is left to
/// prefill, and the other the whole send. The holding is read once for
/// the send.
#[test]
fn two_profiles_that_differ_in_the_uncached_credit_read_two_counts() {
    let credited = credited(Some(100));
    let mut document = document(None);
    let work = credited.profiles.get(POOL).expect("the profile").clone();
    document.profiles.insert("credited".to_owned(), work);
    document.bindings = serde_json::from_value(json!([
        { "match": { "model": "m" }, "profile": "credited" },
        { "match": { "model": "*" }, "profile": POOL }
    ]))
    .expect("two bindings");
    let (catalog, readers) = catalog();
    let engine = document.validate_in(&catalog, &[]);
    let engine = engine.expect("the profiles validate");
    assert_eq!(engine.sent_credits.len(), 2);
    let readers = readers.lock();
    let count = |credits: bool| {
        let mut counts = readers.iter();
        let found = counts.find(|count| count.credits_remainder() == credits);
        Arc::clone(found.expect("a count of each kind"))
    };
    let worker = row(457, 3);
    let asked = std::cell::Cell::new(0);
    let lease = Lease {
        issued_micros: START,
        tokens: 1_000,
        ..Lease::default()
    };
    let holding = || {
        asked.set(asked.get() + 1);
        600
    };
    engine.dispatched_held(
        &lease,
        &target(&worker),
        Side::Single,
        DELAY,
        || true,
        holding,
    );
    let facts = clock(START + 700);
    assert_eq!(count(true).read(&facts, &worker), one(400));
    assert_eq!(count(false).read(&facts, &worker), one(1_000));
    assert_eq!(asked.get(), 1);
}

/// A host that tells the engine a dispatch itself states no holding of
/// the send's worker: under the word such a send counts whole.
#[test]
fn a_dispatch_a_host_tells_the_engine_itself_counts_whole_under_the_uncached_credit() {
    let (engine, sent) = counting(credited(Some(100)));
    let worker = row(461, 3);
    send(&engine, &worker, START, 1_000);
    assert_eq!(sent.read(&clock(START + 700), &worker), one(1_000));
}

/// An end gives back what its send put in. A count that credits a send's
/// remainder took the remainder of a send whose worker held part of the
/// prompt, and that send's end takes the remainder out of the count's
/// read of the sends in flight, and no token more. No line reads such a
/// count: a line's count sets no floor. A later document's count may
/// copy its rows, ended sends and all.
#[cfg(feature = "in-process")]
#[test]
fn an_end_gives_back_the_remainder_its_count_took() {
    use crate::tracking::dispatch_credit::SentSettings;
    let settings = SentSettings {
        uncached_floor: Some(1),
        ..SentSettings::default()
    };
    let credit = DispatchCredit::new(settings);
    let row = row(7, 0);
    let rank = (row.id, row.dp_rank);
    let lease = |issued_micros| Lease {
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    // The first send's worker holds 60 of its 100 tokens, the second's
    // none: the count takes 40 and 100.
    credit.dispatched_holding(
        &lease(START),
        &target(&row),
        Side::Single,
        DELAY,
        || true,
        60,
    );
    credit.dispatched_holding(
        &lease(START + 1),
        &target(&row),
        Side::Single,
        DELAY,
        || true,
        0,
    );
    let pass = credit.pass(&clock(START + 500));
    let counts = pass.counts(&row);
    assert_eq!(
        (counts.requests, counts.tokens),
        (2, 140),
        "what the count took"
    );
    credit.send_ended(0, rank, &lease(START), Side::Single, 60);
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (1, 100),
        "less the remainder"
    );
    credit.send_ended(0, rank, &lease(START + 1), Side::Single, 0);
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (0, 0),
        "and no token more"
    );
}

/// A send of a lease issued ahead of the generation a count takes ends
/// from is born ended: its row keeps it among its ended sends in the
/// step that takes it, and its end takes nothing. A line reads nothing
/// of it, ahead of its end and behind it.
/// A lease of that generation or a later one counts, and its end takes
/// it out.
#[cfg(feature = "in-process")]
#[test]
fn a_send_of_an_earlier_generation_reads_as_nothing_from_its_dispatch_on() {
    use crate::tracking::dispatch_credit::SentSettings;
    let credit = DispatchCredit::new(SentSettings::default());
    let row = row(7, 0);
    let rank = (row.id, row.dp_rank);
    let lease = |generation| Lease {
        generation,
        issued_micros: START,
        tokens: 100,
        ..Lease::default()
    };
    credit.ends_from(2);
    let read = || {
        let pass = credit.pass(&clock(START + 500));
        let flying = pass.flying(&row);
        (flying.requests, flying.tokens)
    };
    for generation in [1, 2] {
        let (lease, target) = (lease(generation), target(&row));
        let told = (0, 0, credit.ahead(&lease));
        credit.dispatched_from(told, &lease, &target, Side::Single, DELAY, &|| true);
    }
    assert_eq!(read(), (1, 100), "the send of the count's own generation");
    credit.send_ended(0, rank, &lease(1), Side::Single, 0);
    assert_eq!(read(), (1, 100), "the earlier one's end takes nothing");
    credit.send_ended(0, rank, &lease(2), Side::Single, 0);
    assert_eq!(read(), (0, 0));
}

/// A send that is born ended is marked on the row its record found. A
/// worker that leaves and stands again behind it is counted on a row
/// of its own: the earlier send's part is on no row of that worker, and
/// a later send to it stands whole.
#[cfg(feature = "in-process")]
#[test]
fn a_send_born_ended_marks_the_row_that_holds_it_and_no_later_one() {
    use crate::tracking::dispatch_credit::SentSettings;
    let credit = DispatchCredit::new(SentSettings::default());
    let row = row(7, 0);
    let lease = |generation, issued_micros| Lease {
        generation,
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    credit.ends_from(2);
    let (early, later) = (lease(1, START), lease(2, START + 500));
    assert!(credit.ahead(&early), "issued ahead of the count's ends");
    let told = (0, 0, true);
    credit.dispatched_from(told, &early, &target(&row), Side::Single, DELAY, &|| true);
    // The worker leaves and stands again, and a later send lays its row
    // anew.
    credit.membership_at(&Membership::Removed(row.id), &|| START + 400);
    credit.dispatched(&later, &target(&row), Side::Single, DELAY, || true);
    let pass = credit.pass(&clock(START + 600));
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (1, 100),
        "the later send stands whole"
    );
}

/// A count that takes the standing count's map over takes its notes with
/// it. A worker that a membership change named ahead of the take-over
/// stands behind its note under the next count too: the end of a send
/// decided ahead of that change takes nothing of the row that stands for
/// the worker there.
#[cfg(feature = "in-process")]
#[test]
fn a_count_that_takes_a_map_over_takes_the_notes_with_it() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = DispatchCredit::new(SentSettings::default());
    let row = row(7, 0);
    let rank = (row.id, row.dp_rank);
    let lease = |issued_micros| Lease {
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    standing.dispatched(&lease(START), &target(&row), Side::Single, DELAY, || true);
    standing.membership_at(&Membership::Removed(row.id), &|| START + 400);
    let next = DispatchCredit::new(SentSettings::default());
    next.succeed(&standing);
    // The worker stands again under the next count, and the send decided
    // ahead of its leave ends there.
    let later = lease(START + 500);
    next.dispatched(&later, &target(&row), Side::Single, DELAY, || true);
    next.send_ended(0, rank, &lease(START), Side::Single, 0);
    let pass = next.pass(&clock(START + 600));
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (1, 100),
        "the send behind the leave stands"
    );
}

/// A count that took a copy of another and is told on takes each word
/// that an older engine tells that count: a send, the end of a send
/// the copy read, and a send to a rank first heard behind the copy. A
/// second copy, taken of the first, takes each by the same rule. The
/// engine that made the copies tells each count itself, and none of
/// its words is handed on. A copy asked for again lays nothing.
#[cfg(feature = "in-process")]
#[test]
fn a_copy_that_is_told_on_takes_the_words_an_older_engine_tells_its_count() {
    use crate::tracking::dispatch_credit::SentSettings;
    let delayed = SentSettings {
        report_delay_ms: Some(60_000),
        ..SentSettings::default()
    };
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copies = [(); 2].map(|()| Arc::new(DispatchCredit::new(delayed)));
    let rows = [row(7, 0), row(8, 0)];
    let lease = |issued_micros| Lease {
        generation: 1,
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    let sent = |by: u64, count: &DispatchCredit, at: usize, issued: u64| {
        let (lease, target) = (lease(issued), target(&rows[at]));
        let told = (by, 0, false);
        count.dispatched_from(told, &lease, &target, Side::Single, DELAY, &|| true);
    };
    sent(1, &standing, 0, START);
    // The engine of the generation 2 takes two copies, the second of
    // the first, and asks for the first again.
    standing.copy_told(&copies[0], 2);
    copies[0].copy_told(&copies[1], 2);
    standing.copy_told(&copies[0], 2);
    let counts = [&standing, &copies[0], &copies[1]];
    let flying = |at: usize| {
        let read = |count: &Arc<DispatchCredit>| {
            let pass = count.pass(&clock(START + 500));
            pass.flying(&rows[at]).requests
        };
        counts.map(read)
    };
    assert_eq!(flying(0), [1, 1, 1], "each copy holds the send it read");
    // The engine of the generation 1 tells the standing count alone.
    sent(1, &standing, 0, START + 1);
    sent(1, &standing, 1, START + 2);
    assert_eq!(flying(0), [2, 2, 2], "a send told behind the copies");
    assert_eq!(flying(1), [1, 1, 1], "and one to a rank first heard there");
    let rank = (rows[0].id, 0);
    standing.send_ended(1, rank, &lease(START), Side::Single, 0);
    assert_eq!(flying(0), [1, 1, 1], "the end of a send the copies read");
    // The engine that made the copies tells each count itself.
    for count in counts {
        sent(2, count, 0, START + 3);
    }
    assert_eq!(flying(0), [2, 2, 2], "none of its sends is handed on");
    for count in counts {
        count.send_ended(2, rank, &lease(START + 1), Side::Single, 0);
    }
    assert_eq!(flying(0), [1, 1, 1], "and none of its ends");
}

/// A count of sends under no time limit, and one under a report delay
/// of `delay_ms` beside it: a line's count that takes a copy of the
/// first.
#[cfg(feature = "in-process")]
fn lined(delay_ms: u32) -> Arc<DispatchCredit> {
    use crate::tracking::dispatch_credit::SentSettings;
    Arc::new(DispatchCredit::new(SentSettings {
        report_delay_ms: Some(delay_ms),
        ..SentSettings::default()
    }))
}

/// The engine of the generation `by` tells `count` a send to the rank
/// `(7, 0)`, under a lease that the generation `of` issued at `issued`:
/// born ended where the count's cutoff says so, as an engine asks it.
#[cfg(feature = "in-process")]
fn told(by: u64, count: &DispatchCredit, of: u64, issued: u64) {
    let lease = leased(of, issued);
    let target = target(&row(7, 0));
    let told = (by, 0, count.ahead(&lease));
    count.dispatched_from(told, &lease, &target, Side::Single, DELAY, &|| true);
}

#[cfg(feature = "in-process")]
fn leased(generation: u64, issued_micros: u64) -> Lease {
    Lease {
        generation,
        issued_micros,
        tokens: 100,
        ..Lease::default()
    }
}

/// The sends in flight that a line reads of `count` on the rank
/// `(7, 0)`.
#[cfg(feature = "in-process")]
fn in_flight(count: &DispatchCredit) -> u32 {
    count.pass(&clock(START + 500)).flying(&row(7, 0)).requests
}

/// A copy of a copy takes each word that an older engine tells the
/// first count where the copy between them fell. Three lines read one
/// count, a push leaves them under three delays, and a later push
/// drops the second line. A count hands a word to every count that
/// descends from it itself, and none passes through a count between.
#[cfg(feature = "in-process")]
#[test]
fn a_copy_of_a_copy_takes_an_older_engines_words_where_the_copy_between_fell() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let (between, last) = (lined(60_000), lined(30_000));
    told(1, &standing, 1, START);
    standing.copy_told(&between, 2);
    between.copy_told(&last, 2);
    drop(between);
    assert_eq!(in_flight(&last), 1, "the last copy holds the send it read");
    told(1, &standing, 1, START + 1);
    assert_eq!(in_flight(&last), 2, "a send told behind the fall");
    let rank = (row(7, 0).id, 0);
    standing.send_ended(1, rank, &leased(1, START), Side::Single, 0);
    assert_eq!(in_flight(&last), 1, "and the end of a send it read");
}

/// A word handed on is reckoned by the cutoff of the count that takes
/// it. A copy's line is stated again: the copy reads its earlier sends
/// as ended and takes ends from that generation on. The end of an
/// earlier send, told to the standing count by an older engine, takes
/// nothing of the copy, and a late send under an earlier lease is born
/// ended there.
#[cfg(feature = "in-process")]
#[test]
fn a_word_handed_on_is_reckoned_by_the_cutoff_of_the_copy_that_takes_it() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    told(1, &standing, 1, START);
    standing.copy_told(&copy, 2);
    copy.ends_from(3);
    assert_eq!(in_flight(&copy), 0, "the earlier send reads as ended");
    told(3, &copy, 3, START + 1);
    assert_eq!(in_flight(&copy), 1, "a send of its own generation");
    let rank = (row(7, 0).id, 0);
    standing.send_ended(1, rank, &leased(1, START), Side::Single, 0);
    assert_eq!(in_flight(&copy), 1, "an earlier send's end takes nothing");
    told(1, &standing, 1, START + 2);
    assert_eq!(in_flight(&copy), 1, "and a late send under its lease");
}

/// The count told first reckons a word by its own cutoff for its own
/// row alone. A standing count's line is stated again: it reads its
/// earlier sends as ended, and the end of one takes nothing of it. A
/// copy made ahead of that still counts the send, and is handed its
/// end.
#[cfg(feature = "in-process")]
#[test]
fn an_end_that_the_standing_count_takes_nothing_of_is_handed_on_to_its_copy() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    told(1, &standing, 1, START);
    standing.copy_told(&copy, 2);
    standing.ends_from(3);
    assert_eq!(in_flight(&standing), 0, "it reads the send as ended");
    assert_eq!(in_flight(&copy), 1, "and the copy counts it still");
    let rank = (row(7, 0).id, 0);
    standing.send_ended(1, rank, &leased(1, START), Side::Single, 0);
    assert_eq!(in_flight(&copy), 0, "its end is handed on to the copy");
}

/// A send that no lease states is handed on as a lease's dispatch is:
/// a place beside an admission holds no lease, and its placement tells
/// each count its send.
#[cfg(feature = "in-process")]
#[test]
fn a_send_that_no_lease_states_is_handed_on_to_a_copy() {
    use crate::tracking::{
        dispatch_credit::SentSettings,
        rank_credit::{RankSend, SendSize},
    };
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    standing.copy_told(&copy, 2);
    let sent = |by: u64, count: &DispatchCredit, at_micros: u64| {
        let send = RankSend {
            rank: (row(7, 0).id, 0),
            at_micros,
            size: SendSize::stated(100),
            share: Default::default(),
        };
        count.sent_from(by, send, &|| true, false);
    };
    sent(1, &standing, START);
    assert_eq!(in_flight(&copy), 1, "an older engine's send is handed on");
    for count in [&standing, &copy] {
        sent(2, count, START + 1);
    }
    assert_eq!(in_flight(&copy), 2, "and the copy's own engine's is not");
}

/// A count that two pushes copy hands each word to the copies that
/// miss it, and to no other. The engine that made a copy tells it
/// itself, and so does each later one.
#[cfg(feature = "in-process")]
#[test]
fn a_count_that_two_pushes_copy_hands_each_word_to_the_copies_that_miss_it() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let (first, second) = (lined(60_000), lined(30_000));
    let read = || [&standing, &first, &second].map(|count| in_flight(count));
    told(1, &standing, 1, START);
    standing.copy_told(&first, 2);
    // The engine of the generation 2 holds the standing count and the
    // first copy, and that of the generation 4 holds all three.
    for count in [&standing, &first] {
        told(2, count, 2, START + 1);
    }
    standing.copy_told(&second, 4);
    assert_eq!(read(), [2, 2, 2], "each copy holds what it read");
    told(1, &standing, 1, START + 2);
    assert_eq!(read(), [3, 3, 3], "the oldest engine's send goes to both");
    for count in [&standing, &first] {
        told(2, count, 2, START + 3);
    }
    assert_eq!(read(), [4, 4, 4], "the first copy's engine's to the second");
    for count in [&standing, &first, &second] {
        told(4, count, 4, START + 4);
    }
    assert_eq!(read(), [5, 5, 5], "and the second copy's engine's to none");
}

/// A send that a document with no line tells reads the same in a copy
/// that takes it and in one that misses it. The first line is stated
/// over a count that the document before kept: the count takes ends
/// from that generation on, and a copy carries that with it. A call
/// that began under the document before tells its send by a road that
/// names no teller. The kept count counts it on, and its end takes
/// nothing: the bound of a word that races a push. The copy is handed
/// nothing, and a copy that is told the send reads it as born ended.
#[cfg(feature = "in-process")]
#[test]
fn a_send_that_a_document_with_no_line_tells_reads_as_ended_in_a_copy() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    standing.ends_from(1);
    standing.copy_told(&copy, 2);
    let (lease, target) = (leased(0, START), target(&row(7, 0)));
    standing.dispatched(&lease, &target, Side::Single, DELAY, &|| true);
    assert_eq!(in_flight(&standing), 1, "the kept count counts it on");
    assert_eq!(in_flight(&copy), 0, "and the copy reads nothing of it");
    told(0, &copy, 0, START);
    assert_eq!(in_flight(&copy), 0, "as it does where it is told the send");
}

#[cfg(feature = "in-process")]
mod over_lists;
