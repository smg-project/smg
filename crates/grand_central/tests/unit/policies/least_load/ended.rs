//! Cases of the requests that ended since a row's report. A controller tells the stage's count each
//! rank's report, by its publication number, and each request's end. The stage takes those requests
//! out of the running count of a row at its default rate, in a decision with no decode-KV view.

use std::num::NonZeroU32;

use super::*;
use crate::document::spec::{AppliedSpec, PolicySpec};

/// The report most cases tell: its number, and its sample's and its telling's microseconds.
const NUMBER: u64 = 7;
const SAMPLED: u64 = 10_000;
const TOLD: u64 = 10_400;

/// A row of `role` under the report [`NUMBER`], which states `running` requests.
fn reporting(position: u32, role: Role, running: u32) -> Candidate {
    let load = LoadRow {
        running,
        ..LoadRow::default()
    };
    Candidate {
        role,
        load: Some(load),
        load_sampled_at_micros: SAMPLED,
        load_publication: NUMBER,
        ..candidate(position, 0)
    }
}

/// A stage over a profile's count under `settings`, as a document builds it.
fn stage_under(settings: SentSettings) -> (LeastLoad, Arc<DispatchCredit>) {
    let sent = Arc::new(DispatchCredit::new(settings));
    let stage = LeastLoad::of_profile(0.15, 1_024, 1_000.0, Arc::clone(&sent));
    (stage, sent)
}

fn built() -> (LeastLoad, Arc<DispatchCredit>) {
    stage_under(SentSettings::default())
}

fn send(sent: &DispatchCredit, row: &Candidate, sent_micros: u64) {
    let lease = Lease {
        issued_micros: sent_micros,
        tokens: 1_024,
        ..Lease::default()
    };
    sent.dispatched(&lease, &target_of(row), Side::Single, 0, || true);
}

fn rank(row: &Candidate) -> (WorkerId, u16) {
    (row.id, row.dp_rank)
}

/// One send to `row` that its report reflects, and the telling of that report.
fn sent_and_told(sent: &DispatchCredit, row: &Candidate) {
    send(sent, row, SAMPLED - 1_000);
    sent.reported(rank(row), NUMBER, || SAMPLED, TOLD);
}

/// The end, behind the telling, of a request `row`'s report reflects.
fn ended(sent: &DispatchCredit, row: &Candidate) {
    sent.completed(rank(row), SAMPLED - 1_000, TOLD + 100);
}

fn scores_at(stage: &LeastLoad, pool: &[Candidate], facts: &RequestFacts<'_>) -> Vec<f32> {
    let mut scores = vec![0.0; pool.len()];
    stage.score(facts, pool, &kept(pool.len() as u32), &mut scores);
    scores
}

fn scores(stage: &LeastLoad, pool: &[Candidate]) -> Vec<f32> {
    scores_at(stage, pool, &RequestFacts::default())
}

/// The rows as the walk prices them, where the stage is asked for a front of all of them.
fn walked(stage: &LeastLoad, pool: &[Candidate]) -> Vec<f32> {
    let rows = kept(pool.len() as u32);
    let mut scores = vec![0.0; pool.len()];
    stage.score_front(&RequestFacts::default(), pool, &rows, &rows, &mut scores);
    scores
}

/// A worker whose report still counts a request that ended costs what an idle worker costs: an
/// aggregated worker, and a decoder priced by its counts. Ahead of the end's word it costs more.
#[test]
fn a_worker_whose_one_request_ended_costs_what_an_idle_worker_costs() {
    for role in [Role::Single, Role::Decode] {
        let pool = [
            reporting(0, role, 1),
            reporting(1, role, 1),
            reporting(2, role, 0),
        ];
        let (stage, sent) = built();
        sent_and_told(&sent, &pool[0]);
        assert_eq!(scores(&stage, &pool[..2]), [1.0, 1.0], "{role:?}");
        assert_eq!(scores(&stage, &pool), [0.0, 0.0, 1.0], "{role:?}");
        ended(&sent, &pool[0]);
        assert_eq!(scores(&stage, &pool[..2]), [1.0, 0.0], "{role:?}");
        assert_eq!(walked(&stage, &pool[..2]), [1.0, 0.0], "{role:?}");
        assert_eq!(scores(&stage, &pool), [1.0, 0.0, 1.0], "{role:?}");
    }
}

/// An ended request frees a place that a queued request takes: the running count falls only by
/// the ended requests past the queued ones, and never under zero.
#[test]
fn ended_requests_leave_the_running_count_behind_the_queued() {
    let queued = |position, running, queued| {
        let mut row = reporting(position, Role::Single, running);
        row.load.as_mut().expect("a report").queued = queued;
        row
    };
    let pool = [queued(0, 2, 1), queued(1, 2, 1), queued(2, 1, 1)];
    let (stage, sent) = built();
    sent_and_told(&sent, &pool[0]);
    ended(&sent, &pool[0]);
    assert_eq!(scores(&stage, &pool[..2]), [1.0, 1.0], "a queued one runs");
    ended(&sent, &pool[0]);
    assert_eq!(scores(&stage, &pool), [1.0, 0.0, 1.0], "one place is free");

    let pool = [reporting(0, Role::Single, 2), reporting(1, Role::Single, 0)];
    let (stage, sent) = built();
    sent_and_told(&sent, &pool[0]);
    for _ in 0..5 {
        ended(&sent, &pool[0]);
    }
    assert_eq!(scores(&stage, &pool), [1.0, 1.0], "no fewer than none");
}

#[test]
fn a_row_priced_at_its_own_rate_is_priced_as_it_reports() {
    for role in [Role::Prefill, Role::Encode] {
        let pool = [0, 1, 2].map(|position| reporting(position, role, 1));
        let (stage, sent) = built();
        sent_and_told(&sent, &pool[0]);
        ended(&sent, &pool[0]);
        assert_eq!(scores(&stage, &pool[..2]), [1.0, 1.0], "{role:?}");
        assert_eq!(scores(&stage, &pool), [1.0, 1.0, 1.0], "{role:?}");
    }
}

/// A decoder that reports `running` requests and holds the KV view's position `slot` (zero: none).
fn decoder(position: u32, running: u32, slot: u32) -> Candidate {
    let mut row = reporting(position, Role::Decode, running);
    row.decode_slot = NonZeroU32::new(slot);
    row
}

/// Under a decode-KV view the stage takes no ended request out: every row costs what it costs
/// under a count that was told no end. So in a view that covers every decoder and in a mixed one,
/// with the freed decoder ahead of the unmeasured one and behind it, among two rows and three.
#[test]
fn a_decision_under_a_decode_kv_view_prices_each_row_as_it_reports() {
    let mut page = [0; DECODE_PAGE];
    page[0] = 8_192;
    let pages = [Arc::new(page)];
    for covered in [true, false] {
        let view = DecodeKv {
            pages: &pages,
            covered,
        };
        let facts = RequestFacts {
            decode_kv: Some(&view),
            ..RequestFacts::default()
        };
        for freed in [0, 1] {
            // The freed decoder holds the view's first position; in a mixed view no peer holds one.
            let slot_of = |position: u32| match (position == freed, covered) {
                (true, _) => 1,
                (false, true) => position + 2,
                (false, false) => 0,
            };
            let pool = [0, 1, 2].map(|position| decoder(position, 1, slot_of(position)));
            let row = &pool[freed as usize];
            let (stage, sent) = built();
            let (as_reported, untold) = built();
            for count in [&sent, &untold] {
                sent_and_told(count, row);
            }
            ended(&sent, row);
            for rows in [2, 3] {
                assert_eq!(
                    scores_at(&stage, &pool[..rows], &facts),
                    scores_at(&as_reported, &pool[..rows], &facts),
                    "covered {covered}, freed at {freed}, {rows} rows"
                );
            }
            // The same count frees the decoder where the decision holds no view.
            let mut freed_alone = [0.0; 3];
            freed_alone[freed as usize] = 1.0;
            assert_eq!(scores(&stage, &pool), freed_alone);
        }
    }
}

/// A worker object that stands for two ranks states one row: the sum of its ranks, under the
/// oldest rank's sample instant. One rank reports again alone and states its ended request no
/// more. The row's instant stands, but the report is a later publication: no decision reads the
/// count behind the earlier one, ahead of the later one's telling or behind it.
#[test]
fn a_rank_that_reports_again_alone_takes_its_ended_request_out_once() {
    use std::time::{Duration, Instant};

    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{engine::view::SignalSource, load::load_report::sampled_row};

    let origin = Instant::now();
    let at = |micros: u64| origin + Duration::from_micros(micros);
    let rank_of = |dp_rank, running, sampled| SchedulerLoadSnapshot {
        dp_rank,
        num_running_reqs: running,
        sampled_at: Some(at(sampled)),
        ..SchedulerLoadSnapshot::default()
    };
    let stated = |ranks: [SchedulerLoadSnapshot; 2]| {
        let report = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: ranks.into(),
            ..WorkerLoadResponse::default()
        };
        let (load, oldest) = sampled_row(&report, Role::Single, at(0), SignalSource::default());
        (load, oldest.duration_since(origin).as_micros() as u64)
    };
    // Two requests run on the first rank. The second rank is idle and reported first.
    let (load, sampled) = stated([rank_of(0, 2, 1_500), rank_of(1, 0, 1_000)]);
    let mut pool = [reporting(0, Role::Single, 0), reporting(1, Role::Single, 1)];
    pool[0].load = Some(load);
    pool[0].load_sampled_at_micros = sampled;
    let (stage, sent) = built();
    for _ in 0..2 {
        send(&sent, &pool[0], 500);
    }
    let worker = rank(&pool[0]);
    sent.reported(worker, NUMBER, || sampled, 1_600);
    assert_eq!(scores(&stage, &pool), [0.0, 1.0], "two requests run");
    sent.completed(worker, 500, 1_700);
    assert_eq!(scores(&stage, &pool), [1.0, 1.0], "one of the two ended");

    // The first rank reports again alone: one request runs there.
    let (load, again) = stated([rank_of(0, 1, 2_000), rank_of(1, 0, 1_000)]);
    assert_eq!(again, sampled, "the row states its oldest rank's instant");
    let earlier = pool;
    pool[0].load = Some(load);
    pool[0].load_publication = NUMBER + 1;
    let one_each = [1.0, 1.0];
    assert_eq!(scores(&stage, &pool), one_each, "ahead of its telling");
    sent.reported(worker, NUMBER + 1, || again, 2_100);
    assert_eq!(scores(&stage, &pool), one_each, "behind its telling");
    // A decision that still holds the earlier snapshot prices what that one states.
    assert_eq!(scores(&stage, &earlier), [0.0, 1.0]);
}

/// A count under a time limit of 1 ms. A report sampled at 10 ms reflects a send whose request
/// ended. Decisions later than the limit read the same report: the limit lets go no send the row
/// still holds, and the ended request stays out of the worker's cost.
#[test]
fn a_time_limit_brings_no_ended_request_back_under_the_report_that_stands() {
    let pool = [reporting(0, Role::Single, 1), reporting(1, Role::Single, 1)];
    let limit = SentSettings {
        ttl_ms: Some(1),
        ..SentSettings::default()
    };
    let (stage, sent) = stage_under(limit);
    sent_and_told(&sent, &pool[0]);
    ended(&sent, &pool[0]);
    for now_micros in [SAMPLED + 500, SAMPLED + 2_000, SAMPLED + 60_000_000] {
        let facts = RequestFacts {
            now_micros,
            ..RequestFacts::default()
        };
        let read = scores_at(&stage, &pool, &facts);
        assert_eq!(read, [1.0, 0.0], "read at {now_micros}");
    }
}

/// A push keeps a standing count under a longer report delay: the engine goes on with that
/// count, which its controller tells, and the stage built reads the same rows by its own delay. A
/// request the report reflects under either delay ended: it leaves the worker's cost.
#[test]
fn a_count_read_under_a_longer_report_delay_takes_out_ended_requests() {
    let mut pool = [reporting(0, Role::Single, 1), reporting(1, Role::Single, 1)];
    for row in &mut pool {
        row.load_sampled_at_micros = 20_000;
    }
    let delayed = SentSettings {
        report_delay_ms: Some(5),
        ..SentSettings::default()
    };
    let (stage, built) = stage_under(delayed);
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    send(&standing, &pool[0], 10_000);
    assert!(!standing.counts_ended(), "no reader priced an end");
    built.follow(&standing);
    assert!(standing.counts_ended());
    let worker = rank(&pool[0]);
    standing.reported(worker, NUMBER, || 20_000, 20_100);
    assert_eq!(scores(&stage, &pool), [1.0, 1.0], "the report reflects it");
    standing.completed(worker, 10_000, 20_200);
    assert_eq!(scores(&stage, &pool), [1.0, 0.0], "the worker is free");
}

/// A row that counts ended requests is priced at its turn in the walk: the stage keeps no list
/// of such rows. The one list a deciding thread keeps, for a decode pool of mixed coverage, holds
/// no room behind the decision. On a thread of its own, whose list no other case has grown.
#[test]
fn a_row_that_counts_ended_requests_grows_no_list_in_a_decision() {
    let room = || {
        let waits = COUNT_WAITS.take();
        let room = waits.capacity();
        COUNT_WAITS.set(waits);
        room
    };
    let grown = move || {
        let pool = [0, 1, 2].map(|position| reporting(position, Role::Single, 1));
        let (stage, sent) = built();
        sent_and_told(&sent, &pool[1]);
        ended(&sent, &pool[1]);
        assert_eq!(scores(&stage, &pool), [0.0, 1.0, 0.0]);
        room()
    };
    let behind = std::thread::spawn(grown).join().expect("the decision");
    assert_eq!(behind, 0, "the room of the deciding thread's list");
}

/// A request sent behind the report's sample is none of the requests that report counts. Its
/// end takes nothing out, and its send stays credited until the next report.
#[test]
fn a_request_sent_behind_the_report_ends_and_the_reported_work_stands() {
    let pool = [reporting(0, Role::Single, 1), reporting(1, Role::Single, 1)];
    let (stage, sent) = built();
    send(&sent, &pool[0], SAMPLED + 100);
    sent.reported(rank(&pool[0]), NUMBER, || SAMPLED, TOLD);
    sent.completed(rank(&pool[0]), SAMPLED + 100, TOLD + 100);
    assert_eq!(scores(&stage, &pool), [0.0, 1.0]);
    assert_eq!(stage.held(pool[0].id), 1, "the send stays credited");
}

/// An end dated no later than the telling of the report may have left the report already: it
/// takes nothing out. So does an end whose gateway states no span, dated at its own send.
#[test]
fn an_end_dated_no_later_than_the_reports_telling_takes_nothing_out() {
    let pool = [reporting(0, Role::Single, 1), reporting(1, Role::Single, 1)];
    let (stage, sent) = built();
    sent_and_told(&sent, &pool[0]);
    let sent_at = SAMPLED - 1_000;
    sent.completed(rank(&pool[0]), sent_at, TOLD);
    sent.completed(rank(&pool[0]), sent_at, sent_at);
    assert_eq!(scores(&stage, &pool), [1.0, 1.0]);
    sent.completed(rank(&pool[0]), sent_at, TOLD + 1);
    assert_eq!(scores(&stage, &pool), [1.0, 0.0]);
}

#[test]
fn a_row_under_another_report_than_the_one_told_is_priced_as_it_reports() {
    let mut pool = [reporting(0, Role::Single, 1), reporting(1, Role::Single, 1)];
    let (stage, sent) = built();
    sent_and_told(&sent, &pool[0]);
    ended(&sent, &pool[0]);
    assert_eq!(scores(&stage, &pool), [1.0, 0.0]);
    for number in [NUMBER + 1, NUMBER - 1, 0] {
        pool[0].load_publication = number;
        assert_eq!(scores(&stage, &pool), [1.0, 1.0], "under {number}");
    }
}

#[test]
fn two_ranks_of_a_worker_count_their_ended_requests_apart() {
    let mut pool = [0, 1, 2].map(|position| reporting(position, Role::Single, 1));
    for (dp_rank, row) in (0..).zip(&mut pool[..2]) {
        (row.id, row.dp_rank) = (WorkerId(7), dp_rank);
    }
    let (stage, sent) = built();
    for row in &pool[..2] {
        sent_and_told(&sent, row);
    }
    ended(&sent, &pool[1]);
    assert_eq!(scores(&stage, &pool), [0.0, 1.0, 0.0]);
}

/// A worker that left holds no row: the end of a request sent to it counts nowhere. Where it
/// stands again, the end of a request sent ahead of its return counts nothing on its new row.
#[test]
fn an_end_told_behind_its_workers_removal_counts_nothing() {
    let pool = [reporting(0, Role::Single, 1), reporting(1, Role::Single, 1)];
    let (stage, sent) = built();
    let worker = rank(&pool[0]);
    sent_and_told(&sent, &pool[0]);
    sent.membership_at(&Membership::Removed(pool[0].id), &|| SAMPLED + 50);
    ended(&sent, &pool[0]);
    assert!(sent.credits().tally.load().get(&worker).is_none());
    assert_eq!(scores(&stage, &pool), [1.0, 1.0]);

    // The worker stands again, a request is sent to it and a later report reflects that one.
    send(&sent, &pool[0], SAMPLED + 200);
    sent.reported(worker, NUMBER, || SAMPLED + 300, SAMPLED + 400);
    let later = pool.map(|row| Candidate {
        load_sampled_at_micros: SAMPLED + 300,
        ..row
    });
    sent.completed(worker, SAMPLED - 1_000, SAMPLED + 500);
    assert_eq!(scores(&stage, &later), [1.0, 1.0], "sent to its last stand");
    sent.completed(worker, SAMPLED + 200, SAMPLED + 500);
    assert_eq!(scores(&stage, &later), [1.0, 0.0]);
}

#[test]
fn an_engine_lists_the_counts_whose_profiles_price_ended_requests() {
    let counting = |preset: &str| {
        let document = PolicySpec::preset(preset).expect("a preset of this build");
        let spec = AppliedSpec::validate(&document).expect("the preset validates");
        spec.engine().counting_ended().count()
    };
    assert_eq!(counting("least_load"), 1);
    assert_eq!(counting("round_robin"), 0);
}

/// A push puts a `least-load` profile over the count a standing `least-cost` stage read under
/// the same settings: the engine goes on with that count, and a controller tells it from there.
#[test]
fn a_count_kept_across_a_push_counts_ended_requests_for_its_new_reader() {
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    let reads_sends = r#"{"least-cost":{"terms":{"sent.requests":1}}}"#;
    let reader = serde_json::from_str(reads_sends).expect("a scorer");
    let profile = document.profiles.get_mut("least_load");
    let least_load = std::mem::replace(&mut profile.expect("its profile").score, vec![reader]);
    let standing = AppliedSpec::validate(&document).expect("a valid document");
    let stood = standing.engine();
    assert_eq!(stood.counting_ended().count(), 0, "no reader prices an end");

    document.generation += 1;
    let profile = document.profiles.get_mut("least_load");
    profile.expect("its profile").score = least_load;
    let mut next = AppliedSpec::validate(&document).expect("a valid document");
    next.keep_from(&standing);
    let kept = &next.engine().sent_credits;
    assert!(
        Arc::ptr_eq(&stood.sent_credits[0], &kept[0]),
        "the engine goes on with the standing count"
    );
    assert_eq!(next.engine().counting_ended().count(), 1);
}
