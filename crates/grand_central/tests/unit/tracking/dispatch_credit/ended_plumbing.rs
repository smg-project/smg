use super::*;
use crate::tracking::dispatch_credit::{ReportedSends, SentSettings};

fn lease_at(issued_micros: u64) -> Lease {
    Lease {
        issued_micros,
        tokens: 1_024,
        ..Lease::default()
    }
}

fn target_of(id: WorkerId, dp_rank: u16) -> Target {
    Target {
        id,
        dp_rank,
        ..Target::default()
    }
}

fn candidate_of(id: WorkerId, dp_rank: u16, sampled: u64, publication: u64) -> Candidate {
    Candidate {
        id,
        dp_rank,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sampled,
        load_publication: publication,
        ..Candidate::default()
    }
}

fn doc_with_delay(
    generation: u64,
    delay_ms: Option<u32>,
    scorer: serde_json::Value,
) -> AppliedSpec {
    let mut profile = json!({
        "score": [scorer],
        "pick": "best",
    });
    if let Some(delay) = delay_ms {
        profile["sent_report_delay_ms"] = json!(delay);
    }
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": generation,
        "profiles": { "p": profile },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [{ "profile": "p", "admission": "batch" }]
    }))
    .expect("valid spec");
    AppliedSpec::validate(&spec).expect("spec validates")
}

fn facts_at(now_micros: u64) -> RequestFacts<'static> {
    RequestFacts {
        now_micros,
        ..RequestFacts::default()
    }
}

#[test]
fn reported_and_completed_respect_delay_and_entry_exposes_row_cutoff() {
    let rank = (WorkerId(7), 2);
    let sent = DispatchCredit::new(SentSettings {
        report_delay_ms: Some(5),
        ..SentSettings::default()
    });
    sent.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || true,
    );

    sent.reported(rank, 1, || 10_000, 5_000, 10_100, || true);
    sent.completed(rank, 8_000, 10_500);
    let pass = sent.pass(&facts_at(10_600));
    let rows = pass.rows();
    let row = candidate_of(rank.0, rank.1, 10_000, 1);
    let (entry, through) = rows.entry(&row).expect("rank present");
    assert_eq!(through, 5_000);
    assert_eq!(entry.release_counting(through, 1), 0);

    sent.reported(rank, 2, || 10_000, 0, 10_200, || true);
    sent.completed(rank, 8_000, 10_500);
    assert_eq!(entry.release_counting(10_000, 2), 1);

    let unlimited = DispatchCredit::new(SentSettings::default());
    unlimited.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || true,
    );
    let pass = unlimited.reads_unlimited();
    let rows = pass.rows();
    let (_, through) = rows.entry(&row).expect("rank present");
    assert_eq!(through, 10_000);
}

#[test]
fn counting_ended_uses_active_generation_delay_across_reload() {
    let rank = (WorkerId(11), 0);
    let standing = doc_with_delay(1, Some(5), json!("least-load"));
    let stood_count = Arc::clone(&standing.engine().sent_credits[0]);
    stood_count.count_ended();
    stood_count.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || true,
    );

    let mut lowered = doc_with_delay(2, None, json!("least-load"));
    lowered.engine().sent_credits[0].count_ended();
    lowered.keep_from(&standing);
    let kept: Vec<_> = lowered.engine().counting_ended().collect();
    assert_eq!(kept.len(), 1);
    assert!(std::ptr::eq(kept[0].0, &*stood_count));
    assert_eq!(kept[0].1, 0);

    let (count, delay) = kept[0];
    count.reported(rank, 7, || 10_000, delay, 10_100, || true);
    count.completed(rank, 8_000, 10_500);
    let row = candidate_of(rank.0, rank.1, 10_000, 7);
    let pass = lowered.engine().sent_credits[0].pass(&facts_at(10_600));
    let rows = pass.rows();
    let (entry, _) = rows.entry(&row).expect("rank present");
    assert_eq!(entry.release_counting(10_000, 7), 1);

    let base = doc_with_delay(
        1,
        None,
        json!({ "least-cost": { "terms": { "sent.requests": 1 } } }),
    );
    assert_eq!(base.engine().counting_ended().count(), 0);
    let base_count = Arc::clone(&base.engine().sent_credits[0]);
    base_count.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || true,
    );

    let mut raised = doc_with_delay(2, Some(5), json!("least-load"));
    raised.engine().sent_credits[0].count_ended();
    raised.keep_from(&base);
    let kept: Vec<_> = raised.engine().counting_ended().collect();
    assert_eq!(kept.len(), 1);
    assert!(std::ptr::eq(kept[0].0, &*base_count));
    assert_eq!(kept[0].1, 5_000);
    kept[0]
        .0
        .reported(rank, 9, || 10_000, kept[0].1, 10_100, || true);
    kept[0].0.completed(rank, 8_000, 10_500);
    let pass = base_count.pass(&facts_at(10_600));
    let rows = pass.rows();
    let (entry, _) = rows.entry(&row).expect("rank present");
    assert_eq!(entry.release_counting(5_000, 9), 0);
}

#[test]
fn reported_before_first_dispatch_preserves_publication_for_verified_member() {
    let rank = (WorkerId(21), 0);
    let unlisted = (WorkerId(29), 0);
    let sent = DispatchCredit::new(SentSettings::default());
    sent.reported(unlisted, 7, || 10_000, 0, 10_100, || false);
    assert!(sent.credits().tally.load().get(&unlisted).is_none());
    sent.reported(rank, 0, || 10_000, 0, 10_100, || true);
    assert!(sent.credits().tally.load().get(&rank).is_none());

    sent.reported(rank, 7, || 10_000, 0, 10_100, || true);
    sent.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || true,
    );
    sent.completed(rank, 8_000, 10_500);
    let row = candidate_of(rank.0, rank.1, 10_000, 7);
    let pass = sent.reads_unlimited();
    let rows = pass.rows();
    let (entry, _) = rows.entry(&row).expect("rank present");
    assert_eq!(entry.release_counting(10_000, 7), 1);
}

#[test]
fn counting_ended_refreshes_already_told_publication_when_reload_changes_delay() {
    let rank = (WorkerId(22), 0);
    let standing = doc_with_delay(1, Some(5), json!("least-load"));
    let stood_count = Arc::clone(&standing.engine().sent_credits[0]);
    stood_count.count_ended();
    stood_count.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || true,
    );
    let (count1, delay1) = standing.engine().counting_ended().next().expect("gen 1");
    assert_eq!(delay1, 5_000);
    count1.reported(rank, 7, || 10_000, delay1, 10_100, || true);
    count1.completed(rank, 4_000, 10_300);

    let mut lowered = doc_with_delay(2, None, json!("least-load"));
    lowered.engine().sent_credits[0].count_ended();
    lowered.keep_from(&standing);
    let (count2, delay2) = lowered.engine().counting_ended().next().expect("gen 2");
    assert_eq!(delay2, 0);
    count2.reported(rank, 7, || 10_000, delay2, 10_200, || true);
    let mut duplicate_called = false;
    count2.reported(
        rank,
        7,
        || {
            duplicate_called = true;
            10_000
        },
        delay2,
        10_250,
        || true,
    );
    assert!(
        !duplicate_called,
        "same publication and delay is idempotent"
    );
    count2.completed(rank, 8_000, 10_500);

    let row = candidate_of(rank.0, rank.1, 10_000, 7);
    let pass = lowered.engine().sent_credits[0].pass(&facts_at(10_600));
    let rows = pass.rows();
    let (entry, _) = rows.entry(&row).expect("rank present");
    assert_eq!(entry.release_counting(10_000, 7), 2);

    // Raising delay back on the same publication shrinks the cutoff and clears the count.
    let mut raised = doc_with_delay(3, Some(5), json!("least-load"));
    raised.engine().sent_credits[0].count_ended();
    raised.keep_from(&lowered);
    let (count3, delay3) = raised.engine().counting_ended().next().expect("gen 3");
    assert_eq!(delay3, 5_000);
    count3.reported(rank, 7, || 10_000, delay3, 10_600, || true);
    assert_eq!(entry.release_counting(5_000, 7), 0);
    count3.completed(rank, 8_000, 10_700);
    assert_eq!(entry.release_counting(5_000, 7), 0);
    count3.completed(rank, 4_000, 10_700);
    assert_eq!(entry.release_counting(5_000, 7), 1);
}

#[test]
fn reload_from_least_load_to_least_cost_stops_counting_ended() {
    let standing = doc_with_delay(1, None, json!("least-load"));
    let leader = Arc::clone(&standing.engine().sent_credits[0]);
    leader.count_ended();
    assert_eq!(standing.engine().counting_ended().count(), 1);

    let mut cost = doc_with_delay(
        2,
        None,
        json!({ "least-cost": { "terms": { "sent.requests": 1 } } }),
    );
    cost.keep_from(&standing);
    assert!(Arc::ptr_eq(&cost.engine().sent_credits[0], &leader));
    assert_eq!(cost.engine().counting_ended().count(), 0);

    let mut back = doc_with_delay(3, None, json!("least-load"));
    back.engine().sent_credits[0].count_ended();
    back.keep_from(&cost);
    assert!(Arc::ptr_eq(&back.engine().sent_credits[0], &leader));
    assert_eq!(back.engine().counting_ended().count(), 1);
}

#[test]
fn reported_rejects_insertion_when_membership_forgets_during_present_check() {
    let rank = (WorkerId(33), 0);
    let sent = DispatchCredit::new(SentSettings::default());
    sent.reported(
        rank,
        7,
        || 10_000,
        0,
        10_100,
        || {
            sent.membership(&Membership::Removed(rank.0));
            true
        },
    );
    assert!(
        sent.credits().tally.load().get(&rank).is_none(),
        "intervening forget must prevent zombie row insertion"
    );
    sent.dispatched(
        &lease_at(8_000),
        &target_of(rank.0, rank.1),
        Side::Single,
        0,
        || false,
    );
    assert!(sent.credits().tally.load().get(&rank).is_none());
}

#[test]
fn reported_keeps_first_report_when_unrelated_worker_changes_membership() {
    let rank_a = (WorkerId(41), 0);
    let worker_b = WorkerId(42);
    let rank_c = (WorkerId(43), 0);
    let rank_d = (WorkerId(44), 0);
    let sent = DispatchCredit::new(SentSettings::default());

    sent.reported(
        rank_a,
        7,
        || 10_000,
        0,
        10_100,
        || {
            sent.membership(&Membership::Removed(worker_b));
            true
        },
    );
    sent.dispatched(
        &lease_at(8_000),
        &target_of(rank_a.0, rank_a.1),
        Side::Single,
        0,
        || true,
    );
    sent.completed(rank_a, 8_000, 10_500);
    let row_a = candidate_of(rank_a.0, rank_a.1, 10_000, 7);
    let pass = sent.reads_unlimited();
    let rows = pass.rows();
    let (entry_a, _) = rows.entry(&row_a).expect("rank A present");
    assert_eq!(
        entry_a.release_counting(10_000, 7),
        1,
        "removing unrelated worker B must not discard A's first report"
    );

    // A snapshot keeping C must not discard C's report; one dropping D must reject D's insertion.
    sent.reported(
        rank_c,
        8,
        || 10_000,
        0,
        10_100,
        || {
            sent.membership(&Membership::Snapshot(&[rank_a.0, rank_c.0]));
            true
        },
    );
    sent.dispatched(
        &lease_at(8_000),
        &target_of(rank_c.0, rank_c.1),
        Side::Single,
        0,
        || true,
    );
    sent.completed(rank_c, 8_000, 10_500);
    let row_c = candidate_of(rank_c.0, rank_c.1, 10_000, 8);
    let pass = sent.reads_unlimited();
    let rows = pass.rows();
    let (entry_c, _) = rows.entry(&row_c).expect("rank C present");
    assert_eq!(entry_c.release_counting(10_000, 8), 1);

    sent.reported(
        rank_d,
        9,
        || 10_000,
        0,
        10_100,
        || {
            sent.membership(&Membership::Snapshot(&[rank_a.0, rank_c.0]));
            true
        },
    );
    assert!(sent.credits().tally.load().get(&rank_d).is_none());
}

#[test]
fn pre_resize_dispatch_cannot_credit_replacement_row_created_after_unlock() {
    use std::{sync::mpsc, thread, time::Duration};

    use crate::tracking::rank_credit::tests::on_next_insert_unlock_pause;

    let rank = (WorkerId(51), 0);
    let sent = Arc::new(DispatchCredit::new(SentSettings::default()));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let writer_sent = Arc::clone(&sent);
    let writer = thread::spawn(move || {
        on_next_insert_unlock_pause(move || {
            entered_tx.send(()).expect("main waiting");
            let _ = resume_rx.recv();
        });
        writer_sent.dispatched(
            &lease_at(10_000),
            &target_of(rank.0, rank.1),
            Side::Single,
            0,
            || true,
        );
    });

    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("dispatch paused after insert_under unlocked dropped");
    sent.membership_at(&Membership::Resized(rank.0), &|| 20_000);
    sent.reported(rank, 7, || 25_000, 0, 25_100, || true);

    resume_tx.send(()).expect("resume dispatch");
    writer.join().expect("dispatch finished");

    let replacement = sent
        .credits()
        .tally
        .load()
        .get(&rank)
        .map(Arc::clone)
        .expect("replacement row created by reported");
    assert_eq!(
        replacement.held_credit().requests,
        0,
        "pre-resize dispatch must not charge the post-resize replacement row"
    );
}
