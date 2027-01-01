use super::*;
use crate::{
    service::controller::hello_pages::{
        release_held, release_unlisted,
        tests::{counted, page, single},
    },
    store::memory::seam,
};

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

fn two_sends_per_worker() -> Bed {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 1;
    let limits =
        serde_json::json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    bed_of(holding_with(document, limits, StageRegistry::builtin()))
}

fn in_flight(bed: &Bed, hand: &Hand, id: u8) -> Lease {
    let filed = filed(bed, id, 1).expect("the store files the lease");
    let lease = filed.expect("a pick");
    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
    lease
}

/// An ordinary end alone leaves sums unchanged. The controller tick refreshes them here.
fn swept(store: &MemoryStore) -> (Vec<f64>, usize) {
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    booked_on(store)
}

#[test]
fn a_send_leaves_the_load_limit_at_its_leases_end() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = in_flight(&bed, &hand, 1);
    assert_eq!(swept(store), (vec![1.0], 0), "in flight behind an upkeep");

    completed(store, &hand, &a_completed(lease.id.0, lease.booked)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 0), "an end restates nothing");
    assert_eq!(swept(store), (vec![0.0], 0), "the upkeep reads the end");
}

#[test]
fn a_held_request_passes_at_the_end_of_the_request_ahead() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = in_flight(&bed, &hand, 1);
    in_flight(&bed, &hand, 2);
    let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
    assert_eq!(swept(store), (vec![2.0], 0), "both are in flight");
    let waits = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert_eq!(ticket_of(&waits), ticket, "the ticket waits on");

    completed(store, &hand, &a_completed(first.id.0, first.booked)).expect("the frame reads");
    swept(store);
    let turned = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
}

#[test]
fn a_gateway_that_is_let_go_ends_the_sends_of_its_dispatched_leases() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    in_flight(&bed, &hand, 1);
    in_flight(&bed, &hand, 2);
    assert_eq!(swept(store), (vec![2.0], 0), "both are in flight");

    assert_eq!(store.drop_gateways(&[GATEWAY]), [2]);
    assert_eq!(store.live(GATEWAY), 0, "both leases left the file");
    assert_eq!(swept(store), (vec![0.0], 0), "and both sends the line");
}

#[test]
fn a_single_under_a_load_limit_is_counted_at_its_dispatch_and_not_at_its_issue() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let filed = filed(&bed, 1, 1).expect("the store files the lease");
    let lease = filed.expect("a pick");
    let record = store.get(GATEWAY, lease.id).expect("the lease is on file");
    assert!(
        !record.picked.issue_counted(),
        "the record says no issue was counted"
    );
    assert_eq!(booked_on(store), (vec![1.0], 1), "booked, and not sent");

    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
    assert_eq!(swept(store), (vec![1.0], 0), "sent at its dispatch");
}

#[test]
fn a_report_only_load_limit_counts_a_single_at_its_dispatch_and_leaves_no_credit_behind_a_release()
{
    for preset in ["least_load", "power_of_two"] {
        counts_at_its_dispatch_under_report_limits(preset);
    }
}

fn counts_at_its_dispatch_under_report_limits(preset: &str) {
    let mut first = PolicySpec::preset(preset).expect("a preset");
    first.generation = 1;
    let admission = serde_json::json!({
        "share": 1.0,
        "load_limits": { "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }] }] }
    });
    first.admissions.insert(
        "batch".to_owned(),
        serde_json::from_value(admission).expect("a well-formed admission"),
    );
    first.bindings[0].admission = Some("batch".to_owned());
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let bed = bed_of(staged(&first, &catalog));
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let lease = filed(&bed, 1, 1)
        .expect("the store files the lease")
        .expect("a pick");
    let record = store.get(GATEWAY, lease.id).expect("the lease is on file");
    let sent_at_issue = store.deciding(|world| {
        let count = &world.spec().engine().sent_credits[0];
        let row = Candidate {
            id: lease.booked,
            ..Candidate::default()
        };
        count.read(&RequestFacts::default(), &row).requests
    });
    lifecycle::released(store, &hand, &a_released(lease.id.0)).expect("the frame reads");

    let mut next = PolicySpec::preset(preset).expect("a preset");
    next.generation = 2;
    let sends =
        serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    store
        .apply(holding_with(next, sends, StageRegistry::builtin()))
        .expect("generation 2 applies");
    // One request on generation 2 registers the pool with the new load limit; releasing it unsent
    // leaves zero live sends unless generation 1's released single leaked an un-ended credit.
    let probe = filed(&bed, 2, 1)
        .expect("the store files the lease")
        .expect("a pick");
    lifecycle::released(store, &hand, &a_released(probe.id.0)).expect("the frame reads");
    let after_push = swept(store);
    assert_eq!(
        (record.picked.issue_counted(), sent_at_issue, after_push),
        (false, 0, (vec![0.0], 0)),
        "{preset}: a report-only load limit counts at dispatch and leaves no credit behind a release"
    );
}

#[test]
fn a_rate_limit_only_admission_still_counts_a_single_at_its_issue() {
    let mut document = PolicySpec::preset("least_load").expect("a preset");
    document.generation = 1;
    let admission = serde_json::json!({
        "share": 1.0,
        "rate_limits": [{ "by": "admission", "requests_per_minute": 60, "mode": "enforce" }]
    });
    document.admissions.insert(
        "batch".to_owned(),
        serde_json::from_value(admission).expect("a well-formed admission"),
    );
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let bed = bed_of(staged(&document, &catalog));
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let lease = filed(&bed, 1, 1)
        .expect("the store files the lease")
        .expect("a pick");
    let record = store.get(GATEWAY, lease.id).expect("the lease is on file");
    assert!(
        record.picked.issue_counted(),
        "rate-limit-only admission still counts singles at issue"
    );
    let sent_on = |worker| {
        store.deciding(|world| {
            let count = &world.spec().engine().sent_credits[0];
            let row = Candidate {
                id: worker,
                ..Candidate::default()
            };
            count.read(&RequestFacts::default(), &row).requests
        })
    };
    assert_eq!(sent_on(lease.booked), 1, "counted at issue");
    lifecycle::dispatched(store, &hand, &a_dispatched(lease.id.0), Instant::now())
        .expect("the frame reads");
    assert_eq!(sent_on(lease.booked), 1, "dispatch adds nothing");
}

#[test]
fn a_superseded_single_decided_before_a_load_limit_reload_defers_counting_to_dispatch() {
    let mut first = PolicySpec::preset("least_load").expect("a preset");
    first.generation = 1;
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let bed = bed_of(staged(&first, &catalog));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);

    let loads = Arc::new(LoadSnapshot::default());
    let now = Instant::now();
    let req_unsent = Checked::new(frame_of(1, None)).expect("a frame");
    let req_sent = Checked::new(frame_of(2, None)).expect("a frame");
    let taken_unsent = taken_at(&req_unsent, GATEWAY, (now, now), None);
    let taken_sent = taken_at(&req_sent, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());

    let (unsent, sent) = store.deciding(|world| {
        let first_pick = decide(
            store,
            world,
            objects,
            &taken_unsent,
            &mut frames,
            &loads,
            &own,
        )
        .expect("generation 1 decides");
        let second_pick = decide(
            store,
            world,
            objects,
            &taken_sent,
            &mut frames,
            &loads,
            &own,
        )
        .expect("generation 1 decides");

        let mut next = PolicySpec::preset("least_load").expect("a preset");
        next.generation = 2;
        let sends = serde_json::json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        });
        store
            .apply(holding_with(next, sends, StageRegistry::builtin()))
            .expect("generation 2 applies");

        let unsent = issue(
            store,
            world,
            objects,
            &taken_unsent,
            1,
            &first_pick.0,
            first_pick.1,
        )
        .expect("the store files the lease")
        .expect("a pick");
        let sent = issue(
            store,
            world,
            objects,
            &taken_sent,
            1,
            &second_pick.0,
            second_pick.1,
        )
        .expect("the store files the lease")
        .expect("a pick");
        (unsent, sent)
    });

    let unsent_record = store.get(GATEWAY, unsent.id).expect("on file");
    let sent_record = store.get(GATEWAY, sent.id).expect("on file");
    lifecycle::released(store, &hand, &a_released(unsent.id.0)).expect("the frame reads");
    lifecycle::dispatched(store, &hand, &a_dispatched(sent.id.0), Instant::now())
        .expect("the frame reads");

    let probe = filed(&bed, 3, 1)
        .expect("the store files the lease")
        .expect("a pick");
    lifecycle::released(store, &hand, &a_released(probe.id.0)).expect("the frame reads");
    let after_push = swept(store);
    let sent_on = |worker| {
        store.deciding(|world| {
            let count = &world.spec().engine().sent_credits[0];
            let row = Candidate {
                id: worker,
                ..Candidate::default()
            };
            count.read(&RequestFacts::default(), &row).requests
        })
    };
    assert_eq!(
        (
            unsent_record.picked.issue_counted(),
            sent_record.picked.issue_counted(),
            after_push,
            sent_on(sent.booked),
        ),
        (false, false, (vec![0.0], 0), 1),
        "a superseded decision defers counting to dispatch and leaves no live slot behind a reload"
    );
}

#[test]
fn a_superseded_single_behind_a_timed_load_limit_reload_leaves_no_issue_credit() {
    let mut first = PolicySpec::preset("least_load").expect("a preset");
    first.generation = 1;
    for profile in first.profiles.values_mut() {
        profile.sent_ttl_ms = Some(60_000);
    }
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let bed = bed_of(staged(&first, &catalog));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);

    let loads = Arc::new(LoadSnapshot::default());
    let now = Instant::now();
    let req = Checked::new(frame_of(1, None)).expect("a frame");
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());

    let unsent = store.deciding(|world| {
        let (decision, booked) =
            decide(store, world, objects, &taken, &mut frames, &loads, &own).expect("gen 1");
        let mut next = PolicySpec::preset("least_load").expect("a preset");
        next.generation = 2;
        for profile in next.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let sends = serde_json::json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        });
        store
            .apply(holding_with(next, sends, StageRegistry::builtin()))
            .expect("generation 2 applies");
        issue(store, world, objects, &taken, 1, &decision, booked)
            .expect("the store files the lease")
            .expect("a pick")
    });
    let record = store.get(GATEWAY, unsent.id).expect("on file");
    lifecycle::released(store, &hand, &a_released(unsent.id.0)).expect("the frame reads");

    let probe = filed(&bed, 2, 1)
        .expect("the store files the lease")
        .expect("a pick");
    lifecycle::released(store, &hand, &a_released(probe.id.0)).expect("the frame reads");
    assert_eq!(
        (record.picked.issue_counted(), swept(store)),
        (false, (vec![0.0], 0)),
        "a timed count takes no issue credit from a superseded decision"
    );
}

#[test]
fn a_late_single_issued_call_behind_a_load_limit_sweep_records_born_ended() {
    let mut first = PolicySpec::preset("least_load").expect("a preset");
    first.generation = 1;
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let bed = bed_of(staged(&first, &catalog));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);

    let seeded = filed(&bed, 1, 1)
        .expect("the store files the lease")
        .expect("a pick");
    let fresh = member(store, objects, 2);
    let old_world = store.snapshot();

    let mut next = PolicySpec::preset("least_load").expect("a preset");
    next.generation = 2;
    let sends = serde_json::json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
    });
    store
        .apply(holding_with(next, sends, StageRegistry::builtin()))
        .expect("generation 2 applies");

    let issued_micros = old_world.micros(Instant::now());
    for worker in [seeded.booked, fresh] {
        let lease = Lease {
            generation: 1,
            issued_micros,
            tokens: 64,
            ..Lease::default()
        };
        let target = Target {
            id: worker,
            ..Target::default()
        };
        old_world.spec().engine().single_issued(
            &lease,
            &target,
            || objects.lists_rank(worker, 0),
            || 0,
        );
    }

    let probe = filed(&bed, 2, 1)
        .expect("the store files the lease")
        .expect("a pick");
    lifecycle::released(store, &hand, &a_released(probe.id.0)).expect("the frame reads");
    let sent_on = |worker| {
        store.deciding(|world| {
            let count = &world.spec().engine().sent_credits[0];
            let row = Candidate {
                id: worker,
                ..Candidate::default()
            };
            count.read(&RequestFacts::default(), &row).requests
        })
    };
    assert_eq!(
        (swept(store), sent_on(seeded.booked), sent_on(fresh)),
        ((vec![0.0], 0), 2, 1),
        "a late single_issued call behind a load-limit sweep counts for the scorer and born ended for the limit"
    );
}

#[test]
fn a_dispatch_told_inside_the_push_of_a_first_sent_limit_holds_no_slot() {
    let load_limits = |metric: &str| serde_json::json!({ "single": [{ "limit": 10, "metrics": [{ "name": metric }] }] });
    let of = |preset: &str, generation| {
        let mut document = PolicySpec::preset(preset).expect("a preset");
        document.generation = generation;
        document
    };
    let reports = |mut document: PolicySpec| {
        let admission = serde_json::json!({ "load_limits": load_limits("load.queued") });
        let admission = serde_json::from_value(admission).expect("a well-formed admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    };
    // A single is counted at its issue where no load limit stands, but for one sent to another
    // target than its pick's first.
    let cases = [
        (
            "report limits",
            reports(of("power_of_two", 1)),
            of("power_of_two", 2),
            0,
        ),
        ("no load limit", of("least_load", 1), of("least_load", 2), 1),
    ];
    for (what, first, next, target_index) in cases {
        let catalog = Controller::served_catalog(StageRegistry::builtin());
        let bed = bed_of(staged(&first, &catalog));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = filed(&bed, 1, 1)
            .expect("the store files the lease")
            .expect("a pick");
        let record = store.get(GATEWAY, lease.id).expect("the lease is on file");
        let target = record.target_at(target_index);
        let (worker, _) = target.expect("the pick has the target");

        let inside = Arc::clone(store);
        let frame = proto::Dispatched {
            target_index: target_index.into(),
            ..a_dispatched(lease.id.0)
        };
        seam::on_turn(move || {
            let hand = open(&inside, GATEWAY);
            lifecycle::dispatched(&inside, &hand, &frame, Instant::now()).expect("the frame reads");
        });
        store
            .apply(holding_with(
                next,
                load_limits("sent.requests"),
                StageRegistry::builtin(),
            ))
            .expect("generation 2 applies");
        let probe = filed(&bed, 2, 1)
            .expect("the store files the lease")
            .expect("a pick");
        lifecycle::released(store, &hand, &a_released(probe.id.0)).expect("the frame reads");

        let credited = store.deciding(|world| {
            let count = &world.spec().engine().sent_credits[0];
            let row = Candidate {
                id: worker,
                ..Candidate::default()
            };
            count.read(&RequestFacts::default(), &row).requests
        });
        let in_flight = swept(store);
        completed(store, &hand, &a_completed(lease.id.0, worker)).expect("the frame reads");
        assert_eq!(
            (credited, in_flight, swept(store)),
            (1, (vec![0.0], 0), (vec![0.0], 0)),
            "{what}: the scorer reads the late send, and the limit does not"
        );
    }
}

#[test]
fn a_release_ends_a_send_only_behind_its_dispatch() {
    let bed = two_sends_per_worker();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let release = |lease: &Lease| {
        let frame = a_released(lease.id.0);
        lifecycle::released(store, &hand, &frame).expect("the frame reads");
    };
    let (first, second) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    release(&first);
    assert_eq!(swept(store), (vec![1.0], 0), "the first request's send");

    let mut stood = Vec::new();
    for id in 3..=4 {
        let waiting = filed(&bed, id, 1).expect("the store files the lease");
        let waiting = waiting.expect("a pick");
        assert_eq!(booked_on(store), (vec![2.0], 1), "booked, and not sent");
        release(&waiting);
        stood.push(waiting.booked);
    }
    assert!(stood.contains(&second.booked), "{stood:?}");
    assert_eq!(swept(store), (vec![1.0], 0), "no send ended with them");
}

#[test]
fn a_release_behind_a_dispatch_that_named_no_target_ends_no_send() {
    let bed = two_sends_per_worker();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (first, second) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(swept(store), (vec![1.0], 0), "the second request's send");

    let mut stood = Vec::new();
    for id in 3..=4 {
        let unnamed = filed(&bed, id, 1).expect("the store files the lease");
        let unnamed = unnamed.expect("a pick");
        let mut frame = a_dispatched(unnamed.id.0);
        frame.target_index = 7;
        lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
        let on_file = MemoryStore::get(store, GATEWAY, unnamed.id).expect("on file");
        assert!(
            matches!(on_file.state, LeaseState::Dispatched { .. }),
            "{on_file:?}"
        );
        assert_eq!(swept(store), (vec![1.0], 0), "no count took its send");
        lifecycle::released(store, &hand, &a_released(unnamed.id.0)).expect("the frame reads");
        stood.push(unnamed.booked);
    }
    assert!(stood.contains(&second.booked), "{stood:?}");
    assert_eq!(swept(store), (vec![1.0], 0), "no send ended with them");
}

#[test]
fn an_end_behind_a_dispatch_that_named_no_target_ends_no_send() {
    let bed = two_sends_per_worker();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (first, second) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(swept(store), (vec![1.0], 0), "the second request's send");

    let mut stood = Vec::new();
    for id in 3..=4 {
        let unnamed = filed(&bed, id, 1).expect("the store files the lease");
        let unnamed = unnamed.expect("a pick");
        let mut frame = a_dispatched(unnamed.id.0);
        frame.target_index = 7;
        lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
        assert_eq!(swept(store), (vec![1.0], 0), "no count took its send");
        let frame = a_completed(unnamed.id.0, unnamed.booked);
        completed(store, &hand, &frame).expect("the frame reads");
        stood.push(unnamed.booked);
    }
    assert!(stood.contains(&second.booked), "{stood:?}");
    assert_eq!(swept(store), (vec![1.0], 0), "no send ended with them");
}

#[test]
fn a_hello_that_lists_no_such_lease_ends_its_send() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (gone, kept) = (in_flight(&bed, &hand, 1), in_flight(&bed, &hand, 2));
    let mut listed = single(kept.id.0);
    listed.dispatched = true;
    let mut pages = counted(1, 0);
    pages
        .page(&page(vec![listed], true))
        .expect("the page reads");

    release_unlisted(store, &hand, &mut pages, false, || false);
    let state = |lease: &Lease| {
        let record = MemoryStore::get(store, GATEWAY, lease.id);
        record.map(|record| record.state)
    };
    assert_eq!(state(&gone), None, "no page lists it: it left the file");
    assert!(matches!(state(&kept), Some(LeaseState::Dispatched { .. })));
    assert_eq!(swept(store), (vec![1.0], 0), "the listed lease's send");
}

/// A link that holds a ticket pages its leases without `resume`: its tickets must stand.
#[test]
fn a_paged_hello_lets_the_gateways_tickets_go_only_where_it_states_all() {
    for states_all in [false, true] {
        let bed = holding();
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let listed = [1, 2].map(|id| proto::LeaseAssertion {
            dispatched: true,
            ..single(in_flight(&bed, &hand, id).id.0)
        });
        let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
        let mut pages = counted(2, 0);
        pages
            .page(&page(listed.to_vec(), true))
            .expect("the page reads");

        release_unlisted(store, &hand, &mut pages, states_all, || false);
        assert_eq!(store.live(GATEWAY), 2, "both listed leases stand");
        let held = read_row(store, r#"smg_policy_admission_held{admission="batch"}"#);
        let stands = if states_all { "0" } else { "1" };
        assert_eq!(held, stands, "ticket {ticket}, states all: {states_all}");
    }
}

/// `OWN` marks a local placement. The gateway reported no send for it to the controller.
#[test]
fn an_end_under_a_gateways_own_id_moves_no_load_limit() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = in_flight(&bed, &hand, 1);
    let own = LeaseId::OWN | lease.id.0;

    completed(store, &hand, &a_completed(own, lease.booked)).expect("the frame reads");
    lifecycle::released(store, &hand, &a_released(own)).expect("the frame reads");
    assert_eq!(store.live(GATEWAY), 1, "the lease on file stands");
    assert_eq!(swept(store), (vec![1.0], 0), "and its send on the line");
}

fn behind_two_held(bed: &Bed, hand: &Hand) -> ([u64; 2], u64) {
    in_flight(bed, hand, 1);
    in_flight(bed, hand, 2);
    let own = [3, 4].map(|id| ticket_of(&asked(bed, (id, GATEWAY), None, false)));
    let theirs = ticket_of(&asked(bed, (5, OTHER), None, false));
    assert_eq!(swept(&bed.0), (vec![2.0], 0), "both are in flight");
    (own, theirs)
}

#[test]
fn a_gateway_that_starts_again_leaves_no_ticket_ahead_of_anothers() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (_, theirs) = behind_two_held(&bed, &hand);
    let turns = put_out::session_of(store, OTHER);

    release_held(store, &hand, || false);
    assert_eq!(store.live(GATEWAY), 0, "no lease of the gateway stands");
    assert_eq!(swept(store), (vec![0.0], 0), "a turn adds no load");
    assert!(
        put_out::turned(store, GATEWAY).is_empty(),
        "both of the gateway's tickets left"
    );
    assert_eq!(turns.take(), [theirs], "the other gateway gets its turn");
    let placed = asked(&bed, (5, OTHER), Some(theirs), false);
    assert!(placed.pick().is_some(), "its turn came: {placed:?}");
    assert_eq!(booked_on(store), (vec![1.0], 1), "one part on the pick");
}

#[test]
fn a_replaced_sessions_hello_drops_no_ticket() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (own, theirs) = behind_two_held(&bed, &hand);

    release_held(store, &hand, || true);
    assert_eq!(store.live(GATEWAY), 2, "both leases stand");
    assert_eq!(swept(store), (vec![2.0], 0), "and both sends");
    let again = |id, gateway, ticket| ticket_of(&asked(&bed, (id, gateway), Some(ticket), false));
    let waits = [
        again(3, GATEWAY, own[0]),
        again(4, GATEWAY, own[1]),
        again(5, OTHER, theirs),
    ];
    assert_eq!(waits, [own[0], own[1], theirs], "each ticket waits on");
}

/// An empty `Hello` drops the ticket as `client` ahead of `Expired`; a future fix turns this.
#[test]
fn a_wait_that_ran_out_reads_client_where_the_hello_ahead_of_its_release_holds_nothing() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    in_flight(&bed, &hand, 1);
    in_flight(&bed, &hand, 2);
    let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));

    release_held(store, &hand, || false);
    let expired = proto::Released {
        what: Some(What::Ticket(ticket)),
        reason: Reason::Expired.into(),
        side: proto::Side::Unspecified.into(),
    };
    lifecycle::released(store, &hand, &expired).expect("the frame reads");
    let counted = ["waited", "client"].map(|end| ended_as(store, end));
    assert_eq!(counted, [0, 1], "(waited, client)");
}

#[test]
fn a_ticket_filed_under_an_unbooked_dispatches_late_mark_has_its_turn_behind_that_dispatch() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.generation = 1;
    let limits = serde_json::json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ]
    });
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(holding_with(document, limits, StageRegistry::builtin()))
        .expect("above the unbound start");
    member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let bed: &'static Bed = Box::leak(Box::new((store, objects)));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);

    let first = filed(bed, 1, 1)
        .expect("the store files the lease")
        .expect("first pick");
    assert!(
        store.get(GATEWAY, first.id).expect("filed").picked.booked(),
        "first request is booked"
    );

    let mut unheld_frame = frame_of(2, None);
    unheld_frame.facts.as_mut().expect("facts").priority = 0;
    let unheld_req = Checked::new(unheld_frame).expect("frame");
    let now = Instant::now();
    let taken = taken_at(&unheld_req, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let unbooked = store
        .deciding(|world| {
            let (decision, booked) =
                decide(store, world, objects, &taken, &mut frames, &loads, &own).expect("decides");
            issue(store, world, objects, &taken, 1, &decision, booked)
        })
        .expect("files")
        .expect("pick");
    assert!(
        !store
            .get(GATEWAY, unbooked.id)
            .expect("filed")
            .picked
            .booked(),
        "unheld band lease booked nothing"
    );

    let ticket = late_mark(bed, 0, move || {
        match asked(bed, (3, GATEWAY), None, false) {
            Decision::Queue(queue) => Some(queue.ticket),
            _ => None,
        }
    });
    let frame = a_dispatched(unbooked.id.0);
    lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");

    let ticket = ticket.take().expect("the mark stood: request 3 was held");
    assert_eq!(
        put_out::turned(store, GATEWAY),
        [ticket],
        "the ticket has its turn behind the unbooked dispatch"
    );
    let placed = asked(bed, (3, GATEWAY), Some(ticket), false);
    assert!(placed.pick().is_some(), "its turn came: {placed:?}");
}
