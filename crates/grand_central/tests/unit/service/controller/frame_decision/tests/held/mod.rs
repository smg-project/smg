use std::{
    cell::Cell,
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
};

use super::*;
use crate::{
    engine::{
        decision::ADMISSION,
        framework::admission::booked::tests::{at_the_crossing, at_the_rejudge, booked, released},
    },
    service::{
        controller::{
            decision_slots::tests::{holding_at, holding_under, holding_with},
            lifecycle::tests::{a_completed, a_released, completed},
            Controller,
        },
        proto::released::{Reason, What},
    },
    store::LeaseRefused,
};

mod earlier;
mod left;
mod pair;
mod put_out;
mod sends;

const TERM: u64 = 3;

fn holding() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    held_under("round_robin")
}

fn held_under(name: &str) -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    bed_of(holding_under(name, 1))
}

fn bed_of(document: AppliedSpec) -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(document).expect("above the unbound start");
    for i in 0..2 {
        member(&store, &objects, i);
    }
    MemoryStore::set_term(&store, 1);
    (store, objects)
}

fn frame_of(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame_for(BOOKED, id, u64::from(id));
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

fn asked(
    bed: &(Arc<MemoryStore>, Arc<Objects<Members>>),
    (id, gateway): (u8, GatewayId),
    ticket: Option<u64>,
    older: bool,
) -> Decision {
    answered(bed, frame_of(id, ticket), gateway, older)
}

fn answered(
    (store, objects): &(Arc<MemoryStore>, Arc<Objects<Members>>),
    frame: proto::DecideRequest,
    gateway: GatewayId,
    older: bool,
) -> Decision {
    let mut request = Checked::new(frame).expect("a frame the record holds");
    if older {
        request.say_no_ticket();
    }
    let now = Instant::now();
    let mut taken = taken_at(&request, gateway, (now, now), None);
    taken.term = TERM;
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided =
        store.deciding(|world| decide(store, world, objects, &taken, &mut frames, &loads, &own));
    decided.expect("the engine decides").0
}

pub(super) fn ticket_of(decision: &Decision) -> u64 {
    match decision {
        Decision::Queue(queue) => queue.ticket,
        other => panic!("no ticket: {other:?}"),
    }
}

fn late_mark(
    bed: &'static (Arc<MemoryStore>, Arc<Objects<Members>>),
    pool: usize,
    arrives: impl FnOnce() -> Option<u64> + 'static,
) -> Rc<Cell<Option<u64>>> {
    let release = move || {
        bed.0.with_snapshot(|world| {
            let admitted = world.spec().engine().admitted().expect("an admission");
            released(admitted, pool);
        });
    };
    at_the_crossing(move || at_the_crossing(release));
    let ticket = Rc::new(Cell::new(None));
    let filed_ticket = Rc::clone(&ticket);
    at_the_rejudge(move || filed_ticket.set(arrives()));
    ticket
}

/// The high bits identify the decision term. The counter below them is local to the ticket file.
#[test]
fn a_held_frame_is_answered_a_ticket_under_its_term_and_the_same_one_again() {
    let bed = holding();
    for id in 1..=2 {
        let fits = asked(&bed, (id, GATEWAY), None, false);
        assert!(fits.pick().is_some(), "two requests fit: {fits:?}");
    }
    let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
    assert_eq!(ticket >> LeaseId::MINTED_UNDER, TERM);
    let again = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert_eq!(ticket_of(&again), ticket, "the ticket still waits");

    let theirs = ticket_of(&asked(&bed, (4, OTHER), Some(ticket), false));
    assert_eq!(theirs, ticket + 1, "another gateway's request is new");
}

#[test]
fn a_frame_of_a_session_that_takes_no_ticket_is_shed_where_it_would_be_held() {
    let bed = holding();
    let fits = asked(&bed, (1, GATEWAY), None, true);
    assert!(fits.pick().is_some(), "{fits:?}");
    let fits = asked(&bed, (2, OTHER), None, false);
    assert!(fits.pick().is_some(), "{fits:?}");
    let ticket = ticket_of(&asked(&bed, (3, OTHER), None, false));

    let shed = Some((ShedReason::FlowLimit, ADMISSION));
    assert_eq!(shed_of(&asked(&bed, (4, GATEWAY), None, true)), shed);
    let stating = asked(&bed, (5, OTHER), Some(ticket), true);
    assert_eq!(shed_of(&stating), shed, "its ticket is not read");
}

#[test]
fn a_frame_that_states_no_hold_is_shed_where_it_would_be_held() {
    let bed = holding();
    let unheld = |id: u8, ticket: Option<u64>| {
        let mut frame = frame_of(id, ticket);
        frame.holds_requests = false;
        answered(&bed, frame, GATEWAY, false)
    };
    let fits = unheld(1, None);
    assert!(fits.pick().is_some(), "{fits:?}");
    let fits = asked(&bed, (2, OTHER), None, false);
    assert!(fits.pick().is_some(), "{fits:?}");
    let ticket = ticket_of(&asked(&bed, (3, OTHER), None, false));

    let shed = Some((ShedReason::FlowLimit, ADMISSION));
    assert_eq!(shed_of(&unheld(4, None)), shed);
    let stating = unheld(5, Some(ticket));
    assert_eq!(shed_of(&stating), shed, "its ticket is not read");
    let next = ticket_of(&asked(&bed, (6, GATEWAY), None, false));
    assert_eq!(next, ticket + 1, "no ticket was filed for either");
}

#[test]
fn a_frame_that_names_its_worker_takes_its_ticket_at_its_gateways_word() {
    let roads = [
        ("round_robin", false),
        ("consistent_hashing", false),
        ("consistent_hashing", true),
    ];
    for (name, all_over) in roads {
        let bed = held_under(name);
        let road = format!("{name}, every worker over: {all_over}");
        for id in 1..=2 {
            let fits = asked(&bed, (id, GATEWAY), None, false);
            assert!(fits.pick().is_some(), "{road}: two fit: {fits:?}");
        }
        for i in (0..2).filter(|_| all_over) {
            let object = bed.1.registry().get_by_url(&format!("http://h{i}:8000"));
            object.expect("its object").set_overloaded(true);
        }
        let naming = |ticket: Option<u64>| {
            let mut frame = frame_of(3, ticket);
            frame.named_worker = Some(0);
            answered(&bed, frame, GATEWAY, false)
        };
        let ticket = ticket_of(&naming(None));
        assert_eq!(ticket >> LeaseId::MINTED_UNDER, TERM, "{road}");
        assert_eq!(ticket_of(&naming(Some(ticket))), ticket, "{road}");
    }
}

#[test]
fn a_released_ticket_leaves_the_file_at_its_own_gateways_word() {
    let bed = holding();
    for id in 1..=2 {
        asked(&bed, (id, GATEWAY), None, false);
    }
    let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
    let release = |gateway: GatewayId, ticket: u64| {
        let frame = proto::Released {
            what: Some(What::Ticket(ticket)),
            reason: Reason::ClientGone.into(),
            side: proto::Side::Unspecified.into(),
        };
        let hand = open(&bed.0, gateway);
        lifecycle::released(&bed.0, &hand, &frame).expect("the frame reads");
    };
    release(OTHER, ticket);
    let stands = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert_eq!(ticket_of(&stands), ticket, "another gateway's word");

    release(GATEWAY, ticket);
    let anew = ticket_of(&asked(&bed, (3, GATEWAY), Some(ticket), false));
    assert_eq!(anew, ticket + 1, "the ticket left: a new arrival");
    release(GATEWAY, ticket);
    release(GATEWAY, u64::MAX);
    let kept = asked(&bed, (3, GATEWAY), Some(anew), false);
    assert_eq!(ticket_of(&kept), anew, "nothing more was given up");
}

fn read_row(store: &MemoryStore, row: &str) -> String {
    let mut page = String::new();
    store.with_snapshot(|world| world.applied().render_series(&mut page));
    let reads = |line: &str| Some(line.strip_prefix(row)?.strip_prefix(' ')?.to_owned());
    let found = page.lines().find_map(reads);
    found.unwrap_or_else(|| panic!("no row {row}: {page}"))
}

fn ended_as(store: &MemoryStore, end: &str) -> u64 {
    let labels = format!(r#"{{admission="batch",band="-100",end="{end}"}}"#);
    let row = format!("smg_policy_admission_tickets_total{labels}");
    read_row(store, &row).parse().expect("a count")
}

/// Only `Expired` counts `waited`; an early expiry counts the time stood here.
#[test]
fn a_released_ticket_counts_as_waited_under_expired_and_as_client_under_any_other_reason() {
    let bed = holding();
    for id in 1..=2 {
        asked(&bed, (id, GATEWAY), None, false);
    }
    let hand = open(&bed.0, GATEWAY);
    let released = |reason: Reason| {
        let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
        let frame = proto::Released {
            what: Some(What::Ticket(ticket)),
            reason: reason.into(),
            side: proto::Side::Unspecified.into(),
        };
        lifecycle::released(&bed.0, &hand, &frame).expect("the frame reads");
        (ended_as(&bed.0, "waited"), ended_as(&bed.0, "client"))
    };
    let began = Instant::now();
    assert_eq!(released(Reason::Expired), (1, 0), "its wait ran out");
    let waited = r#"smg_policy_admission_wait_seconds_sum{admission="batch"}"#;
    let stood: f64 = read_row(&bed.0, waited).parse().expect("a sum");
    let passed = began.elapsed().as_secs_f64();
    assert!(stood <= passed, "{stood} s counted, {passed} s old");
    assert_eq!(released(Reason::ClientGone), (1, 1), "its client left");
    assert_eq!(released(Reason::Abandoned), (1, 2), "its wait was dropped");
}

/// Two files under the same term draw separate counts, so an unknown ticket joins at the back.
#[test]
fn a_frame_that_states_a_number_of_the_run_before_is_a_new_arrival() {
    let before = holding();
    for id in 1..=2 {
        asked(&before, (id, GATEWAY), None, false);
    }
    let old = ticket_of(&asked(&before, (3, GATEWAY), None, false));

    let behind = holding();
    let store = &behind.0;
    let hand = open(store, GATEWAY);
    let fitted = [4, 5].map(|id| {
        let filed = filed(&behind, id, 1).expect("the store files the lease");
        filed.expect("a pick")
    });
    let theirs = ticket_of(&asked(&behind, (6, GATEWAY), None, false));

    let mine = ticket_of(&asked(&behind, (3, GATEWAY), Some(old), false));

    // Retry the old request first so arrival order cannot mask a stolen turn.
    lifecycle::released(store, &hand, &a_released(fitted[0].id.0)).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let waits = asked(&behind, (3, GATEWAY), Some(mine), false);
    let turn = asked(&behind, (6, GATEWAY), Some(theirs), false);
    assert_eq!(
        (
            mine != theirs,
            waits.pick().is_none(),
            turn.pick().is_some()
        ),
        (true, true, true),
        "a ticket of its own, which waits on, and the turn is its request's: {waits:?}, {turn:?}"
    );
}

/// Keep decision and filing in the same `deciding` call, as on the deciding thread.
fn filed(
    (store, objects): &(Arc<MemoryStore>, Arc<Objects<Members>>),
    id: u8,
    term: u64,
) -> Result<Option<Lease>, LeaseRefused> {
    let request = Checked::new(frame_of(id, None)).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, objects, &taken, term, &decision, booked)
    })
}

pub(super) fn booked_on(store: &MemoryStore) -> (Vec<f64>, usize) {
    store.with_snapshot(|world| {
        let mut used = Vec::new();
        world
            .front()
            .admission_load_limits(|load_limit| used.push(load_limit.used));
        let admitted = world.spec().engine().admitted();
        (used, booked(admitted.expect("an admission is on")))
    })
}

#[test]
fn the_words_of_a_filed_lease_end_the_booking_of_its_request() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = |id: u8| {
        let filed = filed(&bed, id, 1).expect("the store files the lease");
        filed.expect("a pick")
    };
    let now = Instant::now();

    let sent = lease(1);
    assert_eq!(booked_on(store), (vec![1.0], 1), "booked at its decision");
    lifecycle::dispatched(store, &hand, &a_dispatched(sent.id.0), now).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 0), "its send is read once");

    let given_up = lease(2);
    assert_eq!(booked_on(store), (vec![2.0], 1));
    lifecycle::released(store, &hand, &a_released(given_up.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 0), "a release ends the part");

    let ended = lease(3);
    assert_eq!(booked_on(store), (vec![2.0], 1));
    completed(store, &hand, &a_completed(ended.id.0, ended.booked)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 0), "an end leaves none");
}

#[test]
fn an_end_that_no_dispatch_came_ahead_of_takes_nothing_of_a_send_in_flight() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = 1;
    let load_limits =
        serde_json::json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let bed = bed_of(holding_with(
        document,
        load_limits,
        StageRegistry::builtin(),
    ));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = |id: u8| {
        let filed = filed(&bed, id, 1).expect("the store files the lease");
        filed.expect("a pick")
    };
    let now = Instant::now();
    // Whichever worker takes the unsent request must already have a send in flight.
    let sent = [lease(1), lease(2)];
    assert_ne!(sent[0].booked, sent[1].booked, "a send a worker");
    for lease in &sent {
        let frame = a_dispatched(lease.id.0);
        lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    }
    let unsent = lease(3);
    assert_eq!(booked_on(store), (vec![3.0], 1), "two sends and a part");
    completed(store, &hand, &a_completed(unsent.id.0, unsent.booked)).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(booked_on(store), (vec![2.0], 0), "both sends count on");
}

#[test]
fn a_pick_that_is_filed_no_lease_ends_its_booking() {
    let bed = holding();
    let refused = filed(&bed, 1, 9);
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    assert_eq!(booked_on(&bed.0), (vec![0.0], 0));
}

#[test]
fn a_waiting_ticket_has_its_turn_when_a_single_filing_rolls_back_on_term_ahead() {
    let bed = holding();
    let (store, objects) = (&bed.0, &bed.1);
    let _first = filed(&bed, 1, 1)
        .expect("the store files the lease")
        .expect("first pick");
    let request = Checked::new(frame_of(2, None)).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (refused, ticket) = store.deciding(|world| {
        let (decision, booked) = decide(store, world, objects, &taken, &mut frames, &loads, &own)
            .expect("the engine decides");
        assert!(decision.pick().is_some(), "second request fills the pool");
        let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
        assert!(
            put_out::turned(store, GATEWAY).is_empty(),
            "ticket waits while request 2 holds the booking"
        );
        let refused = issue(store, world, objects, &taken, 9, &decision, booked);
        (refused, ticket)
    });
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    assert_eq!(booked_on(store), (vec![1.0], 1));
    assert_eq!(
        put_out::turned(store, GATEWAY),
        [ticket],
        "waiting ticket receives its turn when TermAhead rolls back the single booking"
    );
    let placed = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert!(placed.pick().is_some(), "its turn came: {placed:?}");
}

#[test]
fn a_seed_that_reads_as_a_leases_number_keeps_its_own_booking() {
    let first = filed(&holding(), 1, 1).expect("the store files the lease");
    let number = first.expect("a pick").id.0;

    let bed = holding();
    let (store, objects) = &bed;
    let hand = open(store, GATEWAY);
    let mut seeded = frame_of(1, None);
    seeded.facts.as_mut().expect("the frame's facts").seed = number;
    let request = Checked::new(seeded).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided =
        store.deciding(|world| decide(store, world, objects, &taken, &mut frames, &loads, &own));
    let (kept, booked) = decided.expect("the engine decides");
    assert!(kept.pick().is_some(), "decided, and not filed: {kept:?}");
    assert_eq!(booked_on(store), (vec![1.0], 1), "under its seed");

    let lease = filed(&bed, 2, 1).expect("the store files the lease");
    let lease = lease.expect("a pick");
    assert_eq!(lease.id.0, number, "the number the seed reads as");
    assert_eq!(booked_on(store), (vec![2.0], 2), "each under its own key");
    lifecycle::released(store, &hand, &a_released(lease.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 1), "the lease's own part");

    let seeded = store.deciding(|world| issue(store, world, objects, &taken, 1, &kept, booked));
    let seeded = seeded.expect("the store files the lease").expect("a pick");
    assert_eq!(booked_on(store), (vec![1.0], 1), "moved under its lease");
    lifecycle::released(store, &hand, &a_released(seeded.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![0.0], 0), "its lease's words end it");
}

/// The next spec never held the old booking, but it still counts the lease's dispatch here.
#[test]
fn a_booked_lease_of_an_earlier_document_moves_no_booking_of_the_next() {
    let bed = holding();
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let earlier = filed(&bed, 1, 1).expect("the store files the lease");
    let earlier = earlier.expect("a pick");
    store
        .apply(holding_under("round_robin", 2))
        .expect("above the first document");
    let next = filed(&bed, 2, 1).expect("the store files the lease");
    let next = next.expect("a pick");
    assert_eq!(booked_on(store), (vec![1.0], 1), "the next document's own");

    let now = Instant::now();
    lifecycle::dispatched(store, &hand, &a_dispatched(earlier.id.0), now).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![2.0], 1), "a send, and no booking");
    lifecycle::released(store, &hand, &a_released(next.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0], 0));
}

#[derive(Debug)]
struct Unwinds;

impl Lifecycle for Unwinds {
    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        panic!("the case's own panic, at an issue");
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        panic!("the case's own panic, at a release");
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for Unwinds {
    fn name(&self) -> &'static str {
        "unwinds"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[test]
fn a_stage_that_unwinds_a_lease_word_leaves_no_part_booked() {
    let first = filed(&holding(), 1, 1).expect("the store files the lease");
    let number = first.expect("a pick").id.0;

    let mut catalog = StageRegistry::builtin();
    let stage = || -> Box<dyn Picker> { Box::new(Unwinds) };
    catalog.picker("unwinds", stage).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "unwinds".into();
    let load_limit =
        serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let bed = bed_of(holding_with(document, load_limit, catalog));
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let unwound = catch_unwind(AssertUnwindSafe(|| filed(&bed, 1, 1)));
    assert!(unwound.is_err(), "the stage's call unwinds the filing");
    assert_eq!(booked_on(store), (vec![1.0], 1), "under the lease on file");
    lifecycle::released(store, &hand, &a_released(number)).expect("the frame reads");
    assert_eq!(
        booked_on(store),
        (vec![0.0], 0),
        "the release ends the part"
    );
}

#[test]
fn a_controller_reads_no_share_and_hands_out_the_whole_room() {
    let served = Controller::served_catalog(StageRegistry::builtin());
    assert!(!served.reads_share(), "a controller's own word");
    let quartered = |catalog: StageRegistry| {
        let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
        document.generation = 1;
        let load_limit = serde_json::json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
        bed_of(holding_at(0.25, document, load_limit, catalog))
    };
    let alone = quartered(StageRegistry::builtin());
    for id in 1..=2 {
        let fits = asked(&alone, (id, GATEWAY), None, false);
        assert!(fits.pick().is_some(), "one pick per worker: {fits:?}");
    }
    let _ticket = ticket_of(&asked(&alone, (3, GATEWAY), None, false));

    let bed = quartered(served);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let lease = |id| {
        filed(&bed, id, 1)
            .expect("the store files the lease")
            .expect("four picks fit on each worker")
    };
    let first = lease(1);
    for id in 2..=8 {
        lease(id);
    }
    let ticket = ticket_of(&asked(&bed, (9, GATEWAY), None, false));
    let turns = put_out::session_of(store, GATEWAY);
    assert!(turns.take().is_empty(), "both workers hold four picks");
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(turns.take(), [ticket], "one worker has room again");
    let turned = asked(&bed, (9, GATEWAY), Some(ticket), false);
    assert!(turned.pick().is_some(), "by the whole room: {turned:?}");
}

#[test]
fn controller_for_ticket_keeps_aged_reserved_headroom_after_close_admission() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = 1;
    let written = serde_json::json!({
        "share": 1.0,
        "load_limits": {
            "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -100, "size": 4, "timeout_ms": 60_000, "limit_percent": 25, "starvation_threshold_ms": 50 },
                { "priority": -1, "size": 4, "timeout_ms": 60_000 },
            ],
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[])
        .expect("the document validates for a host that holds requests");

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(spec).expect("above the unbound start");
    member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let bed = (store, objects);

    let first = asked(&bed, (1, GATEWAY), None, false);
    assert!(
        first.pick().is_some(),
        "first request fills worker to 1: {first:?}"
    );
    let ticket = ticket_of(&asked(&bed, (2, GATEWAY), None, false));

    let aged_at = Instant::now() + Duration::from_millis(60);
    bed.0.with_snapshot(|world| world.applied().sweep(aged_at));
    let ungranted = ticket_of(&asked(&bed, (3, GATEWAY), None, false));

    bed.0
        .with_snapshot(|world| world.applied().front().close_admission());

    let closed = asked(&bed, (3, GATEWAY), Some(ungranted), false);
    assert!(
        matches!(closed, Decision::Shed(_)),
        "ungranted waiting ticket must shed after close: {closed:?}"
    );
    let wrong_gateway = asked(&bed, (4, OTHER), Some(ticket), false);
    assert!(
        matches!(wrong_gateway, Decision::Shed(_)),
        "wrong gateway must not claim aged headroom after close: {wrong_gateway:?}"
    );
    let turned = asked(&bed, (2, GATEWAY), Some(ticket), false);
    assert!(
        turned.pick().is_some(),
        "already-granted aged turn must pick reserved headroom after close_admission: {turned:?}"
    );
}

#[test]
fn a_controller_single_dispatch_converts_its_booking_in_place_without_closing_the_worker() {
    let mut document = PolicySpec::preset("round_robin").expect("preset of this build");
    document.generation = 1;
    let load_limits = serde_json::json!({
        "single": [{
            "limit": 3,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.requests" }],
        }]
    });
    let spec = holding_with(document, load_limits, StageRegistry::builtin());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(spec).expect("above the unbound start");
    member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let bed = (store, objects);
    let hand = open(&bed.0, GATEWAY);

    let first = filed(&bed, 1, 1)
        .expect("the store files the lease")
        .expect("1/3 fits");
    let second = filed(&bed, 2, 1)
        .expect("the store files the lease")
        .expect("2/3 fits");
    assert_eq!(booked_on(&bed.0), (vec![2.0], 2));

    let now = Instant::now();
    lifecycle::dispatched(&bed.0, &hand, &a_dispatched(first.id.0), now).expect("the frame reads");
    assert_eq!(booked_on(&bed.0), (vec![2.0], 1));

    let third = asked(&bed, (3, GATEWAY), None, false);
    assert!(
        third.pick().is_some(),
        "dispatch converted in place without closing the worker: {third:?}"
    );
    lifecycle::released(&bed.0, &hand, &a_released(first.id.0)).expect("the frame reads");
    lifecycle::released(&bed.0, &hand, &a_released(second.id.0)).expect("the frame reads");
}

#[test]
fn controller_single_reopened_worker_does_not_funnel_lower_band_burst() {
    use smg_worker::load::state::one_rank_load;

    let mut document = PolicySpec::preset("round_robin").expect("preset");
    document.generation = 1;
    let written = serde_json::json!({
        "share": 1.0,
        "load_limits": {
            "single": [{
                "limit": 112,
                "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
            }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -100, "size": 32, "timeout_ms": 60_000, "limit_percent": 50 },
                { "priority": 0, "size": 32, "timeout_ms": 60_000, "limit_percent": 100 },
            ],
        },
    });
    let admission = serde_json::from_value(written).expect("admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates");

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(spec).expect("spec applies");
    let ids: Vec<_> = (0..16).map(|i| member(&store, &objects, i)).collect();
    MemoryStore::set_term(&store, 1);
    let bed = (store, objects);

    // Staff the pool before reporting loads.
    let mut staff = frame_of(1, None);
    staff.facts.as_mut().expect("facts").priority = 0;
    assert!(answered(&bed, staff, GATEWAY, false).pick().is_some());

    let mut now = Instant::now();
    let mut report = |loads: &[i32; 16]| {
        now += Duration::from_secs(1);
        let entries = ids
            .iter()
            .zip(loads)
            .map(|(&id, &running)| {
                let row = bed.1.read_row(id).expect("row").facts;
                let mut load = one_rank_load(0, 0.0, 0.0);
                load.loads[0].dp_rank = i32::from(row.dp_rank);
                load.loads[0].num_running_reqs = running;
                load.sampled_at = Some(now);
                (row.key, load)
            })
            .collect();
        let snap = LoadSnapshot::from_loads_for_test(entries);
        bed.0
            .with_snapshot(|world| world.applied().reported(&snap, now));
    };

    report(&[56; 16]);
    let t1 = ticket_of(&asked(&bed, (2, GATEWAY), None, false));
    let t2 = ticket_of(&asked(&bed, (3, GATEWAY), None, false));

    let mut one_open = [52; 16];
    one_open[0] = 50;
    report(&one_open);

    let p1 = asked(&bed, (2, GATEWAY), Some(t1), false);
    let picked1 = p1.pick().expect("T1 takes reopened W0");
    assert_eq!(
        picked1.targets.first().expect("target").id,
        ids[0],
        "T1 must land on reopened W0"
    );
    let still_held = asked(&bed, (3, GATEWAY), Some(t2), false);
    assert_eq!(
        ticket_of(&still_held),
        t2,
        "controller must not wake T2 onto single reopened worker W0 at 51"
    );

    let mut second_open = one_open;
    second_open[1] = 50;
    report(&second_open);
    let p2 = asked(&bed, (3, GATEWAY), Some(t2), false);
    let picked2 = p2.pick().expect("T2 wakes once W1 reopens at 50");
    assert_eq!(
        picked2.targets.first().expect("target").id,
        ids[1],
        "T2 must spread onto reopened W1"
    );
}
