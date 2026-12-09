//! The cases of a frame an admission holds: the ticket a controller
//! answers, the ask that states it, and the gateway that gives it up.
//! Each asks [`decide`] as a deciding thread asks it, under a document
//! whose admission holds requests ([`holding_under`]).

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::*;
use crate::{
    engine::{decision::ADMISSION, framework::admission::booked::tests::booked},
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

mod left;
mod pair;
mod put_out;
mod sends;

/// The term the cases' requests are judged under.
const TERM: u64 = 3;

/// [`held_under`] the `round_robin` preset, whose binding names no target
/// source.
fn holding() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    held_under("round_robin")
}

/// A store whose document is the preset `name` and holds every band under
/// zero of [`BOOKED`] ([`holding_under`]), with two workers: two requests
/// fit under its load limit.
fn held_under(name: &str) -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    bed_of(holding_under(name, 1))
}

/// A store under `document` with two workers, which mints its leases
/// under term 1.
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

/// The frame of request `id` in the band -100, which states `ticket`
/// and says that its host holds requests.
fn frame_of(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame_for(BOOKED, id, u64::from(id));
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

/// What a request of the band -100 is answered, as `gateway`'s frame under
/// [`TERM`] ([`answered`]): `ticket` is the one the frame states.
fn asked(
    bed: &(Arc<MemoryStore>, Arc<Objects<Members>>),
    (id, gateway): (u8, GatewayId),
    ticket: Option<u64>,
    older: bool,
) -> Decision {
    answered(bed, frame_of(id, ticket), gateway, older)
}

/// What `frame` is answered as `gateway`'s under [`TERM`]: `older` says
/// that the frame's stream took it over a session that takes no ticket.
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

/// The ticket of a queue answer.
pub(super) fn ticket_of(decision: &Decision) -> u64 {
    match decision {
        Decision::Queue(queue) => queue.ticket,
        other => panic!("no ticket: {other:?}"),
    }
}

/// A request with no room is answered a queue ticket whose number bears
/// the term it was judged under, over the file's count. Asked again with
/// that ticket while it waits, the request is answered the same ticket.
/// A ticket is its gateway's: another gateway that states it takes a
/// ticket of its own.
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

/// A controller issues no ticket over a session that takes none: the
/// request is shed where it would be held, under the admission's name, as
/// at the cap. A ticket such a frame states is not read. A request that
/// fits is placed all the same.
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

/// A controller issues a ticket to a frame that says its host holds
/// requests, and to no other. A frame that does not say so is shed where
/// it would be held, under the admission's name, as at the cap, over a
/// session that takes tickets too. No ticket is filed for it: the next
/// frame that says the word takes the number behind the last one. The
/// ticket such a frame states is not read, and one that fits is placed.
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

/// A frame that names its worker is held at its gateway's word on each
/// road such a frame is decided by. Under a binding that names no target
/// source its number is not read. Under the hash ring document it is held
/// to the place its number reaches, and it leaves that hold where every
/// worker is over its thresholds.
///
/// On each road a frame with no room takes a ticket under its term, and
/// the same ticket while it waits.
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

/// A `Released` frame that names a ticket gives it up in the engine's
/// file, at the word of the gateway that holds it. Asked again with the
/// ticket, the request is a new arrival. The word of another gateway
/// moves nothing, and neither does a ticket on file no more.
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

/// A controller that runs alone leads under the same term behind every
/// start, and each run's file starts its count at a draw of its own. So
/// the number a request held in the run before names no ticket of this
/// run, though this run minted numbers for another request of its
/// gateway. Its request is a new arrival: it takes a ticket of its own
/// behind the one that waits. At that ticket's turn the ticket's own
/// request is placed, and the request of the run before waits on.
#[test]
fn a_frame_that_states_a_number_of_the_run_before_is_a_new_arrival() {
    // The run before: its load limit is full, and request 3 takes a ticket.
    let before = holding();
    for id in 1..=2 {
        asked(&before, (id, GATEWAY), None, false);
    }
    let old = ticket_of(&asked(&before, (3, GATEWAY), None, false));

    // The run behind the restart, a store and an engine of its own under
    // the same term: its load limit is full, and request 6 takes a ticket.
    let behind = holding();
    let store = &behind.0;
    let hand = open(store, GATEWAY);
    let fitted = [4, 5].map(|id| {
        let filed = filed(&behind, id, 1).expect("the store files the lease");
        filed.expect("a pick")
    });
    let theirs = ticket_of(&asked(&behind, (6, GATEWAY), None, false));

    // Request 3 states its old number to this run.
    let mine = ticket_of(&asked(&behind, (3, GATEWAY), Some(old), false));

    // Room for one opens, and the first ticket's turn comes. Request 3
    // asks first, then the ticket's own request.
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

/// A request of the band -100 decided and filed under `term`, as a
/// deciding thread does behind [`decide`]: the lease [`issue`] files for
/// its pick, or the store's refusal.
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
        issue(store, world, &taken, term, &decision, booked)
    })
}

/// What the one load limit of the store's document reads, and how many parts
/// stand booked under its engine.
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

/// A request that books its part keeps the booking under its lease from
/// the filing on, and the words the file tells of that lease end it. A
/// dispatch moves the part to the count of sends: the load limit reads the
/// request once. A release ends the part. An end that no dispatch came
/// ahead of leaves no booking behind it.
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

/// An end that no dispatch came ahead of ends no send: a count takes a
/// single at its dispatch, and this one never went. So the request of
/// its worker that is in flight counts on across the upkeep's pass.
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
    // The two workers take turns: each holds a send, whichever the
    // third request books.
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

/// A pick that is filed no lease books no part from there. The store
/// refuses a lease under a term above its own, and the booking the
/// decision kept ends with the refusal.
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

/// A seed that reads as a lease's number shares no booking with that
/// lease. One request is decided under such a seed and is not filed yet.
/// Another is filed the lease of that number, and both bookings stand,
/// each under its own key. The lease's release ends its own part alone.
/// The first request is filed then, and the words of its lease end its
/// part.
#[test]
fn a_seed_that_reads_as_a_leases_number_keeps_its_own_booking() {
    // The number of the first lease a store files under term 1.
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

    let seeded = store.deciding(|world| issue(store, world, &taken, 1, &kept, booked));
    let seeded = seeded.expect("the store files the lease").expect("a pick");
    assert_eq!(booked_on(store), (vec![1.0], 1), "moved under its lease");
    lifecycle::released(store, &hand, &a_released(seeded.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![0.0], 0), "its lease's words end it");
}

/// A lease outlives the document it was issued under. Its request's part
/// was booked on that document's load limits, and the next document's load
/// limits never held it. The words of the lease move no booking there, and
/// its dispatch is counted as any send.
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

/// The `random` picker, whose call panics at each issue and at each
/// release it is told.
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

/// A stage's call that unwinds leaves no part booked for good. The file
/// tells a filed lease to the booking ahead of its stages: a stage that
/// unwinds the filing leaves the lease on file, with the booking under
/// its number. The release of that lease ends the booking, though the
/// same stage unwinds its telling too.
#[test]
fn a_stage_that_unwinds_a_lease_word_leaves_no_part_booked() {
    // The number of the first lease a store files under term 1.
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

/// A controller reads no `share`: it keeps one room for every gateway,
/// and says so of itself over whatever catalog it is handed. Each hold is
/// built at the whole share under that word. So under a spec that states
/// a quarter both requests fit under the load limit of two, and the third
/// takes a ticket. That ticket's turn comes where one request's part ends,
/// as the whole room has it. A host that reads the share passes one request
/// under the same spec. It keeps to its share but for one part, and one
/// part beside the request judged is over a quarter of two: the second
/// waits. (At a half that host would place both, its half and one part
/// more, as the controller does.)
#[test]
fn a_controller_reads_no_share_and_hands_out_the_whole_room() {
    let served = Controller::served_catalog(StageRegistry::builtin());
    assert!(!served.reads_share(), "a controller's own word");
    let quartered = |catalog: StageRegistry| {
        let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
        document.generation = 1;
        let load_limit = serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        bed_of(holding_at(0.25, document, load_limit, catalog))
    };
    let alone = quartered(StageRegistry::builtin());
    let fits = asked(&alone, (1, GATEWAY), None, false);
    assert!(fits.pick().is_some(), "nothing stands beside it: {fits:?}");
    let held = asked(&alone, (2, GATEWAY), None, false);
    assert!(
        matches!(held, Decision::Queue(_)),
        "one part beside it is over the quarter: {held:?}"
    );

    let bed = quartered(StageRegistry::builtin().reading_no_share());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = filed(&bed, 1, 1).expect("the store files the lease");
    let first = first.expect("a pick");
    let second = filed(&bed, 2, 1).expect("the store files the lease");
    assert!(second.is_some(), "both fit under the whole room");
    let ticket = ticket_of(&asked(&bed, (3, GATEWAY), None, false));
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    // Time is no event of a load limit: the controller's tick wakes the order.
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let turned = asked(&bed, (3, GATEWAY), Some(ticket), false);
    assert!(turned.pick().is_some(), "by the whole room: {turned:?}");
}
