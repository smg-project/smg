use std::time::{Duration, Instant};

use tonic::{Code, Status};

use super::{
    asserted, by_key, release_unlisted, restore, restore_pins, stated, Asserted, KeysRead, Pages,
    Pinned, RestoreCounts, LEASES_MAX, STEP,
};
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        sticky_sessions::{
            Claim, SessionExpiry, SessionPins, SessionRule, SessionTable, SessionVerdict,
        },
        view::{fingerprint, Session, WorkerId},
    },
    service::{proto, protocol::frame_ranges::MAX_REQUEST_ID},
    store::{identity, GatewayId, LeaseState, MemoryStore, WorkerFacts},
    tracking::lease::{LeaseId, Side},
};

fn hello(leases: u32, pins: u32) -> proto::Hello {
    proto::Hello {
        lease_count: leases,
        pin_count: pins,
        ..proto::Hello::default()
    }
}

pub(crate) fn single(id: u64) -> proto::LeaseAssertion {
    proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: id >> LeaseId::MINTED_UNDER,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: b"a request".to_vec(),
        worker_id: 7,
        ..proto::LeaseAssertion::default()
    }
}

pub(crate) fn counted(leases: u32, pins: u32) -> Pages {
    let pages = Pages::counted(&hello(leases, pins), 3).expect("a count inside the bound");
    pages.expect("a Hello that counts takes pages")
}

pub(crate) fn page(leases: Vec<proto::LeaseAssertion>, last: bool) -> proto::HelloPage {
    proto::HelloPage {
        leases,
        last,
        ..proto::HelloPage::default()
    }
}

fn refused<T: std::fmt::Debug>(read: Result<T, Status>) -> (Code, String) {
    let status = read.expect_err("a refusal");
    (status.code(), status.message().to_owned())
}

#[test]
fn a_hello_takes_pages_where_it_counts_a_lease_or_a_pin_on_protocol_3() {
    let takes = |hello: &proto::Hello, protocol| {
        let pages = Pages::counted(hello, protocol).expect("a count inside the bound");
        pages.is_some()
    };
    assert!(takes(&hello(1, 0), 3));
    assert!(takes(&hello(0, 1), 3));
    assert!(takes(&hello(LEASES_MAX, 0), 3), "the bound itself is taken");
    assert!(!takes(&hello(0, 0), 3), "a Hello that counts nothing");
    assert!(!takes(&hello(4, 4), 2), "a session of the protocol before");
    assert!(!takes(&hello(LEASES_MAX + 1, 0), 2));
}

#[test]
fn a_hello_that_counts_past_the_bound_is_refused_before_a_page() {
    assert_eq!(LEASES_MAX, 65_536);
    assert_eq!(size_of::<Asserted>() * 65_536, 13 << 19);
    let past = Pages::counted(&hello(LEASES_MAX + 1, 0), 3);
    assert_eq!(
        refused(past),
        (
            Code::ResourceExhausted,
            "Hello counts 65537 leases and 0 pins: a Hello counts 65536 of each at most".to_owned()
        )
    );
    assert_eq!(size_of::<Pinned>() * 65_536, 2 << 20);
    let pins = Pages::counted(&hello(1, LEASES_MAX + 1), 3);
    assert_eq!(refused(pins).0, Code::ResourceExhausted);
    assert!(Pages::counted(&hello(LEASES_MAX, LEASES_MAX), 3)
        .expect("a Hello at both bounds")
        .is_some());
}

#[test]
fn a_page_lists_no_more_than_its_hello_counts_and_only_the_last_lists_nothing() {
    let mut pages = counted(2, 1);
    let three = page(vec![single(1), single(2), single(3)], false);
    assert_eq!(
        refused(pages.page(&three)),
        (
            Code::InvalidArgument,
            "HelloPage lists past its Hello's counts: 3 leases of 2 and 0 pins of 1".to_owned()
        )
    );
    let pins = proto::HelloPage {
        pins: vec![proto::Pin::default(); 2],
        ..proto::HelloPage::default()
    };
    assert_eq!(
        refused(pages.page(&pins)).1,
        "HelloPage lists past its Hello's counts: 0 leases of 2 and 2 pins of 1"
    );
    assert_eq!(
        refused(pages.page(&page(Vec::new(), false))),
        (
            Code::InvalidArgument,
            "HelloPage lists no lease and no pin and is not the last".to_owned()
        )
    );
    pages
        .page(&page(vec![single(1), single(2)], false))
        .expect("two of two");
    assert!(!pages.whole());
    assert_eq!(
        refused(pages.page(&page(vec![single(3)], true))).1,
        "HelloPage lists past its Hello's counts: 3 leases of 2 and 0 pins of 1"
    );
    let pin = proto::HelloPage {
        pins: vec![proto::Pin::default()],
        ..proto::HelloPage::default()
    };
    pages.page(&pin).expect("one pin of one");
    pages.page(&page(Vec::new(), true)).expect("the last page");
    assert!(pages.whole());
    assert_eq!((pages.leases(), pages.pins()), (2, 1));
    assert_eq!(pages.steps().map(<[_]>::len).collect::<Vec<_>>(), [2]);
    assert_eq!(pages.pin_steps().count(), 0);
}

#[test]
fn an_assertion_that_reads_wrong_is_refused_by_its_fields_path() {
    type Turn = fn(&mut proto::LeaseAssertion);
    let wrong: [(Turn, &str); 9] = [
        (|said| said.lease = None, "lease is not stated"),
        (
            |said| said.lease.as_mut().expect("a lease").side = 0,
            "lease.side names none this version knows",
        ),
        (
            |said| said.lease.as_mut().expect("a lease").side = 77,
            "lease.side names none this version knows",
        ),
        (
            |said| said.lease.as_mut().expect("a lease").kind = 0,
            "lease.kind names none this version knows",
        ),
        (|said| said.dp_rank = 65_536, "dp_rank is past sixteen bits"),
        (
            |said| said.lease.as_mut().expect("a lease").id = 0,
            "lease.id is 0, which names none",
        ),
        (
            |said| said.worker_id = 0,
            "worker_id is 0, which names none",
        ),
        (
            |said| said.request_id = vec![b'r'; MAX_REQUEST_ID + 1],
            "request_id is longer than a request's id",
        ),
        (
            |said| said.lease.as_mut().expect("a lease").term = 9,
            "lease.term is not the term its id was minted under",
        ),
    ];
    for (turn, why) in wrong {
        let mut said = single(3 << LeaseId::MINTED_UNDER | 5);
        assert!(asserted(4, &said).expect("it reads").is_some());
        turn(&mut said);
        assert_eq!(
            refused(asserted(4, &said)),
            (Code::InvalidArgument, format!("HelloPage.leases[4].{why}"))
        );
        let mut pages = counted(2, 0);
        let held = page(vec![single(1), said], true);
        assert_eq!(
            refused(pages.page(&held)).1,
            format!("HelloPage.leases[1].{why}")
        );
        assert_eq!((pages.leases(), pages.whole()), (0, false));
        assert_eq!(pages.steps().count(), 0);
    }
}

pub(crate) fn sided(id: u64, side: proto::Side) -> proto::LeaseAssertion {
    let mut said = single(id);
    said.lease.as_mut().expect("a lease").side = side.into();
    said
}

#[test]
fn a_lease_this_build_does_not_restore_is_read_and_left_out() {
    let chosen = |said: proto::LeaseAssertion| proto::LeaseAssertion {
        chosen: true,
        ..said
    };
    let own = single(1 << 63 | 13);
    let left_out = [sided(11, proto::Side::Encode), own];
    for said in &left_out {
        assert!(asserted(0, said).expect("it reads").is_none(), "{said:?}");
    }
    let mirror = asserted(0, &chosen(single(12)))
        .expect("chosen single reads")
        .expect("chosen single is a mirror");
    assert!((mirror.mirror, mirror.chosen, mirror.lease.session) == (true, false, Session::NONE));
    let mut sent_prefill = chosen(sided(15, proto::Side::Prefill));
    sent_prefill.dispatched = true;
    let kept = [sent_prefill, chosen(sided(15, proto::Side::Decode))];
    let read = kept
        .each_ref()
        .map(|said| asserted(0, said).expect("it reads").expect("a side"));
    assert_eq!(
        read.map(|side| (side.lease.side, side.dispatched, side.chosen)),
        [(Side::Prefill, true, false), (Side::Decode, false, true)]
    );
    let mut sent = chosen(sided(15, proto::Side::Decode));
    sent.dispatched = true;
    let sent = asserted(0, &sent).expect("it reads").expect("a side");
    assert_eq!((sent.dispatched, sent.chosen), (true, false));
    let mut pages = counted(6, 0);
    let mut listed = left_out.to_vec();
    listed.push(chosen(single(12)));
    listed.extend(kept);
    listed.push(single(14));
    pages.page(&page(listed, true)).expect("six of six");
    assert_eq!(pages.leases(), 6);
    assert_eq!(pages.steps().map(<[_]>::len).collect::<Vec<_>>(), [4]);
    let mut odd = sided(11, proto::Side::Encode);
    odd.worker_id = 0;
    assert_eq!(
        refused(asserted(2, &odd)).1,
        "HelloPage.leases[2].worker_id is 0, which names none"
    );
}

#[test]
fn the_sides_listed_under_one_id_are_a_leases_and_stand_in_one_step() {
    let mut pages = counted(2, 0);
    let first = page(vec![single(1)], false);
    pages.page(&first).expect("the first page reads");
    let last = page(vec![sided(1, proto::Side::Decode)], true);
    assert_eq!(
        refused(pages.page(&last)),
        (
            Code::InvalidArgument,
            "HelloPage.leases[].lease.side of the lease 1 names a single's lease and a pair's side"
                .to_owned()
        )
    );
    let mut reserved = sided(2, proto::Side::Decode);
    reserved.lease.as_mut().expect("a lease").kind = proto::LeaseKind::Reservation.into();
    let two_kinds = page(vec![sided(2, proto::Side::Prefill), reserved], true);
    assert_eq!(
        refused(counted(2, 0).page(&two_kinds)).1,
        "HelloPage.leases[].lease.kind of the lease 2 differs between its two sides"
    );

    let step = u64::try_from(STEP).expect("a step fits");
    let mut listed: Vec<_> = (1..step).map(single).collect();
    listed.extend([proto::Side::Decode, proto::Side::Prefill].map(|side| sided(step, side)));
    listed.push(single(step + 1));
    let mut pages = counted(u32::try_from(listed.len()).expect("a count"), 0);
    pages.page(&page(listed, true)).expect("the counted leases");
    let steps: Vec<Vec<(u64, Side)>> = pages
        .steps()
        .map(|step| {
            step.iter()
                .map(|side| (side.lease.id.0, side.lease.side))
                .collect()
        })
        .collect();
    assert_eq!(
        steps.iter().map(Vec::len).collect::<Vec<_>>(),
        [STEP + 1, 1]
    );
    let pair = [(step, Side::Prefill), (step, Side::Decode)];
    assert_eq!(
        steps[0][STEP - 1..],
        pair,
        "the prefill ahead of its decode"
    );
}

#[test]
fn the_listed_singles_stand_once_each_in_steps() {
    let mut said = single(5 << LeaseId::MINTED_UNDER | 9);
    said.dp_rank = 3;
    said.dispatched = true;
    said.age_ms = 12_345;
    let lease = said.lease.as_mut().expect("a lease");
    (lease.session_key, lease.tokens, lease.target_index) = (41, 100, 2);
    let read = asserted(0, &said).expect("it reads").expect("a single");
    assert_eq!(read.lease.id, LeaseId(5 << LeaseId::MINTED_UNDER | 9));
    assert_eq!(read.lease.booked, WorkerId(7));
    assert_eq!((read.lease.session.get(), read.lease.tokens), (41, 100));
    assert_eq!(read.lease.target_index, 0);
    assert_eq!((read.term, read.rank, read.dispatched), (5, 3, true));

    let many = u32::try_from(STEP).expect("a step fits") + 2;
    let mut pages = counted(many + 1, 0);
    let ids = (1..=u64::from(many)).rev().chain([7]);
    pages
        .page(&page(ids.map(single).collect(), true))
        .expect("the counted leases");
    assert_eq!(pages.leases(), many + 1, "the listed, twice-listed too");
    let steps: Vec<Vec<u64>> = pages
        .steps()
        .map(|step| step.iter().map(|single| single.lease.id.0).collect())
        .collect();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0], (1..=512).collect::<Vec<u64>>());
    assert_eq!(steps[1], [513, 514]);
}

#[test]
fn a_worker_the_store_does_not_list_is_read_by_the_key_its_page_states() {
    let store = MemoryStore::new();
    let registered = |key: &str| WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let (a, b) = ("http://a:8000", "http://b:8000");
    let [listed, other] = [a, b].map(|key| store.upsert(registered(key)).id());
    let key = |key: &str| fingerprint(key.as_bytes());
    let [was_a, was_b] = [a, b].map(|key| identity(key, 77).0);
    assert!(!store.holds(WorkerId(was_a)) && !store.holds(WorkerId(was_b)));
    let side = |id: u64, worker_id: u64, worker_key: u64| proto::LeaseAssertion {
        worker_id,
        worker_key,
        ..single(id)
    };
    let pinned = |session: u64, worker_key: u64| proto::Pin {
        worker_key,
        ..pin(session, was_b, 0)
    };
    let said = proto::HelloPage {
        pins: vec![pinned(41, key(b)), pinned(42, 0)],
        ..page(
            vec![
                side(1, was_a, key(a)),
                side(2, listed.0, key(b)),
                side(3, was_a, 0),
                side(4, was_a, key("http://c:8000")),
            ],
            true,
        )
    };
    let mut pages = counted(4, 2);
    pages.page(&said).expect("the page reads");
    let left = pages.follow_keys(&store, &mut KeysRead::default());
    assert!(!left, "six rows are one step");
    let sides = pages.steps().flatten();
    let booked: Vec<u64> = sides.map(|side| side.lease.booked.0).collect();
    assert_eq!(booked, [listed.0, listed.0, was_a, was_a]);
    let pins = pages.pin_steps().flatten();
    let workers: Vec<u64> = pins.map(|pin| pin.worker.0).collect();
    assert_eq!(workers, [other.0, was_b]);

    let many = u64::try_from(STEP).expect("a step fits") + 2;
    let sides = (1..=many).map(|id| side(id, was_a, key(a))).collect();
    let said = proto::HelloPage {
        pins: vec![pinned(41, key(b))],
        ..page(sides, true)
    };
    let mut pages = counted(u32::try_from(many).expect("a count"), 1);
    pages.page(&said).expect("the page reads");
    let mut read = KeysRead::default();
    let steps = [(); 3].map(|()| pages.follow_keys(&store, &mut read));
    assert_eq!(steps, [true, false, false]);
    assert!(pages
        .steps()
        .flatten()
        .all(|side| side.lease.booked == listed));
    assert!(pages.pin_steps().flatten().all(|pin| pin.worker == other));

    let shared = by_key(vec![(WorkerId(1), 9), (WorkerId(2), 9), (WorkerId(3), 8)]);
    assert_eq!(
        (shared.get(&9), shared.get(&8)),
        (Some(&None), Some(&Some(WorkerId(3))))
    );
}

const SECOND: u64 = 1_000_000;

const NONE: WorkerId = WorkerId(0);

/// Pass idle time in seconds for a rank-zero pin. The page uses milliseconds.
pub(crate) fn pin(key: u64, worker: u64, idle_s: u32) -> proto::Pin {
    proto::Pin {
        key,
        worker_id: worker,
        idle_ms: idle_s * 1_000,
        ..proto::Pin::default()
    }
}

pub(crate) fn pin_page(pins: Vec<proto::Pin>, last: bool) -> proto::HelloPage {
    proto::HelloPage {
        pins,
        last,
        ..proto::HelloPage::default()
    }
}

fn pinned(pins: Vec<proto::Pin>) -> Pages {
    let count = u32::try_from(pins.len()).expect("a count");
    let mut pages = counted(0, count.max(1));
    pages.page(&pin_page(pins, true)).expect("the page reads");
    pages
}

pub(crate) fn keyed_document(ttl_s: u32, sweep_s: u32) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    document.generation = 1;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the preset's rule");
    (rule.ttl_s, rule.sweep_s) = (ttl_s, sweep_s);
    document
}

fn running(document: &PolicySpec) -> MemoryStore {
    let store = MemoryStore::new();
    let spec = AppliedSpec::validate(document).expect("a valid document");
    store.apply(spec).expect("above the unbound start");
    store
}

fn restored(store: &MemoryStore, pages: &Pages, now: Instant) -> u32 {
    let steps = pages.pin_steps();
    steps
        .map(|step| restore_pins(store, |_, _| true, step, now))
        .sum()
}

fn held(store: &MemoryStore, key: u64) -> Option<(SessionPins, SessionExpiry)> {
    let key = Session::from_raw(key);
    store.with_snapshot(|world| world.spec().engine().sessions().held(key))
}

fn rule(store: &MemoryStore) -> SessionRule {
    store.with_snapshot(|world| {
        let binding = world.spec().engine().binding_at(0);
        binding
            .and_then(|binding| binding.sessions)
            .expect("a rule")
    })
}

/// Leave enough clock history to subtract the pins' idle times.
fn late() -> Instant {
    Instant::now() + Duration::from_secs(7_200)
}

#[test]
fn the_listed_pins_stand_once_a_key_in_steps_and_one_that_names_none_is_left_out() {
    let odd = [
        pin(0, 7, 0),
        pin(1, 0, 0),
        proto::Pin {
            dp_rank: 65_536,
            ..pin(1, 7, 0)
        },
    ];
    for said in &odd {
        assert!(Pinned::of(said).is_none(), "{said:?}");
    }
    let many = u32::try_from(STEP).expect("a step fits") + 2;
    let keys = (1..=u64::from(many)).rev();
    let mut listed: Vec<proto::Pin> = keys.map(|key| pin(key, 7, 60)).collect();
    listed.extend(odd);
    listed.push(proto::Pin {
        dp_rank: 3,
        model: "another".to_owned(),
        ..pin(9, 8, 5)
    });
    let mut pages = counted(0, many + 4);
    pages
        .page(&pin_page(listed, true))
        .expect("the counted pins");
    assert_eq!(pages.pins(), many + 4, "the listed, left out or not");
    let steps: Vec<&[Pinned]> = pages.pin_steps().collect();
    assert_eq!(steps.iter().map(|step| step.len()).sum::<usize>(), 514);
    assert_eq!(steps.len(), 2);
    let keys: Vec<u64> = steps[0].iter().map(|pin| pin.key).collect();
    assert_eq!(keys, (1..=512).collect::<Vec<u64>>());
    let ninth = steps[0][8];
    assert_eq!(
        (ninth.worker, ninth.idle_ms, ninth.rank),
        (WorkerId(8), 5_000, 3),
        "the one that idled the shorter time"
    );
}

#[test]
fn a_listed_pin_returns_to_its_key_with_the_idle_time_it_has_left() {
    let store = running(&keyed_document(600, 60));
    let now = late();
    let at = store.micros(now);
    assert_eq!(restored(&store, &pinned(vec![pin(41, 7, 30)]), now), 1);
    let ends = (at + 570 * SECOND).next_multiple_of(60 * SECOND);
    let pins = [WorkerId(7), NONE];
    assert_eq!(held(&store, 41), Some((pins, SessionExpiry::At(ends))));
    let key = Session::from_raw(41);
    let read = rule(&store);
    let (told, followed) = store.with_snapshot(|world| {
        let table = world.spec().engine().sessions();
        let told = table.pins_and_idle_at(key, at);
        (told, table.lookup(key, at + 10 * SECOND, &read))
    });
    assert_eq!(
        told,
        Some((pins, 30 * SECOND)),
        "the idle time the page said"
    );
    assert_eq!(followed, pins);
    let renewed = (at + 610 * SECOND).next_multiple_of(60 * SECOND);
    assert_eq!(held(&store, 41), Some((pins, SessionExpiry::At(renewed))));
}

#[test]
fn a_pin_restores_nothing_on_an_unlisted_worker_past_its_end_or_under_no_rule() {
    let now = late();
    let pages = pinned(vec![pin(41, 7, 30), pin(42, 8, 30), pin(43, 7, 700)]);
    let store = running(&keyed_document(600, 60));
    let seventh = |worker, rank| (worker, rank) == (WorkerId(7), 0);
    let steps = pages.pin_steps();
    let stand: u32 = steps
        .map(|step| restore_pins(&store, seventh, step, now))
        .sum();
    assert_eq!(stand, 1);
    assert!(held(&store, 41).is_some());
    assert_eq!(held(&store, 42), None, "on a worker that is not listed");
    assert_eq!(held(&store, 43), None, "past its end");

    let mut unruled = PolicySpec::preset("random").expect("a preset of this build");
    unruled.generation = 1;
    let unruled = running(&unruled);
    assert_eq!(restored(&unruled, &pages, now), 0);
    assert_eq!(held(&unruled, 41), None);
}

#[test]
fn a_restored_pin_ends_by_the_shortest_idle_time_among_the_documents_rules() {
    let mut document = keyed_document(3_600, 120);
    let mut short = document.bindings[0].clone();
    short.matcher.model = "short".to_owned();
    let mut stated = document.rule(0).cloned().expect("the preset's rule");
    (stated.ttl_s, stated.sweep_s) = (600, 60);
    short.sessions = Some("short".to_owned());
    document.bindings.insert(0, short);
    document.set_rule(0, Some(stated));
    let store = running(&document);
    let now = late();
    let at = store.micros(now);
    let pages = pinned(vec![pin(41, 7, 1_200), pin(42, 7, 300)]);
    assert_eq!(restored(&store, &pages, now), 1);
    assert_eq!(held(&store, 41), None);
    let ends = (at + 300 * SECOND).next_multiple_of(60 * SECOND);
    let pins = [WorkerId(7), NONE];
    assert_eq!(held(&store, 42), Some((pins, SessionExpiry::At(ends))));

    let forever = running(&keyed_document(u32::MAX, u32::MAX));
    assert_eq!(
        restored(&forever, &pinned(vec![pin(41, 7, 86_400)]), now),
        1
    );
    assert_eq!(held(&forever, 41), Some((pins, SessionExpiry::Never)));
}

#[test]
fn a_pin_stated_at_the_fields_most_returns_only_where_no_rule_states_an_idle_time() {
    let stated = |key, idle_ms| proto::Pin {
        idle_ms,
        ..pin(key, 7, 0)
    };
    let pages = pinned(vec![stated(41, u32::MAX), stated(42, u32::MAX - 1)]);
    let now = late();
    // Sixty days: longer than the 49.7 the field can say.
    let ruled = running(&keyed_document(60 * 86_400, 60));
    assert_eq!(restored(&ruled, &pages, now), 1);
    assert_eq!(held(&ruled, 41), None, "its age is not known");
    assert!(held(&ruled, 42).is_some(), "a time the field can say");

    let forever = running(&keyed_document(u32::MAX, u32::MAX));
    assert_eq!(restored(&forever, &pages, now), 2);
    let pins = [WorkerId(7), NONE];
    assert_eq!(held(&forever, 41), Some((pins, SessionExpiry::Never)));
}

#[test]
fn a_stated_pin_is_written_where_no_life_a_decision_began_stands() {
    let read = rule(&running(&keyed_document(600, 60)));
    let table = SessionTable::new(60 * SECOND);
    let ends = (Some(600 * SECOND), 60 * SECOND);
    let now = 7_200 * SECOND;
    let (seven, eight, nine) = (WorkerId(7), WorkerId(8), WorkerId(9));
    let key = Session::from_raw;
    let (pins, forgets) = (
        |at: u64| table.pins(key(at)),
        |at: u64| table.held(key(at)).map(|held| held.1),
    );

    table.dispatched(key(1), SessionVerdict::Pinned, nine, now - SECOND);
    assert_eq!(forgets(1), Some(SessionExpiry::Unread));
    assert!(table.restored(key(1), seven, 30 * SECOND, now, ends));
    assert_eq!(pins(1), Some([seven, NONE]));
    assert_eq!(forgets(1), Some(SessionExpiry::At(now + 600 * SECOND)));
    assert!(table.restored(key(1), eight, 10 * SECOND, now, ends));
    assert!(!table.restored(key(1), seven, 20 * SECOND, now, ends));
    assert!(
        table.restored(key(1), eight, 20 * SECOND, now, ends),
        "held"
    );
    assert_eq!(pins(1), Some([eight, NONE]));

    assert_eq!(table.lookup(key(2), now, &read), [NONE; 2]);
    assert!(!table.restored(key(2), seven, 0, now + SECOND, ends));
    assert_eq!(pins(2), Some([NONE; 2]));
    table.dispatched(key(2), SessionVerdict::Pinned, nine, now);
    assert!(!table.restored(key(2), seven, 0, now + SECOND, ends));
    assert!(table.restored(key(2), nine, 0, now + SECOND, ends), "held");
    assert_eq!(pins(2), Some([nine, NONE]));
    let past = now + 2_000 * SECOND;
    assert!(table.restored(key(2), seven, 0, past, ends));
    assert_eq!(pins(2), Some([seven, NONE]));

    let expiry = SessionExpiry::At(now + 600 * SECOND);
    for (number, at, restored, pin) in [(3, now + SECOND, false, nine), (6, past, true, seven)] {
        let session = key(number);
        assert_eq!(
            table.claim(session, [NONE; 2], nine, now, &read),
            Claim::Made(nine),
            "key {number}"
        );
        assert_eq!(
            table.held(session),
            Some(([nine, NONE], expiry)),
            "key {number}"
        );
        assert_eq!(
            table.restored(session, seven, 0, at, ends),
            restored,
            "key {number}"
        );
        assert_eq!(pins(number), Some([pin, NONE]), "key {number}");
    }
    assert_eq!(forgets(3), Some(expiry));
    table.dispatched(key(3), SessionVerdict::Claimed(nine), nine, now);
    assert!(!table.restored(key(3), seven, 2 * SECOND, now + SECOND, ends));
    assert_eq!(pins(3), Some([nine, NONE]));
    assert!(table.restored(key(3), seven, 0, now + SECOND, ends));
    assert_eq!(pins(3), Some([seven, NONE]));

    assert!(table.restored(key(5), seven, 30 * SECOND, now, ends));
    assert_eq!(table.lookup(key(5), now + 5 * SECOND, &read), [seven, NONE]);
    table.dispatched(key(5), SessionVerdict::Respill, nine, now + 5 * SECOND);
    assert_eq!(pins(5), Some([nine, seven]));
    let later = now + 120 * SECOND;
    assert!(!table.restored(key(5), eight, 116 * SECOND, later, ends));
    assert!(table.restored(key(5), seven, 0, later, ends));
    assert_eq!(pins(5), Some([nine, seven]));
    assert_eq!(forgets(5), Some(SessionExpiry::At(later + 600 * SECOND)));
    assert!(!table.restored(key(5), eight, 60 * SECOND, later, ends));
    let short = (Some(60 * SECOND), 60 * SECOND);
    assert!(table.restored(key(5), seven, 0, later + SECOND, short));
    assert_eq!(forgets(5), Some(SessionExpiry::At(later + 600 * SECOND)));
    assert!(table.restored(key(5), eight, 0, later + 2 * SECOND, ends));
    assert_eq!(pins(5), Some([eight, NONE]));

    assert!(!table.restored(key(0), seven, 0, now, ends));
    assert!(!table.restored(key(4), NONE, 0, now, ends));
    assert_eq!(table.len(), 5);
}

#[test]
fn a_stated_pins_entry_gives_no_room_back_behind_a_withdrawn_claim() {
    let read = rule(&running(&keyed_document(u32::MAX, u32::MAX)));
    let table = SessionTable::new(0);
    let now = 7_200 * SECOND;
    let (seven, eight, nine) = (WorkerId(7), WorkerId(8), WorkerId(9));
    let key = Session::from_raw(1);
    assert!(table.restored(key, seven, 30 * SECOND, now, (None, 0)));
    assert_eq!(table.lookup(key, now + SECOND, &read), [seven, NONE]);
    let later = now + 2 * SECOND;
    let seen = table.lookup(key, later, &read);
    let _ = table.claim(key, seen, eight, later, &read);
    table.forget_workers(&[seven]);
    assert_eq!(table.pins(key), Some([eight, NONE]), "the claim's pin");
    table.move_claim(key, eight, NONE, later);
    assert_eq!(table.len(), 1, "the entry a request read stays");
    table.dispatched(key, SessionVerdict::Pinned, nine, now + SECOND);
    assert_eq!(table.lookup(key, now + 3 * SECOND, &read), [nine, NONE]);
}

#[test]
fn a_stated_pin_stands_until_the_sweep_its_idle_time_ends_at() {
    let table = SessionTable::new(60 * SECOND);
    let ends = (Some(600 * SECOND), 60 * SECOND);
    let key = Session::from_raw;
    let seven = WorkerId(7);
    let forgets = |at: u64| table.held(key(at)).map(|held| held.1);
    let now = 7_230 * SECOND;
    assert!(table.restored(key(1), seven, 601 * SECOND, now, ends));
    assert_eq!(forgets(1), Some(SessionExpiry::At(7_260 * SECOND)));
    assert!(!table.restored(key(2), seven, 631 * SECOND, now, ends));
    assert_eq!(forgets(2), None);

    let young = 30 * SECOND;
    assert!(table.restored(key(3), seven, 200 * SECOND, young, ends));
    assert_eq!(forgets(3), Some(SessionExpiry::At(480 * SECOND)));
    assert!(!table.restored(key(4), seven, 700 * SECOND, young, ends));
    let eight = WorkerId(8);
    assert!(table.restored(key(3), eight, 100 * SECOND, young, ends));
    assert!(!table.restored(key(3), seven, 300 * SECOND, young, ends));
    assert_eq!(table.pins(key(3)), Some([eight, WorkerId(0)]));
    assert_eq!(forgets(3), Some(SessionExpiry::At(540 * SECOND)));
    assert!(table.restored(key(5), seven, 86_400 * SECOND, young, (None, 0)));
    assert_eq!(forgets(5), Some(SessionExpiry::Never));
}

#[test]
fn a_stated_pin_follows_a_worker_that_was_registered_again() {
    let read = rule(&running(&keyed_document(600, 60)));
    let table = SessionTable::new(60 * SECOND);
    let ends = (Some(600 * SECOND), 60 * SECOND);
    let now = 7_200 * SECOND;
    let (seven, eight, nine) = (WorkerId(7), WorkerId(8), WorkerId(9));
    let key = Session::from_raw;

    assert!(table.restored(key(1), seven, 30 * SECOND, now, ends));
    assert_eq!(table.lookup(key(1), now + 5 * SECOND, &read), [seven, NONE]);
    table.dispatched(key(1), SessionVerdict::Respill, nine, now + 5 * SECOND);
    assert_eq!(table.pins(key(1)), Some([nine, seven]));

    table.rename_worker(seven, eight);
    assert_eq!(table.pins(key(1)), Some([nine, eight]));
    let later = now + 120 * SECOND;
    assert!(table.restored(key(1), seven, 0, later, ends), "held");
    assert_eq!(table.pins(key(1)), Some([nine, eight]));
    let forgets = table.held(key(1)).map(|held| held.1);
    assert_eq!(forgets, Some(SessionExpiry::At(later + 600 * SECOND)));

    assert!(table.restored(key(2), seven, 0, later, ends));
    assert_eq!(table.pins(key(2)), Some([eight, NONE]));

    assert_eq!(table.lookup(key(3), later, &read), [NONE; 2]);
    table.dispatched(key(3), SessionVerdict::Pinned, eight, later);
    assert!(
        table.restored(key(3), seven, 0, later + SECOND, ends),
        "held"
    );
    assert!(!table.restored(key(3), nine, 0, later + SECOND, ends));
    assert_eq!(table.pins(key(3)), Some([eight, NONE]));
}

#[test]
fn the_counts_of_welcomed_hellos_add_up_for_each_clone() {
    let counts = RestoreCounts::default();
    let scraped = counts.clone();
    assert_eq!(scraped.read(), [[0; 2]; 2]);
    counts.welcomed([3, 2], [1, 2]);
    counts.welcomed([1, 4], [0, 2]);
    assert_eq!(scraped.read(), [[1, 3], [4, 2]]);
}

#[test]
fn a_pair_with_a_dispatched_decode_and_waiting_prefill_is_stated_with_decode_sent() {
    let now = Instant::now();
    for chosen in [false, true] {
        let prefill = asserted(0, &sided(1, proto::Side::Prefill))
            .expect("prefill reads")
            .expect("prefill side");
        let mut raw_decode = sided(1, proto::Side::Decode);
        raw_decode.worker_id = 9;
        raw_decode.dispatched = true;
        raw_decode.chosen = chosen;
        let decode = asserted(1, &raw_decode)
            .expect("decode reads")
            .expect("decode side");
        let (page, sent) = stated(&[prefill, decode], GatewayId(1), (1, 10), now)
            .expect("decode-dispatched / prefill-waiting pair is restored");
        assert_eq!(sent, [false, true]);
        assert_eq!(page.record.state, LeaseState::ISSUED);
        assert!(page.record.picked.restored());
        let laid_decode = page.decode.expect("decode side");
        assert_eq!(laid_decode.state, LeaseState::ISSUED);
        assert!(laid_decode.picked.restored());
    }

    let mut lonely_prefill = sided(2, proto::Side::Prefill);
    lonely_prefill.dispatched = true;
    let lonely = asserted(0, &lonely_prefill)
        .expect("prefill reads")
        .expect("prefill side");
    assert!(
        stated(&[lonely], GatewayId(1), (1, 10), now).is_none(),
        "a prefill listed with no decode is still not restored"
    );
}

#[test]
fn chosen_single_mirror_validates_term_and_rejects_live_mirror_conflict() {
    let mut bad_term = single(3 << LeaseId::MINTED_UNDER | 5);
    bad_term.chosen = true;
    bad_term.lease.as_mut().expect("lease").term = 9;
    assert_eq!(
        refused(asserted(4, &bad_term)),
        (
            Code::InvalidArgument,
            "HelloPage.leases[4].lease.term is not the term its id was minted under".to_owned()
        )
    );

    let id = 2 << LeaseId::MINTED_UNDER | 11;
    let mut mirror = single(id);
    mirror.chosen = true;
    mirror.dispatched = true;
    mirror.dp_rank = 2;
    mirror.lease.as_mut().expect("lease").session_key = 99;
    let read = asserted(0, &mirror)
        .expect("valid mirror assertion reads")
        .expect("chosen single mirror is retained");
    assert_eq!(
        (
            read.lease.id,
            read.lease.side,
            read.lease.session,
            read.rank,
            read.dispatched,
            read.chosen,
        ),
        (LeaseId(id), Side::Single, Session::NONE, 2, true, false)
    );

    let conflict_live = page(vec![single(id), mirror.clone()], true);
    assert_eq!(
        refused(counted(2, 0).page(&conflict_live)).0,
        Code::InvalidArgument
    );

    let conflict_pair = page(vec![mirror.clone(), sided(id, proto::Side::Decode)], true);
    assert_eq!(
        refused(counted(2, 0).page(&conflict_pair)),
        (
            Code::InvalidArgument,
            format!(
                "HelloPage.leases[].lease.side of the lease {id} names a single's lease and a pair's side"
            )
        )
    );

    let store = MemoryStore::new();
    let registered = WorkerFacts {
        key: "http://shadow-rekeyed:8000".to_owned(),
        engine: "http://shadow-rekeyed:8000".to_owned(),
        incarnation: 1,
        ..WorkerFacts::default()
    };
    let fresh_id = store.upsert(registered.clone()).id();
    let mut by_worker_key = mirror;
    by_worker_key.worker_id = 777;
    by_worker_key.worker_key = fingerprint(registered.key.as_bytes());
    let mut pages = counted(1, 0);
    pages.page(&page(vec![by_worker_key], true)).expect("reads");
    let mut read_keys = KeysRead::default();
    assert!(!pages.follow_keys(&store, &mut read_keys));
    assert_eq!(pages.leases(), 1);
    let resolved: Vec<WorkerId> = pages
        .steps()
        .flat_map(|step| step.iter().map(|s| s.lease.booked))
        .collect();
    assert_eq!(resolved, vec![fresh_id]);
}

#[test]
fn mirror_hello_restore_reconciles_same_leader_preserves_mirror_on_new_leader_and_rejects_live_mismatch(
) {
    use crate::{
        engine::decision::{Target, Targets},
        store::{Hand, LeaseRecord, PickRecord},
        tracking::lease::{Dispatch, Lease, LeaseKind, Said, DISPATCH_TTL},
    };

    let now = Instant::now();
    let gw = GatewayId(41);
    let hand = Hand::new(gw);
    let shadow_w = WorkerId(70);
    let live_w = WorkerId(80);
    let listed = |w: WorkerId, rank: u16| (w == shadow_w || w == live_w) && rank == 1;

    let make_record = |id: u64, worker: WorkerId, mirror: bool| {
        let mut targets = Targets::new();
        targets.push(Target {
            id: worker,
            dp_rank: 1,
            ..Target::default()
        });
        LeaseRecord {
            lease: Lease {
                id: LeaseId(id),
                kind: LeaseKind::Credit,
                side: Side::Single,
                booked: worker,
                generation: 1,
                ..Lease::default()
            },
            gateway: gw,
            request: id,
            target: worker,
            picked: PickRecord::of(&targets).with_mirror(mirror),
            decode: None,
            untold: false,
            term: 1,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        }
    };

    let mirror_said = |id: u64, worker: WorkerId, dispatched: bool| {
        let mut a = single(id);
        a.worker_id = worker.0;
        a.dp_rank = 1;
        a.dispatched = dispatched;
        a.chosen = true;
        a
    };

    // (a) Same-leader lost Dispatched: reconcile both Issued on file and post-5s remembered mirror.
    let store = MemoryStore::new();
    MemoryStore::set_term(&store, 1);
    let _ = store
        .issue_decided(make_record(0, shadow_w, true), |_| ())
        .expect("issue mirror 1");
    let remembered_mirror = store
        .issue_decided(make_record(0, shadow_w, true), |_| ())
        .expect("issue mirror 2");
    let expired = store.expire(now + DISPATCH_TTL + Duration::from_secs(1));
    assert_eq!(expired.len(), 2);
    let issued_mirror = store
        .issue_decided(make_record(0, shadow_w, true), |_| ())
        .expect("re-issue waiting mirror");
    assert!(store.get(gw, remembered_mirror.id).is_none());

    let mut pages = counted(2, 0);
    pages
        .page(&page(
            vec![
                mirror_said(issued_mirror.id.0, shadow_w, true),
                mirror_said(remembered_mirror.id.0, shadow_w, true),
            ],
            true,
        ))
        .expect("pages read");
    let reconnect = now + DISPATCH_TTL + Duration::from_secs(2);
    let reconciled: u32 = pages
        .steps()
        .map(|step| restore(&store, &hand, listed, step, reconnect))
        .sum();
    assert_eq!(reconciled, 2, "both mirror leases must reconcile");
    for id in [issued_mirror.id, remembered_mirror.id] {
        let rec = store.get(gw, id).expect("reconciled mirror on file");
        assert!(matches!(rec.state, LeaseState::Dispatched { .. }));
        assert!(rec.picked.is_mirror(), "MIRROR mark must stay set");
        assert!(!rec.picked.restored(), "same-leader pick is not synthetic");
    }

    // (b) Live/mirror mismatch: forged mirror assertion never keeps live lease alive or resurrects it.
    let live_lease = store
        .issue_decided(make_record(0, live_w, false), |_| ())
        .expect("issue live");
    store.hand(
        &hand,
        live_lease.id,
        Said::Dispatched(
            Dispatch {
                target_index: 0,
                side: Side::Single,
                ..Dispatch::default()
            },
            reconnect,
        ),
    );
    assert!(matches!(
        store.get(gw, live_lease.id).expect("live").state,
        LeaseState::Dispatched { .. }
    ));

    let mut mismatch_pages = counted(1, 0);
    mismatch_pages
        .page(&page(
            vec![mirror_said(live_lease.id.0, live_w, true)],
            true,
        ))
        .expect("forged mirror reads");
    release_unlisted(&store, &hand, &mut mismatch_pages, true, || false);
    let kept: u32 = mismatch_pages
        .steps()
        .map(|step| restore(&store, &hand, listed, step, reconnect))
        .sum();
    assert_eq!(kept, 0, "forged mirror for live ID must not restore");
    assert!(
        store.get(gw, live_lease.id).is_none(),
        "live lease omitted as live must expire even if listed as mirror"
    );

    // Reverse mismatch: forged live assertion naming a dispatched mirror expires it without
    // resurrecting it as live, and a mirror assertion for a waiting live lease is refused.
    let dispatched_mirror = store
        .issue_decided(make_record(0, shadow_w, true), |_| ())
        .expect("issue mirror for reverse mismatch");
    store.hand(
        &hand,
        dispatched_mirror.id,
        Said::Dispatched(
            Dispatch {
                target_index: 0,
                side: Side::Single,
                ..Dispatch::default()
            },
            reconnect,
        ),
    );
    assert!(matches!(
        store.get(gw, dispatched_mirror.id).expect("mirror").state,
        LeaseState::Dispatched { .. }
    ));
    let mut forged_live_pages = counted(1, 0);
    let mut forged_live = single(dispatched_mirror.id.0);
    (
        forged_live.worker_id,
        forged_live.dp_rank,
        forged_live.dispatched,
    ) = (shadow_w.0, 1, true);
    forged_live_pages
        .page(&page(vec![forged_live], true))
        .expect("forged live reads");
    release_unlisted(&store, &hand, &mut forged_live_pages, true, || false);
    let resurrected: u32 = forged_live_pages
        .steps()
        .map(|step| restore(&store, &hand, listed, step, reconnect))
        .sum();
    assert_eq!(resurrected, 0, "forged live for mirror ID must not restore");
    assert!(store.get(gw, dispatched_mirror.id).is_none());

    let waiting_live = store
        .issue_decided(make_record(0, live_w, false), |_| ())
        .expect("issue waiting live");
    let mut waiting_mismatch = counted(1, 0);
    waiting_mismatch
        .page(&page(
            vec![mirror_said(waiting_live.id.0, live_w, true)],
            true,
        ))
        .expect("waiting mismatch reads");
    let waiting_kept: u32 = waiting_mismatch
        .steps()
        .map(|step| restore(&store, &hand, listed, step, reconnect))
        .sum();
    assert_eq!(
        waiting_kept, 0,
        "mirror assertion must not dispatch waiting live lease"
    );
    assert!(store
        .get(gw, waiting_live.id)
        .expect("waiting live stays")
        .state
        .is_issued());

    // (c) New leader failover: restores mirror lease with PickRecord::MIRROR | RESTORED and Session::NONE.
    let new_leader = MemoryStore::new();
    MemoryStore::set_term(&new_leader, 2);
    let new_hand = Hand::new(gw);
    let failover_id = 1 << LeaseId::MINTED_UNDER | 77;
    let mut failover_said = mirror_said(failover_id, shadow_w, true);
    failover_said.lease.as_mut().expect("lease").session_key = 1234;
    let mut failover_pages = counted(1, 0);
    failover_pages
        .page(&page(vec![failover_said], true))
        .expect("failover mirror reads");
    let restored_count: u32 = failover_pages
        .steps()
        .map(|step| restore(&new_leader, &new_hand, listed, step, reconnect))
        .sum();
    assert_eq!(restored_count, 1, "new leader must restore mirror lease");
    let rec = new_leader
        .get(gw, LeaseId(failover_id))
        .expect("restored mirror on new leader");
    assert!(matches!(rec.state, LeaseState::Dispatched { .. }));
    assert!(
        rec.picked.is_mirror(),
        "cross-leader restore must preserve PickRecord::MIRROR"
    );
    assert!(rec.picked.restored());
    assert_eq!(rec.lease.session, Session::NONE);
}
