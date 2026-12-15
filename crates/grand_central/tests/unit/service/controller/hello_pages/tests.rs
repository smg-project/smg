//! How a `Hello`'s pages are read: what a `Hello` announces, what a page
//! may list, and what an assertion must say. The leases' restore is held
//! where the words of a lease are (`lifecycle::tests::restored`), and the
//! frames' order on a stream where the session is (`session::tests`). The
//! pins' restore is held here, over the session table of a store's
//! document.

use std::time::{Duration, Instant};

use tonic::{Code, Status};

use super::{asserted, by_key, restore_pins, Asserted, KeysRead, Pages, Pinned, LEASES_MAX, STEP};
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        sticky_sessions::{
            Claim, SessionExpiry, SessionPins, SessionRule, SessionTable, SessionVerdict,
        },
        view::{fingerprint, Session, WorkerId},
    },
    service::{proto, protocol::frame_ranges::MAX_REQUEST_ID},
    store::{identity, MemoryStore, WorkerFacts},
    tracking::lease::{LeaseId, Side},
};

/// A `Hello` that counts `leases` and `pins`.
fn hello(leases: u32, pins: u32) -> proto::Hello {
    proto::Hello {
        lease_count: leases,
        pin_count: pins,
        ..proto::Hello::default()
    }
}

/// A single's lease under the controller's id `id`, as a gateway that
/// holds it asserts it: on worker 7 at rank 0, not yet dispatched.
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

/// The pages of a `Hello` of protocol 3 that counts `leases` and `pins`.
pub(crate) fn counted(leases: u32, pins: u32) -> Pages {
    let pages = Pages::counted(&hello(leases, pins), 3).expect("a count inside the bound");
    pages.expect("a Hello that counts takes pages")
}

/// One page of `leases`.
pub(crate) fn page(leases: Vec<proto::LeaseAssertion>, last: bool) -> proto::HelloPage {
    proto::HelloPage {
        leases,
        last,
        ..proto::HelloPage::default()
    }
}

/// The code and the words of a refusal.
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
    // An older session is asked nothing of its counts, past the bound too.
    assert!(!takes(&hello(LEASES_MAX + 1, 0), 2));
}

#[test]
fn a_hello_that_counts_past_the_bound_is_refused_before_a_page() {
    assert_eq!(LEASES_MAX, 65_536);
    // What a session keeps until the last page, at the bound: 6.5 MiB.
    assert_eq!(size_of::<Asserted>() * 65_536, 13 << 19);
    let past = Pages::counted(&hello(LEASES_MAX + 1, 0), 3);
    assert_eq!(
        refused(past),
        (
            Code::ResourceExhausted,
            "Hello counts 65537 leases and 0 pins: a Hello counts 65536 of each at most".to_owned()
        )
    );
    // A page may list a pin alone, and the pins are kept until the last
    // page as the leases are, 2 MiB of them at the same bound.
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
    // A refused page left nothing behind: the counts are whole still.
    pages
        .page(&page(vec![single(1), single(2)], false))
        .expect("two of two");
    assert!(!pages.whole());
    assert_eq!(
        refused(pages.page(&page(vec![single(3)], true))).1,
        "HelloPage lists past its Hello's counts: 3 leases of 2 and 0 pins of 1"
    );
    // A page of pins alone is read, and an empty one may be the last. A
    // pin that names no key is counted and kept nowhere.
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

/// Each field of an assertion that reads wrong is refused by its path,
/// with the place of the assertion in its page.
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
        // The page that holds it is refused whole, and keeps none of it.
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

/// `single(id)` as `side` of a lease.
pub(crate) fn sided(id: u64, side: proto::Side) -> proto::LeaseAssertion {
    let mut said = single(id);
    said.lease.as_mut().expect("a lease").side = side.into();
    said
}

/// A lease this build does not restore is read, in its form too, and
/// counted among the listed: an encode's lease, a single's lease stated
/// chosen, and a lease under a gateway's own id. A pair's side is kept,
/// and a decode side stated chosen stands so where its page states no
/// dispatch of it. The word is not read of a prefill: that side is kept
/// as its page says it was sent, so its pair does not read as one whose
/// prefill ended.
#[test]
fn a_lease_this_build_does_not_restore_is_read_and_left_out() {
    let chosen = |said: proto::LeaseAssertion| proto::LeaseAssertion {
        chosen: true,
        ..said
    };
    // A gateway's own id carries no term a controller minted it under.
    let own = single(1 << 63 | 13);
    let left_out = [sided(11, proto::Side::Encode), chosen(single(12)), own];
    for said in &left_out {
        assert!(asserted(0, said).expect("it reads").is_none(), "{said:?}");
    }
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
    // The word is read only where the page states no dispatch.
    let mut sent = chosen(sided(15, proto::Side::Decode));
    sent.dispatched = true;
    let sent = asserted(0, &sent).expect("it reads").expect("a side");
    assert_eq!((sent.dispatched, sent.chosen), (true, false));
    let mut pages = counted(6, 0);
    let mut listed = left_out.to_vec();
    listed.extend(kept);
    listed.push(single(14));
    pages.page(&page(listed, true)).expect("six of six");
    assert_eq!(pages.leases(), 6);
    assert_eq!(pages.steps().map(<[_]>::len).collect::<Vec<_>>(), [3]);
    // The form of such a lease is read all the same.
    let mut odd = sided(11, proto::Side::Encode);
    odd.worker_id = 0;
    assert_eq!(
        refused(asserted(2, &odd)).1,
        "HelloPage.leases[2].worker_id is 0, which names none"
    );
}

/// The sides the pages list under one id are a lease's: a single's alone,
/// or a pair's sides of one kind. Any other set ends the session by the
/// field's path, at the last page. A step of the restore holds 512 sides,
/// and one more where it would part a pair's two.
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

/// What a page's assertion gives the record: the wire's fields, on the one
/// target it names. Of two assertions of one lease, one stands, and the
/// restore takes the leases a step at a time.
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
    // The pick is the one target the page names: the index it had is not
    // kept.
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

/// A side and a pin on a worker the store does not list are read as on the
/// member whose registration key has the fingerprint their page states: a
/// controller that numbered its workers anew lists each under another id.
/// An id the store lists stands, whatever key its page states beside it.
/// So does one stated with no key, and one whose key names no member. Two
/// members whose keys share a fingerprint are named by neither.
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
    // The ids another run gave the same two keys.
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

    // More rows than a step holds take a call a step: each row is read
    // once, the pins behind the sides, by the keys the first step walked.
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

/// A second on the decision clock.
const SECOND: u64 = 1_000_000;

/// No worker: an empty slot of a key's pins.
const NONE: WorkerId = WorkerId(0);

/// A pin of the session `key` on `worker` at rank 0, idle for `idle_s`
/// seconds.
pub(crate) fn pin(key: u64, worker: u64, idle_s: u32) -> proto::Pin {
    proto::Pin {
        key,
        worker_id: worker,
        idle_ms: idle_s * 1_000,
        ..proto::Pin::default()
    }
}

/// One page of `pins`.
pub(crate) fn pin_page(pins: Vec<proto::Pin>, last: bool) -> proto::HelloPage {
    proto::HelloPage {
        pins,
        last,
        ..proto::HelloPage::default()
    }
}

/// The pages of a gateway that lists `pins` alone, read whole.
fn pinned(pins: Vec<proto::Pin>) -> Pages {
    let count = u32::try_from(pins.len()).expect("a count");
    let mut pages = counted(0, count.max(1));
    pages.page(&pin_page(pins, true)).expect("the page reads");
    pages
}

/// The `manual` preset, its one sessions rule forgetting a key idle for
/// `ttl_s` seconds at its next sweep, one every `sweep_s`.
pub(crate) fn keyed_document(ttl_s: u32, sweep_s: u32) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    document.generation = 1;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the preset's rule");
    (rule.ttl_s, rule.sweep_s) = (ttl_s, sweep_s);
    document
}

/// A store that runs `document`.
fn running(document: &PolicySpec) -> MemoryStore {
    let store = MemoryStore::new();
    let spec = AppliedSpec::validate(document).expect("a valid document");
    store.apply(spec).expect("above the unbound start");
    store
}

/// Restores the pins of `pages` whole at `now`, every worker listed: how
/// many stand.
fn restored(store: &MemoryStore, pages: &Pages, now: Instant) -> u32 {
    let steps = pages.pin_steps();
    steps
        .map(|step| restore_pins(store, |_, _| true, step, now))
        .sum()
}

/// What the store's session table holds of `key`.
fn held(store: &MemoryStore, key: u64) -> Option<(SessionPins, SessionExpiry)> {
    let key = Session::from_raw(key);
    store.with_snapshot(|world| world.spec().engine().sessions().held(key))
}

/// The sessions rule of the store's first binding.
fn rule(store: &MemoryStore) -> SessionRule {
    store.with_snapshot(|world| {
        let binding = world.spec().engine().binding_at(0);
        binding
            .and_then(|binding| binding.sessions)
            .expect("a rule")
    })
}

/// An instant two hours past this one: a pin's idle time counts back
/// inside the store's clock.
fn late() -> Instant {
    Instant::now() + Duration::from_secs(7_200)
}

/// A pin that names no key, no worker or a rank past sixteen bits is read
/// and left out: no field of a pin ends a session. Its model is not read.
/// Of two pins of one key the one that idled the shorter time stands, and
/// the restore takes the pins a step at a time.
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

/// A listed pin returns to its key: on the page's worker, read last where
/// the page says, to the end its idle time has left under the document's
/// rule. A decision that reads the key finds the pin, and renews it under
/// its own rule.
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

/// What restores no pin: a worker this replica does not list at the
/// page's rank, an end that has passed, the rule's first sweep at or after
/// the end of the idle time, and a document with no sessions rule, whose
/// table no decision reads. A pin of another key on the same page is
/// restored all the same.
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

/// A restored pin ends by the shortest idle time among the document's
/// sessions rules: its key's own rule is not known until a decision reads
/// it. Under rules of ten minutes and an hour, a pin that idled twenty
/// minutes is not restored, and one that idled five ends by the ten.
/// Where no rule states an idle time a pin has no end.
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

/// A pin stated at the field's most idled that long or longer: its age is
/// not known. Under a rule that states an idle time it is not restored,
/// though that rule keeps a key longer than the field can say, and a pin
/// stated a millisecond under the field's most is. Where no rule states an
/// idle time a pin has no end, and the one at the field's most is restored.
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

/// The table's door, by its own rule: a stated pin is written where no
/// life a decision began stands. It takes over an entry a dispatch made.
/// Of two stated pins the one of the later request stands, and a
/// decision's read of a stated pin counts as a request at its instant. So
/// does an entry a claim made, at the claim's instant. A life a decision
/// began stands while it lasts, and so does a claim. The answer says
/// whether the key holds the stated worker behind the call.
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

    // An entry no read began: a dispatch made it.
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

    // A life a decision began, with no pin yet and then with its own.
    assert_eq!(table.lookup(key(2), now, &read), [NONE; 2]);
    assert!(!table.restored(key(2), seven, 0, now + SECOND, ends));
    assert_eq!(pins(2), Some([NONE; 2]));
    table.dispatched(key(2), SessionVerdict::Pinned, nine, now);
    assert!(!table.restored(key(2), seven, 0, now + SECOND, ends));
    assert!(table.restored(key(2), nine, 0, now + SECOND, ends), "held");
    assert_eq!(pins(2), Some([nine, NONE]));
    // That life past its end, which no sweep has taken: a read at this
    // instant would start the key over, and the stated pin is written.
    let past = now + 2_000 * SECOND;
    assert!(table.restored(key(2), seven, 0, past, ends));
    assert_eq!(pins(2), Some([seven, NONE]));

    // Restore can create an entry itself. Check the claim and its end first.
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
    // A confirmed pin keeps the claim's date, so only a later request can replace it while live.
    table.dispatched(key(3), SessionVerdict::Claimed(nine), nine, now);
    assert!(!table.restored(key(3), seven, 2 * SECOND, now + SECOND, ends));
    assert_eq!(pins(3), Some([nine, NONE]));
    assert!(table.restored(key(3), seven, 0, now + SECOND, ends));
    assert_eq!(pins(3), Some([seven, NONE]));

    // A decision's read of a stated pin stands as a pin stated at its
    // instant: over one stated for an earlier request. Of a later request,
    // a pin on a worker the key holds moves the entry's dates alone, and
    // one on another worker is written over it.
    assert!(table.restored(key(5), seven, 30 * SECOND, now, ends));
    assert_eq!(table.lookup(key(5), now + 5 * SECOND, &read), [seven, NONE]);
    table.dispatched(key(5), SessionVerdict::Respill, nine, now + 5 * SECOND);
    assert_eq!(pins(5), Some([nine, seven]));
    let later = now + 120 * SECOND;
    assert!(!table.restored(key(5), eight, 116 * SECOND, later, ends));
    assert!(table.restored(key(5), seven, 0, later, ends));
    assert_eq!(pins(5), Some([nine, seven]));
    assert_eq!(forgets(5), Some(SessionExpiry::At(later + 600 * SECOND)));
    // The moved date is the request's: a pin stated for a request between
    // the read and it changes nothing. An end stated shorter moves none
    // back.
    assert!(!table.restored(key(5), eight, 60 * SECOND, later, ends));
    let short = (Some(60 * SECOND), 60 * SECOND);
    assert!(table.restored(key(5), seven, 0, later + SECOND, short));
    assert_eq!(forgets(5), Some(SessionExpiry::At(later + 600 * SECOND)));
    assert!(table.restored(key(5), eight, 0, later + 2 * SECOND, ends));
    assert_eq!(pins(5), Some([eight, NONE]));

    // No key and no worker name none.
    assert!(!table.restored(key(0), seven, 0, now, ends));
    assert!(!table.restored(key(4), NONE, 0, now, ends));
    assert_eq!(table.len(), 5);
}

/// A stated pin's entry gives no room back under a rule with no idle
/// time. A decision's read leaves no date there, so the entry itself says
/// that calls read it. A request follows the stated pin and is sent late.
/// A later one finds that worker down and claims another, a walk forgets
/// the stated worker under the claim, and every target refuses the later
/// request. The entry stays, and the first request's dispatch writes the
/// pin a later read finds.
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

/// A key ends at its rule's first sweep at or after the end of its idle
/// time, and a restored pin by the same count: one that idled a second
/// past the rule's time stands until that sweep, and one a sweep has
/// passed is not restored. The count runs from the instant of the restore:
/// a table whose clock is younger than a pin's idle time gives the pin the
/// time it has left, and none where it has none. Two pins older than that
/// clock are told apart by their ends.
#[test]
fn a_stated_pin_stands_until_the_sweep_its_idle_time_ends_at() {
    let table = SessionTable::new(60 * SECOND);
    let ends = (Some(600 * SECOND), 60 * SECOND);
    let key = Session::from_raw;
    let seven = WorkerId(7);
    let forgets = |at: u64| table.held(key(at)).map(|held| held.1);
    // Half a sweep past one: the idle time of the first ended a second
    // ago, the second's ahead of the sweep before.
    let now = 7_230 * SECOND;
    assert!(table.restored(key(1), seven, 601 * SECOND, now, ends));
    assert_eq!(forgets(1), Some(SessionExpiry::At(7_260 * SECOND)));
    assert!(!table.restored(key(2), seven, 631 * SECOND, now, ends));
    assert_eq!(forgets(2), None);

    let young = 30 * SECOND;
    assert!(table.restored(key(3), seven, 200 * SECOND, young, ends));
    assert_eq!(forgets(3), Some(SessionExpiry::At(480 * SECOND)));
    assert!(!table.restored(key(4), seven, 700 * SECOND, young, ends));
    // Two requests older than the clock read at its start. The one whose
    // end is later stands, stated first or second.
    let eight = WorkerId(8);
    assert!(table.restored(key(3), eight, 100 * SECOND, young, ends));
    assert!(!table.restored(key(3), seven, 300 * SECOND, young, ends));
    assert_eq!(table.pins(key(3)), Some([eight, WorkerId(0)]));
    assert_eq!(forgets(3), Some(SessionExpiry::At(540 * SECOND)));
    // No idle time stated: no end, whatever the pin idled.
    assert!(table.restored(key(5), seven, 86_400 * SECOND, young, (None, 0)));
    assert_eq!(forgets(5), Some(SessionExpiry::Never));
}

/// A stated pin names its worker by the id that stands for it. The door's
/// caller tests the page's id ahead of the key's lock, and the worker can
/// be registered again between the two. A key that holds the worker under
/// its new id then keeps its other pin and moves its dates alone. A key
/// that holds none of it is written under the id that stands, and a life a
/// decision began on that worker answers that it holds the stated pin.
#[test]
fn a_stated_pin_follows_a_worker_that_was_registered_again() {
    let read = rule(&running(&keyed_document(600, 60)));
    let table = SessionTable::new(60 * SECOND);
    let ends = (Some(600 * SECOND), 60 * SECOND);
    let now = 7_200 * SECOND;
    let (seven, eight, nine) = (WorkerId(7), WorkerId(8), WorkerId(9));
    let key = Session::from_raw;

    // A key with two pins and no claim: stated on seven, then served on
    // nine by a decision that moved it.
    assert!(table.restored(key(1), seven, 30 * SECOND, now, ends));
    assert_eq!(table.lookup(key(1), now + 5 * SECOND, &read), [seven, NONE]);
    table.dispatched(key(1), SessionVerdict::Respill, nine, now + 5 * SECOND);
    assert_eq!(table.pins(key(1)), Some([nine, seven]));

    // Seven is registered again, as eight. A page still states seven, for
    // a later request: the key holds that worker, and keeps nine.
    table.rename_worker(seven, eight);
    assert_eq!(table.pins(key(1)), Some([nine, eight]));
    let later = now + 120 * SECOND;
    assert!(table.restored(key(1), seven, 0, later, ends), "held");
    assert_eq!(table.pins(key(1)), Some([nine, eight]));
    let forgets = table.held(key(1)).map(|held| held.1);
    assert_eq!(forgets, Some(SessionExpiry::At(later + 600 * SECOND)));

    // A key the table holds none of is written under the id that stands.
    assert!(table.restored(key(2), seven, 0, later, ends));
    assert_eq!(table.pins(key(2)), Some([eight, NONE]));

    // A life a decision began on eight holds the pin stated on seven.
    assert_eq!(table.lookup(key(3), later, &read), [NONE; 2]);
    table.dispatched(key(3), SessionVerdict::Pinned, eight, later);
    assert!(
        table.restored(key(3), seven, 0, later + SECOND, ends),
        "held"
    );
    assert!(!table.restored(key(3), nine, 0, later + SECOND, ends));
    assert_eq!(table.pins(key(3)), Some([eight, NONE]));
}
