//! A gateway's pages restored (`hello_pages`): what the store holds and
//! what its engine hears behind a restore, written down whole. A case
//! reads pages by the session's own reader, restores them over a store
//! that holds the controller's word, with every worker listed ([`open`]),
//! and reads the file, the stages' words and the counts.

use std::{
    cell::Cell,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::{
    super::{dispatched, outcome, released},
    a_completed, a_dispatched, a_released, completed, counting_under, decided, issued_pair,
    lease_on_file::{target, Bed, Event, GATEWAY, GENERATION, KEY, TOKENS},
    open, sends_under, two_targets, under_bucket,
};
use crate::{
    engine::{
        decision::{Decision, Pick, Targets, Trace},
        sticky_sessions::SessionVerdict,
        view::WorkerId,
    },
    service::{
        controller::{
            gateways::tests::lease,
            hello_pages::{
                release_held, release_unlisted, restore,
                tests::{counted, page, single},
                Pages,
            },
        },
        proto,
    },
    store::{LeaseState, Listed, MemoryStore, Sides},
    tracking::lease::{Lease, LeaseId, LeaseKind, ReleaseReason, Side, REMEMBERED},
};

/// The worker every lease here stands on, at its rank 0.
pub(super) const SERVED: WorkerId = WorkerId(7);

/// A single's lease under `id` that its gateway dispatched, keyed and
/// sized: what a page says of a request in flight.
pub(super) fn sent(id: u64) -> proto::LeaseAssertion {
    let mut said = single(id);
    said.dispatched = true;
    let lease = said.lease.as_mut().expect("a lease");
    (lease.session_key, lease.tokens) = (KEY.get(), TOKENS);
    said
}

/// The pages of a gateway that lists `leases`, read whole.
pub(super) fn listed(leases: Vec<proto::LeaseAssertion>) -> Pages {
    let count = u32::try_from(leases.len()).expect("a count");
    let mut pages = counted(count.max(1), 0);
    pages.page(&page(leases, true)).expect("the page reads");
    pages
}

/// Restores `pages` whole for [`GATEWAY`] at `now`, as its session does
/// behind a `Hello` that does not say it states all its gateway holds:
/// the inverse rule, then each step. How many leases stand.
pub(super) fn restored(store: &MemoryStore, pages: &Pages, now: Instant) -> u32 {
    restored_behind(store, pages, false, now)
}

/// Restores `pages` whole for [`GATEWAY`] at `now`, as its session does
/// behind a `Hello` whose word `states_all` is: the inverse rule, then
/// each step. How many leases stand.
pub(super) fn restored_behind(
    store: &MemoryStore,
    pages: &Pages,
    states_all: bool,
    now: Instant,
) -> u32 {
    let hand = open(store, GATEWAY);
    release_unlisted(store, &hand, pages, states_all, || false);
    let steps = pages.steps();
    steps
        .map(|step| restore(store, &hand, |_, _| true, step, now))
        .sum()
}

/// The lease a restore at `at` files for [`sent`] of `id`, as its stages
/// are told of it: on the one target, under the generation in force, with
/// no verdict and no text's length, dated at the restore.
fn filed(bed: &Bed, id: u64, at: Instant) -> Lease {
    Lease {
        id: LeaseId(id),
        kind: LeaseKind::Credit,
        side: Side::Single,
        target_index: 0,
        booked: SERVED,
        generation: GENERATION,
        session: KEY,
        session_verdict: SessionVerdict::None,
        issued_micros: bed.store.micros(at),
        tokens: TOKENS,
        chars: 0,
        bytes: 0,
    }
}

/// The pick a file lends with the issue of a restored lease: the one
/// target its page named, under no trace beside the generation.
fn one_target() -> Decision {
    let mut targets = Targets::new();
    targets.push(target(SERVED, 0));
    Decision::Pick(Pick {
        targets,
        trace: Trace {
            generation: GENERATION,
            ..Trace::default()
        },
        session_verdict: SessionVerdict::None,
    })
}

pub(super) fn sides(store: &MemoryStore, id: u64) -> Option<Sides> {
    MemoryStore::sides(store, GATEWAY, LeaseId(id))
}

/// Files the single's lease `id` as the standing generation issued it, so
/// its stages hear every word of it.
fn on_file(bed: &Bed, id: u64) {
    let mut record = lease(GATEWAY, id, bed.now);
    record.lease.generation = GENERATION;
    MemoryStore::issue(&bed.store, record).expect("a lease");
}

fn state(store: &MemoryStore, id: u64) -> Option<LeaseState> {
    sides(store, id).map(|sides| sides.record.state)
}

/// A lease the page says was dispatched stands on file as dispatched at
/// the restore. Its stages hear its issue and then its dispatch, each
/// once, under the lease the page gave: no stage of this store decided
/// it. Its end by a frame is told as any lease's, and the session table
/// holds no pin of its key.
#[test]
fn a_dispatched_lease_a_page_lists_is_filed_and_told_its_issue_and_its_dispatch() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    assert_eq!(restored(&bed.store, &listed(vec![sent(1)]), at), 1);
    assert_eq!(
        state(&bed.store, 1),
        Some(LeaseState::Dispatched { at }),
        "dated at the restore"
    );
    let lease = filed(&bed, 1, at);
    let frame = a_completed(1, SERVED);
    completed(&bed.store, &open(&bed.store, GATEWAY), &frame).expect("the frame reads");
    let (_, ended) = outcome(&frame).expect("the frame reads");
    assert_eq!(
        bed.told(),
        [
            Event::Issued(lease, Box::new(one_target())),
            Event::Dispatched(lease, target(SERVED, 0), Side::Single, 0),
            Event::Completed(lease, ended),
        ]
    );
    assert_eq!(state(&bed.store, 1), None, "its end left the file");
    let pins = bed
        .store
        .deciding(|world| world.spec().engine().sessions().pins(KEY));
    assert_eq!(pins, None, "no pin returns by a lease");
}

/// A lease the page lists while it waits for its dispatch stands on no
/// file and is told to nobody: its file remembers it. Its own `Dispatched`
/// frame files it, by the road of a dispatch said late. One its gateway
/// gives up is remembered no more.
#[test]
fn a_waiting_lease_a_page_lists_is_filed_by_its_own_dispatch() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let mut waiting = [sent(2), sent(3)];
    for said in &mut waiting {
        said.dispatched = false;
    }
    assert_eq!(restored(&bed.store, &listed(waiting.to_vec()), at), 2);
    assert_eq!((state(&bed.store, 2), state(&bed.store, 3)), (None, None));
    assert_eq!(bed.told(), []);

    let hand = open(&bed.store, GATEWAY);
    released(&bed.store, &hand, &a_released(3)).expect("the frame reads");
    let later = at + Duration::from_secs(60);
    for id in [2, 3] {
        dispatched(&bed.store, &hand, &a_dispatched(id), later).expect("the frame reads");
    }
    let since = a_dispatched(2).since_decision_micros;
    let issued = Lease {
        issued_micros: bed.store.micros(later),
        ..filed(&bed, 2, at)
    };
    assert_eq!(
        bed.told(),
        [
            Event::Issued(issued, Box::new(one_target())),
            Event::Dispatched(filed(&bed, 2, at), target(SERVED, 0), Side::Single, since),
        ]
    );
    assert_eq!(
        state(&bed.store, 2),
        Some(LeaseState::Dispatched { at: later })
    );
    assert_eq!(state(&bed.store, 3), None, "given up ahead of its dispatch");
}

/// A gateway that says `Hello` again to the leader that issued its leases
/// lists leases the file holds. Each stays as its file holds it and counts
/// as restored, whatever worker of those its controller lists the page
/// names, and the engine hears nothing of it: not a second issue, not a
/// second dispatch. One exception: a waiting lease whose page says it was
/// sent, on a target of its pick, is dispatched there, and the engine
/// hears that one dispatch. The bed lists every worker: a session passes
/// a worker it does not list ahead of the store, and counts no such lease.
#[test]
fn a_listed_lease_on_file_stays_as_held_but_a_waiting_one_its_page_says_was_sent() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    for id in [1, 2] {
        on_file(&bed, id);
    }
    dispatched(&bed.store, &hand, &a_dispatched(1), bed.now).expect("the frame reads");
    let before = [1, 2].map(|id| sides(&bed.store, id));
    assert_eq!(bed.told().len(), 1, "the one dispatch, heard");

    let mut waits = sent(2);
    waits.dispatched = false;
    let at = bed.now + Duration::from_secs(2);
    assert_eq!(restored(&bed.store, &listed(vec![sent(1), waits]), at), 2);
    assert_eq!([1, 2].map(|id| sides(&bed.store, id)), before);
    assert_eq!(bed.told(), []);
    // A page that says the waiting one was sent to a listed worker outside
    // its pick moves nothing either: the lease stays as held, and counts.
    let mut astray = sent(2);
    astray.worker_id = 8;
    assert_eq!(restored(&bed.store, &listed(vec![sent(1), astray]), at), 2);
    assert_eq!([1, 2].map(|id| sides(&bed.store, id)), before);
    assert_eq!(bed.told(), []);
    // A page that says the waiting one was sent hands it that dispatch:
    // its gateway sent the request, and the frame that said so can be
    // lost with a session. The dispatched one stays as it is held.
    assert_eq!(restored(&bed.store, &listed(vec![sent(1), sent(2)]), at), 2);
    assert_eq!(sides(&bed.store, 1), before[0]);
    assert_eq!(state(&bed.store, 2), Some(LeaseState::Dispatched { at }));
    assert_eq!(bed.told().len(), 1, "the one dispatch its page said");
    // Nothing of a lease on file is laid beside it: once it ended, a
    // dispatch said under its id files nothing.
    completed(&bed.store, &hand, &a_completed(1, SERVED)).expect("the frame reads");
    dispatched(&bed.store, &hand, &a_dispatched(1), at).expect("the frame reads");
    assert_eq!(state(&bed.store, 1), None);
}

/// A waiting lease on file past its dispatch deadline, which no pass has
/// ended yet, is listed as sent. Its dispatch is owed and handed in the
/// same step, so it takes a whole new deadline at its page's word. A
/// decider's issue between the store's answer and the hand's word ends
/// the due leases of its file and does not end it, so as many lays as a
/// file remembers take no place of it: its dispatch finds it on file. One
/// that no dispatch follows is ended at the new deadline's end.
#[test]
fn a_waiting_lease_on_file_past_its_deadline_waits_on_for_the_dispatch_its_page_owes() {
    let bed = Bed::new();
    for id in [1, 2] {
        on_file(&bed, id);
    }
    let _ = bed.told();
    // Both stand past their deadline, and no pass came since.
    let due = bed.now + Duration::from_secs(6);
    let page = |id: u64| {
        let mut record = lease(GATEWAY, id, bed.now);
        record.lease.generation = GENERATION;
        Sides {
            record,
            decode: None,
        }
    };
    for id in [1, 2] {
        let owed = bed.store.remember(page(id), [true, false], due);
        assert_eq!(owed, Listed::Sent([Some(0), None]));
    }
    assert_eq!(bed.told(), []);
    // A decider's issue ends the due leases of its file: neither is one.
    // Its door mints the id of its own lease.
    let mut issued = lease(GATEWAY, 3, due);
    issued.lease.generation = GENERATION;
    bed.store.issue_decided(issued, |_| ()).expect("a lease");
    let waits = [1, 2].map(|id| state(&bed.store, id));
    assert_eq!(waits, [Some(LeaseState::ISSUED); 2]);
    // As many waiting leases as a file remembers are laid behind them.
    let lays = 10..10 + u64::try_from(REMEMBERED).expect("a count");
    for id in lays {
        let laid = bed.store.remember(page(id), [false; 2], due);
        assert_eq!(laid, Listed::Laid);
    }
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &a_dispatched(1), due).expect("the frame reads");
    assert_eq!(
        state(&bed.store, 1),
        Some(LeaseState::Dispatched { at: due })
    );
    // The one no dispatch follows, and the decider's own, end at that
    // deadline's end.
    let end = due + Duration::from_secs(6);
    assert_eq!(MemoryStore::expire(&bed.store, end).len(), 2);
    assert_eq!(state(&bed.store, 2), None, "no dispatch came for it");
}

/// The leader that issued a lease remembers it behind its deadline's end,
/// with its whole pick. Its gateway sent the request to the pick's second
/// target, and its page says so: the dispatch is handed at that target's
/// place, and the lease is filed again on the worker the page names. A
/// page that names a worker the remembered pick does not hold restores
/// nothing: the file remembers that lease as before, and its own dispatch
/// files it.
#[test]
fn a_remembered_lease_is_filed_on_the_target_of_its_pick_that_its_page_names() {
    let bed = Bed::new();
    for id in [1, 2] {
        let mut record = lease(GATEWAY, id, bed.now);
        record.lease.generation = GENERATION;
        record.picked = two_targets();
        MemoryStore::issue(&bed.store, record).expect("a lease");
    }
    let end = bed.now + Duration::from_secs(6);
    assert_eq!(MemoryStore::expire(&bed.store, end).len(), 2);
    let _ = bed.told();
    let mut second = sent(1);
    (second.worker_id, second.dp_rank) = (9, 2);
    let mut astray = sent(2);
    astray.worker_id = 8;
    assert_eq!(restored(&bed.store, &listed(vec![second, astray]), end), 1);
    let filed = MemoryStore::get(&bed.store, GATEWAY, LeaseId(1)).expect("on file");
    assert_eq!((filed.target, filed.lease.target_index), (WorkerId(9), 1));
    assert_eq!(filed.state, LeaseState::Dispatched { at: end });
    let told = bed.told();
    let [Event::Issued(..), Event::Dispatched(lease, served, Side::Single, _)] = told.as_slice()
    else {
        panic!("its issue, then its dispatch: {told:?}");
    };
    // The stages are told the dispatch on the worker the page names.
    assert_eq!((lease.id, *served), (LeaseId(1), target(WorkerId(9), 2)));

    assert_eq!(state(&bed.store, 2), None, "no target of its pick is named");
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &a_dispatched(2), end).expect("the frame reads");
    assert_eq!(
        state(&bed.store, 2),
        Some(LeaseState::Dispatched { at: end })
    );
}

/// A leader that did not issue a lease holds the one target its page
/// names. A `Dispatched` that names another target of its gateway's pick
/// finds none there: it files nothing and is told to nobody, and the
/// lease stays remembered. A frame at the page's target files it.
#[test]
fn a_waiting_leases_dispatch_at_another_target_than_its_pages_files_nothing() {
    let bed = Bed::new();
    let mut waits = sent(2);
    waits.dispatched = false;
    assert_eq!(restored(&bed.store, &listed(vec![waits]), bed.now), 1);
    let hand = open(&bed.store, GATEWAY);
    let mut elsewhere = a_dispatched(2);
    elsewhere.target_index = 1;
    dispatched(&bed.store, &hand, &elsewhere, bed.now).expect("the frame reads");
    assert_eq!((state(&bed.store, 2), bed.told().len()), (None, 0));
    dispatched(&bed.store, &hand, &a_dispatched(2), bed.now).expect("the frame reads");
    assert_eq!(
        state(&bed.store, 2),
        Some(LeaseState::Dispatched { at: bed.now })
    );
}

/// A thread at work at a file applies what a hand left there at its next
/// take. Until then a restored lease's dispatch waits, and the restore
/// goes on: one dispatched lease, then as many waiting ones as the file
/// remembers. The dispatched one is held outside that bound, so it stands
/// on file once the thread takes, and the first waiting one kept its
/// place: the count the restore answered is true.
#[test]
fn a_dispatched_lease_outlasts_every_lay_behind_it_while_another_thread_works() {
    let store = Arc::new(MemoryStore::new());
    let at = Instant::now() + Duration::from_secs(40);
    let waiting = u64::try_from(REMEMBERED).expect("a count");
    let mut leases = vec![sent(1)];
    leases.extend((2..=waiting + 1).map(|id| {
        let mut waits = sent(id);
        waits.dispatched = false;
        waits
    }));
    let pages = listed(leases);
    let (worked, works) = mpsc::channel();
    let (take, takes) = mpsc::channel::<()>();
    let worker = Arc::clone(&store);
    thread::scope(|scope| {
        scope.spawn(move || {
            let place = worker.at_work();
            worked.send(()).expect("the case waits");
            // The case restored and let its end go: the thread's next take.
            let _ = takes.recv();
            place.apply();
        });
        works.recv().expect("the thread is at work");
        let stand = restored(&store, &pages, at);
        assert_eq!(u64::from(stand), waiting + 1);
        assert_eq!(state(&store, 1), None, "its dispatch waits for the take");
        drop(take);
    });
    assert_eq!(state(&store, 1), Some(LeaseState::Dispatched { at }));
    let hand = open(&store, GATEWAY);
    dispatched(&store, &hand, &a_dispatched(2), at).expect("the frame reads");
    assert_eq!(state(&store, 2), Some(LeaseState::Dispatched { at }));
}

/// The inverse rule. Of the gateway's leases on file that its pages do not
/// list, the single that stands dispatched is released as expired and its
/// stages hear it. The single that waits for its dispatch stays: its
/// deadline ends it. The pair's lease stays, with both its sides: no page
/// lists a pair's side, and the `Hello` does not say that it states all.
#[test]
fn of_the_leases_no_page_lists_the_dispatched_single_alone_is_released() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    for id in [1, 2, 3] {
        on_file(&bed, id);
    }
    for id in [1, 3] {
        dispatched(&bed.store, &hand, &a_dispatched(id), bed.now).expect("the frame reads");
    }
    // A pair whose prefill was sent: a lease in flight that reads no side
    // of a single.
    let places = (WorkerId(7), WorkerId(9));
    issued_pair(
        &bed.store,
        (4, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    let prefill = proto::Dispatched {
        side: proto::Side::Prefill.into(),
        ..a_dispatched(4)
    };
    dispatched(&bed.store, &hand, &prefill, bed.now).expect("the frame reads");
    let before = [2, 3, 4].map(|id| sides(&bed.store, id));
    let sent_pair = before[2].expect("the pair on file").record.state;
    assert_eq!(sent_pair, LeaseState::Dispatched { at: bed.now });
    let omitted = sides(&bed.store, 1).expect("on file").record;
    let omitted = Lease {
        booked: omitted.target,
        ..omitted.lease
    };
    let _ = bed.told();

    // The pages list the third alone.
    let at = bed.now + Duration::from_secs(1);
    assert_eq!(restored(&bed.store, &listed(vec![sent(3)]), at), 1);
    assert_eq!(state(&bed.store, 1), None, "dispatched and not listed");
    assert_eq!([2, 3, 4].map(|id| sides(&bed.store, id)), before);
    assert_eq!(
        bed.told(),
        [Event::Released(omitted, ReleaseReason::Expired)]
    );
    // A gateway that lists nothing on its pages releases the third too,
    // and still no lease that waits and no pair's.
    assert_eq!(restored(&bed.store, &listed(Vec::new()), at), 0);
    assert_eq!(state(&bed.store, 3), None);
    assert_eq!(
        [2, 4].map(|id| sides(&bed.store, id)),
        [before[0], before[2]]
    );
}

/// The inverse rule of a session that a newer one replaced. The session's
/// place is asked behind the file's read and ahead of each release. A
/// session replaced by then releases nothing: a lease that the newer
/// session dispatched stands in that read, no page of the older one lists
/// it, and it stays. A session replaced behind its first release releases
/// that one lease alone.
#[test]
fn a_replaced_sessions_pages_release_nothing_more() {
    for (releases, stand) in [(0_u32, 2_usize), (1, 1)] {
        let bed = Bed::new();
        let hand = open(&bed.store, GATEWAY);
        for id in [1, 2] {
            on_file(&bed, id);
            dispatched(&bed.store, &hand, &a_dispatched(id), bed.now).expect("the frame reads");
        }
        // The pages list a third lease alone, and the newer session takes
        // the place behind this many releases.
        let pages = listed(vec![sent(3)]);
        let asked = Cell::new(0_u32);
        let replaced = || asked.replace(asked.get() + 1) >= releases;
        release_unlisted(&bed.store, &hand, &pages, false, replaced);
        let left = [1, 2].map(|id| state(&bed.store, id));
        let standing = left.iter().filter(|found| found.is_some()).count();
        assert_eq!(standing, stand, "replaced behind {releases} release(s)");
    }
}

/// The word of a hello with no page: its gateway states all it holds, and
/// holds nothing. Each dispatched side of the gateway's on file is released
/// as expired and its stages hear it: the single's, and a pair's prefill
/// too, the side alone. A lease that waits for its dispatch stays, and so
/// does that pair's decode: the deadline ends each.
#[test]
fn a_gateway_that_states_it_holds_nothing_is_released_each_dispatched_side() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    for id in [1, 2] {
        on_file(&bed, id);
    }
    dispatched(&bed.store, &hand, &a_dispatched(1), bed.now).expect("the frame reads");
    let places = (WorkerId(7), WorkerId(9));
    issued_pair(
        &bed.store,
        (3, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    let prefill = proto::Dispatched {
        side: proto::Side::Prefill.into(),
        ..a_dispatched(3)
    };
    dispatched(&bed.store, &hand, &prefill, bed.now).expect("the frame reads");
    let waits = sides(&bed.store, 2);
    let _ = bed.told();

    release_held(&bed.store, &hand, || false);
    assert_eq!(state(&bed.store, 1), None, "the single that was sent");
    assert_eq!(sides(&bed.store, 2), waits, "no side of it was sent");
    let pair = sides(&bed.store, 3).expect("the pair on file");
    let expired = LeaseState::Released(ReleaseReason::Expired);
    let decode = pair.decode.map(|side| side.state);
    assert_eq!(
        (pair.record.state, decode),
        (expired, Some(LeaseState::ISSUED))
    );
    let released = |event: &Event| match event {
        Event::Released(lease, ReleaseReason::Expired) => (lease.id.0, lease.side),
        other => panic!("a word that is no release as expired: {other:?}"),
    };
    let mut told: Vec<_> = bed.told().iter().map(released).collect();
    told.sort_unstable_by_key(|(id, _)| *id);
    assert_eq!(told, [(1, Side::Single), (3, Side::Prefill)]);
}

/// The word of a session that a newer one replaced. The seat is asked
/// behind the file's read and ahead of each release. A session replaced by
/// then releases nothing: a lease that the newer session dispatched stands
/// in that read, and it stays. A session replaced behind its first release
/// releases that one lease alone.
#[test]
fn a_replaced_sessions_word_releases_nothing_more() {
    for (releases, stand) in [(0_u32, 2_usize), (1, 1)] {
        let bed = Bed::new();
        let hand = open(&bed.store, GATEWAY);
        for id in [1, 2] {
            on_file(&bed, id);
            dispatched(&bed.store, &hand, &a_dispatched(id), bed.now).expect("the frame reads");
        }
        // The newer session takes the place behind this many releases.
        // The seat's first ask is the tickets', ahead of every release.
        let asked = Cell::new(0_u32);
        let replaced = || asked.replace(asked.get() + 1) > releases;
        release_held(&bed.store, &hand, replaced);
        let left = [1, 2].map(|id| state(&bed.store, id));
        let standing = left.iter().filter(|found| found.is_some()).count();
        assert_eq!(standing, stand, "replaced behind {releases} release(s)");
    }
}

/// A file remembers its last 4,096 ends, and a gateway's pages list more
/// leases than that. Each is handed its dispatch in the step that lays
/// it, so every one of them stands on file behind the restore.
#[test]
fn more_dispatched_leases_than_a_file_remembers_all_stand_behind_a_restore() {
    let bed = Bed::new();
    let many = u64::try_from(REMEMBERED).expect("a count") + 300;
    let pages = listed((1..=many).map(sent).collect());
    let at = bed.now + Duration::from_secs(40);
    assert_eq!(u64::from(restored(&bed.store, &pages, at)), many);
    let live = MemoryStore::live(&bed.store, GATEWAY);
    assert_eq!(u64::try_from(live).ok(), Some(many));
    assert_eq!(
        [1, many].map(|id| state(&bed.store, id)),
        [Some(LeaseState::Dispatched { at }); 2]
    );
    // A gateway that then lists none of them frees them all. The inverse
    // rule reads a file in holds of 4,096 records, and this file holds
    // more: the second hold reads on where the first stopped.
    assert_eq!(restored(&bed.store, &listed(Vec::new()), at), 0);
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 0);
}

/// A lease the store cannot take is not restored: one of a term above the
/// store's, and one on a worker that does not stand at the rank its page
/// names. The others of the page are.
#[test]
fn a_lease_of_a_later_term_or_on_a_worker_that_left_is_not_restored() {
    let bed = Bed::new();
    let ahead = 1 << LeaseId::MINTED_UNDER | 1;
    let mut elsewhere = sent(5);
    elsewhere.worker_id = 9;
    let pages = listed(vec![sent(ahead), elsewhere, sent(6)]);
    let hand = open(&bed.store, GATEWAY);
    let stands = |id: WorkerId, _| id == SERVED;
    let steps = pages.steps();
    let taken: u32 = steps
        .map(|step| restore(&bed.store, &hand, stands, step, bed.now))
        .sum();
    assert_eq!(taken, 1);
    assert_eq!(
        [ahead, 5, 6].map(|id| state(&bed.store, id).is_some()),
        [false, false, true]
    );
}

/// A lease another run issued under the term the store leads again stands
/// in a block of ids no file of this run claimed. Among several files the
/// restore claims the blocks up to it: the lease is filed, the next id the
/// store mints opens the block behind, and a frame ends the lease on its
/// file. One at the term's mark is not restored.
#[test]
fn a_lease_another_run_issued_under_the_stores_term_is_restored_among_several_files() {
    let store = MemoryStore::new().with_decision_slots(2);
    let at = Instant::now() + Duration::from_secs(40);
    let (earlier, mark) = (5 << 20 | 17, 3 << 30);
    let pages = listed(vec![sent(earlier), sent(mark)]);
    assert_eq!(restored(&store, &pages, at), 1);
    assert_eq!(
        [earlier, mark].map(|id| state(&store, id).is_some()),
        [true, false]
    );
    let minted = store.issue_decided(lease(GATEWAY, 0, at), |_| ());
    let minted = minted.expect("an id under the store's term").id;
    assert_eq!(
        minted,
        LeaseId(6 << 20),
        "the block behind the restored id's"
    );
    let frame = a_completed(earlier, SERVED);
    completed(&store, &open(&store, GATEWAY), &frame).expect("the frame reads");
    assert_eq!(state(&store, earlier), None, "its end left the file");
}

/// What a stock count keeps of a restored lease: the profile's count of
/// sends takes each dispatched lease the pages list, once, on its worker,
/// and its time limit runs from the restore: the lease's own date is the
/// restore's, whatever age its page states.
#[test]
fn a_restored_dispatch_is_counted_among_its_workers_sends_from_the_restore() {
    const LIMIT_MS: u32 = 3_000;
    let store = Arc::new(MemoryStore::new());
    let _count = counting_under(&store, 1, Some(LIMIT_MS));
    let at = Instant::now() + Duration::from_secs(90);
    let mut old = sent(2);
    old.age_ms = 60_000;
    assert_eq!(restored(&store, &listed(vec![sent(1), old]), at), 2);
    let micros = store.micros(at);
    let inside = micros + 2_000_000;
    let past = micros + u64::from(LIMIT_MS) * 1_000 + 1_000;
    assert_eq!(sends_under(&store, LIMIT_MS, SERVED, inside), 2);
    assert_eq!(sends_under(&store, LIMIT_MS, SERVED, past), 0);
    // An end by a frame leaves the count as a report would find it, and
    // the file empty.
    let hand = open(&store, GATEWAY);
    for id in [1, 2] {
        completed(&store, &hand, &a_completed(id, SERVED)).expect("the frame reads");
    }
    assert_eq!(MemoryStore::live(&store, GATEWAY), 0);
}

/// What a stage that books at the issue keeps of a restored lease: the
/// bucket stage books the tokens its page states on the lease's worker,
/// at the restore. The size's owner leads while it carries nothing. With
/// the restored lease's tokens booked on it, the balance rule hands the
/// next request of that size to the other worker.
#[test]
fn a_restored_leases_tokens_are_booked_by_a_stage_that_books_at_the_issue() {
    const SIZE: u32 = 3_000;
    let store = under_bucket();
    let at = Instant::now() + Duration::from_secs(40);
    let now_micros = store.micros(at);
    let leads = |seed: u64| {
        let decision = decided(&store, SIZE, seed, now_micros);
        decision.pick().expect("a pick").targets.as_slice()[0].id
    };
    let owner = leads(1);
    assert_eq!(leads(2), owner, "nothing is booked yet");
    let mut said = sent(1);
    said.worker_id = owner.0;
    said.lease.as_mut().expect("a lease").tokens = SIZE;
    assert_eq!(restored(&store, &listed(vec![said]), at), 1);
    assert_ne!(leads(3), owner, "the owner carries the lease's tokens");
}
