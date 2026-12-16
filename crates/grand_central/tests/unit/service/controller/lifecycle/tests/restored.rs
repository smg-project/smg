//! For paged and empty declarations alike, check for session replacement after reading the
//! file and before each release. Stop on replacement. The newer session may have dispatched
//! a lease absent from the older session's pages.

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

pub(super) const SERVED: WorkerId = WorkerId(7);

pub(super) fn sent(id: u64) -> proto::LeaseAssertion {
    let mut said = single(id);
    said.dispatched = true;
    let lease = said.lease.as_mut().expect("a lease");
    (lease.session_key, lease.tokens) = (KEY.get(), TOKENS);
    said
}

pub(super) fn listed(leases: Vec<proto::LeaseAssertion>) -> Pages {
    let count = u32::try_from(leases.len()).expect("a count");
    let mut pages = counted(count.max(1), 0);
    pages.page(&page(leases, true)).expect("the page reads");
    pages
}

/// The gateway makes no claim that its pages cover every lease it holds.
pub(super) fn restored(store: &MemoryStore, pages: &Pages, now: Instant) -> u32 {
    restored_behind(store, pages, false, now)
}

/// Treat every worker and rank as listed. Release eligible unlisted sides before restoring
/// the pages in steps. Count listed sides accepted by the store, including those on file.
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

/// Restore dates the lease under the active generation without a verdict or text lengths.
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

/// The page supplies one target. Only the generation survives in the trace.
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

fn on_file(bed: &Bed, id: u64) {
    let mut record = lease(GATEWAY, id, bed.now);
    record.lease.generation = GENERATION;
    MemoryStore::issue(&bed.store, record).expect("a lease");
}

fn state(store: &MemoryStore, id: u64) -> Option<LeaseState> {
    sides(store, id).map(|sides| sides.record.state)
}

/// No local stage decided this lease. Replay issue before dispatch without pinning its key.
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

/// A newly remembered waiting lease uses the late-dispatch path. Giving it up clears the record.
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

/// The session skips unlisted workers. For a listed worker outside the pick, a single on file
/// still counts, but the page can recover a lost dispatch only on a target in the pick.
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
    let mut astray = sent(2);
    astray.worker_id = 8;
    assert_eq!(restored(&bed.store, &listed(vec![sent(1), astray]), at), 2);
    assert_eq!([1, 2].map(|id| sides(&bed.store, id)), before);
    assert_eq!(bed.told(), []);
    assert_eq!(restored(&bed.store, &listed(vec![sent(1), sent(2)]), at), 2);
    assert_eq!(sides(&bed.store, 1), before[0]);
    assert_eq!(state(&bed.store, 2), Some(LeaseState::Dispatched { at }));
    assert_eq!(bed.told().len(), 1, "the one dispatch its page said");
    // An existing lease must leave no extra remembered copy for a later dispatch.
    completed(&bed.store, &hand, &a_completed(1, SERVED)).expect("the frame reads");
    dispatched(&bed.store, &hand, &a_dispatched(1), at).expect("the frame reads");
    assert_eq!(state(&bed.store, 1), None);
}

/// Renew the full deadline for a waiting lease still on file if the page owes a dispatch.
/// Otherwise a new issue in that file could expire it before delivery in the same step.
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
    // The store mints the ID for this issue and checks for expired leases in the same file.
    let mut issued = lease(GATEWAY, 3, due);
    issued.lease.generation = GENERATION;
    bed.store.issue_decided(issued, |_| ()).expect("a lease");
    let waits = [1, 2].map(|id| state(&bed.store, id));
    assert_eq!(waits, [Some(LeaseState::ISSUED); 2]);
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
    // The lease still awaiting dispatch and the newly issued lease expire together.
    let end = due + Duration::from_secs(6);
    assert_eq!(MemoryStore::expire(&bed.store, end).len(), 2);
    assert_eq!(state(&bed.store, 2), None, "no dispatch came for it");
}

/// After expiry, the issuing leader can still remember the full pick. Naming a worker outside
/// it must leave the lease available for its own dispatch.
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
    assert_eq!((lease.id, *served), (LeaseId(1), target(WorkerId(9), 2)));

    assert_eq!(state(&bed.store, 2), None, "no target of its pick is named");
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &a_dispatched(2), end).expect("the frame reads");
    assert_eq!(
        state(&bed.store, 2),
        Some(LeaseState::Dispatched { at: end })
    );
}

/// A leader that did not issue this lease knows only the page's target. A miss must leave
/// the lease remembered.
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

/// Until the busy file applies the queued dispatch on its next take, hold that lease outside
/// the bound so the full quota of waiting leases still fits.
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

/// Keep omitted pairs when `states_all` is false and no page lists a pair side.
/// Waiting singles keep their deadlines.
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

    let at = bed.now + Duration::from_secs(1);
    assert_eq!(restored(&bed.store, &listed(vec![sent(3)]), at), 1);
    assert_eq!(state(&bed.store, 1), None, "dispatched and not listed");
    assert_eq!([2, 3, 4].map(|id| sides(&bed.store, id)), before);
    assert_eq!(
        bed.told(),
        [Event::Released(omitted, ReleaseReason::Expired)]
    );
    assert_eq!(restored(&bed.store, &listed(Vec::new()), at), 0);
    assert_eq!(state(&bed.store, 3), None);
    assert_eq!(
        [2, 4].map(|id| sides(&bed.store, id)),
        [before[0], before[2]]
    );
}

#[test]
fn a_replaced_sessions_pages_release_nothing_more() {
    for (releases, stand) in [(0_u32, 2_usize), (1, 1)] {
        let bed = Bed::new();
        let hand = open(&bed.store, GATEWAY);
        for id in [1, 2] {
            on_file(&bed, id);
            dispatched(&bed.store, &hand, &a_dispatched(id), bed.now).expect("the frame reads");
        }
        let pages = listed(vec![sent(3)]);
        let asked = Cell::new(0_u32);
        let replaced = || asked.replace(asked.get() + 1) >= releases;
        release_unlisted(&bed.store, &hand, &pages, false, replaced);
        let left = [1, 2].map(|id| state(&bed.store, id));
        let standing = left.iter().filter(|found| found.is_some()).count();
        assert_eq!(standing, stand, "replaced behind {releases} release(s)");
    }
}

/// An empty declaration of all holdings expires dispatched sides individually. Waiting sides
/// keep their deadlines.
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

#[test]
fn a_replaced_sessions_word_releases_nothing_more() {
    for (releases, stand) in [(0_u32, 2_usize), (1, 1)] {
        let bed = Bed::new();
        let hand = open(&bed.store, GATEWAY);
        for id in [1, 2] {
            on_file(&bed, id);
            dispatched(&bed.store, &hand, &a_dispatched(id), bed.now).expect("the frame reads");
        }
        // The first seat check covers tickets, before any lease releases.
        let asked = Cell::new(0_u32);
        let replaced = || asked.replace(asked.get() + 1) > releases;
        release_held(&bed.store, &hand, replaced);
        let left = [1, 2].map(|id| state(&bed.store, id));
        let standing = left.iter().filter(|found| found.is_some()).count();
        assert_eq!(standing, stand, "replaced behind {releases} release(s)");
    }
}

/// Hand off each dispatch in its restore step. The file remembers only the last 4,096 ends.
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
    // With the file unchanged during the read, the next batch must pick up after 4,096 records.
    assert_eq!(restored(&bed.store, &listed(Vec::new()), at), 0);
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 0);
}

/// An unlisted worker at the stated rank or a future term disqualifies just that lease.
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

/// With several files, a same-term lease from an unclaimed block requires claiming through
/// that block before minting more IDs. The term marker itself is ineligible.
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

/// The send window starts at restore regardless of the age on the page. Completion alone
/// leaves the send count for a report to find.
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
    let hand = open(&store, GATEWAY);
    for id in [1, 2] {
        completed(&store, &hand, &a_completed(id, SERVED)).expect("the frame reads");
    }
    assert_eq!(MemoryStore::live(&store, GATEWAY), 0);
}

/// At restore, the bucket stage charges the page's tokens to the size's owner on issue.
/// The balance rule should then send the next request of that size to the other worker.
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
