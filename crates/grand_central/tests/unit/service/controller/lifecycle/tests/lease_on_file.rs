//! For a single, the controller applies `lease_events::single` to the lease lent by
//! `Sides::with_held_single`. These tests use `open` without worker objects. A file can see
//! completion without dispatch, release after dispatch or a dispatch outside the pick,
//! cases a host holding its decision would not encounter.

use std::{
    mem,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{
    super::{dispatched, outcome, released},
    a_completed, a_dispatched, a_released, completed, open,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, Pick, Target, Targets, Trace},
        decision_engine::HeldDecode,
        framework::{Picker, TieBand},
        sticky_sessions::SessionVerdict,
        view::{Candidate, RequestFacts, Session, WorkerId},
    },
    policies::random::Random,
    service::proto,
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::{
        DecodeSide, GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord, Sides,
        StoreSnapshot,
    },
    tracking::lease::{
        Dispatch, EventSet, Lease, LeaseId, LeaseKind, Outcome, ReleaseReason, Said, Side,
    },
};

pub(super) const GATEWAY: GatewayId = GatewayId(11);
pub(super) const KEY: Session = Session::from_raw(41);
pub(super) const GENERATION: u64 = 1;
pub(super) const ISSUED_MICROS: u64 = 1_000;
pub(super) const TOKENS: u32 = 100;
/// Microseconds since the decision, as reported by each dispatch here.
pub(super) const SINCE: u32 = 250;
pub(super) const DISPATCH_TTL: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Event {
    /// Dispatch can issue a chosen decode if no call issued it. Only `Issued` carries the pick.
    Issued(Lease, Box<Decision>),
    Dispatched(Lease, Target, Side, u32),
    Completed(Lease, Outcome),
    Released(Lease, ReleaseReason),
}

#[derive(Debug)]
struct Records(Arc<Mutex<Vec<Event>>>);

impl Lifecycle for Records {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        let event = Event::Issued(*lease, Box::new(*decision));
        self.0.lock().push(event);
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since: u32) {
        let event = Event::Dispatched(*lease, *target, side, since);
        self.0.lock().push(event);
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        self.0.lock().push(Event::Completed(*lease, *outcome));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.0.lock().push(Event::Released(*lease, reason));
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for Records {
    fn name(&self) -> &'static str {
        "records"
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

pub(super) struct Bed {
    pub(super) store: MemoryStore,
    events: Arc<Mutex<Vec<Event>>>,
    pub(super) now: Instant,
}

impl Bed {
    pub(super) fn new() -> Self {
        let store = MemoryStore::new();
        let events = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&events);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker("records", move || Box::new(Records(Arc::clone(&kept))))
            .expect("a free name");
        let mut document = PolicySpec::preset("random").expect("a preset of this build");
        document.generation = GENERATION;
        let profile = document.profiles.get_mut("random");
        profile.expect("the preset's profile").pick = "records".into();
        let digest = document.digest().expect("the document digests");
        let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
            .expect("the catalog holds the stage");
        store.apply(spec).expect("a later generation");
        Self {
            store,
            events,
            now: Instant::now(),
        }
    }

    /// What the stages were told since the last read.
    pub(super) fn told(&self) -> Vec<Event> {
        mem::take(&mut *self.events.lock())
    }

    fn dispatched(&self, lease: u64, index: u32) {
        self.dispatched_at(lease, index, self.now);
    }

    fn dispatched_at(&self, lease: u64, index: u32, at: Instant) {
        let frame = proto::Dispatched {
            target_index: index,
            ..a_dispatched(lease)
        };
        let hand = open(&self.store, GATEWAY);
        dispatched(&self.store, &hand, &frame, at).expect("the frame reads");
    }

    /// Open a hand to ensure the sweep has a callback for releases.
    pub(super) fn deadline_passes(&self) -> Instant {
        let _ = open(&self.store, GATEWAY);
        let end = self.now + DISPATCH_TTL + Duration::from_secs(1);
        MemoryStore::expire(&self.store, end);
        end
    }

    pub(super) fn issue_told(&self, lease: &Lease, decision: &Decision) {
        let told = |world: &StoreSnapshot| {
            let stages = world.spec().engine();
            stages.on_decision_issued(lease, decision);
        };
        self.store.deciding(told);
    }

    fn completed(&self, lease: u64, served: WorkerId) {
        let (hand, frame) = (open(&self.store, GATEWAY), a_completed(lease, served));
        completed(&self.store, &hand, &frame).expect("the frame reads");
    }

    /// This release names no side and reports `ClientGone`.
    fn released(&self, lease: u64) {
        let hand = open(&self.store, GATEWAY);
        released(&self.store, &hand, &a_released(lease)).expect("the frame reads");
    }

    fn file_single(&self, id: u64) {
        self.file(id, false);
    }

    /// The sessions rule bypasses the profile. `untold` must survive in the lent pick.
    fn file_kept(&self, id: u64) {
        self.file(id, true);
    }

    fn file(&self, id: u64, untold: bool) {
        let lease = single(id);
        let record = LeaseRecord {
            lease,
            gateway: GATEWAY,
            request: id,
            target: lease.booked,
            picked: PickRecord::of(&single_targets()),
            decode: None,
            untold,
            term: 0,
            issued_at: self.now,
            dispatch_deadline: self.now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        };
        MemoryStore::issue(&self.store, record).expect("the key is free");
    }

    fn pinned(&self) -> Option<WorkerId> {
        let pins = |world: &StoreSnapshot| world.spec().engine().sessions().pins(KEY);
        self.store.deciding(pins).map(|pins| pins[0])
    }

    fn sides(&self, id: u64) -> Sides {
        MemoryStore::sides(&self.store, GATEWAY, LeaseId(id)).expect("a lease on file")
    }
}

fn single(id: u64) -> Lease {
    Lease {
        id: LeaseId(id),
        kind: LeaseKind::Credit,
        side: Side::Single,
        target_index: 0,
        booked: WorkerId(7),
        generation: GENERATION,
        session: KEY,
        session_verdict: SessionVerdict::Claimed(WorkerId(7)),
        issued_micros: ISSUED_MICROS,
        tokens: TOKENS,
        chars: 0,
        bytes: 0,
    }
}

fn single_targets() -> Targets {
    let mut targets = Targets::new();
    for (worker, dp_rank) in [(7, 0), (9, 2)] {
        targets.push(target(WorkerId(worker), dp_rank));
    }
    targets
}

pub(super) fn target(id: WorkerId, dp_rank: u16) -> Target {
    Target {
        id,
        dp_rank,
        ..Target::default()
    }
}

fn ended(lease: u64, served: WorkerId) -> Outcome {
    let (_, stated) = outcome(&a_completed(lease, served)).expect("the frame reads");
    stated
}

fn told_of(frames: impl FnOnce(&Bed)) -> Vec<Event> {
    let bed = Bed::new();
    frames(&bed);
    bed.told()
}

/// On a switch, dispatch uses the new index with the original booking. Completion uses
/// the new booking.
#[test]
fn a_singles_dispatch_and_end_name_the_target_the_dispatch_took() {
    let told = told_of(|bed| {
        bed.file_single(1);
        bed.dispatched(1, 0);
        bed.completed(1, WorkerId(7));
        bed.file_single(2);
        bed.dispatched(2, 1);
        bed.completed(2, WorkerId(9));
    });
    let issued = single(1);
    let sent = Lease {
        target_index: 1,
        ..single(2)
    };
    let moved = Lease {
        booked: WorkerId(9),
        ..sent
    };
    assert_eq!(
        told,
        [
            Event::Dispatched(issued, target(WorkerId(7), 0), Side::Single, SINCE),
            Event::Completed(issued, ended(1, WorkerId(7))),
            Event::Dispatched(sent, target(WorkerId(9), 2), Side::Single, SINCE),
            Event::Completed(moved, ended(2, WorkerId(9))),
        ]
    );
}

#[test]
fn a_stage_is_handed_the_cached_count_a_completions_frame_states() {
    let told = told_of(|bed| {
        bed.file_single(1);
        bed.dispatched(1, 0);
        let frame = proto::Completed {
            tokens_cached: 5,
            ..a_completed(1, WorkerId(7))
        };
        let hand = open(&bed.store, GATEWAY);
        completed(&bed.store, &hand, &frame).expect("the frame reads");
    });
    let [_, Event::Completed(_, heard)] = told.as_slice() else {
        panic!("a dispatch and an end: {told:?}");
    };
    assert_eq!((heard.tokens_in, heard.tokens_cached), (12, 5));
}

/// An out-of-range dispatch must neither notify a stage nor move the booking.
#[test]
fn a_singles_words_with_no_dispatch_carry_the_lease_as_issued() {
    let told = told_of(|bed| {
        bed.file_single(1);
        bed.released(1);
        bed.file_single(2);
        bed.completed(2, WorkerId(7));
        bed.file_single(3);
        bed.dispatched(3, 3);
        bed.completed(3, WorkerId(7));
    });
    assert_eq!(
        told,
        [
            Event::Released(single(1), ReleaseReason::ClientGone),
            Event::Completed(single(2), ended(2, WorkerId(7))),
            Event::Completed(single(3), ended(3, WorkerId(7))),
        ]
    );
}

/// `untold` suppresses dispatch notifications to stages. The session pin still follows the
/// target, and stages still hear completion and release.
#[test]
fn a_kept_singles_dispatch_moves_its_pin_and_reaches_no_stage() {
    let told = told_of(|bed| {
        bed.file_kept(1);
        assert_eq!(bed.pinned(), None);
        bed.dispatched(1, 1);
        assert_eq!(bed.pinned(), Some(WorkerId(9)));
        bed.completed(1, WorkerId(9));
        bed.file_kept(2);
        bed.dispatched(2, 0);
        bed.released(2);
    });
    let moved = Lease {
        target_index: 1,
        booked: WorkerId(9),
        ..single(1)
    };
    assert_eq!(
        told,
        [
            Event::Completed(moved, ended(1, WorkerId(9))),
            Event::Released(single(2), ReleaseReason::ClientGone),
        ]
    );
}

#[test]
fn a_singles_release_behind_its_dispatch_names_the_target_it_went_to() {
    let told = told_of(|bed| {
        bed.file_single(1);
        bed.dispatched(1, 1);
        bed.released(1);
    });
    let moved = Lease {
        target_index: 1,
        booked: WorkerId(9),
        ..single(1)
    };
    assert_eq!(
        told[1..],
        [Event::Released(moved, ReleaseReason::ClientGone)]
    );
}

/// The file lends the target separately from a pick with no targets. The decode fields carry
/// the single's token count and, for text, its lengths in characters and bytes.
#[test]
fn a_singles_lease_is_lent_as_it_stood_before_the_word() {
    let bed = Bed::new();
    bed.file_single(1);
    let lent = |sides: Sides, said| {
        sides.with_held_single(said, |held| {
            let listed = held.decision.pick().map(|pick| pick.targets.len());
            assert_eq!(listed, Some(0), "a pick of no target");
            (*held.lease, held.index, *held.target, held.decode)
        })
    };
    let dispatch = |index| {
        let dispatch = Dispatch {
            target_index: index,
            side: Side::Single,
            since_decision_micros: SINCE,
        };
        Said::Dispatched(dispatch, bed.now)
    };
    let ends = [
        Said::Completed(ended(1, WorkerId(9))),
        Said::Released(None, ReleaseReason::ClientGone),
    ];
    let a_singles = HeldDecode {
        session: Session::NONE,
        tokens: TOKENS,
        chars: 0,
        bytes: 0,
        chosen: false,
    };
    let (first, second) = (target(WorkerId(7), 0), target(WorkerId(9), 2));

    let issued = bed.sides(1);
    assert_eq!(
        lent(issued, dispatch(1)),
        Some((single(1), 1, second, a_singles))
    );
    assert_eq!(lent(issued, dispatch(3)), None);
    for end in ends {
        assert_eq!(lent(issued, end), Some((single(1), 0, first, a_singles)));
    }

    bed.dispatched(1, 1);
    let moved = Lease {
        target_index: 1,
        booked: WorkerId(9),
        ..single(1)
    };
    for end in ends {
        let sent = bed.sides(1);
        assert_eq!(lent(sent, end), Some((moved, 1, second, a_singles)));
    }

    let (chars, bytes) = (400, 800);
    let mut of_text = bed.sides(1);
    (of_text.record.lease.chars, of_text.record.lease.bytes) = (chars, bytes);
    let own = Lease {
        chars,
        bytes,
        ..moved
    };
    let stated = HeldDecode {
        chars,
        bytes,
        ..a_singles
    };
    assert_eq!(lent(of_text, ends[0]), Some((own, 1, second, stated)));
}

fn decided() -> Decision {
    Decision::Pick(Pick {
        targets: single_targets(),
        trace: Trace {
            seed: 77,
            generation: GENERATION,
            ..Trace::default()
        },
        session_verdict: SessionVerdict::Claimed(WorkerId(7)),
    })
}

/// A reissue reconstructs targets and `untold` from the record. Only the generation survives
/// in the trace.
fn single_on_file(untold: bool) -> Decision {
    let mut targets = if untold {
        Targets::untold()
    } else {
        Targets::new()
    };
    for kept in single_targets().iter() {
        targets.push(*kept);
    }
    Decision::Pick(Pick {
        targets,
        trace: Trace {
            generation: GENERATION,
            ..Trace::default()
        },
        session_verdict: SessionVerdict::None,
    })
}

/// Date the reissue when the dispatch frame is read. For stages that book on issue, the first
/// release and final completion must balance the two issues.
#[test]
fn a_single_filed_again_is_told_its_issue_again_ahead_of_its_dispatch() {
    let bed = Bed::new();
    bed.file_single(1);
    bed.issue_told(&single(1), &decided());
    let late = bed.deadline_passes() + Duration::from_secs(30);
    assert_eq!(bed.pinned(), None, "the end moves no pin");
    bed.dispatched_at(1, 1, late);
    assert_eq!(bed.pinned(), Some(WorkerId(9)), "the dispatch alone does");
    bed.completed(1, WorkerId(9));
    let issued = single(1);
    let again = Lease {
        issued_micros: bed.store.micros(late),
        ..issued
    };
    let sent = Lease {
        target_index: 1,
        ..issued
    };
    let moved = Lease {
        booked: WorkerId(9),
        ..sent
    };
    assert_ne!(again.issued_micros, ISSUED_MICROS);
    assert_eq!(
        bed.told(),
        [
            Event::Issued(issued, Box::new(decided())),
            Event::Released(issued, ReleaseReason::Abandoned),
            Event::Issued(again, Box::new(single_on_file(false))),
            Event::Dispatched(sent, target(WorkerId(9), 2), Side::Single, SINCE),
            Event::Completed(moved, ended(1, WorkerId(9))),
        ]
    );
}

/// The `untold` rule also suppresses both issue notifications when a late dispatch refiles
/// the lease. The pin still follows the dispatch.
#[test]
fn a_kept_single_filed_again_is_told_no_issue_and_its_pin_follows_its_dispatch() {
    let bed = Bed::new();
    bed.file_kept(1);
    let late = bed.deadline_passes() + Duration::from_secs(30);
    bed.dispatched_at(1, 1, late);
    assert_eq!(bed.pinned(), Some(WorkerId(9)));
    bed.completed(1, WorkerId(9));
    let moved = Lease {
        target_index: 1,
        booked: WorkerId(9),
        ..single(1)
    };
    assert_eq!(
        bed.told(),
        [
            Event::Released(single(1), ReleaseReason::Abandoned),
            Event::Completed(moved, ended(1, WorkerId(9))),
        ]
    );
}

/// Without a late send, release after deadline expiry must not notify stages again.
#[test]
fn a_script_with_no_late_send_tells_the_words_it_told_before_a_file_remembered() {
    let bed = Bed::new();
    for id in 1..=3 {
        bed.file_single(id);
        bed.issue_told(&single(id), &decided());
    }
    bed.dispatched(1, 0);
    bed.released(3);
    bed.deadline_passes();
    bed.completed(1, WorkerId(7));
    bed.released(2);
    let issued = |id| Event::Issued(single(id), Box::new(decided()));
    assert_eq!(
        bed.told(),
        [
            issued(1),
            issued(2),
            issued(3),
            Event::Dispatched(single(1), target(WorkerId(7), 0), Side::Single, SINCE),
            Event::Released(single(3), ReleaseReason::ClientGone),
            Event::Released(single(2), ReleaseReason::Abandoned),
            Event::Completed(single(1), ended(1, WorkerId(7))),
        ]
    );
}

#[test]
fn a_pairs_lease_lends_nothing_as_a_singles() {
    let bed = Bed::new();
    bed.file_single(1);
    let record = bed.sides(1).record;
    let decode = DecodeSide {
        target: WorkerId(8),
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: TOKENS,
        target_index: 0,
        untold: false,
    };
    let pair = Sides {
        record,
        decode: Some(decode),
    };
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Prefill,
        since_decision_micros: SINCE,
    };
    let words = [
        Said::Dispatched(dispatch, bed.now),
        Said::Completed(ended(1, WorkerId(7))),
        Said::Released(None, ReleaseReason::ClientGone),
    ];
    for said in words {
        assert_eq!(pair.with_held_single(said, |_| ()), None);
    }
}

/// Controller lifecycle increments completion credit only from `Completed` behind
/// an actual `Dispatched` event, never from `Released` or an unsent `Completed`.
#[test]
fn controller_completion_credit_requires_dispatch_and_ignores_released() {
    use crate::{engine::view::LoadRow, tracking::dispatch_credit::ReportedSends};

    let store = MemoryStore::new();
    let mut document = PolicySpec::preset("least_load").expect("least_load preset");
    document.generation = GENERATION;
    let applied = AppliedSpec::validate(&document).expect("valid least_load");
    store.apply(applied).expect("apply least_load");
    let now = Instant::now();
    let issued_micros = store.deciding(|world| world.micros(now));

    let file_for = |id: u64, w: WorkerId| {
        let tgt = target(w, 0);
        let mut targets = Targets::new();
        targets.push(tgt);
        let lease = Lease {
            id: LeaseId(id),
            issued_micros,
            tokens: 1024,
            booked: w,
            generation: GENERATION,
            ..Lease::default()
        };
        store.deciding(|world| {
            world
                .spec()
                .engine()
                .single_issued(&lease, &tgt, || true, || 0);
        });
        let picked = PickRecord::of(&targets).counting_issue(true);
        let record = LeaseRecord {
            lease,
            gateway: GATEWAY,
            request: id,
            target: w,
            picked,
            decode: None,
            untold: false,
            term: 0,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        };
        MemoryStore::issue(&store, record).expect("file lease");
    };

    // Lease 1: dispatched -> completed.
    file_for(1, WorkerId(1));
    let hand = open(&store, GATEWAY);
    let disp1 = proto::Dispatched {
        target_index: 0,
        ..a_dispatched(1)
    };
    dispatched(&store, &hand, &disp1, now).expect("dispatched lease 1");

    // Lease 2: issued -> released without dispatch.
    file_for(2, WorkerId(2));

    // Lease 3: issued -> completed WITHOUT dispatch.
    file_for(3, WorkerId(3));

    completed(&store, &hand, &a_completed(1, WorkerId(1))).expect("completed lease 1");
    released(&store, &hand, &a_released(2)).expect("released lease 2");
    completed(&store, &hand, &a_completed(3, WorkerId(3))).expect("completed lease 3");

    let completed_for = |w: WorkerId| {
        store.deciding(|world| {
            let pass = world.spec().engine().sent_credits[0].reads_unlimited();
            let row = Candidate {
                id: w,
                load: Some(LoadRow::default()),
                ..Candidate::default()
            };
            let n = pass.rows().reported(&row).completed;
            n
        })
    };
    assert_eq!(
        completed_for(WorkerId(1)),
        1,
        "dispatched + completed lease must increment completion counter"
    );
    assert_eq!(
        completed_for(WorkerId(2)),
        0,
        "released lease must never increment completion counter"
    );
    assert_eq!(
        completed_for(WorkerId(3)),
        0,
        "unsent completed lease must never increment completion counter"
    );
}
