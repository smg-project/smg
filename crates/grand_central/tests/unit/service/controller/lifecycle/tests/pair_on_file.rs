//! Compare lifecycle frames on a stored pair with a guard's view of the same words.
//! Both use `lease_events::pair`. `Sides::with_held_pair` adapts words only the file receives.
//! `Bed::told` captures the file's events and `Bed::held_tells_of` captures the guard's.

use std::{collections::BTreeMap, time::Duration};

use parking_lot::Mutex;

use super::{
    super::{dispatched, outcome, released},
    a_completed, a_dispatched, a_released, completed,
    lease_on_file::{
        target, Bed, Event, DISPATCH_TTL, GATEWAY, GENERATION, ISSUED_MICROS, KEY, SINCE, TOKENS,
    },
    open, IDLES,
};
use crate::{
    engine::{
        decision::{Decision, DecodePlacing, Pair, Pick, Target, Targets, Trace, MAX_TARGETS},
        decision_engine::{HeldDecision, HeldDecode},
        lease_events,
        sticky_sessions::{Claim, DecodeVerdict, SessionVerdict},
        view::{Session, WorkerId},
    },
    service::proto,
    stages::lifecycle::Lifecycle,
    store::{DecodeSide, LeaseRecord, LeaseState, MemoryStore, PickRecord, Sides, StoreSnapshot},
    tracking::lease::{
        Dispatch, EventSet, Lease, LeaseId, LeaseKind, Outcome, ReleaseReason, Said, Side,
    },
};

const P: WorkerId = WorkerId(3);
const D0: WorkerId = WorkerId(7);
const D1: WorkerId = WorkerId(9);
const DECODE_KEY: Session = Session::from_raw(43);
const DECODE_TOKENS: u32 = 60;
const GONE: ReleaseReason = ReleaseReason::ClientGone;
const REASONS: [ReleaseReason; 7] = [
    ReleaseReason::Abandoned,
    ReleaseReason::LateDecision,
    ReleaseReason::ClientGone,
    ReleaseReason::CommitFailed,
    ReleaseReason::Expired,
    ReleaseReason::WorkerRemoved,
    ReleaseReason::Preempted,
];

/// The pick carries the prefill verdict. Its first pair carries the decode claim.
fn picked() -> Pick {
    let mut targets = Targets::new();
    let decodes = [
        (5, D0, 0, DecodeVerdict::CLAIMED),
        (6, D1, 2, DecodeVerdict::NONE),
    ];
    for (decode_position, decode_id, decode_dp_rank, decode_verdict) in decodes {
        targets.push(Target {
            position: 4,
            id: P,
            dp_rank: 1,
            pair: Some(Pair {
                decode_position,
                decode_id,
                decode_dp_rank,
                decode_verdict,
                ..Pair::default()
            }),
        });
    }
    Pick {
        targets,
        trace: Trace {
            seed: 77,
            generation: GENERATION,
            ..Trace::default()
        },
        session_verdict: SessionVerdict::Pinned,
    }
}

/// A stored pick keeps worker IDs, ranks and the first pair's verdict, at no host position, and
/// generation as its sole trace.
fn picked_on_file() -> Pick {
    let own = picked();
    let mut targets = Targets::new();
    for target in own.targets.iter() {
        let pair = target.pair.map(|pair| Pair {
            decode_position: 0,
            ..pair
        });
        targets.push(Target {
            position: 0,
            pair,
            ..*target
        });
    }
    Pick {
        targets,
        trace: Trace {
            generation: GENERATION,
            ..Trace::default()
        },
        session_verdict: SessionVerdict::None,
    }
}

/// The untold flags are in prefill, decode order, as stored.
fn picked_on_file_under(untold: [bool; 2]) -> Pick {
    let own = picked_on_file();
    let mut targets = if untold[0] {
        Targets::untold()
    } else {
        Targets::new()
    };
    for target in own.targets.iter() {
        let pair = target.pair.map(|pair| Pair {
            decode_placing: if untold[1] {
                DecodePlacing::RULE_UNTOLD
            } else {
                pair.decode_placing
            },
            ..pair
        });
        targets.push(Target { pair, ..*target });
    }
    Pick { targets, ..own }
}

/// The pick holds the prefill flag and the pairs hold the decode flag. A set
/// flag means the binding's sessions rule placed that side alone and keeps
/// it from the profile.
fn picked_under(untold: [bool; 2]) -> Pick {
    let own = picked();
    let mut targets = if untold[0] {
        Targets::untold()
    } else {
        Targets::new()
    };
    for target in own.targets.iter() {
        let pair = target.pair.map(|pair| Pair {
            decode_placing: if untold[1] {
                DecodePlacing::RULE_UNTOLD
            } else {
                pair.decode_placing
            },
            ..pair
        });
        targets.push(Target { pair, ..*target });
    }
    Pick { targets, ..own }
}

fn prefill(id: u64) -> Lease {
    Lease {
        id: LeaseId(id),
        kind: LeaseKind::Credit,
        side: Side::Prefill,
        target_index: 0,
        booked: P,
        generation: GENERATION,
        session: KEY,
        session_verdict: SessionVerdict::Pinned,
        issued_micros: ISSUED_MICROS,
        tokens: TOKENS,
        chars: 0,
        bytes: 0,
    }
}

fn decode(id: u64) -> Lease {
    Lease {
        side: Side::Decode,
        booked: D0,
        session: DECODE_KEY,
        session_verdict: SessionVerdict::Claimed(D0),
        tokens: DECODE_TOKENS,
        ..prefill(id)
    }
}

/// The decode lease at the second target, still naming the worker booked at issue.
fn decode_sent(id: u64) -> Lease {
    Lease {
        target_index: 1,
        ..decode(id)
    }
}

fn dispatch(side: Side, index: u8) -> Dispatch {
    Dispatch {
        target_index: index,
        side,
        since_decision_micros: SINCE,
    }
}

fn framed(side: Option<Side>) -> proto::Side {
    match side {
        Some(Side::Prefill) => proto::Side::Prefill,
        Some(Side::Decode) => proto::Side::Decode,
        Some(_) => proto::Side::Single,
        None => proto::Side::Unspecified,
    }
}

/// Use the frame's own parser to build the completion outcome.
fn ended(id: u64, side: Side, served: WorkerId) -> Outcome {
    let frame = proto::Completed {
        side: framed(Some(side)).into(),
        ..a_completed(id, served)
    };
    let (_, stated) = outcome(&frame).expect("the frame reads");
    stated
}

impl Bed {
    fn file_pair(&self, id: u64, state: LeaseState) {
        self.file_pair_under(id, state, [false; 2]);
    }

    fn file_pair_under(&self, id: u64, state: LeaseState, untold: [bool; 2]) {
        self.file_pair_over(id, state, untold, &picked().targets);
    }

    /// A later decode decision can keep fewer targets than the pair's record.
    fn file_pair_over(&self, id: u64, state: LeaseState, untold: [bool; 2], decodes: &Targets) {
        let pick = picked();
        let record = LeaseRecord {
            lease: prefill(id),
            gateway: GATEWAY,
            request: id,
            target: P,
            picked: PickRecord::of(&pick.targets),
            decode: None,
            untold: untold[0],
            term: 0,
            issued_at: self.now,
            dispatch_deadline: self.now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        };
        let side = DecodeSide {
            target: D0,
            picked: PickRecord::of_decodes(decodes),
            session: DECODE_KEY,
            session_verdict: SessionVerdict::Claimed(D0),
            state,
            tokens: DECODE_TOKENS,
            target_index: 0,
            untold: untold[1],
        };
        MemoryStore::issue_pair(&self.store, record, side).expect("the key is free");
    }

    /// A dispatch uses the instant carried in its word.
    fn frame(&self, id: u64, said: Said) {
        let hand = open(&self.store, GATEWAY);
        match said {
            Said::Dispatched(dispatch, at) => {
                let frame = proto::Dispatched {
                    side: framed(Some(dispatch.side)).into(),
                    target_index: dispatch.target_index.into(),
                    ..a_dispatched(id)
                };
                dispatched(&self.store, &hand, &frame, at).expect("the frame reads");
            }
            Said::Completed(outcome) => {
                let frame = proto::Completed {
                    side: framed(Some(outcome.side)).into(),
                    ..a_completed(id, outcome.served)
                };
                completed(&self.store, &hand, &frame).expect("the frame reads");
            }
            Said::Released(side, _) => {
                let frame = proto::Released {
                    side: framed(side).into(),
                    ..a_released(id)
                };
                released(&self.store, &hand, &frame).expect("the frame reads");
            }
        }
    }

    /// The guard dates a chosen side's issue by the store clock, as the file does.
    fn held_tells_of(
        &self,
        pick: Pick,
        id: u64,
        index: u8,
        chosen: bool,
        said: Said,
    ) -> Vec<Event> {
        let lease = prefill(id);
        let decision = Decision::Pick(pick);
        let held = HeldDecision {
            decision: &decision,
            lease: &lease,
            index,
            target: &pick.targets.as_slice()[usize::from(index)],
            decode: HeldDecode {
                session: DECODE_KEY,
                tokens: DECODE_TOKENS,
                chars: 0,
                bytes: 0,
                chosen,
            },
        };
        self.store.deciding(|world: &StoreSnapshot| {
            let engine = world.spec().engine();
            let hearers = lease_events::of_host(engine, engine);
            lease_events::pair(&hearers, &held, said, |at| world.micros(at));
        });
        self.told()
    }

    /// Compare what the file and a guard tell for the same pair and words.
    fn both(&self, id: u64, index: u8, chosen: bool, said: &[Said]) -> [Vec<Event>; 2] {
        self.both_of(picked(), id, index, chosen, said)
    }

    fn both_of(
        &self,
        pick: Pick,
        id: u64,
        index: u8,
        chosen: bool,
        said: &[Said],
    ) -> [Vec<Event>; 2] {
        for &word in said {
            self.frame(id, word);
        }
        let on_file = self.told();
        let mut held = Vec::new();
        for (at, &word) in said.iter().enumerate() {
            // A side that stood chosen is issued by its dispatch, the
            // first word of it.
            held.extend(self.held_tells_of(pick, id, index, chosen && at == 0, word));
        }
        [on_file, held]
    }

    fn frame_micros(&self) -> u64 {
        self.store.micros(self.now)
    }
}

/// One call of a pair's lender: its word, its index, its target, and the
/// first target of its pick as the rule reads it, the decode and the
/// verdict.
type Lent = (Said, u8, Target, Option<(WorkerId, SessionVerdict)>);

/// Tracks each worker's net bookings across issue, dispatch and end.
#[derive(Debug, Default)]
struct Books(Mutex<BTreeMap<WorkerId, i32>>);

impl Books {
    fn add(&self, worker: WorkerId, sides: i32) {
        *self.0.lock().entry(worker).or_default() += sides;
    }

    fn left_by(events: &[Event]) -> Vec<(WorkerId, i32)> {
        let stage = Self::default();
        for event in events {
            match event {
                Event::Issued(lease, decision) => stage.on_decision_issued(lease, decision),
                Event::Dispatched(lease, target, side, since) => {
                    stage.on_dispatched(lease, target, *side, *since);
                }
                Event::Completed(lease, outcome) => stage.on_completed(lease, outcome),
                Event::Released(lease, reason) => stage.on_released(lease, *reason),
            }
        }
        let held = stage.0.into_inner();
        held.into_iter().filter(|&(_, sides)| sides != 0).collect()
    }
}

impl Lifecycle for Books {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.add(lease.booked, 1);
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        self.add(lease.booked, -1);
        self.add(target.id, 1);
    }

    fn on_completed(&self, lease: &Lease, _: &Outcome) {
        self.add(lease.booked, -1);
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.add(lease.booked, -1);
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

/// Dispatch names both the originally booked worker and the target; the end names the worker the
/// side went to. A claim stays with its original decode.
#[test]
fn each_side_of_a_pair_on_file_is_told_under_its_own_lease() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::ISSUED);
    let words = [
        Said::Dispatched(dispatch(Side::Prefill, 1), bed.now),
        Said::Dispatched(dispatch(Side::Decode, 1), bed.now),
        Said::Completed(ended(1, Side::Prefill, P)),
        Said::Completed(ended(1, Side::Decode, D1)),
    ];
    let [on_file, held] = bed.both(1, 1, false, &words);
    let sent = Lease {
        target_index: 1,
        ..prefill(1)
    };
    let moved = Lease {
        booked: D1,
        ..decode_sent(1)
    };
    assert_eq!(moved.session_verdict, SessionVerdict::Claimed(D0));
    assert_eq!(
        on_file,
        [
            Event::Dispatched(sent, target(P, 1), Side::Prefill, SINCE),
            Event::Dispatched(decode_sent(1), target(D1, 2), Side::Decode, SINCE),
            // No dispatch moves a pair's prefill.
            Event::Completed(prefill(1), ended(1, Side::Prefill, P)),
            Event::Completed(moved, ended(1, Side::Decode, D1)),
        ]
    );
    assert_eq!(on_file, held);
}

/// A dispatched decode can be released by a frame. A guard sends completion for the side it sent.
#[test]
fn a_decodes_release_behind_its_dispatch_names_the_worker_it_went_to() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::ISSUED);
    let issue = Event::Issued(decode(1), Box::new(Decision::Pick(picked())));
    let words = [
        Said::Dispatched(dispatch(Side::Decode, 1), bed.now),
        Said::Released(Some(Side::Decode), GONE),
    ];
    let [on_file, held] = bed.both(1, 1, false, &words);
    let went_to = Lease {
        booked: D1,
        session_verdict: SessionVerdict::None,
        ..decode(1)
    };
    let sent = Event::Dispatched(decode_sent(1), target(D1, 2), Side::Decode, SINCE);
    assert_eq!(on_file, [sent.clone(), Event::Released(went_to, GONE)]);
    assert_eq!(held, [sent, Event::Released(decode(1), GONE)]);
    // A release through the file uses index 0 and drops the stale claim.
    // The guard rule would release the first decode and leave the moved booking outstanding.
    let heard = |words: &[Event]| [&[issue.clone()][..], words].concat();
    assert!(Books::left_by(&heard(&on_file)).is_empty());
    assert_eq!(Books::left_by(&heard(&held)), [(D0, -1), (D1, 1)]);

    // On the first target the booking never moved, so both release words retain the claim.
    bed.file_pair(2, LeaseState::ISSUED);
    let words = [
        Said::Dispatched(dispatch(Side::Decode, 0), bed.now),
        Said::Released(Some(Side::Decode), GONE),
    ];
    let [on_file, held] = bed.both(2, 0, false, &words);
    assert_eq!(on_file[1..], [Event::Released(decode(2), GONE)]);
    assert_eq!(on_file, held);
}

/// A failed-commit release after dispatch can arrive as a frame, which no guard sends. Behind a
/// move the side's own claim is gone, so a claim on the key is a later decision's and stays.
#[test]
fn a_decodes_release_behind_a_dispatch_elsewhere_takes_back_no_claim() {
    let bed = Bed::new();
    let none = WorkerId(0);
    let pins = || {
        let read = |world: &StoreSnapshot| world.spec().engine().sessions().pins(DECODE_KEY);
        bed.store.deciding(read).unwrap_or_default()
    };
    // Give old and later claims the same timestamp so only the lent claim can distinguish them.
    let claims = |on: WorkerId| {
        let seen = pins();
        let claim = |world: &StoreSnapshot| {
            let table = world.spec().engine().sessions();
            table.claim(DECODE_KEY, seen, on, ISSUED_MICROS, &IDLES)
        };
        assert_eq!(bed.store.deciding(claim), Claim::Made(on));
    };
    let forgets = |workers: &[WorkerId]| {
        let forget = |world: &StoreSnapshot| {
            world.spec().engine().sessions().forget_workers(workers);
        };
        bed.store.deciding(forget);
    };
    let fails = |id: u64| {
        let frame = proto::Released {
            reason: proto::released::Reason::CommitFailed.into(),
            side: proto::Side::Decode.into(),
            ..a_released(id)
        };
        released(&bed.store, &open(&bed.store, GATEWAY), &frame).expect("the frame reads");
    };
    let sent = Said::Dispatched(dispatch(Side::Decode, 1), bed.now);

    // Dispatch moves the pin to the second decode, leaving room for a later claim on the first.
    claims(D0);
    bed.file_pair(1, LeaseState::ISSUED);
    bed.frame(1, sent);
    assert_eq!(pins(), [D1, none]);
    claims(D0);
    fails(1);
    assert_eq!(pins(), [D1, D0], "a later claim on the first decode");

    // Forget the destination pin to put a later claim on the same worker the request reached.
    forgets(&[D0, D1]);
    claims(D0);
    bed.file_pair(2, LeaseState::ISSUED);
    bed.frame(2, sent);
    forgets(&[D1]);
    claims(D1);
    fails(2);
    assert_eq!(pins(), [D1, none], "a later claim on the worker it went to");

    // A side that waits where it was issued states its claim.
    forgets(&[D1]);
    claims(D0);
    bed.file_pair(3, LeaseState::ISSUED);
    fails(3);
    assert_eq!(pins(), [none, none], "the side's own claim");
}

/// A whole release notifies prefill before decode. A guard sends it while it holds both sides.
#[test]
fn a_release_of_every_side_is_told_of_each_side_that_still_stands() {
    let bed = Bed::new();
    let whole = [Said::Released(None, GONE)];
    let both_sides = |id| {
        [
            Event::Released(prefill(id), GONE),
            Event::Released(decode(id), GONE),
        ]
    };
    bed.file_pair(1, LeaseState::ISSUED);
    let [on_file, held] = bed.both(1, 0, false, &whole);
    assert_eq!(on_file, both_sides(1));
    assert_eq!(on_file, held);

    // A file sees ends of individual sides, so it can exclude the already ended prefill.
    bed.file_pair(2, LeaseState::ISSUED);
    let done = Said::Completed(ended(2, Side::Prefill, P));
    let [on_file, held] = bed.both(2, 0, false, &[done, done, whole[0]]);
    let ended_once = Event::Completed(prefill(2), ended(2, Side::Prefill, P));
    assert_eq!(
        on_file,
        [ended_once.clone(), Event::Released(decode(2), GONE)]
    );
    let [prefill_again, decode_too] = both_sides(2);
    assert_eq!(
        held,
        [ended_once.clone(), ended_once, prefill_again, decode_too]
    );

    // Only issued or dispatched sides have a stage booking to end.
    bed.file_pair(3, LeaseState::Chosen);
    let [on_file, held] = bed.both(3, 0, true, &whole);
    assert_eq!(on_file, [Event::Released(prefill(3), GONE)]);
    assert_eq!(on_file, held);
}

/// A chosen decode's issue uses the dispatch frame time. Its dispatch word uses the
/// lease's own instant.
#[test]
fn a_chosen_decodes_dispatch_is_its_issue_under_the_pick_on_file() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::Chosen);
    let words = [
        Said::Dispatched(dispatch(Side::Decode, 1), bed.now),
        Said::Completed(ended(1, Side::Decode, D1)),
    ];
    let [on_file, held] = bed.both(1, 1, true, &words);
    let sent = Lease {
        booked: D1,
        ..decode_sent(1)
    };
    let issued = Lease {
        issued_micros: bed.frame_micros(),
        ..sent
    };
    let behind = [
        Event::Dispatched(sent, target(D1, 2), Side::Decode, SINCE),
        Event::Completed(sent, ended(1, Side::Decode, D1)),
    ];
    let under = |pick: Pick| Event::Issued(issued, Box::new(Decision::Pick(pick)));
    assert_eq!(on_file[0], under(picked_on_file()));
    assert_eq!(held[0], under(picked()));
    assert_eq!(on_file[1..], behind);
    assert_eq!(held[1..], behind);
    // A stage that books at the issue books the worker that serves, once.
    assert!(Books::left_by(&on_file).is_empty());

    // These are frame-only cases. Neither an unlisted target nor an absent side tells a stage.
    bed.file_pair(2, LeaseState::Chosen);
    bed.frame(2, Said::Dispatched(dispatch(Side::Decode, 3), bed.now));
    bed.frame(2, Said::Dispatched(dispatch(Side::Single, 0), bed.now));
    assert!(bed.told().is_empty());
}

/// A prefill word is lent a pick of no target, unless a release takes a chosen decode with it.
#[test]
fn a_pairs_lease_is_lent_as_it_stood_before_the_word() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::ISSUED);
    let sides = |id: u64| -> Sides {
        MemoryStore::sides(&bed.store, GATEWAY, LeaseId(id)).expect("a lease on file")
    };
    let lent = |found: Sides, said: Said| {
        let mut calls: Vec<Lent> = Vec::new();
        let chosen = found.decode.is_some_and(|side| side.state.is_chosen());
        found.with_held_pair(said, |held, said| {
            assert_eq!(*held.lease, prefill(found.record.lease.id.0));
            let own = HeldDecode {
                session: DECODE_KEY,
                tokens: DECODE_TOKENS,
                chars: found.record.lease.chars,
                bytes: found.record.lease.bytes,
                chosen,
            };
            assert_eq!(held.decode, own);
            let pick = held.decision.pick().expect("a pick");
            assert!(pick.targets.len() <= 1, "no pick but the first target");
            let first = pick.targets.first().and_then(|first| first.pair);
            let first = first.map(|pair| (pair.decode_id, pair.decode_verdict.on(pair.decode_id)));
            calls.push((said, held.index, *held.target, first));
        });
        calls
    };
    let paired = |decode: WorkerId, rank: u16| Target {
        pair: Some(Pair {
            decode_id: decode,
            decode_dp_rank: rank,
            ..Pair::default()
        }),
        ..target(P, 1)
    };
    let claimed = |on: WorkerId| Some((on, SessionVerdict::Claimed(on)));
    let of = |side| Said::Released(Some(side), GONE);
    let done = |side| Said::Completed(ended(1, side, D1));

    // The frame's index selects the dispatch target on either side.
    let issued = sides(1);
    let sent = Said::Dispatched(dispatch(Side::Prefill, 1), bed.now);
    assert_eq!(lent(issued, sent), [(sent, 1, paired(D1, 2), None)]);
    let sent = Said::Dispatched(dispatch(Side::Decode, 1), bed.now);
    assert_eq!(lent(issued, sent), [(sent, 1, paired(D1, 2), claimed(D0))]);
    for side in [Side::Prefill, Side::Decode] {
        let past = Said::Dispatched(dispatch(side, 3), bed.now);
        assert!(lent(issued, past).is_empty());
    }
    // A whole release with both sides live is lent once under the prefill index.
    let whole = Said::Released(None, GONE);
    assert_eq!(
        lent(issued, whole),
        [(whole, 0, paired(D0, 0), claimed(D0))]
    );
    for reason in REASONS {
        let whole = Said::Released(None, reason);
        assert_eq!(
            lent(issued, whole),
            [(whole, 0, paired(D0, 0), claimed(D0))]
        );
    }
    let last = u8::try_from(MAX_TARGETS - 1).expect("a decision's targets are few");
    for index in 1..=last {
        let mut other = issued;
        other.record.lease.target_index = index;
        let mut calls = Vec::new();
        other.with_held_pair(whole, |held, said| calls.push((said, held.index)));
        assert_eq!(calls, [(whole, index)]);
    }

    // After a move, completion retains the original claimed worker in the pick.
    // Release lends the actual destination without that claim.
    bed.frame(1, sent);
    let moved = sides(1);
    assert_eq!(
        lent(moved, done(Side::Decode)),
        [(done(Side::Decode), 1, paired(D1, 2), claimed(D0))]
    );
    let unclaimed = Some((D1, SessionVerdict::None));
    assert_eq!(
        lent(moved, of(Side::Decode)),
        [(of(Side::Decode), 1, paired(D1, 2), unclaimed)]
    );
    assert_eq!(lent(moved, whole), [(whole, 0, paired(D1, 2), unclaimed)]);
    // A non-claim verdict follows the worker the decode stands on.
    for verdict in [
        SessionVerdict::None,
        SessionVerdict::Pinned,
        SessionVerdict::Respill,
    ] {
        let stating = |found: Sides| Sides {
            decode: found.decode.map(|side| DecodeSide {
                session_verdict: verdict,
                ..side
            }),
            ..found
        };
        let (first, went) = (Some((D0, verdict)), Some((D1, verdict)));
        assert_eq!(
            lent(stating(issued), whole),
            [(whole, 0, paired(D0, 0), first)]
        );
        assert_eq!(
            lent(stating(moved), whole),
            [(whole, 0, paired(D1, 2), went)]
        );
        for end in [done(Side::Decode), of(Side::Decode)] {
            assert_eq!(lent(stating(moved), end), [(end, 1, paired(D1, 2), went)]);
        }
    }
    assert_eq!(
        lent(moved, done(Side::Prefill)),
        [(done(Side::Prefill), 0, paired(D1, 2), None)]
    );

    bed.frame(1, done(Side::Decode));
    let half = sides(1);
    for none in [done(Side::Decode), of(Side::Decode), done(Side::Single)] {
        assert!(lent(half, none).is_empty());
    }
    assert_eq!(
        lent(half, whole),
        [(of(Side::Prefill), 0, paired(D1, 2), None)]
    );
    // A chosen decode leaves with the prefill and yields only a prefill release,
    // with the first target.
    bed.file_pair(2, LeaseState::Chosen);
    assert_eq!(
        lent(sides(2), whole),
        [(of(Side::Prefill), 0, paired(D0, 0), claimed(D0))]
    );
    bed.file_pair(3, LeaseState::ISSUED);
    bed.frame(3, Said::Dispatched(dispatch(Side::Prefill, 0), bed.now));
    assert_eq!(
        lent(sides(3), whole),
        [(whole, 0, paired(D0, 0), claimed(D0))]
    );
    bed.frame(3, Said::Dispatched(dispatch(Side::Decode, 0), bed.now));
    assert_eq!(
        lent(sides(3), whole),
        [(whole, 0, paired(D0, 0), claimed(D0))]
    );

    // Frames omit text sizes, so the controller leaves chars and bytes unset. A stored record
    // lends its one set of sizes to both sides.
    let mut of_text = issued;
    (of_text.record.lease.chars, of_text.record.lease.bytes) = (400, 800);
    let mut sizes = Vec::new();
    of_text.with_held_pair(of(Side::Decode), |held, _| {
        sizes.push((held.decode.chars, held.decode.bytes));
    });
    assert_eq!(sizes, [(400, 800)]);

    let single = Sides {
        decode: None,
        ..issued
    };
    let mut calls = 0;
    single.with_held_pair(Said::Released(None, GONE), |_, _| calls += 1);
    assert_eq!(calls, 0);
}

/// The record owns the prefill flag and the decode side owns its own flag, as in the guard's pick.
#[test]
fn each_side_of_a_pair_on_file_is_told_by_its_own_word() {
    for untold in [[false, false], [true, false], [false, true], [true, true]] {
        let bed = Bed::new();
        bed.file_pair_under(1, LeaseState::ISSUED, untold);
        let filed = bed.store.sides(GATEWAY, LeaseId(1));
        let filed = filed.expect("the pair is on file");
        let decode_side = filed.decode.expect("a pair's decode side");
        assert_eq!([filed.record.untold, decode_side.untold], untold);
        let words = [
            Said::Dispatched(dispatch(Side::Prefill, 0), bed.now),
            Said::Dispatched(dispatch(Side::Decode, 0), bed.now),
            Said::Completed(ended(1, Side::Prefill, P)),
            Said::Completed(ended(1, Side::Decode, D0)),
        ];
        let [on_file, held] = bed.both_of(picked_under(untold), 1, 0, false, &words);
        let mut heard = Vec::new();
        if !untold[0] {
            let sent = Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE);
            heard.push(sent);
        }
        if !untold[1] {
            let sent = Event::Dispatched(decode(1), target(D0, 0), Side::Decode, SINCE);
            heard.push(sent);
        }
        heard.push(Event::Completed(prefill(1), ended(1, Side::Prefill, P)));
        heard.push(Event::Completed(decode(1), ended(1, Side::Decode, D0)));
        assert_eq!(on_file, heard, "{untold:?}");
        assert_eq!(on_file, held, "{untold:?}: as a guard's words");
    }
}

/// For issue, the lent pick carries the decode's flag independently of the prefill's.
#[test]
fn a_chosen_decode_the_rule_keeps_is_issued_to_no_stage_by_its_dispatch() {
    for untold in [[false, true], [true, true], [true, false]] {
        let bed = Bed::new();
        bed.file_pair_under(1, LeaseState::Chosen, untold);
        let words = [
            Said::Dispatched(dispatch(Side::Decode, 0), bed.now),
            Said::Completed(ended(1, Side::Decode, D0)),
        ];
        let [on_file, held] = bed.both_of(picked_under(untold), 1, 0, true, &words);
        let end = Event::Completed(decode(1), ended(1, Side::Decode, D0));
        if untold[1] {
            assert_eq!(on_file, [end], "{untold:?}");
            assert_eq!(on_file, held, "{untold:?}: as a guard's words");
        } else {
            assert_eq!(on_file.len(), 3, "{untold:?}");
            let Event::Issued(_, decision) = &on_file[0] else {
                panic!("{untold:?}: the issue comes first: {on_file:?}");
            };
            let pick = decision.pick().expect("the pick on file");
            assert_eq!([pick.untold(), pick.decode_untold()], untold);
            assert_eq!(on_file[1..], held[1..], "{untold:?}");
        }
    }
}

/// Keeping a side from the profile suppresses issue and dispatch. A live side
/// still gets its release.
#[test]
fn a_release_is_told_of_a_side_the_rule_keeps() {
    let whole = [Said::Released(None, GONE)];
    for untold in [[true, false], [false, true], [true, true]] {
        let bed = Bed::new();
        let pick = picked_under(untold);
        bed.file_pair_under(1, LeaseState::ISSUED, untold);
        let [on_file, held] = bed.both_of(pick, 1, 0, false, &whole);
        let both_sides = [
            Event::Released(prefill(1), GONE),
            Event::Released(decode(1), GONE),
        ];
        assert_eq!(on_file, both_sides, "{untold:?}");
        assert_eq!(on_file, held, "{untold:?}: as a guard's words");
        bed.file_pair_under(2, LeaseState::Chosen, untold);
        let [on_file, held] = bed.both_of(pick, 2, 0, true, &whole);
        assert_eq!(on_file, [Event::Released(prefill(2), GONE)], "{untold:?}");
        assert_eq!(on_file, held, "{untold:?}: as a guard's words");
    }
}

const ABANDONED: ReleaseReason = ReleaseReason::Abandoned;

fn again(lease: Lease, micros: u64, on_file: Pick) -> Event {
    let issued = Lease {
        issued_micros: micros,
        ..lease
    };
    Event::Issued(issued, Box::new(Decision::Pick(on_file)))
}

/// A late prefill dispatch uses its frame time and the stored pick to reissue both expired sides.
#[test]
fn a_pair_filed_again_is_told_each_sides_issue_again_ahead_of_its_prefills_dispatch() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::ISSUED);
    let decided = Decision::Pick(picked());
    bed.issue_told(&prefill(1), &decided);
    bed.issue_told(&decode(1), &decided);
    let late = bed.deadline_passes() + Duration::from_secs(30);
    for side in [Side::Prefill, Side::Decode] {
        bed.frame(1, Said::Dispatched(dispatch(side, 0), late));
    }
    bed.frame(1, Said::Completed(ended(1, Side::Prefill, P)));
    bed.frame(1, Said::Completed(ended(1, Side::Decode, D0)));
    let told = bed.told();
    let at = bed.store.micros(late);
    assert_ne!(at, ISSUED_MICROS);
    assert_eq!(
        told,
        [
            Event::Issued(prefill(1), Box::new(decided)),
            Event::Issued(decode(1), Box::new(decided)),
            Event::Released(prefill(1), ABANDONED),
            Event::Released(decode(1), ABANDONED),
            again(prefill(1), at, picked_on_file()),
            again(decode(1), at, picked_on_file()),
            Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
            Event::Dispatched(decode(1), target(D0, 0), Side::Decode, SINCE),
            Event::Completed(prefill(1), ended(1, Side::Prefill, P)),
            Event::Completed(decode(1), ended(1, Side::Decode, D0)),
        ]
    );
    assert!(Books::left_by(&told).is_empty(), "the books balance");
}

/// A chosen decode remains unheard when its prefill is reissued. Its own dispatch issues it.
#[test]
fn a_pair_filed_again_keeps_its_decode_chosen_and_that_sides_dispatch_is_its_issue() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::Chosen);
    let decided = Decision::Pick(picked());
    bed.issue_told(&prefill(1), &decided);
    let late = bed.deadline_passes() + Duration::from_secs(30);
    bed.frame(1, Said::Dispatched(dispatch(Side::Prefill, 0), late));
    bed.frame(1, Said::Dispatched(dispatch(Side::Decode, 1), late));
    let told = bed.told();
    let at = bed.store.micros(late);
    let sent = Lease {
        booked: D1,
        ..decode_sent(1)
    };
    assert_eq!(
        told,
        [
            Event::Issued(prefill(1), Box::new(decided)),
            Event::Released(prefill(1), ABANDONED),
            again(prefill(1), at, picked_on_file()),
            Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
            again(sent, at, picked_on_file()),
            Event::Dispatched(sent, target(D1, 2), Side::Decode, SINCE),
        ]
    );
}

/// The decode's late frame dates its reissue. The already completed prefill stays ended.
#[test]
fn a_decode_filed_again_behind_its_prefills_end_is_told_its_issue_again_ahead_of_its_dispatch() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::ISSUED);
    let decided = Decision::Pick(picked());
    bed.issue_told(&prefill(1), &decided);
    bed.issue_told(&decode(1), &decided);
    bed.frame(1, Said::Dispatched(dispatch(Side::Prefill, 0), bed.now));
    bed.frame(1, Said::Completed(ended(1, Side::Prefill, P)));
    // The first sweep starts the decode's own deadline. The second expires it.
    let first = bed.deadline_passes();
    let second = first + DISPATCH_TTL;
    MemoryStore::expire(&bed.store, second);
    let late = second + Duration::from_secs(30);
    bed.frame(1, Said::Dispatched(dispatch(Side::Decode, 0), late));
    bed.frame(1, Said::Completed(ended(1, Side::Decode, D0)));
    let told = bed.told();
    let at = bed.store.micros(late);
    assert_ne!(at, ISSUED_MICROS);
    assert_eq!(
        told,
        [
            Event::Issued(prefill(1), Box::new(decided)),
            Event::Issued(decode(1), Box::new(decided)),
            Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
            Event::Completed(prefill(1), ended(1, Side::Prefill, P)),
            Event::Released(decode(1), ABANDONED),
            again(decode(1), at, picked_on_file()),
            Event::Dispatched(decode(1), target(D0, 0), Side::Decode, SINCE),
            Event::Completed(decode(1), ended(1, Side::Decode, D0)),
        ]
    );
    assert!(Books::left_by(&told).is_empty(), "the books balance");
}

/// A move clears the first target's pair, preserves its prefill and leaves the second decode
/// without the old verdict.
fn picked_on_file_moved() -> Pick {
    let own = picked_on_file();
    let mut targets = Targets::new();
    for (at, target) in own.targets.iter().enumerate() {
        let pair = target.pair.filter(|_| at != 0);
        targets.push(Target { pair, ..*target });
    }
    Pick { targets, ..own }
}

/// The reissue pick keeps the prefill at its own index, so a stage that books by lease index
/// still books that worker.
#[test]
fn a_prefill_filed_again_beside_a_decode_that_moved_is_told_under_its_own_target() {
    let bed = Bed::new();
    bed.file_pair(1, LeaseState::ISSUED);
    let decided = Decision::Pick(picked());
    bed.issue_told(&prefill(1), &decided);
    bed.issue_told(&decode(1), &decided);
    bed.frame(1, Said::Dispatched(dispatch(Side::Decode, 1), bed.now));
    bed.frame(1, Said::Completed(ended(1, Side::Decode, D1)));
    let late = bed.deadline_passes() + Duration::from_secs(30);
    bed.frame(1, Said::Dispatched(dispatch(Side::Prefill, 0), late));
    bed.frame(1, Said::Completed(ended(1, Side::Prefill, P)));
    let told = bed.told();
    let at = bed.store.micros(late);
    let moved = Lease {
        booked: D1,
        ..decode_sent(1)
    };
    let on_file = picked_on_file_moved();
    let own = on_file.targets.as_slice()[0];
    assert_eq!((own.id, own.dp_rank, own.pair), (P, 1, None));
    assert_eq!(
        told,
        [
            Event::Issued(prefill(1), Box::new(decided)),
            Event::Issued(decode(1), Box::new(decided)),
            Event::Dispatched(decode_sent(1), target(D1, 2), Side::Decode, SINCE),
            Event::Completed(moved, ended(1, Side::Decode, D1)),
            Event::Released(prefill(1), ABANDONED),
            again(prefill(1), at, on_file),
            Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
            Event::Completed(prefill(1), ended(1, Side::Prefill, P)),
        ]
    );
    assert!(Books::left_by(&told).is_empty(), "the books balance");
}

/// A decode side that keeps fewer targets is told again under its own targets alone: the lent pick
/// names no further target of the record. A bound plugin is handed that pick whole.
#[test]
fn a_decode_that_keeps_fewer_targets_is_told_again_under_its_own_alone() {
    let bed = Bed::new();
    let mut first = Targets::new();
    first.push(picked().targets.as_slice()[0]);
    bed.file_pair_over(1, LeaseState::ISSUED, [false; 2], &first);
    bed.frame(1, Said::Dispatched(dispatch(Side::Prefill, 0), bed.now));
    bed.frame(1, Said::Completed(ended(1, Side::Prefill, P)));
    let second = bed.deadline_passes() + DISPATCH_TTL;
    MemoryStore::expire(&bed.store, second);
    let late = second + Duration::from_secs(30);
    bed.frame(1, Said::Dispatched(dispatch(Side::Decode, 0), late));
    let on_file = picked_on_file();
    let mut own = Targets::new();
    own.push(on_file.targets.as_slice()[0]);
    let own = Pick {
        targets: own,
        ..on_file
    };
    assert_eq!(
        bed.told(),
        [
            Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
            Event::Completed(prefill(1), ended(1, Side::Prefill, P)),
            Event::Released(decode(1), ABANDONED),
            again(decode(1), bed.store.micros(late), own),
            Event::Dispatched(decode(1), target(D0, 0), Side::Decode, SINCE),
        ]
    );
}

/// Only prefill is reissued while decode is in flight, even when decode moved to another target.
#[test]
fn a_prefill_taken_up_again_beside_its_decode_in_flight_is_told_its_issue_again_alone() {
    let moved = Lease {
        booked: D1,
        ..decode_sent(1)
    };
    let on_second = picked_on_file_moved();
    let flights = [
        (0, decode(1), target(D0, 0), decode(1), D0, picked_on_file()),
        (1, decode_sent(1), target(D1, 2), moved, D1, on_second),
    ];
    for (index, sent, went_to, ends, served, on_file) in flights {
        let bed = Bed::new();
        bed.file_pair(1, LeaseState::ISSUED);
        let decided = Decision::Pick(picked());
        bed.issue_told(&prefill(1), &decided);
        bed.issue_told(&decode(1), &decided);
        bed.frame(1, Said::Dispatched(dispatch(Side::Decode, index), bed.now));
        let late = bed.deadline_passes() + Duration::from_secs(30);
        bed.frame(1, Said::Dispatched(dispatch(Side::Prefill, 0), late));
        bed.frame(1, Said::Completed(ended(1, Side::Prefill, P)));
        bed.frame(1, Said::Completed(ended(1, Side::Decode, served)));
        let told = bed.told();
        let at = bed.store.micros(late);
        assert_ne!(at, ISSUED_MICROS);
        assert_eq!(
            told,
            [
                Event::Issued(prefill(1), Box::new(decided)),
                Event::Issued(decode(1), Box::new(decided)),
                Event::Dispatched(sent, went_to, Side::Decode, SINCE),
                Event::Released(prefill(1), ABANDONED),
                again(prefill(1), at, on_file),
                Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
                Event::Completed(prefill(1), ended(1, Side::Prefill, P)),
                Event::Completed(ends, ended(1, Side::Decode, served)),
            ],
            "the decode in flight on target {index}"
        );
        assert!(Books::left_by(&told).is_empty(), "the books balance");
    }
}

/// The reissue pick keeps both side flags, so a kept side remains silent at issue and dispatch.
#[test]
fn a_pair_filed_again_tells_no_issue_of_a_side_the_rule_keeps() {
    for untold in [[true, false], [false, true], [true, true]] {
        let bed = Bed::new();
        bed.file_pair_under(1, LeaseState::ISSUED, untold);
        let late = bed.deadline_passes() + Duration::from_secs(30);
        let released = [prefill(1), decode(1)].map(|side| Event::Released(side, ABANDONED));
        assert_eq!(bed.told(), released, "{untold:?}");
        for side in [Side::Prefill, Side::Decode] {
            bed.frame(1, Said::Dispatched(dispatch(side, 0), late));
        }
        let (at, on_file) = (bed.store.micros(late), picked_on_file_under(untold));
        let sent = [
            Event::Dispatched(prefill(1), target(P, 1), Side::Prefill, SINCE),
            Event::Dispatched(decode(1), target(D0, 0), Side::Decode, SINCE),
        ];
        let issues = [prefill(1), decode(1)].map(|side| again(side, at, on_file));
        let hears = |words: [Event; 2]| {
            let own = words.into_iter().zip(untold);
            own.filter(|(_, untold)| !untold).map(|(word, _)| word)
        };
        let heard: Vec<Event> = hears(issues).chain(hears(sent)).collect();
        assert_eq!(bed.told(), heard, "{untold:?}");
    }
}
