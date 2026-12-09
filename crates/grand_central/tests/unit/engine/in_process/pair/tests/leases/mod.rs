//! The words of a pair's two sides, each under its own lease: a side's
//! issue, dispatch, end and release, what a guard and a placement say of
//! them, the entries that issue no lease, a stage that panics at an issue,
//! what the stages of a later document hear, and what a count of sends
//! takes of a side's dispatch.

use super::*;

mod call_sizes;
mod kept_leases;
mod later_document;
mod panicking_stage;
mod send_counts;
mod without_a_lease;

#[test]
fn a_pairs_issue_tells_each_side_once_under_its_own_lease() {
    let pair = decided(1);
    let facts = keyed();
    let issued = issue(
        pair.spec.engine(),
        &facts,
        &pair.decision,
        LeaseId(9),
        false,
    );
    let (lease, session) = issued.expect("a pair's lease");
    assert_eq!(
        (lease.id, lease.side, lease.booked, lease.target_index),
        (LeaseId(9), Side::Prefill, WorkerId(1), 0)
    );
    assert_eq!(
        (lease.generation, lease.tokens, lease.issued_micros),
        (3, 40, 7_000)
    );
    assert_eq!(lease.session, facts.session());
    assert_ne!(session, lease.session, "each side keeps its own session");
    assert_eq!(
        pair.words(),
        [
            ("issued", Side::Prefill, 1, 0, lease.session, 7_000, 1),
            ("issued", Side::Decode, 101, 0, session, 7_000, 1),
        ]
    );
}

#[test]
fn a_decode_sent_later_is_not_told_with_its_prefill() {
    let pair = decided(1);
    let issued = issue(
        pair.spec.engine(),
        &keyed(),
        &pair.decision,
        LeaseId(9),
        true,
    );
    let (lease, _) = issued.expect("a pair's lease");
    assert_eq!(
        pair.words(),
        [("issued", Side::Prefill, 1, 0, lease.session, 7_000, 1)]
    );
}

#[test]
fn a_decision_that_picks_no_pair_issues_nothing() {
    let pair = decided(1);
    let none = shed(ShedReason::NoEndpoints, WIRES, 0, 3);
    assert!(issue(pair.spec.engine(), &facts(), &none, LeaseId(1), false).is_none());
    assert!(pair.words().is_empty());
}

/// A placement says a pair's words as a guard driven by hand says
/// them, each side's under its own lease and the index of the target
/// taken. It writes into each end the worker that served, from that
/// target, whatever its host wrote there. Its two workers are the
/// lists' own objects at the target's places. An encode side's send
/// and end say nothing. A pair told such an end behind its two sends
/// still owes both sides. A pair whose host said those two alone and
/// let go is released whole, as a guard dropped unsent.
#[test]
fn a_placement_says_a_pairs_words_and_names_the_workers_that_served() {
    let host: &'static Host = Box::leak(Box::new(Host::of(1, 2)));
    let classes = every(1, 2);
    let asks = host.asks(&classes, false);
    let whole = || {
        let now = Instant::now();
        let answer = host.engine.decide_under(GatewayId::LOCAL, &asks, now);
        let (decided, later) = answer
            .expect("an answer")
            .whole()
            .expect("a whole decision");
        let taken = target_at(&decided.decision, 1);
        (decided, later, now, taken, taken.pair.expect("a pair"))
    };
    // What the stages heard since the last call: each word with its
    // side and its lease's index, and the worker each completion names.
    let words = || {
        let heard = std::mem::take(&mut *host.heard.lock());
        let told: Vec<_> = heard.iter().map(|word| (word.0, word.1, word.3)).collect();
        let ended = heard.iter().filter(|word| word.0 == "completed");
        let served: Vec<_> = ended.map(|word| (word.1, WorkerId(word.6))).collect();
        (told, served)
    };

    let (decided, later, now, taken, pair) = whole();
    let profile = decided.decision.pick().expect("a pick").trace.profile;
    assert_ne!(profile, 0, "the document's second profile picked");
    let prefill = &host.prefills[taken.position as usize];
    let decode = &host.decodes[pair.decode_position as usize];
    let placement = crate::tracking::Placement::taken(
        host.engine.loaded(),
        &decided,
        later,
        now,
        1,
        Arc::clone(prefill),
        Some(Arc::clone(decode)),
        |_| Default::default(),
        |_| (),
    );
    let mut placement = placement.expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, prefill));
    assert!(Arc::ptr_eq(
        placement.decode.as_ref().expect("a decode"),
        decode
    ));
    let ids = (placement.id(), placement.decode_id());
    assert_eq!(ids, (taken.id, Some(pair.decode_id)));
    assert_eq!(placement.profile, "prefill");
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Encode, outcome(Side::Encode, WorkerId(77)));
    // Its host names no worker and another side in each outcome.
    placement.ended(Side::Prefill, outcome(Side::Single, WorkerId(0)));
    assert!(placement.owes_events(), "the decode side has not ended");
    placement.ended(Side::Decode, outcome(Side::Single, WorkerId(0)));
    assert!(!placement.owes_events());
    drop(placement);
    let (decided, later, now, _, _) = whole();
    let unsent = crate::tracking::Placement::taken(
        host.engine.loaded(),
        &decided,
        later,
        now,
        1,
        Arc::clone(prefill),
        Some(Arc::clone(decode)),
        |_| Default::default(),
        |_| (),
    );
    let mut unsent = unsent.expect("a placement");
    unsent.sent(Side::Encode);
    unsent.ended(Side::Encode, outcome(Side::Encode, WorkerId(77)));
    drop(unsent);
    let (through_placements, served) = words();
    let named = [(Side::Prefill, taken.id), (Side::Decode, pair.decode_id)];
    assert_eq!(served, named);

    let (decided, later, now, _, _) = whole();
    let mut guard = DecisionGuard::holding(&host.engine, GatewayId::LOCAL, decided, later, now);
    let taken = guard.take(1).expect("a target");
    let decode = taken.pair.expect("a pair").decode_id;
    guard.dispatched(now);
    guard.dispatched_decode(now);
    guard.completed(&outcome(Side::Prefill, taken.id), now);
    guard.completed(&outcome(Side::Decode, decode), now);
    drop(guard);
    let (decided, later, now, _, _) = whole();
    let mut guard = DecisionGuard::holding(&host.engine, GatewayId::LOCAL, decided, later, now);
    assert!(guard.take(1).is_some());
    drop(guard);
    assert_eq!(through_placements, words().0);
    let told: Vec<_> = through_placements.iter().map(|word| word.0).collect();
    // Each word is told of both sides: the pair sent and ended, then
    // the pair let go.
    let sent_and_ended = ["issued", "dispatched", "completed"].map(|word| [word; 2]);
    let let_go = ["issued", "released"].map(|word| [word; 2]);
    assert_eq!(told, [sent_and_ended.concat(), let_go.concat()].concat());
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 0));
}

fn completed(side: Side, served: u64) -> Said {
    Said::Completed(outcome(side, WorkerId(served)))
}

/// A pick of one prefill (worker 1) with two decodes (workers 101 and
/// 102): the first target and an alternate, as the pair entry orders
/// them.
fn two_decodes() -> Decision {
    let mut targets = Targets::new();
    for (at, decode) in [(0, 101), (1, 102)] {
        targets.push(Target {
            position: 0,
            id: WorkerId(1),
            dp_rank: 0,
            pair: Some(Pair {
                decode_position: at,
                decode_id: WorkerId(decode),
                ..Pair::default()
            }),
        });
    }
    Decision::Pick(Pick {
        targets,
        ..Pick::default()
    })
}

/// One word of a held pair told to the stages, the clock reading 9,900
/// and every worker still listed.
fn tell(engine: &Engine, held: &HeldDecision<'_>, word: Said) {
    lease_events::pair(&lease_events::of_host(engine, engine), held, word, |_| {
        9_900
    });
}

/// Each word of a pair, both sides issued with the prefill, the host
/// taking the alternate decode. A side's dispatch names the worker it
/// booked at its issue and the worker it goes to, and its end names
/// the worker it went to.
#[test]
fn each_word_of_a_pair_is_told_under_its_sides_lease() {
    let pair = decided(1);
    let engine = pair.spec.engine();
    let decision = two_decodes();
    let issued = issue(engine, &keyed(), &decision, LeaseId(9), false);
    let (lease, session) = issued.expect("a pair's lease");
    pair.words();
    let own = lease.session;
    let taken = target_at(&decision, 1);
    let held = HeldDecision {
        decision: &decision,
        lease: &lease,
        index: 1,
        target: &taken,
        decode: HeldDecode {
            session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    tell(engine, &held, dispatched(Side::Prefill, 1));
    tell(engine, &held, dispatched(Side::Decode, 1));
    assert_eq!(
        pair.words(),
        [
            ("dispatched", Side::Prefill, 1, 1, own, 7_000, 1),
            ("dispatched", Side::Decode, 101, 1, session, 7_000, 102),
        ]
    );
    tell(engine, &held, completed(Side::Prefill, 1));
    tell(engine, &held, completed(Side::Decode, 102));
    assert_eq!(
        pair.words(),
        [
            ("completed", Side::Prefill, 1, 0, own, 7_000, 1),
            ("completed", Side::Decode, 102, 1, session, 7_000, 102),
        ]
    );
    // A side a pair's lease does not hold is told to nobody.
    tell(engine, &held, completed(Side::Encode, 1));
    tell(engine, &held, dispatched(Side::Single, 0));
    assert!(pair.words().is_empty());
}

/// Each side's lease states its own side's session verdict. The
/// prefill's is the pick's. The decode's is the one the pair of the
/// pick's first target keeps, whatever the prefill's is, and a claim
/// names that pair's decode.
#[test]
fn each_side_of_a_pair_states_its_own_session_verdict() {
    let pair = decided(1);
    let engine = pair.spec.engine();
    let stated = |decode_verdict| {
        let mut targets = Targets::new();
        targets.push(Target {
            id: WorkerId(1),
            pair: Some(Pair {
                decode_id: WorkerId(101),
                decode_verdict,
                ..Pair::default()
            }),
            ..Target::default()
        });
        let decision = Decision::Pick(Pick {
            targets,
            session_verdict: SessionVerdict::Pinned,
            ..Pick::default()
        });
        let issued = issue(engine, &keyed(), &decision, LeaseId(9), true);
        let (prefill, _) = issued.expect("a pair's lease");
        let decode = issue_decode(engine, engine, &keyed(), &decision, &prefill, 9_900);
        let decode = decode.expect("the decode side's lease");
        (prefill.session_verdict, decode.session_verdict)
    };
    let claimed = SessionVerdict::Claimed(WorkerId(101));
    for (kept, whole) in [
        (DecodeVerdict::NONE, SessionVerdict::None),
        (DecodeVerdict::PINNED, SessionVerdict::Pinned),
        (DecodeVerdict::RESPILL, SessionVerdict::Respill),
        (DecodeVerdict::CLAIMED, claimed),
    ] {
        assert_eq!(stated(kept), (SessionVerdict::Pinned, whole));
    }
}

#[test]
fn a_release_ends_the_side_it_names_and_with_none_both() {
    let pair = decided(1);
    let engine = pair.spec.engine();
    let issued = issue(engine, &keyed(), &pair.decision, LeaseId(9), false);
    let (lease, session) = issued.expect("a pair's lease");
    pair.words();
    let own = lease.session;
    let taken = target_at(&pair.decision, 0);
    let held = HeldDecision {
        decision: &pair.decision,
        lease: &lease,
        index: 0,
        target: &taken,
        decode: HeldDecode {
            session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    let prefill = ("released", Side::Prefill, 1, 0, own, 7_000, 0);
    let decode = ("released", Side::Decode, 101, 0, session, 7_000, 0);
    let gone = ReleaseReason::ClientGone;
    tell(
        engine,
        &held,
        Said::Released(None, ReleaseReason::CommitFailed),
    );
    assert_eq!(pair.words(), [prefill, decode]);
    tell(engine, &held, Said::Released(Some(Side::Decode), gone));
    assert_eq!(pair.words(), [decode]);
    tell(engine, &held, Said::Released(Some(Side::Prefill), gone));
    assert_eq!(pair.words(), [prefill]);
}

/// A decode that stood chosen goes out as its pick's with no call. Its
/// dispatch is its issue too: the stages hear the issue first, dated at
/// the dispatch, and both words name the decode it goes to.
#[test]
fn a_chosen_decode_sent_with_no_call_is_told_issued_at_its_dispatch() {
    let pair = decided(1);
    let engine = pair.spec.engine();
    let decision = two_decodes();
    let issued = issue(engine, &keyed(), &decision, LeaseId(9), true);
    let (lease, session) = issued.expect("a pair's lease");
    pair.words();
    let taken = target_at(&decision, 1);
    let held = HeldDecision {
        decision: &decision,
        lease: &lease,
        index: 1,
        target: &taken,
        decode: HeldDecode {
            session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    tell(engine, &held, dispatched(Side::Decode, 1));
    assert_eq!(
        pair.words(),
        [
            ("issued", Side::Decode, 102, 1, session, 9_900, 1),
            ("dispatched", Side::Decode, 102, 1, session, 7_000, 102),
        ]
    );
}

/// A decode that stands chosen was issued to no stage, so its end with
/// its prefill tells the prefill's alone.
#[test]
fn a_decode_that_stands_chosen_ends_with_its_prefill_and_is_told_to_nobody() {
    let pair = decided(1);
    let engine = pair.spec.engine();
    let issued = issue(engine, &keyed(), &pair.decision, LeaseId(9), true);
    let (lease, session) = issued.expect("a pair's lease");
    pair.words();
    let own = lease.session;
    let taken = target_at(&pair.decision, 0);
    let held = HeldDecision {
        decision: &pair.decision,
        lease: &lease,
        index: 0,
        target: &taken,
        decode: HeldDecode {
            session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    tell(
        engine,
        &held,
        Said::Released(None, ReleaseReason::Abandoned),
    );
    tell(
        engine,
        &held,
        Said::Released(Some(Side::Decode), ReleaseReason::Abandoned),
    );
    tell(engine, &held, completed(Side::Decode, 101));
    assert_eq!(
        pair.words(),
        [("released", Side::Prefill, 1, 0, own, 7_000, 0)]
    );
}

/// The engine decides a pair whole for the guard that asks. A pick is
/// issued with both sides told, and each side's dispatch and end reach
/// the stages from what the guard lends. A request held to a wire no
/// worker of the lists is dialed on is declined under the wires' name.
#[test]
fn the_engine_decides_a_pair_whole_and_hears_each_sides_words_from_its_guard() {
    let host = Host::of(1, 1);
    let classes = every(1, 1);
    let (asks, now) = (host.asks(&classes, false), Instant::now());
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    let first = target_at(guard.decision(), 0);
    let decode = first.pair.expect("a pair").decode_id;
    let at = guard.lease().expect("a lease").lease.issued_micros;
    guard.dispatched(now);
    guard.dispatched_decode(now);
    guard.completed(&outcome(Side::Prefill, first.id), now);
    guard.completed(&outcome(Side::Decode, decode), now);
    drop(guard);
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Prefill, first.id, at),
            ("issued", Side::Decode, decode, at),
            ("dispatched", Side::Prefill, first.id, at),
            ("dispatched", Side::Decode, decode, at),
            ("completed", Side::Prefill, first.id, at),
            ("completed", Side::Decode, decode, at),
        ]
    );
    let mut undialed = host.asks(&classes, false);
    undialed.0.constraints.wire_modes = WireModes::ZMQ;
    let decided = host.engine.decide_under(GatewayId::LOCAL, &undialed, now);
    match decided
        .expect("an answer")
        .whole()
        .expect("a whole decision")
        .0
        .decision
    {
        Decision::Shed(shed) => assert_eq!(
            (shed.reason, shed.emptied_by),
            (ShedReason::PolicyDeclined, WIRES)
        ),
        other => panic!("not shed: {other:?}"),
    }
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 0));
}

/// [`Hears`] as a stage that takes one kind of word alone, the kind it
/// names.
#[derive(Debug)]
struct HearsOnly(Hears, EventKind);

impl Lifecycle for HearsOnly {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        self.0.on_decision_issued(lease, decision);
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since: u32) {
        self.0.on_dispatched(lease, target, side, since);
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        self.0.on_completed(lease, outcome);
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.0.on_released(lease, reason);
    }

    fn hears(&self) -> EventSet {
        EventSet::of([self.1])
    }
}

impl Picker for HearsOnly {
    fn name(&self) -> &'static str {
        "hears-only"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        rows: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.0.pick(facts, rows, kept, scores, band, out);
    }
}

/// [`hearing`] with a decode side whose stage takes the words of `kind`
/// alone.
fn hearing_only(kind: EventKind) -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("hears-only", move || {
            Box::new(HearsOnly(Hears(Arc::clone(&kept)), kind))
        })
        .expect("a free picker name");
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    document.generation = 3;
    let decode = document.profiles.get_mut("decode");
    decode.expect("the decode profile").pick = "hears-only".into();
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    (spec.expect("a valid document"), heard)
}

/// A pair's word reaches the stages wherever the document hears any
/// word of a lease, whatever the kind of the word its guard says. A decode that
/// stood chosen is issued by its dispatch, so a stage that takes the
/// issue alone hears it at a word of another kind. One pair is sent and
/// ended side by side, its decode with no call, and one is given up
/// unsent: a document whose one stage takes one kind of word hears that
/// kind of each side that says it and no other.
#[test]
fn a_pairs_word_is_told_wherever_the_document_hears_a_word_of_a_lease() {
    let told_of = |kind: EventKind| {
        let host = Host::under(hearing_only(kind), 1, 1);
        for word in [
            EventKind::Issued,
            EventKind::Dispatched,
            EventKind::Completed,
            EventKind::Released,
        ] {
            let takes = host.engine.in_force().takes(word);
            assert_eq!(takes, EventSet::of([kind]).contains(word));
        }
        let classes = every(1, 1);
        let (asks, now) = (host.asks(&classes, true), Instant::now());
        let decided = || {
            DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
                .expect("a decision")
        };
        let mut sent = decided();
        assert!(sent.decode_chosen(), "the decode waits for its send");
        let first = target_at(sent.decision(), 0);
        let decode = first.pair.expect("a pair").decode_id;
        sent.dispatched(now);
        sent.dispatched_decode(now);
        sent.completed(&outcome(Side::Prefill, first.id), now);
        sent.completed(&outcome(Side::Decode, decode), now);
        drop(sent);
        drop(decided());
        assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 0));
        let words = host.words().into_iter();
        words
            .map(|(word, side, ..)| (word, side))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        told_of(EventKind::Issued),
        [
            ("issued", Side::Prefill),
            ("issued", Side::Decode),
            ("issued", Side::Prefill),
        ]
    );
    assert_eq!(
        told_of(EventKind::Dispatched),
        [("dispatched", Side::Prefill), ("dispatched", Side::Decode)]
    );
    assert_eq!(
        told_of(EventKind::Completed),
        [("completed", Side::Prefill), ("completed", Side::Decode)]
    );
    assert_eq!(told_of(EventKind::Released), [("released", Side::Prefill)]);
}

/// The word of a hearer of a lease's words for whether a stage of its
/// own takes a lease's end ([`Issuing::takes_completed`]), which the rule
/// of a pair's words asks ahead of an end's word. The engine says yes
/// under a document whose one stage takes a completion, and so does the
/// engine whole as a controller names it for a lease of the document's
/// own generation. Each says no under a document whose stage takes
/// another kind of word. Under one that hears no word of a lease the
/// engine says no, and so does what it kept of an earlier generation.
#[test]
fn an_engine_says_whether_a_stage_of_its_own_takes_an_end() {
    use crate::engine::framework::Issuing;
    let kinds = [
        EventKind::Issued,
        EventKind::Dispatched,
        EventKind::Completed,
        EventKind::Released,
    ];
    for kind in kinds {
        let host = Host::under(hearing_only(kind), 1, 1);
        let document = host.engine.in_force();
        let takes = Issuing::takes_completed(document.spec.engine());
        assert_eq!(takes, kind == EventKind::Completed, "{kind:?}");
        // The engine whole, as a controller names it: every profile
        // stood, so the list's answer is the walk's.
        #[cfg(feature = "controller")]
        {
            let whole = Issuing::takes_completed(document.spec.engine().stands());
            assert_eq!(
                whole,
                kind == EventKind::Completed,
                "{kind:?}: the engine whole"
            );
        }
    }
    let mut plain =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    plain.generation = 3;
    let digest = plain.digest().expect("a digest");
    let plain = AppliedSpec::validate_digested(&plain, digest, &StageRegistry::builtin(), &[]);
    let host = Host::under((plain.expect("a valid document"), Arc::default()), 1, 1);
    let document = host.engine.in_force();
    assert!(!Issuing::takes_completed(document.spec.engine()));
    assert!(!Issuing::takes_completed(document.stood_at(1)));
}

/// A pair's decision alone ([`decide`]) is the decision its leasing form
/// makes ([`decided`]): of two engines made alike, the one asked for the
/// decision alone names, call by call, the pair the other issues a lease
/// for, and behind a held target the decode the other issues. It takes
/// no lease id and tells no stage. A request held to a wire no worker
/// of the lists is dialed on is declined under the wires' name by the
/// decision alone, and the leasing form answers that decline with no
/// lease, takes no id for it and tells no stage.
#[test]
fn a_pairs_decision_alone_is_its_leasing_forms_and_takes_no_id_and_tells_no_stage() {
    let (alone, leasing) = (Host::of(2, 2), Host::of(2, 2));
    let classes = every(2, 2);
    let now = Instant::now();
    for _ in 0..4 {
        let mut asked = alone.asks(&classes, false);
        let mut leased = leasing.asks(&classes, false);
        let decision = decide(
            alone.engine.loaded(),
            &asked.1,
            &mut asked.0,
            None,
            None,
            now,
            |_| None,
            |_| true,
            SessionCountedUnder::default,
            None,
        );
        let mut outcome = unanswered();
        super::super::decided(
            leasing.engine.loaded(),
            &leased.1,
            &mut leased.0,
            None,
            now,
            |_| None,
            overlap::no_list,
            |_| true,
            SessionCountedUnder::default,
            &|_| None,
            false,
            None,
            &mut outcome,
        );
        assert!(outcome.lease.is_some(), "the leasing form issues its pick");
        assert_eq!(alone.picked(&decision), leasing.picked(&outcome.decision));
    }
    // A pair whose decode is sent later, and that decode decided again
    // behind the target each engine's first pick names.
    let mut asked = alone.asks(&classes, true);
    let mut leased = leasing.asks(&classes, true);
    let first = decide(
        alone.engine.loaded(),
        &asked.1,
        &mut asked.0,
        None,
        None,
        now,
        |_| None,
        |_| true,
        SessionCountedUnder::default,
        None,
    );
    let mut outcome = unanswered();
    super::super::decided(
        leasing.engine.loaded(),
        &leased.1,
        &mut leased.0,
        None,
        now,
        |_| None,
        overlap::no_list,
        |_| true,
        SessionCountedUnder::default,
        &|_| None,
        false,
        None,
        &mut outcome,
    );
    assert_eq!(alone.picked(&first), leasing.picked(&outcome.decision));
    let (ours, theirs) = (target_at(&first, 0), target_at(&outcome.decision, 0));
    let lease = outcome.lease.expect("the pair's lease").lease;
    let held = HeldDecision {
        decision: &outcome.decision,
        lease: &lease,
        index: 0,
        target: &theirs,
        decode: HeldDecode {
            session: outcome.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    let call = now + Duration::from_millis(1);
    let again = decide(
        alone.engine.loaded(),
        &asked.1,
        &mut asked.0,
        Some(&ours),
        None,
        call,
        |_| None,
        |_| true,
        SessionCountedUnder::default,
        None,
    );
    let issued = decided_again(
        leasing.engine.loaded(),
        &leased.1,
        &mut leased.0,
        (&held, &held),
        None,
        call,
        |_| None,
        overlap::no_list,
        |_| true,
        SessionCountedUnder::default,
        &|_| None,
        false,
    );
    assert!(issued.lease.is_some(), "the leasing form issues the decode");
    assert_eq!(alone.picked(&again), leasing.picked(&issued.decision));
    assert_eq!(alone.picked(&again).0, alone.picked(&first).0);
    // A request held to a wire no worker of the lists is dialed on.
    let mut undialed = alone.asks(&classes, false);
    undialed.0.constraints.wire_modes = WireModes::ZMQ;
    match decide(
        alone.engine.loaded(),
        &undialed.1,
        &mut undialed.0,
        None,
        None,
        now,
        |_| None,
        |_| true,
        SessionCountedUnder::default,
        None,
    ) {
        Decision::Shed(shed) => assert_eq!(
            (shed.reason, shed.emptied_by),
            (ShedReason::PolicyDeclined, WIRES)
        ),
        other => panic!("not shed: {other:?}"),
    }
    // The leasing form answers that request the same decline, first and
    // behind the held decision, with no lease and no session.
    let mut refused = leasing.asks(&classes, true);
    refused.0.constraints.wire_modes = WireModes::ZMQ;
    for behind in [None, Some((&held, &held))] {
        let own = leasing.engine.loaded();
        let (lists, request) = (&refused.1, &mut refused.0);
        let declined = match behind {
            None => {
                let mut outcome = unanswered();
                super::super::decided(
                    own,
                    lists,
                    request,
                    None,
                    call,
                    |_| None,
                    overlap::no_list,
                    |_| true,
                    SessionCountedUnder::default,
                    &|_| None,
                    false,
                    None,
                    &mut outcome,
                );
                outcome
            }
            Some(held) => decided_again(
                own,
                lists,
                request,
                held,
                None,
                call,
                |_| None,
                overlap::no_list,
                |_| true,
                SessionCountedUnder::default,
                &|_| None,
                false,
            ),
        };
        assert!(matches!(&declined.decision, Decision::Shed(shed) if shed.emptied_by == WIRES));
        assert!(declined.lease.is_none());
        assert_eq!(declined.decode_session, Session::NONE);
    }
    // The leasing form took an id a pair and told each side's issue, and
    // neither for a decline: the decision alone took none and told nobody.
    assert_eq!(
        leasing.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 5
    );
    assert_eq!(leasing.words().len(), 10);
    assert_eq!(alone.engine.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
    assert!(alone.words().is_empty(), "no stage heard a word");
}

/// A guard lends its pair's session of the decode phase with the decode
/// side ([`HeldDecode::session`]), and every word of that side is told
/// under it: the session the side's issue stated, which is not the
/// prefill side's.
#[test]
fn a_guards_decode_side_is_told_under_the_session_of_its_issue() {
    let host = Host::of(1, 1);
    let classes = every(1, 1);
    let (asks, now) = (host.asks(&classes, false), Instant::now());
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    let decode = target_at(guard.decision(), 0).pair.expect("a pair");
    guard.dispatched(now);
    guard.dispatched_decode(now);
    guard.completed(&outcome(Side::Decode, decode.decode_id), now);
    drop(guard);
    let heard = std::mem::take(&mut *host.heard.lock());
    let told = |side: Side| -> Vec<(&'static str, Session)> {
        let of_side = heard.iter().filter(|word| word.1 == side);
        of_side.map(|word| (word.0, word.4)).collect()
    };
    let own = asks.0.facts.session();
    let decode_side = told(Side::Decode);
    let issued = decode_side.first().expect("the decode's issue").1;
    assert_ne!(issued, own, "each side keeps its own session");
    assert_eq!(
        decode_side,
        [
            ("issued", issued),
            ("dispatched", issued),
            ("completed", issued),
        ]
    );
    assert!(told(Side::Prefill).iter().all(|word| word.1 == own));
}

/// A decode sent later stands chosen in its guard. Behind the prefill's
/// dispatch the engine decides it again over the host's lists of that
/// call. The side is issued then under the pair's lease, dated at the
/// call, and its later words bear the first decision's instant.
#[test]
fn the_engine_decides_a_chosen_decode_again_for_its_guard() {
    let host = Host::of(1, 2);
    let classes = every(1, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    assert!(guard.decode_chosen());
    let first = target_at(guard.decision(), 0);
    let chosen = host.picked(guard.decision()).1;
    let at = guard.lease().expect("a lease").lease.issued_micros;
    guard.dispatched(now);
    // The decode the first pick named stops being ready behind it.
    host.decodes[chosen].set_status(WorkerStatus::NotReady);
    let call = now + Duration::from_millis(1);
    let again = *guard.decide_decode_under(&asks, call).expect("a decision");
    assert_eq!(host.picked(&again), (0, 1 - chosen));
    assert!(!guard.decode_chosen(), "the call's pick issued the side");
    let decode = target_at(&again, 0).pair.expect("a pair").decode_id;
    guard.dispatched_decode(call);
    guard.completed(&outcome(Side::Prefill, first.id), call);
    guard.completed(&outcome(Side::Decode, decode), call);
    drop(guard);
    assert_eq!(
        host.words(),
        [
            ("issued", Side::Prefill, first.id, at),
            ("dispatched", Side::Prefill, first.id, at),
            ("issued", Side::Decode, decode, at + 1_000),
            ("dispatched", Side::Decode, decode, at),
            ("completed", Side::Prefill, first.id, at),
            ("completed", Side::Decode, decode, at),
        ]
    );
}

/// The value a room holds ahead of its decision is no decision's: the
/// check an answer's read makes in a debug build tells it from a shed a
/// road wrote, the one that no stage named among them. A host's stage may
/// bear the room's own word: its shed names the profile it ran under, and
/// is told from the room's first value too.
#[test]
fn a_rooms_first_value_is_told_from_a_shed_a_road_wrote() {
    use crate::engine::{decision::NO_STAGE, framework::UNWRITTEN};

    assert!(!written(&undecided()));
    assert!(!written(&unanswered().decision));
    assert!(written(&shed(ShedReason::PolicyDeclined, NO_STAGE, 0, 0)));
    let Decision::Shed(first) = undecided() else {
        panic!("a room's first value is a shed");
    };
    assert_eq!(first.emptied_by, UNWRITTEN);
    let mut by_a_stage = first;
    by_a_stage.trace.profile = 0;
    assert!(written(&Decision::Shed(by_a_stage)));
}
