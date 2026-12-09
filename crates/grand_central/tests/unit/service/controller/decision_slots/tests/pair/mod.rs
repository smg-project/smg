//! The cases of a pair at its prefill, of a prefill or a decode frame that
//! stands alone, and of the frames a pair plan has no decision for.

use super::*;
use crate::engine::decision::Target;

mod decode;
mod kept;

/// The pair plan's document of the cases, as generation 1: a request of
/// the prefill or the decode phase under one pair binding, each side by
/// `pick`, and a single request under the same profile.
fn pair_plan(catalog: &StageRegistry, pick: &str) -> AppliedSpec {
    let document = format!(
        r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{ "p": {{ "pick": "{pick}" }} }},
              "bindings": [
                {{ "match": {{ "phase": ["prefill", "decode"] }}, "plan": "pd-pair",
                  "profiles": {{ "prefill": "p", "decode": "p" }} }},
                {{ "profile": "p" }}
              ]
            }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, catalog, &[])
        .expect("the catalog holds the stage")
}

/// A controller decides a single request, a pair at its prefill and a
/// decode call. Under a pair plan a request of the decode phase that
/// names no lease, and one of the encode phase that does not state
/// `DecideRequest.encode`, have no decision: `Busy` with no reason,
/// counted by its cause, never one side's decision and never a shed,
/// which is a policy's word. Its gateway decides it. A prompt carried
/// as text is never decided as a request with no prefix.
#[tokio::test]
async fn a_request_of_a_decode_or_an_encode_phase_and_a_prompt_as_text_have_no_decision() {
    let spec = pair_plan(&StageRegistry::builtin(), "random");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let sides = [proto::Phase::Decode, proto::Phase::Encode];
    for (id, phase) in (1..).zip(sides) {
        let answer = bed.ask(phased(frame(id, 77), phase)).await;
        assert_eq!(
            (busy(&answer), answer.request_id.as_slice(), answer.term),
            (Reason::Unspecified, &[id][..], 1),
            "{phase:?}"
        );
    }
    // Text the controller is to hash: never decided as a request with
    // no prefix.
    let mut text = frame(4, 77);
    text.facts
        .as_mut()
        .expect("the case's frame has facts")
        .prompt_text = b"a prompt".to_vec();
    let answer = bed.ask(text).await;
    assert_eq!(
        (busy(&answer), answer.request_id.as_slice(), answer.term),
        (Reason::Unspecified, &[4][..], 1)
    );
    let counted = |count: &AtomicU64| count.load(Ordering::Relaxed);
    let DecideStats {
        busy: busies,
        faults,
        pair_sides,
        texts,
        ..
    } = &*bed.counts;
    assert_eq!(
        (
            counted(faults),
            counted(pair_sides),
            counted(texts),
            bed.counts.hashes_cut()
        ),
        (0, 2, 1, 0)
    );
    // Each of the three is a `Busy` with no reason, and counted as one.
    assert_eq!(busies.each_ref().map(counted), [3, 0, 0, 0, 0, 0, 0, 0, 0]);
    // The same document's single request is decided, and so is its
    // pair at the prefill.
    for phase in [proto::Phase::Single, proto::Phase::Prefill] {
        let answer = bed.ask(phased(frame(5, 77), phase)).await;
        assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    }
    assert_eq!(counted(&bed.counts.pair_sides), 2);
}

/// The leases a decision's answer carries, as the wire states each: its
/// id, its side and its session key.
fn leases_of(answer: &proto::DecideAnswer) -> Vec<(u64, proto::Side, u64)> {
    match &answer.answer {
        Some(Answer::Decision(decision)) => {
            let leases = decision.leases.iter();
            let stated = leases.map(|lease| (lease.id, lease.side(), lease.session_key));
            stated.collect()
        }
        other => panic!("a decision: {other:?}"),
    }
}

/// A pair at its prefill is decided once, for both sides, over its
/// model's prefills and decodes, and answered a lease a side under one
/// id, the prefill side's first, each under the session key of a
/// request of its side's phase: one record on file with its decode
/// side issued. A frame that states the later decode is answered the
/// prefill side's lease alone, and its decode side stands chosen.
#[tokio::test]
async fn a_pair_at_its_prefill_is_answered_a_lease_a_side_under_one_id() {
    let spec = pair_plan(&StageRegistry::builtin(), "random");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let (prefill, decode) = (side_of(&bed, Role::Prefill), side_of(&bed, Role::Decode));
    let id = |count: u64| 1 << 32 | count;
    let on_file = |bed: &Bed, lease: u64| {
        let store: &MemoryStore = bed.store.as_ref();
        let sides = store.sides(GATEWAY, LeaseId(lease)).expect("on file");
        (sides.record.decode, sides.decode.map(|side| side.state))
    };
    // The case's frame at `phase` under one plain key, and the session
    // key the frame's own reader states of it for that phase.
    let keyed = |phase: proto::Phase| {
        let mut keyed = phased(frame(1, 1), phase);
        let facts = keyed.facts.as_mut().expect("the case's frame has facts");
        facts.session_key = Some(proto::Identity {
            form: Some(proto::identity::Form::Plain("conversation-7".to_owned())),
        });
        keyed
    };
    let key_at = |phase: proto::Phase| {
        let request = checked(keyed(phase));
        let mut lists = wire::Lists::default();
        let read = lists.of(&request);
        request.facts(&read, 0, 0).session().get()
    };

    let answer = bed.ask(keyed(proto::Phase::Prefill)).await;
    let Outcome::Pick(pick) = outcome(&answer) else {
        panic!("a pick: {answer:?}");
    };
    let first = pick.targets.first().expect("a target");
    let pair = first
        .pair
        .as_ref()
        .expect("a pair's target names its decode");
    assert_eq!(
        (WorkerId(first.id), WorkerId(pair.decode_id)),
        (prefill, decode)
    );
    let keys = [proto::Phase::Prefill, proto::Phase::Decode].map(key_at);
    assert!(
        keys[0] != 0 && keys[1] != 0 && keys[0] != keys[1],
        "{keys:?}"
    );
    let sides = [
        (id(1), proto::Side::Prefill, keys[0]),
        (id(1), proto::Side::Decode, keys[1]),
    ];
    assert_eq!(leases_of(&answer), sides, "the prefill side's first");
    assert_eq!(
        on_file(&bed, id(1)),
        (Some(DecodeMark), Some(LeaseState::ISSUED))
    );
    assert_eq!(bed.store.live(GATEWAY), 1, "one record for both sides");

    let mut later = phased(frame(2, 2), proto::Phase::Prefill);
    later.decode_later = true;
    let answer = bed.ask(later).await;
    assert_eq!(leases_of(&answer), [(id(2), proto::Side::Prefill, 0)]);
    assert_eq!(
        on_file(&bed, id(2)),
        (Some(DecodeMark), Some(LeaseState::Chosen))
    );
}

/// A pair one of whose sides holds no worker yet is decided over no worker:
/// one side alone is no pair. Under an unproven list a pair's frame for a
/// model whose prefill registered ahead of its decode is answered `Busy`
/// with no reason, and no shed is counted. The decode registers, and the
/// pair is picked. With no decode once the list is proven, the frame is
/// shed for no endpoint, under no stage's name.
#[tokio::test]
async fn a_pair_whose_decode_is_still_to_register_is_answered_busy_under_an_unproven_list() {
    const LATE: &str = "model-b";
    let asks = |id| phased(frame_for(LATE, id, 1), proto::Phase::Prefill);
    // A leader that took its lead over no row, and the model's prefill
    // alone behind that.
    let prefill_alone = || {
        let journaled = journaled_at(&LeasePlace::Process, 0, 1);
        journaled.0.lead_taken();
        journaled.0.lead_opened(Instant::now());
        let spec = pair_plan(&StageRegistry::builtin(), "random");
        let bed = bed_over(journaled, Some(spec), true, (1, 8), []);
        let (store, objects) = (&bed.store, &bed.reads.objects);
        let prefill = ready(store, objects, "p9", LATE, Role::Prefill, WireModes::NONE);
        (bed, prefill)
    };
    let (mut bed, prefill) = prefill_alone();
    assert_eq!(busy(&bed.ask(asks(1)).await), Reason::Unspecified);
    assert_eq!(bed.counts.busy[0].load(Ordering::Relaxed), 1);
    assert!(sheds(&bed.store).is_empty(), "no shed left");
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let decode = ready(store, objects, "d9", LATE, Role::Decode, WireModes::NONE);
    let answer = bed.ask(asks(2)).await;
    let Outcome::Pick(pick) = outcome(&answer) else {
        panic!("a pick: {answer:?}");
    };
    let first = pick.targets.first().expect("a target");
    let beside = first.pair.as_ref().expect("its decode");
    assert_eq!(
        (WorkerId(first.id), WorkerId(beside.decode_id)),
        (prefill, decode)
    );
    // No decode, and the proof.
    let (mut bed, _) = prefill_alone();
    bed.store.list_proven();
    let none = declined(proto::ShedReason::NoEndpoints, "none");
    assert_eq!(*outcome(&bed.ask(asks(1)).await), none);
    assert_eq!(sheds(&bed.store).len(), 1);
}

/// The bed of a pair plan with the row of its one worker of `role` taken
/// out around the holder ([`row_taken_out`]): that side of every pair's
/// pick is no member of the store.
fn pair_bed_less_the_row_of(role: Role) -> Bed {
    let spec = pair_plan(&StageRegistry::builtin(), "random");
    let bed = bed(Some(spec), true, (2, 8), []);
    row_taken_out(&bed, side_of(&bed, role));
    bed
}

/// A pair whose prefill is no member of the store gets no lease, for
/// either side: the prefill's side is issued with every pair, with its
/// decode beside it or with the decode asked for later. The request
/// leaves as `Busy` with no reason, counted, and nothing goes on file.
/// Under a store that stands under a later term than the fence showed it
/// leaves as "not leader", as a pair of members does, and is not counted.
#[tokio::test]
async fn a_pair_whose_prefill_is_no_member_of_the_store_gets_no_lease() {
    let mut bed = pair_bed_less_the_row_of(Role::Prefill);
    for (request, later) in [(1, false), (2, true)] {
        let answer = bed.ask(pair_frame(request, later)).await;
        assert_eq!(busy(&answer), Reason::Unspecified, "later: {later}");
        assert_eq!(
            bed.counts.no_member.load(Ordering::Relaxed),
            u64::from(request)
        );
    }
    bed.store.set_term(2);
    let answer = bed.ask(pair_frame(3, false)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 2);
    assert_eq!(bed.store.live(GATEWAY), 0, "a lease went on file");
}

/// A pair whose decode is no member of the store gets no lease where the
/// decode's side is issued with the prefill's: `Busy` with no reason,
/// counted, and nothing on file for either side. Where its frame asks
/// for the decode later, the side is filed chosen and books nothing: the
/// pair is filed as before, and the answer carries the prefill's lease
/// alone. Under a store that stands under a later term than the fence
/// showed, the pair whose decode is issued leaves as "not leader", as a
/// pair of members does, and is not counted.
#[tokio::test]
async fn a_pair_whose_decode_is_no_member_of_the_store_gets_no_lease_where_the_side_is_issued() {
    let mut bed = pair_bed_less_the_row_of(Role::Decode);
    let answer = bed.ask(pair_frame(1, false)).await;
    assert_eq!(busy(&answer), Reason::Unspecified);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 0, "a lease went on file");
    let answer = bed.ask(pair_frame(2, true)).await;
    let [(lease, proto::Side::Prefill, 0)] = leases_of(&answer)[..] else {
        panic!("the prefill's lease alone: {answer:?}");
    };
    assert_eq!(decode_on_file(&bed, lease).0, LeaseState::Chosen);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 1, "the pair's one record");
    bed.store.set_term(2);
    let answer = bed.ask(pair_frame(3, false)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 1);
}

/// A frame that stands alone and picks no member of the store gets no
/// lease, as a single request's pick: its issue is the single's. A prefill
/// frame and a decode frame that names no lease each leave as `Busy` with
/// no reason, counted, and nothing goes on file.
#[tokio::test]
async fn a_frame_that_stands_alone_and_picks_no_member_of_the_store_gets_no_lease() {
    let mut bed = leading([]);
    let sides = [
        (proto::Phase::Prefill, Role::Prefill),
        (proto::Phase::Decode, Role::Decode),
    ];
    for (n, (phase, role)) in (1..).zip(sides) {
        row_taken_out(&bed, side_of(&bed, role));
        let answer = bed.ask(phased(frame(n, 1), phase)).await;
        assert_eq!(busy(&answer), Reason::Unspecified, "{phase:?}");
        assert_eq!(
            bed.counts.no_member.load(Ordering::Relaxed),
            u64::from(n),
            "{phase:?}"
        );
    }
    assert_eq!(bed.store.live(GATEWAY), 0, "a lease went on file");
}

/// A pair's frame is counted as a single's: the workers its gateway's
/// wires take, on both sides, and a frame with more block hashes than
/// its document reads. The fleet's two sides state no wire, so a
/// gateway that states one takes both workers, and the frame is shed
/// under the wires' stage.
#[tokio::test]
async fn a_pairs_frame_counts_the_workers_its_wires_take_on_both_sides_and_its_cut_hashes() {
    let spec = pair_plan(&StageRegistry::builtin(), "random");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let mut wired = constrained(phased(frame(1, 1), proto::Phase::Prefill), 0b010, None);
    let facts = wired.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = vec![1, 2];
    let answer = bed.ask(wired).await;
    let shed = declined(proto::ShedReason::NoEndpoints, "wires");
    assert_eq!(outcome(&answer), &shed);
    assert_eq!((bed.counts.undialed(), bed.counts.hashes_cut()), (2, 1));
}

/// A prefill frame, and a decode frame that names no lease, stand alone
/// under a plan that pairs no side. Each is decided over the list of its
/// own phase's role, here the fleet's one worker of that role and none
/// of its three single workers. Its pick is filed a single's lease: one
/// lease of the single side on the wire, one record with no decode side
/// on file, and its worker booked. Neither frame is counted with the
/// sides. An encode frame that does not state `DecideRequest.encode`
/// has no decision under this plan either: `Busy` with no reason,
/// counted, and nothing filed. A model that has no worker of the
/// frame's role is shed with no endpoint, as a single request of a
/// model nobody serves is.
#[tokio::test]
async fn a_prefill_or_a_decode_frame_that_stands_alone_is_decided_over_its_own_phases_list() {
    let mut bed = leading([]);
    let id = |count: u64| 1 << 32 | count;
    let sides = [
        (proto::Phase::Prefill, Role::Prefill),
        (proto::Phase::Decode, Role::Decode),
    ];
    for (n, (phase, role)) in (1..).zip(sides) {
        let worker = side_of(&bed, role);
        let answer = bed.ask(phased(frame(n, 1), phase)).await;
        assert_eq!(picked(&answer), worker, "{phase:?}");
        let lease = id(u64::from(n));
        assert_eq!(sides_of(&answer), [(lease, proto::Side::Single, 0)]);
        let store: &MemoryStore = bed.store.as_ref();
        let filed = store.sides(GATEWAY, LeaseId(lease)).expect("on file");
        let no_decode = filed.record.decode.is_none() && filed.decode.is_none();
        assert_eq!(
            (filed.record.target, no_decode),
            (worker, true),
            "{phase:?}: a single's record"
        );
        assert_eq!(booked(&bed, [worker]), [1], "{phase:?}");
    }
    assert_eq!(bed.store.live(GATEWAY), 2);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 0);
    let encode = phased(frame(3, 1), proto::Phase::Encode);
    assert_eq!(busy(&bed.ask(encode).await), Reason::Unspecified);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 1);
    // A model served by a single worker alone: no prefill and no decode
    // of it stands in the registry's lists.
    serving(
        &bed.store,
        &bed.reads.objects,
        "s9",
        &["model-of-singles"],
        Role::Single,
        WireModes::NONE,
    );
    let none = declined(proto::ShedReason::NoEndpoints, "none");
    for (id, phase) in (9..).zip([proto::Phase::Prefill, proto::Phase::Decode]) {
        let lone = phased(frame_for("model-of-singles", id, 9), phase);
        assert_eq!(*outcome(&bed.ask(lone).await), none, "{phase:?}");
    }
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 2);
}

/// The decode phase's own lookup says whether a decode frame that names
/// no lease stands alone. Under the pair plan it is a pair's side with
/// no lease to decide behind: `Busy` with no reason, counted with the
/// sides. With a binding of one profile listed ahead of the pair's for
/// the decode phase, the same frame is decided alone over the decodes
/// and filed a single's lease, and the model's prefill frame is still
/// its pair's one request.
#[tokio::test]
async fn a_binding_of_one_profile_ahead_of_the_pairs_decides_a_decode_frame_alone() {
    let ahead = |alone: &str| {
        let document = format!(
            r#"{{
                  "apiVersion": "smg.policy/v1",
                  "generation": 1,
                  "profiles": {{ "p": {{ "pick": "random" }} }},
                  "bindings": [
                    {alone}
                    {{ "match": {{ "phase": ["prefill", "decode"] }}, "plan": "pd-pair",
                      "profiles": {{ "prefill": "p", "decode": "p" }} }},
                    {{ "profile": "p" }}
                  ]
                }}"#
        );
        let document: PolicySpec =
            serde_json::from_str(&document).expect("a document of this build");
        applied(&document)
    };
    let decode = phased(frame(1, 1), proto::Phase::Decode);
    let mut paired = bed(Some(ahead("")), true, (2, 8), []);
    assert_eq!(busy(&paired.ask(decode.clone()).await), Reason::Unspecified);
    assert_eq!(paired.counts.pair_sides.load(Ordering::Relaxed), 1);

    let alone = r#"{ "match": { "phase": ["decode"] }, "profile": "p" },"#;
    let mut bed = bed(Some(ahead(alone)), true, (2, 8), []);
    let (prefill, decoder) = (side_of(&bed, Role::Prefill), side_of(&bed, Role::Decode));
    let answer = bed.ask(decode).await;
    assert_eq!(picked(&answer), decoder);
    let id = |count: u64| 1 << 32 | count;
    assert_eq!(sides_of(&answer), [(id(1), proto::Side::Single, 0)]);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 0);
    // The prefill lookup resolves to the pair still: both sides run
    // under the pair binding, whatever binding the decode phase names
    // first.
    let answer = bed.ask(phased(frame(2, 2), proto::Phase::Prefill)).await;
    let pair = [
        (id(2), proto::Side::Prefill, 0),
        (id(2), proto::Side::Decode, 0),
    ];
    assert_eq!(sides_of(&answer), pair);
    assert_eq!(booked(&bed, [prefill, decoder]), [1, 2]);
}

/// A prefill frame, and a decode frame that names no lease, of a model
/// that no binding matches stand alone too: the document pairs the
/// sides of another model, and no plan pairs a side of this one. The
/// model has workers of each role here, and each frame is declined as
/// the model's single request is: by the policy, at the stage
/// `binding`. Nothing is filed, and neither frame is counted with the
/// sides.
#[tokio::test]
async fn a_prefill_or_a_decode_frame_of_a_model_no_binding_matches_is_declined_as_its_single_is() {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "bindings": [
            { "match": { "model": "model-of-another", "phase": ["prefill", "decode"] },
              "plan": "pd-pair", "profiles": { "prefill": "p", "decode": "p" } },
            { "match": { "model": "model-of-another" }, "profile": "p" }
          ]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let mut bed = bed(Some(applied(&document)), true, (2, 8), []);
    let unbound = declined(proto::ShedReason::PolicyDeclined, "binding");
    let phases = [
        proto::Phase::Single,
        proto::Phase::Prefill,
        proto::Phase::Decode,
    ];
    for (n, phase) in (1..).zip(phases) {
        let answer = bed.ask(phased(frame(n, 1), phase)).await;
        assert_eq!(*outcome(&answer), unbound, "{phase:?}");
    }
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 0);
    // A document's shed is its decision: none is counted as no decision.
    assert_eq!(bed.counts.awaited.load(Ordering::Relaxed), 0);
}

/// The `random` picker, keeping what the engine tells it of each side.
#[derive(Debug)]
struct Sided(Arc<Mutex<SideCalls>>);

impl Lifecycle for Sided {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push((lease.side, lease.booked, None));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.0.lock().push((lease.side, lease.booked, Some(reason)));
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued, EventKind::Released])
    }
}

impl Picker for Sided {
    fn name(&self) -> &'static str {
        "sided"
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

/// A pair's answer that does not leave gives its lease up whole: the
/// record leaves the file with its decode side, and the engine that
/// heard each side's issue hears each side's release. A decode side
/// its frame asked for later was told no issue, and is told no
/// release. Here the decision's last read of the clock shows its
/// budget gone.
#[tokio::test]
async fn a_pairs_answer_that_does_not_leave_gives_up_both_sides_of_its_lease() {
    let late = Some(ReleaseReason::LateDecision);
    for later in [false, true] {
        let told = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&told);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker("sided", move || Box::new(Sided(Arc::clone(&kept))))
            .expect("a free name");
        let steps = [Duration::ZERO, BUDGET].map(Step::At);
        let mut bed = bed(Some(pair_plan(&catalog, "sided")), true, (2, 8), steps);
        let (prefill, decode) = (side_of(&bed, Role::Prefill), side_of(&bed, Role::Decode));
        let mut ask = phased(frame(1, 1), proto::Phase::Prefill);
        ask.decode_later = later;
        let answer = bed.ask(ask).await;
        assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
        assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 1);
        assert_eq!(bed.store.live(GATEWAY), 0);
        let both = [
            (Side::Prefill, prefill, None),
            (Side::Decode, decode, None),
            (Side::Prefill, prefill, late),
            (Side::Decode, decode, late),
        ];
        let heard = both
            .into_iter()
            .filter(|(side, ..)| !later || *side == Side::Prefill);
        let heard: SideCalls = heard.collect();
        assert_eq!(*told.lock(), heard, "a later decode: {later}");
    }
}

/// The pair plan's document under a sessions rule that leaves a new key
/// to each side's profile, as generation 1, with the stages of `catalog`
/// and each side by `pick`: a side's decision claims the worker it picked
/// for the side's key.
fn ruled_pair_plan(catalog: &StageRegistry, pick: &str) -> AppliedSpec {
    ruled_pair_plan_under(catalog, pick, |_| {})
}

/// [`ruled_pair_plan`] with the rule as `turned` leaves it.
fn ruled_pair_plan_under(
    catalog: &StageRegistry,
    pick: &str,
    turned: impl FnOnce(&mut spec::SessionsSpec),
) -> AppliedSpec {
    let document = format!(
        r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "view": {{ "headers": ["x-session-id"] }},
              "profiles": {{ "p": {{ "pick": "{pick}" }} }},
              "bindings": [
                {{ "match": {{ "phase": ["prefill", "decode"] }}, "plan": "pd-pair",
                  "profiles": {{ "prefill": "p", "decode": "p" }},
                  "sessions": {{ "sticky_header": "x-session-id", "inflight_cap": 65535 }} }},
                {{ "profile": "p" }}
              ]
            }}"#
    );
    let mut document: PolicySpec =
        serde_json::from_str(&document).expect("a document of this build");
    let rule = document.bindings[0].sessions.as_mut();
    let rule = rule.expect("the pair's rule");
    rule.assignment = crate::document::Assignment::Delegate;
    turned(rule);
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, catalog, &[])
        .expect("the catalog holds the stage")
}

/// Each side's session key of a pair's keyed frame: the prefill's as the
/// frame's own reader states it, and the decode's as the same request's
/// under the decode phase. A key's hash form states its session within
/// the frame's own phase, so a frame of the decode phase reads another.
fn side_keys(frame: &proto::DecideRequest) -> [view::Session; 2] {
    let request = checked(frame.clone());
    let mut lists = wire::Lists::default();
    let read = lists.of(&request);
    let facts = request.facts(&read, 0, 0);
    let decode = RequestFacts {
        phase: view::Phase::Decode,
        ..facts
    };
    let keys = [facts.session(), decode.session()];
    assert_ne!(keys[0], keys[1], "a key a side");
    keys
}

/// A pair's answer cut for its request's budget takes back the claim its
/// decision made for each side's key: its lease is given up as a late
/// decision. A decode its frame asked for later was issued no lease and
/// stood chosen under its claim, and that claim goes with the prefill's.
/// The budget is a second here and the lease's dispatch span five, so the
/// budget alone cuts the answer. The key's next pair, with budget left,
/// claims a worker a side again.
#[tokio::test]
async fn a_pairs_answer_cut_for_its_budget_takes_each_sides_claim_back() {
    let short = Duration::from_secs(1);
    for later in [false, true] {
        let steps = [Duration::ZERO, short].map(Step::At);
        let spec = ruled_pair_plan(&StageRegistry::builtin(), "random");
        let mut bed = bed(Some(spec), true, (2, 8), steps);
        let (prefill, decode) = (side_of(&bed, Role::Prefill), side_of(&bed, Role::Decode));
        let pair = |seed: u64| {
            let mut frame = budgeted(phased(keyed(7, seed), proto::Phase::Prefill), short);
            frame.decode_later = later;
            frame
        };
        let keys = side_keys(&pair(1_001));
        let pins = |bed: &Bed| keys.map(|session| pins_of(&bed.store, session));
        let answer = bed.ask(pair(1_001)).await;
        assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
        assert_eq!(bed.store.live(GATEWAY), 0);
        let none = Some([WorkerId(0); 2]);
        assert_eq!(pins(&bed), [none; 2], "a later decode: {later}");
        // The key's next pair, received at the hour the clock shows now.
        assert_eq!(bed.submit_at(pair(1_002), GATEWAY, short), None);
        let answer = bed.answer().await;
        assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
        let alone = |id| Some([id, WorkerId(0)]);
        let claimed = [alone(prefill), alone(decode)];
        assert_eq!(pins(&bed), claimed, "a later decode: {later}");
    }
}

/// The `random` picker, keeping the side of each release it is told, whose
/// release call panics for a prefill side.
#[derive(Debug)]
struct BurstsAtPrefill(Arc<Mutex<Vec<Side>>>);

impl Lifecycle for BurstsAtPrefill {
    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.0.lock().push(lease.side);
        let prefill = lease.side == Side::Prefill;
        assert!(!prefill, "the case's stage panics at a prefill's release");
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Released])
    }
}

impl Picker for BurstsAtPrefill {
    fn name(&self) -> &'static str {
        "bursts"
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

/// A stage that panics at a give-up's release is held where the engine is
/// told, as at a frame's release: the file's own word tells a give-up.
/// Here a pair's answer is cut for its budget, both sides issued, and a
/// stage panics at the prefill's release. The fault is the store's count
/// of a lease's words and none of the decisions', and the answer leaves
/// as the `Busy` it was cut for. The lease is off the file and both
/// sides' claims are gone: the file lends a release that names no side
/// over two live sides as one word, and the session table hears both
/// ahead of any stage. No call of that telling behind the one that
/// panicked is made, so no stage hears the decode side's end.
#[tokio::test]
async fn a_stage_that_panics_at_a_pairs_give_up_is_held_and_both_claims_go() {
    let short = Duration::from_secs(1);
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("bursts", move || {
            Box::new(BurstsAtPrefill(Arc::clone(&kept)))
        })
        .expect("a free name");
    let steps = [Duration::ZERO, short].map(Step::At);
    let spec = ruled_pair_plan(&catalog, "bursts");
    let mut bed = bed(Some(spec), true, (2, 8), steps);
    let frame = budgeted(phased(keyed(7, 1_001), proto::Phase::Prefill), short);
    let keys = side_keys(&frame);
    let answer = bed.ask(frame).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    let faults = bed.counts.faults.load(Ordering::Relaxed);
    assert_eq!((bed.store.lifecycle_faults(), faults), (1, 0));
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 0);
    assert_eq!(
        *heard.lock(),
        [Side::Prefill],
        "no stage hears the decode's end"
    );
    let pins = keys.map(|session| pins_of(&bed.store, session));
    let left = [Some([WorkerId(0); 2]); 2];
    assert_eq!(pins, left, "both claims go");
}

/// What the engine told a stage of a pair's sides, word by word: the
/// word's kind and the side it is of.
pub(super) type SideWords = Vec<(&'static str, Side)>;

/// The `random` picker, keeping each word the engine tells it of a lease
/// by the side it is of.
#[derive(Debug)]
pub(super) struct Worded(pub(super) Arc<Mutex<SideWords>>);

impl Lifecycle for Worded {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(("issued", lease.side));
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, side: Side, _: u32) {
        self.0.lock().push(("dispatched", side));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.0.lock().push(("released", lease.side));
    }

    fn hears(&self) -> EventSet {
        EventSet::of([
            EventKind::Issued,
            EventKind::Dispatched,
            EventKind::Released,
        ])
    }
}

impl Picker for Worded {
    fn name(&self) -> &'static str {
        "worded"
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

/// The service tells no stage the issue or the dispatch of a pair's side
/// its sessions rule keeps from the profile, and tells the other side
/// whole. A key's first pair is each side's profile's to place: the stage
/// hears both issues and both dispatches. The key's next pair follows its
/// pin on each side the rule covers. Under `untold` such a side is filed
/// under the word, and the stage hears neither its issue nor its dispatch.
/// Under `told`, the default, it hears both. A side the rule leaves out is
/// its profile's under either word. A release is told of every side.
#[tokio::test]
async fn the_service_tells_no_stage_the_issue_of_a_pairs_side_its_rule_keeps() {
    use crate::{
        document::RulePlaced,
        service::controller::lifecycle::tests::{a_dispatched, a_released},
    };
    let covers = [
        (None, [true, true]),
        (Some(vec!["prefill".to_owned()]), [true, false]),
        (Some(vec!["decode".to_owned()]), [false, true]),
    ];
    let both = [Side::Prefill, Side::Decode];
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        for (sides, covered) in &covers {
            let told = Arc::new(Mutex::new(SideWords::new()));
            let hears = Arc::clone(&told);
            let mut catalog = StageRegistry::builtin();
            catalog
                .picker("worded", move || Box::new(Worded(Arc::clone(&hears))))
                .expect("a free name");
            let spec = ruled_pair_plan_under(&catalog, "worded", |rule| {
                rule.rule_placed = kept;
                rule.sides.clone_from(sides);
            });
            let mut bed = bed(Some(spec), true, (2, 8), []);
            let at = bed.script.taken;
            let hand = Hand::new(GATEWAY);
            let pair = |seed: u64| phased(keyed(7, seed), proto::Phase::Prefill);
            let sent = |bed: &Bed, id: u64| {
                for side in [proto::Side::Prefill, proto::Side::Decode] {
                    let frame = proto::Dispatched {
                        side: side.into(),
                        ..a_dispatched(id)
                    };
                    lifecycle::dispatched(&bed.store, &hand, &frame, at).expect("the frame reads");
                }
            };

            // A new key: each side is its profile's.
            // A pair's two leases stand under one id.
            let id_of = |answer: &proto::DecideAnswer| {
                let sides = sides_of(answer);
                sides.first().expect("a lease a side").0
            };
            let first = bed.ask(pair(1_001)).await;
            sent(&bed, id_of(&first));
            let whole = ["issued", "dispatched"];
            let whole = whole
                .into_iter()
                .flat_map(|word| both.map(|side| (word, side)));
            let whole: SideWords = whole.collect();
            settled(|| told.lock().len() >= whole.len()).await;
            assert_eq!(*told.lock(), whole, "{kept:?}, sides {sides:?}: a new key");
            told.lock().clear();

            // The key's next pair follows its pin on each side the rule
            // covers.
            let next = bed.ask(pair(1_002)).await;
            let id = id_of(&next);
            let keeps = |side: usize| kept == RulePlaced::Untold && covered[side];
            let filed = bed.store.get(GATEWAY, LeaseId(id));
            let filed = filed.expect("the lease is on file");
            assert_eq!(filed.untold, keeps(0), "{kept:?}, sides {sides:?}");
            sent(&bed, id);
            lifecycle::released(&bed.store, &hand, &a_released(id)).expect("the frame reads");
            let mut words = SideWords::new();
            for word in ["issued", "dispatched"] {
                let told = both.into_iter().enumerate();
                let told = told.filter(|(at, _)| !keeps(*at));
                words.extend(told.map(|(_, side)| (word, side)));
            }
            words.extend(both.map(|side| ("released", side)));
            settled(|| told.lock().len() >= words.len()).await;
            assert_eq!(*told.lock(), words, "{kept:?}, sides {sides:?}");
        }
    }
}

/// A served pair's side counts a whole block of a prompt by the size its
/// frame states, the size its gateway hashed the prompt by, and not by
/// the controller's own word of the model's blocks. Under the pair presets
/// of `cache_aware` the bed's workers register no block size, so the
/// controller's own size is the view's 16 tokens. A frame of one hash that
/// states 48 tokens and blocks of 64 holds no whole block: the record of
/// sent prefixes takes no place for it, though 48 tokens are three of the
/// controller's blocks. A frame of one hash that states 12 tokens and
/// blocks of 8 holds a block: each side's worker takes a place, though 12
/// tokens are under one of the controller's blocks.
#[tokio::test]
async fn a_served_pairs_side_counts_a_whole_block_by_its_frames_own_size() {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let mut sides = [side_of(&bed, Role::Prefill), side_of(&bed, Role::Decode)];
    sides.sort_unstable();
    // A pair's frame of one hash that states `tokens` and blocks of `size`.
    let stating = |id: u8, tokens: u32, size: u32| {
        let mut frame = pair_frame(id, false);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = vec![u64::from(id)];
        facts.prompt_tokens = tokens;
        facts.block_size = size;
        frame
    };
    let answer = bed.ask(stating(1, 48, 64)).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    let held = sent_prefixes(&bed).unwrap_or_default();
    assert_eq!(held, Vec::new(), "no whole block of 64 tokens");
    let answer = bed.ask(stating(2, 12, 8)).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    let mut held = sent_prefixes(&bed).expect("the model's record");
    held.sort_unstable();
    assert_eq!(held, sides, "a whole block of 8 tokens");
}
