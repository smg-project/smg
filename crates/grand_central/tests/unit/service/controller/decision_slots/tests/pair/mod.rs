//! Paired sides share a lease ID. A deferred decode starts chosen and books nothing in that state.

use super::*;
use crate::engine::decision::Target;

mod decode;
mod kept;

/// Generation 1 shares a profile across singles and both sides of a pair.
fn pair_plan(catalog: &StageRegistry, pick: &str) -> AppliedSpec {
    let document = format!(
        r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{ "p": {{ "pick": "{pick}" }} }},
              "bindings": [
                {{ "plan": "pd-pair",
                  "profile": {{ "prefill": "p", "decode": "p" }} }},
                {{ "profile": "p" }}
              ]
            }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, catalog, &[])
        .expect("the catalog holds the stage")
}

/// Here the gateway handles a decode with no lease or an encode missing `DecideRequest.encode`.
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
    // Text awaiting hashing cannot be treated as an absent prefix.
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
    assert_eq!(busies.each_ref().map(counted), [3, 0, 0, 0, 0, 0, 0, 0, 0]);
    for phase in [proto::Phase::Single, proto::Phase::Prefill] {
        let answer = bed.ask(phased(frame(5, 77), phase)).await;
        assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    }
    assert_eq!(counted(&bed.counts.pair_sides), 2);
}

/// Wire order, with the session key for each side.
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

/// One prefill decision chooses both workers even if only the prefill lease is returned.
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
    // Use the frame reader for each phase to derive both expected keys from one plain key.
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

/// A missing decode warrants a no-endpoint shed only once the list is proven.
#[tokio::test]
async fn a_pair_whose_decode_is_still_to_register_is_answered_busy_under_an_unproven_list() {
    const LATE: &str = "model-b";
    let asks = |id| phased(frame_for(LATE, id, 1), proto::Phase::Prefill);
    // Take leadership with no rows so the worker list starts unproven.
    let prefill_alone = || {
        let journaled = journaled_at(&LeasePlace::Process, 0, 1);
        journaled.0.lead_taken(1, true);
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
    let (mut bed, _) = prefill_alone();
    bed.store.list_proven();
    let none = declined(proto::ShedReason::NoEndpoints, "none");
    assert_eq!(*outcome(&bed.ask(asks(1)).await), none);
    assert_eq!(sheds(&bed.store).len(), 1);
}

/// `row_taken_out` keeps the missing worker selectable. As in `leases`, a newer store term
/// takes precedence over the membership failure.
fn pair_bed_less_the_row_of(role: Role) -> Bed {
    let spec = pair_plan(&StageRegistry::builtin(), "random");
    let bed = bed(Some(spec), true, (2, 8), []);
    row_taken_out(&bed, side_of(&bed, role));
    bed
}

/// The prefill must pass membership checks even when decode is deferred.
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

/// A chosen decode can lack store membership because it books nothing at prefill issue.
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

/// Standalone frames use the single-worker lease issue path.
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

/// Both workers lack the requested wire. Each counts, but truncated hashes count once per frame.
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

/// Without a pair plan, prefill and decode frames naming no lease use single leases on a pick.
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

/// The model has workers in each role. Only another model has a pair binding.
#[tokio::test]
async fn a_prefill_or_a_decode_frame_of_a_model_no_binding_matches_is_declined_as_its_single_is() {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "bindings": [
            { "match": { "model": "model-of-another" },
              "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" } },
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

/// A deferred decode stands chosen, and no stage hears of a chosen decode: no issue, no release.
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

/// Each side's profile places a new key and claims the worker it picks for that side.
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
              "sessions": {{ "sticky": {{ "sticky_header": "x-session-id", "inflight_cap": 65535 }} }},
              "bindings": [
                {{ "plan": "pd-pair",
                  "profile": {{ "prefill": "p", "decode": "p" }},
                  "sessions": "sticky" }},
                {{ "profile": "p" }}
              ]
            }}"#
    );
    let mut document: PolicySpec =
        serde_json::from_str(&document).expect("a document of this build");
    let rule = document.rule_mut(0);
    let rule = rule.expect("the pair's rule");
    rule.assignment = crate::document::Assignment::Delegate;
    turned(rule);
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, catalog, &[])
        .expect("the catalog holds the stage")
}

/// Pass a keyed prefill frame. Even a hashed key identifies a session within its phase.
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

/// The one-second budget expires before the five-second span. Even a chosen decode loses its claim.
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
        assert_eq!(bed.submit_at(pair(1_002), GATEWAY, short), None);
        let answer = bed.answer().await;
        assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
        let alone = |id| Some([id, WorkerId(0)]);
        let claimed = [alone(prefill), alone(decode)];
        assert_eq!(pins(&bed), claimed, "a later decode: {later}");
    }
}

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

/// A release naming no side reaches the session table for both live sides before stage callbacks.
#[tokio::test]
async fn a_stage_that_panics_at_a_pairs_give_up_is_held_and_both_claims_go() {
    let short = Duration::from_secs(1);
    // A panic on prefill release stops the remaining stage callbacks for that event.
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

pub(super) type SideWords = Vec<(&'static str, Side)>;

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

/// `untold` hides issue and dispatch only for rule-placed sides. The stage hears both releases.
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

            // In both modes (default `told`), covered sides follow pins, others use profiles.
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

/// The view's 16-token default would count whole blocks in 48 tokens and miss the block in 12.
#[tokio::test]
async fn a_served_pairs_side_counts_a_whole_block_by_its_frames_own_size() {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let mut sides = [side_of(&bed, Role::Prefill), side_of(&bed, Role::Decode)];
    sides.sort_unstable();
    // Workers register no block size here. The frame gives the size the gateway hashed with.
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
