//! Pair lease tests for deferred decode, retries, abandoned answers, and frames without a lease.

use super::*;
use crate::document::ProfileNames;

/// Ranks workers equally and records which sides are issued or released.
#[derive(Debug)]
struct HeardSides(Arc<Mutex<SideCalls>>);

impl Lifecycle for HeardSides {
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

impl Scorer for HeardSides {
    fn name(&self) -> &'static str {
        "heard-sides"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

/// Returns a least-in-flight pair fixture, its decode stage's lifecycle log,
/// and its prefill worker.
fn later_bed() -> (Bed, Arc<Mutex<SideCalls>>, WorkerId) {
    later_bed_of(1)
}

fn later_bed_of(deciders: usize) -> (Bed, Arc<Mutex<SideCalls>>, WorkerId) {
    let told = Arc::new(Mutex::new(Vec::new()));
    let bed = bed(Some(later_spec(1, &told)), true, (deciders, 8), []);
    ready(
        &bed.store,
        &bed.reads.objects,
        "d1",
        MODEL,
        Role::Decode,
        WireModes::NONE,
    );
    let prefill = side_of(&bed, Role::Prefill);
    (bed, told, prefill)
}

fn later_spec(generation: u64, told: &Arc<Mutex<SideCalls>>) -> AppliedSpec {
    later_spec_with(generation, told, |_| {})
}

fn later_spec_with(
    generation: u64,
    told: &Arc<Mutex<SideCalls>>,
    edit: impl FnOnce(&mut PolicySpec),
) -> AppliedSpec {
    later_spec_in(StageRegistry::builtin(), generation, told, edit)
}

fn later_spec_in(
    mut catalog: StageRegistry,
    generation: u64,
    told: &Arc<Mutex<SideCalls>>,
    edit: impl FnOnce(&mut PolicySpec),
) -> AppliedSpec {
    hearing_sides(&mut catalog, told);
    later_spec_over(&catalog, generation, edit)
}

fn hearing_sides(catalog: &mut StageRegistry, told: &Arc<Mutex<SideCalls>>) {
    let kept = Arc::clone(told);
    catalog
        .scorer("heard-sides", move || {
            Box::new(HeardSides(Arc::clone(&kept)))
        })
        .expect("a free name");
}

/// Validate reload fixtures with the same stage registry to retain stages of unchanged profiles.
fn later_spec_over(
    catalog: &StageRegistry,
    generation: u64,
    edit: impl FnOnce(&mut PolicySpec),
) -> AppliedSpec {
    let mut document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {
                "side": { "pick": "count-first" },
                "told": { "score": ["heard-sides"], "pick": "count-first" }
              },
              "bindings": [
                { "plan": "pd-pair",
                  "profile": { "prefill": "side", "decode": "told" } },
                { "profile": "side" }
              ]
            }"#,
    )
    .expect("a document of this build");
    document.generation = generation;
    edit(&mut document);
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, catalog, &[])
        .expect("the catalog holds the stage")
}

/// Asks a pair with its decode later and dispatches its prefill. Returns its lease, its two
/// decodes in pick order, and the lease of a whole pair that books the first, so a decode
/// call picks the other.
async fn held(bed: &mut Bed) -> (u64, [WorkerId; 2], u64) {
    let answer = bed.ask(pair_frame(1, true)).await;
    let (targets, sides) = pair_of(&answer);
    let id = sides.first().expect("the prefill's lease").0;
    let decodes = [0, 1].map(|at| WorkerId(targets[at].1.expect("a pair's target")));
    // The matching seed and decode counts make the whole pair reproduce the deferred pick.
    let whole = bed.ask(pair_frame(2, false)).await;
    let (targets, sides) = pair_of(&whole);
    assert_eq!(targets[0].1, Some(decodes[0].0));
    let whole = sides.first().expect("the whole pair's lease").0;
    let at = bed.script.taken;
    let prefill = sent(Side::Prefill);
    assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
    (id, decodes, whole)
}

/// A decode call keeps its shed under an unproven list, where a request of its own would get a
/// reasonless `Busy`: its pair was picked over that list, and the shed refuses no request.
#[tokio::test]
async fn a_decode_call_over_no_decode_is_shed_under_an_unproven_list_too() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let journaled = journaled_at(&LeasePlace::Process, 0, 1);
    // Take and open the lead on an empty store before registering the fleet to
    // leave the list unproven.
    journaled.0.lead_taken(1, true);
    journaled.0.lead_opened(Instant::now());
    let mut bed = bed_over(journaled, Some(later_spec(1, &told)), true, (1, 8), []);
    let (store, objects) = (&bed.store, &bed.reads.objects);
    ready(store, objects, "d1", MODEL, Role::Decode, WireModes::NONE);
    let (id, decodes, _) = held(&mut bed).await;
    assert!(bed.store.list_unproven(bed.script.taken));
    let (store, objects) = (&bed.store, &bed.reads.objects);
    for decode in decodes {
        let row = objects.read_row(decode).expect("the decode's row");
        let removed = objects.remove(store, row.id, row.revision);
        removed.expect("the store takes the removal");
    }
    let answer = bed.ask(call(3, id)).await;
    let none = declined(proto::ShedReason::NoEndpoints, "none");
    assert_eq!(*outcome(&answer), none);
    assert_eq!(bed.counts.busy[0].load(Ordering::Relaxed), 0);
    assert!(sheds(&bed.store).is_empty(), "the call refused no request");
}

fn file(store: &MemoryStore, id: u64, target: WorkerId, now: Instant) {
    let leases: &MemoryStore = store;
    let filed = leases.issue(crate::store::LeaseRecord {
        lease: Lease {
            id: LeaseId(1 << 63 | id),
            ..Lease::default()
        },
        gateway: GATEWAY,
        request: id,
        target,
        picked: crate::store::PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    });
    assert_eq!(filed, Ok(()));
}

/// The call picks using current counts while retaining the original prefill in every target.
#[tokio::test]
async fn a_served_decode_call_answers_a_decode_pick_under_the_same_lease() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let heard = told.lock().len();
    let answer = bed.ask(call(1, id)).await;
    let (targets, sides) = pair_of(&answer);
    assert_eq!(sides, [(id, proto::Side::Decode, 0)]);
    assert_eq!(targets[0], (prefill.0, Some(other.0)));
    assert!(targets.iter().all(|target| target.0 == prefill.0));
    assert_eq!(decode_on_file(&bed, id), (LeaseState::ISSUED, other));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 1]);
    assert_eq!(told.lock()[heard..], [(Side::Decode, other, None)]);
    assert_eq!(asked_again(&bed), [0, 0]);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 0);
}

/// Reusing an earlier term's marked lease ID leaves the current term without a step-down signal.
#[tokio::test]
async fn a_decode_call_on_a_lease_at_an_earlier_terms_mark_says_no_word() {
    let (mut bed, _, _) = later_bed();
    let (words, go) = heard(&bed);
    for _ in 0..8 {
        go.send(()).expect("the decider holds the other end");
    }
    // Advance the mint so the first pair hits its term's mark.
    bed.store.spend_ids(u32::MAX - TERM_MARK + 1);
    let (id, _, _) = held(&mut bed).await;
    assert_eq!(id, 1 << 32 | u64::from(TERM_MARK));
    words.recv_timeout(PATIENCE).expect("the first term's word");
    // Reacquire at the same instant to exercise the still-held lease in the new term.
    let taken = bed.script.taken;
    let left = bed.elector.step_down(None, taken);
    assert!(left.expect("a planned hand-over"));
    let took = bed.elector.tick(taken).expect("the take");
    assert_eq!(took, TickOutcome::Acquired { term: 2 });
    bed.store.set_term(2);
    let answer = bed.ask(call(3, id)).await;
    assert_eq!(answer.term, 2);
    assert_eq!(sides_of(&answer), [(id, proto::Side::Decode, 0)]);
    // Wait for the same decider's next answer before checking for a term signal.
    let next = bed.ask(pair_frame(4, false)).await;
    assert_eq!(sides_of(&next)[0].0, 2 << 32 | 1);
    assert!(words.try_recv().is_err(), "a call mints no id");
}

/// A decode continuation counts wire exclusions and truncated hashes like the initial pair frame.
#[tokio::test]
async fn a_decode_calls_frame_counts_the_decodes_its_wires_take_and_its_cut_hashes() {
    let (mut bed, _, _) = later_bed();
    let (id, [chosen, _], _) = held(&mut bed).await;
    assert_eq!((bed.counts.undialed(), bed.counts.hashes_cut()), (0, 0));
    // Both decodes lack the advertised wire, so the count must include both exclusions.
    let mut wired = constrained(call(1, id), 0b010, None);
    let facts = wired.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = vec![1, 2];
    let answer = bed.ask(wired).await;
    let shed = declined(proto::ShedReason::NoEndpoints, "wires");
    assert_eq!(outcome(&answer), &shed);
    assert_eq!((bed.counts.undialed(), bed.counts.hashes_cut()), (2, 1));
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
}

/// The call leaves the original decode available to the gateway. A standalone
/// frame is a new request.
#[tokio::test]
async fn a_decode_calls_shed_counts_no_refusal_and_a_lone_decode_frames_counts() {
    let shed = declined(proto::ShedReason::NoEndpoints, "wires");
    let (mut bed, _, _) = later_bed();
    let (id, [chosen, _], _) = held(&mut bed).await;
    let answer = bed.ask(constrained(call(1, id), 0b010, None)).await;
    assert_eq!(outcome(&answer), &shed);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert!(sheds(&bed.store).is_empty(), "the call refused no request");
    // The preset uses a single plan, so its decode phase can stand alone.
    let mut bed = leading([]);
    let lone = phased(frame(1, 1), proto::Phase::Decode);
    let answer = bed.ask(constrained(lone, 0b010, None)).await;
    assert_eq!(outcome(&answer), &shed);
    let row = r#"smg_policy_sheds_total{reason="no-endpoints",name="wires"} 1"#;
    assert_eq!(sheds(&bed.store), [row]);
}

#[tokio::test]
async fn a_decode_call_whose_pick_is_no_member_of_the_store_issues_nothing() {
    let (mut bed, told, _) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    // Keep the worker object available for the pick while removing its store row.
    row_taken_out(&bed, other);
    let store = Arc::clone(&bed.store);
    let file = || (store.sides(GATEWAY, LeaseId(id)), told.lock().len());
    let before = file();
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::Unspecified);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 1);
    assert_eq!(file(), before, "the call moved the lease or told a stage");
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
}

/// As for a single request, the final fence and budget checks precede the no-member refusal.
#[tokio::test]
async fn a_decode_calls_pick_of_no_member_leaves_under_a_lost_term_or_a_spent_budget() {
    let ends = [
        (FENCED, Reason::NotLeader, 0),
        (BUDGET, Reason::BudgetGoneOnArrival, 1),
    ];
    for (last_read, reason, outlasted) in ends {
        let (mut bed, _, _) = later_bed();
        let (id, [chosen, other], _) = held(&mut bed).await;
        row_taken_out(&bed, other);
        let steps = [Step::At(Duration::ZERO), Step::At(last_read)];
        bed.script.steps.lock().extend(steps);
        assert_eq!(busy(&bed.ask(call(1, id)).await), reason);
        let counts = (
            bed.counts.no_member.load(Ordering::Relaxed),
            bed.counts.outlasted.load(Ordering::Relaxed),
        );
        assert_eq!(counts, (0, outlasted), "{reason:?}");
        assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    }
}

/// Lease changes injected between a decode call's first lease check and issue.
#[derive(Clone, Copy, Debug)]
enum Moved {
    /// Release prefill and remove the lease.
    Ended,
    /// Dispatch the original decode choice.
    Sent(Instant),
}

type Armed = Arc<Mutex<Option<(Weak<MemoryStore>, LeaseId, Moved)>>>;

/// Changes the armed lease once, when the decode decision opens the filter's scope.
#[derive(Debug)]
struct Moves(Armed);

impl Lifecycle for Moves {}

impl DecisionScope for Moves {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        let Some((store, lease, moved)) = self.0.lock().take() else {
            return;
        };
        let store = store.upgrade().expect("the case's store");
        match moved {
            Moved::Ended => {
                let (prefill, gone) = (Some(Side::Prefill), ReleaseReason::ClientGone);
                assert!(store.released(GATEWAY, lease, prefill, gone));
            }
            Moved::Sent(at) => {
                assert!(store.dispatched(GATEWAY, lease, sent(Side::Decode), at));
            }
        }
    }

    fn close(&self) {}
}

impl Filter for Moves {
    fn name(&self) -> &'static str {
        "moves"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

#[tokio::test]
async fn a_lease_that_ends_under_a_decode_calls_decision_refuses_its_issue_by_name() {
    a_lease_moves_under_a_decode_call(false, false).await;
}

/// A pick whose row vanished triggers the same lease recheck as an issue.
#[tokio::test]
async fn a_lease_that_ends_under_a_decode_call_refuses_it_ahead_of_a_pick_of_no_member() {
    a_lease_moves_under_a_decode_call(true, false).await;
}

/// The dispatch wins whether the call's pick is still a member or its row has been removed.
#[tokio::test]
async fn a_decode_sent_under_a_decode_calls_decision_refuses_its_issue_as_one_that_stands() {
    for orphan in [false, true] {
        a_lease_moves_under_a_decode_call(orphan, true).await;
    }
}

/// The lease moves while the call's stages run ([`Moves`]): its prefill ends, or with `sent`
/// a dispatch names its chosen decode. `orphan` removes the eventual pick's row while its
/// object remains ([`row_taken_out`]).
async fn a_lease_moves_under_a_decode_call(orphan: bool, sent: bool) {
    let armed = Armed::default();
    let cell = Arc::clone(&armed);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("moves", move || Box::new(Moves(Arc::clone(&cell))))
        .expect("a free name");
    let told = Arc::new(Mutex::new(Vec::new()));
    let spec = later_spec_in(catalog, 1, &told, |document| {
        let profile = document.profiles.get_mut("told");
        let profile = profile.expect("the decode side's profile");
        profile.filter.push("moves".into());
    });
    let mut bed = bed(Some(spec), true, (1, 8), []);
    ready(
        &bed.store,
        &bed.reads.objects,
        "d1",
        MODEL,
        Role::Decode,
        WireModes::NONE,
    );
    let prefill = side_of(&bed, Role::Prefill);
    let (id, [chosen, other], _) = held(&mut bed).await;
    if orphan {
        row_taken_out(&bed, other);
    }
    let moved = if sent {
        Moved::Sent(bed.script.taken)
    } else {
        Moved::Ended
    };
    *armed.lock() = Some((Arc::downgrade(&bed.store), LeaseId(id), moved));
    let heard = told.lock().len();
    let answer = bed.ask(call(1, id)).await;
    assert!(armed.lock().is_none(), "the call's stages ran");
    if sent {
        assert_eq!(busy(&answer), Reason::DecodeStands);
        let (state, target) = decode_on_file(&bed, id);
        assert!(matches!(state, LeaseState::Dispatched { .. }), "{state:?}");
        assert_eq!(target, chosen, "the side the dispatch named");
        assert_eq!(booked(&bed, [prefill, chosen]), [2, 2]);
    } else {
        assert_eq!(busy(&answer), Reason::DecodeNoLease);
        assert_eq!(bed.store.sides(GATEWAY, LeaseId(id)), None);
        assert_eq!(booked(&bed, [prefill, chosen]), [1, 1]);
    }
    assert_eq!(told.lock().len(), heard, "no stage heard an issue");
    // `booked` needs the worker row to look up its object.
    if !orphan {
        assert_eq!(booked(&bed, [other]), [0]);
    }
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 0);
}

/// Under a decode-pairing plan, an unleased decode frame returns reasonless `Busy` and
/// counts under pair sides.
#[tokio::test]
async fn a_decode_frame_that_names_no_lease_has_no_decision_and_is_counted() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let (filed, heard) = (bed.store.sides(GATEWAY, LeaseId(id)), told.lock().len());
    let alone = phased(frame(1, 77), proto::Phase::Decode);
    assert_eq!(busy(&bed.ask(alone).await), Reason::Unspecified);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.sides(GATEWAY, LeaseId(id)), filed);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    assert_eq!(told.lock().len(), heard);
}

/// Each record names the binding its frame's facts resolve to. Two bindings of one model each have
/// their own prefill profile and share the decode profile. `asks` sets the first binding's matcher.
/// `states(..., true)` supplies matching facts.
async fn each_pairs_two_records_name_its_binding(
    asks: impl FnOnce(&mut PolicySpec),
    states: impl Fn(proto::DecideRequest, bool) -> proto::DecideRequest,
) {
    use crate::service::controller::Controller;

    // Profile IDs in these tests are positions in the spec's sorted profile names.
    let [long, side, decodes] = [0_u16, 1, 2];
    let (mut bed, told, _) = later_bed();
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let matched = later_spec_in(catalog, 2, &told, |document| {
        let short = document.profiles["side"].clone();
        document.profiles.insert("long".into(), short);
        let mut ahead = document.bindings[0].clone();
        let Some(ProfileNames::Sides(sides)) = &mut ahead.profile else {
            panic!("the pair names its sides");
        };
        sides.insert("prefill".into(), "long".into());
        document.bindings.insert(0, ahead);
        asks(document);
        document.explain.sample = 1;
    });
    bed.store.apply(matched).expect("a later generation");
    let mut kept = Vec::new();
    for (n, stating) in [(1_u8, true), (3, false)] {
        let first = bed.ask(states(pair_frame(n, true), stating)).await;
        let (_, sides) = pair_of(&first);
        let id = sides.first().expect("the prefill's lease").0;
        let (at, prefill) = (bed.script.taken, sent(Side::Prefill));
        assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
        let later = phased(call(n + 1, id), proto::Phase::Decode);
        let again = bed.ask(states(later, stating)).await;
        assert_eq!(sides_of(&again), [(id, proto::Side::Decode, 0)]);
        for (frame, answer) in [(n, &first), (n + 1, &again)] {
            let record = bed.deciders.explain(answer.term, GATEWAY, &[frame]);
            let record = record.expect("every decision is kept");
            let under = record.decision.trace().made_under();
            kept.push((frame, record.binding, under));
        }
    }
    let records = [
        (1, Some(0), Some(long)),
        (2, Some(0), Some(decodes)),
        (3, Some(1), Some(side)),
        (4, Some(1), Some(decodes)),
    ];
    assert_eq!(kept, records);
}

#[tokio::test]
async fn a_matched_pairs_two_records_name_the_binding_its_request_resolved_to() {
    use crate::document::spec::Bounds;

    let asks = |document: &mut PolicySpec| {
        document.bindings[0].matcher.prompt_tokens = Some(Bounds {
            min: Some(1_024),
            max: None,
        });
    };
    let sized = |mut frame: proto::DecideRequest, long: bool| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = if long { 2_048 } else { 16 };
        frame
    };
    each_pairs_two_records_name_its_binding(asks, sized).await;
}

/// The controller resolves tenant identity for both pair frames as it does for a single request.
#[tokio::test]
async fn a_pairs_two_records_name_the_binding_its_frames_tenant_resolved_to() {
    use proto::identity::Form;

    let asks = |document: &mut PolicySpec| {
        document
            .tenants
            .insert("acme".into(), spec::TenantSpec::default());
        document.bindings[0].matcher.tenant = Some("acme".into());
    };
    let called = |mut frame: proto::DecideRequest, named: bool| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        let form = named.then(|| Form::Plain("acme".to_owned()));
        facts.tenant = Some(proto::Identity { form });
        frame
    };
    each_pairs_two_records_name_its_binding(asks, called).await;
}

/// With no canary in either binding, decode uses its frame's matched profile, as in
/// the gateway process.
#[tokio::test]
async fn a_matched_pairs_decode_call_runs_the_decode_profile_of_the_binding_its_frame_finds() {
    use crate::{document::spec::Bounds, service::controller::Controller};

    let [long, long_told, side, own_told] = [0_u16, 1, 2, 3];
    let (mut bed, told, _) = later_bed();
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let matched = later_spec_in(catalog, 2, &told, |document| {
        let prefill = document.profiles["side"].clone();
        let decode = document.profiles["told"].clone();
        document.profiles.insert("long".into(), prefill);
        document.profiles.insert("long-told".into(), decode);
        let mut ahead = document.bindings[0].clone();
        let Some(ProfileNames::Sides(sides)) = &mut ahead.profile else {
            panic!("the pair names its sides");
        };
        sides.insert("prefill".into(), "long".into());
        sides.insert("decode".into(), "long-told".into());
        ahead.matcher.prompt_tokens = Some(Bounds {
            min: Some(1_024),
            max: None,
        });
        document.bindings.insert(0, ahead);
        document.explain.sample = 1;
    });
    bed.store.apply(matched).expect("a later generation");
    let sized = |mut frame: proto::DecideRequest, long: bool| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = if long { 2_048 } else { 16 };
        frame
    };
    let mut kept = Vec::new();
    for (n, first_long, call_long) in [(1_u8, true, true), (3, false, false), (5, true, false)] {
        let first = bed.ask(sized(pair_frame(n, true), first_long)).await;
        let (_, sides) = pair_of(&first);
        let id = sides.first().expect("the prefill's lease").0;
        let (at, prefill) = (bed.script.taken, sent(Side::Prefill));
        assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
        let later = phased(call(n + 1, id), proto::Phase::Decode);
        let again = bed.ask(sized(later, call_long)).await;
        assert_eq!(sides_of(&again), [(id, proto::Side::Decode, 0)]);
        for (frame, answer) in [(n, &first), (n + 1, &again)] {
            let record = bed.deciders.explain(answer.term, GATEWAY, &[frame]);
            let record = record.expect("every decision is kept");
            let under = record.decision.trace().made_under();
            kept.push((frame, record.binding, under));
        }
    }
    let records = [
        (1, Some(0), Some(long)),
        (2, Some(0), Some(long_told)),
        (3, Some(1), Some(side)),
        (4, Some(1), Some(own_told)),
        (5, Some(0), Some(long)),
        (6, Some(1), Some(own_told)),
    ];
    assert_eq!(kept, records);
}

/// The decode call keeps the pair's canary choice even when its frame supplies a different seed.
#[tokio::test]
async fn a_matched_pairs_canary_decides_both_calls_under_the_binding_its_frames_found() {
    use crate::{document::spec::Bounds, service::controller::Controller};

    let [long, next_long, next_side, next_told, side, own_told] = [0_u16, 1, 2, 3, 4, 5];
    let (mut bed, told, _) = later_bed();
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let matched = later_spec_in(catalog, 2, &told, |document| {
        let plain = document.profiles["side"].clone();
        for name in ["long", "next-long", "next-side", "next-told"] {
            document.profiles.insert(name.into(), plain.clone());
        }
        let mut ahead = document.bindings[0].clone();
        let Some(ProfileNames::Sides(sides)) = &mut ahead.profile else {
            panic!("the pair names its sides");
        };
        sides.insert("prefill".into(), "long".into());
        ahead.matcher.prompt_tokens = Some(Bounds {
            min: Some(1_024),
            max: None,
        });
        document.bindings.insert(0, ahead);
        for (at, prefill) in [(0, "next-long"), (1, "next-side")] {
            let canary = serde_json::json!({
                "percent": 50,
                "profile": { "prefill": prefill, "decode": "next-told" }
            });
            let canary = serde_json::from_value(canary).expect("a canary of this build");
            document.bindings[at].canary = Some(canary);
        }
        document.explain.sample = 1;
    });
    bed.store.apply(matched).expect("a later generation");
    let mut took = [0_u32; 2];
    for pair in 0..32_u8 {
        let (n, short) = (2 * pair + 1, pair % 2 == 1);
        let sized = |mut frame: proto::DecideRequest| {
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = if short { 16 } else { 2_048 };
            frame
        };
        let mut first = phased(frame(n, u64::from(n)), proto::Phase::Prefill);
        first.decode_later = true;
        let first = bed.ask(sized(first)).await;
        let (_, sides) = pair_of(&first);
        let id = sides.first().expect("the prefill's lease").0;
        let (at, prefill) = (bed.script.taken, sent(Side::Prefill));
        assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
        let mut later = phased(frame(n + 1, u64::from(n) + 1_000), proto::Phase::Decode);
        later.decode_of = Some(id);
        let again = bed.ask(sized(later)).await;
        assert_eq!(sides_of(&again), [(id, proto::Side::Decode, 0)]);
        let mut under = [None; 2];
        for (call, (frame, answer)) in [(n, &first), (n + 1, &again)].into_iter().enumerate() {
            let record = bed.deciders.explain(answer.term, GATEWAY, &[frame]);
            let record = record.expect("every decision is kept");
            assert_eq!(record.binding, Some(u32::from(short)), "frame {frame}");
            under[call] = record.decision.trace().made_under();
        }
        let (own, canary) = if short {
            (side, next_side)
        } else {
            (long, next_long)
        };
        let taken = under[0] == Some(canary);
        let both = if taken {
            [canary, next_told]
        } else {
            [own, own_told]
        };
        assert_eq!(under, both.map(Some), "pair {pair}");
        took[usize::from(short)] += u32::from(taken);
    }
    // Check that each binding exercised both outcomes of its canary draw.
    for canary in took {
        assert!((1..16).contains(&canary), "{took:?} of 16 pairs each");
    }
}

/// An `epd` request's initial frame and itemless decode call each resolve a
/// binding from prompt size.
#[tokio::test]
async fn a_served_encode_request_finds_its_binding_by_the_facts_its_frames_state() {
    use super::super::encode::{frame_of, member_of, ENCODED, PUSHING};
    use crate::service::controller::Controller;

    let [decodes, long_prefills, prefills] = [0_u16, 2, 3];
    let mut document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {
                "decodes": { "filter": ["healthy"], "pick": "random" },
                "encoders": { "filter": ["healthy"], "pick": "random" },
                "long-prefills": { "filter": ["healthy"], "pick": "random" },
                "prefills": { "filter": ["healthy"], "pick": "random" }
              },
              "bindings": [
                { "match": { "prompt_tokens": { "min": 1024 } }, "plan": "epd",
                  "profile": { "encode": "encoders", "prefill": "long-prefills",
                               "decode": "decodes" } },
                { "plan": "epd",
                  "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" } }
              ]
            }"#,
    )
    .expect("a document of this build");
    document.explain.sample = 1;
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let digest = document.digest().expect("the document digests");
    let matched = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("a controller takes the epd plan beside a match");
    let mut bed = bed(Some(matched), true, (1, 8), []);
    for (name, role) in [
        ("ep0", Role::Prefill),
        ("ed0", Role::Decode),
        ("ee0", Role::Encode),
    ] {
        member_of(&bed.store, &bed.reads.objects, ENCODED, name, role, PUSHING);
    }
    let mut kept = Vec::new();
    for (n, tokens) in [(1_u8, 2_048_u32), (3, 16)] {
        let sized = |mut frame: proto::DecideRequest| {
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            frame
        };
        let mut first = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        first.decode_later = true;
        let first = bed.ask(sized(first)).await;
        let (_, sides) = pair_of(&first);
        let id = sides.first().expect("the prefill's lease").0;
        let placed = first.encode.as_ref().expect("where the item goes");
        assert_eq!(placed.encoders.len(), 1, "request {n}");
        let (at, prefill) = (bed.script.taken, sent(Side::Prefill));
        assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
        let mut later = frame_of(ENCODED, n + 1, 1, WireModes::NONE, None);
        later.encode = None;
        later.decode_of = Some(id);
        let again = bed.ask(sized(phased(later, proto::Phase::Decode))).await;
        assert_eq!(sides_of(&again), [(id, proto::Side::Decode, 0)]);
        for (frame, answer) in [(n, &first), (n + 1, &again)] {
            let record = bed.deciders.explain(answer.term, GATEWAY, &[frame]);
            let record = record.expect("every decision is kept");
            let under = record.decision.trace().made_under();
            kept.push((frame, record.binding, under));
        }
    }
    let records = [
        (1, Some(0), Some(long_prefills)),
        (2, Some(0), Some(decodes)),
        (3, Some(1), Some(prefills)),
        (4, Some(1), Some(decodes)),
    ];
    assert_eq!(kept, records);
}

#[tokio::test]
async fn each_refusal_of_the_call_is_a_busy_of_its_own_reason_and_moves_nothing() {
    let (mut bed, told, prefill) = later_bed();
    let lease = |answer: &proto::DecideAnswer| sides_of(answer)[0].0;
    let later = lease(&bed.ask(pair_frame(1, true)).await);
    let whole = lease(&bed.ask(pair_frame(2, false)).await);
    let store = Arc::clone(&bed.store);
    let decodes = ["d0", "d1"].map(|name| {
        let row = bed
            .reads
            .objects
            .read_row_under(&format!("http://{name}:8000"));
        row.expect("a decode of the fleet").id
    });
    let file = |bed: &Bed| {
        let sides = [later, whole].map(|id| store.sides(GATEWAY, LeaseId(id)));
        let counts = booked(bed, [prefill, decodes[0], decodes[1]]);
        (sides, counts, told.lock().len())
    };
    let rows = [
        (later + 100, Reason::DecodeNoLease),
        (whole, Reason::DecodeNotChosen),
        (later, Reason::DecodePrefillNotHeld),
    ];
    for (id, reason) in rows {
        let before = file(&bed);
        assert_eq!(busy(&bed.ask(call(1, id)).await), reason);
        assert_eq!(file(&bed), before, "{reason:?}");
    }
    let at = bed.script.taken;
    assert!(store.dispatched(GATEWAY, LeaseId(later), sent(Side::Prefill), at));
    let issued = bed.ask(call(1, later)).await;
    assert!(matches!(outcome(&issued), Outcome::Pick(_)));
    let before = file(&bed);
    assert_eq!(busy(&bed.ask(call(1, later)).await), Reason::DecodeStands);
    assert_eq!(file(&bed), before);
    let counted = |reason: Reason| bed.counts.busy[reason as usize].load(Ordering::Relaxed);
    let reasons = [
        Reason::DecodeNoLease,
        Reason::DecodeNotChosen,
        Reason::DecodePrefillNotHeld,
        Reason::DecodeStands,
    ];
    assert_eq!(reasons.map(counted), [1; 4]);
}

#[tokio::test]
async fn a_shed_at_the_call_is_a_decision_and_leaves_the_side_chosen() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let before = store.sides(GATEWAY, LeaseId(id));
    let heard = told.lock().len();
    let answer = bed.ask(constrained(call(1, id), 0, Some(0))).await;
    let Outcome::Shed(shed) = outcome(&answer) else {
        panic!("a shed: {answer:?}");
    };
    assert_eq!(shed.emptied_by, "subset-hint");
    assert!(sides_of(&answer).is_empty());
    assert_eq!(store.sides(GATEWAY, LeaseId(id)), before);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    assert_eq!(told.lock().len(), heard);
    let at = bed.script.taken;
    assert!(store.dispatched(GATEWAY, LeaseId(id), sent(Side::Decode), at));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 2, 0]);
}

#[tokio::test]
async fn a_decode_issued_under_a_term_that_ended_returns_to_chosen() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let before = store.sides(GATEWAY, LeaseId(id));
    let heard = told.lock().len();
    // Keep the fence open at arrival and cross the renew deadline at handover.
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(store.sides(GATEWAY, LeaseId(id)), before);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let abandoned = Some(ReleaseReason::Abandoned);
    let issue = [
        (Side::Decode, other, None),
        (Side::Decode, other, abandoned),
    ];
    assert_eq!(told.lock()[heard..], issue);
    let at = bed.script.taken;
    assert!(store.dispatched(GATEWAY, LeaseId(id), sent(Side::Decode), at));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 2, 0]);
}

#[tokio::test]
async fn a_decode_call_that_outlasts_its_budget_gives_its_issue_back() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let before = bed.store.sides(GATEWAY, LeaseId(id));
    let heard = told.lock().len();
    let steps = [Step::At(Duration::ZERO), Step::At(BUDGET)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.sides(GATEWAY, LeaseId(id)), before);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let late = Some(ReleaseReason::LateDecision);
    let issue = [(Side::Decode, other, None), (Side::Decode, other, late)];
    assert_eq!(told.lock()[heard..], issue);
}

/// After `Busy`, the gateway dispatches the original decode under the pair's unkeyed lease, so the
/// call's key must hold no pin.
#[tokio::test]
async fn a_decode_call_cut_for_its_budget_takes_its_keys_claim_back() {
    let short = Duration::from_secs(1);
    let spec = ruled_pair_plan(&StageRegistry::builtin(), "random");
    let mut bed = bed(Some(spec), true, (1, 8), []);
    let decode = side_of(&bed, Role::Decode);
    let answer = bed.ask(pair_frame(1, true)).await;
    let id = lease_of(&answer).id;
    let at = bed.script.taken;
    let prefill = sent(Side::Prefill);
    assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
    let mut call = budgeted(call(2, id), short);
    let facts = call.facts.as_mut().expect("the case's frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(9)),
    });
    // Extract the session as decoded from the call. A frame naming a lease reads as decode phase.
    let key = {
        let request = checked(call.clone());
        let mut lists = wire::Lists::default();
        let read = lists.of(&request);
        request.facts(&read, 0, 0).session()
    };
    assert_eq!(pins_of(&bed.store, key), None, "a new key");
    let steps = [Step::At(Duration::ZERO), Step::At(short)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, decode));
    let none = Some([WorkerId(0); 2]);
    assert_eq!(pins_of(&bed.store, key), none, "the call's claim goes");
}

#[tokio::test]
async fn a_repeat_of_the_call_frees_the_lost_issue_and_issues_the_side_anew() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let first = bed.ask(call(1, id)).await;
    assert_eq!(pair_of(&first).0[0].1, Some(other.0));
    // Add two bookings so the repeat switches workers after releasing the lost issue.
    for extra in [1, 2] {
        file(&store, extra, other, bed.script.taken);
    }
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 3]);
    let heard = told.lock().len();
    let repeat = bed.ask(again(call(1, id))).await;
    let (targets, sides) = pair_of(&repeat);
    assert_eq!(sides, [(id, proto::Side::Decode, 0)]);
    assert_eq!(targets[0], (prefill.0, Some(chosen.0)));
    assert_eq!(decode_on_file(&bed, id), (LeaseState::ISSUED, chosen));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 2, 2]);
    let abandoned = Some(ReleaseReason::Abandoned);
    let words = [
        (Side::Decode, other, abandoned),
        (Side::Decode, chosen, None),
    ];
    assert_eq!(told.lock()[heard..], words);
    assert_eq!(asked_again(&bed), [0, 1]);
}

/// A repeat rolls back the lost issue before deciding. On a shed, the gateway
/// dispatches the first pick.
#[tokio::test]
async fn a_repeat_that_sheds_leaves_the_side_chosen_for_the_first_picks_dispatch() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let lease = LeaseId(id);
    let filed = store.sides(GATEWAY, lease);
    bed.ask(call(1, id)).await;
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 1]);
    assert_ne!(store.sides(GATEWAY, lease), filed);
    let repeat = again(constrained(call(1, id), 0, Some(0)));
    let answer = bed.ask(repeat).await;
    assert!(matches!(outcome(&answer), Outcome::Shed(_)), "{answer:?}");
    // The equality checks both the original targets and dispatch deadline.
    assert_eq!(store.sides(GATEWAY, lease), filed);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let abandoned = Some(ReleaseReason::Abandoned);
    assert_eq!(told.lock().last(), Some(&(Side::Decode, other, abandoned)));
    assert_eq!(asked_again(&bed), [0, 1]);
    let at = bed.script.taken;
    assert!(store.dispatched(GATEWAY, lease, sent(Side::Decode), at));
    let sent_to = (LeaseState::Dispatched { at }, chosen);
    assert_eq!(decode_on_file(&bed, id), sent_to);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 2, 0]);
}

#[tokio::test]
async fn a_repeat_on_a_chosen_side_is_a_first_call() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let heard = told.lock().len();
    let answer = bed.ask(again(call(1, id))).await;
    let (targets, sides) = pair_of(&answer);
    assert_eq!(sides, [(id, proto::Side::Decode, 0)]);
    assert_eq!(targets[0].1, Some(other.0));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 1]);
    assert_eq!(told.lock()[heard..], [(Side::Decode, other, None)]);
    assert_eq!(asked_again(&bed), [1, 0]);
}

#[tokio::test]
async fn a_repeat_on_a_dispatched_side_is_refused_as_standing() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    bed.ask(call(1, id)).await;
    let at = bed.script.taken;
    assert!(store.dispatched(GATEWAY, LeaseId(id), sent(Side::Decode), at));
    let file = || (store.sides(GATEWAY, LeaseId(id)), told.lock().len());
    let before = file();
    let answer = bed.ask(again(call(1, id))).await;
    assert_eq!(busy(&answer), Reason::DecodeStands);
    assert_eq!(file(), before);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 1]);
    assert_eq!(asked_again(&bed), [1, 0]);
}

/// A repeat call under the same gateway and request ID as a waiting single leaves its lease intact.
#[tokio::test]
async fn a_decode_frame_runs_no_search_by_its_ids_fingerprint() {
    let (mut bed, _, _) = later_bed();
    let (id, _, _) = held(&mut bed).await;
    let single = bed.ask(frame(9, 77)).await;
    let waits = LeaseId(lease_of(&single).id);
    let answer = bed.ask(again(call(9, id))).await;
    assert_eq!(sides_of(&answer), [(id, proto::Side::Decode, 0)]);
    let leases: &MemoryStore = bed.store.as_ref();
    assert!(leases.get(GATEWAY, waits).is_some(), "the single's lease");
    assert_eq!(asked_again(&bed), [1, 0]);
}

/// Drive a rollback directly once the decider releases ownership of the lease file.
async fn taken_back_by_hand(store: &MemoryStore, lease: LeaseId) {
    let abandoned = ReleaseReason::Abandoned;
    settled(|| store.take_back_decode(GATEWAY, lease, abandoned)).await;
}

fn issued_by_hand(bed: &Bed, frame: proto::DecideRequest) -> DecodeIssue {
    let request = checked(frame);
    let now = bed.script.taken;
    let taken = DecisionCall::at(&request, GATEWAY, 1, now, now).expect("budget is left");
    let (mut frames, part, mut caught) = (Default::default(), Part::default(), false);
    let lease = request.decode_of().expect("a decode call's frame");
    let Reads { store, objects, .. } = &bed.reads;
    let loads = Arc::new(LoadSnapshot::default());
    let decided = store.deciding(|world| {
        let theirs = (&mut frames, &loads, &part);
        decode_call(store, world, objects, &taken, lease, theirs, &mut caught)
    });
    match decided {
        Ok((_, Ok(Some(_)), FiledBeside::Issue(issue))) => issue,
        _ => panic!("a decode pick and its issue"),
    }
}

/// Reverting the decode issue preserves the prefill booking on the shared lease.
#[tokio::test]
async fn a_decode_calls_answer_its_stream_does_not_take_gives_its_issue_back() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let lease = LeaseId(id);
    let filed = store.sides(GATEWAY, lease);
    let (sender, answers) = mpsc::channel(1);
    drop(answers);
    let job = Job {
        request: checked(call(1, id)),
        gateway: GATEWAY,
        received: bed.script.taken,
        answers: sender,
    };
    assert!(bed.deciders.submit(job).is_none());
    // The single decider processes this frame after completing the previous answer's rollback.
    bed.ask(frame(9, 9)).await;
    assert_eq!(store.sides(GATEWAY, lease), filed);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let abandoned = (Side::Decode, other, Some(ReleaseReason::Abandoned));
    assert!(told.lock().contains(&abandoned), "{:?}", told.lock());
    let at = bed.script.taken;
    assert!(store.dispatched(GATEWAY, lease, sent(Side::Decode), at));
    let sent_to = (LeaseState::Dispatched { at }, chosen);
    assert_eq!(decode_on_file(&bed, id), sent_to);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 2, 0]);
}

fn queued(lease: LeaseId, beside: wire::Beside, at: Instant) -> wire::Leased {
    wire::Leased {
        lease: Lease {
            id: lease,
            side: Side::Decode,
            ..Lease::default()
        },
        beside,
        left: DISPATCH_TTL,
        due: at + DISPATCH_TTL,
    }
}

/// Giving up a decode answer while a decider is at work at the lease's file defers the
/// rollback and its notification to that decider.
#[tokio::test]
async fn an_answer_given_up_beside_a_decider_at_work_is_left_to_that_decider() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let lease = LeaseId(id);
    let filed = store.sides(GATEWAY, lease);
    let issue = issued_by_hand(&bed, call(1, id));
    let answer = queued(lease, wire::Beside::Issue(issue), bed.script.taken);
    let heard = told.lock().len();
    // Hold the next decision at its first clock read: its decider is then at work
    // at the lease's file.
    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    let hold = Step::Hold { reached, go: word };
    bed.script.steps.lock().push_back(hold);
    assert_eq!(bed.submit(frame(9, 9)), None);
    held.recv_timeout(PATIENCE)
        .expect("the decider reads the clock");
    let hand = Hand::new(GATEWAY);
    let late = ReleaseReason::LateDecision;
    // The decider owns both direct rollback and whole-lease release while at work.
    assert!(!store.take_back_decode(GATEWAY, lease, late));
    store.with_snapshot(|world| store.give_up(world, GATEWAY, lease, late));
    answer.given_up(&store, &hand, late);
    assert_eq!(told.lock().len(), heard, "left to the decider at work");
    go.send(()).expect("the decider holds the other end");
    bed.answer().await;
    assert_eq!(store.sides(GATEWAY, lease), filed);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let released = (Side::Decode, other, Some(late));
    assert_eq!(told.lock().get(heard), Some(&released));
    store.hand_back(hand);
}

/// The repeat restores the original decode choice when the model it names has no workers.
#[tokio::test]
async fn a_decode_call_is_decided_by_its_leases_decider_whatever_model_it_names() {
    let (mut bed, _, prefill) = later_bed_of(4);
    let (id, [chosen, other], _) = held(&mut bed).await;
    let home = format!("decide-{}", bed.deciders.of(MODEL));
    let elsewhere = (0..64)
        .map(|index| format!("model-{index}"))
        .find(|model| bed.deciders.of(model) != bed.deciders.of(MODEL))
        .expect("some model of sixty-four has another decider");
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(sides_of(&answer), [(id, proto::Side::Decode, 0)]);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::ISSUED, other));
    bed.script.readers.lock().clear();
    let mut repeat = again(call(1, id));
    let facts = repeat.facts.as_mut().expect("the case's frame has facts");
    facts.model = elsewhere;
    bed.ask(repeat).await;
    let readers = mem::take(&mut *bed.script.readers.lock());
    assert!(
        !readers.is_empty() && readers.iter().all(|reader| *reader == home),
        "{readers:?}"
    );
    assert_eq!(asked_again(&bed), [0, 1]);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
}

/// The issue counter prevents an abandoned answer from rolling back a later issue of the same side.
#[tokio::test]
async fn an_answer_given_up_takes_back_its_own_issue_or_releases_its_lease_whole() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let lease = LeaseId(id);
    let filed = store.sides(GATEWAY, lease);
    let file = |bed: &Bed| {
        let counts = booked(bed, [prefill, chosen, other]);
        (store.sides(GATEWAY, lease), counts)
    };
    let at = bed.script.taken;
    let answer = |beside| queued(lease, beside, at);
    let hand = Hand::new(GATEWAY);
    let late = ReleaseReason::LateDecision;
    let first = answer(wire::Beside::Issue(issued_by_hand(&bed, call(1, id))));
    taken_back_by_hand(&store, lease).await;
    let repeat = answer(wire::Beside::Issue(issued_by_hand(&bed, call(1, id))));
    let issued = file(&bed);
    assert_eq!(issued.1, [2, 1, 1]);
    first.given_up(&store, &hand, late);
    assert_eq!(file(&bed), issued);
    // The hand applies the rollback immediately or leaves it for the file's decider.
    repeat.given_up(&store, &hand, late);
    settled(|| file(&bed) == (filed, [2, 1, 0])).await;
    assert_eq!(told.lock().last(), Some(&(Side::Decode, other, Some(late))));
    let whole = answer(wire::Beside::Decode(view::Session::NONE));
    whole.given_up(&store, &hand, late);
    store.hand_back(hand);
    assert_eq!(file(&bed), (None, [1, 1, 0]));
}

/// A late decode call is refused as standing after its chosen side is released, with or
/// without a retry flag.
#[tokio::test]
async fn a_give_up_that_names_a_chosen_side_ends_it() {
    let (mut bed, _, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let abandoned = ReleaseReason::Abandoned;
    assert!(store.released(GATEWAY, LeaseId(id), Some(Side::Decode), abandoned));
    let ended = (LeaseState::Released(abandoned), chosen);
    assert_eq!(decode_on_file(&bed, id), ended);
    for late in [call(1, id), again(call(1, id))] {
        assert_eq!(busy(&bed.ask(late).await), Reason::DecodeStands);
    }
    assert_eq!(decode_on_file(&bed, id), ended);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
}

#[tokio::test]
async fn a_decode_call_behind_a_reload_to_no_pair_plan_is_no_single() {
    let (mut bed, _, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let reloaded = store.apply(preset("random", 2));
    reloaded.expect("a later generation");
    let live = MemoryStore::live(&store, GATEWAY);
    let answer = bed.ask(call(1, id)).await;
    assert!(matches!(outcome(&answer), Outcome::Shed(_)), "{answer:?}");
    assert!(sides_of(&answer).is_empty());
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert_eq!(MemoryStore::live(&store, GATEWAY), live);
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
}

/// The lease belongs to the original generation, so the new stage never saw its initial issue.
#[tokio::test]
async fn a_decode_issued_and_taken_back_behind_a_reload_is_told_to_no_engine() {
    let (mut bed, told, prefill) = later_bed();
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let before = told.lock().len();
    let reloaded = Arc::new(Mutex::new(Vec::new()));
    let applied = store.apply(later_spec(2, &reloaded));
    applied.expect("a later generation");
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    assert_eq!(*reloaded.lock(), []);
    assert_eq!(told.lock().len(), before);
}

#[tokio::test]
async fn a_decode_issued_and_taken_back_behind_a_reload_is_told_to_the_stage_it_kept() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    hearing_sides(&mut catalog, &told);
    let first = later_spec_over(&catalog, 1, |_| {});
    let mut bed = bed(Some(first), true, (1, 8), []);
    ready(
        &bed.store,
        &bed.reads.objects,
        "d1",
        MODEL,
        Role::Decode,
        WireModes::NONE,
    );
    let prefill = side_of(&bed, Role::Prefill);
    let (id, [chosen, other], _) = held(&mut bed).await;
    let store = Arc::clone(&bed.store);
    let before = told.lock().len();
    let applied = store.apply(later_spec_over(&catalog, 2, |_| {}));
    applied.expect("a later generation");
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(decode_on_file(&bed, id), (LeaseState::Chosen, chosen));
    assert_eq!(booked(&bed, [prefill, chosen, other]), [2, 1, 0]);
    let heard = told.lock()[before..].to_vec();
    let [(Side::Decode, issued, None), (Side::Decode, released, Some(_))] = heard[..] else {
        panic!("the stage kept heard {heard:?}");
    };
    assert_eq!((issued, released), (other, other));
}

/// The first pair establishes the pin, and the deferred decode follows it. Under `Untold` no stage
/// hears its issue or dispatch; under the default `Told` a stage hears both.
#[tokio::test]
async fn a_decode_calls_side_its_rule_keeps_is_issued_to_no_stage() {
    use crate::{
        document::RulePlaced,
        service::controller::lifecycle::tests::{a_dispatched, a_released},
    };
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let told = Arc::new(Mutex::new(SideWords::new()));
        let hears = Arc::clone(&told);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker("worded", move || Box::new(Worded(Arc::clone(&hears))))
            .expect("a free name");
        let spec = ruled_pair_plan_under(&catalog, "worded", |rule| rule.rule_placed = kept);
        let mut bed = bed(Some(spec), true, (1, 8), []);
        let at = bed.script.taken;
        let hand = Hand::new(GATEWAY);
        let pair = |seed: u64, later: bool| {
            let mut frame = phased(keyed(7, seed), proto::Phase::Prefill);
            frame.decode_later = later;
            frame
        };
        let sent = |bed: &Bed, id: u64, side: proto::Side| {
            let frame = proto::Dispatched {
                side: side.into(),
                ..a_dispatched(id)
            };
            lifecycle::dispatched(&bed.store, &hand, &frame, at).expect("the frame reads");
        };
        let first = sides_of(&bed.ask(pair(1_001, false)).await);
        let first = first.first().expect("a lease a side").0;
        sent(&bed, first, proto::Side::Prefill);
        sent(&bed, first, proto::Side::Decode);
        let id = lease_of(&bed.ask(pair(1_002, true)).await).id;
        sent(&bed, id, proto::Side::Prefill);
        let (state, decode) = decode_on_file(&bed, id);
        assert_eq!(state, LeaseState::Chosen, "{kept:?}");
        // Count the first pair's events and, under `Told`, the pinned prefill's
        // events from the second.
        let ahead = if kept == RulePlaced::Told { 6 } else { 4 };
        settled(|| told.lock().len() >= ahead).await;
        let heard = mem::take(&mut *told.lock());
        assert_eq!(heard.len(), ahead, "{kept:?}: {heard:?}");

        let mut call = call(3, id);
        let facts = call.facts.as_mut().expect("the case's frame has facts");
        facts.session_key = Some(proto::Identity {
            form: Some(proto::identity::Form::Hash(7)),
        });
        let answer = bed.ask(call).await;
        let (_, sides) = pair_of(&answer);
        assert_eq!(sides, [(id, proto::Side::Decode, 0)], "{kept:?}");
        assert_eq!(decode_on_file(&bed, id), (LeaseState::ISSUED, decode));
        sent(&bed, id, proto::Side::Decode);
        let frame = proto::Released {
            side: proto::Side::Decode.into(),
            ..a_released(id)
        };
        lifecycle::released(&bed.store, &hand, &frame).expect("the frame reads");
        let mut words = SideWords::new();
        if kept == RulePlaced::Told {
            words.extend([("issued", Side::Decode), ("dispatched", Side::Decode)]);
        }
        words.push(("released", Side::Decode));
        settled(|| told.lock().len() >= words.len()).await;
        assert_eq!(*told.lock(), words, "{kept:?}");
    }
}
