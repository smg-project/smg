use super::*;
use crate::engine::{
    sticky_sessions::{Claim, SessionRule, SessionTable},
    view::Session,
};

fn ruled(word: spec::RulePlaced) -> Engine {
    let mut spec = document();
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = stock.rule(0).cloned();
    let sessions = rule.as_mut().expect("the stock rule");
    (sessions.assignment, sessions.rule_placed) = (spec::Assignment::Delegate, word);
    spec.view.headers = stock.view.headers;
    spec.view.routing_key = stock.view.routing_key;
    spec.set_rule(0, rule);
    spec.validate().expect("a rule under the three-sided plan")
}

fn dispatched(engine: &Engine, facts: &RequestFacts<'_>, pick: &Pick) {
    let target = pick.targets.first().expect("a target");
    let pair = target.pair.expect("a pair");
    let decode = pair.decode_verdict.on(pair.decode_id);
    let sides = [
        (Side::Prefill, Phase::Prefill, pick.session_verdict),
        (Side::Decode, Phase::Decode, decode),
    ];
    for (side, phase, session_verdict) in sides {
        let lease = Lease {
            session: RequestFacts { phase, ..*facts }.session(),
            session_verdict,
            ..Lease::default()
        };
        engine.dispatched_table(&lease, target, side);
    }
}

fn words(decision: &Decision) -> [(PlacedBy, bool); 2] {
    let Decision::Pick(pick) = decision else {
        panic!("a pick, not {decision:?}");
    };
    let mut pairs = pick.targets.iter().filter_map(|target| target.pair);
    let decode = pairs.next().expect("a decode").decode_placing;
    assert!(pairs.all(|pair| pair.decode_placing == decode));
    [
        (pick.placed_by(), pick.untold()),
        (decode.placed_by(), decode.untold()),
    ]
}

fn keyed(bed: &Bed, key: u64) -> RequestFacts<'static> {
    RequestFacts {
        session_key: Identity::hashed(key),
        ..bed.asked().0
    }
}

/// So a second run past the overload veto has no claim to give back, whichever answer stands.
#[test]
fn a_pair_past_a_stall_claims_nothing() {
    let (mut past, mut claimed) = (0, 0);
    let (engine, mut keeps) = (ruled(spec::RulePlaced::Told), ruled(spec::RulePlaced::Told));
    for profile in keeps.profiles.iter_mut().map(own) {
        profile.filters.push(Box::<KeepsTheFirst>::default());
    }
    refold(&mut keeps);
    for engine in [engine, keeps] {
        for fleet in 0..overloaded_beside_open::FLEETS {
            let bed = overloaded_beside_open::fleet_of(fleet);
            let facts = RequestFacts {
                seed: fleet as u64 + 1,
                ..keyed(&bed, fleet as u64 + 1)
            };
            let (decision, _) = bed.decide_asked(&engine, &facts, &bed.asked().1);
            let Decision::Pick(pick) = &decision else {
                continue;
            };
            let pair = pick.targets.first().and_then(|target| target.pair);
            let pair = pair.expect("a decode");
            let made = [pick.session_verdict, pair.decode_verdict.on(pair.decode_id)];
            if pick.trace.lifted == LiftedVeto::Liveness {
                assert_eq!(made, [SessionVerdict::None; 2], "fleet {fleet}");
                past += 1;
            } else {
                claimed += usize::from(made != [SessionVerdict::None; 2]);
            }
        }
    }
    assert!(
        past > 0 && claimed > 0,
        "{past} past a stall, {claimed} claimed"
    );
}

/// The first run's pair is past a stall and claims nothing; the second run's claims its own workers.
#[test]
fn a_second_run_past_the_overload_veto_claims_its_own_pair_alone() {
    let engine = ruled(spec::RulePlaced::Told);
    let mut bed = Bed::new();
    bed.encoders.push(overloaded(row(1, Role::Encode, 0, 0)));
    bed.facts.push(pushing(2));
    bed.prefills[0].health.stalled = true;
    bed.prefills.push(row(1, Role::Prefill, 2, 0));
    bed.prefill_classes.push(2);
    bed.decodes.push(row(1, Role::Decode, 2, 0));
    let (facts, pool) = (keyed(&bed, 7), bed.asked().1);
    let claimed = SessionVerdict::Claimed;
    for (time, verdicts) in [
        [claimed(bed.prefills[1].id), claimed(bed.decodes[1].id)],
        [SessionVerdict::Pinned; 2],
    ]
    .into_iter()
    .enumerate()
    {
        let (decision, _) = bed.decide_asked(&engine, &facts, &pool);
        assert_eq!(pair_of(&decision), (1, 1), "decision {time}");
        let pick = decision.pick().expect("a pair");
        let pair = pick.targets.first().and_then(|target| target.pair);
        let pair = pair.expect("a decode");
        let made = [pick.session_verdict, pair.decode_verdict.on(pair.decode_id)];
        assert_eq!(made, verdicts, "decision {time}");
        dispatched(&engine, &facts, pick);
    }
    // The pair the first run would take holds no pin of the key's.
    bed.prefills[0].health.stalled = false;
    bed.prefills[1].health.stalled = true;
    let (decision, _) = bed.decide_asked(&engine, &facts, &pool);
    assert_eq!(pair_of(&decision), (0, 0));
}

#[test]
fn a_rules_pick_states_who_placed_it_beside_a_side_held_to_places() {
    let stages = (PlacedBy::Stages, false);
    for word in [spec::RulePlaced::Told, spec::RulePlaced::Untold] {
        let rule = (PlacedBy::Rule, word == spec::RulePlaced::Untold);
        for (prefills, decodes) in [(false, false), (true, false), (false, true), (true, true)] {
            let case = format!("{word:?}: prefills held {prefills}, decodes held {decodes}");
            let engine = ruled(word);
            let loaded = |role| {
                let rows = [5, 0, 9].into_iter().zip(0..);
                rows.map(|(load, at)| row(at, role, 1, load)).collect()
            };
            let mut bed = Bed::new();
            (bed.prefills, bed.decodes) = (loaded(Role::Prefill), loaded(Role::Decode));
            bed.prefill_classes = if prefills { vec![2, 1, 1] } else { vec![1; 3] };
            (bed.decodes[0].vision, bed.decode_images) = (!decodes, decodes);
            let (facts, pool) = (keyed(&bed, 7), bed.asked().1);
            let (first, _) = bed.decide_asked(&engine, &facts, &pool);
            assert_eq!(pair_of(&first), (1, 1), "{case}");
            assert_eq!(words(&first), [stages; 2], "{case}: a new key");
            dispatched(&engine, &facts, first.pick().expect("a pair"));
            (bed.prefills[1].in_flight, bed.decodes[1].in_flight) = (20, 20);
            let (next, _) = bed.decide_asked(&engine, &facts, &pool);
            assert_eq!(pair_of(&next), (1, 1), "{case}: the pins");
            assert_eq!(words(&next), [rule; 2], "{case}");
        }
    }
}

#[test]
fn an_item_turned_away_behind_its_pair_takes_back_the_pairs_claims() {
    let mut engine = ruled(spec::RulePlaced::Told);
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(RefusesTheKey));
    }
    refold(&mut engine);
    let both = vec![Identity::hashed(11), Identity::hashed(12)];
    let kept = vec![Identity::hashed(11)];
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 5)];
    bed.prefill_classes = vec![1, 1];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 5)];
    bed.keys.clone_from(&both);
    let (new, pool) = (keyed(&bed, 7), bed.asked().1);
    let (turned, _) = bed.decide_asked(&engine, &new, &pool);
    assert_eq!(shed_of(&turned).1, "refuses-the-key");
    bed.keys.clone_from(&kept);
    (bed.prefills[0].in_flight, bed.decodes[0].in_flight) = (9, 9);
    let (next, _) = bed.decide_asked(&engine, &new, &pool);
    assert_eq!(
        pair_of(&next),
        (1, 1),
        "the key followed a pair it never reached"
    );
    assert_eq!(words(&next), [(PlacedBy::Stages, false); 2]);
    let served = keyed(&bed, 8);
    let (first, _) = bed.decide_asked(&engine, &served, &pool);
    assert_eq!(pair_of(&first), (1, 1));
    dispatched(&engine, &served, first.pick().expect("a pair"));
    (bed.prefills[1].in_flight, bed.decodes[1].in_flight) = (20, 20);
    bed.keys.clone_from(&both);
    let (turned, _) = bed.decide_asked(&engine, &served, &pool);
    assert_eq!(shed_of(&turned).1, "refuses-the-key");
    bed.keys.clone_from(&kept);
    let (next, _) = bed.decide_asked(&engine, &served, &pool);
    assert_eq!(pair_of(&next), (1, 1), "a served key's pins");
    assert_eq!(words(&next), [(PlacedBy::Rule, false); 2]);
}

fn manual_pairs() -> Engine {
    let settings = RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        policy: PolicySettings::Manual {
            eviction_interval_secs: 60,
            max_idle_secs: 14_400,
            assignment_mode: spec::Assignment::MinLoad,
        },
        // This case also runs in builds without admission support.
        worker_overload_protection: false,
        ..RoutingSettings::default()
    };
    let spec = settings.policy_document();
    let spec = spec.expect("the settings have a document");
    spec.validate().expect("the form validates")
}

fn verdicts(decision: &Decision) -> [SessionVerdict; 2] {
    let pick = decision.pick().expect("a pick");
    let pair = pick.targets.first().and_then(|target| target.pair);
    let pair = pair.expect("a pair");
    [pick.session_verdict, pair.decode_verdict.on(pair.decode_id)]
}

#[test]
fn an_item_turned_away_takes_back_the_claims_the_rules_assignment_made() {
    let mut engine = manual_pairs();
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(RefusesTheKey));
    }
    refold(&mut engine);
    let both = vec![Identity::hashed(11), Identity::hashed(12)];
    let kept = vec![Identity::hashed(11)];
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 5)];
    bed.prefill_classes = vec![1, 1];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 5)];
    bed.keys.clone_from(&both);
    let (new, pool) = (keyed(&bed, 7), bed.asked().1);
    let (turned, _) = bed.decide_asked(&engine, &new, &pool);
    assert_eq!(shed_of(&turned).1, "refuses-the-key");
    bed.keys.clone_from(&kept);
    (bed.prefills[0].in_flight, bed.decodes[0].in_flight) = (9, 9);
    let (next, _) = bed.decide_asked(&engine, &new, &pool);
    assert_eq!(
        pair_of(&next),
        (1, 1),
        "the key followed a pair it never reached"
    );
    let claimed = [1_001, 2_001].map(|id| SessionVerdict::Claimed(WorkerId(id)));
    assert_eq!(verdicts(&next), claimed);
    let served = keyed(&bed, 8);
    let (first, _) = bed.decide_asked(&engine, &served, &pool);
    assert_eq!(pair_of(&first), (1, 1));
    dispatched(&engine, &served, first.pick().expect("a pair"));
    (bed.prefills[1].in_flight, bed.decodes[1].in_flight) = (20, 20);
    bed.keys.clone_from(&both);
    let (turned, _) = bed.decide_asked(&engine, &served, &pool);
    assert_eq!(shed_of(&turned).1, "refuses-the-key");
    bed.keys.clone_from(&kept);
    let (next, _) = bed.decide_asked(&engine, &served, &pool);
    assert_eq!(pair_of(&next), (1, 1), "a served key's pins");
    assert_eq!(verdicts(&next), [SessionVerdict::Pinned; 2]);
}

type LaterClaims = (
    Arc<SessionTable>,
    SessionRule,
    [(Session, WorkerId); 2],
    u64,
);

#[derive(Debug)]
struct ClaimsLater(Arc<Mutex<Option<LaterClaims>>>);

impl framework::Filter for ClaimsLater {
    fn name(&self) -> &'static str {
        "claims-later"
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        if facts.session_key != Identity::hashed(12) {
            return true;
        }
        let staged = self.0.lock().expect("the staged decision").take();
        if let Some((table, rule, sides, later)) = staged {
            for (session, worker) in sides {
                let seen = table.lookup(session, later, &rule);
                assert_eq!(seen, [WorkerId(0); 2], "the key idled out");
                assert_eq!(
                    table.claim(session, seen, worker, later, &rule),
                    Claim::Made(worker)
                );
            }
        }
        false
    }
}

#[test]
fn an_item_turned_away_leaves_a_later_decisions_claims_on_both_sides() {
    let mut engine = manual_pairs();
    let rule = engine
        .bindings
        .iter()
        .find_map(|entry| entry.binding.sessions);
    let rule = rule.expect("the settings' sessions rule");
    let staged = Arc::new(Mutex::new(None));
    for profile in engine.profiles.iter_mut().map(own) {
        profile
            .filters
            .push(Box::new(ClaimsLater(Arc::clone(&staged))));
    }
    refold(&mut engine);
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 5)];
    bed.prefill_classes = vec![1, 1];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 5)];
    bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    let pool = bed.asked().1;
    let new = RequestFacts {
        now_micros: 10,
        ..keyed(&bed, 7)
    };
    let session = |phase| RequestFacts { phase, ..new }.session();
    let sides = [
        (session(Phase::Prefill), WorkerId(1_000)),
        (session(Phase::Decode), WorkerId(2_000)),
    ];
    let idle_end = rule.ttl_micros.expect("a rule whose keys idle out");
    let later = new.now_micros + idle_end + 2 * rule.sweep_micros;
    let table = Arc::clone(&engine.sessions);
    *staged.lock().expect("the staged decision") = Some((table, rule, sides, later));
    let (turned, _) = bed.decide_asked(&engine, &new, &pool);
    assert_eq!(shed_of(&turned).1, "claims-later");
    let ran = staged.lock().expect("the staged decision").is_none();
    assert!(ran, "the later decision claimed inside the pass");
    for (session, worker) in sides {
        let pins = engine.sessions.pins(session);
        assert_eq!(pins, Some([worker, WorkerId(0)]), "the later claim");
    }
}
