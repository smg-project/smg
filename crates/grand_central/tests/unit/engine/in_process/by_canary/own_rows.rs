//! When only the canary reads affinity rows, its profile governs the shared holder table.
//! Only its own sends enter the sent-prefix record here. It learns about other prompts
//! solely from worker cache events. The classic router has just one policy per model, so
//! every answer here is the engine's own.

use super::*;
use crate::{
    document::spec::ShadowSpec,
    engine::{
        decision::{Overlap, OverlapSource},
        framework::{Canary, Engine},
        in_process::single::tests::{keyed_by_block, recorded},
    },
};

/// A hash boundary at every block lets decisions given affinity rows read and update the
/// sent-prefix record.
fn holding(live: &str, percent: u8) -> PolicySpec {
    let mut document = PolicySpec::preset(live).expect("a built-in preset");
    let aware = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.view = aware.view.clone();
    document.index = aware.index.clone();
    let profile = aware.profiles.into_values().next();
    document
        .profiles
        .insert("zz-next".into(), profile.expect("the preset's profile"));
    let share = serde_json::json!({ "profile": "zz-next", "percent": percent });
    document.bindings[0].canary = serde_json::from_value(share).ok();
    assert!(document.bindings[0].canary.is_some());
    document.generation = 1;
    keyed_by_block(document)
}

fn alone(live: &str) -> PolicySpec {
    let mut document = holding(live, 5);
    document.bindings[0].canary = None;
    document.profiles.remove("zz-next");
    document
}

fn taken(document: &PolicySpec) -> AppliedSpec {
    AppliedSpec::validate(document).expect("the document validates")
}

fn refused(document: &PolicySpec) -> Option<(String, &'static str)> {
    match AppliedSpec::validate(document) {
        Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
        Ok(_) => None,
        Err(other) => panic!("refused as {other:?}"),
    }
}

/// Compare both the decision's and the pool's view of the holder table for single requests.
fn words(engine: &Engine) -> impl PartialEq + std::fmt::Debug {
    let (model, phase) = (MODEL, Phase::Single);
    (
        engine.affinity_rows_cap(model, phase),
        engine.warm_up_rule_for(model, phase),
        engine.pool_rule_for(model, phase),
        engine.pool_record_for(model, phase),
        engine.accounting_for(model, phase),
        engine.profile_reads_affinity(model, phase),
        [
            engine.reads_sent_for(model, phase),
            engine.reads_sent_alone_for(model, phase),
            engine.reads_tree_alone_for(model, phase),
        ],
    )
}

fn holds_alone(engine: &Engine) -> bool {
    engine.canary_at(0).is_some_and(Canary::holds_alone)
}

/// Returns the deciding profile, first target's position and overlap reported by the pick.
fn sent(
    engine: &InProcess,
    members: &PublishedList,
    tokens: &[u32],
    seed: u64,
) -> (Option<u16>, u32, Overlap) {
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut asked = stated(seed, None);
    hashes.write_to(&mut asked.facts);
    let asks = Asks::of(asked, Some(members));
    let now = Instant::now();
    let mut guard =
        DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let under = guard.decision().trace().made_under();
    let overlap = guard.decision().pick().expect("a pick").overlap();
    let target = guard.take(0).expect("the first target");
    guard.dispatched(now);
    guard.completed(
        &Outcome {
            side: Side::Single,
            served: target.id,
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            tokens_in: 0,
            tokens_out: 0,
            duration_micros: 0,
            tokens_cached: 0,
        },
        now,
    );
    (under, target.position, overlap)
}

fn miss(overlap: Overlap) {
    assert_ne!(overlap.of, 0, "a miss is stated of the request's blocks");
    let none = Overlap {
        of: overlap.of,
        ..Overlap::NONE
    };
    assert_eq!(overlap, none);
}

/// Use the same prompt's initial miss to size a full hit in the sent-prefix record.
fn held_whole(first: Overlap) -> Overlap {
    Overlap {
        blocks: first.of,
        source: OverlapSource::Predictor,
        ..first
    }
}

/// Enumerate seeds in order for the selected side of the percentage split.
fn seeds(canary: bool, percent: u8) -> impl Iterator<Item = u64> {
    (0..).filter(move |&seed| drawn(seed, percent) == canary)
}

/// Holder settings must match those for the same cache-aware profile serving as the live one.
#[test]
fn the_place_of_a_canary_that_alone_reads_the_holders_answers_by_the_canarys_profile() {
    let mut own = PolicySpec::preset("cache_aware").expect("a built-in preset");
    own.generation = 1;
    let own = taken(&keyed_by_block(own));
    let held = words(own.engine());
    assert_ne!(own.engine().affinity_rows_cap(MODEL, Phase::Single), 0);
    for live in ["least_load", "round_robin", "random"] {
        let spec = taken(&holding(live, 5));
        assert!(holds_alone(spec.engine()), "{live}");
        assert_eq!(words(spec.engine()), held, "{live}");
        let plain = taken(&alone(live));
        let engine = plain.engine();
        assert_eq!(engine.affinity_rows_cap(MODEL, Phase::Single), 0, "{live}");
        assert_eq!(engine.pool_record_for(MODEL, Phase::Single), None, "{live}");
        let reads = engine.profile_reads_affinity(MODEL, Phase::Single);
        assert!(!reads, "{live}");
    }
}

#[test]
fn a_canary_that_alone_reads_the_holders_is_named_them_and_a_request_it_leaves_is_named_none() {
    let engine = InProcess::new(taken(&holding("least_load", 50)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (mut takes, mut leaves) = (seeds(true, 50), seeds(false, 50));
    let mut by_canary = |tokens: &[u32]| {
        let seed = takes.next().expect("a seed the canary takes");
        sent(&engine, &members, tokens, seed)
    };
    let mut by_own = |tokens: &[u32]| {
        let seed = leaves.next().expect("a seed the canary leaves");
        sent(&engine, &members, tokens, seed)
    };

    let first: Vec<u32> = (0..256).collect();
    let (under, holder, said) = by_canary(&first);
    assert_eq!(under, Some(NEXT));
    miss(said);
    let all = held_whole(said);
    assert_eq!(by_canary(&first), (Some(NEXT), holder, all));

    // The live profile gets no holder rows even for a recorded prompt.
    let other: Vec<u32> = (10_000..10_256).collect();
    for tokens in [&first, &other, &other, &other, &other] {
        let (under, _, said) = by_own(tokens);
        assert_eq!((under, said), (Some(LIVE), Overlap::NONE));
    }

    let (under, _, said) = by_canary(&other);
    assert_eq!(under, Some(NEXT));
    miss(said);
    assert_eq!(by_canary(&first), (Some(NEXT), holder, all));
}

/// A caller supplying the whole decision bypasses the canary. Lookup follows the binding's
/// own profile even when the canary gets 100% of routed requests.
#[test]
fn the_lookups_own_entry_names_no_holder_at_the_place_of_such_a_canary() {
    let prompt: Vec<u32> = (0..256).collect();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));

    let engine = InProcess::new(taken(&holding("least_load", 100)));
    let (under, holder, said) = sent(&engine, &members, &prompt, 1);
    assert_eq!(under, Some(NEXT));
    miss(said);
    let all = held_whole(said);
    assert_eq!(sent(&engine, &members, &prompt, 2), (under, holder, all));
    assert_eq!(recorded(&engine, &list, &prompt), [0; 4]);

    let mut own = PolicySpec::preset("cache_aware").expect("a built-in preset");
    own.generation = 1;
    let engine = InProcess::new(taken(&keyed_by_block(own)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (under, holder, said) = sent(&engine, &members, &prompt, 1);
    assert_eq!(under, Some(LIVE));
    let mut held = [0; 4];
    held[holder as usize] = u32::from(said.of);
    assert_eq!(recorded(&engine, &list, &prompt), held);
}

/// When the binding supplies affinity rows, it records even a canary send whose profile
/// reads no holders. The binding can reuse that worker on the next request.
#[test]
fn a_canary_that_reads_what_its_binding_is_handed_leaves_the_holders_to_the_binding() {
    let aware = || {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        keyed_by_block(document)
    };
    let held = taken(&aware());
    let held = words(held.engine());
    let own = aware().profiles.into_values().next();
    let own = own.expect("the preset's profile");
    let none = PolicySpec::preset("least_load").expect("a built-in preset");
    let none = none.profiles.into_values().next();
    let none = none.expect("the preset's profile");
    for (shape, next) in [("reads none", none), ("named alike", own)] {
        let mut document = aware();
        document.profiles.insert("zz-next".into(), next);
        let share = serde_json::json!({ "profile": "zz-next", "percent": 50 });
        document.bindings[0].canary = serde_json::from_value(share).ok();
        assert!(document.bindings[0].canary.is_some());
        let spec = taken(&document);
        assert!(!holds_alone(spec.engine()), "{shape}");
        assert_eq!(words(spec.engine()), held, "{shape}");

        let engine = InProcess::new(spec);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let (mut takes, mut leaves) = (seeds(true, 50), seeds(false, 50));
        let prompt: Vec<u32> = (0..256).collect();
        let seed = takes.next().expect("a seed the canary takes");
        let (under, holder, said) = sent(&engine, &members, &prompt, seed);
        assert_eq!(under, Some(NEXT), "{shape}");
        miss(said);
        let seed = leaves.next().expect("a seed the canary leaves");
        assert_eq!(
            sent(&engine, &members, &prompt, seed),
            (Some(LIVE), holder, held_whole(said)),
            "{shape}"
        );
    }
}

#[test]
fn a_later_document_puts_the_canarys_holders_in_force_and_takes_them_out() {
    let numbered = |mut document: PolicySpec, number: u64| {
        document.generation = number;
        taken(&document)
    };
    let engine = InProcess::new(numbered(alone("least_load"), 1));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let prompt: Vec<u32> = (0..256).collect();
    let unread = |seed: u64| {
        let (under, _, said) = sent(&engine, &members, &prompt, seed);
        assert_eq!((under, said), (Some(LIVE), Overlap::NONE), "seed {seed}");
        assert_eq!(recorded(&engine, &list, &prompt), [0; 4], "seed {seed}");
    };
    unread(1);

    let with = numbered(holding("least_load", 100), 2);
    engine.apply(with).expect("a number above the standing one");
    let (under, holder, said) = sent(&engine, &members, &prompt, 2);
    assert_eq!(under, Some(NEXT));
    miss(said);
    let all = held_whole(said);
    assert_eq!(
        sent(&engine, &members, &prompt, 3),
        (Some(NEXT), holder, all)
    );

    let without = numbered(alone("least_load"), 3);
    let applied = engine.apply(without);
    applied.expect("a number above the standing one");
    unread(4);
}

/// A shadow on this binding would expose holders even for requests the canary skips.
#[test]
fn a_canary_that_alone_reads_the_holders_stands_beside_no_shadow() {
    let beside = Some((
        "bindings[0].canary.profile".to_owned(),
        "a canary profile that reads affinity rows of its own beside a shadow",
    ));
    let mut own = holding("least_load", 5);
    assert_eq!(refused(&own), None);
    let turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    let turns = turns.profiles.into_values().next();
    own.profiles
        .insert("turns".into(), turns.expect("the preset's profile"));
    own.bindings[0].shadow = Some(ShadowSpec::Profile("turns".into()));
    assert_eq!(refused(&own), beside);

    // A shadow with its own rows can't share the model's one bounded record with live canary sends.
    let mut other = holding("least_load", 5);
    let copy = other.profiles["zz-next"].clone();
    other.profiles.insert("zz-shadow".into(), copy);
    let mut shadowed = other.bindings[0].clone();
    shadowed.canary = None;
    shadowed.matcher.model = "m*".into();
    shadowed.shadow = Some(ShadowSpec::Profile("zz-shadow".into()));
    other.bindings[0].matcher.model = "*x".into();
    other.bindings.push(shadowed);
    assert_eq!(refused(&other), beside);
    // Disjoint models have separate records.
    other.bindings[0].matcher.model = "m*".into();
    other.bindings[1].matcher.model = "n*".into();
    assert_eq!(refused(&other), None);
}
