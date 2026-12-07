//! The cases of a canary profile that alone reads who holds a prompt: a
//! profile that is named affinity rows, behind a binding's own profile that
//! reads no affinity column. The place's one table of holders is then read
//! by the canary profile's words. A request the canary takes is named its
//! holders and its send is kept, and a request the canary leaves is named
//! none and leaves nothing.
//!
//! The classic router keeps one policy a model, so every answer here is the
//! engine's own.

use super::*;
use crate::{
    document::spec::ShadowSpec,
    engine::{
        decision::{Overlap, OverlapSource},
        framework::{Canary, Engine},
        in_process::single::tests::{keyed_by_block, recorded},
    },
};

/// The preset `live` with the cache-aware preset's profile as its
/// binding's canary, `zz-next`, for `percent` in a hundred. The index is a
/// hash index with a boundary at every block ([`keyed_by_block`]), so a
/// decision that is named its rows reads and writes the record of sent
/// prefixes.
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

/// [`holding`] less its canary and the canary's profile: the binding's own
/// profile alone, which reads no holder.
fn alone(live: &str) -> PolicySpec {
    let mut document = holding(live, 5);
    document.bindings[0].canary = None;
    document.profiles.remove("zz-next");
    document
}

/// `document` as the validator takes it.
fn taken(document: &PolicySpec) -> AppliedSpec {
    AppliedSpec::validate(document).expect("the document validates")
}

/// What the validator refuses of `document` as not in this build: the path
/// and the words, and none where it takes the document.
fn refused(document: &PolicySpec) -> Option<(String, &'static str)> {
    match AppliedSpec::validate(document) {
        Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
        Ok(_) => None,
        Err(other) => panic!("refused as {other:?}"),
    }
}

/// Every word a host reads a list's table of holders by, for the single
/// requests of [`MODEL`]: the cap of each list, the ruling of the warming
/// rows as a decision applies it and as the pool reads it, the record the
/// pool keeps, the accounting time, whether a pick states its overlap, and
/// the three readings of the record.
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

/// Whether the canary of the document's one binding alone reads who holds
/// a prompt.
fn holds_alone(engine: &Engine) -> bool {
    engine.canary_at(0).is_some_and(Canary::holds_alone)
}

/// One request of the prompt `tokens` under `seed`, sent to its first
/// target and served there: the profile it was decided under, the place it
/// went to and what its pick states that worker holds of the prompt.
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

/// A miss, as a pick states it: none of the request's blocks held.
fn miss(overlap: Overlap) {
    assert_ne!(overlap.of, 0, "a miss is stated of the request's blocks");
    let none = Overlap {
        of: overlap.of,
        ..Overlap::NONE
    };
    assert_eq!(overlap, none);
}

/// A hit of the whole prompt, as a pick states it behind the miss `first`
/// of the same prompt: every block held, by the record of sent prefixes.
fn held_whole(first: Overlap) -> Overlap {
    Overlap {
        blocks: first.of,
        source: OverlapSource::Predictor,
        ..first
    }
}

/// The seeds a share of `percent` takes where `canary` says so, and the
/// seeds it leaves otherwise, in their order.
fn seeds(canary: bool, percent: u8) -> impl Iterator<Item = u64> {
    (0..).filter(move |&seed| drawn(seed, percent) == canary)
}

/// The place's holders are the canary profile's. Every word a host reads
/// its table of holders by is that profile's, as where the same profile is
/// the binding's own: the cap, the ruling, the record, the accounting time
/// and whether a pick states its overlap. With the canary off its binding
/// the place reads no holder.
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

/// A request the canary takes is named its holders, and its send is kept:
/// the prompt's next request goes back to the worker that was sent it, and
/// its pick states that the worker holds all of it. A request the canary
/// leaves is the binding's own profile's, which reads no holder. It is
/// named none, its pick states nothing, and nothing is kept of where its
/// prompt went: the record holds no worker behind it, so the canary's next
/// request of that prompt reads a miss. The canary's profile learns of the
/// sends it decided, and of every other prompt from the workers' cache
/// events alone.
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

    // The canary's first request of a prompt reads a miss, and is kept.
    let first: Vec<u32> = (0..256).collect();
    let (under, holder, said) = by_canary(&first);
    assert_eq!(under, Some(NEXT));
    miss(said);
    let all = held_whole(said);
    assert_eq!(by_canary(&first), (Some(NEXT), holder, all));

    // A request the canary leaves is named none, of a prompt the record
    // holds and of one it does not.
    let other: Vec<u32> = (10_000..10_256).collect();
    for tokens in [&first, &other, &other, &other, &other] {
        let (under, _, said) = by_own(tokens);
        assert_eq!((under, said), (Some(LIVE), Overlap::NONE));
    }

    // Nothing was kept of those: the canary's first request of the other
    // prompt reads a miss, and its own prompt is still its holder's.
    let (under, _, said) = by_canary(&other);
    assert_eq!(under, Some(NEXT));
    miss(said);
    assert_eq!(by_canary(&first), (Some(NEXT), holder, all));
}

/// The lookup's own entry serves a caller that brings its whole decision.
/// Such a decision asks no canary: the binding's own profile decides every
/// request of the place, and it reads no holder. So the entry names no
/// request of such a place its holders, of a prompt the record holds for
/// the canary too. Where the same profile is the binding's own, the entry
/// names the worker that was sent the prompt.
#[test]
fn the_lookups_own_entry_names_no_holder_at_the_place_of_such_a_canary() {
    let prompt: Vec<u32> = (0..256).collect();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));

    // The canary of every request: its send is kept, and the entry reads
    // none of it.
    let engine = InProcess::new(taken(&holding("least_load", 100)));
    let (under, holder, said) = sent(&engine, &members, &prompt, 1);
    assert_eq!(under, Some(NEXT));
    miss(said);
    let all = held_whole(said);
    assert_eq!(sent(&engine, &members, &prompt, 2), (under, holder, all));
    assert_eq!(recorded(&engine, &list, &prompt), [0; 4]);

    // The same profile as the binding's own, over a list of its own.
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

/// Nothing turns for a canary that was taken before: one whose profile
/// reads no holder behind a profile that is named rows, and one that is
/// named as its binding's profile is. The place's holders stay the
/// binding's own profile's, by every word, and such a canary does not hold
/// alone. A request the canary takes is named the rows of the binding's
/// own profile there and its send is kept, so the binding's own profile
/// sends the prompt's next request back to that worker.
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

/// A canary that alone reads the holders is put in force on a running
/// engine, and taken out again. Under the document before it the place
/// reads no holder. Behind the apply that names the canary, the first
/// request the canary takes is named its holders and its send is kept: the
/// next goes back to that worker. Behind the apply that takes the canary
/// out, the place reads no holder again.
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

    // The canary of every request, in force behind the first document.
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

    // The canary taken out: the place reads no holder.
    let without = numbered(alone("least_load"), 3);
    let applied = engine.apply(without);
    applied.expect("a number above the standing one");
    unread(4);
}

/// Such a canary stands beside no shadow. On its own binding the shadow
/// would be asked beside a request the canary leaves, by a form that names
/// every request its holders. On another binding of the model, a shadow
/// that is named rows of its own has its pool keep the record of sent
/// prefixes for it alone: a model keeps one record under one bound, and the
/// canary's sends are live entries of it. The validator refuses the canary
/// by its own path in both, and takes it beside such a shadow of a binding
/// that shares no model with its own.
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

    // A second binding of the prefill phase, whose shadow is a copy of the
    // canary's profile: named rows of its own behind a profile that reads
    // none, with the record kept for it alone.
    let mut other = holding("least_load", 5);
    let copy = other.profiles["zz-next"].clone();
    other.profiles.insert("zz-shadow".into(), copy);
    let mut shadowed = other.bindings[0].clone();
    shadowed.canary = None;
    shadowed.matcher.phase = vec![Phase::Prefill];
    shadowed.shadow = Some(ShadowSpec::Profile("zz-shadow".into()));
    other.bindings[0].matcher.phase = vec![Phase::Single];
    other.bindings.push(shadowed);
    assert_eq!(refused(&other), beside);
    // The two bindings share no model: each model keeps a record of its
    // own.
    other.bindings[0].matcher.model = "m*".into();
    other.bindings[1].matcher.model = "n*".into();
    assert_eq!(refused(&other), None);
}
