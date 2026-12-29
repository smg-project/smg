//! Selection classification regressions: per-profile thresholds, >64 profiles,
//! answers that state nothing, timed accounting, predictor-only hash mode, and second reads.

use super::*;
use crate::{
    document::spec::{BestParams, PickStage, ScoreSpec},
    engine::{decision::Overlap, CacheAwareBranch as B, SelectionClass, SelectionOutcome as O},
};

/// The class the pick of `decision` states; none for a decision that picked nobody.
pub(super) fn class_of(decision: &Decision) -> Option<SelectionClass> {
    decision.pick().and_then(|pick| pick.selection())
}

fn with_threshold(mut profile: ProfileSpec, threshold: f32) -> ProfileSpec {
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.threshold = Some(threshold);
        }
    }
    profile
}

fn run_decide(
    bed: &Bed,
    toks: Option<&[u32]>,
    hashes: &PromptHashes,
    seed: u64,
    run: impl FnMut(&mut RequestFacts<'_>) -> Decision,
) -> Decision {
    decide(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(hashes, seed, NOW),
        None,
        |_| toks.map(|t| TokenKey::of(Cow::Borrowed(t), 0)),
        || None,
        |_| true,
        run,
    )
}

fn decide_real(
    bed: &Bed,
    rows: &[Candidate],
    pool: &PoolFacts<'_>,
    toks: Option<&[u32]>,
    hashes: &PromptHashes,
    seed: u64,
    excluded: &[WorkerId],
) -> Decision {
    let mut scratch = Scratch::new();
    let cx = Constraints {
        excluded,
        ..Constraints::default()
    };
    run_decide(bed, toks, hashes, seed, |req| {
        bed.spec.engine().decide(req, pool, rows, &cx, &mut scratch)
    })
}

fn decide_canary(
    bed: &Bed,
    rows: &[Candidate],
    pool: &PoolFacts<'_>,
    toks: Option<&[u32]>,
    hashes: &PromptHashes,
    seed: u64,
) -> Decision {
    let mut scratch = Scratch::new();
    let cx = Constraints::default();
    run_decide(bed, toks, hashes, seed, |req| {
        bed.spec
            .engine()
            .decide_by_canary(req, pool, rows, &cx, &mut scratch)
    })
}

/// Two profiles sharing one holder table use their own deciding threshold.
#[test]
fn selection_class_uses_deciding_profile_threshold_on_shared_table() {
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let base = document.profiles.remove("cache_aware").expect("profile");
    document
        .profiles
        .insert("low".to_owned(), with_threshold(base.clone(), 0.3));
    document
        .profiles
        .insert("high".to_owned(), with_threshold(base, 0.8));
    let mut second = document.bindings[0].clone();
    document.bindings[0].profile = Some("low".into());
    document.bindings[0].matcher.prompt_tokens =
        serde_json::from_str(&format!(r#"{{"min":{}}}"#, 8 * BLOCK)).ok();
    second.profile = Some("high".into());
    document.bindings.push(second);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    assert_eq!(
        spec.engine().most_rows(),
        1,
        "profiles differing only in threshold share one table"
    );

    let (affinity, _index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, spec, 3);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };

    // Seed two blocks on one worker, then query four blocks sharing those two (0.5 share).
    let head = tokens(1_000, 2);
    let tail = tokens(500_000, 2);
    let mut four = head.clone();
    four.extend_from_slice(&tail);
    let head_h = hashed(&head);
    let four_h = hashed(&four);
    let first = decide_real(&bed, &rows, &pool, Some(&head), &head_h, 1, &[])
        .pick()
        .expect("seeded pick")
        .targets
        .first()
        .expect("target")
        .id;

    // `high` (threshold 0.8) decides the 4-block request: 0.5 <= 0.8 -> ExpectedWaitFallback.
    let others: Vec<WorkerId> = bed.ids.iter().copied().filter(|&id| id != first).collect();
    let by_high = decide_real(&bed, &rows, &pool, Some(&four), &four_h, 2, &others);
    assert_eq!(
        class_of(&by_high),
        Some(SelectionClass::new(
            B::ExpectedWaitFallback,
            O::DeepestHolder
        ))
    );

    // Reverse: holder profile has threshold 0.8, deciding profile has threshold 0.2.
    let mut rev_doc = PolicySpec::preset("cache_aware").expect("the preset");
    rev_doc.generation = 1;
    let base = rev_doc.profiles.remove("cache_aware").expect("profile");
    rev_doc
        .profiles
        .insert("high".to_owned(), with_threshold(base.clone(), 0.8));
    rev_doc
        .profiles
        .insert("low".to_owned(), with_threshold(base, 0.2));
    let mut second = rev_doc.bindings[0].clone();
    rev_doc.bindings[0].profile = Some("high".into());
    rev_doc.bindings[0].matcher.prompt_tokens =
        serde_json::from_str(&format!(r#"{{"min":{}}}"#, 8 * BLOCK)).ok();
    second.profile = Some("low".into());
    rev_doc.bindings.push(second);
    let rev_spec = AppliedSpec::validate(&rev_doc).expect("the document validates");
    assert_eq!(rev_spec.engine().most_rows(), 1);

    let (rev_affinity, _rev_index, _rev_tree) = lending_whenever();
    let rev_bed = Bed::new(rev_affinity, rev_spec, 3);
    let rev_rows = records(&rev_bed.ids);
    let _ = decide_real(&rev_bed, &rev_rows, &pool, Some(&head), &head_h, 3, &[]);
    let by_low = decide_real(&rev_bed, &rev_rows, &pool, Some(&four), &four_h, 4, &[]);
    assert_eq!(
        class_of(&by_low),
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );
}

/// A shed and a pick that states no overlap state no class, whatever was decided ahead of them,
/// and each pick that states one keeps its own, whatever is decided behind it.
#[test]
fn a_shed_and_a_pick_that_states_nothing_read_no_selection_class() {
    let (affinity, _index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, preset("cache_aware"), 3);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };
    let toks = tokens(2_000, 4);
    let hashes = hashed(&toks);

    // Seed and hit, then shed with all workers unhealthy.
    let _ = decide_real(&bed, &rows, &pool, Some(&toks), &hashes, 1, &[]);
    let hit = decide_real(&bed, &rows, &pool, Some(&toks), &hashes, 2, &[]);
    let mut unhealthy = rows.clone();
    for row in &mut unhealthy {
        row.health.healthy = false;
    }
    let shed = decide_real(&bed, &unhealthy, &pool, Some(&toks), &hashes, 3, &[]);
    assert!(shed.pick().is_none());
    assert_eq!(class_of(&shed), None, "a shed reads no class");

    // A round-robin pick states nothing, and so no class.
    let (rr_affinity, _rr_index, _rr_tree) = lending_whenever();
    let rr_bed = Bed::new(rr_affinity, preset("round_robin"), 3);
    let rr_rows = records(&rr_bed.ids);
    let rr = decide_real(&rr_bed, &rr_rows, &pool, None, &hashes, 4, &[]);
    assert_eq!(rr.pick().expect("a pick").overlap(), Overlap::NONE);
    assert_eq!(class_of(&rr), None, "a pick that states nothing reads none");

    // The next pick that states an overlap states its own class, and the hit still states its.
    let fresh = hashed(&tokens(2_500, 4));
    let missed = decide_real(&bed, &rows, &pool, None, &fresh, 5, &[]);
    assert_eq!(
        class_of(&missed),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
    assert_eq!(
        class_of(&hit),
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );
}

/// Affinity profiles at index >= 64 are classified, and non-affinity at index 64 stays silent.
#[test]
fn selection_class_classifies_affinity_profile_past_index_63() {
    let plain: ProfileSpec =
        serde_json::from_str(r#"{"filter":["healthy"],"pick":"round-robin"}"#).expect("plain");
    let aware = PolicySpec::preset("cache_aware")
        .expect("preset")
        .profiles
        .remove("cache_aware")
        .expect("profile");

    // 64 non-affinity profiles (0..63) + 1 cache-aware profile at index 64 ("z_aware").
    let mut doc = PolicySpec::preset("cache_aware").expect("preset");
    doc.generation = 1;
    let tmpl = doc.bindings[0].clone();
    doc.profiles.clear();
    doc.bindings.clear();
    for i in 0..64 {
        let name = format!("p{i:02}");
        doc.profiles.insert(name.clone(), plain.clone());
        let mut b = tmpl.clone();
        b.matcher.model = format!("other-{i}");
        b.profile = Some(name.as_str().into());
        doc.bindings.push(b);
    }
    doc.profiles.insert("z_aware".to_owned(), aware.clone());
    let mut b = tmpl.clone();
    b.matcher.model = "*".to_owned();
    b.profile = Some("z_aware".into());
    doc.bindings.push(b);
    let spec = AppliedSpec::validate(&doc).expect("65-profile spec validates");
    let (affinity, index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, spec, 3);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };
    let toks = tokens(3_000, 4);
    let hashes = hashed(&toks);
    let miss_hashes = hashed(&tokens(3_500, 4));

    // Empty holders with no token key enter `state_miss_or_slow` and fall back to `state_holders_slow`.
    let fallback = decide_real(&bed, &rows, &pool, None, &miss_hashes, 0, &[]);
    assert_eq!(
        class_of(&fallback),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );

    let missed = decide_real(&bed, &rows, &pool, Some(&toks), &hashes, 1, &[]);
    assert_eq!(
        class_of(&missed),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
    let hit = decide_real(&bed, &rows, &pool, Some(&toks), &hashes, 2, &[]);
    assert_eq!(
        class_of(&hit),
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );

    // Seed the event index so `table.holds` and `index_active` are true on profile index 64.
    let ev_prompt = prompt(3_700, 4);
    let ev_hashes = hashes_of(&ev_prompt);
    store(&index, 0, &ev_hashes);
    let ev_hit = decide_real(&bed, &rows, &pool, None, &ev_prompt, 3, &[]);
    assert_eq!(
        ev_hit.pick().expect("event hit").trace.made_under(),
        Some(64)
    );
    assert_eq!(
        class_of(&ev_hit),
        Some(SelectionClass::new(B::EventHit, O::DeepestHolder))
    );
    let ev_miss = decide_real(&bed, &rows, &pool, None, &miss_hashes, 4, &[]);
    assert_eq!(
        class_of(&ev_miss),
        Some(SelectionClass::new(B::EventMiss, O::Miss))
    );

    // Mirror: 64 affinity profiles (0..63) + non-affinity canary "z_plain" (index 64) on "a00".
    let mut mirror = PolicySpec::preset("cache_aware").expect("preset");
    mirror.generation = 1;
    mirror.profiles.clear();
    mirror.bindings.clear();
    for i in 0..64 {
        let name = format!("a{i:02}");
        mirror.profiles.insert(name.clone(), aware.clone());
        let mut b = tmpl.clone();
        b.matcher.model = format!("other-{i}");
        b.profile = Some(name.as_str().into());
        mirror.bindings.push(b);
    }
    mirror.profiles.insert("z_plain".to_owned(), plain);
    let mut b = tmpl;
    b.matcher.model = "*".to_owned();
    b.profile = Some("a00".into());
    b.canary =
        serde_json::from_value(serde_json::json!({ "profile": "z_plain", "percent": 100 })).ok();
    assert!(b.canary.is_some());
    mirror.bindings.push(b);
    let mspec = AppliedSpec::validate(&mirror).expect("mirror 65-profile spec validates");
    let (maffinity, mindex, _mtree) = lending_whenever();
    let mbed = Bed::new(maffinity, mspec, 3);
    let mrows = records(&mbed.ids);
    let d_tree = decide_canary(&mbed, &mrows, &pool, Some(&toks), &hashes, 4);
    let tree_pick = d_tree.pick().expect("canary pick");
    assert_eq!(
        tree_pick.trace.made_under(),
        Some(64),
        "canary must decide under profile index 64"
    );
    assert!(tree_pick.overlap().of > 0, "the pick states its overlap");
    assert_eq!(
        class_of(&d_tree),
        None,
        "non-affinity profile at index 64 must not be treated as affinity"
    );
    let d_miss = decide_canary(&mbed, &mrows, &pool, None, &miss_hashes, 6);
    let miss_pick = d_miss.pick().expect("canary pick");
    assert_eq!(
        miss_pick.trace.made_under(),
        Some(64),
        "canary must decide under profile index 64 on empty-holder fallback"
    );
    assert!(miss_pick.overlap().of > 0, "the pick states its overlap");
    assert_eq!(
        class_of(&d_miss),
        None,
        "non-affinity profile at index 64 must state no class on empty-holder fallback"
    );
    store(&mindex, 0, &ev_hashes);
    let d_ev = decide_canary(&mbed, &mrows, &pool, None, &ev_prompt, 8);
    let ev_pick = d_ev.pick().expect("canary event pick");
    assert_eq!(
        ev_pick.trace.made_under(),
        Some(64),
        "canary must decide under profile index 64 on event path"
    );
    assert!(ev_pick.overlap().of > 0, "the pick states its overlap");
    assert_eq!(
        class_of(&d_ev),
        None,
        "non-affinity profile at index 64 must stay silent on event path"
    );
    let d_ev_miss = decide_canary(&mbed, &mrows, &pool, None, &miss_hashes, 9);
    let ev_miss_pick = d_ev_miss.pick().expect("canary event miss pick");
    assert_eq!(ev_miss_pick.trace.made_under(), Some(64));
    assert!(ev_miss_pick.overlap().of > 0, "the pick states its overlap");
    assert_eq!(
        class_of(&d_ev_miss),
        None,
        "non-affinity profile at index 64 must stay silent on event miss fallback"
    );
}

/// Timed accounting reads every indexed holder, so spilling to a non-holder reports NonHolder.
#[test]
fn selection_class_reports_non_holder_under_timed_accounting() {
    let (affinity, index, _tree) = lending_whenever();
    let asked = prompt(4_000, 4);
    let all = hashes_of(&asked);
    store(&index, 0, &all);
    store(&index, 1, &all[..2]);
    let bed = Bed::new(affinity, accounted(Some(200)), 3);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };

    let spilled = decide_real(
        &bed,
        &rows,
        &pool,
        None,
        &asked,
        1,
        &[bed.ids[0], bed.ids[1]],
    );
    assert_eq!(
        class_of(&spilled),
        Some(SelectionClass::new(B::EventSpill, O::NonHolder))
    );
}

/// Predictor-only hash profiles classify by predicted depth and tree/predictor branch rules.
#[test]
fn selection_class_classifies_predictor_only_hash_profile_by_predicted_depth() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    let bed = Bed::new(affinity, alone_sampled_as(2, keyed_by_block), 2);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let asked = prompt(5_000, 4);

    // Miss under predictor-only hash mode reports ExpectedWaitFallback/Miss, not EventMiss.
    let missed = decide_real(&bed, &rows, &pool, None, &asked, 1, &[]);
    assert_eq!(
        class_of(&missed),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );

    // Predicted hit `(overlap: 0, predicted: 4)` reports TreeMatch/DeepestHolder.
    let predicted = decide_real(&bed, &rows, &pool, None, &asked, 2, &[]);
    assert_eq!(
        class_of(&predicted),
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );

    // Index-only overlap without any predicted placement is ignored by predictor-only profiles.
    let indexed_only = prompt(6_000, 4);
    store(&index, 0, &hashes_of(&indexed_only));
    let indexed = decide_real(&bed, &rows, &pool, None, &indexed_only, 3, &[]);
    assert_eq!(
        class_of(&indexed),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
}

/// Four hashes of a prompt of twenty blocks: 0.2 of it, under the threshold.
#[test]
fn selection_class_counts_a_match_of_every_hash_as_the_stage_does() {
    let (affinity, _, _) = hosted(false);
    let spec = alone_sampled_as(2, |mut document| {
        document.view.max_block_hashes = 4;
        keyed_by_block(document)
    });
    let seeds = HashSeeds::PLAIN;
    let long = tokens(5_000, 20);
    let asked = PromptHashes::under_document(&spec, Some(BLOCK), Some(&long), None, seeds);
    assert_eq!(hashes_of(&asked).len(), 4);
    let bed = Bed::new(affinity, spec, 2);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let class = |seed| class_of(&decide_real(&bed, &rows, &pool, None, &asked, seed, &[]));
    let miss = SelectionClass::new(B::ExpectedWaitFallback, O::Miss);
    assert_eq!(class(1), Some(miss));
    let hit = SelectionClass::new(B::TreeMatch, O::DeepestHolder);
    for seed in 2..10 {
        assert_eq!(class(seed), Some(hit), "seed {seed}");
    }
}

/// The thread still holds the word of the record it read last when a tree names the next rows.
#[test]
fn a_record_names_its_rows_as_cut_and_a_tree_never_does() {
    let cut = |bed: &Bed, toks: Option<&[u32]>, hashes: &PromptHashes| {
        let mut cut = None;
        run_decide(bed, toks, hashes, 7, |request| {
            cut = request.named.map(|rows| (rows.holders.len(), rows.cut));
            picked(0, bed.ids[0])
        });
        cut.expect("rows named")
    };
    let spec = alone_sampled_as(2, |mut document| {
        document.view.max_block_hashes = 4;
        keyed_by_block(document)
    });
    let long = tokens(5_000, 20);
    let seeds = HashSeeds::PLAIN;
    let asked = PromptHashes::under_document(&spec, Some(BLOCK), Some(&long), None, seeds);
    let recorded = Bed::new(hosted(false).0, spec, 2);
    let lent = Bed::new(lending(false).0, preset("cache_aware"), 2);
    assert_eq!(cut(&lent, Some(&long), &asked), (0, false));
    assert_eq!(cut(&recorded, None, &asked), (0, false));
    assert_eq!(cut(&recorded, None, &asked), (1, true));
    assert_eq!(cut(&lent, Some(&long), &asked), (1, false));
}

#[test]
fn superseded_predictor_only_hash_lookup_reports_expected_wait_fallback() {
    let (affinity, _, _) = hosted(false);
    let spec1 = alone_sampled_as(2, |doc| {
        let mut doc = keyed_by_block(doc);
        doc.generation = 1;
        doc.view.boundaries = vec![BLOCK, 3 * BLOCK];
        doc
    });
    let spec2 = alone_sampled_as(2, |doc| {
        let mut doc = keyed_by_block(doc);
        doc.generation = 2;
        doc.view.boundaries = vec![2 * BLOCK, 4 * BLOCK];
        doc
    });
    let (workers, ids) = pool(2);
    let rows = records(&ids);
    let (old_pool, new_pool, cold_old_pool) = (
        PoolAffinity::default(),
        PoolAffinity::default(),
        PoolAffinity::default(),
    );
    let run =
        |pool_affinity: &PoolAffinity, spec: &AppliedSpec, seed: u64, asked: &PromptHashes| {
            let pool_facts = PoolFacts {
                pool_size: 2,
                generation: spec.generation(),
                ..PoolFacts::default()
            };
            let mut scratch = Scratch::new();
            let cx = Constraints::default();
            decide(
                &affinity,
                pool_affinity,
                spec,
                &workers,
                &ids,
                &mut request(asked, seed, NOW),
                None,
                |_| None,
                || None,
                |_| true,
                |req| {
                    spec.engine()
                        .decide(req, &pool_facts, &rows, &cx, &mut scratch)
                },
            )
        };
    let asked = prompt(5_500, 4);
    assert_eq!(
        class_of(&run(&old_pool, &spec1, 1, &asked)),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
    assert_eq!(
        class_of(&run(&new_pool, &spec2, 2, &asked)),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
    assert_eq!(
        class_of(&run(&old_pool, &spec1, 3, &asked)),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
    assert_eq!(
        class_of(&run(&cold_old_pool, &spec1, 4, &asked)),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
}

/// Second-read (`name_kept`) updates the carried deepest depth without rescanning holders.
#[test]
fn selection_class_tracks_deepest_depth_across_second_read() {
    let mut doc = PolicySpec::preset("cache_aware").expect("the preset");
    doc.generation = 1;
    doc.profiles.get_mut("cache_aware").expect("profile").pick =
        PickStage::Best(BestParams { sample: 1 }).into();
    let spec = AppliedSpec::validate(&doc).expect("validates");
    let (affinity, index, _tree) = lending_whenever();
    let asked = prompt(7_000, 4);
    let all = hashes_of(&asked);
    store(&index, 0, &all);
    store(&index, 1, &all[..2]);
    let bed = Bed::new(affinity, spec, 3);
    let mut rows = records(&bed.ids);
    rows[0].health.healthy = false;
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };

    // Refuse row 0 so name_kept runs a second read and keeps row 1 (depth 2).
    let mut scratch = Scratch::new();
    let cx = Constraints::default();
    let kept = decide_hashed::<Never>(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&asked, 1, NOW),
        None,
        |_| None,
        || None,
        |_| true,
        || None,
        &|_, holders, _| Some(holders.iter().position(|h| h.row != 0)),
        Instant::now,
        |req, _| {
            bed.spec
                .engine()
                .decide(req, &pool, &rows, &cx, &mut scratch)
        },
    );
    assert_eq!(
        class_of(&kept),
        Some(SelectionClass::new(B::EventHit, O::DeepestHolder))
    );

    // Spilling past a full/second-read sample reports NotDeepest.
    rows[1].health.healthy = false;
    let spilled = decide_hashed::<Never>(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&asked, 2, NOW),
        None,
        |_| None,
        || None,
        |_| true,
        || None,
        &|_, holders, _| Some(holders.iter().position(|h| h.row != 0)),
        Instant::now,
        |req, _| {
            bed.spec
                .engine()
                .decide(req, &pool, &rows, &cx, &mut scratch)
        },
    );
    assert_eq!(
        class_of(&spilled),
        Some(SelectionClass::new(B::EventSpill, O::NotDeepest))
    );
}

/// Reclassifying or restating a reused pick drops any earlier class bits rather than ORing them.
#[test]
fn a_reused_classified_pick_keeps_no_earlier_class() {
    let (affinity, index, _tree) = lending_whenever();
    let asked = prompt(8_000, 4);
    let fresh = prompt(8_500, 4);
    store(&index, 0, &hashes_of(&asked));
    let bed = Bed::new(affinity, preset("cache_aware"), 3);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };

    let hit = decide_real(&bed, &rows, &pool, None, &asked, 1, &[]);
    assert_eq!(
        class_of(&hit),
        Some(SelectionClass::new(B::EventHit, O::DeepestHolder))
    );

    // EventHit/DeepestHolder (12) reused on an event miss (11) reads EventMiss, not 12 | 11 = 15.
    let reused_miss = run_decide(&bed, None, &fresh, 2, |_| hit);
    assert_eq!(
        class_of(&reused_miss),
        Some(SelectionClass::new(B::EventMiss, O::Miss))
    );

    // EventHit/DeepestHolder (12) reused on a tree hit (7) reads TreeMatch, not 12 | 7 = 15.
    let (tree_affinity, _tree_index, _tree) = lending_whenever();
    let tree_bed = Bed::new(tree_affinity, preset("cache_aware"), 3);
    let tree_rows = records(&tree_bed.ids);
    let toks = tokens(8_200, 4);
    let tok_hashes = hashed(&toks);
    let _ = decide_real(
        &tree_bed,
        &tree_rows,
        &pool,
        Some(&toks),
        &tok_hashes,
        3,
        &tree_bed.ids[1..],
    );
    let reused_tree = run_decide(&tree_bed, Some(&toks), &tok_hashes, 4, |_| hit);
    assert_eq!(
        class_of(&reused_tree),
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );

    // Restating a classified pick through `overlap::state` leaves no class behind.
    let mut restated = hit;
    state(
        &mut restated,
        Feed::Column(&[]),
        &request(&fresh, 5, NOW),
        16,
    );
    assert!(restated.pick().expect("pick").overlap().of > 0);
    assert_eq!(class_of(&restated), None);
}
