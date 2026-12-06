//! The holders a decision is named: a worker whose events hold no block,
//! the record's holders ahead of the index's and the cap they fill, every
//! holder under a temperature or a decay, a naming that stands whole where
//! each is refused, a list past one word of workers, a deeper holder of
//! another list, and a holder lowered to what its groups serve.

use super::*;

/// Three workers publish no blocks on their cache event streams.
/// The lightest worker takes the cold prompt. All 39 repeats stay there
/// after it becomes the heaviest worker.
#[test]
fn a_worker_that_asks_for_events_and_publishes_none_keeps_its_prompt() {
    use crate::engine::view::LoadRow;

    let (affinity, _, index) = hosted(true);
    let bed = Bed::new(affinity, recorded("cache_aware"), 3);
    let index = index.expect("the cache index");
    for worker in &bed.workers {
        let number = index.intern_worker(worker.url()).expect("a worker number");
        assert_eq!(index.worker_block_count(number), 0);
    }

    let asked = prompt(1_000, 8);
    let mut rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    for turn in 0..40 {
        let now = NOW + turn * 20_000;
        let loads = if turn == 0 { [0, 1, 1] } else { [2, 0, 0] };
        for (row, running) in rows.iter_mut().zip(loads) {
            row.load = Some(LoadRow {
                running,
                ..LoadRow::default()
            });
            row.load_sampled_at_micros = now;
        }

        let decision = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, now),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                bed.spec
                    .engine()
                    .decide(facts, &pool, &rows, &Constraints::default(), &mut scratch)
            },
        );
        let pick = decision.pick().expect("a pick");
        let target = pick.targets.first().expect("a target");
        assert_eq!(target.id, bed.ids[0], "turn {turn}");
    }
}

/// Under a source that reads the record alone the record's holders are
/// named first, and where they fill the profile's sample the index is not
/// asked. The decision is named the worker the prefix was sent to, though
/// the index holds the whole request for another, and it still goes to
/// that other worker where the filters refuse the named one.
#[test]
fn a_cap_the_records_holders_fill_is_not_read_past() {
    use crate::document::spec::{AffinitySource, BestParams, PickStage, ScoreSpec};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the profile");
    profile.pick = PickStage::Best(BestParams { sample: 1 }).into();
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Predictor);
        }
    }
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("the document validates");

    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 0, &hashes_of(&asked));
    let bed = Bed::new(affinity, spec, 2);
    let mut facts = request(&asked, 0, NOW);
    let first = bed.decide(&facts, Some(1)).expect("rows");
    assert_eq!(first.holders, [(0, 4, 0)]);

    let mut rows = records(&bed.ids);
    rows[1].health.healthy = false;
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let decision = decide(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut facts,
        None,
        |_| None,
        || None,
        |_| true,
        |facts| {
            assert_eq!(
                facts.named.expect("rows").holders,
                &[AffinityHolder {
                    row: 1,
                    overlap_blocks: 0,
                    predicted_blocks: 4,
                }]
            );
            bed.spec.engine().decide(
                facts,
                &pool,
                &rows,
                &Constraints::default(),
                &mut Scratch::new(),
            )
        },
    );
    let pick = decision.pick().expect("a healthy worker");
    assert_eq!(pick.targets.first().expect("a target").id, bed.ids[0]);

    // The index was not asked again: a lookup empties its answer first,
    // even under a cap of zero, and the first decision's answer stands.
    with_buffers(|buffers| {
        assert_eq!(buffers.kept.len(), 1, "the first index answer survives");
    });
}

/// Under a hash index and a source that reads the record alone, the
/// record's holders are named ahead of the index's, and the index is asked
/// in the room they leave. Where the record names fewer holders than the
/// profile's sample and the index holds the request for another worker,
/// each holder stands in the naming once: the record is not read again
/// behind the index.
#[test]
fn a_record_named_ahead_is_not_named_again_behind_the_index() {
    use crate::document::spec::{AffinitySource, BestParams, PickStage, ScoreSpec};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the profile");
    profile.pick = PickStage::Best(BestParams { sample: 3 }).into();
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Predictor);
        }
    }
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("the document validates");
    assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 3);

    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 0, &hashes_of(&asked));
    let bed = Bed::new(affinity, spec, 3);
    // The pick writes the record: the prefix was sent to the second worker.
    let first = bed.decide(&request(&asked, 0, NOW), Some(1)).expect("rows");
    assert_eq!(first.holders, [(0, 4, 0)]);
    // One holder of the record and one of the index, under a sample of
    // three: the room left is not filled by the record a second time.
    assert_eq!(bed.holders(&asked, NOW), [(0, 4, 0), (1, 0, 4)]);
}

/// Under a temperature the prefix stage weighs every holder of the request,
/// and under a decay it decays every one, as the classic policy reads each
/// holder under a selection temperature and under a decay. The stage says
/// so, and its profile keeps the preset's sample with no cap on the rows
/// named: over a pool with more holders than sixteen the index names every
/// one of them, the shallower ones too. With neither the sample caps the
/// rows named, and the sixteen deepest are named.
#[test]
fn under_a_temperature_or_a_decay_every_holder_is_named_past_the_presets_sample() {
    use crate::document::spec::ScoreSpec;

    let cache_aware = |temperature: Option<f32>, decay: Option<f32>| {
        let mut document = PolicySpec::preset("cache_aware").expect("the preset");
        document.generation = 1;
        let profile = document
            .profiles
            .get_mut("cache_aware")
            .expect("the profile");
        for stage in &mut profile.score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                (prefix.temperature, prefix.decay) = (temperature, decay);
            }
        }
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let asked = prompt(1_000, 8);
    let hashes = hashes_of(&asked);
    // Twenty workers hold the whole prompt and twenty its first half.
    let named = |spec: AppliedSpec| {
        let (affinity, _, index) = hosted(true);
        let index = index.expect("the index");
        for row in 0..40 {
            let held = if row < 20 { 8 } else { 4 };
            store(&index, row, &hashes[..held]);
        }
        Bed::new(affinity, spec, 40).holders(&asked, NOW)
    };
    let depths = |holders: &[(u32, u32, u32)]| {
        let of = |depth| holders.iter().filter(|holder| holder.1 == depth).count();
        (of(8), of(4))
    };

    let plain = cache_aware(None, None);
    assert_eq!(plain.engine().sample_for(MODEL, Phase::Single), 16);
    assert_eq!(plain.engine().affinity_rows_cap(MODEL, Phase::Single), 16);
    assert_eq!(depths(&named(plain)), (16, 0));

    for (temperature, decay) in [(Some(1.0), None), (None, Some(0.5)), (Some(1.0), Some(0.5))] {
        let weighed = cache_aware(temperature, decay);
        assert_eq!(weighed.engine().sample_for(MODEL, Phase::Single), 16);
        let cap = weighed.engine().affinity_rows_cap(MODEL, Phase::Single);
        assert_eq!(
            cap,
            u32::MAX,
            "the sample stands, and every holder is named"
        );
        assert_eq!(depths(&named(weighed)), (20, 20));
    }
}

/// A naming is made once a decision, ahead of its filters. The holders the
/// record names under a hash index stand in it by row, each with its depth,
/// and they stand whole where the filters refuse every worker. The model
/// has no index here, so the record alone names.
#[test]
fn a_naming_the_record_fills_stands_whole_where_every_holder_is_refused() {
    use crate::document::spec::{BestParams, PickStage};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the profile");
    profile.pick = PickStage::Best(BestParams { sample: 2 }).into();
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("the document validates");
    assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 2);

    let (affinity, _, _) = hosted(false);
    let asked = prompt(1_000, 4);
    let bed = Bed::new(affinity, spec, 2);
    for row in 0..2 {
        bed.decide(&request(&asked, 0, NOW), Some(row))
            .expect("rows");
    }

    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let named_when = |healthy| {
        let mut rows = records(&bed.ids);
        for row in &mut rows {
            row.health.healthy = healthy;
        }
        let mut holders = Vec::new();
        let decision = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 0, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                for holder in facts.named.expect("rows").holders {
                    holders.push((holder.row, holder.overlap_blocks, holder.predicted_blocks));
                }
                bed.spec.engine().decide(
                    facts,
                    &pool,
                    &rows,
                    &Constraints::default(),
                    &mut Scratch::new(),
                )
            },
        );
        assert_eq!(
            decision.pick().is_some(),
            healthy,
            "only healthy workers pass"
        );
        holders
    };

    let first = named_when(true);
    assert_eq!(first, [(0, 0, 4), (1, 0, 4)]);
    assert_eq!(named_when(false), first);
}

/// A list of more workers than one word of a mask holds is read whole.
/// Under no sample each of seventy workers is named by the record, and by
/// the index alone once its events arrived and the table is read again.
#[test]
fn a_pool_past_one_word_of_workers_is_read_whole() {
    const WORKERS: usize = 70;

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the profile");
    profile.pick = "best".into();
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("the document validates");

    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    for at in 0..WORKERS {
        index.intern_worker(&address(at)).expect("a worker number");
    }
    let bed = Bed::new(affinity, spec, WORKERS);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    for at in 0..WORKERS {
        bed.decide(&facts, Some(at as u32)).expect("rows");
    }

    let predicted: Vec<_> = (0..WORKERS).map(|at| (at as u32, 0, 4)).collect();
    assert_eq!(bed.holders(&asked, NOW), predicted);

    let hashes = hashes_of(&asked);
    for at in 0..WORKERS {
        store(&index, at, &hashes);
    }
    assert_eq!(
        bed.holders(&asked, NOW),
        predicted,
        "the standing table still names the predictions"
    );
    let indexed: Vec<_> = (0..WORKERS).map(|at| (at as u32, 4, 0)).collect();
    assert_eq!(bed.holders(&asked, NOW + SECOND), indexed);
}

/// A list is named the deepest holder among its own workers: a worker of
/// another list that was sent more of the request hides no shorter prefix
/// a worker of this list was sent.
#[test]
fn a_worker_outside_the_list_hides_no_shorter_prefix_inside_it() {
    let (affinity, _, _) = hosted(false);
    let both = Bed::new(affinity, recorded("cache_aware"), 2);
    let four = prompt(1_000, 4);
    let three = prompt(1_000, 3);
    both.decide(&request(&four, 7, NOW), Some(0));
    both.decide(&request(&three, 7, NOW), Some(1));
    assert_eq!(both.holders(&four, NOW), [(0, 0, 4)], "the deeper holder");

    // The second worker alone, as another list of the model: the model's
    // one record holds what both workers were sent.
    let alone = Bed {
        workers: both.workers[1..].to_vec(),
        ids: both.ids[1..].to_vec(),
        pool: PoolAffinity::default(),
        ..both
    };
    assert_eq!(
        alone.holders(&four, NOW),
        [(0, 0, 3)],
        "its own three blocks"
    );
}

/// A profile whose prefix stage reads the record alone is named the
/// record's holders ahead of the index's: at a sample of one the worker
/// the prefix was sent to, and at two the index's holder beside it.
#[test]
fn a_source_that_reads_the_record_alone_names_its_holders_first() {
    use crate::document::spec::{AffinitySource, BestParams, PickStage, ScoreSpec};

    let spec = |sample| {
        let mut document = PolicySpec::preset("cache_aware").expect("the preset");
        let profile = document
            .profiles
            .get_mut("cache_aware")
            .expect("the preset's profile");
        for stage in &mut profile.score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
                params.source = Some(AffinitySource::Predictor);
            }
        }
        profile.pick = PickStage::Best(BestParams { sample }).into();
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("the document validates")
    };

    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 0, &hashes_of(&asked));
    let facts = request(&asked, 0, NOW);

    let one = Bed::new(affinity, spec(1), 2);
    one.decide(&facts, Some(1));
    let named = one.decide(&facts, None).expect("rows at cap one");
    assert_eq!(
        named.holders,
        [(1, 0, 4)],
        "the recorded worker takes the slot"
    );

    let two = Bed {
        pool: PoolAffinity::default(),
        spec: spec(2),
        ..one
    };
    let named = two.decide(&facts, None).expect("rows at cap two");
    assert_eq!(named.holders, [(0, 4, 0), (1, 0, 4)]);
}

/// Where a worker keeps cache groups, each holder is lowered to what its
/// groups can serve, by the index crate's own rule, before the deepest are
/// kept. A holder lowered below another loses its place to it, and a holder
/// lowered to nothing leaves.
#[test]
fn a_holder_is_lowered_to_what_its_groups_serve_before_the_deepest_are_kept() {
    let index = ChainIndex::new();
    let request = [1u64, 2, 3];
    // Workers 0, 1 and 2 hold the three blocks and worker 3 holds two.
    for (at, depth) in [3usize, 3, 3, 2].into_iter().enumerate() {
        store(&index, at, &request[..depth]);
    }
    let all = numbers(&index, 4);
    let groups = GroupViews::new();
    // Worker 1's state group keeps the request's first block alone.
    let first = groups.get_or_create(all[1]);
    first.learn(1, Some(GroupKind::State), 0);
    first.main_stored(None, &named(&request));
    first.group_stored(1, &[named(&request)[0].0]);
    // Worker 2's keeps a block of another prompt and none of the request.
    let other = groups.get_or_create(all[2]);
    other.learn(1, Some(GroupKind::State), 0);
    other.main_stored(None, &named(&request));
    other.main_stored(None, &named(&[9]));
    other.group_stored(1, &[named(&[9])[0].0]);

    // What the index crate's rule says each worker serves of its depth.
    let contents: Vec<ContentHash> = request.iter().map(|&hash| ContentHash(hash)).collect();
    let prefixes = request_prefix_hashes(&contents);
    let served = |at: usize, depth: u32| {
        let view = groups.get(all[at]);
        view.map_or(depth, |view| {
            view.cap(&prefixes, depth, BLOCK as usize).depth
        })
    };
    let serves = [served(0, 3), served(1, 3), served(2, 3), served(3, 2)];
    assert_eq!(serves, [3, 1, 0, 2]);

    let within = naming(&all);
    let lookup = |cap: usize| {
        let mut kept = vec![(u32::MAX, 0)];
        let mut below = |_: u32| 0u32;
        deepest_within_groups(
            &index, &groups, &request, BLOCK, &within, cap, &mut below, &mut kept,
        );
        kept.sort_unstable();
        kept
    };
    // Every holder its groups leave a block, at the depth they serve.
    assert_eq!(lookup(16), [(all[0], 3), (all[1], 1), (all[3], 2)]);
    // The deepest two behind the lowering: worker 1 is as deep as worker 0
    // in the index, and worker 3 takes its place.
    assert_eq!(lookup(2), [(all[0], 3), (all[3], 2)]);
    assert_eq!(lookup(1), [(all[0], 3)]);
    // A worker the mask does not name is no holder.
    let mut kept = Vec::new();
    let mut below = |_: u32| 0u32;
    deepest_within_groups(
        &index,
        &groups,
        &request,
        BLOCK,
        &naming(&all[1..]),
        16,
        &mut below,
        &mut kept,
    );
    kept.sort_unstable();
    assert_eq!(kept, [(all[1], 1), (all[3], 2)]);

    // Holders a host scored itself are lowered and kept by the same rule.
    let scores = index.find_matches(&contents, false).scores;
    let mut scored = vec![(u32::MAX, 0)];
    deepest_of_within_groups(
        scores,
        &groups,
        &request,
        BLOCK,
        &within,
        2,
        &mut below,
        &mut scored,
    );
    scored.sort_unstable();
    assert_eq!(scored, lookup(2));

    // The chain a thread keeps is made anew for each request, and a deeper
    // holder extends the chain a shallower one made: a second request, whose
    // first block differs, held two blocks deep and three, the shallower
    // holder handed first. Each holder's state group keeps its last block
    // alone, so it is served its depth only under that request's own chain.
    let second = [7u64, 2, 3];
    store(&index, 4, &second);
    store(&index, 5, &second[..2]);
    let more = numbers(&index, 6);
    let (deep, shallow) = (more[4], more[5]);
    let chain = request_prefix_hashes(&second.map(ContentHash));
    for (number, depth) in [(deep, 3u32), (shallow, 2)] {
        let view = groups.get_or_create(number);
        view.learn(1, Some(GroupKind::State), 0);
        view.main_stored(None, &named(&second[..depth as usize]));
        view.group_stored(1, &[chain[depth as usize - 1]]);
        assert_eq!(view.cap(&chain, depth, BLOCK as usize).depth, depth);
    }
    deepest_of_within_groups(
        [(shallow, 2), (deep, 3)],
        &groups,
        &second,
        BLOCK,
        &naming(&[deep, shallow]),
        16,
        &mut below,
        &mut kept,
    );
    kept.sort_unstable();
    let mut wanted = [(deep, 3), (shallow, 2)];
    wanted.sort_unstable();
    assert_eq!(kept, wanted);

    // Of the depth the cap cuts, the draw says who stays. Workers 0 and 3
    // serve both of the request's first two blocks, and the cap leaves one.
    let cut = |drawn: u32| {
        let mut kept = Vec::new();
        let mut below = |_: u32| drawn;
        deepest_within_groups(
            &index,
            &groups,
            &request[..2],
            BLOCK,
            &within,
            1,
            &mut below,
            &mut kept,
        );
        kept
    };
    let mut both = [cut(0), cut(1)].concat();
    both.sort_unstable();
    assert_eq!(both, [(all[0], 2), (all[3], 2)]);
}
