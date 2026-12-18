use super::*;

/// A different cap or no live named rows can require separate shadow rows if the pool's
/// warm-up rule and record allow it. A shadow reading no column drops live named rows.
#[test]
fn a_shadow_reads_its_live_rows_only_where_it_would_be_handed_them() {
    use crate::document::spec::{
        AffinitySource, BestParams, PickStage, PrefixAffinityParams, ProfileSpec, ScoreStage,
        WarmupSliceParams,
    };
    type Turn<'a> = &'a dyn Fn(&mut ProfileSpec);
    let rows = |live: &str, shadow: &str, turn: Turn<'_>| {
        let mut document = PolicySpec::preset(live).expect("a preset");
        let next = PolicySpec::preset(shadow).expect("a preset");
        let profile = next.profiles.into_values().next();
        let mut profile = profile.expect("the preset's profile");
        turn(&mut profile);
        document.profiles.insert("second".into(), profile);
        document.bindings[0].shadow = Some(spec::ShadowSpec::Profile("second".into()));
        let engine = document.validate().expect("a binding with a shadow");
        let due = engine.shadow_for("m", Phase::Single);
        due.map(|(at, rows)| (rows, engine.shadow_cap_at(at)))
    };
    let as_it_is = |_: &mut ProfileSpec| {};
    let sample = |profile: &mut ProfileSpec| {
        profile.pick = PickStage::Best(BestParams { sample: 8 }).into();
    };
    let ruling = |profile: &mut ProfileSpec| {
        let slice = WarmupSliceParams {
            weight: 8.0,
            secs: Some(120),
            ..WarmupSliceParams::default()
        };
        profile.score[0] = ScoreStage::WarmupSlice(slice).into();
    };
    // The prefix stage reads the record of sent prefixes alone.
    let record = |profile: &mut ProfileSpec| {
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        profile.score[1] = ScoreStage::PrefixAffinity(prefix).into();
    };
    // The prefix stage reads the index of cache events alone.
    let index = |profile: &mut ProfileSpec| {
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Index),
            ..PrefixAffinityParams::default()
        };
        profile.score[1] = ScoreStage::PrefixAffinity(prefix).into();
    };
    let (aware, least) = ("cache_aware", "least_load");
    let cases: [(&str, &str, Turn<'_>, ShadowRows, u32); 10] = [
        (aware, aware, &as_it_is, ShadowRows::Same, 16),
        (aware, aware, &record, ShadowRows::Apart, 16),
        (aware, aware, &index, ShadowRows::Apart, 16),
        (least, "random", &as_it_is, ShadowRows::Same, 0),
        (aware, aware, &sample, ShadowRows::Own, 8),
        (aware, aware, &ruling, ShadowRows::Apart, 16),
        (least, aware, &as_it_is, ShadowRows::Own, 16),
        (least, aware, &ruling, ShadowRows::Own, 16),
        (least, aware, &record, ShadowRows::Own, 16),
        (aware, least, &as_it_is, ShadowRows::Unnamed, 0),
    ];
    for (live, shadow, turn, wanted, cap) in cases {
        assert_eq!(
            rows(live, shadow, turn),
            Some((wanted, cap)),
            "{shadow} behind {live}"
        );
    }
}

/// Conflicting warm-up windows force full columns. Sent-prefix readers need the same
/// source as the live reader. Index counts are present in every fill.
#[test]
fn a_shadow_that_reads_the_record_in_a_column_is_asked_under_its_live_profiles_source() {
    use AffinitySource::{Index, Merged, Predictor};

    use crate::document::spec::{
        AffinitySource, PrefixAffinityParams, ScoreStage, WarmupSliceParams,
    };
    let whole = |source: AffinitySource| {
        let preset = PolicySpec::preset("cache_aware").expect("a preset");
        let profile = preset.profiles.into_values().next();
        let mut profile = profile.expect("the preset's profile");
        let slice = WarmupSliceParams {
            weight: 8.0,
            secs: Some(120),
            ..WarmupSliceParams::default()
        };
        profile.score.push(ScoreStage::WarmupSlice(slice).into());
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(source),
            ..PrefixAffinityParams::default()
        };
        profile.score[1] = ScoreStage::PrefixAffinity(prefix).into();
        profile
    };
    let rows = |live: AffinitySource, shadow: AffinitySource| {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset");
        document.profiles = [
            ("cache_aware".to_owned(), whole(live)),
            ("second".to_owned(), whole(shadow)),
        ]
        .into();
        document.bindings[0].shadow = Some(spec::ShadowSpec::Profile("second".into()));
        let engine = document.validate().expect("a binding with a shadow");
        assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 0);
        engine.shadow_for("m", Phase::Single).map(|(_, rows)| rows)
    };
    let cases = [
        (Merged, Merged, ShadowRows::Same),
        (Predictor, Predictor, ShadowRows::Same),
        (Merged, Predictor, ShadowRows::Apart),
        (Predictor, Merged, ShadowRows::Apart),
        (Index, Merged, ShadowRows::Apart),
        (Index, Predictor, ShadowRows::Apart),
        (Merged, Index, ShadowRows::Same),
        (Predictor, Index, ShadowRows::Same),
    ];
    for (live, shadow, wanted) in cases {
        assert_eq!(
            rows(live, shadow),
            Some(wanted),
            "{shadow:?} behind {live:?}"
        );
    }
}

/// A sample can fill the cap. If filters reject the entire sample, different row tests
/// can change which rows are named. Without sampling these profiles share rows.
#[test]
fn a_shadow_of_other_filters_is_named_rows_of_its_own_under_a_sample() {
    use crate::{
        document::spec::{BestParams, PickStage, ProfileSpec, ShadowSpec},
        stages::registry::StageRegistry,
    };
    /// The default requires the whole view, so no filters run before rows are named.
    #[derive(Debug)]
    struct Whole;
    impl Filter for Whole {
        fn name(&self) -> &'static str {
            "whole"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }
    type Turn<'a> = &'a dyn Fn(&mut ProfileSpec);
    let mut catalog = StageRegistry::builtin();
    let added = catalog.filter("whole", || Box::new(Whole));
    added.expect("a free name");
    let built = |sample: u32, both: Turn<'_>, shadow: Turn<'_>| {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset");
        let live = document.profiles.values_mut().next();
        let live = live.expect("the preset's profile");
        live.pick = match sample {
            0 => "best".into(),
            sample => PickStage::Best(BestParams { sample }).into(),
        };
        both(live);
        let mut second = live.clone();
        shadow(&mut second);
        document.profiles.insert("second".into(), second);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("second".into()));
        let engine = document.validate_in(&catalog, &[]);
        engine.expect("a binding with a shadow")
    };
    // Hosts applying row tests under any cap need `shadow_held_alike` even without sampling.
    let rows = |sample: u32, both: Turn<'_>, shadow: Turn<'_>| {
        let engine = built(sample, both, shadow);
        let due = engine.shadow_for("m", Phase::Single);
        due.map(|(at, rows)| (rows, engine.shadow_held_alike(at)))
    };
    let as_it_is = |_: &mut ProfileSpec| {};
    let whole = |profile: &mut ProfileSpec| profile.filter.push("whole".into());
    // The preset's first filter refuses the rows that are not ready.
    let first_gone = |profile: &mut ProfileSpec| {
        profile.filter.remove(0);
    };
    // The preset's last filter refuses the rows a request tried.
    let fewer = |profile: &mut ProfileSpec| {
        profile.filter.pop();
    };
    // The engine cannot assume separately called filters agree, even for the same rule.
    let ruled = |profile: &mut ProfileSpec| {
        let rule = r#"{"has-room":{"used":{"candidate.in_flight":1},"capacity_per_worker":8}}"#;
        profile
            .filter
            .push(serde_json::from_str(rule).expect("a rule"));
    };
    let cases: [(u32, Turn<'_>, Turn<'_>, ShadowRows, bool); 8] = [
        (16, &as_it_is, &as_it_is, ShadowRows::Same, true),
        (16, &as_it_is, &fewer, ShadowRows::Own, false),
        (16, &as_it_is, &ruled, ShadowRows::Own, false),
        (16, &ruled, &as_it_is, ShadowRows::Own, false),
        (0, &ruled, &as_it_is, ShadowRows::Same, false),
        (0, &as_it_is, &fewer, ShadowRows::Same, false),
        // With no early filtering on either side, the filters can differ.
        (16, &whole, &first_gone, ShadowRows::Same, true),
        // Dropping `Whole` enables early filtering on the shadow alone.
        (16, &whole, &fewer, ShadowRows::Own, false),
    ];
    for (at, (sample, both, shadow, wanted, alike)) in cases.into_iter().enumerate() {
        let wanted = Some((wanted, alike));
        assert_eq!(rows(sample, both, shadow), wanted, "pairing {at}");
    }
    // Match the validator's mark for the plain ring. Even identical filters need
    // matching key marks for the tests to agree.
    let mut marked = built(16, &as_it_is, &as_it_is);
    marked.places_by_key(0);
    assert!(!marked.shadow_held_alike(0), "the live profile alone");
    marked.places_by_key(1);
    assert!(marked.shadow_held_alike(0), "both under the mark");
}

/// Even with sent-prefix scorers alone, a filter or picker can require tree holders.
/// The comparison cannot see the index kind and may separate identical rows on a hash index.
#[test]
fn a_shadow_of_another_reading_of_its_holders_is_named_rows_of_its_own() {
    use crate::{
        document::spec::{
            AffinitySource, PrefixAffinityParams, ProfileSpec, ScoreStage, ShadowSpec,
        },
        stages::registry::StageRegistry,
    };
    #[derive(Debug)]
    struct ReadsHolders;
    impl Filter for ReadsHolders {
        fn name(&self) -> &'static str {
            "reads-holders"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn needs(&self) -> Needs {
            Needs {
                affinity: true,
                events: true,
                token_hashes: true,
                ..Needs::default()
            }
        }
    }
    type Turn<'a> = &'a dyn Fn(&mut ProfileSpec);
    let mut catalog = StageRegistry::builtin();
    let added = catalog.filter("reads-holders", || Box::new(ReadsHolders));
    added.expect("a free name");
    let rows = |both: Turn<'_>, shadow: Turn<'_>| {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset");
        let live = document.profiles.values_mut().next();
        let live = live.expect("the preset's profile");
        // Disable sampling to isolate the holder requirement from the filter comparison.
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        live.score[1] = ScoreStage::PrefixAffinity(prefix).into();
        live.pick = "best".into();
        both(live);
        let mut second = live.clone();
        shadow(&mut second);
        document.profiles.insert("second".into(), second);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("second".into()));
        let engine = document.validate_in(&catalog, &[]);
        let engine = engine.expect("a binding with a shadow");
        engine.shadow_for("m", Phase::Single).map(|(_, rows)| rows)
    };
    let as_it_is = |_: &mut ProfileSpec| {};
    let reads = |profile: &mut ProfileSpec| profile.filter.push("reads-holders".into());
    assert_eq!(rows(&as_it_is, &as_it_is), Some(ShadowRows::Same));
    assert_eq!(rows(&reads, &as_it_is), Some(ShadowRows::Same));
    // When only one profile needs index holders, no caller builds the shadow's separate
    // rows, so the shadow counts as skipped.
    assert_eq!(rows(&as_it_is, &reads), Some(ShadowRows::Own));
    let drops = |profile: &mut ProfileSpec| {
        profile.filter.pop();
    };
    assert_eq!(rows(&reads, &drops), Some(ShadowRows::Own));
}

/// The pool uses the shadow's warm-up rule if the live profile has none and the shadow
/// needs its own rows.
#[test]
fn a_pool_is_ruled_for_its_shadow_where_the_live_profile_rules_by_none() {
    let aware = PolicySpec::preset("cache_aware").expect("a preset");
    let second = aware.profiles.values().next();
    let second = second.expect("the preset's profile").clone();
    let aware = aware.validate().expect("the preset validates");
    let rule = aware.warm_up_rule_for("m", Phase::Single);
    assert!(rule.is_some());
    assert_eq!(aware.pool_rule_for("m", Phase::Single), rule);

    let mut document = PolicySpec::preset("least_load").expect("a preset");
    let alone = document.validate().expect("the preset validates");
    assert_eq!(alone.pool_rule_for("m", Phase::Single), None);
    document.profiles.insert("second".into(), second);
    document.bindings[0].shadow = Some(spec::ShadowSpec::Profile("second".into()));
    let engine = document.validate().expect("a binding with a shadow");
    assert_eq!(engine.warm_up_rule_for("m", Phase::Single), None);
    assert_eq!(engine.pool_rule_for("m", Phase::Single), rule);
}

/// Here the pool keeps the shadow's sent-prefix record only if the live profile has
/// no named rows and reads no record, and the shadow needs its own rows.
#[test]
fn a_pool_keeps_the_record_for_its_shadow_where_the_live_profile_is_named_no_row() {
    use crate::document::spec::{
        AffinitySource, PrefixAffinityParams, ScoreStage, ShadowSpec, WarmupSliceParams,
    };
    let aware = PolicySpec::preset("cache_aware").expect("a preset");
    let second = aware.profiles.values().next();
    let second = second.expect("the preset's profile").clone();
    let aware = aware.validate().expect("the preset validates");
    // The preset gives index holders priority over sent prefixes.
    assert_eq!(aware.pool_record_for("m", Phase::Single), Some(false));

    let mut document = PolicySpec::preset("least_load").expect("a preset");
    let alone = document.validate().expect("the preset validates");
    assert_eq!(alone.pool_record_for("m", Phase::Single), None);
    document.profiles.insert("second".into(), second.clone());
    document.bindings[0].shadow = Some(ShadowSpec::Profile("second".into()));
    let engine = document.validate().expect("a binding with a shadow");
    assert!(!engine.reads_sent_for("m", Phase::Single));
    assert_eq!(engine.pool_record_for("m", Phase::Single), Some(false));

    // With `Predictor`, sent prefixes take priority.
    let mut by_record = second;
    let prefix = PrefixAffinityParams {
        weight: 4.0,
        source: Some(AffinitySource::Predictor),
        ..PrefixAffinityParams::default()
    };
    by_record.score[1] = ScoreStage::PrefixAffinity(prefix).into();
    document.profiles.insert("second".into(), by_record);
    let engine = document.validate().expect("a binding with a shadow");
    assert_eq!(engine.pool_record_for("m", Phase::Single), Some(true));

    // Even with no named rows, a live reader sets the record source. A shadow needing
    // a different source is skipped.
    let aware = PolicySpec::preset("cache_aware").expect("a preset");
    let live = aware.profiles.into_values().next();
    let mut live = live.expect("the preset's profile");
    let slice = WarmupSliceParams {
        weight: 1.0,
        secs: Some(7),
        ..WarmupSliceParams::default()
    };
    live.score.push(ScoreStage::WarmupSlice(slice).into());
    document.profiles.insert("live".into(), live.clone());
    let unread = document.bindings[0].profile.replace("live".into());
    let engine = document.validate().expect("a live profile named no row");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 0);
    assert_eq!(engine.pool_record_for("m", Phase::Single), Some(false));
    let rows = engine.shadow_for("m", Phase::Single);
    assert_eq!(rows.map(|(_, rows)| rows), Some(ShadowRows::Apart));

    // As a shadow, the same profile needs a record that this live column lacks.
    document.profiles.insert("second".into(), live);
    document.bindings[0].profile = unread;
    let engine = document.validate().expect("a shadow named no row");
    assert_eq!(engine.pool_record_for("m", Phase::Single), None);
    let rows = engine.shadow_for("m", Phase::Single);
    assert_eq!(rows.map(|(_, rows)| rows), Some(ShadowRows::Apart));
}

/// Use [`Binding::matches`] as the reference for overlap between these patterns.
#[test]
fn two_bindings_share_a_model_where_one_id_matches_both() {
    let binding = |model: &str| Binding {
        model: model.into(),
        ..single_binding()
    };
    let ids: Vec<String> = (1..=4u32)
        .flat_map(|len| (0..1u32 << len).map(move |bits| (len, bits)))
        .map(|(len, bits)| {
            let letter = |at| if bits >> at & 1 == 0 { 'a' } else { 'b' };
            (0..len).map(letter).collect()
        })
        .collect();
    let patterns = [
        "*", "a*", "ab*", "b*", "*a", "*ba", "*b", "a", "ab", "ba", "b",
    ];
    for one in patterns {
        for other in patterns {
            let (one, other) = (binding(one), binding(other));
            let both =
                |id: &String| one.matches(id, Phase::Single) && other.matches(id, Phase::Single);
            assert_eq!(
                one.shares_a_model(&other),
                ids.iter().any(both),
                "{} and {}",
                one.model,
                other.model
            );
        }
    }
}

#[test]
fn shadow_needs_join_the_matching_bindings_live_needs() {
    let mut document = PolicySpec::preset("least_load").expect("a preset");
    let mut next = PolicySpec::preset("cache_aware").expect("a preset");
    let mut profile = next
        .profiles
        .remove("cache_aware")
        .expect("the affinity profile");
    profile.pick = spec::PickStage::Best(spec::BestParams { sample: 13 }).into();
    document.profiles.insert("second".into(), profile);
    document.bindings[0].shadow = Some(spec::ShadowSpec::Profile("second".into()));
    let engine = document
        .validate()
        .expect("a binding with affinity in its shadow");
    assert!(!engine.profiles()[0].needs().affinity);
    assert!(engine.needs_for("m", Phase::Single).affinity);
    assert!(engine.needs_for_phase(Phase::Single).affinity);
    assert!(engine.needs_for("m", Phase::Decode).affinity);
    assert!(engine.needs_for_phase(Phase::Decode).affinity);
    let rows = engine.needs_rows();
    assert_eq!(rows.len(), PHASES.len());
    assert!(rows
        .iter()
        .all(|(model, _, needs)| *model == "*" && needs.affinity));
    assert_eq!(engine.named_by[1].cap, 13);
}

#[derive(Debug)]
struct LastKept;

impl Lifecycle for LastKept {}

impl Picker for LastKept {
    fn name(&self) -> &'static str {
        "last-kept"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if let Some(&row) = kept.last() {
            out.push(target_of(&candidates[row as usize]));
        }
    }
}

/// The prefill shadow sees prefills with partners. The decode shadow is restricted to
/// partners of the live prefill, even if the prefill shadow chose differently.
#[test]
fn a_pairs_side_is_decided_once_more_over_the_rows_its_live_side_saw() {
    let profile = |name: &str, picker: Box<dyn Picker>| Profile {
        name: name.into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker,
    };
    let engine = |shadow: Option<u16>, decode_shadow: Option<u16>| {
        let binding = Binding {
            shadow,
            decode_shadow,
            ..pair_binding()
        };
        let profiles = vec![
            profile("live", Box::new(FirstKept)),
            profile("prefill-next", Box::new(LastKept)),
            profile("decode-next", Box::new(LastKept)),
        ];
        Engine::new(profiles, vec![binding], 1, Needs::default())
    };
    // The first prefill pairs with the first two decodes, the second
    // with the third alone, and the last with none.
    let of_class = |position, pair_class| Candidate {
        pair_class,
        ..candidate(position, 0)
    };
    let prefills = [of_class(0, 1), of_class(1, 2), of_class(2, 3)];
    let decodes = [of_class(0, 1), of_class(1, 1), of_class(2, 2)];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let both = engine(Some(1), Some(2));
    let live = both.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let pick = live.pick().expect("a pair");
    let first = pick.targets.first().expect("the pair's first target");
    let decode = first.pair.map(|pair| pair.decode_position);
    assert_eq!((first.position, decode), (0, Some(0)));
    let word = both.shadow_for("m", Phase::Prefill);
    assert_eq!(word, Some((0, ShadowRows::Sides)));
    let mut side = |engine: &Engine, side| {
        let shadow = engine.shadow_side(
            0,
            side,
            &facts,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        );
        shadow.map(|shadow| lead(&shadow))
    };
    assert_eq!(side(&both, PairSide::Prefill), Some(Some(1)));
    assert_eq!(side(&both, PairSide::Decode), Some(Some(1)));
    let decode_alone = engine(None, Some(2));
    assert_eq!(side(&decode_alone, PairSide::Prefill), None);
    assert_eq!(side(&decode_alone, PairSide::Decode), Some(Some(1)));
    assert!(decode_alone.shadows_side(0, PairSide::Decode));
    assert!(!decode_alone.shadows_side(0, PairSide::Prefill));
    // A later decode shadow uses the held prefill's partners.
    let call = RequestFacts {
        phase: Phase::Decode,
        ..facts
    };
    let mut later = |engine: &Engine, held: (WorkerId, u32)| {
        let shadow = engine.shadow_decode_later(
            0,
            &call,
            &pool,
            pools,
            held,
            None,
            &cx,
            &mut scratch,
            &|_| None,
        );
        shadow.map(|shadow| lead(&shadow))
    };
    assert_eq!(later(&both, (prefills[0].id, 0)), Some(Some(1)));
    assert_eq!(later(&both, (prefills[1].id, 1)), Some(Some(2)));
    assert_eq!(
        later(&both, (prefills[1].id, 99)),
        Some(Some(2)),
        "stale position falls back by id"
    );
    assert_eq!(
        later(&both, (WorkerId::default(), 0)),
        None,
        "the prefill left"
    );
    let prefill_alone = engine(Some(1), None);
    assert_eq!(
        later(&prefill_alone, (prefills[0].id, 0)),
        None,
        "not named"
    );
    // A duplicate prefill ID at row 0 must not hide the held prefill at row 1.
    let mut dup_prefills = prefills;
    dup_prefills[0].id = dup_prefills[1].id;
    let dup_pools = PairPools {
        prefills: &dup_prefills,
        ..pools
    };
    let dup = both.shadow_decode_later(
        0,
        &call,
        &pool,
        dup_pools,
        (dup_prefills[1].id, 1),
        None,
        &cx,
        &mut scratch,
        &|_| None,
    );
    assert_eq!(dup.map(|shadow| lead(&shadow)), Some(Some(2)));
    assert_eq!(engine(None, None).shadow_for("m", Phase::Prefill), None);
}

/// The live scope closes before the shadow runs. Rechecking this decode filter would
/// reject every partner, so the prefill shadow must reuse the classes saved in scratch.
#[test]
fn a_pair_sides_shadow_asks_no_stage_of_a_live_profile_again() {
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Debug)]
    struct WhileOpen(Arc<AtomicBool>);

    impl Filter for WhileOpen {
        fn name(&self) -> &'static str {
            "while-open"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            self.0.load(Ordering::Relaxed)
        }
    }

    let open = Arc::new(AtomicBool::new(true));
    let live = Profile {
        name: "live".into(),
        filters: vec![Box::new(WhileOpen(Arc::clone(&open)))],
        scorers: Vec::new(),
        picker: Box::new(FirstKept),
    };
    let next = |name: &str| Profile {
        name: name.into(),
        filters: Vec::new(),
        scorers: Vec::new(),
        picker: Box::new(LastKept),
    };
    let binding = Binding {
        shadow: Some(1),
        decode_shadow: Some(2),
        ..pair_binding()
    };
    let profiles = vec![live, next("prefill-next"), next("decode-next")];
    let engine = Engine::new(profiles, vec![binding], 1, Needs::default());
    let of_class = |position, pair_class| Candidate {
        pair_class,
        ..candidate(position, 0)
    };
    let prefills = [of_class(0, 1), of_class(1, 2)];
    let decodes = [of_class(0, 1), of_class(1, 1), of_class(2, 2)];
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pools = PairPools {
        prefills: &prefills,
        decodes: &decodes,
        ..PairPools::default()
    };
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let decided = engine.decide_pair(&facts, &pool, pools, &cx, &cx, &mut scratch);
    let pick = decided.pick().expect("a pair");
    open.store(false, Ordering::Relaxed);
    let mut side = |side| {
        let shadow = engine.shadow_side(
            0,
            side,
            &facts,
            &pool,
            pools,
            &cx,
            &cx,
            pick,
            &mut scratch,
            &|_| None,
        );
        shadow.map(|shadow| lead(&shadow))
    };
    assert_eq!(side(PairSide::Prefill), Some(Some(1)));
    assert_eq!(side(PairSide::Decode), Some(Some(1)));
}

/// Reads the index column without a warm-up rule or a sent-prefix record.
fn by_index() -> spec::ProfileSpec {
    use crate::document::spec::{AffinitySource, PrefixAffinityParams, ScoreStage};
    let aware = PolicySpec::preset("cache_aware").expect("a preset");
    let profile = aware.profiles.into_values().next();
    let mut profile = profile.expect("the preset's profile");
    let prefix = PrefixAffinityParams {
        weight: 4.0,
        source: Some(AffinitySource::Index),
        ..PrefixAffinityParams::default()
    };
    profile.score = vec![
        ScoreStage::PrefixAffinity(prefix).into(),
        "least-load".into(),
    ];
    profile
}

fn decode_shadowed_document(decode: &str, shadow: spec::ProfileSpec) -> PolicySpec {
    use crate::document::spec::ShadowSpec;
    let document = PolicySpec::pair_presets("least_load", decode);
    let mut document = document.expect("the stock presets");
    document.profiles.insert("decode-next".into(), shadow);
    let sides = [("decode".to_owned(), "decode-next".to_owned())];
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.into()));
    document
}

fn decode_shadowed(decode: &str, shadow: spec::ProfileSpec) -> Engine {
    let document = decode_shadowed_document(decode, shadow);
    document.validate().expect("a pair with a decode shadow")
}

/// The shadow's needs affect only its side so that pool can fill the required column.
#[test]
fn a_pair_sides_shadow_joins_its_needs_to_the_sides() {
    let alone = PolicySpec::pair_presets("least_load", "least_load");
    let alone = alone.expect("the stock presets").validate();
    let alone = alone.expect("the pair document");
    assert!(!alone.reads_for("m", Phase::Decode).0.affinity);
    let engine = decode_shadowed("least_load", by_index());
    assert!(
        !engine.side_apart(0, PairSide::Decode),
        "the shadow is asked"
    );
    assert!(engine.reads_for("m", Phase::Decode).0.affinity);
    assert!(engine.needs_for_phase(Phase::Decode).affinity);
    assert!(!engine.reads_for("m", Phase::Prefill).0.affinity);
}

/// Pair sides get columns without named rows. A shadow needing a different warm-up rule
/// or record stays configured but is skipped. A shadow reading no column can still run.
#[test]
fn a_pair_sides_shadow_of_another_column_is_not_asked() {
    let preset = |name: &str| {
        let preset = PolicySpec::preset(name).expect("a preset");
        let profile = preset.profiles.into_values().next();
        profile.expect("the preset's profile")
    };
    let apart = |decode: &str, shadow: spec::ProfileSpec| {
        let engine = decode_shadowed(decode, shadow);
        assert!(engine.shadows_side(0, PairSide::Decode), "named");
        assert!(!engine.side_apart(0, PairSide::Prefill), "not named");
        engine.side_apart(0, PairSide::Decode)
    };
    assert!(apart("least_load", preset("cache_aware")));
    assert!(!apart("least_load", by_index()));
    assert!(!apart("least_load", preset("least_load")));
    assert!(!apart("cache_aware", preset("cache_aware")));
    assert!(apart("cache_aware", by_index()));
    assert!(!apart("cache_aware", preset("least_load")));
}
