use super::*;

/// A host names rows for the live profile, by its cap, its warm-up
/// ruling and the record of sent prefixes. A shadow reads them where
/// its own profile would be named the same, and reads the view
/// without them where that profile reads no column. It is named rows
/// of its own where it differs by its cap, or the live profile is
/// named none, and the pool's ruling and record are its own. Behind
/// a live profile that is named no row the record is the shadow's,
/// whatever it reads a request's holders from. It is not asked
/// anywhere else.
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
    // Each pairing's word, and the shadow profile's own cap beside it.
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

/// Two profiles that are named no row read the column whole, and a pool
/// fills the column's count of sent prefixes for the live profile, by that
/// profile's source. So a shadow that reads the record there is asked
/// where the live profile reads it by the same source, and nowhere else.
/// One that reads no record reads the live decision's column whatever the
/// live profile reads: the index's count stands in every fill.
///
/// Each profile here holds two warm-up stages of different rulings, so it
/// is named no row.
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

/// A naming that fills its cap is held to its profile's own test of a
/// row: a shadow of other filters than its live profile's would be
/// named other rows where a full cap is refused whole. Under a sample
/// such a shadow is named rows of its own. So is one whose filters
/// are asked by a call each: no two such tests are known to be one.
/// Under no sample no cap fills, and the shadow reads its live
/// decision's rows whatever its filters. Two profiles whose filters
/// are asked of no row share one naming whatever their filters: no
/// test reads past either's cap. One such profile beside one whose
/// filters are asked does not.
///
/// Whether the two are held to one test is a word of its own, for a host
/// that holds a naming to its profile's test under any cap
/// ([`Engine::shadow_held_alike`]). It says yes for two profiles of the
/// same filters of the engine's own, and for two whose filters are
/// asked of no row, whatever those filters. Of two profiles the engine
/// asks by its own filters it says no where they differ by one, under
/// no sample too. It says no for two whose filters are asked by a call
/// each, two of one rule among them. The key's mark is a part of the
/// test: a profile under it and one that is not are held apart.
#[test]
fn a_shadow_of_other_filters_is_named_rows_of_its_own_under_a_sample() {
    use crate::{
        document::spec::{BestParams, PickStage, ProfileSpec, ShadowSpec},
        stages::registry::StageRegistry,
    };
    /// A filter that is shown the whole view: the default word. The
    /// engine asks its profile's filters of no row ahead of a naming.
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
    // The shadow's word, and whether the two profiles are held alike.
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
    // A rule of the document is a stage of its own: the engine folds
    // its profile into no one test.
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
        // Two profiles of one rule: each is asked by a call a filter.
        (16, &ruled, &as_it_is, ShadowRows::Own, false),
        (0, &ruled, &as_it_is, ShadowRows::Same, false),
        (0, &as_it_is, &fewer, ShadowRows::Same, false),
        // Neither profile's filters are asked of a row: both namings
        // stand as made, whatever the filters.
        (16, &whole, &first_gone, ShadowRows::Same, true),
        // The live profile's are not, and its shadow's are: the
        // shadow drops the filter that is shown the whole view.
        (16, &whole, &fewer, ShadowRows::Own, false),
    ];
    for (at, (sample, both, shadow, wanted, alike)) in cases.into_iter().enumerate() {
        let wanted = Some((wanted, alike));
        assert_eq!(rows(sample, both, shadow), wanted, "pairing {at}");
    }
    // The key's mark, set by hand as the validator sets it for the plain
    // ring's shape: the two profiles of one set of filters are held alike
    // with both under the mark or neither, and apart with one.
    let mut marked = built(16, &as_it_is, &as_it_is);
    marked.places_by_key(0);
    assert!(!marked.shadow_held_alike(0), "the live profile alone");
    marked.places_by_key(1);
    assert!(marked.shadow_held_alike(0), "both under the mark");
}

/// Two profiles whose scorers read sent prefixes alone are named the
/// same rows where both read their holders in a tree alone, or neither
/// does. Under a tree index the index is asked for the one a filter or a
/// picker of which reads its holders, and not for the other. So a shadow
/// that parts from its live profile by that word alone is named rows of
/// its own, which no caller builds for a shadow: its decision is counted
/// as skipped. The test knows no model's kind of index. Under a hash
/// index the two would be named the same rows, and the shadow is
/// skipped there too.
#[test]
fn a_shadow_of_another_reading_of_its_holders_is_named_rows_of_its_own() {
    use crate::{
        document::spec::{
            AffinitySource, PrefixAffinityParams, ProfileSpec, ScoreStage, ShadowSpec,
        },
        stages::registry::StageRegistry,
    };
    /// A filter that declares that it reads a request's holders from
    /// the cache events, and keeps every row.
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
        // The prefix stage reads the record of sent prefixes alone. Under
        // no sample no cap fills: the two namings are held to no test.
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
    // Neither reads the index's holders, then both: one naming.
    assert_eq!(rows(&as_it_is, &as_it_is), Some(ShadowRows::Same));
    assert_eq!(rows(&reads, &as_it_is), Some(ShadowRows::Same));
    // The shadow alone reads them, then the live profile alone.
    assert_eq!(rows(&as_it_is, &reads), Some(ShadowRows::Own));
    let drops = |profile: &mut ProfileSpec| {
        profile.filter.pop();
    };
    assert_eq!(rows(&reads, &drops), Some(ShadowRows::Own));
}

/// A pool has one ruling of its warming rows: the live profile's, and
/// where that profile rules by none and its shadow is named rows of
/// its own, the shadow profile's.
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

/// A pool keeps one record of sent prefixes: the live profile's, and
/// where that profile is named no row and its shadow is named rows of
/// its own, the shadow profile's. A document that names no such
/// shadow keeps none there.
#[test]
fn a_pool_keeps_the_record_for_its_shadow_where_the_live_profile_is_named_no_row() {
    use crate::document::spec::{
        AffinitySource, PrefixAffinityParams, ScoreStage, ShadowSpec, WarmupSliceParams,
    };
    let aware = PolicySpec::preset("cache_aware").expect("a preset");
    let second = aware.profiles.values().next();
    let second = second.expect("the preset's profile").clone();
    let aware = aware.validate().expect("the preset validates");
    // The preset reads each worker by what it has: the index's
    // holders keep their place ahead of the record's.
    assert_eq!(aware.pool_record_for("m", Phase::Single), Some(false));

    let mut document = PolicySpec::preset("least_load").expect("a preset");
    let alone = document.validate().expect("the preset validates");
    assert_eq!(alone.pool_record_for("m", Phase::Single), None);
    document.profiles.insert("second".into(), second.clone());
    document.bindings[0].shadow = Some(ShadowSpec::Profile("second".into()));
    let engine = document.validate().expect("a binding with a shadow");
    assert!(!engine.reads_sent_for("m", Phase::Single));
    assert_eq!(engine.pool_record_for("m", Phase::Single), Some(false));

    // A shadow that reads the record alone is named its holders
    // ahead of the index's.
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

    // A live profile that is named no row and reads the record keeps
    // it by its own word: here two warm-up stages of different
    // windows leave it the column whole. A shadow that reads the
    // record another way is not named rows of its own beside it.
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

    // That profile as the shadow of one that reads no record: its
    // pool keeps none, so the shadow is not asked over a column that
    // lacks the record it would read live.
    document.profiles.insert("second".into(), live);
    document.bindings[0].profile = unread;
    let engine = document.validate().expect("a shadow named no row");
    assert_eq!(engine.pool_record_for("m", Phase::Single), None);
    let rows = engine.shadow_for("m", Phase::Single);
    assert_eq!(rows.map(|(_, rows)| rows), Some(ShadowRows::Apart));
}

/// Two bindings share a model where one id matches both patterns, as
/// [`Binding::matches`] reads each: by every id of one to four
/// letters.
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

/// Hands the last survivor alone.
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

/// A pair's side is decided once more by its shadow profile, over the
/// rows its live side decided over. The prefill's shadow reads the
/// prefills that have a partner. The decode's shadow reads the
/// partners of the live pair's prefill: a decode that pairs with
/// another prefill alone is never its pick. A side the binding names
/// no shadow for is not asked, and a pair that names none has no
/// word for the door.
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
    // The last prefill with a partner: never the one with none.
    assert_eq!(side(&both, PairSide::Prefill), Some(Some(1)));
    // The last partner of the live prefill: never the third decode.
    assert_eq!(side(&both, PairSide::Decode), Some(Some(1)));
    let decode_alone = engine(None, Some(2));
    assert_eq!(side(&decode_alone, PairSide::Prefill), None);
    assert_eq!(side(&decode_alone, PairSide::Decode), Some(Some(1)));
    assert!(decode_alone.shadows_side(0, PairSide::Decode));
    assert!(!decode_alone.shadows_side(0, PairSide::Prefill));
    // A decode decided after its prefill: its shadow reads the
    // partners of the prefill that is held, whichever the first
    // decision's shadow took.
    let call = RequestFacts {
        phase: Phase::Decode,
        ..facts
    };
    let mut later = |engine: &Engine, held: WorkerId| {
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
    assert_eq!(later(&both, prefills[0].id), Some(Some(1)));
    assert_eq!(later(&both, prefills[1].id), Some(Some(2)));
    assert_eq!(later(&both, WorkerId::default()), None, "the prefill left");
    let prefill_alone = engine(Some(1), None);
    assert_eq!(later(&prefill_alone, prefills[0].id), None, "not named");
    assert_eq!(engine(None, None).shadow_for("m", Phase::Prefill), None);
}

/// The prefill shadow's own runs ask no stage of a live profile again.
/// The live decision's scope closes with it, and a stage asked behind
/// it answers by its fallback. The live decode profile's filter here
/// keeps a row only while its decision stands open: asked again, it
/// would refuse every partner, and the shadow would be shown no
/// prefill. The classes the live prefill was shown stand in the
/// scratch, and the shadow reads them.
#[test]
fn a_pair_sides_shadow_asks_no_stage_of_a_live_profile_again() {
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Keeps every row while its decision stands open, and none
    /// behind it.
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
    // The first prefill pairs with the first two decodes, and the
    // second with the third alone.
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
    // The live decision is over: its stages answer as behind a
    // closed scope.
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

/// The `cache_aware` preset's profile with its prefix stage alone
/// ahead of the load, reading cached blocks from the index: a profile
/// that reads the column by no warm-up ruling and no record.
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

/// The stock pair's document under `decode` as its decode preset,
/// with `shadow` as the decode side's shadow profile.
fn decode_shadowed_document(decode: &str, shadow: spec::ProfileSpec) -> PolicySpec {
    use crate::document::spec::ShadowSpec;
    let document = PolicySpec::pair_presets("least_load", decode);
    let mut document = document.expect("the stock presets");
    document.profiles.insert("decode-next".into(), shadow);
    let sides = [("decode".to_owned(), "decode-next".to_owned())];
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.into()));
    document
}

/// The engine of that document.
fn decode_shadowed(decode: &str, shadow: spec::ProfileSpec) -> Engine {
    let document = decode_shadowed_document(decode, shadow);
    document.validate().expect("a pair with a decode shadow")
}

/// A side's shadow reads what its profile needs: its needs join the
/// side's, so the column it reads is filled for the pair's pool. The
/// other side's needs stay its own.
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

/// A pair names no rows: a side reads the column its pool carries,
/// by the live profile's ruling and record. A side's shadow of
/// another ruling or another record is named and not asked. One that
/// reads the column as the pool carries it is asked, and so is one
/// that reads no column.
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
    // Behind a side that reads no cached blocks: its pool has no
    // ruling and keeps no record.
    assert!(apart("least_load", preset("cache_aware")));
    assert!(!apart("least_load", by_index()));
    assert!(!apart("least_load", preset("least_load")));
    // Behind the preset that rules its warming rows and reads the
    // record.
    assert!(!apart("cache_aware", preset("cache_aware")));
    assert!(apart("cache_aware", by_index()));
    assert!(!apart("cache_aware", preset("least_load")));
}
