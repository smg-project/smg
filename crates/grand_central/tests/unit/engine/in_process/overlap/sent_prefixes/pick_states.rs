//! When a pick reports overlap, it uses the first target. An unnamed target reports a miss in
//! whole request blocks. `Overlap::NONE` means no report. Tree hits use the classic ratio's
//! matched and total counts in tokens or UTF-8 bytes.

use super::*;

/// With this nonempty event index, a miss records no prefix. Without the index the predictor
/// learns from the miss's pick.
#[test]
fn a_pick_states_its_workers_entry_of_the_rows_the_engine_named() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let hashes = hashes_of(&asked);
    store(&index, 5, &hashes[..2]);
    store(&index, 2, &hashes);
    let bed = Bed::new(affinity, recorded("cache_aware"), 8);
    let facts = request(&asked, 7, NOW);
    assert_eq!(bed.states(&facts, 2), holds(4, 4, OverlapSource::Index));
    assert_eq!(bed.states(&facts, 5), holds(2, 4, OverlapSource::Index));
    assert_eq!(bed.states(&facts, 0), holds(0, 4, OverlapSource::None));
    let named = bed.decide(&facts, None).expect("rows named");
    assert_eq!(named.holders.len(), 2);
    assert_eq!(named.tree, None);
    assert_eq!(bed.states(&facts, 0), holds(0, 4, OverlapSource::None));
    assert_eq!(bed.stated(&facts, None, shed()), Overlap::NONE);
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 8);
    assert_eq!(bed.states(&facts, 0), holds(0, 4, OverlapSource::None));
    assert_eq!(bed.states(&facts, 0), holds(4, 4, OverlapSource::Predictor));
}

#[test]
fn a_pick_states_its_workers_entry_of_the_column_the_engine_filled() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 2, &hashes_of(&asked)[..3]);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let facts = request(&asked, 7, NOW);
    assert_eq!(bed.states(&facts, 2), holds(3, 4, OverlapSource::Index));
    assert_eq!(bed.states(&facts, 1), holds(0, 4, OverlapSource::None));
}

#[test]
fn a_pick_made_inside_a_hosts_token_tree_states_the_matchs_tokens() {
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    let miss = holds(0, 4, OverlapSource::None);
    assert_eq!(stated_in_tree(&bed, &asked, 1), miss);
    let named = bed.keyed_whole(&asked, 0, None);
    assert_eq!(named.holders, [(1, 0, 4)]);
    assert_eq!(named.tree, Some(TreeMatch::new(64, 64)));
    let sent = holds(64, 64, OverlapSource::Tree);
    assert_eq!(stated_in_tree(&bed, &asked, 1), sent);
    let longer = tokens(1_000, 6);
    let shared = holds(64, 96, OverlapSource::Tree);
    assert_eq!(stated_in_tree(&bed, &longer, 1), shared);
    // With neither a token entry nor an event index, this tree-mode request reports a block miss.
    let hashes = hashed(&asked);
    assert_eq!(bed.states(&request(&hashes, 7, NOW), 1), miss);
    let named = bed.decide(&request(&hashes, 7, NOW), None);
    assert_eq!(named.expect("rows named").tree, None);
}

/// Text lengths must agree with the holder's UTF-8 windows and `TEXT_BYTES_PER_TOKEN`.
/// A pick outside the matching holders still reports a miss.
#[test]
fn a_pick_made_inside_a_hosts_string_tree_states_the_matchs_bytes() {
    let (affinity, _tree) = lending_text(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let stated = |key: &str, row: u32| {
        let hashes = worded(key);
        let entry = TextKey {
            text: Cow::Borrowed(key),
            marker: 0,
        };
        let answer = picked(row, bed.ids[row as usize]);
        bed.stated_entered(&request(&hashes, 7, NOW), (None, Some(entry)), answer)
    };
    let miss = holds(0, 4, OverlapSource::None);
    // Every window is sixty-four UTF-8 bytes regardless of character width.
    let window = WINDOW as u16;
    for (first, fill) in [(1_000, '.'), (2_000, '語')] {
        let asked = text_of(first, 4, fill);
        assert_eq!(stated(&asked, 1), miss, "{fill}");
        assert_eq!(bed.worded(&asked, 0, None), [(1, 0, 4)], "{fill}");
        let sent = holds(4 * window, 4 * window, OverlapSource::Tree);
        assert_eq!(stated(&asked, 1), sent, "{fill}");
        let longer = text_of(first, 6, fill);
        let shared = holds(4 * window, 6 * window, OverlapSource::Tree);
        assert_eq!(stated(&longer, 1), shared, "{fill}");
        assert_eq!(stated(&asked, 2), miss, "{fill}");
    }
    let hashes = worded(&text(1_000, 4));
    assert_eq!(bed.states(&request(&hashes, 7, NOW), 1), miss);
}

/// By default the session rule's `Told` pick reports overlap as the profile's own pick would.
/// `Untold` bypasses the profile like a gateway sticky placement, even with a host-filled column.
#[test]
fn a_pick_its_rule_keeps_from_the_profile_states_nothing() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 1, &hashes_of(&asked));
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let column = [AffinityFacts {
        overlap_blocks: 4,
        ..AffinityFacts::default()
    }; 4];
    let named = request(&asked, 7, NOW);
    let fed = RequestFacts {
        affinity: &column,
        ..named
    };
    let untold = ruled(1, bed.ids[1], RulePlaced::Untold);
    let told = ruled(1, bed.ids[1], RulePlaced::Told);
    for facts in [&named, &fed] {
        assert_eq!(bed.stated(facts, None, untold), Overlap::NONE);
        assert_eq!(
            bed.stated(facts, None, told),
            holds(4, 4, OverlapSource::Index)
        );
    }
}

/// A shadow can require a column, but only the live profile's affinity use counts for reporting.
/// Classic observes the ratio only inside the cache-aware policy.
#[test]
fn a_shadow_that_reads_affinity_states_nothing_of_the_live_pick() {
    let bound = |live: &str, shadow: &str| {
        let mut document = PolicySpec::preset(live).expect("the preset");
        document.generation = 1;
        let other = PolicySpec::preset(shadow).expect("the preset");
        document.profiles.extend(other.profiles);
        document.bindings[0].shadow = Some(ShadowSpec::Profile(shadow.into()));
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let asked = prompt(1_000, 4);
    let column = [AffinityFacts {
        overlap_blocks: 4,
        ..AffinityFacts::default()
    }; 4];
    let plain = request(&asked, 7, NOW);
    let fed = RequestFacts {
        affinity: &column,
        ..plain
    };
    let decided = |bed: &Bed, facts: &RequestFacts<'_>| {
        let mut held = None;
        let returned = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut { *facts },
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                held = Some(facts.affinity_at(1).overlap_blocks);
                picked(1, bed.ids[1])
            },
        );
        (held, returned.pick().map(Pick::overlap).unwrap_or_default())
    };
    for (live, shadow, stated) in [
        ("least_load", "cache_aware", Overlap::NONE),
        (
            "cache_aware",
            "least_load",
            holds(4, 4, OverlapSource::Index),
        ),
    ] {
        let spec = bound(live, shadow);
        let needs = spec.engine().needs_for(MODEL, Phase::Single);
        assert!(needs.affinity, "{live} live: the binding reads affinity");
        let (affinity, _, index) = hosted(true);
        store(&index.expect("the index"), 1, &hashes_of(&asked));
        let bed = Bed::new(affinity, spec, 4);
        for facts in [&plain, &fed] {
            assert_eq!(
                decided(&bed, facts),
                (Some(4), stated),
                "{live} live, {shadow} its shadow"
            );
        }
    }
}
