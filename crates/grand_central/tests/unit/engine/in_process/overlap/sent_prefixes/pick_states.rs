//! What a pick states of its first target: its worker's entry of the rows
//! the engine named or of the column it filled, a tree's match in tokens
//! or in bytes, and nothing where the binding's rule keeps the pick from
//! the profile or a shadow alone reads affinity.

use super::*;

/// A pick states what its first target holds of the request, read from the
/// rows the engine named for its decision. A worker the index speaks for is
/// stated by the blocks the index holds for it, of the request's blocks. A
/// worker the rows do not name holds nothing: a miss of the request's
/// blocks, which is not "nothing stated". The index decides such a
/// request alone, so the miss's own pick writes nothing. Under a model
/// with no index a worker is stated by the blocks it was sent, read from
/// the predictor: there the miss's own pick wrote them. A shed holds no
/// pick.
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
    // The rows the index named carry no tree's match: whole blocks.
    let named = bed.decide(&facts, None).expect("rows named");
    assert_eq!(named.holders.len(), 2);
    assert_eq!(named.tree, None);
    // That pick wrote nothing: the index decides the request alone.
    assert_eq!(bed.states(&facts, 0), holds(0, 4, OverlapSource::None));
    assert_eq!(bed.stated(&facts, None, shed()), Overlap::NONE);
    // No index: the miss's pick wrote the request's prefix for its worker
    // in the record.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 8);
    assert_eq!(bed.states(&facts, 0), holds(0, 4, OverlapSource::None));
    assert_eq!(bed.states(&facts, 0), holds(4, 4, OverlapSource::Predictor));
}

/// A profile that is named no row is handed the column whole, and its pick
/// states its worker's entry of that column.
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

/// A request decided inside its host's token tree states the match's own
/// two numbers for a pick of a worker the match named: the tokens the tree
/// holds of the prompt and the prompt's tokens, read from the tree. A
/// prompt the tree holds for nobody is a miss of the request's blocks. A
/// longer prompt that begins with one the tree holds states the tokens the
/// two share, of its own. The classic policy's series divides the same two
/// numbers (`log_tree_decision` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_pick_made_inside_a_hosts_token_tree_states_the_matchs_tokens() {
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    let miss = holds(0, 4, OverlapSource::None);
    assert_eq!(stated_in_tree(&bed, &asked, 1), miss);
    // That pick wrote the prompt for its worker, and the match names it:
    // sixty-four tokens of sixty-four.
    let named = bed.keyed_whole(&asked, 0, None);
    assert_eq!(named.holders, [(1, 0, 4)]);
    assert_eq!(named.tree, Some(TreeMatch::new(64, 64)));
    let sent = holds(64, 64, OverlapSource::Tree);
    assert_eq!(stated_in_tree(&bed, &asked, 1), sent);
    let longer = tokens(1_000, 6);
    let shared = holds(64, 96, OverlapSource::Tree);
    assert_eq!(stated_in_tree(&bed, &longer, 1), shared);
    // No entry named: under a tree index, and with no index of the
    // host's, nobody is named. The rows carry no tree's match, and the
    // request is counted in whole blocks.
    let hashes = hashed(&asked);
    assert_eq!(bed.states(&request(&hashes, 7, NOW), 1), miss);
    let named = bed.decide(&request(&hashes, 7, NOW), None);
    assert_eq!(named.expect("rows named").tree, None);
}

/// A request of text decided inside its host's string tree states the
/// match's own two numbers, as one decided inside the token tree does
/// ([`a_pick_made_inside_a_hosts_token_tree_states_the_matchs_tokens`]): a
/// miss while the tree holds the text for nobody, then the UTF-8 bytes the
/// tree holds of the text and the text's UTF-8 bytes. A longer text that
/// begins with it states the bytes the two share, of its own. A text of
/// several bytes a char states its UTF-8 bytes too, matching its holder's
/// windows and `TEXT_BYTES_PER_TOKEN`. A pick that is none of the match's
/// holders states a miss.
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
        // That pick wrote the text for its worker, and the match names it.
        assert_eq!(bed.worded(&asked, 0, None), [(1, 0, 4)], "{fill}");
        let sent = holds(4 * window, 4 * window, OverlapSource::Tree);
        assert_eq!(stated(&asked, 1), sent, "{fill}");
        let longer = text_of(first, 6, fill);
        let shared = holds(4 * window, 6 * window, OverlapSource::Tree);
        assert_eq!(stated(&longer, 1), shared, "{fill}");
        // The match names the first worker alone, and the pick is the second.
        assert_eq!(stated(&asked, 2), miss, "{fill}");
    }
    // No entry named: under a tree index a text is named nobody.
    let hashes = worded(&text(1_000, 4));
    assert_eq!(bed.states(&request(&hashes, 7, NOW), 1), miss);
}

/// A pick the binding's sessions rule placed alone and keeps from the
/// profile states nothing, over the engine's own rows and over a column its
/// host filled: the request is none of the profile's. One the rule places
/// under its default word is the profile's own, and states its worker's
/// entry as a pick by the profile's stages does. A gateway's sticky map
/// hands a request it places to no policy, so the policy observes nothing
/// of it (`model_gateway/src/policies/registry.rs:791`, `:840`).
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

/// A shadow that reads affinity states nothing of the live pick. Under a
/// binding whose own profile reads no affinity and whose shadow does, the
/// lookup fills the column for the shadow, and the pick the live profile
/// made says nothing of what its worker holds, over that column and over
/// one its host filled. With the two profiles the other way round the pick
/// states. The gateway's classic router observes a match ratio inside its
/// cache-aware policy alone
/// (`select_worker_event_driven` and `log_tree_decision`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_shadow_that_reads_affinity_states_nothing_of_the_live_pick() {
    // One preset's profile live, and another's as its shadow.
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
    // What the decision was given for the second worker, and what its pick
    // of that worker states.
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
