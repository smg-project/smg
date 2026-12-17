//! A string-tree match ignores which workers the event index covers. Classic tree routing also
//! uses its string tree for text without token IDs, regardless of indexed blocks.

use super::*;

#[test]
fn a_request_of_text_is_named_by_the_string_tree_for_a_worker_the_index_holds() {
    let tree = Arc::new(StringTree::new());
    let index = Arc::new(ChainIndex::new());
    store(&index, 2, &[7]);
    let host = Arc::new(Host {
        index: Some(index),
        text: Some(Arc::clone(&tree)),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(host as Arc<dyn CacheIndexes>);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = text(1_000, 4);
    assert!(bed.worded(&asked, 0, Some(2)).is_empty());
    assert_eq!(bed.worded(&asked, 0, None), [(2, 0, 4)]);
    let found = tree.match_prefix_with_counts(&asked);
    assert_eq!(found.matched_char_count, asked.chars().count());
    assert_eq!(found.matched_tenants, [TenantId::from(address(2))]);
}

/// Convert matched chars to UTF-8 bytes before counting windows. Classic text scores use bytes too.
#[test]
fn a_text_of_several_bytes_a_char_is_counted_in_its_bytes() {
    let (affinity, _tree) = lending_text(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    for (first, fill) in [(2_000, 'é'), (3_000, '語'), (4_000, '🦀')] {
        let asked = text_of(first, 4, fill);
        assert_eq!(asked.len(), 4 * WINDOW);
        assert!(asked.chars().count() < asked.len(), "{fill}");
        assert!(bed.worded(&asked, 0, Some(1)).is_empty(), "{fill}");
        assert_eq!(bed.worded(&asked, 0, None), [(1, 0, 4)], "{fill}");
    }
    assert_eq!(bytes_behind("é語🦀a", 0, 0), 0);
    assert_eq!(bytes_behind("é語🦀a", 0, 2), 5);
    assert_eq!(bytes_behind("é語🦀a", 1, 3), 7);
    assert_eq!(bytes_behind("é語🦀a", 1, 9), 8);
    // A match that ends inside the marker holds nothing of the prompt.
    assert_eq!(bytes_behind("é語🦀a", 3, 2), 0);
}

/// The host's marker separates partitions from each other and from plain text. Its chars count
/// toward no prompt window, regardless of byte width.
#[test]
fn a_hosts_marker_keeps_two_partitions_of_text_apart() {
    // Neither marker can begin a plain prompt. An all-ASCII key needs no scan to convert chars.
    type Under = fn(u32, &str) -> String;
    let wide: Under = |partition, prompt| format!("\u{1}§{partition:016x}{prompt}");
    let narrow: Under = |partition, prompt| format!("\u{1}{partition:016x}\u{1}{prompt}");
    let marker = 18;
    let asked = text(1_000, 4);
    for (under, bytes) in [(wide, marker + 1), (narrow, marker)] {
        assert_eq!(under(1, "").len(), bytes);
        let (affinity, _) = lending_text(false);
        let bed = Bed::new(affinity, preset("cache_aware"), 4);
        assert!(bed.worded(&under(1, &asked), marker, Some(2)).is_empty());
        assert_eq!(bed.worded(&under(1, &asked), marker, None), [(2, 0, 4)]);
        assert!(bed.worded(&under(2, &asked), marker, None).is_empty());
        assert!(bed.worded(&asked, 0, None).is_empty());
        let other = under(1, &text(5_000, 4));
        assert!(bed.worded(&other, marker, None).is_empty());
        // Including the marker would complete the fourth window.
        let cut = &asked[..4 * WINDOW - 14];
        assert_eq!(bed.worded(&under(1, cut), marker, None), [(2, 0, 3)]);
    }
}

/// Check targets best first. Store the full text in the shared tree under the first address
/// the caller sends to, or for no worker if it skips all targets.
#[test]
fn a_string_tree_stores_a_text_for_the_first_target_its_caller_sends_to() {
    let (affinity, tree) = lending_text(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let two = || {
        let mut targets = Targets::new();
        for position in 1..3 {
            targets.push(Target {
                position,
                id: bed.ids[position as usize],
                ..Target::default()
            });
        }
        Decision::Pick(Pick {
            targets,
            trace: Trace::default(),
            session_verdict: SessionVerdict::None,
        })
    };
    let place = |key: &str, sent: &[u32]| {
        let hashes = worded(key);
        let asked = RefCell::new(Vec::new());
        let entry = TextKey {
            text: Cow::Borrowed(key),
            marker: 0,
        };
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&hashes, 7, NOW),
            None,
            |_| None,
            || Some(entry),
            |target| {
                asked.borrow_mut().push(target.position);
                sent.contains(&target.position)
            },
            |_| two(),
        );
        asked.into_inner()
    };
    let (first, second, none) = (text(1_000, 4), text(2_000, 4), text(3_000, 4));
    assert_eq!(place(&first, &[1, 2]), [1]);
    assert_eq!(bed.worded(&first, 0, None), [(1, 0, 4)]);
    assert_eq!(place(&second, &[2]), [1, 2]);
    assert_eq!(bed.worded(&second, 0, None), [(2, 0, 4)]);
    assert_eq!(place(&none, &[]), [1, 2]);
    assert!(bed.worded(&none, 0, None).is_empty());
    for (text, at) in [(&first, 1), (&second, 2)] {
        let found = tree.match_prefix_with_counts(text);
        assert_eq!(found.matched_char_count, text.chars().count());
        assert_eq!(found.matched_tenants, [TenantId::from(address(at))]);
    }
    assert_eq!(tree.get_tenant_char_count().len(), 2);
}

/// The warm-up stage checks only indexed token blocks. Even when a thin worker is named,
/// applying that test to text would treat every tree hit as a miss.
#[test]
fn a_request_of_text_takes_no_turn_of_the_warm_up_stage_beside_an_index() {
    use crate::engine::view::LoadRow;

    // Take every miss for a warming worker and divert no hit.
    let spec = || {
        let stage = WarmupSliceParams {
            weight: 8.0,
            share: Some(1.0),
            blocks: Some(1),
            thin_ratio: Some(0.5),
            divert_every: Some(0),
            ..WarmupSliceParams::default()
        };
        ruled_by(stage, |_| {})
    };
    let mut rows = records(&[WorkerId(1), WorkerId(2)]);
    for (row, running) in rows.iter_mut().zip([0, 1]) {
        row.load = Some(LoadRow {
            running,
            ..LoadRow::default()
        });
        row.load_sampled_at_micros = NOW;
    }
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let placed = |bed: &Bed, facts: &RequestFacts<'_>, entry: Option<&str>| {
        let mut scratch = Scratch::new();
        let decision = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut { *facts },
            None,
            |_| None,
            || {
                entry.map(|text| TextKey {
                    text: Cow::Borrowed(text),
                    marker: 0,
                })
            },
            |_| true,
            |request| {
                let engine = bed.spec.engine();
                engine.decide(request, &pool, &rows, &Constraints::default(), &mut scratch)
            },
        );
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let asked = text(1_000, 8);
    let (of_text, ids) = (worded(&asked), prompt(2_000, 8));

    // The index holds a block for worker 0, so worker 1 is thin despite its higher load.
    let (affinity, _tree) = lending_text(true);
    let lent = Bed::new(affinity, spec(), 2);
    assert!(lent.worded(&asked, 0, Some(0)).is_empty());
    let in_tree = lent.worded_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(0, 0, 8)]);
    assert_eq!(in_tree.warming, [1], "the thin worker is named");
    let picked = placed(&lent, &request(&of_text, 7, NOW), Some(&asked));
    assert_eq!(picked, 0, "the worker the tree names");
    let picked = placed(&lent, &request(&ids, 7, NOW), None);
    assert_eq!(picked, 1, "a miss of token ids is sliced");

    // A host that lends no string tree, its index holding the same block.
    let (unlent, _, held) = hosted(true);
    store(&held.expect("the host's index"), 0, &[7]);
    let bare = Bed::new(unlent, spec(), 2);
    let named = bare.decide(&request(&of_text, 7, NOW), None);
    let named = named.expect("rows named");
    assert!(named.holders.is_empty(), "no tree lent");
    assert_eq!(named.warming, [1], "the thin worker is named");
    let picked = placed(&bare, &request(&of_text, 7, NOW), None);
    assert_eq!(picked, 0, "the lighter worker");
    let picked = placed(&bare, &request(&ids, 7, NOW), None);
    assert_eq!(picked, 1, "a miss of token ids is sliced");
}
