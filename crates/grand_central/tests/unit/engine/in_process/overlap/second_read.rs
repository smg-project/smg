//! With a pass test, retry once if every holder in a full index sample fails, or if a tree
//! match exceeds the sample and every drawn holder fails. Read the index again or redraw from
//! the same tree match, within the request's places and excluding the first draw. Test up to
//! four more samples' worth without retesting any holder. Keep up to one sample of passing
//! holders. The first naming stands if any of it passes, the pass cannot answer or none pass.
//! Classic `holders_at` drops ineligible workers from its deepest draw. If none remain,
//! `top_group` scans all eligible holders for the deepest ones without the four-sample bound.
//! Classic `select_matched_candidate` considers every eligible tenant of a tree match.

use std::{cell::Cell, collections::BTreeSet};

use super::*;

impl Bed {
    /// `kept` tests the holders for the decision's own pass. Shed to observe the naming alone.
    fn decide_kept(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        key: Option<TokenKey<'_>>,
        kept: impl Fn(&RequestFacts<'_>, &[AffinityHolder]) -> Option<Option<usize>>,
    ) -> Named {
        let mut named = None;
        let decision = decide_hashed::<Never>(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            &mut { *facts },
            places,
            |_| key,
            || None,
            |_| true,
            || None,
            &|facts, holders, head| {
                assert!(!head, "no lent map decides here: no head is asked");
                kept(facts, holders)
            },
            Instant::now,
            |facts, capped| {
                assert!(!capped, "a decision asked once is told of no cap");
                named = facts.named.map(Named::of);
                shed()
            },
        );
        assert!(decision.pick().is_none());
        named.expect("rows named")
    }

    /// The count measures calls to the pass test. One call can examine several holders.
    pub(super) fn refusing(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        key: Option<TokenKey<'_>>,
        refused: &[u32],
    ) -> (Named, u32) {
        let asked = Cell::new(0);
        let named = self.decide_kept(facts, places, key, |_, holders| {
            asked.set(asked.get() + 1);
            let passes = |holder: &AffinityHolder| !refused.contains(&holder.row);
            Some(holders.iter().position(passes))
        });
        (named, asked.get())
    }
}

/// `held` pairs each worker's position with its prefix depth in blocks.
fn held_by(index: &ChainIndex, asked: &PromptHashes, held: &[(usize, usize)]) {
    let hashes = hashes_of(asked);
    for &(at, depth) in held {
        store(index, at, &hashes[..depth]);
    }
}

/// Eight workers and a six-block prompt with prefix depths as in `held_by`.
pub(super) fn refused_bed(sample: u32, held: &[(usize, usize)]) -> (Bed, PromptHashes) {
    refused_bed_of(8, sample, held)
}

pub(super) fn refused_bed_of(
    count: usize,
    sample: u32,
    held: &[(usize, usize)],
) -> (Bed, PromptHashes) {
    let (affinity, _, index) = hosted(true);
    let asked = prompt(1_000, 6);
    held_by(&index.expect("the index"), &asked, held);
    let bed = Bed::new(affinity, sampled(sample), count);
    let cap = bed.spec.engine().affinity_rows_cap(MODEL, Phase::Single);
    assert_eq!(cap, sample, "the sample caps a naming");
    (bed, asked)
}

pub(super) fn rows_of(named: &Named) -> Vec<u32> {
    named.holders.iter().map(|&(row, _, _)| row).collect()
}

#[test]
fn a_cap_full_of_refused_holders_names_the_holders_behind_them() {
    let (bed, asked) = refused_bed(2, &[(0, 4), (1, 4), (2, 2), (3, 1)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(plain.holders, [(0, 4, 0), (1, 4, 0)]);
    let (named, _) = bed.refusing(&facts, None, None, &[0, 1]);
    assert_eq!(named.holders, [(2, 2, 0), (3, 1, 0)]);
    assert_eq!((&named.warming, named.thin), (&plain.warming, plain.thin));
    let (named, _) = bed.refusing(&facts, None, None, &[0, 1, 2]);
    assert_eq!(named.holders, [(3, 1, 0)]);
    assert_eq!((&named.warming, named.thin), (&plain.warming, plain.thin));
}

#[test]
fn a_naming_no_holder_of_which_is_refused_stands_as_made() {
    let (bed, asked) = refused_bed(2, &[(0, 2), (1, 2), (2, 2)]);
    let mut drawn = BTreeSet::new();
    for seed in 0..32 {
        let facts = request(&asked, seed, NOW);
        let plain = bed.decide(&facts, None).expect("rows named");
        assert_eq!(plain.holders.len(), 2, "seed {seed}");
        let (named, asked_times) = bed.refusing(&facts, None, None, &[]);
        assert_eq!(named, plain, "seed {seed}");
        assert_eq!(asked_times, 1, "seed {seed}: the first holder passes");
        drawn.insert(plain.holders);
    }
    assert!(drawn.len() > 1, "the seed draws the two: {drawn:?}");
}

/// The pass itself drops refused rows when another holder passes.
#[test]
fn a_naming_one_holder_of_which_passes_stands_as_made() {
    let (bed, asked) = refused_bed(2, &[(0, 4), (1, 3), (2, 1)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    let (named, asked_times) = bed.refusing(&facts, None, None, &[0]);
    assert_eq!(named, plain);
    assert_eq!(named.holders, [(0, 4, 0), (1, 3, 0)]);
    assert_eq!(asked_times, 1, "one ask finds the holder that passes");
}

/// The pass may still use the original rows if a soft filter steps aside.
#[test]
fn where_no_holder_passes_the_first_naming_stands() {
    let (bed, asked) = refused_bed(1, &[(0, 4), (1, 2)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(plain.holders, [(0, 4, 0)]);
    let every: Vec<u32> = (0..8).collect();
    let (named, _) = bed.refusing(&facts, None, None, &every);
    assert_eq!(named, plain);
}

/// With a sample of one, the fifth holder is reachable and the sixth is beyond both reads.
#[test]
fn a_naming_reads_four_caps_more_and_no_further() {
    let held = [(0, 6), (1, 5), (2, 4), (3, 3), (4, 2), (5, 1)];
    let (bed, asked) = refused_bed(1, &held);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(plain.holders, [(0, 6, 0)]);
    let (named, asks) = bed.refusing(&facts, None, None, &[0, 1, 2, 3]);
    assert_eq!(named.holders, [(4, 2, 0)], "the second read's last holder");
    assert_eq!(asks, 2, "a read is asked once");
    let (named, asks) = bed.refusing(&facts, None, None, &[0, 1, 2, 3, 4]);
    assert_eq!(named, plain, "the sixth holder is not reached");
    assert_eq!(asks, 2, "a read refused whole is asked once");
}

/// Use the index's deepest-first order regardless of list position.
#[test]
fn a_second_read_names_a_deeper_holder_ahead_of_a_shallower_one() {
    let (bed, asked) = refused_bed(1, &[(0, 6), (1, 2), (2, 4), (3, 1)]);
    for seed in 0..32 {
        let facts = request(&asked, seed, NOW);
        let (named, _) = bed.refusing(&facts, None, None, &[0]);
        assert_eq!(named.holders, [(2, 4, 0)], "seed {seed}");
    }
}

/// Passing holders can fill one sample together even across sample boundaries in the retry.
#[test]
fn a_second_read_names_the_holders_that_pass_of_several_caps_together() {
    let held = [(0, 6), (1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1)];
    let (bed, asked) = refused_bed(2, &held);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(plain.holders, [(0, 6, 0), (1, 6, 0)]);
    let (named, _) = bed.refusing(&facts, None, None, &[0, 1, 2, 3, 5]);
    assert_eq!(named.holders, [(4, 3, 0), (6, 1, 0)]);
    let (named, _) = bed.refusing(&facts, None, None, &[0, 1, 2, 3]);
    assert_eq!(named.holders, [(4, 3, 0), (5, 2, 0)], "a cap of them");
}

/// The second read uses its own seeded draw to break depth ties.
#[test]
fn a_second_read_asks_the_holders_of_one_depth_in_a_drawn_order() {
    let (bed, asked) = refused_bed(1, &[(0, 4), (1, 2), (2, 2), (3, 2), (4, 2)]);
    let mut drawn = BTreeSet::new();
    for seed in 0..32 {
        let facts = request(&asked, seed, NOW);
        let (named, _) = bed.refusing(&facts, None, None, &[0]);
        let rows = rows_of(&named);
        assert!(matches!(rows[..], [1..=4]), "seed {seed}: {rows:?}");
        drawn.extend(rows);
    }
    assert!(drawn.len() > 1, "the seed draws the one: {drawn:?}");
}

/// An index result below the cap hides no further holder here.
#[test]
fn a_naming_under_its_cap_asks_no_test() {
    let (bed, asked) = refused_bed(2, &[(0, 4)]);
    let facts = request(&asked, 7, NOW);
    let (named, asked_times) = bed.refusing(&facts, None, None, &[0]);
    assert_eq!(named.holders, [(0, 4, 0)]);
    assert_eq!(asked_times, 0);
}

/// `None` leaves the choice to the pass. It does not mean every holder failed.
#[test]
fn a_pass_that_answers_no_test_leaves_the_naming_as_made() {
    let (bed, asked) = refused_bed(1, &[(0, 4), (1, 2)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    let asked_times = Cell::new(0);
    let named = bed.decide_kept(&facts, None, None, |_, _| {
        asked_times.set(asked_times.get() + 1);
        None
    });
    assert_eq!(named, plain);
    assert_eq!(asked_times.get(), 1);
}

#[test]
fn a_request_held_to_places_reads_once_more_within_them() {
    let (bed, asked) = refused_bed(1, &[(0, 4), (1, 3), (2, 2), (3, 1)]);
    let facts = request(&asked, 7, NOW);
    let places = [1, 2, 3];
    assert_eq!(bed.held_to(&facts, &places).holders, [(1, 3, 0)]);
    let (named, _) = bed.refusing(&facts, Some(&places), None, &[1]);
    assert_eq!(named.holders, [(2, 2, 0)]);
    let (named, _) = bed.refusing(&facts, Some(&places), None, &[1, 2]);
    assert_eq!(named.holders, [(3, 1, 0)]);
}

/// The first `tenants` workers share one prompt in the lent token tree.
pub(super) fn refused_tree(sample: u32, tenants: u32) -> (Bed, Vec<u32>) {
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, sampled(sample), 20);
    let asked = tokens(1_000, 4);
    for at in 0..tenants {
        bed.keyed(&asked, 0, Some(at));
    }
    (bed, asked)
}

/// Use the same seed for the untested draw and the draw with `refusing`.
fn drawn_in_tree(bed: &Bed, asked: &[u32], seed: u64, refused: &[u32]) -> (Named, Named, u32) {
    let hashes = hashed(asked);
    let facts = request(&hashes, seed, NOW);
    let key = || TokenKey::of(Cow::Borrowed(asked), 0);
    let plain = bed.decide_keyed(&facts, Some(key()), None);
    let (named, asked_times) = bed.refusing(&facts, None, Some(key()), refused);
    (plain.expect("rows named"), named, asked_times)
}

/// A redraw may change the workers but must preserve both counts of the tree match.
#[test]
fn a_trees_draw_full_of_refused_holders_is_made_again() {
    let (bed, asked) = refused_tree(4, 8);
    let refused = [0, 1, 2, 3, 4, 5];
    let (mut again, mut as_made) = (0, 0);
    for seed in 0..64 {
        let (plain, named, _) = drawn_in_tree(&bed, &asked, seed, &refused);
        assert_eq!(plain.holders.len(), 4, "seed {seed}: the sample");
        assert_eq!(named.tree, plain.tree, "seed {seed}: the match's numbers");
        if rows_of(&plain).iter().any(|&row| row >= 6) {
            assert_eq!(named, plain, "seed {seed}: as made");
            as_made += 1;
        } else {
            assert_eq!(rows_of(&named), [6, 7], "seed {seed}: the second draw");
            again += 1;
        }
    }
    assert!(again > 0 && as_made > 0, "both kinds: {again}, {as_made}");
}

/// A refused tree redraw grows `refused` once and clears only its refused rows,
/// without zeroing untouched active fleet words on every redraw.
#[test]
fn a_trees_second_draw_unsets_only_refused_rows_instead_of_zeroing_the_fleet() {
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, sampled(4), 70);
    let asked = tokens(1_000, 4);
    for at in 0..8 {
        bed.keyed(&asked, 0, Some(at));
    }
    let refused = [0, 1, 2, 3, 4, 5];
    let seed = (0..64)
        .find(|&s| {
            let (plain, _, _) = drawn_in_tree(&bed, &asked, s, &refused);
            rows_of(&plain).iter().all(|&row| row < 6)
        })
        .expect("a seed whose first draw is all refused");

    BUFFERS.with(|b| {
        let mut b = b.borrow_mut();
        b.refused.clear();
        b.refused.extend_from_slice(&[0, 1]);
    });
    let (_, named, _) = drawn_in_tree(&bed, &asked, seed, &refused);
    assert_eq!(rows_of(&named), [6, 7]);
    BUFFERS.with(|b| {
        let b = b.borrow();
        assert_eq!(
            b.refused[0], 0,
            "refused rows must be unset after draw_sent"
        );
        assert_eq!(
            b.refused.get(1).copied(),
            Some(1),
            "untouched active fleet words must not be cleared on redraw"
        );
    });
    BUFFERS.with(|b| b.borrow_mut().refused.clear());
}

/// An unwind out of `draw_sent` must clear the refusal bits marked for that
/// redraw so a subsequent redraw on the same thread does not skip those rows.
#[test]
fn a_trees_second_draw_clears_refused_bits_on_unwind() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let (bed, asked) = refused_tree(1, 2);
    let seed = (0..64)
        .find(|&s| {
            let (plain, _, _) = drawn_in_tree(&bed, &asked, s, &[1]);
            rows_of(&plain) == [1]
        })
        .expect("a seed whose first draw picks row 1");
    let table = bed.pool.table.load_full().expect("table populated");
    let hashes = hashed(&asked);
    let facts = request(&hashes, seed, NOW);

    BUFFERS.with(|b| b.borrow_mut().refused.clear());
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        BUFFERS.with(|cell| {
            let mut buffers = cell.borrow_mut();
            buffers.holders.clear();
            buffers.holders.push(AffinityHolder {
                row: 0,
                overlap_blocks: 0,
                predicted_blocks: 4,
            });
            let panicking = std::iter::from_fn(|| -> Option<&str> {
                panic!("unwind during draw_sent");
            });
            table.sent_kept(
                panicking,
                4,
                &bed.workers,
                &facts,
                None,
                &mut buffers,
                &|_, _, _| Some(None),
                false,
            );
        });
    }));
    assert!(unwound.is_err(), "expected panic during draw_sent");

    let (_, named, _) = drawn_in_tree(&bed, &asked, seed, &[1]);
    assert_eq!(
        rows_of(&named),
        [0],
        "stale refusal bit from unwound redraw skipped row 0"
    );
    BUFFERS.with(|b| {
        assert_eq!(b.borrow().refused[0], 0);
        b.borrow_mut().refused.clear();
    });
}

/// Even at the exact cap, the tree has named every matching worker, so no test is needed.
#[test]
fn a_trees_match_within_the_sample_asks_no_test() {
    let (bed, asked) = refused_tree(4, 4);
    let (plain, named, asked_times) = drawn_in_tree(&bed, &asked, 7, &[0, 1, 2, 3]);
    assert_eq!(rows_of(&plain), [0, 1, 2, 3]);
    assert_eq!((named, asked_times), (plain, 0));
    let (bed, asked) = refused_tree(4, 8);
    let every: Vec<u32> = (0..20).collect();
    for seed in 0..16 {
        let (plain, named, _) = drawn_in_tree(&bed, &asked, seed, &every);
        assert_eq!(named, plain, "seed {seed}: the first draw stands");
    }
}

#[test]
fn a_trees_second_draw_holds_four_caps() {
    let (bed, asked) = refused_tree(1, 5);
    for seed in 0..64 {
        let (_, named, asks) = drawn_in_tree(&bed, &asked, seed, &[0, 1, 2, 3]);
        assert_eq!(rows_of(&named), [4], "seed {seed}: two draws read five");
        assert!(asks <= 2, "seed {seed}: {asks} asks of two draws");
    }
    let (bed, asked) = refused_tree(1, 6);
    let (mut found, mut missed) = (0, 0);
    for seed in 0..64 {
        let (plain, named, _) = drawn_in_tree(&bed, &asked, seed, &[0, 1, 2, 3, 4]);
        if rows_of(&named) == [5] {
            found += 1;
        } else {
            assert_eq!(named, plain, "seed {seed}: the first draw stands");
            missed += 1;
        }
    }
    assert!(found > 0 && missed > 0, "both kinds: {found}, {missed}");
}

/// The second draw's own order decides which passing holders fit.
#[test]
fn a_trees_second_draw_names_a_cap_of_the_holders_that_pass() {
    let (bed, asked) = refused_tree(2, 10);
    let refused = [0, 1, 2, 3, 4, 5, 6];
    let mut pairs = BTreeSet::new();
    for seed in 0..64 {
        let (plain, named, _) = drawn_in_tree(&bed, &asked, seed, &refused);
        if rows_of(&plain).iter().any(|&row| row >= 7) {
            assert_eq!(named, plain, "seed {seed}: as made");
            continue;
        }
        let rows = rows_of(&named);
        assert_eq!(rows.len(), 2, "seed {seed}: a cap of them: {rows:?}");
        assert!(rows.iter().all(|&row| row >= 7), "seed {seed}: {rows:?}");
        pairs.insert(rows);
    }
    assert!(pairs.len() > 1, "the seed draws the two: {pairs:?}");
}

#[test]
fn a_profile_with_no_sample_asks_no_test() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 2);
    for at in 0..20 {
        store(&index, at, &hashes_of(&asked));
    }
    let spec = ruled_by(warm_up(60), |profile| profile.pick = "best".into());
    let cap = spec.engine().affinity_rows_cap(MODEL, Phase::Single);
    assert_eq!(cap, u32::MAX, "no sample: every row is named");
    let bed = Bed::new(affinity, spec, 24);
    let every: Vec<u32> = (0..24).collect();
    let facts = request(&asked, 7, NOW);
    let (named, asked_times) = bed.refusing(&facts, None, None, &every);
    assert_eq!(named.holders.len(), 20);
    assert_eq!(asked_times, 0);
}

/// Warming rows bypass the pass test and keep their original draw from the thin workers.
#[test]
fn a_second_read_leaves_the_warming_rows_as_they_stood() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 8);
    for at in 0..14 {
        store(&index, at, &hashes_of(&asked));
    }
    let bed = Bed::new(affinity, sampled(4), 24);
    let refused: Vec<u32> = (0..12).collect();
    let mut again = 0;
    for seed in 0..32 {
        let facts = request(&asked, seed, NOW);
        let plain = bed.decide(&facts, None).expect("rows named");
        assert_eq!((plain.holders.len(), plain.warming.len()), (4, 4));
        let (named, _) = bed.refusing(&facts, None, None, &refused);
        assert_eq!((&named.warming, named.thin), (&plain.warming, plain.thin));
        if rows_of(&plain).iter().any(|&row| row >= 12) {
            assert_eq!(named, plain, "seed {seed}: as made");
        } else {
            let rows = rows_of(&named);
            assert!(!rows.is_empty(), "seed {seed}: a holder that passes");
            assert!(rows.iter().all(|&row| row >= 12), "seed {seed}: {rows:?}");
            again += 1;
        }
    }
    assert!(again > 0, "some seed's first naming held neither");
}

/// In hash mode without a lent placement map or event blocks, a full record sample needs no
/// index retry or cap signal. Classic hash mode uses the placement map a host can lend.
#[test]
fn a_cap_the_record_fills_stands_as_made_and_asks_no_test() {
    use crate::document::spec::{BestParams, IndexKind, IndexSpec, PickStage};
    let (affinity, _, _) = hosted(true);
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    document.view.boundaries = vec![2 * BLOCK, 4 * BLOCK];
    let hash = IndexSpec {
        kind: IndexKind::Hash,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), hash);
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.pick = PickStage::Best(BestParams { sample: 2 }).into();
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let bed = Bed::new(affinity, spec, 16);
    let head = prompt(1_000, 4);
    for w in 0..3 {
        bed.decide(&request(&head, 7, NOW), Some(w));
    }
    let facts = request(&head, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(
        plain.holders.len(),
        2,
        "a draw of the three, the sample's two"
    );
    let sent = |&(row, index, record): &(u32, u32, u32)| row < 3 && (index, record) == (0, 4);
    assert!(plain.holders.iter().all(sent), "{:?}", plain.holders);
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0, 1, 2], true);
    assert_eq!(asks.len(), 1, "asked once");
    let unsaid = (&plain, Cap::Unsaid);
    assert_eq!(
        (&asks[0].0, asks[0].1),
        unsaid,
        "nothing is said of the cap"
    );
    assert!(tests.is_empty(), "{tests:?}");
    let (named, asked) = bed.refusing(&facts, None, None, &[0, 1, 2]);
    assert_eq!((named, asked), (plain, 0));
}

/// Hosts can call `decide` for one side alone. It supplies no pass test to look past a full draw.
#[test]
fn the_public_entry_asks_a_full_sample_no_test() {
    let (bed, asked) = refused_bed(1, &[(0, 4), (1, 2)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(plain.holders, [(0, 4, 0)]);
    let (read_past, _) = bed.refusing(&facts, None, None, &[0]);
    assert_eq!(read_past.holders, [(1, 2, 0)]);
}

/// `decide_behind` already has the pin's answer. A pinned worker outside the sample reports a miss.
#[test]
fn a_pins_answer_handed_through_the_lookup_asks_no_test() {
    let stated = |sample: u32| {
        let (bed, asked) = refused_bed(sample, &[(0, 4), (1, 2)]);
        let decision = decide_behind(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, NOW),
            |_| None,
            || None,
            |_| true,
            || None,
            Instant::now,
            bed.affinity.leaves(),
            picked(1, bed.ids[1]),
        );
        let pick = decision.pick().expect("the pin's pick");
        pick.overlap().blocks
    };
    assert_eq!(stated(1), 0, "the holder behind a full sample is not named");
    assert_eq!(stated(2), 2);
}
