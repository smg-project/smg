//! A naming's second read: a naming that fills its cap with holders its
//! decision's own pass refuses reads once more. The index's lookup reads
//! within the workers not refused, a tree's match is drawn again among its
//! other workers, and the holders that pass stand. The cases hold the four
//! caps a second read holds, its order, what it leaves as made, and the
//! namings that ask no test: one under its cap, one of a profile with no
//! sample, one the record of sent prefixes fills, one the public entry
//! makes, and one behind a pin's answer.

use std::{cell::Cell, collections::BTreeSet};

use super::*;

impl Bed {
    /// What a request is named under `kept` as the test its decision's own
    /// pass asks of a full cap's holders ([`decide_hashed`]), decided by a
    /// shed. `key` is its entry in the token tree, where its host names one.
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

    /// [`Self::decide_kept`] under a pass that refuses the rows of
    /// `refused` and keeps every other, and how many times its test was
    /// asked.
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

/// Stores the first blocks of `asked` in `index` for each worker of
/// `held`, a worker's place in the list and its depth in blocks.
fn held_by(index: &ChainIndex, asked: &PromptHashes, held: &[(usize, usize)]) {
    let hashes = hashes_of(asked);
    for &(at, depth) in held {
        store(index, at, &hashes[..depth]);
    }
}

/// A list of eight workers under a sample of `sample`, over an index in
/// which the workers of `held` hold the first blocks of a prompt of six:
/// the bed, and the prompt.
pub(super) fn refused_bed(sample: u32, held: &[(usize, usize)]) -> (Bed, PromptHashes) {
    refused_bed_of(8, sample, held)
}

/// [`refused_bed`] over a list of `count` workers.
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

/// The rows of a naming's holders.
pub(super) fn rows_of(named: &Named) -> Vec<u32> {
    named.holders.iter().map(|&(row, _, _)| row).collect()
}

/// A naming of the index's that fills its cap with holders the pass refuses
/// reads once more, within the workers not refused. Under a sample of two
/// the two workers that hold the prompt deepest are refused, and the two
/// that hold less of it are named. With one of those refused as well, the
/// one that passes stands alone. The warming rows stand as the first naming
/// made them.
///
/// The classic policy takes its deepest holders among the workers it may
/// send to. Where none of the deepest is one, it reads every holder that
/// is (`top_group` and `holders_at` in
/// `model_gateway/src/policies/cache_aware.rs`).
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

/// A naming none of whose holders the pass refuses stands as it was made:
/// the same rows by the same draw, and its first holder is the one holder
/// asked. Three workers hold the prompt alike under a sample of two, so a
/// decision's seed draws the two.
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

/// A naming one of whose holders passes stands as it was made. Under a
/// sample of two the deeper of the two holders named is refused and the
/// other passes: the index is not read again, the refused row stays named
/// for the pass to drop, and the holder behind the two is not read.
///
/// The classic policy drops a worker it may not send to from the deepest
/// holders it drew, and keeps the rest of them (`holders_at` in
/// `model_gateway/src/policies/cache_aware.rs`).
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

/// Where the pass refuses every holder, the first naming stands as it was
/// made: the pass drops its rows itself, or reads them where a soft filter
/// of it steps aside. Under a sample of one, both holders are refused.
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

/// A naming reads four caps more, once, and no further. Under a sample of
/// one, four refused holders stand ahead of one that passes: the second
/// read holds it, the last of its four, and names it. With a fifth refused
/// holder ahead of a sixth that passes, the read ends one short of it, and
/// the first naming stands: the deepest holder, which the pass refuses.
/// Either way the test is asked twice, once a read: no holder is asked
/// twice.
///
/// The classic policy has no such bound. Where none of its deepest holders
/// is a worker it may send to, it reads every holder that is (`top_group`
/// in `model_gateway/src/policies/cache_aware.rs`).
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

/// A second read names a deeper holder that passes ahead of a shallower
/// one: its holders are asked in the lookup's own order, the deepest
/// first, whatever their order in the list. Under a sample of one the
/// deepest holder is refused, and of the two behind it that pass the later
/// in the list holds more of the prompt: it is named, at every seed.
///
/// The classic policy ranks the workers it may send to by what each holds
/// of the request, the deepest first (`top_group` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_second_read_names_a_deeper_holder_ahead_of_a_shallower_one() {
    let (bed, asked) = refused_bed(1, &[(0, 6), (1, 2), (2, 4), (3, 1)]);
    for seed in 0..32 {
        let facts = request(&asked, seed, NOW);
        let (named, _) = bed.refusing(&facts, None, None, &[0]);
        assert_eq!(named.holders, [(2, 4, 0)], "seed {seed}");
    }
}

/// The holders of a second read that pass are named together, a cap of
/// them at most, wherever they stand in the read. Under a sample of two
/// the two deepest holders are refused, and so are three of the five
/// behind them: the two that pass stand third and fifth in the read, a
/// cap's worth apart, and both are named. With a third holder that passes
/// behind them, the two deepest of the three stand: the cap.
///
/// The classic policy takes every holder of its top group that it may send
/// to (`top_group` and `holders_at` in
/// `model_gateway/src/policies/cache_aware.rs`).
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

/// The holders of one depth are asked in an order of the second read's own
/// draw. Under a sample of one the deepest holder is refused, and four
/// workers hold the prompt alike behind it and pass: one of them is named,
/// and the seed says which.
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

/// A naming under its cap asks no test: it hides no holder. One worker
/// holds the prompt under a sample of two, and the pass refuses it.
#[test]
fn a_naming_under_its_cap_asks_no_test() {
    let (bed, asked) = refused_bed(2, &[(0, 4)]);
    let facts = request(&asked, 7, NOW);
    let (named, asked_times) = bed.refusing(&facts, None, None, &[0]);
    assert_eq!(named.holders, [(0, 4, 0)]);
    assert_eq!(asked_times, 0);
}

/// Where the pass alone can say which rows stay, its test answers none,
/// and the naming stands as made behind that one ask. Under a sample of
/// one, the deepest holder stays named.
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

/// A request held to places reads once more within them. Under a sample of
/// one the deepest holder among its places is refused: the next one among
/// them is named, then the one behind that. A deeper holder outside the
/// places is never named.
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

/// A list of twenty workers under a sample of `sample`, whose host lends a
/// token tree that holds one prompt for its first `tenants` workers: the
/// bed, and the prompt's token ids.
pub(super) fn refused_tree(sample: u32, tenants: u32) -> (Bed, Vec<u32>) {
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, sampled(sample), 20);
    let asked = tokens(1_000, 4);
    for at in 0..tenants {
        bed.keyed(&asked, 0, Some(at));
    }
    (bed, asked)
}

/// The rows a request of `asked` is named inside the lent tree under
/// `seed`: with no test, and under a pass that refuses the rows of
/// `refused`, with how many times its test was asked.
fn drawn_in_tree(bed: &Bed, asked: &[u32], seed: u64, refused: &[u32]) -> (Named, Named, u32) {
    let hashes = hashed(asked);
    let facts = request(&hashes, seed, NOW);
    let key = || TokenKey::of(Cow::Borrowed(asked), 0);
    let plain = bed.decide_keyed(&facts, Some(key()), None);
    let (named, asked_times) = bed.refusing(&facts, None, Some(key()), refused);
    (plain.expect("rows named"), named, asked_times)
}

/// A tree's match that names more workers than the sample is a draw of
/// them, and behind a draw full of holders the pass refuses one more draw
/// is made among the match's other workers. Eight workers hold the prompt
/// in the lent tree under a sample of four, and the pass keeps two of them.
/// Whatever the seed, one of the two is named. Where the first draw held
/// neither, the two alone stand. Where it held one, it stands as made. The
/// match's own two numbers stand either way.
///
/// The classic policy takes every tenant of a match that it may send to
/// (`select_matched_candidate` in
/// `model_gateway/src/policies/cache_aware.rs`).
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

/// A tree's match within the sample asks no test: every worker it found is
/// named. A draw every holder of which the pass refuses stands as it was
/// first made.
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

/// A tree's second draw holds four caps, and no further. Under a sample of
/// one, five workers hold the prompt and the pass keeps one: the first draw
/// and the four of the second read all five, so that worker is named at
/// every seed, behind two asks at most. Of six workers with one kept, a
/// seed whose two draws miss it leaves the first draw standing, a worker
/// the pass refuses.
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

/// A tree's second draw names a cap of the holders that pass, wherever
/// they stand in it, in an order of its own draw. Ten workers hold the
/// prompt in the lent tree under a sample of two, and the pass keeps
/// three. Where the first draw held none of the three, two of them are
/// named, and the seed says which two.
///
/// The classic policy takes every tenant of a match that it may send to
/// (`select_matched_candidate` in
/// `model_gateway/src/policies/cache_aware.rs`).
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

/// A profile whose picker takes no sample is named every holder: its
/// naming has no cap to fill, hides no holder, and asks no test. Twenty
/// workers hold the prompt, and the pass refuses every one.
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

/// The warming rows are not asked: a naming's second read leaves them as
/// the first naming made them. Fourteen workers hold the prompt, and the ten
/// behind them nothing, so those ten are thin and a sample of four draws
/// four of them. The pass keeps two of the fourteen holders. Whatever the
/// seed, the holders that stand are among the two, and the warming rows
/// are the ones a naming under no test names.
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

/// A cap the record fills stands as made, and the test is not asked. Under
/// a hash index whose host lends no placement map, the record names the
/// workers a head was sent to until the model's first cache event. Three
/// were sent it under a sample of two, and the pass refuses all three. The
/// naming's second read is the index's, and this naming asks the index
/// nothing. A decision that may be asked again is told nothing of the cap
/// for it, over a list that its profile draws from too, and is asked once.
///
/// The classic policy has no such road: under a hash index it reads its
/// table of placements (`live_holders_in` in
/// `crates/kv_index/src/placements.rs`), which a host lends the engine.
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

/// The lookup's public entry hands a naming no test of a pass's
/// ([`decide`]): a host of its own decides a side's phase asked alone
/// through it. A full sample stands as made there. Under a sample of one
/// the deepest holder is named alone, whatever a pass would refuse, where
/// the engine's own entry under a pass that refuses that holder names the
/// one behind it.
#[test]
fn the_public_entry_asks_a_full_sample_no_test() {
    let (bed, asked) = refused_bed(1, &[(0, 4), (1, 2)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    assert_eq!(plain.holders, [(0, 4, 0)]);
    let (read_past, _) = bed.refusing(&facts, None, None, &[0]);
    assert_eq!(read_past.holders, [(1, 2, 0)]);
}

/// A pin's answer handed through the lookup asks the naming's test of
/// nothing ([`decide_behind`]): the answer is made, and a full sample
/// stands as made behind it. Under a sample of one the deepest holder is
/// named alone, so a pin to the holder behind it states a miss. Under a
/// sample of two both are named, and the same pin states its worker's two
/// blocks.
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
