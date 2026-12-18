//! When a lookup defers its test to the draw, `Cap::Filled` signals that refused holders
//! may hide a match. A retry must give the same final rows as testing before the decision,
//! without retesting holders the draw already refused.

use std::cell::RefCell;

use super::{
    second_read::{refused_bed, refused_bed_of, refused_tree, rows_of},
    *,
};

enum Twice {}

impl Again for Twice {
    const ASKS: bool = true;
}

/// Rows and cap for each decision call, then the rows passed to each lookup test.
type Asked = (Vec<(Named, Cap)>, Vec<Vec<u32>>);

impl Bed {
    /// `key` is the host's optional token tree entry. On `Cap::Filled`, retry if the draw
    /// rejects every holder or no filter ran. Only the former reports running the filters.
    /// A shed stands for a completed decision. The caller relies on the separate cap flag
    /// alone, so it must agree with the naming.
    pub(super) fn asked_again(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        key: Option<TokenKey<'_>>,
        refused: &[u32],
        drawn: bool,
    ) -> Asked {
        let passes = |holder: &AffinityHolder| !refused.contains(&holder.row);
        let (asks, tests) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));
        let decision = decide_hashed::<Twice>(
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
            &|_, holders, head| {
                assert!(!head, "no lent map decides here: no head is asked");
                let rows = holders.iter().map(|holder| holder.row).collect();
                tests.borrow_mut().push(rows);
                Some(holders.iter().position(passes))
            },
            Instant::now,
            |facts, capped| {
                let named = facts.named.expect("rows named");
                assert_eq!(
                    capped,
                    named.cap != Cap::Unsaid,
                    "the word beside the facts is the naming's own: {:?}",
                    named.cap
                );
                asks.borrow_mut().push((Named::of(named), named.cap));
                if !named.asks_again() {
                    shed()
                } else if !drawn {
                    Decision::again()
                } else if named.holders.iter().any(passes) {
                    shed()
                } else {
                    Decision::again_under(0)
                }
            },
        );
        assert!(decision.pick().is_none(), "the last ask is decided");
        (asks.into_inner(), tests.into_inner())
    }
}

/// Sixteen is the smallest list this profile draws from.
fn drawn_bed(sample: u32, held: &[(usize, usize)]) -> (Bed, PromptHashes) {
    refused_bed_of(16, sample, held)
}

#[test]
fn a_full_naming_whose_holder_passes_is_decided_once_behind_no_test() {
    let (bed, asked) = drawn_bed(2, &[(0, 4), (1, 3), (2, 1)]);
    let facts = request(&asked, 7, NOW);
    let (once, tested) = bed.refusing(&facts, None, None, &[0]);
    assert_eq!(tested, 1, "a decision asked once pays the test");
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0], true);
    assert_eq!(asks, [(once, Cap::Filled)]);
    assert!(tests.is_empty(), "{tests:?}");
}

/// The empty probe checks whether the test answers at all.
#[test]
fn a_full_naming_its_draw_refuses_is_read_past_and_asked_once_more() {
    let (bed, asked) = drawn_bed(2, &[(0, 4), (1, 4), (2, 2), (3, 1)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0, 1], true);
    assert_eq!(asks.len(), 2);
    assert_eq!(asks[0], (plain, Cap::Filled), "the first naming");
    assert_eq!(asks[1].0.holders, [(2, 2, 0), (3, 1, 0)]);
    assert_eq!(asks[1].1, Cap::ReadPast, "the ask behind the answer");
    assert_eq!(tests, [vec![], vec![2, 3], vec![3]]);
}

/// On a retry without a filter result, as for a claim, test the original holders first.
#[test]
fn a_road_that_asks_no_filter_has_the_test_asked_first() {
    let (bed, asked) = drawn_bed(2, &[(0, 4), (1, 4), (2, 2), (3, 1)]);
    let facts = request(&asked, 7, NOW);
    let plain = bed.decide(&facts, None).expect("rows named");
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0], false);
    assert_eq!(asks.len(), 2);
    assert_eq!((&asks[0].0, asks[0].1), (&plain, Cap::Filled));
    let again = (&plain, Cap::ReadPast);
    assert_eq!((&asks[1].0, asks[1].1), again, "it stands as made");
    assert_eq!(tests, [vec![0, 1]]);
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0, 1], false);
    assert_eq!(asks.len(), 2);
    assert_eq!(asks[1].0.holders, [(2, 2, 0), (3, 1, 0)]);
    assert_eq!(tests, [vec![0, 1], vec![2, 3], vec![3]]);
}

#[test]
fn both_roads_name_a_request_alike_whatever_the_pass_refuses() {
    let beds: [(u32, &[(usize, usize)]); 6] = [
        (2, &[(0, 4), (1, 4), (2, 2), (3, 1)]),
        (2, &[(0, 2), (1, 2), (2, 2)]),
        (1, &[(0, 6), (1, 5), (2, 4), (3, 3), (4, 2), (5, 1)]),
        (1, &[(0, 6), (1, 2), (2, 4), (3, 1)]),
        (2, &[(0, 6), (1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1)]),
        (1, &[(0, 4), (1, 2), (2, 2), (3, 2), (4, 2)]),
    ];
    for (count, cap_said) in [(8, false), (16, true)] {
        for (sample, held) in beds {
            let (bed, asked) = refused_bed_of(count, sample, held);
            for set in 0u32..256 {
                let refused: Vec<u32> = (0..8).filter(|row| (set >> row) & 1 == 1).collect();
                for seed in 0..4 {
                    let facts = request(&asked, seed, NOW);
                    let (once, _) = bed.refusing(&facts, None, None, &refused);
                    for drawn in [true, false] {
                        let (asks, _) = bed.asked_again(&facts, None, None, &refused, drawn);
                        let case = (count, sample, &refused, seed, drawn);
                        assert_eq!(asks[0].1 == Cap::Filled, cap_said, "{case:?}");
                        let last = asks.last().map(|(named, _)| named);
                        assert_eq!(last, Some(&once), "{case:?}");
                    }
                }
            }
        }
    }
}

/// Restricting the request to places disables the draw, so the lookup tests first.
#[test]
fn a_request_held_to_places_is_named_alike_on_both_roads() {
    let (bed, asked) = drawn_bed(1, &[(0, 4), (1, 3), (2, 2), (3, 1)]);
    let facts = request(&asked, 7, NOW);
    let places = [1, 2, 3];
    let sets: [&[u32]; 3] = [&[1], &[1, 2], &[1, 2, 3]];
    for refused in sets {
        let (once, _) = bed.refusing(&facts, Some(&places), None, refused);
        assert!(!rows_of(&once).contains(&0), "{refused:?}");
        for drawn in [true, false] {
            let (asks, _) = bed.asked_again(&facts, Some(&places), None, refused, drawn);
            let told: Vec<_> = asks.iter().map(|(named, cap)| (named, *cap)).collect();
            assert_eq!(told, [(&once, Cap::Unsaid)], "{refused:?}, {drawn}");
        }
    }
}

/// Below the cap, even a refused holder hides no other match.
#[test]
fn a_naming_under_its_cap_is_decided_once() {
    let (bed, asked) = drawn_bed(2, &[(0, 4)]);
    let facts = request(&asked, 7, NOW);
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0], true);
    assert_eq!(asks.len(), 1);
    assert_eq!(asks[0].0.holders, [(0, 4, 0)]);
    assert_eq!(asks[0].1, Cap::Unsaid, "a naming that fills no cap");
    assert!(tests.is_empty(), "{tests:?}");
}

/// A short list gets a whole decision, so the lookup cannot rely on a draw to run filters.
#[test]
fn a_list_too_short_to_draw_from_is_told_no_cap() {
    let (bed, asked) = refused_bed(2, &[(0, 4), (1, 4), (2, 2), (3, 1)]);
    let facts = request(&asked, 7, NOW);
    let (asks, tests) = bed.asked_again(&facts, None, None, &[0, 1], true);
    assert_eq!(asks.len(), 1);
    assert_eq!(asks[0].0.holders, [(2, 2, 0), (3, 1, 0)]);
    assert_eq!(asks[0].1, Cap::Unsaid);
    assert_eq!(tests, [vec![0, 1], vec![2, 3], vec![3]]);
}

#[test]
fn a_profile_with_no_sample_is_told_no_cap() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 2);
    for at in 0..20 {
        store(&index, at, &hashes_of(&asked));
    }
    let spec = ruled_by(warm_up(60), |profile| profile.pick = "best".into());
    let bed = Bed::new(affinity, spec, 24);
    let every: Vec<u32> = (0..24).collect();
    let facts = request(&asked, 7, NOW);
    let (asks, tests) = bed.asked_again(&facts, None, None, &every, true);
    assert_eq!(asks.len(), 1);
    assert_eq!((asks[0].0.holders.len(), asks[0].1), (20, Cap::Unsaid));
    assert!(tests.is_empty(), "{tests:?}");
}

fn in_tree(bed: &Bed, asked: &[u32], seed: u64, refused: &[u32]) -> (Named, Asked) {
    let hashes = hashed(asked);
    let facts = request(&hashes, seed, NOW);
    let key = || TokenKey::of(Cow::Borrowed(asked), 0);
    let (once, _) = bed.refusing(&facts, None, Some(key()), refused);
    let again = bed.asked_again(&facts, None, Some(key()), refused, true);
    (once, again)
}

/// With more matches than slots, retry among the workers outside the refused draw.
#[test]
fn a_trees_draw_its_decision_refuses_is_made_again() {
    let (bed, asked) = refused_tree(4, 8);
    let refused = [0, 1, 2, 3, 4, 5];
    let (mut twice, mut one) = (0, 0);
    for seed in 0..64 {
        let (once, (asks, tests)) = in_tree(&bed, &asked, seed, &refused);
        let (first, cap) = &asks[0];
        assert_eq!((first.holders.len(), *cap), (4, Cap::Filled), "seed {seed}");
        let last = asks.last().map(|(named, _)| named);
        assert_eq!(last, Some(&once), "seed {seed}: both roads");
        if rows_of(first).iter().any(|&row| row >= 6) {
            assert_eq!((asks.len(), tests.len()), (1, 0), "seed {seed}");
            one += 1;
        } else {
            assert_eq!(asks.len(), 2, "seed {seed}");
            assert_eq!(asks[1].1, Cap::ReadPast, "seed {seed}: the ask behind");
            assert_eq!(rows_of(&asks[1].0), [6, 7], "seed {seed}");
            let drawn = rows_of(first);
            let again = tests.iter().flatten().any(|row| drawn.contains(row));
            assert!(!again, "seed {seed}: {tests:?} of {drawn:?}");
            twice += 1;
        }
    }
    assert!(twice > 0 && one > 0, "both kinds: {twice}, {one}");
}

/// An exact fit hides no worker, even when every holder fails the filters.
#[test]
fn a_trees_match_within_the_sample_is_told_no_cap() {
    let (bed, asked) = refused_tree(4, 4);
    let (once, (asks, tests)) = in_tree(&bed, &asked, 7, &[0, 1, 2, 3]);
    assert_eq!(rows_of(&once), [0, 1, 2, 3]);
    assert_eq!(asks, [(once, Cap::Unsaid)]);
    assert!(tests.is_empty(), "{tests:?}");
}
