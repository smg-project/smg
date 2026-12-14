//! A decision that may be asked again ([`Again`]). The lookup tells it
//! that its naming fills the cap and asks no test ahead of it. The
//! decision's own draw asks the pass's filters about the holders named,
//! and where they keep none it makes no decision: the lookup reads past
//! the naming and asks once more, and says so. A naming under its cap
//! says nothing. The cases hold both roads to one naming, a decision
//! asked once behind the test and one asked again. They hold what the
//! second saves too: a naming whose holder passes is decided once behind no
//! test, and a holder its draw refused is not asked a second time.

use std::cell::RefCell;

use super::{
    second_read::{refused_bed, refused_bed_of, refused_tree, rows_of},
    *,
};

/// The word of a decision that may be asked again.
enum Twice {}

impl Again for Twice {
    const ASKS: bool = true;
}

/// What a decision that may be asked again was asked: the rows of each ask
/// with the word of the cap said beside them, and the holders' rows each
/// ask of the pass's test was handed.
type Asked = (Vec<(Named, Cap)>, Vec<Vec<u32>>);

impl Bed {
    /// What a request is named for a decision that may be asked again,
    /// under a pass that refuses the rows of `refused` and keeps every
    /// other. `key` is its entry in the token tree, where its host names
    /// one.
    ///
    /// The decision answers as the engine's does. Handed a naming that is
    /// said to fill its cap, a draw (`drawn`) makes none where its
    /// filters refuse each holder named, and says that they were asked. A
    /// road that asks no filter makes none either, and says nothing of a
    /// filter. Every other ask is decided, by a shed.
    ///
    /// Each ask holds the lookup's word beside the facts to the naming's
    /// own: it is said beside a naming that says its cap, and beside no
    /// other. A caller hands the plain decision by that word alone.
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

/// [`refused_bed`] over a list of sixteen workers, the least that the
/// profile draws from: the table of such a list leaves a full naming's
/// test to the draw of a decision that may be asked again.
fn drawn_bed(sample: u32, held: &[(usize, usize)]) -> (Bed, PromptHashes) {
    refused_bed_of(16, sample, held)
}

/// A naming one of whose holders passes is decided once, behind no test of
/// the lookup's: the draw's own filters keep the holder. Under a sample of
/// two the deeper of the two holders named is refused and the other passes.
/// The decision is told that the cap is filled, and the rows are those a
/// decision asked once is named behind its test.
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

/// A full naming whose draw refuses each holder is read past, and the
/// decision is asked once more over the holders behind them, as the ask
/// behind its answer. Under a sample of two the two deepest holders are
/// refused. The test is asked of no holder first, for whether it answers
/// at all, and then of the second read's two: neither refused holder is
/// asked again.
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

/// A road that asks no filter about a holder has the test asked first, of
/// the holders named: a claim and a request held to places answer so.
/// Where a holder passes the naming stands, and where none does it is read
/// past. Either way the decision is asked once more, as the ask behind
/// its answer.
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

/// Both roads name a request alike, whatever the pass refuses. Six lists
/// under a sample of one or two, each under every set of refused rows among
/// its first eight, at four seeds: the rows that a decision asked again is
/// decided over are the rows that a decision asked once is named behind
/// its test, whether its draw asked the filters or a road of it asked none.
/// So over a list of eight workers, whose decision is told nothing of the
/// cap, and over one of sixteen, whose decision is.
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

/// A request held to places is named alike on both roads, within its
/// places. Under a sample of one the deepest holder among them is refused,
/// then the next: the one behind is named, and a deeper holder outside the
/// places never is. No draw answers such a request, so its decision is
/// told nothing of the cap and is asked once behind the test.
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

/// A naming under its cap is decided once and asks no test, and nothing is
/// said of the cap: it hides no holder. One worker holds the prompt under
/// a sample of two, and the pass refuses it.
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

/// A list too short for its profile to draw from is told nothing of the
/// cap: its decision is written whole and draws nothing, so no filter of
/// a draw's would be asked about a holder. The test is asked ahead of the
/// decision, of the holders named, and the decision is asked once. Eight
/// workers under a sample of two, the two deepest holders refused.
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

/// A profile whose picker takes no sample has no cap to fill: its naming holds
/// every holder and hides none. Twenty workers hold the prompt, the pass
/// refuses every one, and the decision is asked once.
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

/// The rows a request of `asked` is named inside the lent tree under
/// `seed`, by a decision asked once and by one asked again, each under a
/// pass that refuses the rows of `refused`.
fn in_tree(bed: &Bed, asked: &[u32], seed: u64, refused: &[u32]) -> (Named, Asked) {
    let hashes = hashed(asked);
    let facts = request(&hashes, seed, NOW);
    let key = || TokenKey::of(Cow::Borrowed(asked), 0);
    let (once, _) = bed.refusing(&facts, None, Some(key()), refused);
    let again = bed.asked_again(&facts, None, Some(key()), refused, true);
    (once, again)
}

/// A tree's draw of more workers than the sample is said to fill the cap,
/// and one its decision's draw refuses is made again among the match's other
/// workers. Eight workers hold the prompt in the lent tree under a sample
/// of four, and the pass keeps two of them. Whatever the seed, both roads
/// name the request alike. Where the first draw held one of the two, the
/// decision is asked once behind no test. Where it held neither, the test
/// is asked of none of the four drawn.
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

/// A tree's match within the sample says nothing of the cap: every worker
/// it found is named. Four workers hold the prompt under a sample of
/// four, the pass refuses each, and the decision is asked once behind no
/// test.
#[test]
fn a_trees_match_within_the_sample_is_told_no_cap() {
    let (bed, asked) = refused_tree(4, 4);
    let (once, (asks, tests)) = in_tree(&bed, &asked, 7, &[0, 1, 2, 3]);
    assert_eq!(rows_of(&once), [0, 1, 2, 3]);
    assert_eq!(asks, [(once, Cap::Unsaid)]);
    assert!(tests.is_empty(), "{tests:?}");
}
