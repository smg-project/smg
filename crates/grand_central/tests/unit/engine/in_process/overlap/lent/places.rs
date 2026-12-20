use super::*;

#[test]
fn a_held_request_is_named_its_holders_among_its_places() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 2);
    for at in 0..20 {
        store(&index, at, &hashes_of(&asked));
    }
    let bed = Bed::new(affinity, preset("cache_aware"), 20);
    for seed in 0..32 {
        let named = bed.held_to(&request(&asked, seed, NOW), &[3, 17]);
        assert_eq!(named.holders, [(3, 2, 0), (17, 2, 0)], "seed {seed}");
    }
    let named = bed.decide(&request(&asked, 7, NOW), None).expect("rows");
    assert_eq!(named.holders.len(), 16);
}

#[test]
fn a_held_request_is_named_the_deepest_holder_among_its_places() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 8);
    let hashes = hashes_of(&asked);
    for at in 0..17 {
        store(&index, at, &hashes);
    }
    store(&index, 19, &hashes[..3]);
    index.intern_worker(&address(18)).expect("a number");
    let bed = Bed::new(affinity, preset("cache_aware"), 20);
    for seed in 0..32 {
        let named = bed.held_to(&request(&asked, seed, NOW), &[18, 19]);
        assert_eq!(named.holders, [(19, 3, 0)], "seed {seed}");
        let named = bed.decide(&request(&asked, seed, NOW), None).expect("rows");
        assert!(named
            .holders
            .iter()
            .all(|&(row, held, _)| row < 17 && held == 8));
    }
    // The request's mask is the table's: a worker that gains its first blocks while the table
    // stands is not named in that second.
    store(&index, 18, &hashes);
    let named = bed.held_to(&request(&asked, 0, NOW), &[18, 19]);
    assert_eq!(named.holders, [(19, 3, 0)]);
    let named = bed.decide(&request(&asked, 0, NOW), None).expect("rows");
    assert!(named.holders.iter().all(|&(row, _, _)| row < 17));
}

#[test]
fn a_held_request_of_text_is_named_a_trees_workers_among_its_places() {
    let (affinity, _) = lending_text(false);
    let bed = Bed::new(affinity, sampled(4), 20);
    let asked = text(1_000, 4);
    for at in 0..8 {
        bed.worded(&asked, 0, Some(at));
    }
    let hashes = worded(&asked);
    let key = || TextKey {
        text: Cow::Borrowed(&asked),
        marker: 0,
    };
    for seed in 0..32 {
        let facts = request(&hashes, seed, NOW);
        let named = bed.decide_entered(&facts, Some(&[2, 5]), (None, Some(key())), None);
        let named = named.expect("rows named");
        assert_eq!(named.holders, [(2, 0, 4), (5, 0, 4)], "seed {seed}");
    }
    assert_eq!(bed.worded(&asked, 0, None).len(), 4);
}
