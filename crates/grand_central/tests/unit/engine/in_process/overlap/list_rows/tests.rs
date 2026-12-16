//! A list's rows at an address against a search of its rows sorted by
//! address hash.

use smg_worker::test_support::ready_worker;

use super::*;

/// The next draw of a xorshift stream.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// The rows at `address` that a search of the rows sorted by address hash
/// finds, ascending and checked against the address.
fn searched(workers: &[Arc<dyn Worker>], address: &str) -> Vec<u32> {
    let word = |worker: &Arc<dyn Worker>| address_word(worker.url());
    let mut sorted: Vec<(u64, u32)> = workers.iter().map(word).zip(0u32..).collect();
    sorted.sort_unstable();
    let word = address_word(address);
    let from = sorted.partition_point(|&(other, _)| other < word);
    let run = sorted
        .iter()
        .skip(from)
        .take_while(|&&(other, _)| other == word);
    let at = |row: &u32| {
        workers
            .get(*row as usize)
            .is_some_and(|w| w.url() == address)
    };
    run.map(|&(_, row)| row).filter(at).collect()
}

#[test]
fn the_rows_at_an_address_are_those_a_search_of_the_rows_sorted_by_hash_finds() {
    let pool: Vec<Arc<dyn Worker>> = (0..12)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), "model"))
        .collect();
    let mut twice = 0;
    for seed in 1..=200u64 {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let len = next(&mut state) % 20;
        let drawn = (0..len).filter_map(|_| pool.get((next(&mut state) % 12) as usize));
        let workers: Vec<Arc<dyn Worker>> = drawn.map(Arc::clone).collect();
        let by_address = RowsByAddress::of(&workers);
        for address in pool.iter().map(|worker| worker.url()) {
            let mut rows = Vec::new();
            by_address.rows_at(&workers, address, |row| rows.push(row));
            let expected = searched(&workers, address);
            twice += usize::from(expected.len() > 1);
            assert_eq!(rows, expected, "seed {seed}, {address}");
        }
    }
    assert!(twice > 50, "{twice} addresses listed twice");
}
