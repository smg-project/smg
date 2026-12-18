use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use super::{Blocks, Minted, BLOCK, BLOCKS, BLOCK_BITS, KEPT, MARK};
use crate::tracking::lease::LeaseId;

impl Blocks {
    /// The terms whose tables are kept, the newest first.
    pub(in crate::store::memory) fn kept_terms(&self) -> Vec<u64> {
        self.kept.load().iter().map(|table| table.term).collect()
    }

    /// Leave `left` ids without minting nearly 2^32. Assign blocks through the next id to `file`
    /// and return the remainder of that block. If spent, all blocks are claimed and none remain.
    pub(in crate::store::memory) fn spend(&self, term: u64, left: u32, file: u8) -> Minted {
        let next = u64::from(u32::MAX - left) + 1;
        let block = next >> BLOCK_BITS;
        let claimed = (block + 1).min(u64::from(BLOCKS));
        let kept = self.claimed.load(Ordering::Acquire) & KEPT;
        let word = Self::word(term) | kept | claimed;
        self.claimed.store(word, Ordering::Release);
        for named in self.files.iter().take(claimed as usize) {
            named.store(file, Ordering::Release);
        }
        let within = next as u32 & (BLOCK - 1);
        Minted {
            term,
            next: next as u32,
            left: if left == 0 { 0 } else { BLOCK - within },
        }
    }
}

fn id(term: u64, counter: u32) -> LeaseId {
    LeaseId(term << u32::BITS | u64::from(counter))
}

/// A file claims a block when it mints the first id in it.
#[test]
fn one_file_mints_the_counter_from_1_on_across_its_blocks() {
    let blocks = Blocks::default();
    let mut file = Minted::default();
    let first = [(); 3].map(|()| file.mint(&blocks, 0, 0));
    assert_eq!(first, [Some(1), Some(2), Some(3)]);
    let mut file = blocks.spend(0, u32::MAX - (BLOCK - 2), 0);
    let across = [(); 3].map(|()| file.mint(&blocks, 0, 0));
    assert_eq!(across, [Some(BLOCK - 1), Some(BLOCK), Some(BLOCK + 1)]);
    assert_eq!(Minted::default().mint(&blocks, 0, 1), Some(2 * BLOCK));
}

/// Skipping zero shortens the first block by one id.
#[test]
fn one_file_mints_its_first_block_to_its_end() {
    let blocks = Blocks::default();
    let mut file = Minted::default();
    let mut last = 0_u32;
    for _ in 0..=BLOCK {
        let counter = file.mint(&blocks, 0, 0).expect("a block is left");
        assert_eq!(counter, last + 1, "the id behind {last}");
        last = counter;
    }
    assert_eq!(last, BLOCK + 1);
    assert_eq!(Minted::default().mint(&blocks, 0, 1), Some(2 * BLOCK));
}

/// A file that spends its block takes the next free block regardless of intervening owners.
#[test]
fn an_id_names_the_file_that_minted_it() {
    let blocks = Blocks::default();
    let mut files = [(); 3].map(|()| Minted::default());
    let mut minted = Vec::new();
    for _ in 0..4 {
        for (at, file) in (0..).zip(&mut files) {
            let counter = file.mint(&blocks, 0, at).expect("a block is left");
            minted.push((usize::from(at), id(0, counter)));
        }
    }
    for &(at, lease) in &minted {
        assert_eq!(blocks.file_of(lease, files.len()), at, "{lease:?}");
    }
    let ids: BTreeSet<u64> = minted.iter().map(|(_, lease)| lease.0).collect();
    assert_eq!(ids.len(), minted.len(), "no id twice");
    files[1].left = 0;
    let counter = files[1].mint(&blocks, 0, 1).expect("a block is left");
    assert_eq!(counter, 3 * BLOCK);
    assert_eq!(blocks.file_of(id(0, counter), files.len()), 1);
}

/// Minting can cross the three-quarter mark. Exhaustion stops every file in that term.
#[test]
fn the_claim_past_the_last_block_fails_as_a_spent_term() {
    let blocks = Blocks::default();
    let mut file = blocks.spend(0, 1, 0);
    assert_eq!(file.mint(&blocks, 0, 0), Some(u32::MAX));
    assert_eq!(file.mint(&blocks, 0, 0), None, "the counter is spent");
    assert_eq!(Minted::default().mint(&blocks, 0, 1), None, "for each file");
    let nothing_left = blocks.spend(0, 0, 0).mint(&blocks, 0, 0);
    assert_eq!(nothing_left, None, "spent whole");

    let (blocks, mark, at) = (Blocks::default(), 3_u32 << 30, 3 * BLOCKS / 4);
    assert_eq!((at, mark), (3_072, at << BLOCK_BITS));
    let mut file = blocks.spend(0, u32::MAX - (mark - 2), 0);
    let at_the_mark = [(); 2].map(|()| file.mint(&blocks, 0, 0));
    assert_eq!(at_the_mark, [Some(mark - 1), Some(mark)]);
    assert_eq!(
        Minted::default().mint(&blocks, 0, 1),
        Some((at + 1) << BLOCK_BITS)
    );
}

/// Even at the host's file limit, the first blocks use just 1/16 of the counter.
#[test]
fn the_first_ids_of_the_most_files_leave_the_term_its_span() {
    let blocks = Blocks::default();
    blocks.rise(1, std::iter::empty());
    let first = |file: u8| Minted::default().mint(&blocks, 1, file);
    let firsts: Vec<_> = (0..=u8::MAX).map(first).collect();
    let highest = firsts.iter().max().copied().flatten();
    assert!(firsts.iter().all(Option::is_some), "a block a file");
    assert_eq!(highest, Some(u32::from(u8::MAX) << BLOCK_BITS));
    assert!(highest < Some(1 << 28), "under a sixteenth of the counter");
    for (file, counter) in (0..=u8::MAX).zip(&firsts) {
        let lease = id(1, counter.expect("a block a file"));
        assert_eq!(blocks.file_of(lease, 256), usize::from(file));
    }
}

/// Unused ids and file assignments from the old term must not carry into the new one.
#[test]
fn a_rise_starts_the_blocks_again_and_drops_a_table_no_lease_holds() {
    let blocks = Blocks::default();
    let mut file = Minted::default();
    assert_eq!(file.mint(&blocks, 0, 1), Some(1));
    file.left = 0;
    assert_eq!(file.mint(&blocks, 0, 1), Some(BLOCK));
    assert_eq!(blocks.file_of(id(0, 1), 2), 1, "by the table");

    blocks.rise(5, std::iter::empty());
    assert_eq!(blocks.claim(0, 1), None, "a term that led claims nothing");
    assert_eq!(file.mint(&blocks, 5, 1), Some(1));
    assert_eq!(blocks.file_of(id(5, 1), 2), 1, "the new term's claim");
    assert_eq!(blocks.file_of(id(5, BLOCK), 2), 0, "the old byte is gone");
    assert_eq!(blocks.file_of(id(0, 1), 2), 0, "by its block: no table");
    assert_eq!(blocks.file_of(id(0, BLOCK), 2), 1, "by its block as well");
    assert!(blocks.kept.load().is_empty());
}

/// While the lease stays on file, `Completed` must reach its minting file across rises on the
/// same replica. Keep at most one table per term with leases on file.
#[test]
fn a_rise_keeps_the_table_of_a_term_that_holds_a_lease() {
    let blocks = Blocks::default();
    let first = |term: u64, file: u8| {
        let counter = Minted::default().mint(&blocks, term, file);
        id(term, counter.expect("the term's first block"))
    };
    // By their blocks alone both ids would name the first file.
    let lease = first(0, 2);
    blocks.rise(1, [lease].into_iter());
    assert_eq!(blocks.file_of(lease, 3), 2, "kept at the rise past it");
    let next = first(1, 1);
    assert_eq!((blocks.file_of(lease, 3), blocks.file_of(next, 3)), (2, 1));
    blocks.rise(2, [lease, next].into_iter());
    assert_eq!((blocks.file_of(lease, 3), blocks.file_of(next, 3)), (2, 1));
    assert_eq!(blocks.kept.load().len(), 2, "a table a term that holds");
    let own = LeaseId(1 << 63 | u64::from(BLOCK));
    blocks.rise(3, [lease, own].into_iter());
    assert_eq!((blocks.file_of(lease, 3), blocks.file_of(next, 3)), (2, 0));
    assert_eq!(blocks.kept.load().len(), 1, "the ended term's is gone");
    assert_eq!(blocks.file_of(id(1, 2 * BLOCK), 3), 2);
}

/// Restoring a lease later cannot revive the table. Its frames must follow the fallback file.
#[test]
fn a_kept_table_goes_at_the_first_rise_behind_its_last_lease() {
    let blocks = Blocks::default();
    let counter = Minted::default().mint(&blocks, 0, 2);
    let held = id(0, counter.expect("the term's first block"));
    blocks.rise(1, [held].into_iter());
    assert_eq!(blocks.file_of(held, 3), 2, "kept");
    blocks.rise(2, std::iter::empty());
    assert_eq!(blocks.file_of(held, 3), 0, "gone: by its block");
    blocks.rise(3, [held].into_iter());
    assert_eq!(blocks.file_of(held, 3), 0, "restored: by its block still");
    assert!(blocks.kept.load().is_empty());
}

/// Without a leading or kept table, use block number modulo file count, even for gateway ids.
#[test]
fn an_id_of_another_term_names_its_file_by_its_block() {
    let blocks = Blocks::default();
    blocks.rise(9, std::iter::empty());
    let mut file = Minted::default();
    assert_eq!(file.mint(&blocks, 9, 3), Some(1));
    let led = id(3, 5 * BLOCK + 17);
    let own = LeaseId(1 << 63 | u64::from(6 * BLOCK));
    assert_eq!(blocks.file_of(id(9, 1), 4), 3, "the leading term's table");
    assert_eq!(
        blocks.file_of(id(3, 1), 4),
        0,
        "no table for a term that led"
    );
    assert_eq!(blocks.file_of(led, 4), 1);
    assert_eq!(blocks.file_of(own, 4), 2);
    for lease in [led, own, id(9, 1)] {
        assert_eq!(blocks.file_of(lease, 1), 0, "{lease:?}");
    }
}

/// With multiple files, unclaimed blocks of the leading term and terms that can still lead
/// are unsettled until the store exceeds 31 term bits. Gateway ids are always settled.
#[test]
fn an_ids_file_is_settled_from_a_claimed_block_or_under_a_term_that_led() {
    let blocks = Blocks::default();
    blocks.rise(9, std::iter::empty());
    let mut file = Minted::default();
    assert_eq!(file.mint(&blocks, 9, 3), Some(1));
    let own = LeaseId(1 << 63 | u64::from(6 * BLOCK));
    for settled in [id(9, 1), id(9, BLOCK - 1), id(3, 5 * BLOCK), own] {
        let named = Some(blocks.file_of(settled, 4));
        assert_eq!(blocks.settled(settled, 4), named, "{settled:?}");
    }
    for open in [id(9, BLOCK), id(9, 5 * BLOCK + 17), id(10, 1)] {
        assert_eq!(blocks.settled(open, 4), None, "{open:?}");
        assert_eq!(blocks.settled(open, 1), Some(0), "one file: {open:?}");
    }
    let mut other = Minted::default();
    assert_eq!(other.mint(&blocks, 9, 2), Some(BLOCK));
    assert_eq!(blocks.settled(id(9, BLOCK), 4), Some(2));
    blocks.rise(10, std::iter::empty());
    assert_eq!(blocks.settled(id(9, 5 * BLOCK + 17), 4), Some(1));
    assert_eq!(blocks.settled(id(10, 1), 4), None);
    // Keeping a table claims no block in the next term.
    blocks.rise(11, [id(10, 1)].into_iter());
    assert_eq!(blocks.kept_terms(), [10]);
    assert_eq!(blocks.settled(id(11, 1), 4), None);
}

/// Restore claims through the block only for an id of the leading term with a counter below
/// the mark, while the store's term fits in 31 bits. New blocks use block number modulo file count.
#[test]
fn a_restore_claims_the_blocks_up_to_an_id_of_the_leading_term() {
    let blocks = Blocks::default();
    blocks.rise(1, std::iter::empty());
    let mut file = Minted::default();
    assert_eq!(file.mint(&blocks, 1, 2), Some(1));
    let listed = id(1, 5 * BLOCK + 17);
    assert_eq!(blocks.settled(listed, 4), None);
    assert_eq!(blocks.claim_to(1, listed, 4), Some(1), "block 5 among 4");
    for (block, named) in [(0, 2), (1, 1), (4, 0), (5, 1)] {
        let held = id(1, block * BLOCK + 1);
        assert_eq!(blocks.settled(held, 4), Some(named), "block {block}");
    }
    assert_eq!(
        blocks.settled(id(1, 6 * BLOCK), 4),
        None,
        "the block behind"
    );
    assert_eq!(Minted::default().mint(&blocks, 1, 3), Some(6 * BLOCK));
    assert_eq!(file.mint(&blocks, 1, 2), Some(2));
    // An existing claim keeps its file without advancing the count.
    assert_eq!(blocks.claim_to(1, id(1, 6 * BLOCK + 9), 4), Some(3));
    assert_eq!(blocks.claim_to(1, id(1, 3), 4), Some(2));
    assert_eq!(Minted::default().mint(&blocks, 1, 0), Some(7 * BLOCK));
    let mark = u32::from(MARK) << BLOCK_BITS;
    assert_eq!((MARK, mark), (3_072, 3 << 30));
    for other in [id(2, 9 * BLOCK), id(0, 9 * BLOCK), id(1, mark)] {
        assert_eq!(blocks.claim_to(1, other, 4), None, "{other:?}");
    }
    assert_eq!(blocks.claim_to(3, id(3, 9 * BLOCK), 4), None, "no lead");
    assert_eq!(blocks.settled(id(1, 9 * BLOCK), 4), None, "nothing moved");
    assert_eq!(blocks.claim_to(1, id(1, mark - 1), 4), Some(3));
    assert_eq!(Minted::default().mint(&blocks, 1, 0), Some(mark));
    let past = Blocks::default();
    past.rise(1, std::iter::empty());
    past.rise(1 << 31, std::iter::empty());
    assert_eq!(past.claim_to(1, listed, 4), None, "past 31 bits");
    assert_eq!(past.settled(listed, 4), Some(0), "no byte is written");
}

#[test]
fn a_block_past_the_first_256_names_its_file_as_any_block_does() {
    let blocks = Blocks::default();
    // Truncating block 301 to a byte would select block 45, owned by file 0.
    let [held, next] = [300_u32, 301].map(|block| block << BLOCK_BITS);
    let mut first = blocks.spend(0, u32::MAX - held + 1, 0);
    let mut second = Minted::default();
    let minted = [first.mint(&blocks, 0, 0), second.mint(&blocks, 0, 2)];
    assert_eq!(minted, [Some(held), Some(next)]);
    let lease = id(0, next);
    assert_eq!(blocks.file_of(lease, 3), 2, "the leading table");
    blocks.rise(1, [lease].into_iter());
    assert_eq!(blocks.file_of(lease, 3), 2, "the kept table");
    blocks.rise(2, std::iter::empty());
    assert_eq!(blocks.file_of(lease, 3), 1, "its number, 301, among 3");
}

/// Claims must serialize. Bound waits and claim counts to catch a missing or endless claimant.
#[test]
fn two_files_that_claim_at_once_take_each_block_once() {
    const TERMS: u64 = 200;
    let end = Instant::now() + Duration::from_secs(60);
    let blocks = Blocks::default();
    let (term, taken) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut totals = Vec::new();
    thread::scope(|scope| {
        for file in [0_u8, 1] {
            let (blocks, term, taken) = (&blocks, &term, &taken);
            scope.spawn(move || {
                for under in 1..=TERMS {
                    while term.load(Ordering::Acquire) < under {
                        if Instant::now() > end {
                            return;
                        }
                        thread::yield_now();
                    }
                    let claims = std::iter::from_fn(|| blocks.claim(under, file));
                    let claims = claims.take(2 * BLOCKS as usize);
                    // The claims of this file, and its end of the term.
                    let claimed = (claims.count() as u64) << u32::BITS | 1;
                    taken.fetch_add(claimed, Ordering::AcqRel);
                }
            });
        }
        for under in 1..=TERMS {
            blocks.rise(under, std::iter::empty());
            taken.store(0, Ordering::Release);
            term.store(under, Ordering::Release);
            let both = loop {
                let taken = taken.load(Ordering::Acquire);
                if taken & u64::from(u32::MAX) == 2 || Instant::now() > end {
                    break taken >> u32::BITS;
                }
                thread::yield_now();
            };
            totals.push(both);
        }
    });
    assert!(
        totals.iter().all(|&both| both == u64::from(BLOCKS)),
        "{totals:?}"
    );
}

/// Every published id stays on file across rises. A cleared byte would send it to file 0.
/// On one core, these concurrency tests may miss the overlap between reads, claims and rises.
#[test]
fn a_read_beside_a_rise_is_of_one_standing() {
    /// Stop the reader even if the rising thread unwinds.
    struct Ends<'a>(&'a AtomicBool);
    impl Drop for Ends<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    const TERMS: u64 = 200;
    let blocks = Blocks::default();
    let first = |term: u64| {
        let counter = Minted::default().mint(&blocks, term, 1);
        id(term, counter.expect("the term's first block"))
    };
    let mut on_file = vec![first(0)];
    let (newest, done) = (AtomicU64::new(on_file[0].0), AtomicBool::new(false));
    let wrong = thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut wrong = 0_u64;
            while !done.load(Ordering::Acquire) {
                let lease = LeaseId(newest.load(Ordering::Acquire));
                wrong += u64::from(blocks.file_of(lease, 2) != 1);
            }
            wrong
        });
        let ends = Ends(&done);
        for term in 1..=TERMS {
            blocks.rise(term, on_file.iter().copied());
            let lease = first(term);
            on_file.push(lease);
            newest.store(lease.0, Ordering::Release);
        }
        drop(ends);
        reader.join().expect("the reader ends")
    });
    assert_eq!(wrong, 0, "an id read by a table that is not its term's");
}

/// A claim publishes the file byte before the count. `settled` must read the count first.
#[test]
fn a_block_under_claim_is_not_settled_before_its_byte_is_written() {
    const ROUNDS: usize = 32;
    let round = || {
        let blocks = Blocks::default();
        let (reads, done) = (AtomicBool::new(false), AtomicBool::new(false));
        thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut wrong = 0_u64;
                let file = |block: u32| blocks.settled(id(0, block << BLOCK_BITS | 1), 4);
                while !done.load(Ordering::Acquire) {
                    let next = blocks.claimed.load(Ordering::Acquire) as u32;
                    if let Some(last) = next.checked_sub(1) {
                        wrong += u64::from(file(last) != Some(3));
                    }
                    if next < BLOCKS {
                        wrong += u64::from(!matches!(file(next), None | Some(3)));
                    }
                    reads.store(true, Ordering::Release);
                }
                wrong
            });
            while !reads.load(Ordering::Acquire) {
                thread::yield_now();
            }
            let claims = std::iter::from_fn(|| blocks.claim(0, 3));
            let claims = claims.take(2 * BLOCKS as usize).count();
            done.store(true, Ordering::Release);
            let wrong = reader.join().expect("the reader ends");
            assert_eq!(claims, BLOCKS as usize, "a term's blocks, each once");
            wrong
        })
    };
    let wrong: u64 = (0..ROUNDS).map(|_| round()).sum();
    assert_eq!(wrong, 0, "a block read as settled under a cleared byte");
}

/// Once the store's term exceeds 31 bits, minting stops and the last leading table stays fixed.
/// Gateway ids have the high bit set and use their block number throughout.
#[test]
fn a_term_past_31_bits_leads_no_table() {
    for past in [1 << 31, 1 << 31 | 5] {
        let blocks = Blocks::default();
        blocks.rise(4, std::iter::empty());
        assert_eq!(Minted::default().mint(&blocks, 4, 2), Some(1));
        let (own, held) = (id(past, 7 * BLOCK + 9), id(4, 1));
        let files = || (blocks.file_of(own, 3), blocks.file_of(held, 3));
        assert_eq!(files(), (1, 2), "ahead of {past:#x}");
        let open = [id(4, 5 * BLOCK + 3), id(9, 5 * BLOCK + 3)];
        let settled = || open.map(|open| blocks.settled(open, 3));
        assert_eq!(settled(), [None, None]);
        blocks.rise(past, [own, held].into_iter());
        assert_eq!(files(), (1, 2), "under {past:#x}");
        assert_eq!((blocks.claim(past, 0), blocks.claim(4, 0)), (None, None));
        let named = (blocks.settled(own, 3), blocks.settled(held, 3));
        assert_eq!(named, (Some(1), Some(2)));
        // The unclaimed block reads a cleared byte. The other term uses block number modulo 3.
        assert_eq!(settled(), [Some(0), Some(2)]);
        assert!(blocks.kept_terms().is_empty());
        blocks.rise(past + 1, [own, held].into_iter());
        assert_eq!(files(), (1, 2), "behind {past:#x}");
        assert_eq!(settled(), [Some(0), Some(2)]);
    }
}

/// Claims and rises must serialize or a stale claim could write the old term back.
#[test]
fn a_claim_beside_a_rise_leaves_the_risen_term() {
    const TERMS: u64 = 500;
    let blocks = Blocks::default();
    let leading = || blocks.claimed.load(Ordering::Acquire) >> u32::BITS;
    let done = AtomicBool::new(false);
    let back = thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                blocks.claim(leading(), 1);
            }
        });
        let back = (1..=TERMS).filter(|&term| {
            let back = leading() != term - 1;
            blocks.rise(term, std::iter::empty());
            back
        });
        let back = back.count();
        done.store(true, Ordering::Release);
        back
    });
    assert_eq!((back, leading()), (0, TERMS), "a term written back");
}
