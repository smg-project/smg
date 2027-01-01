use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
};

use super::{id, Blocks, Minted, BLOCK};
use crate::tracking::lease::LeaseId;

thread_local! {
    static HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

pub(in crate::store::memory::blocks) fn on_read() {
    let f = HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(f) = f {
        f();
    }
}

fn with_hook<T>(hook: impl FnOnce() + 'static, f: impl FnOnce() -> T) -> T {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    let _clear = Clear;
    f()
}

/// Deterministic interleaving: `rise()` runs between `settled()`'s initial `claimed` load and its
/// `self.files[block]` byte load, zeroing `self.files` after moving the leaving term to `kept`.
#[test]
fn settled_rechecks_claimed_when_a_rise_zeroes_files_mid_read() {
    // Case 1: leaving term's table is kept in `self.kept` (block 0 claimed by file 2 among 3).
    // Without the seqlock re-check, `settled` returns stale `Some(0)` from the zeroed `self.files`.
    let blocks = Arc::new(Blocks::default());
    let counter = Minted::default().mint(&blocks, 0, 2).expect("block 0");
    let lease = id(0, counter);
    assert_eq!(blocks.settled(lease, 3), Some(2));

    let riser = Arc::clone(&blocks);
    let got = with_hook(
        move || riser.rise(1, [lease].into_iter()),
        || blocks.settled(lease, 3),
    );
    assert_eq!(
        got,
        Some(2),
        "rise moved term 0 to kept; settled must not return zeroed file 0"
    );

    // Case 2: leaving term 0 dropped (no kept table) on block 1 (`1 % 3 == 1`, non-zero fallback).
    // `claimed` becomes `1 << 32` (low 32 bits == 0), so even `>> -> <<` fails without reading `file_of`.
    let blocks2 = Arc::new(Blocks::default());
    let mut f0 = Minted::default();
    let mut f1 = Minted::default();
    assert_eq!(f0.mint(&blocks2, 0, 0), Some(1));
    let c1 = f1.mint(&blocks2, 0, 2).expect("block 1");
    assert_eq!(c1, BLOCK);
    let lease1 = id(0, c1);
    assert_eq!(blocks2.settled(lease1, 3), Some(2));

    let riser2 = Arc::clone(&blocks2);
    let got2 = with_hook(
        move || riser2.rise(1, std::iter::empty()),
        || blocks2.settled(lease1, 3),
    );
    assert_eq!(
        got2,
        Some(1),
        "dropped term 0 must fall back to block % files (1), not zeroed file 0"
    );
}

#[test]
fn a_settled_read_beside_a_rise_is_of_one_standing() {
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
                wrong += u64::from(blocks.settled(lease, 2) != Some(1));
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
    assert_eq!(
        wrong, 0,
        "settled read a zeroed byte during a concurrent rise"
    );
}
