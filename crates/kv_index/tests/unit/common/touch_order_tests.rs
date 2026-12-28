//! The order that hits keep: once a hit on one leaf has returned, a hit on another that begins later
//! leaves that one the newer of the two, whatever older hits are still running.

use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

use super::super::{intern_tenant, NodeTenants, TenantKey};

thread_local! {
    static BEFORE_EXCHANGE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(in super::super) fn before_exchange() {
    if let Some(hook) = BEFORE_EXCHANGE.with(|cell| cell.borrow_mut().take()) {
        hook();
    }
}

fn wait_for(what: &str, cond: impl Fn() -> bool) {
    let (_tx, pause) = mpsc::channel::<()>();
    for spin in 0..20_000 {
        if cond() {
            return;
        }
        if spin < 10_000 {
            thread::yield_now();
        } else {
            let _ = pause.recv_timeout(Duration::from_millis(1));
        }
    }
    panic!("no {what}");
}

/// Two leaves of one tenant under a clock of their own, which starts at 10.
struct Leaves {
    key: TenantKey,
    alpha: NodeTenants,
    bravo: NodeTenants,
    clock: AtomicU64,
}

impl Leaves {
    fn new(alpha: u64) -> Self {
        let leaves = Self {
            key: intern_tenant("http://touch-order:8000"),
            alpha: NodeTenants::new(),
            bravo: NodeTenants::new(),
            clock: AtomicU64::new(10),
        };
        leaves.alpha.insert(leaves.key.clone(), alpha);
        leaves.bravo.insert(leaves.key.clone(), 3);
        leaves
    }

    fn draw(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Hits both leaves, one after the other.
    fn hit_both(&self, alpha_first: bool) {
        for on_alpha in [alpha_first, !alpha_first] {
            let leaf = if on_alpha { &self.alpha } else { &self.bravo };
            leaf.restamp(&self.key, || self.draw());
        }
    }

    fn assert_newer(&self, alpha: bool, case: &str) {
        let stamp = |leaf: &NodeTenants| leaf.get(&self.key).expect("stamp");
        let (a, b) = (stamp(&self.alpha), stamp(&self.bravo));
        assert!(a != b && (a > b) == alpha, "{case}: alpha {a}, bravo {b}");
    }
}

#[test]
fn a_restamp_held_between_its_locks_keeps_the_order_of_another_thread() {
    // The held hit draws 10 and 11, so every `import` is ahead of its clock. The other thread draws
    // from 12 on: it lands on some imports, passes some, and has to lower the others itself.
    for import in (11..=17).chain([u64::MAX]) {
        for (alpha_first, again) in [(true, false), (false, false), (false, true)] {
            // A second import has to land before the held hit gets the write lock, so it comes only
            // where the other hit on `alpha` draws past the first one and needs no lock itself.
            if again && import > 13 {
                continue;
            }
            let case = format!("import {import}, alpha_first={alpha_first}, again={again}");
            let leaves = Leaves::new(import);
            let (held, done) = (AtomicBool::new(false), AtomicBool::new(false));
            let mut draws = 0;
            thread::scope(|scope| {
                scope.spawn(|| {
                    wait_for("held hit", || held.load(Ordering::Acquire));
                    leaves.hit_both(alpha_first);
                    if again {
                        leaves.alpha.upsert_max(&leaves.key, u64::MAX);
                    }
                    done.store(true, Ordering::Release);
                });
                leaves.alpha.restamp(&leaves.key, || {
                    draws += 1;
                    if draws == 3 {
                        wait_for("other hits", || done.load(Ordering::Acquire));
                    }
                    let epoch = leaves.draw();
                    if draws == 2 {
                        // The other thread needs no write lock, or queues for it before this one.
                        held.store(true, Ordering::Release);
                        wait_for("other hit on alpha", || {
                            done.load(Ordering::Acquire) || leaves.alpha.is_write_locked()
                        });
                    }
                    epoch
                });
            });
            assert_eq!(draws, 3, "{case}: never held");
            leaves.assert_newer(!alpha_first, &case);
        }
    }
}

#[test]
fn a_restamp_held_after_its_last_draw_keeps_the_order_of_another_thread() {
    let leaves = &Leaves::new(u64::MAX);
    let (held_tx, held) = mpsc::channel();
    let (done_tx, done) = mpsc::channel();
    let mut draws = 0;
    thread::scope(|scope| {
        scope.spawn(move || {
            held.recv().expect("no held hit");
            leaves.hit_both(false);
            let _ = done_tx.send(());
        });
        leaves.alpha.restamp(&leaves.key, || {
            draws += 1;
            let epoch = leaves.draw();
            if draws == 3 {
                held_tx.send(()).expect("other thread is gone");
                // Time for the other thread to get past `alpha`, which the write lock must prevent.
                let _ = done.recv_timeout(Duration::from_millis(100));
            }
            epoch
        });
        drop(held_tx);
    });
    assert_eq!(draws, 3, "never held");
    leaves.assert_newer(true, "bravo, then alpha");
}

#[test]
fn a_drawn_touch_held_before_its_exchange_keeps_the_order_of_another_thread() {
    for alpha_first in [true, false] {
        let leaves = Arc::new(Leaves::new(4));
        let other = Arc::clone(&leaves);
        BEFORE_EXCHANGE.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                let hits = thread::spawn(move || other.hit_both(alpha_first));
                hits.join().expect("other thread panicked");
            }));
        });
        let epoch = leaves.draw();
        leaves
            .alpha
            .restamp_drawn(&leaves.key, epoch, || leaves.draw());
        let held = BEFORE_EXCHANGE.with(|cell| cell.borrow().is_none());
        assert!(held, "never held");
        leaves.assert_newer(!alpha_first, &format!("alpha_first={alpha_first}"));
    }
}

/// When a hit drew its first epoch, and what the clock said once it had returned.
struct Hit {
    on_alpha: bool,
    first: u64,
    returned: u64,
}

#[test]
fn racing_hits_stand_in_the_order_they_returned_in() {
    const THREADS: usize = 3;
    let imports = [4, 11, 12, 13, 14, 16, 20, u64::MAX];
    let rounds: Vec<Leaves> = (0..if cfg!(miri) { 16 } else { 4_000 })
        .map(|round| Leaves::new(imports[round % imports.len()]))
        .collect();
    let arrived = AtomicUsize::new(0);
    let run = |thread: usize| -> Vec<[Hit; 2]> {
        let hit = |round: usize, leaves: &Leaves, nth: usize| {
            // Two bits a hit pick its leaf and how it touches; the odd factor spreads the choices.
            let pick = (round / imports.len() * 2_531) >> (2 * (2 * thread + nth));
            let on_alpha = pick & 1 == 0;
            let leaf = if on_alpha {
                &leaves.alpha
            } else {
                &leaves.bravo
            };
            let mut first = None;
            if pick & 2 == 0 {
                leaf.restamp(&leaves.key, || {
                    let epoch = leaves.draw();
                    first.get_or_insert(epoch);
                    epoch
                });
            } else {
                let epoch = *first.insert(leaves.draw());
                leaf.restamp_drawn(&leaves.key, epoch, || leaves.draw());
            }
            Hit {
                on_alpha,
                first: first.expect("drew"),
                returned: leaves.clock.load(Ordering::Relaxed),
            }
        };
        let mut hits = Vec::with_capacity(rounds.len());
        for (round, leaves) in rounds.iter().enumerate() {
            arrived.fetch_add(1, Ordering::AcqRel);
            wait_for("other threads", || {
                arrived.load(Ordering::Acquire) >= THREADS * (round + 1)
            });
            hits.push([hit(round, leaves, 0), hit(round, leaves, 1)]);
        }
        hits
    };
    let threads: Vec<_> = thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS).map(|t| scope.spawn(move || run(t))).collect();
        let join = |t: thread::ScopedJoinHandle<_>| t.join().expect("thread panicked");
        threads.into_iter().map(join).collect()
    });

    let mut ordered = 0;
    for (round, leaves) in rounds.iter().enumerate() {
        let hits: Vec<&Hit> = threads.iter().flat_map(|hits| &hits[round]).collect();
        for newer in &hits {
            let on_other = || hits.iter().filter(|hit| hit.on_alpha != newer.on_alpha);
            if on_other().any(|hit| hit.returned <= newer.first)
                && on_other().all(|hit| hit.first < newer.first)
            {
                ordered += 1;
                leaves.assert_newer(newer.on_alpha, &format!("round {round}"));
            }
        }
    }
    assert!(ordered > 0, "no round had two hits in order");
}
