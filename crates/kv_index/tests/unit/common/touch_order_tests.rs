//! The order that hits keep: once a hit on one leaf has returned, a hit on another that begins later
//! leaves that one the newer of the two, whatever older hits are still running.

use std::{
    cell::{Cell, RefCell},
    hint,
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

/// Touches `alpha` with an epoch drawn now, and runs `other` on another thread before the exchange.
fn touch_alpha_beside(leaves: &Arc<Leaves>, other: impl FnOnce(&Leaves) + Send + 'static) -> u64 {
    let shared = Arc::clone(leaves);
    let hook = move || {
        let other = thread::spawn(move || other(&shared));
        other.join().expect("other thread panicked");
    };
    BEFORE_EXCHANGE.with(|cell| *cell.borrow_mut() = Some(Box::new(hook)));
    let epoch = leaves.draw();
    leaves
        .alpha
        .restamp_drawn(&leaves.key, epoch, || leaves.draw());
    let held = BEFORE_EXCHANGE.with(|cell| cell.borrow_mut().take().is_none());
    assert!(held, "never held");
    epoch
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

    /// Asserts which leaf is the newer one, and that a hit which begins now puts the other on top: a
    /// stamp left ahead of the clock gives the right order too, but no hit can pass it.
    fn assert_newer(&self, alpha: bool, case: &str) {
        let stamp = |leaf: &NodeTenants| leaf.get(&self.key).expect("stamp");
        let older = if alpha { &self.bravo } else { &self.alpha };
        for (newer, when) in [(alpha, "at rest"), (!alpha, "after one more hit")] {
            let (a, b) = (stamp(&self.alpha), stamp(&self.bravo));
            let ordered = a != b && (a > b) == newer;
            assert!(ordered, "{case}, {when}: alpha {a}, bravo {b}");
            older.restamp(&self.key, || self.draw());
        }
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
    // A write made after the lock is let go shows only if the other thread gets in between the two,
    // so it reaches the lock a little later in each of many rounds.
    for round in 0..if cfg!(miri) { 4 } else { 2_000 } {
        let leaves = &Leaves::new(u64::MAX);
        let (held_tx, held) = mpsc::channel();
        let mut draws = 0;
        thread::scope(|scope| {
            scope.spawn(move || {
                held.recv().expect("no held hit");
                leaves.bravo.restamp(&leaves.key, || leaves.draw());
                for _ in 0..round % 100 {
                    hint::spin_loop();
                }
                leaves.alpha.restamp(&leaves.key, || leaves.draw());
            });
            leaves.alpha.restamp(&leaves.key, || {
                draws += 1;
                let epoch = leaves.draw();
                if draws == 3 {
                    assert!(leaves.alpha.is_write_locked(), "drew outside the lock");
                    held_tx.send(()).expect("other thread is gone");
                    wait_for("other hit on bravo", || {
                        leaves.bravo.get(&leaves.key) != Some(3)
                    });
                }
                epoch
            });
            drop(held_tx);
        });
        assert_eq!(draws, 3, "never held");
        leaves.assert_newer(true, &format!("round {round}, bravo, then alpha"));
    }
}

#[test]
fn a_drawn_touch_held_before_its_exchange_keeps_the_order_of_another_thread() {
    for alpha_first in [true, false] {
        let leaves = Arc::new(Leaves::new(4));
        touch_alpha_beside(&leaves, move |leaves| leaves.hit_both(alpha_first));
        leaves.assert_newer(!alpha_first, &format!("alpha_first={alpha_first}"));
    }
}

#[test]
fn a_drawn_touch_that_loses_its_exchange_to_an_older_one_still_lands() {
    let leaves = Arc::new(Leaves::new(4));
    let older = leaves.draw();
    leaves.bravo.restamp(&leaves.key, || leaves.draw());
    let newer = touch_alpha_beside(&leaves, move |leaves| {
        leaves
            .alpha
            .restamp_drawn(&leaves.key, older, || leaves.draw());
        assert_eq!(leaves.alpha.get(&leaves.key), Some(older));
    });
    assert_eq!(leaves.alpha.get(&leaves.key), Some(newer));
    leaves.assert_newer(true, "bravo, then alpha");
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
    let rounds: Vec<(Leaves, AtomicUsize)> = (0..if cfg!(miri) { 16 } else { 6_000 })
        .map(|round| Leaves::new(imports[round % imports.len()]))
        .map(|leaves| (leaves, AtomicUsize::new(0)))
        .collect();
    // In these rounds the last hit of thread 0 stops between its first draw and the use of it, and
    // the other threads hit one leaf and then the other meanwhile. The rest is a free race.
    let is_held = |round: usize| round % 3 == 1;
    let arrived = AtomicUsize::new(0);
    let run = |thread: usize| -> Vec<[Hit; 2]> {
        let hit = |round: usize, nth: usize| {
            let (leaves, turn) = &rounds[round];
            // Two bits a hit pick its leaf and how it touches; the odd factor spreads the choices.
            let pick = (round / imports.len() * 2_531) >> (2 * (2 * thread + nth));
            let on_alpha = match (is_held(round), thread, nth) {
                // Lowers the import: the others must not need a lock that the held hit has.
                (true, 0, 0) => true,
                (true, 1.., _) => round / 3 % 2 == nth,
                _ => pick & 1 == 0,
            };
            let leaf = if on_alpha {
                &leaves.alpha
            } else {
                &leaves.bravo
            };
            let first = Cell::new(None);
            let draw = || {
                let epoch = leaves.draw();
                let is_first = first.get().is_none();
                first.set(first.get().or(Some(epoch)));
                if is_first && is_held(round) && (thread, nth) == (0, 1) {
                    turn.store(1, Ordering::Release);
                    wait_for("other hits", || turn.load(Ordering::Acquire) == THREADS);
                } else if round.is_multiple_of(5) {
                    // More orders in the free races, above all on few processors.
                    thread::yield_now();
                }
                epoch
            };
            if pick & 2 == 0 {
                leaf.restamp(&leaves.key, draw);
            } else {
                leaf.restamp_drawn(&leaves.key, draw(), draw);
            }
            Hit {
                on_alpha,
                first: first.get().expect("drew"),
                returned: leaves.clock.load(Ordering::Relaxed),
            }
        };
        let mut hits = Vec::with_capacity(rounds.len());
        for (round, (_, turn)) in rounds.iter().enumerate() {
            arrived.fetch_add(1, Ordering::AcqRel);
            wait_for("other threads", || {
                arrived.load(Ordering::Acquire) >= THREADS * (round + 1)
            });
            let beside_held = is_held(round) && thread > 0;
            if beside_held {
                wait_for("held hit", || turn.load(Ordering::Acquire) > 0);
            }
            hits.push([hit(round, 0), hit(round, 1)]);
            if beside_held {
                turn.fetch_add(1, Ordering::AcqRel);
            }
        }
        hits
    };
    let threads: Vec<_> = thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS).map(|t| scope.spawn(move || run(t))).collect();
        let join = |t: thread::ScopedJoinHandle<_>| t.join().expect("thread panicked");
        threads.into_iter().map(join).collect()
    });

    for (round, (leaves, _)) in rounds.iter().enumerate() {
        let hits: Vec<&Hit> = threads.iter().flat_map(|hits| &hits[round]).collect();
        let newest = hits.iter().find(|newer| {
            let on_other = || hits.iter().filter(|hit| hit.on_alpha != newer.on_alpha);
            on_other().any(|hit| hit.returned <= newer.first)
                && on_other().all(|hit| hit.first < newer.first)
        });
        if is_held(round) {
            let older_runs = |newer: &&Hit| {
                hits.iter()
                    .any(|hit| hit.first < newer.first && newer.first < hit.returned)
            };
            assert!(newest.is_some_and(older_runs), "round {round}: no overlap");
        }
        if let Some(newer) = newest {
            leaves.assert_newer(newer.on_alpha, &format!("round {round}"));
        }
    }
}
