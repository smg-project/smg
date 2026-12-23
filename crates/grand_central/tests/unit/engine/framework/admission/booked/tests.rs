//! Booking and token charge counts for the hold and rate limit tests.

use std::{
    cell::Cell,
    sync::{atomic::Ordering::SeqCst, Arc},
};

use rustc_hash::FxHashMap;

use super::{Admitted, Bookings, Part, Standing, SHARDS};

thread_local! {
    static LOOKUPS: Cell<u32> = const { Cell::new(0) };
}

pub(super) fn looked_up() {
    LOOKUPS.with(|count| count.set(count.get() + 1));
}

pub(crate) fn lookups() -> u32 {
    LOOKUPS.with(Cell::get)
}

/// Bookings that still hold a pool must end by the request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let Some(bookings) = admitted.bookings.get() else {
        return 0;
    };
    let mut parts = 0;
    for kept in &bookings.0 {
        let kept = kept.lock();
        let booked = kept.booked.values();
        parts += booked.filter(|booking| booking.pools != 0).count();
    }
    parts
}

pub(crate) fn with_kept_locked<R>(admitted: &Admitted, f: impl FnOnce() -> R) -> R {
    let _kept = admitted.kept.lock();
    f()
}

pub(crate) fn worker_on_reader(admitted: &Admitted, pool: usize) -> Box<dyn Fn() -> i64> {
    let kept = admitted.kept.lock();
    let loads: Vec<_> = kept
        .workers
        .values()
        .flat_map(|held| held.of.iter())
        .filter(|member| member.pool == pool)
        .map(|member| Arc::clone(&member.since.load))
        .collect();
    assert!(!loads.is_empty(), "pool {pool} must have a joined worker");
    Box::new(move || loads.iter().map(|load| load.on.read().0).sum())
}

pub(crate) fn on_workers(admitted: &Admitted) -> (Vec<Vec<f64>>, u32) {
    let kept = admitted.kept.lock();
    let mut loads = Vec::new();
    let mut turns = 0;
    for known in &kept.known {
        let load_limits = &known.load_limits;
        let out = load_limits.pools.iter();
        turns += out.map(|room| room.turns_out.load(SeqCst)).sum::<u32>();
        for (at, (rule, _)) in load_limits.limits().enumerate() {
            if load_limits.counts_nothing(rule) {
                continue;
            }
            let mut counted = Vec::new();
            for held in kept.workers.values() {
                for member in &held.of {
                    let stands = member.since.stands_in(load_limits, rule.pool);
                    if let (true, Some(Some((used, _, _, _)))) = (stands, member.parts.get(at)) {
                        let load = used + rule.added_on(&member.since.load);
                        counted.push((held.worker.url().to_owned(), load));
                    }
                }
            }
            counted.sort_by(|one, other| one.0.cmp(&other.0));
            loads.push(counted.into_iter().map(|(_, load)| load).collect());
        }
    }
    (loads, turns)
}

/// A decode call may leave a pair's record with no pool booked until its next event.
/// No booking record may outlive its pair.
pub(crate) fn records(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings.0.iter().map(|kept| kept.lock().booked.len()).sum()
    })
}

/// Capacity in entries must stay zero until the first booking, even on a missed lookup.
pub(crate) fn room(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings
            .0
            .iter()
            .map(|kept| kept.lock().booked.capacity())
            .sum()
    })
}

pub(crate) fn bookings_charged(bookings: &Bookings) -> usize {
    bookings
        .0
        .iter()
        .map(|kept| {
            let kept = kept.lock();
            kept.charged.len() + kept.chosen.len() + kept.asked.len()
        })
        .sum()
}

pub(crate) fn charged(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings
            .0
            .iter()
            .map(|kept| {
                let kept = kept.lock();
                kept.charged.len() + kept.chosen.len() + kept.asked.len()
            })
            .sum()
    })
}

pub(crate) fn chosen(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings.0.iter().map(|kept| kept.lock().chosen.len()).sum()
    })
}

pub(crate) fn at_the_crossing(step: impl FnMut() + 'static) {
    super::super::tests::at_the_crossing(step);
}

pub(crate) fn at_the_rejudge(step: impl FnOnce() + 'static) {
    super::super::tests::at_the_rejudge(step);
}

pub(crate) fn released(admitted: &Admitted, pool: usize) {
    admitted.senders.load().for_each(&mut |_, members| {
        let of_pool = members.iter().filter(|member| member.pool == pool);
        for member in of_pool.filter(|member| member.load.on.read().0 > 0) {
            member.unpicked(Part::default(), 0, true);
        }
    });
}

/// Each shard holds one booking map and three charge maps, even when empty.
#[test]
fn an_engine_that_keeps_no_charge_holds_1536_bytes_for_the_words() {
    let map = size_of::<FxHashMap<u64, u64>>();
    assert_eq!(map, 32);
    // Controller builds add 512 bytes per engine for leases whose requests an arrival may evict.
    let kept_out = usize::from(cfg!(feature = "controller"));
    assert_eq!(size_of::<Standing>(), (4 + kept_out) * map);
    assert_eq!(3 * map * SHARDS, 1_536);
    assert_eq!(kept_out * map * SHARDS, 512 * kept_out);
}

#[test]
fn a_validated_spec_leaves_its_booking_table_unallocated() {
    use serde_json::json;

    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        stages::registry::StageRegistry,
    };

    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let admitted = spec.engine().admitted().expect("an admission");
    assert!(admitted.bookings.get().is_none());
}

#[cfg(feature = "controller")]
pub(crate) fn outs(admitted: &Admitted) -> usize {
    admitted.bookings.get().map_or(0, |bookings| {
        bookings.0.iter().map(|kept| kept.lock().outs.len()).sum()
    })
}

#[cfg(feature = "controller")]
pub(crate) fn kept_offer_stub() -> super::KeptOffer {
    super::KeptOffer(std::sync::Weak::new(), Part::default(), 0, 0)
}

#[cfg(feature = "controller")]
impl Admitted {
    pub(crate) fn out_was_put_out(&self, lease: u64) -> bool {
        use super::{Key, OfLease};

        let standing = self.bookings.of(Key::Lease(lease)).lock();
        matches!(
            standing.outs.get(&lease),
            Some(OfLease::Listed { listed, .. }) if listed.was_put_out()
        )
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_kept_pair_offer_leaves_when_both_distinct_sides_end_and_stays_on_duplicate_side() {
    use serde_json::json;

    use super::{OfLease, DECODES, FIRST};
    use crate::{
        document::spec::{Admission, AppliedSpec, PolicySpec},
        stages::registry::StageRegistry,
        tracking::lease::Side,
    };

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("a preset");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [
                { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
            ],
        },
    }))
    .expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let admitted = spec.engine().admitted().expect("an admission");
    let room = admitted.load_limits(0, "m").expect("load limits");

    admitted.ended_side(99, Side::Prefill);
    let shard = &admitted.bookings.get().expect("a table").0[99 % SHARDS];
    assert_eq!(
        shard.lock().outs.capacity(),
        0,
        "a miss on an empty shard reserves nothing"
    );

    for (lease, first, second) in [
        (1, Side::Prefill, Side::Decode),
        (2, Side::Decode, Side::Prefill),
    ] {
        admitted.keep_out(
            lease,
            OfLease::Offered {
                room: Arc::clone(&room),
                part: Part::default(),
                pools: FIRST | DECODES,
                band: -100,
                ended: None,
            },
        );
        assert_eq!(outs(admitted), 1, "{first:?}: offer kept");
        admitted.ended_side(lease, Side::Encode);
        assert_eq!(
            outs(admitted),
            1,
            "{first:?}: encode before first keeps offer"
        );
        admitted.ended_side(lease, first);
        assert_eq!(outs(admitted), 1, "{first:?}: first side leaves offer live");
        admitted.ended_side(lease, first);
        assert_eq!(outs(admitted), 1, "{first:?}: duplicate side keeps offer");
        admitted.ended_side(lease, Side::Encode);
        admitted.ended_side(lease, Side::Single);
        assert_eq!(outs(admitted), 1, "{first:?}: non-pair sides keep offer");
        admitted.ended_side(lease, second);
        assert_eq!(
            outs(admitted),
            0,
            "{first:?} then {second:?}: both distinct sides remove offer"
        );
    }
}

/// An envelope tree over one worker a row, beside the rows it was built from.
struct EnvFixture {
    tree: super::EnvTree,
    rows: Vec<Option<(u64, super::Row, super::Row)>>,
    terms: [super::RequestTerms; super::RULES],
    on: u8,
    rc: usize,
}

/// `charges` holds each rule's cost of a prompt token and of an output token, `rooms` one room a
/// rule for each worker.
fn env_fixture(charges: &[(f64, f64)], rooms: &[Vec<f64>]) -> EnvFixture {
    let mut terms = [super::RequestTerms::default(); super::RULES];
    for (term, &(prompt, output)) in terms.iter_mut().zip(charges) {
        *term = super::RequestTerms { prompt, output };
    }
    let (rc, on) = (charges.len(), (1_u8 << charges.len()) - 1);
    let rows: Vec<_> = rooms
        .iter()
        .enumerate()
        .map(|(slot, rooms)| {
            let mut rq = [f64::INFINITY; super::RULES];
            rq[..rc].copy_from_slice(rooms);
            Some((slot as u64, rq, rq))
        })
        .collect();
    let mut tree = super::EnvTree::default();
    tree.reserve_slot(rows.len() - 1, &rows, (on, rc));
    for (slot, row) in rows.iter().flatten().enumerate() {
        tree.set(slot as u32, &row.1, (&terms, on, rc));
    }
    tree.flush(&rows, (on, rc));
    EnvFixture {
        tree,
        rows,
        terms,
        on,
        rc,
    }
}

impl EnvFixture {
    /// Whether the tree finds a worker for the request, whether a scan of every row does, and
    /// how many workers the tree checked.
    fn fits(&self, prompt: u32, output: u32) -> (bool, bool, usize) {
        let mut asked = [0.0; super::RULES];
        for (load, term) in asked.iter_mut().zip(&self.terms).take(self.rc) {
            *load = term.load_of(prompt, output);
        }
        let takes = |rq: &super::Row| (0..self.rc).all(|r| asked[r] < rq[r]);
        let before = self.tree.overflow_checks.load(SeqCst);
        let at = (f64::from(prompt), f64::from(output));
        let cfg = (&asked, self.on, self.rc);
        let found = self.tree.fits(at, cfg, &self.rows);
        let scanned = self.rows.iter().flatten().any(|(_, rq, _)| takes(rq));
        let checked = self.tree.overflow_checks.load(SeqCst) - before;
        (found, scanned, checked)
    }

    fn agrees_with_a_scan(&self, prompts: [u32; 2], outputs: [u32; 2]) {
        for prompt in prompts[0]..=prompts[1] {
            for output in outputs[0]..=outputs[1] {
                let (found, scanned, _) = self.fits(prompt, output);
                assert_eq!(
                    found, scanned,
                    "the tree and a scan differ at ({prompt}, {output})"
                );
            }
        }
    }
}

#[test]
fn a_worker_tied_at_a_whole_prompt_does_not_hide_one_on_the_same_line() {
    // Worker 8's two rules meet at prompt 10. Worker 9 holds the same flat line and alone takes
    // (10, 100): 0.29 * 100 rounds under 29.
    let mut rooms: Vec<Vec<f64>> = (1..=8)
        .map(|i| vec![f64::from(i), f64::from(101 - i), 500.0])
        .collect();
    rooms.push(vec![30.0, 29.0, 140.0]);
    rooms.push(vec![13.0, 29.0, 143.0]);
    let pool = env_fixture(&[(1.0, 0.0), (0.0, 0.29), (1.0, 1.3)], &rooms);
    assert!(pool.fits(10, 100).1, "worker 9 takes (10, 100)");
    pool.agrees_with_a_scan([8, 13], [98, 101]);

    // Worker 1's rules meet 1.5e-11 under prompt 1000, farther than the lookup's tolerance of a
    // prompt there. Only worker 0 takes 100,000 output tokens at that prompt.
    let rooms = [
        vec![1003.0, 29_290.0, 30_100.3],
        vec![1020.0, 29_290.0, 30_100.0],
    ];
    let pool = env_fixture(&[(1.0, 0.0), (0.29, 0.29), (0.1, 0.3)], &rooms);
    assert!(pool.fits(1000, 100_000).1, "worker 0 takes it");
    pool.agrees_with_a_scan([998, 1003], [99_999, 100_001]);
}

#[test]
fn a_crossing_at_a_whole_prompt_lists_the_workers_of_both_lines() {
    // Worker 1's steep rule crosses worker 0's flat line at prompt 2, where only worker 1 takes
    // one output token. Worker 2 covers every prompt under 2.
    let under = super::super::UNDER_SLACK;
    let rooms = [
        vec![10.0, under, 2.0 * under, 1e7],
        vec![3.0, 5.0, 10.0, 20_002.2],
        vec![2.0, 10.0, 20.0, 1e7],
    ];
    let charges = [(1.0, 0.0), (0.0, 1.0), (0.0, 2.0), (10_000.8, 0.6)];
    let pool = env_fixture(&charges, &rooms);
    let root = pool.tree.root_env();
    let at_two = root.iter().find(|seg| seg.x0 <= 2.0 && 2.0 < seg.x1);
    let listed = at_two.is_some_and(|seg| seg.witnesses().contains(&1));
    assert!(
        listed,
        "the root lists worker 1 at prompt 2, so the frontier publishes it"
    );
    assert!(pool.fits(2, 1).1, "worker 1 takes (2, 1)");
    pool.agrees_with_a_scan([0, 4], [0, 6]);
}

#[test]
fn the_descent_bound_covers_a_steep_line_merged_into_an_overflowed_segment() {
    // Six workers on one flat line fill the segment at prompt 3. Worker 6's steep rule passes
    // through (3, 1) and is merged into that segment, then dropped from its full list.
    let under = super::super::UNDER_SLACK;
    let mut rooms: Vec<Vec<f64>> = (0..6)
        .map(|i| {
            vec![
                f64::from(11 - i),
                under,
                2.0 * under,
                f64::from(200_000 + i),
            ]
        })
        .collect();
    rooms.push(vec![4.0, 5.0, 10.0, 30_003.0]);
    rooms.push(vec![3.0, 10.0, 20.0, 200_000.0]);
    let charges = [(1.0, 0.0), (0.0, 1.0), (0.0, 2.0), (10_000.8, 0.6)];
    let pool = env_fixture(&charges, &rooms);
    let overflowed = pool.tree.root_env().iter().any(|seg| seg.overflow);
    assert!(
        overflowed,
        "the segment at prompt 3 holds more workers than it lists"
    );
    assert!(pool.fits(3, 1).1, "worker 6 takes (3, 1)");
    pool.agrees_with_a_scan([2, 4], [0, 3]);

    let (found, _, checked) = pool.fits(3, 2);
    assert!(
        !found && checked <= 6,
        "over every line, the root ends it: {checked} checks"
    );
}

/// Workers 9 to 12 meet at the kink (10, 10). Worker 10 holds one ulp more room than worker 9
/// under the first two rules and alone takes (10, 10).
fn kink_of_four() -> EnvFixture {
    let mut rooms: Vec<Vec<f64>> = (0..9)
        .map(|k| vec![1.3 * f64::from(30 - k), 40.0, f64::from(1 + k)])
        .collect();
    rooms.push(vec![13.0, 20.0, 30.0]);
    rooms.push(vec![13.0_f64.next_up(), 20.0_f64.next_up(), 30.0]);
    rooms.push(vec![f64::INFINITY, 20.0, 30.0]);
    rooms.push(vec![f64::INFINITY, 20.0, 30.0]);
    env_fixture(&[(0.0, 1.3), (1.0, 1.0), (1.0, 0.0)], &rooms)
}

#[test]
fn the_tree_finds_the_one_worker_that_fits_at_a_kink_of_four() {
    let pool = kink_of_four();
    assert!(pool.fits(10, 10).1, "worker 10 takes (10, 10)");
    pool.agrees_with_a_scan([8, 12], [8, 12]);
}

#[test]
fn a_witness_that_dominates_a_segments_owner_does_not_replace_it() {
    // Worker 9 owns the segment's line, the one of its second rule; worker 10's row dominates
    // worker 9's.
    let pool = kink_of_four();
    let owner = super::EnvSeg::single((10.0, 11.0), (1.0, 20.0, 0.0, 20.0), (9, 1, true, 0));
    let line = (0.0, 10.0_f64.next_up(), 0.0, 13.0_f64.next_up());
    let other = super::EnvSeg::single((10.0, 11.0), line, (10, 0, true, 0));
    let merged = super::merge_witnesses(owner, other, &pool.rows, (pool.on, pool.rc));
    assert_eq!(merged.witnesses(), [9, 10], "the line's owner stays listed");
}

#[test]
fn a_steep_line_merged_into_a_flat_segment_outlasts_a_later_flat_line() {
    // Worker 1's steep rule passes through (11, 14) and is merged into worker 0's flat line.
    // Worker 2's flat line beats that one by more than a flat line's rounding and less than the
    // steep line's. Worker 3 covers every prompt under 11.
    let rooms = [
        vec![12.0, 13.999_999_999_987_267, f64::INFINITY],
        vec![15.0, 14.000_000_000_000_002, 110_017.2],
        vec![40.0, 13.999_999_999_999_998, f64::INFINITY],
        vec![11.0, 20.0, f64::INFINITY],
    ];
    let pool = env_fixture(&[(1.0, 0.0), (0.0, 1.0), (10_000.8, 0.6)], &rooms);
    let mut max_rq = [0.0_f64; super::RULES];
    for (_, rq, _) in pool.rows.iter().flatten() {
        for (dst, &val) in max_rq.iter_mut().zip(rq).take(pool.rc) {
            *dst = dst.max(val);
        }
    }
    let mut pts = [[0.0; super::RULES]; super::FRONTIER_CAP];
    let (mut pts_len, mut exact) = (0_usize, true);
    for seg in pool.tree.root_env() {
        exact &= !seg.overflow;
        for &slot in seg.witnesses() {
            let Some((_, rq, _)) = pool.rows[slot as usize] else {
                continue;
            };
            if !pts[..pts_len]
                .iter()
                .any(|p| super::row_dom(p, &rq, pool.on, pool.rc))
            {
                (pts[pts_len], pts_len) = (rq, pts_len + 1);
            }
        }
    }
    let snap = super::LevelSnap::new(pool.rc, pool.on);
    snap.write(
        pool.rc,
        (true, exact, pool.on),
        &max_rq,
        None,
        (&pts, pts_len),
    );
    let mut asked = [0.0; super::RULES];
    for (load, term) in asked.iter_mut().zip(&pool.terms).take(pool.rc) {
        *load = term.load_of(11, 14);
    }
    assert!(
        matches!(snap.read_fits(pool.rc, &asked, pool.on), super::FitRead::Decided(true)),
        "exact published frontier must accept (11, 14) via worker 1 (pts_len={pts_len}, exact={exact})"
    );
    assert!(pool.fits(11, 14).1, "worker 1 takes (11, 14)");
    pool.agrees_with_a_scan([9, 13], [12, 15]);
}

#[test]
fn a_segment_with_its_bound_takes_96_bytes() {
    assert_eq!(size_of::<super::EnvSeg>(), 96);
}
