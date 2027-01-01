use std::sync::Arc;

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{carried, merged, point_of, MembersRing, GONE, MARKED_IN_PLACE, POINTS, SMALL_WALK};
use crate::{
    engine::{FixedFacts, PublishedList, WorkerId},
    policies::consistent_hashing::LentRing,
};

const MODEL: &str = "m";
const WORKERS: [&str; 3] = ["http://w0:8000", "http://w1:8000", "http://w2:8000"];
const SESSION_A: u64 = 0xf73b_ad05_1bc2_1359;

fn ring_over(urls: &[&str]) -> MembersRing {
    laid_over(urls, None)
}

fn laid_over(urls: &[&str], before: Option<&MembersRing>) -> MembersRing {
    let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|url| ready_worker(url, MODEL)).collect();
    let list = PublishedList::new(workers.into());
    MembersRing::over([list.lent()].into_iter(), before)
}

fn walk(ring: &MembersRing, position: u64) -> Vec<String> {
    let mut asked = Vec::new();
    ring.walk(position, &mut |address| {
        asked.push(address.to_owned());
        false
    });
    asked
}

#[test]
fn a_point_stands_where_the_contract_records_it() {
    let known = [
        (WORKERS[0], 0, 0x001a_5042_2e0e_b1fb_u64),
        (WORKERS[0], 1, 0x2332_f818_8dd7_fba7),
        (WORKERS[0], 149, 0x14cc_f72a_c1d1_75b0),
        (WORKERS[1], 0, 0x0589_3f24_461a_2751),
        (WORKERS[1], 1, 0x665b_af3f_c0dd_6d13),
        (WORKERS[1], 149, 0x9301_ee71_9453_d575),
        (WORKERS[2], 0, 0x26d5_7892_47a2_f0f3),
        (WORKERS[2], 1, 0xf5a6_4aa4_9a61_efb4),
        (WORKERS[2], 149, 0x6ed7_88dc_c765_b508),
    ];
    for (address, number, place) in known {
        assert_eq!(point_of(address, number), place, "{address}#{number}");
    }
}

/// Point numbers use decimal digits without leading zeros.
#[test]
fn every_point_stands_where_its_text_does() {
    let ring = ring_over(&[]);
    for number in 0..POINTS {
        let text = format!("{}#{number}", WORKERS[1]);
        assert_eq!(point_of(WORKERS[1], number), ring.position(&text), "{text}");
    }
}

#[test]
fn a_value_is_placed_and_walked_as_the_contract_records_it() {
    let ring = ring_over(&WORKERS);
    let (hex, effs) = ("0123456789abcdef".repeat(4), "f".repeat(64));
    let known: [(&str, u64, [usize; 3]); 8] = [
        ("", 0xa6a1_f9f5_b949_13af, [0, 2, 1]),
        ("a", 0x53a4_69d9_dd2f_7617, [2, 0, 1]),
        ("session-a", SESSION_A, [2, 1, 0]),
        ("session-b", 0x1b6c_d23a_73fb_f7b4, [0, 2, 1]),
        ("conversation-7", 0xdda2_2bac_6f8c_d08f, [0, 1, 2]),
        ("routing-key", 0x96f9_2799_c8b2_8a93, [1, 0, 2]),
        (&hex, 0xeaec_cbeb_bc91_2db1, [0, 2, 1]),
        (&effs, 0xecbe_3532_3b9f_9304, [2, 1, 0]),
    ];
    for (text, place, order) in known {
        assert_eq!(ring.position(text), place, "{text:?}");
        let recorded = order.map(|at| WORKERS[at]);
        assert_eq!(walk(&ring, place), recorded, "{text:?}");
    }
}

#[test]
fn the_lists_order_moves_no_point() {
    let turned = ring_over(&[WORKERS[2], WORKERS[0], WORKERS[1]]);
    let recorded = [WORKERS[2], WORKERS[1], WORKERS[0]];
    assert_eq!(walk(&turned, SESSION_A), recorded);
}

#[test]
fn a_walk_stops_where_a_worker_is_taken() {
    let ring = ring_over(&WORKERS);
    let mut asked = Vec::new();
    ring.walk(SESSION_A, &mut |address| {
        asked.push(address.to_owned());
        address == WORKERS[1]
    });
    assert_eq!(asked, [WORKERS[2], WORKERS[1]]);

    let none = ring_over(&[]);
    assert!(walk(&none, SESSION_A).is_empty());
    assert_eq!(none.position("session-a"), SESSION_A);
}

#[test]
fn the_ring_wraps_to_its_lowest_point() {
    let ring = ring_over(&WORKERS);
    let points = |url: &'static str| (0..POINTS).map(move |number| (point_of(url, number), url));
    let points: Vec<(u64, &str)> = WORKERS.into_iter().flat_map(points).collect();
    let lowest = points.iter().min().expect("the ring's points");
    let highest = points.iter().max().expect("the ring's points");
    assert!(
        highest.0 < u64::MAX,
        "a place stands past the highest point"
    );

    let owner = |place| walk(&ring, place).swap_remove(0);
    assert_eq!(owner(highest.0), highest.1);
    assert_eq!(owner(highest.0 + 1), lowest.1);
    assert_eq!(owner(u64::MAX), lowest.1);
    assert_eq!(owner(0), lowest.1);
    assert_eq!(owner(lowest.0), lowest.1);
}

#[test]
fn a_walk_names_a_worker_by_the_id_its_first_list_states() {
    let worker = |url| ready_worker(url, MODEL);
    let stated = |id| FixedFacts {
        id: Some(WorkerId(id)),
        ..FixedFacts::default()
    };
    let first = PublishedList::stating(
        [worker(WORKERS[0]), worker(WORKERS[1])].into(),
        [stated(70), stated(71)].into(),
    );
    let second = PublishedList::new([worker(WORKERS[1]), worker(WORKERS[2])].into());
    let ring = MembersRing::over([first.lent(), second.lent()].into_iter(), None);

    let mut named = Vec::new();
    ring.walk_ids(SESSION_A, &mut |id| {
        named.push(id);
        false
    });
    let third = WorkerId::from_address(WORKERS[2]);
    assert_eq!(named, [third, WorkerId(71), WorkerId(70)]);
    assert_eq!(walk(&ring, SESSION_A), [WORKERS[2], WORKERS[1], WORKERS[0]]);
}

#[test]
fn a_walk_over_many_workers_asks_each_once() {
    let many = MARKED_IN_PLACE + 44;
    let urls: Vec<String> = (0..many)
        .map(|at| format!("http://many-{at}:8000"))
        .collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let ring = ring_over(&urls);

    let mut asked = walk(&ring, SESSION_A);
    assert_eq!(asked.len(), many);
    asked.sort_unstable();
    asked.dedup();
    assert_eq!(asked.len(), many, "no worker is asked about twice");
}

#[test]
fn a_ring_laid_over_another_is_the_ring_laid_whole() {
    let urls: Vec<String> = (0..40).map(|at| format!("http://w{at}:8000")).collect();
    let all: Vec<&str> = urls.iter().map(String::as_str).collect();
    let turned: Vec<&str> = all.iter().rev().copied().collect();
    let cases = [
        ("one joined", &all[..39], &all[..]),
        ("one left", &all[..], &all[1..]),
        ("one joined and one left", &all[..39], &all[1..]),
        ("the order turned", &all[..], &turned[..]),
        ("no worker stays", &all[..20], &all[20..]),
        ("over an empty ring", &all[..0], &all[..]),
        ("an empty ring", &all[..], &all[..0]),
        ("the same workers", &all[..], &all[..]),
    ];
    let named = |ring: &MembersRing| ring.workers.clone();
    for (what, before, after) in cases {
        let whole = ring_over(after);
        let carried = laid_over(after, Some(&ring_over(before)));
        assert_eq!(carried.points, whole.points, "{what}");
        assert_eq!(named(&carried), named(&whole), "{what}");
    }
}

#[test]
fn kept_points_stand_under_their_workers_new_places() {
    let moved = [1, GONE, 0];
    let apart = [(5, 0), (7, 2), (9, 1), (11, 0)];
    assert_eq!(carried(&apart, &moved), [(5, 1), (7, 0), (11, 1)]);
    let met = [(5, 0), (7, 0), (7, 2), (9, 1), (11, 2)];
    assert_eq!(carried(&met, &moved), [(5, 1), (7, 0), (7, 1), (11, 0)]);
}

#[test]
fn kept_and_joined_points_stand_in_one_order() {
    let kept = vec![(2, 0), (4, 0), (9, 0)];
    let joined = vec![(1, 1), (4, 1), (5, 1), (10, 1)];
    let both = [(1, 1), (2, 0), (4, 0), (4, 1), (5, 1), (9, 0), (10, 1)];
    assert_eq!(*merged(kept.clone(), joined.clone()), both);
    assert_eq!(*merged(joined.clone(), kept.clone()), both);
    assert_eq!(*merged(Vec::new(), joined.clone()), joined[..]);
    assert_eq!(*merged(kept.clone(), Vec::new()), kept[..]);
}

#[test]
fn a_ring_holds_no_worker_object() {
    let worker = ready_worker(WORKERS[0], MODEL);
    let held = Arc::downgrade(&worker);
    let list = PublishedList::new([worker].into());
    let ring = MembersRing::over([list.lent()].into_iter(), None);
    drop(list);
    assert!(held.upgrade().is_none(), "the worker ended with its list");
    assert_eq!(walk(&ring, SESSION_A), [WORKERS[0]]);
}

#[test]
fn where_no_worker_stays_the_lay_carries_no_point_and_reserves_no_room() {
    let before = ring_over(&WORKERS[..2]);
    let workers = ring_over(&WORKERS[2..]).workers;
    let mut stays = vec![false; workers.len()];
    let kept = before.kept_for(&workers, &mut stays);
    assert_eq!((kept.len(), kept.capacity()), (0, 0));
    assert_eq!(stays, [false]);
}

#[test]
fn a_rings_debug_form_states_counts_and_no_address() {
    let secret = "http://user:secret@w0:8000/v1?token=hidden";
    let cases: [&[&str]; 3] = [&[], &[secret], &[secret, WORKERS[1]]];
    for urls in cases {
        let (workers, points) = (urls.len(), urls.len() * usize::from(POINTS));
        let form = format!("MembersRing {{ workers: {workers}, points: {points}, .. }}");
        assert_eq!(format!("{:?}", ring_over(urls)), form);
    }
}

#[cfg(feature = "controller")]
#[test]
fn carry_or_over_reuses_exact_ring_and_filters_subsets() {
    let empty = PublishedList::new(Arc::new([]));
    let list_of = |urls: &[&str], ids: Option<&[u64]>| {
        let workers: Arc<[Arc<dyn Worker>]> =
            urls.iter().map(|url| ready_worker(url, MODEL)).collect();
        match ids {
            Some(ids) => PublishedList::stating(
                workers,
                ids.iter()
                    .map(|&id| FixedFacts {
                        id: Some(WorkerId(id)),
                        ..FixedFacts::default()
                    })
                    .collect(),
            ),
            None => PublishedList::new(workers),
        }
    };
    let carried = Arc::new(ring_over(&WORKERS));

    let same = list_of(&WORKERS, None);
    let reused = MembersRing::carry_or_over(
        [same.lent(), empty.lent(), empty.lent(), empty.lent()],
        Some(&carried),
    );
    assert!(Arc::ptr_eq(&reused, &carried), "same order reuses Arc");

    let rotated = list_of(&[WORKERS[2], WORKERS[0], WORKERS[1]], None);
    let reused_rot = MembersRing::carry_or_over(
        [rotated.lent(), empty.lent(), empty.lent(), empty.lent()],
        Some(&carried),
    );
    assert!(
        Arc::ptr_eq(&reused_rot, &carried),
        "rotated order reuses Arc"
    );

    let re_id = list_of(&WORKERS, Some(&[10, 11, 12]));
    let rebuilt_id = MembersRing::carry_or_over(
        [re_id.lent(), empty.lent(), empty.lent(), empty.lent()],
        Some(&carried),
    );
    assert!(
        !Arc::ptr_eq(&rebuilt_id, &carried),
        "changed WorkerId rebuilds"
    );

    let dup = list_of(&[WORKERS[0], WORKERS[0], WORKERS[1]], None);
    let rebuilt_dup = MembersRing::carry_or_over(
        [dup.lent(), empty.lent(), empty.lent(), empty.lent()],
        Some(&carried),
    );
    assert!(
        !Arc::ptr_eq(&rebuilt_dup, &carried),
        "duplicate URL with matching len rebuilds"
    );

    let sub = list_of(&WORKERS[..2], None);
    let filtered = MembersRing::carry_or_over(
        [sub.lent(), empty.lent(), empty.lent(), empty.lent()],
        Some(&carried),
    );
    assert!(!Arc::ptr_eq(&filtered, &carried));
    assert_eq!(
        walk(&filtered, SESSION_A),
        walk(&ring_over(&WORKERS[..2]), SESSION_A)
    );
}

#[cfg(feature = "controller")]
#[test]
fn lists_key_matches_ring_key_across_rotations() {
    let empty = PublishedList::new(Arc::new([]));
    let list_of = |urls: &[&str]| {
        let workers: Arc<[Arc<dyn Worker>]> =
            urls.iter().map(|url| ready_worker(url, MODEL)).collect();
        PublishedList::new(workers)
    };
    let fleet = ring_over(&WORKERS);
    let rotated = list_of(&[WORKERS[2], WORKERS[0], WORKERS[1]]);
    assert_eq!(
        MembersRing::lists_key(&[rotated.lent(), empty.lent(), empty.lent(), empty.lent()]),
        fleet.key(),
        "order-independent ring key matches across rotations"
    );
    let sub = list_of(&WORKERS[..2]);
    assert_ne!(
        MembersRing::lists_key(&[sub.lent(), empty.lent(), empty.lent(), empty.lent()]),
        fleet.key(),
        "subset has a distinct key"
    );
}

fn reference_walk_ids(ring: &MembersRing, position: u64) -> Vec<WorkerId> {
    let start = ring.points.partition_point(|&(at, _)| at < position);
    let mut visited = vec![false; ring.workers.len()];
    let mut order = Vec::with_capacity(ring.workers.len());
    for &(_, worker) in ring.points[start..].iter().chain(&ring.points[..start]) {
        let idx = worker as usize;
        if !visited[idx] {
            visited[idx] = true;
            order.push(ring.workers[idx].1);
        }
    }
    order
}

#[test]
fn walk_from_matches_reference_order_across_sizes_and_early_stops() {
    assert_eq!(SMALL_WALK, 8);
    assert_eq!(MARKED_IN_PLACE, 1024);

    let max_workers = 2048;
    let pool: Vec<String> = (0..max_workers)
        .map(|at| format!("http://pool-{at}:8000"))
        .collect();
    let pool_refs: Vec<&str> = pool.iter().map(String::as_str).collect();

    for count in [0, 1, 7, 8, 9, 256, 257, 512, 1024, 2048] {
        let ring = ring_over(&pool_refs[..count]);
        let mut positions = vec![0_u64, SESSION_A, u64::MAX];
        if !ring.points.is_empty() {
            positions.push(ring.points[ring.points.len() / 2].0);
        }
        for position in positions {
            let expected = reference_walk_ids(&ring, position);
            assert_eq!(expected.len(), count);
            for limit in [1_usize, 4, 8, 9, 20, usize::MAX] {
                let mut got = Vec::new();
                ring.walk_ids(position, &mut |id| {
                    got.push(id);
                    got.len() == limit
                });
                let want_len = limit.min(count);
                assert_eq!(
                    got.as_slice(),
                    &expected[..want_len],
                    "count={count} pos={position:#x} limit={limit}"
                );
            }
        }
        let urls = walk(&ring, SESSION_A);
        let expected_urls: Vec<&str> = reference_walk_ids(&ring, SESSION_A)
            .into_iter()
            .map(|id| {
                ring.workers
                    .iter()
                    .find(|(_, w)| *w == id)
                    .expect("worker id present")
                    .0
                    .as_ref()
            })
            .collect();
        assert_eq!(urls, expected_urls, "walk URLs count={count}");
    }
}
