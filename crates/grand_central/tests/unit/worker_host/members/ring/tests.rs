//! The cases of the ring a worker host lays over a generation's members:
//! the wire contract's recipe, held by the answers the contract records
//! of a gateway's own ring.

use std::sync::Arc;

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{carried, merged, point_of, MembersRing, GONE, MARKED_IN_PLACE, POINTS};
use crate::{
    engine::{FixedFacts, PublishedList, WorkerId},
    policies::consistent_hashing::LentRing,
};

const MODEL: &str = "m";
/// The contract's three workers.
const WORKERS: [&str; 3] = ["http://w0:8000", "http://w1:8000", "http://w2:8000"];
/// Where the contract's value "session-a" stands: its walk asks the third
/// worker, the second and the first.
const SESSION_A: u64 = 0xf73b_ad05_1bc2_1359;

/// The ring over the workers at `urls`, in one list that states no id.
fn ring_over(urls: &[&str]) -> MembersRing {
    laid_over(urls, None)
}

/// [`ring_over`], laid over the ring `before`.
fn laid_over(urls: &[&str], before: Option<&MembersRing>) -> MembersRing {
    let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|url| ready_worker(url, MODEL)).collect();
    let list = PublishedList::new(workers.into());
    MembersRing::over([list.lent()].into_iter(), before)
}

/// The addresses a walk from `position` asks about, in its order, where
/// none is taken.
fn walk(ring: &MembersRing, position: u64) -> Vec<String> {
    let mut asked = Vec::new();
    ring.walk(position, &mut |address| {
        asked.push(address.to_owned());
        false
    });
    asked
}

/// A worker's point stands where the contract records it of a gateway's
/// ring: the first, the second and the last point of each of three workers.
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

/// A point's number is written in decimal with no zero ahead of it, at
/// one digit, at two and at three: every point stands where its text does.
#[test]
fn every_point_stands_where_its_text_does() {
    let ring = ring_over(&[]);
    for number in 0..POINTS {
        let text = format!("{}#{number}", WORKERS[1]);
        assert_eq!(point_of(WORKERS[1], number), ring.position(&text), "{text}");
    }
}

/// A value stands where the contract records it, and its walk asks the
/// three workers in the recorded order: the owner first, then the worker
/// that takes the value where the owner is refused. Two of the values are
/// the hex of a content hash, as an item's key is written.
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

/// The order of the lists a ring is laid over moves no point: the walk of
/// a value is the recorded one whatever list holds which worker.
#[test]
fn the_lists_order_moves_no_point() {
    let turned = ring_over(&[WORKERS[2], WORKERS[0], WORKERS[1]]);
    let recorded = [WORKERS[2], WORKERS[1], WORKERS[0]];
    assert_eq!(walk(&turned, SESSION_A), recorded);
}

/// A walk stops at the worker that is taken. A ring of no worker asks
/// about none, and still says where a text stands.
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

/// A place past the ring's highest point is owned by the worker of its
/// lowest, and a place at a point by that point's worker.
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

/// A walk by ids names a worker by the id its list states of it, and by
/// its address's id where its list states none. A worker that stands in
/// two lists stands on the ring once, under the first list's word.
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
    // The walk by addresses asks the same workers in the same order.
    assert_eq!(walk(&ring, SESSION_A), [WORKERS[2], WORKERS[1], WORKERS[0]]);
}

/// A ring of more workers than a walk marks in place asks about each of
/// them once.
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

/// A ring laid over an earlier one is the ring laid over none, point for
/// point and worker for worker: where a worker joined, where one left,
/// where both did, where the workers' order turned, where no worker stays,
/// and where either ring is empty.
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

/// The points an earlier ring's workers keep stand under their workers'
/// new places, and a worker that left keeps none. Two kept points at one
/// place stand by those new places, though the workers changed their
/// order.
#[test]
fn kept_points_stand_under_their_workers_new_places() {
    // Three workers stood on the ring: the second left, and the first and
    // the third changed their order.
    let moved = [1, GONE, 0];
    let apart = [(5, 0), (7, 2), (9, 1), (11, 0)];
    assert_eq!(carried(&apart, &moved), [(5, 1), (7, 0), (11, 1)]);
    let met = [(5, 0), (7, 0), (7, 2), (9, 1), (11, 2)];
    assert_eq!(carried(&met, &moved), [(5, 1), (7, 0), (7, 1), (11, 0)]);
}

/// The kept points and the joined ones stand as one list in the ring's
/// order, whichever holds the first point and the last, and where either
/// list is empty.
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

/// A ring names its workers by their addresses and holds no worker's
/// object: a worker ends with the last list that holds it, though its
/// ring stays.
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
