//! The rings of an order on their own: who stands where in a band's ring
//! as tickets are filed, take their turns and leave. The turns that the
//! file of tickets gives by a ring stand with the file's cases
//! (tests/unit/engine/in_process/tickets/tenants.rs).

use super::*;

/// Three tenants' fingerprints, and the one of a request that states none.
const A: u64 = 0xA;
const B: u64 = 0xB;
const C: u64 = 0xC;
const NONE: u64 = 0;

/// The band of the cases that read one ring, and a lower one.
const BAND: i32 = 0;
const LOWER: i32 = -100;

/// The ring of `band` as a pass reads it from its front, 32 lines at the
/// most: each line's tenant and its earliest ticket, in the ring's order.
fn ring(rings: &Rings, band: i32) -> Vec<(u64, u64)> {
    let mut ahead = [(0, 0); REACH];
    let read = rings.read(band, 0, &mut ahead);
    let lines = ahead.iter().take(read);
    let tenant = |place: u64| rings.lines.get(&(band, place)).map(|line| line.tenant);
    lines
        .filter_map(|&(place, ticket)| Some((tenant(place)?, ticket)))
        .collect()
}

/// The tickets of that read, in the ring's order.
fn reached(rings: &Rings, band: i32) -> Vec<u64> {
    let lines = ring(rings, band).into_iter();
    lines.map(|(_, ticket)| ticket).collect()
}

/// How many tickets `tenant` holds in the ring of `band`: its line's
/// length, the count that a size by tenant would read.
fn held_by(rings: &Rings, band: i32, tenant: u64) -> usize {
    let place = rings.places.get(&(band, tenant));
    let line = place.and_then(|place| rings.lines.get(&(band, *place)));
    line.map_or(0, |line| 1 + line.rest.len())
}

/// Rings that hold each ticket of `filed` in the ring of [`BAND`], a
/// number and its tenant, filed in that order.
fn rings_of(filed: &[(u64, u64)]) -> Rings {
    let mut rings = Rings::default();
    for &(id, tenant) in filed {
        rings.file(BAND, id, tenant);
    }
    rings
}

/// Ticket `id` of `tenant` takes a turn by the ring of `band`, as a pass
/// tells it: the ticket leaves its order, and then its tenant's line goes
/// back from the place it stood at. Answers whether a line went.
fn turn(rings: &mut Rings, band: i32, id: u64, tenant: u64) -> bool {
    let place = rings.places.get(&(band, tenant)).copied();
    rings.leave(band, id);
    place.is_some_and(|place| rings.back(band, place))
}

/// A pass reads each tenant with its earliest ticket, in the order the
/// tenants joined. A tenant whose ticket takes a turn goes to the ring's
/// back with its next ticket, behind a tenant that joined later.
#[test]
fn a_tenant_that_took_a_turn_goes_to_the_rings_back() {
    let mut rings = rings_of(&[(1, A), (2, A), (3, B), (4, C)]);
    assert_eq!(ring(&rings, BAND), [(A, 1), (B, 3), (C, 4)]);
    assert!(turn(&mut rings, BAND, 1, A), "its line goes back");
    assert_eq!(ring(&rings, BAND), [(B, 3), (C, 4), (A, 2)]);
    assert!(!turn(&mut rings, BAND, 3, B), "no line is left to go");
    let left = reached(&rings, BAND);
    assert_eq!(left, [4, 2], "a tenant with no ticket left stands nowhere");
    assert_eq!(held_by(&rings, BAND, A), 1);
    assert_eq!(held_by(&rings, BAND, B), 0);
}

/// A ticket that leaves any other way than by a turn of the ring moves no
/// tenant: its tenant keeps its place with its next ticket.
#[test]
fn a_ticket_that_leaves_otherwise_keeps_its_tenants_place() {
    let mut rings = rings_of(&[(1, A), (2, A), (3, B)]);
    rings.leave(BAND, 1);
    assert_eq!(reached(&rings, BAND), [2, 3]);
    // A ticket behind its tenant's earliest leaves the line too.
    let mut rings = rings_of(&[(1, A), (2, A), (3, A), (4, B)]);
    rings.leave(BAND, 2);
    assert_eq!(held_by(&rings, BAND, A), 2);
    turn(&mut rings, BAND, 1, A);
    assert_eq!(reached(&rings, BAND), [4, 3]);
}

/// A tenant whose line emptied leaves the ring: with its next ticket it
/// joins the back, behind every tenant that waited meanwhile. So it is
/// where its last ticket took a turn by the ring.
#[test]
fn a_tenant_that_left_the_ring_joins_its_back_again() {
    let mut rings = rings_of(&[(1, A), (2, B)]);
    rings.leave(BAND, 1);
    assert_eq!(reached(&rings, BAND), [2]);
    rings.file(BAND, 3, A);
    assert_eq!(reached(&rings, BAND), [2, 3]);

    let mut rings = rings_of(&[(1, A), (2, B), (3, C)]);
    turn(&mut rings, BAND, 1, A);
    assert_eq!(reached(&rings, BAND), [2, 3]);
    rings.file(BAND, 4, A);
    assert_eq!(reached(&rings, BAND), [2, 3, 4]);
}

/// The requests that state no tenant stand in one line, which takes turns
/// as one tenant does: two of them wait behind each other, and a tenant's
/// ticket that came later is read right behind the first.
#[test]
fn the_requests_of_no_tenant_share_one_line() {
    let mut rings = rings_of(&[(1, NONE), (2, NONE), (3, A)]);
    assert_eq!(reached(&rings, BAND), [1, 3]);
    assert_eq!(held_by(&rings, BAND, NONE), 2);
    turn(&mut rings, BAND, 1, NONE);
    assert_eq!(reached(&rings, BAND), [3, 2]);
}

/// One read takes 32 lines at the most: the first 32 tenants that joined.
/// The tenants behind them are read once those took their turns.
#[test]
fn a_read_takes_the_rings_first_32_tenants() {
    let mut rings = Rings::default();
    for tenant in 1..=40 {
        rings.file(BAND, 100 + tenant, tenant);
    }
    let first: Vec<u64> = (101..=132).collect();
    assert_eq!(reached(&rings, BAND), first);
    for id in first {
        turn(&mut rings, BAND, id, id - 100);
    }
    let rest: Vec<u64> = (133..=140).collect();
    assert_eq!(reached(&rings, BAND), rest);
}

/// A read goes on behind a place: no line ahead of it is read again, and
/// a tenant that went to the back since is. It fills no more than the
/// room it is handed.
#[test]
fn a_read_goes_on_behind_a_place() {
    let mut rings = rings_of(&[(1, A), (2, A), (3, B), (4, C)]);
    let mut ahead = [(0, 0); 2];
    assert_eq!(rings.read(BAND, 0, &mut ahead), 2, "no more than its room");
    let [(first, 1), (second, 3)] = ahead else {
        panic!("the ring's first two lines: {ahead:?}");
    };
    assert!(turn(&mut rings, BAND, 1, A));

    let mut behind = [(0, 0); REACH];
    assert_eq!(rings.read(BAND, second, &mut behind), 2);
    let tickets = behind.map(|(_, ticket)| ticket);
    assert_eq!(
        tickets[..2],
        [4, 2],
        "the third tenant, then the one that went"
    );
    assert_eq!(rings.read(BAND, first, &mut behind), 3, "every line behind");
    assert_eq!(rings.read(BAND, u64::MAX, &mut behind), 0);
    assert_eq!(rings.read(BAND, 0, &mut []), 0);
}

/// A line keeps its tickets by their numbers, as the band's order of
/// arrival does: a number that an older leader minted stands ahead of the
/// tickets filed before it, at the line's head and inside it.
#[test]
fn a_line_keeps_its_tickets_by_their_numbers() {
    let mut rings = rings_of(&[(5, A), (9, A), (3, A), (7, A)]);
    let mut turns = Vec::new();
    while let Some(id) = reached(&rings, BAND).first().copied() {
        turns.push(id);
        turn(&mut rings, BAND, id, A);
    }
    assert_eq!(turns, [3, 5, 7, 9]);
}

/// Each band has a ring of its own: one tenant stands in both, and a turn
/// in one band moves no tenant of the other.
#[test]
fn each_band_keeps_a_ring_of_its_own() {
    let mut rings = rings_of(&[(1, A), (2, B)]);
    rings.file(LOWER, 3, B);
    rings.file(LOWER, 4, A);
    rings.file(LOWER, 5, B);
    assert_eq!(reached(&rings, BAND), [1, 2]);
    assert_eq!(reached(&rings, LOWER), [3, 4]);
    turn(&mut rings, LOWER, 3, B);
    assert_eq!(reached(&rings, LOWER), [4, 5]);
    assert_eq!(reached(&rings, BAND), [1, 2]);
    assert!(reached(&rings, BAND + 1).is_empty());
}

/// A ticket the rings never held leaves nothing, and a ticket filed twice
/// stands once, under the tenant it was first filed for. Rings that every
/// ticket left hold nothing, and take a ticket again.
#[test]
fn the_rings_hold_a_ticket_once() {
    let mut rings = rings_of(&[(1, A), (1, B), (2, B)]);
    assert_eq!(rings.len(), 2, "one ticket filed twice");
    assert!(!turn(&mut rings, BAND, 9, C));
    assert_eq!(reached(&rings, BAND), [1, 2]);
    assert_eq!(held_by(&rings, BAND, A), 1);
    assert_eq!(held_by(&rings, BAND, B), 1);
    rings.leave(BAND, 1);
    rings.leave(BAND, 2);
    assert!(rings.is_empty());
    assert!(reached(&rings, BAND).is_empty());
    assert!(rings.lines.is_empty() && rings.places.is_empty());
    rings.file(BAND, 3, B);
    assert_eq!(reached(&rings, BAND), [3]);
}

/// The rings keep the tickets that still wait, in every band, and drop the
/// others wherever they stand in a line. No tenant moves by it: a tenant
/// keeps its place with a ticket left, and leaves the ring with none.
#[test]
fn the_rings_keep_the_tickets_that_wait() {
    let mut rings = rings_of(&[(1, A), (2, A), (3, A), (4, B), (5, C)]);
    rings.file(LOWER, 6, B);
    rings.file(LOWER, 7, B);
    // The tickets 1, 2, 4 and 6 wait no more: a line's front, the one
    // behind it, a tenant's only ticket, and a front of the lower band.
    rings.keep(|band, id| matches!((band, id), (BAND, 3 | 5) | (LOWER, 7)));
    assert_eq!(rings.len(), 3);
    assert_eq!(
        ring(&rings, BAND),
        [(A, 3), (C, 5)],
        "the second tenant left"
    );
    assert_eq!(ring(&rings, LOWER), [(B, 7)]);
    // The same number under another band is another ticket.
    rings.keep(|band, id| (band, id) != (BAND, 7));
    assert_eq!(rings.len(), 3);
}

/// Rings that dropped every ticket hold nothing, in any band, and take a
/// tenant again: its place is over 0 still, so a read from the front finds
/// its line.
#[test]
fn rings_that_dropped_every_ticket_take_a_tenant_again() {
    let mut rings = rings_of(&[(1, A), (2, A), (3, B)]);
    rings.file(LOWER, 4, B);
    rings.keep(|_, _| false);
    assert!(rings.is_empty());
    assert!(rings.lines.is_empty() && rings.places.is_empty());
    assert!(reached(&rings, LOWER).is_empty());
    rings.file(BAND, 5, B);
    assert_eq!(ring(&rings, BAND), [(B, 5)]);
}

/// A tenant of two rings that a push joins takes the lower of its two
/// places, whichever order the push lists its tickets in.
#[test]
fn rings_that_meet_give_each_tenant_the_lower_of_its_places() {
    const JOINED: i32 = 100;
    let mut rings = Rings::default();
    for (band, id, tenant) in [(BAND, 1, A), (BAND, 2, B), (LOWER, 3, A), (LOWER, 4, B)] {
        rings.file(band, id, tenant);
    }
    let moves = [(LOWER, 3), (BAND, 2), (BAND, 1), (LOWER, 4)];
    rings.moved(moves.map(|(from, id)| (from, id, JOINED)).to_vec());
    assert_eq!(ring(&rings, JOINED), [(A, 1), (B, 2)]);
    let held = [A, B].map(|tenant| held_by(&rings, JOINED, tenant));
    assert_eq!(held, [2, 2]);
    assert!(ring(&rings, BAND).is_empty() && ring(&rings, LOWER).is_empty());
}

/// A push that moves a tenant's tickets in any order leaves its line in
/// ticket order, the tickets it held in the joined ring among them.
#[test]
fn a_push_leaves_a_tenants_line_in_ticket_order() {
    let mut rings = rings_of(&[(1, A), (2, B), (4, A), (5, A), (9, A)]);
    for id in [3, 6, 8] {
        rings.file(LOWER, id, A);
    }
    rings.moved([9, 1, 5, 4].map(|id| (BAND, id, LOWER)).to_vec());
    for id in [1, 3, 4, 5, 6, 8, 9] {
        assert_eq!(ring(&rings, LOWER), [(A, id)]);
        turn(&mut rings, LOWER, id, A);
    }
    assert!(ring(&rings, LOWER).is_empty());
    assert_eq!(ring(&rings, BAND), [(B, 2)]);
}

/// A line that files a batch holds its tickets in number order, in the
/// buffer it had; a line left with one ticket keeps no buffer.
#[test]
fn a_line_files_a_batch_in_number_order_in_its_own_buffer() {
    let cases: [(&[u64], &[u64], &[u64]); 5] = [
        (&[5], &[], &[5]),
        (&[5], &[7], &[5, 7]),
        (&[5], &[2], &[2, 5]),
        (&[5, 8], &[1, 3], &[1, 3, 5, 8]),
        (&[5, 8, 9], &[2, 6, 12], &[2, 5, 6, 8, 9, 12]),
    ];
    for (held, filed, expected) in cases {
        let mut rest = Vec::<u64>::with_capacity(64);
        rest.extend(&held[1..]);
        let start = rest.as_ptr().addr();
        let buffer = start..start + rest.capacity() * size_of::<u64>();
        let mut line = Line {
            tenant: A,
            first: held[0],
            rest: VecDeque::from(rest),
        };
        line.file_all(filed);
        let tickets: Vec<u64> = std::iter::once(line.first)
            .chain(line.rest.iter().copied())
            .collect();
        assert_eq!(tickets, expected, "{held:?} filing {filed:?}");
        if expected.len() == 1 {
            assert_eq!(line.rest.capacity(), 0, "{held:?} filing {filed:?}");
        } else {
            let head = line.rest.as_slices().0.as_ptr().addr();
            assert!(buffer.contains(&head), "{held:?} filing {filed:?}");
        }
    }
}

/// Drawn queue priorities over 0 to 7, the lowest first; 7 is one where `all`.
fn tops(draw: &mut crate::Draw, all: bool) -> Vec<i32> {
    let mut tops: Vec<i32> = (0..7).filter(|_| draw.below(3) == 0).collect();
    if all || draw.below(2) == 0 {
        tops.push(7);
    }
    tops
}

fn queue_of(tops: &[i32], stated: i32) -> Option<i32> {
    tops.iter().copied().find(|&top| top >= stated)
}

fn tenants_of(rings: &Rings, band: i32) -> Vec<u64> {
    let lines = rings.lines.range((band, 0)..=(band, u64::MAX));
    lines.map(|(_, line)| line.tenant).collect()
}

/// A push that merges, splits, renumbers or removes queues keeps each
/// ticket once and shifts a tenant's turn by one round at most: one line a
/// tenant, and a tenant keeps its lead over every tenant it stood ahead of
/// in a ring that tenant came from alone. Tenants of two rings and lines a
/// turn by arrival left stand in the 300 seeded layouts.
#[test]
fn a_push_keeps_each_ticket_once_and_each_tenant_within_a_round() {
    let mut draw = crate::Draw::new(11_578);
    let (mut of_two, mut by_arrival) = (0, 0);
    for layout in 0..300 {
        let (before, after) = (tops(&mut draw, true), tops(&mut draw, false));
        let held = |stated| queue_of(&before, stated).expect("every number is held");
        let mut rings = Rings::default();
        let mut waiting: Vec<(i32, u64, u64)> = Vec::new();
        for id in 1..=1 + draw.below(48) as u64 {
            let (stated, tenant) = (draw.below(8) as i32, draw.below(6) as u64);
            rings.file(held(stated), id, tenant);
            waiting.push((stated, id, tenant));
            let at = draw.below(waiting.len());
            let band = held(waiting[at].0);
            if id % 5 == 0 {
                // A turn by arrival tells the rings nothing: its line goes stale.
                waiting.remove(at);
                by_arrival += 1;
            } else if let Some(&(tenant, first)) =
                ring(&rings, band).first().filter(|_| id % 3 == 0)
            {
                turn(&mut rings, band, first, tenant);
                waiting.retain(|&(_, id, _)| id != first);
            }
        }
        // The push drops the stale tickets ahead of its moves ([`Order::keep_lined`]).
        rings.keep(|band, id| {
            waiting
                .iter()
                .any(|&(stated, at, _)| at == id && held(stated) == band)
        });
        let stood: Vec<Vec<u64>> = before.iter().map(|&top| tenants_of(&rings, top)).collect();
        for at in (1..waiting.len()).rev() {
            waiting.swap(at, draw.below(at + 1));
        }
        let mut moves = Vec::new();
        for &(stated, id, _) in &waiting {
            match queue_of(&after, stated) {
                Some(to) if to != held(stated) => moves.push((held(stated), id, to)),
                Some(_) => {}
                None => rings.leave(held(stated), id),
            }
        }
        rings.moved(moves);

        let landed = waiting.iter().filter_map(|&(stated, id, tenant)| {
            Some((queue_of(&after, stated)?, held(stated), id, tenant))
        });
        let landed: Vec<_> = landed.collect();
        assert_eq!(rings.len(), landed.len(), "layout {layout}: a ticket lost");
        for &(to, _, id, tenant) in &landed {
            let place = rings.places.get(&(to, tenant)).copied();
            let line = place.and_then(|place| rings.lines.get(&(to, place)));
            let holds = line.is_some_and(|line| line.first == id || line.rest.contains(&id));
            assert!(
                holds,
                "layout {layout}: ticket {id} is not in its line of {to}"
            );
        }
        for &to in &after {
            let tenants = tenants_of(&rings, to);
            let mut once = tenants.clone();
            once.sort_unstable();
            once.dedup();
            assert_eq!(
                once.len(),
                tenants.len(),
                "layout {layout}: two lines of one tenant"
            );
            let from = |tenant: u64| {
                let from = landed.iter().filter(|l| l.0 == to && l.3 == tenant);
                let mut rings: Vec<i32> = from.map(|l| l.1).collect();
                rings.sort_unstable();
                rings.dedup();
                rings
            };
            of_two += tenants
                .iter()
                .filter(|&&tenant| from(tenant).len() > 1)
                .count();
            let rank = |list: &[u64], tenant| list.iter().position(|&t| t == tenant);
            for (at, &top) in before.iter().enumerate() {
                for &first in &tenants {
                    for &later in tenants.iter().filter(|&&later| from(later) == [top]) {
                        let stood = (rank(&stood[at], first), rank(&stood[at], later));
                        let ahead = matches!(stood, (Some(first), Some(later)) if first < later);
                        if from(first).contains(&top) && ahead {
                            assert!(
                                rank(&tenants, first) < rank(&tenants, later),
                                "layout {layout}: {first} fell behind {later} in {to}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(of_two > 0 && by_arrival > 0, "{of_two} {by_arrival}");
}
