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

/// The band of a queue in which the rings of those two meet.
const JOINED: i32 = 100;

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

/// Files ticket `id` of `tenant` in the ring of `band`, where every
/// ticket that the rings hold waits still.
fn file(rings: &mut Rings, band: i32, id: u64, tenant: u64) {
    rings.file(band, id, tenant, |_| true);
}

/// Rings that hold each ticket of `filed` in the ring of [`BAND`], a
/// number and its tenant, filed in that order.
fn rings_of(filed: &[(u64, u64)]) -> Rings {
    let mut rings = Rings::default();
    for &(id, tenant) in filed {
        file(&mut rings, BAND, id, tenant);
    }
    rings
}

/// Ticket `id` of `tenant` takes a turn by the ring of `band`, as a pass
/// tells it: the ticket leaves its order, and then its tenant's line goes
/// back from the place it stood at. Answers whether a line went.
fn turn(rings: &mut Rings, band: i32, id: u64, tenant: u64) -> bool {
    let place = rings.places.get(&(band, tenant)).copied();
    rings.leave(band, id);
    place.is_some_and(|place| rings.back(band, place, false))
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
    file(&mut rings, BAND, 3, A);
    assert_eq!(reached(&rings, BAND), [2, 3]);

    let mut rings = rings_of(&[(1, A), (2, B), (3, C)]);
    turn(&mut rings, BAND, 1, A);
    assert_eq!(reached(&rings, BAND), [2, 3]);
    file(&mut rings, BAND, 4, A);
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
        file(&mut rings, BAND, 100 + tenant, tenant);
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
    file(&mut rings, LOWER, 3, B);
    file(&mut rings, LOWER, 4, A);
    file(&mut rings, LOWER, 5, B);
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
    file(&mut rings, BAND, 3, B);
    assert_eq!(reached(&rings, BAND), [3]);
}

/// The rings keep the tickets that still wait, in every band, and drop the
/// others wherever they stand in a line. No tenant moves by it: a tenant
/// keeps its place with a ticket left, and leaves the ring with none.
#[test]
fn the_rings_keep_the_tickets_that_wait() {
    let mut rings = rings_of(&[(1, A), (2, A), (3, A), (4, B), (5, C)]);
    file(&mut rings, LOWER, 6, B);
    file(&mut rings, LOWER, 7, B);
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
    file(&mut rings, LOWER, 4, B);
    rings.keep(|_, _| false);
    assert!(rings.is_empty());
    assert!(rings.lines.is_empty() && rings.places.is_empty());
    assert!(reached(&rings, LOWER).is_empty());
    file(&mut rings, BAND, 5, B);
    assert_eq!(ring(&rings, BAND), [(B, 5)]);
}

/// A tenant that stands in two rings and took no turn keeps the earlier
/// of its two places where a later document moves its tickets into one
/// ring, whichever of them moves first: a ticket that it filed in a
/// second ring costs it no turn. The first tenant joins the upper ring
/// ahead of the second tenant, and the lower ring behind the third. The
/// ring they meet in reads it first, with both its tickets, as the upper
/// ring did.
#[test]
fn rings_that_meet_give_a_tenant_that_took_no_turn_the_earlier_of_its_places() {
    let orders = [
        [(LOWER, 4), (BAND, 2), (LOWER, 3), (BAND, 1)],
        [(BAND, 1), (LOWER, 3), (BAND, 2), (LOWER, 4)],
    ];
    for moves in orders {
        let mut rings = Rings::default();
        for (band, id, tenant) in [(BAND, 1, A), (BAND, 2, B), (LOWER, 3, C), (LOWER, 4, A)] {
            file(&mut rings, band, id, tenant);
        }
        for (from, id) in moves {
            rings.moved(from, id, JOINED);
        }
        assert!(rings.met(&Some), "a ticket moved");
        assert_eq!(ring(&rings, JOINED), [(A, 1), (B, 2), (C, 3)], "{moves:?}");
        assert_eq!(held_by(&rings, JOINED, A), 2);
        assert!(ring(&rings, BAND).is_empty() && ring(&rings, LOWER).is_empty());
    }
}

/// A ticket that a tenant files in a second ring costs it no turn that
/// the first ring owes it. The second tenant files two tickets in the
/// lower ring ahead of the first tenant's one and takes a turn, so the
/// first tenant stands first there. It then joins the upper ring, at a
/// count behind that turn. Where the two rings meet, the first tenant
/// still stands first, whichever ticket moves first.
#[test]
fn a_tenant_that_joins_a_second_ring_keeps_the_turn_it_is_owed() {
    let orders = [
        [(LOWER, 2), (LOWER, 3), (BAND, 4)],
        [(BAND, 4), (LOWER, 3), (LOWER, 2)],
    ];
    for moves in orders {
        let mut rings = Rings::default();
        for (id, tenant) in [(1, B), (2, B), (3, A)] {
            file(&mut rings, LOWER, id, tenant);
        }
        assert!(turn(&mut rings, LOWER, 1, B), "its line goes back");
        assert_eq!(ring(&rings, LOWER), [(A, 3), (B, 2)]);
        file(&mut rings, BAND, 4, A);
        for (from, id) in moves {
            rings.moved(from, id, JOINED);
        }
        assert!(rings.met(&Some), "a ticket moved");
        assert_eq!(ring(&rings, JOINED), [(A, 3), (B, 2)], "{moves:?}");
    }
}

/// A tenant stands behind its last turn of either ring where two rings
/// meet, whichever ticket moves first: a turn in one ring is not undone
/// by an older place in the other. The first tenant joins the lower ring
/// and then the upper one, where the second tenant joins behind it and
/// it takes a turn. The third tenant joins the lower ring behind that
/// turn. Where the two rings meet, the first tenant stands behind the
/// second, which took no turn, and ahead of the third. With a turn in
/// the lower ring too, it stands behind them both.
#[test]
fn rings_that_meet_keep_a_tenant_behind_its_last_turn_of_either() {
    let met = |again: bool, moves: [(i32, u64); 5]| {
        let mut rings = Rings::default();
        let first = [(LOWER, 1, A), (LOWER, 2, A), (BAND, 3, A), (BAND, 4, A)];
        for (band, id, tenant) in first {
            file(&mut rings, band, id, tenant);
        }
        file(&mut rings, BAND, 5, B);
        assert!(turn(&mut rings, BAND, 3, A), "its line goes back");
        file(&mut rings, LOWER, 6, C);
        if again {
            assert!(turn(&mut rings, LOWER, 1, A), "its line goes back");
        }
        for (from, id) in moves {
            rings.moved(from, id, JOINED);
        }
        assert!(rings.met(&Some), "a ticket moved");
        ring(&rings, JOINED)
    };
    let orders = [
        [(LOWER, 1), (LOWER, 2), (BAND, 4), (BAND, 5), (LOWER, 6)],
        [(BAND, 4), (LOWER, 6), (BAND, 5), (LOWER, 2), (LOWER, 1)],
    ];
    for moves in orders {
        assert_eq!(met(false, moves), [(B, 5), (A, 1), (C, 6)], "{moves:?}");
        assert_eq!(met(true, moves), [(B, 5), (C, 6), (A, 2)], "{moves:?}");
    }
}

/// A ring's last line that takes a turn keeps its place, and takes the
/// place of that turn where a later document moves a ticket between two
/// rings. The first tenant stands alone in its ring and takes a turn
/// there behind the second tenant's join of the lower ring: where the
/// two rings meet, the second tenant stands first. Such a turn of
/// another ring's last line settles the first one's: the first tenant,
/// whose turn came first, then stands first. A line that its turn's
/// ticket left empty keeps no turn.
#[test]
fn a_last_line_that_took_a_turn_stands_by_that_turn_where_rings_meet() {
    // The ring's last line takes a turn as a pass tells it: the ticket
    // leaves, and the line stays where it stands.
    let stay = |rings: &mut Rings, band: i32, id: u64, tenant: u64| {
        let place = rings.places[&(band, tenant)];
        rings.leave(band, id);
        assert!(rings.back(band, place, true), "the pass reads on at it");
        assert_eq!(rings.places[&(band, tenant)], place, "it keeps its place");
    };
    let mut alone = rings_of(&[(1, A)]);
    let place = alone.places[&(BAND, A)];
    alone.leave(BAND, 1);
    assert!(alone.back(BAND, place, true), "the pass reads on, and ends");
    assert_eq!(alone.stayed, None, "no line stands there");
    assert!(alone.left.is_empty(), "rings of one band keep no turn");
    let filed = [(BAND, 1, A), (BAND, 2, A), (LOWER, 3, B), (LOWER, 4, B)];
    let met = |both: bool| {
        let mut rings = Rings::default();
        for (band, id, tenant) in filed {
            file(&mut rings, band, id, tenant);
        }
        stay(&mut rings, BAND, 1, A);
        if both {
            let stood = rings.places[&(BAND, A)];
            stay(&mut rings, LOWER, 3, B);
            assert!(rings.places[&(BAND, A)] > stood, "the first one settled");
        }
        for (from, id) in [(LOWER, 4), (BAND, 2), (LOWER, 3)] {
            rings.moved(from, id, JOINED);
        }
        assert!(rings.met(&Some), "a ticket moved");
        ring(&rings, JOINED)
    };
    assert_eq!(met(false), [(B, 3), (A, 2)], "the tenant that took no turn");
    assert_eq!(met(true), [(A, 2), (B, 4)], "the earlier turn goes first");
}

/// A turn that took a tenant's last ticket of a ring counts where that
/// ring meets another one in which the tenant waits. Both tenants wait in
/// the lower ring, the first tenant ahead. In the upper ring the first
/// tenant takes a turn with a ticket left, and then the second tenant's
/// turn takes its only ticket there. The second tenant took the later
/// turn, so the first tenant stands first where the rings meet: in a
/// third queue, in the upper one or in the lower one, and whether or not
/// the second tenant filed in the upper ring again.
#[test]
fn a_turn_that_took_a_tenants_last_ticket_counts_where_its_ring_meets_another() {
    let met = |again: bool, to: i32| {
        let mut rings = Rings::default();
        let filed = [(LOWER, 1, A), (LOWER, 2, B), (BAND, 3, A), (BAND, 4, A)];
        for (band, id, tenant) in filed {
            file(&mut rings, band, id, tenant);
        }
        file(&mut rings, BAND, 5, B);
        assert!(turn(&mut rings, BAND, 3, A), "its line goes back");
        assert!(!turn(&mut rings, BAND, 5, B), "no line is left to go");
        if again {
            file(&mut rings, BAND, 6, B);
        }
        let waits = [(LOWER, 1), (LOWER, 2), (BAND, 4), (BAND, 6)];
        for (from, id) in waits.into_iter().filter(|&(from, _)| from != to) {
            rings.moved(from, id, to);
        }
        assert!(rings.met(&Some), "a ticket moved");
        let tenants = ring(&rings, to).into_iter().map(|(tenant, _)| tenant);
        tenants.collect::<Vec<_>>()
    };
    for to in [JOINED, BAND, LOWER] {
        assert_eq!(met(true, to), [A, B], "filed again, into {to}");
        assert_eq!(met(false, to), [A, B], "not filed again, into {to}");
    }
}

/// The rings keep such a turn while its tenant waits in another ring,
/// and drop the turns of the tenants that wait in none: no more of them
/// stand kept than twice what the last drop left, and one for each place
/// that a tenant held at it. One tenant waits here, with one kept turn.
#[test]
fn the_rings_keep_a_last_tickets_turn_of_a_tenant_that_waits_elsewhere() {
    let mut rings = Rings::default();
    file(&mut rings, LOWER, 1, A);
    file(&mut rings, BAND, 2, A);
    assert!(!turn(&mut rings, BAND, 2, A), "no line is left to go");
    for id in 100..160 {
        file(&mut rings, BAND, id, id);
        assert!(!turn(&mut rings, BAND, id, id), "no line is left to go");
        assert!(rings.left.len() <= 3, "{} turns kept", rings.left.len());
    }
    assert!(rings.left.contains_key(&(BAND, A)), "it waits below");
}

/// A drop of the kept turns reads every place that a tenant holds, so
/// the next one waits for as many kept turns again. A hundred tenants
/// wait in the lower ring. In the upper ring tenants of one ticket each
/// take their turns, and wait nowhere else. The first turn's drop reads
/// the hundred places and keeps nothing. The next hundred turns drop
/// nothing, and the turn behind them drops them all.
#[test]
fn the_rings_drop_kept_turns_once_for_as_many_as_wait() {
    let mut rings = Rings::default();
    for id in 0..100 {
        file(&mut rings, LOWER, id, 1000 + id);
    }
    let mut served = 200;
    let mut serve = |rings: &mut Rings| {
        served += 1;
        file(rings, BAND, served, served);
        assert!(!turn(rings, BAND, served, served), "no line is left to go");
    };
    serve(&mut rings);
    assert!(rings.left.is_empty(), "its tenant waits nowhere");
    assert_eq!(rings.most, 100, "a turn for each place that the drop read");
    for _ in 0..100 {
        serve(&mut rings);
    }
    assert_eq!(rings.left.len(), 100, "no drop since");
    serve(&mut rings);
    assert!(rings.left.is_empty(), "one drop took them all");
}

/// A tenant whose ticket a later document moves waits still, though it
/// holds no place until that ticket stands again: a drop of the kept
/// turns at the move keeps its turns. The first tenant took a turn of
/// the lower ring ahead of the second tenant's join, and then the one
/// turn of each of four upper rings. A document joins every queue, and
/// moves the first tenant's lower ticket first: the turn of that line is
/// the kept turn that brings the drop. The second tenant stands first
/// where the rings meet.
#[test]
fn a_drop_of_kept_turns_keeps_those_of_a_tenant_whose_ticket_moves() {
    let mut rings = Rings::default();
    file(&mut rings, LOWER, 1, A);
    file(&mut rings, LOWER, 2, A);
    assert!(turn(&mut rings, LOWER, 1, A), "its line goes back");
    file(&mut rings, LOWER, 3, B);
    for (id, upper) in [(4, 10), (5, 20), (6, 30), (7, 40)] {
        file(&mut rings, upper, id, A);
        assert!(!turn(&mut rings, upper, id, A), "no line is left to go");
    }
    assert_eq!((rings.left.len(), rings.most), (4, 4), "the next one drops");
    rings.moved(LOWER, 2, JOINED);
    assert_eq!(rings.left.len(), 5, "the drop kept them all");
    rings.moved(LOWER, 3, JOINED);
    assert!(rings.met(&|_| Some(JOINED)), "a ticket moved");
    assert_eq!(ring(&rings, JOINED), [(B, 3), (A, 2)]);
}

/// A line that goes with a ticket that its host gave up takes no turn
/// off its tenant's record. Both tenants wait in the lower ring, the
/// second tenant ahead, and with two tickets each in the upper ring,
/// where the second tenant takes a turn and then the first. The first
/// tenant's host gives its other upper ticket up, and the tenant files
/// there again. Where the rings meet, the second tenant stands first, as
/// it did in both rings: the first tenant took the later turn. In a
/// third queue, in the upper one or in the lower one.
#[test]
fn a_line_that_a_given_up_ticket_empties_keeps_its_turn_where_rings_meet() {
    for to in [JOINED, BAND, LOWER] {
        let mut rings = Rings::default();
        for (id, tenant) in [(1, B), (2, A)] {
            file(&mut rings, LOWER, id, tenant);
        }
        for (id, tenant) in [(3, B), (4, B), (5, A), (6, A)] {
            file(&mut rings, BAND, id, tenant);
        }
        assert!(turn(&mut rings, BAND, 3, B), "its line goes back");
        assert!(turn(&mut rings, BAND, 5, A), "its line goes back");
        rings.leave(BAND, 6);
        assert!(ring(&rings, BAND).iter().all(|&(tenant, _)| tenant == B));
        file(&mut rings, BAND, 7, A);
        let waits = [(LOWER, 1), (LOWER, 2), (BAND, 4), (BAND, 7)];
        for (from, id) in waits.into_iter().filter(|&(from, _)| from != to) {
            rings.moved(from, id, to);
        }
        assert!(rings.met(&Some), "a ticket moved");
        let tenants = ring(&rings, to).into_iter().map(|(tenant, _)| tenant);
        assert_eq!(tenants.collect::<Vec<_>>(), [B, A], "into {to}");
    }
}

/// So does the turn that a ring's last line took where it stood, which
/// its place does not say. The first tenant waits ahead of the second in
/// the lower ring and holds the upper ring's one line, whose turn leaves
/// it in place. Its host gives the line's other ticket up. Where the
/// rings meet, in the upper queue or in a third one, the second tenant
/// stands first.
#[test]
fn a_last_line_that_a_given_up_ticket_empties_keeps_the_turn_it_took_in_place() {
    for to in [BAND, JOINED] {
        let mut rings = Rings::default();
        for (id, tenant) in [(1, A), (2, B)] {
            file(&mut rings, LOWER, id, tenant);
        }
        file(&mut rings, BAND, 3, A);
        file(&mut rings, BAND, 4, A);
        let place = rings.places[&(BAND, A)];
        rings.leave(BAND, 3);
        assert!(rings.back(BAND, place, true), "the pass reads on at it");
        assert_eq!(rings.places[&(BAND, A)], place, "it keeps its place");
        rings.leave(BAND, 4);
        for id in [1, 2] {
            rings.moved(LOWER, id, to);
        }
        assert!(rings.met(&|_| Some(to)), "a ticket moved");
        assert_eq!(ring(&rings, to), [(B, 2), (A, 1)], "into {to}");
    }
}

/// The turn that the rings keep of a ring that holds no ticket any more
/// goes to the queue that the document in force gives that ring's
/// priority. Both tenants wait in the lower ring, the first tenant ahead,
/// and a turn of the upper ring takes the first tenant's only ticket
/// there. A later document joins the two queues: under the upper queue's
/// priority, where the lower ring's tickets move alone, or under a third
/// one. Behind either the second tenant stands first.
#[test]
fn the_kept_turn_of_a_ring_that_emptied_goes_to_the_queue_of_its_priority() {
    for to in [BAND, JOINED] {
        let mut rings = Rings::default();
        for (band, id, tenant) in [(LOWER, 1, A), (LOWER, 2, B), (BAND, 3, A)] {
            file(&mut rings, band, id, tenant);
        }
        assert!(!turn(&mut rings, BAND, 3, A), "no line is left to go");
        for id in [1, 2] {
            rings.moved(LOWER, id, to);
        }
        assert!(rings.met(&|_| Some(to)), "a ticket moved");
        assert_eq!(ring(&rings, to), [(B, 2), (A, 1)], "into {to}");
    }
}

/// A kept turn sends a ring's last line on from the place of the turn
/// that the line took where it stood, and not from the place it kept.
/// The first tenant's turn of a third queue took its only ticket there,
/// the second tenant joined the lower ring behind that, and then the
/// first tenant's line, the upper ring's last one, took a turn in place.
/// A document gives the third queue's priority the upper queue, and a
/// later one moves the lower ring's ticket there: the second tenant
/// stands first.
#[test]
fn a_kept_turn_sends_a_last_line_on_from_the_place_of_its_turn() {
    let mut rings = rings_of(&[(1, A), (2, A)]);
    file(&mut rings, JOINED, 3, A);
    assert!(!turn(&mut rings, JOINED, 3, A), "no line is left to go");
    file(&mut rings, LOWER, 4, B);
    let place = rings.places[&(BAND, A)];
    rings.leave(BAND, 1);
    assert!(rings.back(BAND, place, true), "the pass reads on at it");
    assert!(!rings.met(&|_| Some(BAND)), "no ticket moved");
    rings.moved(LOWER, 4, BAND);
    assert!(rings.met(&|_| Some(BAND)), "a ticket moved");
    assert_eq!(ring(&rings, BAND), [(B, 4), (A, 2)]);
}

/// Two rings whose tickets pass through one queue do not meet there. A
/// later document moves the upper ring's tickets on to a third queue and
/// the lower ring's tickets into the upper queue, in any order of the
/// tickets. A tenant of both keeps each ring's own place. In the ring
/// that moved on it stands ahead of the second tenant, as it joined. In
/// the ring that came it stands behind the third tenant, as its turn
/// there left it.
#[test]
fn rings_whose_tickets_pass_through_one_queue_do_not_meet() {
    let orders = [
        [
            (LOWER, 4, BAND),
            (BAND, 1, JOINED),
            (BAND, 2, JOINED),
            (LOWER, 5, BAND),
        ],
        [
            (BAND, 2, JOINED),
            (LOWER, 5, BAND),
            (BAND, 1, JOINED),
            (LOWER, 4, BAND),
        ],
    ];
    for moves in orders {
        let mut rings = rings_of(&[(1, A), (2, B)]);
        for (id, tenant) in [(3, A), (4, A), (5, C)] {
            file(&mut rings, LOWER, id, tenant);
        }
        assert!(turn(&mut rings, LOWER, 3, A), "its line goes back");
        for (from, id, to) in moves {
            rings.moved(from, id, to);
        }
        assert!(rings.met(&Some), "a ticket moved");
        assert_eq!(ring(&rings, JOINED), [(A, 1), (B, 2)], "{moves:?}");
        assert_eq!(ring(&rings, BAND), [(C, 5), (A, 4)], "{moves:?}");
        assert!(ring(&rings, LOWER).is_empty());
    }
}

/// A tenant keeps no place by a ticket that waits no more. Its only
/// ticket had its turn by arrival, which tells the rings nothing, and the
/// tenant files again: its line drops that ticket, and the tenant joins
/// the ring's back, behind a tenant that joined meanwhile. With a ticket
/// left that waits still, the line drops the other one alone, and the
/// tenant keeps its place.
#[test]
fn a_tenant_that_files_again_keeps_no_place_by_a_ticket_that_had_its_turn() {
    let mut rings = rings_of(&[(1, A), (2, B)]);
    rings.file(BAND, 3, A, |id| id != 1);
    assert_eq!(ring(&rings, BAND), [(B, 2), (A, 3)]);
    assert_eq!(rings.len(), 2, "the ticket that had its turn left");

    let mut rings = rings_of(&[(1, A), (2, A), (3, B)]);
    rings.file(BAND, 4, A, |id| id != 1);
    assert_eq!(ring(&rings, BAND), [(A, 2), (B, 3)]);
    assert_eq!(held_by(&rings, BAND, A), 2);
}

/// A kept turn of a queue that a later document holds no more goes with
/// it. The first tenant waits ahead of the second in the lower ring, and
/// a turn of the upper ring takes its only ticket there. A document drops
/// the upper queue, and the next one moves the lower ring into a queue of
/// every priority: the first tenant still goes first.
#[test]
fn a_kept_turn_of_a_queue_held_no_more_goes_with_it() {
    let mut rings = Rings::default();
    for (band, id, tenant) in [(LOWER, 1, A), (LOWER, 2, B), (BAND, 3, A)] {
        file(&mut rings, band, id, tenant);
    }
    assert!(!turn(&mut rings, BAND, 3, A), "no line is left to go");
    let held = |band| (band != BAND).then_some(band);
    assert!(!rings.met(&held), "no ticket moved");
    for id in [1, 2] {
        rings.moved(LOWER, id, i32::MAX);
    }
    assert!(rings.met(&|_| Some(i32::MAX)), "a ticket moved");
    assert_eq!(ring(&rings, i32::MAX), [(A, 1), (B, 2)]);
}

/// A turn of a line that stays in its ring counts where tickets of that
/// ring land, as the turn of a line that moves does. The first tenant
/// waits ahead of the second in the lower ring, and takes a turn of the
/// upper ring. The lower ring and the second tenant's upper ticket move
/// to a third queue: the second tenant stands first there.
#[test]
fn a_turn_of_a_line_that_stays_counts_where_its_rings_tickets_land() {
    let mut rings = Rings::default();
    let filed = [
        (LOWER, 1, A),
        (LOWER, 2, B),
        (BAND, 3, A),
        (BAND, 4, A),
        (BAND, 5, B),
    ];
    for (band, id, tenant) in filed {
        file(&mut rings, band, id, tenant);
    }
    assert!(turn(&mut rings, BAND, 3, A), "its line goes back");
    for (from, id) in [(LOWER, 1), (LOWER, 2), (BAND, 5)] {
        rings.moved(from, id, JOINED);
    }
    assert!(rings.met(&Some), "a ticket moved");
    assert_eq!(ring(&rings, JOINED), [(B, 2), (A, 1)]);
    assert_eq!(ring(&rings, BAND), [(A, 4)]);
}

/// A drop of the kept turns gives back the room of the places that
/// tenants left: the next drop walks the room of the tenants that wait.
#[test]
fn a_drop_of_kept_turns_gives_back_the_room_of_the_places_left() {
    let mut rings = Rings::default();
    for id in 0..1000 {
        file(&mut rings, LOWER, id, 1000 + id);
    }
    for id in 1..1000 {
        rings.leave(LOWER, id);
    }
    file(&mut rings, BAND, 5000, 5000);
    assert!(!turn(&mut rings, BAND, 5000, 5000), "no line is left to go");
    let waits = rings.places.len();
    let needed = FxHashMap::<(), ()>::with_capacity_and_hasher(waits, Default::default());
    let room = rings.places.capacity();
    assert!(room <= needed.capacity(), "room for {room} places");
}
