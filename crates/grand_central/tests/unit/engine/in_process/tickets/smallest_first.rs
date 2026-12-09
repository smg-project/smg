//! The order `smallest-first` inside a band, in the file of tickets: under
//! a queue's entry that says the word, the smallest ticket of the order's
//! first band that fits takes its turn, and a tie goes to the earlier one.
//! A ticket's size is the number its load limits book it by. Once the
//! band's earliest ticket has waited half its queue's longest wait, the
//! band goes by arrival. The pass stays within the band.

use super::*;
use crate::engine::framework::admission::BandTerms;

/// Half the one-second wait. From this age no ticket of the band passes
/// one that waited it.
const AGE: Duration = Duration::from_millis(500);

/// The most tokens a part states and still fits the cases' rooms
/// ([`ordering`]).
const FITS: u32 = 8;

/// An entry for `bands` that reads the room whole and states `queue_order`.
/// Its longest wait is one second and it states no starvation threshold.
/// Its order reads [`AGE`] as half that wait.
fn entry(bands: (i32, i32), queue_order: QueueOrder) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        limit_percent: 100,
        queue_order,
    }
}

/// A document whose one room has no free place, takes a part of eight
/// tokens at the most ([`FITS`]) and holds 64 tickets. It lists an entry
/// for each range of `entries`, with the wait and order of [`entry`].
fn ordering(entries: &[((i32, i32), QueueOrder)]) -> Spec {
    let listed = entries.iter().map(|&(bands, order)| entry(bands, order));
    let pool = Pool {
        entries: BandEntries::of(listed),
        largest: Cell::new(FITS),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// The cases' document has one [`entry`] for band -100. It goes by
/// `smallest-first` until its earliest ticket has waited half a second.
fn smallest_first() -> Spec {
    ordering(&[((-100, -100), QueueOrder::SmallestFirst)])
}

/// A new arrival of `band` whose prompt states `tokens`, and whose part
/// states no tokens left to prefill.
fn of_size(band: i32, seed: u64, tokens: u32) -> Asked<'static> {
    let part = Part {
        tokens,
        uncached: 0,
    };
    Asked {
        part,
        ..asked(band, seed)
    }
}

/// A new arrival of `band` whose part is too large for the room.
fn large(band: i32, seed: u64) -> Asked<'static> {
    of_size(band, seed, 8 * FITS)
}

/// A number that the leader of a controller's second term minted.
const OLDER: u64 = (2 << LeaseId::MINTED_UNDER) | 9;

/// `arrival` as it asks the leader of a controller's third term, which
/// mints its numbers under that term.
fn under_a_term(arrival: Asked<'static>) -> Asked<'static> {
    Asked {
        minted_under: 3 << LeaseId::MINTED_UNDER,
        ..arrival
    }
}

/// Files `asked` as its host does ([`Tickets::admit`]): the ticket it was
/// issued. Under a document whose entries choose, the filing takes one
/// look at the new part.
fn filed(tickets: &Tickets, spec: &Spec, asked: &Asked<'_>, now: Instant) -> u64 {
    held(tickets.admit(asked, spec.pool(), spec, now))
}

/// The looks taken at the cases' room so far.
fn looks(spec: &Spec) -> u32 {
    spec.pool().looks.get()
}

/// Whether no ticket of the cases' model waits by size.
fn none_by_size(tickets: &Tickets) -> bool {
    let file = tickets.file.lock();
    let held = file.held.get(ADMISSION).expect("the admission's tickets");
    let order = held.orders.get(MODEL).expect("the model's order");
    order.by_size().is_none_or(|by_size| by_size.is_empty())
}

/// Where room opens that the band's first ticket does not fit, the
/// smallest ticket that fits takes its turn, and of two of that size the
/// earlier one. The turn books the ticket's part as any turn does.
#[test]
fn the_smallest_ticket_that_fits_goes_and_a_tie_goes_to_the_earliest() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let six = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let two = filed(&tickets, &spec, &of_size(-100, 3, 2), now);
    let later = filed(&tickets, &spec, &of_size(-100, 4, 2), now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, later), None, "the tie went to the earlier");
    assert_eq!(stands(&tickets, six), None, "a larger one waits on");
    assert_eq!(stands(&tickets, first), None, "the first one does not fit");
    assert_eq!(spec.pool().booked.get(), 1, "the turn books its part");
    assert!(spec.pool().waits.get(), "tickets wait still");

    let again = Asked {
        ticket: Some(two),
        ..of_size(-100, two, 2)
    };
    let part = again.part;
    let passed = tickets.admit(&again, spec.pool(), &spec, now);
    let booked = Some((part, 1));
    assert_eq!(passed, Admitted::Passed { booked });
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::ZERO)]
    );
}

/// The band's earliest ticket takes no turn ahead of a smaller one because
/// it fits: the room that opens is the smallest candidate's.
#[test]
fn the_earliest_ticket_that_fits_waits_behind_a_smaller_one() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let six = filed(&tickets, &spec, &of_size(-100, 1, 6), now);
    let two = filed(&tickets, &spec, &of_size(-100, 2, 2), now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smaller one");
    assert_eq!(stands(&tickets, six), None, "the earliest waits on");

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, six),
        Some(Wait::Now),
        "nothing smaller waits"
    );
}

/// A pass gives each ticket that fits its turn, from the smallest up,
/// while room lasts.
#[test]
fn a_pass_gives_turns_from_the_smallest_up_while_room_lasts() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let six = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let two = filed(&tickets, &spec, &of_size(-100, 3, 2), now);
    let four = filed(&tickets, &spec, &of_size(-100, 4, 4), now);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now));
    assert_eq!(stands(&tickets, four), Some(Wait::Now));
    assert_eq!(stands(&tickets, six), None, "the room went twice");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().booked.get(), 2);
}

/// An order of one ticket runs no pass by size: there is nothing to choose
/// among. Its ticket goes by arrival, as the pass would give it. No look
/// is taken, and the ticket leaves the order by size with its turn.
#[test]
fn an_order_of_one_ticket_goes_by_arrival_and_leaves_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lone = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    assert!(!none_by_size(&tickets), "it waits by size");

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now), "by arrival");
    assert_eq!(looks(&spec), 0, "nothing to choose among");
    assert!(none_by_size(&tickets), "it left the order by size");
}

/// A ticket's size is its tokens left to prefill where its part states
/// them, and else its prompt's tokens: the number its load limits book it
/// by. So a long prompt with little left goes ahead of a shorter one.
#[test]
fn a_tickets_size_is_its_tokens_left_to_prefill_where_its_part_states_them() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let left = |seed, tokens, uncached| Asked {
        part: Part { tokens, uncached },
        ..asked(-100, seed)
    };
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let whole = filed(&tickets, &spec, &of_size(-100, 2, 3), now);
    let long = filed(&tickets, &spec, &left(3, 8, 2), now);
    let short = filed(&tickets, &spec, &left(4, 4, 3), now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, long), Some(Wait::Now), "two left");
    assert_eq!(stands(&tickets, whole), None);
    assert_eq!(stands(&tickets, short), None);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, whole),
        Some(Wait::Now),
        "three, and earlier"
    );
    assert_eq!(stands(&tickets, short), None, "three left, and later");
    assert_eq!(stands(&tickets, first), None);
}

/// A pass reads the band's 32 smallest tickets and no more: one look a
/// ticket, where no two of them state one part.
#[test]
fn a_pass_reads_the_32_smallest_tickets_of_the_band_and_no_more() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    for seed in 1..=40_u32 {
        let unlike = of_size(-100, seed.into(), 8 * FITS + seed);
        filed(&tickets, &spec, &unlike, now);
    }
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(looks(&spec) - looked, 32, "one look a ticket");
    assert_eq!(spec.pool().booked.get(), 0, "none of them fits");
}

/// A ticket that states the part of the one the pass last found too large
/// gets no look: the same part gets the same answer. So a band of like
/// tickets costs one look where none of them fits, in the pass and where
/// it is read again.
#[test]
fn a_ticket_that_states_a_part_found_too_large_gets_no_look() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let small = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    let alike: Vec<u64> = (2..=6)
        .map(|seed| filed(&tickets, &spec, &large(-100, seed), now))
        .collect();
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    for id in alike {
        assert_eq!(stands(&tickets, id), None, "it does not fit");
    }
    // The small one, and the first of the five: the four behind it state
    // its part. The read held six tickets, so no second read follows.
    assert_eq!(looks(&spec) - looked, 2);
}

/// Only the same part is passed over. A ticket that states another part is
/// looked at behind one found too large, whatever the two state: here the
/// smaller one by its tokens left to prefill has the prompt that does not
/// fit.
#[test]
fn a_ticket_of_another_part_is_looked_at_behind_one_found_too_large() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let left = |seed, tokens, uncached| Asked {
        part: Part { tokens, uncached },
        ..asked(-100, seed)
    };
    let long = filed(&tickets, &spec, &left(1, 8 * FITS, 1), now);
    let short = filed(&tickets, &spec, &left(2, 4, 3), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, long), None, "its prompt does not fit");
    assert_eq!(stands(&tickets, short), Some(Wait::Now), "it fits");
    assert_eq!(looks(&spec) - looked, 2, "one look each");
}

/// A pass is read again while a ticket took its turn: the band's 32
/// smallest are read, and where one of them went, the 32 smallest that then
/// wait, until a read gives no turn or holds fewer than 32. So a ticket
/// that fits behind the band's first 32 goes in the same turn, where
/// tickets ahead of it went.
#[test]
fn a_pass_is_read_again_while_a_ticket_took_its_turn() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small: Vec<u64> = (2..=35)
        .map(|seed| filed(&tickets, &spec, &of_size(-100, seed, 2), now))
        .collect();
    let looked = looks(&spec);

    spec.pool().free.set(34);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    for id in small {
        assert_eq!(stands(&tickets, id), Some(Wait::Now), "it fits");
    }
    assert_eq!(stands(&tickets, first), None, "it does not fit");
    // 32 looks, then the two behind them and the large one. That second
    // read held three tickets, every one that waited: no third read
    // follows.
    assert_eq!(looks(&spec) - looked, 35);
}

/// A read behind a turn looks at the tickets that came into reach alone.
/// The tickets that stayed got their answers in the pass: here 31 of
/// unlike parts, none of which fits, behind the one that took its turn.
/// So the pass takes 32 looks, and one more for the ticket that came into
/// reach.
#[test]
fn a_read_behind_a_turn_looks_at_the_tickets_that_came_into_reach_alone() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let small = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    for seed in 2..=33_u32 {
        let unlike = of_size(-100, seed.into(), 8 * FITS + seed);
        filed(&tickets, &spec, &unlike, now);
    }
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(spec.pool().booked.get(), 1, "no other one fits");
    assert_eq!(looks(&spec) - looked, 33, "32, and the one that came");
}

/// Beyond its 32 smallest tickets the band's earliest one is tried by
/// arrival, as a band's first ticket is under every order. The 32 smallest
/// state one token left to prefill each, behind prompts that the room does
/// not take, so the pass gives no turn. The earliest ticket is larger by
/// its size and stands outside those 32: its prompt fits, and it goes.
#[test]
fn beyond_its_32_smallest_the_bands_earliest_ticket_is_tried() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let earliest = filed(&tickets, &spec, &of_size(-100, 1, FITS), now);
    let smaller: Vec<u64> = (2..=33)
        .map(|seed| {
            let part = Part {
                tokens: 8 * FITS,
                uncached: 1,
            };
            let arrival = Asked {
                part,
                ..asked(-100, seed)
            };
            filed(&tickets, &spec, &arrival, now)
        })
        .collect();
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(looks(&spec) - looked, 1, "the 32 smallest state one part");
    assert_eq!(stands(&tickets, earliest), Some(Wait::Now), "by arrival");
    for id in smaller {
        assert_eq!(stands(&tickets, id), None, "its prompt does not fit");
    }
    assert_eq!(spec.pool().booked.get(), 1, "the earliest one's part");
}

/// At half its longest wait the band's earliest ticket goes by arrival.
/// It does not fit, so both tickets wait and no pass by size runs.
/// A millisecond earlier the smaller ticket passes it.
#[test]
fn nobody_passes_a_ticket_that_waited_half_its_wait() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "half the wait");
    assert_eq!(stands(&tickets, first), None, "and it does not fit");
    assert_eq!(looks(&spec), looked, "no look is taken behind it");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(
        stands(&tickets, small),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// Bands stay strict: where no ticket of the order's first band fits, no
/// ticket of a lower band goes, however small.
#[test]
fn no_lower_band_goes_where_no_ticket_of_the_first_band_fits() {
    let both = [
        ((-50, -50), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&both);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = filed(&tickets, &spec, &large(-50, 1), now);
    let lower = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lower), None, "the higher band waits");
    assert_eq!(stands(&tickets, higher), None);
    assert_eq!(looks(&spec) - looked, 1, "the first band's one ticket");
}

/// Behind a band's turn by arrival the next band goes by its own order.
/// The higher band's one ticket loses the room that its look saw, so its
/// pass gives it no turn, and it goes by arrival. The lower band's pass
/// follows: its smallest ticket goes ahead of the two that came first.
#[test]
fn behind_a_turn_by_arrival_the_next_band_goes_by_size() {
    let both = [
        ((-50, -50), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&both);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = filed(&tickets, &spec, &of_size(-50, 1, 2), now);
    let first = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let second = filed(&tickets, &spec, &of_size(-100, 3, 6), now);
    let small = filed(&tickets, &spec, &of_size(-100, 4, 2), now);

    spec.pool().free.set(3);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, higher), Some(Wait::Now), "by arrival");
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "the next one");
    assert_eq!(stands(&tickets, second), None, "no room is left for it");
}

/// The order's own turns do not follow the turns of an order that gives
/// every turn. The higher band's one ticket loses its room twice: in its
/// pass, and by its arrival behind the pass. Room stands open behind
/// that, as where a request ended in between. No ticket takes a turn at
/// this wake: the order's own turns would book the higher ticket, and go
/// on into the lower band by arrival, its two earlier tickets ahead of
/// the smallest one. The next wake gives the turns by each band's order.
#[test]
fn a_booking_lost_behind_a_pass_is_not_tried_again_by_arrival() {
    let both = [
        ((-50, -50), QueueOrder::SmallestFirst),
        ((-100, -100), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&both);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = filed(&tickets, &spec, &of_size(-50, 1, 2), now);
    let first = filed(&tickets, &spec, &of_size(-100, 2, 6), now);
    let second = filed(&tickets, &spec, &of_size(-100, 3, 6), now);
    let small = filed(&tickets, &spec, &of_size(-100, 4, 2), now);
    let waiting = [higher, first, second, small];
    let turned = || waiting.map(|id| stands(&tickets, id) == Some(Wait::Now));

    spec.pool().loses.set(2);
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turned(), [false; 4], "no turn by arrival behind it");
    assert_eq!(spec.pool().booked.get(), 0);

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turned(), [true, true, false, true], "each band by size");
    assert_eq!(spec.pool().booked.get(), 3);
}

/// Nobody passes a ticket that waited half its wait and stands behind a
/// younger one. An older leader's number is filed ahead of the tickets
/// that this leader minted, and its wait in this file starts at that
/// filing: so it stands first, and the ticket behind it waited longer. It
/// is not filed by size, and while it stands first no pass by size runs.
/// Once it went, the band goes by size again.
#[test]
fn nobody_passes_a_ticket_that_waited_half_its_wait_behind_an_older_leaders_number() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let half = AGE / 2;
    let second = filed(&tickets, &spec, &under_a_term(large(-100, 1)), now);
    let came_back = Asked {
        ticket: Some(OLDER),
        ..under_a_term(large(-100, 2))
    };
    let first = filed(&tickets, &spec, &came_back, now + half);
    assert_eq!(first, OLDER, "it keeps its number, ahead of the other");
    let small = under_a_term(of_size(-100, 3, 2));
    let small = filed(&tickets, &spec, &small, now + half);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    for id in [first, second, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes the second");
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");

    spec.pool().free.set(0);
    tickets.give_up(first, &spec, now + half);
    spec.pool().free.set(1);
    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "by size again");
    assert_eq!(stands(&tickets, second), None, "it does not fit");
}

/// A ticket that is not filed by size holds the pass by size back while
/// it stands first, and goes by its arrival. Behind its turn the band
/// goes by size again, in the same turn: with room for two, the smaller
/// of the two tickets behind it takes the place that is left. By arrival
/// the larger one went, which came earlier.
#[test]
fn the_band_goes_by_size_again_behind_a_ticket_that_is_not_filed_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let six = filed(&tickets, &spec, &under_a_term(of_size(-100, 1, 6)), now);
    let came_back = Asked {
        ticket: Some(OLDER),
        ..under_a_term(of_size(-100, 2, 4))
    };
    let first = filed(&tickets, &spec, &came_back, now);
    assert_eq!(first, OLDER, "it keeps its number, ahead of the other");
    let two = filed(&tickets, &spec, &under_a_term(of_size(-100, 3, 2)), now);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "by its arrival");
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, six), None, "the room is full");
}

/// A turn of the pass that takes the band's earliest ticket may leave one
/// first that is not filed by size. The pass ends there, and that ticket
/// goes by its arrival ahead of the pass's next turn: while such a ticket
/// is the band's earliest, no pass by size runs. Here it was filed while
/// its band's entry said another order, between two tickets filed by
/// size, and room opens for two. The smallest ticket is the band's
/// earliest and goes first. The one behind it goes by arrival then, ahead
/// of the third, which is smaller.
#[test]
fn a_turn_of_the_pass_that_leaves_a_ticket_not_filed_by_size_first_ends_it() {
    let (spec, plain) = (smallest_first(), ordering(&[]));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let two = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    let four = filed(&tickets, &plain, &of_size(-100, 2, 4), now);
    let three = filed(&tickets, &spec, &of_size(-100, 3, 3), now);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, four), Some(Wait::Now), "by its arrival");
    assert_eq!(stands(&tickets, three), None, "the room is full");
}

/// A filing's pass by size may end at a ticket not filed by size that its
/// own turn left first. The filing then goes on as a turn does: that
/// ticket goes by its arrival, and the band goes by size again behind it.
/// A ticket filed by size waits ahead of one that is not, and room for
/// three stands open where a third request files: all three go under that
/// filing.
#[test]
fn a_filings_pass_that_ends_at_a_ticket_not_filed_by_size_goes_on_as_a_turn_does() {
    let (spec, plain) = (smallest_first(), ordering(&[]));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let two = filed(&tickets, &spec, &of_size(-100, 1, 2), now);
    let four = filed(&tickets, &plain, &of_size(-100, 2, 4), now);

    spec.pool().free.set(3);
    let three = filed(&tickets, &spec, &of_size(-100, 3, 3), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, four), Some(Wait::Now), "by its arrival");
    assert_eq!(stands(&tickets, three), Some(Wait::Now), "by size again");
}

/// An older leader's number that comes back with no ticket of its band
/// behind it is filed by size as any other ticket: none behind it waited
/// longer, so the band goes by size.
#[test]
fn an_older_leaders_number_with_no_ticket_behind_it_is_filed_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let came_back = Asked {
        ticket: Some(OLDER),
        ..under_a_term(large(-100, 1))
    };
    let first = filed(&tickets, &spec, &came_back, now);
    let small = under_a_term(of_size(-100, 2, 2));
    let small = filed(&tickets, &spec, &small, now);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, first), None, "it does not fit");
}

/// The count of a controller's term wraps behind its 2^32 numbers: a
/// number that the same leader mints past the wrap stands ahead of the
/// tickets it minted before. Such a number is not filed by size, and no
/// ticket behind it that has one of its band behind it is: the band goes
/// by arrival, and nobody passes the ticket that waited half its wait by
/// its size.
#[test]
fn nobody_passes_a_ticket_that_waited_half_its_wait_behind_a_wrapped_number() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let half = AGE / 2;
    // The next number that the file mints is its term's last.
    tickets.file.lock().issued = (1 << LeaseId::MINTED_UNDER) - 2;
    let last = filed(&tickets, &spec, &under_a_term(large(-100, 1)), now);
    let first = under_a_term(large(-100, 2));
    let first = filed(&tickets, &spec, &first, now + half);
    assert!(first < last, "the count wrapped: it stands ahead");
    let small = under_a_term(of_size(-100, 3, 2));
    let small = filed(&tickets, &spec, &small, now + half);
    assert!(small < last, "it stands ahead of it too");
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    for id in [first, last, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes the last");
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");
}

/// A ticket that leaves is taken out of the order by size too: 32 smaller
/// tickets that were given up fill no pass's reach, and the smallest that
/// waits still goes.
#[test]
fn a_ticket_that_leaves_is_read_by_no_later_pass() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let gone: Vec<u64> = (2..=33)
        .map(|seed| filed(&tickets, &spec, &of_size(-100, seed, 1), now))
        .collect();
    let two = filed(&tickets, &spec, &of_size(-100, 34, 2), now);
    for id in gone {
        tickets.give_up(id, &spec, now);
    }

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "it waits still");
    assert_eq!(stands(&tickets, first), None, "it does not fit");
}

/// The file's close takes every ticket out of the order by size too, as it
/// leaves the order of arrival.
#[test]
fn the_close_takes_every_ticket_out_of_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    filed(&tickets, &spec, &large(-100, 1), now);
    filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    assert!(!none_by_size(&tickets), "two wait by size");

    assert_eq!(tickets.close(&spec, now), Some(2));
    assert!(none_by_size(&tickets), "none waits behind the close");
}

/// Over a pool whose lists stand empty every ticket's turn comes with
/// nothing booked, and each one leaves the order by size too.
#[test]
fn an_unstaffed_pools_turns_take_every_ticket_out_of_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);

    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, small), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 0, "nothing is booked");
    assert!(none_by_size(&tickets), "both left the order by size");
}

/// Between two lists of its host one ticket's turn comes with nothing
/// booked: the order's first one, by arrival. It leaves the order by size
/// too, and the others wait there.
#[test]
fn an_unlisted_pools_one_turn_takes_its_ticket_out_of_the_order_by_size() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "by arrival");
    assert_eq!(stands(&tickets, small), None, "one turn a pass");
    assert!(!none_by_size(&tickets), "the small one waits by size");

    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now));
    assert!(none_by_size(&tickets), "both left the order by size");
}

/// A ticket whose record the file holds no more leaves the order by size
/// by its number, as it leaves the order of arrival.
#[test]
fn a_ticket_with_no_record_leaves_the_order_by_size_by_its_number() {
    let mut order = Order::default();
    for (id, tokens) in [(1, 6), (2, 2)] {
        let arrival = of_size(-100, id, tokens);
        let key = (Reverse(-100), id);
        order.join(key, &arrival);
        order.sized(key, arrival.part);
    }

    order.leave_first(None);
    let waits = |order: &Order| order.by_size().is_some_and(|by_size| !by_size.is_empty());
    assert!(waits(&order), "the second one waits by size");
    order.leave_first(None);
    assert!(!waits(&order), "both left by their numbers");
}

/// An arrival that finds a ticket of its band waiting takes a ticket, and
/// the pass behind its filing reads it by its size: where it is the
/// smallest that fits, its turn comes at once.
#[test]
fn an_arrival_is_chosen_by_its_size_behind_its_filing() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let six = filed(&tickets, &spec, &of_size(-100, 2, 6), now);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, six), Some(Wait::Now));

    let small = filed(&tickets, &spec, &of_size(-100, 3, 2), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "the first one waits on");
    assert_eq!(spec.pool().booked.get(), 2);
}

/// A look whose room went to another request books nothing, and the pass
/// goes on with the next smallest ticket.
#[test]
fn a_look_whose_room_went_books_nothing_and_the_pass_goes_on() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let two = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let four = filed(&tickets, &spec, &of_size(-100, 3, 4), now);

    spec.pool().free.set(1);
    spec.pool().loses.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), None, "its booking found no room");
    assert_eq!(stands(&tickets, four), Some(Wait::Now), "the next one");
    assert_eq!(stands(&tickets, first), None);
}

/// An entry that states another order keeps none of its tickets by size:
/// under `fifo` no look is taken, whatever another entry says of its own
/// bands.
#[test]
fn a_band_of_another_order_is_not_read_by_size() {
    let mixed = [
        ((-100, -100), QueueOrder::Fifo),
        ((-50, -50), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&mixed);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = filed(&tickets, &spec, &large(-100, 1), now);
    let small = filed(&tickets, &spec, &of_size(-100, 2, 2), now);
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "it waits behind the first");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(looks(&spec), looked, "`fifo` takes no look at a turn");
}

/// A band that says `tenant-fair` stands beside one that says
/// `smallest-first`: a filing reads its own band's entry. The tenants'
/// ticket joins a line and is filed by no size. The other band's tickets
/// are filed by size, and its smallest one that fits goes ahead of its
/// earliest.
#[test]
fn a_band_by_tenant_stands_beside_a_band_by_size() {
    let mixed = [
        ((-100, -100), QueueOrder::TenantFair),
        ((-50, -50), QueueOrder::SmallestFirst),
    ];
    let spec = ordering(&mixed);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lined = filed(&tickets, &spec, &large(-100, 1), now);
    assert!(none_by_size(&tickets), "the tenants' band files by no size");
    let first = filed(&tickets, &spec, &large(-50, 2), now);
    let small = filed(&tickets, &spec, &of_size(-50, 3, 2), now);
    {
        let file = tickets.file.lock();
        let held = file.held.get(ADMISSION).expect("the admission's tickets");
        let order = held.orders.get(MODEL).expect("the model's order");
        let by_size = order.by_size().map(|by_size| by_size.len());
        assert_eq!(by_size, Some(2), "the band by size alone");
        assert!(order.tenants.is_some(), "the tenants' ticket joined a line");
    }

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "its prompt does not fit");
    assert_eq!(stands(&tickets, lined), None, "the lower band waits");
}

/// A later document that says the word orders the tickets on file by size
/// too, and puts none out: a ticket filed under `fifo` is read by its size
/// from there.
#[test]
fn a_pushed_spec_that_says_the_word_orders_the_tickets_on_file() {
    let fifo = ordering(&[((-100, -100), QueueOrder::Fifo)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), fifo.pool(), &fifo, now));
    let six = held(tickets.admit(&of_size(-100, 2, 6), fifo.pool(), &fifo, now));
    let two = held(tickets.admit(&of_size(-100, 3, 2), fifo.pool(), &fifo, now));

    let spec = smallest_first().later();
    tickets.applied(&spec, now);
    for id in [first, six, two] {
        assert_eq!(stands(&tickets, id), None, "it keeps its place");
    }

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, two), Some(Wait::Now), "the smallest");
    assert_eq!(stands(&tickets, six), None);
    assert_eq!(stands(&tickets, first), None);
}

/// A later document that says the word files no ticket by size that stands
/// ahead of one that waited longer: the band's earliest ticket answers for
/// every age behind it. Here the first ticket was issued behind the second
/// one: by half the age, as an older leader's number is, and by half a
/// millisecond, as two requests that file at once are. So no pass by size
/// runs while it stands first, and nobody passes the second one, which
/// waited half its wait.
#[test]
fn a_pushed_spec_files_no_ticket_by_size_ahead_of_one_that_waited_longer() {
    for behind in [AGE / 2, Duration::from_micros(500)] {
        let fifo = ordering(&[((-100, -100), QueueOrder::Fifo)]);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let first = large(-100, 1);
        let first = held(tickets.admit(&first, fifo.pool(), &fifo, now + behind));
        let second = held(tickets.admit(&large(-100, 2), fifo.pool(), &fifo, now));
        let small = of_size(-100, 3, 2);
        let small = held(tickets.admit(&small, fifo.pool(), &fifo, now + behind));

        let spec = smallest_first().later();
        tickets.applied(&spec, now + behind);
        let looked = looks(&spec);

        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        for id in [first, second, small] {
            assert_eq!(stands(&tickets, id), None, "nobody passes the second");
        }
        assert_eq!(looks(&spec), looked, "no pass by size runs");
    }
}

/// Two requests that file at once read their clocks ahead of the file's
/// lock, so the later number may bear the earlier instant. A ticket filed
/// under the word counts its wait from no earlier than the issue of the
/// ticket just ahead of it in its band. So number and issue agree along
/// the band, and the earliest ticket's age answers for every age behind
/// it: the second ticket is passed no more when the first one is, and no
/// sooner.
#[test]
fn a_filing_counts_its_wait_from_no_earlier_than_the_ticket_ahead() {
    let spec = smallest_first();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let later = Duration::from_millis(2);
    let first = filed(&tickets, &spec, &large(-100, 1), now + later);
    let second = filed(&tickets, &spec, &large(-100, 2), now);
    let small = filed(&tickets, &spec, &of_size(-100, 3, 2), now + later);
    let issued = |id| {
        let file = tickets.file.lock();
        file.tickets.get(&id).map(|ticket| ticket.issued)
    };
    assert_eq!(issued(first), Some(now + later));
    assert_eq!(issued(second), issued(first), "raised to the one ahead");
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + later + AGE);
    for id in [first, second, small] {
        assert_eq!(stands(&tickets, id), None, "both waited half their wait");
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, small),
        Some(Wait::Now),
        "under half the wait"
    );
}

/// A request that a later document lends files ahead of that document's
/// push, under its own entries. Here they say `fifo`, so no filing by size
/// raises its ticket's issue: its filing does, to the issue of the ticket
/// just ahead of it, where the order keeps tickets by size. So number and
/// issue agree along the band here too: the second ticket is passed no
/// more when the first one is, and no sooner, as a ticket filed under the
/// word is. Its longest wait still counts from its own filing.
#[test]
fn a_later_documents_filing_counts_its_wait_from_no_earlier_than_the_ticket_ahead() {
    let spec = smallest_first();
    let fifo = ordering(&[((-100, -100), QueueOrder::Fifo)]).later();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let later = Duration::from_millis(2);
    let first = filed(&tickets, &spec, &large(-100, 1), now + later);
    let second = filed(&tickets, &fifo, &large(-100, 2), now);
    let small = filed(&tickets, &spec, &of_size(-100, 3, 2), now + later);
    let read = |id| {
        let file = tickets.file.lock();
        let ticket = file.tickets.get(&id).expect("the ticket waits");
        (ticket.issued, ticket.waiter.deadline)
    };
    assert_eq!(read(second).0, read(first).0, "raised to the one ahead");
    assert_eq!(read(second).1 + later, read(first).1, "its own deadline");
    let looked = looks(&spec);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + later + AGE);
    for id in [first, second, small] {
        assert_eq!(stands(&tickets, id), None, "both waited half their wait");
    }
    assert_eq!(looks(&spec), looked, "no pass by size runs");
}

/// A request that a later document lends files into a band none of whose
/// tickets waits by size, while another band of its order keeps tickets by
/// size. Its ticket bears its own clock: the raise is the band's own. Only
/// a band whose pass asks its earliest ticket for the ages behind it
/// raises a filing's issue.
#[test]
fn a_later_documents_filing_keeps_its_own_clock_in_a_band_with_no_ticket_by_size() {
    let mixed = [
        ((-100, -100), QueueOrder::Fifo),
        ((-50, -50), QueueOrder::SmallestFirst),
    ];
    let (spec, pushed) = (ordering(&mixed), ordering(&mixed).later());
    let (tickets, now) = (Tickets::default(), Instant::now());
    let later = Duration::from_millis(2);
    filed(&tickets, &spec, &large(-50, 1), now + later);
    filed(&tickets, &spec, &large(-100, 2), now + later);
    let second = filed(&tickets, &pushed, &large(-100, 3), now);
    assert!(!none_by_size(&tickets), "the other band keeps its ticket");

    let file = tickets.file.lock();
    let issued = file.tickets.get(&second).map(|ticket| ticket.issued);
    assert_eq!(issued, Some(now), "no pass asks its band's earliest ticket");
}
