//! An older leader's ticket at a new leader whose hold its new arrivals
//! filled before the ticket's gateway asked.

use super::*;

/// The cap holds no room for a ticket the new leader did not issue: where
/// its own new arrivals filled the hold first, a request that states an
/// older leader's number is refused as at the cap, though that number
/// would stand ahead of theirs, and nothing is filed under it.
#[test]
fn an_older_terms_ticket_is_refused_where_new_arrivals_filled_the_hold() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |seed, ticket| Asked {
        minted_under: term,
        ticket,
        ..asked(-100, seed)
    };
    for seed in 1..=3 {
        held(tickets.admit(&under(seed, None), spec.pool(), &spec, now));
    }

    let kept = older | 4;
    let refused = tickets.admit(&under(4, Some(kept)), spec.pool(), &spec, now);
    assert!(
        matches!(
            refused,
            Admitted::Full {
                band_alone: false,
                ..
            }
        ),
        "{refused:?}"
    );
    let file = tickets.file.lock();
    assert_eq!(file.tickets.len(), 3);
    assert!(!file.tickets.contains_key(&kept));
}
