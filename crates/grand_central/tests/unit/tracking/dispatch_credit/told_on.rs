//! Cases of the words a count hands on: an end that gives back what its
//! count took, a send of an earlier generation or born ended, the notes
//! a count takes over, and each word told on to a copy.

use super::*;

/// An end gives back what its send put in. A count that credits a send's
/// remainder took the remainder of a send whose worker held part of the
/// prompt, and that send's end takes the remainder out of the count's
/// read of the sends in flight, and no token more. No load limit reads such a
/// count: a load limit's count sets no floor. A later document's count may
/// copy its rows, ended sends and all.
#[cfg(feature = "in-process")]
#[test]
fn an_end_gives_back_the_remainder_its_count_took() {
    use crate::tracking::dispatch_credit::SentSettings;
    let settings = SentSettings {
        uncached_floor: Some(1),
        ..SentSettings::default()
    };
    let credit = DispatchCredit::new(settings);
    let row = row(7, 0);
    let rank = (row.id, row.dp_rank);
    let lease = |issued_micros| Lease {
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    // The first send's worker holds 60 of its 100 tokens, the second's
    // none: the count takes 40 and 100.
    credit.dispatched_holding(
        &lease(START),
        &target(&row),
        Side::Single,
        DELAY,
        || true,
        60,
    );
    credit.dispatched_holding(
        &lease(START + 1),
        &target(&row),
        Side::Single,
        DELAY,
        || true,
        0,
    );
    let pass = credit.pass(&clock(START + 500));
    let counts = pass.counts(&row);
    assert_eq!(
        (counts.requests, counts.tokens),
        (2, 140),
        "what the count took"
    );
    credit.send_ended(0, rank, &lease(START), Side::Single, 60);
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (1, 100),
        "less the remainder"
    );
    credit.send_ended(0, rank, &lease(START + 1), Side::Single, 0);
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (0, 0),
        "and no token more"
    );
}

/// A send of a lease issued ahead of the generation a count takes ends
/// from is born ended: its row keeps it among its ended sends in the
/// step that takes it, and its end takes nothing. A load limit reads nothing
/// of it, ahead of its end and behind it.
/// A lease of that generation or a later one counts, and its end takes
/// it out.
#[cfg(feature = "in-process")]
#[test]
fn a_send_of_an_earlier_generation_reads_as_nothing_from_its_dispatch_on() {
    use crate::tracking::dispatch_credit::SentSettings;
    let credit = DispatchCredit::new(SentSettings::default());
    let row = row(7, 0);
    let rank = (row.id, row.dp_rank);
    let lease = |generation| Lease {
        generation,
        issued_micros: START,
        tokens: 100,
        ..Lease::default()
    };
    credit.ends_from(2);
    let read = || {
        let pass = credit.pass(&clock(START + 500));
        let flying = pass.flying(&row);
        (flying.requests, flying.tokens)
    };
    for generation in [1, 2] {
        told(0, &credit, generation, START);
    }
    assert_eq!(read(), (1, 100), "the send of the count's own generation");
    credit.send_ended(0, rank, &lease(1), Side::Single, 0);
    assert_eq!(read(), (1, 100), "the earlier one's end takes nothing");
    credit.send_ended(0, rank, &lease(2), Side::Single, 0);
    assert_eq!(read(), (0, 0));
}

/// A send that is born ended is marked on the row its record found. A
/// worker that leaves and stands again behind it is counted on a row
/// of its own: the earlier send's part is on no row of that worker, and
/// a later send to it stands whole.
#[cfg(feature = "in-process")]
#[test]
fn a_send_born_ended_marks_the_row_that_holds_it_and_no_later_one() {
    use crate::tracking::dispatch_credit::SentSettings;
    let credit = DispatchCredit::new(SentSettings::default());
    let row = row(7, 0);
    let lease = |generation, issued_micros| Lease {
        generation,
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    credit.ends_from(2);
    let (early, later) = (lease(1, START), lease(2, START + 500));
    assert!(credit.ahead(&early), "issued ahead of the count's ends");
    credit.dispatched_from::<true>((0, 0), &early, &target(&row), Side::Single, DELAY, &|| true);
    // The worker leaves and stands again, and a later send lays its row
    // anew.
    credit.membership_at(&Membership::Removed(row.id), &|| START + 400);
    credit.dispatched(&later, &target(&row), Side::Single, DELAY, || true);
    let pass = credit.pass(&clock(START + 600));
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (1, 100),
        "the later send stands whole"
    );
}

/// A count that takes the standing count's map over takes its notes with
/// it. A worker that a membership change named ahead of the take-over
/// stands behind its note under the next count too: the end of a send
/// decided ahead of that change takes nothing of the row that stands for
/// the worker there.
#[cfg(feature = "in-process")]
#[test]
fn a_count_that_takes_a_map_over_takes_the_notes_with_it() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = DispatchCredit::new(SentSettings::default());
    let row = row(7, 0);
    let rank = (row.id, row.dp_rank);
    let lease = |issued_micros| Lease {
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    standing.dispatched(&lease(START), &target(&row), Side::Single, DELAY, || true);
    standing.membership_at(&Membership::Removed(row.id), &|| START + 400);
    let next = DispatchCredit::new(SentSettings::default());
    next.succeed(&standing);
    // The worker stands again under the next count, and the send decided
    // ahead of its leave ends there.
    let later = lease(START + 500);
    next.dispatched(&later, &target(&row), Side::Single, DELAY, || true);
    next.send_ended(0, rank, &lease(START), Side::Single, 0);
    let pass = next.pass(&clock(START + 600));
    let flying = pass.flying(&row);
    assert_eq!(
        (flying.requests, flying.tokens),
        (1, 100),
        "the send behind the leave stands"
    );
}

/// A count that took a copy of another and is told on takes each word
/// that an older engine tells that count: a send, the end of a send
/// the copy read, and a send to a rank first heard behind the copy. A
/// second copy, taken of the first, takes each by the same rule. The
/// engine that made the copies tells each count itself, and none of
/// its words is handed on. A copy asked for again lays nothing.
#[cfg(feature = "in-process")]
#[test]
fn a_copy_that_is_told_on_takes_the_words_an_older_engine_tells_its_count() {
    use crate::tracking::dispatch_credit::SentSettings;
    let delayed = SentSettings {
        report_delay_ms: Some(60_000),
        ..SentSettings::default()
    };
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copies = [(); 2].map(|()| Arc::new(DispatchCredit::new(delayed)));
    let rows = [row(7, 0), row(8, 0)];
    let lease = |issued_micros| Lease {
        generation: 1,
        issued_micros,
        tokens: 100,
        ..Lease::default()
    };
    let sent = |by: u64, count: &DispatchCredit, at: usize, issued: u64| {
        let (lease, target) = (lease(issued), target(&rows[at]));
        count.dispatched_from::<false>((by, 0), &lease, &target, Side::Single, DELAY, &|| true);
    };
    sent(1, &standing, 0, START);
    // The engine of the generation 2 takes two copies, the second of
    // the first, and asks for the first again.
    standing.copy_told(&copies[0], 2);
    copies[0].copy_told(&copies[1], 2);
    standing.copy_told(&copies[0], 2);
    let counts = [&standing, &copies[0], &copies[1]];
    let flying = |at: usize| {
        let read = |count: &Arc<DispatchCredit>| {
            let pass = count.pass(&clock(START + 500));
            pass.flying(&rows[at]).requests
        };
        counts.map(read)
    };
    assert_eq!(flying(0), [1, 1, 1], "each copy holds the send it read");
    // The engine of the generation 1 tells the standing count alone.
    sent(1, &standing, 0, START + 1);
    sent(1, &standing, 1, START + 2);
    assert_eq!(flying(0), [2, 2, 2], "a send told behind the copies");
    assert_eq!(flying(1), [1, 1, 1], "and one to a rank first heard there");
    let rank = (rows[0].id, 0);
    standing.send_ended(1, rank, &lease(START), Side::Single, 0);
    assert_eq!(flying(0), [1, 1, 1], "the end of a send the copies read");
    // The engine that made the copies tells each count itself.
    for count in counts {
        sent(2, count, 0, START + 3);
    }
    assert_eq!(flying(0), [2, 2, 2], "none of its sends is handed on");
    for count in counts {
        count.send_ended(2, rank, &lease(START + 1), Side::Single, 0);
    }
    assert_eq!(flying(0), [1, 1, 1], "and none of its ends");
}

/// A count of sends under no time limit, and one under a report delay
/// of `delay_ms` beside it: a load limit's count that takes a copy of the
/// first.
#[cfg(feature = "in-process")]
fn lined(delay_ms: u32) -> Arc<DispatchCredit> {
    use crate::tracking::dispatch_credit::SentSettings;
    Arc::new(DispatchCredit::new(SentSettings {
        report_delay_ms: Some(delay_ms),
        ..SentSettings::default()
    }))
}

/// The sends in flight that a load limit reads of `count` on the rank
/// `(7, 0)`.
#[cfg(feature = "in-process")]
fn in_flight(count: &DispatchCredit) -> u32 {
    count.pass(&clock(START + 500)).flying(&row(7, 0)).requests
}

/// A copy of a copy takes each word that an older engine tells the
/// first count where the copy between them fell. Three load limits read one
/// count, a push leaves them under three delays, and a later push
/// drops the second load limit. A count hands a word to every count that
/// descends from it itself, and none passes through a count between.
#[cfg(feature = "in-process")]
#[test]
fn a_copy_of_a_copy_takes_an_older_engines_words_where_the_copy_between_fell() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let (between, last) = (lined(60_000), lined(30_000));
    told(1, &standing, 1, START);
    standing.copy_told(&between, 2);
    between.copy_told(&last, 2);
    drop(between);
    assert_eq!(in_flight(&last), 1, "the last copy holds the send it read");
    told(1, &standing, 1, START + 1);
    assert_eq!(in_flight(&last), 2, "a send told behind the fall");
    let rank = (row(7, 0).id, 0);
    standing.send_ended(1, rank, &leased(1, START), Side::Single, 0);
    assert_eq!(in_flight(&last), 1, "and the end of a send it read");
}

/// A word handed on is reckoned by the cutoff of the count that takes
/// it. A copy's load limit is stated again: the copy reads its earlier sends
/// as ended and takes ends from that generation on. The end of an
/// earlier send, told to the standing count by an older engine, takes
/// nothing of the copy, and a late send under an earlier lease is born
/// ended there.
#[cfg(feature = "in-process")]
#[test]
fn a_word_handed_on_is_reckoned_by_the_cutoff_of_the_copy_that_takes_it() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    told(1, &standing, 1, START);
    standing.copy_told(&copy, 2);
    copy.ends_from(3);
    assert_eq!(in_flight(&copy), 0, "the earlier send reads as ended");
    told(3, &copy, 3, START + 1);
    assert_eq!(in_flight(&copy), 1, "a send of its own generation");
    let rank = (row(7, 0).id, 0);
    standing.send_ended(1, rank, &leased(1, START), Side::Single, 0);
    assert_eq!(in_flight(&copy), 1, "an earlier send's end takes nothing");
    told(1, &standing, 1, START + 2);
    assert_eq!(in_flight(&copy), 1, "and a late send under its lease");
}

/// The count told first reckons a word by its own cutoff for its own
/// row alone. A standing count's load limit is stated again: it reads its
/// earlier sends as ended, and the end of one takes nothing of it. A
/// copy made ahead of that still counts the send, and is handed its
/// end.
#[cfg(feature = "in-process")]
#[test]
fn an_end_that_the_standing_count_takes_nothing_of_is_handed_on_to_its_copy() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    told(1, &standing, 1, START);
    standing.copy_told(&copy, 2);
    standing.ends_from(3);
    assert_eq!(in_flight(&standing), 0, "it reads the send as ended");
    assert_eq!(in_flight(&copy), 1, "and the copy counts it still");
    let rank = (row(7, 0).id, 0);
    standing.send_ended(1, rank, &leased(1, START), Side::Single, 0);
    assert_eq!(in_flight(&copy), 0, "its end is handed on to the copy");
}

/// A send that no lease states is handed on as a lease's dispatch is:
/// a place beside an admission holds no lease, and its placement tells
/// each count its send.
#[cfg(feature = "in-process")]
#[test]
fn a_send_that_no_lease_states_is_handed_on_to_a_copy() {
    use crate::tracking::{
        dispatch_credit::SentSettings,
        rank_credit::{RankSend, SendSize},
    };
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    standing.copy_told(&copy, 2);
    let sent = |by: u64, count: &DispatchCredit, at_micros: u64| {
        let send = RankSend {
            rank: (row(7, 0).id, 0),
            at_micros,
            size: SendSize::stated(100),
            share: Default::default(),
        };
        count.sent_from(by, send, &|| true, false);
    };
    sent(1, &standing, START);
    assert_eq!(in_flight(&copy), 1, "an older engine's send is handed on");
    for count in [&standing, &copy] {
        sent(2, count, START + 1);
    }
    assert_eq!(in_flight(&copy), 2, "and the copy's own engine's is not");
}

/// A count that two pushes copy hands each word to the copies that
/// miss it, and to no other. The engine that made a copy tells it
/// itself, and so does each later one.
#[cfg(feature = "in-process")]
#[test]
fn a_count_that_two_pushes_copy_hands_each_word_to_the_copies_that_miss_it() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let (first, second) = (lined(60_000), lined(30_000));
    let read = || [&standing, &first, &second].map(|count| in_flight(count));
    told(1, &standing, 1, START);
    standing.copy_told(&first, 2);
    // The engine of the generation 2 holds the standing count and the
    // first copy, and that of the generation 4 holds all three.
    for count in [&standing, &first] {
        told(2, count, 2, START + 1);
    }
    standing.copy_told(&second, 4);
    assert_eq!(read(), [2, 2, 2], "each copy holds what it read");
    told(1, &standing, 1, START + 2);
    assert_eq!(read(), [3, 3, 3], "the oldest engine's send goes to both");
    for count in [&standing, &first] {
        told(2, count, 2, START + 3);
    }
    assert_eq!(read(), [4, 4, 4], "the first copy's engine's to the second");
    for count in [&standing, &first, &second] {
        told(4, count, 4, START + 4);
    }
    assert_eq!(read(), [5, 5, 5], "and the second copy's engine's to none");
}

/// A send that a document with no load limit tells reads the same in a copy
/// that takes it and in one that misses it. The first load limit is stated
/// over a count that the document before kept: the count takes ends
/// from that generation on, and a copy carries that with it. A call
/// that began under the document before tells its send by a road that
/// names no teller. The kept count counts it on, and its end takes
/// nothing: the bound of a word that races a push. The copy is handed
/// nothing, and a copy that is told the send reads it as born ended.
#[cfg(feature = "in-process")]
#[test]
fn a_send_that_a_document_with_no_line_tells_reads_as_ended_in_a_copy() {
    use crate::tracking::dispatch_credit::SentSettings;
    let standing = Arc::new(DispatchCredit::new(SentSettings::default()));
    let copy = lined(60_000);
    standing.ends_from(1);
    standing.copy_told(&copy, 2);
    let (lease, target) = (leased(0, START), target(&row(7, 0)));
    standing.dispatched(&lease, &target, Side::Single, DELAY, || true);
    assert_eq!(in_flight(&standing), 1, "the kept count counts it on");
    assert_eq!(in_flight(&copy), 0, "and the copy reads nothing of it");
    told(0, &copy, 0, START);
    assert_eq!(in_flight(&copy), 0, "as it does where it is told the send");
}

/// `copy_told` must publish `has_entries = true` when copying a non-empty
/// table so the spill gate reads both copied dispatches and later sends to
/// those existing ranks.
#[cfg(feature = "in-process")]
#[test]
fn copy_told_marks_has_entries_for_copied_and_subsequent_sends() {
    let standing = lined(60_000);
    let copy = lined(60_000);
    told(1, &standing, 1, START);
    assert!(standing.has_entries());
    assert!(!copy.has_entries());

    standing.copy_told(&copy, 2);
    assert!(
        copy.has_entries(),
        "copy_told must mark has_entries when copying existing ranks"
    );
    assert_eq!(in_flight(&copy), 1);

    // A subsequent send to the already-copied rank hits the fast path in
    // `entry()` without creating a new table, so `has_entries` must already be
    // set from `copy_told`.
    told(2, &copy, 2, START + 1);
    assert!(copy.has_entries());
    assert_eq!(in_flight(&copy), 2);
}
