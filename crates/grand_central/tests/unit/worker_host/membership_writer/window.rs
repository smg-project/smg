//! A found worker's context window at a door's write of its row. A
//! refresh keeps the row's, a registration that moves it starts another
//! life, an add tried again over a row of another window is refused, and
//! the demand facts weigh in the row's size at a registration and at a
//! refresh.

use std::slice;

use smg_worker::worker::ConnectionMode;

use super::*;

/// A card that states `window`, or none.
fn card(window: Option<u32>) -> ModelCard {
    match window {
        Some(window) => ModelCard::new("m").with_context_length(window),
        None => ModelCard::new("m"),
    }
}

/// A worker built at [`URL`] on the gRPC wire, under one label, whose
/// one card states `window`.
fn carded(tier: &str, window: Option<u32>) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .model(card(window))
        .label("tier", tier);
    Arc::new(built.build())
}

/// A worker at [`URL`] on the gRPC wire whose labels fill its row: four
/// of 3,900 bytes, and one of `last` bytes. Its one card states `window`,
/// or none.
fn filled(window: Option<u32>, last: usize) -> Arc<dyn Worker> {
    let mut built = <BasicWorkerBuilder>::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .model(card(window))
        .label("fill", "x".repeat(last));
    for at in 0..4 {
        built = built.label(format!("fill-{at}"), "x".repeat(3_900));
    }
    Arc::new(built.build())
}

/// What the row a door's reading states of `built` weighs.
fn weight(built: &Arc<dyn Worker>) -> usize {
    found::facts(built.as_ref(), None).weight(&Registrant::Control)
}

/// The bytes of the last label that bring the row of a worker with no
/// window ([`filled`]) to the row's bound.
fn to_the_bound() -> usize {
    let last = WorkerFacts::ROW_BYTES - weight(&filled(None, 0));
    assert_eq!(weight(&filled(None, last)), WorkerFacts::ROW_BYTES);
    last
}

/// The refusal of a row past its bound.
const PAST: MembershipWriteRefused = MembershipWriteRefused::Past(FactPastBound {
    fact: "row",
    why: "a row is at most 16384 bytes on the wire",
});

/// The five cases of this file at one door.
#[cfg(feature = "controller")]
pub(crate) fn check_window(open: Open) -> Result<(), &'static str> {
    check_refresh_keeps_the_window(open)?;
    check_moved_window_is_another_life(open)?;
    check_add_again_over_another_window(open)?;
    check_demand_facts_weigh_at_the_bound(open);
    check_refresh_weighs_at_the_bound(open)
}

#[test]
fn a_refresh_whose_card_moved_lands_its_labels_and_keeps_the_rows_window() {
    check_refresh_keeps_the_window(local_door).expect("the row and its refreshes");
}

/// A refresh moves no context window. A worker found on the gRPC wire
/// states its card's window at its registration. A refresh whose rebuilt
/// worker's card states another window, or none, writes nothing by that
/// alone. One that brings a label beside it lands the label, and the
/// row's window stands.
fn check_refresh_keeps_the_window(open: Open) -> Result<(), &'static str> {
    let (store, door) = open();
    let first = carded("gold", Some(2_048));
    let registered = door.found_built(&Registrant::Control, Precondition::Absent, &first, None);
    assert!(registered.is_ok(), "{registered:?}");
    let row = store.by_key(URL).ok_or("the registered row")?;
    assert_eq!(row.facts.demand_facts.window, 2_048);
    let seen = standing(&row);

    for window in [Some(4_096), Some(1_024), None] {
        let alone = door.refreshed(seen, &carded("gold", window), &first);
        assert_eq!(
            alone,
            Ok(MembershipWriteOutcome::Unmoved(row.id)),
            "a card of {window:?}"
        );
    }
    assert_eq!(store.by_key(URL).as_ref(), Some(&row));

    let wrote = door.refreshed(seen, &carded("silver", Some(4_096)), &first);
    assert_eq!(wrote, Ok(MembershipWriteOutcome::InPlace(row.id)));
    let moved = store.by_key(URL).ok_or("the refreshed row")?;
    let mut facts = row.facts.clone();
    facts.labels.insert("tier".to_owned(), "silver".to_owned());
    assert_eq!(
        moved,
        WorkerRow {
            facts,
            revision: row.revision + 1,
            ..row
        }
    );
    Ok(())
}

#[test]
fn a_registration_that_moves_the_window_starts_another_life() {
    check_moved_window_is_another_life(local_door).expect("the row and its registrations");
}

/// A registration whose card states another context window than the row
/// holds starts the URL's next life, and the worker takes a new id: under
/// an upsert and under a replacement by id, to a wider window and to a
/// narrower. The first window of a row that states none is such a move.
/// Under either verb equal cards write nothing, and a label alone is
/// written in place. An upsert whose card states none leaves the row's
/// window. A replacement by id whose card states none states none, which
/// is another life too.
fn check_moved_window_is_another_life(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{Another, InPlace, Registered, Unmoved};
    let (store, door) = open();
    let maker = Registrant::Control;
    let row = || store.by_key(URL).ok_or("the row under the URL");
    let window = |row: &WorkerRow| row.facts.demand_facts.window;
    // The worker of the first registration. A replacement names it as the
    // object it replaces: a door holds a write against no object, and
    // reads the verb.
    let first = carded("gold", None);
    let upsert = |tier: &str, window| {
        door.found_built(&maker, Precondition::Any, &carded(tier, window), None)
    };
    let replace = |tier: &str, window| {
        let seen = Precondition::AtRevision(standing(&row()?));
        let verb = Some(Over::Replaced(&first));
        Ok::<_, &'static str>(door.found_built(&maker, seen, &carded(tier, window), verb))
    };
    // The next life a write answers behind `old`: the row that stands,
    // under another id than `old`'s.
    let next = |wrote, old: &WorkerRow| {
        let new = row()?;
        let lives = Another {
            old: old.id,
            new: new.id,
        };
        assert_eq!(wrote, Ok(lives));
        assert_ne!(new.id, old.id);
        Ok::<_, &'static str>(new)
    };

    // A row that states no window, as a card that states none leaves it.
    let registered = door.found_built(&maker, Precondition::Absent, &first, None);
    let none = row()?;
    assert_eq!(registered, Ok(Registered(none.id)));
    assert_eq!(none.facts.demand_facts, DemandFacts::default());

    // Its card states a window: the row's first window is another life.
    let second = next(upsert("gold", Some(2_048)), &none)?;
    assert_eq!(window(&second), 2_048);

    // Equal cards, a label alone, and a card that states none.
    assert_eq!(upsert("gold", Some(2_048)), Ok(Unmoved(second.id)));
    assert_eq!(upsert("silver", Some(2_048)), Ok(InPlace(second.id)));
    assert_eq!(upsert("silver", None), Ok(Unmoved(second.id)));
    assert_eq!(window(&row()?), 2_048);

    // An upsert whose card's window moved: a wider one, then a narrower.
    let wider = next(upsert("silver", Some(4_096)), &second)?;
    assert_eq!(window(&wider), 4_096);
    let third = next(upsert("silver", Some(3_072)), &wider)?;
    assert_eq!(window(&third), 3_072);

    // A replacement by id: equal cards, a label alone, a wider window, a
    // narrower one, and a card that states none.
    assert_eq!(replace("silver", Some(3_072))?, Ok(Unmoved(third.id)));
    assert_eq!(replace("bronze", Some(3_072))?, Ok(InPlace(third.id)));
    let fourth = next(replace("bronze", Some(8_192))?, &third)?;
    assert_eq!(window(&fourth), 8_192);
    let fifth = next(replace("bronze", Some(1_024))?, &fourth)?;
    assert_eq!(window(&fifth), 1_024);
    let sixth = next(replace("bronze", None)?, &fifth)?;
    assert_eq!(sixth.facts.demand_facts, DemandFacts::default());
    Ok(())
}

#[test]
fn an_add_tried_again_over_a_row_of_another_window_is_refused() {
    check_add_again_over_another_window(local_door).expect("the ranks and their writes");
}

/// An add tried again reads a rank that stands as every write reads a
/// standing row: the worker's window over the row's. Where the row states
/// none, as a row written before this reading does, or another window
/// than the cards state now, the row's facts differ. The add is then
/// refused as standing at every try, with nothing written. An upsert lays
/// both ranks: the rank that stood starts another life, and the other is
/// registered. Where the row states the window the cards state, it is the
/// same add: the rank answers unmoved and the other is registered.
fn check_add_again_over_another_window(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{Another, Registered, Unmoved};
    let maker = Registrant::Control;
    let rank = |at: usize, window: Option<u32>| -> Arc<dyn Worker> {
        let built = <BasicWorkerBuilder>::new(URL)
            .connection_mode(ConnectionMode::Grpc)
            .model(card(window))
            .dp_config(at, 2);
        Arc::new(built.build())
    };
    // A door where rank 0 of two stands alone and its row states `stood`:
    // what an add that lost its lead behind its first row left.
    let cut = |stood: Option<u32>| {
        let (store, door) = open();
        let bare = rank(0, stood);
        let first = door.found(&maker, Precondition::Absent, bare.url(), &|standing| {
            found::facts(bare.as_ref(), standing)
        });
        let old = store.by_key(bare.url()).ok_or("rank 0's row")?;
        assert_eq!(first, Ok(Registered(old.id)));
        assert_eq!(old.facts.demand_facts.window, stood.unwrap_or(0));
        Ok::<_, &'static str>((store, door, old))
    };
    let both = |window: u32| [rank(0, Some(window)), rank(1, Some(window))];
    let add = |door: &dyn Rows, ranks: &[Arc<dyn Worker>]| {
        door.found_rows(&maker, Precondition::Absent, ranks, None)
    };

    // The row states none, or another window than the cards state now.
    for (stood, cards) in [(None, 2_048), (Some(2_048), 4_096)] {
        let (store, door, old) = cut(stood)?;
        let ranks = both(cards);
        let before = store.all_rows();
        assert_eq!(before.1, slice::from_ref(&old));
        for _ in 0..2 {
            assert_eq!(add(&*door, &ranks), Err(MembershipWriteRefused::Stands));
            assert_eq!(store.all_rows(), before);
        }

        let laid = door.found_rows(&maker, Precondition::Any, &ranks, None);
        let [zero, one] = &ranks;
        let new = store.by_key(zero.url()).ok_or("rank 0's next life")?;
        let other = store.by_key(one.url()).ok_or("rank 1's row")?;
        let lives = Another {
            old: old.id,
            new: new.id,
        };
        assert_eq!(laid, Ok(vec![lives, Registered(other.id)]));
        assert_ne!(new.id, old.id);
        let windows = [new, other].map(|row| row.facts.demand_facts.window);
        assert_eq!(windows, [cards, cards]);
    }

    // The row states the cards' window: the same add, which lays the rest.
    let (store, door, old) = cut(Some(2_048))?;
    let ranks = both(2_048);
    let wrote = add(&*door, &ranks);
    let [_, one] = &ranks;
    let other = store.by_key(one.url()).ok_or("rank 1's row")?;
    assert_eq!(wrote, Ok(vec![Unmoved(old.id), Registered(other.id)]));
    Ok(())
}

#[test]
fn a_context_window_weighs_in_a_row_at_its_bound() {
    check_demand_facts_weigh_at_the_bound(local_door);
}

/// A row whose demand facts state something weighs 22 bytes more than one
/// whose block states nothing ([`WorkerFacts::DEMAND_FACTS`]), and a row
/// may weigh [`WorkerFacts::ROW_BYTES`]. So a found worker whose row
/// states nothing else there is refused for the row's size where its card
/// states a window and the row has fewer than 22 bytes to spare without
/// one: at the bound, and 21 bytes under it. With 22 to spare it is
/// registered, and so is the worker whose card states none at the bound
/// itself. A registration's answer names the row that stands.
fn check_demand_facts_weigh_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    let last = to_the_bound();
    // What a door with no row answers the worker's registration, beside
    // the registration of the row that stands behind the answer.
    let asked = |built: &Arc<dyn Worker>| {
        let (store, door) = open();
        let wrote = door.found_built(&Registrant::Control, Precondition::Absent, built, None);
        (wrote, store.by_key(URL).map(|row| Registered(row.id)))
    };
    let registers = |built: &Arc<dyn Worker>| {
        let (wrote, stands) = asked(built);
        assert!(stands.is_some(), "{wrote:?}");
        assert_eq!(wrote.ok(), stands);
    };
    assert_eq!(asked(&filled(Some(2_048), last)), (Err(PAST), None));
    assert_eq!(asked(&filled(Some(2_048), last - 21)), (Err(PAST), None));
    registers(&filled(Some(2_048), last - 22));
    registers(&filled(None, last));
    // The 22 bytes are the charge the store names.
    let over = WorkerFacts::ROW_BYTES + WorkerFacts::DEMAND_FACTS;
    assert_eq!(weight(&filled(Some(2_048), last)), over);
}

#[test]
fn a_refresh_is_weighed_with_the_window_its_row_keeps() {
    check_refresh_weighs_at_the_bound(local_door).expect("the row at the bound");
}

/// A refresh weighs the row it states with the window the row keeps. Over
/// a found worker's row that states a window and weighs the bound, a
/// refresh whose label is one byte longer is refused for the row's size,
/// and the row stands as it was. A row that states no window has those 22
/// bytes to spare.
fn check_refresh_weighs_at_the_bound(open: Open) -> Result<(), &'static str> {
    let last = to_the_bound();
    let (store, door) = open();
    let first = filled(Some(2_048), last - 22);
    let wrote = door.found_built(&Registrant::Control, Precondition::Absent, &first, None);
    let row = store.by_key(URL).ok_or("the row at the bound")?;
    assert_eq!(wrote, Ok(MembershipWriteOutcome::Registered(row.id)));

    let longer = filled(Some(2_048), last - 21);
    let grown = door.refreshed(standing(&row), &longer, &first);
    assert_eq!(grown, Err(PAST));
    assert_eq!(store.by_key(URL), Some(row));
    // The row that stands weighs the bound.
    assert_eq!(weight(&first), WorkerFacts::ROW_BYTES);
    Ok(())
}
