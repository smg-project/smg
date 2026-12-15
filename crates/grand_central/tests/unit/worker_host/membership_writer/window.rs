//! A model refresh keeps the row's context window. Demand facts count toward the row size limit.

use std::slice;

use smg_worker::worker::ConnectionMode;

use super::*;

fn card(window: Option<u32>) -> ModelCard {
    match window {
        Some(window) => ModelCard::new("m").with_context_length(window),
        None => ModelCard::new("m"),
    }
}

fn carded(tier: &str, window: Option<u32>) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .model(card(window))
        .label("tier", tier);
    Arc::new(built.build())
}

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

pub(super) fn weight(built: &Arc<dyn Worker>) -> usize {
    found::facts(built.as_ref(), None).weight(&Registrant::Control)
}

/// Bytes of label padding needed to reach the row limit without a window.
fn to_the_bound() -> usize {
    let last = WorkerFacts::ROW_BYTES - weight(&filled(None, 0));
    assert_eq!(weight(&filled(None, last)), WorkerFacts::ROW_BYTES);
    last
}

pub(super) const PAST: MembershipWriteRefused = MembershipWriteRefused::Past(FactPastBound {
    fact: "row",
    why: "a row is at most 16384 bytes on the wire",
});

#[cfg(feature = "controller")]
pub(crate) fn check_window(open: Open) -> Result<(), &'static str> {
    check_moved_window_keeps_the_id(open)?;
    check_add_again_over_another_window(open)?;
    check_demand_facts_weigh_at_the_bound(open);
    Ok(())
}

#[test]
fn a_registration_that_moves_the_window_keeps_the_workers_id() {
    check_moved_window_keeps_the_id(local_door).expect("the row and its registrations");
}

/// If the card omits the window, upsert keeps it and replacement by id clears it.
fn check_moved_window_keeps_the_id(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    let window = |row: &WorkerRow| row.facts.demand_facts.window;
    // The door reads the replacement verb without comparing `first` with the current object.
    let first = carded("gold", None);
    let upsert = |tier: &str, window| {
        door.found_built(&maker, Precondition::Any, &carded(tier, window), None)
    };
    let replace = |tier: &str, window| {
        let seen = Precondition::AtRevision(standing(&row()?));
        let verb = Some(Over::Replaced(&first));
        Ok::<_, &'static str>(door.found_built(&maker, seen, &carded(tier, window), verb))
    };
    let kept = |wrote, old: &WorkerRow| {
        let new = row()?;
        assert_eq!(wrote, Ok(InPlace(old.id)));
        assert_eq!(
            (new.id, new.facts.incarnation, new.status, new.revision),
            (old.id, old.facts.incarnation, old.status, old.revision + 1)
        );
        Ok::<_, &'static str>(new)
    };

    let registered = door.found_built(&maker, Precondition::Absent, &first, None);
    let none = row()?;
    assert_eq!(registered, Ok(Registered(none.id)));
    assert_eq!(none.facts.demand_facts, DemandFacts::default());
    let id = none.id;

    let second = kept(upsert("gold", Some(2_048)), &none)?;
    assert_eq!(window(&second), 2_048);

    assert_eq!(upsert("gold", Some(2_048)), Ok(Unmoved(id)));
    let labelled = kept(upsert("silver", Some(2_048)), &second)?;
    assert_eq!(upsert("silver", None), Ok(Unmoved(id)));
    assert_eq!(window(&row()?), 2_048);

    let wider = kept(upsert("silver", Some(4_096)), &labelled)?;
    assert_eq!(window(&wider), 4_096);
    let third = kept(upsert("silver", Some(3_072)), &wider)?;
    assert_eq!(window(&third), 3_072);

    assert_eq!(replace("silver", Some(3_072))?, Ok(Unmoved(id)));
    let relabelled = kept(replace("bronze", Some(3_072))?, &third)?;
    let fourth = kept(replace("bronze", Some(8_192))?, &relabelled)?;
    assert_eq!(window(&fourth), 8_192);
    let fifth = kept(replace("bronze", Some(1_024))?, &fourth)?;
    assert_eq!(window(&fifth), 1_024);
    let sixth = kept(replace("bronze", None)?, &fifth)?;
    assert_eq!(sixth.facts.demand_facts, DemandFacts::default());
    Ok(())
}

#[test]
fn an_add_tried_again_over_a_row_of_another_window_is_refused() {
    check_add_again_over_another_window(local_door).expect("the ranks and their writes");
}

/// After leadership loss between ranks, a stated window conflicts with a missing or different
/// window on rank 0. An upsert can repair either mismatch.
fn check_add_again_over_another_window(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    let rank = |at: usize, window: Option<u32>| -> Arc<dyn Worker> {
        let built = <BasicWorkerBuilder>::new(URL)
            .connection_mode(ConnectionMode::Grpc)
            .model(card(window))
            .dp_config(at, 2);
        Arc::new(built.build())
    };
    let cut = |stood: Option<u32>| {
        let (store, door) = open();
        let bare = rank(0, stood);
        let first = door.found(&maker, Precondition::Absent, bare.url(), &|standing| {
            found::facts(bare.as_ref(), standing)
        });
        let old = door.read_under(bare.url()).ok_or("rank 0's row")?;
        assert_eq!(first, Ok(Registered(old.id)));
        assert_eq!(old.facts.demand_facts.window, stood.unwrap_or(0));
        Ok::<_, &'static str>((store, door, old))
    };
    let both = |window: u32| [rank(0, Some(window)), rank(1, Some(window))];
    let add = |door: &dyn Rows, ranks: &[Arc<dyn Worker>]| {
        door.found_rows(&maker, Precondition::Absent, ranks, None)
    };

    for (stood, cards) in [(None, 2_048), (Some(2_048), 4_096)] {
        let (_, door, old) = cut(stood)?;
        let ranks = both(cards);
        let before = door.read_all();
        assert_eq!(before.1, slice::from_ref(&old));
        for _ in 0..2 {
            assert_eq!(add(&*door, &ranks), Err(MembershipWriteRefused::Stands));
            assert_eq!(door.read_all(), before);
        }

        let laid = door.found_rows(&maker, Precondition::Any, &ranks, None);
        let [zero, one] = &ranks;
        let new = door.read_under(zero.url()).ok_or("rank 0's row")?;
        let other = door.read_under(one.url()).ok_or("rank 1's row")?;
        assert_eq!(laid, Ok(vec![InPlace(old.id), Registered(other.id)]));
        assert_eq!((new.id, new.revision), (old.id, old.revision + 1));
        let windows = [new, other].map(|row| row.facts.demand_facts.window);
        assert_eq!(windows, [cards, cards]);
    }

    let (_, door, old) = cut(Some(2_048))?;
    let ranks = both(2_048);
    let wrote = add(&*door, &ranks);
    let [_, one] = &ranks;
    let other = door.read_under(one.url()).ok_or("rank 1's row")?;
    assert_eq!(wrote, Ok(vec![Unmoved(old.id), Registered(other.id)]));
    Ok(())
}

#[test]
fn a_context_window_weighs_in_a_row_at_its_bound() {
    check_demand_facts_weigh_at_the_bound(local_door);
}

/// A nondefault demand block adds 22 bytes to the row weight. The limit is inclusive.
fn check_demand_facts_weigh_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    let last = to_the_bound();
    let asked = |built: &Arc<dyn Worker>| {
        let (_, door) = open();
        let wrote = door.found_built(&Registrant::Control, Precondition::Absent, built, None);
        (wrote, door.read_under(URL).map(|row| Registered(row.id)))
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
    let over = WorkerFacts::ROW_BYTES + WorkerFacts::DEMAND_FACTS;
    assert_eq!(weight(&filled(Some(2_048), last)), over);
}
