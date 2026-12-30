use std::slice;

use smg_worker::labels::MM_PROCESSOR_LABEL;

use super::{
    window::{weight, PAST},
    *,
};
use crate::worker_host::found::tests::processing;

const UNREAD: &str = "mm-processor";

fn words(row: &WorkerRow) -> (bool, bool) {
    let block = row.facts.demand_facts;
    (block.references, block.host_pipeline)
}

fn saying(facts: WorkerFacts, stood: bool) -> WorkerFacts {
    WorkerFacts {
        demand_facts: DemandFacts {
            references: stood,
            host_pipeline: stood,
            ..facts.demand_facts
        },
        ..facts
    }
}

fn serving(tier: &str, labelled: bool) -> Arc<dyn Worker> {
    let built = processing()
        .at(URL, labelled.then_some(MM_PROCESSOR_LABEL))
        .model(ModelCard::new("m"))
        .label("tier", tier);
    Arc::new(built.build())
}

fn filled(named: &str, last: usize) -> Arc<dyn Worker> {
    let mut built = processing()
        .at(URL, Some(named))
        .model(ModelCard::new("m"))
        .label("fill", "x".repeat(last));
    for at in 0..4 {
        built = built.label(format!("fill-{at}"), "x".repeat(3_900));
    }
    Arc::new(built.build())
}

#[cfg(feature = "controller")]
pub(crate) fn check_references(open: Open) -> Result<(), &'static str> {
    check_moved_references_are_written_in_place(open)?;
    check_add_again_over_other_references(open)?;
    check_references_weigh_at_the_bound(open);
    Ok(())
}

#[test]
fn a_registration_that_moves_the_words_on_references_is_written_in_place() {
    check_moved_references_are_written_in_place(local_door).expect("the row and its registrations");
}

fn check_moved_references_are_written_in_place(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    let first = serving("gold", false);

    let registered = door.found_built(&maker, Precondition::Absent, &first, None);
    let bare = row()?;
    assert_eq!(registered, Ok(Registered(bare.id)));
    assert_eq!(words(&bare), (false, false));
    let id = bare.id;

    let verbs = [
        (None, "gold", "silver"),
        (Some(Over::Updated(&first)), "silver", "bronze"),
        (Some(Over::Replaced(&first)), "bronze", "iron"),
    ];
    for (verb, stands, tier) in verbs {
        let wrote = |tier: &str, labelled: bool| {
            let old = row()?;
            let expect = match verb {
                Some(_) => Precondition::AtRevision(standing(&old)),
                None => Precondition::Any,
            };
            let answer = door.found_built(&maker, expect, &serving(tier, labelled), verb);
            Ok::<_, &'static str>((answer, old, row()?))
        };
        let laid = |tier: &str, labelled: bool| {
            let (answer, old, new) = wrote(tier, labelled)?;
            assert_eq!(answer, Ok(InPlace(id)), "{tier}, labelled {labelled}");
            assert_eq!((new.id, new.revision), (id, old.revision + 1));
            Ok::<_, &'static str>(words(&new))
        };
        let unmoved = |tier: &str, labelled: bool| {
            let (answer, old, new) = wrote(tier, labelled)?;
            assert_eq!(answer, Ok(Unmoved(id)), "{tier}, labelled {labelled}");
            assert_eq!(new, old);
            Ok::<_, &'static str>(())
        };

        unmoved(stands, false)?;
        assert_eq!(laid(tier, false)?, (false, false));

        assert_eq!(laid(tier, true)?, (true, true));
        unmoved(tier, true)?;
        assert_eq!(laid(tier, false)?, (false, false));

        let other = door.found(&maker, Precondition::Any, URL, &|standing| {
            let read = found::facts(serving(tier, false).as_ref(), standing);
            saying(read, true)
        });
        assert_eq!(other, Ok(InPlace(id)));
        assert_eq!(words(&row()?), (true, true));
        assert_eq!(laid(tier, false)?, (false, false));
        unmoved(tier, false)?;
    }
    Ok(())
}

#[test]
fn an_add_tried_again_over_a_row_of_other_words_on_references_is_refused() {
    check_add_again_over_other_references(local_door).expect("the ranks and their writes");
}

fn check_add_again_over_other_references(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    let own = processing();
    let rank = |at: usize, labelled: bool| -> Arc<dyn Worker> {
        let built = own
            .at(URL, labelled.then_some(MM_PROCESSOR_LABEL))
            .model(ModelCard::new("m"))
            .dp_config(at, 2);
        Arc::new(built.build())
    };
    let cut = |labelled: bool, stood: bool| {
        let (store, door) = open();
        let bare = rank(0, labelled);
        let first = door.found(&maker, Precondition::Absent, bare.url(), &|standing| {
            saying(found::facts(bare.as_ref(), standing), stood)
        });
        let old = door.read_under(bare.url()).ok_or("rank 0's row")?;
        assert_eq!(first, Ok(Registered(old.id)));
        assert_eq!(words(&old), (stood, stood));
        Ok::<_, &'static str>((store, door, old))
    };
    let both = |labelled: bool| [rank(0, labelled), rank(1, labelled)];
    let add = |door: &dyn Rows, ranks: &[Arc<dyn Worker>]| {
        door.found_rows(&maker, Precondition::Absent, ranks, None)
    };

    for (labelled, stood) in [(true, false), (false, true)] {
        let (_, door, old) = cut(labelled, stood)?;
        let ranks = both(labelled);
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
        let said = [new, other].map(|row| words(&row));
        assert_eq!(said, [(labelled, labelled); 2], "labelled {labelled}");
    }

    for (labelled, stood) in [(true, true), (false, false)] {
        let (_, door, old) = cut(labelled, stood)?;
        let ranks = both(labelled);
        let wrote = add(&*door, &ranks);
        let [_, one] = &ranks;
        let other = door.read_under(one.url()).ok_or("rank 1's row")?;
        assert_eq!(wrote, Ok(vec![Unmoved(old.id), Registered(other.id)]));
    }
    Ok(())
}

#[test]
fn a_row_whose_worker_processes_references_weighs_its_block_at_the_bound() {
    check_references_weigh_at_the_bound(local_door);
}

fn check_references_weigh_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    assert_eq!(UNREAD.len(), MM_PROCESSOR_LABEL.len());
    let last = WorkerFacts::ROW_BYTES - weight(&filled(UNREAD, 0));
    assert_eq!(weight(&filled(UNREAD, last)), WorkerFacts::ROW_BYTES);
    let over = WorkerFacts::ROW_BYTES + WorkerFacts::DEMAND_FACTS;
    assert_eq!(weight(&filled(MM_PROCESSOR_LABEL, last)), over);
    let asked = |named: &str, last: usize| {
        let (_, door) = open();
        let built = filled(named, last);
        let wrote = door.found_built(&Registrant::Control, Precondition::Absent, &built, None);
        let stands = door.read_under(URL);
        let says = stands.as_ref().map(words);
        (wrote, stands.map(|row| Registered(row.id)), says)
    };
    let registers = |named: &str, last: usize, held: (bool, bool)| {
        let (wrote, stands, says) = asked(named, last);
        assert!(stands.is_some(), "{named} at {last}: {wrote:?}");
        assert_eq!((wrote.ok(), says), (stands, Some(held)), "{named}");
    };
    let refused = (Err(PAST), None, None);
    registers(UNREAD, last, (false, false));
    assert_eq!(asked(MM_PROCESSOR_LABEL, last), refused);
    assert_eq!(asked(MM_PROCESSOR_LABEL, last - 21), refused);
    registers(MM_PROCESSOR_LABEL, last - 22, (true, true));
    registers(UNREAD, last - 22, (false, false));
}
