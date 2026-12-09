//! A found worker's words on the media it processes by reference at a
//! door's write of its row. A registration states what the worker crate's
//! rule reads of the worker: whether it processes media by reference, and
//! whether by its registering host's own pipeline. One that moves the
//! words is written in place under the worker's id, the worker's own words
//! stand over a block another hand laid on its row, an add tried again
//! over a row of other words is refused, and the words weigh in the row's
//! size.
//!
//! The worker is one of the classic media rows' sheet ([`processing`]): of
//! the runtime and on the wire its row records, under the label it
//! registered or under no such label. So no case here names a runtime.

use std::slice;

use smg_worker::labels::MM_PROCESSOR_LABEL;

use super::{
    window::{weight, PAST},
    *,
};
use crate::worker_host::found::tests::processing;

/// A label's name of as many bytes as `mm_processor`, which the rule for a
/// worker's media by reference does not read.
const UNREAD: &str = "mm-processor";

/// What `row` says of its worker's media by reference: whether the worker
/// processes it, and whether by its registering host's own pipeline.
fn words(row: &WorkerRow) -> (bool, bool) {
    let block = row.facts.demand_facts;
    (block.references, block.host_pipeline)
}

/// `facts` under a block that says `stood` of both words: what another
/// hand lays on a row.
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

/// The sheet's worker at [`URL`], serving one model under one label, and
/// under its `mm_processor` label where `labelled`: it then processes
/// media by reference, by its registering host's own pipeline. Under no
/// such label it processes none.
fn serving(tier: &str, labelled: bool) -> Arc<dyn Worker> {
    let built = processing()
        .at(URL, labelled.then_some(MM_PROCESSOR_LABEL))
        .model(ModelCard::new("m"))
        .label("tier", tier);
    Arc::new(built.build())
}

/// The sheet's worker at [`URL`] whose labels fill its row: four of 3,900
/// bytes, one of `last` bytes, and the value it registered as its
/// `mm_processor` under the label `named`.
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

/// The three cases of this file at one door.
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

/// A registration states whether its worker processes media by reference,
/// and whether by its registering host's own pipeline, by the worker
/// crate's rule for the worker. A worker under no `mm_processor` label
/// processes none, and its row says so. A registration whose label says
/// other words than the row holds is written in place, and the worker
/// keeps its id: under an upsert, under an update in place and under a
/// replacement by id, to the label and away from it. Under each verb an
/// equal worker writes nothing, behind moved words too.
///
/// The words are the worker's own over a block another hand laid on its
/// row. Where a row says that an unlabelled worker processes media by
/// reference, the worker's next registration states that it processes
/// none, in place and under each verb, though the worker is the one that
/// registered before.
fn check_moved_references_are_written_in_place(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    // The worker of the first registration. A write that names its verb
    // names it as the object the write is laid over: a door holds a write
    // against no object, and reads the verb.
    let first = serving("gold", false);

    // A worker under no label: its row says that it processes none.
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
        // What a write of the worker under `tier`, labelled or not,
        // answers, the row before it and the row behind it.
        let wrote = |tier: &str, labelled: bool| {
            let old = row()?;
            let expect = match verb {
                Some(_) => Precondition::AtRevision(standing(&old)),
                None => Precondition::Any,
            };
            let answer = door.found_built(&maker, expect, &serving(tier, labelled), verb);
            Ok::<_, &'static str>((answer, old, row()?))
        };
        // A write that is laid in place: under the worker's id, one
        // revision on. The words of the row behind it are the answer.
        let laid = |tier: &str, labelled: bool| {
            let (answer, old, new) = wrote(tier, labelled)?;
            assert_eq!(answer, Ok(InPlace(id)), "{tier}, labelled {labelled}");
            assert_eq!((new.id, new.revision), (id, old.revision + 1));
            Ok::<_, &'static str>(words(&new))
        };
        // A write that moves nothing: the row stands as it stood.
        let unmoved = |tier: &str, labelled: bool| {
            let (answer, old, new) = wrote(tier, labelled)?;
            assert_eq!(answer, Ok(Unmoved(id)), "{tier}, labelled {labelled}");
            assert_eq!(new, old);
            Ok::<_, &'static str>(())
        };

        // An equal worker, and another label alone.
        unmoved(stands, false)?;
        assert_eq!(laid(tier, false)?, (false, false));

        // The label that states both words, the same worker again, and
        // one whose label is gone.
        assert_eq!(laid(tier, true)?, (true, true));
        unmoved(tier, true)?;
        assert_eq!(laid(tier, false)?, (false, false));

        // Another hand lays both words on the unlabelled worker's row. The
        // worker registers again as it stands, and its own words are
        // written in place.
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

/// An add tried again reads a rank that stands as every write reads a
/// standing row, and the worker's words on media by reference are its
/// own. Where the row says others, the row's facts differ: a row written
/// before this reading says that a worker under the label processes none,
/// and a row can say that an unlabelled worker processes media by
/// reference. The add is then refused as standing at every try, with
/// nothing written. An upsert lays both ranks: the rank that stood is
/// written in place under its id, and the other is registered. Where the
/// row says what the worker does, it is the same add: the rank answers
/// unmoved and the other is registered.
fn check_add_again_over_other_references(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    let own = processing();
    // The ranks stand on the sheet's wire for the worker. The rule holds a
    // worker that processes media by reference to the gRPC wire, where a
    // registration finds no HTTP version to state: the row that `cut` lays
    // states none either.
    let rank = |at: usize, labelled: bool| -> Arc<dyn Worker> {
        let built = own
            .at(URL, labelled.then_some(MM_PROCESSOR_LABEL))
            .model(ModelCard::new("m"))
            .dp_config(at, 2);
        Arc::new(built.build())
    };
    // A door where rank 0 of two stands alone, its worker labelled or not
    // and its row saying `stood` of both words: what an add that lost its
    // lead behind its first row left.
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

    // The row says other words than the worker: a worker under the label
    // over a row that says none, and an unlabelled worker over a row that
    // says both.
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

    // The row says what the worker does: the same add, which lays the rest.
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

/// A row whose demand facts state something weighs 22 bytes more than one
/// whose block states nothing ([`WorkerFacts::DEMAND_FACTS`]), and a row
/// may weigh [`WorkerFacts::ROW_BYTES`]. Two found workers differ in one
/// letter of one label's name: `mm_processor`, under which the worker
/// processes media by reference, and a name of as many bytes that the rule
/// does not read. Neither states anything else of the block. Where the
/// second one's row weighs the bound, it is registered, and the first is
/// refused for its row's size. So it is with 21 bytes to spare. With 22
/// to spare both are registered.
fn check_references_weigh_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    assert_eq!(UNREAD.len(), MM_PROCESSOR_LABEL.len());
    // The bytes of the last label that bring the row of the worker that
    // processes none to the bound.
    let last = WorkerFacts::ROW_BYTES - weight(&filled(UNREAD, 0));
    assert_eq!(weight(&filled(UNREAD, last)), WorkerFacts::ROW_BYTES);
    let over = WorkerFacts::ROW_BYTES + WorkerFacts::DEMAND_FACTS;
    assert_eq!(weight(&filled(MM_PROCESSOR_LABEL, last)), over);
    // What a door with no row answers the worker's registration, beside
    // the registration of the row that stands behind the answer and the
    // row's words.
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
