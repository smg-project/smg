//! A found worker's word of whether it takes images at a door's write of
//! its row. A registration states what the worker's `supports_vision`
//! label says, one whose label moves that word is written in place under
//! the worker's id, an add tried again over a row of another word is
//! refused, and the word weighs in the row's size.

use std::slice;

use smg_worker::{labels::SUPPORTS_VISION_LABEL, worker::ConnectionMode};

use super::{
    window::{weight, PAST},
    *,
};

/// `built` under `says` as its `supports_vision` label, or as it is under
/// no such label.
fn under(built: BasicWorkerBuilder, says: Option<&str>) -> Arc<dyn Worker> {
    let built = match says {
        Some(says) => built.label(SUPPORTS_VISION_LABEL, says),
        None => built,
    };
    Arc::new(built.build())
}

/// A worker built at [`URL`] under one label, and under `says` as its
/// `supports_vision` label, or under no such label.
fn seeing(tier: &str, says: Option<&str>) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(URL)
        .model(ModelCard::new("m"))
        .label("tier", tier);
    under(built, says)
}

/// A worker at [`URL`] on the gRPC wire whose labels fill its row: four of
/// 3,900 bytes, and one of `last` bytes, under `says` as its
/// `supports_vision` label.
fn filled(says: &str, last: usize) -> Arc<dyn Worker> {
    let mut built = <BasicWorkerBuilder>::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("m"))
        .label("fill", "x".repeat(last));
    for at in 0..4 {
        built = built.label(format!("fill-{at}"), "x".repeat(3_900));
    }
    under(built, Some(says))
}

/// The three cases of this file at one door.
#[cfg(feature = "controller")]
pub(crate) fn check_vision(open: Open) -> Result<(), &'static str> {
    check_moved_vision_is_written_in_place(open)?;
    check_add_again_over_another_vision(open)?;
    check_vision_weighs_at_the_bound(open);
    Ok(())
}

#[test]
fn a_registration_whose_label_moves_the_image_bit_is_written_in_place() {
    check_moved_vision_is_written_in_place(local_door).expect("the row and its registrations");
}

/// A registration states whether its worker takes images by the worker's
/// `supports_vision` label. A worker under no such label takes them, and
/// its row says so. A registration whose label says another word than the
/// row holds is written in place, and the worker keeps its id: under an
/// upsert, under an update in place and under a replacement by id, to a
/// label of `false` and away from one. Under each verb an equal worker
/// writes nothing, behind a moved word too. A label that leaves the word
/// as it stands is written in place as any label is: a label of `true`
/// over none is such a label.
fn check_moved_vision_is_written_in_place(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    // The worker of the first registration. A write that names its verb
    // names it as the object the write is laid over: a door holds a write
    // against no object, and reads the verb.
    let first = seeing("gold", None);

    // A worker under no label: its row says that it takes images.
    let registered = door.found_built(&maker, Precondition::Absent, &first, None);
    let bare = row()?;
    assert_eq!(registered, Ok(Registered(bare.id)));
    assert!(bare.facts.vision);
    let id = bare.id;

    let verbs = [
        (None, "gold", "silver"),
        (Some(Over::Updated(&first)), "silver", "bronze"),
        (Some(Over::Replaced(&first)), "bronze", "iron"),
    ];
    for (verb, stands, tier) in verbs {
        // What a write of the worker under `tier` and `says` answers, the
        // row before it and the row behind it.
        let wrote = |tier: &str, says: Option<&str>| {
            let old = row()?;
            let expect = match verb {
                Some(_) => Precondition::AtRevision(standing(&old)),
                None => Precondition::Any,
            };
            let answer = door.found_built(&maker, expect, &seeing(tier, says), verb);
            Ok::<_, &'static str>((answer, old, row()?))
        };
        // A write that is laid in place: under the worker's id, one
        // revision on. The row behind it is the answer.
        let laid = |tier: &str, says: Option<&str>| {
            let (answer, old, new) = wrote(tier, says)?;
            assert_eq!(answer, Ok(InPlace(id)), "{tier} under {says:?}");
            assert_eq!((new.id, new.revision), (id, old.revision + 1));
            Ok::<_, &'static str>(new)
        };
        // A write that moves nothing: the row stands as it stood.
        let unmoved = |tier: &str, says: Option<&str>| {
            let (answer, old, new) = wrote(tier, says)?;
            assert_eq!(answer, Ok(Unmoved(id)), "{tier} under {says:?}");
            assert_eq!(new, old);
            Ok::<_, &'static str>(())
        };

        // An equal worker, a label alone, and a label that says what stands.
        unmoved(stands, None)?;
        assert!(laid(tier, None)?.facts.vision);
        assert!(laid(tier, Some("true"))?.facts.vision);

        // A label that says `false`, the same worker again, and one whose
        // label is gone.
        assert!(!laid(tier, Some("false"))?.facts.vision);
        unmoved(tier, Some("false"))?;
        assert!(laid(tier, None)?.facts.vision);
    }
    Ok(())
}

#[test]
fn an_add_tried_again_over_a_row_of_another_image_bit_is_refused() {
    check_add_again_over_another_vision(local_door).expect("the ranks and their writes");
}

/// An add tried again reads a rank that stands as every write reads a
/// standing row, and the worker's word of whether it takes images is its
/// label's. Where the row says another, the row's facts differ: a row
/// written before this reading says that an unlabelled worker takes none,
/// and a row can say that a worker takes images whose label says `false`.
/// The add is then refused as standing at every try, with nothing
/// written. An upsert lays both ranks: the rank that stood is written in
/// place under its id, and the other is registered. Where the row says
/// what the label says, it is the same add: the rank answers unmoved and
/// the other is registered.
fn check_add_again_over_another_vision(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    // The ranks stand on the gRPC wire, where a registration finds no HTTP
    // version to state: the row that `cut` lays states none either.
    let rank = |at: usize, says: Option<&str>| {
        let built = <BasicWorkerBuilder>::new(URL)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .dp_config(at, 2);
        under(built, says)
    };
    // A door where rank 0 of two stands alone, its worker under `says` and
    // its row saying `stood`: what an add that lost its lead behind its
    // first row left.
    let cut = |says: Option<&str>, stood: bool| {
        let (store, door) = open();
        let bare = rank(0, says);
        let first = door.found(&maker, Precondition::Absent, bare.url(), &|standing| {
            WorkerFacts {
                vision: stood,
                ..found::facts(bare.as_ref(), standing)
            }
        });
        let old = door.read_under(bare.url()).ok_or("rank 0's row")?;
        assert_eq!(first, Ok(Registered(old.id)));
        assert_eq!(old.facts.vision, stood);
        Ok::<_, &'static str>((store, door, old))
    };
    let both = |says: Option<&str>| [rank(0, says), rank(1, says)];
    let add = |door: &dyn Rows, ranks: &[Arc<dyn Worker>]| {
        door.found_rows(&maker, Precondition::Absent, ranks, None)
    };

    // The row says another word than the label: no label over a row that
    // takes none, and a label of `false` over a row that takes images.
    for (says, stood) in [(None, false), (Some("false"), true)] {
        let (_, door, old) = cut(says, stood)?;
        let ranks = both(says);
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
        let words = [new, other].map(|row| row.facts.vision);
        assert_eq!(words, [!stood, !stood], "under {says:?}");
    }

    // The row says what the label says: the same add, which lays the rest.
    for (says, stood) in [(None, true), (Some("false"), false)] {
        let (_, door, old) = cut(says, stood)?;
        let ranks = both(says);
        let wrote = add(&*door, &ranks);
        let [_, one] = &ranks;
        let other = door.read_under(one.url()).ok_or("rank 1's row")?;
        assert_eq!(wrote, Ok(vec![Unmoved(old.id), Registered(other.id)]));
    }
    Ok(())
}

#[test]
fn a_row_that_takes_images_weighs_three_bytes_more_at_its_bound() {
    check_vision_weighs_at_the_bound(local_door);
}

/// A row whose worker takes images weighs 3 bytes more than one whose
/// worker takes none ([`WorkerFacts::VISION`]), and a row may weigh
/// [`WorkerFacts::ROW_BYTES`]. Two found workers differ in one letter of
/// their `supports_vision` label: `false`, and a value of as many bytes
/// that is not `false`, under which the worker takes images. Where the
/// first one's row weighs the bound, it is registered, and the other is
/// refused for its row's size. So it is with two bytes to spare. With
/// three to spare both are registered.
fn check_vision_weighs_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    // The bytes of the last label that bring the row of the worker that
    // takes no images to the bound.
    let last = WorkerFacts::ROW_BYTES - weight(&filled("false", 0));
    assert_eq!(weight(&filled("false", last)), WorkerFacts::ROW_BYTES);
    let over = WorkerFacts::ROW_BYTES + WorkerFacts::VISION;
    assert_eq!(weight(&filled("fa1se", last)), over);
    // What a door with no row answers the worker's registration, beside
    // the registration of the row that stands behind the answer and the
    // row's word.
    let asked = |says: &str, last: usize| {
        let (_, door) = open();
        let built = filled(says, last);
        let wrote = door.found_built(&Registrant::Control, Precondition::Absent, &built, None);
        let stands = door.read_under(URL);
        let takes = stands.as_ref().map(|row| row.facts.vision);
        (wrote, stands.map(|row| Registered(row.id)), takes)
    };
    let registers = |says: &str, last: usize, takes: bool| {
        let (wrote, stands, word) = asked(says, last);
        assert!(stands.is_some(), "{says} at {last}: {wrote:?}");
        assert_eq!((wrote.ok(), word), (stands, Some(takes)), "{says}");
    };
    registers("false", last, false);
    assert_eq!(asked("fa1se", last), (Err(PAST), None, None));
    assert_eq!(asked("fa1se", last - 2), (Err(PAST), None, None));
    registers("fa1se", last - 3, true);
    registers("false", last - 3, false);
}
