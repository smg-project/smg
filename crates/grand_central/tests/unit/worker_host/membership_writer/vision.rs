//! Vision defaults to enabled. Only `supports_vision=false` disables it.

use std::slice;

use smg_worker::{labels::SUPPORTS_VISION_LABEL, worker::ConnectionMode};

use super::{
    window::{weight, PAST},
    *,
};

fn under(built: BasicWorkerBuilder, says: Option<&str>) -> Arc<dyn Worker> {
    let built = match says {
        Some(says) => built.label(SUPPORTS_VISION_LABEL, says),
        None => built,
    };
    Arc::new(built.build())
}

fn seeing(tier: &str, says: Option<&str>) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(URL)
        .model(ModelCard::new("m"))
        .label("tier", tier);
    under(built, says)
}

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

fn check_moved_vision_is_written_in_place(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    // The door checks the verb without comparing objects, so `first` works across revisions.
    let first = seeing("gold", None);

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
        let wrote = |tier: &str, says: Option<&str>| {
            let old = row()?;
            let expect = match verb {
                Some(_) => Precondition::AtRevision(standing(&old)),
                None => Precondition::Any,
            };
            let answer = door.found_built(&maker, expect, &seeing(tier, says), verb);
            Ok::<_, &'static str>((answer, old, row()?))
        };
        let laid = |tier: &str, says: Option<&str>| {
            let (answer, old, new) = wrote(tier, says)?;
            assert_eq!(answer, Ok(InPlace(id)), "{tier} under {says:?}");
            assert_eq!((new.id, new.revision), (id, old.revision + 1));
            Ok::<_, &'static str>(new)
        };
        let unmoved = |tier: &str, says: Option<&str>| {
            let (answer, old, new) = wrote(tier, says)?;
            assert_eq!(answer, Ok(Unmoved(id)), "{tier} under {says:?}");
            assert_eq!(new, old);
            Ok::<_, &'static str>(())
        };

        unmoved(stands, None)?;
        assert!(laid(tier, None)?.facts.vision);
        assert!(laid(tier, Some("true"))?.facts.vision);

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

/// After leadership loss between ranks, the retry checks rank 0 against the worker's label.
/// An upsert can repair a mismatch.
fn check_add_again_over_another_vision(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    // gRPC keeps the HTTP version absent on both the seeded row and the retry.
    let rank = |at: usize, says: Option<&str>| {
        let built = <BasicWorkerBuilder>::new(URL)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .dp_config(at, 2);
        under(built, says)
    };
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

/// Equal-length labels isolate the three bytes charged for vision at the inclusive row limit.
fn check_vision_weighs_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    let last = WorkerFacts::ROW_BYTES - weight(&filled("false", 0));
    assert_eq!(weight(&filled("false", last)), WorkerFacts::ROW_BYTES);
    let over = WorkerFacts::ROW_BYTES + WorkerFacts::VISION;
    assert_eq!(weight(&filled("fa1se", last)), over);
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
