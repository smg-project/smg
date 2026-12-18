//! All fixtures use a runtime whose encoders report a push handoff even without a connector role.

use std::slice;

use smg_worker::worker::{ConnectionMode, RuntimeType, WorkerType};

use super::{
    window::{weight, PAST},
    *,
};
use crate::store::encoding::{EncodeHandoff, EncodeOffer};

fn under(built: BasicWorkerBuilder, kind: WorkerType, connector: Option<&str>) -> Arc<dyn Worker> {
    let built = built
        .worker_type(kind)
        .runtime_type(RuntimeType::Vllm)
        .connection_mode(ConnectionMode::Grpc);
    let built = match connector {
        Some(connector) => built
            .label("supports_ec_transfer", "true")
            .label("ec_role", "ec_producer")
            .label("ec_connector", connector),
        None => built,
    };
    Arc::new(built.build())
}

fn end(connector: Option<&str>) -> EncodeOffer {
    EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: connector.is_some(),
        connector: connector.map(str::to_owned),
        ..EncodeOffer::default()
    }
}

fn encoding(tier: &str, connector: Option<&str>) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(URL)
        .model(ModelCard::new("m"))
        .label("tier", tier);
    under(built, WorkerType::Encode, connector)
}

/// `last` sets one padding label's length in bytes without changing the producer labels.
fn filled(kind: WorkerType, last: usize) -> Arc<dyn Worker> {
    let mut built = <BasicWorkerBuilder>::new(URL)
        .model(ModelCard::new("m"))
        .label("fill", "x".repeat(last));
    for at in 0..4 {
        built = built.label(format!("fill-{at}"), "x".repeat(3_900));
    }
    under(built, kind, Some("c"))
}

#[cfg(feature = "controller")]
pub(crate) fn check_encode(open: Open) -> Result<(), &'static str> {
    check_moved_end_is_written_in_place(open)?;
    check_add_again_over_another_end(open)?;
    check_end_weighs_at_the_bound(open);
    Ok(())
}

#[test]
fn a_registration_whose_labels_move_the_encode_end_is_written_in_place() {
    check_moved_end_is_written_in_place(local_door).expect("the row and its registrations");
}

/// Upserts, in-place updates and replacements by id take the encoder's offer from its runtime
/// and labels. Changing those labels or correcting just the offer preserves the row id here.
/// A repeat with equal facts leaves the row unchanged.
fn check_moved_end_is_written_in_place(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    // The door reads the verb without checking the supplied object, so `first` can be reused.
    let first = encoding("gold", None);

    let registered = door.found_built(&maker, Precondition::Absent, &first, None);
    let bare = row()?;
    assert_eq!(registered, Ok(Registered(bare.id)));
    assert_eq!(bare.facts.encode, end(None));
    let id = bare.id;

    let verbs = [
        (None, "gold", "silver"),
        (Some(Over::Updated(&first)), "silver", "bronze"),
        (Some(Over::Replaced(&first)), "bronze", "iron"),
    ];
    for (verb, stands, tier) in verbs {
        let wrote = |tier: &str, connector: Option<&str>| {
            let old = row()?;
            let expect = match verb {
                Some(_) => Precondition::AtRevision(standing(&old)),
                None => Precondition::Any,
            };
            let answer = door.found_built(&maker, expect, &encoding(tier, connector), verb);
            Ok::<_, &'static str>((answer, old, row()?))
        };
        let laid = |tier: &str, connector: Option<&str>| {
            let (answer, old, new) = wrote(tier, connector)?;
            assert_eq!(answer, Ok(InPlace(id)), "{tier} on {connector:?}");
            assert_eq!((new.id, new.revision), (id, old.revision + 1));
            Ok::<_, &'static str>(new.facts.encode)
        };
        let unmoved = |tier: &str, connector: Option<&str>| {
            let (answer, old, new) = wrote(tier, connector)?;
            assert_eq!(answer, Ok(Unmoved(id)), "{tier} on {connector:?}");
            assert_eq!(new, old);
            Ok::<_, &'static str>(())
        };

        unmoved(stands, None)?;
        assert_eq!(laid(tier, None)?, end(None));

        assert_eq!(laid(tier, Some("a"))?, end(Some("a")));
        unmoved(tier, Some("a"))?;

        // Padding changes the label. `encode_offer` trims the connector to match the store.
        assert_eq!(laid(tier, Some(" a "))?, end(Some("a")));
        unmoved(tier, Some(" a "))?;

        assert_eq!(laid(tier, Some("b"))?, end(Some("b")));
        assert_eq!(laid(tier, None)?, end(None));

        // Even an unchanged encoder must correct a role another writer put on its row.
        let other = door.found(&maker, Precondition::Any, URL, &|standing| WorkerFacts {
            encode: end(Some("z")),
            ..found::facts(encoding(tier, None).as_ref(), standing)
        });
        assert_eq!(other, Ok(InPlace(id)));
        assert_eq!(row()?.facts.encode, end(Some("z")));
        assert_eq!(laid(tier, None)?, end(None));
        unmoved(tier, None)?;
    }
    Ok(())
}

#[test]
fn an_add_tried_again_over_a_row_of_another_encode_end_is_refused() {
    check_add_again_over_another_end(local_door).expect("the ranks and their writes");
}

/// Retrying a partial add requires matching facts, including the existing rank's encode offer.
/// An offer mismatch rejects the whole retry. An upsert can fix it in place and add the rest.
fn check_add_again_over_another_end(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    let rank = |at: usize, connector: Option<&str>| {
        let built = <BasicWorkerBuilder>::new(URL)
            .model(ModelCard::new("m"))
            .dp_config(at, 2);
        under(built, WorkerType::Encode, connector)
    };
    // Simulate an add that lost leadership after writing rank 0.
    let cut = |connector: Option<&str>, stood: EncodeOffer| {
        let (store, door) = open();
        let bare = rank(0, connector);
        let first = door.found(&maker, Precondition::Absent, bare.url(), &|standing| {
            WorkerFacts {
                encode: stood.clone(),
                ..found::facts(bare.as_ref(), standing)
            }
        });
        let old = door.read_under(bare.url()).ok_or("rank 0's row")?;
        assert_eq!(first, Ok(Registered(old.id)));
        assert_eq!(old.facts.encode, stood);
        Ok::<_, &'static str>((store, door, old))
    };
    let both = |connector: Option<&str>| [rank(0, connector), rank(1, connector)];
    let add = |door: &dyn Rows, ranks: &[Arc<dyn Worker>]| {
        door.found_rows(&maker, Precondition::Absent, ranks, None)
    };

    // The stored offer can omit a labelled role or claim one absent from the labels.
    let others = [(Some("a"), EncodeOffer::default()), (None, end(Some("a")))];
    for (connector, stood) in others {
        let (_, door, old) = cut(connector, stood)?;
        let ranks = both(connector);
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
        let ends = [new, other].map(|row| row.facts.encode);
        assert_eq!(ends, [end(connector), end(connector)], "on {connector:?}");
    }

    for connector in [Some("a"), None] {
        let (_, door, old) = cut(connector, end(connector))?;
        let ranks = both(connector);
        let wrote = add(&*door, &ranks);
        let [_, one] = &ranks;
        let other = door.read_under(one.url()).ok_or("rank 1's row")?;
        assert_eq!(wrote, Ok(vec![Unmoved(old.id), Registered(other.id)]));
    }
    Ok(())
}

#[test]
fn a_row_that_states_an_encode_end_weighs_more_at_its_bound() {
    check_end_weighs_at_the_bound(local_door);
}

/// A nonempty offer adds 11 bytes. A connector adds its byte length plus 5 bytes of framing.
/// With identical labels here, only the encoder includes the offer. The row limit is inclusive.
fn check_end_weighs_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    use WorkerType::{Decode, Encode};
    let last = WorkerFacts::ROW_BYTES - weight(&filled(Decode, 0));
    assert_eq!(weight(&filled(Decode, last)), WorkerFacts::ROW_BYTES);
    let more = WorkerFacts::ENCODE + 1 + WorkerFacts::FRAME;
    assert_eq!(more, 17);
    let over = WorkerFacts::ROW_BYTES + more;
    assert_eq!(weight(&filled(Encode, last)), over);
    let asked = |kind: WorkerType, last: usize| {
        let (_, door) = open();
        let built = filled(kind, last);
        let wrote = door.found_built(&Registrant::Control, Precondition::Absent, &built, None);
        let stands = door.read_under(URL);
        let stated = stands.as_ref().map(|row| row.facts.encode.clone());
        (wrote, stands.map(|row| Registered(row.id)), stated)
    };
    let registers = |kind: WorkerType, last: usize, states: EncodeOffer| {
        let (wrote, stands, stated) = asked(kind, last);
        assert!(stands.is_some(), "{kind:?} at {last}: {wrote:?}");
        assert_eq!((wrote.ok(), stated), (stands, Some(states)), "{kind:?}");
    };
    registers(Decode, last, EncodeOffer::default());
    assert_eq!(asked(Encode, last), (Err(PAST), None, None));
    assert_eq!(asked(Encode, last - 16), (Err(PAST), None, None));
    registers(Encode, last - 17, end(Some("c")));
    registers(Decode, last - 17, EncodeOffer::default());
}
