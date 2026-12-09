//! A found encoder's end of the encode handoff at a door's write of its
//! row. A registration states what the worker's runtime and its labels
//! say, one whose labels move the end is written in place under the
//! worker's id, the worker's own end stands over one another hand laid on
//! its row, an add tried again over a row of another end is refused, and
//! the end weighs in the row's size.
//!
//! Every worker of this file is of one runtime, whose encoders push.

use std::slice;

use smg_worker::worker::{ConnectionMode, RuntimeType, WorkerType};

use super::{
    window::{weight, PAST},
    *,
};
use crate::store::encoding::{EncodeHandoff, EncodeOffer};

/// `built` as a worker of the type `kind` on the gRPC wire, of the runtime
/// whose encoders push. Under `connector` it states the producer's role on
/// that connector by its three labels, and under none it states no role.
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

/// The end the row of an encoder states ([`under`]): a push, and the
/// producer's role on `connector` where the encoder states one.
fn end(connector: Option<&str>) -> EncodeOffer {
    EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: connector.is_some(),
        connector: connector.map(str::to_owned),
        ..EncodeOffer::default()
    }
}

/// An encoder built at [`URL`] under one label, on `connector` or on none.
fn encoding(tier: &str, connector: Option<&str>) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(URL)
        .model(ModelCard::new("m"))
        .label("tier", tier);
    under(built, WorkerType::Encode, connector)
}

/// A worker of the type `kind` at [`URL`] whose labels fill its row: four
/// of 3,900 bytes, and one of `last` bytes. It states the producer's role
/// on the connector `c`.
fn filled(kind: WorkerType, last: usize) -> Arc<dyn Worker> {
    let mut built = <BasicWorkerBuilder>::new(URL)
        .model(ModelCard::new("m"))
        .label("fill", "x".repeat(last));
    for at in 0..4 {
        built = built.label(format!("fill-{at}"), "x".repeat(3_900));
    }
    under(built, kind, Some("c"))
}

/// The three cases of this file at one door.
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

/// A registration states an encoder's end of the encode handoff by the
/// worker's runtime and its labels. An encoder that states no role states
/// its runtime's form alone, and its row says so. A registration whose
/// labels state another end than the row holds is written in place, and
/// the worker keeps its id: under an upsert, under an update in place and
/// under a replacement by id, to a role on a connector, to another
/// connector and away from the role. Under each verb an equal worker
/// writes nothing, behind a moved end too.
///
/// A connector is stated as the store holds one, past the blanks around
/// it. So a worker whose label holds such blanks finds its row unmoved at
/// its next registration.
///
/// The end is the worker's own over one another hand laid on its row.
/// Where a row says that an encoder with no role produces on a connector,
/// the worker's next registration states its own end, in place and under
/// each verb, though the worker is the one that registered before.
fn check_moved_end_is_written_in_place(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let (_, door) = open();
    let maker = Registrant::Control;
    let row = || door.read_under(URL).ok_or("the row under the URL");
    // The worker of the first registration. A write that names its verb
    // names it as the object the write is laid over: a door holds a write
    // against no object, and reads the verb.
    let first = encoding("gold", None);

    // An encoder that states no role: its row states the form alone.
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
        // What a write of the encoder under `tier`, on `connector` or on
        // none, answers, the row before it and the row behind it.
        let wrote = |tier: &str, connector: Option<&str>| {
            let old = row()?;
            let expect = match verb {
                Some(_) => Precondition::AtRevision(standing(&old)),
                None => Precondition::Any,
            };
            let answer = door.found_built(&maker, expect, &encoding(tier, connector), verb);
            Ok::<_, &'static str>((answer, old, row()?))
        };
        // A write that is laid in place: under the worker's id, one
        // revision on. The end of the row behind it is the answer.
        let laid = |tier: &str, connector: Option<&str>| {
            let (answer, old, new) = wrote(tier, connector)?;
            assert_eq!(answer, Ok(InPlace(id)), "{tier} on {connector:?}");
            assert_eq!((new.id, new.revision), (id, old.revision + 1));
            Ok::<_, &'static str>(new.facts.encode)
        };
        // A write that moves nothing: the row stands as it stood.
        let unmoved = |tier: &str, connector: Option<&str>| {
            let (answer, old, new) = wrote(tier, connector)?;
            assert_eq!(answer, Ok(Unmoved(id)), "{tier} on {connector:?}");
            assert_eq!(new, old);
            Ok::<_, &'static str>(())
        };

        // An equal worker, and another label alone.
        unmoved(stands, None)?;
        assert_eq!(laid(tier, None)?, end(None));

        // The labels that state the role, and the same worker again.
        assert_eq!(laid(tier, Some("a"))?, end(Some("a")));
        unmoved(tier, Some("a"))?;

        // Blanks around the connector move the label, and not the end the
        // row holds: the same worker again writes nothing.
        assert_eq!(laid(tier, Some(" a "))?, end(Some("a")));
        unmoved(tier, Some(" a "))?;

        // Another connector, and the labels gone.
        assert_eq!(laid(tier, Some("b"))?, end(Some("b")));
        assert_eq!(laid(tier, None)?, end(None));

        // Another hand lays an end on the row of the encoder that states
        // no role. The worker registers again as it stands, and its own
        // end is written in place.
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

/// An add tried again reads a rank that stands as every write reads a
/// standing row, and an encoder's end is its own. Where the row states
/// another, the row's facts differ: a row written before this reading
/// states no end of an encoder whose labels state a role, and a row can
/// state a role of an encoder whose labels state none. The add is then
/// refused as standing at every try, with nothing written. An upsert lays
/// both ranks: the rank that stood is written in place under its id, and
/// the other is registered. Where the row states what the worker states,
/// it is the same add: the rank answers unmoved and the other is
/// registered.
fn check_add_again_over_another_end(open: Open) -> Result<(), &'static str> {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};
    let maker = Registrant::Control;
    let rank = |at: usize, connector: Option<&str>| {
        let built = <BasicWorkerBuilder>::new(URL)
            .model(ModelCard::new("m"))
            .dp_config(at, 2);
        under(built, WorkerType::Encode, connector)
    };
    // A door where rank 0 of two stands alone, its worker on `connector`
    // and its row stating `stood`: what an add that lost its lead behind
    // its first row left.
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

    // The row states another end than the worker: none over labels that
    // state a role, and a role over labels that state none.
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

    // The row states what the worker states: the same add, which lays the
    // rest.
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

/// A row whose encode offer states anything weighs 11 bytes more than one
/// whose offer states nothing ([`WorkerFacts::ENCODE`]), and its connector
/// weighs its bytes and 5 more, as any text does ([`WorkerFacts::FRAME`]).
/// A row may weigh [`WorkerFacts::ROW_BYTES`]. Two found workers of one
/// runtime hold the same labels, which state the producer's role on a
/// connector of one byte: a decode, whose row states no end, and an
/// encoder, whose row states that role. Where the decode's row weighs the
/// bound, it is registered, and the encoder is refused for its row's
/// size. So it is with 16 bytes to spare. With 17 to spare both are
/// registered.
fn check_end_weighs_at_the_bound(open: Open) {
    use MembershipWriteOutcome::Registered;
    use WorkerType::{Decode, Encode};
    // The bytes of the last label that bring the decode's row to the bound.
    let last = WorkerFacts::ROW_BYTES - weight(&filled(Decode, 0));
    assert_eq!(weight(&filled(Decode, last)), WorkerFacts::ROW_BYTES);
    let more = WorkerFacts::ENCODE + 1 + WorkerFacts::FRAME;
    assert_eq!(more, 17);
    let over = WorkerFacts::ROW_BYTES + more;
    assert_eq!(weight(&filled(Encode, last)), over);
    // What a door with no row answers the worker's registration, beside
    // the registration of the row that stands behind the answer and the
    // row's end.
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
