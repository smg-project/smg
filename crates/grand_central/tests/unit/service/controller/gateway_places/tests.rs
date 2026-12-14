//! The cases of one gateway's places of one worker list.
//!
//! `GatewayPlaces::taken` names the places the asking gateway can use.
//! The last case asks over a list its holder lends. The joins a deciding
//! thread remembers have their cases in `joins`.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::registry::WorkerRegistry;

use super::{Asking, GatewayPlaces, Held, Joins, Listed, Taken, JOINS};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{SUBSET_HINT, WIRES},
        in_process::InProcess,
        view::{Role, WireModes, WorkerId},
    },
    service::{controller::wire::Checked, proto},
    store::{
        snapshot::{GatewayVetoes, StandingVeto},
        GatewayId, MemoryStore, Reachability, Registrant, VetoWrite, WorkerFacts,
    },
    worker_host::{
        reach::{ListReach, Reach},
        Members, Objects,
    },
};

const MODEL: &str = "model-a";
const ASKER: GatewayId = GatewayId(1);
const OTHER: GatewayId = GatewayId(2);
const HTTP: WireModes = WireModes::HTTP;
const GRPC: WireModes = WireModes::GRPC;

mod joins;

/// An engine under the preset `name`.
fn engine(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    InProcess::new(AppliedSpec::validate(&document).expect("it validates"))
}

/// A worker every gateway dials on `wires`.
fn any(wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Any,
    }
}

/// A worker `gateway` alone dials, on `wires`.
fn local(gateway: GatewayId, wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Gateway(gateway),
    }
}

/// A gateway that states no wires and no hint.
fn plain(gateway: GatewayId) -> Asking {
    Asking {
        gateway,
        wires: None,
        subset: None,
    }
}

fn stating(gateway: GatewayId, wires: WireModes) -> Asking {
    Asking {
        wires: Some(wires),
        ..plain(gateway)
    }
}

fn none_of(asking: Asking) -> Asking {
    Asking {
        subset: Some(0),
        ..asking
    }
}

/// A case's answer, owned: what [`Taken`] lends from the buffers.
#[derive(Debug, PartialEq, Eq)]
enum Answer {
    Held {
        places: Option<Vec<u32>>,
        stalled: Vec<u32>,
        held: Vec<u32>,
    },
    Emptied(&'static str),
    Unreached,
}

impl From<Taken<'_>> for Answer {
    fn from(taken: Taken<'_>) -> Self {
        match taken {
            Taken::Held(Held {
                places,
                stalled,
                held,
            }) => Self::Held {
                places: places.map(<[u32]>::to_vec),
                stalled: stalled.to_vec(),
                held: held.to_vec(),
            },
            Taken::Emptied(stage) => Self::Emptied(stage),
            Taken::Unreached => Self::Unreached,
        }
    }
}

/// An answer that holds the request to `places` with `stalled` and `held`
/// held back.
fn held(places: Option<&[u32]>, stalled: &[u32], held: &[u32]) -> Answer {
    Answer::Held {
        places: places.map(<[u32]>::to_vec),
        stalled: stalled.to_vec(),
        held: held.to_vec(),
    }
}

/// The whole list with nothing held back.
fn whole() -> Answer {
    held(None, &[], &[])
}

/// What `asking` may take of a list whose workers state `reach`, under
/// `vetoes` on the workers at those places: each a place and whether its
/// hold stands, as a publication's reader hands them over the list.
fn taken(reach: &[Reach], asking: Asking, vetoes: &[(u32, bool)]) -> Answer {
    let reach = ListReach::new(reach.iter().copied());
    let vetoes = vetoes
        .iter()
        .map(|&(place, held)| StandingVeto { place, held });
    let mut buffers = GatewayPlaces::default();
    buffers.taken(&reach, asking, vetoes).into()
}

/// Every gateway dials the list whole, no veto stands and the stated wires
/// share one with every worker: no place is stated and no position is held
/// back.
#[test]
fn nothing_narrows_a_list_every_gateway_dials_whole() {
    let reach = [any(HTTP), any(HTTP.union(GRPC)), any(HTTP)];
    assert_eq!(taken(&reach, plain(ASKER), &[]), whole());
    assert_eq!(taken(&reach, stating(ASKER, HTTP), &[]), whole());
    assert_eq!(
        taken(&reach, stating(ASKER, HTTP.union(GRPC)), &[]),
        whole()
    );
    // A positive hint narrows nothing: no stage reads one.
    let some_of = Asking {
        subset: Some(1),
        ..plain(ASKER)
    };
    assert_eq!(taken(&reach, some_of, &[]), whole());
}

/// What a frame says of its gateway is read off the frame: the wires it
/// states, `None` where it states none, and its subset hint. The gateway
/// is the one whose stream carried the frame.
#[test]
fn a_frames_wires_and_hint_are_what_its_gateway_asks_by() {
    let frame = |constraints: proto::Constraints| {
        Checked::new(proto::DecideRequest {
            request_id: vec![1],
            facts: Some(proto::RequestFacts {
                model: MODEL.to_owned(),
                ..proto::RequestFacts::default()
            }),
            constraints: Some(constraints),
            ..proto::DecideRequest::default()
        })
        .expect("a frame the record holds")
    };
    let silent = Asking::of(OTHER, &frame(proto::Constraints::default()));
    assert_eq!(
        (silent.gateway, silent.wires, silent.subset),
        (OTHER, None, None)
    );
    let stated = Asking::of(
        ASKER,
        &frame(proto::Constraints {
            wire_modes: 0b011,
            subset_hint: Some(0),
            ..proto::Constraints::default()
        }),
    );
    assert_eq!(stated.gateway, ASKER);
    assert_eq!(stated.wires, Some(WireModes::from_bits(0b011)));
    assert_eq!(stated.subset, Some(0));
}

/// A worker another gateway alone dials is no place, and the asking
/// gateway's own is one. A list whose host-local workers are all the asking
/// gateway's own states no place.
#[test]
fn another_gateways_host_local_worker_is_no_place() {
    let reach = [any(HTTP), local(OTHER, HTTP), local(ASKER, HTTP), any(HTTP)];
    let places = |gateway: GatewayId| taken(&reach, plain(gateway), &[]);
    assert_eq!(places(ASKER), held(Some(&[0, 2, 3]), &[], &[]));
    assert_eq!(places(OTHER), held(Some(&[0, 1, 3]), &[], &[]));
    assert_eq!(places(GatewayId(3)), held(Some(&[0, 3]), &[], &[]));
    let own = [any(HTTP), local(ASKER, HTTP)];
    assert_eq!(taken(&own, plain(ASKER), &[]), whole());
}

/// A gateway that states wires takes the workers that state one of them:
/// a worker that shares none is no place, and neither is one that states
/// no wire (`GatewayPlaces::taken`). The stated set decides:
/// a worker that states two wires is a place for a gateway that states
/// either.
#[test]
fn a_worker_that_shares_no_wire_with_the_gateway_is_no_place() {
    let reach = [
        any(HTTP),
        any(GRPC),
        any(HTTP.union(GRPC)),
        any(WireModes::NONE),
    ];
    let over = |wires: WireModes| taken(&reach, stating(ASKER, wires), &[]);
    assert_eq!(over(HTTP), held(Some(&[0, 2]), &[], &[]));
    assert_eq!(over(GRPC), held(Some(&[1, 2]), &[], &[]));
    // A gateway that states no wires is held to none, the silent worker
    // included.
    assert_eq!(taken(&reach, plain(ASKER), &[]), whole());
    let mixed = [any(HTTP), local(OTHER, GRPC), any(GRPC)];
    assert_eq!(
        taken(&mixed, stating(ASKER, HTTP), &[]),
        held(Some(&[0]), &[], &[])
    );
}

/// Where the gateway dials a worker and its wires take every one, the
/// frame is shed under `wires`. A hint of 0 is shed under `subset-hint`,
/// ahead of the wires. `Taken::Emptied` names the stage. A gateway
/// that states only wires this build does not know states wires, and
/// shares one with nobody.
#[test]
fn a_list_the_wires_or_a_hint_of_0_empty_is_shed_under_that_stage() {
    let reach = [any(HTTP), any(HTTP)];
    let over = |asking: Asking| taken(&reach, asking, &[]);
    assert_eq!(over(stating(ASKER, GRPC)), Answer::Emptied(WIRES));
    assert_eq!(
        over(stating(ASKER, WireModes::NONE)),
        Answer::Emptied(WIRES)
    );
    assert_eq!(over(none_of(plain(ASKER))), Answer::Emptied(SUBSET_HINT));
    assert_eq!(
        over(none_of(stating(ASKER, GRPC))),
        Answer::Emptied(SUBSET_HINT)
    );
}

/// Where the gateway dials no worker of the list nothing is shed here,
/// whatever its wires and its hint: the decision is one over no worker.
#[test]
fn a_gateway_that_dials_no_worker_of_the_list_decides_over_no_worker() {
    let reach = [local(OTHER, HTTP), local(OTHER, HTTP)];
    let over = |asking: Asking| taken(&reach, asking, &[]);
    assert_eq!(over(plain(ASKER)), Answer::Unreached);
    assert_eq!(over(stating(ASKER, GRPC)), Answer::Unreached);
    assert_eq!(over(none_of(plain(ASKER))), Answer::Unreached);
    // A list of no worker: every gateway takes all of it, and a hint of 0
    // finds no worker to shed.
    assert_eq!(taken(&[], plain(ASKER), &[]), whole());
    assert_eq!(taken(&[], none_of(plain(ASKER)), &[]), Answer::Unreached);
}

/// A standing veto holds its worker's position back, and holds it for
/// good while its hold stands. The positions ascend whatever the order of
/// the vetoed workers' ids.
#[test]
fn a_standing_veto_holds_its_workers_position_back() {
    let reach = [any(HTTP), any(HTTP), any(HTTP), any(HTTP)];
    let vetoes = [(3, false), (2, true), (0, true)];
    assert_eq!(
        taken(&reach, plain(ASKER), &vetoes),
        held(None, &[0, 2, 3], &[0, 2])
    );
}

/// A veto on a worker that is no place says nothing.
#[test]
fn a_veto_on_a_worker_that_is_no_place_says_nothing() {
    let reach = [any(HTTP), local(OTHER, HTTP), any(GRPC), any(HTTP)];
    let vetoes = [(1, true), (2, false), (3, true)];
    assert_eq!(
        taken(&reach, stating(ASKER, HTTP), &vetoes),
        held(Some(&[0, 3]), &[3], &[3])
    );
}

/// A deciding thread asks frame after frame on the same buffers: a later
/// frame's answer holds nothing of an earlier frame's positions, where it
/// narrows too and where it does not.
#[test]
fn a_later_frames_places_hold_nothing_of_an_earlier_frames() {
    let mixed = ListReach::new([any(HTTP), any(GRPC), any(HTTP)]);
    let every = ListReach::new([any(HTTP), any(HTTP), any(HTTP)]);
    let vetoed = std::iter::once(StandingVeto {
        place: 2,
        held: true,
    });
    let mut buffers = GatewayPlaces::default();
    let first = buffers.taken(&mixed, stating(ASKER, HTTP), vetoed);
    assert_eq!(Answer::from(first), held(Some(&[0, 2]), &[2], &[2]));
    // Another gateway's frame over the same list: other places, no veto.
    let second = buffers.taken(&mixed, stating(OTHER, GRPC), std::iter::empty());
    assert_eq!(Answer::from(second), held(Some(&[1]), &[], &[]));
    let third = buffers.taken(&every, plain(ASKER), std::iter::empty());
    assert_eq!(Answer::from(third), whole());
}

/// Over a list its holder lends, a veto written through the door a
/// controller writes by holds its worker's position back. The veto names
/// its worker by the row's id, which the lent list's records state: the
/// store's reader finds the worker's place by it. And
/// the reach lent beside the list is of that list's places: a worker of
/// another role stands in neither.
#[test]
fn a_veto_holds_its_workers_position_back_over_a_lent_list() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let t0 = Instant::now();
    let row = |n: u32, role: Role, reach: Reach| {
        let key = format!("http://worker-{n}:8000");
        let stated = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        let written = objects.upsert(&store, stated, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let first = row(0, Role::Single, any(HTTP));
    row(1, Role::Prefill, any(HTTP));
    let second = row(2, Role::Single, local(ASKER, HTTP));
    let third = row(3, Role::Single, any(HTTP));

    let registry = objects.registry();
    let generation = registry.model_generation(MODEL).expect("a generation");
    let engine = engine("round_robin");
    let lent = objects.lent(&generation, Role::Single);
    let records = engine
        .members_of(lent)
        .records(engine.standing_spec(), engine.clock());
    assert_eq!(records.ids(), [first, second, third]);
    let reach = objects.reach(&generation, Role::Single);
    let stated = [any(HTTP), local(ASKER, HTTP), any(HTTP)];
    assert_eq!(reach, &ListReach::new(stated));

    let until = Some(t0 + Duration::from_secs(60));
    let holds = store.gateway_veto_noted(ASKER, third, until, until, false, t0);
    let doubts = store.gateway_veto_noted(OTHER, first, until, None, false, t0);
    assert_eq!((holds, doubts), (VetoWrite::Written, VetoWrite::Written));
    let standing = |gateway: GatewayId| -> Vec<StandingVeto> {
        store.with_snapshot(|world| {
            let vetoes = world.gateway_vetoes(gateway);
            vetoes.standing_among(records.by_id(), t0).collect()
        })
    };
    let mut buffers = GatewayPlaces::default();
    // The asking gateway dials all three, and its hold stands on the third.
    let vetoes = standing(ASKER).into_iter();
    let asker = buffers.taken(reach, plain(ASKER), vetoes);
    assert_eq!(Answer::from(asker), held(None, &[2], &[2]));
    // Another gateway does not dial the second, and doubts the first.
    let vetoes = standing(OTHER).into_iter();
    let other = buffers.taken(reach, plain(OTHER), vetoes);
    assert_eq!(Answer::from(other), held(Some(&[0, 2]), &[0], &[]));
}

/// A measurement for the Numbers table, not a check: what one ask costs,
/// in release under Callgrind, by the difference of two runs that differ
/// in their asks alone. The run is named in the environment,
/// `PLACES_COUNT=<form>:<workers>:<asks>`, and with none nothing is asked.
/// Three forms ask over a made list, their vetoes handed by place:
/// `whole`, a list nothing narrows; `wires`, a list whose every third
/// worker shares no wire with the gateway; `vetoed`, a whole list under
/// four standing vetoes. The others ask as a controller's decision does
/// ([`measure_over_a_lent_list`]): `lent`, with no veto in the store;
/// `lent-vetoed`, with the gateway's veto on four workers of the list;
/// `elsewhere`, with its veto on 64 workers of another model, and
/// `elsewhere-<n>` on `n` of them; `mixed` and `mixed-<n>`, with both.
/// Four ask round several gateways or worlds ([`measure_round`]): `miss`,
/// under two runs of one gateway in turn, and `two-gateways`, each run of
/// 64 vetoes on workers of another model; and `bound` and `past`, as many
/// gateways as a table holds joins and one more, two such vetoes each.
/// `ended` asks under two worlds in turn, between which another gateway's
/// veto ended and left the store's lists: the asking gateway's run stands.
/// A lent form asks by the road the environment names ([`Road`]).
#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn measure_one_ask() {
    let Some(run) = std::env::var_os("PLACES_COUNT") else {
        return;
    };
    let run = run.to_string_lossy();
    let mut named = run.split(':');
    let form = named.next().unwrap_or_default();
    let mut number = || named.next().and_then(|n| n.parse::<usize>().ok());
    let (workers, asks) = (number().expect("the workers"), number().expect("the asks"));
    // A form's vetoes on workers of another model: 64, or the form's own.
    let counted = form.rsplit_once('-');
    let counted = counted.and_then(|(form, count)| Some((form, count.parse::<usize>().ok()?)));
    let (form, elsewhere) = counted.unwrap_or((form, 64));
    match form {
        "lent" => return measure_over_a_lent_list(workers, asks, (0, 0)),
        "lent-vetoed" => return measure_over_a_lent_list(workers, asks, (4, 0)),
        "elsewhere" => return measure_over_a_lent_list(workers, asks, (0, elsewhere)),
        "mixed" => return measure_over_a_lent_list(workers, asks, (4, elsewhere)),
        "miss" => return measure_round(workers, asks, 64, (1, Turn::Moved)),
        "ended" => return measure_round(workers, asks, 64, (1, Turn::Ended)),
        "two-gateways" => return measure_round(workers, asks, 64, (2, Turn::None)),
        "bound" => return measure_round(workers, asks, 2, (JOINS, Turn::None)),
        "past" => return measure_round(workers, asks, 2, (JOINS + 1, Turn::None)),
        _ => {}
    }
    let reach = ListReach::new((0..workers).map(|at| {
        if form == "wires" && at % 3 == 2 {
            any(GRPC)
        } else {
            any(HTTP)
        }
    }));
    let vetoed = if form == "vetoed" { 4 } else { 0 };
    let vetoes: Vec<StandingVeto> = (0..vetoed)
        .map(|place| StandingVeto { place, held: false })
        .collect();
    let asking = stating(ASKER, HTTP);
    let mut buffers = GatewayPlaces::default();
    let mut read = 0;
    for _ in 0..asks {
        let reach = std::hint::black_box(&reach);
        if let Taken::Held(held) = buffers.taken(reach, asking, vetoes.iter().copied()) {
            read += held.places.map_or(workers, <[u32]>::len) + held.stalled.len();
        }
    }
    assert_eq!(std::hint::black_box(read) % asks.max(1), 0);
}

/// The road a lent form of [`measure_one_ask`] asks by, named in the
/// environment (`PLACES_ROAD`): as a decision asks
/// ([`GatewayPlaces::taken_under`]) where it names none; `join`, the join
/// made at each ask, as a decision did before a thread kept its joins.
#[derive(Clone, Copy)]
enum Road {
    Decision,
    Join,
}

impl Road {
    fn named() -> Self {
        match std::env::var("PLACES_ROAD").as_deref() {
            Ok("join") => Self::Join,
            _ => Self::Decision,
        }
    }

    /// One ask by this road, over `list` and its `reach`.
    #[inline(always)]
    fn taken<'a>(
        self,
        (buffers, joins): (&'a mut GatewayPlaces, &mut Joins),
        (list, reach): (Listed<'_>, &ListReach),
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        now: Instant,
    ) -> Taken<'a> {
        match self {
            Self::Decision => buffers.taken_under(joins, reach, asking, vetoes, list, now),
            Self::Join => buffers.taken(reach, asking, vetoes.standing_among(list.ids, now)),
        }
    }
}

/// A fleet for [`measure_one_ask`] as a controller's decision asks: a list
/// of `workers` workers its holder lends, and a store in which each of
/// `gateways` gateways, numbered from [`ASKER`], holds a standing veto on
/// `own` workers of the list and on `elsewhere` workers of another model,
/// which the list does not hold. An id is the fingerprint of a worker's
/// key, so the other model's ids stand anywhere among the list's. `asks`
/// is handed the store, the list and its reach.
fn over_a_lent_list(
    workers: usize,
    (own, elsewhere): (usize, usize),
    gateways: usize,
    asks: impl FnOnce(&MemoryStore, Listed<'_>, &ListReach, &[WorkerId]),
) {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let t0 = Instant::now();
    let row = |model: &str, n: usize| {
        let key = format!("http://{model}-{n}:8000");
        let stated = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: HTTP,
            ..WorkerFacts::default()
        };
        let written = objects.upsert(&store, stated, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let listed: Vec<WorkerId> = (0..workers).map(|n| row(MODEL, n)).collect();
    let others: Vec<WorkerId> = (0..elsewhere).map(|n| row("model-b", n)).collect();
    let until = Some(t0 + Duration::from_secs(3_600));
    for gateway in (ASKER.0..).take(gateways).map(GatewayId) {
        for &id in listed.iter().take(own).chain(&others) {
            let written = store.gateway_veto_noted(gateway, id, until, None, false, t0);
            assert_eq!(written, VetoWrite::Written);
        }
    }

    let registry = objects.registry();
    let generation = registry.model_generation(MODEL).expect("a generation");
    let engine = engine("round_robin");
    let lent = objects.lent(&generation, Role::Single);
    let records = engine
        .members_of(lent)
        .records(engine.standing_spec(), engine.clock());
    assert_eq!(records.ids().len(), workers);
    let reach = objects.reach(&generation, Role::Single);
    let list = Listed {
        of: &generation,
        ids: records.by_id(),
    };
    asks(&store, list, reach, &others);
}

/// [`measure_one_ask`] as a controller's decision asks: over a list its
/// holder lends, the gateway's vetoes lent by the store's world at each
/// ask and read by the road the environment names ([`Road`]). The gateway
/// holds a standing veto on `own` workers of the list and on `elsewhere`
/// workers of another model.
fn measure_over_a_lent_list(workers: usize, asks: usize, (own, elsewhere): (usize, usize)) {
    over_a_lent_list(workers, (own, elsewhere), 1, |store, list, reach, _| {
        let now = Instant::now();
        let world = store.snapshot();
        let asking = stating(ASKER, HTTP);
        let (mut buffers, mut joins) = (GatewayPlaces::default(), Joins::default());
        let road = Road::named();
        let mut read = 0;
        for _ in 0..asks {
            let world = std::hint::black_box(&world);
            let vetoes = world.gateway_vetoes(ASKER);
            let tables = (&mut buffers, &mut joins);
            let taken = road.taken(tables, (list, reach), asking, vetoes, now);
            if let Taken::Held(held) = taken {
                read += held.places.map_or(workers, <[u32]>::len) + held.stalled.len();
            }
        }
        // Each answer names the whole list and the list's own vetoed workers.
        assert_eq!(
            std::hint::black_box(read),
            asks * (workers + own.min(workers))
        );
    });
}

/// What the two worlds of a round differ by ([`measure_round`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Turn {
    /// Nothing: the asks go under one world.
    None,
    /// The asking gateway's run: one veto's end moves.
    Moved,
    /// Another gateway's veto, which ended and left the store's lists.
    /// The asking gateway's run stands.
    Ended,
}

/// [`measure_over_a_lent_list`] with its asks going round: each of
/// `gateways` gateways holds a standing veto on `elsewhere` workers of
/// another model, and the asks go round the gateways. With a `turn` they
/// go under two worlds in turn. Where the gateway's run moved between
/// them, each ask finds the join of the other run and makes its own.
/// Where another gateway's veto ended, the two hold one run of the asking
/// gateway, and each ask reads its join.
fn measure_round(workers: usize, asks: usize, elsewhere: usize, (gateways, turn): (usize, Turn)) {
    over_a_lent_list(
        workers,
        (0, elsewhere),
        gateways,
        |store, list, reach, others| {
            let now = Instant::now();
            let older = match turn {
                Turn::Ended => {
                    // A gateway that never asks vetoes for a millisecond.
                    let other = GatewayId(ASKER.0 + 1);
                    let ends = now + Duration::from_millis(1);
                    let written =
                        store.gateway_veto_noted(other, others[0], Some(ends), None, false, now);
                    assert_eq!(written, VetoWrite::Written);
                    let older = store.snapshot();
                    while Instant::now() <= ends {
                        std::thread::yield_now();
                    }
                    let key = String::from("http://spare:8000");
                    let spare = WorkerFacts {
                        key: key.clone(),
                        engine: key,
                        incarnation: 1,
                        role: Role::Single,
                        models: vec![String::from("model-c")],
                        dp_size: 1,
                        wire_modes: HTTP,
                        ..WorkerFacts::default()
                    };
                    // A member joins and leaves: its leave lets the ended veto go.
                    let spare = store.upsert(spare).id();
                    let revision = store.row(spare).expect("the row").revision;
                    store.remove(spare, revision).expect("removed");
                    let left = store.snapshot().gateway_vetoes(other).is_none();
                    assert!(left, "the ended veto left the store's lists");
                    older
                }
                Turn::None | Turn::Moved => store.snapshot(),
            };
            if turn == Turn::Moved {
                // One veto's end moves: another run of the same vetoes.
                let until = Some(now + Duration::from_secs(7_200));
                let written = store.gateway_veto_noted(ASKER, others[0], until, None, false, now);
                assert_eq!(written, VetoWrite::Written);
            }
            let turning = turn != Turn::None;
            let worlds = [older, store.snapshot()];
            let askers: Vec<Asking> = (ASKER.0..)
                .take(gateways)
                .map(|gateway| stating(GatewayId(gateway), HTTP))
                .collect();
            let (mut buffers, mut joins) = (GatewayPlaces::default(), Joins::default());
            let road = Road::named();
            let mut read = 0;
            let (mut asker, mut under) = (0, 0);
            for _ in 0..asks {
                let world = std::hint::black_box(&worlds[under]);
                let asking = askers[asker];
                let vetoes = world.gateway_vetoes(asking.gateway);
                let tables = (&mut buffers, &mut joins);
                let taken = road.taken(tables, (list, reach), asking, vetoes, now);
                if let Taken::Held(held) = taken {
                    read += held.places.map_or(workers, <[u32]>::len) + held.stalled.len();
                }
                asker = if asker + 1 == askers.len() {
                    0
                } else {
                    asker + 1
                };
                under = usize::from(turning && under == 0);
            }
            // Each answer names the whole list.
            assert_eq!(std::hint::black_box(read), asks * workers);
        },
    );
}
