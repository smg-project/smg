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

mod cache;
mod joins;

fn engine(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    InProcess::new(AppliedSpec::validate(&document).expect("it validates"))
}

fn any(wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Any,
        tls: false,
    }
}

fn local(gateway: GatewayId, wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Gateway(gateway),
        tls: false,
    }
}

fn plain(gateway: GatewayId) -> Asking {
    Asking {
        gateway,
        wires: None,
        subset: None,
        dials_tls: false,
    }
}

fn with_tls(asking: Asking) -> Asking {
    Asking {
        dials_tls: true,
        ..asking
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

fn held(places: Option<&[u32]>, stalled: &[u32], held: &[u32]) -> Answer {
    Answer::Held {
        places: places.map(<[u32]>::to_vec),
        stalled: stalled.to_vec(),
        held: held.to_vec(),
    }
}

fn whole() -> Answer {
    held(None, &[], &[])
}

/// Vetoes pair a list position with whether the hold still stands.
fn taken(reach: &[Reach], asking: Asking, vetoes: &[(u32, bool)]) -> Answer {
    let reach = ListReach::new(reach.iter().copied());
    let vetoes = vetoes
        .iter()
        .map(|&(place, held)| StandingVeto { place, held });
    let mut buffers = GatewayPlaces::default();
    buffers.taken(&reach, asking, vetoes).into()
}

#[test]
fn nothing_narrows_a_list_every_gateway_dials_whole() {
    let reach = [any(HTTP), any(HTTP.union(GRPC)), any(HTTP)];
    assert_eq!(taken(&reach, plain(ASKER), &[]), whole());
    assert_eq!(taken(&reach, stating(ASKER, HTTP), &[]), whole());
    assert_eq!(
        taken(&reach, stating(ASKER, HTTP.union(GRPC)), &[]),
        whole()
    );
    let some_of = Asking {
        subset: Some(1),
        ..plain(ASKER)
    };
    assert_eq!(taken(&reach, some_of, &[]), whole());
}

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
    // Omitting gateway wires leaves even a worker with no wires eligible here.
    assert_eq!(taken(&reach, plain(ASKER), &[]), whole());
    let mixed = [any(HTTP), local(OTHER, GRPC), any(GRPC)];
    assert_eq!(
        taken(&mixed, stating(ASKER, HTTP), &[]),
        held(Some(&[0]), &[], &[])
    );
}

/// If any worker is reachable, a zero hint takes precedence over wires. Stating only unknown
/// wires matches no worker, unlike omitting wires.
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

/// Without a reachable worker, neither wires nor a zero hint cause a shed here.
#[test]
fn a_gateway_that_dials_no_worker_of_the_list_decides_over_no_worker() {
    let reach = [local(OTHER, HTTP), local(OTHER, HTTP)];
    let over = |asking: Asking| taken(&reach, asking, &[]);
    assert_eq!(over(plain(ASKER)), Answer::Unreached);
    assert_eq!(over(stating(ASKER, GRPC)), Answer::Unreached);
    assert_eq!(over(none_of(plain(ASKER))), Answer::Unreached);
    assert_eq!(taken(&[], plain(ASKER), &[]), whole());
    assert_eq!(taken(&[], none_of(plain(ASKER)), &[]), Answer::Unreached);
}

#[test]
fn a_standing_veto_holds_its_workers_position_back() {
    let reach = [any(HTTP), any(HTTP), any(HTTP), any(HTTP)];
    let vetoes = [(3, false), (2, true), (0, true)];
    assert_eq!(
        taken(&reach, plain(ASKER), &vetoes),
        held(None, &[0, 2, 3], &[0, 2])
    );
}

#[test]
fn a_veto_on_a_worker_that_is_no_place_says_nothing() {
    let reach = [any(HTTP), local(OTHER, HTTP), any(GRPC), any(HTTP)];
    let vetoes = [(1, true), (2, false), (3, true)];
    assert_eq!(
        taken(&reach, stating(ASKER, HTTP), &vetoes),
        held(Some(&[0, 3]), &[3], &[3])
    );
}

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
    let second = buffers.taken(&mixed, stating(OTHER, GRPC), std::iter::empty());
    assert_eq!(Answer::from(second), held(Some(&[1]), &[], &[]));
    let third = buffers.taken(&every, plain(ASKER), std::iter::empty());
    assert_eq!(Answer::from(third), whole());
}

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
    let vetoes = standing(ASKER).into_iter();
    let asker = buffers.taken(reach, plain(ASKER), vetoes);
    assert_eq!(Answer::from(asker), held(None, &[2], &[2]));
    let vetoes = standing(OTHER).into_iter();
    let other = buffers.taken(reach, plain(OTHER), vetoes);
    assert_eq!(Answer::from(other), held(Some(&[0, 2]), &[0], &[]));
}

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
    let reach = ListReach::new((0..workers).map(|at| match form {
        "wires" if at % 3 == 2 => any(GRPC),
        "local-owner" | "local-foreign" if at % 3 == 2 => local(OTHER, HTTP),
        "local-owner" | "local-foreign" if at % 3 == 1 => local(ASKER, HTTP),
        _ => any(HTTP),
    }));
    let vetoed = if form == "vetoed" { 4 } else { 0 };
    let vetoes: Vec<StandingVeto> = (0..vetoed)
        .map(|place| StandingVeto { place, held: false })
        .collect();
    let asking = match form {
        "local-owner" => plain(ASKER),
        "local-foreign" => plain(GatewayId(3)),
        _ => stating(ASKER, HTTP),
    };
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

    #[inline(always)]
    fn taken<'a>(
        self,
        (buffers, joins): (&'a mut GatewayPlaces, &mut Joins),
        (list, reach): (Listed<'_>, &'a ListReach),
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
        assert_eq!(
            std::hint::black_box(read),
            asks * (workers + own.min(workers))
        );
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Turn {
    None,
    Moved,
    Ended,
}

fn measure_round(workers: usize, asks: usize, elsewhere: usize, (gateways, turn): (usize, Turn)) {
    over_a_lent_list(
        workers,
        (0, elsewhere),
        gateways,
        |store, list, reach, others| {
            let now = Instant::now();
            let older = match turn {
                Turn::Ended => {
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
            assert_eq!(std::hint::black_box(read), asks * workers);
        },
    );
}

#[test]
fn non_tls_views_are_precomputed_per_generation_and_borrowed_without_scanning() {
    use std::ptr;

    let mut frame = Checked::new(proto::DecideRequest {
        request_id: vec![1],
        facts: Some(proto::RequestFacts {
            model: MODEL.to_owned(),
            ..proto::RequestFacts::default()
        }),
        ..proto::DecideRequest::default()
    })
    .expect("valid frame");
    assert!(!Asking::of(ASKER, &frame).dials_tls);
    frame.say_dials_tls();
    assert!(Asking::of(ASKER, &frame).dials_tls);

    let _ = ListReach::take_wire_index_builds();
    let reach = ListReach::new([any(GRPC).with_tls(true), any(HTTP), any(GRPC)]);
    assert!(reach.non_tls_addr().is_some());
    assert!(reach.is_staged());
    assert!(ListReach::take_wire_index_builds() >= 1);

    let (mut first, mut second) = (GatewayPlaces::default(), GatewayPlaces::default());
    let Taken::Held(a) = first.taken(&reach, plain(ASKER), std::iter::empty()) else {
        panic!("expected non-TLS narrowed places");
    };
    let Taken::Held(b) = second.taken(&reach, plain(OTHER), std::iter::empty()) else {
        panic!("expected non-TLS narrowed places");
    };
    let (a, b) = (a.places.expect("narrowed"), b.places.expect("narrowed"));
    assert_eq!(a, &[1, 2]);
    assert_eq!(b, &[1, 2]);
    assert!(
        ptr::eq(a.as_ptr(), b.as_ptr()),
        "repeated non-TLS asks must borrow one precomputed generation slice"
    );
    assert_eq!((first.undialed(), second.undialed()), (1, 1));

    let Taken::Held(grpc_a) = first.taken(&reach, stating(ASKER, GRPC), std::iter::empty()) else {
        panic!("expected non-TLS GRPC places");
    };
    let Taken::Held(grpc_b) = second.taken(&reach, stating(OTHER, GRPC), std::iter::empty()) else {
        panic!("expected non-TLS GRPC places");
    };
    let (grpc_a, grpc_b) = (
        grpc_a.places.expect("narrowed"),
        grpc_b.places.expect("narrowed"),
    );
    assert_eq!(grpc_a, &[2]);
    assert!(ptr::eq(grpc_a.as_ptr(), grpc_b.as_ptr()));
    assert_eq!(first.undialed(), 2);

    assert_eq!(
        Answer::from(first.taken(&reach, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&[1]), &[], &[])
    );
    assert_eq!(first.undialed(), 2);
    assert_eq!(
        Answer::from(first.taken(&reach, with_tls(plain(ASKER)), std::iter::empty())),
        whole()
    );
    assert_eq!(first.undialed(), 0);
    assert_eq!(
        Answer::from(first.taken(&reach, with_tls(stating(ASKER, GRPC)), std::iter::empty())),
        held(Some(&[0, 2]), &[], &[])
    );
    assert_eq!(first.undialed(), 1);
    assert_eq!(
        (ListReach::take_wire_index_builds(), reach.takes_calls()),
        (0, 0),
        "request path must not build wire indexes or scan workers"
    );

    let all_tls = ListReach::new([any(GRPC).with_tls(true)]);
    assert_eq!(
        Answer::from(first.taken(&all_tls, plain(ASKER), std::iter::empty())),
        Answer::Emptied(WIRES)
    );
    assert_eq!(first.undialed(), 1);
    assert_eq!(
        Answer::from(first.taken(&all_tls, with_tls(plain(ASKER)), std::iter::empty())),
        whole()
    );

    let mixed_local = ListReach::new([
        any(GRPC).with_tls(true),
        local(ASKER, GRPC).with_tls(true),
        local(ASKER, GRPC),
        any(HTTP),
        local(OTHER, GRPC),
    ]);
    assert_eq!(
        Answer::from(first.taken(&mixed_local, plain(ASKER), std::iter::empty())),
        held(Some(&[2, 3]), &[], &[])
    );
    assert_eq!(first.undialed(), 2);
    assert_eq!(
        Answer::from(first.taken(&mixed_local, stating(ASKER, GRPC), std::iter::empty())),
        held(Some(&[2]), &[], &[])
    );
    assert_eq!(first.undialed(), 3);
    assert_eq!(
        Answer::from(first.taken(&mixed_local, plain(GatewayId(99)), std::iter::empty())),
        held(Some(&[3]), &[], &[])
    );
    assert_eq!(first.undialed(), 1);
    assert_eq!(
        Answer::from(first.taken(&mixed_local, with_tls(plain(ASKER)), std::iter::empty())),
        held(Some(&[0, 1, 2, 3]), &[], &[])
    );
    assert_eq!(first.undialed(), 0);

    let foreign_tls = ListReach::new([local(OTHER, GRPC).with_tls(true)]);
    assert_eq!(
        Answer::from(first.taken(&foreign_tls, plain(ASKER), std::iter::empty())),
        Answer::Unreached
    );
    assert_eq!(first.undialed(), 0);
    assert_eq!(
        Answer::from(first.taken(&foreign_tls, plain(OTHER), std::iter::empty())),
        Answer::Emptied(WIRES)
    );
    assert_eq!(first.undialed(), 1);
}

#[test]
fn joins_cache_separates_non_tls_and_tls_veto_views_for_one_gateway() {
    use smg_worker::registry::Generation;

    let now = Instant::now();
    let until = Some(now + Duration::from_secs(60));
    let store = MemoryStore::new();
    let tls_id = store
        .upsert(WorkerFacts {
            key: "grpcs://tls:50051".to_owned(),
            engine: "grpcs://tls:50051".to_owned(),
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: GRPC,
            ..WorkerFacts::default()
        })
        .id();
    let plain_id = store
        .upsert(WorkerFacts {
            key: "grpc://plain:50051".to_owned(),
            engine: "grpc://plain:50051".to_owned(),
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: GRPC,
            ..WorkerFacts::default()
        })
        .id();
    assert_eq!(
        store.gateway_veto_noted(ASKER, tls_id, until, until, false, now),
        VetoWrite::Written
    );
    assert_eq!(
        store.gateway_veto_noted(ASKER, plain_id, until, None, false, now),
        VetoWrite::Written
    );
    let world = store.snapshot();
    let vetoes = world.gateway_vetoes(ASKER);
    let members = Arc::new(Members::of(Arc::new([])));
    let mut ids = vec![(tls_id, 0), (plain_id, 1)];
    ids.sort_unstable_by_key(|&(id, _)| id);
    let list = Listed {
        of: &members,
        ids: &ids,
    };
    let reach = ListReach::new([any(GRPC).with_tls(true), any(GRPC)]);
    let (mut buffers, mut joins) = (GatewayPlaces::default(), Joins::default());

    for _ in 0..3 {
        let non_tls = buffers.taken_under(&mut joins, &reach, plain(ASKER), vetoes, list, now);
        assert_eq!(Answer::from(non_tls), held(Some(&[1]), &[1], &[]));
        let tls = buffers.taken_under(
            &mut joins,
            &reach,
            with_tls(plain(ASKER)),
            vetoes,
            list,
            now,
        );
        assert_eq!(Answer::from(tls), held(None, &[0, 1], &[0]));
    }
    assert_eq!(
        joins.made, 2,
        "one cached join per TLS capability without collision"
    );
}

#[test]
fn mixed_http_grpc_rank_with_https_engine_is_excluded_from_non_tls_gateway() {
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry));
    let store = MemoryStore::new();
    objects.upsert(
        &store,
        WorkerFacts {
            key: "grpcs://10.0.0.20:50051@0".to_owned(),
            engine: "https://10.0.0.20:50051".to_owned(),
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_rank: 0,
            dp_size: 2,
            wire_modes: HTTP.union(GRPC),
            ..WorkerFacts::default()
        },
        Registrant::Control,
    );
    objects.upsert(
        &store,
        WorkerFacts {
            key: "grpc://10.0.0.21:50051@0".to_owned(),
            engine: "grpc://10.0.0.21:50051".to_owned(),
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_rank: 0,
            dp_size: 2,
            wire_modes: GRPC,
            ..WorkerFacts::default()
        },
        Registrant::Control,
    );
    let gen = registry.model_generation(MODEL).expect("model generation");
    let reach = objects.reach(&gen, Role::Single);
    let workers = objects.lent(&gen, Role::Single).workers;
    let plain_pos = workers
        .iter()
        .position(|w| w.url() == "grpc://10.0.0.21:50051@0")
        .expect("plain rank") as u32;

    let mut buffers = GatewayPlaces::default();
    let Taken::Held(held) = buffers.taken(reach, plain(ASKER), std::iter::empty()) else {
        panic!("expected non-TLS gateway view to narrow out mixed HTTP|GRPC https:// rank");
    };
    assert_eq!(
        held.places,
        Some([plain_pos].as_slice()),
        "mixed HTTP|GRPC https:// rank must be excluded from non-TLS gateway"
    );
    assert_eq!(buffers.undialed(), 1);
    assert_eq!(
        Answer::from(buffers.taken(reach, with_tls(plain(ASKER)), std::iter::empty())),
        whole()
    );
}
