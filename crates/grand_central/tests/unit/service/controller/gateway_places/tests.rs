use std::{
    ptr,
    sync::{Arc, Barrier},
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

fn engine(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    InProcess::new(AppliedSpec::validate(&document).expect("it validates"))
}

fn any(wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Any,
    }
}

fn local(gateway: GatewayId, wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Gateway(gateway),
    }
}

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

#[test]
fn repeated_wire_filter_reuses_the_lists_cached_places() {
    let reach = ListReach::new([any(HTTP), any(GRPC), any(HTTP), any(HTTP.union(GRPC))]);
    let prebuilt = reach
        .published_wire_slice(None, HTTP)
        .expect("HTTP slice must be built at generation publication");
    assert_eq!(prebuilt, &[0, 2, 3]);

    let (mut first, mut second) = (GatewayPlaces::default(), GatewayPlaces::default());
    let Taken::Held(a) = first.taken(&reach, stating(ASKER, HTTP), std::iter::empty()) else {
        panic!("expected narrowed places");
    };
    let Taken::Held(b) = second.taken(&reach, stating(OTHER, HTTP), std::iter::empty()) else {
        panic!("expected narrowed places");
    };
    let (a, b) = (a.places.expect("narrowed"), b.places.expect("narrowed"));
    assert_eq!(a, &[0, 2, 3]);
    assert_eq!(b, &[0, 2, 3]);
    assert!(
        ptr::eq(a.as_ptr(), prebuilt.as_ptr()),
        "first wire-filtered ask must borrow the slice built at generation publication"
    );
    assert!(
        ptr::eq(a.as_ptr(), b.as_ptr()),
        "repeated wire-filtered asks must borrow the cached list projection"
    );
    assert_eq!(first.undialed(), 1);
    assert_eq!(second.undialed(), 1);
    assert_eq!(reach.takes_calls(), 0);

    let Taken::Held(superset) = first.taken(
        &reach,
        stating(ASKER, HTTP.union(WireModes::ZMQ)),
        std::iter::empty(),
    ) else {
        panic!("expected narrowed places for HTTP|ZMQ");
    };
    assert!(ptr::eq(
        superset.places.expect("narrowed").as_ptr(),
        prebuilt.as_ptr()
    ));

    for id in 10..510 {
        let taken = first.taken(&reach, stating(GatewayId(id), HTTP), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 2, 3]), &[], &[]));
        assert_eq!(first.undialed(), 1);
    }
    assert_eq!(
        reach.takes_calls(),
        0,
        "gateway churn adds no worker-metadata read"
    );
    assert_eq!(
        Answer::from(first.taken(&reach, none_of(stating(ASKER, HTTP)), std::iter::empty())),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!(first.undialed(), 0);
    assert_eq!(reach.takes_calls(), 0, "subset_hint=0 stays O(1)");
}

#[test]
fn repeated_host_local_filter_reuses_cached_places_for_owner_and_foreign() {
    let reach = ListReach::new([
        any(HTTP),
        local(OTHER, HTTP),
        local(ASKER, HTTP),
        any(GRPC),
        any(HTTP),
    ]);
    let prebuilt_any_http = reach
        .published_wire_slice(None, HTTP)
        .expect("shared HTTP slice must be built at generation publication");
    assert_eq!(prebuilt_any_http, &[0, 4]);

    let (mut first, mut second) = (GatewayPlaces::default(), GatewayPlaces::default());
    let Taken::Held(owner_a) = first.taken(&reach, plain(ASKER), std::iter::empty()) else {
        panic!("expected owner places");
    };
    let Taken::Held(owner_b) = second.taken(&reach, plain(ASKER), std::iter::empty()) else {
        panic!("expected owner places");
    };
    let (owner_a, owner_b) = (
        owner_a.places.expect("narrowed owner"),
        owner_b.places.expect("narrowed owner"),
    );
    assert_eq!(owner_a, &[0, 2, 3, 4]);
    assert!(
        ptr::eq(owner_a.as_ptr(), owner_b.as_ptr()),
        "repeated owner asks must reuse the cached list projection"
    );
    assert_eq!((reach.merges(), reach.takes_calls()), (1, 0));

    for _ in 0..100 {
        let taken = first.taken(&reach, plain(ASKER), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 2, 3, 4]), &[], &[]));
    }
    assert_eq!((reach.merges(), reach.takes_calls()), (1, 0));

    let Taken::Held(foreign_a) = first.taken(&reach, plain(GatewayId(3)), std::iter::empty())
    else {
        panic!("expected foreign places");
    };
    let Taken::Held(foreign_b) = second.taken(&reach, plain(GatewayId(99)), std::iter::empty())
    else {
        panic!("expected foreign places");
    };
    let (foreign_a, foreign_b) = (
        foreign_a.places.expect("narrowed foreign"),
        foreign_b.places.expect("narrowed foreign"),
    );
    assert_eq!(foreign_a, &[0, 3, 4]);
    assert!(
        ptr::eq(foreign_a.as_ptr(), foreign_b.as_ptr()),
        "foreign gateways must share one cached projection"
    );
    let Taken::Held(foreign_http) =
        first.taken(&reach, stating(GatewayId(3), HTTP), std::iter::empty())
    else {
        panic!("expected foreign HTTP places");
    };
    assert!(ptr::eq(
        foreign_http.places.expect("narrowed").as_ptr(),
        prebuilt_any_http.as_ptr()
    ));
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (1, 0),
        "foreign borrows pre-indexed Any slices"
    );

    for id in 100..1_100 {
        let taken = first.taken(&reach, plain(GatewayId(id)), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 3, 4]), &[], &[]));
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (1, 0),
        "foreign gateway churn adds no merges or worker reads"
    );
    assert_eq!(reach.local_cache_stats(), (1, 4));

    let emptied = first.taken(&reach, stating(ASKER, WireModes::ZMQ), std::iter::empty());
    assert_eq!(Answer::from(emptied), Answer::Emptied(WIRES));
    assert_eq!(first.undialed(), 4);
    let emptied_again = second.taken(&reach, stating(ASKER, WireModes::ZMQ), std::iter::empty());
    assert_eq!(Answer::from(emptied_again), Answer::Emptied(WIRES));
    assert_eq!(second.undialed(), 4);
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (1, 0),
        "unmatched wire mask empties without walking or merging"
    );

    let vetoes = [
        StandingVeto {
            place: 1,
            held: true,
        },
        StandingVeto {
            place: 2,
            held: false,
        },
        StandingVeto {
            place: 3,
            held: true,
        },
    ];
    let narrowed = first.taken(&reach, stating(ASKER, HTTP), vetoes.into_iter());
    assert_eq!(Answer::from(narrowed), held(Some(&[0, 2, 4]), &[2], &[]));
    assert_eq!(first.undialed(), 1);
}

#[test]
fn generation_change_rebuilds_cache_and_drops_old_generation() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |n: u32, reach: Reach| {
        let key = format!("http://worker-{n}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    upsert(0, any(HTTP));
    upsert(1, any(GRPC));
    upsert(2, local(ASKER, HTTP));

    let gen1 = objects
        .registry()
        .model_generation(MODEL)
        .expect("generation 1");
    let weak_gen1 = Arc::downgrade(&gen1);
    let mut buffers = GatewayPlaces::default();
    let reach1 = objects.reach(&gen1, Role::Single);
    let expected_gen1_any_http: Vec<u32> = (0_u32..)
        .zip(objects.lent(&gen1, Role::Single).workers.iter())
        .filter(|(_, worker)| worker.url().ends_with("worker-0:8000"))
        .map(|(place, _)| place)
        .collect();
    let prebuilt_gen1 = reach1
        .published_wire_slice(None, HTTP)
        .expect("gen1 shared HTTP slice must be built at generation publication");
    assert_eq!(prebuilt_gen1, expected_gen1_any_http.as_slice());

    let Taken::Held(f1) = buffers.taken(reach1, stating(OTHER, HTTP), std::iter::empty()) else {
        panic!("expected narrowed foreign gen1");
    };
    assert!(ptr::eq(
        f1.places.expect("narrowed").as_ptr(),
        prebuilt_gen1.as_ptr()
    ));

    let expected_gen1: Vec<u32> = (0_u32..)
        .zip(objects.lent(&gen1, Role::Single).workers.iter())
        .filter(|(_, worker)| !worker.url().ends_with("worker-1:8000"))
        .map(|(place, _)| place)
        .collect();
    let ptr1 = {
        let Taken::Held(h) = buffers.taken(reach1, stating(ASKER, HTTP), std::iter::empty()) else {
            panic!("expected narrowed gen1");
        };
        let slice = h.places.expect("narrowed");
        assert_eq!(slice, expected_gen1.as_slice());
        slice.as_ptr()
    };
    for _ in 0..20 {
        let Taken::Held(h) = buffers.taken(reach1, stating(ASKER, HTTP), std::iter::empty()) else {
            panic!("expected cached gen1");
        };
        assert_eq!(h.places.expect("narrowed").as_ptr(), ptr1);
    }
    assert_eq!((reach1.merges(), reach1.takes_calls()), (1, 0));

    // Worker 1 switches from gRPC to HTTP, publishing generation 2.
    upsert(1, any(HTTP));
    let gen2 = objects
        .registry()
        .model_generation(MODEL)
        .expect("generation 2");
    assert!(!Arc::ptr_eq(&gen1, &gen2));
    let reach2 = objects.reach(&gen2, Role::Single);
    assert_eq!(
        reach2.published_wire_slice(None, HTTP),
        None,
        "uniform bucket allocates no wire slice table"
    );
    let Taken::Held(h2) = buffers.taken(reach2, stating(ASKER, HTTP), std::iter::empty()) else {
        panic!("expected whole gen2 for owner");
    };
    assert_eq!(h2.places, None, "owner now takes every worker in gen2");
    assert_eq!(buffers.undialed(), 0);
    assert_eq!((reach2.merges(), reach2.takes_calls()), (0, 0));

    let expected_foreign: Vec<u32> = (0_u32..)
        .zip(objects.lent(&gen2, Role::Single).workers.iter())
        .filter(|(_, worker)| !worker.url().ends_with("worker-2:8000"))
        .map(|(place, _)| place)
        .collect();
    assert_eq!(expected_foreign.len(), 2);
    let Taken::Held(f2) = buffers.taken(reach2, stating(OTHER, HTTP), std::iter::empty()) else {
        panic!("expected foreign gen2");
    };
    assert_eq!(f2.places, Some(expected_foreign.as_slice()));
    assert_eq!((reach2.merges(), reach2.takes_calls()), (0, 0));
    for _ in 0..20 {
        let _ = buffers.taken(reach2, stating(ASKER, HTTP), std::iter::empty());
        let _ = buffers.taken(reach2, stating(OTHER, HTTP), std::iter::empty());
    }
    assert_eq!((reach2.merges(), reach2.takes_calls()), (0, 0));

    drop(gen1);
    assert!(
        weak_gen1.upgrade().is_none(),
        "old generation and its reach cache drop automatically"
    );
}

#[test]
fn local_cache_bounds_entries_and_places_under_owner_churn() {
    let mut workers = vec![any(HTTP), any(GRPC)];
    for gw in 1..=16_u64 {
        workers.push(local(GatewayId(gw), HTTP));
    }
    let reach = ListReach::new(workers).with_local_bounds(4, 10);
    let mut buffers = GatewayPlaces::default();

    for round in 0..3 {
        for gw in 1..=16_u64 {
            let taken = buffers.taken(&reach, stating(GatewayId(gw), HTTP), std::iter::empty());
            let expected = [0, u32::try_from(gw + 1).expect("fits u32")];
            assert_eq!(
                Answer::from(taken),
                held(Some(&expected), &[], &[]),
                "round {round} gw {gw}"
            );
            assert_eq!(buffers.undialed(), 1);
            let (entries, places) = reach.local_cache_stats();
            assert!(entries <= 4, "entries {entries} exceeded cap 4");
            assert!(places <= 10, "places {places} exceeded cap 10");
        }
    }

    let merges_before = reach.merges();
    for _ in 0..50 {
        let taken = buffers.taken(&reach, stating(GatewayId(16), HTTP), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 17]), &[], &[]));
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (merges_before, 0),
        "cached owner stays hot with zero extra merges or worker reads"
    );

    // An entry wider than max_places is answered uncached without disturbing existing entries.
    let tight = ListReach::new([
        any(HTTP),
        any(HTTP),
        any(HTTP),
        local(ASKER, HTTP),
        local(OTHER, HTTP),
    ])
    .with_local_bounds(4, 2);
    let taken = buffers.taken(&tight, plain(ASKER), std::iter::empty());
    assert_eq!(Answer::from(taken), held(Some(&[0, 1, 2, 3]), &[], &[]));
    assert_eq!(tight.local_cache_stats(), (0, 0));
}

#[test]
fn concurrent_callers_share_and_evict_cached_projections_safely() {
    let mixed = Arc::new(ListReach::new((0..64).map(|at| {
        if at % 3 == 0 {
            any(GRPC)
        } else {
            any(HTTP)
        }
    })));
    let expected_http: Vec<u32> = (0_u32..64).filter(|at| at % 3 != 0).collect();
    let expected_grpc: Vec<u32> = (0_u32..64).filter(|at| at % 3 == 0).collect();
    let http_prebuilt = mixed
        .published_wire_slice(None, HTTP)
        .expect("HTTP slice must be built at generation publication");
    let grpc_prebuilt = mixed
        .published_wire_slice(None, GRPC)
        .expect("GRPC slice must be built at generation publication");
    assert_eq!(http_prebuilt, expected_http.as_slice());
    assert_eq!(grpc_prebuilt, expected_grpc.as_slice());
    let (http_addr, grpc_addr) = (http_prebuilt.as_ptr().addr(), grpc_prebuilt.as_ptr().addr());

    let start = Arc::new(Barrier::new(8));
    std::thread::scope(|scope| {
        for tid in 0..8_u64 {
            let reach = Arc::clone(&mixed);
            let start = Arc::clone(&start);
            let expected_http = &expected_http;
            let expected_grpc = &expected_grpc;
            scope.spawn(move || {
                let mut buffers = GatewayPlaces::default();
                start.wait();
                for iter_idx in 0..200_u64 {
                    let gw = GatewayId(1 + ((tid + iter_idx) % 64));
                    let (wires, want, want_addr, undialed) = if (tid + iter_idx) % 2 == 0 {
                        (
                            HTTP,
                            expected_http.as_slice(),
                            http_addr,
                            expected_grpc.len() as u64,
                        )
                    } else {
                        (
                            GRPC,
                            expected_grpc.as_slice(),
                            grpc_addr,
                            expected_http.len() as u64,
                        )
                    };
                    let Taken::Held(h) =
                        buffers.taken(&reach, stating(gw, wires), std::iter::empty())
                    else {
                        panic!("expected narrowed places");
                    };
                    let got = h.places.expect("narrowed");
                    assert_eq!(got, want);
                    assert_eq!(got.as_ptr().addr(), want_addr);
                    assert_eq!(buffers.undialed(), undialed);
                }
            });
        }
    });
    assert_eq!(
        mixed.takes_calls(),
        0,
        "concurrent mixed-wire callers read only prebuilt generation slices"
    );

    let mut local_workers = vec![any(HTTP), any(GRPC)];
    for gw in 1..=12_u64 {
        local_workers.push(local(GatewayId(gw), HTTP));
    }
    let local_reach = Arc::new(ListReach::new(local_workers).with_local_bounds(6, 24));
    let start = Arc::new(Barrier::new(8));
    std::thread::scope(|scope| {
        for tid in 0..8_u64 {
            let reach = Arc::clone(&local_reach);
            let start = Arc::clone(&start);
            scope.spawn(move || {
                let mut buffers = GatewayPlaces::default();
                start.wait();
                for step in 0..200_u64 {
                    let gw = GatewayId(1 + ((tid * 7 + step) % 20));
                    let taken = buffers.taken(&reach, stating(gw, HTTP), std::iter::empty());
                    if gw.0 <= 12 {
                        let expected = [0, u32::try_from(gw.0 + 1).expect("fits u32")];
                        assert_eq!(Answer::from(taken), held(Some(&expected), &[], &[]));
                    } else {
                        assert_eq!(Answer::from(taken), held(Some(&[0]), &[], &[]));
                    }
                    assert_eq!(buffers.undialed(), 1);
                }
            });
        }
    });
    let (entries, places) = local_reach.local_cache_stats();
    assert!(entries <= 6 && places <= 24);
}

#[test]
fn alternating_owners_beside_large_any_pool_do_not_thrash_cache() {
    let mut workers = vec![any(HTTP); 32_768];
    workers.push(local(ASKER, HTTP));
    workers.push(local(OTHER, HTTP));
    let reach = ListReach::new(workers);
    assert_eq!(reach.published_wire_slice(None, HTTP), None);
    let mut buffers = GatewayPlaces::default();

    let (asker_ptr, other_ptr) = {
        let Taken::Held(a) = buffers.taken(&reach, plain(ASKER), std::iter::empty()) else {
            panic!("expected narrowed places for ASKER");
        };
        let a_places = a.places.expect("narrowed");
        assert_eq!(a_places.len(), 32_769);
        assert_eq!(a_places.last(), Some(&32_768));
        let a_ptr = a_places.as_ptr();
        assert_eq!(buffers.undialed(), 0);

        let Taken::Held(b) = buffers.taken(&reach, plain(OTHER), std::iter::empty()) else {
            panic!("expected narrowed places for OTHER");
        };
        let b_places = b.places.expect("narrowed");
        assert_eq!(b_places.len(), 32_769);
        assert_eq!(b_places.last(), Some(&32_769));
        let b_ptr = b_places.as_ptr();
        assert_eq!(buffers.undialed(), 0);
        (a_ptr, b_ptr)
    };

    for _ in 0..20 {
        let Taken::Held(a) = buffers.taken(&reach, plain(ASKER), std::iter::empty()) else {
            panic!("expected cached ASKER");
        };
        let a_places = a.places.expect("narrowed");
        assert_eq!(a_places.len(), 32_769);
        assert_eq!(a_places.as_ptr(), asker_ptr);

        let Taken::Held(b) = buffers.taken(&reach, plain(OTHER), std::iter::empty()) else {
            panic!("expected cached OTHER");
        };
        let b_places = b.places.expect("narrowed");
        assert_eq!(b_places.len(), 32_769);
        assert_eq!(b_places.as_ptr(), other_ptr);
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (2, 0),
        "alternating owners over a large Any pool must do zero worker scans, merge each owner once, and never evict"
    );
    assert_eq!(reach.local_cache_stats(), (2, 65_538));
}

#[test]
fn many_host_local_zmq_owners_do_not_evict_or_rescan() {
    let reach = ListReach::new((1..=1_000_u64).map(|gw| local(GatewayId(gw), WireModes::ZMQ)));
    assert_eq!(
        reach.published_wire_slice(Some(GatewayId(1)), WireModes::ZMQ),
        None
    );
    let mut buffers = GatewayPlaces::default();

    for round in 0..2 {
        for gw in 1..=1_000_u64 {
            let taken = buffers.taken(
                &reach,
                stating(GatewayId(gw), WireModes::ZMQ),
                std::iter::empty(),
            );
            let place = u32::try_from(gw - 1).expect("fits u32");
            assert_eq!(
                Answer::from(taken),
                held(Some(&[place]), &[], &[]),
                "round {round} gw {gw}"
            );
            assert_eq!(buffers.undialed(), 0);
        }
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (0, 0),
        "1,000 host-local ZMQ owners must borrow directly from immutable generation slices"
    );
    assert_eq!(reach.local_cache_stats(), (0, 0));

    // Mixed-wire host-local owners and hybrid Any(HTTP) + local(ZMQ) lists also avoid merges.
    let mixed_local = ListReach::new([
        local(ASKER, HTTP),
        local(ASKER, GRPC),
        local(OTHER, WireModes::ZMQ),
    ]);
    let prebuilt_http = mixed_local
        .published_wire_slice(Some(ASKER), HTTP)
        .expect("owner HTTP slice must be built at generation publication");
    assert_eq!(prebuilt_http, &[0]);

    let Taken::Held(http_a) = buffers.taken(&mixed_local, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected split-owner HTTP slice");
    };
    let http_ptr = http_a.places.expect("narrowed").as_ptr();
    assert!(ptr::eq(http_ptr, prebuilt_http.as_ptr()));
    assert_eq!(buffers.undialed(), 1);
    let Taken::Held(http_b) = buffers.taken(&mixed_local, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected cached split-owner HTTP slice");
    };
    assert_eq!(http_b.places, Some([0].as_slice()));
    assert_eq!(http_b.places.expect("narrowed").as_ptr(), http_ptr);
    assert_eq!((mixed_local.merges(), mixed_local.takes_calls()), (0, 0));
    assert_eq!(mixed_local.local_cache_stats(), (0, 0));

    let hybrid = ListReach::new([
        any(HTTP),
        any(HTTP),
        local(ASKER, WireModes::ZMQ),
        local(OTHER, WireModes::ZMQ),
    ]);
    assert_eq!(
        Answer::from(buffers.taken(&hybrid, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&[0, 1]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    assert_eq!(
        Answer::from(buffers.taken(&hybrid, stating(ASKER, WireModes::ZMQ), std::iter::empty())),
        held(Some(&[2]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 2);
    assert_eq!((hybrid.merges(), hybrid.takes_calls()), (0, 0));
    assert_eq!(hybrid.local_cache_stats(), (0, 0));
}

#[test]
fn merged_cache_key_distinguishes_owner_and_shared_wire_slices() {
    let mut buffers = GatewayPlaces::default();

    let mixed_owner = ListReach::new([
        any(HTTP.union(GRPC)),
        local(ASKER, HTTP),
        local(ASKER, GRPC),
    ]);
    let http_ptr = {
        let Taken::Held(h) = buffers.taken(&mixed_owner, stating(ASKER, HTTP), std::iter::empty())
        else {
            panic!("expected narrowed HTTP merge");
        };
        let slice = h.places.expect("narrowed");
        assert_eq!(slice, &[0, 1]);
        let ptr = slice.as_ptr();
        assert_eq!(buffers.undialed(), 1);
        ptr
    };
    assert_eq!(
        Answer::from(buffers.taken(&mixed_owner, stating(ASKER, GRPC), std::iter::empty())),
        held(Some(&[0, 2]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    let Taken::Held(http_again) =
        buffers.taken(&mixed_owner, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected cached HTTP merge");
    };
    let again = http_again.places.expect("narrowed");
    assert_eq!(again, &[0, 1]);
    assert!(ptr::eq(again.as_ptr(), http_ptr));
    assert_eq!(buffers.undialed(), 1);
    assert_eq!((mixed_owner.merges(), mixed_owner.takes_calls()), (2, 0));
    assert_eq!(mixed_owner.local_cache_stats(), (2, 4));

    let mixed_shared = ListReach::new([any(HTTP), any(GRPC), local(ASKER, HTTP.union(GRPC))]);
    let shared_http_ptr = {
        let Taken::Held(h) = buffers.taken(&mixed_shared, stating(ASKER, HTTP), std::iter::empty())
        else {
            panic!("expected narrowed shared HTTP merge");
        };
        let slice = h.places.expect("narrowed");
        assert_eq!(slice, &[0, 2]);
        let ptr = slice.as_ptr();
        assert_eq!(buffers.undialed(), 1);
        ptr
    };
    assert_eq!(
        Answer::from(buffers.taken(&mixed_shared, stating(ASKER, GRPC), std::iter::empty())),
        held(Some(&[1, 2]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    let Taken::Held(shared_http_again) =
        buffers.taken(&mixed_shared, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected cached shared HTTP merge");
    };
    let again = shared_http_again.places.expect("narrowed");
    assert_eq!(again, &[0, 2]);
    assert!(ptr::eq(again.as_ptr(), shared_http_ptr));
    assert_eq!((mixed_shared.merges(), mixed_shared.takes_calls()), (2, 0));
    assert_eq!(mixed_shared.local_cache_stats(), (2, 4));
}

#[test]
fn local_cache_evicts_by_cumulative_place_limit() {
    // Deterministic (4, 4) case: two 2-place projections fit (4 places), then a 3-place projection
    // must evict both regardless of eviction order, leaving (1, 3).
    let reach = ListReach::new([
        any(HTTP),
        local(GatewayId(1), HTTP),
        local(GatewayId(2), HTTP),
        local(GatewayId(3), HTTP),
        local(GatewayId(3), HTTP),
    ])
    .with_local_bounds(4, 4);
    let mut buffers = GatewayPlaces::default();

    assert_eq!(
        Answer::from(buffers.taken(&reach, stating(GatewayId(1), HTTP), std::iter::empty())),
        held(Some(&[0, 1]), &[], &[])
    );
    assert_eq!(reach.local_cache_stats(), (1, 2));
    assert_eq!(
        Answer::from(buffers.taken(&reach, stating(GatewayId(2), HTTP), std::iter::empty())),
        held(Some(&[0, 2]), &[], &[])
    );
    assert_eq!(reach.local_cache_stats(), (2, 4));
    assert_eq!(
        Answer::from(buffers.taken(&reach, stating(GatewayId(3), HTTP), std::iter::empty())),
        held(Some(&[0, 3, 4]), &[], &[])
    );
    assert_eq!(reach.local_cache_stats(), (1, 3));

    // Wide entry cap (64) with tight place cap (7): each 3-place owner projection caps entries at 2.
    let mut workers = vec![any(HTTP), any(HTTP), any(GRPC)];
    for gw in 1..=8_u64 {
        workers.push(local(GatewayId(gw), HTTP));
    }
    let bounded = ListReach::new(workers).with_local_bounds(64, 7);
    for gw in 1..=8_u64 {
        let place = u32::try_from(gw + 2).expect("fits u32");
        let taken = buffers.taken(&bounded, stating(GatewayId(gw), HTTP), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 1, place]), &[], &[]));
        assert_eq!(buffers.undialed(), 1);
        let (entries, places) = bounded.local_cache_stats();
        assert!(places <= 7, "places {places} exceeded cap 7");
        assert!(entries <= 2, "entries {entries} exceeded 7/3 = 2");
    }
}

#[test]
fn host_local_subset_hint_zero_and_foreign_wire_slots_stay_distinct() {
    let mut buffers = GatewayPlaces::default();

    let with_any = ListReach::new([any(GRPC), local(OTHER, HTTP)]);
    assert_eq!(
        Answer::from(buffers.taken(&with_any, none_of(plain(ASKER)), std::iter::empty())),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!((with_any.merges(), with_any.takes_calls()), (0, 0));

    let local_only = ListReach::new([local(OTHER, HTTP)]);
    assert_eq!(
        Answer::from(buffers.taken(&local_only, none_of(plain(OTHER)), std::iter::empty())),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!((local_only.merges(), local_only.takes_calls()), (0, 0));

    let foreign_list = ListReach::new([any(HTTP), any(GRPC), local(OTHER, HTTP)]);
    assert_eq!(
        foreign_list.published_wire_slice(None, HTTP),
        Some([0].as_slice())
    );
    let foreign = GatewayId(3);
    assert_eq!(
        Answer::from(buffers.taken(&foreign_list, plain(foreign), std::iter::empty())),
        held(Some(&[0, 1]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 0);
    assert_eq!(
        Answer::from(buffers.taken(
            &foreign_list,
            stating(foreign, WireModes::NONE),
            std::iter::empty(),
        )),
        Answer::Emptied(WIRES)
    );
    assert_eq!(buffers.undialed(), 2);
    assert_eq!(
        Answer::from(buffers.taken(&foreign_list, stating(foreign, HTTP), std::iter::empty())),
        held(Some(&[0]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    assert_eq!((foreign_list.merges(), foreign_list.takes_calls()), (0, 0));
}

#[test]
fn unfiltered_wildcard_fleet_cut_builds_zero_wire_slices() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |name: &str, model: &str, reach: Reach| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    upsert("a-http", MODEL, any(HTTP));
    upsert("a-grpc", MODEL, any(GRPC));
    upsert("b-grpc", "model-b", any(GRPC));

    let model_gen = objects
        .registry()
        .model_generation(MODEL)
        .expect("model generation");
    let model_reach = objects.reach(&model_gen, Role::Single);
    assert!(
        model_reach.published_wire_slice(None, HTTP).is_some(),
        "per-model generation must pre-build HTTP wire slice at publication"
    );
    assert!(
        model_reach.published_wire_slice(None, GRPC).is_some(),
        "per-model generation must pre-build gRPC wire slice at publication"
    );
    assert_eq!(model_reach.wire_builds(), 1);

    let fleet = objects.registry().global_generation();
    let fleet_lent = objects.lent(&fleet, Role::Single);
    let fleet_reach = objects.reach(&fleet, Role::Single);
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken(fleet_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    assert_eq!(
        fleet_reach.published_wire_slice(None, HTTP),
        None,
        "unfiltered wildcard fleet cut must not build HTTP wire slice"
    );
    assert_eq!(
        fleet_reach.published_wire_slice(None, GRPC),
        None,
        "unfiltered wildcard fleet cut must not build gRPC wire slice"
    );
    assert_eq!(
        (fleet_reach.wire_builds(), fleet_reach.takes_calls()),
        (0, 0)
    );

    let expected_http: Vec<u32> = (0_u32..)
        .zip(fleet_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("a-http"))
        .map(|(p, _)| p)
        .collect();
    let expected_grpc: Vec<u32> = (0_u32..)
        .zip(fleet_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("grpc"))
        .map(|(p, _)| p)
        .collect();
    let http_ptr = {
        let Taken::Held(h) = buffers.taken(fleet_reach, stating(ASKER, HTTP), std::iter::empty())
        else {
            panic!("expected narrowed HTTP wildcard slice");
        };
        let slice = h.places.expect("narrowed HTTP");
        assert_eq!(slice, expected_http.as_slice());
        slice.as_ptr()
    };
    let Taken::Held(http_again) =
        buffers.taken(fleet_reach, stating(OTHER, HTTP), std::iter::empty())
    else {
        panic!("expected cached HTTP wildcard slice");
    };
    assert!(ptr::eq(
        http_again.places.expect("narrowed HTTP").as_ptr(),
        http_ptr
    ));
    assert_eq!(
        Answer::from(buffers.taken(fleet_reach, stating(ASKER, GRPC), std::iter::empty())),
        held(Some(&expected_grpc), &[], &[])
    );
    assert_eq!(
        (fleet_reach.wire_builds(), fleet_reach.takes_calls()),
        (1, 0)
    );

    // Host-local mixed-wire fleet: unfiltered wildcard asks (owner and foreign) build zero slices.
    upsert("local-http", MODEL, local(ASKER, HTTP));
    upsert("local-grpc", "model-b", local(ASKER, GRPC));
    let local_fleet = objects.registry().global_generation();
    let local_lent = objects.lent(&local_fleet, Role::Single);
    let local_reach = objects.reach(&local_fleet, Role::Single);
    assert_eq!(
        Answer::from(buffers.taken(local_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    let expected_any: Vec<u32> = (0_u32..)
        .zip(local_lent.workers.iter())
        .filter(|(_, w)| !w.url().contains("local-"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(
        Answer::from(buffers.taken(local_reach, plain(OTHER), std::iter::empty())),
        held(Some(&expected_any), &[], &[])
    );
    assert_eq!(local_reach.published_wire_slice(None, HTTP), None);
    assert_eq!(local_reach.published_wire_slice(None, GRPC), None);
    assert_eq!(local_reach.published_wire_slice(Some(ASKER), HTTP), None);
    assert_eq!(local_reach.published_wire_slice(Some(ASKER), GRPC), None);
    assert_eq!(local_reach.wire_builds(), 0);

    let expected_local_http: Vec<u32> = (0_u32..)
        .zip(local_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("-http"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(
        Answer::from(buffers.taken(local_reach, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&expected_local_http), &[], &[])
    );
    assert_eq!(
        (local_reach.wire_builds(), local_reach.takes_calls()),
        (2, 0)
    );

    // Off-path fleet warming pre-builds wire slices before any wildcard request.
    upsert("c-http", "model-c", any(HTTP));
    objects.warm_rings();
    let warmed = objects.registry().global_generation();
    let warmed_reach = objects.reach(&warmed, Role::Single);
    assert!(
        warmed_reach.published_wire_slice(None, HTTP).is_some(),
        "warmed fleet generation must pre-build HTTP wire slice off-path"
    );
    assert!(
        warmed_reach.published_wire_slice(None, GRPC).is_some(),
        "warmed fleet generation must pre-build gRPC wire slice off-path"
    );
    assert!(warmed_reach.wire_builds() >= 1);
}

#[test]
fn warm_rings_fills_wire_index_on_already_cut_fleet() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |name: &str, model: &str, reach: Reach| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    upsert("a-http", MODEL, any(HTTP));
    upsert("a-grpc", MODEL, any(GRPC));
    upsert("b-grpc", "model-b", any(GRPC));

    let fleet = objects.registry().global_generation();
    let fleet_reach = objects.reach(&fleet, Role::Single);
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken(fleet_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    assert_eq!(fleet_reach.wire_builds(), 0);
    assert_eq!(fleet_reach.published_wire_slice(None, HTTP), None);

    objects.warm_rings();

    let warmed_http = fleet_reach
        .published_wire_slice(None, HTTP)
        .expect("warm_rings must fill HTTP wire slice on an already-cut fleet");
    let warmed_grpc = fleet_reach
        .published_wire_slice(None, GRPC)
        .expect("warm_rings must fill gRPC wire slice on an already-cut fleet");
    assert_eq!(fleet_reach.wire_builds(), 1);
    let Taken::Held(h_http) = buffers.taken(fleet_reach, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected narrowed HTTP slice");
    };
    assert!(ptr::eq(
        h_http.places.expect("narrowed HTTP").as_ptr(),
        warmed_http.as_ptr()
    ));
    let Taken::Held(h_grpc) = buffers.taken(fleet_reach, stating(ASKER, GRPC), std::iter::empty())
    else {
        panic!("expected narrowed gRPC slice");
    };
    assert!(ptr::eq(
        h_grpc.places.expect("narrowed gRPC").as_ptr(),
        warmed_grpc.as_ptr()
    ));
    assert_eq!(
        (fleet_reach.wire_builds(), fleet_reach.takes_calls()),
        (1, 0)
    );

    upsert("local-http", MODEL, local(ASKER, HTTP));
    upsert("local-grpc", "model-b", local(ASKER, GRPC));
    let local_fleet = objects.registry().global_generation();
    let local_reach = objects.reach(&local_fleet, Role::Single);
    assert_eq!(
        Answer::from(buffers.taken(local_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    assert_eq!(local_reach.wire_builds(), 0);

    objects.warm_rings();

    assert!(local_reach.published_wire_slice(None, HTTP).is_some());
    assert!(local_reach.published_wire_slice(None, GRPC).is_some());
    assert!(local_reach
        .published_wire_slice(Some(ASKER), HTTP)
        .is_some());
    assert!(local_reach
        .published_wire_slice(Some(ASKER), GRPC)
        .is_some());
    assert_eq!(local_reach.wire_builds(), 2);
    assert!(matches!(
        buffers.taken(local_reach, stating(ASKER, HTTP), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        (local_reach.wire_builds(), local_reach.takes_calls()),
        (2, 0)
    );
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
