use super::*;

/// A cell of these words of its topology, read without the check: it
/// refuses the ones no cell may write yet.
fn stating(words: &str) -> Cell {
    let text = format!(
        "shows: A cell.\n{words}\nscript: [{{ send: {{ as: one }} }}]\n\
         expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
    );
    serde_yaml::from_str(&text).unwrap()
}

/// Each place's program and ports.
fn placed(workers: &[WorkerPlace]) -> Vec<(String, (u16, u16))> {
    let placed = |place: &WorkerPlace| (place.program(), place.ports);
    workers.iter().map(placed).collect()
}

#[test]
fn a_topology_places_two_gateways_and_keeps_a_later_worker_apart() {
    let cell = stating("gateways: [g1, g2]\nworkers: [{ name: a }, { name: c, joins: later }]");
    assert_eq!(Topology::ports(&cell), 8);
    let numbers: Vec<u16> = (7000..7008).collect();
    let topology = Topology::of(&cell, &numbers).unwrap();
    // The gateways in the cell's order: the first is the default.
    let gateways = topology.gateways.iter();
    let gateways: Vec<_> = gateways
        .map(|place| (place.name.as_str(), place.ports))
        .collect();
    assert_eq!(gateways, [("g1", (7000, 7001)), ("g2", (7002, 7003))]);
    assert_eq!(
        placed(&topology.workers),
        [("worker-a".to_string(), (7004, 7005))]
    );
    assert_eq!(
        placed(&topology.later),
        [("worker-c".to_string(), (7006, 7007))]
    );
    assert_eq!(topology.controller, None);
    // A log for every program, the later worker's among them.
    assert_eq!(
        cell.programs().unwrap(),
        ["g1", "g2", "worker-a", "worker-c"]
    );
    // One port short of the count places no topology.
    let short = Topology::of(&cell, &numbers[..7]).unwrap_err();
    assert_eq!(short.to_string(), "too few free ports");
}

#[test]
fn a_cell_that_names_no_gateway_has_one_called_gateway() {
    let cell = stating("workers: [{ name: idle }, { name: busy }]");
    assert_eq!(Topology::ports(&cell), 6);
    let topology = Topology::of(&cell, &[7000, 7001, 7002, 7003, 7004, 7005]).unwrap();
    let default = GatewayPlace {
        name: "gateway".to_string(),
        ports: (7000, 7001),
    };
    assert_eq!(topology.gateways, [default]);
    let workers = [
        ("worker-idle".to_string(), (7002, 7003)),
        ("worker-busy".to_string(), (7004, 7005)),
    ];
    assert_eq!(placed(&topology.workers), workers);
    assert!(topology.later.is_empty());
    assert_eq!(
        cell.programs().unwrap(),
        ["gateway", "worker-idle", "worker-busy"]
    );
}

#[test]
fn a_topology_places_the_leading_replica_first_on_four_ports() {
    let cell = stating("controller: { replicas: [lead] }\nworkers: [{ name: a }]");
    assert_eq!(Topology::ports(&cell), 8);
    let numbers: Vec<u16> = (7000..7008).collect();
    let topology = Topology::of(&cell, &numbers).unwrap();
    let leader = ControllerPlace {
        name: "lead".to_string(),
        gateway_port: 7000,
        control_port: 7001,
        replication_port: 7002,
        admin_port: 7003,
    };
    assert_eq!(topology.controller, Some(leader));
    assert_eq!(topology.gateways[0].ports, (7004, 7005));
    assert_eq!(cell.programs().unwrap(), ["lead", "gateway", "worker-a"]);
}

/// A program's name is its log's in the run folder: the check refuses it
/// before a run folder is touched.
#[test]
fn a_program_whose_name_is_no_log_name_of_its_own_gets_no_place() {
    let plain =
        |name: &str| format!("the program name `{name}` is not small letters, digits and dashes");
    let twice = |name: &str| format!("two programs of the cell are named `{name}`");
    let cases = [
        (
            "gateways: [../kept]\nworkers: [{ name: a }]",
            plain("../kept"),
        ),
        (
            "gateways: [/tmp/kept]\nworkers: [{ name: a }]",
            plain("/tmp/kept"),
        ),
        ("gateways: ['']\nworkers: [{ name: a }]", plain("")),
        // A file system that folds case keeps `G1.log` and `g1.log` as one file.
        ("gateways: [g1, G1]\nworkers: [{ name: a }]", plain("G1")),
        (
            "workers: [{ name: a/../../kept }]",
            plain("worker-a/../../kept"),
        ),
        (
            "gateways: [worker-a]\nworkers: [{ name: a }]",
            twice("worker-a"),
        ),
        ("gateways: [g1, g1]\nworkers: [{ name: a }]", twice("g1")),
        ("workers: [{ name: a }, { name: a }]", twice("worker-a")),
        (
            "controller: { replicas: [worker-a] }\nworkers: [{ name: a }]",
            twice("worker-a"),
        ),
        (
            "controller: { replicas: [g1] }\ngateways: [g1]\nworkers: [{ name: a }]",
            twice("g1"),
        ),
        (
            "gateways: []\nworkers: [{ name: a }]",
            "`gateways` names no gateway".to_string(),
        ),
    ];
    // The rest of the cell passes the check: a row is refused for its names.
    stating("workers: [{ name: a }]").check().unwrap();
    let numbers: Vec<u16> = (7000..7008).collect();
    for (words, refusal) in cases {
        let cell = stating(words);
        assert!(cell.check().is_err(), "{words}: the check passes it");
        let named = cell.programs().map(drop);
        let placed = Topology::of(&cell, &numbers).map(drop);
        for refused in [named, placed] {
            let refused = refused.err().map(|refused| refused.to_string());
            assert_eq!(refused.as_ref(), Some(&refusal), "{words}");
        }
    }
}

#[test]
fn a_pair_topology_gives_each_prefill_a_bootstrap_port_and_each_decode_none() {
    let cell = stating(
        "workers: [{ name: p1, role: prefill }, { name: d1, role: decode }, { name: p2, role: prefill, joins: later }]",
    );
    // 1 gateway (2) + 2 prefills (2*3) + 1 decode (2) = 10 ports.
    assert_eq!(Topology::ports(&cell), 10);
    let numbers: Vec<u16> = (7000..7010).collect();
    let topology = Topology::of(&cell, &numbers).unwrap();
    assert_eq!(topology.workers.len(), 2);
    assert_eq!(topology.workers[0].ports, (7002, 7003));
    assert_eq!(topology.workers[0].bootstrap_port, Some(7004));
    assert_eq!(topology.workers[1].ports, (7005, 7006));
    assert_eq!(topology.workers[1].bootstrap_port, None);
    assert_eq!(topology.later.len(), 1);
    assert_eq!(topology.later[0].ports, (7007, 7008));
    assert_eq!(topology.later[0].bootstrap_port, Some(7009));
    assert_eq!(
        Topology::of(&cell, &numbers[..9]).unwrap_err().to_string(),
        "too few free ports"
    );
}

#[test]
fn an_epd_topology_gives_each_encode_and_prefill_a_bootstrap_port_and_each_decode_none() {
    let cell = stating(
        "workers: [\
         { name: e1, wire: grpc, role: encode }, \
         { name: p1, wire: grpc, role: prefill }, \
         { name: d1, wire: grpc, role: decode }, \
         { name: e2, wire: grpc, role: encode, joins: later }]",
    );
    // 1 gateway (2) + 2 encodes (2*3) + 1 prefill (3) + 1 decode (2) = 13 ports.
    assert_eq!(Topology::ports(&cell), 13);
    let numbers: Vec<u16> = (7000..7013).collect();
    let topology = Topology::of(&cell, &numbers).unwrap();
    assert_eq!(topology.workers.len(), 3);
    assert_eq!(topology.workers[0].ports, (7002, 7003));
    assert_eq!(topology.workers[0].bootstrap_port, Some(7004));
    assert_eq!(topology.workers[1].ports, (7005, 7006));
    assert_eq!(topology.workers[1].bootstrap_port, Some(7007));
    assert_eq!(topology.workers[2].ports, (7008, 7009));
    assert_eq!(topology.workers[2].bootstrap_port, None);
    assert_eq!(topology.later.len(), 1);
    assert_eq!(topology.later[0].ports, (7010, 7011));
    assert_eq!(topology.later[0].bootstrap_port, Some(7012));
    assert_eq!(
        Topology::of(&cell, &numbers[..12]).unwrap_err().to_string(),
        "too few free ports"
    );
}
