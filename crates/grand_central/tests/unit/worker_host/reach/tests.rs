use std::{
    ptr,
    sync::{Arc, Barrier},
    thread,
};

use smg_worker::{
    registry::{Generation as _, WorkerRegistry},
    test_support::ready_worker,
};

use super::{ListReach, Reach, Take};
use crate::{
    engine::{view::WireModes, Role},
    store::{GatewayId, MemoryStore, Reachability, Registrant, WorkerFacts},
    worker_host::{remainder::RowRemainder, Members, Objects},
};

const MODEL: &str = "model-a";
const SINGLE_0: &str = "http://single-0:8000";
const SINGLE_1: &str = "http://single-1:8000";
const SINGLE_2: &str = "http://single-2:8000";
const SINGLE_3: &str = "http://single-3:8000";
const PREFILL: &str = "http://prefill-0:8000";
const DECODE: &str = "http://decode-0:8000";
const ENCODE: &str = "http://encode-0:8000";
const STRAY: &str = "http://stray-0:8000";
const HTTP: WireModes = WireModes::HTTP;
const GRPC: WireModes = WireModes::GRPC;

fn any(wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Any,
    }
}

fn local(gateway: u64, wires: WireModes) -> Reach {
    Reach {
        wires,
        from: Reachability::Gateway(GatewayId(gateway)),
    }
}

struct Replica {
    store: MemoryStore,
    objects: Objects<Members>,
}

impl Replica {
    fn new() -> Self {
        Self {
            store: MemoryStore::new(),
            objects: Objects::new(Arc::new(WorkerRegistry::new())),
        }
    }

    fn write(&self, url: &str, role: Role, reach: Reach) {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            role,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write");
    }

    fn remove(&self, url: &str) {
        let row = self.objects.read_row_under(url).expect("a row");
        let removed = self.objects.remove(&self.store, row.id, row.revision);
        assert!(removed.is_some());
    }

    /// A registry entry without a row in the holder.
    fn register_stray(&self) {
        let stray = ready_worker(STRAY, MODEL);
        assert!(self.objects.registry().register(stray).is_some());
    }

    fn generation(&self) -> Arc<Members> {
        let registry = self.objects.registry();
        registry.model_generation(MODEL).expect("a generation")
    }

    fn lent<'a>(&self, generation: &'a Members, role: Role) -> Vec<(&'a str, Reach)> {
        let list = self.objects.lent(generation, role);
        let reach = &self.objects.reach(generation, role).workers;
        assert_eq!(reach.len(), list.workers.len(), "one reach a worker");
        let urls = list.workers.iter().map(|worker| worker.url());
        urls.zip(reach.iter().copied()).collect()
    }
}

#[test]
fn a_workers_reach_is_what_its_row_states() {
    let replica = Replica::new();
    let both = HTTP.union(GRPC);
    replica.write(SINGLE_0, Role::Single, local(7, both));
    let row = replica.objects.read_row_under(SINGLE_0).expect("a row");
    assert_eq!(Reach::of(&RowRemainder::of(&row)), local(7, both));
}

/// Omitting wires skips the wire check even for a worker with no wires.
#[test]
fn a_list_is_whole_for_wires_every_worker_shares_one_of() {
    let both = HTTP.union(GRPC);
    let list = ListReach::new([any(HTTP), any(both), any(HTTP)]);
    assert!(list.whole(None));
    assert!(list.whole(Some(HTTP)));
    assert!(list.whole(Some(both)));
    assert!(!list.whole(Some(GRPC)));
    assert!(!list.whole(Some(WireModes::ZMQ)));
    let all = both.union(WireModes::ZMQ);
    assert!(list.whole(Some(all)));
    // A gateway advertising only unknown wires has an explicit empty set.
    assert!(!list.whole(Some(WireModes::NONE)));

    let silent = ListReach::new([any(HTTP), any(WireModes::NONE)]);
    assert!(silent.whole(None));
    assert!(!silent.whole(Some(HTTP)));
    assert!(!silent.whole(Some(all)));
    assert_eq!(silent.worker_count(), 2);
}

/// Even the local worker's own gateway must check each worker individually.
#[test]
fn a_host_local_worker_ends_the_lists_wholeness() {
    let list = ListReach::new([any(HTTP), local(1, HTTP)]);
    assert!(!list.whole(None));
    assert!(!list.whole(Some(HTTP)));
}

/// Workers without a row appear in neither list. Equal reach still occupies separate positions.
#[test]
fn each_roles_reach_states_each_lent_worker_at_its_place() {
    let replica = Replica::new();
    let both = HTTP.union(GRPC);
    let silent = any(WireModes::NONE);
    replica.register_stray();
    replica.write(SINGLE_0, Role::Single, any(HTTP));
    replica.write(SINGLE_1, Role::Single, any(HTTP));
    replica.write(PREFILL, Role::Prefill, local(7, GRPC));
    replica.write(SINGLE_2, Role::Single, local(3, both));
    replica.write(DECODE, Role::Decode, any(HTTP));
    replica.write(SINGLE_3, Role::Single, silent);
    replica.write(ENCODE, Role::Encode, any(GRPC));
    let generation = replica.generation();
    assert_eq!(generation.members().len(), 8);

    let singles = [
        (SINGLE_0, any(HTTP)),
        (SINGLE_1, any(HTTP)),
        (SINGLE_2, local(3, both)),
        (SINGLE_3, silent),
    ];
    assert_eq!(replica.lent(&generation, Role::Single), singles);
    let prefills = [(PREFILL, local(7, GRPC))];
    assert_eq!(replica.lent(&generation, Role::Prefill), prefills);
    assert_eq!(
        replica.lent(&generation, Role::Decode),
        [(DECODE, any(HTTP))]
    );
    assert_eq!(
        replica.lent(&generation, Role::Encode),
        [(ENCODE, any(GRPC))]
    );
    assert_eq!(replica.objects.unstated(), 1, "one read of the rows");

    let single = replica.objects.reach(&generation, Role::Single);
    assert!(!single.whole(None), "one gateway alone dials a single");
    let decode = replica.objects.reach(&generation, Role::Decode);
    assert!(decode.whole(None) && decode.whole(Some(HTTP)));
    assert!(!decode.whole(Some(GRPC)));
    let again = replica.objects.reach(&generation, Role::Single);
    assert!(ptr::eq(single, again), "cut once");
}

/// A generation's first read fixes both lists. A worker removed between reads stays in both.
#[test]
fn a_list_and_its_reach_are_of_one_pass_whichever_is_asked_first() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, any(HTTP));
    replica.write(SINGLE_1, Role::Single, local(3, HTTP));
    let before = replica.generation();
    assert_eq!(before.members().len(), 2);

    replica.remove(SINGLE_0);
    let reach = replica.objects.reach(&before, Role::Single);
    assert_eq!(reach.workers.as_ref(), [local(3, HTTP)]);
    assert_eq!(replica.objects.unstated(), 1);
    let stood = [(SINGLE_1, local(3, HTTP))];
    assert_eq!(replica.lent(&before, Role::Single), stood);
    assert_eq!(replica.objects.unstated(), 1, "one read of the rows");

    let next = replica.generation();
    let list = replica.objects.lent(&next, Role::Single);
    assert!(matches!(&**list.workers, [one] if one.url() == SINGLE_1));
    replica.remove(SINGLE_1);
    let reach = replica.objects.reach(&next, Role::Single);
    assert_eq!(reach.workers.as_ref(), [local(3, HTTP)]);
    assert_eq!(replica.objects.unstated(), 1, "one read of its rows");
}

/// This holder builds from rows, so changing gateways replaces the object in a new generation.
#[test]
fn a_built_holders_next_generation_states_a_reach_that_moved() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, local(3, HTTP));
    let row = replica.objects.read_row_under(SINGLE_0).expect("a row").id;
    let before = replica.generation();
    let stood = [(SINGLE_0, local(3, HTTP))];
    assert_eq!(replica.lent(&before, Role::Single), stood);

    replica.write(SINGLE_0, Role::Single, local(9, HTTP));
    let moved = replica.objects.read_row_under(SINGLE_0).expect("a row");
    assert_eq!(moved.id, row, "the row moves in place");
    let after = replica.generation();
    assert!(!Arc::ptr_eq(&before, &after), "another generation");
    let states = [(SINGLE_0, local(9, HTTP))];
    assert_eq!(replica.lent(&after, Role::Single), states);
    assert_eq!(replica.lent(&before, Role::Single), stood);
}

#[test]
fn asks_of_a_list_and_of_its_reach_that_meet_cut_both_once() {
    let replica = Replica::new();
    replica.register_stray();
    replica.write(SINGLE_0, Role::Single, local(3, HTTP));
    let generation = replica.generation();
    let start = Barrier::new(8);
    let ask = |reach_first: bool| {
        start.wait();
        if reach_first {
            let reach = replica.objects.reach(&generation, Role::Single);
            let list = replica.objects.lent(&generation, Role::Single);
            (reach.worker_count(), list.workers.len())
        } else {
            let list = replica.objects.lent(&generation, Role::Single);
            let reach = replica.objects.reach(&generation, Role::Single);
            (reach.worker_count(), list.workers.len())
        }
    };
    let lengths: Vec<(usize, usize)> = thread::scope(|scope| {
        let asks: Vec<_> = (0..8)
            .map(|n| scope.spawn(move || ask(n % 2 == 0)))
            .collect();
        let read = asks.into_iter().map(|ask| ask.join().expect("an ask"));
        read.collect()
    });
    assert_eq!(lengths, [(1, 1); 8]);
    assert_eq!(replica.objects.unstated(), 1, "one read of the rows");
}

/// Controller placement and the gateway's veto must agree on both reachability and shared wires.
#[test]
fn one_rule_says_what_a_gateway_takes_of_a_worker() {
    let (me, other) = (GatewayId(7), GatewayId(9));
    assert_eq!(any(HTTP).taken_by(me, None), Take::Place);
    assert_eq!(any(HTTP).taken_by(me, Some(HTTP)), Take::Place);
    assert_eq!(any(HTTP).taken_by(me, Some(HTTP.union(GRPC))), Take::Place);
    assert_eq!(any(HTTP).taken_by(me, Some(GRPC)), Take::Unshared);
    assert_eq!(any(WireModes::NONE).taken_by(me, None), Take::Place);
    assert_eq!(
        any(WireModes::NONE).taken_by(me, Some(HTTP)),
        Take::Unshared
    );
    assert_eq!(local(7, HTTP).taken_by(me, None), Take::Place);
    assert_eq!(local(7, HTTP).taken_by(me, Some(HTTP)), Take::Place);
    assert_eq!(local(7, HTTP).taken_by(me, Some(GRPC)), Take::Unshared);
    assert_eq!(local(7, HTTP).taken_by(other, None), Take::Unreached);
    assert_eq!(local(7, HTTP).taken_by(other, Some(HTTP)), Take::Unreached);
}

/// Only the substitute must be reachable by this gateway. It must cover every original wire.
#[test]
fn a_worker_stands_in_for_another_where_it_takes_every_frame_the_other_takes() {
    let me = GatewayId(7);
    let both = HTTP.union(GRPC);
    assert!(any(HTTP).stands_in_for(any(HTTP), me));
    assert!(any(both).stands_in_for(any(HTTP), me));
    assert!(!any(HTTP).stands_in_for(any(both), me));
    assert!(!any(GRPC).stands_in_for(any(HTTP), me));
    assert!(any(HTTP).stands_in_for(any(WireModes::NONE), me));
    assert!(any(WireModes::NONE).stands_in_for(any(WireModes::NONE), me));
    assert!(!any(WireModes::NONE).stands_in_for(any(HTTP), me));
    assert!(local(7, HTTP).stands_in_for(any(HTTP), me));
    assert!(!local(9, HTTP).stands_in_for(any(HTTP), me));
    assert!(!local(9, both).stands_in_for(any(WireModes::NONE), me));
    assert!(any(HTTP).stands_in_for(local(7, HTTP), me));
    assert!(any(HTTP).stands_in_for(local(9, HTTP), me));
}
