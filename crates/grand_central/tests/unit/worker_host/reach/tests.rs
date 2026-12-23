#[cfg(feature = "controller")]
use std::sync::atomic::Ordering;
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
    assert!(!list.whole(Some(WireModes::NONE)));

    let silent = ListReach::new([any(HTTP), any(WireModes::NONE)]);
    assert!(silent.whole(None));
    assert!(!silent.whole(Some(HTTP)));
    assert!(!silent.whole(Some(all)));
    assert_eq!(silent.worker_count(), 2);
}

#[test]
fn a_host_local_worker_ends_the_lists_wholeness() {
    let list = ListReach::new([any(HTTP), local(1, HTTP)]);
    assert!(!list.whole(None));
    assert!(!list.whole(Some(HTTP)));
}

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
    let unstated_before = replica.objects.unstated();
    assert!(unstated_before >= 1);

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
    assert_eq!(replica.objects.unstated(), unstated_before, "no cut on ask");

    let single = replica.objects.reach(&generation, Role::Single);
    assert!(!single.whole(None), "one gateway alone dials a single");
    let decode = replica.objects.reach(&generation, Role::Decode);
    assert!(decode.whole(None) && decode.whole(Some(HTTP)));
    assert!(!decode.whole(Some(GRPC)));
    let again = replica.objects.reach(&generation, Role::Single);
    assert!(ptr::eq(single, again), "cut once");
}

#[test]
fn a_list_and_its_reach_are_of_one_pass_whichever_is_asked_first() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, any(HTTP));
    replica.write(SINGLE_1, Role::Single, local(3, HTTP));
    let before = replica.generation();
    assert_eq!(before.members().len(), 2);

    replica.remove(SINGLE_0);
    let lazy = Members::of(Arc::clone(before.members()));
    let reach = replica.objects.reach(&lazy, Role::Single);
    assert_eq!(reach.workers.as_ref(), [local(3, HTTP)]);
    assert_eq!(replica.objects.unstated(), 1);
    let stood = [(SINGLE_1, local(3, HTTP))];
    assert_eq!(replica.lent(&lazy, Role::Single), stood);
    assert_eq!(replica.objects.unstated(), 1, "one read of the rows");

    let next = replica.generation();
    let list = replica.objects.lent(&next, Role::Single);
    assert!(matches!(&**list.workers, [one] if one.url() == SINGLE_1));
    replica.remove(SINGLE_1);
    let reach = replica.objects.reach(&next, Role::Single);
    assert_eq!(reach.workers.as_ref(), [local(3, HTTP)]);
    assert_eq!(replica.objects.unstated(), 1, "one read of its rows");
}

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
    replica.write(SINGLE_0, Role::Single, local(3, HTTP));
    replica.register_stray();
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

#[test]
fn a_worker_stands_in_for_another_where_it_takes_every_frame_the_other_takes() {
    use smg_worker::{
        connection::engine::NoConnector,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        model_card::ModelCard,
        runtime::{PeerEntry, PoolPeerIndex},
        worker::{HealthCheckConfig, WorkerStatus},
    };
    use tokio::time::Instant;

    let peer_stands = |peer: Reach, refused: Reach, gateway: GatewayId| -> bool {
        let from_opt = |r: Reachability| match r {
            Reachability::Any => None,
            Reachability::Gateway(g) => Some(g.0),
        };
        let make = |url: &str, row: u64, reach: Reach| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::<NoConnector>::new(url)
                    .models(vec![ModelCard::new(MODEL)])
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..HealthCheckConfig::default()
                    })
                    .peer_entry(PeerEntry(row, reach.wires.bits(), from_opt(reach.from)))
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };
        let workers = [
            make("http://refused:8000", 1, refused),
            make("http://peer:8000", 2, peer),
        ];
        let index = PoolPeerIndex::from_workers(&workers).expect("index built");
        index
            .find_peer((refused.wires.bits(), Some(gateway.0), 1, Instant::now()))
            .is_some_and(|(row, _)| row == 2)
    };

    let me = GatewayId(7);
    let both = HTTP.union(GRPC);
    assert!(peer_stands(any(HTTP), any(HTTP), me));
    assert!(peer_stands(any(both), any(HTTP), me));
    assert!(!peer_stands(any(HTTP), any(both), me));
    assert!(!peer_stands(any(GRPC), any(HTTP), me));
    assert!(peer_stands(any(HTTP), any(WireModes::NONE), me));
    assert!(peer_stands(any(WireModes::NONE), any(WireModes::NONE), me));
    assert!(!peer_stands(any(WireModes::NONE), any(HTTP), me));
    assert!(peer_stands(local(7, HTTP), any(HTTP), me));
    assert!(!peer_stands(local(9, HTTP), any(HTTP), me));
    assert!(!peer_stands(local(9, both), any(WireModes::NONE), me));
    assert!(peer_stands(any(HTTP), local(7, HTTP), me));
    assert!(peer_stands(any(HTTP), local(9, HTTP), me));

    // Exhaustive check across all 8 x 8 wire sets and the three reachabilities against `taken_by`.
    let origins = [
        Reachability::Any,
        Reachability::Gateway(me),
        Reachability::Gateway(GatewayId(9)),
    ];
    for peer_from in origins {
        for peer_bits in 0..8u8 {
            let peer = Reach {
                wires: WireModes::from_bits(peer_bits),
                from: peer_from,
            };
            for ref_bits in 0..8u8 {
                let refused = Reach {
                    wires: WireModes::from_bits(ref_bits),
                    from: Reachability::Any,
                };
                let expected = peer.taken_by(me, None) == Take::Place
                    && (0..3u8)
                        .map(|bit| WireModes::from_bits(1 << bit))
                        .filter(|wire| refused.wires.intersects(*wire))
                        .all(|wire| peer.taken_by(me, Some(wire)) == Take::Place);
                assert_eq!(
                    peer_stands(peer, refused, me),
                    expected,
                    "peer={peer:?} refused={refused:?}"
                );
            }
        }
    }
}

#[cfg(feature = "controller")]
#[test]
fn merged_projection_builds_outside_write_lock() {
    let reach = ListReach::new([any(HTTP), any(HTTP), local(1, HTTP), local(2, HTTP)]);
    let mut hold = None;
    let first = reach.project(GatewayId(1), Some(HTTP), None, &mut hold);
    assert!(matches!(first, super::Projected::Narrowed(&[0, 1, 2], 0)));
    assert_eq!(reach.merges(), 1);

    let local_reach = reach.local.as_ref().expect("host-local index");
    let reader = local_reach.merged.read();
    let started = Barrier::new(2);
    let built_while_read_locked = thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let mut other_hold = None;
            started.wait();
            let got = reach.project(GatewayId(2), Some(HTTP), None, &mut other_hold);
            match got {
                super::Projected::Narrowed(places, undialed) => (places.to_vec(), undialed),
                other => panic!("expected narrowed places, got {other:?}"),
            }
        });
        started.wait();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while reach.merges() < 2 && std::time::Instant::now() < deadline {
            thread::yield_now();
        }
        let done = reach.merges() == 2;
        drop(reader);
        let (places, undialed) = worker.join().expect("worker panicked");
        assert_eq!(places, [0, 1, 3]);
        assert_eq!(undialed, 0);
        done
    });
    assert!(
        built_while_read_locked,
        "merge_sorted must complete without holding the merged write lock"
    );
}

#[cfg(feature = "controller")]
impl ListReach {
    pub(crate) fn published_wire_slice(
        &self,
        gateway: Option<GatewayId>,
        wires: WireModes,
    ) -> Option<&[u32]> {
        let slices = match (&self.local, gateway) {
            (None, None) => &self.by_wire,
            (Some(local), None) => &local.any.index,
            (Some(local), Some(gw)) => &local.owners.get(&gw)?.index,
            (None, Some(_)) => return None,
        };
        let index = match slices {
            super::cache::WireSlices::Staged(index) => index,
            super::cache::WireSlices::Lazy(cell) => cell.get()?,
        };
        let slots = index.slots.as_deref()?;
        let slice = &*slots[usize::from(wires.bits() & index.or.bits())];
        (!slice.is_empty()).then_some(slice)
    }

    pub(crate) fn take_wire_index_builds() -> usize {
        super::WIRE_INDEX_BUILDS.with(|n| n.replace(0))
    }

    pub(crate) fn merges(&self) -> u64 {
        self.stats[0].load(Ordering::Acquire)
    }

    pub(crate) fn takes_calls(&self) -> u64 {
        self.stats[1].load(Ordering::Relaxed)
    }

    pub(crate) fn local_cache_stats(&self) -> (usize, usize) {
        self.local.as_ref().map_or((0, 0), |local| {
            let table = local.merged.read();
            (table.entries.len(), table.places)
        })
    }

    pub(crate) fn with_local_bounds(self, max_entries: usize, max_places: usize) -> Self {
        if let Some(local) = &self.local {
            let mut table = local.merged.write();
            table.max_entries = max_entries;
            table.max_places = max_places;
        }
        self
    }
}
