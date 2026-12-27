use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, Weak,
    },
};

use arc_swap::ArcSwap;
use tokio::sync::watch;

use super::{roster::EngineRoster, subscription::SubscriptionKind};
use crate::{identity::basic::Worker, metrics::writers::Metrics, runtime::WorkerRuntime};

pub(super) type DeliveryGate = Arc<parking_lot::RwLock<bool>>;
pub(super) type DrainedMember = (Arc<dyn Worker>, u64, Arc<AtomicBool>);

pub(super) struct DrainedActive {
    pub abort: tokio::task::AbortHandle,
    pub kind: SubscriptionKind,
    pub roster: Weak<ArcSwap<EngineRoster>>,
    pub drained_members: Arc<OnceLock<Vec<DrainedMember>>>,
    pub done: watch::Receiver<()>,
}

pub(super) struct Member {
    pub worker: Weak<dyn Worker>,
    pub runtime: Option<Weak<WorkerRuntime>>,
    pub unavailable: Option<metrics::Gauge>,
    pub live: DeliveryGate,
    /// Set once the current slot task connects or delivers a load record to this membership;
    /// replaced with a fresh flag whenever a new task spawns for the slot.
    pub connected: Arc<AtomicBool>,
    pub model_id: String,
    pub kind: SubscriptionKind,
    pub refused: bool,
    pub waiting_for_place: bool,
}

/// Whether a stream may reach a worker object: the registry holds it.
pub(super) type Held<'a> = &'a dyn Fn(&Arc<dyn Worker>) -> bool;
pub(super) type MemberConn = (Arc<dyn Worker>, Arc<AtomicBool>);
pub(super) type DrainedSlot<T> = (String, T, Vec<MemberConn>, bool);
type DrainingMember = (usize, Weak<dyn Worker>, Arc<AtomicBool>);
type Wanted = (SubscriptionKind, Arc<dyn Worker>, String);

struct EngineSlot<T> {
    members: HashMap<String, Member>,
    task: Option<T>,
}

impl<T> Default for EngineSlot<T> {
    fn default() -> Self {
        Self {
            members: HashMap::new(),
            task: None,
        }
    }
}

impl<T> EngineSlot<T> {
    /// Events where a member asks for them, carried by the lowest rank that asks for that kind;
    /// only a live, non-refused member whose object `held` passes asks.
    fn wants(&self, held: Held<'_>) -> Option<Wanted> {
        self.members
            .iter()
            .filter(|(_, member)| !member.refused)
            .filter_map(|(url, member)| Some((url, member, member.worker.upgrade().filter(held)?)))
            .min_by_key(|(url, member, worker)| {
                let loads = member.kind != SubscriptionKind::Events;
                (loads, worker.dp_rank(), *url)
            })
            .map(|(_, member, worker)| (member.kind, worker, member.model_id.clone()))
    }
}

struct GenEntry {
    worker: Weak<dyn Worker>,
    count: u64,
    connected_drained: bool,
    retrying_gen: Option<u64>,
}

/// Join and leave generations by object address. The `Weak` pins the allocation, so an address
/// names one object while its entry stands, and pruning drops only dead objects: a live object's
/// count never restarts (even on `Slots::drain`), so two equal reads mean no bump between.
#[derive(Default)]
pub(super) struct JoinGens {
    gens: HashMap<usize, GenEntry>,
    prune_at: usize,
}

impl JoinGens {
    pub(super) fn get(&self, worker: &Arc<dyn Worker>) -> u64 {
        self.gens
            .get(&Arc::as_ptr(worker).addr())
            .map_or(0, |e| e.count)
    }

    pub(super) fn is_connected_drained(&self, worker: &Arc<dyn Worker>) -> bool {
        self.gens
            .get(&Arc::as_ptr(worker).addr())
            .is_some_and(|e| e.connected_drained)
    }

    pub(super) fn unstarted_gen(&self, worker: &Arc<dyn Worker>) -> Option<u64> {
        match self.gens.get(&Arc::as_ptr(worker).addr()) {
            None => Some(0),
            Some(e) if e.connected_drained => None,
            Some(e) if e.count == 0 => Some(0),
            Some(e) => e.retrying_gen.filter(|&g| g == e.count),
        }
    }

    fn entry_mut(&mut self, worker: &Arc<dyn Worker>) -> &mut GenEntry {
        let addr = Arc::as_ptr(worker).addr();
        if !self.gens.contains_key(&addr) && self.gens.len() >= self.prune_at {
            self.prune_dead();
        }
        self.gens.entry(addr).or_insert_with(|| GenEntry {
            worker: Arc::downgrade(worker),
            count: 0,
            connected_drained: false,
            retrying_gen: None,
        })
    }

    fn bump(&mut self, worker: &Arc<dyn Worker>) -> &mut GenEntry {
        let e = self.entry_mut(worker);
        e.count += 1;
        e
    }

    fn mark_joined(&mut self, worker: &Arc<dyn Worker>) {
        let e = self.bump(worker);
        e.connected_drained = false;
        e.retrying_gen = None;
    }

    fn mark_connected_drained(&mut self, worker: &Arc<dyn Worker>) {
        let e = self.bump(worker);
        e.connected_drained = true;
        e.retrying_gen = None;
    }

    fn record_retrying_gen(&mut self, worker: &Arc<dyn Worker>, expected: u64) {
        if let Some(e) = self.gens.get_mut(&Arc::as_ptr(worker).addr()) {
            if !e.connected_drained && e.count == expected {
                e.retrying_gen = Some(expected);
            }
        }
    }

    fn clear_retrying_gen(&mut self, worker: &Arc<dyn Worker>) {
        if let Some(e) = self.gens.get_mut(&Arc::as_ptr(worker).addr()) {
            e.retrying_gen = None;
        }
    }

    fn prune_dead(&mut self) {
        self.gens.retain(|_, e| e.worker.strong_count() > 0);
        self.prune_at = self.gens.len().saturating_mul(2).max(64);
    }
}

/// The slots by key. A slot stands while it has a member or a task; `get`,
/// `get_mut`, `insert`, `remove` and `values` read and write the tasks as a
/// map of them would.
pub(super) struct Slots<T> {
    engines: HashMap<String, EngineSlot<T>>,
    /// Each member's slot, by the member's URL: a URL has one member.
    keys: HashMap<String, String>,
    pub(super) leaving: HashMap<String, (u64, watch::Receiver<()>)>,
    pub(super) retire_cancels: HashMap<String, (Arc<AtomicBool>, Option<String>)>,
    /// Mutated only under the collector's slot lock (via `join`, `leave`, `drain`,
    /// `finish_draining`, `mark_connected_drained`, and retrying-gen helpers), and compared under
    /// that lock; the inner mutex lets `arm_retire` and unstarted-stall cleanup snapshot before
    /// awaiting the slot lock.
    pub(super) join_gens: Arc<parking_lot::Mutex<JoinGens>>,
    draining_by_task: HashMap<u64, (Vec<DrainingMember>, DrainedActive)>,
    /// Active drained-task count by worker handle address; `Weak` entries in `draining_by_task` pin
    /// each address.
    draining_workers: HashMap<usize, usize>,
    waiting_count: usize,
    #[cfg(test)]
    pub(super) before_retire_stall: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self {
            engines: HashMap::new(),
            keys: HashMap::new(),
            leaving: HashMap::new(),
            retire_cancels: HashMap::new(),
            join_gens: Arc::default(),
            draining_by_task: HashMap::new(),
            draining_workers: HashMap::new(),
            waiting_count: 0,
            #[cfg(test)]
            before_retire_stall: parking_lot::Mutex::new(None),
        }
    }
}

impl<T> Slots<T> {
    pub(super) fn get(&self, key: &str) -> Option<&T> {
        self.engines.get(key)?.task.as_ref()
    }

    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut T> {
        self.engines.get_mut(key)?.task.as_mut()
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &T> {
        self.engines.values().filter_map(|slot| slot.task.as_ref())
    }

    pub(super) fn insert(&mut self, key: String, task: T) {
        self.engines.entry(key).or_default().task = Some(task);
    }

    pub(super) fn remove(&mut self, key: &str) -> Option<T> {
        let task = self.engines.get_mut(key)?.task.take();
        self.prune(key);
        task
    }

    /// Empty every slot: the members are dropped and each task is handed out with its live
    /// members. Members of a slot whose task passes `active` get a generation bump, so no guard
    /// armed before the drain clears a stall that task's stream may still set.
    pub(super) fn drain(&mut self, mut active: impl FnMut(&T) -> bool) -> Vec<DrainedSlot<T>> {
        self.keys.clear();
        self.retire_cancels.clear();
        self.waiting_count = 0;
        let mut gens = self.join_gens.lock();
        let mut out = Vec::with_capacity(self.engines.len());
        for (key, slot) in self.engines.drain() {
            let Some(task) = slot.task else {
                continue;
            };
            let members: Vec<_> = slot
                .members
                .into_values()
                .filter_map(|m| Some((m.worker.upgrade()?, m.connected)))
                .collect();
            let was_active = active(&task);
            if was_active {
                for (worker, _) in &members {
                    gens.bump(worker);
                }
            }
            out.push((key, task, members, was_active));
        }
        gens.prune_dead();
        out
    }

    pub(super) fn mark_draining(&mut self, id: u64, members: &[MemberConn], active: DrainedActive) {
        let mut tracked = Vec::with_capacity(members.len());
        for (worker, connected) in members {
            let addr = Arc::as_ptr(worker).addr();
            *self.draining_workers.entry(addr).or_insert(0) += 1;
            tracked.push((addr, Arc::downgrade(worker), Arc::clone(connected)));
        }
        if let Some((prev, _)) = self.draining_by_task.insert(id, (tracked, active)) {
            for (addr, _, _) in prev {
                self.decrement_draining(addr);
            }
        }
    }

    pub(super) fn draining_ids(&self) -> Vec<u64> {
        self.draining_by_task.keys().copied().collect()
    }

    pub(super) fn draining_active(&self, id: u64) -> Option<&DrainedActive> {
        self.draining_by_task.get(&id).map(|(_, active)| active)
    }

    pub(super) fn finish_draining(&mut self, id: u64) -> Option<DrainedActive> {
        let (tracked, active) = self.draining_by_task.remove(&id)?;
        for &(addr, _, _) in &tracked {
            self.decrement_draining(addr);
        }
        let mut gens = self.join_gens.lock();
        for (_, weak, connected) in tracked {
            if connected.load(Ordering::SeqCst) {
                if let Some(worker) = weak.upgrade() {
                    gens.mark_connected_drained(&worker);
                }
            }
        }
        Some(active)
    }

    fn decrement_draining(&mut self, addr: usize) {
        if let Some(count) = self.draining_workers.get_mut(&addr) {
            if *count <= 1 {
                self.draining_workers.remove(&addr);
            } else {
                *count -= 1;
            }
        }
    }

    pub(super) fn is_draining(&self, worker: &Arc<dyn Worker>) -> bool {
        self.draining_workers
            .contains_key(&Arc::as_ptr(worker).addr())
    }

    pub(super) fn join_gen(&self, worker: &Arc<dyn Worker>) -> u64 {
        self.join_gens.lock().get(worker)
    }

    pub(super) fn is_connected_drained(&self, worker: &Arc<dyn Worker>) -> bool {
        self.join_gens.lock().is_connected_drained(worker)
    }

    pub(super) fn unstarted_gen(&self, worker: &Arc<dyn Worker>) -> Option<u64> {
        self.join_gens.lock().unstarted_gen(worker)
    }

    pub(super) fn mark_connected_drained(&self, worker: &Arc<dyn Worker>) {
        self.join_gens.lock().mark_connected_drained(worker);
    }

    pub(super) fn record_retrying_gen(&self, worker: &Arc<dyn Worker>, expected: u64) {
        self.join_gens.lock().record_retrying_gen(worker, expected);
    }

    pub(super) fn clear_retrying_gen(&self, worker: &Arc<dyn Worker>) {
        self.join_gens.lock().clear_retrying_gen(worker);
    }

    /// `worker` asks for a `kind` stream of the slot under `key`, in place of
    /// the member under its URL, whichever slot held it.
    pub(super) fn join(
        &mut self,
        key: &str,
        worker: &Arc<dyn Worker>,
        model_id: String,
        kind: SubscriptionKind,
    ) -> Option<Member> {
        let member = Member {
            worker: Arc::downgrade(worker),
            runtime: worker.runtime_state().as_ref().map(Arc::downgrade),
            unavailable: (kind == SubscriptionKind::Events)
                .then(|| Metrics::kv_events_unavailable_gauge(worker.url())),
            live: Arc::new(parking_lot::RwLock::new(true)),
            connected: Arc::new(AtomicBool::new(false)),
            model_id,
            kind,
            refused: false,
            waiting_for_place: false,
        };
        let filed = self.keys.get(worker.url()).filter(|old| *old != key);
        if let Some(old) = filed.cloned() {
            self.leave(&old, worker.url());
        }
        if let Some((cancel, _)) = self.retire_cancels.remove(worker.url()) {
            cancel.store(true, Ordering::Relaxed);
        }
        self.join_gens.lock().mark_joined(worker);
        self.keys.insert(worker.url().to_string(), key.to_string());
        let slot = self.engines.entry(key.to_string()).or_default();
        let old = slot.members.insert(worker.url().to_string(), member);
        if let Some(prev) = &old {
            *prev.live.write() = false;
        }
        self.waiting_count -= usize::from(old.as_ref().is_some_and(|m| m.waiting_for_place));
        old
    }

    pub(super) fn member(&self, key: &str, url: &str) -> Option<&Member> {
        self.engines.get(key)?.members.get(url)
    }

    pub(super) fn reset_connected(&mut self, key: &str) {
        if let Some(slot) = self.engines.get_mut(key) {
            for member in slot.members.values_mut() {
                member.connected = Arc::new(AtomicBool::new(false));
            }
        }
    }

    pub(super) fn refuse(&mut self, key: &str, url: &str) {
        if let Some(m) = self
            .engines
            .get_mut(key)
            .and_then(|s| s.members.get_mut(url))
        {
            self.waiting_count -= usize::from(std::mem::replace(&mut m.waiting_for_place, false));
            m.refused = true;
            *m.live.write() = false;
        }
    }

    pub(super) fn clear_refused(&mut self, key: &str, url: &str) {
        if let Some(m) = self
            .engines
            .get_mut(key)
            .and_then(|s| s.members.get_mut(url))
        {
            if std::mem::replace(&mut m.refused, false) {
                m.live = Arc::new(parking_lot::RwLock::new(true));
            }
        }
    }

    pub(super) fn set_waiting(&mut self, key: &str, url: &str, waiting: bool) -> bool {
        let Some(m) = self
            .engines
            .get_mut(key)
            .and_then(|s| s.members.get_mut(url))
        else {
            return false;
        };
        let next = waiting && !m.refused && m.kind == SubscriptionKind::Events;
        self.waiting_count = self.waiting_count + usize::from(next)
            - usize::from(std::mem::replace(&mut m.waiting_for_place, next));
        next
    }

    pub(super) fn leave(&mut self, key: &str, worker_url: &str) -> Option<Member> {
        let left = self.engines.get_mut(key)?.members.remove(worker_url)?;
        *left.live.write() = false;
        self.waiting_count -= usize::from(left.waiting_for_place);
        self.keys.remove(worker_url);
        self.prune(key);
        if let Some(worker) = left.worker.upgrade() {
            self.join_gens.lock().bump(&worker);
        }
        Some(left)
    }

    pub(super) fn key_of(&self, worker_url: &str) -> Option<&str> {
        self.keys.get(worker_url).map(String::as_str)
    }

    pub(super) fn workers(&self, key: &str, held: Held<'_>) -> Vec<Arc<dyn Worker>> {
        let slot = self.engines.get(key);
        let members = slot.into_iter().flat_map(|slot| slot.members.values());
        let live = members
            .filter(|m| !m.refused)
            .filter_map(|member| member.worker.upgrade().filter(held));
        live.collect()
    }

    pub(super) fn workers_with_connected(&self, key: &str, held: Held<'_>) -> Vec<MemberConn> {
        let slot = self.engines.get(key);
        let members = slot.into_iter().flat_map(|slot| slot.members.values());
        members
            .filter(|m| !m.refused)
            .filter_map(|m| Some((m.worker.upgrade().filter(held)?, Arc::clone(&m.connected))))
            .collect()
    }

    pub(super) fn events_members(&self, key: &str, held: Held<'_>) -> Vec<Arc<dyn Worker>> {
        self.engines
            .get(key)
            .into_iter()
            .flat_map(|s| s.members.values())
            .filter(|m| !m.refused && m.kind == SubscriptionKind::Events)
            .filter_map(|m| m.worker.upgrade().filter(held))
            .collect()
    }

    pub(super) fn has_events_member_except(
        &self,
        skip_key: &str,
        model: &str,
        held: Held<'_>,
    ) -> bool {
        let ok = |m: &Member| {
            !m.refused
                && m.kind == SubscriptionKind::Events
                && m.model_id == model
                && m.worker.upgrade().as_ref().is_some_and(held)
        };
        self.engines
            .iter()
            .filter(|(key, _)| key.as_str() != skip_key)
            .flat_map(|(_, slot)| slot.members.values())
            .any(ok)
    }

    pub(super) fn any_waiting(&self) -> bool {
        self.waiting_count > 0
    }

    /// Whether the slot's member under `worker`'s URL is this object (the
    /// address alone: the object's vtable is no part of its identity).
    pub(super) fn holds(&self, key: &str, worker: &Arc<dyn Worker>) -> bool {
        self.engines
            .get(key)
            .and_then(|slot| slot.members.get(worker.url()))
            .is_some_and(|member| std::ptr::addr_eq(member.worker.as_ptr(), Arc::as_ptr(worker)))
    }

    pub(super) fn member_kind(&self, key: &str, w: &Arc<dyn Worker>) -> Option<SubscriptionKind> {
        let member = self.engines.get(key)?.members.get(w.url())?;
        std::ptr::addr_eq(member.worker.as_ptr(), Arc::as_ptr(w)).then_some(member.kind)
    }

    pub(super) fn urls(&self) -> Vec<String> {
        self.keys.keys().cloned().collect()
    }

    pub(super) fn wants(&self, key: &str, held: Held<'_>) -> Option<Wanted> {
        self.engines.get(key)?.wants(held)
    }

    fn prune(&mut self, key: &str) {
        let slot = self.engines.get(key);
        if slot.is_some_and(|slot| slot.members.is_empty() && slot.task.is_none()) {
            self.engines.remove(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Held, Slots};
    use crate::{
        identity::basic::{ConnectionMode, Worker},
        kv_events::SubscriptionKind::{self, Events, Loads},
        test_support::{no_health_check, BasicWorkerBuilder},
    };

    const ENGINE: &str = "grpc://slots:9000";

    fn rank_worker(rank: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(ENGINE)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .dp_config(rank, 4)
                .build(),
        )
    }

    fn wanted(slots: &Slots<u8>) -> Option<(SubscriptionKind, Option<usize>, String)> {
        let (kind, carrier, model) = slots.wants(ENGINE, &|_| true)?;
        Some((kind, carrier.dp_rank(), model))
    }

    #[test]
    fn a_slot_holds_the_object_that_joined_under_its_url() {
        let mut slots = Slots::<u8>::default();
        let (first, replacement, other) = (rank_worker(0), rank_worker(0), rank_worker(1));
        assert!(!slots.holds(ENGINE, &first), "nothing has joined");

        slots.join(ENGINE, &first, "m".to_string(), Loads);
        assert!(slots.holds(ENGINE, &first));
        assert!(!slots.holds(ENGINE, &replacement), "another object");
        assert!(!slots.holds(ENGINE, &other), "another URL");
        assert!(!slots.holds(first.url(), &first), "another slot");

        slots.join(ENGINE, &replacement, "m".to_string(), Loads);
        assert!(slots.holds(ENGINE, &replacement), "it took the URL's place");
        assert!(!slots.holds(ENGINE, &first));
        assert_eq!(slots.engines[ENGINE].members.len(), 1);

        slots.leave(ENGINE, replacement.url());
        assert!(!slots.holds(ENGINE, &replacement));
    }

    /// A URL has one member, in one slot: a worker that joins under another
    /// key leaves the slot that held its URL, which goes with its last member.
    #[test]
    fn a_url_has_one_member_in_one_slot() {
        let mut slots = Slots::<u8>::default();
        let (first, second) = (rank_worker(0), rank_worker(0));
        let url = first.url();
        assert_eq!(slots.key_of(url), None);

        slots.join(ENGINE, &first, "m".to_string(), Loads);
        assert_eq!(slots.key_of(url), Some(ENGINE));
        slots.join(url, &second, "m".to_string(), Events);
        assert_eq!(
            slots.key_of(url),
            Some(url),
            "the URL moved with its worker"
        );
        assert!(slots.holds(url, &second) && !slots.holds(ENGINE, &first));
        assert!(
            !slots.engines.contains_key(ENGINE),
            "the slot it left went with its last member"
        );

        slots.leave(ENGINE, url);
        assert_eq!(slots.key_of(url), Some(url), "another slot's leave");
        slots.leave(url, url);
        assert_eq!(slots.key_of(url), None);

        slots.join(ENGINE, &first, "m".to_string(), Loads);
        assert!(slots.drain(|_| true).is_empty(), "no task");
        assert_eq!(slots.key_of(url), None, "a drain forgets the URLs too");
    }

    /// The workers of a slot are its members whose objects are alive and
    /// held: no other is reached by a stream, and no other carries one.
    #[test]
    fn a_slots_workers_are_its_live_members_that_are_held() {
        let mut slots = Slots::<u8>::default();
        assert!(slots.workers(ENGINE, &|_| true).is_empty(), "no slot");

        let mut workers: Vec<_> = (0..3).map(rank_worker).collect();
        for worker in &workers {
            slots.join(ENGINE, worker, "m".to_string(), Loads);
        }
        let elsewhere = rank_worker(3);
        slots.join("grpc://elsewhere:9000", &elsewhere, "m".to_string(), Loads);
        let ranks = |slots: &Slots<u8>, held: Held<'_>| {
            let workers = slots.workers(ENGINE, held);
            let mut ranks: Vec<_> = workers.iter().map(|worker| worker.dp_rank()).collect();
            ranks.sort_unstable();
            ranks
        };
        assert_eq!(ranks(&slots, &|_| true), [Some(0), Some(1), Some(2)]);
        let not_rank_two: Held<'_> = &|worker| worker.dp_rank() != Some(2);
        assert_eq!(ranks(&slots, not_rank_two), [Some(0), Some(1)]);
        let carrier = slots.wants(ENGINE, &|worker| worker.dp_rank() != Some(0));
        assert_eq!(
            carrier.and_then(|(_, carrier, _)| carrier.dp_rank()),
            Some(1),
            "a member that is not held carries nothing"
        );

        workers.remove(1);
        assert_eq!(
            ranks(&slots, &|_| true),
            [Some(0), Some(2)],
            "a member whose object is gone is no worker of the slot"
        );
    }

    /// A slot wants events as soon as one member asks for them, carried by the
    /// lowest rank that asks for that kind, under that member's model. A
    /// member whose object is gone asks for nothing.
    #[test]
    fn a_slot_wants_events_before_loads_and_its_lowest_rank_carries() {
        let mut slots = Slots::<u8>::default();
        assert_eq!(wanted(&slots), None, "no slot");

        let workers: Vec<_> = (0..4).map(rank_worker).collect();
        slots.join(ENGINE, &workers[3], "three".to_string(), Loads);
        slots.join(ENGINE, &workers[1], "one".to_string(), Loads);
        assert_eq!(wanted(&slots), Some((Loads, Some(1), "one".to_string())));

        slots.join(ENGINE, &workers[2], "two".to_string(), Events);
        assert_eq!(wanted(&slots), Some((Events, Some(2), "two".to_string())));
        slots.join(ENGINE, &workers[0], "zero".to_string(), Events);
        assert_eq!(wanted(&slots), Some((Events, Some(0), "zero".to_string())));

        slots.leave(ENGINE, workers[0].url());
        slots.leave(ENGINE, workers[2].url());
        assert_eq!(wanted(&slots), Some((Loads, Some(1), "one".to_string())));

        let mut workers = workers;
        workers.remove(1);
        assert_eq!(
            wanted(&slots),
            Some((Loads, Some(3), "three".to_string())),
            "the member whose object is gone carries nothing"
        );
        drop(workers);
        assert_eq!(wanted(&slots), None, "no member's object is left");
    }

    #[test]
    fn a_slot_stands_while_it_has_a_member_or_a_task() {
        let mut slots = Slots::<u8>::default();
        let worker = rank_worker(0);
        let url = worker.url();

        slots.join(ENGINE, &worker, "m".to_string(), Loads);
        slots.leave(ENGINE, "grpc://slots:9000@9");
        slots.leave("grpc://elsewhere:9000", url);
        assert_eq!(
            slots.engines.len(),
            1,
            "another URL's leave changes nothing"
        );
        slots.leave(ENGINE, url);
        assert!(slots.engines.is_empty(), "the last member took the slot");

        slots.join(ENGINE, &worker, "m".to_string(), Loads);
        slots.insert(ENGINE.to_string(), 7);
        if let Some(task) = slots.get_mut(ENGINE) {
            *task += 1;
        }
        assert_eq!(slots.get(ENGINE), Some(&8));
        slots.leave(ENGINE, url);
        assert_eq!(slots.get(ENGINE), Some(&8), "the task keeps the slot");
        assert_eq!(slots.remove(ENGINE), Some(8));
        assert!(slots.engines.is_empty(), "the task took the slot");

        slots.join(ENGINE, &worker, "m".to_string(), Loads);
        slots.insert(ENGINE.to_string(), 1);
        assert_eq!(slots.remove(ENGINE), Some(1));
        assert_eq!(slots.remove(ENGINE), None, "the slot has no task");
        assert!(slots.holds(ENGINE, &worker), "the member keeps the slot");

        slots.insert("grpc://elsewhere:9000".to_string(), 2);
        assert_eq!(slots.values().copied().collect::<Vec<_>>(), [2]);
        let drained = slots.drain(|_| true);
        assert_eq!(drained.len(), 1);
        assert_eq!(
            (drained[0].0.as_str(), drained[0].1),
            ("grpc://elsewhere:9000", 2)
        );
        assert!(drained[0].2.is_empty());
        assert!(slots.engines.is_empty(), "a drain takes the members too");
    }

    #[test]
    fn events_members_and_leave_track_kind_and_runtime() {
        let mut slots = Slots::<u8>::default();
        let (events, loads) = (rank_worker(0), rank_worker(1));
        let events_rt = events.runtime_state().expect("runtime");

        slots.join(ENGINE, &events, "m".to_string(), Events);
        slots.join(ENGINE, &loads, "m".to_string(), Loads);
        assert!(slots.has_events_member_except("", "m", &|_| true));
        assert!(!slots.has_events_member_except("", "other", &|_| true));
        assert_eq!(slots.events_members(ENGINE, &|_| true).len(), 1);
        assert_eq!(
            slots.member(ENGINE, events.url()).map(|m| m.kind),
            Some(Events)
        );

        let left = slots.leave(ENGINE, events.url()).expect("member left");
        assert_eq!(left.kind, Events);
        assert!(left
            .runtime
            .and_then(|r| r.upgrade())
            .is_some_and(|rt| Arc::ptr_eq(&rt, &events_rt)));
        assert!(!slots.has_events_member_except("", "m", &|_| true));
        assert!(slots.events_members(ENGINE, &|_| true).is_empty());
        assert_eq!(slots.workers(ENGINE, &|_| true).len(), 1);
    }

    #[test]
    fn join_cancels_only_joining_urls_pending_retirement_token() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut slots = Slots::<u8>::default();
        let (rank0, rank1) = (rank_worker(0), rank_worker(1));
        let token0 = Arc::new(AtomicBool::new(false));
        let token1 = Arc::new(AtomicBool::new(false));
        slots
            .retire_cancels
            .insert(rank0.url().to_string(), (Arc::clone(&token0), None));
        slots.retire_cancels.insert(
            rank1.url().to_string(),
            (Arc::clone(&token1), Some(ENGINE.to_string())),
        );

        let rank0_b = rank_worker(0);
        assert!(rank0_b.inherit_shared_state_from(&*rank0));
        assert!(Arc::ptr_eq(
            &rank0.runtime_state().expect("rt0"),
            &rank0_b.runtime_state().expect("rt0_b")
        ));

        let gen0_before = slots.join_gen(&rank0);
        let gen0_b_before = slots.join_gen(&rank0_b);
        let gen1_before = slots.join_gen(&rank1);
        slots.join(ENGINE, &rank0, "m".to_string(), Loads);
        assert_eq!(slots.join_gen(&rank0), gen0_before + 1);
        assert_eq!(slots.join_gen(&rank0_b), gen0_b_before);
        assert_eq!(slots.join_gen(&rank1), gen1_before);
        assert!(token0.load(Ordering::Relaxed));
        assert!(!token1.load(Ordering::Relaxed));
        assert!(!slots.retire_cancels.contains_key(rank0.url()));
        assert!(slots.retire_cancels.contains_key(rank1.url()));

        slots.leave(ENGINE, rank0.url());
        assert_eq!(slots.join_gen(&rank0), gen0_before + 2);
        assert_eq!(slots.join_gen(&rank0_b), gen0_b_before);

        for _ in 0..63 {
            let ephemeral = rank_worker(2);
            slots.join(ENGINE, &ephemeral, "m".to_string(), Loads);
        }
        let rank3 = rank_worker(3);
        slots.join(ENGINE, &rank3, "m".to_string(), Loads);
        slots.insert(ENGINE.to_string(), 1);
        assert_eq!(slots.join_gens.lock().gens.len(), 2);
        assert_eq!(slots.join_gen(&rank0), gen0_before + 2);
        assert_eq!(slots.join_gen(&rank3), 1);

        let removing_member: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://removing:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .dp_config(0, 4)
                .build(),
        );
        slots.join(
            "grpc://removing:9000",
            &removing_member,
            "m".to_string(),
            Loads,
        );
        slots.insert("grpc://removing:9000".to_string(), 0);
        let taskless_member: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://notask:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .dp_config(0, 4)
                .build(),
        );
        slots.join(
            "grpc://notask:9000",
            &taskless_member,
            "m".to_string(),
            Loads,
        );

        {
            let dead = rank_worker(2);
            slots.join(ENGINE, &dead, "m".to_string(), Loads);
        }
        assert_eq!(slots.join_gens.lock().gens.len(), 5);
        assert!(slots.retire_cancels.contains_key(rank1.url()));

        slots.drain(|&task| task == 1);
        assert!(slots.retire_cancels.is_empty());
        assert_eq!(slots.join_gens.lock().gens.len(), 4);
        assert_eq!(slots.join_gen(&rank0), gen0_before + 2);
        assert_eq!(slots.join_gen(&rank3), 2);
        assert_eq!(slots.join_gen(&removing_member), 1);
        assert_eq!(slots.join_gen(&taskless_member), 1);

        drop((rank3, removing_member, taskless_member));
        slots.drain(|_| true);
        assert_eq!(slots.join_gens.lock().gens.len(), 1);
        assert_eq!(slots.join_gen(&rank0), gen0_before + 2);
    }

    #[test]
    fn a_refused_member_asks_for_nothing_until_another_object_joins_in_its_place() {
        let mut slots = Slots::<u8>::default();
        let (events, loads) = (rank_worker(0), rank_worker(1));
        slots.join(ENGINE, &events, "m".to_string(), Events);
        slots.join(ENGINE, &loads, "m".to_string(), Loads);
        assert_eq!(wanted(&slots), Some((Events, Some(0), "m".to_string())));
        assert!(slots.has_events_member_except("", "m", &|_| true));

        assert!(slots.set_waiting(ENGINE, events.url(), true));
        assert!(slots.any_waiting());
        assert_eq!(slots.waiting_count, 1);
        assert!(slots
            .member(ENGINE, events.url())
            .is_some_and(|m| m.waiting_for_place));
        slots.refuse(ENGINE, events.url());
        assert!(!slots.any_waiting());
        assert_eq!(slots.waiting_count, 0);
        assert!(slots
            .member(ENGINE, events.url())
            .is_some_and(|m| m.refused));
        assert_eq!(wanted(&slots), Some((Loads, Some(1), "m".to_string())));
        assert!(!slots.has_events_member_except("", "m", &|_| true));
        assert!(slots.events_members(ENGINE, &|_| true).is_empty());
        assert_eq!(slots.workers(ENGINE, &|_| true).len(), 1);
        assert!(slots.holds(ENGINE, &events));

        slots.leave(ENGINE, loads.url());
        assert_eq!(wanted(&slots), None);

        let again = rank_worker(0);
        slots.join(ENGINE, &again, "m".to_string(), Events);
        assert!(!slots.member(ENGINE, again.url()).is_some_and(|m| m.refused));
        assert_eq!(wanted(&slots), Some((Events, Some(0), "m".to_string())));
    }

    #[test]
    fn waiting_count_tracks_set_replace_move_leave_refuse_and_drain() {
        let mut slots = Slots::<u8>::default();
        let (r0, r1, r2) = (rank_worker(0), rank_worker(1), rank_worker(2));
        slots.join(ENGINE, &r0, "m".to_string(), Events);
        slots.join(ENGINE, &r1, "m".to_string(), Events);
        slots.join(ENGINE, &r2, "m".to_string(), Loads);
        assert!(!slots.any_waiting());

        assert!(!slots.set_waiting(ENGINE, r2.url(), true));
        assert_eq!(slots.waiting_count, 0);

        assert!(slots.set_waiting(ENGINE, r0.url(), true));
        assert!(slots.set_waiting(ENGINE, r0.url(), true));
        assert!(slots.set_waiting(ENGINE, r1.url(), true));
        assert_eq!(slots.waiting_count, 2);
        assert!(slots.any_waiting());

        let r0_v2 = rank_worker(0);
        slots.join(ENGINE, &r0_v2, "m".to_string(), Events);
        assert_eq!(slots.waiting_count, 1);

        let r1_moved = rank_worker(1);
        slots.join("grpc://other:9000", &r1_moved, "m".to_string(), Events);
        assert_eq!(slots.waiting_count, 0);
        assert!(!slots.any_waiting());

        assert!(slots.set_waiting(ENGINE, r0_v2.url(), true));
        assert!(slots.set_waiting("grpc://other:9000", r1_moved.url(), true));
        assert_eq!(slots.waiting_count, 2);
        slots.leave(ENGINE, r0_v2.url());
        assert_eq!(slots.waiting_count, 1);
        slots.drain(|_| true);
        assert_eq!(slots.waiting_count, 0);
        assert!(!slots.any_waiting());
    }

    #[test]
    fn clear_refused_reopens_refused_gate_and_preserves_live_gate() {
        let mut slots = Slots::<u8>::default();
        let (events, loads) = (rank_worker(0), rank_worker(1));
        slots.join(ENGINE, &events, "m".to_string(), Events);
        slots.join(ENGINE, &loads, "m".to_string(), Loads);

        let loads_gate = Arc::clone(&slots.member(ENGINE, loads.url()).expect("loads").live);
        slots.clear_refused(ENGINE, loads.url());
        let loads_gate_after = &slots.member(ENGINE, loads.url()).expect("loads").live;
        assert!(Arc::ptr_eq(&loads_gate, loads_gate_after));
        assert!(*loads_gate_after.read());

        let old_events_gate = Arc::clone(&slots.member(ENGINE, events.url()).expect("events").live);
        slots.refuse(ENGINE, events.url());
        assert!(slots
            .member(ENGINE, events.url())
            .is_some_and(|m| m.refused));
        assert!(!*old_events_gate.read());

        slots.clear_refused(ENGINE, events.url());
        let reopened = slots.member(ENGINE, events.url()).expect("events");
        assert!(!reopened.refused);
        assert!(!Arc::ptr_eq(&old_events_gate, &reopened.live));
        assert!(!*old_events_gate.read());
        assert!(*reopened.live.read());
        assert_eq!(wanted(&slots), Some((Events, Some(0), "m".to_string())));
    }

    #[test]
    fn has_events_member_except_skips_only_named_slot() {
        let mut slots = Slots::<u8>::default();
        let (events, other) = (rank_worker(0), rank_worker(1));
        let other_engine = "grpc://other-slots:9000";
        slots.join(ENGINE, &events, "m".to_string(), Events);
        slots.join(other_engine, &other, "m".to_string(), Events);
        assert!(slots.has_events_member_except(ENGINE, "m", &|_| true));

        slots.leave(other_engine, other.url());
        assert!(!slots.has_events_member_except(ENGINE, "m", &|_| true));
        assert!(slots.has_events_member_except(other_engine, "m", &|_| true));
    }
}
