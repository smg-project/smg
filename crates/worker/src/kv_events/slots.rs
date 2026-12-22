use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

use tokio::sync::watch;

use super::{roster::DeliveryGate, subscription::SubscriptionKind};
use crate::{identity::basic::Worker, metrics::writers::Metrics, runtime::WorkerRuntime};

pub(super) struct Member {
    pub worker: Weak<dyn Worker>,
    pub runtime: Option<Weak<WorkerRuntime>>,
    pub unavailable: Option<metrics::Gauge>,
    pub delivery: Arc<DeliveryGate>,
    pub model_id: String,
    pub kind: SubscriptionKind,
    pub refused: bool,
    pub waiting_for_place: bool,
}

pub(super) struct Leaving {
    pub id: u64,
    pub slot_key: String,
    pub stream_id: u64,
    pub done: watch::Receiver<()>,
    pub forget_loads: Vec<(Weak<dyn Worker>, bool)>,
    pub delivery_only: bool,
}

/// Whether a stream may reach a worker object: the registry holds it.
pub(super) type Held<'a> = &'a dyn Fn(&Arc<dyn Worker>) -> bool;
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

/// The slots by key. A slot stands while it has a member or a task; `get`,
/// `get_mut`, `insert`, `remove` and `values` read and write the tasks as a
/// map of them would.
pub(super) struct Slots<T> {
    engines: HashMap<String, EngineSlot<T>>,
    /// Each member's slot, by the member's URL: a URL has one member.
    keys: HashMap<String, String>,
    pub(super) leaving: HashMap<String, Vec<Leaving>>,
    pub(super) forget_slots: HashMap<String, std::collections::HashSet<String>>,
    waiting_count: usize,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self {
            engines: HashMap::new(),
            keys: HashMap::new(),
            leaving: HashMap::new(),
            forget_slots: HashMap::new(),
            waiting_count: 0,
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

    pub(super) fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.engines
            .iter()
            .filter_map(|(key, slot)| Some((key.as_str(), slot.task.as_ref()?)))
    }

    pub(super) fn insert(&mut self, key: String, task: T) {
        self.engines.entry(key).or_default().task = Some(task);
    }

    pub(super) fn remove(&mut self, key: &str) -> Option<T> {
        let task = self.engines.get_mut(key)?.task.take();
        self.prune(key);
        task
    }

    /// Empty every slot: the members are dropped and the tasks handed out.
    pub(super) fn drain(&mut self) -> Vec<(String, T)> {
        self.keys.clear();
        self.forget_slots.clear();
        self.waiting_count = 0;
        self.engines
            .drain()
            .filter_map(|(key, slot)| Some((key, slot.task?)))
            .collect()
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
            delivery: Arc::default(),
            model_id,
            kind,
            refused: false,
            waiting_for_place: false,
        };
        let filed = self.keys.get(worker.url()).filter(|old| *old != key);
        if let Some(old) = filed.cloned() {
            self.leave(&old, worker.url());
        }
        self.keys.insert(worker.url().to_string(), key.to_string());
        let slot = self.engines.entry(key.to_string()).or_default();
        let old = slot.members.insert(worker.url().to_string(), member);
        self.waiting_count -= usize::from(old.as_ref().is_some_and(|m| m.waiting_for_place));
        old
    }

    pub(super) fn member(&self, key: &str, url: &str) -> Option<&Member> {
        self.engines.get(key)?.members.get(url)
    }

    pub(super) fn refuse(&mut self, key: &str, url: &str) {
        if let Some(m) = self
            .engines
            .get_mut(key)
            .and_then(|s| s.members.get_mut(url))
        {
            self.waiting_count -= usize::from(std::mem::replace(&mut m.waiting_for_place, false));
            m.refused = true;
        }
    }

    pub(super) fn clear_refused(&mut self, key: &str, url: &str) {
        if let Some(m) = self
            .engines
            .get_mut(key)
            .and_then(|s| s.members.get_mut(url))
        {
            m.refused = false;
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
        self.waiting_count -= usize::from(left.waiting_for_place);
        self.keys.remove(worker_url);
        self.prune(key);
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

    pub(super) fn events_members(&self, key: &str, held: Held<'_>) -> Vec<Arc<dyn Worker>> {
        self.engines
            .get(key)
            .into_iter()
            .flat_map(|s| s.members.values())
            .filter(|m| !m.refused && m.kind == SubscriptionKind::Events)
            .filter_map(|m| m.worker.upgrade().filter(held))
            .collect()
    }

    fn held_member(&self, key: &str, worker: &Arc<dyn Worker>) -> Option<&Member> {
        let member = self.member(key, worker.url())?;
        std::ptr::addr_eq(member.worker.as_ptr(), Arc::as_ptr(worker)).then_some(member)
    }

    pub(super) fn any_waiting(&self) -> bool {
        self.waiting_count > 0
    }

    /// Whether the slot's member under `worker`'s URL is this object (the
    /// address alone: the object's vtable is no part of its identity).
    pub(super) fn holds(&self, key: &str, worker: &Arc<dyn Worker>) -> bool {
        self.held_member(key, worker).is_some()
    }

    pub(super) fn holds_kind(
        &self,
        key: &str,
        worker: &Arc<dyn Worker>,
        kind: SubscriptionKind,
    ) -> bool {
        self.held_member(key, worker)
            .is_some_and(|member| member.kind == kind)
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
        assert!(slots.drain().is_empty(), "no task");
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
        assert_eq!(slots.drain(), [("grpc://elsewhere:9000".to_string(), 2)]);
        assert!(slots.engines.is_empty(), "a drain takes the members too");
    }

    #[test]
    fn events_members_and_leave_track_kind_and_runtime() {
        let mut slots = Slots::<u8>::default();
        let (events, loads) = (rank_worker(0), rank_worker(1));
        let events_rt = events.runtime_state().expect("runtime");

        slots.join(ENGINE, &events, "m".to_string(), Events);
        slots.join(ENGINE, &loads, "m".to_string(), Loads);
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
        assert!(slots.events_members(ENGINE, &|_| true).is_empty());
        assert_eq!(slots.workers(ENGINE, &|_| true).len(), 1);
    }

    #[test]
    fn held_member_and_holds_kind_check_object_identity_and_subscription_kind() {
        let mut slots = Slots::<u8>::default();
        let (first, replacement, other) = (rank_worker(0), rank_worker(0), rank_worker(1));
        assert!(slots.held_member(ENGINE, &first).is_none());
        assert!(!slots.holds_kind(ENGINE, &first, Loads));

        slots.join(ENGINE, &first, "m".to_string(), Loads);
        assert_eq!(
            slots.held_member(ENGINE, &first).map(|m| m.kind),
            Some(Loads)
        );
        assert!(slots.holds_kind(ENGINE, &first, Loads));
        assert!(!slots.holds_kind(ENGINE, &first, Events));
        assert!(slots.held_member(ENGINE, &replacement).is_none());
        assert!(!slots.holds_kind(ENGINE, &replacement, Loads));
        assert!(slots.held_member(ENGINE, &other).is_none());
        assert!(slots.held_member(first.url(), &first).is_none());

        slots.join(ENGINE, &first, "m".to_string(), Events);
        assert_eq!(
            slots.held_member(ENGINE, &first).map(|m| m.kind),
            Some(Events)
        );
        assert!(slots.holds_kind(ENGINE, &first, Events));
        assert!(!slots.holds_kind(ENGINE, &first, Loads));

        slots.join(ENGINE, &replacement, "m".to_string(), Events);
        assert!(slots.held_member(ENGINE, &first).is_none());
        assert!(!slots.holds_kind(ENGINE, &first, Events));
        assert!(slots.holds_kind(ENGINE, &replacement, Events));

        slots.leave(ENGINE, replacement.url());
        assert!(slots.held_member(ENGINE, &replacement).is_none());
        assert!(!slots.holds_kind(ENGINE, &replacement, Events));
    }

    #[test]
    fn a_refused_member_asks_for_nothing_until_another_object_joins_in_its_place() {
        let mut slots = Slots::<u8>::default();
        let (events, loads) = (rank_worker(0), rank_worker(1));
        slots.join(ENGINE, &events, "m".to_string(), Events);
        slots.join(ENGINE, &loads, "m".to_string(), Loads);
        assert_eq!(wanted(&slots), Some((Events, Some(0), "m".to_string())));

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
        slots.drain();
        assert_eq!(slots.waiting_count, 0);
        assert!(!slots.any_waiting());
    }
}
