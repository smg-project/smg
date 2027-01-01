//! The holder of a replica's worker objects: every writer of a row writes through it, and it writes
//! the registry.

#[cfg(feature = "follower")]
use std::sync::atomic::AtomicUsize;
#[cfg(feature = "controller")]
use std::{any::Any, sync::atomic::Ordering::SeqCst};
#[cfg(feature = "in-process")]
use std::{any::TypeId, sync::Weak};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicBool, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
        Arc, OnceLock,
    },
    thread::panicking,
    time::Instant,
};

#[cfg(feature = "controller")]
use arc_swap::{ArcSwapOption, Guard};
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
#[cfg(feature = "discovery")]
use smg_worker::identity::endpoint::{endpoint_key, EndpointKey};
#[cfg(feature = "controller")]
use smg_worker::registry::worker_model_ids;
#[cfg(all(feature = "in-process", feature = "follower"))]
use smg_worker::worker::WorkerSpec;
#[cfg(any(feature = "controller", feature = "follower"))]
use smg_worker::UNKNOWN_MODEL_ID;
use smg_worker::{
    connection::{
        engine::EngineConnector,
        http_client::{LazyHttpClient, WorkerHttpClientCache},
    },
    health::{circuit_breaker::CircuitBreakerConfig, overload::OverloadThresholds},
    identity::basic::{BasicWorker, Worker, CONTEXT_WINDOW_LABELS},
    registry::{Generation, WorkerId as ObjectId, WorkerRegistry},
    worker::{HttpPoolConfig, WorkerStatus as ObjectStatus},
};
#[cfg(feature = "in-process")]
use smg_worker::{labels, worker::WorkerType};
use tokio::sync::watch;
use tracing::warn;

#[cfg(feature = "in-process")]
use super::found::{left_to_object, lends_images};
#[cfg(feature = "in-process")]
use super::members::{
    enter_staged, EncodeColumns, Members, MembersRing, Staged, StagedGuard, Stated,
};
#[cfg(feature = "controller")]
use super::members::{CarriedRings, StagedCut};
#[cfg(feature = "controller")]
use super::object::KV_ENGINE_ID_LABEL;
#[cfg(feature = "in-process")]
use super::object::{runtime, wire_number};
#[cfg(feature = "follower")]
use super::reach::WIRE_SETS;
#[cfg(feature = "in-process")]
use super::reach::{ListReach, Reach};
#[cfg(feature = "controller")]
use super::sent_trees::SentTrees;
use super::{
    found::{as_built, engine_of, untold_engine_id},
    kv_tables::{indexed_under, KvTables, Refusal},
    membership_writer::RowRevision,
    object::{
        answers_http2, builder, dial_address, dials_http, external, takes_default, thresholds,
        unchecked,
    },
    remainder::RowRemainder,
    DISCOVERY,
};
#[cfg(feature = "in-process")]
use crate::{
    document::spec::Pairing,
    engine::{
        demands::RouteSupport, DemandFacts, EncodeClasses, EncodeMember, FixedFacts, LentList,
        PartnerClasses,
    },
    store::{
        encoding::EncodeOffer,
        pairing::{Member, PairClasses, PairingDescriptor},
    },
};
#[cfg(feature = "controller")]
use crate::{
    document::spec::ViewLists,
    engine::{view::WireModes, Engine},
    store::MembershipChange,
};
use crate::{
    document::OverloadRoles,
    engine::{framework::contained, view::WorkerId, Role},
    store::{
        GatewayId, HttpVersion, MemoryStore, Overload, Reachability, Registrant, WorkerFacts,
        WorkerRow,
    },
};

mod host_count;
mod read;
mod since;
mod standby;
mod status;
mod write;

use self::since::Since;

#[cfg(feature = "in-process")]
const RINGS_KEPT: usize = 8;

fn say_no_host_client(cause: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        warn!(
            cause,
            "the host's HTTP client for its workers was not built: each object that dials over \
             HTTP keeps the worker crate's own"
        );
    }
}

#[derive(Clone)]
struct Laid {
    remainder: Arc<RowRemainder>,
    object: Arc<dyn Worker>,
    count: Arc<host_count::ObjectCount>,
    since: Arc<Since>,
    #[cfg(all(feature = "in-process", feature = "follower"))]
    previous: Option<Weak<dyn Worker>>,
    #[cfg(all(feature = "in-process", feature = "follower"))]
    outgoing: Option<Weak<dyn Worker>>,
    #[cfg(feature = "follower")]
    in_registry: bool,
    #[cfg(feature = "in-process")]
    stated: Stated,
}

#[cfg(all(feature = "in-process", feature = "follower"))]
fn same_model_set(old: &[String], new: &[String]) -> bool {
    fn sorted(models: &[String]) -> Vec<&str> {
        let mut ids: Vec<&str> = models.iter().map(String::as_str).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
    old == new || sorted(old) == sorted(new)
}

#[cfg(all(feature = "in-process", feature = "follower"))]
fn dispatch_compatible(old: &Laid, new_object: &dyn Worker, new_remainder: &RowRemainder) -> bool {
    let old_meta = old.object.metadata();
    let new_meta = new_object.metadata();
    let old_spec = &old_meta.spec;
    let new_spec = &new_meta.spec;
    let kv_engine_id = |worker: &dyn Worker| worker.kv_engine_id().filter(|id| !id.is_empty());
    let effective_dp_size = |spec: &WorkerSpec| -> Option<usize> {
        if let Some(dp_size) = spec.dp_size {
            return Some(dp_size);
        }
        match spec.labels.get("dp_size") {
            None => Some(1),
            Some(raw) => raw.parse::<usize>().ok().filter(|&v| v > 0),
        }
    };
    engine_of(old.object.as_ref()) == engine_of(new_object)
        && old_meta.base_url() == new_meta.base_url()
        && old_spec.worker_type == new_spec.worker_type
        && old_spec.connection_mode == new_spec.connection_mode
        && old_spec.runtime_type == new_spec.runtime_type
        && old_spec.dp_rank == new_spec.dp_rank
        && old_spec.dp_size == new_spec.dp_size
        && old_spec.bootstrap_port == new_spec.bootstrap_port
        && old_spec.bootstrap_host == new_spec.bootstrap_host
        && old_spec.kv_connector.as_deref().filter(|s| !s.is_empty())
            == new_spec.kv_connector.as_deref().filter(|s| !s.is_empty())
        && kv_engine_id(old.object.as_ref()) == kv_engine_id(new_object)
        && effective_dp_size(old_spec) == effective_dp_size(new_spec)
        && old_meta.http2() == new_meta.http2()
        && old.object.api_key() == new_object.api_key()
        && old_spec.provider == new_spec.provider
        && old.remainder.dp_rank == new_remainder.dp_rank
        && old.remainder.dp_size == new_remainder.dp_size
        && old.remainder.wire_modes == new_remainder.wire_modes
        && runtime(&old.remainder.engine_kind) == runtime(&new_remainder.engine_kind)
        && old.remainder.http_version == new_remainder.http_version
        && old.remainder.incarnation == new_remainder.incarnation
        && same_model_set(&old.remainder.models, &new_remainder.models)
}

#[cfg(feature = "follower")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldRows {
    AsStated,
    Number(u32),
    NoNumber,
}

#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowLent {
    Absent,
    Moved,
    At(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OldLife {
    Ends,
    HandsOn,
    HandsOnAnew,
}

#[derive(Default)]
struct Held {
    objects: FxHashMap<WorkerId, (ObjectId, Laid)>,
    rows: HashMap<ObjectId, Laid>,
    by_object: FxHashMap<usize, WorkerId>,
    #[cfg(feature = "in-process")]
    outgoing: FxHashMap<usize, (Weak<dyn Worker>, Stated)>,
    #[cfg(feature = "in-process")]
    outgoing_guards: usize,
    ranks: HashMap<String, Vec<(u16, WorkerId)>>,
    #[cfg(feature = "discovery")]
    by_endpoint: HashMap<EndpointKey, Vec<WorkerId>>,
    tables: Option<Arc<KvTables>>,
    #[cfg(feature = "controller")]
    sent: Option<Arc<SentTrees>>,
    #[cfg(feature = "follower")]
    peers: peers::Index,
}

#[cfg(feature = "follower")]
mod peers {
    use super::*;

    const FAST: usize = 2;
    const REPAIR: usize = 16;
    const FALLBACK: usize = 14;
    const MISS_CAP: usize = 32;
    type Key = (Role, Reachability, u8);
    type Cand = (WorkerId, Arc<dyn Worker>);
    type Models = Box<[Box<str>]>;
    type Slot = (Option<WorkerId>, u16, bool);

    /// `[model, list]` cursors stay separate so list and model scans never alias.
    #[derive(Default)]
    struct Bucket(Vec<WorkerId>, FxHashMap<WorkerId, usize>, [AtomicUsize; 2]);

    fn edit(b: &mut Bucket, row: WorkerId, add: bool) -> bool {
        if add {
            let rows = &mut b.0;
            b.1.entry(row).or_insert_with(|| {
                rows.push(row);
                rows.len() - 1
            });
        } else if let Some(at) = b.1.remove(&row) {
            b.0.swap_remove(at);
            if let Some(&moved) = b.0.get(at) {
                b.1.insert(moved, at);
            }
        }
        b.0.is_empty()
    }

    #[derive(Default)]
    pub(super) struct Index {
        by_model: FxHashMap<String, FxHashMap<Key, Bucket>>,
        fleet: FxHashMap<(Reachability, u8), Bucket>,
        by_row: FxHashMap<WorkerId, (Key, Models)>,
        fallback_cur: AtomicUsize,
    }

    fn live_models(w: &dyn Worker) -> Models {
        let mut out: Vec<Box<str>> = Vec::new();
        w.any_model(&mut |c| {
            if !out.iter().any(|m| m.as_ref() == c.id.as_str()) {
                out.push(c.id.as_str().into());
            }
            false
        });
        if out.is_empty() {
            out.push(w.model_id().into());
        }
        out.into_boxed_slice()
    }

    impl Index {
        pub(super) fn remove(&mut self, row: WorkerId) {
            let Some((k, ms)) = self.by_row.remove(&row) else {
                return;
            };
            let fk = (k.1, k.2);
            if self.fleet.get_mut(&fk).is_some_and(|b| edit(b, row, false)) {
                self.fleet.remove(&fk);
            }
            for m in &ms {
                if let Some(by_k) = self.by_model.get_mut(m.as_ref()) {
                    if by_k.get_mut(&k).is_some_and(|b| edit(b, row, false)) {
                        by_k.remove(&k);
                    }
                    if by_k.is_empty() {
                        self.by_model.remove(m.as_ref());
                    }
                }
            }
        }

        pub(super) fn upsert(&mut self, row: WorkerId, prev: Option<&Laid>, laid: &Laid) {
            if !laid.in_registry || labels::shadow_set(laid.object.as_ref()).is_some() {
                return self.remove(row);
            }
            let r = &laid.remainder;
            let k = (
                Role::from(*laid.object.worker_type()),
                r.reachable_from,
                r.wire_modes.bits(),
            );
            let same = prev.is_some_and(|p| Arc::ptr_eq(&p.object, &laid.object));
            if same && self.by_row.get(&row).is_some_and(|e| e.0 == k) {
                return;
            }
            let ms = live_models(laid.object.as_ref());
            if self.by_row.get(&row).is_some_and(|e| e.0 == k && e.1 == ms) {
                return;
            }
            self.remove(row);
            edit(self.fleet.entry((k.1, k.2)).or_default(), row, true);
            for m in &ms {
                let by_k = match self.by_model.get_mut(m.as_ref()) {
                    Some(b) => b,
                    None => self.by_model.entry(m.as_ref().to_owned()).or_default(),
                };
                edit(by_k.entry(k).or_default(), row, true);
            }
            self.by_row.insert(row, (k, ms));
        }
    }

    fn probe(
        held: &Held,
        (row, gw, role, need): (WorkerId, GatewayId, Role, u8),
        (m, list): (Option<&str>, Option<LentList<'_>>),
        mut repair: Option<(u16, &[WorkerId], &mut usize)>,
        out: &mut Vec<Cand>,
    ) -> (bool, u16) {
        let get = |from, w| match m {
            None => held.peers.fleet.get(&(from, w)),
            Some(m) => held.peers.by_model.get(m)?.get(&(role, from, w)),
        };
        let froms = [Reachability::Any, Reachability::Gateway(gw)];
        let (slot, mut more, mut adv, mut n_w) = (usize::from(list.is_some()), false, 0u16, 0usize);
        if repair.is_some() {
            for f in froms {
                for w in (need..WIRE_SETS).filter(|&w| (w & need) == need) {
                    n_w += usize::from(get(f, w).is_some_and(|b| b.0.len() > FAST));
                }
            }
        }
        let per = (REPAIR / n_w.max(1)).max(1);
        for (fi, from) in froms.into_iter().enumerate() {
            for w in (need..WIRE_SETS).filter(|&w| (w & need) == need) {
                let Some(b) = get(from, w) else { continue };
                let (len, cur, bit) = (b.0.len(), &b.2[slot], (fi * 8 + usize::from(w)) as u16);
                let wide = len > FAST;
                more |= wide;
                let (start, n) = match &repair {
                    None => (usize::from(wide) * (cur.load(Relaxed) % len), FAST.min(len)),
                    Some(_) if !wide => continue,
                    Some((mask, _, _)) => {
                        let c = cur.load(Relaxed) % len;
                        let s = (c + usize::from(mask & (1 << bit) == 0) * FAST) % len;
                        (s, per.min(len - FAST))
                    }
                };
                let (before, mut repaired, mut stepped) = (out.len(), None, 0usize);
                for i in 0..n {
                    if repair.as_ref().is_some_and(|(_, _, ms)| **ms == 0) {
                        break;
                    }
                    stepped += 1;
                    let (at, id) = ((start + i) % len, b.0[(start + i) % len]);
                    if id == row || repair.as_ref().is_some_and(|(_, rej, _)| rej.contains(&id)) {
                        continue;
                    }
                    #[cfg(test)]
                    PEER_PROBES.set(PEER_PROBES.get() + 1);
                    let hit = held.objects.get(&id).filter(|(_, l)| {
                        l.object.is_healthy()
                            && list
                                .is_none_or(|ls| ls.cell.place_of(ls.workers, &l.object).is_some())
                    });
                    if let Some((_, l)) = hit {
                        out.push((id, Arc::clone(&l.object)));
                        repaired = Some(at);
                    } else if let Some((_, _, ms)) = &mut repair {
                        **ms = ms.saturating_sub(1);
                    }
                }
                if wide && stepped > 0 && (repair.is_some() || out.len() == before) {
                    cur.store(repaired.unwrap_or((start + stepped) % len), Relaxed);
                    adv |= u16::from(repair.is_none()) << bit;
                }
            }
        }
        (more, adv)
    }

    impl<G: Generation> Objects<G> {
        /// Returns standing unvetoed peers covering `list` and, for a live multi-model worker,
        /// each of its registered live models of the same role. Drops `self.held` before calling
        /// `vetoed` or querying the registry, scanning bounded advancing windows in O(1).
        pub(crate) fn standing_peers(
            &self,
            (row, worker, list, model): (WorkerId, &dyn Worker, LentList<'_>, &str),
            gw: GatewayId,
            vetoed: impl Fn(WorkerId) -> bool,
        ) -> Option<Vec<WorkerId>> {
            if list.workers.len() <= 1 {
                return None;
            }
            let this = std::ptr::from_ref(worker);
            let canon = (model != UNKNOWN_MODEL_ID)
                .then(|| worker.canonical_model_id(model))
                .flatten();
            let list_m = (model != UNKNOWN_MODEL_ID).then(|| canon.as_deref().unwrap_or(model));
            let (mut rej, mut st) = (Vec::new(), Vec::<Slot>::new());
            for repair in [false, true] {
                let mut groups: Vec<Vec<Cand>> = Vec::new();
                {
                    let held = self.held.read();
                    let refused = Reach::of(&held.objects.get(&row)?.1.remainder);
                    let (role, need) = (Role::from(*worker.worker_type()), refused.wires.bits());
                    let ms = held.peers.by_row.get(&row).map_or(&[][..], |e| &e.1);
                    let count = 1 + usize::from(ms.len() > 1) * ms.len();
                    st.resize(count, (None, 0, false));
                    groups.resize_with(count, Vec::new);
                    let mut caps = [REPAIR, MISS_CAP];
                    for (k, slot) in st.iter_mut().enumerate() {
                        if slot.0.is_some() {
                            continue;
                        }
                        let tgt = if k == 0 {
                            (list_m, Some(list))
                        } else {
                            (Some(ms[k - 1].as_ref()), None)
                        };
                        let rep =
                            repair.then_some((slot.1, &rej[..], &mut caps[usize::from(k > 0)]));
                        let (wide, mask) =
                            probe(&held, (row, gw, role, need), tgt, rep, &mut groups[k]);
                        if !repair {
                            (slot.1, slot.2) = (mask, wide);
                        } else if k == 0 {
                            let (len, out) = (list.workers.len(), &mut groups[0]);
                            let start = if len > FALLBACK {
                                held.peers.fallback_cur.fetch_add(FALLBACK, Relaxed) % len
                            } else {
                                0
                            };
                            for i in 0..FALLBACK.min(len) {
                                let o = &list.workers[(start + i) % len];
                                if std::ptr::addr_eq(Arc::as_ptr(o), this) {
                                    continue;
                                }
                                #[cfg(test)]
                                PEER_PROBES.set(PEER_PROBES.get() + 1);
                                let hit = o
                                    .is_healthy()
                                    .then(|| held.by_object.get(&place_of(o)))
                                    .flatten()
                                    .and_then(|&id| {
                                        let fresh = id != row
                                            && !rej.contains(&id)
                                            && out.iter().all(|c| c.0 != id);
                                        let (_, l) =
                                            fresh.then(|| held.objects.get(&id)).flatten()?;
                                        Reach::of(&l.remainder)
                                            .stands_in_for(refused, gw)
                                            .then(|| (id, Arc::clone(&l.object)))
                                    });
                                out.extend(hit);
                            }
                        }
                        if groups[k].is_empty() && (repair || (k > 0 && !wide)) {
                            return None;
                        }
                    }
                }
                for (k, (slot, cands)) in st.iter_mut().zip(&groups).enumerate() {
                    if slot.0.is_some() {
                        continue;
                    }
                    slot.0 = cands.iter().find_map(|(id, o)| {
                        if (k == 0 || self.registry.is_current_handle(o)) && !vetoed(*id) {
                            return Some(*id);
                        }
                        if !rej.contains(id) {
                            rej.push(*id);
                        }
                        None
                    });
                    if slot.0.is_none() && (repair || (k > 0 && !slot.2)) {
                        return None;
                    }
                }
                if let Some(beside) = st.iter().map(|s| s.0).collect::<Option<Vec<_>>>() {
                    return Some(beside);
                }
            }
            None
        }
    }
}

impl Held {
    /// The caller reports the refusal after it lets the `held` lock go.
    #[must_use]
    fn state(&mut self, row: &WorkerRow) -> Option<Refusal> {
        let refusal = self.tables.as_ref().and_then(|tables| tables.member(row));
        let (address, place) = (dial_address(&row.facts), (row.facts.dp_rank, row.id));
        let ranked = self.ranks.get(address);
        // A row stated again in place keeps its place, and with it its rank's events.
        if !ranked.is_some_and(|rows| rows.contains(&place)) {
            self.unrank(row.id);
            self.rank(row.id, &row.facts);
        }
        if let (Some(tables), Some(rows)) = (&self.tables, self.ranks.get_mut(address)) {
            tables.lanes_first(rows);
        }
        refusal
    }

    /// Frees the lane of a row that is stated or ends later: until then a batch goes to a row beside
    /// it that holds a lane, if one does.
    fn free_lane(&mut self, id: WorkerId) {
        let Some(tables) = &self.tables else { return };
        tables.free_lane(id);
        let engine = self.objects.get(&id);
        let engine = engine.map(|(_, laid)| engine_of(laid.object.as_ref()));
        if let Some(rows) = engine.and_then(|engine| self.ranks.get_mut(engine)) {
            tables.lanes_first(rows);
        }
    }

    fn rank(&mut self, row: WorkerId, facts: &WorkerFacts) {
        self.ranks
            .entry(dial_address(facts).to_owned())
            .or_default()
            .push((facts.dp_rank, row));
    }

    fn unrank(&mut self, row: WorkerId) {
        let standing = self.objects.get(&row);
        let Some(address) = standing.map(|(_, laid)| engine_of(laid.object.as_ref())) else {
            return;
        };
        let Some(rows) = self.ranks.get_mut(address) else {
            return;
        };
        rows.retain(|&(_, ranked)| ranked != row);
        if rows.is_empty() {
            self.ranks.remove(address);
        }
    }

    /// The trees are not notified here: `Self::end` and `Self::tell_a_list_left` do.
    fn leave(&mut self, id: WorkerId) -> Option<Laid> {
        // The rank first: it is found by the row's object.
        self.unrank(id);
        let stood = self.replace(id, None);
        if let Some(tables) = &self.tables {
            tables.forget(id);
        }
        stood
    }

    fn end(&mut self, id: WorkerId) -> Option<Laid> {
        // The trees first: the address is the standing object's.
        #[cfg(feature = "controller")]
        if let (Some(sent), Some((_, laid))) = (&self.sent, self.objects.get(&id)) {
            sent.left(laid.object.url());
        }
        self.leave(id)
    }

    #[cfg(feature = "controller")]
    fn tell_a_list_left(&self, id: WorkerId, next: &Arc<dyn Worker>, stated: &WorkerFacts) {
        if let (Some(sent), Some((_, laid))) = (&self.sent, self.objects.get(&id)) {
            let old = laid.remainder.row_before(laid.object.as_ref());
            let left = Self::left_a_list(&laid.object, &old.facts.models, next);
            if left || !moved_models_alone(&old.facts, stated) {
                sent.left(laid.object.url());
            }
        }
    }

    #[cfg(feature = "controller")]
    fn left_a_list(old: &Arc<dyn Worker>, stated: &[String], next: &Arc<dyn Worker>) -> bool {
        if old.worker_type() != next.worker_type() {
            return true;
        }
        let stands = worker_model_ids(next);
        let left =
            |model: &str| model != UNKNOWN_MODEL_ID && !stands.iter().any(|held| held == model);
        if stated.is_empty() {
            left(old.model_id())
        } else {
            stated.iter().any(|model| left(model))
        }
    }

    #[cfg(feature = "in-process")]
    fn retain_outgoing(&mut self, stood: &Laid) {
        if self.outgoing_guards > 0 {
            self.outgoing.insert(
                place_of(&stood.object),
                (Arc::downgrade(&stood.object), stood.stated),
            );
        }
    }

    #[cfg(feature = "discovery")]
    fn unindex_discovery(&mut self, row: WorkerId, key: &EndpointKey) {
        if let Some(rows) = self.by_endpoint.get_mut(key) {
            rows.retain(|&id| id != row);
            if rows.is_empty() {
                self.by_endpoint.remove(key);
            }
        }
    }

    /// The old object's `by_object` entry leaves before the new one's is written, so a lay that
    /// writes one object twice keeps its entry.
    fn replace(&mut self, row: WorkerId, laid: Option<(ObjectId, Laid)>) -> Option<Laid> {
        let Some((id, laid)) = laid else {
            let (id, stood) = self.objects.remove(&row)?;
            self.by_object.remove(&place_of(&stood.object));
            #[cfg(feature = "follower")]
            self.peers.remove(row);
            #[cfg(feature = "in-process")]
            self.retain_outgoing(&stood);
            #[cfg(feature = "discovery")]
            if let Some(key) = discovery_key(&stood) {
                self.unindex_discovery(row, &key);
            }
            return self.rows.remove(&id);
        };
        let stood = self.objects.insert(row, (id.clone(), laid.clone()));
        if let Some((_, stood)) = &stood {
            self.by_object.remove(&place_of(&stood.object));
            #[cfg(feature = "in-process")]
            if !Arc::ptr_eq(&stood.object, &laid.object) {
                self.retain_outgoing(stood);
            }
        }
        #[cfg(feature = "discovery")]
        {
            let old_key = stood.as_ref().and_then(|(_, s)| discovery_key(s));
            let new_key = discovery_key(&laid);
            if old_key != new_key {
                if let Some(key) = old_key {
                    self.unindex_discovery(row, &key);
                }
                if let Some(key) = new_key {
                    self.by_endpoint.entry(key).or_default().push(row);
                }
            }
        }
        let other = self.by_object.insert(place_of(&laid.object), row);
        debug_assert!(other.is_none(), "one object stands for one row");
        #[cfg(feature = "follower")]
        self.peers
            .upsert(row, stood.as_ref().map(|(_, o)| o), &laid);
        self.rows.insert(id, laid)
    }
}

#[cfg(feature = "in-process")]
struct OutgoingGuard<'a, G>(&'a Objects<G>);

#[cfg(feature = "in-process")]
impl<G> Drop for OutgoingGuard<'_, G> {
    fn drop(&mut self) {
        let drained = {
            let mut held = self.0.held.write();
            held.outgoing_guards -= 1;
            (held.outgoing_guards == 0 && !held.outgoing.is_empty())
                .then(|| std::mem::take(&mut held.outgoing))
        };
        drop(drained);
    }
}

#[cfg(feature = "discovery")]
fn discovery_key(laid: &Laid) -> Option<EndpointKey> {
    if matches!(&laid.remainder.maker, Registrant::Provider(b) if b.provider() == DISCOVERY) {
        endpoint_key(laid.object.url()).ok()
    } else {
        None
    }
}

pub(super) fn place_of(object: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(object).cast::<()>().addr()
}

fn card_labels_changed(standing: &BasicWorker, row: &WorkerRow) -> bool {
    if row.facts.models.is_empty() {
        return false;
    }
    if standing.metadata().spec.models.is_wildcard() {
        return true;
    }
    let before = &standing.metadata().spec.labels;
    let after = &row.facts.labels;
    let same =
        |key: &str| before.get(key).map(String::as_str) == after.get(key).map(String::as_str);
    !same("id2label_json")
        || !same("num_labels")
        || CONTEXT_WINDOW_LABELS.iter().any(|key| !same(key))
}

#[cfg(feature = "controller")]
fn discovery_event_signal(laid: &Laid, engine: &Engine) -> Option<bool> {
    let (rem, worker) = (&laid.remainder, laid.object.as_ref());
    if !matches!(&rem.maker, Registrant::Provider(by) if by.provider() == DISCOVERY)
        || !rem.wire_modes.contains(WireModes::GRPC)
        || worker.status() == ObjectStatus::Draining
    {
        return None;
    }
    let phase = super::membership_writer::phase_of(super::object::role(*worker.worker_type()));
    let mut wanted = false;
    worker.any_model(&mut |card| {
        wanted = engine.needs_for(&card.id, phase).events;
        true
    });
    Some(wanted)
}

#[cfg(feature = "controller")]
fn moved_models_alone(old: &WorkerFacts, next: &WorkerFacts) -> bool {
    old.alike_but_models(next, |old, next| {
        let held = |(name, id): &(&String, &String)| *name != KV_ENGINE_ID_LABEL || id.is_empty();
        old.iter().filter(held).eq(next.iter().filter(held))
    })
}

/// Lock order: document door's `applying` lock, a door's turn, the holder's turn, the registry's
/// atomic batch gate (when batching) and `staged`, the document door's `held` lock, a leases' file
/// turn, an object's mutation lock, the store's membership lock (`workers`, then `loads`).
/// Publication takes `held` and membership under `Objects::turn`, so no `on_standing` or
/// `observing` callback under `held` may take the non-reentrant turn.
pub struct Objects<G> {
    registry: Arc<WorkerRegistry<G>>,
    connector: Option<Arc<dyn EngineConnector>>,
    found: Option<String>,
    found_clients: Option<Arc<WorkerHttpClientCache>>,
    http_clients: Option<Arc<WorkerHttpClientCache>>,
    http2_probe_slot: OnceLock<Arc<LazyHttpClient>>,
    breaker: Option<CircuitBreakerConfig>,
    host_local_unchecked: bool,
    /// Zero, which names no controller's gateway, until a watcher tells one.
    own_gateway: AtomicU64,
    model_aliases: HashMap<String, String>,
    overload_defaults: Option<OverloadThresholds>,
    defaults_on: AtomicU8,
    follows_overload: AtomicU8,
    #[cfg(feature = "in-process")]
    numbers_wires: bool,
    turn: Mutex<()>,
    /// Under it only the KV tables' or the sent trees' own lock is taken, each a leaf.
    held: RwLock<Held>,
    leaving: AtomicU32,
    #[cfg(feature = "controller")]
    leaving_snapshot: ArcSwapOption<LeavingSnapshot>,
    /// Even when quiescent, odd during a registry membership write (`reconcile`, `put_beside`, `end`).
    #[cfg(feature = "controller")]
    list_revision: AtomicU64,
    #[cfg(feature = "in-process")]
    unstated: AtomicU64,
    /// Held across the registry's write (`StagedGuard`): take it under `turn`, with no `held` lock
    /// held, and never again on a thread whose guard is alive. A reconcile takes it under the
    /// registry's atomic gate, so a taker outside `turn` would invert the two.
    #[cfg(feature = "in-process")]
    staged: Mutex<Staged>,
    /// Behind a lock that is a leaf of the holder's order: held for a read or a write of this list
    /// alone, and under it nothing is taken.
    #[cfg(feature = "in-process")]
    rings: Mutex<Vec<(Box<str>, Arc<MembersRing>)>>,
    #[cfg(feature = "controller")]
    pub(crate) idle: Arc<host_count::IdleWake>,
    signals_changed: watch::Sender<u64>,
    signals_reset: Mutex<HashSet<ObjectId>>,
}

impl<G> fmt::Debug for Objects<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Objects")
            .field("held", &self.held.read().objects.len())
            .finish_non_exhaustive()
    }
}

impl<G> Objects<G> {
    /// For a host that is not a gateway: the object of a row only one gateway reaches is built with
    /// its health checks off, whatever the row's policy says.
    #[must_use]
    pub fn with_host_local_unchecked(mut self) -> Self {
        self.host_local_unchecked = true;
        self
    }

    /// Without this no object states a threshold; with it a row's own stand, and `defaults` fill
    /// the signals it names none for unless it states an external runtime or overload is off.
    #[must_use]
    pub fn with_overload_thresholds(mut self, defaults: OverloadThresholds) -> Self {
        self.overload_defaults = Some(defaults);
        self
    }

    /// Build each object's cards with the host's model aliases (`aliases` maps an alias to its
    /// model), so a registry lookup under an alias finds the model's workers.
    #[must_use]
    pub fn with_model_aliases(mut self, aliases: HashMap<String, String>) -> Self {
        self.model_aliases = aliases;
        self
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn numbering_wires(mut self) -> Self {
        self.numbers_wires = true;
        self
    }
}

impl<G: Generation> Objects<G> {
    /// A holder that writes `registry` and holds nothing yet.
    pub fn new(registry: Arc<WorkerRegistry<G>>) -> Self {
        Self {
            registry,
            connector: None,
            found: None,
            found_clients: None,
            http_clients: None,
            http2_probe_slot: OnceLock::new(),
            breaker: None,
            host_local_unchecked: false,
            own_gateway: AtomicU64::new(GatewayId::LOCAL.0),
            model_aliases: HashMap::new(),
            overload_defaults: None,
            defaults_on: AtomicU8::new(OverloadRoles::ALL.0),
            follows_overload: AtomicU8::new(FOLLOW_OFF),
            #[cfg(feature = "in-process")]
            numbers_wires: false,
            turn: Mutex::new(()),
            held: RwLock::new(Held::default()),
            leaving: AtomicU32::new(0),
            #[cfg(feature = "controller")]
            leaving_snapshot: ArcSwapOption::empty(),
            #[cfg(feature = "controller")]
            list_revision: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            unstated: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            staged: Mutex::new(Staged::default()),
            #[cfg(feature = "in-process")]
            rings: Mutex::new(Vec::new()),
            #[cfg(feature = "controller")]
            idle: Arc::default(),
            signals_changed: watch::Sender::new(0),
            signals_reset: Mutex::new(HashSet::new()),
        }
    }

    pub(crate) fn follow_overload(&self) {
        if self.overload_defaults.is_none() {
            self.follows_overload.store(FOLLOW_LIVE, Release);
        }
    }

    fn switch_follow(&self, from: u8, to: u8) -> bool {
        self.overload_defaults.is_none()
            && self
                .follows_overload
                .compare_exchange(from, to, AcqRel, Acquire)
                .is_ok()
    }

    #[cfg_attr(not(any(test, feature = "follower")), expect(dead_code))]
    pub(crate) fn pause_followed_overload(&self) {
        let _turn = self.turn.lock();
        if self.switch_follow(FOLLOW_LIVE, FOLLOW_PAUSED) {
            self.registry.clear_all_overload_flags();
        }
    }

    #[cfg(feature = "follower")]
    pub(crate) fn resume_followed_overload(&self, store: &MemoryStore) {
        let _turn = self.turn.lock();
        self.resume_followed_overload_locked(store);
    }

    pub(super) fn mark_followed_live(&self) -> bool {
        self.switch_follow(FOLLOW_PAUSED, FOLLOW_LIVE)
    }

    pub(super) fn resume_followed_overload_locked(&self, store: &MemoryStore) -> bool {
        let resumed = self.mark_followed_live();
        if resumed {
            self.reconcile_followed_overload(store, true);
        }
        resumed
    }

    pub(super) fn follows_published_overload(&self) -> bool {
        self.overload_defaults.is_none() && self.follows_overload.load(Acquire) == FOLLOW_LIVE
    }

    pub(super) fn overload_from_row(&self, role: Role, overload: Overload, veto: bool) -> bool {
        let roles = OverloadRoles(self.defaults_on.load(Acquire));
        veto && (roles.includes(role) || has_own_overload(overload))
    }

    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host's watcher tells it")
    )]
    pub(crate) fn follow_as(&self, own: GatewayId) {
        self.own_gateway.store(own.0, Release);
    }

    fn dials_row(&self, from: Reachability) -> bool {
        match (from, self.own_gateway.load(Acquire)) {
            (Reachability::Any, _) => true,
            (Reachability::Gateway(only), own) => own == GatewayId::LOCAL.0 || own == only.0,
        }
    }

    /// Read after a load of the store's world, a no says every row a holder's write took out of
    /// that world has had its object's end return; a yes says nothing of it.
    #[cfg_attr(
        not(any(test, feature = "controller", feature = "follower")),
        expect(
            dead_code,
            reason = "a controller's deciding thread and a follower's placing ask it"
        )
    )]
    pub(crate) fn leaving(&self) -> bool {
        self.leaving.load(Acquire) != 0
    }

    #[cfg(feature = "controller")]
    #[inline(always)]
    pub(crate) fn leaving_snapshot(&self) -> Option<LeavingRead> {
        (self.leaving.load(Acquire) != 0)
            .then(|| self.leaving_snapshot.load())
            .filter(|g| g.is_some())
    }

    /// The caller holds `self.turn` until the returned guard drops, serializing membership writes.
    pub(super) fn leave<'a>(&'a self, s: &'a MemoryStore, ids: &[WorkerId]) -> Leave<'a, G> {
        #[cfg(feature = "controller")]
        let before = s.with_snapshot(|w| w.members_epoch);
        #[cfg(feature = "controller")]
        if let Some(o) = (self as &dyn Any).downcast_ref::<Objects<Members>>() {
            let prev = self.leaving_snapshot.load_full();
            let snap = (!ids.is_empty() || prev.is_some())
                .then(|| Arc::new(LeavingSnapshot::of(o, before, ids, prev.as_deref())));
            self.leaving_snapshot.store(snap);
        }
        #[cfg(not(feature = "controller"))]
        let before = (ids, s.epoch()).1;
        self.leaving.fetch_add(1, Release);
        Leave(self, s, before)
    }

    /// Give every object the holder builds `connector`, which makes the object's engine connection.
    #[must_use]
    pub fn with_connector(mut self, connector: Arc<dyn EngineConnector>) -> Self {
        self.connector = Some(connector);
        self
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "the stock controller's holder hands it")
    )]
    #[must_use]
    pub(crate) fn with_found_credential(mut self, credential: String) -> Self {
        self.found = Some(credential);
        self
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "the stock controller's holder hands them")
    )]
    #[must_use]
    pub(crate) fn with_found_http_clients(mut self, clients: Arc<WorkerHttpClientCache>) -> Self {
        self.found_clients = Some(clients);
        self
    }

    /// An HTTP row dials with `clients` (a found row with its found client where handed), shown its
    /// client certificate if any: a host that follows a list it did not write builds it with none.
    #[must_use]
    pub fn with_http_clients(mut self, clients: Arc<WorkerHttpClientCache>) -> Self {
        self.http_clients = Some(clients);
        self
    }

    #[cfg(feature = "discovery")]
    pub(crate) fn registration_clients(
        &self,
        found: bool,
        own: impl FnOnce() -> WorkerHttpClientCache,
    ) -> Arc<WorkerHttpClientCache> {
        let handed = if found {
            &self.found_clients
        } else {
            &self.http_clients
        };
        handed.as_ref().map_or_else(|| Arc::new(own()), Arc::clone)
    }

    #[cfg(feature = "discovery")]
    pub(crate) fn registration_connector(&self) -> Arc<dyn EngineConnector> {
        match &self.connector {
            Some(handed) => Arc::clone(handed),
            None => Arc::new(smg_grpc_client::engine_port::GrpcConnector),
        }
    }

    /// Build each object with the host's own circuit breaker `settings`.
    #[must_use]
    pub fn with_circuit_breaker(mut self, settings: CircuitBreakerConfig) -> Self {
        self.breaker = Some(settings);
        self
    }

    #[cfg(any(feature = "follower", feature = "controller"))]
    pub(crate) fn breaker_settings(&self) -> CircuitBreakerConfig {
        self.breaker.clone().unwrap_or_default()
    }

    /// Give the holder the KV tables it enters each laid row in and removes each ended row from.
    #[must_use]
    pub fn with_kv_tables(mut self, tables: Arc<KvTables>) -> Self {
        self.held.get_mut().tables = Some(tables);
        self
    }

    pub fn kv_tables(&self) -> Option<Arc<KvTables>> {
        self.held.read().tables.clone()
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn with_sent_trees(mut self, trees: Arc<SentTrees>) -> Self {
        self.held.get_mut().sent = Some(trees);
        self
    }

    #[cfg(feature = "controller")]
    pub(crate) fn sent_trees(&self) -> Option<Arc<SentTrees>> {
        self.held.read().sent.clone()
    }

    /// Applies `on` to all roles; see [`Self::state_overload_roles`].
    pub fn state_overload_switch(
        &self,
        store: &MemoryStore,
        on: bool,
        leads: &dyn Fn() -> bool,
    ) -> usize {
        let roles = if on {
            OverloadRoles::ALL
        } else {
            OverloadRoles::NONE
        };
        self.state_overload_roles(store, roles, leads)
    }

    /// `leads` must take no read, write or status call of the holder; returns how many objects were
    /// laid again.
    pub fn state_overload_roles(
        &self,
        store: &MemoryStore,
        roles: OverloadRoles,
        leads: &dyn Fn() -> bool,
    ) -> usize {
        let _turn = self.turn.lock();
        let flipped = OverloadRoles(self.defaults_on.swap(roles.0, AcqRel) ^ roles.0);
        if flipped == OverloadRoles::NONE {
            return 0;
        }
        let Some(defaults) = self.overload_defaults else {
            if self.follows_overload.load(Acquire) == FOLLOW_LIVE {
                self.reconcile_followed_overload(store, false);
            }
            return 0;
        };
        let changed: Vec<WorkerId> = {
            let held = self.held.read();
            let rows = held.rows.values();
            rows.filter(|laid| {
                let rem = &laid.remainder;
                flipped.includes((*laid.object.worker_type()).into())
                    && takes_default(rem.overload, &rem.engine_kind, defaults)
            })
            .map(|laid| laid.remainder.standing.row)
            .collect()
        };
        #[cfg(feature = "controller")]
        let _carry = (!changed.is_empty() && store.with_snapshot(|w| w.spec().needs().ring))
            .then(|| (self as &dyn Any).downcast_ref::<Objects<Members>>())
            .flatten()
            .map(|this| this.warm_all(true))
            .map(CarriedRings::stage);
        let mut laid = 0;
        for object in changed.into_iter().filter_map(|id| self.object(id)) {
            let (Some(row), Some(stood)) = (self.row_of(&object), self.remainder(&object)) else {
                continue;
            };
            let beside = RowRemainder {
                models: stood.models.clone(),
                ..RowRemainder::of(&row)
            };
            self.put_beside(&row, self.build_again(&row), beside, OldLife::Ends);
            self.settle_row(store, row.id, row.revision, leads);
            laid += 1;
        }
        laid
    }

    pub(super) fn reconcile_followed_overload(&self, store: &MemoryStore, all: bool) {
        let rows: Vec<WorkerId> = self
            .held
            .read()
            .objects
            .iter()
            .filter(|(_, (_, laid))| all || !has_own_overload(laid.remainder.overload))
            .map(|(&row, _)| row)
            .collect();
        for row in rows {
            self.copy_status(store, row);
        }
    }

    pub(crate) fn subscribe_event_signals(&self) -> watch::Receiver<u64> {
        self.signals_changed.subscribe()
    }

    pub(crate) fn take_signals_reset(&self) -> HashSet<ObjectId> {
        std::mem::take(&mut *self.signals_reset.lock())
    }

    /// Reconciles discovery gRPC workers' cache-event signals and KV-index lanes in place under
    /// the active spec, journaling each moved row as `Relabelled`. Caller holds `self.turn`.
    #[cfg(feature = "controller")]
    pub(crate) fn restate_event_signals_locked(
        &self,
        store: &MemoryStore,
        term: Option<u64>,
        leads: &dyn Fn() -> bool,
    ) -> usize {
        let world = store.snapshot();
        let engine = world.spec().engine();
        let mut changes = Vec::new();
        for (oid, laid) in &self.held.read().rows {
            let rem = &laid.remainder;
            if let Some(wanted) =
                discovery_event_signal(laid, engine).filter(|&wanted| wanted != rem.signals.events)
            {
                changes.push((rem.standing.row, oid.clone(), rem.dp_rank, wanted));
            }
        }
        if changes.is_empty() {
            return 0;
        }
        // Disable first to free index slots, then enable upper ranks ahead of rank 0.
        changes.sort_unstable_by_key(|&(_, _, rank, on)| {
            (u8::from(on), if on { u16::MAX - rank } else { rank })
        });
        let mut moved = 0;
        let mut reset = Vec::new();
        for (row_id, oid, rank, wanted) in changes {
            let Some((mut before, mut next)) = ({
                let held = self.held.read();
                held.rows
                    .get(&oid)
                    .filter(|laid| laid.object.status() != ObjectStatus::Draining)
                    .map(|laid| {
                        (
                            laid.remainder.row_before(laid.object.as_ref()),
                            laid.remainder.row(laid.object.as_ref()),
                        )
                    })
            }) else {
                continue;
            };
            if next.facts.signals.events == wanted {
                continue;
            }
            next.facts.signals.events = wanted;
            next.revision += 1;
            let change = MembershipChange::Relabelled { id: row_id };
            if !store.follow_objects(
                change,
                Some(next.clone()),
                Some(before.revision),
                Some(&mut before),
                term,
                leads,
            ) {
                // Stop on the first refusal so rank 0 cannot enable ahead of a skipped upper rank.
                break;
            }
            self.restate(&next);
            if !wanted && rank == 0 {
                reset.push(oid);
            }
            moved += 1;
        }
        if !reset.is_empty() {
            let mut pending = self.signals_reset.lock();
            if self.signals_changed.receiver_count() > 0 {
                pending.extend(reset);
            }
        }
        if moved > 0 {
            self.signals_changed.send_modify(|n| *n = n.wrapping_add(1));
        }
        moved
    }

    /// The registry the objects stand in.
    pub fn registry(&self) -> &Arc<WorkerRegistry<G>> {
        &self.registry
    }

    #[cfg(feature = "controller")]
    fn judges_overload(&self, worker: &dyn Worker) -> bool {
        worker.metadata().overload.is_enabled() && self.dials(worker)
    }

    pub(super) fn dials(&self, worker: &dyn Worker) -> bool {
        if !self.host_local_unchecked {
            return true;
        }
        let Some(object) = self.registry.get_id_by_url(worker.url()) else {
            return true;
        };
        let held = self.held.read();
        held.rows
            .get(&object)
            .is_none_or(|laid| laid.remainder.reachable_from == Reachability::Any)
    }

    /// The row the object under `object` stands for, with the revision it was built from; `None`
    /// for an id the holder laid no object under, or one whose object ended.
    pub fn standing(&self, object: &ObjectId) -> Option<RowRevision> {
        let held = self.held.read();
        held.rows.get(object).map(|laid| laid.remainder.standing)
    }

    pub(crate) fn remainder(&self, object: &ObjectId) -> Option<Arc<RowRemainder>> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| Arc::clone(&laid.remainder))
    }

    pub(crate) fn row_of(&self, object: &ObjectId) -> Option<WorkerRow> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| laid.remainder.row(laid.object.as_ref()))
    }

    pub(crate) fn http2_probe_client(&self, object: &ObjectId) -> Option<Arc<LazyHttpClient>> {
        let row_id = {
            let held = self.held.read();
            held.rows.get(object).and_then(|laid| {
                (laid.remainder.http_version == HttpVersion::Http2
                    && !laid.object.http2()
                    && matches!(
                        &laid.remainder.maker,
                        Registrant::Provider(by) if by.provider() == DISCOVERY
                    )
                    && answers_http2(&laid.remainder.row(laid.object.as_ref())))
                .then_some(laid.remainder.standing.row)
            })
        };
        let row_id = row_id?;
        if let Some(slot) = self.http2_probe_slot.get() {
            return Some(Arc::clone(slot));
        }
        let clients = self.found_clients.as_ref().or(self.http_clients.as_ref())?;
        let probe_pool = HttpPoolConfig {
            pool_max_idle_per_host: Some(0),
            ..HttpPoolConfig::default()
        };
        match clients.slot(&probe_pool, true) {
            Ok(slot) => Some(Arc::clone(
                self.http2_probe_slot.get_or_init(|| Arc::new(slot)),
            )),
            Err(reason) => {
                warn!(
                    worker = ?row_id,
                    object_id = %object.as_str(),
                    reason,
                    "the HTTP/2 probe client was not built; skipping HTTP/2 revalidation for this probe"
                );
                None
            }
        }
    }

    fn row_before_of(&self, object: &ObjectId) -> Option<WorkerRow> {
        let held = self.held.read();
        held.rows
            .get(object)
            .map(|laid| laid.remainder.row_before(laid.object.as_ref()))
    }

    /// The row and revision `object` was built from; `None` unless it is held under `id`.
    pub fn standing_of(&self, id: &ObjectId, object: &Arc<dyn Worker>) -> Option<RowRevision> {
        self.held
            .read()
            .rows
            .get(id)
            .filter(|laid| Arc::ptr_eq(&laid.object, object))
            .map(|laid| laid.remainder.standing)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn row_lent(&self, list: LentList<'_>, id: WorkerId, place: Option<u32>) -> RowLent {
        let facts = list.facts.unwrap_or_default();
        let lent = |fact: &FixedFacts| {
            #[cfg(test)]
            ROW_LENT_READS.with(|reads| reads.set(reads.get() + 1));
            fact.id == Some(id)
        };
        let stated = place.map(|place| place as usize);
        let stated = stated.filter(|&place| facts.get(place).is_some_and(lent));
        let place = stated.or_else(|| facts.iter().position(lent));
        let Some(worker) = place.and_then(|place| list.workers.get(place)) else {
            return RowLent::Absent;
        };
        let held = self.held.read();
        match held.objects.get(&id) {
            Some((_, laid)) if Arc::ptr_eq(&laid.object, worker) => {
                RowLent::At(laid.remainder.standing.revision)
            }
            _ => RowLent::Moved,
        }
    }

    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a host under a controller reads it")
    )]
    pub(crate) fn row_standing(&self, object: &Arc<dyn Worker>) -> Option<WorkerId> {
        self.held.read().by_object.get(&place_of(object)).copied()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn row_standing_revision(&self, object: &Arc<dyn Worker>) -> Option<RowRevision> {
        let held = self.held.read();
        let row = *held.by_object.get(&place_of(object))?;
        let (_, laid) = held.objects.get(&row)?;
        Arc::ptr_eq(&laid.object, object).then_some(laid.remainder.standing)
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn list_revision(&self) -> u64 {
        self.list_revision.load(Acquire)
    }

    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn reach_standing(&self, object: &Arc<dyn Worker>) -> Option<(WorkerId, Reach)> {
        let held = self.held.read();
        let row = *held.by_object.get(&place_of(object))?;
        let (_, laid) = held.objects.get(&row)?;
        Some((row, Reach::of(&laid.remainder)))
    }

    #[cfg(feature = "follower")]
    pub(crate) fn read_by(&self, list: LentList<'_>, held: u32) -> HeldRows {
        let Some(facts) = list.facts else {
            return HeldRows::AsStated;
        };
        let entries = self.held.read();
        let read_of = |worker: &Arc<dyn Worker>| {
            let row = entries.by_object.get(&place_of(worker));
            let (_, laid) = row.and_then(|row| entries.objects.get(row))?;
            Some(match laid.remainder.demand_facts.runtime {
                0 => (laid.remainder.wire_number, false),
                stated => (stated, true),
            })
        };
        let stated = || list.workers.iter().zip(facts);
        let mut read = None;
        let mut registered = false;
        for (worker, _) in stated().filter(|(_, facts)| facts.demands.runtime == held) {
            let Some((number, by_registration)) = read_of(worker) else {
                return HeldRows::NoNumber;
            };
            if number == 0 || read.is_some_and(|read| read != number) {
                return HeldRows::NoNumber;
            }
            read = Some(number);
            registered |= by_registration;
        }
        let Some(number) = read else {
            return HeldRows::NoNumber;
        };
        let mut others = stated().filter(|(_, facts)| facts.demands.runtime != held);
        let named = |(worker, _)| read_of(worker).is_some_and(|(other, _)| other == number);
        if registered && others.any(named) {
            return HeldRows::NoNumber;
        }
        HeldRows::Number(number)
    }

    /// The registry's id of the object that stands for `row`.
    pub fn object(&self, row: WorkerId) -> Option<ObjectId> {
        let held = self.held.read();
        held.objects.get(&row).map(|(id, _)| id.clone())
    }

    /// The row of rank `rank` of the engine whose rank 0 row is `row` (`row` itself for rank 0);
    /// `None` if `row` is no held rank 0 row or no held row has that rank. Of several rows of the
    /// rank it is the first that has a KV lane, or the first where none has.
    pub fn rank_row(&self, row: WorkerId, rank: u16) -> Option<WorkerId> {
        let held = self.held.read();
        let (_, laid) = held.objects.get(&row)?;
        if laid.remainder.dp_rank != 0 {
            return None;
        }
        if rank == 0 {
            return Some(row);
        }
        held.ranks
            .get(engine_of(laid.object.as_ref()))?
            .iter()
            .find(|&&(ranked, _)| ranked == rank)
            .map(|&(_, row)| row)
    }

    pub(crate) fn rank_rows(&self, row: WorkerId) -> Vec<WorkerId> {
        let held = self.held.read();
        let lowest = held.objects.get(&row);
        let lowest = lowest.filter(|(_, laid)| laid.remainder.dp_rank == 0);
        let ranks = lowest.and_then(|(_, laid)| held.ranks.get(engine_of(laid.object.as_ref())));
        let ranks = ranks.into_iter().flatten();
        ranks.map(|&(_, ranked)| ranked).collect()
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's word to its engine asks it")
    )]
    pub(crate) fn lists_rank(&self, row: WorkerId, rank: u16) -> bool {
        let held = self.held.read();
        held.objects
            .get(&row)
            .is_some_and(|(_, laid)| laid.remainder.dp_rank == rank)
    }

    pub(crate) fn object_of(&self, row: WorkerId) -> Option<Arc<dyn Worker>> {
        #[cfg(all(test, feature = "follower"))]
        OBJECT_LOOKUPS.set(OBJECT_LOOKUPS.get() + 1);
        let held = self.held.read();
        held.objects
            .get(&row)
            .map(|(_, laid)| Arc::clone(&laid.object))
    }

    #[cfg(all(feature = "in-process", feature = "follower"))]
    pub(crate) fn previous_object_of(&self, row: WorkerId) -> Option<Arc<dyn Worker>> {
        let held = self.held.read();
        held.objects
            .get(&row)
            .and_then(|(_, laid)| laid.previous.as_ref()?.upgrade())
    }

    #[cfg(all(feature = "in-process", feature = "follower"))]
    pub(crate) fn is_outgoing_object_of(&self, row: WorkerId, worker: &Arc<dyn Worker>) -> bool {
        let held = self.held.read();
        held.objects.get(&row).is_some_and(|(_, laid)| {
            laid.outgoing.as_ref().is_some_and(|weak| {
                weak.strong_count() > 0 && std::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(worker))
            })
        })
    }

    pub fn len(&self) -> usize {
        self.held.read().objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn dropped_by(&self, rows: &[WorkerRow]) -> Vec<WorkerId> {
        let stand: HashSet<WorkerId> = rows.iter().map(|row| row.id).collect();
        let held = self.held.read();
        let gone = held.objects.keys().filter(|id| !stand.contains(id));
        gone.copied().collect()
    }

    fn reconcile(&self, rows: &[WorkerRow], gone: Vec<WorkerId>, old: OldLife) {
        let mut seen = FxHashSet::default();
        let mut rows: Vec<&WorkerRow> = rows
            .iter()
            .rev()
            .filter(|row| seen.insert(row.id))
            .collect();
        rows.reverse();
        let taken: HashSet<&str> = if gone.is_empty() {
            HashSet::new()
        } else {
            rows.iter().map(|row| row.facts.key.as_str()).collect()
        };
        let built: Vec<Option<Arc<dyn Worker>>> = rows
            .iter()
            .map(|row| (!self.stands(row)).then(|| self.build(row)))
            .collect();
        let replaced = |id: &WorkerId| self.object_of(*id).is_some_and(|w| taken.contains(w.url()));
        let (replaced, gone): (Vec<_>, Vec<_>) = gone.into_iter().partition(replaced);
        let tables = self.held.read().tables.clone();
        let moved = rows.iter().filter(|row| {
            let model = indexed_under(row).filter(|_| self.dials_row(row.facts.reachable_from));
            let (model, rank) = (model.map(String::as_str), row.facts.dp_rank);
            let holds = |tables: &Arc<KvTables>| tables.holds_lane_of(row.id, model, rank);
            tables.as_ref().and_then(holds) == Some(false)
        });
        let vacated: FxHashSet<_> = moved.map(|row| row.id).chain(replaced.clone()).collect();
        let mutations: usize = rows
            .iter()
            .zip(&built)
            .filter_map(|(row, worker)| worker.as_ref().map(|_| row))
            .map(|row| {
                let moves = self
                    .object_of(row.id)
                    .is_some_and(|w| w.url() != row.facts.key);
                1 + usize::from(moves)
            })
            .sum();
        let count = gone.len() + replaced.len() + mutations;
        #[cfg(feature = "in-process")]
        let _outgoing = self.hold_outgoing();
        #[cfg(feature = "controller")]
        let _bump = ListBump::enter(&self.list_revision);
        let _staged = self.registry.batch_membership_atomic(count, || {
            for id in gone {
                self.end(id);
            }
            // Ahead of every row that takes a lane: one that finds its index full is not tried again.
            for &id in &vacated {
                self.held.write().free_lane(id);
            }
            #[cfg(all(test, feature = "in-process", feature = "follower"))]
            let mut laid_done = 0usize;
            for (row, worker) in rows.iter().zip(built) {
                if let Some(worker) = worker {
                    self.put(row, worker, old);
                    #[cfg(all(test, feature = "in-process", feature = "follower"))]
                    {
                        laid_done += 1;
                        RECONCILE_PUT.with(|s| {
                            if let Some(hook) = s.borrow_mut().as_mut() {
                                hook(laid_done);
                            }
                        });
                    }
                } else if vacated.contains(&row.id) || self.remade(row) {
                    self.restate(row);
                }
            }
            for id in replaced {
                self.end(id);
            }
            // Keep staged row data live through atomic batch flush and fleet publication.
            #[cfg(feature = "in-process")]
            {
                #[cfg(all(test, feature = "controller"))]
                notify_before_reconcile_staged();
                self.enter_staged(None, None)
            }
            #[cfg(not(feature = "in-process"))]
            {
                None::<()>
            }
        });
    }

    fn stands(&self, row: &WorkerRow) -> bool {
        let held = self.held.read();
        held.objects.get(&row.id).is_some_and(|(_, laid)| {
            laid.remainder.standing.revision == row.revision
                && laid.remainder.row(laid.object.as_ref()).facts == row.facts
        })
    }

    fn remade(&self, row: &WorkerRow) -> bool {
        let held = self.held.read();
        held.objects.get(&row.id).is_some_and(|(_, laid)| {
            laid.remainder.maker != row.maker
                || laid.remainder.admitted_at != row.admitted_at
                || *laid.remainder.models != *row.facts.models
        })
    }

    /// The reservation is released only where the URL still names that id: otherwise it is one a
    /// later put reserved for its own object.
    fn end(&self, id: WorkerId) {
        let Some(held) = self.object(id) else {
            return;
        };
        #[cfg(feature = "controller")]
        let _bump = self
            .registry
            .get(&held)
            .map(|_| ListBump::enter(&self.list_revision));
        // The registry first: the entry stands while its event is sent.
        if self.remove_staged(&held).is_none() {
            // The URL is copied out: nothing is taken under the entries' lock.
            let url = {
                let entries = self.held.read();
                let laid = entries.rows.get(&held);
                laid.map(|laid| laid.object.url().to_owned())
            };
            let own = |url: &String| {
                let reserved = self.registry.get_id_by_url_or_reservation(url);
                reserved.as_ref() == Some(&held)
            };
            if let Some(url) = url.filter(own) {
                self.registry.release_reservation(&url);
            }
        }
        let stood = self.held.write().end(id);
        self.unstage(stood.as_ref().map(|laid| place_of(&laid.object)));
        #[cfg(all(test, feature = "controller"))]
        notify_after_end(id);
    }

    pub(super) fn restate(&self, row: &WorkerRow) {
        let dialed = self.dials_row(row.facts.reachable_from);
        let (object, refusal) = {
            let held = &mut *self.held.write();
            let standing = held.objects.get(&row.id);
            let Some((id, standing)) = standing.map(|(id, laid)| (id.clone(), laid.clone())) else {
                return;
            };
            let object = Arc::clone(&standing.object);
            // Only a row that stands is restated: `..standing` keeps the `stated` its facts gave.
            let laid = Laid {
                remainder: Arc::new(RowRemainder::of(row)),
                ..standing
            };
            held.replace(row.id, Some((id, laid)));
            let refusal = if dialed { held.state(row) } else { None };
            (object, refusal)
        };
        if let Some(refusal) = refusal {
            refusal.report(row, object.redacted_url());
        }
    }

    fn build_again(&self, row: &WorkerRow) -> Arc<dyn Worker> {
        let standing = self.object_of(row.id);
        let standing = standing
            .as_deref()
            .and_then(|object| object.as_any().downcast_ref::<BasicWorker>());
        let Some(standing) = standing else {
            return self.build(row);
        };
        let mut object = self.built(&as_built(row, standing), false);
        object.share_kv_engine_state(standing);
        Arc::new(object)
    }

    fn build_in_place(&self, row: &WorkerRow) -> Arc<dyn Worker> {
        let standing = self.object_of(row.id);
        let standing = standing
            .as_deref()
            .and_then(|object| object.as_any().downcast_ref::<BasicWorker>());
        let Some(standing) = standing else {
            return self.build(row);
        };
        let mut object = self.built(row, card_labels_changed(standing, row));
        let in_force = standing.kv_engine_id().filter(|id| !id.is_empty());
        if object.kv_engine_id() == in_force {
            object.share_kv_engine_state(standing);
        } else {
            let owed = !standing.kv_engine_id_confirmed() || untold_engine_id(standing).is_some();
            object.set_kv_engine_id_confirmed(!owed);
        }
        Arc::new(object)
    }

    fn build(&self, row: &WorkerRow) -> Arc<dyn Worker> {
        Arc::new(self.built(row, true))
    }

    fn built(&self, row: &WorkerRow, warn_labels: bool) -> BasicWorker {
        let reached = !self.host_local_unchecked || row.facts.reachable_from == Reachability::Any;
        let mut worker = if reached {
            builder(row, &self.model_aliases, warn_labels)
        } else {
            unchecked(row, &self.model_aliases, warn_labels)
        };
        if let Some(defaults) = self.overload_defaults {
            worker = worker.overload(thresholds(&row.facts.overload));
            let roles = OverloadRoles(self.defaults_on.load(Acquire));
            if !external(&row.facts.engine_kind) && roles.includes(row.facts.role) {
                worker = worker.overload_defaults(defaults);
            }
        }
        if let Some(settings) = &self.breaker {
            worker = worker.circuit_breaker_config(settings.clone());
        }
        let mut worker = worker.connect_signal_tx(self.registry.connect_signal_sender());
        if let Some(connector) = &self.connector {
            worker = worker.engine_connector(Arc::clone(connector));
        }
        let found = match &row.maker {
            Registrant::Provider(by) if by.provider() == DISCOVERY => Some(by.key()),
            _ => None,
        };
        if let (Some(original), Some(credential)) = (found, &self.found) {
            worker = worker.discovery_api_key(original, credential);
        }
        let found_clients = self.found_clients.as_ref().filter(|_| found.is_some());
        let host_clients = || self.http_clients.as_ref().filter(|_| dials_http(row));
        if let Some(clients) = found_clients.or_else(host_clients) {
            let http2 = clients.upstream_http2() && answers_http2(row);
            match clients.slot(&HttpPoolConfig::default(), http2) {
                Ok(slot) => worker = worker.http_client_slot(Arc::new(slot)).http2(http2),
                Err(reason) if found_clients.is_some() => warn!(
                    worker = ?row.id,
                    reason,
                    "the HTTP client of a found worker was not built: its object dials with \
                     the worker crate's own"
                ),
                Err(reason) => say_no_host_client(&reason),
            }
        }
        worker.build()
    }

    fn put(&self, row: &WorkerRow, object: Arc<dyn Worker>, old: OldLife) {
        // Read off the object as built: behind the registry's write it
        // reads the status it was handed.
        let anew = old == OldLife::HandsOn && object.status() == ObjectStatus::Pending;
        let old = if anew { OldLife::HandsOnAnew } else { old };
        self.put_beside(row, object, RowRemainder::of(row), old);
    }

    fn put_beside(
        &self,
        row: &WorkerRow,
        object: Arc<dyn Worker>,
        beside: RowRemainder,
        old: OldLife,
    ) {
        #[cfg(feature = "in-process")]
        let _outgoing = self.hold_outgoing();
        #[cfg(feature = "controller")]
        let _bump = ListBump::enter(&self.list_revision);
        // The id first, then the entry, then the registry's write: its event finds the entry.
        let mut id = self.registry.reserve_id_for_url(&row.facts.key);
        let others = |other: &RowRevision| other.row != row.id;
        let mut handed = false;
        let mut refused = None;
        if let Some(other) = self.standing(&id).filter(others) {
            if old == OldLife::Ends {
                self.end(other.row);
                id = self.registry.reserve_id_for_url(&row.facts.key);
            } else {
                handed = true;
                let stood = {
                    let mut held = self.held.write();
                    #[cfg(feature = "controller")]
                    held.tell_a_list_left(other.row, &object, &row.facts);
                    let tables = held.tables.as_ref();
                    refused = tables.and_then(|tables| tables.take_refused(other.row));
                    held.leave(other.row)
                };
                self.unstage(stood.as_ref().map(|laid| place_of(&laid.object)));
            }
        }
        if !self.dials_row(row.facts.reachable_from) {
            self.put_alone(row, object, beside);
            return;
        }
        if self.object(row.id).is_some_and(|own| own != id) {
            self.end(row.id);
        }
        let since = {
            let entries = self.held.read();
            entries
                .rows
                .get(&id)
                .map(|standing| &standing.since)
                .cloned()
        };
        let since = since.unwrap_or_else(|| Arc::new(Since::new(object.status(), Instant::now())));
        let remainder = Arc::new(beside);
        #[cfg(feature = "in-process")]
        let stated = self.stated_of(&remainder, object.as_ref());
        let count = self.host_count(&id, &object);
        // The registry is asked for it ahead of the entries' lock.
        let left = if self.standing(&id).is_some() {
            None
        } else {
            self.registry.get(&id).map(|w| self.host_count(&id, &w))
        };
        let (standing, laid, refusal) = {
            let mut entries = self.held.write();
            // The URL keeps its registry entry, so the count exported under it goes on.
            if let (Some(tables), Some(refused)) = (&entries.tables, refused) {
                tables.keep_refused(row.id, refused);
            }
            // The ranks first: a row laid again leaves the rank its standing object dials.
            let refusal = entries.state(row);
            // The object the registry's write replaces is the one that
            // stands under the id: its count answers until that write.
            let old_count = entries.rows.get(&id).map(|standing| &standing.count);
            #[cfg(all(feature = "in-process", feature = "follower"))]
            let outgoing = entries
                .rows
                .get(&id)
                .filter(|old| !Arc::ptr_eq(&old.object, &object))
                .map(|old| Arc::downgrade(&old.object));
            #[cfg(all(feature = "in-process", feature = "follower"))]
            let previous = entries
                .objects
                .get(&row.id)
                .filter(|(old_id, old)| {
                    old_id == &id
                        && !Arc::ptr_eq(&old.object, &object)
                        && dispatch_compatible(old, object.as_ref(), &remainder)
                })
                .map(|(_, old)| Arc::downgrade(&old.object));
            let laid = Laid {
                remainder,
                object: Arc::clone(&object),
                count,
                since,
                #[cfg(all(feature = "in-process", feature = "follower"))]
                previous,
                #[cfg(all(feature = "in-process", feature = "follower"))]
                outgoing,
                #[cfg(feature = "follower")]
                in_registry: true,
                #[cfg(feature = "in-process")]
                stated,
            };
            let first = Laid {
                count: Arc::clone(old_count.or(left.as_ref()).unwrap_or(&laid.count)),
                ..laid.clone()
            };
            let standing = entries.replace(row.id, Some((id.clone(), first)));
            (standing, laid, refusal)
        };
        if let Some(refusal) = refusal {
            refusal.report(row, object.redacted_url());
        }
        let told_draining = object.status() == ObjectStatus::Draining;
        let clear_drain = handed && !told_draining;
        let follows = self.follows_published_overload();
        if follows && self.overload_from_row(row.facts.role, row.facts.overload, row.overloaded) {
            if let Some(state) = object.runtime_state() {
                state.set_overloaded(true);
            }
        }
        #[cfg(feature = "controller")]
        if let Some(old) = standing.as_ref().filter(|old| {
            !follows
                && self.judges_overload(object.as_ref())
                && same_thresholds(&old.object, &object)
        }) {
            let previous = &old.object;
            // Read under the old object's mutation lock: a verdict being written on it lands first.
            let carry = |worker: &Arc<dyn Worker>| {
                if Arc::ptr_eq(worker, previous) && worker.is_overloaded() {
                    if let Some(state) = object.runtime_state() {
                        state.set_overloaded(true);
                    }
                }
                ((), None)
            };
            self.registry
                .apply_if_revision(&id, previous.revision(), carry);
        }
        #[cfg(feature = "in-process")]
        let _staged = self.enter_staged(
            standing.as_ref().map(|old| place_of(&old.object)),
            Some((&object, stated)),
        );
        let laid_over = Arc::clone(&object);
        if old == OldLife::HandsOnAnew {
            self.registry
                .register_or_replace_starting_anew(laid_over, clear_drain);
        } else if clear_drain {
            self.registry.register_or_replace_clearing_drain(laid_over);
        } else {
            self.registry.register_or_replace(laid_over);
        }
        #[cfg(feature = "in-process")]
        drop(_staged);
        self.date_status(&id, object.revision(), Since::follow);
        if standing.is_some() || left.is_some() {
            self.held.write().replace(row.id, Some((id, laid)));
        }
    }

    fn put_alone(&self, row: &WorkerRow, object: Arc<dyn Worker>, beside: RowRemainder) {
        self.end(row.id);
        let mut id = self.registry.reserve_id_for_url(&row.facts.key);
        if self.remove_staged(&id).is_some() {
            id = self.registry.reserve_id_for_url(&row.facts.key);
        }
        let remainder = Arc::new(beside);
        #[cfg(feature = "in-process")]
        let stated = self.stated_of(&remainder, object.as_ref());
        let laid = Laid {
            remainder,
            count: self.host_count(&id, &object),
            since: Arc::new(Since::new(object.status(), Instant::now())),
            object,
            #[cfg(all(feature = "in-process", feature = "follower"))]
            previous: None,
            #[cfg(all(feature = "in-process", feature = "follower"))]
            outgoing: None,
            #[cfg(feature = "follower")]
            in_registry: false,
            #[cfg(feature = "in-process")]
            stated,
        };
        self.held.write().replace(row.id, Some((id, laid)));
    }
}

/// Every caller holds `Objects::turn`, so an odd revision is this thread's own enclosing write
/// (`reconcile` or `put_beside`), which closes it.
#[cfg(feature = "controller")]
struct ListBump<'a>(Option<&'a AtomicU64>);

#[cfg(feature = "controller")]
impl<'a> ListBump<'a> {
    fn enter(rev: &'a AtomicU64) -> Self {
        if rev.load(Acquire) & 1 != 0 {
            return Self(None);
        }
        rev.fetch_add(1, SeqCst);
        Self(Some(rev))
    }
}

#[cfg(feature = "controller")]
impl Drop for ListBump<'_> {
    fn drop(&mut self) {
        if let Some(rev) = self.0 {
            rev.fetch_add(1, Release);
        }
    }
}

const FOLLOW_OFF: u8 = 0;
const FOLLOW_PAUSED: u8 = 1;
const FOLLOW_LIVE: u8 = 2;

fn has_own_overload(overload: Overload) -> bool {
    overload.waiting_requests.is_some() || overload.kv_usage_permille.is_some()
}

#[cfg(feature = "controller")]
fn same_thresholds(one: &Arc<dyn Worker>, other: &Arc<dyn Worker>) -> bool {
    one.metadata().overload == other.metadata().overload
}

#[cfg(feature = "controller")]
const DISTRUST_EPOCH: u8 = 0x80;

pub(super) struct Leave<'a, G>(&'a Objects<G>, &'a MemoryStore, u64);

impl<G> Drop for Leave<'_, G> {
    fn drop(&mut self) {
        if panicking() {
            #[cfg(feature = "controller")]
            if self.1.with_snapshot(|w| w.members_epoch) != self.2 {
                if let Some(s) = self.0.leaving_snapshot.load().as_deref() {
                    s.1.fetch_or(DISTRUST_EPOCH, Release);
                }
                return;
            }
            #[cfg(not(feature = "controller"))]
            if self.1.epoch() != self.2 {
                return;
            }
        }
        if self.0.leaving.fetch_sub(1, Release) == 1 {
            #[cfg(feature = "controller")]
            drop(self.0.leaving_snapshot.swap(None));
        }
    }
}

#[cfg(feature = "controller")]
pub(crate) type LeavingRead = Guard<Option<Arc<LeavingSnapshot>>>;

#[cfg(feature = "controller")]
type GenPlaces = FxHashMap<usize, (Weak<Members>, [Box<[u32]>; 4])>;

#[cfg(feature = "controller")]
pub(crate) struct LeavingSnapshot(pub(crate) u64, AtomicU8, Box<[WorkerId]>, GenPlaces);

#[cfg(feature = "controller")]
impl LeavingSnapshot {
    fn of(o: &Objects<Members>, epoch: u64, departing: &[WorkerId], prev: Option<&Self>) -> Self {
        let mut ids = prev.map_or_else(Vec::new, |p| p.2.to_vec());
        ids.extend_from_slice(departing);
        ids.sort_unstable();
        ids.dedup();
        let mut mask = if prev.is_some() || o.leaving.load(Acquire) != 0 {
            DISTRUST_EPOCH
        } else {
            0
        };
        {
            let held = o.held.read();
            for &id in &ids {
                match held.objects.get(&id) {
                    Some((_, l)) => mask |= 1 << Role::from(*l.object.worker_type()) as usize,
                    None => mask |= 0b1111,
                }
            }
        }
        let roles = [Role::Single, Role::Prefill, Role::Decode, Role::Encode];
        let mut gens = FxHashMap::default();
        let mut put = |g: Arc<Members>| {
            let addr = Arc::as_ptr(&g).addr();
            if gens.contains_key(&addr) || g.lent_if_cut(Role::Single).is_none() {
                return;
            }
            let hit = |(i, x): (u32, &FixedFacts)| ids.binary_search(&x.id?).ok().map(|_| i);
            let by_role = roles.map(|r| {
                let f = g.lent_if_cut(r).filter(|_| mask & (1 << r as usize) != 0);
                let f = f.and_then(|l| l.facts).unwrap_or_default();
                (0_u32..).zip(f).filter_map(hit).collect()
            });
            gens.insert(addr, (Arc::downgrade(&g), by_role));
        };
        let reg = &o.registry;
        put(reg.global_generation());
        for m in reg.get_models() {
            if let Some(g) = reg.model_generation(&m) {
                put(g);
            }
        }
        let e = prev.map_or(epoch, |p| p.0);
        Self(e, AtomicU8::new(mask), ids.into(), gens)
    }

    pub(crate) fn trust_epoch(&self) -> bool {
        self.1.load(Acquire) & DISTRUST_EPOCH == 0
    }

    pub(crate) fn places(&self, g: &Arc<Members>, r: Role) -> Option<Result<&[u32], &[WorkerId]>> {
        let (s, p) = (r as usize, Arc::as_ptr(g));
        (self.1.load(Relaxed) & (1 << s) != 0).then(|| match self.3.get(&p.addr()) {
            Some((w, v)) if std::ptr::eq(w.as_ptr(), p) => (!v[s].is_empty()).then_some(Ok(&*v[s])),
            _ => Some(Err(&*self.2)),
        })?
    }
}

fn leave_whole<G: Generation>(
    store: &MemoryStore,
    objects: &Objects<G>,
    id: WorkerId,
    told: impl FnOnce() -> bool,
    behind: impl Fn(),
) -> bool {
    let leaving = objects.leave(store, &[id]);
    let steps = || {
        let taken = told();
        if taken {
            #[cfg(all(test, feature = "controller"))]
            notify_after_store_leave(id);
            behind();
        }
        taken
    };
    match catch_unwind(AssertUnwindSafe(steps)) {
        Ok(taken) => taken,
        Err(unwinding) => {
            let mut done = Some(leaving);
            contained(|| {
                if !store.holds(id) {
                    behind();
                }
                drop(done.take());
            });
            resume_unwind(unwinding)
        }
    }
}

#[cfg(feature = "in-process")]
impl Objects<Members> {
    /// The first ask takes no lock under the entry's read lock, and the holder asks no list and
    /// calls nothing of the engine while writing it: no wait is a cycle.
    #[must_use]
    pub fn lent<'a>(&self, generation: &'a Members, role: Role) -> LentList<'a> {
        generation.lent(role, |members| self.fixed_facts(members))
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn reach<'a>(&self, generation: &'a Members, role: Role) -> &'a ListReach {
        generation.reach(role, |members| self.fixed_facts(members))
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn ring<'a>(&self, generation: &'a Members, model: &str) -> &'a MembersRing {
        let mut laid: Option<Box<str>> = None;
        let before = || {
            let name = self.registry.resolve_model_alias(model);
            let name: Box<str> = name.as_deref().unwrap_or(model).into();
            let rings = self.rings.lock();
            let kept = rings.iter().find(|(kept, _)| *kept == name);
            let kept = kept.map(|(_, ring)| Arc::clone(ring));
            laid = Some(name);
            kept
        };
        let ring = generation.ring(|members| self.fixed_facts(members), before);
        if let Some(name) = laid {
            let mut rings = self.rings.lock();
            rings.retain(|(kept, _)| *kept != name);
            rings.insert(0, (name, Arc::clone(ring)));
            rings.truncate(RINGS_KEPT);
        }
        ring
    }

    #[cfg(feature = "controller")]
    pub(crate) fn outside(&self, lists: &ViewLists) -> [u32; 2] {
        let mut outside = [0_u32; 2];
        if !lists.names_a_family_or_zone() {
            return outside;
        }
        let names_a_family = lists.names_a_family();
        for row in self.every_remainder() {
            let family = if names_a_family {
                runtime(&row.engine_kind)
            } else {
                ""
            };
            let (engine, zone) = lists.outside(family, row.zone.as_deref());
            for (count, out) in outside.iter_mut().zip([engine, zone]) {
                *count += u32::from(out);
            }
        }
        outside
    }

    /// A writer of a row waits for this read lock, and so does a reader that comes after that
    /// writer: the lock lets no reader pass a waiting writer.
    #[cfg(feature = "controller")]
    pub(crate) fn every_remainder(&self) -> Vec<Arc<RowRemainder>> {
        let held = self.held.read();
        let rows = held.objects.values();
        rows.map(|(_, laid)| Arc::clone(&laid.remainder)).collect()
    }

    /// How many members have been left out of the lists: workers another writer registered, or
    /// whose object was replaced or dropped before their generation's first ask.
    pub fn unstated(&self) -> u64 {
        self.unstated.load(Relaxed)
    }
}

#[cfg(feature = "controller")]
impl Objects<Members> {
    pub(crate) fn turn<R>(&self, pass: impl FnOnce() -> R) -> R {
        let _turn = self.turn.lock();
        pass()
    }

    /// May hand back a newer generation from `reload`, or none: a caller that reads something
    /// before the generation (the leaving count) reads it again inside `reload`.
    #[inline]
    pub(crate) fn ready_generation(
        &self,
        generation: Arc<Members>,
        reload: impl FnMut() -> Option<Arc<Members>>,
    ) -> Option<Arc<Members>> {
        if generation.is_staged_cut() {
            return Some(generation);
        }
        self.ready_generation_slow(generation, reload)
    }

    #[cold]
    #[inline(never)]
    fn ready_generation_slow(
        &self,
        mut generation: Arc<Members>,
        mut reload: impl FnMut() -> Option<Arc<Members>>,
    ) -> Option<Arc<Members>> {
        const MAX_STALE_RETRIES: usize = 4;
        let record_unstated = |missed: u64| {
            if missed > 0 {
                self.unstated.fetch_add(missed, Relaxed);
            }
        };
        for _ in 0..MAX_STALE_RETRIES {
            let pending = match generation
                .try_cut_staged(|members| self.lookup_stated(members), record_unstated)
            {
                StagedCut::Ready => return Some(generation),
                StagedCut::Miss(pending) => pending,
            };
            let next = reload()?;
            if Arc::ptr_eq(&generation, &next) {
                if let Some(pending) = pending {
                    generation.commit_fallback_cut(pending, record_unstated);
                }
                break;
            }
            generation = next;
        }
        Some(generation)
    }

    pub(crate) fn warm_rings(&self) {
        let _ = self.warm_all(false);
    }

    fn warm_all(&self, collect: bool) -> CarriedRings {
        let mut seen = CarriedRings::default();
        let mut warm = |members: &Members, model: &str, fleet: Option<&Arc<MembersRing>>| {
            if members.members().is_empty() {
                return None;
            }
            let is_fleet = model == UNKNOWN_MODEL_ID;
            let (mut built, mut reused) = (false, false);
            let build = |lists: [LentList<'_>; 4]| {
                built = true;
                if let Some(f) = fleet.filter(|f| f.same_workers(&lists)) {
                    reused = true;
                    return Arc::clone(f);
                }
                let key = MembersRing::lists_key(&lists);
                if let Some(hit) = seen.find(key, &lists) {
                    reused = true;
                    return hit;
                }
                let prev = {
                    let r = self.rings.lock();
                    let hit = r.iter().find(|(k, _)| &**k == model);
                    let hit = hit.or_else(|| is_fleet.then(|| r.first()).flatten());
                    hit.map(|(_, ring)| Arc::clone(ring))
                };
                let fit = fleet.filter(|f| f.carry_within(key.0));
                MembersRing::carry_or_over(lists, prev.as_ref().or(fit))
            };
            let ring = members.warm_ring(|m| self.fixed_facts(m), build);
            let seed = (collect && !is_fleet).then_some(model);
            seen.record(ring, !reused && (built || collect), seed);
            if is_fleet || built {
                let mut rings = self.rings.lock();
                if is_fleet {
                    rings.retain(|(k, _)| &**k != model);
                    rings.insert(0, (model.into(), Arc::clone(ring)));
                    rings.truncate(RINGS_KEPT);
                } else if let Some((_, kept)) = rings.iter_mut().find(|(k, _)| &**k == model) {
                    *kept = Arc::clone(ring);
                } else if rings.len() < RINGS_KEPT {
                    rings.push((model.into(), Arc::clone(ring)));
                }
            }
            Some(Arc::clone(ring))
        };
        let fleet = self
            .ready_generation(self.registry.global_generation(), || {
                Some(self.registry.global_generation())
            })
            .and_then(|fleet| warm(&fleet, UNKNOWN_MODEL_ID, None));
        let models = self.registry.get_models();
        for model in models.iter().filter(|m| m.as_str() != UNKNOWN_MODEL_ID) {
            if let Some(m) = self.registry.model_generation(model) {
                warm(&m, model, fleet.as_ref());
            }
        }
        seen
    }
}

#[cfg(feature = "in-process")]
impl<G: Generation> Objects<G> {
    pub(super) fn stated_of(&self, row: &RowRemainder, worker: &dyn Worker) -> Stated {
        let reach = Reach::of(row);
        if TypeId::of::<G>() != TypeId::of::<Members>() {
            return Stated {
                facts: FixedFacts::default(),
                reach,
            };
        }
        let vision = lends_images(
            *worker.worker_type(),
            worker.metadata().spec.runtime_type,
            row.vision,
        );
        let facts = FixedFacts {
            vision,
            id: Some(row.standing.row),
            demands: self.demands_of(row, worker),
        };
        Stated { facts, reach }
    }

    fn demands_of(&self, row: &RowRemainder, worker: &dyn Worker) -> DemandFacts {
        let stated = row.demand_facts;
        let runtime = match stated.runtime {
            0 if self.numbers_wires => wire_number(&row.engine_kind, row.wire_modes),
            runtime => runtime,
        };
        let blank = stated == DemandFacts::default();
        let (cache_salt, extra_key) = labels::cache_partition_support(worker);
        DemandFacts {
            runtime,
            references: stated.references || (blank && labels::accepts_media_refs(worker)),
            host_pipeline: stated.host_pipeline || (blank && labels::runs_gateway_pipeline(worker)),
            window: stated.window,
            decoding: stated.decoding,
            realtime: worker.is_realtime_capable(),
            support: RouteSupport {
                cache_salt,
                extra_key,
                stripped_decode: *worker.worker_type() == WorkerType::Decode
                    && labels::worker_takes_stripped_refs_side(worker),
                media_hints: labels::worker_applies_hints(worker),
                media_detail: labels::worker_takes_item_detail(worker),
                native_realtime: worker.is_native_realtime_capable()
                    && *worker.connection_mode() == smg_worker::worker::ConnectionMode::Grpc,
            },
        }
    }

    fn lookup_stated(&self, members: &[Arc<dyn Worker>]) -> (Box<[Option<Stated>]>, u64) {
        #[cfg(test)]
        FIXED_FACTS_CALLS.with(|calls| calls.set(calls.get() + 1));
        let held = self.held.read();
        let mut missed = 0_u64;
        let stated = members
            .iter()
            .map(|member| {
                let ptr = Arc::as_ptr(member).cast::<()>();
                let addr = ptr.addr();
                let stated = held
                    .by_object
                    .get(&addr)
                    .and_then(|row| held.objects.get(row))
                    .filter(|(_, laid)| Arc::ptr_eq(&laid.object, member))
                    .map(|(_, laid)| laid.stated)
                    .or_else(|| {
                        held.outgoing
                            .get(&addr)
                            .filter(|(w, _)| {
                                w.strong_count() > 0 && std::ptr::eq(w.as_ptr().cast(), ptr)
                            })
                            .map(|(_, stated)| *stated)
                    });
                missed += u64::from(stated.is_none());
                stated
            })
            .collect();
        (stated, missed)
    }

    fn fixed_facts(&self, members: &[Arc<dyn Worker>]) -> Box<[Option<Stated>]> {
        let (stated, missed) = self.lookup_stated(members);
        if missed > 0 {
            self.unstated.fetch_add(missed, Relaxed);
        }
        stated
    }
}

impl<G: Generation> Objects<G> {
    #[cfg_attr(
        not(feature = "in-process"),
        expect(clippy::unused_self, reason = "staged map requires in-process")
    )]
    pub(super) fn unstage(&self, ptr: Option<usize>) {
        #[cfg(feature = "in-process")]
        if let Some(ptr) = ptr.filter(|_| TypeId::of::<G>() == TypeId::of::<Members>()) {
            self.staged.lock().by_object.remove(&ptr);
        }
        #[cfg(not(feature = "in-process"))]
        let _ = ptr;
    }

    /// Hold the guard across a write that ends or replaces rows, past its last fleet publication:
    /// a decider that cuts a fleet the write superseded still finds the facts of its members.
    #[cfg(feature = "in-process")]
    fn hold_outgoing(&self) -> Option<OutgoingGuard<'_, G>> {
        (TypeId::of::<G>() == TypeId::of::<Members>()).then(|| {
            self.held.write().outgoing_guards += 1;
            OutgoingGuard(self)
        })
    }

    fn remove_staged(&self, id: &ObjectId) -> Option<Arc<dyn Worker>> {
        #[cfg(feature = "in-process")]
        let _staged = self.enter_staged(None, None);
        self.registry.remove(id)
    }

    #[cfg(feature = "in-process")]
    fn enter_staged(
        &self,
        remove: Option<usize>,
        insert: Option<(&Arc<dyn Worker>, Stated)>,
    ) -> Option<StagedGuard<'_>> {
        (TypeId::of::<G>() == TypeId::of::<Members>())
            .then(|| enter_staged(&self.staged, &self.unstated, remove, insert))
    }
}

#[cfg(feature = "in-process")]
impl Objects<Members> {
    /// The pair classes of `generation`'s prefill and decode lists under `mode`: each worker's
    /// class by its place in the list [`Self::lent`] gives, and which classes pair.
    #[must_use]
    pub fn pair_classes<'a>(&self, generation: &'a Members, mode: Pairing) -> &'a PartnerClasses {
        let cut = generation.cut_or_init(|members| self.fixed_facts(members));
        cut.pair_classes(mode, || self.derive_pairs(generation, mode))
    }

    fn derive_pairs(&self, generation: &Members, mode: Pairing) -> PartnerClasses {
        fn member<'a>(
            row: &'a Arc<RowRemainder>,
            own: Option<&'a PairingDescriptor>,
        ) -> Member<'a> {
            let descriptor = own.or(row.pairing.as_deref());
            Member::new(
                row.standing.row,
                row.wire_modes,
                runtime(&row.engine_kind),
                descriptor,
            )
        }
        let lists = [Role::Prefill, Role::Decode].map(|role| self.lent(generation, role));
        let stated = self.remainders(lists);
        if stated.iter().any(|side| side.iter().all(Option::is_none)) {
            let nobody = |side: usize| vec![0; stated[side].len()].into();
            return PartnerClasses::derived(
                nobody(0),
                nobody(1),
                Default::default(),
                Default::default(),
            );
        }
        let own = [0, 1].map(|side| {
            let read = |(worker, row): (&Arc<dyn Worker>, &Option<Arc<RowRemainder>>)| {
                left_to_object(row.as_ref()?.pairing.as_deref(), worker.as_ref())
            };
            let side = lists[side].workers.iter().zip(&stated[side]);
            side.map(read).collect::<Vec<_>>()
        });
        let members = [0, 1].map(|side| {
            let rows = stated[side].iter().zip(&own[side]);
            rows.filter_map(|(row, own)| Some(member(row.as_ref()?, own.as_deref())))
                .collect::<Vec<_>>()
        });
        let derived = PairClasses::derive(&members[0], &members[1], mode);
        let stands = |side: usize| stated[side].iter().map(Option::is_some);
        derived.by_place(stands(0), stands(1))
    }

    /// Each encoder's facts and each prefill's encode class in `generation`, by place in the lists
    /// [`Self::lent`] gives, for a host to hand with an encode request's lists.
    #[must_use]
    pub fn encode_columns<'a>(&self, generation: &'a Members) -> &'a EncodeColumns {
        let cut = generation.cut_or_init(|members| self.fixed_facts(members));
        cut.encode_columns(|| self.derive_encode(generation))
    }

    fn derive_encode(&self, generation: &Members) -> EncodeColumns {
        fn offer<'a>(row: Option<&'a Arc<RowRemainder>>, none: &'a EncodeOffer) -> &'a EncodeOffer {
            row.map_or(none, |row| &row.encode)
        }
        fn member<'a>(
            row: Option<&'a Arc<RowRemainder>>,
            none: &'a EncodeOffer,
        ) -> EncodeMember<'a> {
            EncodeMember {
                runtime: row.map_or("", |row| runtime(&row.engine_kind)),
                offer: offer(row, none),
            }
        }
        let lists = [Role::Encode, Role::Prefill].map(|role| self.lent(generation, role));
        let [encoders, prefills] = self.remainders(lists);
        let none = EncodeOffer::default();
        let classes = EncodeClasses::derive(
            encoders.iter().map(|row| member(row.as_ref(), &none)),
            prefills.iter().map(|row| member(row.as_ref(), &none)),
        );
        let offers = encoders.iter().map(|row| offer(row.as_ref(), &none));
        let prefill_classes = (0..prefills.len()).map(|at| classes.prefill_class(at));
        EncodeColumns::new(classes.encoder_facts(offers), prefill_classes.collect())
    }

    fn remainders<const N: usize>(
        &self,
        lists: [LentList<'_>; N],
    ) -> [Vec<Option<Arc<RowRemainder>>>; N] {
        #[cfg(all(test, feature = "controller"))]
        REMAINDERS_CALLS.with(|calls| calls.set(calls.get() + 1));
        let held = self.held.read();
        lists.map(|list| {
            let facts = list.facts.unwrap_or_default();
            let row = |(worker, fact): (&Arc<dyn Worker>, &FixedFacts)| {
                let (_, laid) = held.objects.get(&fact.id?)?;
                Arc::ptr_eq(&laid.object, worker).then(|| Arc::clone(&laid.remainder))
            };
            list.workers.iter().zip(facts).map(row).collect()
        })
    }
}

#[cfg(all(test, feature = "controller"))]
type AfterEndHook = Box<dyn FnMut(WorkerId)>;

#[cfg(all(test, feature = "controller"))]
type BeforeReconcileStagedHook = Box<dyn FnMut()>;

#[cfg(all(test, feature = "controller"))]
thread_local! {
    static ROW_LENT_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REMAINDERS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static AFTER_END: std::cell::RefCell<Option<AfterEndHook>> =
        const { std::cell::RefCell::new(None) };
    static AFTER_STORE_LEAVE: std::cell::RefCell<Option<AfterEndHook>> =
        const { std::cell::RefCell::new(None) };
    static BEFORE_RECONCILE_STAGED: std::cell::RefCell<Option<BeforeReconcileStagedHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, feature = "controller"))]
fn notify_worker_hook(
    slot: &'static std::thread::LocalKey<std::cell::RefCell<Option<AfterEndHook>>>,
    id: WorkerId,
) {
    let mut hook = slot.with(|cell| cell.borrow_mut().take());
    if let Some(hook) = hook.as_mut() {
        hook(id);
    }
    slot.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = hook;
        }
    });
}

#[cfg(all(test, feature = "controller"))]
fn notify_after_end(id: WorkerId) {
    notify_worker_hook(&AFTER_END, id);
}

#[cfg(all(test, feature = "controller"))]
fn notify_after_store_leave(id: WorkerId) {
    notify_worker_hook(&AFTER_STORE_LEAVE, id);
}

#[cfg(all(test, feature = "controller"))]
fn notify_before_reconcile_staged() {
    let mut hook = BEFORE_RECONCILE_STAGED.with(|cell| cell.borrow_mut().take());
    if let Some(hook) = hook.as_mut() {
        hook();
    }
    BEFORE_RECONCILE_STAGED.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = hook;
        }
    });
}

#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_row_lent_reads() -> usize {
    ROW_LENT_READS.with(|reads| reads.replace(0))
}

#[cfg(all(test, feature = "follower"))]
thread_local!(pub(crate) static OBJECT_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });
#[cfg(all(test, feature = "follower"))]
thread_local!(pub(crate) static PEER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_remainders_calls() -> usize {
    REMAINDERS_CALLS.with(|calls| calls.replace(0))
}

#[cfg(all(test, feature = "in-process", feature = "follower"))]
type ReconcilePutHook = Box<dyn FnMut(usize)>;

#[cfg(all(test, feature = "in-process", feature = "follower"))]
thread_local! {
    static RECONCILE_PUT: std::cell::RefCell<Option<ReconcilePutHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, feature = "in-process"))]
thread_local! {
    static FIXED_FACTS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(all(test, feature = "in-process"))]
pub(super) fn take_fixed_facts_calls() -> usize {
    FIXED_FACTS_CALLS.with(|calls| calls.replace(0))
}
#[cfg(all(test, feature = "in-process"))]
impl<G> Objects<G> {
    pub(super) fn lock_held_for_test(&self) -> impl Drop + '_ {
        self.held.write()
    }

    pub(super) fn staged_len(&self) -> usize {
        self.staged.lock().by_object.len()
    }

    #[cfg(feature = "follower")]
    pub(crate) fn on_reconcile_put_for_test(hook: impl FnMut(usize) + 'static) -> impl Drop {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                RECONCILE_PUT.with(|slot| *slot.borrow_mut() = None);
            }
        }
        RECONCILE_PUT.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
        Reset
    }

    #[cfg(feature = "controller")]
    pub(crate) fn on_after_end_for_test(hook: impl FnMut(WorkerId) + 'static) -> impl Drop {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                AFTER_END.with(|slot| *slot.borrow_mut() = None);
            }
        }
        AFTER_END.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
        Reset
    }

    #[cfg(feature = "controller")]
    pub(crate) fn on_after_store_leave_for_test(hook: impl FnMut(WorkerId) + 'static) -> impl Drop {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                AFTER_STORE_LEAVE.with(|slot| *slot.borrow_mut() = None);
            }
        }
        AFTER_STORE_LEAVE.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
        Reset
    }

    #[cfg(feature = "controller")]
    pub(crate) fn on_before_reconcile_staged_for_test(hook: impl FnMut() + 'static) -> impl Drop {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                BEFORE_RECONCILE_STAGED.with(|slot| *slot.borrow_mut() = None);
            }
        }
        BEFORE_RECONCILE_STAGED.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
        Reset
    }

    #[cfg(feature = "controller")]
    pub(crate) fn take_fixed_facts_calls() -> usize {
        take_fixed_facts_calls()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn ring_cache_contains(&self, model: &str) -> bool {
        self.rings.lock().iter().any(|(kept, _)| &**kept == model)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/objects/tests/mod.rs"]
pub(super) mod tests;
