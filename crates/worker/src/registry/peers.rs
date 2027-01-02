use super::{Ordering::Relaxed, *};

const FAST: usize = 2;
const REPAIR: usize = 16;
const FALLBACK: usize = 14;
const MODEL_CAP: usize = 8;
type W = Arc<dyn Worker>;
type Ms = Arc<[Arc<str>]>;
type Key = (WorkerType, Option<u64>, u8);
type Bucket = (Vec<W>, FxHashMap<usize, usize>, Arc<AtomicUsize>);
type Map = FxHashMap<Set, FxHashMap<Key, Bucket>>;
type Workers = FxHashMap<usize, (Key, Ms, Option<u64>)>;
type Bases = FxHashMap<(usize, u8), (usize, usize)>;
type Curs = Vec<(usize, Option<Arc<AtomicUsize>>, u8, usize, usize)>;
type Out = (Curs, Vec<W>, Vec<(usize, Option<usize>, usize)>);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Set {
    Fleet,
    Model(Arc<str>),
    Twin(u64),
}

fn ptr(w: &W) -> usize {
    Arc::as_ptr(w).cast::<()>().addr()
}

fn edit(b: &mut Bucket, w: Option<&W>, p: usize) -> bool {
    if let Some(w) = w {
        b.1.entry(p).or_insert_with(|| {
            b.0.push(Arc::clone(w));
            b.0.len() - 1
        });
    } else if let Some(at) = b.1.remove(&p) {
        b.0.swap_remove(at);
        if let Some(m) = b.0.get(at) {
            b.1.insert(ptr(m), at);
        }
    }
    b.0.is_empty()
}

/// Live non-shadow peer buckets keyed by fleet, model, interned full set, and `(role, scope, wire)`.
#[derive(Debug, Default)]
pub(super) struct PeerSnapshot(pub(super) u64, Map, Workers, FxHashMap<Ms, u64>);

pub(super) fn update<'a>(
    lock: &parking_lot::RwLock<PeerSnapshot>,
    (old, new): (Option<&W>, Option<&W>),
    models: impl IntoIterator<Item = &'a String>,
) {
    let s = &mut *lock.write();
    for p in old.into_iter().chain(new).map(ptr) {
        if let Some((key, ms, twin)) = s.2.remove(&p) {
            apply(s, key, &ms, twin, None, p);
            if twin.is_some_and(|id| !s.1.contains_key(&Set::Twin(id))) {
                s.3.remove(&ms);
            }
        }
    }
    let Some(w) = new else { return };
    let mut ms: Vec<Arc<str>> = models.into_iter().map(|m| Arc::from(m.as_str())).collect();
    if !ms.is_empty() {
        ms.sort_unstable();
        let (p, (scope, wires)) = (ptr(w), w.peer_scope());
        let (ms, key): (Ms, Key) = (Arc::from(ms), (*w.worker_type(), scope, wires & 7));
        let twin = (ms.len() > MODEL_CAP).then(|| *s.3.entry(Arc::clone(&ms)).or_insert(s.0));
        apply(s, key, &ms, twin, Some(w), p);
        s.2.insert(p, (key, ms, twin));
    }
}

fn apply(s: &mut PeerSnapshot, key: Key, ms: &Ms, twin: Option<u64>, w: Option<&W>, p: usize) {
    let ks = [Set::Fleet]
        .into_iter()
        .chain(ms.iter().map(|m| Set::Model(Arc::clone(m))))
        .chain(twin.map(Set::Twin));
    for k in ks {
        if w.is_some() {
            edit(s.1.entry(k).or_default().entry(key).or_default(), w, p);
        } else if s.1.get_mut(&k).is_some_and(|m| {
            if m.get_mut(&key).is_some_and(|b| edit(b, None, p)) {
                m.remove(&key);
            }
            m.is_empty()
        }) {
            s.1.remove(&k);
        }
    }
    s.0 = s.0.wrapping_add(1);
}

fn probe(
    snap: &PeerSnapshot,
    (set, k, lc, cap): (&Set, usize, Option<&[AtomicUsize; 16]>, usize),
    (role, gw, need, skip): (WorkerType, u64, u8, &[usize]),
    (rep, bases, (cs, ws, ms)): (Option<&FxHashSet<usize>>, &mut Bases, &mut Out),
    accept: &mut impl FnMut(&W, bool) -> bool,
) -> bool {
    let mut bs = Vec::new();
    if let Some(by_k) = snap.1.get(set) {
        for (fi, s) in [(0u8, None), (8, Some(gw))] {
            for w in (need..8).filter(|&w| w & need == need) {
                let st = rep.map_or(Some((0, 0)), |_| bases.get(&(k, fi + w)).copied());
                if let (Some(b), Some((r, d))) = (by_k.get(&(role, s, w)), st) {
                    bs.push((fi + w, b, r, d));
                }
            }
        }
    }
    let per = (cap / bs.len().max(1)).max(1);
    let (mut more, mut got, mut bud) = (false, false, MODEL_CAP);
    for (bit, b, mut raw, done) in bs {
        let (len, wide) = (b.0.len(), b.0.len() > 1);
        if rep.is_none() && wide {
            raw = lc.map_or(&*b.2, |x| &x[usize::from(bit)]).load(Relaxed);
        }
        let start = (raw % len + done) % len;
        let n = if rep.is_none() { FAST } else { per }.min(len - done);
        let (ci, mut s) = (wide.then_some(cs.len()), 0);
        while s < n && (rep.is_some() || (!got && bud > 0)) {
            let at = (start + s) % len;
            let (w, p) = (&b.0[at], ptr(&b.0[at]));
            s += 1;
            if !skip.contains(&p) {
                bud = bud.saturating_sub(1);
                if !rep.is_some_and(|r| r.contains(&p)) && accept(w, k == 0) {
                    ws.push(Arc::clone(w));
                    ms.push((k, ci, at));
                    got = true;
                }
            }
        }
        if rep.is_none() && s < len {
            bases.insert((k, bit), (raw, s));
            more = true;
        }
        if wide && s > 0 {
            let a = lc.is_none().then(|| Arc::clone(&b.2));
            cs.push((k, a, bit, raw, (start + s) % len));
        }
    }
    more
}

impl<G: Generation> WorkerRegistry<G> {
    /// Bounded O(1) lookup of standing unvetoed peers covering `list` and a multi-model worker's
    /// full model set or bounded per-model coverage, dropping peer locks before `resolve` and `vetoed`.
    pub fn standing_peers<T: Copy + Eq>(
        &self,
        (cur, list, model, gw): (&W, &[W], &str, u64),
        (skip, (lb, lfb)): (&[usize], &([AtomicUsize; 16], AtomicUsize)),
        mut accept: impl FnMut(&W, bool) -> bool,
        resolve: impl Fn(&[W]) -> Vec<Option<T>>,
        vetoed: impl Fn(T) -> bool,
    ) -> Option<Vec<T>> {
        (list.len() > 1).then_some(())?;
        let list_m: Option<Arc<str>> = (model != UNKNOWN_MODEL_ID).then(|| {
            self.resolve_model_alias(model)
                .or_else(|| cur.canonical_model_id(model).map(Arc::from))
                .unwrap_or_else(|| Arc::from(model))
        });
        let mut sets = vec![list_m.map_or(Set::Fleet, Set::Model)];
        let mut guard = Some(self.peers.read());
        let p = guard.as_ref()?;
        let (gen0, (k, m, t)) = (p.0, p.2.get(&ptr(cur))?);
        let (role, _, need) = *k;
        sets.extend(t.map(Set::Twin));
        if t.is_none() && m.len() > 1 {
            sets.extend(m.iter().cloned().map(Set::Model));
        }
        let (spec, mut slots) = ((role, gw, need, skip), vec![(None, false); sets.len()]);
        let (mut bases, mut rej) = (FxHashMap::default(), FxHashSet::default());
        for repair in [false, true] {
            let (mut out, mut upto) = (Out::default(), slots.len());
            {
                let p = guard.take().unwrap_or_else(|| self.peers.read());
                (p.0 == gen0).then_some(())?;
                let rem = slots[1..].iter().filter(|s| s.0.is_none()).count();
                let mc = (REPAIR * 2 / rem.max(1)).clamp(1, REPAIR);
                for (k, slot) in slots.iter_mut().enumerate().filter(|(_, s)| s.0.is_none()) {
                    let (lc, cap) = ((k == 0).then_some(lb), if k == 0 { REPAIR } else { mc });
                    let (before, st) =
                        (out.1.len(), (repair.then_some(&rej), &mut bases, &mut out));
                    slot.1 = probe(&p, (&sets[k], k, lc, cap), spec, st, &mut accept);
                    if k == 0 && repair {
                        let (len, k0, fb) = (list.len(), out.1.len(), FALLBACK);
                        let mut s = 0;
                        if len > fb {
                            s = lfb.fetch_add(fb, Relaxed) % len;
                        }
                        let fit = |k: Key| (k.1.is_none() || k.1 == Some(gw)) && k.2 & need == need;
                        for o in (0..fb.min(len)).map(|i| &list[(s + i) % len]) {
                            let q = ptr(o);
                            let ok = !skip.contains(&q)
                                && !rej.contains(&q)
                                && !out.1[..k0].iter().any(|w| ptr(w) == q)
                                && p.2.get(&q).is_some_and(|&(k, _, _)| fit(k));
                            if ok && accept(o, false) {
                                out.1.push(Arc::clone(o));
                                out.2.push((0, None, 0));
                            }
                        }
                    } else if k > 0 && out.1.len() == before && (repair || !slot.1) {
                        upto = k + 1;
                        break;
                    }
                }
            }
            let (cs, ws, meta) = out;
            let ids = if ws.is_empty() { vec![] } else { resolve(&ws) };
            let mut won = vec![None; upto];
            for ((w, &(k, ci, at)), id) in ws.iter().zip(&meta).zip(ids) {
                if slots[k].0.is_none() {
                    match id.filter(|&id| !vetoed(id)) {
                        Some(id) => (slots[k].0, won[k]) = (Some(id), ci.map(|i| (i, at))),
                        None => _ = rej.insert(ptr(w)),
                    }
                }
            }
            let p = self.peers.read();
            (p.0 == gen0).then_some(())?;
            for (ci, (k, arc, bit, raw, end)) in cs.into_iter().enumerate() {
                let next = match (slots[k].0, won[k].filter(|&(w, _)| w == ci), repair) {
                    (Some(_), Some((_, at)), _) => at,
                    (None, _, true) => end,
                    _ => raw,
                };
                if next != raw {
                    let cur = arc.as_deref().unwrap_or_else(|| &lb[usize::from(bit)]);
                    let _ = cur.compare_exchange(raw, next, Relaxed, Relaxed);
                }
            }
            if let Some(beside) = slots.iter().map(|s| s.0).collect::<Option<Vec<_>>>() {
                return Some(beside);
            }
            (repair || slots[1..upto].iter().all(|&(a, w)| a.is_some() || w)).then_some(())?;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model_card::ModelCard,
        test_support::{no_health_check, BasicWorkerBuilder, WorkerRegistry},
    };

    #[test]
    fn high_model_count_peer_snapshot_interns_full_model_set_to_fixed_size_id() {
        let make = |url: &str, models: &[String]| -> W {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .models(
                        models
                            .iter()
                            .map(|m| ModelCard::new(m.as_str()))
                            .collect::<Vec<_>>(),
                    )
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let reg = WorkerRegistry::new();
        let models_fwd: Vec<String> = (0..65).map(|i| format!("m-{i:02}")).collect();
        let models_rev: Vec<String> = models_fwd.iter().rev().cloned().collect();
        let mut models_diff = models_fwd.clone();
        models_diff[64] = "m-other".to_owned();

        let w0 = make("http://peer-intern-0:8080", &models_fwd);
        let w1 = make("http://peer-intern-1:8080", &models_rev);
        let w2 = make("http://peer-intern-2:8080", &models_diff);
        let id0 = reg.register(Arc::clone(&w0)).expect("register w0");
        let id1 = reg.register(Arc::clone(&w1)).expect("register w1");
        let id2 = reg.register(Arc::clone(&w2)).expect("register w2");

        let (p0, p1, p2) = (ptr(&w0), ptr(&w1), ptr(&w2));
        {
            let snap = reg.peers.read();
            let t0 = snap.2[&p0].2.expect("w0 interned set id");
            let t1 = snap.2[&p1].2.expect("w1 interned set id");
            let t2 = snap.2[&p2].2.expect("w2 interned set id");
            assert_eq!(t0, t1, "twins with reordered models must share one u64 id");
            assert_ne!(t0, t2, "distinct model sets must get distinct u64 ids");
            assert!(snap.1.contains_key(&Set::Twin(t0)));
            assert!(snap.1.contains_key(&Set::Twin(t2)));
            assert_eq!(snap.3.len(), 2);
        }

        let list: Arc<[W]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1), Arc::clone(&w2)]);
        let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
        let res0 = reg.standing_peers(
            (&w0, &list, "m-00", 0),
            (&[p0], &cursors),
            |w, _| w.is_healthy(),
            |ws| ws.iter().map(|w| Some(ptr(w))).collect(),
            |_| false,
        );
        assert_eq!(res0, Some(vec![p1, p1]));

        let res2 = reg.standing_peers(
            (&w2, &list, "m-00", 0),
            (&[p2], &cursors),
            |w, _| w.is_healthy(),
            |ws| ws.iter().map(|w| Some(ptr(w))).collect(),
            |_| false,
        );
        assert_eq!(res2, None);

        assert!(reg.remove(&id0).is_some());
        assert_eq!(reg.peers.read().3.len(), 2);
        assert!(reg.remove(&id1).is_some());
        assert_eq!(reg.peers.read().3.len(), 1);
        assert!(reg.remove(&id2).is_some());
        assert!(reg.peers.read().3.is_empty());
    }

    #[test]
    fn unprobed_wide_bucket_cursor_is_not_advanced() {
        let gw = 7u64;
        let models: Vec<String> = (0..6).map(|i| format!("m{i}")).collect();
        let make = |url: &str, scope: (Option<u64>, u8)| -> W {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .models(
                        models
                            .iter()
                            .map(|m| ModelCard::new(m.as_str()))
                            .collect::<Vec<_>>(),
                    )
                    .peer_scope(scope)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let reg = WorkerRegistry::new();
        let w0 = make("http://bud-d-0:8080", (None, 1));
        let w1 = make("http://bud-d-1:8080", (None, 1));
        let _ = reg.register(Arc::clone(&w0)).expect("register w0");
        let _ = reg.register(Arc::clone(&w1)).expect("register w1");
        for i in 0..4 {
            let p = make(&format!("http://bud-d-g-{i}:8080"), (None, 3));
            let _ = reg.register(p).expect("register wide");
        }
        let key_wide = (WorkerType::Regular, None, 3);
        let wide_cur = Arc::clone(&reg.peers.read().1[&Set::Model(Arc::from("m1"))][&key_wide].2);
        wide_cur.store(1, Relaxed);
        let list: Arc<[W]> = Arc::from([Arc::clone(&w0), Arc::clone(&w1)]);
        let cursors: ([AtomicUsize; 16], AtomicUsize) = Default::default();
        let res = reg.standing_peers(
            (&w0, &list, "m0", gw),
            (&[ptr(&w0)], &cursors),
            |w, _| w.is_healthy(),
            |ws| ws.iter().map(|w| Some(ptr(w))).collect(),
            |_| false,
        );
        assert_eq!(res.as_ref().map(Vec::len), Some(7));
        assert_eq!(
            wide_cur.load(Relaxed),
            1,
            "unprobed wide bucket cursor must remain untouched"
        );
    }
}
