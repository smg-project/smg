use Ordering::Relaxed;

use super::*;

const FAST: usize = 2;
const REPAIR: usize = 16;
const FALLBACK: usize = 14;
const MODEL_CAP: usize = 8;
const BUDGET: usize = 48;
type W = Arc<dyn Worker>;
type Ms = Arc<[Arc<str>]>;
type Key = (WorkerType, Option<u64>, u8);
type Bucket = (Vec<W>, FxHashMap<usize, usize>, Arc<AtomicUsize>);
type Map = FxHashMap<Ms, FxHashMap<Key, Bucket>>;
type Rep<'a> = Option<(&'a FxHashSet<usize>, &'a FxHashMap<(usize, u8), usize>)>;
type Curs = Vec<(usize, Option<Arc<AtomicUsize>>, u8, usize, usize)>;
type Out = (Curs, Vec<W>, Vec<(usize, Option<usize>, usize)>);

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

/// Live non-shadow peer buckets keyed by `[]` (fleet), `[m]`, full set, and `(role, scope, wire)`.
#[derive(Debug, Default)]
pub(super) struct PeerSnapshot(pub(super) u64, Map, FxHashMap<usize, (Key, Ms)>);

impl PeerSnapshot {
    fn apply(&mut self, key: Key, ms: &Ms, w: Option<&W>, p: usize) {
        let ks = [Arc::from([])]
            .into_iter()
            .chain(ms.iter().map(|m| Arc::from([Arc::clone(m)])))
            .chain((ms.len() > MODEL_CAP).then(|| Arc::clone(ms)));
        for k in ks {
            if w.is_some() {
                edit(self.1.entry(k).or_default().entry(key).or_default(), w, p);
            } else if self.1.get_mut(&k).is_some_and(|m| {
                if m.get_mut(&key).is_some_and(|b| edit(b, None, p)) {
                    m.remove(&key);
                }
                m.is_empty()
            }) {
                self.1.remove(&k);
            }
        }
        self.0 = self.0.wrapping_add(1);
    }

    pub(super) fn update(&mut self, old: Option<&W>, new: Option<&W>) {
        for p in old.into_iter().chain(new).map(ptr) {
            if let Some((key, ms)) = self.2.remove(&p) {
                self.apply(key, &ms, None, p);
            }
        }
        let Some(w) = new else { return };
        let raw = registration_models(w).0;
        let mut ms: Vec<_> = raw
            .into_iter()
            .filter(|s| !s.is_empty())
            .map(Arc::from)
            .collect();
        if !ms.is_empty() {
            ms.sort_unstable();
            let (p, (scope, wires)) = (ptr(w), w.peer_scope());
            let (ms, key): (Ms, Key) = (Arc::from(ms), (*w.worker_type(), scope, wires & 7));
            self.apply(key, &ms, Some(w), p);
            self.2.insert(p, (key, ms));
        }
    }

    fn probe(
        &self,
        (ks, k, lc, cap): (&[Arc<str>], usize, Option<&[AtomicUsize; 16]>, usize),
        (role, gw, need, skip): (WorkerType, u64, u8, &[usize]),
        (rep, bud): (Rep<'_>, &mut usize),
        accept: &mut impl FnMut(&W) -> bool,
        (cs, ws, ms): &mut Out,
    ) -> bool {
        let Some(by_k) = self.1.get(ks) else {
            return false;
        };
        let mut bs = Vec::new();
        for (fi, s) in [None, Some(gw)].into_iter().enumerate() {
            for w in (need..8).filter(|&w| w & need == need) {
                let b = by_k
                    .get(&(role, s, w))
                    .filter(|b| rep.is_none() || b.0.len() > FAST);
                bs.extend(b.map(|b| ((fi * 8 + usize::from(w)) as u8, b)));
            }
        }
        let n_w = bs.iter().filter(|(_, b)| b.0.len() > FAST).count();
        let per = (cap / n_w.max(1)).max(1);
        for (bit, b) in bs {
            let (len, wide) = (b.0.len(), b.0.len() > FAST);
            let raw = match (wide, rep) {
                (false, _) => Some(0),
                (true, None) => Some(lc.map_or(&*b.2, |x| &x[usize::from(bit)]).load(Relaxed)),
                (true, Some((_, xs))) => xs.get(&(k, bit)).copied(),
            };
            if let Some(raw) = raw {
                let base = usize::from(wide) * (raw % len);
                let (start, n) = rep.map_or_else(
                    || (base, FAST.min(len)),
                    |_| ((base + FAST) % len, per.min(len - FAST)),
                );
                let (ci, mut s) = (wide.then_some(cs.len()), 0);
                while s < n && *bud > 0 {
                    let (at, w) = ((start + s) % len, &b.0[(start + s) % len]);
                    let p = ptr(w);
                    s += 1;
                    if !skip.contains(&p) {
                        *bud -= 1;
                        if !rep.is_some_and(|(r, _)| r.contains(&p)) && accept(w) {
                            ws.push(Arc::clone(w));
                            ms.push((k, ci, at));
                        }
                    }
                }
                if wide {
                    let a = lc.is_none().then(|| Arc::clone(&b.2));
                    cs.push((k, a, bit, raw, (start + s) % len));
                }
            }
        }
        n_w > 0
    }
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
        let mut guard = Some(self.peers.read());
        let (gen0, (role, _, need), models) = guard
            .as_ref()
            .and_then(|p| p.2.get(&ptr(cur)).map(|(k, m)| (p.0, *k, Arc::clone(m))))?;
        let twin = models.len() > MODEL_CAP;
        let extra = usize::from(models.len() > 1) * if twin { 1 } else { models.len() };
        let (spec, mut slots) = ((role, gw, need, skip), vec![(None, false); 1 + extra]);
        let (mut bases, mut rej, mut bud) = (FxHashMap::default(), FxHashSet::default(), BUDGET);
        for repair in [false, true] {
            let (mut out, mut upto) = (Out::default(), slots.len());
            {
                let p = guard.take().unwrap_or_else(|| self.peers.read());
                (p.0 == gen0).then_some(())?;
                let rem = slots[1..].iter().filter(|s| s.0.is_none()).count();
                let mc = (REPAIR * 2 / rem.max(1)).clamp(1, REPAIR);
                for (k, slot) in slots.iter_mut().enumerate().filter(|(_, s)| s.0.is_none()) {
                    let before = out.1.len();
                    let ks: &[Arc<str>] = match (k, twin) {
                        (0, _) => list_m.as_slice(),
                        (_, true) => &models,
                        _ => &models[k - 1..k],
                    };
                    let (lc, cap) = ((k == 0).then_some(lb), if k == 0 { REPAIR } else { mc });
                    let rep = (repair.then_some((&rej, &bases)), &mut bud);
                    let mut acc = |w: &W| accept(w, k == 0);
                    slot.1 = p.probe((ks, k, lc, cap), spec, rep, &mut acc, &mut out);
                    if k == 0 && repair {
                        let (len, k0, fb) = (list.len(), out.1.len(), FALLBACK);
                        let mut s = 0;
                        if len > fb {
                            s = lfb.fetch_add(fb, Relaxed) % len;
                        }
                        let fit = |k: Key| (k.1.is_none() || k.1 == Some(gw)) && k.2 & need == need;
                        for o in (0..fb.min(len)).map(|i| &list[(s + i) % len]) {
                            let q = ptr(o);
                            let dup = skip.contains(&q)
                                || rej.contains(&q)
                                || out.1[..k0].iter().any(|w| ptr(w) == q);
                            if bud > 0 && !dup && p.2.get(&q).is_some_and(|&(k, _)| fit(k)) {
                                bud -= 1;
                                if accept(o, false) {
                                    out.1.push(Arc::clone(o));
                                    out.2.push((0, None, 0));
                                }
                            }
                        }
                    } else if k > 0 && out.1.len() == before && (repair || !slot.1) {
                        upto = k + 1;
                        break;
                    }
                }
            }
            let (cs, ws, meta) = out;
            (!repair).then(|| bases.extend(cs.iter().map(|&(k, _, b, r, _)| ((k, b), r))));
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
            drop(p);
            if let Some(beside) = slots.iter().map(|s| s.0).collect::<Option<Vec<_>>>() {
                return Some(beside);
            }
            (repair || slots[1..upto].iter().all(|&(a, w)| a.is_some() || w)).then_some(())?;
        }
        None
    }
}
