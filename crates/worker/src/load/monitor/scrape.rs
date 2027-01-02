//! A table answers `None` for a body without the KV-usage gauge: `token_usage` would default to
//! `0.0` and make an engine of unknown pressure look idle.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, LazyLock},
};

use crate::worker::{LoadReportSource, NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse};

type LabelKey<'a> = Vec<(&'a str, &'a str)>;

pub(super) struct PromScrape<'a> {
    samples: HashMap<&'a str, (f64, usize)>,
}

fn parse_labels(head: &str, split_reason: bool) -> Option<(LabelKey<'_>, Option<&str>)> {
    #[cfg(test)]
    tests::note_label_parse();
    let Some((_, rest)) = head.split_once('{') else {
        return (!head.ends_with('}')).then_some((Vec::new(), None));
    };
    let mut rest = rest.strip_suffix('}')?.trim();
    let mut labels = Vec::new();
    let mut reason = None;
    while !rest.is_empty() {
        let (key, after_eq) = rest.split_once('=')?;
        let key = key.trim();
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        let after_quote = after_eq.trim_start().strip_prefix('"')?;
        let mut chars = after_quote.char_indices();
        let end = loop {
            match chars.next()? {
                (_, '\\') => {
                    chars.next()?;
                }
                (idx, '"') => break idx,
                _ => {}
            }
        };
        let value = &after_quote[..end];
        if split_reason && key == "reason" {
            reason = Some(value);
        } else if !value.is_empty() {
            labels.push((key, value));
        }
        rest = after_quote[end + 1..].trim_start();
        if !rest.is_empty() {
            rest = rest.strip_prefix(',')?.trim_start();
        }
    }
    labels.sort_unstable();
    Some((labels, reason))
}

impl<'a> PromScrape<'a> {
    fn each_sample(text: &'a str, mut visit: impl FnMut(&'a str, &'a str, f64)) {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            // Split at the end of the label block so spaces in quoted label values do not split
            // early; the first tail token is the value, not the timestamp.
            let (head, tail) = match line.rfind('}') {
                Some(close) => (&line[..=close], &line[close + 1..]),
                None => match line.split_once(char::is_whitespace) {
                    Some(split) => split,
                    None => continue,
                },
            };
            let Some(value) = tail.split_whitespace().next() else {
                continue;
            };
            let Ok(value) = value.parse::<f64>() else {
                continue;
            };
            // A non-finite value is no sample: kept, it would pass for a present gauge,
            // poison a sum or mean, and a NaN KV usage converts to zero (looks idle).
            if !value.is_finite() {
                continue;
            }
            let name = head.split('{').next().unwrap_or(head).trim();
            visit(name, head, value);
        }
    }

    pub(super) fn parse(text: &'a str) -> Self {
        let mut samples = HashMap::new();
        Self::each_sample(text, |k, _, v| {
            fold_sample(samples.entry(k).or_default(), v);
        });
        Self { samples }
    }

    /// Sum across label-set samples (0.0 if absent), for additive counts across DP ranks.
    pub(super) fn sum(&self, name: &str) -> f64 {
        self.samples.get(name).map_or(0.0, |&(sum, _)| sum)
    }

    /// Mean across all label-set samples for `name` (0.0 if absent). Right for
    /// ratios like KV-cache usage that must not be double-counted.
    pub(super) fn mean(&self, name: &str) -> f64 {
        self.samples
            .get(name)
            .map_or(0.0, |&(sum, count)| sum / count as f64)
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.samples.contains_key(name)
    }
}

static PREEMPTIONS_LABELS: LazyLock<[Arc<str>; 2]> =
    LazyLock::new(|| [Arc::from("num_preemptions_total"), Arc::from("preemptions")]);
type Row<'a> = (LabelKey<'a>, [((f64, usize), usize); 2]);
type BLists = [[Vec<usize>; 2]; 2];
type Two = [Option<usize>; 2];
type TC = (Two, (usize, usize), u8);
type Cell = (Vec<usize>, TC);
type Set = HashSet<usize>;
const TIERS: usize = 12;
const NO_AMBIG: u8 = TIERS as u8;
const MAX_CLASH: u8 = 64;
fn fold_sample(slot: &mut (f64, usize), v: f64) {
    (slot.0, slot.1) = (if slot.1 == 0 { v } else { slot.0 + v }, slot.1 + 1);
}
fn finite_mean((s, n): (f64, usize)) -> Option<f64> {
    (n > 0).then(|| s / n as f64).filter(|v| v.is_finite())
}
fn label<'a>(l: &[(&'a str, &'a str)], k: &str) -> Option<&'a str> {
    l.binary_search_by_key(&k, |&(x, _)| x).ok().map(|i| l[i].1)
}
fn cmodel<'a>(l: &[(&'a str, &'a str)]) -> Option<&'a str> {
    label(l, "model_name").or_else(|| label(l, "model"))
}
fn unpaired(r: &Row<'_>) -> Option<usize> {
    ((r.1[0].0 .1 > 0) != (r.1[1].0 .1 > 0)).then(|| usize::from(r.1[1].0 .1 > 0))
}
fn labels_clash(a: &[(&str, &str)], b: &[(&str, &str)]) -> bool {
    let kv = a.iter().any(|&(k, v)| label(b, k).is_some_and(|w| w != v));
    kv || matches!((cmodel(a), cmodel(b)), (Some(x), Some(y)) if x != y)
}
#[derive(Default)]
struct KvMatcher {
    buckets: Vec<(BLists, bool)>,
    cells: HashMap<(usize, u8), Cell>,
    tcur: HashMap<usize, TC>,
    watched_by: HashMap<usize, Vec<(u8, usize)>>,
    ambig: HashMap<usize, u8>,
    visits: usize,
}
impl KvMatcher {
    fn wb(&self, x: usize, t: u8) -> impl Iterator<Item = usize> + '_ {
        let it = self.watched_by.get(&x).into_iter().flatten();
        it.filter_map(move |&(w, z)| (w == t).then_some(z))
    }
    fn init(&mut self, t: u8, x: usize, ls: &mut [Vec<usize>; TIERS], r: &[Row<'_>]) {
        let ([w0, w1], cap) = self.scan(t, x, r, None);
        let _ = (w1.is_some() || cap).then(|| self.update_ambig(x));
        ls[t as usize].extend((w0.is_some() && w1.is_none() && !cap).then_some(x));
    }
    fn push<'a>(&mut self, t: u8, b: &BLists, r: &[Row<'a>]) {
        let ne = |v: &[usize], g: &[usize]| !v.is_empty() && !g.is_empty();
        let ps = [(0, 0), (0, 1), (1, 0)].map(|(f, o)| (&b[0][f], &b[1][o]));
        for (v, g) in ps.into_iter().filter(|(v, g)| ne(v, g)) {
            let mut kv: HashMap<&str, [(Option<&str>, usize); 2]> = HashMap::new();
            for (s, i) in v.iter().map(|&i| (0, i)).chain(g.iter().map(|&i| (1, i))) {
                for &(k, val) in &r[i].0 {
                    let e = &mut kv.entry(k).or_default()[s];
                    (e.0, e.1) = ((e.1 == 0 || e.0 == Some(val)).then_some(val), e.1 + 1);
                }
            }
            let cl = |(k, [(a, c), (b, d)]): (&'a str, [(Option<&'a str>, usize); 2])| {
                (c > 0 && d > 0 && (a.is_none() || a != b)).then_some((c * d, k))
            };
            let mut sh: Vec<_> = kv.into_iter().filter_map(cl).collect();
            let trunc = sh.len() > 5;
            sh.sort_unstable_by(|a, b| b.cmp(a));
            let mut gp: [HashMap<u8, Vec<usize>>; 2] = Default::default();
            for (s, i) in v.iter().map(|&i| (0, i)).chain(g.iter().map(|&i| (1, i))) {
                let m0 = u8::from(cmodel(&r[i].0).is_some()) << 5;
                let f = |m, (b, &(_, k))| m | (u8::from(label(&r[i].0, k).is_some()) << b);
                let mk = sh.iter().take(5).enumerate().fold(m0, f);
                gp[s].entry(mk).or_default().push(i);
            }
            let pairs = gp[0].iter().flat_map(|a| gp[1].iter().map(move |b| (a, b)));
            for ((&mv, vs), (&mg, gs)) in pairs {
                let (im, mut by): (_, HashMap<_, [Vec<usize>; 2]>) = (mv & mg, HashMap::new());
                for (s, i) in vs.iter().map(|&i| (0, i)).chain(gs.iter().map(|&i| (1, i))) {
                    let lb = |b: usize| sh.get(b).and_then(|x| label(&r[i].0, x.1));
                    let mut k = [0, 1, 2, 3, 4, 5].map(|b| (im >> b & 1 != 0).then(|| lb(b)));
                    k[5] = (im >> 5 & 1 != 0).then(|| cmodel(&r[i].0));
                    by.entry(k).or_default()[s].push(i);
                }
                for p in by.into_values().filter(|p| ne(&p[0], &p[1])) {
                    let (bi, l) = (self.buckets.len(), [p[0].len(), p[1].len()]);
                    let c = trunc && l[0] * l[1] > usize::from(MAX_CLASH) * (l[0] + l[1]);
                    let mut add = |&x| self.cells.entry((x, t)).or_default().0.push(bi);
                    p.iter().flatten().for_each(&mut add);
                    self.buckets.push(([p, l.map(|n| (0..n).collect())], c));
                }
            }
        }
    }
    fn scan(&mut self, t: u8, i: usize, r: &[Row<'_>], s: Option<&Set>) -> (Two, bool) {
        let Some(c) = self.cells.get(&(i, t)) else {
            return ([None, None], false);
        };
        let (cw, mut cur, mut cl) = s.and_then(|_| self.tcur.get(&i)).copied().unwrap_or(c.1);
        let (opp, blen) = (usize::from(r[i].1[0].0 .1 > 0), c.0.len());
        let ok = |j| unpaired(&r[j]).is_some() && !s.is_some_and(|x| x.contains(&j));
        let mut w = [cw[0].filter(|&j| ok(j)), cw[1].filter(|&j| ok(j))];
        w = if w[0].is_none() { [w[1], None] } else { w };
        while cl < MAX_CLASH && w[1].is_none() && cur.0 < blen {
            let ([bs, nx], cap) = &mut self.buckets[self.cells[&(i, t)].0[cur.0]];
            let (list, next, mut k, mut p) = (&bs[opp], &mut nx[opp], cur.1, cur.1);
            while k < list.len() && (next[k] != k || unpaired(&r[list[k]]).is_none()) {
                (k, self.visits) = (next[k].max(k + 1), self.visits + 1);
            }
            while p < k {
                (next[p], p) = (k, next[p].max(p + 1));
            }
            if let Some(&j) = list.get(k) {
                (cur.1, self.visits) = (k + 1, self.visits + 1);
                if ok(j) && Some(j) != w[0] && labels_clash(&r[i].0, &r[j].0) {
                    cl += u8::from(*cap);
                } else if ok(j) && Some(j) != w[0] {
                    w[usize::from(w[0].is_some())] = Some(j);
                    let wb = &mut self.watched_by;
                    let _ = s.is_none().then(|| wb.entry(j).or_default().push((t, i)));
                }
            } else {
                cur = (cur.0 + 1, 0);
            }
        }
        if s.is_some() {
            self.tcur.insert(i, (w, cur, cl));
        } else if let Some(c) = self.cells.get_mut(&(i, t)) {
            c.1 = (w, cur, cl);
        }
        (w, cl >= MAX_CLASH)
    }
    fn update_ambig(&mut self, i: usize) -> (u8, u8) {
        let b = |c: &Cell| c.1 .0[1].is_some() || c.1 .2 >= MAX_CLASH;
        let n = (0..NO_AMBIG).find(|&t| self.cells.get(&(i, t)).is_some_and(b));
        let n = n.unwrap_or(NO_AMBIG);
        (self.ambig.insert(i, n).unwrap_or(NO_AMBIG), n)
    }
    fn peel_tier(&mut self, t: u8, mut q: Vec<usize>, r: &[Row<'_>]) -> Vec<(usize, usize)> {
        self.tcur.clear();
        let amb = |m: &Self, x| m.ambig.get(&x).copied().unwrap_or(NO_AMBIG);
        let (mut tent, mut bad, mut exp) = (Set::new(), Set::new(), Set::new());
        let (mut tw, mut p): (HashMap<_, Vec<_>>, HashMap<_, _>) = Default::default();
        while let Some(u) = q.pop() {
            if tent.contains(&u) || bad.contains(&u) || unpaired(&r[u]).is_none() {
                continue;
            }
            match self.scan(t, u, r, Some(&tent)) {
                ([Some(a), Some(b)], false) => {
                    let _ = [a, b].map(|k| tw.entry(k).or_default().push(u));
                    let ws = exp.insert(u).then(|| self.wb(u, t)).into_iter().flatten();
                    q.extend([a, b].into_iter().chain(ws).filter(|z| !exp.contains(z)));
                }
                ([Some(v), None], false) => {
                    if amb(self, u) < t || amb(self, v) < t || self.cells[&(v, t)].1 .2 >= MAX_CLASH
                    {
                        bad.extend([u, v]);
                        continue;
                    }
                    let _ = (tent.extend([u, v]), p.insert(u, v), p.insert(v, u));
                    for e in [u, v] {
                        let ts = tw.remove(&e).into_iter().flatten();
                        q.extend(self.wb(e, t).chain(ts).filter(|z| !tent.contains(z)));
                    }
                }
                _ => _ = bad.insert(u),
            }
        }
        let mut more = !tent.is_empty();
        while more {
            self.tcur.clear();
            let mut bq = Vec::new();
            for &x in &tent {
                let ([w0, _], cap) = self.scan(t, x, r, Some(&tent));
                let (wb, k) = (&mut self.watched_by, (t + NO_AMBIG, x));
                w0.iter().for_each(|&w| wb.entry(w).or_default().push(k));
                bq.extend((cap || w0.is_some()).then_some(x));
            }
            more = !bq.is_empty();
            while let Some(x) = bq.pop() {
                if tent.remove(&x) {
                    bq.extend(p.get(&x).copied().into_iter().chain(self.wb(x, t)));
                }
            }
        }
        let keep = |&(u, _): &(usize, usize)| tent.contains(&u) && r[u].1[0].0 .1 > 0;
        p.into_iter().filter(keep).collect()
    }
}
fn pair_kv_rows(r: &mut [Row<'_>]) -> (usize, usize) {
    let (mut by_mask, mut meta): ([[Vec<usize>; 32]; 2], Vec<_>) = Default::default();
    for (i, row) in r.iter().enumerate() {
        let rk = ["dp_rank", "dp", "engine", "engine_id", "rank"].map(|k| label(&row.0, k));
        let mask = (0..5).fold(0usize, |m, b| m | (usize::from(rk[b].is_some()) << b));
        let s = unpaired(row).filter(|_| mask != 0);
        s.into_iter().for_each(|s| by_mask[s][mask].push(i));
        meta.push((rk, cmodel(&row.0), usize::from(mask != 0)));
    }
    let mut m = KvMatcher::default();
    for (pv, pg) in (1..32).flat_map(|pv| (1..32).map(move |pg| (pv, pg))) {
        let (im, v0, g0) = (pv & pg, &by_mask[0][pv], &by_mask[1][pg]);
        if im == 0 || v0.is_empty() || g0.is_empty() {
            continue;
        }
        let (base, mut by) = (10 - 2 * im.count_ones() as u8, HashMap::<_, BLists>::new());
        for (s, &i) in v0.iter().map(|x| (0, x)).chain(g0.iter().map(|x| (1, x))) {
            let (rk, md, _) = meta[i];
            let kr = [0, 1, 2, 3, 4].map(|b| (im >> b & 1 != 0).then_some(rk[b]).flatten());
            let mut a = |n| by.entry((base, kr, Some(n))).or_default()[s][0].push(i);
            md.into_iter().for_each(&mut a);
            by.entry((base + 1, kr, None)).or_default()[s][usize::from(md.is_some())].push(i);
        }
        by.into_iter().for_each(|((t, ..), b)| m.push(t, &b, r));
    }
    let (mut leaves, mut built) = (<[Vec<usize>; TIERS]>::default(), [false; TIERS]);
    let (ks, ls): (Vec<_>, _) = (m.cells.keys().copied().collect(), &mut leaves);
    ks.into_iter().for_each(|(x, t)| m.init(t, x, ls, r));
    'outer: loop {
        for t in 0..NO_AMBIG {
            if t >= NO_AMBIG - 2 && !std::mem::replace(&mut built[t as usize], true) {
                let mut by: HashMap<Option<&str>, BLists> = HashMap::new();
                let fb = (t == NO_AMBIG - 1).then_some(None);
                for (i, w) in r.iter().enumerate() {
                    if let (Some(s), Some(k)) = (unpaired(w), fb.or_else(|| meta[i].1.map(Some))) {
                        by.entry(k).or_default()[s][meta[i].2].push(i);
                    }
                }
                by.into_values().for_each(|b| m.push(t, &b, r));
                (0..r.len()).for_each(|x| m.init(t, x, &mut leaves, r));
            }
            let ps = m.peel_tier(t, std::mem::take(&mut leaves[t as usize]), r);
            if !ps.is_empty() {
                let (mut ws, mut touched, cl) = (Vec::new(), Set::new(), &mut m.cells);
                for (vi, gi) in ps {
                    (r[vi].1[1], r[gi].1[1]) = (r[gi].1[1], ((0.0, 0), 0));
                    for x in [vi, gi] {
                        let cs = (0..NO_AMBIG).filter_map(|k| Some((k, cl.remove(&(x, k))?.1 .0)));
                        cs.for_each(|(k, w)| leaves[k as usize].extend(w.into_iter().flatten()));
                        ws.extend(m.watched_by.remove(&x).into_iter().flatten());
                    }
                }
                for (t2, u) in ws.into_iter().filter(|&(_, u)| unpaired(&r[u]).is_some()) {
                    let _ = (t2 < NO_AMBIG).then(|| (m.scan(t2, u, r, None), touched.insert(u)));
                    leaves[(t2 % NO_AMBIG) as usize].push(u);
                }
                for u in touched {
                    let (o, n) = m.update_ambig(u);
                    let hi = if o < n { n + 1 } else { o }.min(NO_AMBIG);
                    (o..hi).for_each(|k| leaves[k as usize].push(u));
                }
                continue 'outer;
            }
        }
        break;
    }
    (m.cells.len(), m.visits)
}
pub(super) fn vllm(text: &str) -> Option<SchedulerLoadSnapshot> {
    let (mut agg, mut ctrs) = ([(0.0, 0usize); 3], BTreeMap::<_, [Option<f64>; 4]>::new());
    let (mut kv_rows, mut seq) = (HashMap::<_, [((f64, usize), usize); 2]>::new(), 0usize);
    let (mut wait, mut waiting) = (HashMap::<LabelKey<'_>, (f64, f64)>::new(), 0.0);
    PromScrape::each_sample(text, |name, head, v| {
        let kind = match name.strip_prefix("vllm:") {
            Some("num_requests_running") => return fold_sample(&mut agg[0], v),
            Some("num_requests_waiting") => 6,
            Some("num_requests_waiting_by_reason") if v > 0.0 => 7,
            Some("gpu_prefix_cache_hit_rate") => return fold_sample(&mut agg[1], v),
            Some("num_preemptions_total") if v >= 0.0 => return fold_sample(&mut agg[2], v + 0.0),
            Some("kv_cache_usage_perc") => 4,
            Some("gpu_cache_usage_perc") => 5,
            Some("prefix_cache_hits_total") if v >= 0.0 => 0,
            Some("prefix_cache_queries_total") if v >= 0.0 => 1,
            Some("gpu_prefix_cache_hits_total") if v >= 0.0 => 2,
            Some("gpu_prefix_cache_queries_total") if v >= 0.0 => 3,
            _ => return,
        };
        match (kind, parse_labels(head, kind >= 6)) {
            (6, Some((ls, _))) => wait.entry(ls).or_default().0 += v,
            (6, None) => waiting += v.max(0.0),
            (7, Some((ls, Some("deferred")))) => wait.entry(ls).or_default().1 += v,
            (4 | 5, Some((key, _))) => {
                let s = &mut kv_rows.entry(key).or_default()[kind - 4];
                (s.1, seq) = (if s.0 .1 == 0 { seq } else { s.1 }, seq + 1);
                fold_sample(&mut s.0, v);
            }
            (0..=3, Some((key, _))) => *ctrs.entry(key).or_default()[kind].get_or_insert(0.0) += v,
            _ => {}
        }
    });
    let mut rows: Vec<Row<'_>> = kv_rows.into_iter().collect();
    let ok_s = |s: ((f64, usize), usize)| finite_mean(s.0).is_some_and(|u| u >= 0.0);
    if rows.iter().any(|r| r.1.into_iter().any(ok_s)) {
        let ss = rows.iter_mut().flat_map(|r| &mut r.1);
        ss.for_each(|s| *s = if ok_s(*s) { *s } else { ((0.0, 0), 0) });
    }
    pair_kv_rows(&mut rows);
    let (mut out, mut all_v1, mut acc) = ([Vec::new(), Vec::new()], true, (0.0, 0));
    let ok = |&(_, u): &(usize, f64)| (0.0..=1.0).contains(&u);
    for (_, [v, g]) in rows {
        let [kv, lg] = [v, g].map(|x| finite_mean(x.0).map(|u| (x.1, u)));
        let (v1, l1) = (kv.filter(ok), lg.filter(ok));
        let (v2, l2) = (kv.filter(|e| e.1 > 1.0), lg.filter(|e| e.1 > 1.0));
        let e = v1.or(l1).or(v2).or(l2);
        all_v1 &= e.is_none() || v1.is_some();
        out[usize::from(e.is_none())].extend(e.or(kv).or(lg));
    }
    let has_v = !out[0].is_empty();
    let ch = &mut out[usize::from(!has_v)];
    ch.sort_unstable_by_key(|&(p, _)| p);
    ch.iter().for_each(|&(_, u)| fold_sample(&mut acc, u));
    let token_usage = finite_mean(acc)?;
    let ratio = |h: usize, q: usize| {
        let ps = ctrs.values().filter_map(|r| r[h].zip(r[q]));
        let (hs, qs, n) = ps.fold((0.0, 0.0, 0), |(a, b, n), (x, y)| (a + x, b + y, n + 1));
        let v = (hs > 0.0 && qs > 0.0).then(|| (hs / qs).min(1.0));
        (n > 0 && hs.is_finite() && qs.is_finite()).then(|| v.unwrap_or(0.0))
    };
    wait.values().for_each(|x| waiting += (x.0 - x.1).max(0.0));
    // Cumulative since start (V0 parity; stateless); gRPC uses a 64-sample window.
    let hit = finite_mean(agg[1]).or_else(|| ratio(0, 1));
    let pv = (agg[2].1 > 0 && agg[2].0.is_finite()).then(|| NamedValue {
        name: PREEMPTIONS_LABELS[0].clone(),
        unit: PREEMPTIONS_LABELS[1].clone(),
        value: agg[2].0,
        age_ms: None,
    });
    Some(SchedulerLoadSnapshot {
        num_running_reqs: agg[0].0 as i32,
        num_waiting_reqs: waiting as i32,
        token_usage,
        active_token_usage: (has_v && all_v1).then_some(token_usage),
        cache_hit_rate: hit.or_else(|| ratio(2, 3)).unwrap_or(0.0),
        values: pv.into_iter().collect(),
        ..Default::default()
    })
}

pub(super) fn sglang(text: &str) -> Option<SchedulerLoadSnapshot> {
    let m = PromScrape::parse(text);
    let prefix = ["sglang:", "sglang_"]
        .into_iter()
        .find(|p| m.has(&format!("{p}token_usage")))?;
    Some(SchedulerLoadSnapshot {
        num_running_reqs: m.sum(&format!("{prefix}num_running_reqs")) as i32,
        num_waiting_reqs: m.sum(&format!("{prefix}num_queue_reqs")) as i32,
        token_usage: m.mean(&format!("{prefix}token_usage")),
        gen_throughput: m.mean(&format!("{prefix}gen_throughput")),
        cache_hit_rate: m.mean(&format!("{prefix}cache_hit_rate")),
        utilization: m.mean(&format!("{prefix}utilization")),
        ..Default::default()
    })
}

/// `/metrics` already aggregates the DP ranks; without absolute token counts
/// `has_absolute_token_data` is false, which keeps it out of a rank cache.
pub(super) fn single_rank(snapshot: SchedulerLoadSnapshot) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Scrape,
        loads: vec![snapshot],
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static LABEL_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    pub(super) fn note_label_parse() {
        LABEL_PARSES.with(|c| c.set(c.get() + 1));
    }

    const KV_USAGE_GAUGES: &str = r#"
# HELP vllm:num_requests_running Number of requests currently running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="llama"} 3.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="llama"} 5.0
# HELP vllm:gpu_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model_name="llama"} 0.75
vllm:generation_tokens_total{model_name="llama"} 123456.0
"#;

    const TOKEN_USAGE_GAUGES: &str = r#"
sglang:num_running_reqs{model="llama"} 2.0
sglang:num_queue_reqs{model="llama"} 4.0
sglang:token_usage{model="llama"} 0.42
sglang:utilization{model="llama"} 0.9
"#;

    #[test]
    fn parses_gauges_ignoring_comments_and_labels() {
        let m = PromScrape::parse(KV_USAGE_GAUGES);
        assert!(m.has("vllm:num_requests_running"));
        assert_eq!(m.sum("vllm:num_requests_running"), 3.0);
        assert_eq!(m.sum("vllm:num_requests_waiting"), 5.0);
        assert_eq!(m.mean("vllm:gpu_cache_usage_perc"), 0.75);
        assert!(!m.has("vllm:does_not_exist"));
        assert_eq!(m.sum("vllm:does_not_exist"), 0.0);
        assert_eq!(m.mean("vllm:does_not_exist"), 0.0);
    }

    #[test]
    fn sum_adds_ranks_mean_averages_ratios() {
        let text = "g{dp=\"0\"} 10\ng{dp=\"1\"} 30\nr{dp=\"0\"} 0.2\nr{dp=\"1\"} 0.8\n";
        let m = PromScrape::parse(text);
        assert_eq!(m.sum("g"), 40.0); // counts add
        assert_eq!(m.mean("r"), 0.5); // ratios average
    }

    #[test]
    fn parse_ignores_trailing_timestamp_and_label_spaces() {
        let text = "vllm:gpu_cache_usage_perc{model_name=\"my model\"} 0.75 1719849600000\n";
        let m = PromScrape::parse(text);
        assert_eq!(m.mean("vllm:gpu_cache_usage_perc"), 0.75);
    }

    #[test]
    fn the_kv_usage_table_maps_the_gauges_onto_a_one_rank_report() {
        let snap = vllm(KV_USAGE_GAUGES).expect("the KV-usage gauge is present");
        let resp = single_rank(snap);
        assert_eq!(resp.dp_rank_count, 1);
        assert_eq!(resp.effective_token_usage(), 0.75);
        assert_eq!(resp.loads[0].num_running_reqs, 3);
        assert_eq!(resp.loads[0].num_waiting_reqs, 5);
    }

    #[test]
    fn the_kv_usage_gauge_is_accepted_under_its_newer_name() {
        let v1 = "vllm:kv_cache_usage_perc{model_name=\"llama\"} 0.6\n";
        let snap = vllm(v1).expect("the v1 gauge name is accepted");
        assert_eq!(snap.token_usage, 0.6);
    }

    #[test]
    fn the_token_usage_table_maps_the_gauges_onto_the_snapshot() {
        let snap = sglang(TOKEN_USAGE_GAUGES).expect("the KV-usage gauge is present");
        assert_eq!(snap.token_usage, 0.42);
        assert_eq!(snap.num_running_reqs, 2);
        assert_eq!(snap.num_waiting_reqs, 4);
        assert_eq!(snap.utilization, 0.9);
    }

    #[test]
    fn the_token_usage_prefix_is_accepted_in_its_newer_spelling() {
        let v054 = "sglang_token_usage{model=\"llama\"} 0.5\n\
                    sglang_num_running_reqs{model=\"llama\"} 7\n\
                    sglang_num_queue_reqs{model=\"llama\"} 1\n";
        let snap = sglang(v054).expect("the underscore prefix is accepted");
        assert_eq!(snap.token_usage, 0.5);
        assert_eq!(snap.num_running_reqs, 7);
        assert_eq!(snap.num_waiting_reqs, 1);
    }

    #[test]
    fn a_body_without_the_kv_usage_gauge_reads_unavailable() {
        let running_only = "vllm:num_requests_running{model_name=\"llama\"} 3.0\n";
        assert!(vllm(running_only).is_none());
        assert!(sglang("sglang:num_running_reqs 2\n").is_none());
        assert!(vllm("").is_none());
    }

    #[test]
    fn a_value_that_is_not_a_finite_number_is_no_sample() {
        let m = PromScrape::parse("g 1\ng NaN\ng +Inf\ng -Inf\nr NaN\n");
        assert_eq!(m.sum("g"), 1.0);
        assert_eq!(m.mean("g"), 1.0);
        assert!(!m.has("r"));
    }

    #[test]
    fn a_name_is_kept_as_a_slice_of_the_scraped_text() {
        let text = "depth{rank=\"0\"} 1\ndepth{rank=\"1\"} 2\n  idle 0.5\n";
        let m = PromScrape::parse(text);
        assert_eq!(m.samples.len(), 2);
        let answer = text.as_bytes().as_ptr_range();
        for name in m.samples.keys() {
            assert!(
                answer.contains(&name.as_ptr()),
                "the name {name} is a copy, not a slice of the answer"
            );
        }
        assert_eq!(m.sum("depth"), 3.0);
        assert_eq!(m.mean("idle"), 0.5);
    }

    #[test]
    fn a_kv_usage_gauge_that_is_not_a_number_reads_unavailable() {
        let first = "vllm:num_requests_running{model_name=\"llama\"} 3.0\n\
                     vllm:kv_cache_usage_perc{model_name=\"llama\"} NaN\n";
        assert!(vllm(first).is_none());
        let second = "sglang:num_running_reqs 2\nsglang:token_usage NaN\n";
        assert!(sglang(second).is_none());
    }

    #[test]
    fn scraped_metrics_snapshots_mark_rank_coverage_unverified() {
        let body = "vllm:num_requests_running 2.0\nvllm:kv_cache_usage_perc 0.4\n";
        let resp = single_rank(vllm(body).expect("valid vllm metrics"));
        assert!(resp.dp_rank_count_unverified);
        assert_eq!(resp.source, LoadReportSource::Scrape);
        assert_eq!(resp.verified_dp_rank_count(), None);
    }

    #[test]
    fn vllm_v1_scrapes_active_kv_cache_hit_ratio_and_preemptions() {
        use crate::worker::NamedValue;

        let body = "\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 4.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 2.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 0.45
# HELP vllm:prefix_cache_queries Number of prefix cache queries, in terms of number of queried tokens.
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 4096.0
vllm:prefix_cache_queries_created{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 1.7198496e+09
# HELP vllm:prefix_cache_hits Number of prefix cache hits, in terms of number of cached tokens.
# TYPE vllm:prefix_cache_hits counter
vllm:prefix_cache_hits_total{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 3072.0
vllm:prefix_cache_hits_created{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 1.7198496e+09
# HELP vllm:num_preemptions Cumulative number of preemption from the engine.
# TYPE vllm:num_preemptions counter
vllm:num_preemptions_total{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 3.0
vllm:num_preemptions_created{engine=\"0\",model_name=\"Qwen/Qwen3.5-35B-A3B-FP8\"} 1.7198496e+09
vllm:time_to_first_token_seconds_bucket{engine=\"0\",le=\"0.1\"} 12.0
python_gc_collections_total{generation=\"0\"} 88.0
";
        let mut snap = vllm(body).expect("v1 metrics present");
        assert_eq!(snap.num_running_reqs, 4);
        assert_eq!(snap.num_waiting_reqs, 2);
        assert_eq!(snap.token_usage, 0.45);
        assert_eq!(snap.active_token_usage, Some(0.45));
        assert_eq!(snap.cache_hit_rate, 0.75);
        assert_eq!(
            snap.values,
            [NamedValue {
                name: "num_preemptions_total".into(),
                unit: "preemptions".into(),
                value: 3.0,
                age_ms: None,
            }]
        );
        assert_eq!(snap.bound_values(), 0);

        let idle = vllm("vllm:num_requests_running 0\nvllm:kv_cache_usage_perc 0.0\n")
            .expect("idle v1 metrics");
        assert_eq!(idle.token_usage, 0.0);
        assert_eq!(idle.active_token_usage, Some(0.0));
        assert!(idle.values.is_empty());

        let transfer = vllm("vllm:num_requests_running 0\nvllm:kv_cache_usage_perc 0.25\n")
            .expect("mid-transfer v1 metrics");
        assert_eq!(transfer.active_token_usage, Some(0.25));
        assert_eq!(single_rank(transfer).effective_kv_pressure(), 0.25);
    }

    #[test]
    fn vllm_v1_multi_rank_weights_cache_hit_ratio_and_sums_preemptions() {
        let two_rank = "\
vllm:num_requests_running{dp_rank=\"0\"} 2.0
vllm:num_requests_running{dp_rank=\"1\"} 5.0
vllm:num_requests_waiting{dp_rank=\"0\"} 1.0
vllm:num_requests_waiting{dp_rank=\"1\"} 3.0
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.2
vllm:kv_cache_usage_perc{dp_rank=\"1\"} 0.8
vllm:prefix_cache_hits_total{dp_rank=\"0\"} 900.0
vllm:prefix_cache_hits_total{dp_rank=\"1\"} 100.0
vllm:prefix_cache_queries_total{dp_rank=\"0\"} 1000.0
vllm:prefix_cache_queries_total{dp_rank=\"1\"} 1000.0
vllm:num_preemptions_total{dp_rank=\"0\"} 1.0
vllm:num_preemptions_total{dp_rank=\"1\"} 4.0
";
        let snap = vllm(two_rank).expect("multi-rank v1 metrics");
        assert_eq!(snap.num_running_reqs, 7);
        assert_eq!(snap.num_waiting_reqs, 4);
        assert_eq!(snap.token_usage, 0.5);
        assert_eq!(snap.active_token_usage, Some(0.5));
        assert_eq!(snap.cache_hit_rate, 0.5);
        assert_eq!(snap.values.len(), 1);
        assert_eq!(snap.values[0].value, 5.0);

        let weighted = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.3
vllm:kv_cache_usage_perc{dp_rank=\"1\"} 0.1
vllm:prefix_cache_hits_total{dp_rank=\"0\"} 900.0
vllm:prefix_cache_hits_total{dp_rank=\"1\"} 0.0
vllm:prefix_cache_queries_total{dp_rank=\"0\"} 1000.0
vllm:prefix_cache_queries_total{dp_rank=\"1\"} 0.0
";
        let weighted_snap = vllm(weighted).expect("weighted v1 metrics");
        assert_eq!(weighted_snap.cache_hit_rate, 0.9);
    }

    #[test]
    fn vllm_v1_handles_missing_partial_zero_and_out_of_range_fields() {
        let cold = "\
vllm:kv_cache_usage_perc 0.1
vllm:prefix_cache_hits_total 0.0
vllm:prefix_cache_queries_total 0.0
vllm:num_preemptions_total 0.0
";
        let cold_snap = vllm(cold).expect("cold v1 metrics");
        assert_eq!(cold_snap.cache_hit_rate.to_bits(), 0.0_f64.to_bits());
        assert_eq!(cold_snap.values.len(), 1);
        assert_eq!(cold_snap.values[0].value, 0.0);

        let hits_only = "vllm:kv_cache_usage_perc 0.2\nvllm:prefix_cache_hits_total 500\n";
        assert_eq!(vllm(hits_only).expect("hits only").cache_hit_rate, 0.0);

        let queries_only = "vllm:kv_cache_usage_perc 0.2\nvllm:prefix_cache_queries_total 500\n";
        assert_eq!(
            vllm(queries_only).expect("queries only").cache_hit_rate,
            0.0
        );

        let clamped = "\
vllm:kv_cache_usage_perc 0.2
vllm:prefix_cache_hits_total 1200
vllm:prefix_cache_queries_total 1000
";
        assert_eq!(
            vllm(clamped).expect("over-counted hits").cache_hit_rate,
            1.0
        );

        for invalid in [
            "vllm:kv_cache_usage_perc 0.2\nvllm:prefix_cache_hits_total -10\nvllm:prefix_cache_queries_total 100\nvllm:num_preemptions_total -1\n",
            "vllm:kv_cache_usage_perc 0.2\nvllm:prefix_cache_hits_total 50\nvllm:prefix_cache_queries_total -100\nvllm:num_preemptions_total NaN\n",
            "vllm:kv_cache_usage_perc 0.2\nvllm:prefix_cache_hits_total NaN\nvllm:prefix_cache_queries_total 100\nvllm:num_preemptions_total +Inf\n",
        ] {
            let snap = vllm(invalid).expect("valid kv gauge with bad counters");
            assert_eq!(snap.cache_hit_rate, 0.0);
            assert!(snap.values.is_empty());
        }

        for out_of_range in [-0.1, 1.5] {
            let body = format!("vllm:kv_cache_usage_perc {out_of_range}\n");
            let snap = vllm(&body).expect("out-of-range finite kv gauge");
            assert_eq!(snap.token_usage, out_of_range);
            assert_eq!(snap.active_token_usage, None);
        }

        let overflow = format!(
            "vllm:kv_cache_usage_perc{{dp=\"0\"}} {max}\nvllm:kv_cache_usage_perc{{dp=\"1\"}} {max}\n",
            max = f64::MAX
        );
        assert!(vllm(&overflow).is_none());

        let no_kv = "\
vllm:num_requests_running 3
vllm:prefix_cache_hits_total 100
vllm:prefix_cache_queries_total 200
vllm:num_preemptions_total 1
";
        assert!(vllm(no_kv).is_none());
    }

    #[test]
    fn vllm_v0_preserves_legacy_gauge_behavior_and_fallback_precedence() {
        let v0 = "\
vllm:num_requests_running{model_name=\"llama\"} 3.0
vllm:num_requests_waiting{model_name=\"llama\"} 5.0
vllm:gpu_cache_usage_perc{model_name=\"llama\"} 0.75
vllm:gpu_prefix_cache_hit_rate{model_name=\"llama\"} 0.65
";
        let v0_snap = vllm(v0).expect("v0 metrics");
        assert_eq!(v0_snap.num_running_reqs, 3);
        assert_eq!(v0_snap.num_waiting_reqs, 5);
        assert_eq!(v0_snap.token_usage, 0.75);
        assert_eq!(v0_snap.active_token_usage, None);
        assert_eq!(v0_snap.cache_hit_rate, 0.65);
        assert!(v0_snap.values.is_empty());

        let v0_with_preemptions =
            format!("{v0}vllm:num_preemptions_total{{model_name=\"llama\"}} 2.0\n");
        let snap = vllm(&v0_with_preemptions).expect("v0 with preemptions");
        assert_eq!(snap.active_token_usage, None);
        assert_eq!(snap.cache_hit_rate, 0.65);
        assert_eq!(snap.values.len(), 1);
        assert_eq!(snap.values[0].value, 2.0);

        let dual = "\
vllm:gpu_cache_usage_perc 0.7
vllm:kv_cache_usage_perc 0.4
vllm:gpu_prefix_cache_hit_rate 0.4
vllm:prefix_cache_hits_total 900
vllm:prefix_cache_queries_total 1000
";
        let dual_snap = vllm(dual).expect("dual metrics");
        assert_eq!(dual_snap.token_usage, 0.4);
        assert_eq!(dual_snap.active_token_usage, Some(0.4));
        assert_eq!(dual_snap.cache_hit_rate, 0.4);

        let nan_fallback = "\
vllm:gpu_cache_usage_perc 0.7
vllm:kv_cache_usage_perc NaN
vllm:gpu_prefix_cache_hit_rate NaN
vllm:prefix_cache_hits_total 900
vllm:prefix_cache_queries_total 1000
";
        let fb_snap = vllm(nan_fallback).expect("fallback metrics");
        assert_eq!(fb_snap.token_usage, 0.7);
        assert_eq!(fb_snap.active_token_usage, None);
        assert_eq!(fb_snap.cache_hit_rate, 0.9);
    }

    #[test]
    fn vllm_v1_0_9_1_reads_its_gpu_prefix_cache_counters() {
        let body = "\
vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 4.0
vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 1.0
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.5
vllm:gpu_prefix_cache_queries_total{engine=\"0\",model_name=\"m\"} 4096.0
vllm:gpu_prefix_cache_queries_created{engine=\"0\",model_name=\"m\"} 1.7198496e+09
vllm:gpu_prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} 3072.0
vllm:gpu_prefix_cache_hits_created{engine=\"0\",model_name=\"m\"} 1.7198496e+09
vllm:num_preemptions_total{engine=\"0\",model_name=\"m\"} 2.0
";
        let snap = vllm(body).expect("v0.9.1 metrics");
        assert_eq!(snap.num_running_reqs, 4);
        assert_eq!(snap.token_usage, 0.5);
        assert_eq!(snap.cache_hit_rate, 0.75);
        assert_eq!(snap.values.len(), 1);
        assert_eq!(snap.values[0].value, 2.0);
    }

    #[test]
    fn vllm_v1_0_9_2_to_0_10_reads_one_prefix_cache_counter_pair() {
        let both = "\
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.5
vllm:gpu_prefix_cache_queries_total{engine=\"0\",model_name=\"m\"} 4096.0
vllm:gpu_prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} 3072.0
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.5
vllm:prefix_cache_queries_total{engine=\"0\",model_name=\"m\"} 4096.0
vllm:prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} 3072.0
";
        assert_eq!(vllm(both).expect("both pairs").cache_hit_rate, 0.75);

        let differing = "\
vllm:kv_cache_usage_perc 0.5
vllm:gpu_prefix_cache_queries_total 1000.0
vllm:gpu_prefix_cache_hits_total 100.0
vllm:prefix_cache_queries_total 1000.0
vllm:prefix_cache_hits_total 900.0
";
        assert_eq!(
            vllm(differing).expect("differing pairs").cache_hit_rate,
            0.9,
            "the newer pair, not both pairs summed (0.5) or the older pair (0.1)"
        );

        let newer_incomplete = "\
vllm:kv_cache_usage_perc 0.5
vllm:gpu_prefix_cache_queries_total 400.0
vllm:gpu_prefix_cache_hits_total 300.0
vllm:prefix_cache_hits_total 900.0
";
        assert_eq!(
            vllm(newer_incomplete)
                .expect("one newer counter")
                .cache_hit_rate,
            0.75,
            "a newer pair without its queries leaves the older pair to stand"
        );
    }

    #[test]
    fn vllm_counter_and_gauge_parsing_handles_formats_and_shares_static_value_labels() {
        use std::sync::Arc;

        let formatted = concat!(
            "# HELP vllm:kv_cache_usage_perc usage\r\n",
            "  vllm:kv_cache_usage_perc{} 0.5 1719849600000\r\n",
            "vllm:prefix_cache_hits_total{model_name=\"my model\",engine=\"0\"} 1.5e+04 1719849600000\r\n",
            "vllm:prefix_cache_queries_total{model_name=\"my model\",engine=\"0\"} 2.0e+04 1719849600000\r\n",
            "vllm:num_preemptions_total{model_name=\"my model\"} 1e2 1719849600000\r\n",
            "# EOF\r\n",
        );
        let first = vllm(formatted).expect("formatted v1 metrics");
        let second = vllm("vllm:kv_cache_usage_perc 0.0\nvllm:num_preemptions_total 0\n")
            .expect("idle v1 metrics");

        assert_eq!(first.token_usage, 0.5);
        assert_eq!(first.active_token_usage, Some(0.5));
        assert_eq!(first.cache_hit_rate, 0.75);
        assert_eq!(first.values.len(), 1);
        assert_eq!(first.values[0].value, 100.0);

        assert_eq!(second.active_token_usage, Some(0.0));
        assert_eq!(second.values.len(), 1);
        assert_eq!(second.values[0].value, 0.0);
        assert!(Arc::ptr_eq(&first.values[0].name, &second.values[0].name));
        assert!(Arc::ptr_eq(&first.values[0].unit, &second.values[0].unit));
    }

    #[test]
    fn vllm_out_of_range_v1_kv_gauge_falls_back_to_valid_legacy_gauge() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let neg_v1 = "\
vllm:kv_cache_usage_perc{engine=\"0\"} -0.1
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.95
";
        let neg_snap = vllm(neg_v1).expect("valid legacy gauge");
        assert_eq!(neg_snap.token_usage, 0.95);
        assert_eq!(neg_snap.active_token_usage, None);
        let resp = single_rank(neg_snap);
        assert_eq!(resp.effective_kv_pressure(), 0.95);
        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        assert!(thresholds.is_overloaded(&resp));

        let high_v1 = "\
vllm:kv_cache_usage_perc{engine=\"0\"} 1.5
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.95
";
        let high_snap = vllm(high_v1).expect("valid legacy over >1 v1");
        assert_eq!(high_snap.token_usage, 0.95);
        assert_eq!(high_snap.active_token_usage, None);

        let valid_v1 = "\
vllm:kv_cache_usage_perc{engine=\"0\"} 0.4
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.95
";
        let valid_snap = vllm(valid_v1).expect("valid v1 preferred");
        assert_eq!(valid_snap.token_usage, 0.4);
        assert_eq!(valid_snap.active_token_usage, Some(0.4));

        let both_bad = "\
vllm:kv_cache_usage_perc{engine=\"0\"} 1.5
vllm:gpu_cache_usage_perc{engine=\"0\"} -0.1
";
        let bad_snap = vllm(both_bad).expect("finite out-of-range fallback");
        assert_eq!(bad_snap.token_usage, 1.5);
        assert_eq!(bad_snap.active_token_usage, None);
    }

    #[test]
    fn vllm_mixed_rank_kv_fallback_selects_valid_gauge_per_rank_before_averaging() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let mixed = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 1.5
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.95
vllm:kv_cache_usage_perc{dp_rank=\"1\"} 0.95
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} -0.1
";
        let mixed_snap = vllm(mixed).expect("mixed rank valid gauges");
        assert_eq!(mixed_snap.token_usage, 0.95);
        assert_eq!(mixed_snap.active_token_usage, None);
        let resp = single_rank(mixed_snap);
        assert_eq!(resp.effective_kv_pressure(), 0.95);
        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        assert!(thresholds.is_overloaded(&resp));

        let one_valid_rank = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.95
vllm:kv_cache_usage_perc{dp_rank=\"1\"} -0.1
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} -0.2
";
        let one_valid = vllm(one_valid_rank).expect("valid rank ignores invalid sibling");
        assert_eq!(one_valid.token_usage, 0.95);
        assert_eq!(one_valid.active_token_usage, Some(0.95));

        let empty_label_kv = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"\"} 0.4
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.95
";
        let normalized = vllm(empty_label_kv).expect("empty label value pairs kv gauges");
        assert_eq!(normalized.token_usage, 0.4);
        assert_eq!(normalized.active_token_usage, Some(0.4));

        let high_sibling = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.3
vllm:kv_cache_usage_perc{dp_rank=\"1\"} 1.5
";
        let high_snap = vllm(high_sibling).expect("high sibling keeps overload pressure");
        assert_eq!(high_snap.token_usage, 0.9);
        assert_eq!(high_snap.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(high_snap)));
    }

    #[test]
    fn vllm_kv_gauges_pair_by_unambiguous_rank_identity() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };

        let extra_model_label = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.95
vllm:gpu_cache_usage_perc{dp_rank=\"0\",model_name=\"m\"} 0.05
";
        let snap = vllm(extra_model_label).expect("same dp_rank pairs across extra model_name");
        assert_eq!(snap.token_usage, 0.95);
        assert_eq!(snap.active_token_usage, Some(0.95));
        assert!(thresholds.is_overloaded(&single_rank(snap)));

        let unlabeled_vs_model = "\
vllm:kv_cache_usage_perc 0.95
vllm:gpu_cache_usage_perc{model_name=\"m\"} 0.05
";
        let single_model = vllm(unlabeled_vs_model).expect("single-model gauges pair");
        assert_eq!(single_model.token_usage, 0.95);
        assert_eq!(single_model.active_token_usage, Some(0.95));

        let conflicting_models = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\",model_name=\"a\"} 0.9
vllm:gpu_cache_usage_perc{dp_rank=\"0\",model_name=\"b\"} 0.1
";
        let multi = vllm(conflicting_models).expect("distinct models stay separate");
        assert_eq!(multi.token_usage, 0.5);
        assert_eq!(multi.active_token_usage, None);

        let counters_stay_exact = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.5
vllm:prefix_cache_hits_total{dp_rank=\"0\"} 90
vllm:prefix_cache_queries_total{dp_rank=\"0\",model_name=\"m\"} 100
";
        assert_eq!(
            vllm(counters_stay_exact)
                .expect("counters still require exact label set")
                .cache_hit_rate,
            0.0
        );

        let multi_model_extra_engine = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\",model_name=\"a\"} 0.75
vllm:kv_cache_usage_perc{dp_rank=\"0\",model_name=\"b\"} 0.75
vllm:kv_cache_usage_perc{dp_rank=\"1\",model_name=\"a\"} 0.9375
vllm:gpu_cache_usage_perc{dp_rank=\"0\",model_name=\"a\",engine=\"0\"} 0.75
vllm:gpu_cache_usage_perc{dp_rank=\"0\",model_name=\"b\",engine=\"0\"} 0.75
vllm:gpu_cache_usage_perc{dp_rank=\"1\",model_name=\"a\",engine=\"1\"} 0.9375
";
        let multi_model = vllm(multi_model_extra_engine).expect("multi-model pairs unambiguously");
        assert_eq!(multi_model.token_usage, 0.8125);
        assert_eq!(multi_model.active_token_usage, Some(0.8125));
        assert!(thresholds.is_overloaded(&single_rank(multi_model)));
    }

    #[test]
    fn vllm_out_of_range_v1_pairs_on_shared_engine_rank_label() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 1.5
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.3
";
        let snap = vllm(body).expect("shared engine pairs high v1 with valid legacy");
        assert_eq!(snap.token_usage, 0.3);
        assert_eq!(snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(snap)));

        let disjoint_ranks = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.9
vllm:gpu_cache_usage_perc{engine=\"1\"} 0.1
";
        let sep = vllm(disjoint_ranks).expect("disjoint rank keys stay separate");
        assert_eq!(sep.token_usage, 0.5);
        assert_eq!(sep.active_token_usage, None);
    }

    #[test]
    fn vllm_one_sided_rankless_single_engine_fallback_avoids_false_overload() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\"} 1.5
vllm:gpu_cache_usage_perc 0.3
";
        let snap = vllm(body).expect("unlabeled legacy pairs with lone ranked v1");
        assert_eq!(snap.token_usage, 0.3);
        assert_eq!(snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(snap)));
    }

    #[test]
    fn vllm_one_sided_rankless_same_model_fallback_pairs_unique_rows() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let single_model = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 1.5
vllm:gpu_cache_usage_perc{model_name=\"m\"} 0.3
";
        let snap = vllm(single_model).expect("same-model fallback pairs rankless legacy");
        assert_eq!(snap.token_usage, 0.3);
        assert_eq!(snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(snap)));

        let multi_model = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"a\"} 1.5
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"b\"} 0.75
vllm:gpu_cache_usage_perc{model_name=\"a\"} 0.3
vllm:gpu_cache_usage_perc{model=\"b\"} 0.75
";
        let multi = vllm(multi_model).expect("multi-model same-model fallback pairs each model");
        assert_eq!(multi.token_usage, 0.525);
        assert_eq!(multi.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(multi)));

        let disjoint_same_model = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\",model_name=\"m\"} 0.9
vllm:gpu_cache_usage_perc{engine=\"1\",model_name=\"m\"} 0.1
";
        let sep = vllm(disjoint_same_model).expect("disjoint ranked same-model rows stay separate");
        assert_eq!(sep.token_usage, 0.5);
        assert_eq!(sep.active_token_usage, None);
    }

    #[test]
    fn vllm_composite_rank_match_beats_ambiguous_shared_engine() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"1\"} 0.875
";
        let snap = vllm(body).expect("composite (engine, dp_rank) pairs unambiguously");
        assert_eq!(snap.token_usage, 0.8125);
        assert_eq!(snap.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(snap)));

        let coarse_sibling = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\"} -0.1
";
        let exact = vllm(coarse_sibling).expect("composite rank pair beats coarser engine row");
        assert_eq!(exact.token_usage, 0.875);
        assert_eq!(exact.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(exact)));
    }

    #[test]
    fn vllm_canonical_model_alias_conflicts_reject_cross_model_pairing() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let ranked = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"a\"} 0.75
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"b\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",model=\"a\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",model=\"c\"} 1.0
";
        let ranked_snap = vllm(ranked).expect("conflicting model/model_name stays separate");
        assert_eq!(ranked_snap.token_usage, (0.75 + 0.75 + 1.0) / 3.0);
        assert_eq!(ranked_snap.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(ranked_snap)));

        for fallback in [
            "vllm:kv_cache_usage_perc{model_name=\"b\"} 0.75\nvllm:gpu_cache_usage_perc{model=\"c\"} 1.0\n",
            "vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"b\"} 0.75\nvllm:gpu_cache_usage_perc{model=\"c\"} 1.0\n",
        ] {
            let snap = vllm(fallback).expect("fallback rejects conflicting model aliases");
            assert_eq!(snap.token_usage, 0.875);
            assert_eq!(snap.active_token_usage, None);
            assert!(thresholds.is_overloaded(&single_rank(snap)));
        }
    }

    #[test]
    fn vllm_dual_model_labels_pair_when_canonical_models_agree() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let extra_rank = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"served\",model=\"base\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"served\",model=\"base\"} 0.125
";
        let extra_rank_snap = vllm(extra_rank).expect("same model_name and model pair");
        assert_eq!(extra_rank_snap.token_usage, 0.875);
        assert_eq!(extra_rank_snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(extra_rank_snap)));

        let extra_pid = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\",model_name=\"m\",model=\"x\"} 0.95
vllm:gpu_cache_usage_perc{dp_rank=\"0\",model_name=\"m\",model=\"x\",pid=\"1\"} 0.05
";
        let extra_pid_snap = vllm(extra_pid).expect("dual model labels pair across extra pid");
        assert_eq!(extra_pid_snap.token_usage, 0.95);
        assert_eq!(extra_pid_snap.active_token_usage, Some(0.95));
        assert!(thresholds.is_overloaded(&single_rank(extra_pid_snap)));

        let high_v1 = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\",model=\"x\"} 1.5
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\",model=\"x\"} 0.3
";
        let high_v1_snap = vllm(high_v1).expect("dual model labels pair high v1 with legacy");
        assert_eq!(high_v1_snap.token_usage, 0.3);
        assert_eq!(high_v1_snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(high_v1_snap)));
    }

    #[test]
    fn vllm_disambiguating_coarser_pair_revisits_composite_rank_buckets() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"a\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"b\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"a\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.75
";
        let snap = vllm(body).expect("coarser model pair disambiguates composite rank");
        assert_eq!(snap.token_usage, 0.8125);
        assert_eq!(snap.active_token_usage, Some(0.8125));
        assert!(thresholds.is_overloaded(&single_rank(snap)));
    }

    #[test]
    fn vllm_unresolved_same_model_ambiguity_does_not_pair_model_less_rank() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let ranked_modelless = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"1\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"2\"} 1.0
";
        let snap = vllm(ranked_modelless).expect("ambiguous modeled v1 keeps rank 2 separate");
        assert_eq!(snap.token_usage, 0.8125);
        assert_eq!(snap.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(snap)));

        let rankless_fallback = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"1\",model_name=\"m\"} 0.75
vllm:gpu_cache_usage_perc{model_name=\"m\"} 1.0
";
        let fb_snap = vllm(rankless_fallback).expect("ambiguous modeled v1 keeps rankless row");
        assert_eq!(fb_snap.token_usage, 0.8125);
        assert_eq!(fb_snap.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(fb_snap)));
    }

    #[test]
    fn vllm_negative_legacy_gauge_does_not_claim_v1_before_valid_match() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let swapped = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} -0.1
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.125
";
        let snap = vllm(swapped).expect("negative legacy gauge excluded before valid match");
        assert_eq!(snap.token_usage, 0.875);
        assert_eq!(snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(snap)));

        let all_negative = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} -0.1
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} -0.3
";
        let neg_snap = vllm(all_negative).expect("all-invalid fallback still pairs");
        assert_eq!(neg_snap.token_usage, -0.1);
        assert_eq!(neg_snap.active_token_usage, None);

        let exact_negative = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} -0.1
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.125
";
        let exact_snap = vllm(exact_negative).expect("exact-label negative sample ignored");
        assert_eq!(exact_snap.token_usage, 0.875);
        assert_eq!(exact_snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(exact_snap)));
    }

    #[test]
    fn vllm_nonreciprocal_model_candidate_does_not_block_rank_only_match() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\",rank=\"1\",model_name=\"m\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.875
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
";
        let snap = vllm(body).expect("nonreciprocal model candidate must not block rank match");
        assert_eq!(snap.token_usage, 0.875);
        assert_eq!(snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(snap)));
    }

    #[test]
    fn vllm_incompatible_ranked_gauges_do_not_block_compatible_fallback() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let pid_fallback = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\",pid=\"3\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\",pid=\"1\"} 0.75
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"1\",model_name=\"m\",pid=\"2\"} 0.75
vllm:gpu_cache_usage_perc{model_name=\"m\",pid=\"3\"} 1.0
";
        let snap = vllm(pid_fallback).expect("clashing ranked rows must not block model fallback");
        assert_eq!(snap.token_usage, 0.75);
        assert_eq!(snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(snap)));

        let partial_clash = "\
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\",pid=\"3\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"0\",model_name=\"m\",pid=\"1\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",dp_rank=\"1\",model_name=\"m\",pid=\"3\"} 0.125
";
        let partial = vllm(partial_clash).expect("compatible ranked sibling pairs past clash");
        assert_eq!(partial.token_usage, 0.875);
        assert_eq!(partial.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(partial)));
    }

    #[test]
    fn vllm_cascading_kv_matches_resolve_without_quadratic_rescans() {
        use std::fmt::Write;

        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let mut cross_tier = String::new();
        for k in 0..1_000usize {
            let e = 2 * k;
            let o = e + 1;
            if k == 0 {
                let _ = writeln!(
                    cross_tier,
                    "vllm:kv_cache_usage_perc{{engine=\"0\",dp_rank=\"0\",model_name=\"m0\"}} 0.875\n\
                     vllm:gpu_cache_usage_perc{{engine=\"0\",model_name=\"m0\"}} 0.125"
                );
            } else {
                let prev = e - 1;
                let _ = writeln!(
                    cross_tier,
                    "vllm:kv_cache_usage_perc{{dp=\"{prev}\",engine=\"{e}\",dp_rank=\"{e}\",model_name=\"m{prev}\"}} 0.875\n\
                     vllm:gpu_cache_usage_perc{{dp=\"{prev}\",model_name=\"m{prev}\"}} 0.125"
                );
            }
            let _ = writeln!(
                cross_tier,
                "vllm:kv_cache_usage_perc{{engine=\"{e}\",dp_rank=\"{e}\",dp=\"{o}\",model_name=\"m{o}\"}} 0.875\n\
                 vllm:gpu_cache_usage_perc{{engine=\"{e}\",dp_rank=\"{e}\"}} 0.125"
            );
        }
        let snap = vllm(&cross_tier).expect("2000-pair cross-tier cascade pairs all ranks");
        assert_eq!(snap.token_usage, 0.875);
        assert_eq!(snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(snap)));

        let mut alternating = String::new();
        for k in 0..1_000usize {
            let next = k + 1;
            let _ = writeln!(
                alternating,
                "vllm:kv_cache_usage_perc{{engine=\"{k}\",dp_rank=\"{k}\"}} 0.875\n\
                 vllm:kv_cache_usage_perc{{engine=\"{k}\",dp_rank=\"{next}\"}} 0.875\n\
                 vllm:gpu_cache_usage_perc{{dp_rank=\"{k}\"}} 0.125\n\
                 vllm:gpu_cache_usage_perc{{engine=\"{k}\"}} 0.125"
            );
        }
        let alt_snap = vllm(&alternating).expect("2000-pair alternating cascade finishes cleanly");
        assert_eq!(alt_snap.token_usage, 0.875);
        assert_eq!(alt_snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(alt_snap)));

        // Odd-length alternating chain (3 legacy, 2 V1) has two equal matchings: must stay unpaired.
        let odd_chain = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\"} 0.875
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} 0.125
";
        let odd_snap = vllm(odd_chain).expect("odd alternating chain stays ambiguous");
        assert_eq!(odd_snap.token_usage, (0.875 * 2.0 + 0.125 * 3.0) / 5.0);
        assert_eq!(odd_snap.active_token_usage, None);

        // Even cycle (every vertex degree 2) has two perfect matchings: must stay unpaired.
        let even_cycle = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\"} 0.875
vllm:kv_cache_usage_perc{engine=\"1\",dp_rank=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"1\",dp_rank=\"1\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"1\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} 0.125
";
        let cyc_snap = vllm(even_cycle).expect("even cycle stays ambiguous");
        assert_eq!(cyc_snap.token_usage, 0.5);
        assert_eq!(cyc_snap.active_token_usage, None);
    }

    #[test]
    fn vllm_cleared_invalid_v1_does_not_block_compatible_rankless_fallback() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"3\"} 0.75
vllm:gpu_cache_usage_perc{pid=\"3\"} 1.0
vllm:kv_cache_usage_perc{engine=\"1\",pid=\"1\"} -0.1
vllm:gpu_cache_usage_perc{engine=\"1\",pid=\"1\"} 0.75
";
        let snap = vllm(body).expect("cleared invalid v1 must not block rankless fallback");
        assert_eq!(snap.token_usage, 0.75);
        assert_eq!(snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(snap)));

        let clashing_rankless = "\
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"3\"} 0.75
vllm:gpu_cache_usage_perc{pid=\"3\"} 1.0
vllm:gpu_cache_usage_perc{pid=\"1\"} 0.75
";
        let clash_snap =
            vllm(clashing_rankless).expect("clashing rankless row does not block pair");
        assert_eq!(clash_snap.token_usage, 0.75);
        assert_eq!(clash_snap.active_token_usage, None);
        assert!(!thresholds.is_overloaded(&single_rank(clash_snap)));

        let ambiguous_rankless = "\
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"3\"} 0.75
vllm:gpu_cache_usage_perc{pid=\"3\",a=\"1\"} 1.0
vllm:gpu_cache_usage_perc{pid=\"3\",b=\"2\"} 1.0
";
        let amb_snap =
            vllm(ambiguous_rankless).expect("two compatible rankless rows stay separate");
        assert_eq!(amb_snap.token_usage, (0.75 + 1.0 + 1.0) / 3.0);
        assert_eq!(amb_snap.active_token_usage, None);
        assert!(thresholds.is_overloaded(&single_rank(amb_snap)));
    }

    #[test]
    fn vllm_shared_label_buckets_partition_and_bound_clash_probes() {
        use std::fmt::Write;

        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let n = 2_000usize;
        let pids: Vec<String> = (0..n).map(|i| i.to_string()).collect();

        let mut modeled_body = String::new();
        let mut modeled_rows: Vec<Row<'_>> = Vec::with_capacity(2 * n);
        for (i, pid) in pids.iter().enumerate() {
            let _ = writeln!(
                modeled_body,
                "vllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"m\",pid=\"{pid}\"}} 0.875\n\
                 vllm:gpu_cache_usage_perc{{engine=\"0\",model_name=\"m\",dp_rank=\"{pid}\",pid=\"{pid}\"}} 0.125"
            );
            modeled_rows.push((
                vec![("engine", "0"), ("model_name", "m"), ("pid", pid.as_str())],
                [((0.875, 1), 2 * i), ((0.0, 0), 0)],
            ));
            modeled_rows.push((
                vec![
                    ("dp_rank", pid.as_str()),
                    ("engine", "0"),
                    ("model_name", "m"),
                    ("pid", pid.as_str()),
                ],
                [((0.0, 0), 0), ((0.125, 1), 2 * i + 1)],
            ));
        }
        let (_, modeled_probes) = pair_kv_rows(&mut modeled_rows);
        assert!(
            modeled_probes <= 8 * n,
            "expected O(N) probes on pid-discriminated bucket, got {modeled_probes}"
        );
        let modeled_snap = vllm(&modeled_body).expect("pid-discriminated gauges pair cleanly");
        assert_eq!(modeled_snap.token_usage, 0.875);
        assert_eq!(modeled_snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(modeled_snap)));

        let mut extra_body = String::new();
        let mut extra_rows: Vec<Row<'_>> = Vec::with_capacity(2 * n);
        for (i, pid) in pids.iter().enumerate() {
            let _ = writeln!(
                extra_body,
                "vllm:kv_cache_usage_perc{{engine=\"0\",pid=\"{pid}\"}} 0.5\n\
                 vllm:gpu_cache_usage_perc{{engine=\"0\",pid=\"{pid}\",x=\"1\"}} 0.25"
            );
            extra_rows.push((
                vec![("engine", "0"), ("pid", pid.as_str())],
                [((0.5, 1), 2 * i), ((0.0, 0), 0)],
            ));
            extra_rows.push((
                vec![("engine", "0"), ("pid", pid.as_str()), ("x", "1")],
                [((0.0, 0), 0), ((0.25, 1), 2 * i + 1)],
            ));
        }
        let (_, extra_probes) = pair_kv_rows(&mut extra_rows);
        assert!(
            extra_probes <= 8 * n,
            "expected O(N) probes on pid+x bucket, got {extra_probes}"
        );
        let extra_snap = vllm(&extra_body).expect("pid+x gauges pair cleanly");
        assert_eq!(extra_snap.token_usage, 0.5);
        assert_eq!(extra_snap.active_token_usage, Some(0.5));

        // Shape 3: unpartitionable clashing bucket stays O(N) via per-cell clash budget.
        let m = 400usize;
        let mut unpart_rows: Vec<Row<'_>> = Vec::with_capacity(2 * m + 1);
        unpart_rows.push((vec![("engine", "0")], [((0.5, 1), 0), ((0.0, 0), 0)]));
        for (i, pid) in pids.iter().take(m).enumerate() {
            unpart_rows.push((
                vec![("engine", "0"), ("pid", pid.as_str())],
                [((0.5, 1), 2 * i + 1), ((0.0, 0), 0)],
            ));
            unpart_rows.push((
                vec![("engine", "0"), ("pid", pid.as_str()), ("x", "1")],
                [((0.0, 0), 0), ((0.25, 1), 2 * i + 2)],
            ));
        }
        let (_, unpart_probes) = pair_kv_rows(&mut unpart_rows);
        assert!(
            unpart_probes <= (2 * m + 1) * (usize::from(MAX_CLASH) + 4),
            "expected clash-budgeted O(N) probes, got {unpart_probes}"
        );
    }

    #[test]
    fn vllm_disjoint_rank_gauges_allocate_no_watch_cells() {
        let n = 4_096usize;
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let mut rows: Vec<Row<'_>> = Vec::with_capacity(2 * n);
        for (i, id) in ids.iter().enumerate() {
            rows.push((
                vec![("dp_rank", id.as_str())],
                [((0.5, 1), 2 * i), ((0.0, 0), 0)],
            ));
            rows.push((
                vec![("engine", id.as_str())],
                [((0.0, 0), 0), ((0.25, 1), 2 * i + 1)],
            ));
        }
        let (cells, probes) = pair_kv_rows(&mut rows);
        assert_eq!(cells, 0, "disjoint rank gauges must allocate 0 watch cells");
        assert_eq!(probes, 0, "disjoint rank gauges must run 0 clash probes");
    }

    #[test]
    fn vllm_kv_rank_matching_pairs_across_many_distinct_extra_label_keys() {
        use std::fmt::Write;

        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        for rank_count in [8usize, 9, 12] {
            let mut body = String::new();
            for r in 0..rank_count {
                let _ = writeln!(
                    body,
                    "vllm:kv_cache_usage_perc{{dp_rank=\"{r}\",tag_{r}=\"v\"}} 0.875\n\
                     vllm:gpu_cache_usage_perc{{dp_rank=\"{r}\",tag_{r}=\"v\",model_name=\"m\"}} 0.125"
                );
            }
            let snap = vllm(&body).expect("ranked gauges pair across distinct extra label keys");
            assert_eq!(snap.token_usage, 0.875);
            assert_eq!(snap.active_token_usage, Some(0.875));
            assert!(thresholds.is_overloaded(&single_rank(snap)));
        }
    }

    #[test]
    fn vllm_ranked_kv_pair_is_not_invalidated_by_rankless_model_gauge() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\",model_name=\"m\"} 0.875
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{model_name=\"m\"} -0.1
";
        let snap = vllm(body).expect("rankless model gauge must not break ranked pair");
        assert_eq!(snap.token_usage, 0.875);
        assert_eq!(snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(snap)));
    }

    #[test]
    fn vllm_prefix_cache_counters_pair_by_label_set_and_fall_back_to_legacy() {
        let mismatched_only = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{engine=\"0\"} 90
vllm:prefix_cache_queries_total{engine=\"1\"} 100
";
        assert_eq!(
            vllm(mismatched_only)
                .expect("mismatched newer only")
                .cache_hit_rate,
            0.0
        );

        let mismatched_with_legacy = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{engine=\"0\"} 90
vllm:prefix_cache_queries_total{engine=\"1\"} 100
vllm:gpu_prefix_cache_hits_total{engine=\"0\"} 300
vllm:gpu_prefix_cache_queries_total{engine=\"0\"} 400
";
        assert_eq!(
            vllm(mismatched_with_legacy)
                .expect("legacy fallback on incomplete newer")
                .cache_hit_rate,
            0.75
        );

        let mixed_ranks = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{engine=\"0\",model_name=\"m\"} 60
vllm:prefix_cache_queries_total{model_name=\"m\", engine=\"0\"} 100
vllm:prefix_cache_hits_total{engine=\"1\",model_name=\"m\"} 90
vllm:prefix_cache_queries_total{engine=\"2\",model_name=\"m\"} 200
";
        assert_eq!(
            vllm(mixed_ranks)
                .expect("only complete rank pairs contribute")
                .cache_hit_rate,
            0.6
        );

        let neg_newer_with_legacy = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{engine=\"0\"} -10
vllm:prefix_cache_queries_total{engine=\"0\"} 100
vllm:gpu_prefix_cache_hits_total{engine=\"0\"} 300
vllm:gpu_prefix_cache_queries_total{engine=\"0\"} 400
";
        assert_eq!(
            vllm(neg_newer_with_legacy)
                .expect("invalid newer counter falls back to legacy")
                .cache_hit_rate,
            0.75
        );

        let zero_newer_beats_legacy = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{engine=\"0\"} 0
vllm:prefix_cache_queries_total{engine=\"0\"} 100
vllm:gpu_prefix_cache_hits_total{engine=\"0\"} 300
vllm:gpu_prefix_cache_queries_total{engine=\"0\"} 400
";
        assert_eq!(
            vllm(zero_newer_beats_legacy)
                .expect("complete zero newer pair stands")
                .cache_hit_rate,
            0.0
        );

        let empty_braces = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{} 75
vllm:prefix_cache_queries_total 100
";
        assert_eq!(
            vllm(empty_braces)
                .expect("empty braces match unlabeled")
                .cache_hit_rate,
            0.75
        );

        let empty_label_value = "\
vllm:kv_cache_usage_perc 0.5
vllm:prefix_cache_hits_total{engine=\"0\",dp_rank=\"\"} 75
vllm:prefix_cache_queries_total{engine=\"0\"} 100
";
        assert_eq!(
            vllm(empty_label_value)
                .expect("empty label value matches absent label")
                .cache_hit_rate,
            0.75
        );
    }

    #[test]
    fn vllm_preemptions_reject_negative_rank_samples_before_folding() {
        let mixed = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.2
vllm:kv_cache_usage_perc{dp_rank=\"1\"} 0.4
vllm:num_preemptions_total{dp_rank=\"0\"} 5.0
vllm:num_preemptions_total{dp_rank=\"1\"} -3.0
";
        let mixed_snap = vllm(mixed).expect("mixed preemption ranks");
        assert_eq!(mixed_snap.values.len(), 1);
        assert_eq!(mixed_snap.values[0].value, 5.0);

        let zero_and_neg = "\
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.2
vllm:num_preemptions_total{dp_rank=\"0\"} 0.0
vllm:num_preemptions_total{dp_rank=\"1\"} -3.0
";
        let zero_snap = vllm(zero_and_neg).expect("zero and negative ranks");
        assert_eq!(zero_snap.values.len(), 1);
        assert_eq!(zero_snap.values[0].value.to_bits(), 0.0_f64.to_bits());

        let all_neg = "\
vllm:kv_cache_usage_perc 0.2
vllm:num_preemptions_total{dp_rank=\"0\"} -2.0
vllm:num_preemptions_total{dp_rank=\"1\"} -3.0
";
        assert!(vllm(all_neg).expect("all negative ranks").values.is_empty());
    }

    #[test]
    fn vllm_mixed_schema_shared_labels_do_not_hit_clash_limit() {
        use std::fmt::Write;

        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let n = 65usize;
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let mut body = String::new();
        let mut rows: Vec<Row<'_>> = Vec::with_capacity(2 * n);
        for (i, id) in ids.iter().enumerate() {
            if i < n - 1 {
                let _ = writeln!(
                    body,
                    "vllm:kv_cache_usage_perc{{engine=\"0\",pid=\"{id}\"}} 0.875"
                );
                rows.push((
                    vec![("engine", "0"), ("pid", id.as_str())],
                    [((0.875, 1), 2 * i), ((0.0, 0), 0)],
                ));
            } else {
                let _ = writeln!(
                    body,
                    "vllm:kv_cache_usage_perc{{engine=\"0\",pod=\"{id}\"}} 0.875"
                );
                rows.push((
                    vec![("engine", "0"), ("pod", id.as_str())],
                    [((0.875, 1), 2 * i), ((0.0, 0), 0)],
                ));
            }
            let _ = writeln!(
                body,
                "vllm:gpu_cache_usage_perc{{engine=\"0\",pid=\"{id}\",pod=\"{id}\"}} 0.125"
            );
            rows.push((
                vec![("engine", "0"), ("pid", id.as_str()), ("pod", id.as_str())],
                [((0.0, 0), 0), ((0.125, 1), 2 * i + 1)],
            ));
        }
        let (_, visits) = pair_kv_rows(&mut rows);
        assert!(
            visits <= 8 * n,
            "expected O(N) visits across mixed schemas, got {visits}"
        );
        let snap = vllm(&body).expect("mixed pid/pod schemas pair uniquely");
        assert_eq!(snap.token_usage, 0.875);
        assert_eq!(snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(snap)));
    }

    #[test]
    fn vllm_failed_peel_does_not_poison_other_starting_orders() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let rank2_first = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"2\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} 0.125
";
        let dp_first = "\
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.125
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"2\"} 0.875
";
        for body in [rank2_first, dp_first] {
            for _ in 0..64 {
                let snap = vllm(body).expect("tree matching resolves regardless of leaf order");
                assert_eq!(snap.token_usage, 0.875);
                assert_eq!(snap.active_token_usage, Some(0.875));
                assert!(thresholds.is_overloaded(&single_rank(snap)));
            }
        }
    }

    #[test]
    fn vllm_rankless_fallback_requeues_newly_solvable_ranked_chain() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",pid=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\",pid=\"1\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"2\",pid=\"2\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.625
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} 0.625
vllm:gpu_cache_usage_perc{pid=\"2\"} 1.0
";
        for _ in 0..32 {
            let snap = vllm(body).expect("rankless match unblocks remaining ranked chain");
            assert_eq!(snap.token_usage, 0.875);
            assert_eq!(snap.active_token_usage, Some(0.875));
            assert!(thresholds.is_overloaded(&single_rank(snap)));
        }
    }

    #[test]
    fn vllm_peel_closure_rejects_non_unique_third_compatible_partner() {
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"9\",pod=\"u\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"8\",pod=\"x\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",pod=\"z\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"1\",pod=\"p\",zone=\"1\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",pid=\"2\",pod=\"q\",zone=\"1\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\",pid=\"1\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\",pid=\"2\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\",zone=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\",pod=\"x\"} 0.125
";
        let expected = (0.875 * 5.0 + 0.125 * 4.0) / 9.0;
        for _ in 0..64 {
            let snap = vllm(body).expect("third compatible partner keeps component unpaired");
            assert_eq!(snap.token_usage, expected);
            assert_eq!(snap.active_token_usage, None);
        }
    }

    #[test]
    fn vllm_rankless_fallback_avoids_quadratic_rescans_after_ranked_pairing() {
        use std::fmt::Write;

        let n = 2_000usize;
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let mut body = String::new();
        let mut rows: Vec<Row<'_>> = Vec::with_capacity(3 * n);
        for (i, id) in ids.iter().enumerate() {
            let _ = writeln!(
                body,
                "vllm:kv_cache_usage_perc{{engine=\"{id}\"}} 0.875\n\
                 vllm:gpu_cache_usage_perc{{engine=\"{id}\",dp_rank=\"{id}\"}} 0.125\n\
                 vllm:gpu_cache_usage_perc{{pid=\"{id}\"}} 0.5"
            );
            rows.push((
                vec![("engine", id.as_str())],
                [((0.875, 1), 3 * i), ((0.0, 0), 0)],
            ));
            rows.push((
                vec![("dp_rank", id.as_str()), ("engine", id.as_str())],
                [((0.0, 0), 0), ((0.125, 1), 3 * i + 1)],
            ));
            rows.push((
                vec![("pid", id.as_str())],
                [((0.0, 0), 0), ((0.5, 1), 3 * i + 2)],
            ));
        }
        let (_, visits) = pair_kv_rows(&mut rows);
        assert!(
            visits <= 8 * n,
            "expected O(N) total candidate visits including rankless fallback, got {visits}"
        );
        let snap = vllm(&body).expect("ranked pairs resolve cleanly alongside rankless rows");
        assert_eq!(snap.token_usage, (0.875 + 0.5) / 2.0);
        assert_eq!(snap.active_token_usage, None);
    }

    #[test]
    fn vllm_skips_label_parsing_for_unrelated_metrics() {
        use std::fmt::Write;

        let mut body = String::new();
        for rank in 0..8usize {
            let _ = writeln!(
                body,
                "vllm:num_requests_running{{model_name=\"m\",dp_rank=\"{rank}\"}} 1\n\
                 vllm:num_requests_waiting{{model_name=\"m\",dp_rank=\"{rank}\"}} 2\n\
                 vllm:gpu_prefix_cache_hit_rate{{model_name=\"m\",dp_rank=\"{rank}\"}} 0.5\n\
                 vllm:gpu_cache_usage_perc{{model_name=\"m\",dp_rank=\"{rank}\"}} 0.25"
            );
            for extra in 0..196usize {
                let _ = writeln!(
                    body,
                    "vllm:extra_metric_{extra}{{model_name=\"m\",dp_rank=\"{rank}\"}} 42"
                );
            }
        }
        body.push_str(
            "vllm:num_preemptions_total{dp_rank=\"0\"} -1\n\
             vllm:prefix_cache_hits_total{dp_rank=\"0\"} -5\n\
             vllm:num_requests_waiting_by_reason{dp_rank=\"0\",reason=\"deferred\"} 0\n",
        );
        LABEL_PARSES.with(|c| c.set(0));
        let snap = vllm(&body).expect("gauge present");
        let parses = LABEL_PARSES.with(std::cell::Cell::get);
        assert_eq!(snap.token_usage, 0.25);
        assert_eq!(
            parses, 16,
            "only the 8 KV gauges and 8 waiting gauges should parse labels, not 1568 unrelated or invalid series"
        );
    }

    #[test]
    fn vllm_scrape_subtracts_deferred_waiting_by_reason() {
        let mixed = r#"
vllm:num_requests_running{model_name="llama",engine="0"} 4.0
vllm:num_requests_waiting{model_name="llama",engine="0"} 12.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="0",reason="capacity"} 2.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="0",reason="deferred"} 10.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.5
"#;
        let snap = vllm(mixed).expect("vllm v1 gauges present");
        assert_eq!(snap.num_running_reqs, 4);
        assert_eq!(snap.num_waiting_reqs, 2);

        let multi_rank = r#"
vllm:num_requests_waiting{model_name="a,reason=\"deferred\"",engine="0"} 5.0
vllm:num_requests_waiting_by_reason{model_name="a,reason=\"deferred\"",engine="0",reason="capacity"} 1.0
vllm:num_requests_waiting_by_reason{model_name="a,reason=\"deferred\"",engine="0",reason="deferred"} 4.0
vllm:num_requests_waiting{model_name="a\\",engine="1"} 7.0
vllm:num_requests_waiting_by_reason{model_name="a\\",engine="1",reason="capacity"} 3.0
vllm:num_requests_waiting_by_reason{model_name="a\\",engine="1",reason="deferred"} 4.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.3
vllm:kv_cache_usage_perc{model_name="llama",engine="1"} 0.5
"#;
        assert_eq!(vllm(multi_rank).unwrap().num_waiting_reqs, 4);

        let deferred_only = r#"
vllm:num_requests_waiting{model_name="llama",engine="0"} 4.0
vllm:num_requests_waiting_by_reason{ reason = "deferred" , model_name="llama",engine="0"} 6.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.25
"#;
        assert_eq!(vllm(deferred_only).unwrap().num_waiting_reqs, 0);

        let bad_deferred = r#"
vllm:num_requests_waiting{model_name="llama",engine="0"} 5.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="0",reason="deferred"} -3.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="1",reason="deferred"} NaN
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.25
"#;
        assert_eq!(vllm(bad_deferred).unwrap().num_waiting_reqs, 5);
    }

    #[test]
    fn vllm_scrape_clamps_deferred_waiting_per_rank_before_summing() {
        let excess_and_runnable = r#"
vllm:num_requests_waiting{model_name="llama",engine="0"} 4.0
vllm:num_requests_waiting_by_reason{ reason = "deferred" , model_name="llama",engine="0"} 6.0
vllm:num_requests_waiting{model_name="llama",engine="1"} 2.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="1",reason="deferred"} 0.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.25
vllm:kv_cache_usage_perc{model_name="llama",engine="1"} 0.5
"#;
        assert_eq!(vllm(excess_and_runnable).unwrap().num_waiting_reqs, 2);

        let reordered_and_unmatched = r#"
vllm:num_requests_waiting{engine="0",model_name="llama"} 4.0
vllm:num_requests_waiting_by_reason{model_name="llama",reason="deferred",engine="0"} 6.0
vllm:num_requests_waiting{model_name="llama",engine="1"} 2.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="2",reason="deferred"} 5.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.25
"#;
        assert_eq!(vllm(reordered_and_unmatched).unwrap().num_waiting_reqs, 2);

        let unlabeled = r#"
vllm:num_requests_waiting 5.0
vllm:num_requests_waiting_by_reason{reason="deferred"} 3.0
vllm:kv_cache_usage_perc 0.4
"#;
        assert_eq!(vllm(unlabeled).unwrap().num_waiting_reqs, 2);

        let malformed_deferred = r#"
vllm:num_requests_waiting{model_name="llama",engine="0"} 5.0
vllm:num_requests_waiting_by_reason{model_name="llama" engine="0",reason="deferred"} 3.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.4
"#;
        assert_eq!(vllm(malformed_deferred).unwrap().num_waiting_reqs, 5);

        let malformed_waiting = r#"
vllm:num_requests_waiting{model_name="llama" engine="0"} 5.0
vllm:num_requests_waiting{model_name="llama" engine="1"} -2.0
vllm:num_requests_waiting_by_reason{model_name="llama",engine="0",reason="deferred"} 3.0
vllm:kv_cache_usage_perc{model_name="llama",engine="0"} 0.4
"#;
        assert_eq!(vllm(malformed_waiting).unwrap().num_waiting_reqs, 5);
    }

    #[test]
    fn vllm_distinct_tag_keys_per_pair_do_not_defeat_mixed_schema_matcher() {
        use std::fmt::Write;

        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let n = 65usize;
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let tags: Vec<String> = (0..n).map(|i| format!("tag_{i}")).collect();
        let mut body = String::new();
        let mut rows: Vec<Row<'_>> = Vec::with_capacity(2 * n);
        for (i, (id, tag)) in ids.iter().zip(tags.iter()).enumerate() {
            if i < n - 1 {
                let _ = writeln!(
                    body,
                    "vllm:kv_cache_usage_perc{{engine=\"0\",pid=\"{id}\",{tag}=\"1\"}} 0.875"
                );
                rows.push((
                    vec![("engine", "0"), ("pid", id.as_str()), (tag.as_str(), "1")],
                    [((0.875, 1), 2 * i), ((0.0, 0), 0)],
                ));
            } else {
                let _ = writeln!(
                    body,
                    "vllm:kv_cache_usage_perc{{engine=\"0\",pod=\"{id}\",{tag}=\"1\"}} 0.875"
                );
                rows.push((
                    vec![("engine", "0"), ("pod", id.as_str()), (tag.as_str(), "1")],
                    [((0.875, 1), 2 * i), ((0.0, 0), 0)],
                ));
            }
            let _ = writeln!(
                body,
                "vllm:gpu_cache_usage_perc{{engine=\"0\",pid=\"{id}\",pod=\"{id}\",{tag}=\"1\"}} 0.125"
            );
            rows.push((
                vec![
                    ("engine", "0"),
                    ("pid", id.as_str()),
                    ("pod", id.as_str()),
                    (tag.as_str(), "1"),
                ],
                [((0.0, 0), 0), ((0.125, 1), 2 * i + 1)],
            ));
        }
        let (_, visits) = pair_kv_rows(&mut rows);
        assert!(
            visits <= 8 * n,
            "expected O(N) visits with distinct tag_i keys, got {visits}"
        );
        let snap = vllm(&body).expect("distinct tag_i keys still pair uniquely");
        assert_eq!(snap.token_usage, 0.875);
        assert_eq!(snap.active_token_usage, Some(0.875));
        assert!(thresholds.is_overloaded(&single_rank(snap)));
    }

    #[test]
    fn vllm_multi_leaf_rank_mask_graph_resolves_independently_of_order() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let v1_first = "\
vllm:kv_cache_usage_perc{dp=\"0\",pid=\"0\"} 0.875
vllm:kv_cache_usage_perc{dp=\"0\",dp_rank=\"0\",engine=\"0\",pid=\"1\"} 0.875
vllm:kv_cache_usage_perc{engine_id=\"0\",pid=\"2\"} 0.875
vllm:kv_cache_usage_perc{dp=\"0\",engine=\"0\",engine_id=\"0\",pid=\"3\"} 0.875
vllm:kv_cache_usage_perc{dp=\"0\",engine=\"0\",rank=\"0\",pid=\"4\"} 0.875
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine_id=\"0\"} 0.125
vllm:gpu_cache_usage_perc{rank=\"0\"} 0.125
";
        let legacy_first = "\
vllm:gpu_cache_usage_perc{rank=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine_id=\"0\"} 0.125
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp=\"0\"} 0.125
vllm:gpu_cache_usage_perc{dp_rank=\"0\"} 0.125
vllm:kv_cache_usage_perc{dp=\"0\",engine=\"0\",rank=\"0\",pid=\"4\"} 0.875
vllm:kv_cache_usage_perc{dp=\"0\",engine=\"0\",engine_id=\"0\",pid=\"3\"} 0.875
vllm:kv_cache_usage_perc{engine_id=\"0\",pid=\"2\"} 0.875
vllm:kv_cache_usage_perc{dp=\"0\",dp_rank=\"0\",engine=\"0\",pid=\"1\"} 0.875
vllm:kv_cache_usage_perc{dp=\"0\",pid=\"0\"} 0.875
";
        for body in [v1_first, legacy_first] {
            for _ in 0..64 {
                let snap = vllm(body).expect("rank mask graph [2,7,8,14,22] resolves uniquely");
                assert_eq!(snap.token_usage, 0.875);
                assert_eq!(snap.active_token_usage, Some(0.875));
                assert!(thresholds.is_overloaded(&single_rank(snap)));
            }
        }
    }

    #[test]
    fn vllm_two_pid_rankless_fallbacks_requeue_blocked_ranked_chain() {
        use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let body = "\
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"0\",pid=\"0\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"1\",pid=\"1\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"2\",pid=\"2\"} 0.875
vllm:kv_cache_usage_perc{engine=\"0\",dp_rank=\"3\",pid=\"3\"} 0.875
vllm:gpu_cache_usage_perc{engine=\"0\"} 0.625
vllm:gpu_cache_usage_perc{dp_rank=\"1\"} 0.625
vllm:gpu_cache_usage_perc{pid=\"2\"} 1.0
vllm:gpu_cache_usage_perc{pid=\"3\"} 1.0
";
        for _ in 0..64 {
            let snap =
                vllm(body).expect("two rankless PID fallbacks unblock remaining ranked chain");
            assert_eq!(snap.token_usage, 0.875);
            assert_eq!(snap.active_token_usage, Some(0.875));
            assert!(thresholds.is_overloaded(&single_rank(snap)));
        }
    }

    #[test]
    fn vllm_shared_model_with_missing_ranked_counterpart_avoids_quadratic_visits() {
        use std::fmt::Write;

        let n = 2_000usize;
        let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let mut body = String::new();
        let mut rows: Vec<Row<'_>> = Vec::with_capacity(3 * n - 1);
        for (i, id) in ids.iter().enumerate() {
            let _ = writeln!(
                body,
                "vllm:kv_cache_usage_perc{{engine=\"{id}\",model_name=\"m\"}} 0.875"
            );
            rows.push((
                vec![("engine", id.as_str()), ("model_name", "m")],
                [((0.875, 1), 3 * i), ((0.0, 0), 0)],
            ));
            if i > 0 {
                let _ = writeln!(
                    body,
                    "vllm:gpu_cache_usage_perc{{engine=\"{id}\",dp_rank=\"{id}\",model_name=\"m\"}} 0.125"
                );
                rows.push((
                    vec![
                        ("dp_rank", id.as_str()),
                        ("engine", id.as_str()),
                        ("model_name", "m"),
                    ],
                    [((0.0, 0), 0), ((0.125, 1), 3 * i + 1)],
                ));
            }
            let _ = writeln!(
                body,
                "vllm:gpu_cache_usage_perc{{model_name=\"m\",pid=\"{id}\"}} 0.5"
            );
            rows.push((
                vec![("model_name", "m"), ("pid", id.as_str())],
                [((0.0, 0), 0), ((0.5, 1), 3 * i + 2)],
            ));
        }
        let (_, visits) = pair_kv_rows(&mut rows);
        assert!(
            visits <= 16 * n,
            "expected O(N) visits with shared model and one missing counterpart, got {visits}"
        );
        let snap = vllm(&body).expect("shared model with missing ranked counterpart pairs cleanly");
        assert_eq!(snap.token_usage, (0.875 + 0.5) / 2.0);
        assert_eq!(snap.active_token_usage, None);
    }
}

#[cfg(test)]
mod fold_tests;
