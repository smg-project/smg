//! A table answers `None` for a body without the KV-usage gauge: `token_usage` would default to
//! `0.0` and make an engine of unknown pressure look idle.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
    sync::{Arc, LazyLock},
};

use crate::worker::{LoadReportSource, NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse};

pub(super) struct PromScrape<'a> {
    samples: HashMap<&'a str, (f64, usize)>,
}

impl<'a> PromScrape<'a> {
    fn each_sample(text: &'a str, mut visit: impl FnMut(&'a str, Option<&'a str>, f64)) {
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
            let (name, labels) = match head.split_once('{') {
                Some((name, rest)) => (name.trim(), rest.strip_suffix('}')),
                None => (head.trim(), (!head.ends_with('}')).then_some("")),
            };
            visit(name, labels, value);
        }
    }

    pub(super) fn parse(text: &'a str) -> Self {
        let mut samples = HashMap::new();
        Self::each_sample(text, |name, _, value| {
            fold_sample(samples.entry(name).or_insert((0.0, 0)), value);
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

type LabelSet<'a> = Vec<(&'a str, &'a str)>;
type CounterPairs<'a> = BTreeMap<LabelSet<'a>, [Option<f64>; 4]>;
type KvRow<'a> = (LabelSet<'a>, [(f64, usize, usize); 2]);

const RANK_KEYS: [&str; 5] = ["dp_rank", "dp", "engine", "engine_id", "rank"];
const RANK_MASKS: usize = 1 << RANK_KEYS.len();

type RankTuple<'a> = [Option<&'a str>; RANK_KEYS.len()];
type PairBucket = [[Option<usize>; 2]; 2];

fn add_match(slot: &mut Option<usize>, other: Option<usize>) {
    *slot = match (*slot, other) {
        (None, x) | (x, None) => x,
        (Some(a), Some(b)) if a == b => Some(a),
        _ => Some(usize::MAX),
    };
}

fn fold_sample(slot: &mut (f64, usize), value: f64) {
    slot.0 = if slot.1 == 0 { value } else { slot.0 + value };
    slot.1 += 1;
}

fn finite_mean((s, n): (f64, usize)) -> Option<f64> {
    (n > 0).then(|| s / n as f64).filter(|v| v.is_finite())
}

fn parse_labels(mut s: &str) -> Option<LabelSet<'_>> {
    let mut out = Vec::new();
    while !s.trim_start().is_empty() {
        let (key, rest) = s.split_once('=')?;
        let key = key.trim();
        let rest = rest.trim_start().strip_prefix('"')?;
        let mut esc = false;
        let end = rest.bytes().position(|b| {
            let done = !esc && b == b'"';
            esc = !esc && b == b'\\';
            done
        })?;
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        if end > 0 {
            out.push((key, &rest[..end]));
        }
        s = rest[end + 1..].trim_start();
        if !s.is_empty() {
            s = s.strip_prefix(',')?;
        }
    }
    out.sort_unstable();
    Some(out)
}

fn labels_clash(a: &[(&str, &str)], b: &[(&str, &str)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(b[j].0) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal if a[i].1 != b[j].1 => return true,
            Ordering::Equal => (i, j) = (i + 1, j + 1),
        }
    }
    matches!((canonical_model(a), canonical_model(b)), (Some(x), Some(y)) if x != y)
}

fn label<'a>(l: &[(&'a str, &'a str)], k: &str) -> Option<&'a str> {
    l.binary_search_by_key(&k, |&(x, _)| x).ok().map(|i| l[i].1)
}

fn canonical_model<'a>(l: &[(&'a str, &'a str)]) -> Option<&'a str> {
    label(l, "model_name").or_else(|| label(l, "model"))
}

fn usable_side(row: &KvRow<'_>, side: usize) -> bool {
    finite_mean((row.1[side].0, row.1[side].1)).is_some_and(|u| u >= 0.0)
}

fn unpaired_side(row: &KvRow<'_>, usable_only: bool) -> Option<usize> {
    match (row.1[0].1 > 0, row.1[1].1 > 0) {
        (true, false) if !usable_only || usable_side(row, 0) => Some(0),
        (false, true) if !usable_only || usable_side(row, 1) => Some(1),
        _ => None,
    }
}

fn fold_bucket(cand: &mut [Option<usize>], rows: &[KvRow<'_>], [[v0, v1], [g0, g1]]: PairBucket) {
    let mut record = |a: Option<usize>, b: Option<usize>| {
        if let (Some(ai), Some(bi)) = (a.filter(|&i| i != usize::MAX), b) {
            if bi == usize::MAX || !labels_clash(&rows[ai].0, &rows[bi].0) {
                add_match(&mut cand[ai], Some(bi));
            }
        }
    };
    let (mut v_all, mut g_all) = (v0, g0);
    add_match(&mut v_all, v1);
    add_match(&mut g_all, g1);
    record(v0, g_all);
    record(v1, g0);
    record(g0, v_all);
    record(g1, v0);
}

fn commit_pairs(rows: &mut [KvRow<'_>], cand: &[Option<usize>]) -> bool {
    let mut committed = false;
    for vi in 0..rows.len() {
        let Some(gi) = cand[vi].filter(|&g| g != usize::MAX && rows[vi].1[0].1 > 0) else {
            continue;
        };
        if cand[gi] == Some(vi) {
            (rows[vi].1[1], rows[gi].1[1]) = (rows[gi].1[1], (0.0, 0, 0));
            committed = true;
        }
    }
    committed
}

fn pair_kv_rows(rows: &mut [KvRow<'_>]) {
    let usable_only = rows.iter().any(|r| usable_side(r, 0) || usable_side(r, 1));
    let mut by_mask: [[Vec<usize>; RANK_MASKS]; 2] = Default::default();
    let meta: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let ranks = RANK_KEYS.map(|k| label(&row.0, k));
            let mask = (0..RANK_KEYS.len())
                .fold(0usize, |m, b| m | (usize::from(ranks[b].is_some()) << b));
            if mask != 0 {
                if let Some(side) = unpaired_side(row, usable_only) {
                    by_mask[side][mask].push(i);
                }
            }
            (ranks, mask, canonical_model(&row.0))
        })
        .collect();

    loop {
        let mut ambiguous = vec![false; rows.len()];
        let mut committed = false;
        'ranked: for size in (1..=RANK_KEYS.len() as u32).rev() {
            let mut cand = Vec::new();
            for with_model in [true, false] {
                for (pv, v_ids) in by_mask[0].iter().enumerate().skip(1) {
                    if v_ids.is_empty() {
                        continue;
                    }
                    for (pg, g_ids) in by_mask[1].iter().enumerate().skip(1) {
                        let inter = pv & pg;
                        if g_ids.is_empty() || inter.count_ones() != size {
                            continue;
                        }
                        let mut map: HashMap<(RankTuple<'_>, Option<&str>), PairBucket> =
                            HashMap::new();
                        for (side, ids) in [(0, v_ids), (1, g_ids)] {
                            for &i in ids {
                                let (ranks, _, model) = meta[i];
                                if unpaired_side(&rows[i], usable_only) != Some(side)
                                    || (with_model && model.is_none())
                                {
                                    continue;
                                }
                                let key_ranks = [0, 1, 2, 3, 4]
                                    .map(|b| ((inter >> b) & 1 != 0).then_some(ranks[b]).flatten());
                                let flag = usize::from(!with_model && model.is_some());
                                let key = (key_ranks, with_model.then_some(model).flatten());
                                add_match(&mut map.entry(key).or_default()[side][flag], Some(i));
                            }
                        }
                        if !map.is_empty() {
                            if cand.is_empty() {
                                cand = ambiguous.iter().map(|&a| a.then_some(usize::MAX)).collect();
                            }
                            for bucket in map.into_values() {
                                fold_bucket(&mut cand, rows, bucket);
                            }
                        }
                    }
                }
                if !cand.is_empty() {
                    if commit_pairs(rows, &cand) {
                        committed = true;
                        break 'ranked;
                    }
                    for (a, &c) in ambiguous.iter_mut().zip(&cand) {
                        *a |= c == Some(usize::MAX);
                    }
                }
            }
        }

        if !committed {
            let mut by_model: HashMap<&str, PairBucket> = HashMap::new();
            for (i, row) in rows.iter().enumerate() {
                if let (Some(side), Some(m)) = (unpaired_side(row, usable_only), meta[i].2) {
                    let flag = usize::from(meta[i].1 != 0);
                    add_match(&mut by_model.entry(m).or_default()[side][flag], Some(i));
                }
            }
            if !by_model.is_empty() {
                let mut cand: Vec<_> = ambiguous.iter().map(|&a| a.then_some(usize::MAX)).collect();
                for bucket in by_model.into_values() {
                    fold_bucket(&mut cand, rows, bucket);
                }
                committed = commit_pairs(rows, &cand);
            }
        }

        if !committed {
            break;
        }
        for (side, masks) in by_mask.iter_mut().enumerate() {
            for ids in masks.iter_mut().skip(1) {
                ids.retain(|&i| unpaired_side(&rows[i], usable_only) == Some(side));
            }
        }
    }

    let mut fv = (0..rows.len()).filter(|&i| unpaired_side(&rows[i], usable_only) == Some(0));
    let mut fg = (0..rows.len()).filter(|&i| unpaired_side(&rows[i], usable_only) == Some(1));
    if let (Some(vi), None, Some(gi), None) = (fv.next(), fv.next(), fg.next(), fg.next()) {
        if (meta[vi].1 == 0 || meta[gi].1 == 0) && !labels_clash(&rows[vi].0, &rows[gi].0) {
            (rows[vi].1[1], rows[gi].1[1]) = (rows[gi].1[1], (0.0, 0, 0));
        }
    }
}

fn kv_usage(mut rows: Vec<KvRow<'_>>) -> Option<(f64, Option<f64>)> {
    if rows.iter().any(|r| unpaired_side(r, false) == Some(0))
        && rows.iter().any(|r| unpaired_side(r, false) == Some(1))
    {
        pair_kv_rows(&mut rows);
    }
    let ok = |&(_, u): &(usize, f64)| (0.0..=1.0).contains(&u);
    let hi = |&(_, u): &(usize, f64)| u > 1.0;
    let (mut valid, mut fallback, mut all_v1) = (Vec::new(), Vec::new(), true);
    for (_, [(vs, vn, vp), (gs, gn, gp)]) in rows {
        let kv = finite_mean((vs, vn)).map(|u| (vp, u));
        let legacy = finite_mean((gs, gn)).map(|u| (gp, u));
        let pick = legacy.filter(ok).or_else(|| kv.filter(hi));
        if let Some(entry) = kv.filter(ok) {
            valid.push(entry);
        } else if let Some(entry) = pick.or_else(|| legacy.filter(hi)) {
            valid.push(entry);
            all_v1 = false;
        } else if let Some(entry) = kv.or(legacy) {
            fallback.push(entry);
        }
    }
    let has_valid = !valid.is_empty();
    let mut chosen = if has_valid { valid } else { fallback };
    chosen.sort_unstable_by_key(|&(pos, _)| pos);
    let mut acc = (0.0, 0);
    chosen.iter().for_each(|&(_, u)| fold_sample(&mut acc, u));
    finite_mean(acc).map(|u| (u, (has_valid && all_v1).then_some(u)))
}

fn pair_ratio(counters: &CounterPairs<'_>, h: usize, q: usize) -> Option<f64> {
    let (mut hits, mut queries, mut ok) = (0.0, 0.0, false);
    for r in counters.values() {
        if let (Some(hv), Some(qv)) = (r[h], r[q]) {
            (hits, queries, ok) = (hits + hv, queries + qv, true);
        }
    }
    let r = (hits > 0.0 && queries > 0.0).then(|| (hits / queries).min(1.0));
    (ok && hits.is_finite() && queries.is_finite()).then(|| r.unwrap_or(0.0))
}

pub(super) fn vllm(text: &str) -> Option<SchedulerLoadSnapshot> {
    let (mut running, mut waiting, mut preemptions, mut hit_rate) = Default::default();
    let (mut kv_rows, mut kv_idx): (Vec<KvRow<'_>>, HashMap<LabelSet<'_>, usize>) =
        Default::default();
    let (mut counters, mut seq) = (CounterPairs::new(), 0usize);

    PromScrape::each_sample(text, |name, labels, value| {
        match name.strip_prefix("vllm:") {
            Some("num_requests_running") => fold_sample(&mut running, value),
            Some("num_requests_waiting") => fold_sample(&mut waiting, value),
            Some("gpu_prefix_cache_hit_rate") => fold_sample(&mut hit_rate, value),
            Some("num_preemptions_total") if value >= 0.0 => {
                fold_sample(&mut preemptions, value + 0.0);
            }
            Some(kv @ ("kv_cache_usage_perc" | "gpu_cache_usage_perc")) => {
                if let Some(key) = labels.and_then(parse_labels) {
                    let side = usize::from(kv == "gpu_cache_usage_perc");
                    let pos = match kv_idx.get(&key) {
                        Some(&pos) => pos,
                        None => {
                            let pos = kv_rows.len();
                            kv_idx.insert(key.clone(), pos);
                            kv_rows.push((key, [(0.0, 0, 0); 2]));
                            pos
                        }
                    };
                    let (sum, count, first) = &mut kv_rows[pos].1[side];
                    if *count == 0 {
                        (*sum, *first) = (value, seq);
                    } else {
                        *sum += value;
                    }
                    *count += 1;
                    seq += 1;
                }
            }
            Some(name) if value >= 0.0 => {
                let idx = match name {
                    "prefix_cache_hits_total" => 0,
                    "prefix_cache_queries_total" => 1,
                    "gpu_prefix_cache_hits_total" => 2,
                    "gpu_prefix_cache_queries_total" => 3,
                    _ => return,
                };
                if let Some(key) = labels.and_then(parse_labels) {
                    let slot = &mut counters.entry(key).or_default()[idx];
                    *slot = Some(slot.map_or(value, |sum| sum + value));
                }
            }
            _ => {}
        }
    });

    let (token_usage, active_token_usage) = kv_usage(kv_rows)?;

    // Cumulative since start (V0 parity; stateless); gRPC uses a 64-sample window.
    let cache_hit_rate = finite_mean(hit_rate)
        .or_else(|| pair_ratio(&counters, 0, 1))
        .or_else(|| pair_ratio(&counters, 2, 3))
        .unwrap_or(0.0);

    let mut values = Vec::new();
    if preemptions.1 > 0 && preemptions.0.is_finite() {
        let [name, unit] = &*PREEMPTIONS_LABELS;
        values.push(NamedValue {
            name: Arc::clone(name),
            unit: Arc::clone(unit),
            value: preemptions.0,
            age_ms: None,
        });
    }

    Some(SchedulerLoadSnapshot {
        num_running_reqs: running.0 as i32,
        num_waiting_reqs: waiting.0 as i32,
        token_usage,
        active_token_usage,
        cache_hit_rate,
        values,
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
}

#[cfg(test)]
mod fold_tests;
