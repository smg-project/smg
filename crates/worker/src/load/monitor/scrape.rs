//! A table answers `None` for a body without the KV-usage gauge: `token_usage` would default to
//! `0.0` and make an engine of unknown pressure look idle.

use std::collections::HashMap;

use crate::worker::{LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse};

type LabelKey<'a> = Vec<(&'a str, &'a str)>;

pub(super) struct PromScrape<'a> {
    samples: HashMap<&'a str, (f64, usize)>,
    vllm_waiting: HashMap<LabelKey<'a>, (f64, f64)>,
    vllm_waiting_unmatched: f64,
}

fn parse_labels(head: &str) -> Option<(LabelKey<'_>, Option<&str>)> {
    let Some((_, rest)) = head.split_once('{') else {
        return Some((Vec::new(), None));
    };
    let mut rest = rest.strip_suffix('}')?.trim();
    let mut labels = Vec::new();
    let mut reason = None;
    while !rest.is_empty() {
        let (key, after_eq) = rest.split_once('=')?;
        let key = key.trim();
        if key.is_empty() {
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
        if key == "reason" {
            reason = Some(value);
        } else {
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
    pub(super) fn parse(text: &'a str) -> Self {
        let mut samples: HashMap<&'a str, (f64, usize)> = HashMap::new();
        let mut vllm_waiting: HashMap<LabelKey<'a>, (f64, f64)> = HashMap::new();
        let mut vllm_waiting_unmatched = 0.0;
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
            match name {
                "vllm:num_requests_waiting" => match parse_labels(head) {
                    Some((labels, _)) => vllm_waiting.entry(labels).or_default().0 += value,
                    None => vllm_waiting_unmatched += value.max(0.0),
                },
                "vllm:num_requests_waiting_by_reason" if value > 0.0 => {
                    if let Some((labels, Some("deferred"))) = parse_labels(head) {
                        vllm_waiting.entry(labels).or_default().1 += value;
                    }
                }
                _ => {}
            }
            samples
                .entry(name)
                .and_modify(|entry| {
                    entry.0 += value;
                    entry.1 += 1;
                })
                .or_insert((value, 1));
        }
        Self {
            samples,
            vllm_waiting,
            vllm_waiting_unmatched,
        }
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

pub(super) fn vllm(text: &str) -> Option<SchedulerLoadSnapshot> {
    let m = PromScrape::parse(text);
    let kv_usage = ["vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"]
        .into_iter()
        .find(|name| m.has(name))?;
    let waiting = m
        .vllm_waiting
        .values()
        .fold(m.vllm_waiting_unmatched, |acc, &(waiting, deferred)| {
            acc + (waiting - deferred).max(0.0)
        });
    Some(SchedulerLoadSnapshot {
        num_running_reqs: m.sum("vllm:num_requests_running") as i32,
        num_waiting_reqs: waiting as i32,
        token_usage: m.mean(kv_usage),
        cache_hit_rate: m.mean("vllm:gpu_prefix_cache_hit_rate"),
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
}

#[cfg(test)]
mod fold_tests;
