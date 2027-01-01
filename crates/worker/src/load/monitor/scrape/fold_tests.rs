use std::{
    collections::HashMap,
    fmt::Write,
    mem::{needs_drop, size_of, size_of_val},
};

use super::*;
use crate::health::overload::{OverloadThresholds, DEFAULT_TOKEN_USAGE_CEILING};

fn vec_oracle(text: &str) -> HashMap<&str, Vec<f64>> {
    let mut samples: HashMap<&str, Vec<f64>> = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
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
        if !value.is_finite() {
            continue;
        }
        let name = head.split('{').next().unwrap_or(head).trim();
        samples.entry(name).or_default().push(value);
    }
    samples
}

fn assert_matches_vec_oracle(text: &str, absent: &[&str]) {
    let oracle = vec_oracle(text);
    let scraped = PromScrape::parse(text);
    assert_eq!(scraped.samples.len(), oracle.len());
    for (&name, values) in &oracle {
        let expected_sum: f64 = values.iter().sum();
        let expected_mean = expected_sum / values.len() as f64;
        assert!(scraped.has(name), "missing metric {name}");
        assert_eq!(
            scraped.sum(name).to_bits(),
            expected_sum.to_bits(),
            "sum bit mismatch for {name}"
        );
        assert_eq!(
            scraped.mean(name).to_bits(),
            expected_mean.to_bits(),
            "mean bit mismatch for {name}"
        );
    }
    for &name in absent {
        assert!(!oracle.contains_key(name));
        assert!(!scraped.has(name), "unexpected presence for {name}");
        assert_eq!(scraped.sum(name).to_bits(), 0.0_f64.to_bits());
        assert_eq!(scraped.mean(name).to_bits(), 0.0_f64.to_bits());
    }
}

fn assert_copy_values<V: Copy>(_: &HashMap<&str, V>) {
    assert!(!needs_drop::<V>());
}

fn build_multi_rank_exposition(prefix: &str, extra_metrics: usize, ranks: usize) -> String {
    let mut body = String::with_capacity((extra_metrics + 8) * ranks * 96);
    for rank in 0..ranks {
        let running = (rank + 1) as f64;
        let waiting = (rank * 2) as f64;
        let usage = (rank as f64 + 1.0) * 0.075;
        let hit = 0.25 + rank as f64 * 0.05;
        let throughput = 100.0 + rank as f64 * 12.5;
        let util = 0.4 + rank as f64 * 0.05;
        if prefix == "vllm:" {
            let _ = writeln!(
                body,
                "# HELP vllm:num_requests_running Running requests\n\
                 vllm:num_requests_running{{model_name=\"llama 70b\",dp_rank=\"{rank}\"}} {running}\n\
                 vllm:num_requests_waiting{{model_name=\"llama 70b\",dp_rank=\"{rank}\"}} {waiting}\n\
                 vllm:gpu_cache_usage_perc{{model_name=\"llama 70b\",dp_rank=\"{rank}\"}} {usage} 1719849600000\n\
                 vllm:gpu_prefix_cache_hit_rate{{model_name=\"llama 70b\",dp_rank=\"{rank}\"}} {hit}"
            );
        } else {
            let _ = writeln!(
                body,
                "# TYPE {prefix}token_usage gauge\n\
                 {prefix}num_running_reqs{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {running}\n\
                 {prefix}num_queue_reqs{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {waiting}\n\
                 {prefix}token_usage{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {usage}\n\
                 {prefix}gen_throughput{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {throughput}\n\
                 {prefix}cache_hit_rate{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {hit}\n\
                 {prefix}utilization{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {util}"
            );
        }
    }
    for metric in 0..extra_metrics {
        let _ = writeln!(body, "# HELP {prefix}extra_{metric} synthetic gauge");
        let _ = writeln!(body, "# TYPE {prefix}extra_{metric} gauge");
        for rank in 0..ranks {
            let val = ((metric % 17) as f64 + 0.125) * (rank as f64 + 1.0) * 0.1;
            let _ = writeln!(
                body,
                "{prefix}extra_{metric}{{model=\"llama 70b\",dp_rank=\"{rank}\"}} {val}"
            );
        }
    }
    body
}

#[test]
fn empty_comment_only_and_malformed_bodies_match_vec_oracle() {
    for body in [
        "",
        "   \n\t\n",
        "# HELP a doc\n# TYPE a gauge\n",
        "no_value\nwith_labels{a=\"1\"}\nbad_float{a=\"1\"} nope\n",
    ] {
        assert_matches_vec_oracle(body, &["a", "no_value", "with_labels", "bad_float"]);
    }
}

#[test]
fn single_signed_zero_negative_and_overflow_samples_match_vec_oracle_bits() {
    let body = format!(
        "one 42.25\n\
         neg_zero_one -0.0\n\
         neg_zero_two -0.0\n\
         neg_zero_two -0.0\n\
         signed -3.5\n\
         signed 1.25\n\
         subnormal {sub}\n\
         subnormal {sub}\n\
         overflow_pos {max}\n\
         overflow_pos {max}\n\
         overflow_neg {min}\n\
         overflow_neg {min}\n",
        sub = f64::MIN_POSITIVE / 2.0,
        max = f64::MAX,
        min = f64::MIN,
    );
    assert_matches_vec_oracle(&body, &["absent"]);
    let scraped = PromScrape::parse(&body);
    assert_eq!(scraped.sum("neg_zero_one").to_bits(), (-0.0_f64).to_bits());
    assert_eq!(scraped.mean("neg_zero_two").to_bits(), (-0.0_f64).to_bits());
    assert_eq!(scraped.sum("signed"), -2.25);
    assert_eq!(scraped.mean("signed"), -1.125);
    assert_eq!(scraped.sum("overflow_pos"), f64::INFINITY);
    assert_eq!(scraped.mean("overflow_pos"), f64::INFINITY);
    assert_eq!(scraped.sum("overflow_neg"), f64::NEG_INFINITY);
}

#[test]
fn non_associative_summation_order_matches_vec_oracle_bits() {
    let body = "\
        big_first{r=\"0\"} 1e16\n\
        big_first{r=\"1\"} 1.0\n\
        big_first{r=\"2\"} 1.0\n\
        small_first{r=\"0\"} 1.0\n\
        small_first{r=\"1\"} 1.0\n\
        small_first{r=\"2\"} 1e16\n\
        decimals{r=\"0\"} 0.1\n\
        decimals{r=\"1\"} 0.2\n\
        decimals{r=\"2\"} 0.3\n\
        decimals{r=\"3\"} 0.7\n\
        cancel_a{r=\"0\"} -1e16\n\
        cancel_a{r=\"1\"} 1e16\n\
        cancel_a{r=\"2\"} 0.25\n\
        cancel_b{r=\"0\"} 0.25\n\
        cancel_b{r=\"1\"} -1e16\n\
        cancel_b{r=\"2\"} 1e16\n";
    assert_matches_vec_oracle(body, &["missing"]);
    let scraped = PromScrape::parse(body);
    assert_ne!(
        scraped.sum("big_first").to_bits(),
        scraped.sum("small_first").to_bits()
    );
    assert_ne!(
        scraped.sum("cancel_a").to_bits(),
        scraped.sum("cancel_b").to_bits()
    );
}

#[test]
fn non_finite_and_invalid_samples_are_excluded_from_count_and_presence() {
    let body = "\
        mixed{dp=\"0\"} NaN\n\
        mixed{dp=\"1\"} 2.0\n\
        mixed{dp=\"2\"} +Inf\n\
        mixed{dp=\"3\"} 6.0\n\
        mixed{dp=\"4\"} -Inf\n\
        mixed{dp=\"5\"} garbage\n\
        only_nan{dp=\"0\"} NaN\n\
        only_nan{dp=\"1\"} -NaN\n\
        only_inf{dp=\"0\"} +Inf\n\
        only_inf{dp=\"1\"} -Inf\n";
    assert_matches_vec_oracle(body, &["only_nan", "only_inf", "never_seen"]);
    let scraped = PromScrape::parse(body);
    assert_eq!(scraped.sum("mixed"), 8.0);
    assert_eq!(scraped.mean("mixed"), 4.0);
}

#[test]
fn large_multi_rank_vllm_and_sglang_expositions_match_vec_oracle() {
    let vllm_body = build_multi_rank_exposition("vllm:", 196, 8);
    assert_matches_vec_oracle(&vllm_body, &["vllm:kv_cache_usage_perc", "vllm:unknown"]);
    let vllm_snap = vllm(&vllm_body).expect("vllm gauge present");
    let vllm_oracle = vec_oracle(&vllm_body);
    assert_eq!(vllm_snap.num_running_reqs, 36);
    assert_eq!(vllm_snap.num_waiting_reqs, 56);
    assert_eq!(
        vllm_snap.token_usage.to_bits(),
        (vllm_oracle["vllm:gpu_cache_usage_perc"].iter().sum::<f64>() / 8.0).to_bits()
    );
    assert_eq!(
        vllm_snap.cache_hit_rate.to_bits(),
        (vllm_oracle["vllm:gpu_prefix_cache_hit_rate"]
            .iter()
            .sum::<f64>()
            / 8.0)
            .to_bits()
    );

    for prefix in ["sglang:", "sglang_"] {
        let sg_body = build_multi_rank_exposition(prefix, 194, 8);
        assert_matches_vec_oracle(&sg_body, &["sglang:unknown", "sglang_unknown"]);
        let sg_snap = sglang(&sg_body).expect("sglang gauge present");
        let sg_oracle = vec_oracle(&sg_body);
        assert_eq!(sg_snap.num_running_reqs, 36);
        assert_eq!(sg_snap.num_waiting_reqs, 56);
        assert_eq!(
            sg_snap.token_usage.to_bits(),
            (sg_oracle[format!("{prefix}token_usage").as_str()]
                .iter()
                .sum::<f64>()
                / 8.0)
                .to_bits()
        );
        assert_eq!(
            sg_snap.gen_throughput.to_bits(),
            (sg_oracle[format!("{prefix}gen_throughput").as_str()]
                .iter()
                .sum::<f64>()
                / 8.0)
                .to_bits()
        );
        assert_eq!(
            sg_snap.cache_hit_rate.to_bits(),
            (sg_oracle[format!("{prefix}cache_hit_rate").as_str()]
                .iter()
                .sum::<f64>()
                / 8.0)
                .to_bits()
        );
        assert_eq!(
            sg_snap.utilization.to_bits(),
            (sg_oracle[format!("{prefix}utilization").as_str()]
                .iter()
                .sum::<f64>()
                / 8.0)
                .to_bits()
        );
    }

    let mut sixteen_ranks = String::new();
    for rank in 0..16 {
        let usage = if rank < 8 { 0.6 } else { 1.0 };
        let _ = writeln!(
            sixteen_ranks,
            "vllm:gpu_cache_usage_perc{{model_name=\"m\",dp_rank=\"{rank}\"}} {usage}"
        );
    }
    let sixteen_oracle = vec_oracle(&sixteen_ranks);
    let sixteen_snap = vllm(&sixteen_ranks).expect("16-rank legacy gauge present");
    assert_eq!(
        sixteen_snap.token_usage.to_bits(),
        (sixteen_oracle["vllm:gpu_cache_usage_perc"]
            .iter()
            .sum::<f64>()
            / 16.0)
            .to_bits()
    );
    assert_eq!(sixteen_snap.token_usage.to_bits(), 0.8_f64.to_bits());
    let thresholds = OverloadThresholds {
        waiting_requests: None,
        token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
    };
    assert!(thresholds.is_overloaded(&single_rank(sixteen_snap)));

    let prepended_legacy = "\
vllm:gpu_cache_usage_perc{dp_rank=\"3\"} 0.5
vllm:kv_cache_usage_perc{dp_rank=\"0\"} 0.9
vllm:kv_cache_usage_perc{dp_rank=\"1\"} 0.9
vllm:kv_cache_usage_perc{dp_rank=\"2\"} 0.9
vllm:kv_cache_usage_perc{dp_rank=\"3\"} 0.5
";
    let prepended_snap = vllm(prepended_legacy).expect("v1 gauge overrides prepended legacy");
    assert_eq!(prepended_snap.token_usage.to_bits(), 0.8_f64.to_bits());
    assert_eq!(prepended_snap.active_token_usage, Some(0.8));
    assert!(thresholds.is_overloaded(&single_rank(prepended_snap)));

    let mut many_series = String::new();
    for i in 0..2_000 {
        let _ = writeln!(
            many_series,
            "vllm:kv_cache_usage_perc{{dp_rank=\"{i}\"}} 0.5\n\
             vllm:gpu_cache_usage_perc{{dp_rank=\"{i}\",model_name=\"m\"}} 0.25"
        );
    }
    let many_snap = vllm(&many_series).expect("2000-series scrape pairs cleanly");
    assert_eq!(many_snap.token_usage, 0.5);
    assert_eq!(many_snap.active_token_usage, Some(0.5));

    let mut wide_labels = String::new();
    for i in 0..5_000 {
        let _ = write!(wide_labels, ",k{i:04}=\"1\"");
    }
    let wide = format!(
        "vllm:kv_cache_usage_perc{{dp_rank=\"0\"{wide_labels}}} 0.85\n\
         vllm:gpu_cache_usage_perc{{dp_rank=\"0\"{wide_labels},model_name=\"m\"}} 0.15\n"
    );
    let wide_snap = vllm(&wide).expect("wide label set pairs in linear time");
    assert_eq!(wide_snap.token_usage, 0.85);
    assert_eq!(wide_snap.active_token_usage, Some(0.85));
}

#[test]
fn folded_entries_are_copy_and_hold_no_per_metric_heap_buffer() {
    let body = build_multi_rank_exposition("vllm:", 196, 8);
    let scraped = PromScrape::parse(&body);
    assert_eq!(scraped.samples.len(), 200);
    // Compile-time pin: map values stay Copy (no per-metric Vec or heap owner).
    assert_copy_values(&scraped.samples);
    let text_range = body.as_bytes().as_ptr_range();
    for (name, entry) in &scraped.samples {
        assert!(text_range.contains(&name.as_ptr()));
        assert_eq!(size_of_val(entry), size_of::<f64>() + size_of::<usize>());
    }
}
