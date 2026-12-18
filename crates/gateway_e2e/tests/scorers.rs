#![cfg(unix)]

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

use anyhow::{bail, Context, Result};
use gateway_e2e::cell::{self, Condition, ReportRead, Step, Until};
use serde_json::Value;

#[test]
fn each_load_cell_gives_b_a_strict_lead_before_its_queue_counts() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let cases: &[(&str, &[&str])] = &[("resident-work", &["a"]), ("least-cost", &["a", "c"])];
    for &(name, peers) in cases {
        let loaded = cell::load(&root, &root.join(name))?;
        let [setup @ .., Step::Send(pin), Step::Send(burst)] = loaded.cell.script.as_slice() else {
            bail!("{name} starts the burst with no request in flight");
        };
        let [before @ .., Step::StateLoad(target), Step::Until(_)] = setup else {
            bail!("{name} must set b's queue last");
        };
        let read: BTreeSet<_> = before
            .iter()
            .filter_map(|step| match step {
                Step::Until(Until {
                    condition: Condition::ReportRead(ReportRead::Worker(read)),
                    ..
                }) => Some(read.worker.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            read,
            peers.iter().copied().collect::<BTreeSet<_>>(),
            "{name}"
        );
        assert_eq!(target.worker, "b", "{name}");
        assert!(pin.open && pin.to.is_none() && pin.count == 1, "{name}");
        assert_eq!(pin.headers["x-pin"], "b", "{name}");
        assert!(
            burst.to.is_none() && burst.headers.is_empty() && !burst.at_once.together(),
            "{name}"
        );
        assert_eq!(burst.count, 10, "{name}");

        let spec: Value = serde_yaml::from_slice(&loaded.spec_text)?;
        let scores = &spec["profiles"]["default"]["score"];
        let cost = &scores[0]["least-cost"];
        let terms = &cost["terms"];
        let price = terms["load.queued"].as_i64().context("queue price")?;
        assert!(price > 0, "{name}");
        assert_eq!(terms["candidate.in_flight"], -price, "{name}");
        if name == "resident-work" {
            assert_eq!(target.load["num_waiting_reqs"], 1);
            assert!(cost["weight"].as_u64().context("queue weight")? > 1);
            assert_eq!(scores[1]["resident-work"]["request_tokens"], 0);
        }
    }
    Ok(())
}

#[test]
fn dropping_any_one_cost_term_or_using_active_kv_changes_the_winner() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let loaded = cell::load(&root, &root.join("least-cost"))?;
    let spec: Value = serde_yaml::from_slice(&loaded.spec_text)?;
    let terms = &spec["profiles"]["default"]["score"][0]["least-cost"]["terms"];
    let price = terms["load.queued"].as_i64().context("queue price")?;
    let credit = terms["candidate.in_flight"].as_i64().context("credit")?;
    assert_eq!(terms["load.kv_usage_permille"], 1);

    let mut costs = HashMap::new();
    let permille = |ratio: f64| (ratio * 1000.0).round() as i64;
    for step in &loaded.cell.script {
        let Step::StateLoad(state) = step else {
            continue;
        };
        let load = &state.load;
        let queue = price * load["num_waiting_reqs"].as_i64().context("queue")?;
        let local = if state.worker == "b" { credit } else { 0 };
        let kv = permille(load["token_usage"].as_f64().context("total KV")?);
        let active = load
            .get("active_token_usage")
            .and_then(Value::as_f64)
            .map_or(kv, permille);
        let net = queue + local;
        costs.insert(
            state.worker.as_str(),
            [net + kv, net + active, net, kv + local, queue + kv],
        );
    }
    // Full price, active KV instead, then dropping KV, queue depth or credit.
    assert_eq!(
        costs,
        HashMap::from([
            ("a", [900, 100, 0, 900, 900]),
            ("b", [600, 600, 400, 100, 700]),
            ("c", [650, 650, 600, 50, 650]),
        ])
    );
    Ok(())
}

/// The runner's tolerance on a metric's value (`SAME` in `src/metrics.rs`).
const RUNNER_TOLERANCE: f64 = 1e-9;

/// No report the engine may still hold in a newly stated one's place meets a load-limit wait.
#[test]
fn each_load_limit_wait_holds_only_on_every_newly_stated_report() -> Result<()> {
    // The load field each metric sums, and what a worker reports of it before
    // its first statement: idle, or with its one setup request running.
    let summed: &[(&str, &str, &[u64])] = &[
        ("load.running", "num_running_reqs", &[0, 1]),
        ("load.queued", "num_waiting_reqs", &[0]),
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let mut waits = 0;
    let mut faults = Vec::new();
    for dir in cell::find(&root)? {
        let loaded = cell::load(&root, &dir)?;
        let name = &loaded.name;
        let spec: Value = serde_yaml::from_slice(&loaded.spec_text)?;
        let limit = &spec["admissions"]["setup"]["load_limits"]["single"][0];
        let Some(metric) = limit["metrics"][0]["name"].as_str() else {
            continue;
        };
        let &(_, field, unstated) = summed
            .iter()
            .find(|(summing, ..)| *summing == metric)
            .with_context(|| format!("{name} sums {metric}"))?;
        let workers = loaded.cell.workers.len() as f64;
        let per_worker = limit["limit"].as_f64().context("the limit")?;
        let mut stated: BTreeMap<&str, u64> = BTreeMap::new();
        let mut earlier: BTreeMap<&str, BTreeSet<u64>> = BTreeMap::new();
        for step in &loaded.cell.script {
            match step {
                Step::StateLoad(state) => {
                    let value = state
                        .load
                        .get(field)
                        .and_then(Value::as_u64)
                        .with_context(|| format!("{name} states no {field}"))?;
                    let replaced = stated
                        .insert(&state.worker, value)
                        .map_or_else(|| unstated.to_vec(), |old| vec![old]);
                    earlier.entry(&state.worker).or_default().extend(replaced);
                }
                Step::Until(Until {
                    condition: Condition::Metric(wait),
                    ..
                }) if wait.name.contains("load_limit_use_ratio") => {
                    waits += 1;
                    let is = wait.is.context("the wait's value")?;
                    let sum: u64 = stated.values().sum();
                    let reads = workers - sum as f64 / (per_worker * workers);
                    if (reads - is).abs() > RUNNER_TOLERANCE {
                        faults.push(format!("{name}: {is} is no sum of {sum}"));
                    }
                    // Each sum the engine may read, and whether it holds an earlier report.
                    let mut readable = vec![(sum, false)];
                    for (worker, values) in &earlier {
                        let now = stated[worker];
                        readable = readable
                            .iter()
                            .flat_map(|&(total, old)| {
                                values
                                    .iter()
                                    .map(move |&value| (total - now + value, true))
                                    .chain([(total, old)])
                            })
                            .collect();
                    }
                    if readable.iter().any(|&(total, old)| old && total == sum) {
                        faults.push(format!(
                            "{name}: the wait at {is} holds on an earlier report"
                        ));
                    }
                    earlier.clear();
                }
                _ => {}
            }
        }
    }
    assert!(waits >= 18, "{waits} waits found");
    assert!(faults.is_empty(), "{faults:#?}");
    Ok(())
}

#[test]
fn every_scorer_cell_lists_at_least_one_not_under_spec() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let dirs = cell::find(&root)?;
    assert!(!dirs.is_empty(), "no scorer cells found");
    for dir in dirs {
        let loaded = cell::load(&root, &dir)?;
        assert!(
            loaded.cell.not_under_files().next().is_some(),
            "scorer cell `{}` lists no `not_under` neighbouring spec",
            loaded.name
        );
    }
    Ok(())
}
