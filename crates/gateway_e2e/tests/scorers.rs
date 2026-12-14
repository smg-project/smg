#![cfg(unix)]

use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

use anyhow::{bail, Context, Result};
use gateway_e2e::cell::{self, Bound, Condition, Expectation, ReportRead, Step, Until};
use serde_json::Value;

#[test]
fn each_load_cell_has_a_final_probe_that_requires_worker_reports() -> Result<()> {
    // The burst tolerates an older snapshot. Omitting reports must change the probe's winner.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let cases = [
        ("resident-work", &["a"][..], "b"),
        ("least-cost", &["a", "c"][..], "c"),
    ];
    for (name, peers, reported) in cases {
        let loaded = cell::load(&root, &root.join(name))?;
        let [setup @ .., Step::Send(pin), Step::Send(burst), Step::Send(probe)] =
            loaded.cell.script.as_slice()
        else {
            bail!("{name} must probe reported load after the burst");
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
        assert_answers(&loaded.cell, &burst.name, "b", 10)?;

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
        assert!(
            probe.count == 1 && probe.to.is_none() && !probe.open,
            "{name}"
        );
        assert_answers(&loaded.cell, &probe.name, reported, 1)?;
        assert_eq!(probe.headers["x-score"], "reported", "{name}");
        let scores = &spec["profiles"]["reported"]["score"];
        assert_eq!(scores.as_array().context("report probe scorers")?.len(), 1);
        if name == "resident-work" {
            assert_eq!(scores[0]["resident-work"]["request_tokens"], 0);
            let a = before
                .iter()
                .find_map(|step| match step {
                    Step::StateLoad(state) if state.worker == "a" => Some(&state.load),
                    _ => None,
                })
                .context("resident tokens on a")?;
            let a = a["num_resident_tokens"]
                .as_u64()
                .context("resident tokens on a")?;
            let b = target.load["num_resident_tokens"]
                .as_u64()
                .context("resident tokens on b")?;
            assert!(a > b + u64::from(pin.count + burst.count) * 1024);
        } else {
            assert_eq!(scores[0]["least-cost"]["unreported"], "missing-as-zero");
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
    let reported = &spec["profiles"]["reported"]["score"][0]["least-cost"]["terms"];
    let price = terms["load.queued"].as_i64().context("queue price")?;
    let credit = terms["candidate.in_flight"].as_i64().context("credit")?;
    assert_eq!(terms["load.kv_usage_permille"], 1);
    assert_eq!(reported["load.queued"], price);
    assert_eq!(reported["candidate.in_flight"], credit);
    assert_eq!(reported["load.kv_usage_permille"], 1);
    let token_price = reported["load.resident_tokens"]
        .as_i64()
        .context("resident token price")?;

    let mut costs = HashMap::new();
    let mut probe_costs = HashMap::new();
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
        let resident = token_price
            * load["num_resident_tokens"]
                .as_i64()
                .context("resident tokens")?;
        probe_costs.insert(
            state.worker.as_str(),
            [net + kv + resident, net + resident, local],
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
    assert_eq!(
        probe_costs,
        HashMap::from([
            ("a", [900, 0, 0]),
            ("b", [1600, 1400, -100]),
            ("c", [650, 600, 0])
        ]),
    );
    Ok(())
}

#[test]
fn each_session_probe_distinguishes_distinct_keys_from_request_counts() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let loaded = cell::load(&root, &root.join("fewest-sessions"))?;
    let [Step::Send(shared), Step::Send(keyless), Step::Send(first), Step::Send(distinct), Step::Send(later)] =
        loaded.cell.script.as_slice()
    else {
        bail!("fewest-sessions must probe before and after the distinct keys arrive");
    };
    assert!(shared.open && keyless.open && distinct.open);
    assert_eq!(shared.headers["x-pin"], "a");
    assert_eq!(shared.headers["x-smg-routing-key"], "talk-1");
    assert!(keyless.headers.is_empty());
    assert_eq!(distinct.headers["x-pin"], "b");
    assert_eq!(distinct.headers["x-smg-routing-key"], "visit-${n}");
    let cases = [
        (first, [1, 0], [shared.count, keyless.count], "b"),
        (
            later,
            [1, distinct.count],
            [shared.count, distinct.count],
            "a",
        ),
    ];
    for (probe, [sessions_a, sessions_b], [wrong_a, wrong_b], worker) in cases {
        let order = sessions_a.cmp(&sessions_b);
        assert_ne!(order, std::cmp::Ordering::Equal, "{}", probe.name);
        assert_eq!(order, wrong_b.cmp(&wrong_a), "{}", probe.name);
        assert_answers(&loaded.cell, &probe.name, worker, 6)?;
    }
    Ok(())
}

fn assert_answers(cell: &cell::Cell, probe: &str, worker: &str, count: u64) -> Result<()> {
    let answers = cell
        .expect
        .iter()
        .find_map(|entry| match &entry.expectation {
            Expectation::Answers(answers) if answers.of == probe => Some(&answers.worker),
            _ => None,
        })
        .with_context(|| format!("{probe} must check the serving worker"))?;
    assert_eq!(
        answers.get(worker),
        Some(&Bound::exactly(count)),
        "{probe}: {worker}"
    );
    Ok(())
}

fn permille(ratio: f64) -> i64 {
    (ratio * 1000.0).round() as i64
}
