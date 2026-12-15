#![cfg(unix)]

use std::collections::BTreeMap;

use anyhow::Result;
use gateway_e2e::{
    cell, expect, metrics,
    script::{Answer, Seen},
};

#[test]
fn a_difference_needs_every_series_in_the_same_scrape() {
    let page = metrics::parse(
        r#"
picks{policy="stable",worker="a} - b"} 3
picks{policy="stable",worker="b"} 2
picks{policy="next",worker="a"} 1
shadows{kind="agreed"} 3
shadows{kind="other-target"} 2
"#,
    );
    let other = BTreeMap::from([("kind".into(), "other-target".into())]);
    for (name, expected) in [
        ("shadows", Some(2.0)),
        (r#"picks{policy="stable"} - shadows"#, Some(3.0)),
        (r#"picks{worker="a} - b"} - shadows"#, Some(1.0)),
        (r#"shadows{kind="agreed"} - shadows"#, Some(1.0)),
        (r#"picks{} - picks{policy="stable"} - shadows"#, Some(-1.0)),
        (
            r#"picks{policy="stable"} - shadows{kind="agreed"} - shadows"#,
            Some(0.0),
        ),
        (r#"picks{policy="absent"} - shadows"#, None),
        (r#"picks{policy="absent",policy="stable"} - shadows"#, None),
        ("picks{} - missing{} - shadows", None),
        ("picks{} - missing", None),
        ("picks{} - picks", None),
    ] {
        assert_eq!(metrics::sum(&page, name, &other), expected, "{name}");
    }
}

#[test]
fn every_term_checks_and_fills_its_worker_labels() -> Result<()> {
    let parse = |expression: &str| {
        cell::parse(&format!(
            r#"shows: Compare the counts of two workers.
workers: [{{ name: a }}, {{ name: b }}]
script: []
expect:
  - metric:
      name: '{expression}'
      labels: {{ worker: "${{b}}" }}
      is: 3
"#
        ))
    };
    for (expression, reason) in [
        (r#"jobs{worker="${a}",worker="${b}"} - jobs"#, "duplicate"),
        (
            r#"jobs{} - jobs{worker="${b}",worker="${b}"} - jobs"#,
            "duplicate",
        ),
        (
            r#"jobs{worker="${missing}"} - jobs"#,
            "no worker is named `missing`",
        ),
        (
            r#"jobs{} - jobs{worker="${n}"} - jobs"#,
            "no worker is named `n`",
        ),
    ] {
        let Err(error) = parse(expression) else {
            anyhow::bail!("the cell accepted {expression}");
        };
        assert!(
            format!("{error:#}").contains(reason),
            "{expression}: {error:#}"
        );
    }

    let seen = Seen {
        metrics: metrics::parse("jobs{worker=\"http://a\"} 7\njobs{worker=\"http://b\"} 4"),
        ..Seen::default()
    };
    let fill = |value: &str| match value {
        "${a}" => "http://a".to_owned(),
        "${b}" => "http://b".to_owned(),
        other => other.to_owned(),
    };
    for expression in [
        r#"jobs{worker="${a}"} - jobs"#,
        r#"jobs{} - jobs{worker="${b}"} - jobs"#,
    ] {
        let findings = expect::check(&parse(expression)?.expect, &seen, &fill);
        assert!(findings.is_empty(), "{expression}: {findings:?}");
    }
    Ok(())
}

#[test]
fn each_stable_pick_has_one_shadow_and_only_live_picks_reach_workers() -> Result<()> {
    let cell = cell::parse(include_str!(
        "../cells/bindings/canary-and-shadow/cell.yaml"
    ))?;
    let mut mismatches = Vec::new();
    let live = [300, 100, 0];
    let balanced = [150, 150, 0, 0, 0];
    let to_a = ("a", 400, 0);
    let wrong_outcome = Some("other-outcome");
    for (
        [stable, next, twin],
        [agreed, other, outcome, skipped, decode],
        (worker, a, b),
        failure,
    ) in [
        (live, balanced, to_a, None),
        ([245, 155, 0], [122, 123, 0, 0, 0], to_a, None),
        ([349, 51, 0], [175, 174, 0, 0, 0], to_a, None),
        (live, [125, 125, 0, 0, 0], to_a, Some("reads 50,")),
        ([306, 94, 0], [136, 136, 0, 0, 0], to_a, Some("reads 34,")),
        (live, [200, 200, 0, 0, 0], to_a, Some("reads -100,")),
        ([301, 99, 0], balanced, to_a, Some("reads 1,")),
        ([299, 101, 0], balanced, to_a, Some("reads -1,")),
        (live, [149, 151, 0, 0, 0], to_a, Some("reads -2,")),
        (live, [151, 149, 0, 0, 0], to_a, Some("reads 2,")),
        (live, [149, 150, 0, 0, 1], to_a, Some("reads 1,")),
        (live, [140, 140, 20, 0, 0], to_a, wrong_outcome),
        ([315, 85, 0], [157, 149, 9, 0, 0], to_a, wrong_outcome),
        (live, [149, 150, 0, 1, 0], to_a, Some("skipped")),
        (live, balanced, ("a", 401, 0), Some("received 401")),
        (live, balanced, ("a", 400, 1), Some("received 1")),
        (live, balanced, ("a", 399, 1), Some("received 399")),
        (live, balanced, ("b", 400, 0), Some("served 0")),
        ([300, 99, 1], balanced, to_a, Some("reads 1,")),
        ([300, 99, 0], balanced, to_a, Some("reads 399,")),
        ([300, 101, 0], balanced, to_a, Some("reads 401,")),
        ([244, 156, 0], [122, 122, 0, 0, 0], to_a, Some("reads 156,")),
        ([350, 50, 0], [175, 175, 0, 0, 0], to_a, Some("reads 50,")),
    ] {
        let page = format!(
            r#"
smg_worker_selection_total{{policy="stable"}} {stable}
smg_worker_selection_total{{policy="next"}} {next}
smg_worker_selection_total{{policy="twin"}} {twin}
smg_policy_shadow_decisions_total{{binding="0",side="single",kind="agreed"}} {agreed}
smg_policy_shadow_decisions_total{{binding="0",side="single",kind="other-target"}} {other}
smg_policy_shadow_decisions_total{{binding="0",side="single",kind="other-outcome"}} {outcome}
smg_policy_shadow_decisions_total{{binding="0",side="single",kind="skipped"}} {skipped}
smg_policy_shadow_decisions_total{{binding="0",side="decode",kind="agreed"}} {decode}
smg_router_request_body_path_total{{path="buffered"}} 400
"#
        );
        let answer = Answer {
            status: 200,
            worker: Some(worker.into()),
            ..Answer::default()
        };
        let seen = Seen {
            answers: BTreeMap::from([("chats".into(), vec![answer; 400])]),
            received: BTreeMap::from([("a".into(), a), ("b".into(), b)]),
            metrics: metrics::parse(&page),
            ..Seen::default()
        };
        let findings = expect::check(&cell.expect, &seen, &str::to_owned);
        let matches = match failure {
            Some(rule) => findings.iter().any(|finding| finding.contains(rule)),
            None => findings.is_empty(),
        };
        if !matches {
            mismatches.push(format!(
                "expected {failure:?} with answers from {worker}, receipts {a}/{b} and {page}, got {findings:?}"
            ));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    Ok(())
}
