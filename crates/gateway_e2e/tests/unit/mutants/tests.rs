use std::{env, fs, future::ready, os::unix::fs::symlink, path::PathBuf, thread};

use serde_json::json;

use super::*;
use crate::{
    bed::Programs,
    cell::{self, Mutant, CELL_FILE, SPEC_FILE},
    http,
};

fn mutant(yaml: &str) -> Mutant {
    serde_yaml::from_str(yaml).unwrap()
}

fn cell_at(cells: &Path, name: &str, spec: &str, extra: &str) -> Loaded {
    let dir = cells.join(name);
    fs::create_dir_all(&dir).unwrap();
    let cell_file = format!(
        "
shows: A cell.
{extra}
workers: [{{ name: only }}]
script: [{{ send: {{ as: one }} }}]
expect: [{{ answers: {{ of: one, status: 200 }} }}]
"
    );
    fs::write(dir.join(CELL_FILE), cell_file).unwrap();
    fs::write(dir.join(SPEC_FILE), spec).unwrap();
    cell::load(cells, &dir).unwrap()
}

fn stand_ins(out: PathBuf) -> Settings {
    Settings {
        programs: Programs {
            gateway: PathBuf::from("true"),
            mock_worker: PathBuf::from("true"),
            controller: Some(PathBuf::from("true")),
        },
        out,
        jobs: 1,
    }
}

fn built_programs() -> Option<Programs> {
    let here = env::current_exe().ok()?;
    let profile = here
        .ancestors()
        .find(|dir| dir.join("smg").is_file() && dir.join("mock-worker").is_file())?;
    Some(Programs {
        gateway: profile.join("smg"),
        mock_worker: profile.join("mock-worker"),
        controller: None,
    })
}

#[test]
fn a_spec_patch_updates_removes_and_replaces_values() {
    let base = b"
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy]
    score: [least-load]
    pick: best
bindings:
  - match: { model: '*' }
    profile: default
    shadow: default
";
    let remove_and_update = mutant(
        "
name: pick-round-robin
spec:
  profiles:
    default:
      score: null
      pick: round-robin
  bindings:
    - match: { model: '*' }
      profile: default
",
    );
    let patched = remove_and_update.patch_spec(base).unwrap();
    let value: serde_json::Value = serde_yaml::from_slice(&patched).unwrap();
    assert_eq!(value["apiVersion"], "smg.policy/v1");
    assert_eq!(value["profiles"]["default"]["filter"], json!(["healthy"]));
    assert!(value["profiles"]["default"].get("score").is_none());
    assert_eq!(value["profiles"]["default"]["pick"], "round-robin");
    assert!(value["bindings"][0].get("shadow").is_none());

    let scalar_to_map = mutant(
        "
name: sampled-best
spec:
  profiles:
    default:
      pick: { best: { sample: 2 } }
",
    );
    let patched = scalar_to_map.patch_spec(base).unwrap();
    let value: serde_json::Value = serde_yaml::from_slice(&patched).unwrap();
    assert_eq!(
        value["profiles"]["default"]["pick"],
        json!({ "best": { "sample": 2 } })
    );

    let map_to_scalar = mutant(
        "
name: plain-pick
spec:
  profiles:
    default:
      pick: passthrough
",
    );
    let patched = map_to_scalar.patch_spec(&patched).unwrap();
    let value: serde_json::Value = serde_yaml::from_slice(&patched).unwrap();
    assert_eq!(value["profiles"]["default"]["pick"], "passthrough");
}

#[test]
fn a_spec_patch_that_does_nothing_or_deletes_an_absent_key_is_refused() {
    let base = b"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: best
";
    let cases = [
        (
            base.as_slice(),
            "name: same\nspec:\n  profiles:\n    default:\n      pick: best\n",
            "leaves `spec.yaml` unchanged",
        ),
        (
            base.as_slice(),
            "name: typo-null\nspec:\n  profiles:\n    default:\n      scores: null\n",
            "`spec.profiles.default.scores` is null, and `spec.yaml` has no such key",
        ),
        (
            base.as_slice(),
            "name: nested-null\nspec:\n  profiles:\n    missing:\n      score: null\n",
            "`spec.profiles.missing.score` is null, and `spec.yaml` has no such key",
        ),
        (
            base.as_slice(),
            "name: empty-nested\nspec:\n  profiles:\n    default: {}\n",
            "`spec.profiles.default` is an empty map and changes nothing",
        ),
        (
            b"apiVersion: smg.policy/v1\nprofiles:\n  a: 1\n  a: 2\n".as_slice(),
            "name: fix\nspec:\n  apiVersion: v2\n",
            "the key `a` is written twice",
        ),
        (
            b"- not\n- a-map\n".as_slice(),
            "name: fix\nspec:\n  apiVersion: v2\n",
            "`spec.yaml` is no mapping",
        ),
    ];
    for (spec, yaml, expected) in cases {
        let got = format!("{:#}", mutant(yaml).patch_spec(spec).unwrap_err());
        assert!(got.contains(expected), "{yaml}: {got}");
    }

    let huge = format!(
        "name: huge\nspec:\n  pad: \"{}\"\n",
        "x".repeat(128 * 1024 + 1)
    );
    let got = format!("{:#}", mutant(&huge).patch_spec(base).unwrap_err());
    assert!(got.contains("over 131072 bytes"), "{got}");
}

#[test]
fn plan_splits_mutated_and_unmutated_cells_and_counts_not_under_as_covered() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let not_under_dir = cells.join("scorers/neighbor");
    fs::create_dir_all(&not_under_dir).unwrap();
    fs::write(
        not_under_dir.join("other.yaml"),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: random\n",
    )
    .unwrap();
    let loaded = vec![
        cell_at(
            &cells,
            "plans/two",
            spec,
            "mutants:\n  - name: first\n    spec: { profiles: { rr: { pick: passthrough } } }\n  - name: second\n    spec: { profiles: { rr: { pick: random } } }",
        ),
        cell_at(
            &cells,
            "plans/plain",
            spec,
            "controller: { replicas: [lead] }",
        ),
        cell_at(
            &cells,
            "scorers/neighbor",
            spec,
            "not_under: [{ file: other.yaml }]",
        ),
        cell_at(
            &cells,
            "plans/one",
            spec,
            "controller: { replicas: [lead] }\nmutants:\n  - name: swap\n    spec: { profiles: { rr: { pick: passthrough } } }",
        ),
    ];

    let all = plan(&loaded, &[]).unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(all.mutated_cells, 2);
    assert_eq!(all.cells, 4);
    assert_eq!(all.unmutated, ["plans/plain"]);
    assert!(all.states_controller());

    let no_ctrl = plan(
        &loaded,
        &[
            "plans/two".into(),
            "plans/plain".into(),
            "scorers/neighbor".into(),
        ],
    )
    .unwrap();
    assert_eq!(no_ctrl.len(), 2);
    assert_eq!(no_ctrl.mutated_cells, 1);
    assert_eq!(no_ctrl.cells, 3);
    assert_eq!(no_ctrl.unmutated, ["plans/plain"]);
    assert!(!no_ctrl.states_controller());

    let missing = format!("{:#}", plan(&loaded, &["plans/absent".into()]).unwrap_err());
    assert!(
        missing.contains("no cell is named `plans/absent`"),
        "{missing}"
    );
}

#[test]
fn every_mutant_in_the_cells_patches_its_spec() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let dirs = cell::find(&root).unwrap();
    let cells: Vec<Loaded> = dirs
        .iter()
        .map(|dir| cell::load(&root, dir).unwrap())
        .collect();
    let planned = plan(&cells, &[]).unwrap();
    let not_under_only = cells
        .iter()
        .filter(|loaded| {
            loaded.cell.mutants().is_empty() && loaded.cell.not_under_files().next().is_some()
        })
        .count();
    assert!(
        planned.mutated_cells >= 9 && planned.len() >= 10,
        "expected pilot mutants under cells/canaries, found {} across {}",
        planned.len(),
        planned.mutated_cells
    );
    assert!(
        not_under_only >= 21,
        "expected scorer not_under cells, found {not_under_only}"
    );
    assert_eq!(
        planned.mutated_cells + not_under_only + planned.unmutated.len(),
        planned.cells
    );
    for loaded in &cells {
        if loaded.cell.not_under_files().next().is_some() {
            assert!(
                !planned.unmutated.contains(&loaded.name),
                "not_under cell `{}` should not be listed as unmutated",
                loaded.name
            );
        }
    }
}

#[test]
fn every_cell_mutant_changes_only_its_pinned_spec_paths() {
    fn diff_paths(
        prefix: &str,
        base: &serde_json::Value,
        patched: &serde_json::Value,
        out: &mut Vec<String>,
    ) {
        if base == patched {
            return;
        }
        let join = |key: String| {
            if prefix.is_empty() {
                key
            } else {
                format!("{prefix}.{key}")
            }
        };
        match (base, patched) {
            (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
                let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
                keys.sort();
                keys.dedup();
                for key in keys {
                    let path = join(key.clone());
                    match (a.get(key), b.get(key)) {
                        (Some(va), Some(vb)) => diff_paths(&path, va, vb, out),
                        _ => out.push(path),
                    }
                }
            }
            (serde_json::Value::Array(a), serde_json::Value::Array(b)) => {
                for index in 0..a.len().max(b.len()) {
                    let path = join(index.to_string());
                    match (a.get(index), b.get(index)) {
                        (Some(va), Some(vb)) => diff_paths(&path, va, vb, out),
                        _ => out.push(path),
                    }
                }
            }
            _ => out.push(prefix.to_string()),
        }
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let expected: &[(&str, &str, &[&str])] = &[
        (
            "canaries/canary-vetoed",
            "drop-filter",
            &["profiles.next.filter"],
        ),
        (
            "canaries/canary-with-shadow",
            "drop-shadow",
            &["bindings.0.shadow"],
        ),
        (
            "canaries/header-values",
            "drop-green",
            &["bindings.0.canary.header.values.1"],
        ),
        (
            "canaries/percent-hundred",
            "drop-canary",
            &["bindings.0.canary"],
        ),
        (
            "canaries/percent-split",
            "drop-canary",
            &["bindings.0.canary"],
        ),
        (
            "canaries/percent-split",
            "percent-hundred",
            &["bindings.0.canary.percent"],
        ),
        (
            "canaries/shadow-disagrees",
            "drop-twin-filter",
            &["profiles.twin.filter"],
        ),
        (
            "canaries/shadow-not-sent",
            "drop-live-filter",
            &["profiles.live.filter"],
        ),
        (
            "canaries/shadow-refuses",
            "no-refuse",
            &["profiles.refuse.filter.1"],
        ),
        (
            "canaries/tenants-list",
            "drop-globex",
            &["bindings.0.canary.tenants.1"],
        ),
        (
            "pairs/canary-by-header",
            "prefill-profiles-swapped",
            &[
                "bindings.0.canary.profile.prefill",
                "bindings.0.profile.prefill",
            ],
        ),
    ];
    let dirs = cell::find(&root).unwrap();
    let cells: Vec<Loaded> = dirs
        .iter()
        .map(|dir| cell::load(&root, dir).unwrap())
        .collect();
    let planned = plan(&cells, &[]).unwrap();
    let bases: BTreeMap<&str, serde_json::Value> = cells
        .iter()
        .map(|loaded| {
            (
                loaded.name.as_str(),
                cell::read_spec(&loaded.spec_text).unwrap(),
            )
        })
        .collect();
    let pinned: BTreeMap<(&str, &str), &[&str]> = expected
        .iter()
        .map(|&(cell_name, mutant_name, paths)| ((cell_name, mutant_name), paths))
        .collect();
    let planned_keys: std::collections::BTreeSet<(&str, &str)> = planned
        .cases
        .iter()
        .map(|case| (case.cell_name.as_str(), case.mutant.as_str()))
        .collect();
    let pinned_keys: std::collections::BTreeSet<(&str, &str)> = pinned.keys().copied().collect();
    assert_eq!(
        planned_keys, pinned_keys,
        "every mutant under cells/ must have its changed spec paths pinned in this test"
    );
    for case in &planned.cases {
        let base = &bases[case.cell_name.as_str()];
        let patched = cell::read_spec(&case.spec_text).unwrap();
        let mut changed = Vec::new();
        diff_paths("", base, &patched, &mut changed);
        let want: Vec<String> = pinned[&(case.cell_name.as_str(), case.mutant.as_str())]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert_eq!(
            changed, want,
            "mutant `{} [{}]` changed unexpected spec paths",
            case.cell_name, case.mutant
        );
    }
}

#[tokio::test]
async fn a_bed_that_does_not_come_up_fails_the_mutant_instead_of_killing_it() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let only = cell_at(
        &cells,
        "plans/only",
        spec,
        "mutants:\n  - name: break-pick\n    spec: { profiles: { rr: { pick: passthrough } } }",
    );
    let out = root.path().join("out");
    let report = run(vec![only], &[], stand_ins(out.clone())).await.unwrap();
    assert_eq!(report.outcomes.len(), 1);
    assert!(report.unmutated.is_empty());
    let entry = &report.outcomes[0];
    assert_eq!(entry.cell, "plans/only");
    assert_eq!(entry.mutant, "break-pick");
    assert_eq!(entry.outcome.name, "plans/only [break-pick]");
    assert!(!entry.passed());
    assert!(entry.killed_by.is_none());
    assert!(
        entry.outcome.findings[0].starts_with("the bed did not come up under mutant `break-pick`:"),
        "{:?}",
        entry.outcome.findings
    );
    assert_eq!(report.exit_code(), suite::A_CELL_FAILED);

    let written_spec = fs::read_to_string(entry.outcome.dir.join(SPEC_FILE)).unwrap();
    assert!(written_spec.contains("passthrough"), "{written_spec}");
}

#[tokio::test]
async fn a_run_with_only_unmutated_cells_leaves_the_run_folder_untouched() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let plain = cell_at(&cells, "plans/plain", "apiVersion: smg.policy/v1\n", "");
    let out = root.path().join("never-made");
    let report = run(vec![plain], &[], stand_ins(out.clone())).await.unwrap();
    assert!(report.outcomes.is_empty());
    assert_eq!(report.unmutated, ["plans/plain"]);
    assert_eq!(report.cells, 1);
    assert_eq!(report.exit_code(), suite::ALL_PASSED);
    assert!(!out.exists());
}

#[tokio::test]
async fn a_symlink_into_the_run_folder_refuses_a_mutant_run() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let out = root.path().join("out");
    fs::create_dir_all(&out).unwrap();
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let only = cell_at(
        &cells,
        "plans/only",
        spec,
        "mutants:\n  - name: break-pick\n    spec: { profiles: { rr: { pick: passthrough } } }",
    );
    fs::create_dir_all(out.join("plans/only")).unwrap();
    let elsewhere = root.path().join("elsewhere");
    fs::create_dir_all(&elsewhere).unwrap();
    symlink(&elsewhere, out.join("plans/only/break-pick")).unwrap();

    let refused = format!(
        "{:#}",
        run(vec![only], &[], stand_ins(out)).await.unwrap_err()
    );
    assert!(refused.contains("is a link"), "{refused}");
}

#[test]
fn plan_does_not_retain_sibling_mutants_on_planned_cases() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let loaded = cell_at(
        &cells,
        "plans/two",
        spec,
        "mutants:\n  - name: first\n    spec: { profiles: { rr: { pick: passthrough } } }\n  - name: second\n    spec: { profiles: { rr: { pick: random } } }",
    );
    let planned = plan(&[loaded], &[]).unwrap();
    assert_eq!(planned.cases.len(), 2);
    assert!(Arc::ptr_eq(&planned.cases[0].cell, &planned.cases[1].cell));
    for case in &planned.cases {
        assert!(case.cell.mutants().is_empty());
    }
}

#[test]
fn a_local_yaml_tag_on_a_mapping_key_is_refused() {
    let cell_with_tag = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
mutants:
  - name: tagged
    spec:
      !mine apiVersion: v2
";
    let err = format!("{:#}", cell::parse(cell_with_tag).unwrap_err());
    assert!(err.contains("!mine"), "{err}");

    let base = b"apiVersion: smg.policy/v1\n!mine profiles:\n  default:\n    pick: best\n";
    let patch = mutant("name: edit\nspec:\n  apiVersion: v2\n");
    let err = format!("{:#}", patch.patch_spec(base).unwrap_err());
    assert!(err.contains("!mine"), "{err}");
}

fn http_response(status: &str, content_type: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn serve_requests(answer: impl Fn(&str) -> String + Send + 'static) -> String {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut request = [0_u8; 4096];
            let read = stream.read(&mut request).unwrap_or(0);
            let head = String::from_utf8_lossy(&request[..read]);
            let _ = stream.write_all(answer(&head).as_bytes());
        }
    });
    format!("http://127.0.0.1:{port}")
}

#[tokio::test]
async fn observation_and_script_failures_fail_the_mutant_instead_of_killing_it() {
    use crate::bed::tests::{bed_of, gateway_of, metrics_of, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let plain_cell = "
shows: Expect status 200.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    let clean_metrics = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n";
    let make_loaded = |tag: &str, cell_yaml: &str| {
        let dir = root.path().join(tag);
        fs::create_dir_all(&dir).unwrap();
        Loaded {
            name: format!("plans/{tag}"),
            dir,
            cell: cell::parse(cell_yaml).unwrap(),
            spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
            specs: BTreeMap::new(),
        }
    };
    let ok_admin = || {
        serve_requests(|_| {
            let body = json!({
                "workers": [{ "worker": "http:7001", "requests": 1 }],
                "records": [],
                "next": 0
            })
            .to_string();
            http_response("200 OK", "application/json", &body)
        })
    };

    // 1. Worker admin /admin/ops/all fails while /admin/received/ stays healthy.
    let loaded = make_loaded("count-err", plain_cell);
    let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    let admin = serve_requests(|req| {
        if req.starts_with("GET /admin/ops/all") {
            http_response("500 Internal Server Error", "text/plain", "count boom")
        } else {
            let body = json!({ "records": [], "next": 0 }).to_string();
            http_response("200 OK", "application/json", &body)
        }
    });
    with_admin(&mut bed, "only", &admin, "http:7001");
    *gateway_of(&mut bed) = writing(|_| http_response("200 OK", "application/json", "{}"));
    *metrics_of(&mut bed) = writing(move |_| http_response("200 OK", "text/plain", clean_metrics));
    let err = format!(
        "{:#}",
        eval_mutant_on_bed(&loaded, "break-pick", &loaded.dir, &mut bed, &client)
            .await
            .unwrap_err()
    );
    assert!(
        err.contains("/admin/ops/all") && err.contains("500"),
        "{err}"
    );

    // 2. Gateway metrics fetch fails at end of script.
    let loaded = make_loaded("metrics-err", plain_cell);
    let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "only", &ok_admin(), "http:7001");
    *gateway_of(&mut bed) = writing(|_| http_response("200 OK", "application/json", "{}"));
    *metrics_of(&mut bed) =
        writing(|_| http_response("500 Internal Server Error", "text/plain", "metrics boom"));
    let err = format!(
        "{:#}",
        eval_mutant_on_bed(&loaded, "break-pick", &loaded.dir, &mut bed, &client)
            .await
            .unwrap_err()
    );
    assert!(
        err.contains("the cell did not run to its end under mutant `break-pick`"),
        "{err}"
    );

    // 3. No answer from gateway (connection dropped) fails rather than killing.
    let loaded = make_loaded("no-answer", plain_cell);
    let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    with_admin(&mut bed, "only", &ok_admin(), "http:7001");
    *gateway_of(&mut bed) = writing(|_| String::new());
    *metrics_of(&mut bed) = writing(move |_| http_response("200 OK", "text/plain", clean_metrics));
    let err = format!(
        "{:#}",
        eval_mutant_on_bed(&loaded, "break-pick", &loaded.dir, &mut bed, &client)
            .await
            .unwrap_err()
    );
    assert!(err.contains("got no answer"), "{err}");
}

#[tokio::test]
async fn eval_mutant_on_bed_kills_only_when_expectations_fail_and_invariants_and_trace_hold() {
    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();

    let run_case = |cell_yaml: &str,
                    spec_yaml: &str,
                    gateway_answer: fn(usize) -> String,
                    metrics_body: &'static str,
                    tag: &str| {
        let dir = root.path().join(tag);
        fs::create_dir_all(&dir).unwrap();
        let loaded = Loaded {
            name: format!("plans/{tag}"),
            dir: dir.clone(),
            cell: cell::parse(cell_yaml).unwrap(),
            spec_text: spec_yaml.as_bytes().to_vec(),
            specs: BTreeMap::new(),
        };
        let client = client.clone();
        async move {
            let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
            with_admin(
                &mut bed,
                "only",
                &serving(|_| {
                    json!({
                        "workers": [{ "worker": "http:7001", "requests": 1 }],
                        "records": [{
                            "seq": 1,
                            "arrived_unix_ns": 100,
                            "worker": "http:7001",
                            "role": null,
                            "request_id": "",
                            "x_request_id": "e2e-1-one"
                        }],
                        "next": 1
                    })
                }),
                "http:7001",
            );
            *gateway_of(&mut bed) = writing(gateway_answer);
            *metrics_of(&mut bed) =
                writing(move |_| http_response("200 OK", "text/plain", metrics_body));
            eval_mutant_on_bed(&loaded, "m", &dir, &mut bed, &client).await
        }
    };

    let plain_cell = "
shows: Expect status 200.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    let clean_metrics = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n";

    // 1. Expectation fails with valid answer and clean invariants -> killed.
    let (findings, killed_by) = run_case(
        plain_cell,
        "apiVersion: smg.policy/v1\n",
        |_| http_response("503 Service Unavailable", "application/json", "{}"),
        "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"503\"} 1\n",
        "killed",
    )
    .await
    .unwrap();
    assert!(findings.is_empty(), "{findings:?}");
    assert!(
        killed_by.as_deref().is_some_and(|s| s.contains("503")),
        "{killed_by:?}"
    );

    // 2. Every expectation passes -> survivor fails.
    let (findings, killed_by) = run_case(
        plain_cell,
        "apiVersion: smg.policy/v1\n",
        |_| http_response("200 OK", "application/json", "{}"),
        clean_metrics,
        "survived",
    )
    .await
    .unwrap();
    assert!(killed_by.is_none(), "{killed_by:?}");
    assert!(
        findings[0].contains("the cell still passed under mutant `m`"),
        "{findings:?}"
    );

    // 3. Expectation fails, but rate-limit invariant breaks -> fails rather than killing.
    let rl_spec = "\
apiVersion: smg.policy/v1
admissions:
  gate:
    share: 1.0
    rate_limits:
      - requests_per_minute: 1
        mode: enforce
profiles: { rr: { pick: round-robin } }
bindings: [{ admission: gate, profile: rr }]
";
    let (findings, killed_by) = run_case(
        plain_cell,
        rl_spec,
        |_| http_response("503 Service Unavailable", "application/json", "{}"),
        "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"503\"} 1\n\
smg_policy_admission_rate_limit_requests_total{admission=\"gate\",rate_limit=\"0\",result=\"no-tenant\"} 0\n\
smg_policy_admission_rate_limit_requests_total{admission=\"gate\",rate_limit=\"0\",result=\"past-bound\"} 0\n\
smg_policy_admission_rate_limit_requests_total{admission=\"gate\",rate_limit=\"0\",result=\"passed\"} 5\n",
        "inv-violation",
    )
    .await
    .unwrap();
    assert!(killed_by.is_none(), "{killed_by:?}");
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("an expectation caught mutant `m`") && findings[0].contains("503"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("rate limit:")
            && findings[1].contains("passed 5")
            && findings[1].contains("above the limit's"),
        "{findings:?}"
    );

    // 4. Controller cell: expectation fails, but explain read fails -> fails rather than killing.
    let ctrl_cell = "
shows: Controller cell with explain sampling.
controller: { replicas: [lead] }
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    let (findings, killed_by) = run_case(
        ctrl_cell,
        "apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n",
        |n| {
            if n == 0 {
                http_response("503 Service Unavailable", "application/json", "{}")
            } else {
                http_response("500 Internal Server Error", "text/plain", "explain down")
            }
        },
        "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"503\"} 1\n\
smg_worker_selection_total{policy=\"controller\"} 1\n",
        "explain-err",
    )
    .await
    .unwrap();
    assert!(killed_by.is_none(), "{killed_by:?}");
    assert!(
        findings[0].contains("an expectation caught mutant `m`") && findings[0].contains("503"),
        "{findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("could not read explain records")),
        "{findings:?}"
    );

    // 5. Controller cell: expectation fails, but local fallback occurred -> fails rather than killing.
    let (findings, killed_by) = run_case(
        ctrl_cell,
        "apiVersion: smg.policy/v1\n",
        |_| http_response("503 Service Unavailable", "application/json", "{}"),
        "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"503\"} 1\n\
smg_policy_placed_without_controller_total{reason=\"late\"} 1\n",
        "ctrl-fallback",
    )
    .await
    .unwrap();
    assert!(killed_by.is_none(), "{killed_by:?}");
    assert!(
        findings[0].contains("an expectation caught mutant `m`") && findings[0].contains("503"),
        "{findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("smg_policy_placed_without_controller_total")),
        "{findings:?}"
    );

    // 6. Script step fails (`until` times out) -> Err, never a kill.
    let until_cell = "
shows: Waited condition that never holds.
workers: [{ name: only }]
script:
  - send: { as: one }
  - until: { metric: { name: never_there, min: 1 }, within_ms: 50 }
expect: [{ answers: { of: one, status: 200 } }]
";
    let err = run_case(
        until_cell,
        "apiVersion: smg.policy/v1\n",
        |_| http_response("200 OK", "application/json", "{}"),
        clean_metrics,
        "script-fail",
    )
    .await
    .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("the cell did not run to its end under mutant `m`"),
        "{msg}"
    );
}

#[tokio::test]
async fn eval_mutant_on_bed_writes_partial_seen_on_script_error_and_reports_write_failure() {
    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let until_cell = "
shows: Sends one request then times out waiting for a metric.
workers: [{ name: only }]
script:
  - send: { as: one }
  - until: { metric: { name: never_there, min: 1 }, within_ms: 50 }
expect: [{ answers: { of: one, status: 200 } }]
";
    let clean_metrics = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n";

    let build_bed = || {
        let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
        with_admin(
            &mut bed,
            "only",
            &serving(
                |_| json!({ "workers": [{ "worker": "http:7001", "requests": 1 }], "records": [], "next": 0 }),
            ),
            "http:7001",
        );
        *gateway_of(&mut bed) = writing(|_| http_response("200 OK", "application/json", "{}"));
        *metrics_of(&mut bed) =
            writing(move |_| http_response("200 OK", "text/plain", clean_metrics));
        bed
    };

    let dir = root.path().join("partial-seen");
    fs::create_dir_all(&dir).unwrap();
    let loaded = Loaded {
        name: "plans/partial-seen".to_string(),
        dir: dir.clone(),
        cell: cell::parse(until_cell).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let mut bed = build_bed();
    let err = eval_mutant_on_bed(&loaded, "m", &dir, &mut bed, &client)
        .await
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("the cell did not run to its end under mutant `m`")
            && msg.contains("within 50 ms"),
        "{msg}"
    );
    let seen_text = fs::read_to_string(dir.join(suite::SEEN_FILE))
        .expect("seen.json should be written on mutant script failure");
    let seen_json: serde_json::Value = serde_json::from_str(&seen_text).unwrap();
    assert_eq!(seen_json["answers"]["one"][0]["status"], 200, "{seen_text}");

    let missing_dir = root.path().join("no-such-folder");
    let mut bed = build_bed();
    let err = eval_mutant_on_bed(&loaded, "m", &missing_dir, &mut bed, &client)
        .await
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("the cell did not run to its end under mutant `m`")
            && msg.contains("within 50 ms"),
        "missing script timeout cause: {msg}"
    );
    assert!(
        msg.contains(suite::SEEN_FILE)
            && msg.contains("creating ")
            && msg.contains(&missing_dir.display().to_string()),
        "missing write_seen error detail: {msg}"
    );
}

#[tokio::test]
async fn a_cell_kills_a_breaking_mutant_and_fails_on_a_surviving_or_invalid_mutant_when_programs_are_built(
) {
    let Some(programs) = built_programs() else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("plans/check");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join(SPEC_FILE),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n",
    )
    .unwrap();
    fs::write(
        dir.join(CELL_FILE),
        "
shows: Round-robin splits four requests across two workers.
workers: [{ name: a }, { name: b }]
script:
  - send: { as: turns, count: 4 }
expect:
  - answers: { of: turns, status: 200, worker: { a: 2, b: 2 }, in_turn: true }
mutants:
  - name: pick-passthrough
    spec: { profiles: { rr: { pick: passthrough } } }
  - name: harmless-view
    spec: { view: { max_report_age_ms: 4000 } }
  - name: invalid-picker
    spec: { profiles: { rr: { pick: not-a-picker } } }
",
    )
    .unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let settings = Settings {
        programs,
        out: root.path().join("out"),
        jobs: 3,
    };
    let report = run(vec![loaded], &[], settings).await.unwrap();
    assert_eq!(report.outcomes.len(), 3);
    assert_eq!(report.exit_code(), suite::A_CELL_FAILED);

    assert_eq!(report.outcomes[0].mutant, "pick-passthrough");
    assert!(
        report.outcomes[0].passed(),
        "{:?}",
        report.outcomes[0].outcome.findings
    );
    assert!(report.outcomes[0].killed_by.is_some());

    assert_eq!(report.outcomes[1].mutant, "harmless-view");
    assert!(!report.outcomes[1].passed());
    assert!(
        report.outcomes[1].outcome.findings[0]
            .contains("the cell still passed under mutant `harmless-view`"),
        "{:?}",
        report.outcomes[1].outcome.findings
    );

    assert_eq!(report.outcomes[2].mutant, "invalid-picker");
    assert!(!report.outcomes[2].passed());
    assert!(
        report.outcomes[2].outcome.findings[0]
            .starts_with("the bed did not come up under mutant `invalid-picker`:"),
        "{:?}",
        report.outcomes[2].outcome.findings
    );
}

#[test]
fn plan_refuses_mutants_on_a_cell_with_a_spec_step() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");

    let dir = cells.join("spec/equiv");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join(SPEC_FILE),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n",
    )
    .unwrap();
    fs::write(
        dir.join("spec-2.yaml"),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: passthrough\n",
    )
    .unwrap();
    fs::write(
        dir.join(CELL_FILE),
        "
shows: Live spec edit with a mutant.
workers: [{ name: a }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
expect: [{ answers: { of: one, status: 200 } }]
mutants:
  - name: equiv
    spec: { profiles: { rr: { pick: passthrough, filter: [] } } }
",
    )
    .unwrap();
    let error = format!(
        "{:#}",
        cell::load(&cells, &dir)
            .and_then(|loaded| plan(&[loaded], &[]))
            .expect_err("mutants on a cell with a spec step must be refused")
    );
    assert!(
        error.contains("`mutants` with a `spec` step is not supported yet"),
        "{error}"
    );
}

#[tokio::test]
async fn run_plan_until_stops_before_spawning_when_signaled_early() {
    let root = tempfile::tempdir().unwrap();
    let cells_dir = root.path().join("cells");
    let cell = cell_at(
        &cells_dir,
        "plans/only",
        "apiVersion: smg.policy/v1\n",
        "mutants: [{ name: break-v, spec: { apiVersion: v2 } }]",
    );
    let loaded = vec![cell];
    let planned = plan(&loaded, &[]).unwrap();
    let out = root.path().join("out");
    let stopped = run_plan_until(loaded, planned, stand_ins(out.clone()), ready("SIGINT"))
        .await
        .unwrap();
    assert_eq!(
        stopped,
        Run::Stopped {
            signal: "SIGINT",
            cleanup_errors: vec![],
        }
    );
    let made: Vec<_> = fs::read_dir(out.join("plans/only/break-v"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(made, [bed::RUN_MARKER]);
}

#[tokio::test]
async fn planning_clears_not_under_on_mutant_cases() {
    let root = tempfile::tempdir().unwrap();
    let cells_dir = root.path().join("cells");
    let dir = cells_dir.join("scorers/both");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("spec.yaml"),
        "apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    fs::write(
        dir.join("other.yaml"),
        "apiVersion: smg.policy/v1\nprofiles: { default: { pick: random } }\n",
    )
    .unwrap();
    fs::write(
        dir.join("cell.yaml"),
        "\
shows: Cell carrying both not_under and mutants.
not_under: [{ file: other.yaml }]
workers: [{ name: a }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
mutants: [{ name: pick-random, spec: { profiles: { default: { pick: random } } } }]
",
    )
    .unwrap();
    let loaded = vec![cell::load(&cells_dir, &dir).unwrap()];
    let planned = plan(&loaded, &[]).unwrap();
    assert_eq!(planned.len(), 1);
    assert!(planned.cases[0].cell.not_under.is_none());

    let out = root.path().join("out");
    let stopped = run_plan_until(loaded, planned, stand_ins(out.clone()), ready("SIGINT"))
        .await
        .unwrap();
    assert!(matches!(stopped, Run::Stopped { .. }));
    assert!(!out.join("scorers/both/pick-random/not-under").exists());
}
