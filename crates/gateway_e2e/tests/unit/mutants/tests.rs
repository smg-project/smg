use std::{
    env, fs,
    os::unix::fs::symlink,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    thread,
};

use serde_json::json;

use super::*;
use crate::{
    bed::Programs,
    cell::{self, Mutant, CELL_FILE, SPEC_FILE},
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
fn plan_splits_mutated_and_unmutated_cells_and_patches_each_mutant() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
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
            "plans/one",
            spec,
            "controller: { replicas: [lead] }\nmutants:\n  - name: swap\n    spec: { profiles: { rr: { pick: passthrough } } }",
        ),
    ];

    let all = plan(&loaded, &[]).unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(all.mutated_cells, 2);
    assert_eq!(all.cells, 3);
    assert_eq!(all.unmutated, ["plans/plain"]);
    assert!(all.states_controller());

    let no_ctrl = plan(&loaded, &["plans/two".into(), "plans/plain".into()]).unwrap();
    assert_eq!(no_ctrl.len(), 2);
    assert_eq!(no_ctrl.mutated_cells, 1);
    assert_eq!(no_ctrl.cells, 2);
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
    assert!(
        planned.mutated_cells >= 9 && planned.len() >= 10,
        "expected pilot mutants under cells/canaries, found {} across {}",
        planned.len(),
        planned.mutated_cells
    );
    assert_eq!(
        planned.mutated_cells + planned.unmutated.len(),
        planned.cells
    );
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
        assert!(
            case.cell.mutants().is_empty(),
            "planned case `{}` retained {} sibling mutants",
            case.mutant,
            case.cell.mutants().len()
        );
    }

    // Many mutants sharing a YAML alias keep one shared `Cell` without sibling patches.
    let mut many = String::from(
        "mutants:\n  - name: m-0\n    spec: &shared { profiles: { rr: { pick: passthrough } } }\n",
    );
    for i in 1..64 {
        many.push_str(&format!("  - name: m-{i}\n    spec: *shared\n"));
    }
    let aliased = cell_at(&cells, "plans/many", spec, &many);
    let planned_many = plan(&[aliased], &[]).unwrap();
    assert_eq!(planned_many.cases.len(), 64);
    for case in &planned_many.cases {
        assert!(Arc::ptr_eq(&planned_many.cases[0].cell, &case.cell));
        assert!(case.cell.mutants().is_empty());
    }
}

#[test]
fn a_local_yaml_tag_on_a_mapping_key_is_refused() {
    let tagged_patch = serde_yaml::from_str::<Mutant>(
        "name: tagged\nspec:\n  profiles:\n    default:\n      !mine pick: passthrough\n",
    );
    let err = format!("{:#}", tagged_patch.unwrap_err());
    assert!(err.contains("!mine"), "{err}");

    let tagged_value = serde_yaml::from_str::<Mutant>(
        "name: tagged-val\nspec:\n  profiles:\n    default:\n      pick: !mine passthrough\n",
    );
    let err = format!("{:#}", tagged_value.unwrap_err());
    assert!(err.contains("!mine"), "{err}");

    let tagged_cell = cell::parse(
        "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
mutants:
  - name: tagged
    spec:
      !mine pick: passthrough
",
    );
    let err = format!("{:#}", tagged_cell.unwrap_err());
    assert!(err.contains("!mine"), "{err}");

    let base = b"apiVersion: smg.policy/v1\n!mine profiles:\n  default:\n    pick: best\n";
    let patch = mutant("name: edit\nspec:\n  apiVersion: v2\n");
    let err = format!("{:#}", patch.patch_spec(base).unwrap_err());
    assert!(err.contains("!mine"), "{err}");
}

fn stand_in_http(port: u16, answer: impl Fn(usize, &str) -> String + Send + 'static) {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        thread,
    };

    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    thread::spawn(move || {
        for (number, stream) in listener.incoming().enumerate() {
            let Ok(mut stream) = stream else { break };
            let mut request = [0_u8; 4096];
            let read = stream.read(&mut request).unwrap_or(0);
            let head = String::from_utf8_lossy(&request[..read]);
            let _ = stream.write_all(answer(number, &head).as_bytes());
        }
    });
}

fn http_response(status: &str, content_type: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn port_after(words: &str, flag: &str) -> u16 {
    let mut words = words.split_whitespace();
    words.find(|word| *word == flag).unwrap();
    words.next().unwrap().parse().unwrap()
}

struct StopDriver {
    done: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl StopDriver {
    fn stop(&mut self, propagate: bool) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            if let Err(payload) = handle.join() {
                if propagate {
                    std::panic::resume_unwind(payload);
                }
            }
        }
    }

    fn finish(mut self) {
        self.stop(true);
    }
}

impl Drop for StopDriver {
    fn drop(&mut self) {
        self.stop(!thread::panicking());
    }
}

async fn run_fake_mutant_bed(
    admin_answer: impl Fn(usize, &str) -> String + Send + 'static,
    gateway_chat_answer: impl Fn(usize, &str) -> String + Send + 'static,
    metrics_answer: impl Fn(usize, &str) -> String + Send + 'static,
) -> Report {
    use std::{os::unix::fs::PermissionsExt, time::Duration};

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let loaded = cell_at(
        &cells,
        "plans/one",
        spec,
        "mutants:\n  - name: break-pick\n    spec: { profiles: { rr: { pick: passthrough } } }",
    );

    let started = root.path().join("started");
    let script = root.path().join("stand-in");
    fs::write(
        &script,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nexec sleep 60\n",
            started.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    let mut admin_answer = Some(admin_answer);
    let mut gateway_chat_answer = Some(gateway_chat_answer);
    let mut metrics_answer = Some(metrics_answer);
    let done = Arc::new(AtomicBool::new(false));
    let driver_done = Arc::clone(&done);
    let started_for_driver = started.clone();
    let driver = StopDriver {
        done: Arc::clone(&done),
        handle: Some(thread::spawn(move || {
            let mut seen = 0;
            let mut first_line = String::new();
            while seen < 2 && !driver_done.load(Ordering::SeqCst) {
                if let Ok(text) = fs::read_to_string(&started_for_driver) {
                    let lines: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
                    while seen < lines.len() && seen < 2 {
                        let line = lines[seen];
                        seen += 1;
                        if seen == 1 {
                            first_line = line.to_string();
                            let worker_port = port_after(line, "--http-base-port");
                            let admin_port = port_after(line, "--admin-port");
                            let listener_name = format!("http:{worker_port}");
                            let admin = admin_answer.take().unwrap();
                            stand_in_http(worker_port, |_, _| {
                                http_response("200 OK", "application/json", "{}")
                            });
                            stand_in_http(admin_port, move |n, _| admin(n, &listener_name));
                        } else {
                            let worker_port = port_after(&first_line, "--http-base-port");
                            let worker_url = format!("http://127.0.0.1:{worker_port}");
                            let gw_port = port_after(line, "--port");
                            let metrics_port = port_after(line, "--prometheus-port");
                            let url_for_gw = worker_url.clone();
                            let chat = gateway_chat_answer.take().unwrap();
                            let metrics = metrics_answer.take().unwrap();
                            stand_in_http(gw_port, move |n, req| {
                                if req.starts_with("GET /workers ") {
                                    let body = json!({
                                        "workers": [{ "url": url_for_gw, "is_healthy": true }]
                                    })
                                    .to_string();
                                    http_response("200 OK", "application/json", &body)
                                } else {
                                    chat(n, &url_for_gw)
                                }
                            });
                            stand_in_http(metrics_port, move |n, _| metrics(n, &worker_url));
                        }
                    }
                }
                if seen < 2 {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        })),
    };

    let settings = Settings {
        programs: Programs {
            gateway: script.clone(),
            mock_worker: script.clone(),
            controller: None,
        },
        out: root.path().join("out"),
        jobs: 1,
    };
    let report = run(vec![loaded], &[], settings).await.unwrap();
    driver.finish();
    report
}

#[tokio::test]
async fn harness_observation_failures_fail_the_mutant_instead_of_killing_it() {
    let ok_chat = |_n: usize, worker_url: &str| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
             x-smg-routed-worker-id: {worker_url}\r\ncontent-length: 2\r\n\
             connection: close\r\n\r\n{{}}"
        )
    };
    let ok_metrics = |worker_url: &str| {
        let body = format!(
            "smg_http_responses_total{{path=\"/v1/chat/completions\",status_code=\"200\"}} 1\n\
             smg_worker_requests_active{{worker=\"{worker_url}\"}} 0\n"
        );
        http_response("200 OK", "text/plain", &body)
    };
    let ok_admin = |listener: &str| {
        let body = json!({
            "workers": [{ "worker": listener, "requests": 1 }],
            "records": [],
            "next": 0
        })
        .to_string();
        http_response("200 OK", "application/json", &body)
    };

    // 1. Worker admin /admin/ops/all fails after startup (script.rs:126).
    let report = run_fake_mutant_bed(
        move |n, listener| {
            if n == 0 {
                ok_admin(listener)
            } else {
                http_response("500 Internal Server Error", "text/plain", "boom")
            }
        },
        ok_chat,
        move |_, worker_url| ok_metrics(worker_url),
    )
    .await;
    assert!(
        !report.outcomes[0].passed() && report.outcomes[0].killed_by.is_none(),
        "worker count read failure falsely killed mutant: {:?}",
        report.outcomes[0]
    );
    assert!(
        report.outcomes[0].outcome.findings[0]
            .starts_with("the harness could not observe mutant `break-pick`:"),
        "{:?}",
        report.outcomes[0].outcome.findings
    );

    // 2. Gateway metrics fetch fails at end of script (script.rs:132).
    let report = run_fake_mutant_bed(
        move |_, listener| ok_admin(listener),
        ok_chat,
        |_, _| http_response("500 Internal Server Error", "text/plain", "boom"),
    )
    .await;
    assert!(
        !report.outcomes[0].passed() && report.outcomes[0].killed_by.is_none(),
        "metrics fetch failure falsely killed mutant: {:?}",
        report.outcomes[0]
    );
    assert!(
        report.outcomes[0].outcome.findings[0]
            .starts_with("the harness could not observe mutant `break-pick`:"),
        "{:?}",
        report.outcomes[0].outcome.findings
    );

    // 3. Invariant at-rest metrics fetch fails after expectations pass (invariants.rs:75).
    let report = run_fake_mutant_bed(
        move |_, listener| ok_admin(listener),
        ok_chat,
        move |n, worker_url| {
            if n == 0 {
                ok_metrics(worker_url)
            } else {
                http_response("500 Internal Server Error", "text/plain", "boom")
            }
        },
    )
    .await;
    assert!(
        !report.outcomes[0].passed() && report.outcomes[0].killed_by.is_none(),
        "invariant read failure falsely killed mutant: {:?}",
        report.outcomes[0]
    );
    assert!(
        report.outcomes[0].outcome.findings[0]
            .starts_with("the harness could not observe mutant `break-pick`:")
            && report.outcomes[0].outcome.findings[0]
                .contains("the rules could not read the bed at rest"),
        "{:?}",
        report.outcomes[0].outcome.findings
    );
    let (tmp_out, folder) = suite::new_run_folder().unwrap();
    let kept = report.close_run_folder(&tmp_out, Some(folder)).unwrap();
    assert!(
        kept.as_deref()
            .is_some_and(|line| line.starts_with("the run folder is kept:")),
        "{kept:?}"
    );
    assert!(tmp_out.exists());
    let _ = fs::remove_dir_all(&tmp_out);
}

#[tokio::test]
async fn unconditional_verdict_classification_covers_kills_survivors_and_short_circuit() {
    use std::sync::atomic::AtomicUsize;

    let ok_admin = |listener: &str| {
        let body = json!({
            "workers": [{ "worker": listener, "requests": 1 }],
            "records": [],
            "next": 0
        })
        .to_string();
        http_response("200 OK", "application/json", &body)
    };
    let ok_chat = |_n: usize, worker_url: &str| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
             x-smg-routed-worker-id: {worker_url}\r\ncontent-length: 2\r\n\
             connection: close\r\n\r\n{{}}"
        )
    };
    let ok_metrics = |worker_url: &str| {
        let body = format!(
            "smg_http_responses_total{{path=\"/v1/chat/completions\",status_code=\"200\"}} 1\n\
             smg_worker_requests_active{{worker=\"{worker_url}\"}} 0\n"
        );
        http_response("200 OK", "text/plain", &body)
    };

    // 1. Expectation failure kills the mutant and skips at-rest invariant reads.
    let scrapes = Arc::new(AtomicUsize::new(0));
    let scrapes_seen = Arc::clone(&scrapes);
    let report = run_fake_mutant_bed(
        move |_, listener| ok_admin(listener),
        |_, _| http_response("503 Service Unavailable", "application/json", "{}"),
        move |_, worker_url| {
            scrapes_seen.fetch_add(1, Ordering::SeqCst);
            ok_metrics(worker_url)
        },
    )
    .await;
    assert_eq!(report.exit_code(), suite::ALL_PASSED);
    assert!(report.outcomes[0].passed());
    assert!(
        report.outcomes[0]
            .killed_by
            .as_deref()
            .is_some_and(|reason| reason.contains("503")),
        "{:?}",
        report.outcomes[0]
    );
    assert_eq!(
        scrapes.load(Ordering::SeqCst),
        1,
        "at-rest invariants ran even after expectations already failed"
    );

    // 2. Passing expectations and invariants means the mutant survived and fails the run.
    let report = run_fake_mutant_bed(
        move |_, listener| ok_admin(listener),
        ok_chat,
        move |_, worker_url| ok_metrics(worker_url),
    )
    .await;
    assert_eq!(report.exit_code(), suite::A_CELL_FAILED);
    assert!(!report.outcomes[0].passed());
    assert!(report.outcomes[0].killed_by.is_none());
    assert!(
        report.outcomes[0].outcome.findings[0]
            .contains("the cell still passed under mutant `break-pick`"),
        "{:?}",
        report.outcomes[0].outcome.findings
    );

    // 3. A real invariant violation after expectations pass kills the mutant.
    let report = run_fake_mutant_bed(
        move |_, listener| ok_admin(listener),
        ok_chat,
        |_, worker_url| {
            let body = format!(
                "smg_http_responses_total{{path=\"/v1/chat/completions\",status_code=\"200\"}} 1\n\
                 smg_worker_requests_active{{worker=\"{worker_url}\"}} 1\n"
            );
            http_response("200 OK", "text/plain", &body)
        },
    )
    .await;
    assert_eq!(report.exit_code(), suite::ALL_PASSED);
    assert!(report.outcomes[0].passed());
    assert!(
        report.outcomes[0]
            .killed_by
            .as_deref()
            .is_some_and(|reason| reason.contains("nothing held at rest")),
        "{:?}",
        report.outcomes[0]
    );
}

#[tokio::test]
async fn script_behavioral_failures_kill_while_direct_worker_open_errors_fail_mutant() {
    use crate::bed::tests::{
        bed_of, gateway_of, hanging_up, metrics_of, serving, with_admin, writing,
    };

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();

    // 1. An `until` metric that genuinely never holds kills the mutant.
    let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    with_admin(
        &mut bed,
        "only",
        &serving(|_| {
            json!({
                "workers": [{ "worker": "http:7001", "requests": 0 }],
                "records": [],
                "next": 0
            })
        }),
        "http:7001",
    );
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|_| http_response("200 OK", "text/plain", "smg_held{admission=\"g\"} 0\n"))
    );
    let cell = cell::parse(
        "
shows: Wait for a metric.
workers: [{ name: only }]
script:
  - until: { metric: { name: smg_held, labels: { admission: g }, is: 1 }, within_ms: 150 }
expect:
  - metric: { name: smg_held, is: 1 }
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "plans/wait".to_string(),
        dir: root.path().to_path_buf(),
        cell,
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let dir = root.path().join("out-wait");
    fs::create_dir_all(&dir).unwrap();
    let run = suite::evaluate_on_bed(&loaded, &mut bed, &dir, &client, Checks::UntilBroken).await;
    let (findings, killed_by) = verdict("m", run);
    assert!(findings.is_empty(), "{findings:?}");
    assert!(
        killed_by.as_deref().is_some_and(|s| s.contains("smg_held")),
        "{killed_by:?}"
    );

    // 2. An open request to the gateway failing with 429 kills the mutant.
    let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    with_admin(
        &mut bed,
        "only",
        &serving(|_| {
            json!({
                "workers": [{ "worker": "http:7001", "requests": 0 }],
                "records": [],
                "next": 0
            })
        }),
        "http:7001",
    );
    *gateway_of(&mut bed) = writing(|_| http_response("429 Too Many Requests", "text/plain", ""));
    let gw_open = cell::parse(
        "
shows: Open request to the gateway.
workers: [{ name: only }]
script:
  - send: { as: bg, open: true }
expect:
  - received: { only: 0 }
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "plans/gw-open".to_string(),
        dir: root.path().to_path_buf(),
        cell: gw_open,
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let dir = root.path().join("out-gw-open");
    fs::create_dir_all(&dir).unwrap();
    let run = suite::evaluate_on_bed(&loaded, &mut bed, &dir, &client, Checks::UntilBroken).await;
    let (findings, killed_by) = verdict("m", run);
    assert!(findings.is_empty(), "{findings:?}");
    assert!(
        killed_by.as_deref().is_some_and(|s| s.contains("429")),
        "{killed_by:?}"
    );

    // 3. An open request sent directly to a mock worker failing is a harness error, not a kill.
    let worker_server = writing(|_| http_response("500 Internal Server Error", "text/plain", ""));
    let mut bed = bed_of(&[("only", &worker_server)]);
    with_admin(
        &mut bed,
        "only",
        &serving(|_| {
            json!({
                "workers": [{ "worker": "http:7001", "requests": 0 }],
                "records": [],
                "next": 0
            })
        }),
        "http:7001",
    );
    *gateway_of(&mut bed) = writing(|_| http_response("200 OK", "application/json", "{}"));
    let direct_open = cell::parse(
        "
shows: Direct open request to a worker.
workers: [{ name: only }]
script:
  - send: { as: bg, to: only, open: true }
expect:
  - received: { only: 0 }
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "plans/direct".to_string(),
        dir: root.path().to_path_buf(),
        cell: direct_open,
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let dir = root.path().join("out-direct");
    fs::create_dir_all(&dir).unwrap();
    let run = suite::evaluate_on_bed(&loaded, &mut bed, &dir, &client, Checks::UntilBroken).await;
    let (findings, killed_by) = verdict("m", run);
    assert!(killed_by.is_none(), "{killed_by:?}");
    assert!(
        findings[0].starts_with("the harness could not observe mutant `m`:"),
        "{findings:?}"
    );

    // 4. A non-open direct-to-worker transport failure is a harness error, not a kill.
    for (suffix, mode) in [("seq", ""), ("conc", ", at_once: true")] {
        let dead_worker = hanging_up("");
        let mut bed = bed_of(&[("only", &dead_worker)]);
        with_admin(
            &mut bed,
            "only",
            &serving(|_| {
                json!({
                    "workers": [{ "worker": "http:7001", "requests": 0 }],
                    "records": [],
                    "next": 0
                })
            }),
            "http:7001",
        );
        *metrics_of(&mut bed) = format!(
            "{}/metrics",
            writing(|_| http_response("200 OK", "text/plain", ""))
        );
        let direct = cell::parse(&format!(
            "
shows: Direct non-open request to a worker.
workers: [{{ name: only }}]
script:
  - send: {{ as: direct, to: only, count: 2{mode} }}
expect:
  - answers: {{ of: direct, status: 200 }}
"
        ))
        .unwrap();
        let loaded = Loaded {
            name: format!("plans/direct-{suffix}"),
            dir: root.path().to_path_buf(),
            cell: direct,
            spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
            specs: BTreeMap::new(),
        };
        let dir = root.path().join(format!("out-direct-{suffix}"));
        fs::create_dir_all(&dir).unwrap();
        let run =
            suite::evaluate_on_bed(&loaded, &mut bed, &dir, &client, Checks::UntilBroken).await;
        let (findings, killed_by) = verdict("m", run);
        assert!(killed_by.is_none(), "{suffix}: {killed_by:?}");
        assert!(
            findings[0].starts_with("the harness could not observe mutant `m`:")
                && findings[0].contains("`direct`: request ")
                && findings[0].contains("to `only` got no answer"),
            "{suffix}: {findings:?}"
        );
    }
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

    // 1. A mutant patching a profile with explicit default `filter: []` alongside a `spec` step.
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

    // 2. A cell whose script reverts to `spec.yaml` alongside a mutant.
    let revert = cells.join("spec/revert");
    fs::create_dir_all(&revert).unwrap();
    fs::write(
        revert.join(SPEC_FILE),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n",
    )
    .unwrap();
    fs::write(
        revert.join("spec-2.yaml"),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: passthrough\n",
    )
    .unwrap();
    fs::write(
        revert.join(CELL_FILE),
        "
shows: Revert to spec.yaml with a mutant.
workers: [{ name: a }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
  - spec: { file: spec.yaml }
expect: [{ answers: { of: one, status: 200 } }]
mutants:
  - name: random
    spec: { profiles: { rr: { pick: random } } }
",
    )
    .unwrap();
    let error = format!(
        "{:#}",
        cell::load(&cells, &revert)
            .and_then(|loaded| plan(&[loaded], &[]))
            .expect_err("mutants on a cell reverting to spec.yaml must be refused")
    );
    assert!(
        error.contains("`mutants` with a `spec` step is not supported yet"),
        "{error}"
    );
}

#[tokio::test]
async fn rate_limit_finding_survives_a_later_at_rest_read_error() {
    use std::sync::{atomic::AtomicUsize, Arc};

    use crate::{
        bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing},
        http,
        suite::{CellRun, Checks},
    };

    let root = tempfile::tempdir().unwrap();
    let spec = "\
apiVersion: smg.policy/v1
admissions:
  gate:
    share: 1.0
    rate_limits:
      - requests_per_minute: 2
        mode: enforce
profiles:
  rr:
    pick: round-robin
bindings:
  - admission: gate
    profile: rr
";
    let cell = cell::parse(
        "
shows: Rate limit finding before a failed at-rest read.
workers: [{ name: only }]
script:
  - send: { as: burst, count: 4 }
expect:
  - answers: { of: burst, status: 200 }
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "plans/rl".to_string(),
        dir: root.path().to_path_buf(),
        cell,
        spec_text: spec.as_bytes().to_vec(),
        specs: BTreeMap::new(),
    };
    let client = http::client().unwrap();

    let run_case = |checks: Checks, tag: &str| {
        let loaded = loaded.clone();
        let client = client.clone();
        let dir = root.path().join(tag);
        fs::create_dir_all(&dir).unwrap();
        async move {
            let scrapes = Arc::new(AtomicUsize::new(0));
            let scrapes_in = Arc::clone(&scrapes);
            let mut bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
            with_admin(
                &mut bed,
                "only",
                &serving(|_| {
                    json!({
                        "workers": [{ "worker": "http:7001", "requests": 4 }],
                        "records": [],
                        "next": 0
                    })
                }),
                "http:7001",
            );
            *gateway_of(&mut bed) = writing(|_| {
                let body = "{}";
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                     x-smg-routed-worker-id: http://127.0.0.1:7001\r\n\
                     content-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            });
            *metrics_of(&mut bed) = writing(move |_| {
                if scrapes_in.fetch_add(1, Ordering::SeqCst) == 0 {
                    let body = "smg_policy_admission_rate_limit_requests_total{admission=\"gate\",result=\"allowed\"} 4\n";
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy"
                        .to_string()
                }
            });
            let outcome = suite::evaluate_on_bed(&loaded, &mut bed, &dir, &client, checks).await;
            (outcome, scrapes.load(Ordering::SeqCst))
        }
    };

    // Checks::All preserves both the rate-limit finding and the at-rest error.
    let (all_run, all_scrapes) = run_case(Checks::All, "out-all").await;
    assert!(
        all_scrapes >= 2,
        "expected at-rest scrape, got {all_scrapes}"
    );
    let CellRun::Checked(all_findings) = all_run else {
        panic!("expected Checked under Checks::All, got {all_run:?}");
    };
    assert!(
        all_findings.iter().any(|f| f.contains("rate limit")),
        "Checks::All must preserve rate-limit finding beside read error, got: {all_findings:?}"
    );
    assert!(
        all_findings.iter().any(|f| f.contains("503")),
        "Checks::All must include the at-rest read error, got: {all_findings:?}"
    );

    // Checks::UntilBroken stops on the rate-limit finding without reading at rest.
    let (mutant_run, mutant_scrapes) = run_case(Checks::UntilBroken, "out-mutant").await;
    assert_eq!(
        mutant_scrapes, 1,
        "Checks::UntilBroken should stop before at-rest reads, got {mutant_scrapes} scrapes"
    );
    let (findings, killed_by) = verdict("m", mutant_run);
    assert!(findings.is_empty(), "{findings:?}");
    assert!(
        killed_by
            .as_deref()
            .is_some_and(|s| s.contains("rate limit")),
        "rate-limit finding must kill mutant instead of becoming HarnessError: {killed_by:?}"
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
    assert_eq!(made, [crate::bed::RUN_MARKER]);
}

#[tokio::test]
async fn explain_read_failure_fails_mutant_while_controller_fallback_kills() {
    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let cell = cell::parse(
        "
shows: Controller cell with explain sampling.
controller: { replicas: [lead] }
workers: [{ name: only }]
script:
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "controller/explain-mutant".to_string(),
        dir: root.path().to_path_buf(),
        cell,
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: BTreeMap::new(),
    };

    let run_case = |metrics_body: &'static str, checks: Checks, tag: &str| {
        let loaded = loaded.clone();
        let client = client.clone();
        let dir = root.path().join(tag);
        fs::create_dir_all(&dir).unwrap();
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
            // First request is POST /v1/chat/completions; later requests are GET /policy/explain/*.
            *gateway_of(&mut bed) = writing(|n| {
                if n == 0 {
                    http_response("200 OK", "application/json", "{}")
                } else {
                    http_response("500 Internal Server Error", "text/plain", "explain down")
                }
            });
            *metrics_of(&mut bed) =
                writing(move |_| http_response("200 OK", "text/plain", metrics_body));
            suite::evaluate_on_bed(&loaded, &mut bed, &dir, &client, checks).await
        }
    };

    let clean_metrics = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n\
smg_worker_selection_total{policy=\"controller\"} 1\n";
    let (findings, killed_by) = verdict(
        "m",
        run_case(clean_metrics, Checks::UntilBroken, "out-explain-err").await,
    );
    assert!(killed_by.is_none(), "{killed_by:?}");
    assert!(
        findings[0].starts_with("the harness could not observe mutant `m`:")
            && findings[0].contains("could not read explain records"),
        "{findings:?}"
    );

    let fallback_metrics = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n\
smg_policy_placed_without_controller_total{reason=\"late\"} 1\n";
    let (findings, killed_by) = verdict(
        "m",
        run_case(fallback_metrics, Checks::UntilBroken, "out-fallback-kill").await,
    );
    assert!(findings.is_empty(), "{findings:?}");
    assert!(
        killed_by
            .as_deref()
            .is_some_and(|s| s.contains("smg_policy_placed_without_controller_total")),
        "{killed_by:?}"
    );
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
