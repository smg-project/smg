use super::*;
use crate::{
    engine::{
        framework::admission::booked::tests::{charged as kept_words, chosen as chosen_words},
        AdmissionResult,
    },
    service::controller::Controller,
};

pub(crate) fn admitting(role: &str, load_limit: &str, bindings: &str) -> AppliedSpec {
    let document = format!(
        r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{ "p": {{ "pick": "random" }} }},
              "admissions": {{ "batch": {{
                "load_limits": {{ "{role}": [{load_limit}] }},
                "scheduler": {{
                  "retry_after_s": {{ "min": 1, "max": 2 }},
                  "queues": [{{
                    "priority": 0, "size": 8, "timeout_ms": 60000
                  }}]
                }}
              }} }},
              "bindings": [{bindings}]
            }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("a controller's catalog takes an admission")
}

/// The controller declares `answering_refusal_blocks` so rate-limit, scheduler and `has-capacity`
/// refusal blocks validate on the standalone controller.
#[test]
fn a_controllers_catalog_accepts_a_written_refusal_block() {
    let rate_limit_doc = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "admissions": { "batch": { "rate_limits": [
            { "requests_per_minute": 600, "mode": "enforce",
              "refusal": { "status": 529, "headers": { "x-busy": "limit" } } }
          ] } },
          "bindings": [{ "profile": "p", "admission": "batch" }]
        }"#;
    let scheduler_doc = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "admissions": { "batch": {
            "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
              "mode": "enforce",
              "retry_after_s": { "min": 1, "max": 2 },
              "queues": [{ "priority": 0, "size": 4, "timeout_ms": 1000 }],
              "refusal": { "status": 503, "headers": { "x-busy": "queue" } }
            }
          } },
          "bindings": [{ "profile": "p", "admission": "batch" }]
        }"#;
    let capacity_doc = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": {
            "filter": ["healthy", { "has-capacity": {
              "refuse_when_all_overloaded": true,
              "refusal": { "status": 529, "headers": { "x-busy": "workers" } }
            } }],
            "pick": "random"
          } },
          "bindings": [{ "profile": "p" }]
        }"#;
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    for (name, raw) in [
        ("rate_limit", rate_limit_doc),
        ("scheduler", scheduler_doc),
        ("has_capacity", capacity_doc),
    ] {
        let document: PolicySpec = serde_json::from_str(raw).expect("valid spec JSON");
        document
            .validate_in(&catalog, &[])
            .unwrap_or_else(|err| panic!("{name}: expected controller catalog to accept: {err}"));
    }
}

#[test]
fn a_controllers_catalog_rejects_gateway_reserved_refusal_headers() {
    use crate::document::spec::{ProfileNames, SpecError};

    let catalog = Controller::served_catalog(StageRegistry::builtin());
    for header in [
        "x-smg-error-code",
        "x-smg-preempted",
        "x-smg-custom",
        "x-request-id",
        "request-id",
        "traceparent",
        "tracestate",
        "access-control-allow-origin",
        "access-control-expose-headers",
    ] {
        for (field, raw) in [
            (
                "admissions.batch.rate_limits[0].refusal.headers",
                format!(
                    r#"{{
                      "apiVersion": "smg.policy/v1",
                      "generation": 1,
                      "profiles": {{ "p": {{ "pick": "random" }} }},
                      "admissions": {{ "batch": {{ "rate_limits": [
                        {{ "requests_per_minute": 600, "mode": "enforce",
                          "refusal": {{ "headers": {{ "{header}": "other" }} }} }}
                      ] }} }},
                      "bindings": [{{ "profile": "p", "admission": "batch" }}]
                    }}"#
                ),
            ),
            (
                "admissions.batch.scheduler.refusal.headers",
                format!(
                    r#"{{
                      "apiVersion": "smg.policy/v1",
                      "generation": 1,
                      "profiles": {{ "p": {{ "pick": "random" }} }},
                      "admissions": {{ "batch": {{
                        "load_limits": {{ "single": [{{ "limit": 4, "metrics": [{{ "name": "sent.requests" }}] }}] }},
                        "scheduler": {{
                          "mode": "enforce",
                          "retry_after_s": {{ "min": 1, "max": 2 }},
                          "queues": [{{ "priority": 0, "size": 4, "timeout_ms": 1000 }}],
                          "refusal": {{ "headers": {{ "{header}": "other" }} }}
                        }}
                      }} }},
                      "bindings": [{{ "profile": "p", "admission": "batch" }}]
                    }}"#
                ),
            ),
        ] {
            let mut document: PolicySpec = serde_json::from_str(&raw).expect("valid spec JSON");
            let err = document.validate_in(&catalog, &[]).err();
            let Some(SpecError::BadField { path, value, .. }) = err else {
                panic!("expected controller catalog to reject {header} at {field}, got {err:?}");
            };
            assert_eq!(path, field);
            assert_eq!(value, header);
            document.bindings[0].admission = None;
            assert!(
                document.validate_in(&catalog, &[]).is_ok(),
                "unbound admission with {header} stays accepted"
            );
        }

        let cap_raw = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{
                "p": {{
                  "filter": ["healthy", {{ "has-capacity": {{
                    "refuse_when_all_overloaded": true,
                    "refusal": {{ "headers": {{ "{header}": "other" }} }}
                  }} }}],
                  "pick": "random"
                }},
                "plain": {{ "pick": "random" }}
              }},
              "bindings": [{{ "profile": "p" }}]
            }}"#
        );
        let mut cap_doc: PolicySpec = serde_json::from_str(&cap_raw).expect("valid spec JSON");
        let err = cap_doc.validate_in(&catalog, &[]).err();
        let Some(SpecError::BadField { path, value, .. }) = err else {
            panic!("expected controller catalog to reject {header} on has-capacity, got {err:?}");
        };
        assert_eq!(path, "profiles.p.filter[1].has-capacity.refusal.headers");
        assert_eq!(value, header);
        cap_doc.bindings[0].profile = Some(ProfileNames::One("plain".to_owned()));
        assert!(
            cap_doc.validate_in(&catalog, &[]).is_ok(),
            "unreached profile with {header} stays accepted"
        );
    }
}

fn judged(bed: &Bed) -> [u64; 2] {
    let mut judged = [0; 2];
    bed.store.deciding(|world| {
        let admitted = world.spec().engine().admitted();
        let admitted = admitted.expect("an admission that is on");
        admitted.counts(|count| {
            if count.band == Some(0) {
                match count.result {
                    AdmissionResult::Passed => judged[0] = count.count,
                    AdmissionResult::Held => judged[1] = count.count,
                    _ => {}
                }
            }
        });
    });
    judged
}

fn counted(bed: &Bed) -> (f64, u32) {
    let (mut used, mut workers) = (0.0, 0);
    bed.store.deciding(|world| {
        let admitted = world.spec().engine().admitted();
        let admitted = admitted.expect("an admission that is on");
        admitted.uses(|load_limit| {
            used = load_limit.used;
            workers = load_limit.workers;
        });
    });
    (used, workers)
}

#[tokio::test]
async fn an_admissions_load_limits_read_each_publication_of_the_load_monitor() {
    let load_limit =
        r#"{ "limit": 4, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] }"#;
    let spec = admitting(
        "single",
        load_limit,
        r#"{ "profile": "p", "admission": "batch" }"#,
    );
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let (store, objects, published) = (
        Arc::clone(&bed.store),
        Arc::clone(&bed.reads.objects),
        bed.reads.loads.clone(),
    );
    task.spawn(frame_loads::tell_engine(store, objects, published, stopped));

    let mut first = frame(1, 101);
    first.holds_requests = true;
    let answer = bed.ask(first).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!((judged(&bed), counted(&bed).1), ([1, 0], 0));

    let reports =
        ["w0", "w1", "w2"].map(|name| (format!("http://{name}:8000"), one_rank_load(0, 0.1, 10.0)));
    bed.loads
        .send_replace(LoadSnapshot::from_loads_for_test(reports.into()));
    let started = Instant::now();
    while counted(&bed).1 < 3 {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the task told no publication in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let answer = bed.ask(frame(2, 102)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(judged(&bed), [2, 0]);

    let full = ["w0", "w1", "w2"].map(|name| {
        let mut load = one_rank_load(0, 0.1, 10.0);
        load.loads[0].num_running_reqs = 4;
        (format!("http://{name}:8000"), load)
    });
    bed.loads
        .send_replace(LoadSnapshot::from_loads_for_test(full.into()));
    let started = Instant::now();
    while counted(&bed).0 < 12.0 {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the task told no full publication in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let mut third = frame(3, 103);
    third.holds_requests = true;
    let answer = bed.ask(third).await;
    assert!(matches!(outcome(&answer), Outcome::Queue(_)), "{answer:?}");
    assert_eq!(judged(&bed), [2, 1]);

    stop.send_replace(true);
    timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
}

#[tokio::test]
async fn a_pair_of_a_held_band_is_judged_at_a_controllers_decider() {
    let load_limit = r#"{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }"#;
    let bindings = r#"{ "plan": "pd-pair",
                        "profile": { "prefill": "p", "decode": "p" }, "admission": "batch" },
                      { "profile": "p" }"#;
    let mut bed = bed(
        Some(admitting("prefill", load_limit, bindings)),
        true,
        (2, 8),
        [],
    );
    let answer = bed.ask(phased(frame(1, 101), proto::Phase::Prefill)).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    assert_eq!(judged(&bed), [1, 0]);
}

fn limiting_pairs() -> AppliedSpec {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "admissions": { "batch": {
            "rate_limits": [{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]
          } },
          "bindings": [
            { "plan": "pd-pair",
              "profile": { "prefill": "p", "decode": "p" }, "admission": "batch" },
            { "profile": "p" }
          ]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("a controller's catalog takes a rate limit")
}

#[tokio::test]
async fn a_decode_calls_issue_taken_back_leaves_its_pairs_word_chosen_again() {
    let mut bed = bed(Some(limiting_pairs()), true, (1, 8), []);
    let words = |bed: &Bed| {
        bed.store.deciding(|world| {
            let admitted = world.spec().engine().admitted();
            let admitted = admitted.expect("an admission that is on");
            (kept_words(admitted), chosen_words(admitted))
        })
    };
    let mut asked = pair_frame(1, true);
    asked.body_tokens = 40;
    let answer = bed.ask(asked).await;
    let (_, sides) = pair_of(&answer);
    let id = sides.first().expect("the prefill's lease").0;
    let at = bed.script.taken;
    let prefill = sent(Side::Prefill);
    assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
    assert_eq!(words(&bed), (1, 1), "the decode stands chosen");
    // The fence moves during the call, so the decider withdraws the newly issued decode.
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(decode_on_file(&bed, id).0, LeaseState::Chosen);
    assert_eq!(words(&bed), (1, 1), "chosen again, and its word with it");
}

fn wire_refusal(answer: &proto::DecideAnswer) -> Option<(u32, Vec<(&str, &str)>)> {
    let Some(Answer::Decision(decision)) = &answer.answer else {
        panic!("expected a decision: {answer:?}");
    };
    decision.refusal.as_ref().map(|r| {
        (
            r.status,
            r.headers
                .iter()
                .map(|h| (h.name.as_str(), h.value.as_str()))
                .collect(),
        )
    })
}

fn refusing_spec(with_limit_and_sched: bool, with_cap: bool) -> AppliedSpec {
    let limit_refusal = if with_limit_and_sched {
        r#", "refusal": { "status": 403, "headers": { "x-busy": "budget" } }"#
    } else {
        ""
    };
    let sched_refusal = if with_limit_and_sched {
        r#", "refusal": { "status": 503, "headers": { "x-busy": "queue" } }"#
    } else {
        ""
    };
    let cap_refusal = if with_cap {
        r#", "refusal": { "status": 529, "headers": { "x-busy": "workers" } }"#
    } else {
        ""
    };
    let raw = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{ "p": {{
            "filter": ["healthy", {{ "has-capacity": {{ "refuse_when_all_overloaded": true{cap_refusal} }} }}],
            "pick": "round-robin"
          }} }},
          "admissions": {{ "batch": {{
            "rate_limits": [{{
              "by": "tenant", "requests_per_minute": 6, "mode": "enforce"{limit_refusal}
            }}],
            "load_limits": {{ "single": [{{ "limit": 1, "metrics": [{{ "name": "sent.requests" }}] }}] }},
            "scheduler": {{
              "mode": "enforce",
              "retry_after_s": {{ "min": 60, "max": 60 }},
              "queues": [{{ "priority": -1, "size": 1, "timeout_ms": 60000 }}]{sched_refusal}
            }}
          }} }},
          "bindings": [{{ "profile": "p", "admission": "batch" }}]
        }}"#
    );
    let doc: PolicySpec = serde_json::from_str(&raw).expect("valid spec");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let digest = doc.digest().expect("digest");
    AppliedSpec::validate_digested(&doc, digest, &catalog, &[]).expect("controller validates")
}

fn tenant_frame(id: u8, tenant: &str, priority: i32) -> proto::DecideRequest {
    let mut req = frame(id, u64::from(id));
    req.holds_requests = true;
    let facts = req.facts.as_mut().expect("facts");
    facts.priority = priority;
    facts.tenant = Some(proto::Identity {
        form: Some(proto::identity::Form::Plain(tenant.to_owned())),
    });
    req
}

async fn dispatch_answer(bed: &Bed, answer: &proto::DecideAnswer) {
    use crate::service::controller::lifecycle::{self, tests::a_dispatched};

    let id = LeaseId(lease_of(answer).id);
    let frame = a_dispatched(id.0);
    let hand = Hand::new(GATEWAY);
    lifecycle::dispatched(&bed.store, &hand, &frame, Instant::now()).expect("dispatched");
    settled(|| {
        let state = MemoryStore::get(&bed.store, GATEWAY, id).map(|record| record.state);
        matches!(state, Some(LeaseState::Dispatched { .. }))
    })
    .await;
}

#[tokio::test]
async fn a_decider_carries_refusal_blocks_for_limit_scheduler_and_overload_and_omits_defaults() {
    let mut with_blocks = bed(Some(refusing_spec(true, true)), true, (1, 1), []);
    for id in 1..=3 {
        let pick = with_blocks.ask(tenant_frame(id, "a", 0)).await;
        assert!(matches!(outcome(&pick), Outcome::Pick(_)), "pick {id}");
        assert_eq!(wire_refusal(&pick), None);
        dispatch_answer(&with_blocks, &pick).await;
    }

    let held = with_blocks.ask(tenant_frame(4, "a", -100)).await;
    assert!(
        matches!(outcome(&held), Outcome::Queue(_)),
        "held: {held:?}"
    );
    assert_eq!(wire_refusal(&held), Some((503, vec![("x-busy", "queue")])));

    let full = with_blocks.ask(tenant_frame(5, "a", -100)).await;
    assert!(matches!(outcome(&full), Outcome::Shed(_)), "full: {full:?}");
    assert_eq!(wire_refusal(&full), Some((503, vec![("x-busy", "queue")])));

    let over = with_blocks.ask(tenant_frame(6, "a", 0)).await;
    assert!(matches!(outcome(&over), Outcome::Shed(_)), "over: {over:?}");
    assert_eq!(
        wire_refusal(&over),
        Some((529, vec![("x-busy", "workers")]))
    );

    let limited = with_blocks.ask(tenant_frame(7, "a", 0)).await;
    assert!(
        matches!(outcome(&limited), Outcome::Shed(_)),
        "limited: {limited:?}"
    );
    assert_eq!(
        wire_refusal(&limited),
        Some((403, vec![("x-busy", "budget")]))
    );

    let mut bare = bed(Some(refusing_spec(false, false)), true, (1, 1), []);
    for id in 1..=3 {
        let pick = bare.ask(tenant_frame(id, "a", 0)).await;
        assert_eq!(wire_refusal(&pick), None, "bare pick {id}");
        dispatch_answer(&bare, &pick).await;
    }
    for (id, prio) in [(4, -100), (5, -100), (6, 0), (7, 0)] {
        let ans = bare.ask(tenant_frame(id, "a", prio)).await;
        assert!(
            !matches!(outcome(&ans), Outcome::Pick(_)),
            "bare {id}: {ans:?}"
        );
        assert_eq!(wire_refusal(&ans), None, "bare {id}");
    }
}

#[tokio::test]
async fn a_fenced_busy_or_panicking_frame_drains_its_refusal_block() {
    let mut drain = bed(Some(refusing_spec(true, false)), true, (1, 1), []);
    for id in 1..=3 {
        let pick = drain.ask(tenant_frame(id, "a", 0)).await;
        assert!(matches!(outcome(&pick), Outcome::Pick(_)), "pick {id}");
        dispatch_answer(&drain, &pick).await;
    }
    for (id, prio) in [(4, -100), (5, -100), (6, 0)] {
        let ans = drain.ask(tenant_frame(id, "a", prio)).await;
        assert!(!matches!(outcome(&ans), Outcome::Pick(_)), "setup {id}");
    }
    let limited = drain.ask(tenant_frame(7, "a", 0)).await;
    assert_eq!(
        wire_refusal(&limited),
        Some((403, vec![("x-busy", "budget")]))
    );

    drain
        .script
        .steps
        .lock()
        .extend([Step::At(Duration::ZERO), Step::At(FENCED)]);
    let fenced_busy = drain.ask(tenant_frame(8, "a", 0)).await;
    assert_eq!(busy(&fenced_busy), Reason::NotLeader);
    drain
        .script
        .steps
        .lock()
        .push_back(Step::At(Duration::ZERO));
    let after_busy = drain.ask(tenant_frame(9, "b", 0)).await;
    assert!(matches!(outcome(&after_busy), Outcome::Shed(_)));
    assert_eq!(
        wire_refusal(&after_busy),
        None,
        "stale 403 block from fenced Busy must not leak onto default overload shed"
    );

    drain
        .script
        .steps
        .lock()
        .extend([Step::At(Duration::ZERO), Step::Panic]);
    let panicked = drain.ask(tenant_frame(10, "a", 0)).await;
    assert_eq!(busy(&panicked), Reason::Unspecified);
    assert_eq!(drain.counts.faults.load(Ordering::Relaxed), 1);
    drain
        .script
        .steps
        .lock()
        .push_back(Step::At(Duration::ZERO));
    let after_panic = drain.ask(tenant_frame(11, "b", 0)).await;
    assert!(matches!(outcome(&after_panic), Outcome::Shed(_)));
    assert_eq!(
        wire_refusal(&after_panic),
        None,
        "stale 403 block from panicking frame must not leak onto default overload shed"
    );
}
