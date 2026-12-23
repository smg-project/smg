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

/// The controller disables `refusal` even if the registry supports it. It sends no client response.
#[test]
fn a_controllers_catalog_refuses_a_written_refusal_block() {
    use crate::document::spec::SpecError;

    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "admissions": { "batch": { "rate_limits": [
            { "requests_per_minute": 600, "refusal": { "status": 529 } }
          ] } },
          "bindings": [{ "profile": "p", "admission": "batch" }]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let path = "admissions.batch.rate_limits[0].refusal";
    let said = StageRegistry::builtin().answering_refusal_blocks();
    for handed in [StageRegistry::builtin(), said] {
        let catalog = Controller::served_catalog(handed);
        let refused = document.validate_in(&catalog, &[]).err();
        assert!(
            matches!(&refused, Some(SpecError::NotInBuild { path: at, .. }) if at == path),
            "{refused:?}"
        );
    }

    let capacity_doc = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": {
            "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true, "refusal": { "status": 529 } } }],
            "pick": "random"
          } },
          "bindings": [{ "profile": "p" }]
        }"#;
    let capacity_doc: PolicySpec = serde_json::from_str(capacity_doc).expect("valid spec");
    let capacity_path = "profiles.p.filter[1].has-capacity.refusal";
    let said = StageRegistry::builtin().answering_refusal_blocks();
    for handed in [StageRegistry::builtin(), said] {
        let catalog = Controller::served_catalog(handed);
        let refused = capacity_doc.validate_in(&catalog, &[]).err();
        assert!(
            matches!(&refused, Some(SpecError::NotInBuild { path: at, .. }) if at == capacity_path),
            "{refused:?}"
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
