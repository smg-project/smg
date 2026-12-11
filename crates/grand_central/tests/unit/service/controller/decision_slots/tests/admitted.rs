//! The cases of an admission that is on under a controller's deciders. A
//! request of a held band is judged and counted at its decision, and a
//! pair at its prefill. The load limits read each publication of the load
//! monitor. Under a limit of tokens, a decode call's issue that its
//! decider takes back leaves the word of its pair's charge with the
//! decode, chosen again.

use super::*;
use crate::{
    engine::{
        framework::admission::booked::tests::{charged as kept_words, chosen as chosen_words},
        AdmissionResult,
    },
    service::controller::Controller,
};

/// A document of generation 1 whose `bindings` name the admission `batch`:
/// on under `count-only` with `load_limit` under `role`, and holding
/// band 0 and every band under it. It is validated over the catalog a
/// controller serves.
pub(crate) fn admitting(role: &str, load_limit: &str, bindings: &str) -> AppliedSpec {
    let document = format!(
        r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "view": {{ "max_report_age_ms": 60000 }},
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
        .expect("a controller's catalog takes an admission under count-only")
}

/// A controller answers no request, so it says no word of a `refusal`
/// block, whatever catalog it is handed. Over the catalog a controller
/// serves, a document whose admission that is on writes one is refused at
/// the block's path, as under any host that answers by none: over the
/// stock catalog, and over one that came saying the word.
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
}

/// What the bed's admission counted of band 0: the requests that passed,
/// then those it would hold.
fn judged(bed: &Bed) -> [u64; 2] {
    let mut judged = [0; 2];
    bed.store.deciding(|world| {
        let admitted = world.spec().engine().admitted();
        let admitted = admitted.expect("an admission that is on");
        admitted.counts(|count| {
            if count.band == Some(0) {
                judged[usize::from(count.result == AdmissionResult::WouldHold)] = count.count;
            }
        });
    });
    judged
}

/// The workers the admission's one load limit counts: none ahead of its list's
/// first ask.
fn counted(bed: &Bed) -> u32 {
    let mut workers = 0;
    bed.store.deciding(|world| {
        let admitted = world.spec().engine().admitted();
        let admitted = admitted.expect("an admission that is on");
        admitted.uses(|load_limit| workers = load_limit.workers);
    });
    workers
}

/// The serve's task tells the store's engine each publication of the load
/// monitor ([`frame_loads::tell_engine`]), and an admission's load limits read
/// it. The load limit here reads each worker's running requests.
///
/// The first frame enters the three workers under a snapshot that holds no
/// report. The load limit counts none of them, and the frame is counted
/// `would-hold` and placed all the same. The monitor then publishes a
/// report of each. The task tells the engine, the load limit counts the three,
/// and the next frame is counted `passed`. No decision restates a load limit
/// behind its list's first ask: with no task the second frame is counted
/// `would-hold` too.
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
    let (store, published) = (Arc::clone(&bed.store), bed.reads.loads.clone());
    task.spawn(frame_loads::tell_engine(store, published, stopped));

    let answer = bed.ask(frame(1, 101)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!((judged(&bed), counted(&bed)), ([0, 1], 0));

    let reports =
        ["w0", "w1", "w2"].map(|name| (format!("http://{name}:8000"), one_rank_load(0, 0.1, 10.0)));
    bed.loads
        .send_replace(LoadSnapshot::from_loads_for_test(reports.into()));
    let started = Instant::now();
    while counted(&bed) < 3 {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the task told no publication in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let answer = bed.ask(frame(2, 102)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(judged(&bed), [1, 1]);

    stop.send_replace(true);
    timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
}

/// A pair's frame is judged at its prefill, by the engine's own pair
/// decision, which a controller's decider runs. The load limit reads the sends
/// to the prefills alone. It counts the role's worker with no report, and
/// the pair passes and is placed.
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

/// A document of generation 1 whose pair binding names the admission
/// `batch`: on with no load limit, under one limit of sixty tokens a
/// minute by admission, in `enforce`. It is validated over the catalog a
/// controller serves.
fn limiting_pairs() -> AppliedSpec {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": { "max_report_age_ms": 60000 },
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

/// A decode call's answer that does not leave takes its own issue back,
/// and no word of the file says so. Under a document that states a limit
/// of tokens the word of the pair's charge waited behind that call for the
/// pair's next word. It stands with the decode again, chosen as the side
/// is: the prefill's last word still ends the word of a pair whose decode
/// never went.
#[tokio::test]
async fn a_decode_calls_issue_taken_back_leaves_its_pairs_word_chosen_again() {
    let mut bed = bed(Some(limiting_pairs()), true, (1, 8), []);
    // The words that the engine in force keeps, and how many of them are a
    // pair's whose decode stands chosen.
    let words = |bed: &Bed| {
        bed.store.deciding(|world| {
            let admitted = world.spec().engine().admitted();
            let admitted = admitted.expect("an admission that is on");
            (kept_words(admitted), chosen_words(admitted))
        })
    };
    // A pair of forty tokens, asked with its decode later, and its prefill
    // dispatched.
    let mut asked = pair_frame(1, true);
    asked.body_tokens = 40;
    let answer = bed.ask(asked).await;
    let (_, sides) = pair_of(&answer);
    let id = sides.first().expect("the prefill's lease").0;
    let at = bed.script.taken;
    let prefill = sent(Side::Prefill);
    assert!(bed.store.dispatched(GATEWAY, LeaseId(id), prefill, at));
    assert_eq!(words(&bed), (1, 1), "the decode stands chosen");
    // The call's answer does not leave: the fence moved under its
    // decision, and its decider takes the issue back.
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call(1, id)).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(decode_on_file(&bed, id).0, LeaseState::Chosen);
    assert_eq!(words(&bed), (1, 1), "chosen again, and its word with it");
}
