//! When a `count-only` rate limit runs out of room, `Decision.would_refuse` reports the amount
//! without blocking the request. The deciding thread must clear it after each decision, even
//! when the reply is `Busy` or the thread catches a panic.

use serde_json::{json, Value};

use super::{
    encode::{frame_of, member_of, ENCODED, PUSHING},
    *,
};
use crate::service::controller::Controller;

/// Bind the requests being counted to `batch`. This admission is on with no load limit.
fn counting(generation: u64, profiles: &Value, bindings: &Value) -> AppliedSpec {
    let limit = json!({ "by": "tenant", "requests_per_minute": 1, "mode": "count-only" });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": profiles,
        "admissions": { "batch": { "rate_limits": [limit] } },
        "bindings": bindings
    });
    let document: PolicySpec = serde_json::from_value(written).expect("a document of this build");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("a controller's catalog takes a counted rate limit")
}

pub(crate) fn counting_singles(generation: u64) -> AppliedSpec {
    let profiles = json!({ "p": { "pick": "random" } });
    let bindings = json!([{ "profile": "p", "admission": "batch" }]);
    counting(generation, &profiles, &bindings)
}

pub(crate) fn of_tenant(mut frame: proto::DecideRequest, tenant: &str) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    let plain = proto::identity::Form::Plain(tenant.to_owned());
    facts.tenant = Some(proto::Identity { form: Some(plain) });
    frame
}

pub(crate) fn stated(answer: &proto::DecideAnswer) -> proto::LimitAmount {
    match &answer.answer {
        Some(Answer::Decision(decision)) => decision.would_refuse(),
        other => panic!("a decision: {other:?}"),
    }
}

fn lacked(bed: &Bed) -> u64 {
    let mut page = String::new();
    bed.store
        .deciding(|world| world.applied().render_series(&mut page));
    let name = "smg_policy_admission_rate_limit_requests_total";
    let row = format!(r#"{name}{{admission="batch",rate_limit="0",result="would-refuse""#);
    let count = |line: &str| -> u64 {
        let (_, count) = line.rsplit_once(' ').expect("a row's count");
        count.parse().expect("a count")
    };
    let rows = page.lines().filter(|line| line.starts_with(&row));
    rows.map(count).sum()
}

/// Use one deciding thread so tenant b's first frame would expose a leaked amount from tenant a.
async fn asked_in_turn(bed: &mut Bed, frame: impl Fn(u8) -> proto::DecideRequest) {
    let none = proto::LimitAmount::Unspecified;
    let frames = [
        (1, "a", none),
        (2, "a", proto::LimitAmount::Requests),
        (3, "b", none),
    ];
    for (n, tenant, amount) in frames {
        let answer = bed.ask(of_tenant(frame(n), tenant)).await;
        assert!(
            matches!(outcome(&answer), Outcome::Pick(_)),
            "{n}: {answer:?}"
        );
        assert_eq!(
            stated(&answer),
            amount,
            "the frame {n}, of the tenant {tenant}"
        );
    }
    assert_eq!(lacked(bed), 1, "one frame had no room");
}

#[tokio::test]
async fn a_frame_that_a_counted_limit_lacks_room_for_states_the_amount_at_each_entry() {
    let mut singles = bed(Some(counting_singles(1)), true, (1, 8), []);
    asked_in_turn(&mut singles, |n| frame(n, u64::from(n))).await;

    let profiles = json!({ "p": { "pick": "random" } });
    let sides = json!({ "prefill": "p", "decode": "p" });
    let bindings = json!([
        { "plan": "pd-pair",
          "profile": sides, "admission": "batch" },
        { "profile": "p" }
    ]);
    let mut pairs = bed(Some(counting(1, &profiles, &bindings)), true, (1, 8), []);
    let prefill = |n: u8| phased(frame(n, u64::from(n)), proto::Phase::Prefill);
    asked_in_turn(&mut pairs, prefill).await;

    let healthy = |pick: &str| json!({ "filter": ["healthy"], "pick": pick });
    let profiles = json!({
        "encoders": healthy("random"),
        "prefills": healthy("random"),
        "decodes": healthy("random")
    });
    let sides = json!({ "encode": "encoders", "prefill": "prefills", "decode": "decodes" });
    let bindings = json!([{ "plan": "epd", "profile": sides, "admission": "batch" }]);
    let mut encodes = bed(Some(counting(1, &profiles, &bindings)), true, (1, 8), []);
    let roles = [
        ("ep0", Role::Prefill),
        ("ed0", Role::Decode),
        ("ee0", Role::Encode),
    ];
    for (name, role) in roles {
        let (store, objects) = (&encodes.store, &encodes.reads.objects);
        member_of(store, objects, ENCODED, name, role, PUSHING);
    }
    let with_an_item = |n: u8| frame_of(ENCODED, n, 1, WireModes::NONE, None);
    asked_in_turn(&mut encodes, with_an_item).await;
}

#[tokio::test]
async fn the_word_of_a_frame_answered_busy_ends_with_its_frame() {
    let mut bed = bed(Some(counting_singles(1)), true, (1, 8), []);
    let answer = bed.ask(of_tenant(frame(1, 1), "a")).await;
    assert_eq!(stated(&answer), proto::LimitAmount::Unspecified);
    // The clock crosses the renewal deadline between the decision and handover.
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(of_tenant(frame(2, 2), "a")).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(lacked(&bed), 1, "the frame was charged, and had no room");
    // The fence stands open again for the next frame.
    bed.script.steps.lock().push_back(Step::At(Duration::ZERO));
    let answer = bed.ask(of_tenant(frame(3, 3), "b")).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    assert_eq!(stated(&answer), proto::LimitAmount::Unspecified);
}

#[tokio::test]
async fn the_word_of_a_frame_whose_decision_panics_ends_with_its_frame() {
    let mut bed = bed(Some(counting_singles(1)), true, (1, 8), []);
    let answer = bed.ask(of_tenant(frame(1, 1), "a")).await;
    assert_eq!(stated(&answer), proto::LimitAmount::Unspecified);
    // The second read of the clock panics: the frame was charged by then.
    let steps = [Step::At(Duration::ZERO), Step::Panic];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(of_tenant(frame(2, 2), "a")).await;
    assert_eq!(busy(&answer), Reason::Unspecified);
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);
    assert_eq!(lacked(&bed), 1, "the frame was charged, and had no room");
    let answer = bed.ask(of_tenant(frame(3, 3), "b")).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    assert_eq!(stated(&answer), proto::LimitAmount::Unspecified);
}
