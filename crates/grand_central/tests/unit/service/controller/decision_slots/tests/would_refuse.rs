//! The cases of the amount that a rate limit under `count-only` had no
//! room for, through a controller's deciders. The limit refuses nothing:
//! its request's frame is decided all the same, and the frame's answer
//! states the amount beside the decision (`Decision.would_refuse`). The
//! deciding thread takes the word behind each frame's decision, whatever
//! became of that decision: no later frame of the thread states it.

use serde_json::{json, Value};

use super::{
    encode::{frame_of, member_of, ENCODED, PUSHING},
    *,
};
use crate::service::controller::Controller;

/// The document of generation `generation` whose `bindings`, over
/// `profiles`, name the admission `batch`: on, with no load limit, under one rate limit that
/// counts one request a minute for each tenant and refuses none. It is
/// validated over the catalog a controller serves.
fn counting(generation: u64, profiles: &Value, bindings: &Value) -> AppliedSpec {
    let limit = json!({ "by": "tenant", "requests_per_minute": 1, "mode": "count-only" });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": profiles,
        "admissions": { "batch": { "enabled": true, "rate_limits": [limit] } },
        "bindings": bindings
    });
    let document: PolicySpec = serde_json::from_value(written).expect("a document of this build");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("a controller's catalog takes a counted rate limit")
}

/// [`counting`] for a single request: one profile, and one binding under
/// the admission.
pub(crate) fn counting_singles(generation: u64) -> AppliedSpec {
    let profiles = json!({ "p": { "pick": "random" } });
    let bindings = json!([{ "profile": "p", "admission": "batch" }]);
    counting(generation, &profiles, &bindings)
}

/// `frame` as a request of the tenant `tenant`.
pub(crate) fn of_tenant(mut frame: proto::DecideRequest, tenant: &str) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    let plain = proto::identity::Form::Plain(tenant.to_owned());
    facts.tenant = Some(proto::Identity { form: Some(plain) });
    frame
}

/// The amount that the decision of `answer` states a counted limit had no
/// room for.
pub(crate) fn stated(answer: &proto::DecideAnswer) -> proto::LimitAmount {
    match &answer.answer {
        Some(Answer::Decision(decision)) => decision.would_refuse(),
        other => panic!("a decision: {other:?}"),
    }
}

/// The frames that the admission's one limit counted as ones it would
/// refuse, as the store's engine writes them on the controller's page.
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

/// Asks the bed's one deciding thread three frames that `frame` makes, in
/// turn: a tenant's first, which the limit has room for, the same
/// tenant's second, which it has none for, and another tenant's first.
/// Each is picked. The second alone states the amount: the frame behind
/// it, the next of that thread, is charged with room and states none.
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

/// A frame that the counted limit has no room for is decided all the same,
/// and its answer states the amount: a single request's, a pair's and an
/// encode request's, each at the entry that decides it. A frame that the
/// limit has room for states none, the next frame of that thread too.
#[tokio::test]
async fn a_frame_that_a_counted_limit_lacks_room_for_states_the_amount_at_each_entry() {
    // A single request's frame.
    let mut singles = bed(Some(counting_singles(1)), true, (1, 8), []);
    asked_in_turn(&mut singles, |n| frame(n, u64::from(n))).await;

    // A pair's frame, at its prefill.
    let profiles = json!({ "p": { "pick": "random" } });
    let sides = json!({ "prefill": "p", "decode": "p" });
    let bindings = json!([
        { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
          "profiles": sides, "admission": "batch" },
        { "profile": "p" }
    ]);
    let mut pairs = bed(Some(counting(1, &profiles, &bindings)), true, (1, 8), []);
    let prefill = |n: u8| phased(frame(n, u64::from(n)), proto::Phase::Prefill);
    asked_in_turn(&mut pairs, prefill).await;

    // An encode request's frame, with its item.
    let healthy = |pick: &str| json!({ "filter": ["healthy"], "pick": pick });
    let profiles = json!({
        "encoders": healthy("random"),
        "prefills": healthy("random"),
        "decodes": healthy("random")
    });
    let sides = json!({ "encode": "encoders", "prefill": "prefills", "decode": "decodes" });
    let bindings = json!([{ "plan": "epd", "profiles": sides, "admission": "batch" }]);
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

/// The word of a frame that leaves as `Busy` ends with that frame. The
/// tenant's second frame is decided, and its charge leaves the amount with
/// its thread. The fence closes ahead of the hand-over, and `Busy` leaves
/// in the decision's place. The thread took the word behind the decision
/// all the same: the next frame, charged with room, states none.
#[tokio::test]
async fn the_word_of_a_frame_answered_busy_ends_with_its_frame() {
    let mut bed = bed(Some(counting_singles(1)), true, (1, 8), []);
    let answer = bed.ask(of_tenant(frame(1, 1), "a")).await;
    assert_eq!(stated(&answer), proto::LimitAmount::Unspecified);
    // The decision is made, and the read at the hand-over is past the
    // renew deadline.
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

/// The word of a frame whose decision panics ends with that frame. The
/// tenant's second frame is charged, and its charge leaves the amount with
/// its thread. The decision panics behind the charge and is answered
/// `Busy` with no reason. The thread took the word behind the catch all
/// the same: the next frame, charged with room, states none.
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
