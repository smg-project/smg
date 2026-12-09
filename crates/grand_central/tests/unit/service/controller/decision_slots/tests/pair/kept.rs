//! The case of a held pair's decode call whose answer does not leave,
//! where the pair's sessions rule keeps its decode from the profile.

use super::*;
use crate::{
    document::{Assignment, RulePlaced},
    engine::framework::admission::booked::tests::booked as booked_parts,
    service::controller::lifecycle::tests::a_dispatched,
};

/// What each load limit of the bed's admission reads, the prefills' first, and
/// how many parts stand booked under its engine.
fn booked_on(bed: &Bed) -> (Vec<f64>, usize) {
    bed.store.with_snapshot(|world| {
        let mut used = Vec::new();
        world
            .front()
            .admission_load_limits(|load_limit| used.push(load_limit.used));
        let admitted = world.spec().engine().admitted();
        (used, booked_parts(admitted.expect("an admission is on")))
    })
}

/// No count of sends takes a kept decode at its decode call's issue, so
/// the side's part books on behind the call. Where the call's answer does
/// not leave, its decider takes the issue back by itself and tells no
/// word through the file. The part ends at that take-back, as behind the
/// side's release: the lease may leave the file at that write, and no
/// later word would end it. The side stands chosen again.
#[tokio::test]
async fn a_kept_decodes_issue_its_decider_takes_back_ends_its_part() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "view": { "headers": ["x-session-id"] },
      "profiles": { "p": { "pick": "random" } },
      "bindings": [
        { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
          "profiles": { "prefill": "p", "decode": "p" },
          "sessions": { "sticky_header": "x-session-id", "inflight_cap": 65535 } },
        { "profile": "p" }
      ]
    }"#;
    let mut document: PolicySpec =
        serde_json::from_str(document).expect("a document of this build");
    let rule = document.bindings[0].sessions.as_mut();
    let rule = rule.expect("the pair's rule");
    (rule.assignment, rule.rule_placed) = (Assignment::Delegate, RulePlaced::Untold);
    let load_limits = serde_json::json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let spec = holding_with(document, load_limits, StageRegistry::builtin());
    let mut bed = bed(Some(spec), true, (1, 8), []);
    let at = bed.script.taken;
    let hand = Hand::new(GATEWAY);
    // A pair of the cases' one key, in a band the admission holds.
    let pair = |seed: u64, later: bool| {
        let mut frame = phased(keyed(7, seed), proto::Phase::Prefill);
        frame.facts.as_mut().expect("the frame's facts").priority = -100;
        frame.decode_later = later;
        frame
    };
    let sent = |bed: &Bed, id: u64, side: proto::Side| {
        let frame = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(id)
        };
        lifecycle::dispatched(&bed.store, &hand, &frame, at).expect("the frame reads");
    };

    // The key's first pair: each side claims its worker and is sent.
    let first = sides_of(&bed.ask(pair(1_001, false)).await);
    let first = first.first().expect("a lease a side").0;
    sent(&bed, first, proto::Side::Prefill);
    sent(&bed, first, proto::Side::Decode);
    settled(|| booked_on(&bed) == (vec![1.0, 1.0], 0)).await;

    // Its next pair sends its decode later: the side stands chosen, kept
    // from the profile, and its part books on behind the prefill's send.
    let id = lease_of(&bed.ask(pair(1_002, true)).await).id;
    sent(&bed, id, proto::Side::Prefill);
    settled(|| booked_on(&bed) == (vec![2.0, 2.0], 1)).await;
    let filed = bed.store.sides(GATEWAY, LeaseId(id));
    let filed = filed.and_then(|sides| sides.decode);
    let filed = filed.expect("the decode side on file");
    assert!(filed.untold && filed.state.is_chosen(), "{filed:?}");

    // The decode call states the pair's key and follows its pin. The
    // fence closes between its decision and its answer: the issue it
    // made is taken back by its decider.
    let mut call = call(3, id);
    let facts = call.facts.as_mut().expect("the case's frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(7)),
    });
    let steps = [Step::At(Duration::ZERO), Step::At(FENCED)];
    bed.script.steps.lock().extend(steps);
    let answer = bed.ask(call).await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(decode_on_file(&bed, id).0, LeaseState::Chosen);
    assert_eq!(
        booked_on(&bed),
        (vec![2.0, 1.0], 0),
        "the take-back ends the part the issue left booked"
    );
}
