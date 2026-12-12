//! The call's answer behind the one decision more of a pair's rule ([`answer_of_decision_more`]).

use super::*;

/// The answer for a decode list the rule emptied, kept for the decision more.
const TOLD: Unplaced = Unplaced::Shed {
    reason: ShedReason::NoEndpoints,
    emptied_by: "admits",
    retry_after_secs: 1,
    side: None,
};

/// A shed as saturated, made on a thread whose last decision stated no list it was over.
const SATURATED: Unplaced = Unplaced::Shed {
    reason: ShedReason::Saturated,
    emptied_by: "not-overloaded",
    retry_after_secs: 1,
    side: None,
};

#[test]
fn a_refusal_or_a_saturated_shed_answers_and_a_wait_or_other_shed_leaves_the_rules_answer() {
    let refused = Unplaced::Refused(DecisionRefused::Faulted);
    assert_eq!(answer_of_decision_more(Err(refused), TOLD), refused);
    assert_eq!(answer_of_decision_more(Err(SATURATED), TOLD), SATURATED);
    let wait = Unplaced::PrefillsFull;
    assert_eq!(answer_of_decision_more(Err(wait), TOLD), TOLD);
    let partnered = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "partnered",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    };
    assert_eq!(answer_of_decision_more(Err(partnered), TOLD), TOLD);
    let no_workers = Unplaced::NoWorkers;
    assert_eq!(answer_of_decision_more(Err(no_workers), TOLD), TOLD);
}
