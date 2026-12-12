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
    assert_eq!(answer_of_decision_more(Some(refused), TOLD), refused);
    assert_eq!(answer_of_decision_more(Some(SATURATED), TOLD), SATURATED);
    let wait = Unplaced::PrefillsFull;
    assert_eq!(answer_of_decision_more(Some(wait), TOLD), TOLD);
    let partnered = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "partnered",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    };
    assert_eq!(answer_of_decision_more(Some(partnered), TOLD), TOLD);
    assert_eq!(
        answer_of_decision_more(Some(Unplaced::NoWorkers), TOLD),
        TOLD
    );
    assert_eq!(answer_of_decision_more(None, TOLD), TOLD);
}

#[test]
fn only_a_whole_pair_gets_one_more_decision_when_the_rule_takes_no_decode() {
    let named = sided(TOLD, Some(PairSide::Decode));
    for whole in [false, true] {
        let first = FirstShed::read(Some(TOLD), whole, true).expect("no encoder shed");
        let answer = first.no_decode(Unplaced::NoWorkers, |_| None);
        assert_eq!(answer, if whole { Ok(named) } else { Err(named) });
    }
}
