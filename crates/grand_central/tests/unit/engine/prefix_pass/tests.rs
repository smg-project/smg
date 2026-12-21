use super::*;

pub(crate) fn forget_prefix_pass() {
    LAST_PASS.set(PrefixPass::NONE);
}

#[test]
fn a_take_clears_whoever_wrote_and_answers_only_the_writer() {
    let (writer, other) = (PrefixStageId::next(), PrefixStageId::next());
    forget_prefix_pass();
    keep_prefix_pass(writer, 3, 1.5);
    assert_eq!(take_prefix_pass(other, 0), None);
    assert_eq!(take_prefix_pass(writer, 0), None);
    keep_prefix_pass(writer, 3, 1.5);
    assert_eq!(take_prefix_pass(writer, 0), Some((3, 1.5, None)));
    assert_eq!(take_prefix_pass(writer, 0), None);
}

#[test]
fn the_first_stage_to_keep_holds_the_slot() {
    let (first, later) = (PrefixStageId::next(), PrefixStageId::next());
    forget_prefix_pass();
    keep_prefix_pass(first, 2, 0.5);
    keep_prefix_pass(later, 9, 9.0);
    withdraw_prefix_pass(later);
    assert_eq!(take_prefix_pass(first, 0), Some((2, 0.5, None)));
    keep_prefix_pass(first, 2, 0.5);
    withdraw_prefix_pass(first);
    assert_eq!(take_prefix_pass(first, 0), None);
}

#[test]
fn a_new_stage_takes_a_number_of_its_own() {
    let (one, two) = (PrefixStageId::next(), PrefixStageId::next());
    assert_ne!(one, two);
    assert_ne!(one.0, 0);
    assert_ne!(two.0, 0);
}
