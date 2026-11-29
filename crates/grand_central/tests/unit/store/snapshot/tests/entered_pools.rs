//! The cases of the fact a write in place pays its own build by
//! ([`enters_pool`]): whether the row laid over a standing one puts its
//! worker in a pool it did not stand in, read row against row.

use super::{super::enters_pool, facts};
use crate::engine::view::Role;

/// A model the old list does not name enters a pool wherever it stands in
/// the new list, and where the role moved any model does. The same names
/// in another order, a name less and a name twice enter none.
#[test]
fn a_row_enters_a_pool_by_a_new_name_or_by_a_moved_role() {
    let single = |models: &[&str]| facts("http://a:8000", Role::Single, models);
    let decode = |models: &[&str]| facts("http://a:8000", Role::Decode, models);
    let enters = |old: &[&str], new: &[&str]| enters_pool(&single(old), &single(new));
    assert!(!enters(&["a", "b"], &["a", "b"]), "a refresh");
    assert!(!enters(&["a", "b"], &["b", "a"]), "another order");
    assert!(!enters(&["a", "b"], &["a"]), "a name less");
    assert!(!enters(&["a"], &["a", "a"]), "a name twice");
    assert!(enters(&[], &["a"]), "a first name");
    assert!(enters(&["a"], &["a", "b"]), "at the end");
    assert!(enters(&["a", "b"], &["c", "a", "b"]), "at the head");
    assert!(enters(&["a", "b"], &["a", "c", "b"]), "in between");
    assert!(enters(&["a", "a"], &["a", "b"]), "in a double's place");
    // The role moved: each model the new list holds is a pool entered.
    let moved = |new: &[&str]| enters_pool(&single(&["a"]), &decode(new));
    assert!(moved(&["a"]), "a moved role");
    assert!(!moved(&[]), "a moved role, no model");
}
