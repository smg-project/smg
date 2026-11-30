use super::intern;

thread_local! {
    /// How many names this thread asked [`intern`] for: a case reads it
    /// around a call to show that the call takes no name from the table,
    /// and so not the table's lock.
    pub(crate) static ASKED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };

    /// Whether this thread's asks for a name's number find the numbers
    /// spent: a case sets it around the build of an engine, to hold what a
    /// request that names a profile with no number is answered.
    #[cfg(feature = "in-process")]
    pub(crate) static SPENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[test]
fn a_name_is_interned_once() {
    let a = intern("plugin-a");
    let b = intern("plugin-a");
    assert!(std::ptr::eq(a, b), "one allocation per distinct name");
    assert_ne!(intern("plugin-b"), a);
}

/// A name keeps one number however often it is asked for, and two names
/// bear two. The numbers start at one and end at 65,535: a name past them
/// is given none, and the names numbered before it keep theirs.
#[cfg(feature = "in-process")]
#[test]
fn a_name_is_numbered_once_and_the_numbers_end() {
    use super::{number_among, numbered, Numbered};

    let turns = numbered("numbered-turns").expect("a number");
    assert_eq!(numbered("numbered-turns"), Some(turns));
    assert_ne!(numbered("numbered-first"), Some(turns));

    let mut names = Numbered::default();
    let last = usize::from(u16::MAX);
    for at in 1..=last {
        let number = number_among(&mut names, &at.to_string());
        assert_eq!(number.map(|number| usize::from(number.get())), Some(at));
    }
    assert_eq!(number_among(&mut names, "one more"), None);
    assert_eq!(names.len(), last, "a name with no number is not kept");
    let first = number_among(&mut names, "1");
    assert_eq!(first.map(std::num::NonZeroU16::get), Some(1));
}
