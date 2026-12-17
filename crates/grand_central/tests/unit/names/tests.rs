use super::intern;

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

/// Custom profile names are interned up to the cap, returning names reuse their allocation,
/// built-in names consume no slots, and overflow or oversized names collapse to `other`.
#[cfg(feature = "in-process")]
#[test]
fn custom_profile_names_are_bounded_and_returning_names_reuse_their_entry() {
    use std::{collections::HashSet, ptr};

    use super::{
        intern_profile_among, MAX_INTERNED_PROFILES, MAX_PROFILE_LABEL_BYTES, PROFILE_OTHER,
    };
    use crate::document::spec::PRESETS;

    let mut names = HashSet::new();
    for preset in PRESETS {
        assert_eq!(intern_profile_among(&mut names, preset, 4), preset);
    }
    assert!(names.is_empty(), "presets consume no custom slots");

    let oversized = "x".repeat(MAX_PROFILE_LABEL_BYTES + 1);
    assert_eq!(
        intern_profile_among(&mut names, &oversized, 4),
        PROFILE_OTHER
    );
    assert!(names.is_empty(), "oversized name consumes no slot");

    let first = intern_profile_among(&mut names, "canary-0", 4);
    for i in 1..4 {
        let name = format!("canary-{i}");
        assert_eq!(intern_profile_among(&mut names, &name, 4), name);
    }
    assert_eq!(names.len(), 4);
    assert_eq!(
        intern_profile_among(&mut names, "canary-overflow", 4),
        PROFILE_OTHER
    );
    assert_eq!(names.len(), 4, "overflow does not grow the table");
    let returned = intern_profile_among(&mut names, "canary-0", 4);
    assert!(ptr::eq(first, returned), "returning name reuses its entry");
    assert_eq!(MAX_INTERNED_PROFILES, 1024);
}
