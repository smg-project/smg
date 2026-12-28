#[cfg(any(feature = "in-process", feature = "wasm", feature = "controller"))]
use std::{cell::RefCell, collections::HashSet};

#[cfg(any(feature = "wasm", feature = "controller"))]
use super::intern_plugin_among;
#[cfg(feature = "in-process")]
use super::intern_profile_among;

#[cfg(feature = "in-process")]
thread_local! {
    static LOCAL_PROFILE_TABLE: RefCell<Option<(HashSet<&'static str>, usize)>> = const { RefCell::new(None) };
}

#[cfg(any(feature = "wasm", feature = "controller"))]
thread_local! {
    static LOCAL_PLUGIN_TABLE: RefCell<Option<(HashSet<&'static str>, usize)>> = const { RefCell::new(None) };
}

#[cfg(feature = "in-process")]
pub(super) fn intern_test_profile(name: &str) -> Option<(&'static str, Option<(usize, usize)>)> {
    LOCAL_PROFILE_TABLE.with_borrow_mut(|slot| {
        let (names, cap) = slot.as_mut()?;
        Some(intern_profile_among(names, name, *cap))
    })
}

#[cfg(feature = "in-process")]
pub(crate) fn with_profile_cap<R>(cap: usize, f: impl FnOnce() -> R) -> (R, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            LOCAL_PROFILE_TABLE.set(None);
        }
    }
    LOCAL_PROFILE_TABLE.set(Some((HashSet::new(), cap)));
    let _reset = Reset;
    let out = f();
    let len =
        LOCAL_PROFILE_TABLE.with_borrow(|slot| slot.as_ref().map_or(0, |(names, _)| names.len()));
    (out, len)
}

#[cfg(any(feature = "wasm", feature = "controller"))]
pub(super) fn with_plugin_table<R, F: FnOnce(&mut HashSet<&'static str>, usize) -> R>(
    f: F,
) -> Result<R, F> {
    LOCAL_PLUGIN_TABLE.with_borrow_mut(|slot| match slot.as_mut() {
        Some((names, cap)) => Ok(f(names, *cap)),
        None => Err(f),
    })
}

#[cfg(any(feature = "wasm", feature = "controller"))]
pub(crate) fn with_plugin_cap<R>(cap: usize, f: impl FnOnce() -> R) -> (R, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            LOCAL_PLUGIN_TABLE.set(None);
        }
    }
    LOCAL_PLUGIN_TABLE.set(Some((HashSet::new(), cap)));
    let _reset = Reset;
    let out = f();
    let len =
        LOCAL_PLUGIN_TABLE.with_borrow(|slot| slot.as_ref().map_or(0, |(names, _)| names.len()));
    (out, len)
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn plugin_names_are_bounded_and_returning_names_reuse_their_entry() {
    use std::ptr;

    use super::{check_plugin_name, intern_plugin, MAX_INTERNED_PLUGINS, MAX_PLUGIN_NAME_BYTES};

    let ((), held) = with_plugin_cap(2, || {
        check_plugin_name("unchecked-a").expect("check fits under cap");
        check_plugin_name("unchecked-b").expect("check consumes no slot");
        check_plugin_name("unchecked-c").expect("still room after checks");
        let a = intern_plugin("plugin-a").expect("first plugin name");
        let b = intern_plugin("plugin-a").expect("same plugin name");
        assert!(ptr::eq(a, b), "one allocation per distinct name");
        assert_ne!(intern_plugin("plugin-b").expect("second plugin name"), a);
        check_plugin_name("plugin-a").expect("admitted name still passes check at cap");
        let err = check_plugin_name("plugin-c").expect_err("new name refused by check at cap");
        assert!(err.contains("2 distinct plugin names"), "{err}");
    });
    assert_eq!(held, 2);

    assert_eq!(MAX_INTERNED_PLUGINS, 1024);
    assert_eq!(MAX_PLUGIN_NAME_BYTES, 256);

    let mut names = HashSet::new();
    let oversized = "p".repeat(MAX_PLUGIN_NAME_BYTES + 1);
    let err = intern_plugin_among(&mut names, &oversized, 4).expect_err("oversized refused");
    assert!(err.contains("256"), "{err}");
    assert!(names.is_empty(), "oversized plugin name consumes no slot");

    let first = intern_plugin_among(&mut names, "plugin-0", 4).expect("slot 0");
    for i in 1..4 {
        let name = format!("plugin-{i}");
        assert_eq!(intern_plugin_among(&mut names, &name, 4), Ok(name.as_str()));
    }
    assert_eq!(names.len(), 4);
    for i in 4..1_050 {
        let name = format!("plugin-{i}");
        let err = intern_plugin_among(&mut names, &name, 4).expect_err("overflow refused");
        assert!(err.contains("4 distinct plugin names"), "{err}");
    }
    assert_eq!(names.len(), 4, "overflow does not grow the plugin table");
    let returned = intern_plugin_among(&mut names, "plugin-0", 4).expect("admitted name");
    assert!(ptr::eq(first, returned), "returning name reuses its entry");

    let mut fresh = HashSet::new();
    let longest = "p".repeat(MAX_PLUGIN_NAME_BYTES);
    assert_eq!(
        intern_plugin_among(&mut fresh, &longest, 4),
        Ok(longest.as_str())
    );
    let utf8_fit = "é".repeat(MAX_PLUGIN_NAME_BYTES / 2);
    assert_eq!(utf8_fit.len(), MAX_PLUGIN_NAME_BYTES);
    assert_eq!(
        intern_plugin_among(&mut fresh, &utf8_fit, 4),
        Ok(utf8_fit.as_str())
    );
    let err = intern_plugin_among(&mut fresh, &"é".repeat(MAX_PLUGIN_NAME_BYTES / 2 + 1), 4)
        .expect_err("utf8 byte limit refused");
    assert!(err.contains("258 bytes"), "{err}");
}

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

#[cfg(feature = "in-process")]
#[test]
fn custom_profile_names_are_bounded_and_returning_names_reuse_their_entry() {
    use std::ptr;

    use super::{MAX_INTERNED_PROFILES, MAX_PROFILE_LABEL_BYTES, PRESETS, PROFILE_OTHER};

    let mut names = HashSet::new();
    for preset in PRESETS {
        assert_eq!(intern_profile_among(&mut names, preset, 4).0, preset);
    }
    assert!(names.is_empty(), "presets consume no custom slots");

    let oversized = "x".repeat(MAX_PROFILE_LABEL_BYTES + 1);
    assert_eq!(
        intern_profile_among(&mut names, &oversized, 4),
        (PROFILE_OTHER, Some((0, 4)))
    );
    assert!(names.is_empty(), "oversized name consumes no slot");

    let first = intern_profile_among(&mut names, "canary-0", 4).0;
    for i in 1..4 {
        let name = format!("canary-{i}");
        assert_eq!(intern_profile_among(&mut names, &name, 4).0, name);
    }
    assert_eq!(names.len(), 4);
    assert_eq!(
        intern_profile_among(&mut names, "canary-overflow", 4),
        (PROFILE_OTHER, Some((4, 4)))
    );
    assert_eq!(names.len(), 4, "overflow does not grow the table");
    let returned = intern_profile_among(&mut names, "canary-0", 4).0;
    assert!(ptr::eq(first, returned), "returning name reuses its entry");
    assert_eq!(MAX_INTERNED_PROFILES, 1024);

    let mut fresh = HashSet::new();
    let longest = "x".repeat(MAX_PROFILE_LABEL_BYTES);
    assert_eq!(intern_profile_among(&mut fresh, &longest, 4).0, longest);
    assert_eq!(
        intern_profile_among(&mut fresh, &"x".repeat(MAX_PROFILE_LABEL_BYTES + 1), 4).0,
        PROFILE_OTHER
    );
    let utf8_fit = "é".repeat(MAX_PROFILE_LABEL_BYTES / 2);
    assert_eq!(utf8_fit.len(), MAX_PROFILE_LABEL_BYTES);
    assert_eq!(intern_profile_among(&mut fresh, &utf8_fit, 4).0, utf8_fit);
    // 129 chars, 258 bytes: exceeds the byte limit even though char count < 256.
    assert_eq!(
        intern_profile_among(&mut fresh, &"é".repeat(MAX_PROFILE_LABEL_BYTES / 2 + 1), 4).0,
        PROFILE_OTHER
    );
}

#[cfg(feature = "in-process")]
#[test]
fn epd_side_profiles_bypass_custom_profile_cap() {
    let mut names = HashSet::new();
    for side in ["encode", "prefill", "decode"] {
        assert_eq!(intern_profile_among(&mut names, side, 2).0, side);
    }
    assert!(names.is_empty(), "EPD side names consume no custom slots");

    assert_eq!(
        intern_profile_among(&mut names, "custom-1", 2).0,
        "custom-1"
    );
    assert_eq!(
        intern_profile_among(&mut names, "custom-2", 2).0,
        "custom-2"
    );
    for side in ["encode", "prefill", "decode"] {
        assert_eq!(intern_profile_among(&mut names, side, 2).0, side);
    }
    assert_eq!(names.len(), 2);
}

#[cfg(feature = "in-process")]
#[test]
fn profile_label_collapse_logs_warning_with_bounded_prefix() {
    use super::{intern_profile, ProfileCollapses, MAX_PROFILE_LABEL_BYTES, PROFILE_OTHER};
    use crate::engine::framework::admission::edges::tests::logged;

    let oversized = format!("{}é{}", "a".repeat(63), "z".repeat(MAX_PROFILE_LABEL_BYTES));
    let mut logs = String::new();
    let ((), interned) = with_profile_cap(1, || {
        logs = logged(|| {
            let mut collapses = ProfileCollapses::default();
            assert_eq!(intern_profile(&oversized, 0, &mut collapses), PROFILE_OTHER);
            assert_eq!(intern_profile("kept", 1, &mut collapses), "kept");
            assert_eq!(
                intern_profile("overflow-profile", 2, &mut collapses),
                PROFILE_OTHER
            );
            assert_eq!(
                intern_profile("overflow-profile", 2, &mut collapses),
                PROFILE_OTHER
            );
            collapses.warn(42);
        });
    });
    assert_eq!(interned, 1);

    let warns = logs.lines().filter(|line| line.contains("WARN")).count();
    assert_eq!(warns, 1, "expected one aggregated WARN, got: {logs}");
    assert!(
        logs.contains("generation=42")
            && logs.contains("collapsed=2")
            && logs.contains(&format!("example_prefix={}", "a".repeat(63)))
            && logs.contains(&format!("example_bytes={}", oversized.len()))
            && logs.contains("interned=1")
            && logs.contains("cap=1"),
        "expected aggregated collapse summary in logs, got: {logs}"
    );
    assert!(
        !logs.contains(&oversized),
        "must log a bounded prefix rather than the full oversized name"
    );
}
