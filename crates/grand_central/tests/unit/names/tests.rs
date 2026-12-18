#[cfg(feature = "in-process")]
use std::{cell::RefCell, collections::HashSet};

use super::intern;
#[cfg(feature = "in-process")]
use super::intern_profile_among;

#[cfg(feature = "in-process")]
thread_local! {
    static LOCAL_PROFILE_TABLE: RefCell<Option<(HashSet<&'static str>, usize)>> = const { RefCell::new(None) };
}

#[cfg(feature = "in-process")]
pub(super) fn intern_test_profile(name: &str) -> Option<&'static str> {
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
    use std::ptr;

    use super::{MAX_INTERNED_PROFILES, MAX_PROFILE_LABEL_BYTES, PROFILE_OTHER};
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

    // Pin the exact 256-byte boundary and verify the limit counts UTF-8 bytes, not chars.
    let mut fresh = HashSet::new();
    let longest = "x".repeat(MAX_PROFILE_LABEL_BYTES);
    assert_eq!(intern_profile_among(&mut fresh, &longest, 4), longest);
    assert_eq!(
        intern_profile_among(&mut fresh, &"x".repeat(MAX_PROFILE_LABEL_BYTES + 1), 4),
        PROFILE_OTHER
    );
    let utf8_fit = "é".repeat(MAX_PROFILE_LABEL_BYTES / 2);
    assert_eq!(utf8_fit.len(), MAX_PROFILE_LABEL_BYTES);
    assert_eq!(intern_profile_among(&mut fresh, &utf8_fit, 4), utf8_fit);
    // 129 chars, 258 bytes: exceeds the byte limit even though char count < 256.
    assert_eq!(
        intern_profile_among(&mut fresh, &"é".repeat(MAX_PROFILE_LABEL_BYTES / 2 + 1), 4),
        PROFILE_OTHER
    );
}

/// Built-in EPD side names (`encode`, `prefill`, `decode`) take no custom slots and
/// remain distinct even when the custom table is full.
#[cfg(feature = "in-process")]
#[test]
fn epd_side_profiles_bypass_custom_profile_cap() {
    let mut names = HashSet::new();
    for side in ["encode", "prefill", "decode"] {
        assert_eq!(intern_profile_among(&mut names, side, 2), side);
    }
    assert!(names.is_empty(), "EPD side names consume no custom slots");

    assert_eq!(intern_profile_among(&mut names, "custom-1", 2), "custom-1");
    assert_eq!(intern_profile_among(&mut names, "custom-2", 2), "custom-2");
    for side in ["encode", "prefill", "decode"] {
        assert_eq!(intern_profile_among(&mut names, side, 2), side);
    }
    assert_eq!(names.len(), 2);
}

/// Collapsing a custom profile name to `other` (for overflow or byte length) logs a
/// warning carrying the table size, cap, byte length, and a bounded UTF-8 prefix.
#[cfg(feature = "in-process")]
#[test]
fn profile_label_collapse_logs_warning_with_bounded_prefix() {
    use std::{
        io,
        sync::{Arc, Mutex},
    };

    use super::{MAX_PROFILE_LABEL_BYTES, PROFILE_OTHER};

    #[derive(Clone, Default)]
    struct Buffer(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Buffer {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let buffer = Buffer::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

    let oversized = format!("{}é{}", "a".repeat(63), "z".repeat(MAX_PROFILE_LABEL_BYTES));
    let mut names = HashSet::new();
    tracing::subscriber::with_default(subscriber, || {
        assert_eq!(
            intern_profile_among(&mut names, &oversized, 1),
            PROFILE_OTHER
        );
        assert_eq!(intern_profile_among(&mut names, "kept", 1), "kept");
        assert_eq!(
            intern_profile_among(&mut names, "overflow-profile", 1),
            PROFILE_OTHER
        );
    });

    let logs = String::from_utf8(buffer.0.lock().unwrap().clone()).expect("utf8 logs");
    assert!(logs.contains("WARN"), "expected WARN log, got: {logs}");
    assert!(
        logs.contains(&format!("name_bytes={}", oversized.len())),
        "expected oversized byte length in logs, got: {logs}"
    );
    assert!(
        !logs.contains(&oversized),
        "must log a bounded prefix rather than the full oversized name"
    );
    assert!(
        logs.contains("overflow-profile") && logs.contains("interned=1") && logs.contains("cap=1"),
        "expected overflow details in logs, got: {logs}"
    );
}
