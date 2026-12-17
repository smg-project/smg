//! Names kept for the life of the process.

#[cfg(feature = "in-process")]
use std::{collections::HashMap, num::NonZeroU16, sync::PoisonError};
use std::{
    collections::HashSet,
    sync::{Mutex, OnceLock},
};

#[cfg(feature = "in-process")]
use crate::{document::spec::PRESETS, engine::decision::CONTROLLER};

/// `name` as a string that lives as long as the process. A trace, a shed
/// and a metric's label carry `&'static str` names, and a name read from a
/// document is not one: it is kept here, one allocation a distinct name
/// however often it is asked for. A spec that reloads a plugin under the
/// same name reuses the allocation.
pub(crate) fn intern(name: &str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let names = NAMES.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = names
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(known) = guard.get(name) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

/// Maximum distinct custom profile labels retained for the life of the process.
#[cfg(feature = "in-process")]
pub(crate) const MAX_INTERNED_PROFILES: usize = 1024;

#[cfg(feature = "in-process")]
const MAX_PROFILE_LABEL_BYTES: usize = 256;

/// Fallback label when custom profile names exceed [`MAX_INTERNED_PROFILES`] or byte limit.
#[cfg(feature = "in-process")]
pub(crate) const PROFILE_OTHER: &str = "other";

#[cfg(feature = "in-process")]
static PROFILE_NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();

#[cfg(feature = "in-process")]
fn known_profile_label(name: &str) -> Option<&'static str> {
    match name {
        "" => Some(""),
        CONTROLLER => Some(CONTROLLER),
        "prefill" => Some("prefill"),
        "decode" => Some("decode"),
        PROFILE_OTHER => Some(PROFILE_OTHER),
        _ => PRESETS.into_iter().find(|preset| *preset == name),
    }
}

/// `name` as a `&'static str` profile label: built-in names return static literals,
/// custom names are interned up to [`MAX_INTERNED_PROFILES`], and overflow collapses to `other`.
#[cfg(feature = "in-process")]
pub(crate) fn intern_profile(name: &str) -> &'static str {
    if let Some(known) = known_profile_label(name) {
        return known;
    }
    #[cfg(test)]
    if let Some(label) = test_profile_table::intern(name) {
        return label;
    }
    let names = PROFILE_NAMES.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = names.lock().unwrap_or_else(PoisonError::into_inner);
    intern_profile_among(&mut guard, name, MAX_INTERNED_PROFILES)
}

#[cfg(feature = "in-process")]
fn intern_profile_among(names: &mut HashSet<&'static str>, name: &str, cap: usize) -> &'static str {
    if let Some(known) = known_profile_label(name) {
        return known;
    }
    if let Some(&known) = names.get(name) {
        return known;
    }
    if name.len() > MAX_PROFILE_LABEL_BYTES || names.len() >= cap {
        return PROFILE_OTHER;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    leaked
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) mod test_profile_table {
    use std::{cell::RefCell, collections::HashSet};

    use super::intern_profile_among;

    thread_local! {
        static LOCAL: RefCell<Option<(HashSet<&'static str>, usize)>> = const { RefCell::new(None) };
    }

    pub(super) fn intern(name: &str) -> Option<&'static str> {
        LOCAL.with_borrow_mut(|slot| {
            let (names, cap) = slot.as_mut()?;
            Some(intern_profile_among(names, name, *cap))
        })
    }

    pub(crate) fn with_cap<R>(cap: usize, f: impl FnOnce() -> R) -> (R, usize) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                LOCAL.set(None);
            }
        }
        LOCAL.set(Some((HashSet::new(), cap)));
        let _reset = Reset;
        let out = f();
        let len = LOCAL.with_borrow(|slot| slot.as_ref().map_or(0, |(names, _)| names.len()));
        (out, len)
    }
}

/// The number of `name` among the names numbered in this process, from
/// one: the same number however often the name is asked for, and under
/// whichever spec. A value that outlives the spec it was made under keeps
/// a name by it in two bytes, and finds the name again under the spec in
/// force later, with no lock: a spec holds the numbers of its own names.
///
/// `None` past 65,535 distinct names: the name is then kept nowhere.
#[cfg(feature = "in-process")]
pub(crate) fn numbered(name: &str) -> Option<NonZeroU16> {
    static NUMBERED: OnceLock<Mutex<Numbered>> = OnceLock::new();
    let numbered = NUMBERED.get_or_init(Mutex::default);
    let mut numbered = numbered.lock().unwrap_or_else(PoisonError::into_inner);
    number_among(&mut numbered, name)
}

/// The names numbered so far, each with its number.
#[cfg(feature = "in-process")]
type Numbered = HashMap<Box<str>, NonZeroU16>;

/// [`numbered`], among the names of `numbered`.
#[cfg(feature = "in-process")]
fn number_among(numbered: &mut Numbered, name: &str) -> Option<NonZeroU16> {
    if let Some(known) = numbered.get(name) {
        return Some(*known);
    }
    let next = u16::try_from(numbered.len() + 1).ok()?;
    let next = NonZeroU16::new(next)?;
    numbered.insert(name.into(), next);
    Some(next)
}

#[cfg(test)]
#[path = "../tests/unit/names/tests.rs"]
pub(crate) mod tests;
