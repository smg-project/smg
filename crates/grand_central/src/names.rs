//! Names kept for the life of the process.
//! The names known at compile time live here too.

#[cfg(feature = "in-process")]
use std::{collections::HashMap, num::NonZeroU16, sync::PoisonError};
use std::{
    collections::HashSet,
    sync::{Mutex, OnceLock},
};

/// The ten preset names of today, as whole profiles.
pub const PRESETS: [&str; 10] = [
    "random",
    "round_robin",
    "passthrough",
    "power_of_two",
    "least_load",
    "consistent_hashing",
    "prefix_hash",
    "manual",
    "cache_aware",
    "bucket",
];

/// Client fallback for controller stages except demand names, `BINDING`, `TARGET_WORKER`,
/// `DECODE_LATER`, `ADMISSION`, `PROFILE_OVERRIDE` and `ADMISSION_LIMIT` (`wire::emptied_by`).
pub(crate) const CONTROLLER: &str = "controller";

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

/// Fallback label when custom profile names exceed [`MAX_INTERNED_PROFILES`] or the
/// 256-byte limit. Overflow shares this label with any profile literally named `other`.
#[cfg(feature = "in-process")]
pub(crate) const PROFILE_OTHER: &str = "other";

#[cfg(feature = "in-process")]
static PROFILE_NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();

#[cfg(feature = "in-process")]
fn known_profile_label(name: &str) -> Option<&'static str> {
    match name {
        "" => Some(""),
        CONTROLLER => Some(CONTROLLER),
        "encode" => Some("encode"),
        "prefill" => Some("prefill"),
        "decode" => Some("decode"),
        PROFILE_OTHER => Some(PROFILE_OTHER),
        _ => PRESETS.into_iter().find(|preset| *preset == name),
    }
}

/// Summary of custom profile labels that collapsed to [`PROFILE_OTHER`] during one
/// top-level spec load, logged once after the load instead of per lookup under lock.
#[cfg(feature = "in-process")]
#[derive(Default)]
pub(crate) struct ProfileCollapses {
    seen: HashSet<usize>,
    example_prefix: String,
    example_bytes: usize,
    interned: usize,
    cap: usize,
}

#[cfg(feature = "in-process")]
impl ProfileCollapses {
    fn record(&mut self, at: usize, name: &str, interned: usize, cap: usize) {
        if self.seen.insert(at) && self.seen.len() == 1 {
            self.example_prefix
                .push_str(&name[..name.floor_char_boundary(64)]);
            self.example_bytes = name.len();
        }
        self.interned = interned;
        self.cap = cap;
    }

    pub(crate) fn warn(self, generation: u64) {
        if self.seen.is_empty() {
            return;
        }
        tracing::warn!(
            generation,
            collapsed = self.seen.len(),
            example_prefix = %self.example_prefix,
            example_bytes = self.example_bytes,
            interned = self.interned,
            cap = self.cap,
            max_bytes = MAX_PROFILE_LABEL_BYTES,
            fallback = PROFILE_OTHER,
            "profile labels collapsed to fallback"
        );
    }
}

#[cfg(feature = "in-process")]
fn lookup_profile(name: &str) -> (&'static str, Option<(usize, usize)>) {
    #[cfg(test)]
    if let Some(found) = tests::intern_test_profile(name) {
        return found;
    }
    let names = PROFILE_NAMES.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = names.lock().unwrap_or_else(PoisonError::into_inner);
    intern_profile_among(&mut guard, name, MAX_INTERNED_PROFILES)
}

/// `name` as a `&'static str` profile label: built-in presets and side names return static
/// literals without taking a slot, custom names up to 256 bytes are interned up to
/// [`MAX_INTERNED_PROFILES`] per process, and overflow or oversized names collapse to
/// [`PROFILE_OTHER`] (sharing that label with a profile literally named `other`).
#[cfg(feature = "in-process")]
pub(crate) fn intern_profile(
    name: &str,
    at: usize,
    collapses: &mut ProfileCollapses,
) -> &'static str {
    if let Some(known) = known_profile_label(name) {
        return known;
    }
    let (label, collapsed) = lookup_profile(name);
    if let Some((interned, cap)) = collapsed {
        collapses.record(at, name, interned, cap);
    }
    label
}

#[cfg(feature = "in-process")]
fn intern_profile_among(
    names: &mut HashSet<&'static str>,
    name: &str,
    cap: usize,
) -> (&'static str, Option<(usize, usize)>) {
    if let Some(known) = known_profile_label(name) {
        return (known, None);
    }
    if let Some(&known) = names.get(name) {
        return (known, None);
    }
    if name.len() > MAX_PROFILE_LABEL_BYTES || names.len() >= cap {
        return (PROFILE_OTHER, Some((names.len(), cap)));
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    (leaked, None)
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
