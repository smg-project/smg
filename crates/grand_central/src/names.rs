//! Names kept for the life of the process.

#[cfg(feature = "in-process")]
use std::{collections::HashMap, num::NonZeroU16, sync::PoisonError};
#[cfg(any(feature = "in-process", feature = "wasm", feature = "controller"))]
use std::{
    collections::HashSet,
    sync::{Mutex, OnceLock},
};

/// The names of the presets, each a whole profile.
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

/// The profile label of a placement the controller decided, and the stage a client reads for
/// a controller's shed under a stage `service::client::wire::emptied_by` does not keep.
pub(crate) const CONTROLLER: &str = "controller";

#[cfg(any(feature = "wasm", feature = "controller"))]
pub(crate) const MAX_INTERNED_PLUGINS: usize = 1024;
#[cfg(any(feature = "wasm", feature = "controller"))]
pub(crate) const MAX_PLUGIN_NAME_BYTES: usize = 256;

#[cfg(any(feature = "wasm", feature = "controller"))]
fn check_plugin_len(name: &str) -> Result<(), String> {
    let len = name.len();
    (len <= MAX_PLUGIN_NAME_BYTES).then_some(()).ok_or_else(|| {
        format!("plugin name is {len} bytes, over the {MAX_PLUGIN_NAME_BYTES}-byte limit")
    })
}

#[cfg(any(feature = "wasm", feature = "controller"))]
fn plugin_names<R>(f: impl FnOnce(&mut HashSet<&'static str>, usize) -> R) -> R {
    #[cfg(test)]
    let f = match tests::with_plugin_table(f) {
        Ok(out) => return out,
        Err(f) => f,
    };
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let names = NAMES.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = names
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f(&mut guard, MAX_INTERNED_PLUGINS)
}

#[cfg(any(feature = "wasm", feature = "controller"))]
pub(crate) fn check_plugin_name(name: &str) -> Result<(), String> {
    check_plugin_len(name)?;
    plugin_names(|names, cap| {
        (names.len() < cap || names.contains(name))
            .then_some(())
            .ok_or_else(|| format!("the process already holds {cap} distinct plugin names"))
    })
}

/// Entries are never released, so a loader interns a name only once its load has succeeded.
#[cfg(any(feature = "wasm", feature = "controller"))]
pub(crate) fn intern_plugin(name: &str) -> Result<&'static str, String> {
    check_plugin_len(name)?;
    plugin_names(|names, cap| intern_plugin_among(names, name, cap))
}

#[cfg(any(feature = "wasm", feature = "controller"))]
fn intern_plugin_among(
    names: &mut HashSet<&'static str>,
    name: &str,
    cap: usize,
) -> Result<&'static str, String> {
    check_plugin_len(name)?;
    if let Some(&known) = names.get(name) {
        return Ok(known);
    }
    (names.len() < cap)
        .then_some(())
        .ok_or_else(|| format!("the process already holds {cap} distinct plugin names"))?;
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    Ok(leaked)
}

#[cfg(feature = "in-process")]
pub(crate) const MAX_INTERNED_PROFILES: usize = 1024;

#[cfg(feature = "in-process")]
const MAX_PROFILE_LABEL_BYTES: usize = 256;

/// Overflow shares the fallback label with any profile literally named `other`.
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

/// Custom names up to 256 bytes are interned up to [`MAX_INTERNED_PROFILES`]; overflow or oversized
/// names collapse to [`PROFILE_OTHER`], shared with a profile named `other`.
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

/// Numbers start at one and stay the same under any spec; `None` past 65,535 distinct names, and
/// the name is then kept nowhere.
#[cfg(feature = "in-process")]
pub(crate) fn numbered(name: &str) -> Option<NonZeroU16> {
    static NUMBERED: OnceLock<Mutex<Numbered>> = OnceLock::new();
    let numbered = NUMBERED.get_or_init(Mutex::default);
    let mut numbered = numbered.lock().unwrap_or_else(PoisonError::into_inner);
    number_among(&mut numbered, name)
}

#[cfg(feature = "in-process")]
type Numbered = HashMap<Box<str>, NonZeroU16>;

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
