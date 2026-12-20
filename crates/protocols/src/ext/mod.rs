//! Provider-owned extension structs, `#[serde(flatten)]`-ed into the core request types.

pub mod kimi;

use crate::profile::ProviderProfile;

pub trait ProviderExt: Default + PartialEq {
    const PROFILE: ProviderProfile;

    /// Defaulted so that a field added to an extension cannot leak to another provider by omission.
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Returns whether a populated extension was dropped, so the caller can report it once per request.
#[inline]
pub fn retain_if<E: ProviderExt>(ext: &mut E, active: ProviderProfile) -> bool {
    if E::PROFILE == active || ext.is_empty() {
        return false;
    }
    ext.clear();
    true
}
