//! Safe auto-trait barriers for outer gateway hubs and recursive stream wrappers.

use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::Arc,
};

trait Erased<T>: Send + Sync {
    fn inner(&self) -> &T;
    fn inner_mut(&mut self) -> &mut T;
    fn into_inner(self: Box<Self>) -> T;
}

impl<T: Send + Sync + 'static> Erased<T> for T {
    #[inline(always)]
    fn inner(&self) -> &T {
        self
    }

    #[inline(always)]
    fn inner_mut(&mut self) -> &mut T {
        self
    }

    fn into_inner(self: Box<Self>) -> T {
        *self
    }
}

/// Owned `Box`-backed barrier whose `Send + Sync` holds in O(1) without walking `T`'s fields.
pub struct SyncBox<T>(Box<dyn Erased<T>>);

impl<T: Send + Sync + 'static> SyncBox<T> {
    /// Boxes `value` behind an erased `Send + Sync` boundary.
    pub(crate) fn new(value: T) -> Self {
        Self(Box::new(value))
    }
}

impl<T> SyncBox<T> {
    /// Unwraps the inner value out of the box.
    pub(crate) fn into_inner(self) -> T {
        self.0.into_inner()
    }
}

impl<T> Deref for SyncBox<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        (*self.0).inner()
    }
}

impl<T> DerefMut for SyncBox<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        (*self.0).inner_mut()
    }
}

impl<T: fmt::Debug> fmt::Debug for SyncBox<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// Shared `Arc`-backed barrier whose `Send + Sync` holds in O(1) without walking `T`'s fields.
pub(crate) struct SyncArc<T>(Arc<dyn Erased<T>>);

impl<T: Send + Sync + 'static> SyncArc<T> {
    /// Allocates `value` in an `Arc` behind an erased `Send + Sync` boundary.
    pub(crate) fn new(value: T) -> Self {
        Self(Arc::new(value))
    }
}

impl<T: Default + Send + Sync + 'static> Default for SyncArc<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> Clone for SyncArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Deref for SyncArc<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        (*self.0).inner()
    }
}

impl<T: fmt::Debug> fmt::Debug for SyncArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}
