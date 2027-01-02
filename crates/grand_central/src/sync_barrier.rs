//! Safe auto-trait barriers for outer hub structs so rustc proves `Send + Sync` in O(1).

#[cfg(any(feature = "in-process", feature = "follower"))]
use std::sync::Arc;
use std::{
    fmt,
    ops::{Deref, DerefMut},
};

trait Erased<T>: Send + Sync {
    fn inner(&self) -> &T;
    fn inner_mut(&mut self) -> &mut T;
    #[cfg(feature = "in-process")]
    fn into_inner(self: Box<Self>) -> T;
    #[cfg(feature = "in-process")]
    fn into_arc(self: Arc<Self>) -> Arc<T>;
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

    #[cfg(feature = "in-process")]
    fn into_inner(self: Box<Self>) -> T {
        *self
    }

    #[cfg(feature = "in-process")]
    fn into_arc(self: Arc<Self>) -> Arc<T> {
        self
    }
}

/// Owned `Box`-backed barrier whose `Send + Sync` holds in O(1) without walking `T`'s fields.
pub(crate) struct SyncBox<T>(Box<dyn Erased<T>>);

impl<T: Send + Sync + 'static> SyncBox<T> {
    /// Boxes `value` behind an erased `Send + Sync` boundary.
    pub(crate) fn new(value: T) -> Self {
        Self(Box::new(value))
    }
}

#[cfg(feature = "in-process")]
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
#[cfg(any(feature = "in-process", feature = "follower"))]
pub(crate) struct SyncArc<T>(Arc<dyn Erased<T>>);

#[cfg(any(feature = "in-process", feature = "follower"))]
impl<T: Send + Sync + 'static> SyncArc<T> {
    /// Allocates `value` in an `Arc` behind an erased `Send + Sync` boundary.
    pub(crate) fn new(value: T) -> Self {
        Self(Arc::new(value))
    }

    pub(crate) fn from_arc(arc: Arc<T>) -> Self {
        Self(arc)
    }

    pub(crate) fn into_arc(self) -> Arc<T> {
        self.0.into_arc()
    }
}

#[cfg(any(feature = "in-process", feature = "follower"))]
impl<T: Default + Send + Sync + 'static> Default for SyncArc<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

#[cfg(any(feature = "in-process", feature = "follower"))]
impl<T> Clone for SyncArc<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

#[cfg(any(feature = "in-process", feature = "follower"))]
impl<T> Deref for SyncArc<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        (*self.0).inner()
    }
}

#[cfg(any(feature = "in-process", feature = "follower"))]
impl<T: fmt::Debug> fmt::Debug for SyncArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}
