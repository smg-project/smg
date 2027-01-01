//! Safe auto-trait barriers for worker hub structs and self-referential weak handles.

use std::{
    any::Any,
    fmt,
    marker::PhantomData,
    ops::{Deref, DerefMut},
    sync::{Arc, Weak},
};

trait Erased<T>: Send + Sync {
    fn inner(&self) -> &T;
    fn inner_mut(&mut self) -> &mut T;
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

    #[inline(always)]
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
    /// Wraps an existing `Arc<T>` without allocating or changing its reference count.
    #[inline(always)]
    pub(crate) fn from_arc(arc: Arc<T>) -> Self {
        Self(arc)
    }
}

impl<T> SyncArc<T> {
    /// Unwraps back to `Arc<T>` without allocating or changing its reference count.
    #[inline(always)]
    pub(crate) fn into_arc(self) -> Arc<T> {
        self.0.into_arc()
    }

    #[inline(always)]
    pub(crate) fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    #[inline(always)]
    pub(crate) fn get_mut(&mut self) -> Option<&mut T> {
        Arc::get_mut(&mut self.0).map(Erased::inner_mut)
    }

    #[cfg(test)]
    pub(crate) fn ptr_eq(a: &Self, b: &Self) -> bool {
        std::ptr::eq(&**a, &**b)
    }

    #[cfg(test)]
    pub(crate) fn as_ptr(this: &Self) -> *const T {
        std::ptr::from_ref(&**this)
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

/// Type-erased `Weak<T>` whose `Send + Sync` holds in O(1), breaking self-referential cycles.
pub(crate) struct SyncWeak<T> {
    inner: Weak<dyn Any + Send + Sync>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> SyncWeak<T> {
    /// Wraps a `Weak<T>` behind an erased `Send + Sync` boundary.
    pub(crate) fn from_weak(weak: Weak<T>) -> Self
    where
        T: Send + Sync + 'static,
    {
        Self {
            inner: weak,
            _marker: PhantomData,
        }
    }

    /// Upgrades to the concrete `Arc<T>` if the target is still alive.
    pub(crate) fn upgrade(&self) -> Option<Arc<T>>
    where
        T: Send + Sync + 'static,
    {
        self.inner
            .upgrade()
            .and_then(|arc| arc.downcast::<T>().ok())
    }
}

impl<T> Default for SyncWeak<T> {
    fn default() -> Self {
        Self {
            inner: Weak::<()>::new(),
            _marker: PhantomData,
        }
    }
}

impl<T> Clone for SyncWeak<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            inner: Weak::clone(&self.inner),
            _marker: PhantomData,
        }
    }
}
