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

trait ErasedClone<T>: Send + Sync {
    fn inner(&self) -> &T;
    fn inner_mut(&mut self) -> &mut T;
    fn clone_boxed(&self) -> Box<dyn ErasedClone<T>>;
}

impl<T: Clone + Send + Sync + 'static> ErasedClone<T> for T {
    #[inline(always)]
    fn inner(&self) -> &T {
        self
    }

    #[inline(always)]
    fn inner_mut(&mut self) -> &mut T {
        self
    }

    fn clone_boxed(&self) -> Box<dyn ErasedClone<T>> {
        Box::new(self.clone())
    }
}

/// Cloneable `Box`-backed barrier whose `Send + Sync` holds in O(1) without walking `T`'s fields.
pub(crate) struct SyncCloneBox<T>(Box<dyn ErasedClone<T>>);

impl<T: Clone + Send + Sync + 'static> SyncCloneBox<T> {
    /// Boxes a cloneable `value` behind an erased `Send + Sync` boundary.
    pub(crate) fn new(value: T) -> Self {
        Self(Box::new(value))
    }
}

impl<T: Clone + Default + Send + Sync + 'static> Default for SyncCloneBox<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> Clone for SyncCloneBox<T> {
    fn clone(&self) -> Self {
        Self((*self.0).clone_boxed())
    }
}

impl<T> Deref for SyncCloneBox<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        (*self.0).inner()
    }
}

impl<T> DerefMut for SyncCloneBox<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        (*self.0).inner_mut()
    }
}

impl<A, T: FromIterator<A> + Clone + Send + Sync + 'static> FromIterator<A> for SyncCloneBox<T> {
    fn from_iter<I: IntoIterator<Item = A>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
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
