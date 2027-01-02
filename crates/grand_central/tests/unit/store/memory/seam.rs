use std::cell::RefCell;

type Hook = Box<dyn FnOnce()>;

thread_local! {
    static TURNED: RefCell<Option<Hook>> = const { RefCell::new(None) };
    static SWAPPED: RefCell<Option<Hook>> = const { RefCell::new(None) };
    #[cfg(feature = "controller")]
    static VETO_WRITE: RefCell<Option<Hook>> = const { RefCell::new(None) };
    #[cfg(feature = "controller")]
    static VETOES_PUBLISHED: RefCell<Option<Hook>> = const { RefCell::new(None) };
    #[cfg(feature = "controller")]
    static NEWCOMER_FENCE: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

#[cfg(feature = "controller")]
pub(crate) fn on_turn(hook: impl FnOnce() + 'static) {
    TURNED.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(feature = "controller")]
pub(crate) fn on_swapped(hook: impl FnOnce() + 'static) {
    SWAPPED.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(feature = "controller")]
pub(crate) fn on_veto_write(hook: impl FnOnce() + 'static) {
    VETO_WRITE.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(feature = "controller")]
pub(crate) fn on_vetoes_published(hook: impl FnOnce() + 'static) {
    VETOES_PUBLISHED.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(feature = "controller")]
pub(crate) fn on_newcomer_fence(hook: impl FnOnce() + 'static) {
    NEWCOMER_FENCE.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

pub(super) fn turned() {
    let hook = TURNED.with(|held| held.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

pub(super) fn swapped() {
    let hook = SWAPPED.with(|held| held.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(feature = "controller")]
pub(super) fn before_veto_write() {
    let hook = VETO_WRITE.with(|held| held.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(feature = "controller")]
pub(super) fn pause_vetoes<T>(guard: T, relock: impl FnOnce() -> T) -> T {
    drop(guard);
    let hook = VETOES_PUBLISHED.with(|held| held.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
    relock()
}

#[cfg(feature = "controller")]
pub(super) fn before_newcomer_fence() {
    let hook = NEWCOMER_FENCE.with(|held| held.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}
