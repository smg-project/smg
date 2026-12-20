use std::cell::RefCell;

type Hook = Box<dyn FnOnce()>;

thread_local! {
    static TURNED: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

#[cfg(feature = "controller")]
pub(crate) fn on_turn(hook: impl FnOnce() + 'static) {
    TURNED.with(|held| *held.borrow_mut() = Some(Box::new(hook)));
}

pub(super) fn turned() {
    let hook = TURNED.with(|held| held.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}
