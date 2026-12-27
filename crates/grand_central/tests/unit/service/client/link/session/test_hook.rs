use std::cell::RefCell;

type Hook = Box<dyn FnOnce(u64)>;
type DecideHook = Box<dyn FnOnce()>;

thread_local! {
    static AFTER_LETS_GO: RefCell<Option<Hook>> = const { RefCell::new(None) };
    static BEFORE_DECIDE_SEND: RefCell<Option<DecideHook>> = const { RefCell::new(None) };
}

pub(super) fn after_lets_go(id: u64) {
    let hook = AFTER_LETS_GO.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook(id);
    }
}

pub(super) fn before_decide_send() {
    let hook = BEFORE_DECIDE_SEND.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

pub(crate) struct Clear;

impl Drop for Clear {
    fn drop(&mut self) {
        AFTER_LETS_GO.with(|slot| *slot.borrow_mut() = None);
    }
}

pub(crate) fn on_after_lets_go(hook: impl FnOnce(u64) + 'static) -> Clear {
    AFTER_LETS_GO.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    Clear
}

pub(crate) struct ClearBeforeDecideSend;

impl Drop for ClearBeforeDecideSend {
    fn drop(&mut self) {
        BEFORE_DECIDE_SEND.with(|slot| *slot.borrow_mut() = None);
    }
}

pub(crate) fn on_before_decide_send(hook: impl FnOnce() + 'static) -> ClearBeforeDecideSend {
    BEFORE_DECIDE_SEND.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    ClearBeforeDecideSend
}
