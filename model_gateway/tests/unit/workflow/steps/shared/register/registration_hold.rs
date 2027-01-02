use std::{
    collections::HashMap,
    sync::{mpsc, Arc, LazyLock},
};

use dashmap::DashMap;
use parking_lot::Mutex;
use tokio::sync::Notify;

tokio::task_local! {
    pub(super) static BEFORE_WRITE_LOCK: mpsc::Sender<()>;
}

pub(crate) struct RegistrationHold {
    pub(crate) reached: Notify,
    pub(crate) release: Notify,
}

type AfterHook = Box<dyn FnOnce() + Send>;

static HOLDS: LazyLock<DashMap<String, Arc<RegistrationHold>>> = LazyLock::new(DashMap::new);
static AFTER_REGISTER: LazyLock<Mutex<HashMap<String, AfterHook>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) fn place(url: &str) -> Arc<RegistrationHold> {
    let hold = Arc::new(RegistrationHold {
        reached: Notify::new(),
        release: Notify::new(),
    });
    HOLDS.insert(url.to_string(), Arc::clone(&hold));
    hold
}

pub(crate) async fn honour(url: &str) {
    let Some((_, hold)) = HOLDS.remove(url) else {
        return;
    };
    hold.reached.notify_one();
    hold.release.notified().await;
}

pub(crate) fn on_after_register(url: &str, hook: impl FnOnce() + Send + 'static) {
    AFTER_REGISTER
        .lock()
        .insert(url.to_string(), Box::new(hook));
}

pub(crate) fn after_register(url: &str) {
    let hook = AFTER_REGISTER.lock().remove(url);
    if let Some(hook) = hook {
        hook();
    }
}
