use std::sync::{Arc, LazyLock};

use dashmap::DashMap;
use tokio::sync::Notify;

pub(crate) struct RegistrationHold {
    pub(crate) reached: Notify,
    pub(crate) release: Notify,
}

static HOLDS: LazyLock<DashMap<String, Arc<RegistrationHold>>> = LazyLock::new(DashMap::new);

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
