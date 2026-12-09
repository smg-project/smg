//! The fixtures over [`MemoryStore`] of the cases of a publication's
//! reader of one gateway's standing vetoes ([`veto_reader`]) and of its
//! list of members (`members`). Every instant is handed in but the one a
//! leave reads off the clock.

use super::StoreSnapshot;
use crate::{
    engine::view::{Role, WorkerId},
    store::{GatewayId, MemoryStore, WorkerFacts},
};

#[cfg(feature = "controller")]
mod members;
mod veto_reader;

const MODEL: &str = "m";
const ASKER: GatewayId = GatewayId(1);

fn facts(key: &str, role: Role, models: &[&str]) -> WorkerFacts {
    WorkerFacts {
        key: key.to_string(),
        engine: key.to_string(),
        incarnation: 1,
        role,
        models: models.iter().map(|model| (*model).to_string()).collect(),
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

/// The tests' way to a member a world lists: registered. Its write lists
/// it.
fn admit(store: &MemoryStore, facts: WorkerFacts) -> WorkerId {
    store.upsert(facts).id()
}

/// A worker of the model, registered and not yet ready.
fn member(store: &MemoryStore, key: &str) -> WorkerId {
    admit(store, facts(key, Role::Single, &[MODEL]))
}
