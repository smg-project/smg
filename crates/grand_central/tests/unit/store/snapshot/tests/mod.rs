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

fn admit(store: &MemoryStore, facts: WorkerFacts) -> WorkerId {
    store.upsert(facts).id()
}

fn member(store: &MemoryStore, key: &str) -> WorkerId {
    admit(store, facts(key, Role::Single, &[MODEL]))
}
