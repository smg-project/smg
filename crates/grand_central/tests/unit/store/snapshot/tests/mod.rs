use super::StoreSnapshot;
use crate::{
    engine::view::{Role, WorkerId},
    store::{GatewayId, MemoryStore, WorkerFacts},
};

mod left_models;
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

#[test]
fn left_models_normalizes_absent_cardless_model_id_to_unknown() {
    use std::collections::BTreeMap;

    let cardless = |label: Option<&str>| {
        let mut labels = BTreeMap::new();
        if let Some(model) = label {
            labels.insert("model_id".to_owned(), model.to_owned());
        }
        WorkerFacts {
            labels,
            ..facts("http://a:8000", Role::Single, &[])
        }
    };

    assert!(
        super::left_models(&mut cardless(Some("unknown")), &cardless(None)).is_empty(),
        "removing explicit model_id=unknown keeps effective model unknown"
    );
    assert!(
        super::left_models(&mut cardless(None), &cardless(Some("unknown"))).is_empty(),
        "adding explicit model_id=unknown keeps effective model unknown"
    );
    assert_eq!(
        super::left_models(&mut cardless(Some("m1")), &cardless(None)),
        vec!["m1".to_owned()],
        "removing explicit non-unknown label leaves m1"
    );
    assert_eq!(
        super::left_models(&mut cardless(None), &cardless(Some("m1"))),
        vec!["unknown".to_owned()],
        "switching absent label to m1 leaves unknown"
    );
}
