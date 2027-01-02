use std::cell::Cell;

use smg_worker::identity::builder::BasicWorkerBuilder;

use super::*;

#[test]
fn a_number_is_asked_for_and_taken_back_under_the_one_lock_of_the_writes() {
    let groups = PeerGroups::default();
    let asked = Cell::new(0);
    let alone = || {
        assert!(groups.writes.try_lock().is_none(), "no other write runs");
        asked.set(asked.get() + 1);
    };
    let worker = <BasicWorkerBuilder>::new("grpc://worker:9000").build();
    worker.set_status(WorkerStatus::Ready);
    let group = PeerGroup(
        Group {
            identity: "0a".into(),
            inference_pool: None,
            domain: PeerDomain::Default,
            side: None,
            shadow_set: None,
        },
        vec![None],
    );
    let joined_as = |number: Option<u32>| {
        let number = || {
            alone();
            number
        };
        let of = || {
            alone();
            vec![group.clone()]
        };
        groups.join(&worker, number, of);
        groups.read().address(0).map(str::to_owned)
    };
    assert_eq!(joined_as(None), None, "a number taken back is not written");
    assert_eq!(joined_as(Some(0)).as_deref(), Some(worker.url()));
    groups.leave(0, alone);
    assert_eq!(groups.read().address(0), None);
    assert_eq!(asked.get(), 4);
}

#[test]
fn borrowed_peer_group_key_matches_owned_hash_and_lookup() {
    use std::hash::BuildHasher;

    use crate::document::spec::PolicySpec;

    let id: Arc<str> = "0a".into();
    let side = PolicySpec::preset("passthrough")
        .expect("preset")
        .digest()
        .expect("digest");
    let owned_cases = [
        Group {
            identity: Arc::clone(&id),
            inference_pool: None,
            domain: PeerDomain::Default,
            side: None,
            shadow_set: None,
        },
        Group {
            identity: Arc::clone(&id),
            inference_pool: Some("ns/one".to_owned()),
            domain: PeerDomain::Pairing("machine-a".to_owned()),
            side: Some((side, true)),
            shadow_set: Some("canary".to_owned()),
        },
        Group {
            identity: Arc::clone(&id),
            inference_pool: None,
            domain: PeerDomain::Label("pairing_protocol".to_owned(), "machine-a".to_owned()),
            side: None,
            shadow_set: None,
        },
    ];
    let borrowed_cases = [
        Group {
            identity: &id,
            inference_pool: None,
            domain: PeerDomain::Default,
            side: None,
            shadow_set: None,
        },
        Group {
            identity: &id,
            inference_pool: Some("ns/one"),
            domain: PeerDomain::Pairing("machine-a"),
            side: Some((side, true)),
            shadow_set: Some("canary"),
        },
        Group {
            identity: &id,
            inference_pool: None,
            domain: PeerDomain::Label("pairing_protocol", "machine-a"),
            side: None,
            shadow_set: None,
        },
    ];
    let mut map: FxHashMap<Group<Arc<str>, String>, usize> = FxHashMap::default();
    for (idx, owned) in owned_cases.iter().cloned().enumerate() {
        map.insert(owned, idx);
    }
    let hasher = map.hasher();
    for (idx, (owned, borrowed)) in owned_cases.iter().zip(&borrowed_cases).enumerate() {
        let owned_key: &dyn PeerGroupKey = owned;
        let borrowed_key: &dyn PeerGroupKey = borrowed;
        assert_eq!(hasher.hash_one(owned), hasher.hash_one(owned_key));
        assert_eq!(hasher.hash_one(owned), hasher.hash_one(borrowed_key));
        assert_eq!(map.get(borrowed_key), Some(&idx));
    }
}
