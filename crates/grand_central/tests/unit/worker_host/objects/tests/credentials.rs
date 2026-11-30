//! The one credential the holder hands an object: the host's found
//! credential, on the rows its own discovery made.

use super::*;

const KEY_A: &str = "key-a";

/// The maker of a row the host's own discovery wrote for `key`.
fn found_by_discovery(key: &str) -> Registrant {
    Registrant::provider(DISCOVERY, key).expect("a whole maker")
}

/// A holder handed the found credential builds the object of each row
/// its host's discovery made with it, whoever wrote the row: here every
/// row is laid by a write of the holder, as a door's and a standby's
/// applier lay one. A control call's row takes none, and neither does
/// the row of another provider. A holder handed none builds a found
/// row's object with none.
#[test]
fn a_found_rows_object_takes_the_hosts_found_credential_and_no_other_row_does() {
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_found_credential(KEY_A.to_owned());
    let store = MemoryStore::new();
    let stranger = Registrant::provider("cluster", C).expect("a whole maker");
    objects.upsert(&store, facts(A, 1), found_by_discovery(A));
    objects.upsert(&store, facts(B, 1), Registrant::Control);
    objects.upsert(&store, facts(C, 1), stranger);
    // The ranks of a found engine are rows of that maker too.
    objects.upsert(&store, rank_facts(D, F, 0), found_by_discovery(D));
    objects.upsert(&store, rank_facts(E, F, 1), found_by_discovery(E));
    let key_at = |url: &str| {
        registry
            .get_by_url(url)
            .expect("an object")
            .api_key()
            .cloned()
    };
    for found in [A, D, E] {
        assert_eq!(key_at(found).as_deref(), Some(KEY_A), "{found}");
    }
    assert_eq!(key_at(B), None, "a control call's row");
    assert_eq!(key_at(C), None, "another provider's row");

    let bare = Arc::new(WorkerRegistry::<Members>::new());
    let unkeyed = Objects::new(Arc::clone(&bare));
    unkeyed.upsert(&MemoryStore::new(), facts(A, 1), found_by_discovery(A));
    let laid = bare.get_by_url(A).expect("the found row's object");
    assert!(laid.api_key().is_none());
}

/// A holder handed the host's found HTTP clients builds the object of each
/// row its host's discovery made with a client of theirs, at its build. A
/// control call's row and the row of another provider keep the worker
/// crate's own client.
#[test]
fn a_found_rows_object_takes_the_hosts_found_http_client_and_no_other_row_does() {
    use smg_worker::connection::http_client::WorkerHttpClientSettings;

    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 30,
        pool_idle_timeout_secs: 0,
    }));
    let objects = Objects::new(Arc::clone(&registry)).with_found_http_clients(Arc::clone(&clients));
    let store = MemoryStore::new();
    let stranger = Registrant::provider("cluster", C).expect("a whole maker");
    objects.upsert(&store, facts(A, 1), found_by_discovery(A));
    objects.upsert(&store, facts(B, 1), Registrant::Control);
    objects.upsert(&store, facts(C, 1), stranger);
    let client_at = |url: &str| {
        let object = registry.get_by_url(url).expect("an object");
        object.http_client_handle_if_initialized()
    };
    let theirs = clients.get(&HttpPoolConfig::default(), false);
    let theirs = theirs.expect("the clients build one");
    let found = client_at(A).expect("the found row's object holds a client at its build");
    assert!(Arc::ptr_eq(&found, &theirs));
    for other in [B, C] {
        let own = client_at(other);
        assert!(own.is_none_or(|own| !Arc::ptr_eq(&own, &theirs)), "{other}");
    }
}
