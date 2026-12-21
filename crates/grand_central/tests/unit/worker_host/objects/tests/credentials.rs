use smg_worker::connection::http_client::WorkerHttpClientSettings;

use super::*;
use crate::{engine::WireModes, store::HttpVersion};

const KEY_A: &str = "key-a";

fn found_by_discovery(key: &str) -> Registrant {
    Registrant::provider(DISCOVERY, key).expect("a whole maker")
}

fn clients_with(identity: Option<&[u8]>) -> Arc<WorkerHttpClientCache> {
    clients_built(identity, false)
}

fn clients_built(identity: Option<&[u8]>, upstream_http2: bool) -> Arc<WorkerHttpClientCache> {
    Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: identity.map(<[u8]>::to_vec),
        ca_certificates: Vec::new(),
        upstream_http2,
        request_timeout_secs: 30,
        pool_idle_timeout_secs: 0,
    }))
}

fn plain_clients() -> Arc<WorkerHttpClientCache> {
    clients_with(None)
}

fn holds_client_of(
    registry: &WorkerRegistry<Members>,
    url: &str,
    clients: &WorkerHttpClientCache,
) -> bool {
    let theirs = clients.get(&HttpPoolConfig::default(), false);
    let theirs = theirs.expect("the clients build one");
    let object = registry.get_by_url(url).expect("an object");
    let held = object.http_client_handle_if_initialized();
    held.is_some_and(|held| Arc::ptr_eq(&held, &theirs))
}

fn holds_no_client(registry: &WorkerRegistry<Members>, url: &str) -> bool {
    let object = registry.get_by_url(url).expect("an object");
    object.http_client_handle_if_initialized().is_none()
}

#[test]
fn a_found_rows_object_takes_the_hosts_found_credential_and_no_other_row_does() {
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_found_credential(KEY_A.to_owned());
    let store = MemoryStore::new();
    let stranger = Registrant::provider("cluster", C).expect("a whole maker");
    objects.upsert(&store, facts(A, 1), found_by_discovery(A));
    objects.upsert(&store, facts(B, 1), Registrant::Control);
    objects.upsert(&store, facts(C, 1), stranger);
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

#[test]
fn a_found_rows_object_takes_the_hosts_found_http_client_and_no_other_row_does() {
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let clients = plain_clients();
    let objects = Objects::new(Arc::clone(&registry)).with_found_http_clients(Arc::clone(&clients));
    let store = MemoryStore::new();
    let stranger = Registrant::provider("cluster", C).expect("a whole maker");
    objects.upsert(&store, facts(A, 1), found_by_discovery(A));
    objects.upsert(&store, facts(B, 1), Registrant::Control);
    objects.upsert(&store, facts(C, 1), stranger);
    assert!(holds_client_of(&registry, A, &clients), "the found row");
    for other in [B, C] {
        assert!(holds_no_client(&registry, other), "{other}");
    }
}

#[test]
fn an_http_rows_object_takes_the_hosts_http_client_and_no_other_wires_does() {
    let wired = |key, wire_modes| WorkerFacts {
        wire_modes,
        ..facts(key, 1)
    };
    let stranger = Registrant::provider("cluster", C).expect("a whole maker");
    let rows = [
        (facts(A, 1), Registrant::Control),
        (wired(B, WireModes::HTTP), found_by_discovery(B)),
        (wired(C, WireModes::HTTP.union(WireModes::ZMQ)), stranger),
        (wired(D, WireModes::GRPC), Registrant::Control),
        (
            wired(E, WireModes::GRPC.union(WireModes::HTTP)),
            Registrant::Control,
        ),
        (wired(F, WireModes::ZMQ), Registrant::Control),
    ];
    let clients = plain_clients();
    let handed = Arc::new(WorkerRegistry::<Members>::new());
    let bare = Arc::new(WorkerRegistry::<Members>::new());
    let holders = [
        Objects::new(Arc::clone(&handed)).with_http_clients(Arc::clone(&clients)),
        Objects::new(Arc::clone(&bare)),
    ];
    for holder in &holders {
        let store = MemoryStore::new();
        for (stated, maker) in rows.clone() {
            holder.upsert(&store, stated, maker);
        }
    }
    for http in [A, B, C] {
        assert!(holds_client_of(&handed, http, &clients), "{http}");
    }
    for other in [D, E, F] {
        assert!(holds_no_client(&handed, other), "{other}");
    }
    for url in [A, B, C, D, E, F] {
        assert!(holds_no_client(&bare, url), "{url}, handed no clients");
    }
}

#[test]
fn a_found_rows_object_keeps_its_found_client_where_the_host_handed_both() {
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let (found, own) = (plain_clients(), plain_clients());
    let objects = Objects::new(Arc::clone(&registry))
        .with_found_http_clients(Arc::clone(&found))
        .with_http_clients(Arc::clone(&own));
    let store = MemoryStore::new();
    objects.upsert(&store, facts(A, 1), found_by_discovery(A));
    objects.upsert(&store, facts(B, 1), Registrant::Control);
    assert!(holds_client_of(&registry, A, &found), "the found row");
    assert!(!holds_client_of(&registry, A, &own), "the found row");
    assert!(holds_client_of(&registry, B, &own), "a control call's row");
    assert!(
        !holds_client_of(&registry, B, &found),
        "a control call's row"
    );
}

#[test]
fn a_hosts_clients_that_build_none_leave_an_object_the_worker_crates_own() {
    let unbuilt = clients_with(Some(b"no PEM"));
    assert!(unbuilt.get(&HttpPoolConfig::default(), false).is_err());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_http_clients(unbuilt);
    objects.upsert(&MemoryStore::new(), facts(A, 1), Registrant::Control);
    assert!(holds_no_client(&registry, A));
}

#[test]
fn a_row_laid_again_takes_the_same_client_of_the_hosts() {
    let clients = plain_clients();
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_http_clients(Arc::clone(&clients)));
    let held = || {
        let client = replica.at(A).http_client_handle_if_initialized();
        client.expect("a client at its build")
    };
    replica.write(facts(A, 1));
    // No handle of the case's own keeps the client across the lay.
    let first = Arc::downgrade(&held());
    replica.write(labelled(A, 1, "gold"));
    assert_eq!(replica.tier(A).as_deref(), Some("gold"));
    let kept = first
        .upgrade()
        .expect("the client outlived its first object");
    assert!(Arc::ptr_eq(&held(), &kept));
    assert!(holds_client_of(replica.objects.registry(), A, &clients));
}

#[test]
fn a_row_that_states_http2_is_dialed_so_under_its_hosts_own_switch() {
    const TLS: &str = "https://tls:8000";
    let answered = |key, http_version| WorkerFacts {
        http_version,
        ..facts(key, 1)
    };
    let rows = [
        answered(A, HttpVersion::Http2),
        answered(B, HttpVersion::Http11),
        answered(C, HttpVersion::Unknown),
        answered(TLS, HttpVersion::Http2),
        WorkerFacts {
            wire_modes: WireModes::GRPC,
            ..answered(D, HttpVersion::Http2)
        },
    ];
    for switch in [true, false] {
        let clients = clients_built(None, switch);
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let objects = Objects::new(Arc::clone(&registry)).with_http_clients(Arc::clone(&clients));
        let store = MemoryStore::new();
        for stated in rows.clone() {
            objects.upsert(&store, stated, Registrant::Control);
        }
        // `Some(false)` means no prior knowledge. HTTPS negotiates the version at the handshake.
        let speaks_http2 = |url: &str| {
            let object = registry.get_by_url(url).expect("an object");
            let held = object.http_client_handle_if_initialized()?;
            let of = |http2| clients.get(&HttpPoolConfig::default(), http2);
            let http2 = Arc::ptr_eq(&held, &of(true).expect("a client"));
            let http1 = Arc::ptr_eq(&held, &of(false).expect("a client"));
            assert!(http2 != http1, "{url}: one client of the host's");
            assert_eq!(object.http2(), http2, "{url}: the object's own word");
            Some(http2)
        };
        assert_eq!(speaks_http2(A), Some(switch), "switch {switch}");
        for other in [B, C, TLS] {
            assert_eq!(speaks_http2(other), Some(false), "{other}, switch {switch}");
        }
        assert_eq!(speaks_http2(D), None, "a gRPC row, switch {switch}");
    }
}

#[test]
fn http2_probe_client_selects_only_discovered_clear_text_http2_rows_not_already_dialing_http2() {
    const TLS: &str = "https://tls:8000";
    let answered = |key, http_version| WorkerFacts {
        http_version,
        ..facts(key, 1)
    };
    let rows = [
        (answered(A, HttpVersion::Http2), found_by_discovery(A)),
        (answered(B, HttpVersion::Http11), found_by_discovery(B)),
        (answered(C, HttpVersion::Unknown), found_by_discovery(C)),
        (answered(TLS, HttpVersion::Http2), found_by_discovery(TLS)),
        (
            WorkerFacts {
                wire_modes: WireModes::GRPC,
                ..answered(D, HttpVersion::Http2)
            },
            found_by_discovery(D),
        ),
        (answered(E, HttpVersion::Http2), Registrant::Control),
    ];

    let own = clients_built(None, false);
    let found = clients_built(None, false);
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry))
        .with_http_clients(Arc::clone(&own))
        .with_found_http_clients(Arc::clone(&found));
    let store = MemoryStore::new();
    for (stated, maker) in rows.clone() {
        objects.upsert(&store, stated, maker);
    }
    let probe_of = |url: &str| {
        let id = registry.get_id_by_url(url).expect("registered id");
        objects.http2_probe_client(&id)
    };
    let slot = probe_of(A).expect("discovered clear-text Http2 row needs HTTP/2 revalidation");
    let expected_h2 = found
        .get(&HttpPoolConfig::default(), true)
        .expect("found h2 client");
    assert!(Arc::ptr_eq(&slot.client(), &expected_h2));
    for skipped in [B, C, TLS, D, E] {
        assert!(probe_of(skipped).is_none(), "{skipped} must not revalidate");
    }

    let h2_enabled = clients_built(None, true);
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_http_clients(Arc::clone(&h2_enabled));
    let store = MemoryStore::new();
    objects.upsert(
        &store,
        answered(A, HttpVersion::Http2),
        found_by_discovery(A),
    );
    let id = registry.get_id_by_url(A).expect("registered id");
    assert!(
        objects.http2_probe_client(&id).is_none(),
        "object already probing over HTTP/2 needs no separate HTTP/2 revalidation"
    );
}

#[test]
fn http2_probe_client_logs_construction_error_and_retries_after_tls_reload() {
    use tracing::{
        subscriber::{self, NoSubscriber},
        Dispatch, Level,
    };

    let unbuilt = clients_with(Some(b"no PEM"));
    let expected_err = unbuilt
        .get(&HttpPoolConfig::default(), true)
        .expect_err("invalid identity PEM must fail client construction");
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_http_clients(Arc::clone(&unbuilt));
    let store = MemoryStore::new();
    objects.upsert(
        &store,
        WorkerFacts {
            http_version: HttpVersion::Http2,
            ..facts(A, 1)
        },
        found_by_discovery(A),
    );
    let id = registry.get_id_by_url(A).expect("registered id");

    let log = tempfile::NamedTempFile::new().expect("temp log file");
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::WARN)
        .with_ansi(false)
        .without_time()
        .with_writer(log.reopen().expect("reopen log"))
        .finish();
    let _beside = Dispatch::new(NoSubscriber::default());
    let _kept = subscriber::set_default(subscriber);

    assert!(objects.http2_probe_client(&id).is_none());
    let logged = std::fs::read_to_string(log.path()).expect("read log");
    assert!(
        logged.contains(id.as_str()) && logged.contains(&expected_err),
        "construction failure must log worker id and error, got: {logged:?}"
    );

    unbuilt
        .reload_tls(None, Vec::new())
        .expect("reloading valid TLS succeeds");
    assert!(
        objects.http2_probe_client(&id).is_some(),
        "next probe retries HTTP/2 probe-client construction after TLS reload"
    );
}

#[test]
fn http2_probe_client_reuses_one_cached_client_across_probes() {
    let clients = clients_built(None, false);
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_http_clients(Arc::clone(&clients));
    let store = MemoryStore::new();
    objects.upsert(
        &store,
        WorkerFacts {
            http_version: HttpVersion::Http2,
            ..facts(A, 1)
        },
        found_by_discovery(A),
    );
    let id = registry.get_id_by_url(A).expect("registered id");

    let first = objects.http2_probe_client(&id).expect("first probe client");
    let weak_slot = Arc::downgrade(&first);
    let weak_client = Arc::downgrade(&first.client());
    drop(first);
    let kept_slot = weak_slot
        .upgrade()
        .expect("cached HTTP/2 probe slot must stay alive between probes");
    let kept_client = weak_client
        .upgrade()
        .expect("cached HTTP/2 probe client must stay alive between probes");
    let second = objects
        .http2_probe_client(&id)
        .expect("second probe client");
    assert!(Arc::ptr_eq(&second, &kept_slot));
    assert!(Arc::ptr_eq(&second.client(), &kept_client));
}
