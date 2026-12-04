//! The credential and the HTTP clients the holder hands an object: the
//! host's found credential and its found clients, on the rows its own
//! discovery made, and the host's own clients, on each row that dials over
//! HTTP.

use smg_worker::connection::http_client::WorkerHttpClientSettings;

use super::*;
use crate::{engine::WireModes, store::HttpVersion};

const KEY_A: &str = "key-a";

/// The maker of a row the host's own discovery wrote for `key`.
fn found_by_discovery(key: &str) -> Registrant {
    Registrant::provider(DISCOVERY, key).expect("a whole maker")
}

/// A client cache of a host that names no CA, and `identity` as its client
/// certificate and key.
fn clients_with(identity: Option<&[u8]>) -> Arc<WorkerHttpClientCache> {
    clients_built(identity, false)
}

/// [`clients_with`], built for HTTP/2 upstreams where `upstream_http2`.
fn clients_built(identity: Option<&[u8]>, upstream_http2: bool) -> Arc<WorkerHttpClientCache> {
    Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: identity.map(<[u8]>::to_vec),
        ca_certificates: Vec::new(),
        upstream_http2,
        request_timeout_secs: 30,
        pool_idle_timeout_secs: 0,
    }))
}

/// A client cache of a host that names no TLS material.
fn plain_clients() -> Arc<WorkerHttpClientCache> {
    clients_with(None)
}

/// Whether the object at `url` holds, built, the one client `clients` hold
/// for a row: the default pool's, with no HTTP version forced.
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

/// Whether the object at `url` holds no client built: its slot is the
/// worker crate's own, which builds a client when one is first asked for.
fn holds_no_client(registry: &WorkerRegistry<Members>, url: &str) -> bool {
    let object = registry.get_by_url(url).expect("an object");
    object.http_client_handle_if_initialized().is_none()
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

/// A holder handed the host's own HTTP clients builds the object of each
/// row that dials over HTTP with a client of theirs, whoever made the row:
/// a row that names no wire, one that names HTTP, and one that names HTTP
/// beside the host-local wire. A row that names gRPC and a row of the
/// host-local wire alone keep the worker crate's own client, unbuilt. A
/// holder handed no clients builds every object with that one.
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

/// A row of the host's own discovery keeps its found client where the host
/// handed the holder both its found clients and its own: the found ones are
/// what the host calls a worker it found with. A row of any other maker
/// that dials over HTTP takes the host's own.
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

/// A host's clients that build none leave an object the worker crate's own
/// client: the object stands, and its slot is unbuilt. Here the host's
/// client certificate is no PEM, so its cache builds no client.
#[test]
fn a_hosts_clients_that_build_none_leave_an_object_the_worker_crates_own() {
    let unbuilt = clients_with(Some(b"no PEM"));
    assert!(unbuilt.get(&HttpPoolConfig::default(), false).is_err());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_http_clients(unbuilt);
    objects.upsert(&MemoryStore::new(), facts(A, 1), Registrant::Control);
    assert!(holds_no_client(&registry, A));
}

/// A row laid again takes the same client. The object that stands holds
/// it while the next one is built, so the host's clients answer the second
/// ask with it and build none: one client serves a row through every lay.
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
    // The row's labels move: its object is laid again.
    replica.write(labelled(A, 1, "gold"));
    assert_eq!(replica.tier(A).as_deref(), Some("gold"));
    let kept = first
        .upgrade()
        .expect("the client outlived its first object");
    assert!(Arc::ptr_eq(&held(), &kept));
    assert!(holds_client_of(replica.objects.registry(), A, &clients));
}

/// A row states the HTTP version its worker answered, and a host dials by
/// it under its own switch. Where the host's clients are built for HTTP/2
/// upstreams, the object of a row that states HTTP/2 on a clear-text URL
/// takes their prior-knowledge client and says so. A row that states
/// HTTP/1.1, one that states none and one under `https://` take the
/// client of HTTP/1.1, and a gRPC row takes none. Where the host's clients
/// are not built so, every row is dialed as a row that states none.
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
        // Whether the object at `url` holds the host's prior-knowledge
        // client, or its client of HTTP/1.1: `None` where it holds none.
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
