use std::time::Duration;

use async_trait::async_trait;
use smg_worker::{
    connection::{
        engine::{EngineConnection, EngineConnector, ZmqLink},
        http_client::WorkerHttpClientSettings,
    },
    worker::RuntimeType,
};

use super::*;
use crate::{engine::WireModes, store::HttpVersion};

#[derive(Debug)]
struct StubConnector(bool);

#[async_trait]
impl EngineConnector for StubConnector {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Err("stub".to_owned())
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("stub".to_owned())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Err("stub".to_owned())
    }

    fn supports_tls(&self) -> bool {
        self.0
    }
}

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
    const UPPER_TLS: &str = "HTTPS://tls-upper:8000";
    const TLS_ENGINE: &str = "HTTPS://tls-engine:8000";
    let answered = |key, http_version| WorkerFacts {
        http_version,
        ..facts(key, 1)
    };
    let rows = [
        answered(A, HttpVersion::Http2),
        answered(B, HttpVersion::Http11),
        answered(C, HttpVersion::Unknown),
        answered(TLS, HttpVersion::Http2),
        answered(UPPER_TLS, HttpVersion::Http2),
        WorkerFacts {
            http_version: HttpVersion::Http2,
            ..rank_facts(E, TLS_ENGINE, 0)
        },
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
        for other in [B, C, TLS, UPPER_TLS, E] {
            assert_eq!(speaks_http2(other), Some(false), "{other}, switch {switch}");
        }
        assert_eq!(speaks_http2(D), None, "a gRPC row, switch {switch}");
    }
}

#[test]
fn a_found_rows_object_takes_the_hosts_found_connector_and_no_other_row_does() {
    let plain: Arc<dyn EngineConnector> = Arc::new(StubConnector(false));
    let found: Arc<dyn EngineConnector> = Arc::new(StubConnector(true));
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry))
        .with_connector(Arc::clone(&plain))
        .with_found_connector(Arc::clone(&found));
    #[cfg(feature = "discovery")]
    assert!(Arc::ptr_eq(&objects.registration_connector(), &found));
    let store = MemoryStore::new();
    let stranger = Registrant::provider("cluster", C).expect("a whole maker");
    for (url, maker) in [
        (A, found_by_discovery(A)),
        (B, Registrant::Control),
        (C, stranger),
    ] {
        let stated = WorkerFacts {
            wire_modes: WireModes::GRPC,
            ..facts(url, 1)
        };
        objects.upsert(&store, stated, maker);
    }
    let conn_of = |url: &str| {
        registry
            .get_by_url(url)
            .expect("an object")
            .engine_connector()
            .expect("a connector")
    };
    assert!(Arc::ptr_eq(&conn_of(A), &found));
    assert!(Arc::ptr_eq(&conn_of(B), &plain));
    assert!(Arc::ptr_eq(&conn_of(C), &plain));
}

#[test]
fn a_follower_without_tls_keeps_grpcs_rows_out_of_its_registry_across_restate_replace_and_remove() {
    let grpcs = "grpcs://10.0.0.1:50051";
    let plain_grpc = "grpc://10.0.0.2:50051";
    let https_http = "https://10.0.0.3:8443";
    let row_facts = |url: &str, wire_modes, model: &str, incarnation| WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation,
        wire_modes,
        models: vec![model.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };

    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects =
        Objects::new(Arc::clone(&registry)).with_connector(Arc::new(StubConnector(false)));
    objects.follow_as(GatewayId(7));
    let store = MemoryStore::new();

    let tls_row = objects
        .upsert(
            &store,
            row_facts(grpcs, WireModes::GRPC, "served", 1),
            found_by_discovery(grpcs),
        )
        .expect("grpcs row written");
    let MembershipChange::Registered { .. } = tls_row else {
        panic!("expected Registered, got {tls_row:?}");
    };
    objects.upsert(
        &store,
        row_facts(plain_grpc, WireModes::GRPC, "served", 1),
        found_by_discovery(plain_grpc),
    );
    objects.upsert(
        &store,
        row_facts(https_http, WireModes::HTTP, "served", 1),
        found_by_discovery(https_http),
    );

    assert!(registry.get_by_url(grpcs).is_none());
    assert!(registry.get_by_url(plain_grpc).is_some());
    assert!(registry.get_by_url(https_http).is_some());
    assert!(!objects.supports_grpc_tls());

    let mut restated = objects.row_under(grpcs).expect("held alone");
    restated.admitted_at += Duration::from_secs(1);
    objects.restate(&restated);
    assert!(registry.get_by_url(grpcs).is_none());

    let replaced = objects
        .upsert(
            &store,
            row_facts(grpcs, WireModes::GRPC, "served", 2),
            found_by_discovery(grpcs),
        )
        .expect("grpcs row replaced");
    let MembershipChange::Replaced { new: tls_id2, .. } = replaced else {
        panic!("expected Replaced, got {replaced:?}");
    };
    assert!(registry.get_by_url(grpcs).is_none());

    let rev = objects.row_under(grpcs).expect("new row").revision;
    objects.remove(&store, tls_id2, rev);
    assert!(registry.get_id_by_url_or_reservation(grpcs).is_none());
}

#[test]
fn a_follower_gates_grpcs_registration_and_advertisement_on_inference_capability() {
    let grpcs = "grpcs://10.0.0.1:50051";
    let stated = WorkerFacts {
        key: grpcs.to_owned(),
        engine: grpcs.to_owned(),
        incarnation: 1,
        wire_modes: WireModes::GRPC,
        models: vec!["served".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };

    // A TLS connector without inference-path opt-in must not register or advertise grpcs://.
    let gated_registry = Arc::new(WorkerRegistry::<Members>::new());
    let gated_objects =
        Objects::new(Arc::clone(&gated_registry)).with_connector(Arc::new(StubConnector(true)));
    gated_objects.follow_as(GatewayId(8));
    let gated_store = MemoryStore::new();
    gated_objects.upsert(&gated_store, stated.clone(), found_by_discovery(grpcs));
    assert!(
        !gated_objects.supports_grpc_tls(),
        "TLS connector alone must not advertise gRPC TLS without inference opt-in"
    );
    assert!(
        gated_registry.get_by_url(grpcs).is_none(),
        "TLS connector alone must not register followed grpcs:// worker without inference opt-in"
    );

    // Enabling inference opt-in with a TLS connector enables both registration and advertisement.
    let tls_registry = Arc::new(WorkerRegistry::<Members>::new());
    let tls_objects = Objects::new(Arc::clone(&tls_registry))
        .with_connector(Arc::new(StubConnector(true)))
        .with_followed_grpc_tls(true);
    tls_objects.follow_as(GatewayId(9));
    let tls_store = MemoryStore::new();
    tls_objects.upsert(&tls_store, stated.clone(), found_by_discovery(grpcs));
    assert!(tls_objects.supports_grpc_tls());
    assert!(tls_registry.get_by_url(grpcs).is_some());

    // Opt-in alone with a plain connector must stay non-TLS.
    let plain_registry = Arc::new(WorkerRegistry::<Members>::new());
    let plain_objects = Objects::new(Arc::clone(&plain_registry))
        .with_connector(Arc::new(StubConnector(false)))
        .with_followed_grpc_tls(true);
    plain_objects.follow_as(GatewayId(10));
    let plain_store = MemoryStore::new();
    plain_objects.upsert(&plain_store, stated, found_by_discovery(grpcs));
    assert!(!plain_objects.supports_grpc_tls());
    assert!(plain_registry.get_by_url(grpcs).is_none());
}

#[test]
fn a_ranks_tls_classification_follows_its_dial_address_not_its_registration_key() {
    let tls_engine_key = "grpc://10.0.0.10:50051@0";
    let tls_engine = "grpcs://10.0.0.10:50051";
    let plain_engine_key = "grpcs://10.0.0.11:50051@0";
    let plain_engine = "grpc://10.0.0.11:50051";

    let rank = |key: &str, engine: &str| WorkerFacts {
        wire_modes: WireModes::GRPC,
        models: vec!["served".to_owned()],
        ..rank_facts(key, engine, 0)
    };

    let follower_registry = Arc::new(WorkerRegistry::<Members>::new());
    let follower =
        Objects::new(Arc::clone(&follower_registry)).with_connector(Arc::new(StubConnector(false)));
    follower.follow_as(GatewayId(9));
    let follower_store = MemoryStore::new();
    follower.upsert(
        &follower_store,
        rank(tls_engine_key, tls_engine),
        found_by_discovery(tls_engine_key),
    );
    follower.upsert(
        &follower_store,
        rank(plain_engine_key, plain_engine),
        found_by_discovery(plain_engine_key),
    );
    assert!(
        follower_registry.get_by_url(tls_engine_key).is_none(),
        "rank with grpc:// key but grpcs:// engine must stay out of non-TLS follower registry"
    );
    assert!(
        follower_registry.get_by_url(plain_engine_key).is_some(),
        "rank with grpcs:// key but grpc:// engine must enter non-TLS follower registry"
    );

    #[cfg(feature = "in-process")]
    {
        let controller_registry = Arc::new(WorkerRegistry::<Members>::new());
        let controller = Objects::new(Arc::clone(&controller_registry))
            .with_connector(Arc::new(StubConnector(true)));
        let controller_store = MemoryStore::new();
        let tls_id = controller
            .upsert(
                &controller_store,
                rank(tls_engine_key, tls_engine),
                found_by_discovery(tls_engine_key),
            )
            .expect("tls engine rank")
            .id();
        let plain_id = controller
            .upsert(
                &controller_store,
                rank(plain_engine_key, plain_engine),
                found_by_discovery(plain_engine_key),
            )
            .expect("plain engine rank")
            .id();
        assert!(
            controller.reach_of(tls_id).expect("tls reach").tls,
            "rank with grpcs:// engine must be classified as TLS on controller"
        );
        assert!(
            !controller.reach_of(plain_id).expect("plain reach").tls,
            "rank with grpc:// engine must be classified as plaintext on controller"
        );

        #[cfg(feature = "controller")]
        {
            use crate::{engine::view::Role, worker_host::reach::Projected};

            let gen = controller_registry
                .model_generation("served")
                .expect("served generation");
            let list_reach = controller.reach(&gen, Role::Single);
            let mut hold = None;
            let Projected::Narrowed(places, undialed) =
                list_reach.project(GatewayId(9), None, None, false, &mut hold)
            else {
                panic!("expected narrowed non-TLS view over mixed ranks");
            };
            assert_eq!(undialed, 1);
            assert_eq!(places.len(), 1);
            let workers = controller.lent(&gen, Role::Single).workers;
            assert_eq!(workers[places[0] as usize].url(), plain_engine_key);
        }
    }
}

#[test]
fn mixed_http_grpc_ranks_with_https_engine_require_grpc_tls() {
    let mixed_key = "grpcs://10.0.0.12:50051@0";
    let mixed_engine = "https://10.0.0.12:50051";
    let http_only_key = "https://10.0.0.13:8000@0";
    let http_only_engine = "https://10.0.0.13:8000";

    let rank = |key: &str, engine: &str, wire_modes: WireModes| WorkerFacts {
        wire_modes,
        models: vec!["served".to_owned()],
        ..rank_facts(key, engine, 0)
    };
    let mixed_facts = rank(
        mixed_key,
        mixed_engine,
        WireModes::HTTP.union(WireModes::GRPC),
    );
    let http_facts = rank(http_only_key, http_only_engine, WireModes::HTTP);

    let follower_registry = Arc::new(WorkerRegistry::<Members>::new());
    let follower =
        Objects::new(Arc::clone(&follower_registry)).with_connector(Arc::new(StubConnector(false)));
    follower.follow_as(GatewayId(11));
    let follower_store = MemoryStore::new();
    follower.upsert(
        &follower_store,
        mixed_facts.clone(),
        found_by_discovery(mixed_key),
    );
    follower.upsert(
        &follower_store,
        http_facts.clone(),
        found_by_discovery(http_only_key),
    );
    assert!(
        follower_registry.get_by_url(mixed_key).is_none(),
        "mixed HTTP|GRPC rank with https:// engine must stay out of non-TLS follower registry"
    );
    assert!(
        follower_registry.get_by_url(http_only_key).is_some(),
        "HTTP-only rank with https:// engine must enter non-TLS follower registry"
    );

    let tls_registry = Arc::new(WorkerRegistry::<Members>::new());
    let tls_follower = Objects::new(Arc::clone(&tls_registry))
        .with_connector(Arc::new(StubConnector(true)))
        .with_followed_grpc_tls(true);
    tls_follower.follow_as(GatewayId(12));
    let tls_store = MemoryStore::new();
    tls_follower.upsert(
        &tls_store,
        mixed_facts.clone(),
        found_by_discovery(mixed_key),
    );
    assert!(
        tls_registry.get_by_url(mixed_key).is_some(),
        "TLS-capable follower must register mixed HTTP|GRPC rank with https:// engine"
    );

    #[cfg(feature = "in-process")]
    {
        let controller_registry = Arc::new(WorkerRegistry::<Members>::new());
        let controller = Objects::new(Arc::clone(&controller_registry))
            .with_connector(Arc::new(StubConnector(true)));
        let controller_store = MemoryStore::new();
        let mixed_id = controller
            .upsert(
                &controller_store,
                mixed_facts,
                found_by_discovery(mixed_key),
            )
            .expect("mixed rank")
            .id();
        let http_id = controller
            .upsert(
                &controller_store,
                http_facts,
                found_by_discovery(http_only_key),
            )
            .expect("http-only rank")
            .id();
        assert!(
            controller.reach_of(mixed_id).expect("mixed reach").tls,
            "mixed HTTP|GRPC rank with https:// engine must be classified as TLS on controller"
        );
        assert!(
            !controller.reach_of(http_id).expect("http reach").tls,
            "HTTP-only rank with https:// engine must stay non-TLS on controller"
        );

        #[cfg(feature = "controller")]
        {
            use crate::{engine::view::Role, worker_host::reach::Projected};

            let gen = controller_registry
                .model_generation("served")
                .expect("served generation");
            let list_reach = controller.reach(&gen, Role::Single);
            let mut hold = None;
            let Projected::Narrowed(places, undialed) =
                list_reach.project(GatewayId(11), None, None, false, &mut hold)
            else {
                panic!("expected narrowed non-TLS view excluding mixed HTTP|GRPC rank");
            };
            assert_eq!(undialed, 1);
            assert_eq!(places.len(), 1);
            let workers = controller.lent(&gen, Role::Single).workers;
            assert_eq!(workers[places[0] as usize].url(), http_only_key);
            assert!(matches!(
                list_reach.project(GatewayId(11), Some(WireModes::GRPC), None, false, &mut hold),
                Projected::Emptied(_, 2)
            ));
            assert!(matches!(
                list_reach.project(GatewayId(12), None, None, true, &mut hold),
                Projected::Whole
            ));
        }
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
    let probe_pool = HttpPoolConfig {
        pool_max_idle_per_host: Some(0),
        ..HttpPoolConfig::default()
    };
    let expected_h2 = found.get(&probe_pool, true).expect("found probe h2 client");
    let pooled_h2 = found
        .get(&HttpPoolConfig::default(), true)
        .expect("found pooled h2 client");
    assert!(Arc::ptr_eq(&slot.client(), &expected_h2));
    assert!(!Arc::ptr_eq(&slot.client(), &pooled_h2));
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
    let probe_pool = HttpPoolConfig {
        pool_max_idle_per_host: Some(0),
        ..HttpPoolConfig::default()
    };
    let expected_err = unbuilt
        .get(&probe_pool, true)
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

#[tokio::test]
async fn http2_probe_client_dials_fresh_connection_per_probe_and_catches_cutover() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::AcqRel};

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Router,
    };
    use tokio::{
        io::{copy_bidirectional, AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        task::JoinSet,
    };

    let h2_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind h2");
    let h2_addr = h2_listener.local_addr().expect("h2 addr");
    let front_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind front");
    let url = format!(
        "http://{}",
        front_listener.local_addr().expect("front addr")
    );

    let accept_http2 = Arc::new(AtomicBool::new(true));
    let accepted_conns = Arc::new(AtomicUsize::new(0));
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        let routes = Router::new().fallback(|request: Request| async move {
            if request.version() == Version::HTTP_2 {
                StatusCode::OK.into_response()
            } else {
                StatusCode::BAD_REQUEST.into_response()
            }
        });
        let _ = axum::serve(h2_listener, routes).await;
    });
    tasks.spawn({
        let accept_http2 = Arc::clone(&accept_http2);
        let accepted_conns = Arc::clone(&accepted_conns);
        async move {
            let mut conns = JoinSet::new();
            while let Ok((mut client_stream, _)) = front_listener.accept().await {
                accepted_conns.fetch_add(1, AcqRel);
                let allow_h2 = accept_http2.load(Acquire);
                conns.spawn(async move {
                    if allow_h2 {
                        if let Ok(mut upstream) = TcpStream::connect(h2_addr).await {
                            let _ = copy_bidirectional(&mut client_stream, &mut upstream).await;
                        }
                        return;
                    }
                    let mut buf = [0_u8; 1024];
                    let mut read = 0;
                    while read < 4 {
                        let n = client_stream.read(&mut buf[read..]).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        read += n;
                    }
                    if buf.starts_with(b"PRI ") {
                        let _ = client_stream
                            .write_all(
                                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    } else {
                        while !buf[..read].windows(4).any(|w| w == b"\r\n\r\n") && read < buf.len()
                        {
                            let n = client_stream.read(&mut buf[read..]).await.unwrap_or(0);
                            if n == 0 {
                                break;
                            }
                            read += n;
                        }
                        let _ = client_stream
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    }
                    let _ = client_stream.shutdown().await;
                });
            }
        }
    });

    let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 5,
        pool_idle_timeout_secs: 90,
    }));
    let pooled_control = WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 5,
        pool_idle_timeout_secs: 90,
    })
    .get(&HttpPoolConfig::default(), true)
    .expect("pooled control h2 client");

    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Objects::new(Arc::clone(&registry)).with_http_clients(Arc::clone(&clients));
    let store = MemoryStore::new();
    objects.upsert(
        &store,
        WorkerFacts {
            http_version: HttpVersion::Http2,
            ..facts(&url, 1)
        },
        found_by_discovery(&url),
    );
    let id = registry.get_id_by_url(&url).expect("registered id");
    let health_url = format!("{url}/health");

    let control_before = pooled_control
        .get(&health_url)
        .send()
        .await
        .expect("pooled control before cutover");
    assert_eq!(control_before.status().as_u16(), 200);
    let _ = control_before.bytes().await;

    let first_slot = objects.http2_probe_client(&id).expect("first probe slot");
    let first_client = first_slot.client();
    let probe_before = first_client
        .get(&health_url)
        .send()
        .await
        .expect("initial HTTP/2 probe");
    assert_eq!(probe_before.status().as_u16(), 200);
    let _ = probe_before.bytes().await;
    let conns_before_cutover = accepted_conns.load(Acquire);
    assert_eq!(conns_before_cutover, 2);

    accept_http2.store(false, Release);

    let control_after = pooled_control
        .get(&health_url)
        .send()
        .await
        .expect("existing HTTP/2 connection stays open across cutover");
    assert_eq!(control_after.status().as_u16(), 200);
    let _ = control_after.bytes().await;
    assert_eq!(
        accepted_conns.load(Acquire),
        conns_before_cutover,
        "control client must reuse its established HTTP/2 connection"
    );

    let h1_after = clients
        .get(&HttpPoolConfig::default(), false)
        .expect("h1 client")
        .get(&health_url)
        .send()
        .await
        .expect("HTTP/1.1 stays healthy after cutover");
    assert_eq!(h1_after.status().as_u16(), 200);
    let _ = h1_after.bytes().await;
    let conns_before_second_probe = accepted_conns.load(Acquire);

    let second_slot = objects.http2_probe_client(&id).expect("second probe slot");
    let second_client = second_slot.client();
    assert!(Arc::ptr_eq(&first_slot, &second_slot));
    assert!(Arc::ptr_eq(&first_client, &second_client));

    let probe_after = second_client.get(&health_url).send().await;
    let err = probe_after.expect_err(
        "HTTP/2 probe must dial a fresh connection and fail after new connections switch to HTTP/1.1",
    );
    assert!(
        !err.is_timeout(),
        "cutover must fail as non-timeout error: {err}"
    );
    assert!(
        accepted_conns.load(Acquire) > conns_before_second_probe,
        "second HTTP/2 probe must dial a new TCP connection instead of reusing a pooled one"
    );

    tasks.abort_all();
}
