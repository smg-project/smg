use super::*;

#[tokio::test]
async fn a_grpc_worker_is_visible_to_peers_only_while_it_has_no_key() {
    for ranked in [false, true] {
        let (ns, registry, owner) = setup();
        let imports = Arc::new(WorkerRegistry::new());
        let peer = adapter_as(Arc::clone(&ns), Arc::clone(&imports), "node-b");
        let outbound = Arc::clone(&owner).run_outbound(registry.subscribe_events());
        tokio::pin!(outbound);
        assert!(futures::poll!(&mut outbound).is_pending());
        let mut published = HashMap::new();
        for (key, visible) in [
            (Some("first"), false),
            (None, true),
            (Some("second"), false),
            (Some("rotated"), false),
            (Some(""), true),
        ] {
            let mut builder = BasicWorkerBuilder::new("grpc://engine:50051")
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready);
            if ranked {
                builder = builder.dp_config(1, 2);
            }
            if let Some(key) = key {
                builder = builder.api_key(key);
            }
            let id = registry.register_or_replace(Arc::new(builder.build()));
            let record = format!("worker:{}", id.as_str());
            assert!(futures::poll!(&mut outbound).is_pending());
            assert_eq!(ns.get(&record).is_some(), visible);
            peer.sync_key_from_store(&record, id.as_str());
            assert_eq!(imports.get(&id).is_some(), visible);
            owner.resync_local(&mut published);
            assert_eq!(published.contains_key(&id), visible);
            assert_eq!(ns.get(&record).is_some(), visible);
        }
    }
}

#[tokio::test]
async fn a_removed_keyed_worker_stays_out_of_imports_even_after_outbound_lag() {
    use futures::FutureExt;

    let url = "grpc://engine:50051";
    for (lagged, initially_public) in [(false, false), (true, false), (false, true), (true, true)] {
        let (_, registry, owner) = setup();
        let outbound = Arc::clone(&owner).run_outbound(registry.subscribe_events());
        tokio::pin!(outbound);
        assert!(futures::poll!(&mut outbound).is_pending());
        let mut published = HashMap::new();
        let mut drain = || {
            if lagged {
                owner.resync_local(&mut published);
            } else {
                assert!(outbound.as_mut().now_or_never().is_none());
            }
        };
        let worker = || {
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .label(DISCOVERY_ID_LABEL, "first")
                .status(WorkerStatus::Ready)
        };
        if initially_public {
            registry.register_or_replace(Arc::new(worker().build()));
            drain();
        }
        let id = registry.register_or_replace(Arc::new(worker().api_key("private").build()));
        drain();
        registry.remove(&id);
        drain();
        owner.apply_state("peer", peer_state("peer", url, "first"));
        assert!(
            registry.get_by_url(url).is_none(),
            "lagged={lagged}, initially public={initially_public}"
        );
        owner.apply_state("peer", peer_state("peer", url, "next"));
        assert!(
            registry.get_by_url(url).is_some(),
            "a different instance can use the address"
        );
    }
}

#[tokio::test]
async fn a_keyed_claim_withdraws_only_this_nodes_earlier_advertisement() {
    let url = "grpc://engine:50051";
    for (source, keep) in [("node-a", false), ("node-b", true)] {
        let (ns, registry, owner) = setup();
        let id = WorkerId::from_string("previous".into());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let record = worker_state_of(&id, &worker, source);
        let key = format!("worker:{}", id.as_str());
        owner.on_worker_changed(id.as_str(), &record);
        owner.backfill_existing();
        assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Mesh));
        let imported = registry.get(&id).expect("the previous registration");
        let outbound = Arc::clone(&owner).run_outbound(registry.subscribe_events());
        tokio::pin!(outbound);
        assert!(futures::poll!(&mut outbound).is_pending());
        let keyed = BasicWorkerBuilder::carrying(&imported)
            .api_key("private")
            .build();
        assert!(registry.replace_claiming_local(&id, Arc::new(keyed), imported.revision()));
        assert!(futures::poll!(&mut outbound).is_pending());
        assert_eq!(
            ns.get(&key).is_some(),
            keep,
            "after the claim from {source}"
        );
        owner.on_worker_changed(id.as_str(), &record);
        owner.reconcile_once();
        assert_eq!(
            ns.get(&key).is_some(),
            keep,
            "after a late record from {source}"
        );
        assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Local));
        assert!(registry
            .get(&id)
            .expect("the claimed worker")
            .api_key()
            .is_some());
    }
}
