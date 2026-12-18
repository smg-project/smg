use super::*;

#[tokio::test]
async fn a_private_claim_holds_back_only_its_own_scheme_and_rank() {
    #[derive(Clone, Copy, Debug)]
    enum Delivery {
        EachEvent,
        Together,
        Resync,
    }
    for (delivery, published_before) in [
        (Delivery::EachEvent, false),
        (Delivery::EachEvent, true),
        (Delivery::Together, false),
        (Delivery::Together, true),
        (Delivery::Resync, false),
        (Delivery::Resync, true),
    ] {
        let (ns, registry, owner) = setup();
        let peers = Arc::new(WorkerRegistry::new());
        let peer = adapter_as(ns, Arc::clone(&peers), "node-b");
        let [first, sibling, http] = [
            ("grpc://engine:50051", ConnectionMode::Grpc, 0),
            ("grpc://engine:50051", ConnectionMode::Grpc, 1),
            ("http://engine:50051", ConnectionMode::Http, 0),
        ]
        .map(|(base, mode, rank)| {
            let worker = BasicWorkerBuilder::new(base)
                .connection_mode(mode)
                .dp_config(rank, 2)
                .build();
            peers.register(Arc::new(worker)).expect("peer rank")
        });
        peer.resync_local(&mut HashMap::new());
        owner.backfill_existing();
        let mut published = HashMap::new();
        if published_before {
            let imported = registry.get(&first).expect("imported rank");
            registry.register_or_replace(Arc::new(BasicWorkerBuilder::carrying(&imported).build()));
            owner.resync_local(&mut published);
            assert!(published.contains_key(&first));
        }
        let outbound = Arc::clone(&owner).run_outbound(registry.subscribe_events());
        tokio::pin!(outbound);
        assert!(futures::poll!(&mut outbound).is_pending());
        let current = registry.get(&first).expect("first rank");
        let keyed = BasicWorkerBuilder::carrying(&current)
            .api_key("private")
            .build();
        assert!(registry.replace_claiming_local(&first, Arc::new(keyed), current.revision()));
        for removed in [false, true] {
            if removed {
                registry.remove(&first).expect("the private rank leaves");
                if matches!(delivery, Delivery::Together) {
                    owner.backfill_existing();
                    assert_eq!(registry.origin_of(&first), Some(WorkerOrigin::Mesh));
                }
            } else if matches!(delivery, Delivery::Together) {
                continue;
            }
            if matches!(delivery, Delivery::Resync) {
                owner.resync_local(&mut published);
            } else {
                assert!(futures::poll!(&mut outbound).is_pending());
            }
            peer.resync_local(&mut HashMap::new());
            owner.reconcile_once();
            assert_eq!(
                registry.origin_of(&first),
                (!removed).then_some(WorkerOrigin::Local),
                "published={published_before}, delivery={delivery:?}"
            );
            for id in [&sibling, &http] {
                assert_eq!(
                    registry.origin_of(id),
                    Some(WorkerOrigin::Mesh),
                    "{id:?}, delivery={delivery:?}, removed={removed}"
                );
            }
        }
    }
}

#[test]
fn a_private_registration_matches_its_other_spellings_until_readmitted() {
    for (base, rank, equivalent, distinct) in [
        (
            "grpc://ENGINE:50051/",
            None,
            "grpc://engine:50051",
            "grpc://engine:50051@0",
        ),
        (
            "grpc://[0:0:0:0:0:0:0:1]:50051/",
            Some(0),
            "grpc://[::1]:50051@00",
            "grpc://[::1]:50051@1",
        ),
        (
            "grpc://engine:50051/path/",
            Some(1),
            "GRPC://ENGINE:50051/path@1",
            "grpc://engine:50051/other@1",
        ),
        (
            "grpc://engine:50051/",
            Some(1),
            "grpc://engine:50051@1",
            "http://engine:50051@1",
        ),
    ] {
        let (_, registry, owner) = setup();
        let builder = BasicWorkerBuilder::new(base)
            .connection_mode(ConnectionMode::Grpc)
            .api_key("private");
        let worker = match rank {
            None => builder.build(),
            Some(rank) => builder.dp_config(rank, 2).build(),
        };
        let original = worker.url().to_owned();
        let id = registry.register(Arc::new(worker)).expect("private worker");
        let mut published = HashMap::new();
        owner.resync_local(&mut published);
        registry.remove(&id).expect("removed");
        owner.resync_local(&mut published);
        let same = sample_state("same", equivalent);
        assert!(owner.holds_back(&same), "{equivalent}");
        assert!(
            !owner.holds_back(&sample_state("other", distinct)),
            "{distinct}"
        );
        owner.apply_state("same", same);
        assert!(registry.get_by_url(equivalent).is_none(), "{equivalent}");
        let public = BasicWorkerBuilder::new(equivalent)
            .connection_mode(ConnectionMode::Grpc)
            .build();
        registry.register(Arc::new(public)).expect("public worker");
        owner.resync_local(&mut published);
        assert!(
            !owner.holds_back(&sample_state("again", &original)),
            "{original}"
        );
    }
}

#[tokio::test]
async fn a_former_publisher_leaves_the_new_owners_record_intact() {
    for (lagged, private) in [(false, true), (true, true), (false, false), (true, false)] {
        let (ns, registry, owner) = setup();
        let url = "grpc://engine:50051";
        let worker = || {
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Pending)
        };
        let id = registry
            .register(Arc::new(worker().build()))
            .expect("local");
        let key = format!("worker:{}", id.as_str());
        let outbound = Arc::clone(&owner).run_outbound(registry.subscribe_events());
        tokio::pin!(outbound);
        assert!(futures::poll!(&mut outbound).is_pending());
        let mut published = HashMap::new();
        owner.resync_local(&mut published);
        assert!(published.contains_key(&id));
        registry
            .transition_status(&id, WorkerStatus::Ready)
            .expect("queued status");

        let peers = Arc::new(WorkerRegistry::new());
        let peer = adapter_as(Arc::clone(&ns), Arc::clone(&peers), "node-b");
        peer.backfill_existing();
        assert_eq!(peers.register_or_replace(Arc::new(worker().build())), id);
        peer.resync_local(&mut HashMap::new());
        let record = ns.get(&key).expect("the peer published");
        assert_eq!(decode_worker_state(&record).expect("state").owner, "node-b");

        if private {
            registry.register_or_replace(Arc::new(worker().api_key("private").build()));
        } else {
            registry.remove(&id).expect("the local worker leaves");
            owner.backfill_existing();
            assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Mesh));
        }
        if lagged {
            owner.resync_local(&mut published);
            assert!(!published.contains_key(&id));
        } else {
            assert!(futures::poll!(&mut outbound).is_pending());
        }
        owner.reconcile_once();
        assert_eq!(
            registry.origin_of(&id),
            private.then_some(WorkerOrigin::Local)
        );
        assert_eq!(
            ns.get(&key),
            Some(record),
            "lagged={lagged}, private={private}"
        );
    }
}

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
