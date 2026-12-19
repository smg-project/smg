//! The stock controller's cases of the cache-event follow
//! ([`crate::worker_host::KvFeed`]).

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, future::Future, sync::Arc, time::Duration};

    use kv_index::compute_content_hash;
    use mock_worker::{config::Config as MockConfig, engine::EngineParams, grpc};
    use smg_grpc_client::{
        engine_port::GrpcConnector,
        tokenspeed_proto::{GenerateRequest, SamplingParams, TokenizedInput},
        TokenSpeedSchedulerClient as SchedulerClient,
    };
    use smg_worker::{
        kv_events::SubscriptionKind, load::monitor::WorkerMonitor, registry::WorkerRegistry,
        test_support::LoadReaders,
    };
    use tokio::{
        net::TcpListener,
        sync::{broadcast::error::TryRecvError, oneshot, watch},
        task::JoinSet,
        time::{error::Elapsed, sleep, timeout},
    };
    use tokio_stream::StreamExt as _;

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::view::{WireModes, WorkerId as RowId},
        service::controller::{
            config::tests::valid, decision_slots::tests as bed, readiness::State,
            workers::worker_objects::WorkerObjects, Controller,
        },
        store::{MemoryStore, Registrant, Signals, WorkerFacts, WorkerStatus},
        worker_host::{
            tests::HolderDoor, KvFeed, KvTables, Members, MembershipWriter as _, Objects,
            Precondition,
        },
    };

    mod load_streams;

    const MODEL: &str = "m";
    const FIRST: &str = "grpc://127.0.0.1:1";
    const SECOND: &str = "grpc://127.0.0.1:2";
    const FLOOD: &str = "http://127.0.0.1:3";
    const LAST: &str = "grpc://127.0.0.1:4";
    const WAIT: Duration = Duration::from_secs(5);
    const POLL: Duration = Duration::from_millis(1);

    fn facts(url: &str, wire_modes: WireModes, events: bool) -> WorkerFacts {
        WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes,
            dp_size: 1,
            signals: Signals {
                events,
                loads: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        }
    }

    struct Fixture {
        store: Arc<MemoryStore>,
        objects: Arc<Objects<Members>>,
        feed: KvFeed<Members>,
    }

    impl Fixture {
        fn new() -> Self {
            let store = Arc::new(MemoryStore::new());
            let objects = WorkerObjects::new(Arc::clone(&store)).holder();
            Self::over(store, objects)
        }

        /// [`Self::new`] over a holder whose objects state no overload
        /// threshold, where the stock controller's state the program's
        /// default.
        fn unjudged() -> Self {
            let registry = Arc::new(WorkerRegistry::new());
            let objects = Objects::new(registry)
                .with_connector(Arc::new(GrpcConnector))
                .with_host_local_unchecked()
                .with_kv_tables(Arc::new(KvTables::default()));
            Self::over(Arc::new(MemoryStore::new()), Arc::new(objects))
        }

        fn over(store: Arc<MemoryStore>, objects: Arc<Objects<Members>>) -> Self {
            let feed = KvFeed::new(Arc::clone(&objects));
            Self {
                store,
                objects,
                feed,
            }
        }

        fn lay(&self, facts: WorkerFacts) -> RowId {
            let written = self.objects.upsert(&self.store, facts, Registrant::Control);
            written.expect("the store takes the write").id()
        }

        fn remove(&self, row: RowId) -> bool {
            let Some(standing) = self.objects.read_row(row) else {
                return false;
            };
            let (store, objects) = (&self.store, &self.objects);
            objects.remove(store, row, standing.revision).is_some()
        }

        /// The feed gets its first turn before the case writes any more rows.
        async fn check(&self, case: impl Future<Output = ()>) -> Result<(), Elapsed> {
            let (stop, stopped) = watch::channel(false);
            timeout(WAIT, async {
                tokio::join!(biased; self.feed.run(stopped), async {
                    case.await;
                    stop.send_replace(true);
                });
            })
            .await
        }

        /// Wait within `check` for a new active slot, past any removal.
        async fn new_slot(&self, url: &str, before: Option<u64>) -> u64 {
            loop {
                if let (Some(id), None) = self.feed.collector().slot_ids(url).await {
                    if Some(id) != before {
                        return id;
                    }
                }
                sleep(POLL).await;
            }
        }

        /// Wait within `check` for `url`'s stream: its slot, then its task's
        /// open of the feed. The task opens the feed in its first turn, so
        /// one turn of the runtime's other tasks carries it there. A worker
        /// removed ahead of that turn gets no feed: its ticket opens
        /// nothing, its task ends by itself, and no removal waits for it.
        async fn streaming(&self, url: &str) -> u64 {
            let id = self.new_slot(url, None).await;
            // On the case's current-thread runtime, the stream's task is
            // queued before its slot shows, and this turn runs it.
            tokio::task::yield_now().await;
            id
        }

        /// Wait within `check` for `url`'s slot to stand empty. A removal
        /// runs on a task of its own, so its end is not ordered with the
        /// events behind it.
        async fn freed(&self, url: &str) {
            while self.feed.collector().slot_ids(url).await != (None, None) {
                sleep(POLL).await;
            }
        }
    }

    #[tokio::test]
    async fn a_worker_laid_before_the_feed_started_is_told_at_its_start() {
        let f = Fixture::new();
        f.lay(facts(FIRST, WireModes::GRPC, true));
        f.check(async {
            f.new_slot(FIRST, None).await;
        })
        .await
        .expect("the worker laid before the feed takes a slot");
    }

    #[tokio::test]
    async fn a_worker_laid_later_is_told_by_its_event() {
        let f = Fixture::new();
        f.lay(facts(FIRST, WireModes::GRPC, true));
        let old = f.objects.registry().get_by_url(FIRST).expect("the worker");
        f.feed
            .collector()
            .on_worker_added(&old, SubscriptionKind::Events)
            .await;
        f.lay(facts(FIRST, WireModes::GRPC, true));
        f.check(async {
            // The first read has its workers and waits for the old task to end.
            assert!(f.feed.collector().slot_ids(FIRST).await.1.is_some());
            f.lay(facts(SECOND, WireModes::GRPC, true));
            f.new_slot(SECOND, None).await;
        })
        .await
        .expect("the worker laid during the first turn takes a slot");
    }

    #[tokio::test]
    async fn a_worker_removed_frees_its_slot() {
        let f = Fixture::new();
        let row = f.lay(facts(FIRST, WireModes::GRPC, true));
        f.check(async {
            f.new_slot(FIRST, None).await;
            assert!(f.remove(row));
            f.lay(facts(SECOND, WireModes::GRPC, true));
            f.new_slot(SECOND, None).await;
            f.freed(FIRST).await;
            assert!(f.feed.collector().task_ended(FIRST).await);
        })
        .await
        .expect("the feed starts and processes the next worker");
    }

    #[tokio::test]
    async fn a_worker_replaced_by_one_that_does_not_stream_ends_the_former_stream() {
        let f = Fixture::new();
        let row = f.lay(facts(FIRST, WireModes::GRPC, true));
        let id = f.objects.object(row).expect("the worker's id");
        f.check(async {
            f.new_slot(FIRST, None).await;
            assert!(!f.feed.collector().task_ended(FIRST).await);
            assert_eq!(f.lay(facts(FIRST, WireModes::HTTP, true)), row);
            assert_eq!(f.objects.object(row).as_ref(), Some(&id));
            f.lay(facts(SECOND, WireModes::GRPC, true));
            f.new_slot(SECOND, None).await;
            assert_eq!(f.feed.collector().slot_ids(FIRST).await, (None, None));
            assert!(f.feed.collector().task_ended(FIRST).await);
        })
        .await
        .expect("the feed starts and processes the next worker");
    }

    /// The door states the signal the follow reads: the facts state none.
    #[tokio::test]
    async fn a_worker_found_at_a_door_gets_its_stream_after_one_registration() {
        let f = Fixture::new();
        let mut spec = PolicySpec::preset("cache_aware").expect("the cache-aware preset");
        spec.generation = 1;
        f.store
            .apply(AppliedSpec::validate(&spec).expect("the preset validates"))
            .expect("the first generation");
        let door = HolderDoor::new(Arc::clone(&f.store), Arc::clone(&f.objects));
        f.check(async {
            door.found(&Registrant::Control, Precondition::Absent, FIRST, &|_| {
                facts(FIRST, WireModes::GRPC, false)
            })
            .expect("registered");
            f.new_slot(FIRST, None).await;
        })
        .await
        .expect("the feed asks the stream of the found worker");
    }

    #[tokio::test]
    async fn a_row_that_asks_for_no_events_gets_no_events_stream() {
        let f = Fixture::new();
        f.check(async {
            f.lay(facts(FIRST, WireModes::GRPC, false));
            f.lay(facts(SECOND, WireModes::GRPC, true));
            f.new_slot(SECOND, None).await;
            assert_eq!(f.feed.collector().slot_ids(FIRST).await, (None, None));
        })
        .await
        .expect("the feed processes the worker whose row asks for events");
    }

    /// A gRPC row that is not indexed streams its load records alone once
    /// the host hands a monitor that wants its loads, and has no stream
    /// under a monitor that wants none. A monitor that polls by need wants
    /// the loads of a worker whose object states overload thresholds: it
    /// judges the worker by them. Every object of the stock controller
    /// states them, so there the row streams under such a monitor too.
    #[tokio::test]
    async fn a_row_that_is_not_indexed_streams_its_loads_where_the_monitor_wants_them() {
        // Whether the objects state thresholds, whether the monitor polls by
        // need alone, and whether the row streams: a monitor with no reader
        // of loads wants none of a worker that states no threshold.
        let arms = [
            (false, false, true),
            (false, true, false),
            (true, true, true),
        ];
        for (judged, by_need, streams) in arms {
            let f = if judged {
                Fixture::new()
            } else {
                Fixture::unjudged()
            };
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(f.objects.registry()),
                Arc::new(LoadReaders::Blind),
                1,
                false,
                by_need,
            ));
            f.feed.set_loads_wanted(&monitor);
            f.check(async {
                f.lay(facts(FIRST, WireModes::GRPC, false));
                f.lay(facts(SECOND, WireModes::GRPC, true));
                f.new_slot(SECOND, None).await;
                let (slot, _) = f.feed.collector().slot_ids(FIRST).await;
                let arm = format!("thresholds stated: {judged}, by need: {by_need}");
                assert_eq!(slot.is_some(), streams, "{arm}");
            })
            .await
            .expect("the feed processes the indexed worker behind the other");
        }
    }

    /// The kind of stream each rank of an indexed data-parallel worker
    /// gets. Rank 0 streams its cache events. A rank above it opens no
    /// events feed, so it streams its load records alone where a monitor
    /// wants them, and has no stream without one.
    #[tokio::test]
    async fn an_upper_rank_of_an_indexed_worker_streams_its_loads_alone() {
        const UPPER: &str = "grpc://127.0.0.1:1#1";
        let f = Fixture::new();
        let lower = WorkerFacts {
            dp_size: 2,
            ..facts(FIRST, WireModes::GRPC, true)
        };
        f.lay(WorkerFacts {
            key: UPPER.to_owned(),
            dp_rank: 1,
            ..lower.clone()
        });
        f.lay(lower);
        let stream = |url: &str| {
            let registry = f.objects.registry();
            let id = registry.get_id_by_url(url).expect("the row has an object");
            let worker = registry.get_by_url(url).expect("the row has an object");
            f.feed.stream_of(&id, &worker)
        };
        assert_eq!(stream(FIRST), Some(SubscriptionKind::Events));
        assert_eq!(stream(UPPER), None, "no monitor wants its loads");

        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(f.objects.registry()),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        f.feed.set_loads_wanted(&monitor);
        assert_eq!(stream(FIRST), Some(SubscriptionKind::Events));
        assert_eq!(stream(UPPER), Some(SubscriptionKind::Loads));
    }

    #[tokio::test]
    async fn reconcile_tells_rank_zero_before_upper_ranks() {
        let f = Fixture::new();
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(f.objects.registry()),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        f.feed.set_loads_wanted(&monitor);
        let engine = FIRST;
        for rank in (0_u16..8).rev() {
            let key = format!("{engine}@{rank}");
            f.lay(WorkerFacts {
                key,
                engine: engine.to_owned(),
                dp_rank: rank,
                dp_size: 8,
                ..facts(engine, WireModes::GRPC, true)
            });
        }
        f.check(async {
            let mut ids = Vec::with_capacity(8);
            for rank in 0_u16..8 {
                let url = format!("{engine}@{rank}");
                ids.push(f.new_slot(&url, None).await);
            }
            // Rank zero's events stream is its own. The upper ranks share one
            // stream of the engine's load records, started behind it.
            assert!(
                ids[0] < ids[1],
                "expected rank zero's subscription first, got {ids:?}"
            );
            assert!(
                ids[1..].iter().all(|id| *id == ids[1]),
                "expected one subscription for the upper ranks, got {ids:?}"
            );
        })
        .await
        .expect("reconcile opens rank zero's slot, then the upper ranks' one");
    }

    #[tokio::test]
    async fn a_worker_replaced_in_place_is_told_again_for_its_new_object() {
        let f = Fixture::new();
        let row = f.lay(facts(FIRST, WireModes::GRPC, true));
        let id = f.objects.object(row).expect("the worker's id");
        let old = f.objects.registry().get(&id).expect("the old worker");
        f.check(async {
            let first = f.new_slot(FIRST, None).await;
            assert_eq!(f.lay(facts(FIRST, WireModes::GRPC, true)), row);
            assert_eq!(f.objects.object(row).as_ref(), Some(&id));
            let second = f.new_slot(FIRST, Some(first)).await;
            // Hearing of the old object again leaves the new object's stream.
            f.feed.tell(&id, &old).await;
            assert_eq!(
                f.feed.collector().slot_ids(FIRST).await,
                (Some(second), None)
            );
        })
        .await
        .expect("the replacement takes a new slot");
    }

    #[tokio::test]
    async fn a_receiver_that_lagged_reads_the_registry_whole() {
        let f = Fixture::new();
        f.check(async {
            let mut row = f.lay(facts(FIRST, WireModes::GRPC, true));
            f.new_slot(FIRST, None).await;
            let mut last = None;
            for (gone, joined) in [(FIRST, SECOND), (SECOND, FIRST)] {
                let mut events = f.objects.registry().subscribe_events();
                assert!(f.remove(row));
                row = f.lay(facts(joined, WireModes::GRPC, true));
                // Pause only the synchronous flood so it does not eat `WAIT` while awaits stay on real time.
                tokio::time::pause();
                for _ in 0..=1_024 {
                    f.lay(facts(FLOOD, WireModes::HTTP, true));
                }
                tokio::time::resume();
                assert!(matches!(events.try_recv(), Err(TryRecvError::Lagged(_))));
                f.lay(facts(LAST, WireModes::GRPC, true));
                let slot = f.new_slot(LAST, last).await;
                // A later replacement takes its slot after the whole read ends.
                f.lay(facts(LAST, WireModes::GRPC, true));
                last = Some(f.new_slot(LAST, Some(slot)).await);
                f.freed(gone).await;
                assert!(f.feed.collector().slot_ids(joined).await.0.is_some());
                assert_eq!(f.feed.collector().slot_ids(FLOOD).await, (None, None));
            }

            // A queued removal can name a URL that a whole read saw again.
            let mut told = HashSet::from([FIRST.to_owned()]);
            let mut removals = JoinSet::new();
            f.feed.removed(FIRST, &mut told, &mut removals);
            while removals.join_next().await.is_some() {}
            assert!(told.contains(FIRST));
            assert!(f.feed.collector().slot_ids(FIRST).await.0.is_some());
        })
        .await
        .expect("the feed processes the last worker after the lost events");
    }

    #[tokio::test]
    async fn a_stop_ends_every_stream() {
        let f = Fixture::new();
        let workers = [FIRST, SECOND];
        for url in workers {
            f.lay(facts(url, WireModes::GRPC, true));
        }
        f.check(async {
            for url in workers {
                f.new_slot(url, None).await;
                assert!(!f.feed.collector().task_ended(url).await);
            }
        })
        .await
        .expect("the feed ends at the stop");
        for url in workers {
            assert_eq!(f.feed.collector().slot_ids(url).await, (None, None));
            assert!(f.feed.collector().task_ended(url).await);
        }
    }

    /// Every removal permit of the process. Held, they hold a leaving task
    /// at its last word to the sink, so its removal does not end.
    async fn removals_held() -> tokio::sync::SemaphorePermit<'static> {
        smg_worker::kv_events::SINK_REMOVAL_PERMITS
            .acquire_many(smg_worker::kv_events::MAX_CONCURRENT_SINK_REMOVALS as u32)
            .await
            .expect("the removal semaphore is open")
    }

    /// A removal that does not end holds no add behind it: the next
    /// worker's add is told and its slot opens while the removal waits.
    #[tokio::test]
    async fn a_slow_removal_holds_no_add_behind_it() {
        let f = Fixture::new();
        let row = f.lay(facts(FIRST, WireModes::GRPC, true));
        f.check(async {
            let leaving = f.streaming(FIRST).await;
            let permits = removals_held().await;
            assert!(f.remove(row));
            f.lay(facts(SECOND, WireModes::GRPC, true));
            f.new_slot(SECOND, None).await;
            // The removal is under way and does not end: its reservation
            // stands beside the second worker's stream.
            while f.feed.collector().slot_ids(FIRST).await != (None, Some(leaving)) {
                sleep(POLL).await;
            }
            assert!(f.feed.collector().slot_ids(SECOND).await.0.is_some());
            drop(permits);
        })
        .await
        .expect("the add behind a slow removal takes its slot");
        assert_eq!(f.feed.collector().slot_ids(FIRST).await, (None, None));
    }

    /// A removal and a later add of one address keep their order while the
    /// removal is slow: the new worker's stream starts behind the old
    /// task's end, and the removal leaves it standing.
    #[tokio::test]
    async fn a_removal_and_a_later_add_of_one_address_keep_their_order() {
        let f = Fixture::new();
        let row = f.lay(facts(FIRST, WireModes::GRPC, true));
        f.check(async {
            let old = f.streaming(FIRST).await;
            let permits = removals_held().await;
            assert!(f.remove(row));
            f.lay(facts(FIRST, WireModes::GRPC, true));
            // The old task does not end: the address holds its reservation,
            // and the new worker has no stream.
            while f.feed.collector().slot_ids(FIRST).await != (None, Some(old)) {
                sleep(POLL).await;
            }
            for _ in 0..5 {
                sleep(POLL).await;
                assert_eq!(f.feed.collector().slot_ids(FIRST).await, (None, Some(old)));
            }
            drop(permits);
            let new = f.new_slot(FIRST, Some(old)).await;
            // The removal's task ends and leaves the new stream standing.
            for _ in 0..5 {
                sleep(POLL).await;
                assert_eq!(f.feed.collector().slot_ids(FIRST).await, (Some(new), None));
            }
        })
        .await
        .expect("the later add takes the address's slot behind the old task");
    }

    #[tokio::test]
    async fn a_block_a_mock_engine_stores_is_named_for_a_request() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("the mock worker's listener binds");
        let addr = listener.local_addr().expect("the mock worker's address");
        // A port handed out again keeps a finished engine's overrides.
        mock_worker::overrides::fresh_for_port(addr.port());
        let url = format!("grpc://{addr}");
        let tokens = [1, 2, 3, 4];
        let block_size = tokens.len() as u32;
        let mock = MockConfig {
            model_id: MODEL.to_owned(),
            realistic: true,
            engine: EngineParams {
                block_size,
                prefix_cache: true,
                ..EngineParams::default()
            },
            ..MockConfig::default()
        };
        // The row states no block size: the stream is the tables' one word of it.
        let row = WorkerFacts {
            engine_kind: mock.grpc_wire.as_str().to_owned(),
            ..facts(&url, WireModes::GRPC, true)
        };
        let (stop_mock, mock_stopped) = oneshot::channel();
        let mut tasks = JoinSet::new();
        // A second engine of the model, which is sent no prompt: it stores
        // no block.
        let idle_listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("the second mock worker's listener binds");
        let idle_addr = idle_listener
            .local_addr()
            .expect("the second mock worker's address");
        mock_worker::overrides::fresh_for_port(idle_addr.port());
        let idle_url = format!("grpc://{idle_addr}");
        let idle_row = WorkerFacts {
            engine_kind: row.engine_kind.clone(),
            ..facts(&idle_url, WireModes::GRPC, true)
        };
        let (stop_idle, idle_stopped) = oneshot::channel();
        tasks.spawn(grpc::serve_with_listener_until(
            Arc::new(mock.clone()),
            idle_listener,
            async {
                let _ = idle_stopped.await;
            },
        ));
        tasks.spawn(grpc::serve_with_listener_until(
            Arc::new(mock),
            listener,
            async {
                let _ = mock_stopped.await;
            },
        ));

        let controller = Controller::bind(valid())
            .await
            .expect("the controller binds");
        let store = controller.store();
        let objects = controller.workers.holder();
        // The tables the controller hands a caller: the ones its holder
        // makes lanes in and its feed writes.
        let tables = controller.kv_tables();
        let mut spec = PolicySpec::preset("cache_aware").expect("the cache-aware preset");
        spec.generation = 1;
        let applied = AppliedSpec::validate(&spec).expect("the preset validates");
        store.apply(applied).expect("the first generation");
        let (stop, stopped) = oneshot::channel();
        let serve = Box::pin(controller.serve(async {
            let _ = stopped.await;
        }));
        let case = async {
            let ready = |facts: WorkerFacts| {
                let written = objects.upsert(&store, facts, Registrant::Control);
                let id = written.expect("the store took the registration").id();
                let revision = objects.read_row(id).expect("the row").revision;
                objects.connect_row(&store, id, revision);
                id
            };
            let (id, idle) = (ready(row), ready(idle_row));

            let dialed = |url: &str| {
                let worker = objects.registry().get_by_url(url);
                worker.is_some_and(|w| w.engine_connection_if_initialized().is_some())
            };
            timeout(WAIT, async {
                while !(dialed(&url) && dialed(&idle_url)) {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("the feed dials through each worker object's connector");

            let hashes = [compute_content_hash(&tokens).0];
            // The workers the model's index holds a leading block of the
            // request for, each with its count of them.
            let holders = || tables.overlaps(MODEL, &hashes);
            assert!(holders().is_empty());
            let client = SchedulerClient::connect(&url)
                .await
                .expect("the request connects");
            let mut generated = client
                .generate(GenerateRequest {
                    request_id: "cache-a-block".to_owned(),
                    tokenized: Some(TokenizedInput {
                        input_ids: tokens.to_vec(),
                        ..TokenizedInput::default()
                    }),
                    sampling_params: Some(SamplingParams {
                        max_new_tokens: Some(1),
                        ..SamplingParams::default()
                    }),
                    ..GenerateRequest::default()
                })
                .await
                .expect("the mock worker takes the request");
            while let Some(frame) = generated.next().await {
                frame.expect("the mock worker answers");
            }
            generated.mark_completed();
            loop {
                let named = holders();
                if !named.is_empty() {
                    assert_eq!(named, [(id, 1)]);
                    break;
                }
                sleep(POLL).await;
            }
            // The tables learned the model's size from the engine's stored block.
            assert_eq!(tables.block_size(MODEL), Some(block_size));
            // A read through the controller's handle sees the lane its
            // holder made and the block its feed wrote there.
            assert_eq!(tables.indexed_blocks(id, 0), 1);
            assert!(tables.cursor(id, 0).is_some());
            // The controller's engine reads the index. The engine that
            // stored the block has a request in flight and the other none,
            // so load alone names the other: a prompt nobody stored goes
            // there. The request whose block was stored is named the engine
            // that stored it, whatever its seed. No prompt went through the
            // controller, so its record of sent prefixes names neither.
            assert_eq!(tables.indexed_blocks(idle, 0), 0);
            let stored_by = objects.registry().get_by_url(&url);
            stored_by.expect("the worker's object").increment_load();
            let named = |hashes: &[u64], seed: u64| {
                let mut frame = bed::frame_for(MODEL, 1, seed);
                let facts = frame.facts.as_mut().expect("the frame's facts");
                facts.block_hashes = hashes.to_vec();
                facts.prompt_tokens = block_size;
                bed::lent_pick(&store, &objects, frame)
            };
            for seed in 1..=16 {
                let unheard = [!hashes[0]];
                assert_eq!(named(&unheard, seed), Some(idle), "seed {seed}");
                assert_eq!(named(&hashes, seed), Some(id), "seed {seed}");
            }
            stop.send(()).expect("the controller is still serving");
        };
        let (result, ()) = timeout(Duration::from_secs(15), async { tokio::join!(serve, case) })
            .await
            .expect("the feed names the stored block and the controller stops");
        result.expect("the controller stops cleanly");
        stop_mock
            .send(())
            .expect("the mock worker is still serving");
        stop_idle
            .send(())
            .expect("the second mock worker is still serving");
        for _ in 0..2 {
            timeout(WAIT, tasks.join_next())
                .await
                .expect("a mock worker stops")
                .expect("a mock worker's task")
                .expect("a mock worker stops cleanly");
        }
    }

    /// The serve hands its feed the sink of the load records its streams
    /// carry: a record on a worker's event stream reaches the load monitor
    /// of the replica that leads, which marks the worker as one whose
    /// stream pushes its load.
    #[tokio::test]
    async fn a_load_record_on_an_event_stream_reaches_the_leaders_monitor() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("the mock worker's listener binds");
        let addr = listener.local_addr().expect("the mock worker's address");
        // A port handed out again keeps a finished engine's overrides.
        mock_worker::overrides::fresh_for_port(addr.port());
        let url = format!("grpc://{addr}");
        // An engine that keeps a prefix cache serves the event stream, and
        // its load records ride that stream from the subscription on.
        let mock = MockConfig {
            model_id: MODEL.to_owned(),
            realistic: true,
            engine: EngineParams {
                prefix_cache: true,
                ..EngineParams::default()
            },
            ..MockConfig::default()
        };
        let row = WorkerFacts {
            engine_kind: mock.grpc_wire.as_str().to_owned(),
            ..facts(&url, WireModes::GRPC, true)
        };
        let (stop_mock, mock_stopped) = oneshot::channel();
        let mut tasks = JoinSet::new();
        tasks.spawn(grpc::serve_with_listener_until(
            Arc::new(mock),
            listener,
            async {
                let _ = mock_stopped.await;
            },
        ));

        let controller = Controller::bind(valid())
            .await
            .expect("the controller binds");
        let (store, objects) = (controller.store(), controller.workers.holder());
        let readiness = controller.readiness();
        let (stop, stopped) = oneshot::channel();
        let serve = Box::pin(controller.serve(async {
            let _ = stopped.await;
        }));
        let case = async {
            // The worker is laid behind the take: a quiet stream's first
            // records come inside its first seconds, and a standby drops
            // them.
            timeout(WAIT, async {
                while readiness.state() != State::Leader {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("the replica takes the lead");
            let written = objects.upsert(&store, row, Registrant::Control);
            let id = written.expect("the store took the registration").id();
            let revision = objects.read_row(id).expect("the row").revision;
            objects.connect_row(&store, id, revision);

            // The monitor marks a worker at the first record it takes, and
            // a poll marks none.
            let pushes = || {
                let worker = objects.registry().get_by_url(&url);
                let state = worker.and_then(|worker| worker.runtime_state());
                state.is_some_and(|state| state.pushes_load_records())
            };
            timeout(WAIT, async {
                while !pushes() {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("a record on the stream reaches the leader's monitor");
            stop.send(()).expect("the controller is still serving");
        };
        let (result, ()) = timeout(Duration::from_secs(15), async { tokio::join!(serve, case) })
            .await
            .expect("the record reaches the monitor and the controller stops");
        result.expect("the controller stops cleanly");
        stop_mock
            .send(())
            .expect("the mock worker is still serving");
        timeout(WAIT, tasks.join_next())
            .await
            .expect("the mock worker stops")
            .expect("the mock worker's task")
            .expect("the mock worker stops cleanly");
    }
}
