use super::*;
use crate::{service::controller::Config, store::Registrant, worker_host::DISCOVERY};

fn applier((store, log): &Replica) -> Follower {
    let objects = WorkerObjects::new(Arc::clone(store)).holder();
    Follower::new(Arc::clone(store), Arc::clone(log), objects)
}

fn pair() -> (Replica, Follower, Replica) {
    let leader = replica();
    leader.0.set_term(1);
    let standby = replica();
    let follower = applier(&standby);
    (leader, follower, standby)
}

fn told(log: &Log) -> Vec<(Position, String)> {
    entries(log, start(log))
        .into_iter()
        .map(|entry| {
            let what = match entry.event {
                Event::Member { epoch, change, .. } => format!("{epoch} {change:?}"),
                Event::Status {
                    epoch,
                    id,
                    from,
                    to,
                    models,
                    ..
                } => format!("{epoch} {id:?} {from:?} to {to:?} serving {models:?}"),
                Event::Term => "term".to_owned(),
                Event::Generation { generation } => format!("generation {generation}"),
                Event::RateLimits { generation, limit } => format!("limit {limit} of {generation}"),
            };
            (entry.at, what)
        })
        .collect()
}

fn first(leader: &MemoryStore) {
    let revision = |id| leader.row(id).expect("the row").revision;
    let a = leader.upsert(facts("http://a:8000", 1)).id();
    leader.upsert(facts("http://b:8000", 1));
    leader.set_status(a, WorkerStatus::Ready, revision(a));
    let mut labelled = facts("http://a:8000", 1);
    labelled.labels.insert("tier".to_owned(), "gold".to_owned());
    leader.upsert(labelled);
    let wide = WorkerFacts {
        dp_size: 2,
        ..facts("http://b:8000", 1)
    };
    leader.upsert(wide);
}

fn rest(leader: &MemoryStore) {
    leader.upsert(facts("http://a:8000", 2));
    let b = leader.by_key("http://b:8000").expect("the row");
    leader.remove(b.id, b.revision);
    leader.set_term(2);
    leader.upsert(facts("http://c:8000", 1));
}

#[test]
fn a_standby_fed_the_leaders_log_holds_its_tables_and_its_log() {
    let ((leader, led), follower, (_, followed)) = pair();
    assert_eq!(follower.place(), Position::default());
    assert_eq!(start(&followed), followed.head());
    let at = Instant::now();
    first(&leader);
    follow(&follower, &led, at);
    assert_eq!(
        format!("{:?}", held_by(&follower)),
        format!("{:?}", held(&leader))
    );
    rest(&leader);
    follow(&follower, &led, at);
    assert_eq!(start(&followed), start(&led));
    assert_eq!(
        format!("{:?}", held_by(&follower)),
        format!("{:?}", held(&leader))
    );
    assert_eq!(told(&followed), told(&led));
    assert_eq!(follower.place(), led.head());
    assert!(told(&led).len() > 8, "{:?}", told(&led));
}

fn each_row_has_its_object(follower: &Follower, store: &MemoryStore) {
    let (_, rows) = store.all_rows();
    assert!(!rows.is_empty());
    let plain = |row: &WorkerRow| (row.id, row.facts.clone(), row.status, row.revision);
    for row in &rows {
        let object = follower.objects.object(row.id);
        let object = object.expect("the row's object");
        let stated = follower.objects.row_of(&object);
        assert_eq!(stated.as_ref().map(plain), Some(plain(row)));
    }
    assert_eq!(follower.objects.len(), rows.len(), "an object a row");
}

#[test]
fn a_standby_fed_the_leaders_log_holds_each_rows_object() {
    let ((leader, led), follower, _) = pair();
    let at = Instant::now();
    first(&leader);
    follow(&follower, &led, at);
    each_row_has_its_object(&follower, &leader);
    rest(&leader);
    follow(&follower, &led, at);
    each_row_has_its_object(&follower, &leader);
}

#[test]
fn a_standby_restored_from_the_snapshot_holds_each_rows_object() {
    let ((leader, _), follower, _) = pair();
    first(&leader);
    assert_eq!(
        follower.restore(leader.checkpoint(), None, Default::default()),
        Ok(true)
    );
    each_row_has_its_object(&follower, &leader);
}

fn pair_classes(objects: &Objects<Members>, mode: Pairing) -> [Vec<u32>; 2] {
    let generation = objects.registry().model_generation("m");
    let generation = generation.expect("the model's generation");
    let classes = objects.pair_classes(&generation, mode);
    [classes.prefills().to_vec(), classes.decodes().to_vec()]
}

#[test]
fn a_standby_derives_its_leaders_pair_classes_of_the_rows_it_followed() {
    let ((leader, led), follower, _) = pair();
    let side = |key: &str, role: Role, protocol: &str| WorkerFacts {
        role,
        labels: [("pairing_protocol".to_owned(), protocol.to_owned())].into(),
        ..facts(key, 1)
    };
    leader.upsert(side("http://pa:8000", Role::Prefill, "blue"));
    leader.upsert(side("http://pb:8000", Role::Prefill, "green"));
    leader.upsert(side("http://da:8000", Role::Decode, "green"));
    follow(&follower, &led, Instant::now());
    let leading = WorkerObjects::new(Arc::clone(&leader)).holder();
    lay_standing(&leading, &leader);
    for mode in [Pairing::Lenient, Pairing::Strict] {
        let behind = pair_classes(&follower.objects, mode);
        assert_eq!(behind, pair_classes(&leading, mode), "{mode:?}");
    }
    let generation = follower.objects.registry().model_generation("m");
    let generation = generation.expect("the model's generation");
    let lenient = follower.objects.pair_classes(&generation, Pairing::Lenient);
    assert_eq!([lenient.pairs(0, 0), lenient.pairs(1, 0)], [false, true]);
}

#[test]
fn a_standby_started_with_the_worker_key_builds_its_leaders_found_row_with_it() {
    const KEY: &str = "found-key";
    const FOUND: &str = "grpc://found:8000";
    const CALLED: &str = "grpc://called:8000";
    let (leader, led) = replica();
    leader.set_term(1);
    let leading = WorkerObjects::new(Arc::clone(&leader)).holder();
    let maker = Registrant::provider(DISCOVERY, FOUND).expect("a whole maker");
    let found = leading.upsert(leader.as_ref(), facts(FOUND, 1), maker);
    let called = leading.upsert(leader.as_ref(), facts(CALLED, 1), Registrant::Control);
    assert!(
        found.is_some() && called.is_some(),
        "the leader's two writes"
    );

    for started_with in [Some(KEY), None] {
        let (store, log) = replica();
        let found = FoundDial {
            credential: started_with.map(str::to_owned),
            ..FoundDial::default()
        };
        let overload = Config::DEFAULT_WORKER_OVERLOAD;
        let objects = WorkerObjects::stating(Arc::clone(&store), overload, found).holder();
        let follower = Follower::new(Arc::clone(&store), log, Arc::clone(&objects));
        follow(&follower, &led, Instant::now());
        let key_at = |url: &str| {
            let object = objects.registry().get_by_url(url).expect("an object");
            object.api_key().cloned()
        };
        assert_eq!(key_at(FOUND).as_deref(), started_with);
        assert_eq!(key_at(CALLED), None);
    }
}

#[test]
fn a_replica_that_takes_the_lead_decides_over_its_last_applied_event() {
    let ((leader, led), follower, (standby, _)) = pair();
    let id = leader.upsert(facts("http://a:8000", 1)).id();
    leader.set_status(id, WorkerStatus::Ready, 1);
    follow(&follower, &led, Instant::now());
    standby.set_term(2);
    let applied = standby.apply(preset("round_robin", 1));
    applied.expect("above the unbound start");
    let named = lent_pick(&standby, &follower.objects, frame_for("m", 1, 1));
    assert_eq!(named, Some(id));
}

fn staged(parts: &[proto::ReplicationBatch], at: Instant) -> StoreCheckpoint {
    let mut staged = Staged::default();
    let mut cut = None;
    for part in parts {
        assert!(cut.is_none(), "a part after the last");
        cut = staged.take(part, at).expect("the snapshot's next part");
    }
    cut.expect("the last part").0
}

fn told_load(id: WorkerId) -> proto::ReplicationEvent {
    proto::ReplicationEvent {
        event: Some(Sent::Load(proto::LoadSample {
            worker_id: id.0,
            load: Some(proto::LoadRow {
                running: 3,
                ..proto::LoadRow::default()
            }),
            ..proto::LoadSample::default()
        })),
    }
}

#[test]
fn a_load_row_an_older_leader_tells_takes_its_place_and_writes_nothing() {
    let ((leader, led), follower, (standby, followed)) = pair();
    let at = Instant::now();
    let a = leader.upsert(facts("http://a:8000", 1)).id();
    leader.upsert(facts("http://b:8000", 1));
    let sent = entries(&led, start(&led));
    let [term, first, second] = &sent[..] else {
        panic!("the term's start and two registrations, not {sent:?}");
    };
    let event = |entry: &Entry| worker_wire::replication(entry);
    let older = proto::ReplicationBatch {
        first_seq: term.at.seq,
        term: term.at.term,
        events: vec![event(term), event(first), told_load(a), event(second)],
        resync_required: false,
        snapshot: None,
        head_seq: term.at.seq + 3,
        acquired_at_micros: 0,
        acquired_by: String::new(),
        acquired_term: 0,
    };
    assert_eq!(follower.apply(&older, at), Ok(()));
    assert_eq!(standby.members().len(), 2);
    let last = Position {
        seq: term.at.seq + 3,
        term: term.at.term,
    };
    assert_eq!(follower.place(), last);
    let kinds: Vec<String> = told(&followed).into_iter().map(|(_, what)| what).collect();
    assert_eq!(kinds[2], "term", "{kinds:?}");
    assert_eq!(kinds.len(), 4, "{kinds:?}");
}

#[test]
fn a_restores_load_part_is_read_past() {
    let (leader, _follower, (standby, _followed)) = pair();
    let at = Instant::now();
    let a = leader.0.upsert(facts("http://a:8000", 1)).id();
    let mut parts = snapshot(&leader, at);
    let last = parts.last_mut().and_then(|batch| batch.snapshot.as_mut());
    let last = last.expect("the snapshot's one part");
    let mut unread = told_load(a);
    if let Some(Sent::Load(load)) = &mut unread.event {
        load.dp_rank = 65_536;
        last.loads.push(*load);
    }
    assert_eq!(last.loads.len(), 1);
    let cut = staged(&parts, at);
    assert_eq!(cut.rows.len(), 1);
    assert!(standby.restore_from(cut));
    assert_eq!(standby.all_rows().1.len(), 1);
}

#[test]
fn a_standby_restored_from_the_snapshot_continues_from_its_place() {
    let (leader, follower, (standby, _followed)) = pair();
    let at = Instant::now();
    first(&leader.0);
    standby.upsert(facts("http://stale:8000", 1));
    let first = snapshot(&leader, at);
    assert_eq!(
        follower.restore(staged(&first, at), None, Default::default()),
        Ok(true)
    );
    assert_eq!(follower.place(), leader.1.head());
    assert_eq!(held_by(&follower), held(&leader.0));
    rest(&leader.0);
    follow(&follower, &leader.1, at);
    assert_eq!(held_by(&follower), held(&leader.0));
    let place = follower.place();
    assert_eq!(
        follower.restore(staged(&first, at), None, Default::default()),
        Ok(false)
    );
    assert_eq!(follower.place(), place);
    assert_eq!(held_by(&follower), held(&leader.0));
}

#[test]
fn a_batch_that_is_not_its_snapshots_next_part_is_refused_by_its_path() {
    let (leader, ..) = pair();
    let at = Instant::now();
    first(&leader.0);
    a_page_and_one(&leader.0);
    let parts = snapshot(&leader, at);
    assert_eq!(parts.len(), 2, "two parts of rows");
    let events = batch(&entries(&leader.1, start(&leader.1)).remove(0));
    let next = parts[1].clone();
    let part = next.snapshot.clone().expect("a part");
    let refused = |batch: proto::ReplicationBatch| {
        let mut staged = Staged::default();
        assert!(matches!(staged.take(&parts[0], at), Ok(None)));
        let refused = staged.take(&batch, at).expect_err("not the next part");
        (refused.path, refused.why)
    };
    let none = (
        "batch.snapshot",
        "no part of the snapshot the leader announced",
    );
    assert_eq!(refused(events.clone()), none);
    assert_eq!(refused(proto::ReplicationBatch::default()), none);
    let carried = proto::ReplicationBatch {
        events: events.events,
        ..next.clone()
    };
    let why = "events in a part of a snapshot";
    assert_eq!(refused(carried), ("batch.events", why));
    let why = "a part out of its snapshot's order";
    assert_eq!(refused(parts[0].clone()), ("batch.snapshot.part", why));
    // A part out of its order that states a generation is refused for its order: its
    // number is read as a first part's or a later one's only behind that test.
    let ahead = proto::ReplicationBatch {
        snapshot: Some(proto::ReplicationSnapshot {
            part: part.part + 1,
            generation: Some(Box::default()),
            ..part.clone()
        }),
        ..next.clone()
    };
    assert_eq!(refused(ahead), ("batch.snapshot.part", why));
    let elsewhere = [
        proto::ReplicationBatch {
            first_seq: next.first_seq + 1,
            ..next.clone()
        },
        proto::ReplicationBatch {
            term: next.term + 1,
            ..next.clone()
        },
        proto::ReplicationBatch {
            snapshot: Some(proto::ReplicationSnapshot {
                membership_epoch: part.membership_epoch + 1,
                ..part
            }),
            ..next.clone()
        },
    ];
    let why = "a part at another place than its snapshot's";
    for batch in elsewhere {
        assert_eq!(refused(batch), ("batch.first_seq", why));
    }
    let nowhere = proto::ReplicationBatch {
        first_seq: 0,
        ..parts[0].clone()
    };
    let refused = Staged::default().take(&nowhere, at).expect_err("no place");
    assert_eq!(
        (refused.path, refused.why),
        ("batch.first_seq", "a snapshot at no place")
    );
}

#[test]
fn a_part_the_leader_did_not_announce_is_refused_by_its_path() {
    let (leader, follower, _) = pair();
    let at = Instant::now();
    first(&leader.0);
    let parts = snapshot(&leader, at);
    let (place, before) = (follower.place(), held_by(&follower));
    let why = "a part of a snapshot the leader did not announce";
    for part in &parts {
        let Err(Halt::Unread(refused)) = follower.apply(part, at) else {
            panic!("a part with no word before it was applied");
        };
        assert_eq!((refused.path, refused.why), ("batch.snapshot", why));
    }
    assert_eq!((follower.place(), held_by(&follower)), (place, before));
}

#[test]
fn a_standby_that_asks_names_its_heads_number_past_zero_under_no_term() {
    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let follower = applier(&(store, log));
    assert_eq!(follower.place(), Position::default());
    assert_eq!(follower.asking(), Position { seq: 1, term: 0 });
    let leader = led();
    follow(&follower, &leader.1, Instant::now());
    let head = follower.place();
    assert!(head.seq > 1 && head.term == 1, "{head:?}");
    assert_eq!(follower.asking(), Position { term: 0, ..head });
}

#[test]
fn an_event_that_does_not_land_halts_the_batch_where_it_stands() {
    let ((leader, led), follower, (standby, _followed)) = pair();
    let at = Instant::now();
    let a = leader.upsert(facts("http://a:8000", 1)).id();
    let revision = leader.row(a).expect("the row").revision;
    leader.set_status(a, WorkerStatus::Ready, revision);
    let sent = entries(&led, start(&led));
    let [term, registered, readied] = &sent[..] else {
        panic!("the term's start, a registration and a status change, not {sent:?}");
    };
    let lost = Err(Halt::Lost(registered.at));
    assert_eq!(follower.apply(&batch(registered), at), lost);
    assert_eq!(follower.place(), Position::default());
    assert_eq!(follower.apply(&batch(term), at), Ok(()));
    let replay = Err(Halt::Lost(term.at));
    assert_eq!(follower.apply(&batch(term), at), replay);
    let stray = proto::ReplicationBatch {
        first_seq: registered.at.seq,
        ..batch(readied)
    };
    assert_eq!(follower.apply(&stray, at), lost);
    for event in [
        None,
        Some(Sent::Health(proto::HealthRow::default())),
        Some(Sent::RateLimits(proto::RateLimitCopy::default())),
    ] {
        let unread = proto::ReplicationBatch {
            events: vec![proto::ReplicationEvent { event }],
            ..batch(registered)
        };
        assert!(matches!(
            follower.apply(&unread, at),
            Err(Halt::Unread(refused)) if refused.path == "batch.events"
        ));
    }
    let mut unknown = batch(registered);
    if let Some(Sent::Membership(member)) = &mut unknown.events[0].event {
        if let Some(proto::worker_event::Event::Registered(row)) = &mut member.event {
            row.status = 99;
        }
    }
    assert!(matches!(
        follower.apply(&unknown, at),
        Err(Halt::Unread(refused)) if refused.path == "row.status"
    ));
    assert_eq!((follower.place(), standby.epoch()), (term.at, 0));
    let twice = proto::ReplicationBatch {
        events: vec![worker_wire::replication(registered); 2],
        ..batch(registered)
    };
    assert_eq!(follower.apply(&twice, at), Err(Halt::Lost(readied.at)));
    assert_eq!((follower.place(), standby.epoch()), (registered.at, 1));
}

#[test]
#[ignore = "a measurement: run by name"]
fn the_standbys_numbers() {
    use io::Write as _;
    let mut out = io::stdout();
    for workers in [512u32, 4_096] {
        let (leader, follower, _standby) = pair();
        let at = Instant::now();
        let ids: Vec<_> = (0..workers)
            .map(|n| leader.0.upsert(facts(&format!("http://w{n}:8000"), 1)).id())
            .collect();
        let parts = snapshot(&leader, at);
        let mut micros: Vec<u128> = (0..21)
            .map(|_| {
                let began = Instant::now();
                assert_eq!(
                    follower.restore(staged(&parts, at), None, Default::default()),
                    Ok(true),
                    "a restore"
                );
                began.elapsed().as_micros()
            })
            .collect();
        micros.sort_unstable();
        let bytes: usize = parts.iter().map(prost::Message::encoded_len).sum();
        writeln!(
            out,
            "RESTORE workers={workers} parts={} bytes={bytes} median_us={}",
            parts.len(),
            micros[10]
        )
        .expect("stdout");
        if workers != 512 {
            continue;
        }
        let place = follower.place();
        let id = ids[0];
        for turn in 1..=3_000 {
            let status = if turn % 2 == 1 {
                WorkerStatus::Ready
            } else {
                WorkerStatus::NotReady
            };
            let row = leader.0.row(id).expect("the row");
            leader.0.set_status(id, status, row.revision);
        }
        let sent = entries(&leader.1, place);
        assert_eq!(sent.len(), 3_000, "each write is one event");
        let batches: Vec<_> = sent
            .chunks(256)
            .map(|chunk| proto::ReplicationBatch {
                first_seq: chunk[0].at.seq,
                term: chunk[0].at.term,
                events: chunk.iter().map(worker_wire::replication).collect(),
                resync_required: false,
                snapshot: None,
                head_seq: 0,
                acquired_at_micros: 0,
                acquired_by: String::new(),
                acquired_term: 0,
            })
            .collect();
        let began = Instant::now();
        for batch in &batches {
            follower.apply(batch, at).expect("a batch that lands");
        }
        let nanos = began.elapsed().as_nanos();
        writeln!(
            out,
            "APPLY kind=status events={} ns_an_event={}",
            sent.len(),
            nanos / sent.len() as u128
        )
        .expect("stdout");
    }
}

fn through((store, log): &Replica, door: &Arc<Generations>) -> Follower {
    applier(&(Arc::clone(store), Arc::clone(log))).through(Arc::clone(door))
}

fn sent(documents: &Generations, entry: &Entry) -> proto::ReplicationBatch {
    let mut batch = batch(entry);
    if let Event::Generation { generation } = entry.event {
        batch.events[0].event = Some(Sent::Generation(documents.sent(generation)));
    }
    batch
}

#[test]
fn a_standby_applies_its_leaders_generations_through_its_own_door() {
    use crate::service::controller::{
        policy::generations::{
            tests::{LEAST_LOAD, RANDOM},
            Format,
        },
        wire::spec_document,
    };

    let (leader, _, standby) = pair();
    let (leading, following) = (door(&leader), door(&standby));
    let follower = through(&standby, &following);
    let at = Instant::now();
    let apply = |document: &str| leading.apply(document.into(), Format::Yaml);
    apply(RANDOM).expect("a valid document");
    leader.0.upsert(facts("http://a:8000", 1));
    apply(LEAST_LOAD).expect("a changed document");
    let led = entries(&leader.1, start(&leader.1));
    for entry in &led {
        let batch = sent(&leading, entry);
        assert_eq!(follower.apply(&batch, at), Ok(()), "{entry:?}");
    }
    assert_eq!(told(&standby.1), told(&leader.1), "one history");
    assert_eq!(held_by(&follower), held(&leader.0));
    assert_eq!(
        spec_document(following.document(0).expect("held")),
        spec_document(leading.document(0).expect("held"))
    );
    assert_eq!(following.apply_counts().applied, 1, "the one that stood");

    let other = replica();
    let bare = applier(&other);
    assert_eq!(bare.apply(&batch(&led[0]), at), Ok(()));
    assert_eq!(
        bare.apply(&sent(&leading, &led[1]), at),
        Err(Halt::Unread(UNAPPLIED))
    );
}

#[test]
fn a_snapshot_restores_its_leaders_standing_generation_or_nothing() {
    use crate::service::controller::{
        policy::generations::{tests::LEAST_LOAD, Format},
        wire::spec_document,
    };

    let (leader, _, standby) = pair();
    let (leading, following) = (door(&leader), door(&standby));
    let follower = through(&standby, &following);
    let at = Instant::now();
    first(&leader.0);
    a_page_and_one(&leader.0);
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let told = leading.standing_sent();
    let mut parts = snapshot(&leader, at);
    assert_eq!(parts.len(), 2, "two parts of rows");
    parts[0].snapshot.as_mut().expect("a part").generation = Some(Box::new(told.clone()));
    let stage = || {
        let mut staging = Staged::default();
        let mut whole = None;
        for part in &parts {
            whole = staging.take(part, at).expect("the snapshot's next part");
        }
        whole.expect("the last part")
    };
    let (cut, stated, _) = stage();
    assert_eq!(stated, Some(told.clone()));
    let mut unread = told;
    unread.document.as_mut().expect("a document").format = "toml".to_owned();
    let before = follower.place();
    let refused = follower.restore(cut, Some(&unread), Default::default());
    assert_eq!(
        refused.expect_err("no such form").path,
        "generation.document.format"
    );
    assert_eq!(follower.place(), before);
    assert_eq!(following.generation(), 0);
    assert_eq!(
        follower.restore(stage().0, stated.as_ref(), Default::default()),
        Ok(true)
    );
    assert_eq!(follower.place(), leader.1.head());
    assert_eq!(held_by(&follower), held(&leader.0));
    assert_eq!(
        spec_document(following.document(0).expect("held")),
        spec_document(leading.document(0).expect("held"))
    );
}

#[test]
fn a_snapshot_of_one_part_hands_on_the_generation_its_part_states() {
    use crate::service::controller::policy::generations::{tests::LEAST_LOAD, Format};

    let (leader, _, _) = pair();
    let leading = door(&leader);
    let at = Instant::now();
    first(&leader.0);
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let told = leading.standing_sent();
    let mut parts = snapshot(&leader, at);
    assert_eq!(parts.len(), 1, "one part of rows");
    parts[0].snapshot.as_mut().expect("a part").generation = Some(Box::new(told.clone()));
    let (_, stated, _) = Staged::default()
        .take(&parts[0], at)
        .expect("the snapshot's one part")
        .expect("the last part");
    assert_eq!(stated, Some(told));
}

#[test]
fn a_snapshot_that_states_no_generation_hands_on_none() {
    let (leader, _, _) = pair();
    let at = Instant::now();
    first(&leader.0);
    let parts = snapshot(&leader, at);
    assert_eq!(parts.len(), 1, "one part of rows");
    let (_, stated, _) = Staged::default()
        .take(&parts[0], at)
        .expect("the snapshot's one part")
        .expect("the last part");
    assert_eq!(stated, None);
}

fn stating(
    part: &proto::ReplicationBatch,
    stated: &proto::GenerationEvent,
) -> proto::ReplicationBatch {
    let mut part = part.clone();
    part.snapshot.as_mut().expect("a part").generation = Some(Box::new(stated.clone()));
    part
}

fn refused_behind(
    staged: &[proto::ReplicationBatch],
    last: &proto::ReplicationBatch,
    at: Instant,
) -> (&'static str, &'static str) {
    let mut staging = Staged::default();
    for part in staged {
        assert!(matches!(staging.take(part, at), Ok(None)));
    }
    let refused = staging
        .take(last, at)
        .expect_err("a generation past the first part");
    (refused.path, refused.why)
}

const PAST_THE_FIRST: (&str, &str) = (
    "batch.snapshot.generation",
    "a generation past its snapshot's first part",
);

#[test]
fn a_generation_stated_again_past_the_first_part_is_refused_by_its_path() {
    use crate::service::controller::policy::generations::{tests::LEAST_LOAD, Format};

    let (leader, _, _) = pair();
    let leading = door(&leader);
    let at = Instant::now();
    first(&leader.0);
    a_page_and_one(&leader.0);
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let told = leading.standing_sent();
    let mut later = told.clone();
    later.status.as_mut().expect("a status").generation += 1;
    later.document.as_mut().expect("a document").generation += 1;
    let parts = snapshot(&leader, at);
    assert_eq!(parts.len(), 2, "two parts of rows");
    let staged = [stating(&parts[0], &told)];
    for again in [&later, &told] {
        let second = stating(&parts[1], again);
        assert_eq!(refused_behind(&staged, &second, at), PAST_THE_FIRST);
    }
}

#[test]
fn a_generation_first_stated_past_the_first_part_is_refused_by_its_path() {
    use crate::service::controller::policy::generations::{tests::LEAST_LOAD, Format};

    let (leader, _, _) = pair();
    let leading = door(&leader);
    let at = Instant::now();
    first(&leader.0);
    a_page_and_one(&leader.0);
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let told = leading.standing_sent();
    let parts = snapshot(&leader, at);
    assert_eq!(parts.len(), 2, "two parts of rows");
    let second = stating(&parts[1], &told);
    assert_eq!(refused_behind(&parts[..1], &second, at), PAST_THE_FIRST);
    let mut between = parts[1].clone();
    between.snapshot.as_mut().expect("a part").last = false;
    let mut third = second;
    third.snapshot.as_mut().expect("a part").part = 2;
    let two = [parts[0].clone(), between];
    assert_eq!(refused_behind(&two, &third, at), PAST_THE_FIRST);
}

#[test]
fn a_restore_leaves_every_row_under_its_generations_overload_switch() {
    use smg_worker::{
        health::overload::OverloadThresholds, registry::WorkerRegistry,
        worker::WorkerStatus as ObjectStatus,
    };

    use crate::service::controller::policy::generations::{
        tests::{election, switched},
        Format,
    };

    let (a, b) = ("http://a:8000", "http://b:8000");
    let start = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let none = OverloadThresholds::default();
    let (leader, _, standby) = pair();
    let leading = door(&leader);
    let objects = Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(start);
    let objects = Arc::new(objects);
    let catalog = Arc::new(registry::StageRegistry::builtin());
    let (store, log) = (Arc::clone(&standby.0), Arc::clone(&standby.1));
    let elector = election();
    let fence = Some(elector.fence());
    let lag = Lag::new(Duration::ZERO).1;
    let following = Generations::stating(
        Arc::clone(&store),
        catalog,
        Arc::clone(&objects),
        fence,
        lag,
    );
    let follower = Follower::new(store, log, Arc::clone(&objects)).through(Arc::new(following));
    let object = |url: &str| objects.registry().get_by_url(url).expect("an object");
    let at = Instant::now();

    let row = leader.0.upsert(facts(a, 1)).id();
    let revision = leader.0.row(row).expect("the row").revision;
    leader.0.set_status(row, WorkerStatus::Ready, revision);
    let cut = staged(&snapshot(&leader, at), at);
    assert_eq!(follower.restore(cut, None, Default::default()), Ok(true));
    assert_eq!(object(a).metadata().overload, start);
    let id = objects.registry().get_id_by_url(a);
    object(a).increment_load();

    leading
        .apply(switched(Some(false), Some(false)).into(), Format::Yaml)
        .expect("every binding off");
    leader.0.upsert(facts(b, 1));
    let told = leading.standing_sent();
    let cut = staged(&snapshot(&leader, at), at);
    assert_eq!(
        follower.restore(cut, Some(&told), Default::default()),
        Ok(true)
    );
    assert_eq!(object(a).metadata().overload, none);
    assert_eq!(object(b).metadata().overload, none);
    assert_eq!(objects.registry().get_id_by_url(a), id, "the same id");
    let running = (object(a).status(), object(a).load());
    assert_eq!(running, (ObjectStatus::Ready, 1), "its running state");
}

#[test]
fn a_cold_start_standby_accepts_generation_zero_and_advances_on_a_later_push() {
    use crate::service::controller::{
        policy::generations::{tests::LEAST_LOAD, Format},
        wire::spec_document,
    };

    let (leader, _, standby) = pair();
    let (leading, following) = (door(&leader), door(&standby));
    let follower = through(&standby, &following);
    let at = Instant::now();
    first(&leader.0);
    let mut parts = snapshot(&leader, at);
    parts[0].snapshot.as_mut().expect("a part").generation =
        Some(Box::new(worker_wire::generation_told(0)));
    let (cut, stated, spending) = Staged::default()
        .take(&parts[0], at)
        .expect("part zero")
        .expect("last part");
    assert_eq!(stated, Some(worker_wire::generation_told(0)));
    assert_eq!(follower.restore(cut, stated.as_ref(), spending), Ok(true));
    assert_eq!(follower.place(), leader.1.head());
    assert_eq!(following.generation(), 0);
    assert!(!following.file_differs(true));

    let after = leader.1.head();
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    for entry in entries(&leader.1, after) {
        let batch = sent(&leading, &entry);
        assert_eq!(follower.apply(&batch, at), Ok(()));
    }
    assert_eq!(following.generation(), 1);
    assert_eq!(
        spec_document(following.document(0).expect("held")),
        spec_document(leading.document(0).expect("held"))
    );
}

#[test]
fn a_standby_refuses_a_snapshot_without_a_document_when_generations_differ() {
    use crate::service::controller::{
        policy::generations::{
            tests::{LEAST_LOAD, RANDOM},
            Format,
        },
        wire::spec_document,
    };

    let (leader, _, standby) = pair();
    let (leading, following) = (door(&leader), door(&standby));
    let follower = through(&standby, &following);
    let at = Instant::now();
    following
        .apply(RANDOM.into(), Format::Yaml)
        .expect("standby holds generation 1");
    first(&leader.0);
    let before = (follower.place(), held_by(&follower));

    for (stated, expected_path, expected_why) in [
        (
            worker_wire::generation_told(0),
            "generation.status.generation",
            "a generation that is not above the one this replica runs",
        ),
        (
            worker_wire::generation_told(2),
            "generation.document",
            "a generation above the one this replica runs without a document",
        ),
    ] {
        let cut = staged(&snapshot(&leader, at), at);
        let refused = follower
            .restore(cut, Some(&stated), Default::default())
            .expect_err("generation mismatch without document");
        assert_eq!((refused.path, refused.why), (expected_path, expected_why));
        assert_eq!((follower.place(), held_by(&follower)), before);
        assert_eq!(following.generation(), 1);
    }

    leading
        .apply(RANDOM.into(), Format::Yaml)
        .expect("leader gen 1");
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("leader gen 2");
    let cut = staged(&snapshot(&leader, at), at);
    let told = leading.sent(2);
    let published = standby.0.publications();
    assert_eq!(
        follower.restore(cut, Some(&told), Default::default()),
        Ok(true)
    );
    assert_eq!(
        standby.0.publications(),
        published + 1,
        "restoring a new policy publishes one world"
    );
    assert_eq!(following.generation(), 2);
    assert_eq!(
        spec_document(following.document(0).expect("held")),
        spec_document(leading.document(0).expect("held"))
    );
}

fn direct_apply_beats_restore(with_doc: bool) {
    use std::thread;

    use crate::service::controller::{
        decision_slots::tests::preset,
        policy::generations::{tests::LEAST_LOAD, Format},
        replication::election::tests::until,
    };

    let (leader, _, standby) = pair();
    let (leading, following) = (door(&leader), door(&standby));
    let objects = WorkerObjects::new(Arc::clone(&standby.0)).holder();
    let follower = Follower::new(
        Arc::clone(&standby.0),
        Arc::clone(&standby.1),
        Arc::clone(&objects),
    )
    .through(Arc::clone(&following));
    let at = Instant::now();

    leader.0.upsert(facts("http://old:8000", 1));
    follow(&follower, &leader.1, at);
    let place_before = follower.place();
    let rows_before = held_by(&follower);
    assert!(place_before.seq > 0 && place_before.term == 1);

    leader.0.upsert(facts("http://new:8000", 1));
    let cut = staged(&snapshot(&leader, at), at);
    assert!(cut.at.seq > place_before.seq);
    let told = if with_doc {
        leading
            .apply(LEAST_LOAD.into(), Format::Yaml)
            .expect("leader gen 1");
        leading.sent(1)
    } else {
        worker_wire::generation_told(0)
    };

    let result = thread::scope(|scope| {
        let held = standby.0.holding_lease_turn();
        let handle = scope.spawn(|| follower.restore(cut, Some(&told), Default::default()));
        until(
            "restore passed generation check and waits on store lease turns",
            || objects.leaving(),
        );
        standby
            .0
            .apply(preset("random", 1))
            .expect("direct store apply advances 0 -> 1");
        drop(held);
        handle.join().expect("restore thread")
    });

    let refused = result.expect_err("stale snapshot must be refused after direct apply");
    assert_eq!(
        (refused.path, refused.why),
        (
            "generation.status.generation",
            "a generation that is not above the one this replica runs"
        ),
        "with_doc={with_doc}"
    );
    assert_eq!(
        standby.0.snapshot().spec().generation(),
        1,
        "with_doc={with_doc}"
    );
    assert_eq!(
        follower.place(),
        place_before,
        "journal must not restart when direct apply beat restore (with_doc={with_doc})"
    );
    assert_eq!(
        held_by(&follower),
        rows_before,
        "rows must not change when direct apply beat restore (with_doc={with_doc})"
    );
}

#[test]
fn a_concurrent_direct_store_apply_rejects_a_validated_generation_zero_snapshot() {
    direct_apply_beats_restore(false);
}

#[test]
fn a_concurrent_direct_store_apply_rejects_a_pending_snapshot_document_before_journal_restart() {
    direct_apply_beats_restore(true);
}

#[test]
fn delta_base_mismatch_logs_installed_and_claimed_seqs_without_version_skew_message() {
    let ended = Ended::delta_base(12, 9, true);
    assert_eq!(ended.next, Next::Wait);
    assert!(ended.applied);
    let why = ended.why.expect("reason for delta base mismatch");
    assert!(why.contains("base_seq 9"), "missing claimed seq: {why}");
    assert!(why.contains("seq 12"), "missing installed seq: {why}");
    assert!(
        !why.contains("this build does not follow that leader"),
        "base_seq drift must not log version-skew wording: {why}"
    );

    let no_base = Ended::delta_base(0, 9, false);
    assert_eq!(no_base.next, Next::Wait);
    assert!(!no_base.applied);
    let no_base_why = no_base.why.expect("reason when no live base is installed");
    assert!(
        no_base_why.contains("base_seq 9"),
        "missing claimed seq: {no_base_why}"
    );
    assert!(
        no_base_why.contains("no usable live delta base"),
        "installed == 0 must render missing live delta base: {no_base_why}"
    );
    assert!(
        !no_base_why.contains("seq 0"),
        "installed == 0 must not print sentinel seq 0: {no_base_why}"
    );
    assert!(
        !no_base_why.contains("this build does not follow that leader"),
        "base_seq drift must not log version-skew wording: {no_base_why}"
    );
}
