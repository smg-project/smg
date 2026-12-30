use super::{
    standby_unread::{debug_lines, faulted},
    *,
};

pub(super) fn bed_under(document: &[u8], fence: Arc<Fence>) -> Bed {
    bed_of(document, AppliedSpec::validate_digested, Some(fence))
}

#[tokio::test(start_paused = true)]
async fn the_watch_of_a_replica_that_follows_looks_and_applies_nothing() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    follow(&bed, &[RANDOM, &bound_to(1)]);
    let looks = Arc::new(AtomicUsize::new(0));
    let counted = {
        let looks = Arc::clone(&looks);
        move |path: &Path| {
            let n = looks.fetch_add(1, Ordering::SeqCst) + 1;
            assert!(n <= 20, "the loop looks without end");
            look(path)
        }
    };
    let (stop, stopped) = watch::channel(false);
    let mut watching = JoinSet::new();
    watching.spawn(file.run_looking(stopped, counted));

    // Between two polls, so the take and a look never share an instant.
    replace(&bed.path, RANDOM.as_bytes());
    sleep(9 * POLL / 2).await;
    // Four polls need five path lookups because confirming the edit takes a second lookup.
    assert_eq!(looks.load(Ordering::SeqCst), 5, "it looks while it follows");
    assert_eq!(bed.generation(), 2, "and applies nothing");
    assert_eq!(bed.rejected(), 0);

    elector.tick(Instant::now()).expect("a take");
    sleep(2 * POLL).await;
    assert_eq!(looks.load(Ordering::SeqCst), 8);
    assert_eq!(bed.generation(), 3, "applied as a leader's file is");
    assert_eq!(bed.answered().2, RANDOM.as_bytes());

    assert!(elector.release().expect("a release"), "it held the lease");
    follow(&bed, &[RANDOM, &bound_to(1), &bound_to(2), &bound_to(3)]);
    replace(&bed.path, LEAST_LOAD.as_bytes());
    sleep(5 * POLL).await;
    assert_eq!(
        looks.load(Ordering::SeqCst),
        14,
        "it looks on once it follows"
    );
    assert_eq!(bed.generation(), 4, "and applies nothing");

    stop.send_replace(true);
    ended(&mut watching).await.expect("the loop's last join");
}

pub(super) fn follow(bed: &Bed, documents: &[&str]) {
    follow_at(&bed.generations, documents);
}

fn follow_at(door: &Generations, documents: &[&str]) {
    let leader = bed(b"");
    for document in documents {
        let applied = leader
            .generations
            .apply(document.as_bytes().to_vec(), Format::Yaml);
        applied.expect("a document that runs");
    }
    let told = leader.generations.standing_sent();
    let following = door.following(&told);
    following
        .and_then(|following| following.land(None))
        .expect("above no generation");
}

#[test]
fn a_start_under_a_shared_lease_passes_its_file_and_the_first_take_applies_it() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    assert_eq!(bed.generation(), 0, "passed, not applied");
    assert_eq!(file.poll(), Look::Same, "no take, and the file never moved");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1);
    assert_eq!(file.poll(), Look::Same, "the file's document stands");

    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[RANDOM]);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the leader's, and none of the start's");
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
    bed.generations.at_take();
    assert_eq!(file.poll(), Look::Same);
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));

    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same, "an older document of its leader's");
    assert_eq!((bed.generation(), bed.answered().2), (2, RANDOM.into()));
    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Unchanged(2)));

    let mut elector = election();
    let unrun = LEAST_LOAD.replace("healthy", "no-such-stage");
    let unrun = bed_under(unrun.as_bytes(), elector.fence());
    let refused = SpecFile::start(unrun.path.clone(), Arc::clone(&unrun.generations));
    assert!(refused.is_err(), "a stage this build lacks");
    elector.tick(Instant::now()).expect("a take");
    unrun.generations.at_take();
    assert_eq!(unrun.generation(), 0);
}

#[test]
fn a_file_gone_bad_since_the_start_leaves_the_starts_document() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    replace(&bed.path, b"{ profiles");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 0);
    let read = settle(&mut file);
    assert!(read.is_err(), "the bad file is refused");
    assert_eq!(bed.generation(), 1, "the start's document stands");
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
    assert_eq!(bed.rejected(), 1, "the bad file is one rejected state");
    assert_eq!(file.poll(), Look::Same, "told once");
}

#[test]
fn a_starts_document_refused_at_its_take_is_landed_by_the_next_look() {
    thread_local! {
        static PASSES: Cell<u32> = const { Cell::new(0) };
    }
    fn faulting_once(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        let passed = PASSES.with(|passes| passes.replace(passes.get() + 1));
        assert_ne!(passed, 1, "a fault of the validator");
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join("policy.yaml");
    fs::write(&path, LEAST_LOAD).expect("the file");
    let store = Arc::new(MemoryStore::new());
    let catalog = Arc::new(StageRegistry::builtin());
    let mut elector = election();
    let fence = Some(elector.fence());
    let door = Generations::validating(Arc::clone(&store), catalog, faulting_once, fence);
    let door = Arc::new(door);
    let unbound = || store.snapshot().spec().digest().is_none();
    let mut file = SpecFile::start(path, Arc::clone(&door)).expect("a file that runs");
    assert!(unbound(), "the start's document waits");
    let stepped = Arc::clone(&door);
    elector.at_take(move || stepped.at_take());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(door.generation(), 0, "refused at the take");
    assert_eq!(door.apply_counts().rejected, 1);
    assert!(unbound(), "the unbound start stands");
    assert!(door.bound(), "the door keeps its source");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(1)));
    assert!(!unbound(), "the unbound start went at the publication");
}

#[test]
fn a_look_that_resumes_behind_a_lost_lead_shows_the_file_and_applies_nothing() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the start's document, at the take");
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    assert!(elector.release().expect("a release"), "it held the lease");
    follow(&bed, &[RANDOM, &bound_to(2)]);
    assert_eq!(bed.generation(), 2);
    assert_eq!(file.poll(), Look::Shown);
    assert_eq!(file.poll(), Look::Same, "shown once");
    assert_eq!(bed.generation(), 2);
    assert_eq!(bed.answered().2, bound_to(2).as_bytes());
    assert_eq!(bed.rejected(), 0);
    elector.tick(Instant::now()).expect("a take");
    assert!(bed.generations.source_writes(), "it leads again");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(bed.answered().2, bound_to(1).as_bytes());

    let deadline = Duration::from_secs(1);
    let mut elector = election_under(deadline);
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    let late = Instant::now()
        .checked_sub(2 * deadline)
        .expect("a host that is up for two seconds");
    elector.tick(late).expect("a take");
    assert!(!bed.generations.source_writes(), "past its deadline");
    assert_eq!(bed.generation(), 0, "no term showed at the take's step");
    assert!(bed.generations.bound(), "the door keeps its source");
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    assert_eq!(file.poll(), Look::Shown);
    assert_eq!(bed.generation(), 0, "nothing is applied");
    let read = (0..8).find_map(|_| {
        let renewed = elector.tick(Instant::now());
        assert!(
            matches!(renewed, Ok(TickOutcome::Renewed { .. })),
            "a renewal"
        );
        assert!(matches!(file.poll(), Look::Settling | Look::Same));
        Some(file.poll()).filter(|look| matches!(look, Look::Read(_)))
    });
    assert_eq!(read, Some(Look::Read(Ok(ApplyOutcome::Generation(2)))));
    assert_eq!(bed.answered().2, bound_to(1).as_bytes());
    assert_eq!(bed.generations.takes(), 1, "no take since the first");
}

#[test]
fn a_file_shown_under_a_closed_fence_is_read_behind_the_renewal_that_opens_it() {
    let deadline = Duration::from_secs(30);
    let mut elector = election_under(deadline);
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the start's document, at the take");
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    let late = Instant::now()
        .checked_sub(2 * deadline)
        .expect("a host that is up for a minute");
    let renewed = elector.tick(late);
    assert!(
        matches!(renewed, Ok(TickOutcome::Renewed { .. })),
        "a renewal"
    );
    assert!(!bed.generations.source_writes(), "past its deadline");
    shown(&bed, &mut file, bound_to(2).as_bytes());
    let renewed = elector.tick(Instant::now());
    assert!(
        matches!(renewed, Ok(TickOutcome::Renewed { .. })),
        "a renewal"
    );
    assert!(bed.generations.source_writes(), "it leads again");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(bed.answered().2, bound_to(2).as_bytes());
    assert_eq!(bed.generations.takes(), 1, "no take since the first");
    assert_eq!(file.poll(), Look::Same, "read once");
}

#[tokio::test(start_paused = true)]
async fn the_loop_brings_the_starts_document_with_no_polls_sleep_ahead_of_it() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 0);
    let (stop, stopped) = watch::channel(false);
    let mut watching = JoinSet::new();
    let began = tokio::time::Instant::now();
    watching.spawn(file.run(stopped));
    while bed.generation() == 0 {
        assert!(began.elapsed() < 20 * POLL, "the loop brings the document");
        sleep(POLL / 100).await;
    }
    assert!(
        began.elapsed() < POLL,
        "ahead of a poll's sleep: {:?}",
        began.elapsed()
    );
    stop.send_replace(true);
    ended(&mut watching).await.expect("the loop's last join");
}

#[test]
fn woken_at_a_leads_opening_the_watch_hands_over_the_starts_document_and_looks_at_nothing() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 0);
    assert_eq!(bed.generations.nap(POLL), Duration::ZERO);
    let looks = AtomicUsize::new(0);
    let counted = |path: &Path| {
        looks.fetch_add(1, Ordering::SeqCst);
        look(path)
    };
    file.woken(Duration::ZERO, &counted);
    assert_eq!(bed.generation(), 1, "the start's document");
    assert_eq!(looks.load(Ordering::SeqCst), 0, "no look");
    file.woken(POLL, &counted);
    assert_eq!(looks.load(Ordering::SeqCst), 1, "a whole poll looks");
    assert_eq!(bed.generation(), 1);
}

#[test]
fn a_read_behind_a_take_applies_the_bytes_its_look_read() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    elector.tick(Instant::now()).expect("a take");
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    assert!(elector.release().expect("a release"), "it held the lease");
    follow(&bed, &[RANDOM, &bound_to(2)]);
    assert_eq!(file.poll(), Look::Shown);
    elector.tick(Instant::now()).expect("a take");

    // The third read and on find an edit the looks never saw.
    let reads = Cell::new(0);
    let read = |identity: &Identity| {
        reads.set(reads.get() + 1);
        if reads.get() > 2 {
            return Some(Ok(with_line(RANDOM, 4)));
        }
        Some(Ok(fs::read(&identity.resolved).expect("the file")))
    };
    assert_eq!(file.poll_reading(look, read), Look::Settling);
    assert_eq!(
        file.poll_reading(look, read),
        Look::Read(Ok(ApplyOutcome::Generation(3)))
    );
    assert_eq!(bed.answered().2, bound_to(1).as_bytes());
    assert_eq!(reads.get(), 2, "one read a look");
}

#[test]
fn a_fault_of_a_moving_file_stands_until_a_look_has_judged_what_came_to_rest() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same);
    for nth in 0..RESTLESS_LOOKS {
        let _ = file.poll_looking(|_| Seen::Unreadable(format!("moved {nth}")));
    }
    assert_eq!((bed.generations.file_faulted(), bed.rejected()), (true, 1));

    replace(&bed.path, b"{ no policy");
    assert_eq!(file.poll(), Look::Settling);
    let mut looks = 0;
    let retaken = file.poll_looking(|path| {
        looks += 1;
        if looks == 2 {
            assert!(elector.release().expect("a release"), "it held the lease");
            elector.tick(Instant::now()).expect("a second take");
        }
        look(path)
    });
    assert_eq!(retaken, Look::Waits(1));
    assert!(bed.generations.file_faulted(), "nobody has read it yet");
    assert!(settle(&mut file).is_err());
    assert!(bed.generations.file_faulted(), "it does not pass");
    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert!(!bed.generations.file_faulted());
}

#[test]
fn a_fault_of_a_moving_file_ends_with_a_pass_whose_lead_is_lost_before_it_runs() {
    thread_local! {
        static LEAD: RefCell<Option<Elector>> = const { RefCell::new(None) };
    }
    const MOVES: &str = "policy spec file moves at each look of a standby";
    fn lost_under(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        if let Some(mut elector) = LEAD.with(|lead| lead.borrow_mut().take()) {
            assert!(elector.release().expect("a release"), "it held the lease");
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let (bed, mut file, mut elector) = standby_validating(LEAST_LOAD.as_bytes(), lost_under);
    let (lines, _kept) = debug_lines();
    let moves = |file: &mut SpecFile, run: &str| {
        for nth in 0..RESTLESS_LOOKS {
            let _ = file.poll_looking(|_| Seen::Unreadable(format!("{run} {nth}")));
        }
    };
    moves(&mut file, "first");
    assert_eq!(faulted(&bed, &lines, MOVES), (1, true));
    elector.tick(Instant::now()).expect("a take");
    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(file.poll(), Look::Restless);
    LEAD.with(|lead| *lead.borrow_mut() = Some(elector));
    assert_eq!(file.poll(), Look::Waits(1));
    assert_eq!(faulted(&bed, &lines, MOVES), (1, false), "it passed");
    assert_eq!(bed.generation(), 1);
    moves(&mut file, "second");
    assert_eq!(faulted(&bed, &lines, MOVES), (2, true), "it moves again");
}

#[test]
fn a_look_whose_lead_changed_under_its_read_applies_nothing_and_reads_again() {
    let mut elector = election();
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    let mut file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the start's document, at the take");
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    let mut looks = 0;
    let retaken = file.poll_looking(|path| {
        looks += 1;
        if looks == 2 {
            assert!(elector.release().expect("a release"), "it held the lease");
            elector.tick(Instant::now()).expect("a second take");
        }
        look(path)
    });
    assert_eq!(retaken, Look::Waits(1));
    assert_eq!(bed.generation(), 1);
    assert!(bed.generations.source_writes(), "it leads again");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(bed.answered().2, bound_to(1).as_bytes());
    assert_eq!(bed.rejected(), 0);
}

pub(super) fn standby(document: &[u8]) -> (Bed, SpecFile, Elector) {
    standby_validating(document, AppliedSpec::validate_digested)
}

fn standby_validating(document: &[u8], validate: Validate) -> (Bed, SpecFile, Elector) {
    let mut elector = election();
    let bed = bed_of(document, validate, Some(elector.fence()));
    let file =
        SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    (bed, file, elector)
}

pub(super) fn shown(bed: &Bed, file: &mut SpecFile, document: &[u8]) {
    let before = (bed.generation(), bed.rejected());
    replace(&bed.path, document);
    assert_eq!(file.poll(), Look::Settling);
    assert_eq!(file.poll(), Look::Shown);
    assert_eq!(file.poll(), Look::Same, "shown once");
    assert_eq!((bed.generation(), bed.rejected()), before);
}

#[test]
fn a_numbered_file_above_the_generations_it_followed_runs_at_the_take() {
    let numbered = with_line(LEAST_LOAD, 10);
    let (bed, mut file, mut elector) = standby(&numbered);
    follow(&bed, &[LEAST_LOAD]);
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    assert_eq!(bed.generation(), 2);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(10)));
    assert_eq!(bed.answered().2, numbered);
    assert_eq!(bed.rejected(), 0);
}

#[test]
fn a_file_the_validator_refuses_is_told_at_the_take_though_its_digest_stands() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    shown(
        &bed,
        &mut file,
        format!("kind: PolicySpec\n{LEAST_LOAD}").as_bytes(),
    );
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(
        settle(&mut file),
        Err(SpecRejected::Invalid(SpecError::Kind(
            "PolicySpec".to_owned()
        )))
    );
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));
    assert_eq!(file.poll(), Look::Same, "told once");
}

#[test]
fn a_refused_file_read_while_a_take_is_counted_is_told_once() {
    let (bed, file, mut elector) = standby(LEAST_LOAD.as_bytes());
    let file = Arc::new(parking_lot::Mutex::new(file));
    replace(
        &bed.path,
        format!("kind: PolicySpec\n{LEAST_LOAD}").as_bytes(),
    );
    assert_eq!(file.lock().poll(), Look::Settling);
    let door = Arc::clone(&bed.generations);
    let watched = Arc::clone(&file);
    elector.at_take(move || {
        watched.lock().poll();
        door.at_take();
    });
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.rejected(), 1, "told under the take's term");
    let mut file = file.lock();
    let looks = [file.poll(), file.poll()];
    assert_eq!(bed.rejected(), 1, "once under one term");
    assert_eq!(looks, [Look::Same, Look::Same]);
}

#[test]
fn a_refused_file_under_a_lease_of_its_own_is_told_again_at_each_take() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();
    replace(
        &bed.path,
        format!("kind: PolicySpec\n{LEAST_LOAD}").as_bytes(),
    );
    assert!(settle(&mut file).is_err());
    for told in 2..=3 {
        bed.generations.at_take();
        assert!(settle(&mut file).is_err(), "read again behind the take");
        assert_eq!(file.poll(), Look::Same, "told once under one take");
        assert_eq!(bed.rejected(), told);
    }
}

#[test]
fn a_look_that_fails_under_a_lease_of_its_own_is_told_once_at_each_take() {
    for found in [false, true] {
        let bed = bed(LEAST_LOAD.as_bytes());
        let mut file = bed.start();
        let mut fails = || {
            let looked = |path: &Path| {
                if found {
                    look(path)
                } else {
                    Seen::LookupFailed("a stale handle".to_owned())
                }
            };
            file.poll_reading(looked, failing(NO_DESCRIPTOR))
        };
        assert_eq!(fails(), Look::Settling);
        for told in 1..=3 {
            for _ in 0..2 {
                let failed = fails();
                assert!(matches!(failed, Look::Unread(_)), "{found}: {failed:?}");
                assert_eq!(bed.rejected(), told, "found: {found}");
            }
            bed.generations.at_take();
        }
    }
}

#[test]
fn a_generation_that_enters_under_a_standbys_pass_leaves_the_file_stood() {
    thread_local! {
        static DOOR: RefCell<Option<Arc<Generations>>> = const { RefCell::new(None) };
    }
    fn entered_under(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        if let Some(door) = DOOR.with(|door| door.borrow_mut().take()) {
            follow_at(&door, &[LEAST_LOAD, RANDOM]);
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let (bed, mut file, mut elector) = standby_validating(LEAST_LOAD.as_bytes(), entered_under);
    follow(&bed, &[LEAST_LOAD]);
    DOOR.with(|door| *door.borrow_mut() = Some(Arc::clone(&bed.generations)));
    replace(&bed.path, LEAST_LOAD.as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    assert_eq!(file.poll(), Look::Shown);
    assert_eq!(bed.generation(), 2, "it entered under the pass");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same, "a mount one step behind");
    assert_eq!(bed.generation(), 2);
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
}

#[test]
fn a_file_that_gains_a_number_while_its_replica_follows_runs_at_the_take() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    let numbered = with_line(LEAST_LOAD, 10);
    shown(&bed, &mut file, &numbered);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(10)));
    assert_eq!(bed.answered().2, numbered);
}

#[test]
fn a_mount_one_step_behind_brings_nothing_older_back_at_a_take() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    shown(&bed, &mut file, RANDOM.as_bytes());
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    follow(&bed, &[LEAST_LOAD, RANDOM, &bound_to(1)]);
    assert_eq!(bed.generation(), 3);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same, "its document stood here since");
    assert_eq!(file.poll(), Look::Same);
    assert_eq!(
        (bed.generation(), bed.answered().2),
        (3, bound_to(1).into())
    );
    assert_eq!(bed.rejected(), 0);
    replace(&bed.path, bound_to(1).as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Unchanged(3)));

    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    shown(&bed, &mut file, RANDOM.as_bytes());
    follow(&bed, &[LEAST_LOAD, RANDOM, &bound_to(1)]);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(file.poll(), Look::Same);
    assert_eq!(
        (bed.generation(), bed.answered().2),
        (3, bound_to(1).into())
    );
}

/// A standby that reads its file through a link, as through a mount, and that link.
#[cfg(unix)]
fn mounted(document: &[u8]) -> (Bed, SpecFile, Elector, PathBuf) {
    use std::os::unix::fs::symlink;

    let mut elector = election();
    let bed = bed_under(document, elector.fence());
    let mount = bed.dir.path().join("mount");
    symlink(bed.dir.path(), &mount).expect("the mount");
    let path = mount.join("policy.yaml");
    let file = SpecFile::start(path, Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    (bed, file, elector, mount)
}

/// The mount as a link to itself: each lookup fails, and the file stays as it is.
#[cfg(unix)]
fn while_lookups_fail(mount: &Path, case: impl FnOnce()) {
    use std::os::unix::fs::symlink;

    let directory = fs::read_link(mount).expect("the mount's directory");
    fs::remove_file(mount).expect("the mount goes");
    symlink(mount, mount).expect("a link to itself");
    case();
    fs::remove_file(mount).expect("the link goes");
    symlink(directory, mount).expect("the mount is back");
}

#[cfg(unix)]
#[test]
fn a_file_whose_lookup_failed_for_a_while_is_the_file_it_was() {
    for leads in [false, true] {
        let (bed, mut file, mut elector, mount) = mounted(LEAST_LOAD.as_bytes());
        follow(&bed, &[LEAST_LOAD]);
        follow(&bed, &[LEAST_LOAD, RANDOM]);
        if leads {
            elector.tick(Instant::now()).expect("a take");
        }
        assert_eq!(file.poll(), Look::Same, "leads: {leads}");

        while_lookups_fail(&mount, || {
            for _ in 0..3 {
                file.poll();
            }
        });
        assert!(bed.generations.file_faulted(), "no look finds the file");
        assert_eq!(bed.rejected(), u64::from(leads), "a leader tells it once");
        if !leads {
            elector.tick(Instant::now()).expect("a take");
        }
        let looks = [file.poll(), file.poll()];
        let runs = (bed.generation(), bed.answered().2);
        assert_eq!(runs, (2, RANDOM.into()), "leads: {leads}");
        assert_eq!(looks, [Look::Same, Look::Same], "leads: {leads}");
        assert!(!bed.generations.file_faulted(), "found as it passed");
    }
}

#[cfg(unix)]
#[test]
fn a_file_replaced_while_its_lookup_failed_runs_under_the_lead() {
    let (bed, mut file, mut elector, mount) = mounted(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    while_lookups_fail(&mount, || {
        for _ in 0..3 {
            file.poll();
        }
        assert_eq!(bed.rejected(), 0, "a standby refuses nothing");
        elector.tick(Instant::now()).expect("a take");
        for _ in 0..3 {
            file.poll();
        }
        assert_eq!(bed.rejected(), 1, "told once under the lead");
        replace(&bed.path, bound_to(1).as_bytes());
    });
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(bed.answered().2, bound_to(1).as_bytes());
    assert!(!bed.generations.file_faulted());
}

#[test]
fn a_rollback_that_reaches_the_standby_first_runs_at_the_take() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    shown(&bed, &mut file, RANDOM.as_bytes());
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    shown(&bed, &mut file, LEAST_LOAD.as_bytes());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
    assert_eq!(file.poll(), Look::Same);
}

#[test]
fn a_file_a_standby_cannot_read_or_parse_is_told_once_at_the_take() {
    for gone in [false, true] {
        let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
        follow(&bed, &[RANDOM]);
        if gone {
            fs::remove_file(&bed.path).expect("the file goes");
            assert_eq!(file.poll(), Look::Settling);
            assert_eq!(file.poll(), Look::Shown);
        } else {
            shown(&bed, &mut file, b"{ no policy");
        }
        assert_eq!(file.poll(), Look::Same);
        assert_eq!(bed.rejected(), 0, "a standby's silence is no verdict");
        elector.tick(Instant::now()).expect("a take");
        let told = settle(&mut file);
        if gone {
            assert!(matches!(told, Err(SpecRejected::Unreadable(_))), "{told:?}");
        } else {
            assert!(
                matches!(told, Err(SpecRejected::Unparsed { .. })),
                "{told:?}"
            );
        }
        assert_eq!(bed.rejected(), 1, "told once, at the take");
        assert_eq!(file.poll(), Look::Same, "one event under one lead");
        assert_eq!((bed.generation(), bed.answered().2), (1, RANDOM.into()));
    }
}

#[test]
fn a_standbys_look_publishes_nothing_and_its_bytes_are_never_published() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[RANDOM]);
    shown(&bed, &mut file, bound_to(1).as_bytes());
    assert_eq!((bed.generation(), bed.answered().2), (1, RANDOM.into()));
    replace(&bed.path, bound_to(2).as_bytes());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(bed.answered().2, bound_to(2).as_bytes());
}

#[test]
fn a_numbered_file_under_the_standing_generation_is_refused_at_the_take() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[RANDOM, &bound_to(1)]);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());

    let older = with_line(LEAST_LOAD, 1);
    let (bed, mut file, mut elector) = standby(&older);
    follow(&bed, &[RANDOM, &bound_to(1)]);
    elector.tick(Instant::now()).expect("a take");
    let refused = settle(&mut file);
    assert!(
        matches!(refused, Err(SpecRejected::Stale(_))),
        "{refused:?}"
    );
    assert_eq!((bed.generation(), bed.rejected()), (2, 1));
    assert_eq!(bed.answered().2, bound_to(1).as_bytes());
    assert_eq!(file.poll(), Look::Same);
}

#[test]
fn a_restless_file_is_told_by_no_look_of_a_replica_that_follows() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[RANDOM]);
    let mut writes = 0;
    let mut restless = |file: &mut SpecFile| {
        file.poll_looking(|path| {
            writes += 1;
            let grown = format!("{RANDOM}#{}\n", "x".repeat(writes));
            fs::write(path, grown).expect("the file");
            look(path)
        })
    };
    for _ in 0..3 * RESTLESS_LOOKS {
        assert_eq!(restless(&mut file), Look::Settling);
    }
    assert_eq!(bed.rejected(), 0, "a standby says nothing of its file");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(restless(&mut file), Look::Restless, "its lead's first look");
    assert_eq!(restless(&mut file), Look::Settling);
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));
}

#[test]
fn a_file_a_leader_cannot_run_is_told_once_under_each_lead() {
    for gone in [false, true] {
        let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
        elector.tick(Instant::now()).expect("a take");
        assert_eq!(bed.generation(), 1, "the start's document, at the take");
        assert_eq!(file.poll(), Look::Same);
        if gone {
            fs::remove_file(&bed.path).expect("the file goes");
        } else {
            replace(&bed.path, b"{ no policy");
        }
        for told in 1..=2 {
            let refused = settle(&mut file);
            assert!(refused.is_err(), "{refused:?}");
            assert_eq!(bed.rejected(), told);
            assert_eq!(file.poll(), Look::Same, "one event under one lead");
            assert!(elector.release().expect("a release"), "it held the lease");
            assert_eq!(file.poll(), Look::Same, "nothing new to show");
            elector.tick(Instant::now()).expect("a take again");
        }
        assert_eq!(bed.generation(), 1);
    }
}

#[test]
fn a_read_that_fails_is_told_again_under_the_next_take() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(bed.generation(), 1, "the start's document, at the take");
    assert_eq!(file.poll(), Look::Same);
    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    for told in 1..=2 {
        for _ in 0..2 {
            assert_eq!(
                file.poll_reading(look, failing(NO_DESCRIPTOR)),
                unread(NO_DESCRIPTOR)
            );
            assert_eq!(bed.rejected(), told, "once under one lead");
        }
        assert!(elector.release().expect("a release"), "it held the lease");
        elector.tick(Instant::now()).expect("a take again");
    }
    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(2))));
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
}

#[test]
fn a_read_that_fails_behind_a_take_is_tried_again_though_the_file_never_moved() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[RANDOM]);
    assert_eq!(file.poll(), Look::Same, "nothing new to show");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(
        file.poll_reading(look, failing(NO_DESCRIPTOR)),
        Look::Settling
    );
    for _ in 0..2 {
        assert_eq!(
            file.poll_reading(look, failing(NO_DESCRIPTOR)),
            unread(NO_DESCRIPTOR)
        );
        assert_eq!(bed.rejected(), 1, "told once");
    }
    assert_eq!(file.poll(), Look::Settling, "the bytes, read once");
    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(2))));
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
}

#[test]
fn a_read_that_failed_at_a_take_brings_no_older_document_back() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[RANDOM]);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(
        file.poll_reading(look, failing(NO_DESCRIPTOR)),
        Look::Settling
    );
    assert_eq!(
        file.poll_reading(look, failing(NO_DESCRIPTOR)),
        unread(NO_DESCRIPTOR)
    );

    assert!(elector.release().expect("a release"), "it held the lease");
    follow(&bed, &[RANDOM, LEAST_LOAD]);
    follow(&bed, &[RANDOM, LEAST_LOAD, RANDOM]);
    assert_eq!(file.poll(), Look::Same, "the file as it was read");
    elector.tick(Instant::now()).expect("a take again");
    for _ in 0..2 {
        assert_eq!(file.poll(), Look::Same);
    }
    assert_eq!(bed.generation(), 3);
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
}

#[test]
fn a_standbys_failed_read_is_read_again_and_brings_no_older_document_back() {
    let (bed, mut file, mut elector) = standby(LEAST_LOAD.as_bytes());
    follow(&bed, &[LEAST_LOAD]);
    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    assert_eq!(
        file.poll_reading(look, failing(NO_DESCRIPTOR)),
        unread(NO_DESCRIPTOR)
    );
    assert_eq!(bed.rejected(), 0, "a standby's silence is no verdict");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(
        file.poll_reading(look, failing(NO_DESCRIPTOR)),
        unread(NO_DESCRIPTOR)
    );
    assert_eq!(bed.rejected(), 1, "told under the lead");
    assert!(elector.release().expect("a release"), "it held the lease");

    assert_eq!(file.poll(), Look::Shown, "read again once reads work");
    follow(&bed, &[LEAST_LOAD, RANDOM]);
    follow(&bed, &[LEAST_LOAD, RANDOM, &bound_to(1)]);
    elector.tick(Instant::now()).expect("a take again");
    assert_eq!(file.poll(), Look::Same, "its document stood here since");
    assert_eq!(
        (bed.generation(), bed.answered().2),
        (3, bound_to(1).into())
    );
}

#[test]
fn a_read_that_fails_while_a_take_is_counted_is_told_once_under_its_term() {
    let (bed, file, mut elector) = standby(LEAST_LOAD.as_bytes());
    let file = Arc::new(parking_lot::Mutex::new(file));
    elector.tick(Instant::now()).expect("a take");
    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(file.lock().poll(), Look::Settling);
    assert!(elector.release().expect("a release"), "it held the lease");

    let looked = Arc::new(parking_lot::Mutex::new(None));
    let door = Arc::clone(&bed.generations);
    let (watched, seen) = (Arc::clone(&file), Arc::clone(&looked));
    elector.at_take(move || {
        let found = watched.lock().poll_reading(look, failing(NO_DESCRIPTOR));
        *seen.lock() = Some(found);
        door.at_take();
    });
    elector.tick(Instant::now()).expect("a take again");
    assert_eq!(*looked.lock(), Some(unread(NO_DESCRIPTOR)));
    assert_eq!(bed.rejected(), 1);

    assert_eq!(
        file.lock().poll_reading(look, failing(NO_DESCRIPTOR)),
        unread(NO_DESCRIPTOR)
    );
    assert_eq!(bed.rejected(), 1, "once under one term");
    assert_eq!(
        file.lock().poll(),
        Look::Read(Ok(ApplyOutcome::Generation(2)))
    );
}

#[test]
fn a_take_past_its_window_publishes_nothing_and_follows_any_number() {
    let deadline = Duration::from_secs(1);
    let mut elector = election_under(deadline);
    let bed = bed_under(LEAST_LOAD.as_bytes(), elector.fence());
    SpecFile::start(bed.path.clone(), Arc::clone(&bed.generations)).expect("a file that runs");
    let door = Arc::clone(&bed.generations);
    elector.at_take(move || door.at_take());
    let late = Instant::now()
        .checked_sub(2 * deadline)
        .expect("a host that is up for two seconds");
    elector.tick(late).expect("a take");
    assert_eq!(bed.generation(), 0, "no term showed at the take's step");
    follow(&bed, &[RANDOM]);
    assert_eq!(bed.generation(), 1);
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    assert_eq!(bed.rejected(), 0);
}
