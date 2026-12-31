use super::*;
use crate::tests::logs::subscribe;

#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_streak_of_faults_writes_one_line_and_a_decision_ends_it() {
    // The second read of the clock panics: the view is built by then.
    let fault = || [Step::At(Duration::ZERO), Step::Panic];
    let steps = fault().into_iter().chain(fault()).chain(fault());
    let bed = bed(Some(preset("random", 1)), true, (1, 8), steps);
    let mut decider = deciding(&bed);
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let written = || {
        let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
        text.matches("a decision panicked").count()
    };
    let _kept = subscribe(subscriber);
    let ask = |decider: &mut Deciding, id| {
        let handed = decider.answer(checked(frame(id, 1)), GATEWAY, bed.script.taken);
        handed.frame()
    };
    for id in 1..=3 {
        assert_eq!(busy(&ask(&mut decider, id)), Reason::Unspecified);
    }
    assert_eq!(written(), 1, "one line for the streak");
    let answer = ask(&mut decider, 4);
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    bed.script.steps.lock().extend(fault());
    assert_eq!(busy(&ask(&mut decider, 5)), Reason::Unspecified);
    assert_eq!(written(), 2, "a new streak, a new line");
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 4);
}

#[tokio::test]
async fn a_thread_that_unwinds_is_told_and_one_that_returns_is_not() {
    let told = Arc::new(watch::Sender::new(false));
    let returned = watched(0, &told, || {}).expect("the thread starts").join();
    assert!(returned.is_ok() && !*told.subscribe().borrow());
    let unwound = watched(1, &told, || {
        panic!("the case's own panic, outside a decision")
    })
    .expect("the thread starts")
    .join();
    assert!(unwound.is_err() && *told.subscribe().borrow());

    let spec = Some(preset("random", 1));
    let mut bed = bed(spec, true, (1, 8), [Step::Panic]);
    assert_eq!(busy(&bed.ask(frame(1, 1)).await), Reason::Unspecified);
    let answer = bed.ask(frame(2, 2)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert!(!*bed.deciders.ended().borrow());
    bed.deciders.tell_unwound();
    assert!(*bed.deciders.ended().borrow());
    let mut late = bed.deciders.ended();
    assert!(late.wait_for(|ended| *ended).await.is_ok());
}

#[tokio::test]
async fn a_decision_that_panics_is_answered_busy_with_no_reason_and_its_decider_decides_the_next() {
    let spec = Some(preset("random", 1));
    let mut bed = bed(spec, true, (1, 8), [Step::Panic]);
    let answer = bed.ask(frame(1, 1)).await;
    assert_eq!((busy(&answer), answer.term), (Reason::Unspecified, 1));
    assert_eq!(answer.request_id, [1]);
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);
    let frame = frame(2, 2);
    assert_eq!(
        unleased(bed.ask(frame.clone()).await),
        bed.engines(&frame, 1)
    );
}

#[derive(Debug)]
struct PanicsOnce(Arc<AtomicBool>);

impl Lifecycle for PanicsOnce {}

impl Picker for PanicsOnce {
    fn name(&self) -> &'static str {
        "panics-once"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let picked_before = self.0.swap(true, Ordering::Relaxed);
        assert!(picked_before, "the case's own panic, inside a stage");
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[tokio::test]
async fn a_stage_that_panics_in_a_decision_is_answered_busy_and_counted_as_a_fault() {
    let fired = Arc::new(AtomicBool::new(false));
    let spec = picking("panics-once", move || -> Box<dyn Picker> {
        Box::new(PanicsOnce(Arc::clone(&fired)))
    });
    let mut bed = bed(Some(spec), true, (1, 8), []);
    let answer = bed.ask(frame(1, 1)).await;
    assert_eq!((busy(&answer), answer.term), (Reason::Unspecified, 1));
    assert_eq!(answer.request_id, [1]);
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 0, "no lease was filed");
    let answer = bed.ask(frame(2, 2)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn a_panic_whose_payload_panics_at_its_drop_costs_its_own_request_alone() {
    let spec = Some(preset("random", 1));
    let mut bed = bed(spec, true, (1, 8), [Step::Bomb]);
    let ended = bed.deciders.ended();
    let answer = bed.ask(frame(1, 1)).await;
    assert_eq!((busy(&answer), answer.term), (Reason::Unspecified, 1));
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);
    let frame = frame(2, 2);
    assert_eq!(
        unleased(bed.ask(frame.clone()).await),
        bed.engines(&frame, 1)
    );
    assert!(!*ended.borrow(), "the thread stands");
}

#[tokio::test]
async fn a_panicking_mirror_stage_answers_busy_uncounted_and_leaves_live_faults_zero() {
    // Part A: caught stage fault inside copies engine (PanicsOnce picker on a shadowed bed).
    let fired = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let flag = Arc::clone(&fired);
    catalog
        .picker("panics-once", move || -> Box<dyn Picker> {
            Box::new(PanicsOnce(Arc::clone(&flag)))
        })
        .expect("free picker name");
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p: { pick: panics-once }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("shadow spec");
    doc.generation = 1;
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    let mut picker_bed = bed(Some(spec), true, (1, 8), []);
    let mut trial = WorkerFacts {
        key: "http://trial-fault:8000".to_owned(),
        engine: "http://trial-fault:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    trial.labels.insert("lane".to_owned(), "trial".to_owned());
    let _trial_id = written_ready(&picker_bed.store, &picker_bed.reads.objects, trial);

    let mut req = frame(1, 1);
    req.mirror = true;
    let answer = picker_bed.ask(req).await;
    assert_eq!((busy(&answer), answer.term), (Reason::Unspecified, 1));
    assert_eq!(
        picker_bed.counts.faults.load(Ordering::Relaxed),
        0,
        "caught mirror stage fault must not bump live no-decision fault counter"
    );
    assert_eq!(
        picker_bed.counts.busy[Reason::Unspecified as usize].load(Ordering::Relaxed),
        0,
        "caught mirror stage fault must not bump live busy counter"
    );

    // Part B: outer unwind Err(payload) on mirror ask (Step::Bomb).
    let mut plain_shadow: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("shadow spec");
    plain_shadow.generation = 1;
    let spec = AppliedSpec::validate_in(
        &plain_shadow,
        &StageRegistry::builtin()
            .holding_labels()
            .sending_copies()
            .stating_places_by_frames(),
        &[],
    )
    .expect("valid shadow spec");
    let mut bomb_bed = bed(Some(spec), true, (1, 8), [Step::Bomb]);
    let ended = bomb_bed.deciders.ended();
    let mut req = frame(2, 2);
    req.mirror = true;
    let answer = bomb_bed.ask(req).await;
    assert_eq!((busy(&answer), answer.term), (Reason::Unspecified, 1));
    assert_eq!(
        bomb_bed.counts.faults.load(Ordering::Relaxed),
        0,
        "unwinding mirror panic must not bump live no-decision fault counter"
    );
    assert_eq!(
        bomb_bed.counts.busy[Reason::Unspecified as usize].load(Ordering::Relaxed),
        0,
        "unwinding mirror panic must not bump live busy counter"
    );
    assert!(!*ended.borrow(), "the decider thread stands");
}

#[tokio::test]
async fn a_mirror_lifecycle_callback_panic_leaves_live_lifecycle_faults_zero() {
    use crate::{
        engine::decision::Target,
        service::controller::lifecycle,
        tracking::lease::{EventSet, Lease},
    };

    #[derive(Debug)]
    struct PanicOnDispatched;

    impl Lifecycle for PanicOnDispatched {
        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }

        fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
            panic!("intentional mirror dispatch callback panic");
        }
    }

    impl Picker for PanicOnDispatched {
        fn name(&self) -> &'static str {
            "panic-on-dispatched"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            Random.pick(facts, candidates, kept, scores, band, out);
        }
    }

    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    catalog
        .picker("panic-on-dispatched", || Box::new(PanicOnDispatched))
        .expect("free picker name");
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p: { pick: panic-on-dispatched }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("shadow spec");
    doc.generation = 1;
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    let mut m_bed = bed(Some(spec), true, (1, 8), []);
    let mut trial = WorkerFacts {
        key: "http://trial-lc-fault:8000".to_owned(),
        engine: "http://trial-lc-fault:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    trial.labels.insert("lane".to_owned(), "trial".to_owned());
    let _ = written_ready(&m_bed.store, &m_bed.reads.objects, trial);

    let mut req = frame(1, 1);
    req.mirror = true;
    let answer = m_bed.ask(req).await;
    let lease_id = match &answer.answer {
        Some(Answer::Decision(d)) => d.leases[0].id,
        other => panic!("expected mirror decision, got {other:?}"),
    };
    let hand = Hand::new(GATEWAY);
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let written = || {
        let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
        text.matches("a lease's lifecycle call panicked").count()
    };
    let _kept = subscribe(subscriber);

    // Two consecutive mirror dispatch panics log one streak diagnostic without bumping live faults.
    for req_id in [1u8, 2u8] {
        let lease_id = if req_id == 1 {
            lease_id
        } else {
            let mut req2 = frame(req_id, u64::from(req_id));
            req2.mirror = true;
            let ans2 = m_bed.ask(req2).await;
            match &ans2.answer {
                Some(Answer::Decision(d)) => d.leases[0].id,
                other => panic!("expected mirror decision, got {other:?}"),
            }
        };
        lifecycle::dispatched(
            &m_bed.store,
            &hand,
            &proto::Dispatched {
                lease_id,
                target_index: 0,
                side: proto::Side::Single.into(),
                since_decision_micros: 10,
            },
            m_bed.script.taken + Duration::from_millis(2),
        )
        .expect("dispatch mirror");
        settled(|| {
            MemoryStore::get(&m_bed.store, GATEWAY, LeaseId(lease_id))
                .is_some_and(|r| !r.state.is_issued())
        })
        .await;
    }
    assert_eq!(
        written(),
        1,
        "mirror lifecycle panic streak must emit one lease-specific diagnostic"
    );
    assert_eq!(
        m_bed.store.stats().lifecycle_faults,
        0,
        "mirror lifecycle callback panic must not increment live lifecycle_faults_total"
    );
}

#[test]
fn mirror_and_live_decision_fault_streaks_log_independently() {
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("shadow spec");
    doc.generation = 1;
    let spec = AppliedSpec::validate_in(
        &doc,
        &StageRegistry::builtin()
            .holding_labels()
            .sending_copies()
            .stating_places_by_frames(),
        &[],
    )
    .expect("valid shadow spec");
    let steps = [
        // Mirror panic #1 -> logs (mirror streak starts)
        Step::At(Duration::ZERO),
        Step::Panic,
        // Mirror panic #2 -> suppressed by mirror streak
        Step::At(Duration::ZERO),
        Step::Panic,
        // Live panic #1 -> logs (live streak starts independently)
        Step::At(Duration::ZERO),
        Step::Panic,
        // Mirror success -> clears mirror streak only, NOT live streak
        Step::At(Duration::ZERO),
        Step::At(Duration::ZERO),
        // Live panic #2 -> still suppressed by live streak
        Step::At(Duration::ZERO),
        Step::Panic,
        // Mirror panic #3 -> logs new mirror streak line
        Step::At(Duration::ZERO),
        Step::Panic,
    ];
    let bed = bed(Some(spec), true, (1, 8), steps);
    let mut live_w = WorkerFacts {
        key: "http://live-streak:8000".to_owned(),
        engine: "http://live-streak:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    live_w.labels.insert("lane".to_owned(), "live".to_owned());
    let _ = written_ready(&bed.store, &bed.reads.objects, live_w);
    let mut trial_w = WorkerFacts {
        key: "http://trial-streak:8000".to_owned(),
        engine: "http://trial-streak:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    trial_w.labels.insert("lane".to_owned(), "trial".to_owned());
    let trial_id = written_ready(&bed.store, &bed.reads.objects, trial_w);

    let mut decider = deciding(&bed);
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let written = || {
        let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
        text.matches("a decision panicked").count()
    };
    let _kept = subscribe(subscriber);

    let ask = |decider: &mut Deciding, id, mirror| {
        let mut req = frame(id, 1);
        req.mirror = mirror;
        decider
            .answer(checked(req), GATEWAY, bed.script.taken)
            .frame()
    };

    assert_eq!(busy(&ask(&mut decider, 1, true)), Reason::Unspecified);
    assert_eq!(written(), 1, "first mirror panic logs once");
    assert_eq!(busy(&ask(&mut decider, 2, true)), Reason::Unspecified);
    assert_eq!(
        written(),
        1,
        "second mirror panic is rate-limited by mirror streak"
    );
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 0);

    assert_eq!(busy(&ask(&mut decider, 3, false)), Reason::Unspecified);
    assert_eq!(written(), 2, "live panic logs its own streak independently");
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 1);

    let ok_mirror = ask(&mut decider, 4, true);
    assert_eq!(picked(&ok_mirror), trial_id);
    assert_eq!(busy(&ask(&mut decider, 5, false)), Reason::Unspecified);
    assert_eq!(written(), 2, "mirror success must not clear live streak");
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 2);

    assert_eq!(busy(&ask(&mut decider, 6, true)), Reason::Unspecified);
    assert_eq!(
        written(),
        3,
        "new mirror streak after mirror success logs once"
    );
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 2);
}
