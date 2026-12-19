//! Values a stage that keeps a named column hears under it from the engine's task, and the
//! keeper that resolves the column.

use smg_worker::worker::NamedValue;

use super::*;
use crate::{
    document::spec::Needs,
    engine::framework::Scorer,
    load::{SignalCell, SignalColumn},
};

/// Worker ID, whether signals equal `ReportSignals::NONE`, then `held` and `queue` with sample
/// times in microseconds. Missing names, wrong units and out-of-range values leave cells empty
/// even if the previous report filled them. Two empty cells alone do not imply `NONE`.
type Named = Arc<Mutex<Vec<(WorkerId, bool, [Option<(f64, u64)>; 2])>>>;

#[derive(Debug)]
struct KeepsNamed {
    columns: [SignalColumn; 2],
    heard: Named,
}

impl Lifecycle for KeepsNamed {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        let Signal::Load {
            worker, signals, ..
        } = *signal
        else {
            return;
        };
        let told = |column: &SignalColumn| {
            let cell = column.told(signals)?;
            Some((cell.value, cell.sampled_at_micros))
        };
        let stated = self.columns.each_ref().map(told);
        let none = signals == ReportSignals::NONE;
        self.heard.lock().push((worker, none, stated));
    }
}

impl Picker for KeepsNamed {
    fn name(&self) -> &'static str {
        "keeps-named"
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

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..Needs::default()
        }
    }
}

fn keeping_named() -> (Arc<InProcess>, Named) {
    let heard = Named::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker_with("keeps-named", move |build| {
        Ok(Box::new(KeepsNamed {
            columns: [build.signal_column("held")?, build.signal_column("queue")?],
            heard: Arc::clone(&kept),
        }))
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "keeps-named".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (Arc::new(engine), heard)
}

/// A value's age in milliseconds is relative to its rank's sample, here the report time.
fn named(name: &str, unit: &str, value: f64, age_ms: Option<u32>) -> NamedValue {
    NamedValue {
        name: name.into(),
        unit: unit.into(),
        value,
        age_ms,
    }
}

/// Values and sample times must match list cells. Delivery ignores the decision's age limit.
#[tokio::test(start_paused = true)]
async fn a_stage_that_keeps_a_column_is_told_what_each_report_states_under_it() {
    let (engine, heard) = keeping_named();
    // Worker 4 declares width two. Its values sum by default. Both lack ages and use report time.
    // Worker 5 lists one rank but counts two. Worker 6 lists two without a declared width.
    // Workers 5 and 6 state `held`, but neither report is whole, so each is told as
    // `ReportSignals::NONE`.
    let registry = registry(4);
    for worker in [
        wide(4, 2),
        ready_worker(&url(5), MODEL),
        ready_worker(&url(6), MODEL),
    ] {
        registry.register(worker).expect("a free address");
    }
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let mut stated = reports(&[1, 2, 3, 4, 5, 6, 7], 0);
    let mut state = |at: usize, values: Vec<NamedValue>| {
        let report = stated.get_mut(&url(at)).expect("the worker's report");
        report.loads[0].values = values;
    };
    let aged = named("queue", "ms", 3.0, Some(5_000));
    state(0, vec![named("held", "tokens", 7.0, None), aged]);
    state(1, vec![named("queue", "ms", 9.0, None)]);
    state(2, vec![named("held", "tokens", 11.0, None)]);
    let far = named("queue", "ms", 1e16, None);
    state(3, vec![named("held", "bytes", 1.0, None), far]);
    state(4, vec![named("held", "tokens", 2.0, None)]);
    state(5, vec![named("held", "tokens", 6.0, None)]);
    state(6, vec![named("held", "tokens", 8.0, None)]);
    for at in [4, 6] {
        let report = stated.get_mut(&url(at)).expect("the worker's report");
        let mut rank = report.loads[0].clone();
        rank.dp_rank = 1;
        report.loads.push(rank);
        report.dp_rank_count = 2;
    }
    stated
        .get_mut(&url(5))
        .expect("the sixth report")
        .dp_rank_count = 2;
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;

    let ids: Vec<WorkerId> = (0..7).map(id).collect();
    let place = |worker: WorkerId| ids.iter().position(|id| *id == worker);
    let mut told = std::mem::take(&mut *heard.lock());
    told.sort_by_key(|word| place(word.0));
    let at = |step: u64| engine.clock().micros(sample(step));
    let whole = [
        (
            ids[0],
            false,
            // No underflow where the sample stands before the clock's origin.
            [
                Some((7.0, at(1))),
                Some((3.0, at(1).saturating_sub(5_000_000))),
            ],
        ),
        (ids[1], false, [None, Some((9.0, at(2)))]),
        (ids[2], false, [Some((11.0, at(3))), None]),
        (ids[3], false, [None, None]),
        (ids[4], false, [Some((4.0, at(5))), None]),
        (ids[5], true, [None, None]),
        (ids[6], true, [None, None]),
    ];
    assert_eq!(told, whole, "each report's own values, by their columns");

    let worker = |at: usize| registry.get_by_url(&url(at)).expect("a worker");
    let list: Arc<[Arc<dyn Worker>]> = (0..7).map(worker).collect();
    let snapshot = at_hand(&engine).expect("the snapshot at hand");
    let (spec, clock) = (engine.standing_spec(), engine.clock());
    let live = Live::at(spec.engine(), clock, Instant::now(), Some(&snapshot), None);
    let members = engine.pool_members(&list);
    let lent = members.records(spec, clock).cells(&list, &live);
    let lent = lent.expect("the list's cells");
    let cells = lent.cells().expect("the cells of the snapshot");
    let read =
        |cell: &SignalCell| (!cell.is_none()).then_some((cell.value, cell.sampled_at_micros));
    for (position, (_, _, stated)) in (0..).zip(&told) {
        let row = cells.row(position).expect("the worker's row");
        assert_eq!(*stated, [read(&row[0]), read(&row[1])], "{position}");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_document_whose_stages_keep_no_column_is_told_no_named_value() {
    let (engine, heard) = keeping_under("random", false, true);
    engine.set_registry(registry(1) as Arc<dyn Members>);
    let mut stated = reports(&[1], 0);
    let report = stated.get_mut(&url(0)).expect("the worker's report");
    let both = [
        named("held", "tokens", 7.0, None),
        named("queue", "ms", 3.0, None),
    ];
    report.loads[0].values = both.into();
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1)], "the report is told");
    task.abort();
}

/// The scorer resolves both columns at build time. Only `keeps` opts it into report delivery.
#[derive(Debug)]
struct ReadsNamed {
    keeps: bool,
}

impl Lifecycle for ReadsNamed {
    fn keeps_loads(&self) -> bool {
        self.keeps
    }
}

impl Scorer for ReadsNamed {
    fn name(&self) -> &'static str {
        "reads-named"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..Needs::default()
        }
    }
}

fn reading_named(stages: &mut StageRegistry, keeps: bool) {
    let added = stages.scorer_with("reads-named", move |build| {
        drop(build.signal_column("held")?);
        drop(build.signal_column("queue")?);
        Ok(Box::new(ReadsNamed { keeps }))
    });
    added.expect("a free name");
}

/// Only the scorer resolves columns. The picker always keeps reports.
fn keeping_beside_a_reader(scorer_keeps: bool) -> (Arc<InProcess>, Heard) {
    let heard = Heard::default();
    let own: Own = Arc::new(OnceLock::new());
    let mut stages = StageRegistry::builtin();
    let (kept, engine) = (Arc::clone(&heard), Arc::clone(&own));
    let added = stages.picker("keeps", move || -> Box<dyn Picker> {
        Box::new(Keeps {
            name: "keeps",
            heard: Arc::clone(&kept),
            engine: Arc::clone(&engine),
        })
    });
    added.expect("a free name");
    reading_named(&mut stages, scorer_keeps);
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "keeps".into();
    profile.score.push("reads-named".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = Arc::new(InProcess::new(spec.expect("the stages hold both")));
    own.set(Arc::downgrade(&engine)).expect("set once");
    (engine, heard)
}

/// Delivery converts named values only if a stage that keeps reports also needs signal cells.
#[tokio::test(start_paused = true)]
async fn a_column_held_by_a_stage_that_keeps_no_report_states_a_told_report_no_value() {
    let (engine, heard) = keeping_beside_a_reader(false);
    engine.set_registry(registry(1) as Arc<dyn Members>);
    let mut stated = reports(&[1], 0);
    let report = stated.get_mut(&url(0)).expect("the worker's report");
    let both = [
        named("held", "tokens", 7.0, None),
        named("queue", "ms", 3.0, None),
    ];
    report.loads[0].values = both.into();
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = running(&engine).await;
    let told = steps_of(&engine, &told_since(&heard));
    assert_eq!(told, [(id(0), 1)], "the report is told");
    task.abort();

    let needs = engine.standing_spec().needs();
    assert!(needs.signal_cells, "a decision reads the values");
    let states = |engine: &InProcess| {
        let spec = engine.standing_spec();
        spec.engine().keepers_read_signals()
    };
    assert!(!states(&engine), "a column, held by no stage that keeps");
    assert!(states(&keeping_named().0), "a pick that keeps holds one");
    let (scorer_keeps, _heard) = keeping_beside_a_reader(true);
    assert!(states(&scorer_keeps), "a scorer that keeps holds one");
    let (plain, _heard) = keeping_under("random", false, true);
    assert!(!states(&plain), "two signals declared and no column held");
}

type Handed = Arc<Mutex<Vec<Option<f64>>>>;

/// The host supplies `held` after the build, so the picker never requests `signal_cells`.
#[derive(Debug)]
struct KeepsHanded {
    column: Arc<OnceLock<SignalColumn>>,
    heard: Handed,
}

impl Lifecycle for KeepsHanded {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        let Signal::Load { signals, .. } = *signal else {
            return;
        };
        let column = self.column.get().expect("handed ahead of the task");
        let told = column.told(signals).map(|cell| cell.value);
        self.heard.lock().push(told);
    }
}

impl Picker for KeepsHanded {
    fn name(&self) -> &'static str {
        "keeps-handed"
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

fn keeping_handed(scorer_keeps: bool) -> (Arc<InProcess>, Handed) {
    let heard = Handed::default();
    let column = Arc::new(OnceLock::new());
    let mut stages = StageRegistry::builtin();
    let (kept, handed) = (Arc::clone(&heard), Arc::clone(&column));
    let added = stages.picker("keeps-handed", move || -> Box<dyn Picker> {
        Box::new(KeepsHanded {
            column: Arc::clone(&handed),
            heard: Arc::clone(&kept),
        })
    });
    added.expect("a free name");
    reading_named(&mut stages, scorer_keeps);
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "keeps-handed".into();
    profile.score.push("reads-named".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let spec = spec.expect("the stages hold both");
    let held = spec
        .signal_columns()
        .iter()
        .find(|held| held.name() == "held");
    let held = held.expect("the declared signal's column").clone();
    column.set(held).expect("handed once");
    (Arc::new(InProcess::new(spec)), heard)
}

/// A column handed to the picker works here only if the scorer also keeps reports.
#[tokio::test(start_paused = true)]
async fn a_stage_handed_a_column_reads_no_told_value_where_no_keeper_resolved_one() {
    for (scorer_keeps, read) in [(false, None), (true, Some(7.0))] {
        let (engine, heard) = keeping_handed(scorer_keeps);
        engine.set_registry(registry(1) as Arc<dyn Members>);
        let mut stated = reports(&[1], 0);
        let report = stated.get_mut(&url(0)).expect("the worker's report");
        report.loads[0].values = vec![named("held", "tokens", 7.0, None)];
        let (_feed, channel) = monitor(&stated);
        engine.set_loads(channel);
        let task = running(&engine).await;
        let heard = std::mem::take(&mut *heard.lock());
        assert_eq!(heard, [read], "the scorer keeps reports: {scorer_keeps}");
        task.abort();
    }
}

/// Only `ReadsNamed` both keeps reports and resolves columns. With `second`, it runs in the
/// shadow profile and the primary has no scorer. `behind` puts `least-load` ahead of it.
fn a_keeping_reader_states(second: bool, behind: bool) -> bool {
    let mut stages = StageRegistry::builtin();
    reading_named(&mut stages, true);
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    declare(&mut document);
    let profile = document.profiles.get("random");
    let mut keeper = profile.expect("the preset's profile").clone();
    if behind {
        keeper.score.push("least-load".into());
    }
    keeper.score.push("reads-named".into());
    if second {
        document.profiles.insert("twin".into(), keeper);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    } else {
        document.profiles.insert("random".into(), keeper);
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the scorer"));
    let spec = engine.standing_spec();
    spec.engine().keepers_read_signals()
}

#[test]
fn a_keeper_that_resolved_a_column_is_found_in_a_second_profile() {
    assert!(a_keeping_reader_states(true, false));
}

#[test]
fn a_keeper_that_resolved_a_column_is_found_behind_another_scorer() {
    assert!(a_keeping_reader_states(false, true));
}

/// `Sums` counts waiting tokens without reading either signal, even when it holds both columns.
#[derive(Debug)]
struct Sums {
    columns: Option<[SignalColumn; 2]>,
    sum: Arc<AtomicU64>,
}

impl Lifecycle for Sums {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        if let Signal::Load { row, .. } = signal {
            let waiting = u64::from(row.waiting_uncached_tokens);
            self.sum.fetch_add(waiting, Ordering::Relaxed);
        }
    }
}

impl Picker for Sums {
    fn name(&self) -> &'static str {
        "sums"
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

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: self.columns.is_some(),
            ..Needs::default()
        }
    }
}

/// Vary `TOLD_ROUNDS` (default 2). Divide extra instructions by extra rounds, then by 64 reports.
#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn tellings_for_the_numbers_table() {
    const WORKERS: usize = 64;
    // `TOLD_NAMED` adds signals. With `beside`, only a scorer that skips reports resolves them.
    let rounds = std::env::var("TOLD_ROUNDS").ok();
    let rounds: usize = rounds.and_then(|rounds| rounds.parse().ok()).unwrap_or(2);
    let named_by = std::env::var("TOLD_NAMED").ok();
    let declared = named_by.is_some();
    let beside = named_by.as_deref() == Some("beside");
    let sum = Arc::new(AtomicU64::new(0));
    let kept = Arc::clone(&sum);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker_with("sums", move |build| {
        let columns = if declared && !beside {
            Some([build.signal_column("held")?, build.signal_column("queue")?])
        } else {
            None
        };
        let sum = Arc::clone(&kept);
        Ok(Box::new(Sums { columns, sum }))
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    if declared {
        declare(&mut document);
    }
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "sums".into();
    if beside {
        reading_named(&mut stages, false);
        profile.score.push("reads-named".into());
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    engine.set_registry(registry(WORKERS) as Arc<dyn Members>);
    // Two snapshots, told in turn: each report's sample instant is new.
    let snapshot = |step: u64| {
        let mut stated = reports(&[step; WORKERS], 4);
        for report in stated.values_mut().filter(|_| declared) {
            let both = [
                named("held", "tokens", 7.0, None),
                named("queue", "ms", 3.0, None),
            ];
            report.loads[0].values = both.into();
        }
        LoadSnapshot::from_loads_for_test(stated.into_iter().collect())
    };
    let snapshots = [snapshot(1), snapshot(2)];
    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();
    for round in 0..rounds {
        engine.tell_loads(&mut members, &mut cells, &snapshots[round % 2]);
    }
    let told = sum.load(Ordering::Relaxed);
    assert_eq!(
        told,
        (rounds * WORKERS * 4) as u64,
        "each report, each time"
    );
    assert_eq!(engine.upkeep_faults(), 0, "no step panicked");
}
