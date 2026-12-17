//! After a whole pass, the built-in rotation uses the rows the pass kept. The list key
//! supplied by `decide` must match the key computed over the same rows after `PoolRecords::write`
//! so both entry points advance one rotation.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::{
    document::spec::{Needs, ScoreSpec},
    engine::{
        decision::{Targets, MAX_TARGETS},
        framework::{Binding, Engine, Picker, Profile, Scorer, TieBand, WeightedScorer},
    },
    policies::round_robin::RoundRobin,
    stages::{
        filters::{Healthy, NotOverloaded, NotTried},
        registry::StageRegistry,
        Lifecycle,
    },
};

fn targets(decision: &Decision) -> Vec<(u32, WorkerId)> {
    decision.pick().map_or_else(Vec::new, |pick| {
        pick.targets
            .iter()
            .map(|target| (target.position, target.id))
            .collect()
    })
}

/// This host scorer uses the trait defaults and forces a whole pass before rotation.
#[derive(Debug)]
struct Level;

impl Lifecycle for Level {}

impl Scorer for Level {
    fn name(&self) -> &'static str {
        "level"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.5);
        TieBand::NORMALIZED
    }
}

/// When the pass filters out an unready worker, the rotation needs the survivors' key.
#[test]
fn a_rotation_behind_a_whole_pass_takes_one_sets_turns_at_either_entry() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("level", || Box::new(Level))
        .expect("a free name");
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.score.push(ScoreSpec::Name("level".to_owned()));
    }
    let applied = || {
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the catalog holds the scorer")
    };
    for not_ready in [None, Some(2)] {
        let (both, written) = (applied(), applied());
        assert!(both.engine().turns_a_set() && written.engine().turns_a_set());
        let workers = fleet(8);
        if let Some(at) = not_ready {
            workers[at].set_status(WorkerStatus::NotReady);
        }
        let clock = DecisionClock::new();
        let both_pool = PoolRecords::new(&workers, &both, &clock);
        let written_pool = PoolRecords::new(&workers, &written, &clock);
        let cx = Constraints::default();
        let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
        let mut over_rows = |spec: &AppliedSpec, pool: &PoolRecords, now: Instant| {
            let live = Live::at(spec.engine(), &clock, now, None, None);
            let mut facts = single();
            facts.now_micros = live.now_micros();
            let (written, pool_facts) = pool.write(&workers, &live, &mut rows);
            let engine = spec.engine();
            targets(&engine.decide(&facts, &pool_facts, written, &cx, &mut scratch))
        };
        for turn in 0..40 {
            let now = Instant::now();
            let asked = if turn % 2 == 0 {
                let live = Live::at(both.engine(), &clock, now, None, None);
                let mut facts = single();
                targets(&decide(
                    both.engine(),
                    &both_pool,
                    &workers,
                    &live,
                    &mut facts,
                    &cx,
                ))
            } else {
                over_rows(&both, &both_pool, now)
            };
            let alone = over_rows(&written, &written_pool, now);
            let under = format!("turn {turn}, not ready {not_ready:?}");
            assert_eq!(alone.len(), MAX_TARGETS, "{under}");
            assert_eq!(asked, alone, "{under}");
        }
    }
}

#[derive(Debug, Default)]
struct Asked {
    pick: AtomicUsize,
    among: AtomicUsize,
}

/// A host picker can share the rotation's name and `pick` while `pick_among` returns the
/// trait default of the first row. `words` controls both `picks_alone` and `takes_turns`.
#[derive(Debug)]
struct Wrapped {
    rotation: RoundRobin,
    words: bool,
    among: bool,
    asked: Arc<Asked>,
}

impl Lifecycle for Wrapped {}

impl Picker for Wrapped {
    fn name(&self) -> &'static str {
        "round-robin"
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
        self.asked.pick.fetch_add(1, Ordering::Relaxed);
        self.rotation
            .pick(facts, candidates, kept, scores, band, out);
    }

    fn picks_alone(&self) -> bool {
        self.words
    }

    fn takes_turns(&self) -> bool {
        self.words
    }

    fn pick_among(&self, set: u64, passed: usize) -> usize {
        self.asked.among.fetch_add(1, Ordering::Relaxed);
        if self.among {
            self.rotation.pick_among(set, passed)
        } else {
            0
        }
    }
}

fn built_in_code(words: bool, among: bool) -> (Engine, Arc<Asked>) {
    let asked = Arc::new(Asked::default());
    let picker = Wrapped {
        rotation: RoundRobin::new(),
        words,
        among,
        asked: Arc::clone(&asked),
    };
    let mut profile = Profile::of("turns".to_owned(), Box::new(picker));
    profile.filters = vec![
        Box::new(Healthy),
        Box::new(NotOverloaded),
        Box::new(NotTried),
    ];
    profile
        .scorers
        .push(WeightedScorer::of(Box::new(Level), 1.0));
    let binding = Binding::of("*".to_owned(), 0);
    let engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());
    (engine, asked)
}

/// For an engine built in code, host stages may read report age, so the front stamps every row.
#[test]
fn an_engine_built_in_code_stamps_a_reports_age() {
    let (engine, _) = built_in_code(false, false);
    assert!(engine.reads_report_age());
    let clock = DecisionClock::new();
    let front = Live::of_front(&engine, &clock, Instant::now(), None, None);
    assert!(front.stamps());
}

#[test]
fn the_two_words_on_a_row_read_back_as_they_were_said() {
    for sessions in [false, true] {
        for aged in [false, true] {
            for hit in [false, true] {
                let words = RowWords::said(sessions, aged).with_session_hit(hit);
                assert_eq!(
                    (words.sessions(), words.aged(), words.session_hit()),
                    (sessions, aged, hit)
                );
            }
        }
    }
    assert_eq!(size_of::<RowWords>(), size_of::<bool>());
}

fn leads_at_the_front(engine: &Engine, turns: usize, not_ready: Option<usize>) -> Vec<u32> {
    let workers = fleet(8);
    if let Some(at) = not_ready {
        workers[at].set_status(WorkerStatus::NotReady);
    }
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &applied("round_robin"), &clock);
    let cx = Constraints::default();
    (0..turns)
        .map(|_| {
            let live = Live::at(engine, &clock, Instant::now(), None, None);
            let mut facts = single();
            picked(&decide(engine, &pool, &workers, &live, &mut facts, &cx)).0
        })
        .collect()
}

fn turns_the_list(leads: &[u32]) -> bool {
    leads.windows(2).all(|pair| pair[1] == (pair[0] + 1) % 8)
}

#[test]
fn a_hosts_picker_of_the_rotations_name_is_asked_for_its_pick_at_the_front() {
    let (engine, asked) = built_in_code(false, false);
    let leads = leads_at_the_front(&engine, 24, None);
    assert!(turns_the_list(&leads), "the leads: {leads:?}");
    assert_eq!(asked.pick.load(Ordering::Relaxed), 24);
    assert_eq!(asked.among.load(Ordering::Relaxed), 0);
    assert!(
        !engine.turns_a_set(),
        "an engine built in code is told nothing"
    );
}

/// A catalog rotation uses the list key only if the front wrote and the pass kept every row.
#[test]
fn a_whole_pass_of_a_catalogs_rotation_asks_one_turn_among_the_list_written_whole() {
    let (mut engine, asked) = built_in_code(true, true);
    engine.made_by_a_catalog();
    let leads = leads_at_the_front(&engine, 24, None);
    assert!(turns_the_list(&leads), "the leads: {leads:?}");
    assert_eq!(asked.among.load(Ordering::Relaxed), 24);
    assert_eq!(asked.pick.load(Ordering::Relaxed), 0);
    leads_at_the_front(&engine, 24, Some(2));
    assert_eq!(asked.among.load(Ordering::Relaxed), 24);
    assert_eq!(asked.pick.load(Ordering::Relaxed), 24);
}

/// Even with the rotation's name and both flags, a host's `pick_among` may differ from `pick`.
#[test]
fn a_hosts_picker_that_states_the_rotations_words_is_asked_for_its_pick_at_the_front() {
    let (engine, asked) = built_in_code(true, false);
    let leads = leads_at_the_front(&engine, 24, None);
    assert!(turns_the_list(&leads), "the leads: {leads:?}");
    assert_eq!(asked.pick.load(Ordering::Relaxed), 24);
    assert_eq!(asked.among.load(Ordering::Relaxed), 0);
}
