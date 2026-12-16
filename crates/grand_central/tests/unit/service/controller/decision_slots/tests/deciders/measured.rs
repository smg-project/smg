//! Idle watch cost, handoff latency and stale counts in a closed loop.

use super::*;

#[derive(Debug)]
struct Heard(Arc<Mutex<Vec<Instant>>>);

impl Lifecycle for Heard {
    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        self.0.lock().push(Instant::now());
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Released])
    }
}

impl Picker for Heard {
    fn name(&self) -> &'static str {
        "heard"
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

/// Count wakes and CPU time on `decide-*` threads between the two markers.
/// The first 100 ms let watches reach their maximum wait. A lone decider keeps no watch.
async fn idle(deciders: usize) {
    use std::io::Write as _;

    use crate::service::controller::lifecycle::tests::a_dispatched;

    let mut out = io::stdout();
    let mut bed = bed(Some(preset("random", 1)), true, (deciders, 8), []);
    let models = a_model_each(&bed.deciders, deciders);
    let served: Vec<&str> = models.iter().map(String::as_str).collect();
    for name in ["s0", "s1", "s2"] {
        serving(
            &bed.store,
            &bed.reads.objects,
            name,
            &served,
            Role::Single,
            WireModes::NONE,
        );
    }
    let hand = Hand::new(GATEWAY);
    for model in &models {
        let answer = bed.ask(frame_for(model, 1, 1)).await;
        let dispatched = a_dispatched(lease_of(&answer).id);
        lifecycle::dispatched(&bed.store, &hand, &dispatched, Instant::now())
            .expect("the frame reads");
    }
    thread::sleep(Duration::from_millis(100));
    writeln!(
        out,
        "the idle pause begins: a lease on each of {deciders} files, no job"
    )
    .expect("stdout");
    thread::sleep(Duration::from_secs(5));
    writeln!(out, "the idle pause ends").expect("stdout");
}

#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn one_idle_decider_measured() {
    idle(1).await;
}

#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn eight_idle_deciders_measured() {
    idle(8).await;
}

/// Vary handoff timing to avoid syncing with a look. Three maximum waits let backoff reach its cap.
#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_lulls_lag_measured() {
    use std::io::Write as _;

    const FRAMES: usize = 500;
    let mut out = io::stdout();
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    let spec = picking("heard", move || Box::new(Heard(Arc::clone(&kept))));
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let hand = Hand::new(GATEWAY);
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    let parts = u32::try_from(FRAMES).expect("five hundred");
    let cells = [
        ("at the floor", Duration::ZERO, LOOK_FLOOR),
        ("at the cap", 3 * LOOK_CAP, LOOK_CAP),
    ];
    let mut told = 0;
    for (cell, quiet, wait) in cells {
        let mut lags = Vec::with_capacity(FRAMES);
        for sent in 0..FRAMES {
            let answer = bed.ask(frame(1, 1)).await;
            // A step coprime to the sweep: each part of the wait once.
            let part = u32::try_from(sent * 7_919 % FRAMES).expect("under five hundred");
            thread::sleep(quiet + wait * part / parts);
            let handed = Instant::now();
            bed.store.hand(&hand, LeaseId(lease_of(&answer).id), gone);
            let at = loop {
                if let Some(at) = heard.lock().get(told) {
                    break *at;
                }
                assert!(
                    handed.elapsed() < PATIENCE,
                    "a handed frame waits one look at most"
                );
                std::hint::spin_loop();
            };
            told += 1;
            lags.push(at.saturating_duration_since(handed));
        }
        lags.sort_unstable();
        let at = |part: usize| lags[(FRAMES * part / 100).min(FRAMES - 1)].as_micros();
        writeln!(
                out,
                "the lag of a frame handed on a lull {cell}, {FRAMES} frames: p50 {} us, p99 {} us, the longest {} us",
                at(50),
                at(99),
                at(100)
            )
            .expect("stdout");
    }
}

/// The sole client reports completion before asking again, so a positive in-flight count is stale.
/// Within a two-model run, consecutive requests use different files but share workers.
/// `under` labels the stage that reads the counts.
async fn closed_loop<P: Picker + 'static>(
    stage: impl Fn(Seen) -> P + Send + Sync + 'static,
    under: &str,
) {
    use std::io::Write as _;

    use crate::service::controller::lifecycle::tests::{a_completed, a_dispatched};

    const ASKED: usize = 200;
    let mut out = io::stdout();
    let rows = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(seeing(&rows, stage)), true, (2, 8), []);
    let models = a_model_each(&bed.deciders, 2);
    let served: Vec<&str> = models.iter().map(String::as_str).collect();
    for name in ["s0", "s1", "s2"] {
        serving(
            &bed.store,
            &bed.reads.objects,
            name,
            &served,
            Role::Single,
            WireModes::NONE,
        );
    }
    let hand = Hand::new(GATEWAY);
    let pause = |long: Duration| {
        if !long.is_zero() {
            thread::sleep(long);
        }
    };
    let millis = Duration::from_millis;
    let paces = [
        (millis(0), millis(0)),
        (millis(0), millis(2)),
        (millis(48), millis(0)),
        (millis(48), millis(20)),
    ];
    for (form, turn) in [("one model", [0, 0]), ("two models in turn", [0, 1])] {
        for (served, think) in paces {
            rows.lock().clear();
            for asked in 0..ASKED {
                let answer = bed.ask(frame_for(&models[turn[asked % 2]], 1, 1)).await;
                let lease = lease_of(&answer).id;
                lifecycle::dispatched(&bed.store, &hand, &a_dispatched(lease), Instant::now())
                    .expect("the frame reads");
                pause(served);
                let completed = a_completed(lease, picked(&answer));
                lifecycle::tests::completed(&bed.store, &hand, &completed)
                    .expect("the frame reads");
                pause(think);
            }
            // The first decision may follow a completion from another cell.
            let rows = rows.lock();
            let behind = rows.iter().skip(1);
            let late = behind.filter(|read| read.iter().any(|(count, _)| *count > 0));
            writeln!(
                    out,
                    "a closed loop of {form}{under}, served {} ms, think {} ms: {} of {} decisions read a count from before the last completion",
                    served.as_millis(),
                    think.as_millis(),
                    late.count(),
                    ASKED - 1
                )
                .expect("stdout");
        }
    }
}

#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_closed_loop_measured() {
    closed_loop(|seen| seen, "").await;
}

#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn a_closed_loop_under_a_counting_stage_measured() {
    closed_loop(Counted, " under a stage that may refuse by a report").await;
}
