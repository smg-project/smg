use std::collections::HashMap;

use tokio::{sync::Notify, time::Instant as TokioInstant};

use super::*;
use crate::tracking::lease::Signal;

fn reports(idle: usize) -> Arc<LoadSnapshot> {
    let loads = ["w0", "w1", "w2"].iter().enumerate();
    let loads = loads.map(|(at, name)| {
        let load = if at == idle {
            one_rank_load(0, 0.1, 10.0)
        } else {
            one_rank_load(900_000, 0.9, 10.0)
        };
        (format!("http://{name}:8000"), load)
    });
    LoadSnapshot::from_loads_for_test(loads.collect())
}

#[tokio::test]
async fn a_decision_reads_the_reports_the_load_monitor_last_published() {
    let mut bed = bed(Some(preset("least_load", 1)), true, (2, 8), []);
    for (idle, ids) in [(0, 1..=3u8), (1, 4..=6)] {
        bed.loads.send_replace(reports(idle));
        for id in ids {
            let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
            assert_eq!(picked(&answer), bed.workers[idle], "{answer:?}");
        }
    }
    bed.loads.send_replace(Arc::new(LoadSnapshot::default()));
    let answer = bed.ask(frame(7, 107)).await;
    assert_eq!(picked(&answer), bed.workers[2], "{answer:?}");
}

fn resident_reports(idle: usize) -> Arc<LoadSnapshot> {
    let loads = ["w0", "w1", "w2"].iter().enumerate();
    let loads = loads.map(|(at, name)| {
        let mut load = one_rank_load(0, 0.1, 10.0);
        load.loads[0].num_resident_tokens = Some(if at == idle { 0 } else { 900_000 });
        (format!("http://{name}:8000"), load)
    });
    LoadSnapshot::from_loads_for_test(loads.collect())
}

#[tokio::test]
async fn a_decision_under_the_resident_work_scorer_reads_the_monitors_reports() {
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": {
                "score": [{ "resident-work": { "request_tokens": 512 } }],
                "pick": "best"
              } },
              "bindings": [{ "profile": "p" }]
            }"#,
    )
    .expect("a document of this build");
    let mut bed = bed(Some(applied(&document)), true, (2, 8), []);
    for (idle, ids) in [(0, 1..=3u8), (1, 4..=6)] {
        bed.loads.send_replace(resident_reports(idle));
        for id in ids {
            let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
            assert_eq!(picked(&answer), bed.workers[idle], "{answer:?}");
        }
    }
}

#[tokio::test]
async fn a_document_with_a_stage_that_keeps_reports_is_given_no_snapshot() {
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": {
                "score": [
                  { "least-load": { "weight": 8 } },
                  "keeps-reports"
                ],
                "pick": "best"
              } },
              "bindings": [{ "profile": "p" }]
            }"#,
    )
    .expect("a document of this build");
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("keeps-reports", || Box::new(KeepsReports))
        .expect("a free name");
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    bed.loads.send_replace(reports(0));
    // At the weight of 8, a snapshot would send all three requests to the empty queue.
    let mut named = Vec::new();
    for id in 1..=3u8 {
        let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
        named.push(picked(&answer));
    }
    assert!(
        named[0] != named[1] && named[1] != named[2] && named[0] != named[2],
        "the picks followed a report: {named:?}"
    );
}

#[derive(Debug, Default)]
struct KeptQueues {
    waiting: Mutex<HashMap<WorkerId, u32>>,
    seen: AtomicU64,
    notify: Notify,
}

impl KeptQueues {
    async fn wait_for(&self, want: u64) {
        let deadline = TokioInstant::now() + Duration::from_secs(1);
        loop {
            let notified = self.notify.notified();
            if self.seen.load(Ordering::Acquire) >= want {
                return;
            }
            tokio::time::timeout_at(deadline, notified)
                .await
                .unwrap_or_else(|_| {
                    let got = self.seen.load(Ordering::Acquire);
                    panic!("timed out waiting for {want} told reports (got {got})")
                });
        }
    }
}

#[derive(Debug)]
struct KeptLoadScorer {
    kept: Arc<KeptQueues>,
    neutral: bool,
}

impl Lifecycle for KeptLoadScorer {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        if let Signal::Load { worker, row, .. } = *signal {
            self.kept
                .waiting
                .lock()
                .insert(worker, row.waiting_uncached_tokens);
            self.kept.seen.fetch_add(1, Ordering::Release);
            self.kept.notify.notify_waiters();
        }
    }
}

impl Scorer for KeptLoadScorer {
    fn name(&self) -> &'static str {
        "kept-load"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        if self.neutral {
            out.fill(0.0);
            return TieBand::NORMALIZED;
        }
        let waiting = self.kept.waiting.lock();
        for (slot, &at) in out.iter_mut().zip(kept) {
            let id = candidates[at as usize].id;
            let tokens = waiting.get(&id).copied().unwrap_or(u32::MAX);
            *slot = 1.0 / (1.0 + tokens as f32);
        }
        TieBand::NORMALIZED
    }
}

fn dated_reports(idle: usize, at: Instant) -> Arc<LoadSnapshot> {
    let loads = ["w0", "w1", "w2"].iter().enumerate().map(|(idx, name)| {
        let mut load = if idx == idle {
            one_rank_load(0, 0.1, 10.0)
        } else {
            one_rank_load(900_000, 0.9, 10.0)
        };
        load.sampled_at = Some(at);
        load.loads[0].sampled_at = Some(at);
        (format!("http://{name}:8000"), load)
    });
    LoadSnapshot::from_loads_for_test(loads.collect())
}

#[tokio::test]
async fn a_controller_with_tell_engine_delivers_loads_to_keeps_loads_stage_and_decisions() {
    let kept = Arc::new(KeptQueues::default());
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": {
                "score": [
                  { "least-load": { "weight": 8 } },
                  { "kept-load": { "weight": 8 } }
                ],
                "pick": "best"
              } },
              "bindings": [{ "profile": "p" }]
            }"#,
    )
    .expect("valid policy spec");
    let mut catalog = StageRegistry::builtin();
    let shared = Arc::clone(&kept);
    catalog
        .scorer("kept-load", move || {
            Box::new(KeptLoadScorer {
                kept: Arc::clone(&shared),
                neutral: true,
            })
        })
        .expect("free scorer name");
    let digest = document.digest().expect("digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("valid");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(frame_loads::tell_engine(
        Arc::clone(&bed.store),
        Arc::clone(&bed.reads.objects),
        bed.loads.subscribe(),
        stop_rx,
    ));

    let t0 = Instant::now();
    for (round, (idle, ids)) in [(0, 1..=3u8), (1, 4..=6)].into_iter().enumerate() {
        bed.loads.send_replace(dated_reports(
            idle,
            t0 + Duration::from_millis((round as u64 + 1) * 10),
        ));
        kept.wait_for(((round as u64) + 1) * 3).await;
        for id in ids {
            let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
            assert_eq!(picked(&answer), bed.workers[idle], "{answer:?}");
        }
    }

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
}

#[tokio::test]
async fn a_keeps_loads_scorer_alone_routes_controller_decisions_from_told_reports() {
    let kept = Arc::new(KeptQueues::default());
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": {
                "score": ["kept-load"],
                "pick": "best"
              } },
              "bindings": [{ "profile": "p" }]
            }"#,
    )
    .expect("valid policy spec");
    let mut catalog = StageRegistry::builtin();
    let shared = Arc::clone(&kept);
    catalog
        .scorer("kept-load", move || {
            Box::new(KeptLoadScorer {
                kept: Arc::clone(&shared),
                neutral: false,
            })
        })
        .expect("free scorer name");
    let digest = document.digest().expect("digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("valid");
    assert!(!spec.needs().loads, "only the custom stage reads loads");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(frame_loads::tell_engine(
        Arc::clone(&bed.store),
        Arc::clone(&bed.reads.objects),
        bed.loads.subscribe(),
        stop_rx,
    ));

    bed.loads.send_replace(dated_reports(2, Instant::now()));
    kept.wait_for(3).await;
    for id in 1..=3u8 {
        let answer = bed.ask(frame(id, 200 + u64::from(id))).await;
        assert_eq!(picked(&answer), bed.workers[2], "{answer:?}");
    }

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
}
