use std::{io, sync::Arc};

use parking_lot::Mutex;
use smg_worker::kv_events::port::BatchOutcome;

use super::{
    admitted, batch, chain, publisher, stored, Drive, Kept, Signals, WorkerFacts, WorkerId,
    INDEX_WORKERS, MODEL,
};

#[test]
fn churned_workers_beyond_the_ceiling_reuse_freed_slots() {
    let store = Kept::new();
    let blocks = chain(&[1]);
    for n in 0..(INDEX_WORKERS + 16) {
        let id = admitted(&store, &format!("churn-{n}"));
        assert_eq!(store.unindexed_rows(), 0);
        assert_eq!(
            store.drive(id, 0, batch(1), &stored(None, &blocks)),
            BatchOutcome::Applied
        );
        let revision = store.row(id).expect("the row").revision;
        store.remove(id, revision).expect("removed");
    }
    assert_eq!(store.kv().lanes(), 0);
}

#[test]
fn an_overflowed_row_warns_once_marks_degraded_and_clears_on_recovery_or_removal() {
    #[derive(Clone, Default)]
    struct LogBuf(Arc<Mutex<Vec<u8>>>);

    impl io::Write for LogBuf {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let store = Kept::new();
    let ids: Vec<WorkerId> = (0..INDEX_WORKERS)
        .map(|n| admitted(&store, &format!("w{n}")))
        .collect();

    let logs = LogBuf::default();
    let writer = logs.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

    let over_url = "grpc://user:secret@overflow:9000";
    let over = admitted(&store, over_url);
    #[cfg(feature = "controller")]
    {
        assert_eq!(store.kv().lane_metrics().get(&over), Some(&(0, true)));
        assert_eq!(store.kv().lane_metrics().get(&ids[0]), Some(&(0, false)));
        let summary = store.kv().summary(&[]);
        assert_eq!(
            (summary.lanes, summary.resyncing),
            (u32::try_from(INDEX_WORKERS).expect("fits u32"), 0)
        );
    }
    let (outcome, note) = store
        .kv()
        .admit_noted_cached(over, 0, &mut None, batch(1), &mut |_| {});
    assert_eq!(outcome, BatchOutcome::Skipped);
    assert!(note.overflowed);
    let (wrong_rank_outcome, wrong_rank_note) =
        store
            .kv()
            .admit_noted_cached(over, 1, &mut None, batch(1), &mut |_| {});
    assert_eq!(wrong_rank_outcome, BatchOutcome::Skipped);
    assert!(!wrong_rank_note.overflowed);

    store.upsert(WorkerFacts {
        priority: 1,
        ..publisher(over_url, &[MODEL])
    });
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().lane_metrics().get(&over), Some(&(0, true)));
    let warn_count = || {
        let text = String::from_utf8(logs.0.lock().clone()).expect("utf8 logs");
        let lines: Vec<String> = text
            .lines()
            .filter(|line| line.contains("WARN"))
            .map(ToString::to_string)
            .collect();
        (text, lines)
    };
    let (text, warn_lines) = warn_count();
    assert_eq!(warn_lines.len(), 1, "expected one warning, got:\n{text}");
    assert!(warn_lines[0].contains("overflow:9000"), "{text}");
    assert!(
        !warn_lines[0].contains("secret"),
        "must redact credentials:\n{text}"
    );
    assert!(warn_lines[0].contains(&INDEX_WORKERS.to_string()), "{text}");

    store.upsert(WorkerFacts {
        dp_rank: 1,
        dp_size: 2,
        ..publisher(over_url, &[MODEL])
    });
    let (text, warn_lines) = warn_count();
    assert_eq!(
        warn_lines.len(),
        2,
        "changing dp_rank while full must warn again:\n{text}"
    );
    assert!(
        store
            .kv()
            .admit_noted_cached(over, 1, &mut None, batch(1), &mut |_| {})
            .1
            .overflowed
    );
    assert!(
        !store
            .kv()
            .admit_noted_cached(over, 0, &mut None, batch(1), &mut |_| {})
            .1
            .overflowed
    );

    let full_other = "m2";
    for n in 0..INDEX_WORKERS {
        store.upsert(publisher(&format!("other-{n}"), &[full_other]));
    }
    store.upsert(WorkerFacts {
        dp_rank: 1,
        dp_size: 2,
        ..publisher(over_url, &[full_other])
    });
    let (text, warn_lines) = warn_count();
    assert_eq!(
        warn_lines.len(),
        3,
        "changing model to another full index must warn again:\n{text}"
    );

    let rev0 = store.row(ids[0]).expect("row").revision;
    store.remove(ids[0], rev0).expect("removed");
    store.upsert(WorkerFacts {
        priority: 2,
        ..publisher(over_url, &[MODEL])
    });
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().lane_metrics().get(&over), Some(&(0, false)));
    assert_eq!(
        store
            .kv()
            .admit_noted_cached(over, 0, &mut None, batch(1), &mut |_| {})
            .0,
        BatchOutcome::Applied
    );

    let over2 = admitted(&store, "grpc://overflow2:9000");
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().lane_metrics().get(&over2), Some(&(0, true)));
    assert!(
        store
            .kv()
            .admit_noted_cached(over2, 0, &mut None, batch(1), &mut |_| {})
            .1
            .overflowed
    );
    let rev2 = store.row(over2).expect("row").revision;
    store.remove(over2, rev2).expect("removed");
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().lane_metrics().get(&over2), None);
    assert!(
        !store
            .kv()
            .admit_noted_cached(over2, 0, &mut None, batch(1), &mut |_| {})
            .1
            .overflowed
    );

    let over3 = admitted(&store, "grpc://overflow3:9000");
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().lane_metrics().get(&over3), Some(&(0, true)));
    store.upsert(WorkerFacts {
        signals: Signals {
            events: false,
            ..Signals::default()
        },
        ..publisher("grpc://overflow3:9000", &[MODEL])
    });
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().lane_metrics().get(&over3), None);
    assert!(
        !store
            .kv()
            .admit_noted_cached(over3, 0, &mut None, batch(1), &mut |_| {})
            .1
            .overflowed
    );
}
