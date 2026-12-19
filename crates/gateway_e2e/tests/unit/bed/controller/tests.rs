use std::{
    fs,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use tempfile::TempDir;

use super::*;
use crate::bed::tests::{bed_of, with_standing_controller, writing};

fn answer(status: &str) -> String {
    format!("HTTP/1.1 {status}\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{{}}")
}

/// A bed whose controller `lead` is a stand-in that lives on, started in
/// `root`, with its readiness route at `readiness`.
async fn started(root: &TempDir, readiness: &str) -> Bed {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    with_standing_controller(&mut bed, root.path(), readiness).await;
    bed
}

fn pid(bed: &Bed) -> u32 {
    let [program] = bed.programs.as_slice() else {
        panic!("the bed runs {} programs", bed.programs.len());
    };
    assert_eq!(program.name, "lead");
    program.child.id().unwrap()
}

/// Waits until the system states the process `pid` as stopped, or as stopped
/// no longer.
#[cfg(target_os = "linux")]
async fn until_stopped(pid: u32, stopped: bool) {
    let read = async {
        loop {
            let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
            // The state is the first word behind the program's name in brackets.
            let state = stat.rsplit(')').next().unwrap().trim_start().chars().next();
            if (state == Some('T')) == stopped {
                return;
            }
            tokio::task::yield_now().await;
        }
    };
    tokio::time::timeout(Duration::from_secs(30), read)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_killed_controller_is_gone_and_a_restart_starts_a_new_process_on_its_ports() {
    let root = tempfile::tempdir().unwrap();
    let asked = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&asked);
    let readiness = writing(move |_| {
        count.fetch_add(1, Ordering::SeqCst);
        answer("200 OK")
    });
    let mut bed = started(&root, &readiness).await;
    let first = pid(&bed);
    assert_eq!(asked.load(Ordering::SeqCst), 1);

    bed.kill_controller().await.unwrap();
    assert!(bed.programs.is_empty());
    assert!(!root.path().join("lead.pid").exists());
    bed.all_alive().unwrap();
    let frozen = bed.pause_controller().unwrap_err();
    assert_eq!(
        format!("{frozen:#}"),
        "the bed has no running program `lead`"
    );

    // The restart waits for the new process's readiness, and leaves the manifest as it stood.
    let manifest = fs::read(root.path().join(WORKERS_FILE)).unwrap();
    fs::write(root.path().join(WORKERS_FILE), b"{}").unwrap();
    bed.restart_controller().await.unwrap();
    let second = pid(&bed);
    assert_ne!(second, first);
    assert_eq!(asked.load(Ordering::SeqCst), 2);
    assert_eq!(fs::read(root.path().join(WORKERS_FILE)).unwrap(), b"{}");
    assert_ne!(manifest, b"{}");
    assert_eq!(
        fs::read_to_string(root.path().join("lead.pid")).unwrap(),
        format!("{second}\n")
    );

    // A restart of a controller that runs ends it first.
    bed.restart_controller().await.unwrap();
    assert_ne!(pid(&bed), second);
    bed.stop().await;
}

#[tokio::test]
async fn a_woken_controller_is_waited_for_until_it_answers_ready() {
    let root = tempfile::tempdir().unwrap();
    let asked = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&asked);
    // Ready at the start, then twice not ready behind the wake.
    let readiness = writing(move |number| {
        count.fetch_add(1, Ordering::SeqCst);
        answer(if matches!(number, 1 | 2) {
            "503 Service Unavailable"
        } else {
            "200 OK"
        })
    });
    let mut bed = started(&root, &readiness).await;
    bed.pause_controller().unwrap();
    bed.resume_controller().await.unwrap();
    assert_eq!(asked.load(Ordering::SeqCst), 4);
    bed.stop().await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_frozen_controller_stands_stopped_until_it_is_woken_restarted_or_the_bed_ends() {
    let root = tempfile::tempdir().unwrap();
    let readiness = writing(|_| answer("200 OK"));
    let mut bed = started(&root, &readiness).await;
    let first = pid(&bed);

    bed.pause_controller().unwrap();
    until_stopped(first, true).await;
    // A frozen program has not ended: the script goes on.
    bed.all_alive().unwrap();
    bed.resume_controller().await.unwrap();
    until_stopped(first, false).await;

    bed.pause_controller().unwrap();
    until_stopped(first, true).await;
    bed.restart_controller().await.unwrap();
    let second = pid(&bed);
    assert_ne!(second, first);

    bed.pause_controller().unwrap();
    until_stopped(second, true).await;
    bed.kill_controller().await.unwrap();
    assert!(bed.programs.is_empty());

    bed.restart_controller().await.unwrap();
    let third = pid(&bed);
    bed.pause_controller().unwrap();
    until_stopped(third, true).await;
    // The bed's end reaps a frozen controller too.
    bed.stop().await;
    assert!(!root.path().join("lead.pid").exists());
}

#[tokio::test]
async fn a_bed_with_no_controller_has_none_to_end_freeze_or_start() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let none = "the bed has no controller";
    assert_eq!(
        format!("{:#}", bed.kill_controller().await.unwrap_err()),
        none
    );
    assert_eq!(
        format!("{:#}", bed.restart_controller().await.unwrap_err()),
        none
    );
    assert_eq!(format!("{:#}", bed.pause_controller().unwrap_err()), none);
    assert_eq!(
        format!("{:#}", bed.resume_controller().await.unwrap_err()),
        none
    );
}
