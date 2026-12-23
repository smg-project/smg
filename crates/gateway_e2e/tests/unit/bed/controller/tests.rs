use std::{
    fs,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use tempfile::TempDir;

use super::*;
use crate::bed::tests::{bed_of, with_standing_controller, writing};

fn answer(status: &str) -> String {
    format!("HTTP/1.1 {status}\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{{}}")
}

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

#[cfg(target_os = "linux")]
fn stands_stopped(pid: u32) -> bool {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    // The state is the first word behind the program's name in brackets.
    stat.rsplit(')')
        .next()
        .unwrap()
        .trim_start()
        .starts_with('T')
}

#[cfg(target_os = "linux")]
#[expect(
    unsafe_code,
    reason = "no safe call reads whether a child went on from a stop"
)]
fn went_on(pid: u32) -> bool {
    // SAFETY: `waitid` writes one `siginfo_t`, of which all zeroes is a value, and reaps nothing.
    let (read, info) = unsafe {
        let mut info: libc::siginfo_t = mem::zeroed();
        let options = libc::WCONTINUED | libc::WNOHANG | libc::WNOWAIT;
        (libc::waitid(libc::P_PID, pid, &raw mut info, options), info)
    };
    assert_eq!(read, 0, "{}", io::Error::last_os_error());
    info.si_code == libc::CLD_CONTINUED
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
    let frozen = bed.pause_controller().await.unwrap_err();
    assert_eq!(
        format!("{frozen:#}"),
        "the bed has no running program `lead`"
    );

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

    bed.restart_controller().await.unwrap();
    assert_ne!(pid(&bed), second);
    bed.stop().await;
}

#[tokio::test]
async fn a_woken_controller_is_waited_for_until_it_answers_ready() {
    let root = tempfile::tempdir().unwrap();
    let asked = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&asked);
    let readiness = writing(move |number| {
        count.fetch_add(1, Ordering::SeqCst);
        answer(if matches!(number, 1 | 2) {
            "503 Service Unavailable"
        } else {
            "200 OK"
        })
    });
    let mut bed = started(&root, &readiness).await;
    bed.pause_controller().await.unwrap();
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

    bed.pause_controller().await.unwrap();
    assert!(stands_stopped(first));
    bed.all_alive().unwrap();
    bed.resume_controller().await.unwrap();
    assert!(!stands_stopped(first));

    bed.pause_controller().await.unwrap();
    assert!(stands_stopped(first));
    bed.restart_controller().await.unwrap();
    let second = pid(&bed);
    assert_ne!(second, first);

    bed.pause_controller().await.unwrap();
    assert!(stands_stopped(second));
    bed.kill_controller().await.unwrap();
    assert!(bed.programs.is_empty());

    bed.restart_controller().await.unwrap();
    let third = pid(&bed);
    bed.pause_controller().await.unwrap();
    assert!(stands_stopped(third));
    bed.stop().await;
    assert!(!root.path().join("lead.pid").exists());
}

/// A wake discards a stop that the process has not yet taken: a freeze that
/// ended on the signal alone could leave a controller that never stood.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_freeze_that_is_woken_at_once_had_stopped_the_controller() {
    let root = tempfile::tempdir().unwrap();
    let readiness = writing(|_| answer("200 OK"));
    let mut bed = started(&root, &readiness).await;
    let lead = pid(&bed);
    bed.pause_controller().await.unwrap();
    bed.resume_controller().await.unwrap();
    assert!(
        went_on(lead),
        "the wake came before the process had stopped"
    );
    bed.stop().await;
}

#[expect(
    unsafe_code,
    reason = "no safe call ends the bed's child behind its back"
)]
#[tokio::test]
async fn a_freeze_fails_where_the_controller_has_ended() {
    let root = tempfile::tempdir().unwrap();
    let readiness = writing(|_| answer("200 OK"));
    let mut bed = started(&root, &readiness).await;
    // SAFETY: `kill` reads two numbers, and the pid is the bed's own unreaped child's.
    let sent = unsafe { libc::kill(pid(&bed).try_into().unwrap(), libc::SIGKILL) };
    assert_eq!(sent, 0, "{}", io::Error::last_os_error());
    let failed = format!("{:#}", bed.pause_controller().await.unwrap_err());
    assert!(
        failed.starts_with("lead ended: signal: 9 (SIGKILL)"),
        "{failed}"
    );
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
    assert_eq!(
        format!("{:#}", bed.pause_controller().await.unwrap_err()),
        none
    );
    assert_eq!(
        format!("{:#}", bed.resume_controller().await.unwrap_err()),
        none
    );
}

#[test]
fn controller_manifest_and_command_encode_pd_and_epd_roles() {
    let root = tempfile::tempdir().unwrap();
    let mut pd = bed_of(&[
        ("p1", "http://127.0.0.1:7001"),
        ("d1", "http://127.0.0.1:7002"),
    ]);
    pd.dir = root.path().to_path_buf();
    pd.workers[0].place.spec.role = Some(Some(Role::Prefill));
    pd.workers[0].place.bootstrap_port = Some(8998);
    pd.workers[1].place.spec.role = Some(Some(Role::Decode));
    assert_eq!(pd.controller_role_flag(), Some("--pd-disaggregation"));
    let pd_workers: Vec<&Worker> = pd.workers.iter().collect();
    pd.publish_controller_workers(&pd_workers).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.path().join(WORKERS_FILE)).unwrap()).unwrap();
    assert_eq!(
        manifest,
        json!({
            "version": 1,
            "workers": [
                { "url": "http://127.0.0.1:7001", "worker_type": "prefill", "bootstrap_port": 8998 },
                { "url": "http://127.0.0.1:7002", "worker_type": "decode" },
            ]
        })
    );

    let place = ControllerPlace {
        name: "lead".to_string(),
        gateway_port: 30100,
        control_port: 30101,
        replication_port: 30102,
        admin_port: 30103,
    };
    let cmd = controller_command(
        Path::new("smg-grand-central"),
        root.path(),
        &place,
        pd.controller_role_flag(),
    );
    let args: Vec<_> = cmd.as_std().get_args().collect();
    assert!(args.contains(&std::ffi::OsStr::new("--pd-disaggregation")));
    assert!(!args.contains(&std::ffi::OsStr::new("--prefill-selector")));

    let mut epd = bed_of(&[
        ("e1", "grpc://127.0.0.1:7000"),
        ("p1", "grpc://127.0.0.1:7001"),
        ("d1", "grpc://127.0.0.1:7002"),
    ]);
    epd.workers[0].place.spec.role = Some(Some(Role::Encode));
    epd.workers[1].place.spec.role = Some(Some(Role::Prefill));
    epd.workers[2].place.spec.role = Some(Some(Role::Decode));
    assert_eq!(epd.controller_role_flag(), Some("--epd-disaggregation"));
    let epd_cmd = controller_command(
        Path::new("smg-grand-central"),
        root.path(),
        &place,
        epd.controller_role_flag(),
    );
    let epd_args: Vec<_> = epd_cmd.as_std().get_args().collect();
    assert!(epd_args.contains(&std::ffi::OsStr::new("--epd-disaggregation")));

    let regular = bed_of(&[("a", "http://127.0.0.1:7001")]);
    assert_eq!(regular.controller_role_flag(), None);
}
