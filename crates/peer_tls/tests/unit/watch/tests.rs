use std::time::{Duration, Instant};

use rcgen::SanType;
use time::OffsetDateTime;
use tokio::{io::duplex, time::timeout};
use tokio_rustls::TlsConnector;

use super::*;
#[cfg(unix)]
use crate::testing::MountedFiles;
use crate::{
    testing::{any_name, handshake, lines, stock_client, Authority, Pair, ENGINE, H2, ROUTER},
    Names, Refusal, Reloaded,
};

const ENGINES: &str = "spiffe://example/engine/{model}";

/// With file events, a connection is closed within this of the change.
const WITH_EVENTS: Duration = Duration::from_secs(1);

/// The watch is a task of its runtime. Dropped, it ends.
#[tokio::test]
async fn the_watch_ends_when_it_is_dropped() {
    let pair = Pair::new();
    let watch = pair.listener_trust.watch();
    let task = watch.task.abort_handle();
    drop(watch);
    sleep(Duration::from_millis(50)).await;
    assert!(task.is_finished());
}

/// Without file events the interval alone finds a change, within one
/// interval of it.
#[tokio::test(start_paused = true)]
async fn without_file_events_a_change_is_found_at_the_interval() {
    let pair = Pair::new();
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (_near, _near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");

    let _watch = pair.listener_trust.watch_with(false, RECHECK_INTERVAL);
    // Past the read the watch makes as it starts.
    sleep(Duration::from_millis(1)).await;
    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    let changed = tokio::time::Instant::now();
    assert_eq!(far_live.refused().await, Refusal::Denied);
    let took = changed.elapsed();
    assert!(took <= POLL_INTERVAL, "{took:?}");
    assert!(took > POLL_INTERVAL - SETTLE, "{took:?}: an event was read");
}

/// A certificate runs out of date with no file changed. The watch finds it
/// at its check of the live connections, and the connection is retired:
/// open still, for what it has in flight.
#[tokio::test]
async fn a_certificate_that_runs_out_of_date_retires_its_connection() {
    /// How long the router's certificate is good for. A certificate's end
    /// is a whole second, so the handshake has two seconds at the least.
    const GOOD_FOR: Duration = Duration::from_secs(3);
    const RECHECK: Duration = Duration::from_millis(100);

    let authority = Authority::new();
    let router = authority.issue_with(|params| {
        params.subject_alt_names = vec![SanType::URI(ROUTER.try_into().expect("an IA5 string"))];
        params.not_after = OffsetDateTime::now_utc() + GOOD_FOR;
    });
    let engine = authority.issue(ENGINE);
    let pair = Pair::of(authority, router, engine);
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (_near, _near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");

    let _watch = pair.listener_trust.watch_with(false, RECHECK);
    timeout(GOOD_FOR + Duration::from_secs(5), far_live.retired())
        .await
        .expect("a connection retired once its peer's certificate ran out of date");
    assert!(far_live.is_retired());
    assert_eq!(far_live.refusal(), None);
    // No file changed: the reload has nothing to say.
    assert_eq!(pair.listener_trust.reload(), Reloaded::Unchanged);
}

/// Changes of a mounted volume, each by one rename of `..data`. Each takes
/// one more router off the allow list, and the live connection to that
/// router closes within the limit of its rename.
///
/// On Linux it is a hundred changes, each found by its file event. Other
/// systems deliver file events late or in bursts (on macOS a busy host
/// delivered none for 20 seconds in a run of this test), so there the
/// interval is the limit, and ten changes show it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_of_the_files_closes_the_connection_within_the_limit() {
    const CHANGES: usize = if cfg!(target_os = "linux") { 100 } else { 10 };
    let limit = if cfg!(target_os = "linux") {
        WITH_EVENTS
    } else {
        POLL_INTERVAL + WITH_EVENTS
    };

    let authority = Authority::new();
    let engine = authority.issue(ENGINE);
    let routers: Vec<_> = (0..CHANGES).map(|_| authority.issue(ROUTER)).collect();
    // The files once the first `gone` routers are off the allow list.
    let put = |mounted: Option<&MountedFiles>, gone: usize| {
        let listed: Vec<&str> = routers[gone..]
            .iter()
            .map(|router| router.serial.as_str())
            .collect();
        let allow = lines(&listed);
        let set = [
            ("chain.pem", engine.chain_pem.as_str()),
            ("key.pem", engine.key_pem.as_str()),
            ("roots.pem", authority.root_pem.as_str()),
            ("deny.txt", ""),
            ("allow.txt", allow.as_str()),
        ];
        match mounted {
            Some(mounted) => {
                mounted.put(&set);
                None
            }
            None => Some(MountedFiles::new(&set)),
        }
    };
    let mounted = put(None, 0).expect("a volume");
    let listener = PeerTrust::load(mounted.files()).expect("files that read");
    let acceptor = listener
        .acceptor(Names::one_of([ROUTER]).expect("names"), H2)
        .expect("an acceptor");
    let _watch = listener.watch();

    let mut slowest = Duration::ZERO;
    for (change, router) in routers.iter().enumerate() {
        let (near, far) = duplex(64 * 1024);
        let (dialed, accepted) = tokio::join!(
            TlsConnector::from(stock_client(router)).connect(any_name(), near),
            acceptor.accept(far)
        );
        let _near = dialed.expect("a dial that passes");
        let (_far, live) = accepted.expect("an accept that passes");

        put(Some(&mounted), change + 1);
        let renamed = Instant::now();
        let refusal = timeout(limit, live.refused())
            .await
            .unwrap_or_else(|_| panic!("change {change}: open {limit:?} after the rename"));
        slowest = slowest.max(renamed.elapsed());
        assert_eq!(refusal, Refusal::NotAllowed);
    }
    assert!(slowest < limit, "the slowest change took {slowest:?}");
}
