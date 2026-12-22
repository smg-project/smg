use std::{
    any::Any,
    panic::{catch_unwind, panic_any, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc as std_mpsc, OnceLock,
    },
    task::Wake,
    thread,
    time::Instant as StdInstant,
};

use parking_lot::Mutex;
use tokio::{runtime::Builder, sync::Notify};

use super::*;
use crate::{
    service::proto::{Dispatched, LeaseKind, Pair, Pick},
    tracking::lease::LeaseId,
};

struct FnWaker<F: Fn() + Send + Sync> {
    ran: AtomicBool,
    done: Notify,
    f: F,
}

impl<F: Fn() + Send + Sync + 'static> Wake for FnWaker<F> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        (self.f)();
        self.done.notify_one();
    }
}

fn fn_waker<F: Fn() + Send + Sync + 'static>(f: F) -> (Arc<FnWaker<F>>, Waker) {
    let state = Arc::new(FnWaker {
        ran: AtomicBool::new(false),
        done: Notify::new(),
        f,
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

struct PanicWaker {
    msg: &'static str,
    ran: AtomicBool,
}

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        panic_any(self.msg);
    }
}

fn panic_waker(msg: &'static str) -> (Arc<PanicWaker>, Waker) {
    let state = Arc::new(PanicWaker {
        msg,
        ran: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

struct DropWaker<F: Fn() + Send + Sync> {
    dropped: Arc<AtomicBool>,
    on_drop: F,
}

impl<F: Fn() + Send + Sync> Drop for DropWaker<F> {
    fn drop(&mut self) {
        (self.on_drop)();
        self.dropped.store(true, Ordering::SeqCst);
    }
}

#[expect(
    clippy::manual_noop_waker,
    reason = "custom Drop callback runs when Mark releases the waker"
)]
impl<F: Fn() + Send + Sync + 'static> Wake for DropWaker<F> {
    fn wake(self: Arc<Self>) {}
}

fn drop_waker<F: Fn() + Send + Sync + 'static>(on_drop: F) -> (Arc<AtomicBool>, Waker) {
    let dropped = Arc::new(AtomicBool::new(false));
    let waker = Waker::from(Arc::new(DropWaker {
        dropped: Arc::clone(&dropped),
        on_drop,
    }));
    (dropped, waker)
}

#[cfg(feature = "controller")]
async fn wait_applied(store: &crate::store::MemoryStore) {
    let mut marks = Vec::new();
    let deadline = StdInstant::now() + WAIT;
    while !store.applied_through(&mut marks) {
        assert!(
            StdInstant::now() < deadline,
            "controller never finished applying handed reports"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

fn run_bounded(what: &'static str, body: impl FnOnce() + Send + 'static) {
    let (done_tx, done_rx) = std_mpsc::channel();
    let runner = thread::spawn(move || {
        body();
        let _ = done_tx.send(());
    });
    match done_rx.recv_timeout(WAIT * 3) {
        Ok(()) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {}
        Err(std_mpsc::RecvTimeoutError::Timeout) => {
            panic!("{what} deadlocked re-entering Shared::state");
        }
    }
    if let Err(payload) = runner.join() {
        resume_unwind(payload);
    }
}

fn block_in_thread<F>(what: &'static str, make: impl FnOnce() -> F + Send + 'static)
where
    F: Future<Output = ()>,
{
    run_bounded(what, move || {
        let rt = Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("current-thread runtime");
        rt.block_on(make());
    });
}

fn block_paused_in_thread<F>(what: &'static str, make: impl FnOnce() -> F + Send + 'static)
where
    F: Future<Output = ()>,
{
    run_bounded(what, move || {
        let rt = Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .expect("paused current-thread runtime");
        rt.block_on(make());
    });
}

fn spin_until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = StdInstant::now() + WAIT;
    while !ready() {
        assert!(StdInstant::now() < deadline, "{what} never happened");
        thread::yield_now();
    }
}

fn picked_single(lease: u64, worker: u64) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        leases: vec![Lease {
            id: lease,
            side: Side::Single.into(),
            dispatch_ttl_ms: 10_000,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: worker,
                dp_rank: 0,
                pair: None,
            }],
        })),
        ..Decision::default()
    })
}

fn picked_pair(lease: u64, prefill: u64, decode: u64) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        leases: vec![
            Lease {
                id: lease,
                side: Side::Prefill.into(),
                dispatch_ttl_ms: 10_000,
                ..Lease::default()
            },
            Lease {
                id: lease,
                side: Side::Decode.into(),
                dispatch_ttl_ms: 10_000,
                ..Lease::default()
            },
        ],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: prefill,
                dp_rank: 0,
                pair: Some(Pair {
                    decode_id: decode,
                    decode_dp_rank: 1,
                }),
            }],
        })),
        ..Decision::default()
    })
}

fn picked_prefill_with_chosen_decode(
    lease: u64,
    prefill: u64,
    decode: u64,
) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        leases: vec![Lease {
            id: lease,
            term: lease >> LeaseId::MINTED_UNDER,
            kind: LeaseKind::Credit.into(),
            side: Side::Prefill.into(),
            dispatch_ttl_ms: 10_000,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: prefill,
                dp_rank: 0,
                pair: Some(Pair {
                    decode_id: decode,
                    decode_dp_rank: 1,
                }),
            }],
        })),
        ..Decision::default()
    })
}

fn picked_decode_call(lease: u64, prefill: u64, decode: u64) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        leases: vec![Lease {
            id: lease,
            term: lease >> LeaseId::MINTED_UNDER,
            kind: LeaseKind::Credit.into(),
            side: Side::Decode.into(),
            session_key: 10,
            dispatch_ttl_ms: 10_000,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: prefill,
                dp_rank: 0,
                pair: Some(Pair {
                    decode_id: decode,
                    decode_dp_rank: 1,
                }),
            }],
        })),
        ..Decision::default()
    })
}

fn hello_leases(link: &Link) -> (u32, Vec<LeaseAssertion>) {
    let frames = link.shared.hello(GATEWAY, WELCOME_TERM, PAGED_FROM);
    let Some(gateway_frame::Frame::Hello(hello)) = frames.first().and_then(|f| f.frame.as_ref())
    else {
        panic!("hello frame missing");
    };
    let listed = frames
        .iter()
        .skip(1)
        .filter_map(|frame| match &frame.frame {
            Some(gateway_frame::Frame::HelloPage(page)) => Some(page.leases.iter().cloned()),
            _ => None,
        })
        .flatten()
        .collect();
    (hello.lease_count, listed)
}

fn queued_ticket(ticket: u64) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        outcome: Some(decision::Outcome::Queue(Queue {
            ticket,
            max_wait_micros: 1_000_000,
        })),
        ..Decision::default()
    })
}

fn spec_push(generation: u64, body: &[u8]) -> controller_frame::Frame {
    controller_frame::Frame::Spec(SpecPush {
        generation,
        document: body.to_vec(),
        format: "yaml".to_owned(),
        ..SpecPush::default()
    })
}

fn panic_str(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
}

#[test]
fn read_decide_releases_state_lock_before_sending_answer_and_preserves_bookkeeping() {
    block_in_thread("read_decide lease delivery", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let link = peer.link.clone();

        let stands = Arc::new(AtomicBool::new(false));
        let had_mark = Arc::new(AtomicBool::new(false));
        let (stands_w, mark_w, link_w) = (Arc::clone(&stands), Arc::clone(&had_mark), link.clone());
        let (w_state, waker) = fn_waker(move || {
            stands_w.store(link_w.stands(), Ordering::SeqCst);
            mark_w.store(link_w.waits_put_out(77).is_some(), Ordering::SeqCst);
            link_w.lets_go_with(999, gone(999));
        });

        let mut ask = pin!(link.ask(request(1), WAIT));
        assert!(ask
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        let _ = within(peer.requests.next()).await.expect("ask sent");

        peer.answer(1, WELCOME_TERM, picked_single(77, 70));
        within(w_state.done.notified()).await;
        let (got, _) = within(ask).await.expect("decision delivered");
        assert_eq!(got.leases[0].id, 77);
        assert!(w_state.ran.load(Ordering::SeqCst));
        assert!(stands.load(Ordering::SeqCst));
        assert!(
            had_mark.load(Ordering::SeqCst),
            "lease must be entered before waking asker"
        );
        assert!(link.shared.state().leases.contains_key(&77));
        let report = within(peer.reports.next())
            .await
            .expect("waker frame queued");
        assert_eq!(report.frame, Some(gone(999)));

        // Ticket delivery: hello.resume must already be false inside the synchronous waker.
        let hello_resume = Arc::new(Mutex::new(None));
        let (resume_w, link_w) = (Arc::clone(&hello_resume), link.clone());
        let (w_ticket, waker_ticket) = fn_waker(move || {
            let frames = link_w.shared.hello(GATEWAY, WELCOME_TERM, 3);
            if let Some(gateway_frame::Frame::Hello(hello)) =
                frames.first().and_then(|f| f.frame.as_ref())
            {
                *resume_w.lock() = Some(hello.resume);
            }
        });
        let mut ask2 = pin!(link.ask(request(2), WAIT));
        assert!(ask2
            .as_mut()
            .poll(&mut Context::from_waker(&waker_ticket))
            .is_pending());
        let _ = within(peer.requests.next()).await.expect("second ask sent");

        peer.answer(2, WELCOME_TERM, queued_ticket(55));
        within(w_ticket.done.notified()).await;
        let _ = within(ask2).await.expect("ticket delivered");
        assert!(w_ticket.ran.load(Ordering::SeqCst));
        assert_eq!(
            *hello_resume.lock(),
            Some(false),
            "unfiled ticket must be recorded before waking asker"
        );

        // Busy delivery must also run with Shared::state unlocked.
        let busy_stands = Arc::new(AtomicBool::new(false));
        let (busy_w, link_w) = (Arc::clone(&busy_stands), link.clone());
        let (w_busy, waker_busy) = fn_waker(move || {
            busy_w.store(link_w.stands(), Ordering::SeqCst);
        });
        let mut ask3 = pin!(link.ask(request(3), WAIT));
        assert!(ask3
            .as_mut()
            .poll(&mut Context::from_waker(&waker_busy))
            .is_pending());
        let _ = within(peer.requests.next()).await.expect("third ask sent");

        peer.answer(
            3,
            WELCOME_TERM,
            decide_answer::Answer::Busy(Busy::default()),
        );
        within(w_busy.done.notified()).await;
        assert!(matches!(
            within(ask3).await,
            Err(DecisionUnavailable::Busy(_))
        ));
        assert!(w_busy.ran.load(Ordering::SeqCst));
        assert!(busy_stands.load(Ordering::SeqCst));
    });
}

#[test]
fn read_decide_closed_receiver_and_waker_completion_preserve_lease_bookkeeping() {
    block_in_thread(
        "read_decide closed receiver and waker completion",
        || async {
            // Lease half: close both receiver and report queue so state.enter is caught before release.
            let mut closed_peer = Peer::speaking(8, 3);
            closed_peer.read_hello().await;
            let closed_link = closed_peer.link.clone();
            let closed_session = closed_link.session().expect("session stands");
            let mut pending = closed_link
                .shared
                .begin(request(1), None, 0)
                .expect("pending ask queued");
            let _ = within(closed_peer.requests.next()).await.expect("ask sent");
            pending.answer.close();
            closed_peer.reports = Box::pin(tokio_stream::empty());

            let hook_ran = Arc::new(AtomicBool::new(false));
            let entered_before_send = Arc::new(AtomicBool::new(false));
            let (ran_h, entered_h, link_h) = (
                Arc::clone(&hook_ran),
                Arc::clone(&entered_before_send),
                closed_link.clone(),
            );
            let _clear = session::test_hook::on_before_decide_send(move || {
                ran_h.store(true, Ordering::SeqCst);
                entered_h.store(
                    link_h.shared.state().leases.contains_key(&88),
                    Ordering::SeqCst,
                );
            });
            closed_link.shared.read_decide(
                closed_session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_single(88, 70)),
                    encode: None,
                },
            );
            assert!(hook_ran.load(Ordering::SeqCst));
            assert!(
                !entered_before_send.load(Ordering::SeqCst),
                "closed receiver must skip state.enter before send"
            );
            assert!(
                !closed_link.shared.state().leases.contains_key(&88),
                "closed receiver must not record lease"
            );
            drop(pending);
            {
                let state = closed_link.shared.state();
                assert!(
                    state.open.as_ref().expect("open").pending.is_empty(),
                    "pending entry cleaned up on Pending::drop"
                );
                assert_eq!(state.line.len(), 1, "late decision queued exactly once");
                assert_eq!(
                    state
                        .line
                        .front()
                        .map(|(_, frame, single)| (frame, *single)),
                    Some((
                        &release(88, Side::Single, released::Reason::LateDecision),
                        true,
                    ))
                );
            }

            // Ticket half: pre-fill unfiled with TURNS unexpired entries so answered() would set unfiled_until.
            let mut peer = Peer::speaking(8, 3);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");
            {
                let mut state = link.shared.state();
                let until = Instant::now() + Duration::from_secs(60);
                let bound = u64::try_from(TURNS).expect("TURNS fits in u64");
                for i in 0..bound {
                    state.unfiled.push_back((1_000 + i, until));
                }
                assert!(state.unfiled_until.is_none());
            }

            let mut pending_ticket = link
                .shared
                .begin(request(3), None, 0)
                .expect("pending ticket ask queued");
            let _ = within(peer.requests.next()).await.expect("ticket ask sent");
            pending_ticket.answer.close();
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![3],
                    term: WELCOME_TERM,
                    answer: Some(queued_ticket(89)),
                    encode: None,
                },
            );
            {
                let state = link.shared.state();
                assert!(
                    state.unfiled_until.is_none(),
                    "closed receiver must not advance unfiled_until via answered"
                );
                assert_eq!(state.unfiled.len(), TURNS);
                assert!(!state.unfiled.iter().any(|(id, _)| *id == 89));
            }
            drop(pending_ticket);
            let released_ticket = within(peer.reports.next())
                .await
                .expect("late ticket released");
            assert_eq!(
                released_ticket.frame,
                Some(gateway_frame::Frame::Released(Released {
                    what: Some(released::What::Ticket(89)),
                    reason: released::Reason::LateDecision.into(),
                    side: Side::Unspecified.into(),
                }))
            );
            assert!(
                poll(pin!(peer.reports.next())).is_pending(),
                "late ticket must be released exactly once"
            );

            // Synchronous waker reporting Completed(91) must see entered lease and remove it cleanly.
            let link_w = link.clone();
            let (w_done, waker_done) = fn_waker(move || {
                link_w.queue_frame(completed(91));
            });
            let mut ask = pin!(link.ask(request(2), WAIT));
            assert!(ask
                .as_mut()
                .poll(&mut Context::from_waker(&waker_done))
                .is_pending());
            let _ = within(peer.requests.next()).await.expect("second ask sent");

            peer.answer(2, WELCOME_TERM, picked_single(91, 70));
            within(w_done.done.notified()).await;
            let _ = within(ask).await.expect("decision delivered");
            assert!(w_done.ran.load(Ordering::SeqCst));
            assert!(
                !link.shared.state().leases.contains_key(&91),
                "completed lease reported inside waker must not linger as zombie"
            );
            let report = within(peer.reports.next()).await.expect("completed report");
            assert_eq!(report.frame, Some(completed(91)));
        },
    );
}

#[test]
fn read_decide_failed_send_rolls_back_provisional_lease_when_reports_closed() {
    block_in_thread(
        "read_decide failed send rolls back provisional lease",
        || async {
            // Single lease: Pending::drop closes receiver between is_closed() and send() with closed reports.
            let mut peer = Peer::speaking(8, 3);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");
            let pending = link
                .shared
                .begin_kept(request(1), None, 0)
                .expect("pending ask queued");
            let _ = within(peer.requests.next()).await.expect("ask sent");
            peer.reports = Box::pin(tokio_stream::empty());

            let hook_ran = Arc::new(AtomicBool::new(false));
            let seen_entered = Arc::new(AtomicBool::new(false));
            let (ran_h, entered_h, link_h) = (
                Arc::clone(&hook_ran),
                Arc::clone(&seen_entered),
                link.clone(),
            );
            let _clear = session::test_hook::on_before_decide_send(move || {
                ran_h.store(true, Ordering::SeqCst);
                entered_h.store(
                    link_h.shared.state().leases.contains_key(&88),
                    Ordering::SeqCst,
                );
                drop(pending);
            });
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_single(88, 70)),
                    encode: None,
                },
            );
            assert!(hook_ran.load(Ordering::SeqCst));
            assert!(seen_entered.load(Ordering::SeqCst));
            {
                let state = link.shared.state();
                assert!(
                    !state.leases.contains_key(&88),
                    "failed delivery must roll back provisional lease even with closed reports"
                );
                assert_eq!(state.line.len(), 1);
                assert_eq!(
                    state
                        .line
                        .front()
                        .map(|(_, frame, single)| (frame, *single)),
                    Some((
                        &release(88, Side::Single, released::Reason::LateDecision),
                        true,
                    ))
                );
            }
            let frames = link.shared.hello(GATEWAY, WELCOME_TERM, 3);
            let Some(gateway_frame::Frame::Hello(hello)) =
                frames.first().and_then(|f| f.frame.as_ref())
            else {
                panic!("hello frame missing");
            };
            assert_eq!(hello.lease_count, 0);
            assert!(
                hello.resume,
                "empty-hello ticket cleanup must stay enabled after failed delivery"
            );

            // Paired prefill+decode lease through the same race.
            let mut pair_peer = Peer::speaking(8, 3);
            pair_peer.read_hello().await;
            let pair_link = pair_peer.link.clone();
            let pair_session = pair_link.session().expect("session stands");
            let pair_pending = pair_link
                .shared
                .begin_kept(request(2), None, 0)
                .expect("pending pair ask queued");
            let _ = within(pair_peer.requests.next())
                .await
                .expect("pair ask sent");
            pair_peer.reports = Box::pin(tokio_stream::empty());

            let pair_entered = Arc::new(AtomicBool::new(false));
            let (entered_h, link_h) = (Arc::clone(&pair_entered), pair_link.clone());
            let _clear_pair = session::test_hook::on_before_decide_send(move || {
                let state = link_h.shared.state();
                entered_h.store(
                    state.leases.contains_key(&90) && state.decodes.contains_key(&90),
                    Ordering::SeqCst,
                );
                drop(state);
                drop(pair_pending);
            });
            pair_link.shared.read_decide(
                pair_session,
                DecideAnswer {
                    request_id: vec![2],
                    term: WELCOME_TERM,
                    answer: Some(picked_pair(90, 70, 80)),
                    encode: None,
                },
            );
            assert!(pair_entered.load(Ordering::SeqCst));
            {
                let state = pair_link.shared.state();
                assert!(!state.leases.contains_key(&90));
                assert!(!state.decodes.contains_key(&90));
                assert_eq!(state.line.len(), 1);
                assert_eq!(
                    state.line.front().map(|(_, frame, _)| frame),
                    Some(&release(
                        90,
                        Side::Unspecified,
                        released::Reason::LateDecision
                    ))
                );
            }
            let pair_frames = pair_link.shared.hello(GATEWAY, WELCOME_TERM, 3);
            let Some(gateway_frame::Frame::Hello(pair_hello)) =
                pair_frames.first().and_then(|f| f.frame.as_ref())
            else {
                panic!("pair hello frame missing");
            };
            assert_eq!(pair_hello.lease_count, 0);
            assert!(pair_hello.resume);
        },
    );
}

#[test]
fn late_decode_of_reply_with_closed_reports_preserves_pair_decode_on_hello() {
    block_in_thread(
        "late decode_of reply preserves pair decode on hello",
        || async {
            // Timed-out decode_of (`deliver == false`) with dispatched prefill and closed reports.
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");

            let pair_pending = link
                .shared
                .begin_kept(request(1), None, 0)
                .expect("pair ask queued");
            let _ = within(peer.requests.next()).await.expect("pair ask sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(91, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_pending.wait())
                .await
                .expect("prefill pair delivered");
            link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 91,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(peer.reports.next())
                .await
                .expect("prefill dispatch reported");

            let decode_pending = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(91),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("decode_of ask queued");
            let _ = within(peer.requests.next())
                .await
                .expect("decode_of ask sent");
            drop(decode_pending);
            peer.reports = Box::pin(tokio_stream::empty());

            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![2],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(91, 70, 82)),
                    encode: None,
                },
            );

            {
                let state = link.shared.state();
                assert!(state.leases.contains_key(&91), "dispatched prefill kept");
                assert!(
                    state.decodes.contains_key(&91),
                    "late decode_of must not strip pair decode while release waits in line"
                );
                assert_eq!(state.line.len(), 1);
                assert_eq!(
                    state
                        .line
                        .front()
                        .map(|(_, frame, single)| (frame, *single)),
                    Some((
                        &release(91, Side::Decode, released::Reason::LateDecision),
                        false,
                    ))
                );
            }
            let (count, listed) = hello_leases(&link);
            assert_eq!(count, 2, "hello must list both prefill and decode sides");
            assert_eq!(listed.len(), 2);
            let prefill = listed
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Prefill))
                .expect("prefill listed");
            let decode = listed
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("decode listed");
            assert_eq!(
                (
                    prefill.worker_id,
                    prefill.dispatched,
                    prefill.lease.as_ref().map(Lease::kind),
                ),
                (70, true, Some(LeaseKind::Credit))
            );
            assert_eq!(
                (
                    decode.worker_id,
                    decode.dispatched,
                    decode.chosen,
                    decode.lease.as_ref().map(Lease::kind),
                ),
                (80, false, true, Some(LeaseKind::Credit))
            );

            // Raced Pending::drop between is_closed() and send() on decode_of also keeps decode.
            let mut raced_peer = Peer::speaking(8, PAGED_FROM);
            raced_peer.read_hello().await;
            let raced_link = raced_peer.link.clone();
            let raced_session = raced_link.session().expect("session stands");

            let pair_pending = raced_link
                .shared
                .begin_kept(request(3), None, 0)
                .expect("pair ask queued");
            let _ = within(raced_peer.requests.next())
                .await
                .expect("pair ask sent");
            raced_link.shared.read_decide(
                raced_session,
                DecideAnswer {
                    request_id: vec![3],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(92, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_pending.wait())
                .await
                .expect("prefill pair delivered");
            raced_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 92,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(raced_peer.reports.next())
                .await
                .expect("prefill dispatch reported");

            let raced_decode = raced_link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(92),
                        ..request(4)
                    },
                    None,
                    0,
                )
                .expect("decode_of ask queued");
            let _ = within(raced_peer.requests.next())
                .await
                .expect("decode_of ask sent");
            raced_peer.reports = Box::pin(tokio_stream::empty());

            let _clear = session::test_hook::on_before_decide_send(move || {
                drop(raced_decode);
            });
            raced_link.shared.read_decide(
                raced_session,
                DecideAnswer {
                    request_id: vec![4],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(92, 70, 82)),
                    encode: None,
                },
            );

            {
                let state = raced_link.shared.state();
                assert!(state.leases.contains_key(&92));
                assert!(
                    state.decodes.contains_key(&92),
                    "raced decode_of send failure must keep pair decode while release waits in line"
                );
                assert_eq!(state.line.len(), 1);
                assert_eq!(
                    state
                        .line
                        .front()
                        .map(|(_, frame, single)| (frame, *single)),
                    Some((
                        &release(92, Side::Decode, released::Reason::LateDecision),
                        false,
                    ))
                );
            }
            let (raced_count, raced_listed) = hello_leases(&raced_link);
            assert_eq!(raced_count, 2);
            assert_eq!(raced_listed.len(), 2);
            let raced_prefill = raced_listed
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Prefill))
                .expect("prefill listed");
            let raced_decode = raced_listed
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("decode listed");
            assert_eq!(
                (
                    raced_prefill.worker_id,
                    raced_prefill.dispatched,
                    raced_prefill.lease.as_ref().map(Lease::kind),
                ),
                (70, true, Some(LeaseKind::Credit))
            );
            assert_eq!(
                (
                    raced_decode.worker_id,
                    raced_decode.dispatched,
                    raced_decode.chosen,
                    raced_decode.request_id.as_slice(),
                    raced_decode
                        .lease
                        .as_ref()
                        .map(|l| (l.kind(), l.session_key)),
                ),
                (80, false, true, &[3u8][..], Some((LeaseKind::Credit, 0)))
            );
        },
    );
}

#[test]
fn raced_decode_of_rollback_skips_superseded_and_reconciles_ended_prefill() {
    block_in_thread(
        "raced decode_of rollback guards superseding retry and ended prefill",
        || async {
            // Superseding retry (`again: true`) after redial with writable reports must not be
            // overwritten or ended by the stale session's failed delivery.
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");

            let pair_pending = link
                .shared
                .begin_kept(request(1), None, 0)
                .expect("pair ask queued");
            let _ = within(peer.requests.next()).await.expect("pair ask sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(93, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_pending.wait())
                .await
                .expect("prefill pair delivered");
            link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 93,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(peer.reports.next())
                .await
                .expect("prefill dispatch reported");

            let raced_decode = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(93),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("decode_of ask queued");
            let _ = within(peer.requests.next())
                .await
                .expect("decode_of ask sent");

            let peer_slot = Rc::new(RefCell::new(Some(peer)));
            let old_slot = Rc::new(RefCell::new(None));
            let retry_slot = Rc::new(RefCell::new(None));
            let peer_hook = Rc::clone(&peer_slot);
            let old_hook = Rc::clone(&old_slot);
            let retry_hook = Rc::clone(&retry_slot);
            let link_hook = link.clone();
            let _clear = session::test_hook::on_before_decide_send(move || {
                drop(raced_decode);
                let mut peer_ref = peer_hook.borrow_mut();
                let peer_mut = peer_ref.as_mut().expect("peer stands");
                *old_hook.borrow_mut() = Some(peer_mut.redial_speaking(8, PAGED_FROM));
                let next_session = link_hook.session().expect("replacement session stands");
                assert_ne!(next_session, session);
                let retry = link_hook
                    .shared
                    .begin_kept(
                        DecideRequest {
                            decode_of: Some(93),
                            again: true,
                            ..request(2)
                        },
                        None,
                        0,
                    )
                    .expect("retry decode_of queued");
                link_hook.shared.read_decide(
                    next_session,
                    DecideAnswer {
                        request_id: vec![2],
                        term: WELCOME_TERM,
                        answer: Some(picked_decode_call(93, 70, 84)),
                        encode: None,
                    },
                );
                *retry_hook.borrow_mut() = Some(retry);
            });
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![2],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(93, 70, 82)),
                    encode: None,
                },
            );
            drop(old_slot.borrow_mut().take());
            let mut next_peer = peer_slot.borrow_mut().take().expect("replacement peer");
            let retry = retry_slot.borrow_mut().take().expect("retry installed");
            let _ = within(retry.wait()).await.expect("retry delivered");
            // Drain replacement Hello and its page; no stale Released may follow.
            let _ = within(next_peer.reports.next())
                .await
                .expect("replacement hello");
            let page = within(next_peer.reports.next())
                .await
                .expect("replacement hello page");
            let Some(gateway_frame::Frame::HelloPage(redial_page)) = page.frame else {
                panic!("expected HelloPage, got {page:?}");
            };
            let redial_decode = redial_page
                .leases
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("redial page lists decode");
            assert_eq!(
                (
                    redial_decode.worker_id,
                    redial_decode.dispatched,
                    redial_decode.chosen
                ),
                (80, false, true),
                "redial HelloPage must restore chosen decode 80 before snapshotting"
            );
            assert!(
                poll(pin!(next_peer.reports.next())).is_pending(),
                "stale decode_of failure must not send Released on replacement session"
            );
            assert!(link.shared.state().line.is_empty());
            let (count, listed) = hello_leases(&link);
            assert_eq!(count, 2);
            let decode = listed
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("retry decode stays listed");
            assert_eq!(
                (
                    decode.worker_id,
                    decode.dispatched,
                    decode.chosen,
                    decode.request_id.as_slice(),
                    decode.lease.as_ref().map(|l| (l.kind(), l.session_key)),
                ),
                (84, false, false, &[2u8][..], Some((LeaseKind::Credit, 10)))
            );

            // An in-flight `again: true` retry after redial (taken_back ran, answer not yet back)
            // must also suppress the stale release.
            let mut flight_peer = Peer::speaking(8, PAGED_FROM);
            flight_peer.read_hello().await;
            let flight_link = flight_peer.link.clone();
            let flight_session = flight_link.session().expect("session stands");
            let pair_pending = flight_link
                .shared
                .begin_kept(request(10), None, 0)
                .expect("pair ask queued");
            let _ = within(flight_peer.requests.next()).await.expect("pair ask");
            flight_link.shared.read_decide(
                flight_session,
                DecideAnswer {
                    request_id: vec![10],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(95, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_pending.wait()).await.expect("pair delivered");
            flight_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 95,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(flight_peer.reports.next()).await.expect("dispatch");
            let raced_flight = flight_link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(95),
                        ..request(11)
                    },
                    None,
                    0,
                )
                .expect("decode_of queued");
            let _ = within(flight_peer.requests.next())
                .await
                .expect("decode_of sent");
            let f_peer_slot = Rc::new(RefCell::new(Some(flight_peer)));
            let f_old_slot = Rc::new(RefCell::new(None));
            let f_retry_slot = Rc::new(RefCell::new(None));
            let f_peer_hook = Rc::clone(&f_peer_slot);
            let f_old_hook = Rc::clone(&f_old_slot);
            let f_retry_hook = Rc::clone(&f_retry_slot);
            let f_link_hook = flight_link.clone();
            let _clear = session::test_hook::on_before_decide_send(move || {
                drop(raced_flight);
                let mut peer_ref = f_peer_hook.borrow_mut();
                let peer_mut = peer_ref.as_mut().expect("peer stands");
                *f_old_hook.borrow_mut() = Some(peer_mut.redial_speaking(8, PAGED_FROM));
                let retry = f_link_hook
                    .shared
                    .begin_kept(
                        DecideRequest {
                            decode_of: Some(95),
                            again: true,
                            ..request(11)
                        },
                        None,
                        0,
                    )
                    .expect("in-flight retry queued");
                *f_retry_hook.borrow_mut() = Some(retry);
            });
            flight_link.shared.read_decide(
                flight_session,
                DecideAnswer {
                    request_id: vec![11],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(95, 70, 82)),
                    encode: None,
                },
            );
            drop(f_old_slot.borrow_mut().take());
            let mut next_flight = f_peer_slot.borrow_mut().take().expect("replacement peer");
            let _retry_in_flight = f_retry_slot.borrow_mut().take().expect("retry in flight");
            let _ = within(next_flight.reports.next()).await.expect("hello");
            let flight_page = within(next_flight.reports.next()).await.expect("page");
            let Some(gateway_frame::Frame::HelloPage(flight_hello_page)) = flight_page.frame else {
                panic!("expected HelloPage, got {flight_page:?}");
            };
            let flight_redial_decode = flight_hello_page
                .leases
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("in-flight redial page lists decode");
            assert_eq!(
                (
                    flight_redial_decode.worker_id,
                    flight_redial_decode.dispatched,
                    flight_redial_decode.chosen,
                ),
                (80, false, true),
                "redial HelloPage must list restored chosen decode 80, not cancelled 82"
            );
            assert!(
                poll(pin!(next_flight.reports.next())).is_pending(),
                "stale decode_of must not release an in-flight again retry"
            );
            assert!(flight_link.shared.state().line.is_empty());
            let (f_count, f_listed) = hello_leases(&flight_link);
            assert_eq!(f_count, 2);
            let f_decode = f_listed
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("chosen decode stays while again is in flight");
            assert_eq!((f_decode.worker_id, f_decode.chosen), (80, true));

            // Prefill completing while unlocked with reports open removes decode immediately and
            // reports only Side::Decode (no whole-pair double release).
            let mut open_peer = Peer::speaking(8, PAGED_FROM);
            open_peer.read_hello().await;
            let open_link = open_peer.link.clone();
            let open_session = open_link.session().expect("session stands");
            let pair_pending = open_link
                .shared
                .begin_kept(request(12), None, 0)
                .expect("pair queued");
            let _ = within(open_peer.requests.next()).await.expect("pair sent");
            open_link.shared.read_decide(
                open_session,
                DecideAnswer {
                    request_id: vec![12],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(96, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_pending.wait()).await.expect("pair delivered");
            let open_wait = open_link.waits_put_out(96).expect("pair wait");
            open_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 96,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(open_peer.reports.next()).await.expect("dispatch");
            let raced_open = open_link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(96),
                        ..request(13)
                    },
                    None,
                    0,
                )
                .expect("decode_of queued");
            let _ = within(open_peer.requests.next()).await.expect("decode_of");
            let open_hook = open_link.clone();
            let _clear = session::test_hook::on_before_decide_send(move || {
                drop(raced_open);
                open_hook.queue_frame(gateway_frame::Frame::Completed(Completed {
                    lease_id: 96,
                    side: Side::Prefill.into(),
                    ..Completed::default()
                }));
            });
            open_link.shared.read_decide(
                open_session,
                DecideAnswer {
                    request_id: vec![13],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(96, 70, 82)),
                    encode: None,
                },
            );
            assert!(!open_link.shared.state().leases.contains_key(&96));
            assert!(!open_link.shared.state().decodes.contains_key(&96));
            assert!(open_link.shared.state().line.is_empty());
            assert!(!open_wait.put_out());
            assert_eq!(hello_leases(&open_link), (0, Vec::new()));
            let completed_frame = within(open_peer.reports.next())
                .await
                .expect("prefill completion");
            assert_eq!(
                completed_frame.frame,
                Some(gateway_frame::Frame::Completed(Completed {
                    lease_id: 96,
                    side: Side::Prefill.into(),
                    ..Completed::default()
                }))
            );
            let released_frame = within(open_peer.reports.next())
                .await
                .expect("decode release");
            assert_eq!(
                released_frame.frame,
                Some(release(96, Side::Decode, released::Reason::LateDecision))
            );

            // Prefill completing while unlocked before reports close (unread Completed dropped by
            // hand_back) with a ticket held keeps the restored decode listed while its release
            // waits in `line` so the next Hello still pages a pair, then removes it on redial.
            let mut end_peer = Peer::speaking(8, PAGED_FROM);
            end_peer.read_hello().await;
            let end_link = end_peer.link.clone();
            let end_session = end_link.session().expect("session stands");

            let pair_pending = end_link
                .shared
                .begin_kept(request(3), None, 0)
                .expect("pair ask queued");
            let _ = within(end_peer.requests.next())
                .await
                .expect("pair ask sent");
            end_link.shared.read_decide(
                end_session,
                DecideAnswer {
                    request_id: vec![3],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(94, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_pending.wait())
                .await
                .expect("prefill pair delivered");
            let ticket_pending = end_link
                .shared
                .begin_kept(request(14), None, 0)
                .expect("ticket ask queued");
            let _ = within(end_peer.requests.next())
                .await
                .expect("ticket ask sent");
            end_link.shared.read_decide(
                end_session,
                DecideAnswer {
                    request_id: vec![14],
                    term: WELCOME_TERM,
                    answer: Some(queued_ticket(500)),
                    encode: None,
                },
            );
            let _ = within(ticket_pending.wait())
                .await
                .expect("ticket delivered");
            let wait = end_link.waits_put_out(94).expect("pair wait stands");
            end_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 94,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(end_peer.reports.next())
                .await
                .expect("prefill dispatch reported");
            // Age the chosen decode past REMEMBERED_FOR to prove rollback dates it anew.
            if let Some(aged) = Instant::now().checked_sub(REMEMBERED_FOR + Duration::from_secs(30))
            {
                end_link
                    .shared
                    .state()
                    .decodes
                    .get_mut(&94)
                    .expect("decode")
                    .side
                    .made = aged;
            }

            let raced_decode = end_link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(94),
                        ..request(4)
                    },
                    None,
                    0,
                )
                .expect("decode_of ask queued");
            let _ = within(end_peer.requests.next())
                .await
                .expect("decode_of ask sent");
            let reports = mem::replace(&mut end_peer.reports, Box::pin(tokio_stream::empty()));
            let end_hook = end_link.clone();
            let _clear = session::test_hook::on_before_decide_send(move || {
                drop(raced_decode);
                end_hook.queue_frame(gateway_frame::Frame::Completed(Completed {
                    lease_id: 94,
                    side: Side::Prefill.into(),
                    ..Completed::default()
                }));
                drop(reports);
            });
            end_link.shared.read_decide(
                end_session,
                DecideAnswer {
                    request_id: vec![4],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(94, 70, 82)),
                    encode: None,
                },
            );
            {
                let state = end_link.shared.state();
                assert!(!state.leases.contains_key(&94));
                assert!(
                    state.decodes.contains_key(&94),
                    "restored decode stays listed while its release waits in line"
                );
                assert_eq!(state.line.len(), 1);
            }
            assert!(!wait.put_out(), "wait mark ends when release joins line");
            let frames = end_link.shared.hello(GATEWAY, WELCOME_TERM, PAGED_FROM);
            let Some(gateway_frame::Frame::Hello(hello)) =
                frames.first().and_then(|f| f.frame.as_ref())
            else {
                panic!("hello frame missing");
            };
            assert!(!hello.resume, "held ticket suppresses Hello.resume");
            let (count, listed) = hello_leases(&end_link);
            assert_eq!(
                count, 1,
                "hello still pages a pair side so unlisted prefill frees"
            );
            assert_eq!(listed.len(), 1);
            assert_eq!(
                (
                    listed[0].worker_id,
                    listed[0].dispatched,
                    listed[0].chosen,
                    listed[0].lease.as_ref().map(|l| (l.side(), l.kind())),
                ),
                (80, false, true, Some((Side::Decode, LeaseKind::Credit)))
            );

            let _old = end_peer.redial_speaking(8, PAGED_FROM);
            let _ = within(end_peer.reports.next()).await.expect("redial hello");
            let _ = within(end_peer.reports.next()).await.expect("redial page");
            let replayed = within(end_peer.reports.next())
                .await
                .expect("replayed decode release");
            assert_eq!(
                replayed.frame,
                Some(release(94, Side::Decode, released::Reason::LateDecision))
            );
            assert!(end_link.shared.state().leases.is_empty());
            assert!(end_link.shared.state().decodes.is_empty());
            assert!(end_link.shared.state().line.is_empty());
            assert_eq!(hello_leases(&end_link), (0, Vec::new()));
        },
    );
}

#[cfg(feature = "controller")]
#[tokio::test]
async fn raced_decode_of_ended_prefill_redial_with_ticket_frees_controller_pair() {
    use std::net::{Ipv4Addr, SocketAddr};

    use tokio::sync::oneshot;
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::{metadata::AsciiMetadataValue, Request};

    use crate::{
        engine::{
            decision::{Pair as EnginePair, Target as EngineTarget, Targets},
            sticky_sessions::SessionVerdict,
            view::{fingerprint, Session as EngineSession, WorkerId},
        },
        service::{
            client::hello,
            controller::{
                Config, Controller, Listener, Scope, State as ControllerState, PRINCIPAL_ENTRY,
            },
        },
        store::{
            DecodeMark, DecodeSide, GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord,
        },
        tracking::lease::{
            Dispatch, Lease as TrackedLease, LeaseKind as TrackedKind, Side as TrackedSide,
        },
    };

    let loopback = || SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let mut cfg = Config::of(
        "test-controller".to_owned(),
        vec![
            Listener::of("gateway".to_owned(), loopback(), vec![Scope::Gateway], None),
            Listener::of("control".to_owned(), loopback(), vec![Scope::Control], None),
            Listener::of(
                "replication".to_owned(),
                loopback(),
                vec![Scope::Replication],
                None,
            ),
        ],
        loopback(),
    );
    cfg.shutdown_settle = Duration::from_millis(50);
    cfg.shutdown_grace = Duration::from_secs(5);
    cfg.decide_shards = 1;

    let mut controller = Controller::bind(cfg).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let store = controller.store();
    let gateway = GatewayId(fingerprint(GATEWAY.as_bytes()));

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });

    let probe = async {
        assert_eq!(
            readiness.wait_for(ControllerState::Leader).await,
            Some(ControllerState::Leader)
        );
        let addr = addresses.of(Scope::Gateway).expect("gateway listener");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let stating = |stream: ReceiverStream<GatewayFrame>| {
            let mut req = Request::new(stream);
            req.metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(GATEWAY));
            req
        };

        // Open initial session to learn leading term and establish gateway seat.
        let (first_tx, first_rx) = mpsc::channel(8);
        let mut first_in = client
            .session(stating(ReceiverStream::new(first_rx)))
            .await
            .expect("first session")
            .into_inner();
        let initial_hello = hello(GATEWAY, 0, 0, Vec::new());
        first_tx.send(initial_hello).await.expect("send hello");
        let welcome_frame = within(first_in.message())
            .await
            .expect("welcome ok")
            .expect("welcome frame");
        let leading = welcome_frame.term;
        assert!(matches!(
            welcome_frame.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));

        // File pair on controller: Prefill 70 dispatched, Decode 82 issued by decode_of call.
        let lease_id = (leading << LeaseId::MINTED_UNDER) | 94;
        let now = StdInstant::now();
        let mut chosen_targets = Targets::new();
        chosen_targets.push(EngineTarget {
            id: WorkerId(70),
            dp_rank: 0,
            pair: Some(EnginePair {
                decode_id: WorkerId(80),
                decode_dp_rank: 1,
                ..EnginePair::default()
            }),
            ..EngineTarget::default()
        });
        let prefill_record = LeaseRecord {
            lease: TrackedLease {
                id: LeaseId(lease_id),
                kind: TrackedKind::Credit,
                side: TrackedSide::Prefill,
                booked: WorkerId(70),
                ..TrackedLease::default()
            },
            gateway,
            request: 3,
            target: WorkerId(70),
            picked: PickRecord::of(&chosen_targets),
            decode: Some(DecodeMark),
            untold: false,
            term: leading,
            issued_at: now,
            dispatch_deadline: now + Duration::from_secs(600),
            state: LeaseState::ISSUED,
        };
        let chosen_decode = DecodeSide {
            target: WorkerId(80),
            picked: PickRecord::of_decodes(&chosen_targets),
            session: EngineSession::NONE,
            session_verdict: SessionVerdict::None,
            state: LeaseState::Chosen,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_pair(prefill_record, chosen_decode)
            .expect("issue pair");
        assert!(store.dispatched(
            gateway,
            LeaseId(lease_id),
            Dispatch {
                target_index: 0,
                side: TrackedSide::Prefill,
                ..Dispatch::default()
            },
            now,
        ));
        let mut called_targets = Targets::new();
        called_targets.push(EngineTarget {
            id: WorkerId(70),
            dp_rank: 0,
            pair: Some(EnginePair {
                decode_id: WorkerId(82),
                decode_dp_rank: 1,
                ..EnginePair::default()
            }),
            ..EngineTarget::default()
        });
        let issued_decode = DecodeSide {
            target: WorkerId(82),
            picked: PickRecord::of_decodes(&called_targets),
            session: EngineSession::from_raw(10),
            session_verdict: SessionVerdict::None,
            state: LeaseState::ISSUED,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_decode(gateway, LeaseId(lease_id), issued_decode, now)
            .expect("issue decode");
        assert_eq!(MemoryStore::live(&store, gateway), 1);
        assert_eq!(
            store.dispatched_sides(gateway, true),
            vec![(LeaseId(lease_id), Some(TrackedSide::Prefill))]
        );

        // Drop first session so controller enters grace period.
        drop(first_tx);
        drop(first_in);

        // Reproduce the gateway race: ticket held (`Hello.resume == false`), unread Prefill
        // Completed dropped by `hand_back`, and `decode_of` send failing after `enter`.
        let mut peer = Peer::speaking(8, PAGED_FROM);
        peer.read_hello().await;
        let link = peer.link.clone();
        let link_session = link.session().expect("session stands");

        let pair_pending = link
            .shared
            .begin_kept(request(3), None, 0)
            .expect("pair queued");
        let _ = within(peer.requests.next()).await.expect("pair sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![3],
                term: WELCOME_TERM,
                answer: Some(picked_prefill_with_chosen_decode(lease_id, 70, 80)),
                encode: None,
            },
        );
        let _ = within(pair_pending.wait()).await.expect("pair delivered");
        let ticket_pending = link
            .shared
            .begin_kept(request(4), None, 0)
            .expect("ticket queued");
        let _ = within(peer.requests.next()).await.expect("ticket sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![4],
                term: WELCOME_TERM,
                answer: Some(queued_ticket(500)),
                encode: None,
            },
        );
        let _ = within(ticket_pending.wait())
            .await
            .expect("ticket delivered");
        link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(peer.reports.next()).await.expect("dispatch");
        let raced_decode = link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(lease_id),
                    ..request(5)
                },
                None,
                0,
            )
            .expect("decode_of queued");
        let _ = within(peer.requests.next()).await.expect("decode_of sent");
        let reports = mem::replace(&mut peer.reports, Box::pin(tokio_stream::empty()));
        let hook_link = link.clone();
        let _clear = session::test_hook::on_before_decide_send(move || {
            drop(raced_decode);
            hook_link.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id,
                side: Side::Prefill.into(),
                ..Completed::default()
            }));
            drop(reports);
        });
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![5],
                term: WELCOME_TERM,
                answer: Some(picked_decode_call(lease_id, 70, 82)),
                encode: None,
            },
        );

        // Redial within grace to the real controller using the link's actual Hello + pages
        // and replayed line frames.
        let _old = peer.redial_speaking(8, PAGED_FROM);
        let (second_tx, second_rx) = mpsc::channel(16);
        let mut second_in = client
            .session(stating(ReceiverStream::new(second_rx)))
            .await
            .expect("second session")
            .into_inner();
        let first_frame = within(peer.reports.next()).await.expect("redial hello");
        let Some(gateway_frame::Frame::Hello(ref said_hello)) = first_frame.frame else {
            panic!("expected Hello, got {first_frame:?}");
        };
        assert!(!said_hello.resume, "ticket 500 keeps Hello.resume false");
        let page_count = usize::from(said_hello.lease_count > 0);
        let mut hello_frame = first_frame;
        hello_frame.term_floor = leading;
        second_tx.send(hello_frame).await.expect("send hello");
        for _ in 0..page_count {
            let mut page = within(peer.reports.next()).await.expect("hello page");
            page.term_floor = leading;
            second_tx.send(page).await.expect("send page");
        }
        let redial_welcome = within(second_in.message())
            .await
            .expect("redial welcome ok")
            .expect("redial welcome frame");
        assert!(matches!(
            redial_welcome.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        assert!(
            store.dispatched_sides(gateway, true).is_empty(),
            "completed prefill must be released across redial even with ticket held"
        );

        let mut replayed = within(peer.reports.next())
            .await
            .expect("replayed decode release");
        replayed.term_floor = leading;
        second_tx.send(replayed).await.expect("send release");
        // Send a second Hello as a barrier: the controller rejects it only after reading the
        // release ahead of it.
        second_tx
            .send(hello(GATEWAY, leading, 0, Vec::new()))
            .await
            .expect("send barrier hello");
        let barrier = within(second_in.message()).await;
        assert_eq!(
            barrier.expect_err("barrier status").code(),
            Code::FailedPrecondition
        );
        wait_applied(&store).await;

        assert_eq!(
            MemoryStore::live(&store, gateway),
            0,
            "pair must not stay booked after redial within grace"
        );
        assert!(store.dispatched_sides(gateway, true).is_empty());
        assert!(link.shared.state().leases.is_empty());
        assert!(link.shared.state().decodes.is_empty());
        assert!(link.shared.state().line.is_empty());

        let _ = stop.send(());
    };

    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean controller stop");
}

#[cfg(feature = "controller")]
#[tokio::test]
async fn cancelled_provisional_decode_of_redial_hello_restores_chosen_on_fresh_controller() {
    use std::{
        io::Write as _,
        net::{Ipv4Addr, SocketAddr},
    };

    use tokio::sync::oneshot;
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::{metadata::AsciiMetadataValue, Request};

    use crate::{
        document::API_VERSION,
        engine::view::{fingerprint, Role, WorkerId},
        service::{
            client::hello,
            controller::{
                Config, Controller, Listener, Scope, State as ControllerState, PRINCIPAL_ENTRY,
            },
            proto::{Phase, RequestFacts},
        },
        store::{GatewayId, MemoryStore, Registrant, WorkerFacts},
    };

    const MODEL: &str = "m";
    const FALLBACK_GW: &str = "gateway-fallback";

    let loopback = || SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let mut cfg = Config::of(
        "fresh-controller".to_owned(),
        vec![
            Listener::of("gateway".to_owned(), loopback(), vec![Scope::Gateway], None),
            Listener::of("control".to_owned(), loopback(), vec![Scope::Control], None),
            Listener::of(
                "replication".to_owned(),
                loopback(),
                vec![Scope::Replication],
                None,
            ),
        ],
        loopback(),
    );
    cfg.shutdown_settle = Duration::from_millis(50);
    cfg.shutdown_grace = Duration::from_secs(5);
    cfg.decide_shards = 1;

    let mut controller = Controller::bind(cfg).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let yaml = format!(
        r#"
apiVersion: {API_VERSION}
profiles:
  p:
    pick: round-robin
  d:
    pick: round-robin
bindings:
  - match: {{ model: "{MODEL}" }}
    plan: pd-pair
    profile: {{ prefill: p, decode: d }}
"#
    );
    let mut spec_file = tempfile::NamedTempFile::new().expect("spec file");
    spec_file.write_all(yaml.as_bytes()).expect("write spec");
    controller
        .spec_file(spec_file.path())
        .await
        .expect("apply pair spec");

    let (store, holder) = (controller.store(), controller.workers());
    let add_worker = |key: &str, role: Role, dp_rank: u16, dp_size: u16| -> WorkerId {
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role,
            models: vec![MODEL.to_owned()],
            dp_rank,
            dp_size,
            ..WorkerFacts::default()
        };
        let id = holder
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert worker")
            .id();
        let revision = holder.read_row(id).expect("row").revision;
        holder.connect_row(&store, id, revision);
        id
    };
    let prefill_w = add_worker("http://p0:8000", Role::Prefill, 0, 1);
    let chosen_w = add_worker("http://d-chosen:8000", Role::Decode, 1, 2);
    let provisional_w = add_worker("http://d-prov:8000", Role::Decode, 1, 2);

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });

    let probe = async {
        assert_eq!(
            readiness.wait_for(ControllerState::Leader).await,
            Some(ControllerState::Leader)
        );
        let addr = addresses.of(Scope::Gateway).expect("gateway listener");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let stating = |gw: &'static str, stream: ReceiverStream<GatewayFrame>| {
            let mut req = Request::new(stream);
            req.metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(gw));
            req
        };
        let stating_decide = |gw: &'static str, stream: ReceiverStream<DecideRequest>| {
            let mut req = Request::new(stream);
            req.metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(gw));
            req
        };

        // Case 1: cancelled provisional decode_of followed by redial + again:true retry.
        // The actual redial HelloPage fed to a fresh controller must restore chosen_w as Chosen
        // so again:true succeeds instead of failing with DecodeNotChosen.
        let retry_lease = (1u64 << LeaseId::MINTED_UNDER) | 93;
        let mut peer = Peer::speaking(8, PAGED_FROM);
        peer.read_hello().await;
        let link = peer.link.clone();
        let session = link.session().expect("session stands");
        let pair_pending = link
            .shared
            .begin_kept(request(1), None, 0)
            .expect("pair queued");
        let _ = within(peer.requests.next()).await.expect("pair sent");
        link.shared.read_decide(
            session,
            DecideAnswer {
                request_id: vec![1],
                term: WELCOME_TERM,
                answer: Some(picked_prefill_with_chosen_decode(
                    retry_lease,
                    prefill_w.0,
                    chosen_w.0,
                )),
                encode: None,
            },
        );
        let _ = within(pair_pending.wait()).await.expect("pair delivered");
        link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id: retry_lease,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(peer.reports.next()).await.expect("dispatch");
        let raced_decode = link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(retry_lease),
                    ..request(2)
                },
                None,
                0,
            )
            .expect("decode_of queued");
        let _ = within(peer.requests.next()).await.expect("decode_of sent");

        let decode_facts = || {
            Some(RequestFacts {
                model: MODEL.to_owned(),
                phase: Phase::Decode.into(),
                budget_micros: 5_000_000,
                ..RequestFacts::default()
            })
        };

        let peer_slot = Rc::new(RefCell::new(Some(peer)));
        let old_slot = Rc::new(RefCell::new(None));
        let retry_slot = Rc::new(RefCell::new(None));
        let (peer_hook, old_hook, retry_hook, link_hook) = (
            Rc::clone(&peer_slot),
            Rc::clone(&old_slot),
            Rc::clone(&retry_slot),
            link.clone(),
        );
        let _clear = session::test_hook::on_before_decide_send(move || {
            drop(raced_decode);
            let mut peer_ref = peer_hook.borrow_mut();
            let peer_mut = peer_ref.as_mut().expect("peer stands");
            *old_hook.borrow_mut() = Some(peer_mut.redial_speaking(8, PAGED_FROM));
            let retry = link_hook
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(retry_lease),
                        again: true,
                        facts: decode_facts(),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("again retry queued");
            *retry_hook.borrow_mut() = Some(retry);
        });
        link.shared.read_decide(
            session,
            DecideAnswer {
                request_id: vec![2],
                term: WELCOME_TERM,
                answer: Some(picked_decode_call(
                    retry_lease,
                    prefill_w.0,
                    provisional_w.0,
                )),
                encode: None,
            },
        );
        drop(old_slot.borrow_mut().take());
        let mut next_peer = peer_slot.borrow_mut().take().expect("replacement peer");
        let _retry = retry_slot.borrow_mut().take().expect("retry in flight");
        let emitted_retry = within(next_peer.requests.next())
            .await
            .expect("emitted retry request");
        assert_eq!(emitted_retry.request_id, vec![2]);
        assert_eq!(emitted_retry.decode_of, Some(retry_lease));
        assert!(emitted_retry.again);

        let mut redial_hello = within(next_peer.reports.next())
            .await
            .expect("redial hello");
        let mut redial_page = within(next_peer.reports.next()).await.expect("redial page");
        assert!(
            poll(pin!(next_peer.reports.next())).is_pending(),
            "stale decode_of must not emit Released after again took it back"
        );
        assert!(link.shared.state().line.is_empty());

        let (fresh_tx, fresh_rx) = mpsc::channel(16);
        let mut fresh_in = client
            .session(stating(GATEWAY, ReceiverStream::new(fresh_rx)))
            .await
            .expect("fresh session")
            .into_inner();
        redial_hello.term_floor = 0;
        redial_page.term_floor = 0;
        fresh_tx.send(redial_hello).await.expect("send hello");
        fresh_tx.send(redial_page).await.expect("send page");
        let welcome_frame = within(fresh_in.message())
            .await
            .expect("welcome ok")
            .expect("welcome frame");
        let leading = welcome_frame.term;
        let Some(controller_frame::Frame::Welcome(welcome)) = welcome_frame.frame else {
            panic!("expected Welcome, got {welcome_frame:?}");
        };
        assert_eq!(welcome.leases_restored, 2);

        let (dec_tx, dec_rx) = mpsc::channel(8);
        let mut dec_in = client
            .decide(stating_decide(GATEWAY, ReceiverStream::new(dec_rx)))
            .await
            .expect("decide stream")
            .into_inner();
        dec_tx
            .send(emitted_retry)
            .await
            .expect("send emitted again decode_of");
        let again_answer = loop {
            let msg = within(dec_in.message())
                .await
                .expect("decide ok")
                .expect("decide frame");
            match msg.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                other => break other,
            }
        };
        // Fresh controller has no prefill row word for a restored pair, so it answers with a
        // lease-free Shed("prefill-gone") Decision (never Busy(DecodeNotChosen)), leaving the
        // decode Chosen on chosen_w so fallback Dispatched(Decode, 0) books chosen_w, not provisional_w.
        assert!(
            matches!(
                again_answer,
                Some(decide_answer::Answer::Decision(ref d)) if d.leases.is_empty()
            ),
            "fresh controller must not fail again:true with DecodeNotChosen on restored chosen decode, got {again_answer:?}"
        );
        let retry_chosen_before = holder.object_of(chosen_w).expect("chosen obj").load();
        let retry_prov_before = holder.object_of(provisional_w).expect("prov obj").load();
        fresh_tx
            .send(GatewayFrame {
                seq: 3,
                term_floor: leading,
                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                    lease_id: retry_lease,
                    target_index: 0,
                    side: Side::Decode.into(),
                    since_decision_micros: 0,
                })),
            })
            .await
            .expect("send retry fallback decode dispatch");
        fresh_tx
            .send(hello(GATEWAY, leading, 0, Vec::new()))
            .await
            .expect("send retry barrier hello");
        let retry_barrier = loop {
            match within(fresh_in.message()).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("fresh session closed before barrier"),
                Err(status) => break status,
            }
        };
        assert_eq!(retry_barrier.code(), Code::FailedPrecondition);
        wait_applied(&store).await;
        let retry_chosen_after = holder.object_of(chosen_w).expect("chosen obj").load();
        let retry_prov_after = holder.object_of(provisional_w).expect("prov obj").load();
        assert_eq!(
            (
                retry_chosen_after - retry_chosen_before,
                retry_prov_after - retry_prov_before,
            ),
            (1, 0),
            "fallback Dispatched(Decode, 0) after again retry must charge chosen_w, not provisional_w"
        );
        drop(dec_tx);
        drop(dec_in);
        drop(fresh_tx);
        drop(fresh_in);

        // Case 2: redial before Pending::drop restores chosen_w before Hello, wakes Pending with
        // Ended without emitting Released(Decode), and auto-marks a post-Ended retry again:true.
        let fallback_lease = (1u64 << LeaseId::MINTED_UNDER) | 94;
        let mut fb_peer = Peer::speaking(8, PAGED_FROM);
        fb_peer.read_hello().await;
        let fb_link = fb_peer.link.clone();
        let fb_session = fb_link.session().expect("session stands");
        let fb_pair = fb_link
            .shared
            .begin_kept(request(10), None, 0)
            .expect("pair queued");
        let _ = within(fb_peer.requests.next()).await.expect("pair sent");
        fb_link.shared.read_decide(
            fb_session,
            DecideAnswer {
                request_id: vec![10],
                term: WELCOME_TERM,
                answer: Some(picked_prefill_with_chosen_decode(
                    fallback_lease,
                    prefill_w.0,
                    chosen_w.0,
                )),
                encode: None,
            },
        );
        let _ = within(fb_pair.wait()).await.expect("pair delivered");
        fb_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id: fallback_lease,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(fb_peer.reports.next()).await.expect("dispatch");
        let fb_pending = fb_link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(fallback_lease),
                    ..request(11)
                },
                None,
                0,
            )
            .expect("decode_of queued");
        let _ = within(fb_peer.requests.next())
            .await
            .expect("decode_of sent");

        let fb_peer_slot = Rc::new(RefCell::new(Some(fb_peer)));
        let fb_old_slot = Rc::new(RefCell::new(None));
        let (fb_peer_hook, fb_old_hook) = (Rc::clone(&fb_peer_slot), Rc::clone(&fb_old_slot));
        let _clear_fb = session::test_hook::on_before_decide_send(move || {
            let mut peer_ref = fb_peer_hook.borrow_mut();
            let peer_mut = peer_ref.as_mut().expect("peer stands");
            *fb_old_hook.borrow_mut() = Some(peer_mut.redial_speaking(8, PAGED_FROM));
        });
        fb_link.shared.read_decide(
            fb_session,
            DecideAnswer {
                request_id: vec![11],
                term: WELCOME_TERM,
                answer: Some(picked_decode_call(
                    fallback_lease,
                    prefill_w.0,
                    provisional_w.0,
                )),
                encode: None,
            },
        );
        drop(fb_old_slot.borrow_mut().take());
        let mut fb_next = fb_peer_slot.borrow_mut().take().expect("replacement peer");
        assert!(
            matches!(within(fb_pending.wait()).await, Err(DecisionUnavailable::Ended)),
            "session-closed provisional replacement must wake Pending with Ended instead of delivering provisional_w"
        );

        let mut fb_hello = within(fb_next.reports.next()).await.expect("fb hello");
        let mut fb_page = within(fb_next.reports.next()).await.expect("fb page");
        assert!(
            poll(pin!(fb_next.reports.next())).is_pending(),
            "session-cancelled provisional decode must not emit Released(Decode) before asker retries"
        );
        assert!(fb_link.shared.state().line.is_empty());

        // Retry only AFTER observing Ended, without manually setting again: true.
        let _fb_retry = fb_link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(fallback_lease),
                    facts: decode_facts(),
                    ..request(11)
                },
                None,
                0,
            )
            .expect("retry queued after Ended");
        let emitted_fb_retry = within(fb_next.requests.next())
            .await
            .expect("emitted fb retry");
        assert_eq!(emitted_fb_retry.request_id, vec![11]);
        assert_eq!(emitted_fb_retry.decode_of, Some(fallback_lease));
        assert!(
            emitted_fb_retry.again,
            "session-cancelled decode ask must be recorded unanswered so same-ID retry sets again:true"
        );

        if let Some(gateway_frame::Frame::Hello(ref mut body)) = fb_hello.frame {
            body.gateway_id = FALLBACK_GW.to_owned();
        }
        let (fb_tx, fb_rx) = mpsc::channel(16);
        let mut fb_in = client
            .session(stating(FALLBACK_GW, ReceiverStream::new(fb_rx)))
            .await
            .expect("fallback session")
            .into_inner();
        fb_hello.term_floor = leading;
        fb_page.term_floor = leading;
        fb_tx.send(fb_hello).await.expect("send fb hello");
        fb_tx.send(fb_page).await.expect("send fb page");
        let fb_welcome = within(fb_in.message())
            .await
            .expect("fb welcome ok")
            .expect("fb welcome frame");
        assert!(matches!(
            fb_welcome.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        let (fb_dec_tx, fb_dec_rx) = mpsc::channel(8);
        let mut fb_dec_in = client
            .decide(stating_decide(FALLBACK_GW, ReceiverStream::new(fb_dec_rx)))
            .await
            .expect("fb decide stream")
            .into_inner();
        fb_dec_tx
            .send(emitted_fb_retry)
            .await
            .expect("send emitted fb retry");
        let fb_again_answer = loop {
            let msg = within(fb_dec_in.message())
                .await
                .expect("fb decide ok")
                .expect("fb decide frame");
            match msg.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                other => break other,
            }
        };
        assert!(
            matches!(
                fb_again_answer,
                Some(decide_answer::Answer::Decision(ref d)) if d.leases.is_empty()
            ),
            "emitted retry after session cancellation must see chosen decode, got {fb_again_answer:?}"
        );

        let chosen_before = holder.object_of(chosen_w).expect("chosen obj").load();
        let prov_before = holder.object_of(provisional_w).expect("prov obj").load();
        fb_tx
            .send(GatewayFrame {
                seq: 3,
                term_floor: leading,
                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                    lease_id: fallback_lease,
                    target_index: 0,
                    side: Side::Decode.into(),
                    since_decision_micros: 0,
                })),
            })
            .await
            .expect("send fallback decode dispatch");
        fb_tx
            .send(hello(FALLBACK_GW, leading, 0, Vec::new()))
            .await
            .expect("send barrier hello");
        let fb_barrier = loop {
            match within(fb_in.message()).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("fallback session closed before barrier"),
                Err(status) => break status,
            }
        };
        assert_eq!(fb_barrier.code(), Code::FailedPrecondition);
        wait_applied(&store).await;
        let chosen_after = holder.object_of(chosen_w).expect("chosen obj").load();
        let prov_after = holder.object_of(provisional_w).expect("prov obj").load();
        assert_eq!(
            (chosen_after - chosen_before, prov_after - prov_before),
            (1, 0),
            "fallback Dispatched(Decode, 0) must charge chosen worker, not cancelled provisional worker"
        );
        let fb_gateway = GatewayId(fingerprint(FALLBACK_GW.as_bytes()));
        assert_eq!(MemoryStore::live(&store, fb_gateway), 1);
        drop(fb_dec_tx);
        drop(fb_dec_in);
        drop(fb_tx);
        drop(fb_in);

        // Case 3: redial after read_decide sent into Pending (before acceptance) cancels the gate,
        // restores chosen_w before Hello, skips Released(Decode), and auto-marks retry again:true.
        const POST_SEND_GW: &str = "gateway-post-send";
        let ps_lease = (1u64 << LeaseId::MINTED_UNDER) | 95;
        let mut ps_peer = Peer::speaking(8, PAGED_FROM);
        ps_peer.read_hello().await;
        let ps_link = ps_peer.link.clone();
        let ps_session = ps_link.session().expect("session stands");
        let ps_pair = ps_link
            .shared
            .begin_kept(request(20), None, 0)
            .expect("pair queued");
        let _ = within(ps_peer.requests.next()).await.expect("pair sent");
        ps_link.shared.read_decide(
            ps_session,
            DecideAnswer {
                request_id: vec![20],
                term: WELCOME_TERM,
                answer: Some(picked_prefill_with_chosen_decode(
                    ps_lease,
                    prefill_w.0,
                    chosen_w.0,
                )),
                encode: None,
            },
        );
        let _ = within(ps_pair.wait()).await.expect("pair delivered");
        ps_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id: ps_lease,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(ps_peer.reports.next()).await.expect("dispatch");
        let ps_pending = ps_link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(ps_lease),
                    ..request(21)
                },
                None,
                0,
            )
            .expect("decode_of queued");
        let _ = within(ps_peer.requests.next())
            .await
            .expect("decode_of sent");
        // read_decide runs all the way through sender.send before Pending polls.
        ps_link.shared.read_decide(
            ps_session,
            DecideAnswer {
                request_id: vec![21],
                term: WELCOME_TERM,
                answer: Some(picked_decode_call(ps_lease, prefill_w.0, provisional_w.0)),
                encode: None,
            },
        );
        let _ps_old = ps_peer.redial_speaking(8, PAGED_FROM);
        drop(ps_pending);
        let _ps_retry = ps_link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(ps_lease),
                    facts: decode_facts(),
                    ..request(21)
                },
                None,
                0,
            )
            .expect("post-send retry queued");
        let emitted_ps_retry = within(ps_peer.requests.next())
            .await
            .expect("emitted post-send retry");
        assert!(
            emitted_ps_retry.again,
            "post-send pre-accept redial must mark cancelled ask unanswered so retry sets again:true"
        );
        let mut ps_hello = within(ps_peer.reports.next()).await.expect("ps hello");
        let mut ps_page = within(ps_peer.reports.next()).await.expect("ps page");
        assert!(
            poll(pin!(ps_peer.reports.next())).is_pending(),
            "dropping Pending after post-send session cancellation must not emit Released(Decode)"
        );
        assert!(ps_link.shared.state().line.is_empty());
        if let Some(gateway_frame::Frame::Hello(ref mut body)) = ps_hello.frame {
            body.gateway_id = POST_SEND_GW.to_owned();
        }
        let (ps_tx, ps_rx) = mpsc::channel(16);
        let mut ps_in = client
            .session(stating(POST_SEND_GW, ReceiverStream::new(ps_rx)))
            .await
            .expect("post-send session")
            .into_inner();
        ps_hello.term_floor = leading;
        ps_page.term_floor = leading;
        ps_tx.send(ps_hello).await.expect("send ps hello");
        ps_tx.send(ps_page).await.expect("send ps page");
        let ps_welcome = within(ps_in.message())
            .await
            .expect("ps welcome ok")
            .expect("ps welcome frame");
        assert!(matches!(
            ps_welcome.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        let (ps_dec_tx, ps_dec_rx) = mpsc::channel(8);
        let mut ps_dec_in = client
            .decide(stating_decide(POST_SEND_GW, ReceiverStream::new(ps_dec_rx)))
            .await
            .expect("ps decide stream")
            .into_inner();
        ps_dec_tx
            .send(emitted_ps_retry)
            .await
            .expect("send emitted ps retry");
        let ps_again_answer = loop {
            let msg = within(ps_dec_in.message())
                .await
                .expect("ps decide ok")
                .expect("ps decide frame");
            match msg.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                other => break other,
            }
        };
        assert!(
            matches!(
                ps_again_answer,
                Some(decide_answer::Answer::Decision(ref d)) if d.leases.is_empty()
            ),
            "post-send pre-accept redial must restore chosen_w for fresh controller retry, got {ps_again_answer:?}"
        );
        let ps_chosen_before = holder.object_of(chosen_w).expect("chosen obj").load();
        let ps_prov_before = holder.object_of(provisional_w).expect("prov obj").load();
        ps_tx
            .send(GatewayFrame {
                seq: 3,
                term_floor: leading,
                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                    lease_id: ps_lease,
                    target_index: 0,
                    side: Side::Decode.into(),
                    since_decision_micros: 0,
                })),
            })
            .await
            .expect("send ps fallback decode dispatch");
        ps_tx
            .send(hello(POST_SEND_GW, leading, 0, Vec::new()))
            .await
            .expect("send ps barrier hello");
        let ps_barrier = loop {
            match within(ps_in.message()).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("ps session closed before barrier"),
                Err(status) => break status,
            }
        };
        assert_eq!(ps_barrier.code(), Code::FailedPrecondition);
        wait_applied(&store).await;
        let ps_chosen_after = holder.object_of(chosen_w).expect("chosen obj").load();
        let ps_prov_after = holder.object_of(provisional_w).expect("prov obj").load();
        assert_eq!(
            (
                ps_chosen_after - ps_chosen_before,
                ps_prov_after - ps_prov_before,
            ),
            (1, 0),
            "fallback Dispatched(Decode, 0) after post-send redial must charge chosen_w, not provisional_w"
        );
        drop(ps_dec_tx);
        drop(ps_dec_in);
        drop(ps_tx);
        drop(ps_in);

        // Case 4: redial to the original controller skips Released(Decode) and records the ask
        // unanswered so a post-Ended again:false retry goes out with again:true and retakes it.
        const ORIG_GW: &str = "gateway-orig";
        let orig_gw = GatewayId(fingerprint(ORIG_GW.as_bytes()));
        let (orig_tx1, orig_rx1) = mpsc::channel(16);
        let mut orig_in1 = client
            .session(stating(ORIG_GW, ReceiverStream::new(orig_rx1)))
            .await
            .expect("orig session 1")
            .into_inner();
        let mut orig_init = hello(ORIG_GW, leading, 0, Vec::new());
        if let Some(gateway_frame::Frame::Hello(ref mut body)) = orig_init.frame {
            body.resume = true;
        }
        orig_tx1.send(orig_init).await.expect("send orig hello 1");
        let orig_w1 = within(orig_in1.message())
            .await
            .expect("orig welcome 1 ok")
            .expect("orig welcome 1");
        assert!(matches!(
            orig_w1.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        let (orig_dec_tx1, orig_dec_rx1) = mpsc::channel(8);
        let mut orig_dec_in1 = client
            .decide(stating_decide(ORIG_GW, ReceiverStream::new(orig_dec_rx1)))
            .await
            .expect("orig decide 1")
            .into_inner();
        orig_dec_tx1
            .send(DecideRequest {
                request_id: vec![30],
                decode_later: true,
                facts: Some(RequestFacts {
                    model: MODEL.to_owned(),
                    phase: Phase::Prefill.into(),
                    budget_micros: 5_000_000,
                    ..RequestFacts::default()
                }),
                ..DecideRequest::default()
            })
            .await
            .expect("send orig pair request");
        let pair_decision = loop {
            let msg = within(orig_dec_in1.message())
                .await
                .expect("orig pair ok")
                .expect("orig pair frame");
            match msg.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                Some(decide_answer::Answer::Decision(decision)) => break decision,
                other => panic!("expected pair Decision, got {other:?}"),
            }
        };
        let orig_lease = pair_decision.leases[0].id;
        orig_tx1
            .send(GatewayFrame {
                seq: 2,
                term_floor: leading,
                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                    lease_id: orig_lease,
                    target_index: 0,
                    side: Side::Prefill.into(),
                    since_decision_micros: 0,
                })),
            })
            .await
            .expect("send orig prefill dispatch");
        let wait_dispatched = Instant::now() + WAIT;
        while store.dispatched_sides(orig_gw, true).is_empty() {
            assert!(
                Instant::now() < wait_dispatched,
                "original controller never recorded prefill dispatch"
            );
            tokio::task::yield_now().await;
        }

        let mut orig_peer = Peer::speaking(8, PAGED_FROM);
        orig_peer.read_hello().await;
        let orig_link = orig_peer.link.clone();
        let orig_session = orig_link.session().expect("orig link stands");
        let orig_pair_pending = orig_link
            .shared
            .begin_kept(request(30), None, 0)
            .expect("orig pair queued");
        let _ = within(orig_peer.requests.next())
            .await
            .expect("orig pair sent");
        orig_link.shared.read_decide(
            orig_session,
            DecideAnswer {
                request_id: vec![30],
                term: WELCOME_TERM,
                answer: Some(decide_answer::Answer::Decision(pair_decision)),
                encode: None,
            },
        );
        let _ = within(orig_pair_pending.wait())
            .await
            .expect("orig pair delivered");
        orig_link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id: orig_lease,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(orig_peer.reports.next())
            .await
            .expect("orig link dispatch");
        let orig_decode_pending = orig_link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(orig_lease),
                    facts: decode_facts(),
                    ..request(31)
                },
                None,
                0,
            )
            .expect("orig decode_of queued");
        let orig_decode_req = within(orig_peer.requests.next())
            .await
            .expect("orig decode_of emitted");
        orig_dec_tx1
            .send(orig_decode_req)
            .await
            .expect("send orig decode_of");
        let orig_decode_decision = loop {
            let msg = within(orig_dec_in1.message())
                .await
                .expect("orig decode ok")
                .expect("orig decode frame");
            match msg.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                Some(decide_answer::Answer::Decision(decision)) => break decision,
                other => panic!("expected decode Decision, got {other:?}"),
            }
        };
        assert_eq!(orig_decode_decision.leases.len(), 1);
        // Deliver into link before Pending accepts, then redial.
        orig_link.shared.read_decide(
            orig_session,
            DecideAnswer {
                request_id: vec![31],
                term: WELCOME_TERM,
                answer: Some(decide_answer::Answer::Decision(orig_decode_decision)),
                encode: None,
            },
        );
        let _orig_old = orig_peer.redial_speaking(8, PAGED_FROM);
        assert!(
            matches!(
                within(orig_decode_pending.wait()).await,
                Err(DecisionUnavailable::Ended)
            ),
            "orig pending must observe Ended after session-cancelled provisional decode"
        );
        let mut orig_hello2 = within(orig_peer.reports.next())
            .await
            .expect("orig redial hello");
        let mut orig_page2 = within(orig_peer.reports.next())
            .await
            .expect("orig redial page");
        assert!(
            poll(pin!(orig_peer.reports.next())).is_pending(),
            "session-cancelled decode must not emit Released(Decode) ahead of original-controller retry"
        );
        assert!(orig_link.shared.state().line.is_empty());

        // Retry after observing Ended with again:false; link must automatically mark again:true.
        let _orig_retry = orig_link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(orig_lease),
                    facts: decode_facts(),
                    ..request(31)
                },
                None,
                0,
            )
            .expect("orig retry queued");
        let emitted_orig_retry = within(orig_peer.requests.next())
            .await
            .expect("emitted orig retry");
        assert!(
            emitted_orig_retry.again,
            "same-ID retry after session cancellation must automatically carry again:true"
        );

        drop(orig_dec_tx1);
        drop(orig_dec_in1);
        drop(orig_tx1);
        drop(orig_in1);
        if let Some(gateway_frame::Frame::Hello(ref mut body)) = orig_hello2.frame {
            body.gateway_id = ORIG_GW.to_owned();
        }
        let (orig_tx2, orig_rx2) = mpsc::channel(16);
        let mut orig_in2 = client
            .session(stating(ORIG_GW, ReceiverStream::new(orig_rx2)))
            .await
            .expect("orig session 2")
            .into_inner();
        orig_hello2.term_floor = leading;
        orig_page2.term_floor = leading;
        orig_tx2.send(orig_hello2).await.expect("send orig hello 2");
        orig_tx2.send(orig_page2).await.expect("send orig page 2");
        let orig_w2 = within(orig_in2.message())
            .await
            .expect("orig welcome 2 ok")
            .expect("orig welcome 2");
        assert!(matches!(
            orig_w2.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        let (orig_dec_tx2, orig_dec_rx2) = mpsc::channel(8);
        let mut orig_dec_in2 = client
            .decide(stating_decide(ORIG_GW, ReceiverStream::new(orig_dec_rx2)))
            .await
            .expect("orig decide 2")
            .into_inner();
        orig_dec_tx2
            .send(emitted_orig_retry)
            .await
            .expect("send emitted orig retry");
        let orig_retry_answer = loop {
            let msg = within(orig_dec_in2.message())
                .await
                .expect("orig retry ok")
                .expect("orig retry frame");
            match msg.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                other => break other,
            }
        };
        assert!(
            matches!(
                orig_retry_answer,
                Some(decide_answer::Answer::Decision(ref d)) if d.leases.len() == 1
            ),
            "original controller must take back its outstanding decode issue on auto-again retry, got {orig_retry_answer:?}"
        );

        let _ = stop.send(());
    };

    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean controller stop");
}

#[cfg(feature = "controller")]
#[tokio::test]
async fn raced_decode_of_ended_prefill_empty_hello_clears_cancelled_ticket() {
    use std::{
        io::Write as _,
        net::{Ipv4Addr, SocketAddr},
    };

    use tokio::sync::oneshot;
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::{metadata::AsciiMetadataValue, Request};

    use crate::{
        document::API_VERSION,
        engine::{
            decision::{Pair as EnginePair, Target as EngineTarget, Targets},
            sticky_sessions::SessionVerdict,
            view::{fingerprint, Role, Session as EngineSession, WorkerId},
        },
        service::{
            client::hello,
            controller::{
                Config, Controller, Listener, Scope, State as ControllerState, PRINCIPAL_ENTRY,
            },
            proto::{completed, Phase, RequestFacts},
        },
        store::{
            DecodeMark, DecodeSide, GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord,
            Registrant, WorkerFacts,
        },
        tracking::lease::{
            Dispatch, Lease as TrackedLease, LeaseKind as TrackedKind, Side as TrackedSide,
        },
    };

    const MODEL: &str = "m";
    const OTHER_GW: &str = "gateway-other";

    let loopback = || SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let mut cfg = Config::of(
        "ticket-cleanup-controller".to_owned(),
        vec![
            Listener::of("gateway".to_owned(), loopback(), vec![Scope::Gateway], None),
            Listener::of("control".to_owned(), loopback(), vec![Scope::Control], None),
            Listener::of(
                "replication".to_owned(),
                loopback(),
                vec![Scope::Replication],
                None,
            ),
        ],
        loopback(),
    );
    cfg.shutdown_settle = Duration::from_millis(50);
    cfg.shutdown_grace = Duration::from_secs(5);
    cfg.decide_shards = 1;

    let mut controller = Controller::bind(cfg).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let yaml = format!(
        r#"
apiVersion: {API_VERSION}
profiles:
  s:
    pick: round-robin
admissions:
  gate:
    load_limits:
      single:
        - limit: 1
          metrics: [{{ name: sent.requests }}]
    scheduler:
      mode: enforce
      retry_after_s: {{ min: 1, max: 2 }}
      queues: [{{ priority: 0, size: 4, timeout_ms: 60000 }}]
bindings:
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: s
    admission: gate
"#
    );
    let mut spec_file = tempfile::NamedTempFile::new().expect("spec file");
    spec_file.write_all(yaml.as_bytes()).expect("write spec");
    controller
        .spec_file(spec_file.path())
        .await
        .expect("apply single limit spec");

    let (store, holder) = (controller.store(), controller.workers());
    let single_facts = WorkerFacts {
        key: "http://s0:8000".to_owned(),
        engine: "http://s0:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let single_w = holder
        .upsert(&store, single_facts, Registrant::Control)
        .expect("upsert single worker")
        .id();
    let rev = holder.read_row(single_w).expect("row").revision;
    holder.connect_row(&store, single_w, rev);

    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let gateway = GatewayId(fingerprint(GATEWAY.as_bytes()));
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });

    let probe = async {
        assert_eq!(
            readiness.wait_for(ControllerState::Leader).await,
            Some(ControllerState::Leader)
        );
        let addr = addresses.of(Scope::Gateway).expect("gateway listener");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let stating = |gw: &'static str, stream: ReceiverStream<GatewayFrame>| {
            let mut req = Request::new(stream);
            req.metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(gw));
            req
        };
        let stating_decide = |gw: &'static str, stream: ReceiverStream<DecideRequest>| {
            let mut req = Request::new(stream);
            req.metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(gw));
            req
        };

        // Open OTHER_GW and GATEWAY sessions.
        let (other_tx, other_rx) = mpsc::channel(16);
        let mut other_in = client
            .session(stating(OTHER_GW, ReceiverStream::new(other_rx)))
            .await
            .expect("other session")
            .into_inner();
        other_tx
            .send(hello(OTHER_GW, 0, 0, Vec::new()))
            .await
            .expect("other hello");
        let other_welcome = within(other_in.message())
            .await
            .expect("other welcome ok")
            .expect("other welcome");
        let leading = other_welcome.term;

        let (first_tx, first_rx) = mpsc::channel(8);
        let mut first_in = client
            .session(stating(GATEWAY, ReceiverStream::new(first_rx)))
            .await
            .expect("first session")
            .into_inner();
        first_tx
            .send(hello(GATEWAY, leading, 0, Vec::new()))
            .await
            .expect("gateway hello");
        let _ = within(first_in.message())
            .await
            .expect("gw welcome ok")
            .expect("gw welcome");

        let (other_dec_tx, other_dec_rx) = mpsc::channel(8);
        let mut other_dec_in = client
            .decide(stating_decide(OTHER_GW, ReceiverStream::new(other_dec_rx)))
            .await
            .expect("other decide")
            .into_inner();
        let (gw_dec_tx, gw_dec_rx) = mpsc::channel(8);
        let mut gw_dec_in = client
            .decide(stating_decide(GATEWAY, ReceiverStream::new(gw_dec_rx)))
            .await
            .expect("gw decide")
            .into_inner();

        let single_ask = |id: u8, ticket: Option<u64>| DecideRequest {
            request_id: vec![id],
            ticket,
            holds_requests: true,
            facts: Some(RequestFacts {
                model: MODEL.to_owned(),
                phase: Phase::Single.into(),
                priority: 0,
                budget_micros: 5_000_000,
                ..RequestFacts::default()
            }),
            ..DecideRequest::default()
        };
        async fn next_decision(stream: &mut tonic::Streaming<DecideAnswer>) -> Decision {
            loop {
                let frame = within(stream.message())
                    .await
                    .expect("decide ok")
                    .expect("decide frame");
                match frame.answer {
                    Some(decide_answer::Answer::Credit(_)) => continue,
                    Some(decide_answer::Answer::Decision(decision)) => break decision,
                    other => panic!("unexpected decide answer: {other:?}"),
                }
            }
        }

        // Fill the single worker's 1-request load limit via OTHER_GW.
        other_dec_tx
            .send(single_ask(1, None))
            .await
            .expect("other ask 1");
        let held_decision = next_decision(&mut other_dec_in).await;
        assert!(matches!(
            held_decision.outcome,
            Some(decision::Outcome::Pick(_))
        ));
        let other_lease = held_decision.leases[0].id;
        other_tx
            .send(GatewayFrame {
                seq: 1,
                term_floor: leading,
                frame: Some(gateway_frame::Frame::Dispatched(Dispatched {
                    lease_id: other_lease,
                    target_index: 0,
                    side: Side::Single.into(),
                    since_decision_micros: 0,
                })),
            })
            .await
            .expect("other dispatch");
        // Wait until OTHER_GW's dispatch is recorded, then sweep the load limit.
        let other_gw_id = GatewayId(fingerprint(OTHER_GW.as_bytes()));
        let deadline = StdInstant::now() + WAIT;
        while store.dispatched_sides(other_gw_id, false).is_empty() {
            assert!(StdInstant::now() < deadline, "other dispatch never filed");
            tokio::task::yield_now().await;
        }
        store.with_snapshot(|world| world.applied().sweep(StdInstant::now()));

        // Queue GATEWAY's ticket first, then OTHER_GW's ticket behind it.
        gw_dec_tx
            .send(single_ask(2, None))
            .await
            .expect("gw queue ask");
        let gw_queued = next_decision(&mut gw_dec_in).await;
        let Some(decision::Outcome::Queue(gw_q)) = gw_queued.outcome else {
            panic!("expected GATEWAY ticket, got {gw_queued:?}");
        };
        let gw_ticket = gw_q.ticket;
        other_dec_tx
            .send(single_ask(3, None))
            .await
            .expect("other queue ask");
        let other_queued = next_decision(&mut other_dec_in).await;
        let Some(decision::Outcome::Queue(other_q)) = other_queued.outcome else {
            panic!("expected OTHER_GW ticket, got {other_queued:?}");
        };
        let other_ticket = other_q.ticket;

        // Also file GATEWAY's pair on controller: Prefill 70 dispatched, Decode 82 issued.
        let lease_id = (leading << LeaseId::MINTED_UNDER) | 94;
        let now = StdInstant::now();
        let mut chosen_targets = Targets::new();
        chosen_targets.push(EngineTarget {
            id: WorkerId(70),
            dp_rank: 0,
            pair: Some(EnginePair {
                decode_id: WorkerId(80),
                decode_dp_rank: 1,
                ..EnginePair::default()
            }),
            ..EngineTarget::default()
        });
        let prefill_record = LeaseRecord {
            lease: TrackedLease {
                id: LeaseId(lease_id),
                kind: TrackedKind::Credit,
                side: TrackedSide::Prefill,
                booked: WorkerId(70),
                ..TrackedLease::default()
            },
            gateway,
            request: 3,
            target: WorkerId(70),
            picked: PickRecord::of(&chosen_targets),
            decode: Some(DecodeMark),
            untold: false,
            term: leading,
            issued_at: now,
            dispatch_deadline: now + Duration::from_secs(600),
            state: LeaseState::ISSUED,
        };
        let chosen_decode = DecodeSide {
            target: WorkerId(80),
            picked: PickRecord::of_decodes(&chosen_targets),
            session: EngineSession::NONE,
            session_verdict: SessionVerdict::None,
            state: LeaseState::Chosen,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_pair(prefill_record, chosen_decode)
            .expect("issue pair");
        assert!(store.dispatched(
            gateway,
            LeaseId(lease_id),
            Dispatch {
                target_index: 0,
                side: TrackedSide::Prefill,
                ..Dispatch::default()
            },
            now,
        ));
        let mut called_targets = Targets::new();
        called_targets.push(EngineTarget {
            id: WorkerId(70),
            dp_rank: 0,
            pair: Some(EnginePair {
                decode_id: WorkerId(82),
                decode_dp_rank: 1,
                ..EnginePair::default()
            }),
            ..EngineTarget::default()
        });
        let issued_decode = DecodeSide {
            target: WorkerId(82),
            picked: PickRecord::of_decodes(&called_targets),
            session: EngineSession::from_raw(10),
            session_verdict: SessionVerdict::None,
            state: LeaseState::ISSUED,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_decode(gateway, LeaseId(lease_id), issued_decode, now)
            .expect("issue decode");

        // Drop GATEWAY's first session so controller enters grace period.
        drop(gw_dec_tx);
        drop(gw_dec_in);
        drop(first_tx);
        drop(first_in);

        // Reproduce the gateway race: both Released(Ticket) and Completed(Prefill) are unread when
        // reports close so hand_back discards both, and decode_of send fails after enter.
        let mut peer = Peer::speaking(8, PAGED_FROM);
        peer.read_hello().await;
        let link = peer.link.clone();
        let link_session = link.session().expect("session stands");

        let pair_pending = link
            .shared
            .begin_kept(request(3), None, 0)
            .expect("pair queued");
        let _ = within(peer.requests.next()).await.expect("pair sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![3],
                term: WELCOME_TERM,
                answer: Some(picked_prefill_with_chosen_decode(lease_id, 70, 80)),
                encode: None,
            },
        );
        let _ = within(pair_pending.wait()).await.expect("pair delivered");
        let ticket_pending = link
            .shared
            .begin_kept(request(4), None, 0)
            .expect("ticket queued");
        let _ = within(peer.requests.next()).await.expect("ticket sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![4],
                term: WELCOME_TERM,
                answer: Some(queued_ticket(gw_ticket)),
                encode: None,
            },
        );
        let _ = within(ticket_pending.wait())
            .await
            .expect("ticket delivered");
        link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(peer.reports.next()).await.expect("dispatch");
        let raced_decode = link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(lease_id),
                    ..request(5)
                },
                None,
                0,
            )
            .expect("decode_of queued");
        let _ = within(peer.requests.next()).await.expect("decode_of sent");

        let reports = mem::replace(&mut peer.reports, Box::pin(tokio_stream::empty()));
        let hook_link = link.clone();
        let _clear = session::test_hook::on_before_decide_send(move || {
            hook_link.lets_go_with(
                gw_ticket,
                gateway_frame::Frame::Released(Released {
                    what: Some(released::What::Ticket(gw_ticket)),
                    reason: released::Reason::ClientGone.into(),
                    side: Side::Unspecified.into(),
                }),
            );
            drop(raced_decode);
            hook_link.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id,
                side: Side::Prefill.into(),
                ..Completed::default()
            }));
            drop(reports);
        });
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![5],
                term: WELCOME_TERM,
                answer: Some(picked_decode_call(lease_id, 70, 82)),
                encode: None,
            },
        );

        // Redial GATEWAY within grace using the link's actual Hello (+ any pages) and replayed
        // release frame.
        let _old = peer.redial_speaking(8, PAGED_FROM);
        let (second_tx, second_rx) = mpsc::channel(16);
        let mut second_in = client
            .session(stating(GATEWAY, ReceiverStream::new(second_rx)))
            .await
            .expect("second session")
            .into_inner();
        let first_frame = within(peer.reports.next()).await.expect("redial hello");
        let Some(gateway_frame::Frame::Hello(ref said_hello)) = first_frame.frame else {
            panic!("expected Hello, got {first_frame:?}");
        };
        let (resume, lease_count, pin_count) = (
            said_hello.resume,
            said_hello.lease_count,
            said_hello.pin_count,
        );
        let page_count = usize::from(lease_count > 0);
        let mut hello_frame = first_frame;
        hello_frame.term_floor = leading;
        second_tx.send(hello_frame).await.expect("send hello");
        for _ in 0..page_count {
            let mut page = within(peer.reports.next()).await.expect("hello page");
            page.term_floor = leading;
            second_tx.send(page).await.expect("send page");
        }
        let redial_welcome = within(second_in.message())
            .await
            .expect("redial welcome ok")
            .expect("redial welcome frame");
        assert!(matches!(
            redial_welcome.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));
        assert!(
            store.dispatched_sides(gateway, true).is_empty(),
            "completed prefill must be released on redial"
        );

        // Complete OTHER_GW's held single lease and sweep: if GATEWAY's cancelled ticket was
        // cleared by release_held, OTHER_GW's queued ticket takes the slot immediately.
        other_tx
            .send(GatewayFrame {
                seq: 2,
                term_floor: leading,
                frame: Some(gateway_frame::Frame::Completed(Completed {
                    lease_id: other_lease,
                    side: Side::Single.into(),
                    served: single_w.0,
                    status: 200,
                    class: completed::Class::Ok.into(),
                    ..Completed::default()
                })),
            })
            .await
            .expect("other completed");
        let deadline = StdInstant::now() + WAIT;
        while !store.dispatched_sides(other_gw_id, false).is_empty() {
            assert!(StdInstant::now() < deadline, "other completion never filed");
            tokio::task::yield_now().await;
        }
        store.with_snapshot(|world| world.applied().sweep(StdInstant::now()));

        other_dec_tx
            .send(single_ask(4, Some(other_ticket)))
            .await
            .expect("other retry ask");
        let after_redial = next_decision(&mut other_dec_in).await;
        assert!(
            matches!(after_redial.outcome, Some(decision::Outcome::Pick(_))),
            "empty Hello must clear GATEWAY's cancelled ticket so OTHER_GW's ticket gets its turn; got {after_redial:?} (hello resume={resume}, lease_count={lease_count}, pin_count={pin_count})"
        );
        assert_eq!(
            (resume, lease_count, pin_count),
            (true, 0, 0),
            "Hello must omit rollback-only ended-prefill chosen decode when resume covers unlisted pairs"
        );

        let mut replayed = within(peer.reports.next())
            .await
            .expect("replayed decode release");
        replayed.term_floor = leading;
        second_tx.send(replayed).await.expect("send release");
        second_tx
            .send(hello(GATEWAY, leading, 0, Vec::new()))
            .await
            .expect("send barrier hello");
        let ticket_barrier = loop {
            match within(second_in.message()).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("second session closed before barrier"),
                Err(status) => break status,
            }
        };
        assert_eq!(ticket_barrier.code(), Code::FailedPrecondition);
        wait_applied(&store).await;
        assert_eq!(MemoryStore::live(&store, gateway), 0);
        assert!(link.shared.state().leases.is_empty());
        assert!(link.shared.state().decodes.is_empty());
        assert!(link.shared.state().line.is_empty());

        drop(other_dec_tx);
        drop(other_dec_in);
        drop(other_tx);
        drop(other_in);
        let _ = stop.send(());
    };

    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean controller stop");
}

#[test]
fn read_session_gateways_and_spec_sends_release_state_lock() {
    block_in_thread("read_session gateways and spec sends", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();

        let mut counts = link.gateways();
        let mut pushes = link.spec_pushes();

        let count_stands = Arc::new(AtomicBool::new(false));
        let count_seen = Arc::new(AtomicU32::new(0));
        let (cs_w, cv_w, link_w) = (
            Arc::clone(&count_stands),
            Arc::clone(&count_seen),
            link.clone(),
        );
        let (w_count, waker_count) = fn_waker(move || {
            cs_w.store(link_w.stands(), Ordering::SeqCst);
            cv_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
            link_w.lets_go_with(101, gone(101));
        });

        let spec_stands = Arc::new(AtomicBool::new(false));
        let spec_seen_count = Arc::new(AtomicU32::new(0));
        let (ss_w, sc_w, link_w) = (
            Arc::clone(&spec_stands),
            Arc::clone(&spec_seen_count),
            link.clone(),
        );
        let (w_spec, waker_spec) = fn_waker(move || {
            ss_w.store(link_w.stands(), Ordering::SeqCst);
            sc_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
            link_w.spec_ack(7, Ok(()));
        });

        {
            let mut next_count = pin!(counts.changed());
            let mut next_push = pin!(pushes.next());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&waker_count))
                .is_pending());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&waker_spec))
                .is_pending());

            peer.counting(WELCOME_TERM, 3, Some(spec_push(7, b"v1")));
            within(w_count.done.notified()).await;
            within(w_spec.done.notified()).await;

            within(next_count).await.expect("count change delivered");
            let push = within(next_push).await.expect("spec push delivered");
            assert_eq!(push.generation, 7);
        }
        assert_eq!(*counts.borrow_and_update(), 3);

        assert!(w_count.ran.load(Ordering::SeqCst));
        assert!(count_stands.load(Ordering::SeqCst));
        assert_eq!(count_seen.load(Ordering::SeqCst), 3);

        assert!(w_spec.ran.load(Ordering::SeqCst));
        assert!(spec_stands.load(Ordering::SeqCst));
        assert_eq!(
            spec_seen_count.load(Ordering::SeqCst),
            3,
            "gateway count must publish before spec push"
        );

        let first = within(peer.reports.next()).await.expect("first report");
        let second = within(peer.reports.next()).await.expect("second report");
        assert_eq!(first.frame, Some(gone(101)));
        assert_eq!(
            second.frame,
            Some(gateway_frame::Frame::SpecAck(SpecAck {
                generation: 7,
                accepted: true,
                error: String::new(),
            }))
        );
    });
}

#[test]
fn welcomed_and_alone_release_state_lock_before_publishing_gateways() {
    block_in_thread("Shared::welcomed gateways send", || async {
        let link = Link::idle();
        let mut counts = link.gateways();
        let seen_floor = Arc::new(AtomicU32::new(0));
        let seen_count = Arc::new(AtomicU32::new(0));
        let (fl_w, ct_w, link_w) = (
            Arc::clone(&seen_floor),
            Arc::clone(&seen_count),
            link.clone(),
        );
        let (w_state, waker) = fn_waker(move || {
            let floor = u32::try_from(link_w.term_floor()).expect("small term");
            fl_w.store(floor, Ordering::SeqCst);
            ct_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
        });
        {
            let mut changed = pin!(counts.changed());
            assert!(changed
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending());

            let seat = seated(&link);
            link.shared
                .welcomed(seat.session(), WELCOME_TERM, Some(4), &[]);
            drop(seat);

            assert!(w_state.ran.load(Ordering::SeqCst));
            assert_eq!(seen_floor.load(Ordering::SeqCst), 4);
            assert_eq!(seen_count.load(Ordering::SeqCst), 4);
            within(changed).await.expect("welcomed count observed");
        }
        assert_eq!(*counts.borrow_and_update(), 4);

        // Older controller welcome (None) resets count to 1 outside Shared::state.
        let seen_alone = Arc::new(AtomicU32::new(0));
        let (al_w, link_w) = (Arc::clone(&seen_alone), link.clone());
        let (w_old, waker_old) = fn_waker(move || {
            let _ = link_w.stands();
            al_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
        });
        {
            let mut changed_old = pin!(counts.changed());
            assert!(changed_old
                .as_mut()
                .poll(&mut Context::from_waker(&waker_old))
                .is_pending());
            let seat2 = seated(&link);
            link.shared
                .welcomed(seat2.session(), WELCOME_TERM + 1, None, &[]);
            drop(seat2);
            assert!(w_old.ran.load(Ordering::SeqCst));
            assert_eq!(seen_alone.load(Ordering::SeqCst), 1);
            within(changed_old).await.expect("older welcome observed");
        }
        assert_eq!(*counts.borrow_and_update(), 1);
    });

    block_paused_in_thread("Shared::alone gateways send", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let mut counts = link.gateways();

        let stands = Arc::new(AtomicBool::new(true));
        let seen = Arc::new(AtomicU32::new(0));
        let (st_w, ct_w, link_w) = (Arc::clone(&stands), Arc::clone(&seen), link.clone());
        let (w_alone, waker_alone) = fn_waker(move || {
            st_w.store(link_w.stands(), Ordering::SeqCst);
            ct_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
        });
        {
            let mut changed = pin!(counts.changed());
            assert!(changed
                .as_mut()
                .poll(&mut Context::from_waker(&waker_alone))
                .is_pending());

            peer.end_session().await;
            tokio::time::sleep(GRACE).await;
            within(w_alone.done.notified()).await;
            within(changed).await.expect("grace fallback woke reader");
        }
        assert_eq!(*counts.borrow_and_update(), 1);
        assert!(w_alone.ran.load(Ordering::SeqCst));
        assert!(!stands.load(Ordering::SeqCst));
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn read_session_combined_gateways_and_shutdown_or_panics_preserve_invariants() {
    block_in_thread("gateways plus NotLeader closes before waking", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let mut counts = link.gateways();

        let stands = Arc::new(AtomicBool::new(true));
        let (st_w, link_w) = (Arc::clone(&stands), link.clone());
        let (w_state, waker) = fn_waker(move || {
            st_w.store(link_w.stands(), Ordering::SeqCst);
        });
        {
            let mut changed = pin!(counts.changed());
            assert!(changed
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending());

            peer.counting(
                WELCOME_TERM,
                5,
                Some(controller_frame::Frame::NotLeader(NotLeader {
                    leader_address: "other".to_owned(),
                    ..NotLeader::default()
                })),
            );
            within(w_state.done.notified()).await;
            within(changed).await.expect("count updated");
        }
        within(link.closed()).await;
        assert_eq!(*counts.borrow_and_update(), 5);
        assert!(w_state.ran.load(Ordering::SeqCst));
        assert!(!stands.load(Ordering::SeqCst));
        assert!(matches!(
            link.ended().as_deref(),
            Some(Error::NotLeader(addr)) if addr == "other"
        ));
    });

    block_in_thread(
        "panicking gateways and spec wakers both publish and isolate",
        || async {
            let mut peer = Peer::patient(1);
            peer.read_hello().await;
            let link = peer.link.clone();
            let mut counts = link.gateways();
            let mut pushes = link.spec_pushes();

            let (p_count, w_count) = panic_waker("gateways waker panic");
            let (p_spec, w_spec) = panic_waker("spec waker panic");
            let mut next_count = pin!(counts.changed());
            let mut next_push = pin!(pushes.next());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&w_count))
                .is_pending());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&w_spec))
                .is_pending());

            peer.counting(WELCOME_TERM, 6, Some(spec_push(11, b"v2")));
            within(link.closed()).await;

            assert!(p_count.ran.load(Ordering::SeqCst));
            assert!(p_spec.ran.load(Ordering::SeqCst));
            assert_eq!(*link.gateways().borrow(), 6);
            let push = within(next_push)
                .await
                .expect("spec push must still publish after gateways panic");
            assert_eq!(push.generation, 11);
            assert!(matches!(link.ended().as_deref(), Some(Error::LinkEnded)));
            peer.join_panicked_controller("gateways waker panic").await;
        },
    );

    block_in_thread(
        "panicking gateways on NotLeader keeps NotLeader cause",
        || async {
            let mut peer = Peer::patient(1);
            peer.read_hello().await;
            let link = peer.link.clone();
            let mut counts = link.gateways();

            let (p_count, w_count) = panic_waker("not-leader gateways panic");
            let mut next_count = pin!(counts.changed());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&w_count))
                .is_pending());

            peer.counting(
                WELCOME_TERM,
                7,
                Some(controller_frame::Frame::NotLeader(NotLeader {
                    leader_address: "leader-2".to_owned(),
                    ..NotLeader::default()
                })),
            );
            within(link.closed()).await;

            assert!(p_count.ran.load(Ordering::SeqCst));
            assert_eq!(*link.gateways().borrow(), 7);
            assert!(matches!(
                link.ended().as_deref(),
                Some(Error::NotLeader(addr)) if addr == "leader-2"
            ));
            peer.join_panicked_controller("not-leader gateways panic")
                .await;
        },
    );
}

#[test]
fn reentrant_newer_gateways_and_spec_updates_preserve_latest_order() {
    block_in_thread("reentrant newer gateways and spec ordering", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let session = link.session().expect("session stands");
        let mut counts = link.gateways();
        let mut pushes = link.spec_pushes();

        // Re-entrant newer gateway count inside count waker completes without deadlock and stays latest.
        let link_w = link.clone();
        let (w_count, waker_count) = fn_waker(move || {
            link_w.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(5),
                    ..ControllerFrame::default()
                },
            );
        });
        {
            let mut next_count = pin!(counts.changed());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&waker_count))
                .is_pending());
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(3),
                    ..ControllerFrame::default()
                },
            );
            assert!(w_count.ran.load(Ordering::SeqCst));
        }
        assert_eq!(*link.gateways().borrow(), 5);

        // Re-entrant newer spec push inside spec waker completes without deadlock and stays latest.
        let link_w = link.clone();
        let (w_spec, waker_spec) = fn_waker(move || {
            link_w.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    frame: Some(spec_push(8, b"newer")),
                    ..ControllerFrame::default()
                },
            );
        });
        {
            let mut next_push = pin!(pushes.next());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&waker_spec))
                .is_pending());
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    frame: Some(spec_push(7, b"older")),
                    ..ControllerFrame::default()
                },
            );
            assert!(w_spec.ran.load(Ordering::SeqCst));
            let got = within(next_push).await.expect("latest spec push");
            assert_eq!(got.generation, 8);
            assert_eq!(got.document, b"newer");
        }

        // Two distinct SpecPush frames with identical contents must still wake readers.
        let mut next_dup = pin!(pushes.next());
        assert!(poll(next_dup.as_mut()).is_pending());
        link.shared.read_session(
            session,
            ControllerFrame {
                term: WELCOME_TERM,
                frame: Some(spec_push(8, b"newer")),
                ..ControllerFrame::default()
            },
        );
        let dup = within(next_dup).await.expect("identical repeat push wakes");
        assert_eq!(dup.generation, 8);
    });
}

#[test]
fn direct_read_session_unwind_contains_secondary_panics() {
    block_in_thread("direct read_session unwind containment", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let session = link.session().expect("session stands");
        let mut counts = link.gateways();
        let mut pushes = link.spec_pushes();

        let (p_count, w_count) = panic_waker("direct gateways panic");
        let (p_spec, w_spec) = panic_waker("direct spec panic");
        let mut next_count = pin!(counts.changed());
        let mut next_push = pin!(pushes.next());
        assert!(next_count
            .as_mut()
            .poll(&mut Context::from_waker(&w_count))
            .is_pending());
        assert!(next_push
            .as_mut()
            .poll(&mut Context::from_waker(&w_spec))
            .is_pending());

        let err = catch_unwind(AssertUnwindSafe(|| {
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(9),
                    frame: Some(spec_push(12, b"v3")),
                    ..ControllerFrame::default()
                },
            );
        }))
        .expect_err("first panic must resume");
        assert_eq!(panic_str(err.as_ref()), Some("direct gateways panic"));
        assert!(p_count.ran.load(Ordering::SeqCst));
        assert!(p_spec.ran.load(Ordering::SeqCst));
        assert_eq!(*link.gateways().borrow(), 9);
        assert_eq!(
            within(next_push).await.expect("spec published").generation,
            12
        );
    });
}

#[test]
fn concurrent_publishers_preserve_latest_gateways_and_spec() {
    block_in_thread(
        "concurrent publishers preserve latest watch state",
        || async {
            let mut peer = Peer::patient(1);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");
            let counts = link.gateways();
            let spec_rx = link.shared.spec_pushes();

            // Hold counts read lock so a spawned publisher blocks until state.gateways advances to 5.
            let held = counts.borrow();
            let reader = thread::spawn({
                let link = link.clone();
                move || {
                    link.shared.read_session(
                        session,
                        ControllerFrame {
                            term: WELCOME_TERM,
                            gateways: Some(3),
                            ..ControllerFrame::default()
                        },
                    );
                }
            });
            spin_until("count 3 staged", || link.shared.state().gateways == 3);
            thread::sleep(Duration::from_millis(20));
            link.shared.state().gateways = 5;
            drop(held);
            reader.join().expect("gateways publisher");
            assert_eq!(*link.gateways().borrow(), 5);

            // Superseded spec publisher must neither overwrite with stale gen 7 nor prematurely expose gen 8.
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    frame: Some(spec_push(6, b"base")),
                    ..ControllerFrame::default()
                },
            );
            assert_eq!(
                spec_rx.borrow().as_ref().map(|(_, p)| p.generation),
                Some(6)
            );
            let held_spec = spec_rx.borrow();
            let spec_reader = thread::spawn({
                let link = link.clone();
                move || {
                    link.shared.read_session(
                        session,
                        ControllerFrame {
                            term: WELCOME_TERM,
                            frame: Some(spec_push(7, b"older")),
                            ..ControllerFrame::default()
                        },
                    );
                }
            });
            spin_until("spec 7 staged", || {
                link.shared.state().spec.as_ref().map(|(_, p)| p.generation) == Some(7)
            });
            thread::sleep(Duration::from_millis(20));
            link.shared.state().spec = Some((
                session,
                Arc::new(SpecPush {
                    generation: 8,
                    document: b"newer".to_vec(),
                    format: "yaml".to_owned(),
                    ..SpecPush::default()
                }),
            ));
            drop(held_spec);
            spec_reader.join().expect("superseded spec publisher");
            assert_eq!(
                spec_rx.borrow().as_ref().map(|(_, p)| p.generation),
                Some(6),
                "superseded publisher must leave watch unchanged for the newer publisher"
            );

            // Concurrent real spec publishers racing on the watch write lock converge to latest gen 10.
            let held_spec = spec_rx.borrow();
            let older = thread::spawn({
                let link = link.clone();
                move || {
                    link.shared.read_session(
                        session,
                        ControllerFrame {
                            term: WELCOME_TERM,
                            frame: Some(spec_push(9, b"older")),
                            ..ControllerFrame::default()
                        },
                    );
                }
            });
            spin_until("spec 9 staged", || {
                link.shared.state().spec.as_ref().map(|(_, p)| p.generation) == Some(9)
            });
            thread::sleep(Duration::from_millis(20));
            let newer = thread::spawn({
                let link = link.clone();
                move || {
                    link.shared.read_session(
                        session,
                        ControllerFrame {
                            term: WELCOME_TERM,
                            frame: Some(spec_push(10, b"newer")),
                            ..ControllerFrame::default()
                        },
                    );
                }
            });
            spin_until("spec 10 staged", || {
                link.shared.state().spec.as_ref().map(|(_, p)| p.generation) == Some(10)
            });
            drop(held_spec);
            older.join().expect("older spec publisher");
            newer.join().expect("newer spec publisher");
            assert_eq!(
                spec_rx.borrow().as_ref().map(|(_, p)| p.generation),
                Some(10)
            );
        },
    );
}

#[test]
fn delayed_spec_publisher_cannot_expose_replacement_spec_before_its_count() {
    block_in_thread(
        "delayed spec publisher vs replacement session count",
        || async {
            // Case 1: old reader parked before publish_spec must not expose replacement session's spec early.
            let mut peer = Peer::patient(1);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session1 = link.session().expect("session 1");
            link.shared.read_session(
                session1,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(2),
                    ..ControllerFrame::default()
                },
            );
            assert_eq!(*link.gateways().borrow(), 2);

            let mut counts = link.gateways();
            let mut pushes = link.spec_pushes();
            let counts_rx = link.gateways();
            let spec_rx = link.shared.spec_pushes();

            let (w_old_count, waker_old_count) = fn_waker(|| {});
            let counts_held = Arc::new(AtomicBool::new(false));
            let spec_woke_early = Arc::new(AtomicBool::new(false));
            let spec_seen_count = Arc::new(AtomicU32::new(0));
            let (held_w, early_w, sc_w, link_w) = (
                Arc::clone(&counts_held),
                Arc::clone(&spec_woke_early),
                Arc::clone(&spec_seen_count),
                link.clone(),
            );
            let (w_spec, waker_spec) = fn_waker(move || {
                if held_w.load(Ordering::SeqCst) {
                    early_w.store(true, Ordering::SeqCst);
                } else {
                    sc_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
                }
            });

            let mut next_count = pin!(counts.changed());
            let mut next_push = pin!(pushes.next());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&waker_old_count))
                .is_pending());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&waker_spec))
                .is_pending());

            let held_spec = spec_rx.borrow();
            let old_reader = thread::spawn({
                let link = link.clone();
                move || {
                    link.shared.read_session(
                        session1,
                        ControllerFrame {
                            term: WELCOME_TERM,
                            gateways: Some(3),
                            frame: Some(spec_push(7, b"old")),
                            ..ControllerFrame::default()
                        },
                    );
                }
            });
            within(w_old_count.done.notified()).await;

            // Old reader finished publish_gateways (count=3) and is now parked on held_spec.
            counts_held.store(true, Ordering::SeqCst);
            let held_counts = counts_rx.borrow();
            assert_eq!(*held_counts, 3);
            let _next = Peer::session(
                link.clone(),
                Endpoint::from_static(NOWHERE),
                welcome(1, GRACE),
            );
            let session2 = link.session().expect("session 2");
            assert_ne!(session1, session2);

            let new_reader = thread::spawn({
                let link = link.clone();
                move || {
                    link.shared.read_session(
                        session2,
                        ControllerFrame {
                            term: WELCOME_TERM,
                            gateways: Some(5),
                            frame: Some(spec_push(8, b"replacement")),
                            ..ControllerFrame::default()
                        },
                    );
                }
            });
            spin_until("replacement count 5 and spec 8 staged", || {
                let state = link.shared.state();
                state.gateways == 5
                    && state.spec.as_ref().map(|(s, p)| (*s, p.generation)) == Some((session2, 8))
            });

            // Resume old reader while new reader is still blocked publishing count 5.
            drop(held_spec);
            old_reader.join().expect("old reader");
            assert!(
                spec_rx.borrow().is_none(),
                "delayed old publisher must not expose replacement spec while count is stale"
            );
            assert!(!spec_woke_early.load(Ordering::SeqCst));
            assert!(!w_spec.ran.load(Ordering::SeqCst));
            assert_eq!(*held_counts, 3);

            counts_held.store(false, Ordering::SeqCst);
            drop(held_counts);
            new_reader.join().expect("new reader");
            assert_eq!(*link.gateways().borrow(), 5);
            assert!(w_spec.ran.load(Ordering::SeqCst));
            assert_eq!(
                spec_seen_count.load(Ordering::SeqCst),
                5,
                "spec watcher must observe replacement gateway count before spec"
            );
            let push = within(next_push).await.expect("replacement spec published");
            assert_eq!(push.generation, 8);

            // Case 2: same-count Spec frame (`moved == false`) publishes staged count before waking spec watcher.
            let mut peer2 = Peer::patient(1);
            peer2.read_hello().await;
            let link2 = peer2.link.clone();
            let s1 = link2.session().expect("session 1");
            link2.shared.read_session(
                s1,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(2),
                    ..ControllerFrame::default()
                },
            );
            assert_eq!(*link2.gateways().borrow(), 2);

            let mut pushes2 = link2.spec_pushes();
            let seen2 = Arc::new(AtomicU32::new(0));
            let (s2_w, l2_w) = (Arc::clone(&seen2), link2.clone());
            let (w_spec2, waker_spec2) = fn_waker(move || {
                s2_w.store(*l2_w.gateways().borrow(), Ordering::SeqCst);
            });
            let mut next_push2 = pin!(pushes2.next());
            assert!(next_push2
                .as_mut()
                .poll(&mut Context::from_waker(&waker_spec2))
                .is_pending());

            // Stage count 5 with watch still at 2 and no competing publisher, then deliver same-count spec.
            link2.shared.state().gateways = 5;
            assert_eq!(*link2.gateways().borrow(), 2);
            link2.shared.read_session(
                s1,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(5),
                    frame: Some(spec_push(9, b"same-count")),
                    ..ControllerFrame::default()
                },
            );
            assert!(w_spec2.ran.load(Ordering::SeqCst));
            assert_eq!(
                seen2.load(Ordering::SeqCst),
                5,
                "same-count spec must publish staged gateway count before waking spec watcher"
            );
            assert_eq!(*link2.gateways().borrow(), 5);
            assert_eq!(
                within(next_push2)
                    .await
                    .expect("spec 9 published")
                    .generation,
                9
            );
        },
    );
}

#[test]
fn post_send_pre_accept_redial_and_abandonment_gate_transitions() {
    block_in_thread(
        "post_send_pre_accept_redial_and_abandonment_gate_transitions",
        || async {
            // Part A: read_decide completes sender.send before Pending polls; redial cancels the
            // open gate, restores chosen decode 80 before Hello, wakes Pending::wait with Ended
            // without emitting Released(Decode), and marks the ask unanswered so retry sets again.
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");
            let pair = link
                .shared
                .begin_kept(request(1), None, 0)
                .expect("pair queued");
            let _ = within(peer.requests.next()).await.expect("pair sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(96, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair.wait()).await.expect("pair delivered");
            link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 96,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(peer.reports.next()).await.expect("dispatch");
            let pending = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(96),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("decode_of queued");
            let _ = within(peer.requests.next()).await.expect("decode_of sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![2],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(96, 70, 82)),
                    encode: None,
                },
            );
            let _old = peer.redial_speaking(8, PAGED_FROM);
            let _hello = within(peer.reports.next()).await.expect("redial hello");
            let page = within(peer.reports.next()).await.expect("redial page");
            let Some(gateway_frame::Frame::HelloPage(redial_page)) = page.frame else {
                panic!("expected HelloPage, got {page:?}");
            };
            let decode = redial_page
                .leases
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("redial page lists decode");
            assert_eq!(
                (decode.worker_id, decode.dispatched, decode.chosen),
                (80, false, true),
                "post-send pre-accept redial must restore chosen decode 80 before Hello"
            );
            assert!(
                matches!(
                    within(pending.wait()).await,
                    Err(DecisionUnavailable::Ended)
                ),
                "Pending::wait must return Ended when redial cancelled the gate before acceptance"
            );
            assert!(
                poll(pin!(peer.reports.next())).is_pending(),
                "session-cancelled post-send decode must not emit Released(Decode)"
            );
            assert!(link.shared.state().line.is_empty());
            let _retry = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(96),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("retry queued");
            let emitted = within(peer.requests.next()).await.expect("emitted retry");
            assert!(
                emitted.again,
                "post-send pre-accept redial must mark ask unanswered so retry sets again:true"
            );

            // Part B: Pending::answered_by must also return Ended after post-send pre-accept redial.
            let mut peer_b = Peer::speaking(8, PAGED_FROM);
            peer_b.read_hello().await;
            let link_b = peer_b.link.clone();
            let session_b = link_b.session().expect("session b stands");
            let pair_b = link_b
                .shared
                .begin_kept(request(10), None, 0)
                .expect("pair b queued");
            let _ = within(peer_b.requests.next()).await.expect("pair b sent");
            link_b.shared.read_decide(
                session_b,
                DecideAnswer {
                    request_id: vec![10],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(97, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_b.wait()).await.expect("pair b delivered");
            let mut pending_b = link_b
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(97),
                        ..request(11)
                    },
                    None,
                    0,
                )
                .expect("decode_of b queued");
            let _ = within(peer_b.requests.next())
                .await
                .expect("decode_of b sent");
            link_b.shared.read_decide(
                session_b,
                DecideAnswer {
                    request_id: vec![11],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(97, 70, 82)),
                    encode: None,
                },
            );
            let _old_b = peer_b.redial_speaking(8, PAGED_FROM);
            assert!(
                matches!(within(pending_b.answered_by(None)).await, Ok(Err(_))),
                "Pending::answered_by must return Ended when redial cancelled the gate"
            );
            let _ = within(peer_b.reports.next()).await.expect("b hello");
            let _ = within(peer_b.reports.next()).await.expect("b page");
            assert!(poll(pin!(peer_b.reports.next())).is_pending());
            assert!(link_b.shared.state().line.is_empty());

            // Part C (converse): once Pending::wait accepts the answer before redial, Hello keeps
            // issued worker 82 and does not mark the ask unanswered.
            let mut peer_c = Peer::speaking(8, PAGED_FROM);
            peer_c.read_hello().await;
            let link_c = peer_c.link.clone();
            let session_c = link_c.session().expect("session c stands");
            let pair_c = link_c
                .shared
                .begin_kept(request(20), None, 0)
                .expect("pair c queued");
            let _ = within(peer_c.requests.next()).await.expect("pair c sent");
            link_c.shared.read_decide(
                session_c,
                DecideAnswer {
                    request_id: vec![20],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(98, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_c.wait()).await.expect("pair c delivered");
            let pending_c = link_c
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(98),
                        ..request(21)
                    },
                    None,
                    0,
                )
                .expect("decode_of c queued");
            let _ = within(peer_c.requests.next())
                .await
                .expect("decode_of c sent");
            link_c.shared.read_decide(
                session_c,
                DecideAnswer {
                    request_id: vec![21],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(98, 70, 82)),
                    encode: None,
                },
            );
            assert!(
                within(pending_c.wait()).await.is_ok(),
                "accepted decode_of before redial must deliver normally"
            );
            let _old_c = peer_c.redial_speaking(8, PAGED_FROM);
            let _ = within(peer_c.reports.next()).await.expect("c hello");
            let page_c = within(peer_c.reports.next()).await.expect("c page");
            let Some(gateway_frame::Frame::HelloPage(redial_c)) = page_c.frame else {
                panic!("expected HelloPage, got {page_c:?}");
            };
            let decode_c = redial_c
                .leases
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("c page lists decode");
            assert_eq!(
                (decode_c.worker_id, decode_c.dispatched, decode_c.chosen),
                (82, false, false),
                "accepted decode_of before redial must stay issued at 82"
            );
            let _next_c = link_c
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(98),
                        ..request(21)
                    },
                    None,
                    0,
                )
                .expect("reused id queued");
            let emitted_c = within(peer_c.requests.next()).await.expect("emitted c");
            assert!(
                !emitted_c.again,
                "accepted decode_of must not be marked unanswered"
            );

            // Part D (converse): dropping Pending after read_decide sent with no redial is caller
            // abandonment: restores chosen 80 while reports are closed and queues Released(Decode).
            let mut peer_d = Peer::speaking(8, PAGED_FROM);
            peer_d.read_hello().await;
            let link_d = peer_d.link.clone();
            let session_d = link_d.session().expect("session d stands");
            let pair_d = link_d
                .shared
                .begin_kept(request(30), None, 0)
                .expect("pair d queued");
            let _ = within(peer_d.requests.next()).await.expect("pair d sent");
            link_d.shared.read_decide(
                session_d,
                DecideAnswer {
                    request_id: vec![30],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(99, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair_d.wait()).await.expect("pair d delivered");
            let pending_d = link_d
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(99),
                        ..request(31)
                    },
                    None,
                    0,
                )
                .expect("decode_of d queued");
            let _ = within(peer_d.requests.next())
                .await
                .expect("decode_of d sent");
            peer_d.reports = Box::pin(tokio_stream::empty());
            link_d.shared.read_decide(
                session_d,
                DecideAnswer {
                    request_id: vec![31],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(99, 70, 82)),
                    encode: None,
                },
            );
            drop(pending_d);
            let (count_d, listed_d) = hello_leases(&link_d);
            assert_eq!(count_d, 2);
            let decode_d = listed_d
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("d lists restored decode");
            assert_eq!(
                (decode_d.worker_id, decode_d.dispatched, decode_d.chosen),
                (80, false, true),
                "caller drop after send with reports closed must restore chosen 80"
            );
            assert_eq!(link_d.shared.state().line.len(), 1);
            assert!(matches!(
                &link_d.shared.state().line[0].1,
                gateway_frame::Frame::Released(Released {
                    what: Some(released::What::LeaseId(99)),
                    ..
                })
            ));
        },
    );
}

#[test]
fn cancelled_provisional_decode_panicking_waker_clears_record_and_wait_mark() {
    block_in_thread(
        "cancelled_provisional_decode_panicking_waker_clears_record_and_wait_mark",
        || async {
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");
            let pair = link
                .shared
                .begin_kept(request(1), None, 0)
                .expect("pair queued");
            let _ = within(peer.requests.next()).await.expect("pair sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(101, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair.wait()).await.expect("pair delivered");
            let mark = link.waits_put_out(101).expect("pair wait mark");
            link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
                lease_id: 101,
                target_index: 0,
                side: Side::Prefill.into(),
                since_decision_micros: 0,
            }));
            let _ = within(peer.reports.next()).await.expect("dispatch");

            let mut pending = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(101),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("decode_of queued");
            let _ = within(peer.requests.next()).await.expect("decode_of sent");

            let (pw, waker) = panic_waker("cancelled decode waiter panicked");
            let mut cx = Context::from_waker(&waker);
            assert!(Pin::new(&mut pending.answer).poll(&mut cx).is_pending());

            let peer_slot = Rc::new(RefCell::new(Some(peer)));
            let old_slot = Rc::new(RefCell::new(None));
            let (peer_hook, old_hook) = (Rc::clone(&peer_slot), Rc::clone(&old_slot));
            let _clear = session::test_hook::on_before_decide_send(move || {
                let mut peer_ref = peer_hook.borrow_mut();
                let peer_mut = peer_ref.as_mut().expect("peer stands");
                *old_hook.borrow_mut() = Some(peer_mut.redial_speaking(8, PAGED_FROM));
            });

            let panicked = catch_unwind(AssertUnwindSafe(|| {
                link.shared.read_decide(
                    session,
                    DecideAnswer {
                        request_id: vec![2],
                        term: WELCOME_TERM,
                        answer: Some(picked_decode_call(101, 70, 82)),
                        encode: None,
                    },
                );
            }));
            let payload = panicked.expect_err("dropping unsent sender must wake panicking waker");
            assert_eq!(
                payload.downcast_ref::<&'static str>(),
                Some(&"cancelled decode waiter panicked")
            );
            assert!(pw.ran.load(Ordering::SeqCst));

            drop(old_slot.borrow_mut().take());
            let mut next_peer = peer_slot.borrow_mut().take().expect("replacement peer");
            let _hello = within(next_peer.reports.next())
                .await
                .expect("replacement hello");
            let page = within(next_peer.reports.next())
                .await
                .expect("replacement page");
            let Some(gateway_frame::Frame::HelloPage(redial_page)) = page.frame else {
                panic!("expected HelloPage, got {page:?}");
            };
            let decode = redial_page
                .leases
                .iter()
                .find(|a| a.lease.as_ref().map(Lease::side) == Some(Side::Decode))
                .expect("redial page lists decode");
            assert_eq!((decode.worker_id, decode.chosen), (80, true));
            assert!(
                poll(pin!(next_peer.reports.next())).is_pending(),
                "session-cancelled decode must not emit Released(Decode)"
            );
            assert!(link.shared.state().line.is_empty());

            // Completing the prefill must remove the restored chosen decode and end its wait mark,
            // proving no stale provisional record survived the waker unwind.
            link.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id: 101,
                side: Side::Prefill.into(),
                ..Completed::default()
            }));
            let completed = within(next_peer.reports.next())
                .await
                .expect("prefill completed");
            assert!(matches!(
                completed.frame,
                Some(gateway_frame::Frame::Completed(Completed {
                    lease_id: 101,
                    ..
                }))
            ));
            assert!(
                !link.shared.state().decodes.contains_key(&101),
                "provisional record must not survive waker panic and retain decode after prefill completion"
            );
            assert!(
                !mark.put_out(),
                "wait mark must be ended once prefill completes after waker panic"
            );

            // Also verify prefill completing BEFORE redial (while read_decide is unlocked) cleans
            // up the decode and its wait mark on session cancellation.
            let pair2 = link
                .shared
                .begin_kept(request(3), None, 0)
                .expect("pair2 queued");
            let _ = within(next_peer.requests.next()).await.expect("pair2 sent");
            let session2 = link.session().expect("session2 stands");
            link.shared.read_decide(
                session2,
                DecideAnswer {
                    request_id: vec![3],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(102, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair2.wait()).await.expect("pair2 delivered");
            let mark2 = link.waits_put_out(102).expect("pair2 wait mark");
            let mut pending2 = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(102),
                        ..request(4)
                    },
                    None,
                    0,
                )
                .expect("decode_of2 queued");
            let _ = within(next_peer.requests.next())
                .await
                .expect("decode_of2 sent");
            let (pw2, waker2) = panic_waker("cancelled decode waiter 2 panicked");
            let mut cx2 = Context::from_waker(&waker2);
            assert!(Pin::new(&mut pending2.answer).poll(&mut cx2).is_pending());

            let peer2_slot = Rc::new(RefCell::new(Some(next_peer)));
            let old2_slot = Rc::new(RefCell::new(None));
            let (p2_hook, o2_hook, l2_hook) =
                (Rc::clone(&peer2_slot), Rc::clone(&old2_slot), link.clone());
            let _clear2 = session::test_hook::on_before_decide_send(move || {
                l2_hook.queue_frame(gateway_frame::Frame::Completed(Completed {
                    lease_id: 102,
                    side: Side::Prefill.into(),
                    ..Completed::default()
                }));
                let mut peer_ref = p2_hook.borrow_mut();
                let peer_mut = peer_ref.as_mut().expect("peer2 stands");
                *o2_hook.borrow_mut() = Some(peer_mut.redial_speaking(8, PAGED_FROM));
            });
            let panicked2 = catch_unwind(AssertUnwindSafe(|| {
                link.shared.read_decide(
                    session2,
                    DecideAnswer {
                        request_id: vec![4],
                        term: WELCOME_TERM,
                        answer: Some(picked_decode_call(102, 70, 82)),
                        encode: None,
                    },
                );
            }));
            assert!(panicked2.is_err());
            assert!(pw2.ran.load(Ordering::SeqCst));
            drop(old2_slot.borrow_mut().take());
            let mut final_peer = peer2_slot.borrow_mut().take().expect("final peer");
            let _hello2 = within(final_peer.reports.next())
                .await
                .expect("final hello");
            let replayed2 = within(final_peer.reports.next())
                .await
                .expect("replayed whole-pair release");
            assert_eq!(
                replayed2.frame,
                Some(release(
                    102,
                    Side::Unspecified,
                    released::Reason::LateDecision
                ))
            );
            assert!(
                poll(pin!(final_peer.reports.next())).is_pending(),
                "no extra report after whole-pair release"
            );
            assert!(
                !link.shared.state().decodes.contains_key(&102),
                "session cancellation after prefill completion must prune the restored chosen decode"
            );
            assert!(
                !mark2.put_out(),
                "session cancellation after prefill completion must end the pair wait mark"
            );
            drop(pending);
            drop(pending2);
        },
    );
}

#[cfg(feature = "controller")]
#[tokio::test]
async fn session_cancelled_provisional_decode_after_ended_prefill_frees_controller_pair_with_ticket(
) {
    use std::net::{Ipv4Addr, SocketAddr};

    use tokio::sync::oneshot;
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::{metadata::AsciiMetadataValue, Request};

    use crate::{
        engine::{
            decision::{Pair as EnginePair, Target as EngineTarget, Targets},
            sticky_sessions::SessionVerdict,
            view::{fingerprint, Session as EngineSession, WorkerId},
        },
        service::{
            client::hello,
            controller::{
                Config, Controller, Listener, Scope, State as ControllerState, PRINCIPAL_ENTRY,
            },
        },
        store::{
            DecodeMark, DecodeSide, GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord,
        },
        tracking::lease::{
            Dispatch, Lease as TrackedLease, LeaseKind as TrackedKind, Side as TrackedSide,
        },
    };

    let loopback = || SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let mut cfg = Config::of(
        "test-controller-live-pending".to_owned(),
        vec![
            Listener::of("gateway".to_owned(), loopback(), vec![Scope::Gateway], None),
            Listener::of("control".to_owned(), loopback(), vec![Scope::Control], None),
            Listener::of(
                "replication".to_owned(),
                loopback(),
                vec![Scope::Replication],
                None,
            ),
        ],
        loopback(),
    );
    cfg.shutdown_settle = Duration::from_millis(50);
    cfg.shutdown_grace = Duration::from_secs(5);
    cfg.decide_shards = 1;

    let mut controller = Controller::bind(cfg).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let store = controller.store();
    let gateway = GatewayId(fingerprint(GATEWAY.as_bytes()));

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });

    let probe = async {
        assert_eq!(
            readiness.wait_for(ControllerState::Leader).await,
            Some(ControllerState::Leader)
        );
        let addr = addresses.of(Scope::Gateway).expect("gateway listener");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");

        let stating = |stream: ReceiverStream<GatewayFrame>| {
            let mut req = Request::new(stream);
            req.metadata_mut()
                .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(GATEWAY));
            req
        };

        let (first_tx, first_rx) = mpsc::channel(8);
        let mut first_in = client
            .session(stating(ReceiverStream::new(first_rx)))
            .await
            .expect("first session")
            .into_inner();
        first_tx
            .send(hello(GATEWAY, 0, 0, Vec::new()))
            .await
            .expect("send hello");
        let welcome_frame = within(first_in.message())
            .await
            .expect("welcome ok")
            .expect("welcome frame");
        let leading = welcome_frame.term;
        assert!(matches!(
            welcome_frame.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));

        let lease_id = (leading << LeaseId::MINTED_UNDER) | 97;
        let now = StdInstant::now();
        let mut chosen_targets = Targets::new();
        chosen_targets.push(EngineTarget {
            id: WorkerId(70),
            dp_rank: 0,
            pair: Some(EnginePair {
                decode_id: WorkerId(80),
                decode_dp_rank: 1,
                ..EnginePair::default()
            }),
            ..EngineTarget::default()
        });
        let prefill_record = LeaseRecord {
            lease: TrackedLease {
                id: LeaseId(lease_id),
                kind: TrackedKind::Credit,
                side: TrackedSide::Prefill,
                booked: WorkerId(70),
                ..TrackedLease::default()
            },
            gateway,
            request: 3,
            target: WorkerId(70),
            picked: PickRecord::of(&chosen_targets),
            decode: Some(DecodeMark),
            untold: false,
            term: leading,
            issued_at: now,
            dispatch_deadline: now + Duration::from_secs(600),
            state: LeaseState::ISSUED,
        };
        let chosen_decode = DecodeSide {
            target: WorkerId(80),
            picked: PickRecord::of_decodes(&chosen_targets),
            session: EngineSession::NONE,
            session_verdict: SessionVerdict::None,
            state: LeaseState::Chosen,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_pair(prefill_record, chosen_decode)
            .expect("issue pair");
        assert!(store.dispatched(
            gateway,
            LeaseId(lease_id),
            Dispatch {
                target_index: 0,
                side: TrackedSide::Prefill,
                ..Dispatch::default()
            },
            now,
        ));
        let mut called_targets = Targets::new();
        called_targets.push(EngineTarget {
            id: WorkerId(70),
            dp_rank: 0,
            pair: Some(EnginePair {
                decode_id: WorkerId(82),
                decode_dp_rank: 1,
                ..EnginePair::default()
            }),
            ..EngineTarget::default()
        });
        let issued_decode = DecodeSide {
            target: WorkerId(82),
            picked: PickRecord::of_decodes(&called_targets),
            session: EngineSession::from_raw(10),
            session_verdict: SessionVerdict::None,
            state: LeaseState::ISSUED,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_decode(gateway, LeaseId(lease_id), issued_decode, now)
            .expect("issue decode");
        assert_eq!(MemoryStore::live(&store, gateway), 1);
        assert_eq!(
            store.dispatched_sides(gateway, true),
            vec![(LeaseId(lease_id), Some(TrackedSide::Prefill))]
        );

        drop(first_tx);
        drop(first_in);

        // Ticket 500 keeps Hello.resume false; Pending stays live while Completed(Prefill) sits
        // unread in open.unread and the session redials within grace.
        let mut peer = Peer::speaking(8, PAGED_FROM);
        peer.read_hello().await;
        let link = peer.link.clone();
        let link_session = link.session().expect("session stands");

        let pair_pending = link
            .shared
            .begin_kept(request(3), None, 0)
            .expect("pair queued");
        let _ = within(peer.requests.next()).await.expect("pair sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![3],
                term: WELCOME_TERM,
                answer: Some(picked_prefill_with_chosen_decode(lease_id, 70, 80)),
                encode: None,
            },
        );
        let _ = within(pair_pending.wait()).await.expect("pair delivered");
        let ticket_pending = link
            .shared
            .begin_kept(request(4), None, 0)
            .expect("ticket queued");
        let _ = within(peer.requests.next()).await.expect("ticket sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![4],
                term: WELCOME_TERM,
                answer: Some(queued_ticket(500)),
                encode: None,
            },
        );
        let _ = within(ticket_pending.wait())
            .await
            .expect("ticket delivered");
        link.queue_frame(gateway_frame::Frame::Dispatched(Dispatched {
            lease_id,
            target_index: 0,
            side: Side::Prefill.into(),
            since_decision_micros: 0,
        }));
        let _ = within(peer.reports.next()).await.expect("dispatch");

        let live_pending = link
            .shared
            .begin_kept(
                DecideRequest {
                    decode_of: Some(lease_id),
                    ..request(5)
                },
                None,
                0,
            )
            .expect("decode_of queued");
        let _ = within(peer.requests.next()).await.expect("decode_of sent");
        link.shared.read_decide(
            link_session,
            DecideAnswer {
                request_id: vec![5],
                term: WELCOME_TERM,
                answer: Some(picked_decode_call(lease_id, 70, 82)),
                encode: None,
            },
        );
        // Queue Completed(Prefill) without reading it from peer.reports so hand_back discards it.
        link.queue_frame(gateway_frame::Frame::Completed(Completed {
            lease_id,
            side: Side::Prefill.into(),
            ..Completed::default()
        }));

        // Redial while live_pending is still live and unaccepted, read only the intermediate
        // Hello (leaving the whole-pair release unread), then redial again so hand_back must keep
        // the release across a second disconnect.
        let _old = peer.redial_speaking(8, PAGED_FROM);
        let mid_frame = within(peer.reports.next())
            .await
            .expect("intermediate redial hello");
        let Some(gateway_frame::Frame::Hello(ref mid_hello)) = mid_frame.frame else {
            panic!("expected intermediate Hello, got {mid_frame:?}");
        };
        assert!(!mid_hello.resume, "ticket 500 keeps Hello.resume false");
        assert_eq!(mid_hello.lease_count, 0, "pruned pair is not listed");
        let _mid = peer.redial_speaking(8, PAGED_FROM);
        let (second_tx, second_rx) = mpsc::channel(16);
        let mut second_in = client
            .session(stating(ReceiverStream::new(second_rx)))
            .await
            .expect("second session")
            .into_inner();
        let first_frame = within(peer.reports.next()).await.expect("redial hello");
        let Some(gateway_frame::Frame::Hello(ref said_hello)) = first_frame.frame else {
            panic!("expected Hello, got {first_frame:?}");
        };
        assert!(!said_hello.resume, "ticket 500 keeps Hello.resume false");
        let page_count = usize::from(said_hello.lease_count > 0);
        let mut hello_frame = first_frame;
        hello_frame.term_floor = leading;
        second_tx.send(hello_frame).await.expect("send hello");
        for _ in 0..page_count {
            let mut page = within(peer.reports.next()).await.expect("hello page");
            page.term_floor = leading;
            second_tx.send(page).await.expect("send page");
        }
        let redial_welcome = within(second_in.message())
            .await
            .expect("redial welcome ok")
            .expect("redial welcome frame");
        assert!(matches!(
            redial_welcome.frame,
            Some(controller_frame::Frame::Welcome(_))
        ));

        let mut replayed = Vec::new();
        while let Poll::Ready(Some(mut frame)) = poll(pin!(peer.reports.next())) {
            replayed.push(frame.frame.clone());
            frame.term_floor = leading;
            second_tx.send(frame).await.expect("send replayed report");
        }
        second_tx
            .send(hello(GATEWAY, leading, 0, Vec::new()))
            .await
            .expect("send barrier hello");
        let barrier = loop {
            match within(second_in.message()).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("second session closed before barrier"),
                Err(status) => break status,
            }
        };
        assert_eq!(barrier.code(), Code::FailedPrecondition);
        wait_applied(&store).await;

        assert!(
            store.dispatched_sides(gateway, true).is_empty(),
            "completed prefill must not remain booked on original controller after session cancel"
        );
        assert_eq!(
            MemoryStore::live(&store, gateway),
            0,
            "both prefill and issued decode must be freed on original controller"
        );
        assert_eq!(
            replayed,
            vec![Some(release(
                lease_id,
                Side::Unspecified,
                released::Reason::LateDecision
            ))],
            "session cancel after ended prefill must replay whole-pair release"
        );
        assert!(
            matches!(
                within(live_pending.wait()).await,
                Err(DecisionUnavailable::Ended)
            ),
            "live Pending must observe Ended after session cancellation"
        );
        assert!(
            poll(pin!(peer.reports.next())).is_pending(),
            "accepting Ended must not emit a duplicate release"
        );
        assert!(link.shared.state().leases.is_empty());
        assert!(link.shared.state().decodes.is_empty());
        assert!(link.shared.state().line.is_empty());

        let _ = stop.send(());
    };

    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean controller stop");
}

#[test]
fn retiring_decode_mark_waker_drops_outside_state_lock() {
    block_in_thread(
        "retiring_decode_mark_waker_drops_outside_state_lock",
        || async {
            // Case 1: redial (Shared::seat -> State::close -> reconcile_provisional) drops the
            // last Arc<Mark> after unlocking Shared::state so a re-entrant waker drop cannot deadlock.
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");
            let pair = link
                .shared
                .begin_kept(request(1), None, 0)
                .expect("pair queued");
            let _ = within(peer.requests.next()).await.expect("pair sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(103, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair.wait()).await.expect("pair delivered");
            let mark = link.waits_put_out(103).expect("pair wait mark");
            let (dropped, waker) = drop_waker({
                let link = link.clone();
                move || {
                    let _ = link.stands();
                }
            });
            let mut cx = Context::from_waker(&waker);
            assert!(mark.poll_put_out(&mut cx).is_pending());
            drop(waker);
            // Preemptible::drop only calls ended() and drops its Arc<Mark>, leaving State owning it.
            mark.ended();
            drop(mark);
            assert!(!dropped.load(Ordering::SeqCst));

            let live_pending = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(103),
                        ..request(2)
                    },
                    None,
                    0,
                )
                .expect("decode_of queued");
            let _ = within(peer.requests.next()).await.expect("decode_of sent");
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![2],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(103, 70, 82)),
                    encode: None,
                },
            );
            link.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id: 103,
                side: Side::Prefill.into(),
                ..Completed::default()
            }));
            assert!(
                !dropped.load(Ordering::SeqCst),
                "provisional decode must still own the last Arc<Mark> after prefill completion"
            );

            let _old = peer.redial_speaking(8, PAGED_FROM);
            assert!(
                dropped.load(Ordering::SeqCst),
                "redial must drop retired decode Mark waker outside Shared::state"
            );
            assert!(matches!(
                within(live_pending.wait()).await,
                Err(DecisionUnavailable::Ended)
            ));

            // Case 2: Shared::end (stream close -> State::close -> reconcile_provisional) and
            // State::listed (lapsed lease removal) also drop Mark wakers outside Shared::state.
            let session2 = link.session().expect("session2 stands");
            let pair2 = link
                .shared
                .begin_kept(request(3), None, 0)
                .expect("pair2 queued");
            let _ = within(peer.requests.next()).await.expect("pair2 sent");
            link.shared.read_decide(
                session2,
                DecideAnswer {
                    request_id: vec![3],
                    term: WELCOME_TERM,
                    answer: Some(picked_prefill_with_chosen_decode(104, 70, 80)),
                    encode: None,
                },
            );
            let _ = within(pair2.wait()).await.expect("pair2 delivered");
            let mark2 = link.waits_put_out(104).expect("pair2 wait mark");
            let (dropped2, waker2) = drop_waker({
                let link = link.clone();
                move || {
                    let _ = link.stands();
                }
            });
            let mut cx2 = Context::from_waker(&waker2);
            assert!(mark2.poll_put_out(&mut cx2).is_pending());
            drop(waker2);
            mark2.ended();
            drop(mark2);
            let live_pending2 = link
                .shared
                .begin_kept(
                    DecideRequest {
                        decode_of: Some(104),
                        ..request(4)
                    },
                    None,
                    0,
                )
                .expect("decode_of2 queued");
            let _ = within(peer.requests.next()).await.expect("decode_of2 sent");
            link.shared.read_decide(
                session2,
                DecideAnswer {
                    request_id: vec![4],
                    term: WELCOME_TERM,
                    answer: Some(picked_decode_call(104, 70, 82)),
                    encode: None,
                },
            );
            link.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id: 104,
                side: Side::Prefill.into(),
                ..Completed::default()
            }));
            assert!(!dropped2.load(Ordering::SeqCst));
            peer.end_session().await;
            assert!(
                dropped2.load(Ordering::SeqCst),
                "session end must drop retired decode Mark waker outside Shared::state"
            );
            assert!(matches!(
                within(live_pending2.wait()).await,
                Err(DecisionUnavailable::Ended)
            ));

            // Case 3: normal lease completion (report_locked -> State::left) and lapsed lease
            // cleanup in State::listed drop Mark wakers outside Shared::state.
            let mut peer3 = Peer::speaking(8, PAGED_FROM);
            peer3.read_hello().await;
            let link3 = peer3.link.clone();
            let session3 = link3.session().expect("session3 stands");
            let single = link3
                .shared
                .begin_kept(request(5), None, 0)
                .expect("single queued");
            let _ = within(peer3.requests.next()).await.expect("single sent");
            link3.shared.read_decide(
                session3,
                DecideAnswer {
                    request_id: vec![5],
                    term: WELCOME_TERM,
                    answer: Some(picked_single(105, 70)),
                    encode: None,
                },
            );
            let _ = within(single.wait()).await.expect("single delivered");
            let mark3 = link3.waits_put_out(105).expect("single wait mark");
            let (dropped3, waker3) = drop_waker({
                let link = link3.clone();
                move || {
                    let _ = link.stands();
                }
            });
            let mut cx3 = Context::from_waker(&waker3);
            assert!(mark3.poll_put_out(&mut cx3).is_pending());
            drop(waker3);
            mark3.ended();
            drop(mark3);
            assert!(!dropped3.load(Ordering::SeqCst));
            link3.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id: 105,
                side: Side::Single.into(),
                ..Completed::default()
            }));
            assert!(
                dropped3.load(Ordering::SeqCst),
                "State::left must drop retired Mark waker outside Shared::state"
            );

            let single2 = link3
                .shared
                .begin_kept(request(6), None, 0)
                .expect("single2 queued");
            let _ = within(peer3.requests.next()).await.expect("single2 sent");
            link3.shared.read_decide(
                session3,
                DecideAnswer {
                    request_id: vec![6],
                    term: WELCOME_TERM,
                    answer: Some(picked_single(106, 70)),
                    encode: None,
                },
            );
            let _ = within(single2.wait()).await.expect("single2 delivered");
            let mark4 = link3.waits_put_out(106).expect("single2 wait mark");
            let (dropped4, waker4) = drop_waker({
                let link = link3.clone();
                move || {
                    let _ = link.stands();
                }
            });
            let mut cx4 = Context::from_waker(&waker4);
            assert!(mark4.poll_put_out(&mut cx4).is_pending());
            drop(waker4);
            mark4.ended();
            drop(mark4);
            if let Some(aged) = Instant::now().checked_sub(REMEMBERED_FOR + Duration::from_secs(30))
            {
                link3
                    .shared
                    .state()
                    .leases
                    .get_mut(&106)
                    .expect("single2 held")
                    .made = aged;
            }
            assert!(!dropped4.load(Ordering::SeqCst));
            let _ = link3.shared.hello(GATEWAY, WELCOME_TERM, PAGED_FROM);
            assert!(
                dropped4.load(Ordering::SeqCst),
                "State::listed must drop lapsed Mark waker outside Shared::state"
            );
        },
    );
}

#[test]
fn dropping_report_stream_closes_receiver_under_state_lock() {
    block_paused_in_thread(
        "dropping_report_stream_closes_receiver_under_state_lock",
        || async {
            let mut peer = Peer::patient(8);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");

            for (req_id, lease_id) in [(1u8, 201u64), (2, 202), (3, 203)] {
                let pending = link
                    .shared
                    .begin_kept(request(req_id), None, 0)
                    .expect("single queued");
                let _ = within(peer.requests.next()).await.expect("single sent");
                link.shared.read_decide(
                    session,
                    DecideAnswer {
                        request_id: vec![req_id],
                        term: WELCOME_TERM,
                        answer: Some(picked_single(lease_id, 70)),
                        encode: None,
                    },
                );
                let _ = within(pending.wait()).await.expect("single delivered");
            }

            let hook_ran = Arc::new(AtomicBool::new(false));
            let mark = link.waits_put_out(201).expect("lease 201 wait mark");
            let (_, waker) = drop_waker({
                let link = link.clone();
                let hook_ran = Arc::clone(&hook_ran);
                move || {
                    hook_ran.store(true, Ordering::SeqCst);
                    link.queue_frame(gateway_frame::Frame::Completed(Completed {
                        lease_id: 202,
                        side: Side::Single.into(),
                        ..Completed::default()
                    }));
                }
            });
            let mut cx = Context::from_waker(&waker);
            assert!(mark.poll_put_out(&mut cx).is_pending());
            drop(waker);
            mark.ended();
            drop(mark);

            {
                let mut state = link.shared.state();
                state.line.push_back((
                    Instant::now(),
                    gateway_frame::Frame::Completed(Completed {
                        lease_id: 201,
                        side: Side::Single.into(),
                        ..Completed::default()
                    }),
                    true,
                ));
                for idx in 1..LINE {
                    state.line.push_back((
                        Instant::now(),
                        gateway_frame::Frame::Completed(Completed {
                            lease_id: 10_000 + idx as u64,
                            side: Side::Single.into(),
                            ..Completed::default()
                        }),
                        true,
                    ));
                }
            }

            // Queue one unread frame so Unread::drop -> hand_back evicts lease 201's Mark into
            // retired; its DropWaker sends Completed(202) after Shared::state unlocks.
            link.queue_frame(gateway_frame::Frame::Completed(Completed {
                lease_id: 203,
                side: Side::Single.into(),
                ..Completed::default()
            }));
            assert!(!hook_ran.load(Ordering::SeqCst));

            peer.reports = Box::pin(tokio_stream::empty());

            assert!(
                hook_ran.load(Ordering::SeqCst),
                "retired mark drop must run concurrent completion after unlocking Shared::state"
            );
            assert!(
                link.shared.state().leases.contains_key(&202),
                "concurrent completion must not remove lease 202 into a detached report receiver"
            );
            assert!(
                link.shared.state().line.iter().any(|(_, frame, _)| matches!(
                    frame,
                    gateway_frame::Frame::Completed(done) if done.lease_id == 202
                )),
                "concurrent completion must wait in state.line once Unread::drop closes the receiver"
            );

            let _old = peer.redial(8);
            let first = within(peer.reports.next()).await.expect("redial hello");
            let Some(gateway_frame::Frame::Hello(ref said_hello)) = first.frame else {
                panic!("expected Hello, got {first:?}");
            };
            if said_hello.lease_count > 0 {
                let _ = within(peer.reports.next()).await.expect("hello page");
            }
            let replayed = within(async {
                let mut frames = Vec::with_capacity(LINE);
                for _ in 0..LINE {
                    frames.push(peer.reports.next().await.expect("replayed report").frame);
                }
                frames
            })
            .await;
            assert!(
                replayed.iter().any(|frame| matches!(
                    frame,
                    Some(gateway_frame::Frame::Completed(done)) if done.lease_id == 202
                )),
                "replayed stream must still deliver lease 202's completion"
            );
            assert!(poll(pin!(peer.reports.next())).is_pending());
            assert!(link.shared.state().leases.is_empty());

            let redial_session = link.session().expect("redial session stands");
            let mut retired = Marks::default();
            let mut state = link.shared.state();
            assert!(
                !state
                    .current(redial_session)
                    .expect("redial session open")
                    .reports
                    .is_closed(),
                "report sender starts open before hand_back"
            );
            let mut unread = state
                .current(redial_session)
                .and_then(|open| open.unread.take());
            assert!(unread.is_some(), "redial session holds unread receiver");
            state.hand_back(unread.as_mut(), &mut retired);
            assert!(
                state
                    .current(redial_session)
                    .expect("redial session open")
                    .reports
                    .is_closed(),
                "State::hand_back must close the report receiver before Shared::state unlocks"
            );
            drop(state);
            drop(retired);
            drop(unread);
        },
    );
}

#[test]
fn redial_with_two_panicking_retired_marks_contains_second_panic() {
    block_in_thread(
        "redial_with_two_panicking_retired_marks_contains_second_panic",
        || async {
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");

            let ran1 = Arc::new(AtomicBool::new(false));
            let ran2 = Arc::new(AtomicBool::new(false));
            let first_panic = Arc::new(OnceLock::new());
            let mut live_pendings = Vec::new();

            for (lease_id, pair_req, decode_req, ran, msg) in [
                (301u64, 1u8, 2u8, Arc::clone(&ran1), "redial-mark-1"),
                (302u64, 3u8, 4u8, Arc::clone(&ran2), "redial-mark-2"),
            ] {
                let pair = link
                    .shared
                    .begin_kept(request(pair_req), None, 0)
                    .expect("pair queued");
                let _ = within(peer.requests.next()).await.expect("pair sent");
                link.shared.read_decide(
                    session,
                    DecideAnswer {
                        request_id: vec![pair_req],
                        term: WELCOME_TERM,
                        answer: Some(picked_prefill_with_chosen_decode(lease_id, 70, 80)),
                        encode: None,
                    },
                );
                let _ = within(pair.wait()).await.expect("pair delivered");
                let mark = link.waits_put_out(lease_id).expect("pair wait mark");
                let first_panic = Arc::clone(&first_panic);
                let (_, waker) = drop_waker(move || {
                    ran.store(true, Ordering::SeqCst);
                    let _ = first_panic.set(msg);
                    panic_any(msg);
                });
                let mut cx = Context::from_waker(&waker);
                assert!(mark.poll_put_out(&mut cx).is_pending());
                drop(waker);
                mark.ended();
                drop(mark);

                let live_pending = link
                    .shared
                    .begin_kept(
                        DecideRequest {
                            decode_of: Some(lease_id),
                            ..request(decode_req)
                        },
                        None,
                        0,
                    )
                    .expect("decode_of queued");
                let _ = within(peer.requests.next()).await.expect("decode_of sent");
                link.shared.read_decide(
                    session,
                    DecideAnswer {
                        request_id: vec![decode_req],
                        term: WELCOME_TERM,
                        answer: Some(picked_decode_call(lease_id, 70, 82)),
                        encode: None,
                    },
                );
                link.queue_frame(gateway_frame::Frame::Completed(Completed {
                    lease_id,
                    side: Side::Prefill.into(),
                    ..Completed::default()
                }));
                live_pendings.push(live_pending);
            }

            assert!(!ran1.load(Ordering::SeqCst));
            assert!(!ran2.load(Ordering::SeqCst));

            let panicked = catch_unwind(AssertUnwindSafe(|| {
                let _ = peer.redial_speaking(8, PAGED_FROM);
            }));
            let payload = panicked.expect_err("first panicking retired mark must resume");
            let expected = *first_panic
                .get()
                .expect("first panicking retired mark must record its payload");
            assert_eq!(
                panic_str(payload.as_ref()),
                Some(expected),
                "cleanup must resume the first retired mark panic, not the second"
            );
            assert!(
                ran1.load(Ordering::SeqCst) && ran2.load(Ordering::SeqCst),
                "both retired mark waker destructors must run without double-panic abort"
            );
            assert!(!link.stands());
            assert!(link.shared.state().seated.is_none());
            for pending in live_pendings {
                assert!(matches!(
                    within(pending.wait()).await,
                    Err(DecisionUnavailable::Ended)
                ));
            }
            let _recovered = peer.redial_speaking(8, PAGED_FROM);
            assert!(link.stands());
        },
    );
}

#[test]
fn hello_with_two_panicking_retired_marks_contains_second_panic() {
    block_paused_in_thread(
        "hello_with_two_panicking_retired_marks_contains_second_panic",
        || async {
            let mut peer = Peer::speaking(8, PAGED_FROM);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");

            let ran1 = Arc::new(AtomicBool::new(false));
            let ran2 = Arc::new(AtomicBool::new(false));
            let first_panic = Arc::new(OnceLock::new());

            for (lease_id, req_id, ran, msg) in [
                (303u64, 1u8, Arc::clone(&ran1), "hello-mark-1"),
                (304u64, 2u8, Arc::clone(&ran2), "hello-mark-2"),
            ] {
                let single = link
                    .shared
                    .begin_kept(request(req_id), None, 0)
                    .expect("single queued");
                let _ = within(peer.requests.next()).await.expect("single sent");
                link.shared.read_decide(
                    session,
                    DecideAnswer {
                        request_id: vec![req_id],
                        term: WELCOME_TERM,
                        answer: Some(picked_single(lease_id, 70)),
                        encode: None,
                    },
                );
                let _ = within(single.wait()).await.expect("single delivered");
                let mark = link.waits_put_out(lease_id).expect("single wait mark");
                let first_panic = Arc::clone(&first_panic);
                let (_, waker) = drop_waker(move || {
                    ran.store(true, Ordering::SeqCst);
                    let _ = first_panic.set(msg);
                    panic_any(msg);
                });
                let mut cx = Context::from_waker(&waker);
                assert!(mark.poll_put_out(&mut cx).is_pending());
                drop(waker);
                mark.ended();
                drop(mark);
            }

            advance(REMEMBERED_FOR + Duration::from_secs(30)).await;
            assert!(!ran1.load(Ordering::SeqCst));
            assert!(!ran2.load(Ordering::SeqCst));

            let panicked = catch_unwind(AssertUnwindSafe(|| {
                let _ = link.shared.hello(GATEWAY, WELCOME_TERM, PAGED_FROM);
            }));
            let payload = panicked.expect_err("first panicking retired mark must resume");
            let expected = *first_panic
                .get()
                .expect("first panicking retired mark must record its payload");
            assert_eq!(
                panic_str(payload.as_ref()),
                Some(expected),
                "cleanup must resume the first lapsed mark panic, not the second"
            );
            assert!(
                ran1.load(Ordering::SeqCst) && ran2.load(Ordering::SeqCst),
                "both lapsed mark waker destructors must run without double-panic abort"
            );
            assert!(link.shared.state().leases.is_empty());
        },
    );
}
