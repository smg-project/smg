use std::{
    any::Any,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Weak,
    },
    task::Wake,
};

use parking_lot::Mutex;

use super::*;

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

struct DropLinkWaker {
    link: Mutex<Option<Link>>,
    panic: Option<&'static str>,
    ran: AtomicBool,
}

impl Wake for DropLinkWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        drop(self.link.lock().take());
        if let Some(msg) = self.panic {
            panic_any(msg);
        }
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

fn panic_message(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
}

fn register_pending_ask(link: &Link, id: u8) -> oneshot::Receiver<Delivered> {
    let (sender, receiver) = oneshot::channel();
    let mut state = link.shared.state();
    let open = state.open.as_mut().expect("session stands");
    open.pending.insert(
        Id::of(&[id]),
        Waiting {
            deadline: None,
            answer: Some(sender),
            answered: false,
            mirror: false,
        },
    );
    receiver
}

#[tokio::test]
async fn normal_drop_isolates_panicking_spec_and_gateways_wakers() {
    let link = Link::idle();
    let weak: Weak<Shared> = Arc::downgrade(&link.shared);
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();
    let (p_spec, w_spec) = panic_waker("spec drop panic");
    let (p_gateways, w_gateways) = panic_waker("gateways drop panic");
    let mut next_spec = pin!(pushes.next());
    let mut next_gateways = pin!(counts.changed());
    assert!(next_spec
        .as_mut()
        .poll(&mut Context::from_waker(&w_spec))
        .is_pending());
    assert!(next_gateways
        .as_mut()
        .poll(&mut Context::from_waker(&w_gateways))
        .is_pending());
    assert_eq!(Arc::strong_count(&link.shared), 1);

    let err = catch_unwind(AssertUnwindSafe(|| drop(link)))
        .expect_err("normal drop must resume the first waker panic");
    assert_eq!(panic_message(err.as_ref()), Some("spec drop panic"));
    assert!(p_spec.ran.load(Ordering::SeqCst));
    assert!(p_gateways.ran.load(Ordering::SeqCst));
    assert!(weak.upgrade().is_none(), "Shared must not leak");
    assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
    assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));

    let link = Link::idle();
    let weak = Arc::downgrade(&link.shared);
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();
    let (p_gateways, w_gateways) = panic_waker("gateways only panic");
    let mut next_spec = pin!(pushes.next());
    let mut next_gateways = pin!(counts.changed());
    assert!(poll(next_spec.as_mut()).is_pending());
    assert!(next_gateways
        .as_mut()
        .poll(&mut Context::from_waker(&w_gateways))
        .is_pending());
    let err = catch_unwind(AssertUnwindSafe(|| drop(link)))
        .expect_err("normal drop must resume gateways waker panic");
    assert_eq!(panic_message(err.as_ref()), Some("gateways only panic"));
    assert!(p_gateways.ran.load(Ordering::SeqCst));
    assert!(weak.upgrade().is_none(), "Shared must not leak");
    assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
    assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));
}

#[tokio::test]
async fn unwind_drop_contains_panicking_spec_and_gateways_wakers() {
    let link = Link::idle();
    let weak = Arc::downgrade(&link.shared);
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();
    let (p_spec, w_spec) = panic_waker("spec unwind panic");
    let (p_gateways, w_gateways) = panic_waker("gateways unwind panic");
    let mut next_spec = pin!(pushes.next());
    let mut next_gateways = pin!(counts.changed());
    assert!(next_spec
        .as_mut()
        .poll(&mut Context::from_waker(&w_spec))
        .is_pending());
    assert!(next_gateways
        .as_mut()
        .poll(&mut Context::from_waker(&w_gateways))
        .is_pending());
    assert_eq!(Arc::strong_count(&link.shared), 1);

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _link = link;
        panic_any("outer unwind");
    }))
    .expect_err("outer panic must unwind cleanly");
    assert_eq!(panic_message(err.as_ref()), Some("outer unwind"));
    assert!(p_spec.ran.load(Ordering::SeqCst));
    assert!(p_gateways.ran.load(Ordering::SeqCst));
    assert!(weak.upgrade().is_none(), "Shared must not leak");
    assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
    assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));
}

#[tokio::test]
async fn drop_with_open_session_isolates_open_spec_and_gateways_wakers() {
    for unwinding in [false, true] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let Peer {
            link,
            reports,
            requests,
            controller,
            decide,
            readers,
            ..
        } = peer;
        let weak = Arc::downgrade(&link.shared);
        let rx = register_pending_ask(&link, 1);
        let mut stopped = link.session_end();
        let mut pushes = link.spec_pushes();
        let mut counts = link.serving_bounds();

        let (p_ask, w_ask) = panic_waker("open ask panic");
        let (p_closed, w_closed) = panic_waker("open closed panic");
        let (p_spec, w_spec) = panic_waker("open spec panic");
        let (p_gateways, w_gateways) = panic_waker("open gateways panic");

        let mut ask = pin!(rx);
        let mut closed = pin!(stopped.changed());
        let mut next_spec = pin!(pushes.next());
        let mut next_gateways = pin!(counts.changed());
        assert!(ask
            .as_mut()
            .poll(&mut Context::from_waker(&w_ask))
            .is_pending());
        assert!(closed
            .as_mut()
            .poll(&mut Context::from_waker(&w_closed))
            .is_pending());
        assert!(next_spec
            .as_mut()
            .poll(&mut Context::from_waker(&w_spec))
            .is_pending());
        assert!(next_gateways
            .as_mut()
            .poll(&mut Context::from_waker(&w_gateways))
            .is_pending());
        assert_eq!(Arc::strong_count(&link.shared), 1);

        let err = catch_unwind(AssertUnwindSafe(|| {
            let _link = link;
            if unwinding {
                panic_any("outer open unwind");
            }
        }))
        .expect_err("drop must propagate the expected panic");
        let expected = if unwinding {
            "outer open unwind"
        } else {
            "open ask panic"
        };
        assert_eq!(panic_message(err.as_ref()), Some(expected));
        assert!(p_ask.ran.load(Ordering::SeqCst));
        assert!(p_closed.ran.load(Ordering::SeqCst));
        assert!(p_spec.ran.load(Ordering::SeqCst));
        assert!(p_gateways.ran.load(Ordering::SeqCst));
        assert!(weak.upgrade().is_none(), "Shared must not leak");
        assert!(matches!(poll(ask.as_mut()), Poll::Ready(Err(_))));
        assert!(matches!(poll(closed.as_mut()), Poll::Ready(Err(_))));
        assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
        assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));

        drop((controller, decide, reports, requests));
        Peer::readers_end(readers).await;
    }
}

#[tokio::test(start_paused = true)]
async fn reader_eof_unwind_contains_final_shared_drop_with_panicking_watch_wakers() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let Peer {
        link,
        reports,
        requests,
        controller,
        decide,
        readers,
        ..
    } = peer;
    let weak = Arc::downgrade(&link.shared);
    let rx = register_pending_ask(&link, 1);
    let mut stopped = link.session_end();
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();

    let (p_closed, w_closed) = panic_waker("reader eof closed panic");
    let (p_spec, w_spec) = panic_waker("reader eof spec panic");
    let (p_gateways, w_gateways) = panic_waker("reader eof gateways panic");
    let drop_ask = Arc::new(DropLinkWaker {
        link: Mutex::new(None),
        panic: Some("reader eof ask panic"),
        ran: AtomicBool::new(false),
    });
    let w_ask = Waker::from(Arc::clone(&drop_ask));

    let mut ask = pin!(rx);
    let mut closed = pin!(stopped.changed());
    let mut next_spec = pin!(pushes.next());
    let mut next_gateways = pin!(counts.changed());
    assert!(ask
        .as_mut()
        .poll(&mut Context::from_waker(&w_ask))
        .is_pending());
    assert!(closed
        .as_mut()
        .poll(&mut Context::from_waker(&w_closed))
        .is_pending());
    assert!(next_spec
        .as_mut()
        .poll(&mut Context::from_waker(&w_spec))
        .is_pending());
    assert!(next_gateways
        .as_mut()
        .poll(&mut Context::from_waker(&w_gateways))
        .is_pending());
    assert_eq!(Arc::strong_count(&link.shared), 1);
    *drop_ask.link.lock() = Some(link);

    drop(controller);
    let [controller_reader, decide_reader] = readers;
    let err = within(controller_reader)
        .await
        .expect_err("controller reader must resume its original panic");
    assert!(err.is_panic());
    assert_eq!(
        panic_message(err.into_panic().as_ref()),
        Some("reader eof ask panic")
    );
    assert!(drop_ask.ran.load(Ordering::SeqCst));
    assert!(p_closed.ran.load(Ordering::SeqCst));
    assert!(p_spec.ran.load(Ordering::SeqCst));
    assert!(p_gateways.ran.load(Ordering::SeqCst));
    assert!(weak.upgrade().is_none(), "Shared must not leak");
    assert!(matches!(poll(ask.as_mut()), Poll::Ready(Err(_))));
    assert!(matches!(poll(closed.as_mut()), Poll::Ready(Err(_))));
    assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
    assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));

    drop((decide, reports, requests));
    within(decide_reader)
        .await
        .expect("sibling decide reader must exit cleanly");
}

#[tokio::test]
async fn reader_frame_panic_contains_final_shared_drop_with_panicking_watch_wakers() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let Peer {
        link,
        reports,
        requests,
        controller,
        decide,
        readers,
        ..
    } = peer;
    let weak = Arc::downgrade(&link.shared);
    let rx = register_pending_ask(&link, 1);
    let mut stopped = link.session_end();
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();

    let (p_closed, w_closed) = panic_waker("decide frame closed panic");
    let (p_spec, w_spec) = panic_waker("decide frame spec panic");
    let (p_gateways, w_gateways) = panic_waker("decide frame gateways panic");
    let drop_ask = Arc::new(DropLinkWaker {
        link: Mutex::new(None),
        panic: Some("decide send waker panic"),
        ran: AtomicBool::new(false),
    });
    let w_ask = Waker::from(Arc::clone(&drop_ask));

    let mut ask = pin!(rx);
    let mut closed = pin!(stopped.changed());
    let mut next_spec = pin!(pushes.next());
    let mut next_gateways = pin!(counts.changed());
    assert!(ask
        .as_mut()
        .poll(&mut Context::from_waker(&w_ask))
        .is_pending());
    assert!(closed
        .as_mut()
        .poll(&mut Context::from_waker(&w_closed))
        .is_pending());
    assert!(next_spec
        .as_mut()
        .poll(&mut Context::from_waker(&w_spec))
        .is_pending());
    assert!(next_gateways
        .as_mut()
        .poll(&mut Context::from_waker(&w_gateways))
        .is_pending());
    assert_eq!(Arc::strong_count(&link.shared), 1);
    *drop_ask.link.lock() = Some(link);

    decide
        .as_ref()
        .expect("decide stream open")
        .send(Ok(DecideAnswer {
            request_id: vec![1],
            term: WELCOME_TERM,
            answer: Some(decide_answer::Answer::Busy(Busy::default())),
            encode: None,
        }))
        .expect("decide reader takes answer");

    let [controller_reader, decide_reader] = readers;
    let err = within(decide_reader)
        .await
        .expect_err("decide reader must resume its original panic");
    assert!(err.is_panic());
    assert_eq!(
        panic_message(err.into_panic().as_ref()),
        Some("decide send waker panic")
    );
    assert!(drop_ask.ran.load(Ordering::SeqCst));
    assert!(p_closed.ran.load(Ordering::SeqCst));
    assert!(p_spec.ran.load(Ordering::SeqCst));
    assert!(p_gateways.ran.load(Ordering::SeqCst));
    assert!(weak.upgrade().is_none(), "Shared must not leak");
    assert!(matches!(
        poll(ask.as_mut()),
        Poll::Ready(Ok((Answer::Busy(_), None)))
    ));
    assert!(matches!(poll(closed.as_mut()), Poll::Ready(Err(_))));
    assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
    assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));

    drop((controller, decide, reports, requests));
    within(controller_reader)
        .await
        .expect("sibling controller reader must exit cleanly");
}

#[tokio::test]
async fn reader_clean_eof_final_shared_drop_isolates_panicking_spec_and_gateways_wakers() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let Peer {
        link,
        reports,
        requests,
        controller,
        decide,
        readers,
        ..
    } = peer;
    let weak = Arc::downgrade(&link.shared);
    let rx = register_pending_ask(&link, 1);
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();

    let (p_spec, w_spec) = panic_waker("clean eof spec panic");
    let (p_gateways, w_gateways) = panic_waker("clean eof gateways panic");
    let drop_ask = Arc::new(DropLinkWaker {
        link: Mutex::new(None),
        panic: None,
        ran: AtomicBool::new(false),
    });
    let w_ask = Waker::from(Arc::clone(&drop_ask));

    let mut ask = pin!(rx);
    let mut next_spec = pin!(pushes.next());
    let mut next_gateways = pin!(counts.changed());
    assert!(ask
        .as_mut()
        .poll(&mut Context::from_waker(&w_ask))
        .is_pending());
    assert!(next_spec
        .as_mut()
        .poll(&mut Context::from_waker(&w_spec))
        .is_pending());
    assert!(next_gateways
        .as_mut()
        .poll(&mut Context::from_waker(&w_gateways))
        .is_pending());
    assert_eq!(Arc::strong_count(&link.shared), 1);
    *drop_ask.link.lock() = Some(link);

    drop(controller);
    let [controller_reader, decide_reader] = readers;
    let err = within(controller_reader)
        .await
        .expect_err("controller reader must resume the first watch drop panic");
    assert!(err.is_panic());
    assert_eq!(
        panic_message(err.into_panic().as_ref()),
        Some("clean eof spec panic")
    );
    assert!(drop_ask.ran.load(Ordering::SeqCst));
    assert!(p_spec.ran.load(Ordering::SeqCst));
    assert!(p_gateways.ran.load(Ordering::SeqCst));
    assert!(weak.upgrade().is_none(), "Shared must not leak");
    assert!(matches!(poll(ask.as_mut()), Poll::Ready(Err(_))));
    assert_eq!(poll(next_spec.as_mut()), Poll::Ready(None));
    assert!(matches!(poll(next_gateways.as_mut()), Poll::Ready(Err(_))));

    within(decide_reader)
        .await
        .expect("sibling decide reader must exit cleanly");
    drop((decide, reports, requests));
}
