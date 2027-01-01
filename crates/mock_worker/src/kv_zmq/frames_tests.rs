use std::time::Duration;

use tokio::time::timeout;
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    DealerSocket, SubSocket,
};

use super::*;
use crate::{
    engine::{EngineParams, GenEvent, KvCacheGroup, NewRequest, TimingModel},
    kv_zmq::{bind_ephemeral, run_on, END_SEQ},
};

type Message = Vec<Bytes>;

const WIRES: [Wire; 2] = [Wire::Vllm, Wire::Sglang];
const END: u64 = u64::from_be_bytes(END_SEQ);

fn params() -> EngineParams {
    EngineParams {
        block_size: 16,
        kv_capacity_tokens: 16 * 1024,
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        },
        ..EngineParams::default()
    }
}

fn hybrid() -> EngineParams {
    let window = KvCacheGroup {
        kind: "sliding_window".to_string(),
        sliding_window: 32,
    };
    EngineParams {
        kv_cache_groups: vec![KvCacheGroup::full_attention(), window],
        ..params()
    }
}

fn config(wire: Wire) -> KvZmqConfig {
    KvZmqConfig {
        topic: "kv".to_string(),
        wire,
        ..KvZmqConfig::default()
    }
}

struct Bed {
    engine: Engine,
    live: mpsc::UnboundedReceiver<Message>,
    replay: mpsc::UnboundedSender<ReplayRequest>,
}

fn open(engine: Engine, wire: Wire) -> (Bed, impl Future<Output = ()> + Send) {
    let (live_tx, live) = mpsc::unbounded_channel();
    let (replay, replay_rx) = mpsc::unbounded_channel();
    let publisher = run_frames(engine.clone(), config(wire), live_tx, replay_rx)
        .expect("the wire carries this engine");
    let bed = Bed {
        engine,
        live,
        replay,
    };
    (bed, publisher)
}

/// Runs `script` beside `publisher`; the script drops its bed, and with it the engine.
async fn drive<T>(publisher: impl Future<Output = ()>, script: impl Future<Output = T>) -> T {
    let both = async { tokio::join!(publisher, script) };
    let ((), out) = timeout(Duration::from_secs(20), both)
        .await
        .expect("the publisher ends with its engine");
    out
}

impl Bed {
    async fn request(&self, base: u32) {
        let (events, mut rx) = mpsc::unbounded_channel();
        self.engine.submit(NewRequest {
            request_id: format!("r{base}"),
            prompt_token_ids: (base..base + 64).collect(),
            max_new: 1,
            choice: 0,
            events,
        });
        while let Some(event) = rx.recv().await {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
    }

    fn ask(&self, from: u64) -> oneshot::Receiver<Vec<Message>> {
        let (reply, page) = oneshot::channel();
        let sent = self.replay.send(ReplayRequest { from, reply });
        assert!(sent.is_ok(), "the publisher takes requests");
        page
    }

    async fn page(&self, from: u64) -> Vec<Message> {
        self.ask(from).await.expect("an answered request")
    }

    /// The live messages up to the next one numbered `last`.
    async fn until(&mut self, last: u64) -> Vec<Message> {
        let mut live = Vec::new();
        while live.last().is_none_or(|message| seq(message) != last) {
            live.push(self.live.recv().await.expect("a live message"));
        }
        live
    }
}

fn seq(message: &Message) -> u64 {
    let raw = message[message.len() - 2].as_ref();
    u64::from_be_bytes(raw.try_into().expect("8 bytes"))
}

fn seqs(messages: &[Message]) -> Vec<u64> {
    messages.iter().map(seq).collect()
}

/// Whether the payload stores the first block of [`Bed::request`]'s prompt at `base`.
fn stores(message: &Message, base: u32) -> bool {
    let prompt: Vec<u32> = (base..base + 64).collect();
    let key = Engine::block_keys(&prompt, 16)[0].to_be_bytes();
    message[message.len() - 1].windows(8).any(|at| at == key)
}

/// Zeroes each payload's creation time, which is stamped from the wall clock.
fn unstamped(messages: &[Message]) -> Vec<Message> {
    let mut messages = messages.to_vec();
    for payload in messages.iter_mut().filter_map(|m| m.last_mut()) {
        if !payload.is_empty() {
            let mut bytes = payload.to_vec();
            bytes[2..10].fill(0);
            *payload = bytes.into();
        }
    }
    messages
}

/// The sequence of the engine's first batch: SGLang's startup clear goes before it.
fn first_seq(wire: Wire) -> u64 {
    u64::from(wire == Wire::Sglang)
}

async fn socket_page(dealer: &mut DealerSocket, from: u64, replies: usize) -> Vec<Message> {
    let mut request = ZmqMessage::from(Bytes::new());
    request.push_back(from.to_be_bytes().to_vec().into());
    dealer.send(request).await.expect("send");
    let mut page = Vec::new();
    for _ in 0..replies {
        page.push(dealer.recv().await.expect("reply").into_vec());
    }
    page
}

#[tokio::test]
async fn frames_equal_the_socket_publishers_on_both_wires() {
    for (wire, params, width) in [(Wire::Vllm, hybrid(), 4), (Wire::Sglang, params(), 3)] {
        let engine = Engine::spawn(params);
        let bound = bind_ephemeral(true).await.expect("bind");
        let live_endpoint = bound.endpoint().to_string();
        let replay_endpoint = bound.replay_endpoint().expect("replay").to_string();
        let sockets = run_on(engine.clone(), config(wire), bound);
        let (mut bed, frames) = open(engine, wire);
        let publishers = async {
            let ((), served) = tokio::join!(frames, sockets);
            served.expect("a clean end");
        };
        let script = async move {
            let mut sub = SubSocket::new();
            sub.subscribe("kv").await.expect("subscribe");
            sub.connect(&live_endpoint).await.expect("connect");
            let mut dealer = DealerSocket::new();
            dealer.connect(&replay_endpoint).await.expect("connect");

            // A SUB socket joins late, so it is compared from the first batch it hears.
            let mut heard = Vec::new();
            for base in 0..200 {
                bed.request(base * 100).await;
                if let Ok(message) = timeout(Duration::from_millis(50), sub.recv()).await {
                    heard.push(message.expect("message").into_vec());
                    break;
                }
            }
            assert_eq!(heard.len(), 1, "the SUB socket joined");
            bed.engine.fault_drop(1);
            bed.request(100_000).await;
            bed.engine.fault_duplicate(1);
            bed.request(101_000).await;
            bed.engine.fault_swap(1);
            bed.request(102_000).await;
            bed.request(103_000).await;
            bed.engine.reset();
            bed.request(104_000).await;
            bed.engine.fault_drop_unreplayable(1);
            bed.request(105_000).await;
            bed.request(106_000).await;

            let batches = bed.engine.load_truth().num_kv_batches;
            let last = u64::try_from(batches).expect("a count") - 1 + first_seq(wire);
            while seq(&heard[heard.len() - 1]) < last {
                heard.push(sub.recv().await.expect("message").into_vec());
            }
            let live = bed.until(last).await;
            assert!(heard.len() >= 7, "{:?}", seqs(&heard));
            assert_eq!(live[live.len() - heard.len()..], heard);

            for (from, cap) in [(1, Some(2)), (1, None), (last, None), (last + 1, None)] {
                bed.engine.fault_replay_page_cap(cap);
                let page = bed.page(from).await;
                assert!(page.iter().all(|message| message.len() == width));
                assert_eq!(page, socket_page(&mut dealer, from, page.len()).await);
                assert_eq!(cap.is_none(), seqs(&page).ends_with(&[END]));
            }
            let page = bed.page(0).await;
            let sockets = socket_page(&mut dealer, 0, page.len()).await;
            assert_eq!(unstamped(&page), unstamped(&sockets));
            assert_eq!(seqs(&page)[0], 0);
        };
        Box::pin(drive(publishers, script)).await;
    }
}

#[tokio::test(start_paused = true)]
async fn what_came_before_the_first_poll_is_served() {
    for wire in WIRES {
        let engine = Engine::spawn(params());
        let mut broadcast = engine.subscribe_published();
        let (mut bed, publisher) = open(engine, wire);
        bed.request(0).await;
        broadcast.next().await.expect("the batch is out");
        let first = first_seq(wire);
        let asked = bed.ask(first);

        let script = async move {
            let page = asked.await.expect("an answered request");
            assert_eq!(seqs(&page), [first, END]);
            assert_eq!(page[0].len(), 4 - first as usize);
            let live = bed.until(first).await;
            assert_eq!(seqs(&live), (0..=first).collect::<Vec<_>>());
            assert!(live.iter().all(|message| message[0] == "kv"));
            let batch = &live[first as usize];
            assert!(stores(batch, 0));
            assert_eq!(&batch[1..], &page[0][page[0].len() - 2..]);
            if wire == Wire::Sglang {
                let clear = b"AllBlocksCleared";
                assert!(live[0][2].windows(clear.len()).any(|at| at == clear));
            } else {
                assert_eq!(page[0][1], "kv");
            }
        };
        drive(publisher, script).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_lost_batch_is_replayed_unless_its_drop_is_unreplayable() {
    for wire in WIRES {
        let (mut bed, publisher) = open(Engine::spawn(params()), wire);
        let first = first_seq(wire);
        let script = async move {
            bed.request(0).await;
            bed.engine.fault_drop(1);
            bed.request(1_000).await;
            bed.engine.fault_drop_unreplayable(1);
            bed.request(2_000).await;
            bed.request(3_000).await;
            let live = bed.until(first + 3).await;
            assert_eq!(seqs(&live[first as usize..]), [first, first + 3]);
            let page = bed.page(first).await;
            assert_eq!(seqs(&page), [first, first + 1, first + 3, END]);
        };
        drive(publisher, script).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_copy_repeats_its_sequence_and_a_swapped_pair_goes_out_reversed() {
    for wire in WIRES {
        let (mut bed, publisher) = open(Engine::spawn(params()), wire);
        let first = first_seq(wire);
        let script = async move {
            bed.engine.fault_duplicate(1);
            bed.request(0).await;
            bed.engine.fault_swap(1);
            bed.request(1_000).await;
            bed.request(2_000).await;
            let live = bed.until(first + 1).await;
            let live = &live[first as usize..];
            assert_eq!(seqs(live), [first, first, first + 2, first + 1]);
            assert_eq!(live[0], live[1]);
            let page = bed.page(first).await;
            assert_eq!(seqs(&page), [first, first + 1, first + 2, END]);
        };
        drive(publisher, script).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_capped_page_has_no_end_and_a_dropped_request_no_answer() {
    for wire in WIRES {
        let (mut bed, publisher) = open(Engine::spawn(params()), wire);
        let first = first_seq(wire);
        let script = async move {
            for base in 0..4 {
                bed.request(base * 1_000).await;
            }
            bed.until(first + 3).await;

            bed.engine.fault_replay_page_cap(Some(2));
            assert_eq!(seqs(&bed.page(first).await), [first, first + 1]);
            let rest = bed.page(first + 2).await;
            assert_eq!(seqs(&rest), [first + 2, first + 3, END]);
            bed.engine.fault_replay_page_cap(None);
            assert_eq!(bed.page(first).await.len(), 5);

            bed.engine.fault_replay_drop(2);
            assert!(bed.ask(first).await.is_err());
            assert!(bed.ask(first).await.is_err());
            assert_eq!(bed.page(first).await.len(), 5);
            let status = bed.engine.fault_status();
            assert_eq!(
                (status.replay_drop_pending, status.replay_dropped_total),
                (0, 2)
            );
        };
        drive(publisher, script).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_restart_empties_the_replay_and_numbers_from_its_start() {
    for wire in WIRES {
        let engine = Engine::spawn(params());
        engine
            .restart_publisher_at(20)
            .await
            .expect("the engine restarts");
        let (mut bed, publisher) = open(engine, wire);
        let script = async move {
            bed.request(0).await;
            let live = bed.until(20).await;
            assert_eq!(seqs(&live), [20], "a restart keeps the cache: no clear");
            assert!(stores(&live[0], 0));

            bed.engine
                .restart_publisher_at(50)
                .await
                .expect("the engine restarts");
            assert_eq!(seqs(&bed.page(0).await), [END], "no batch since");

            // Still on its way at the next restart, this batch belongs to the old publisher.
            bed.engine.fault_delay_ms(1_000);
            bed.request(1_000).await;
            bed.engine
                .restart_publisher_at(70)
                .await
                .expect("the engine restarts");
            bed.engine.fault_delay_ms(0);
            bed.request(2_000).await;
            let live = bed.until(70).await;
            assert_eq!(live.len(), 1);
            assert!(stores(&live[0], 2_000) && !stores(&live[0], 1_000));
            assert_eq!(seqs(&bed.page(0).await), [70, END]);
        };
        drive(publisher, script).await;

        let (mut bed, publisher) = open(Engine::spawn(params()), wire);
        bed.engine
            .restart_publisher_at(30)
            .await
            .expect("the engine restarts");
        let script = async move {
            bed.request(0).await;
            let live = bed.until(30).await;
            assert_eq!(seqs(&live), [30], "restarted before first poll: no clear");
            assert!(stores(&live[0], 0));
        };
        drive(publisher, script).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_run_on_a_paused_clock_repeats_itself() {
    async fn run(wire: Wire) -> Vec<Message> {
        let (mut bed, publisher) = open(Engine::spawn(params()), wire);
        let script = async move {
            bed.engine.fault_delay_ms(1_000);
            bed.engine.fault_drop(1);
            bed.engine.fault_swap(1);
            for base in 0..3 {
                bed.request(base * 1_000).await;
            }
            bed.engine.fault_duplicate(1);
            bed.request(3_000).await;
            bed.request(4_000).await;
            let mut messages = bed.until(first_seq(wire) + 4).await;
            bed.engine
                .restart_publisher_at(9)
                .await
                .expect("the engine restarts");
            bed.request(5_000).await;
            messages.extend(bed.until(9).await);
            messages.extend(bed.page(0).await);
            messages
        };
        unstamped(&drive(publisher, script).await)
    }
    for wire in WIRES {
        let messages = run(wire).await;
        assert_eq!(messages.len(), 8 + first_seq(wire) as usize);
        for _ in 0..5 {
            assert_eq!(run(wire).await, messages);
        }
    }
}

#[tokio::test]
async fn an_engine_the_wire_cannot_carry_is_refused_by_the_call() {
    let refused = |params: EngineParams, wire: Wire| {
        let (live, _) = mpsc::unbounded_channel();
        let (_, replay) = mpsc::unbounded_channel();
        let publisher = run_frames(Engine::spawn(params), config(wire), live, replay);
        publisher.err().map(|e| e.kind())
    };
    let no_blocks = EngineParams {
        block_size: 0,
        ..params()
    };
    let no_cache = EngineParams {
        prefix_cache: false,
        ..params()
    };
    let invalid = Some(io::ErrorKind::InvalidInput);
    for wire in WIRES {
        assert_eq!(refused(no_blocks.clone(), wire), invalid);
        assert_eq!(refused(no_cache.clone(), wire), invalid);
        assert_eq!(refused(params(), wire), None);
    }
    assert_eq!(refused(hybrid(), Wire::Sglang), invalid);
    assert_eq!(refused(hybrid(), Wire::Vllm), None);
}

#[tokio::test(start_paused = true)]
async fn the_future_ends_with_the_engine_or_the_live_receiver_alone() {
    let ends = |publisher| timeout(Duration::from_secs(1), publisher);
    for wire in WIRES {
        let (bed, publisher) = open(Engine::spawn(params()), wire);
        let (mut live, _replay) = (bed.live, bed.replay);
        drop(bed.engine);
        ends(publisher).await.expect("the engine is gone");
        assert_eq!(live.recv().await.is_some(), wire == Wire::Sglang);
        assert!(live.recv().await.is_none());

        let (bed, publisher) = open(Engine::spawn(params()), wire);
        let (_engine, _replay) = (bed.engine, bed.replay);
        drop(bed.live);
        ends(publisher).await.expect("the live receiver is gone");

        let (mut bed, publisher) = open(Engine::spawn(params()), wire);
        (bed.replay, _) = mpsc::unbounded_channel();
        let script = async move {
            bed.request(0).await;
            let live = bed.until(first_seq(wire)).await;
            assert!(stores(&live[live.len() - 1], 0));
        };
        drive(publisher, script).await;
    }
}
