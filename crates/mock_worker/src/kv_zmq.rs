//! A ZMQ KV-event publisher fed by a simulated engine, on either engine's
//! wire, so the servicers' relays (Rust and Python) can be exercised end to
//! end without a GPU.
//!
//! Common to both (`ZmqEventPublisher` in vLLM's `distributed/kv_events.py`
//! and SGLang's `disaggregation/kv_events.py`):
//!
//! - one PUB (and optional replay ROUTER) per rank (a multi-rank gRPC worker with
//!   `--grpc-dp-size > 1` binds one per rank); one multipart message per pass:
//!   `[topic, sequence as u64 big-endian, msgpack payload]`, sequence from 0 per publisher;
//! - the payload is the array-like `EventBatch` `[ts, events, rank]` with
//!   tagged-map events (`type`);
//! - optional replay on a ROUTER socket at `replay_port` (next port in stride-2,
//!   `replay_base + i` in contiguous layout): a request's last frame is the start
//!   sequence (8 bytes big-endian); the reply is every buffered batch from it, then
//!   an END marker with eight 0xff bytes ((-1) signed); `buffer_steps` batches kept.
//!
//! vLLM wire (`Wire::Vllm`): events in vLLM's field order with its
//! `omit_defaults`: a `BlockStored` carries `block_hashes`, `parent_block_hash`,
//! `token_ids`, `block_size`, `lora_id`, `medium`, `lora_name` (nil when unset),
//! `extra_keys` when any block carries keys (adapter name, `[identifier, offset]`
//! media, the salt on block 0), `group_idx`, `kv_cache_spec_kind`, and for a window
//! group `kv_cache_spec_sliding_window` (a sparse group's store carries the
//! step's prompt full-block span while its hashes name only the blocks the
//! group retains, as `cache_full_blocks` writes a masked group; a hybrid
//! engine publishes one store per cache group, see `crate::engine::KvCacheGroup`);
//! a `BlockRemoved` carries `block_hashes`, `medium`, `group_idx`; hashes are
//! unsigned 64-bit integers; replay replies are `[routing…, topic, seq, payload]`
//! and `[routing…, b"", END, b""]`.
//!
//! SGLang wire (`Wire::Sglang`): hashes are signed 64-bit integers (SGLang
//! takes the first eight digest bytes signed); a `BlockStored` carries
//! `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, `lora_id`,
//! `cache_salt` if salted, and no medium, group or spec fields, one per radix node
//! (here: per contiguous run of blocks a request completed); a `BlockRemoved`
//! carries one node's hashes (here: one per evicted block); the batch's third
//! slot (`attn_dp_rank`) encodes the rank (including `0` for rank 0) for a
//! multi-rank gRPC worker (`--grpc-dp-size > 1`), a ZMQ rank past rank 0, or
//! one of several ZMQ ranks in the process (as under SGLang attention DP), and
//! is nil for a single-rank gRPC worker (`--grpc-dp-size == 1`) or a standalone
//! ZMQ rank 0 (also rank 0 of a group split over processes); the publisher starts
//! with an `AllBlocksCleared` batch, as the scheduler does; replay replies
//! are `[routing…, seq, payload]` and `[routing…, END, b""]`.

use std::{cmp::Ordering, collections::VecDeque, future::Future, io};

use futures::StreamExt;
use smg_grpc_client::common_proto::{self as common, kv_block_extra_key::Key as ExtraKey};
use zeromq::{
    prelude::{SocketRecv, SocketSend},
    PubSocket, RouterSocket, ZmqError, ZmqMessage,
};

mod bind;
mod frames;
#[cfg(test)]
pub(crate) use bind::alloc_non_ephemeral_port;
pub use bind::{bind, bind_ephemeral, BoundPublisher};
pub(crate) use bind::{close_all, is_loopback_handshake, KvPublisherGuard};
pub use frames::{run_frames, ReplayRequest};

use crate::engine::{unix_seconds, Engine, EngineParams, KvCacheGroup, Place, Published};

/// The engines' end-of-replay marker: `(-1).to_bytes(8, "big", signed=True)`.
const END_SEQ: [u8; 8] = [0xff; 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wire {
    Vllm,
    Sglang,
}

impl std::str::FromStr for Wire {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "vllm" => Ok(Self::Vllm),
            "sglang" => Ok(Self::Sglang),
            other => Err(format!("--kv-events-wire must be vllm|sglang, got {other}")),
        }
    }
}

/// Where and how one worker publishes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvZmqConfig {
    pub host: String,
    pub port: u16,
    pub replay_port: Option<u16>,
    pub topic: String,
    pub buffer_steps: usize,
    /// Advertised DP rank; `None` encodes as `0` on vLLM and `nil` on SGLang.
    pub dp_rank: Option<i32>,
    pub wire: Wire,
}

impl Default for KvZmqConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 0,
            replay_port: Some(0),
            topic: String::new(),
            buffer_steps: 10_000,
            dp_rank: None,
            wire: Wire::Vllm,
        }
    }
}

impl KvZmqConfig {
    pub fn pub_endpoint(&self) -> String {
        tcp_endpoint(&self.host, self.port)
    }

    pub fn replay_endpoint(&self) -> Option<String> {
        self.replay_port.map(|port| tcp_endpoint(&self.host, port))
    }
}

fn tcp_endpoint(host: &str, port: u16) -> String {
    if host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("tcp://[{host}]:{port}")
    } else {
        format!("tcp://{host}:{port}")
    }
}

pub(crate) type Bound = (KvZmqConfig, BoundPublisher);
type OptCfg = Result<Option<KvZmqConfig>, String>;

pub(crate) async fn bind_checked(p: &EngineParams, cfg: OptCfg) -> Result<Option<Bound>, String> {
    let Some(c) = cfg? else { return Ok(None) };
    check_params(p, c.wire)?;
    bind(&c).await.map(|b| Some((c, b)))
}

pub(crate) fn check_params(p: &EngineParams, wire: Wire) -> Result<(), String> {
    check_compat(p.prefix_cache, p.block_size, &p.kv_cache_groups, wire).map_err(|e| e.to_string())
}

pub(crate) fn check_compat(
    prefix_cache: bool,
    block_size: u32,
    groups: &[KvCacheGroup],
    wire: Wire,
) -> io::Result<()> {
    let msg = if !prefix_cache {
        "KV-event publishing requires prefix caching".into()
    } else if block_size == 0 {
        "--block-size must be at least 1".into()
    } else if let Err(msg) = KvCacheGroup::validate(groups) {
        msg
    } else if wire == Wire::Sglang && !KvCacheGroup::is_single_main(groups) {
        "SGLang KV-event wire supports a single main-attention cache group".into()
    } else {
        return Ok(());
    };
    Err(io::Error::new(io::ErrorKind::InvalidInput, msg))
}

pub(crate) type Sub = (
    std::pin::Pin<Box<dyn futures::Stream<Item = Published> + Send>>,
    std::sync::Arc<std::sync::Mutex<crate::engine::ControlState>>,
);

pub(crate) fn subscribe(e: &Engine) -> Sub {
    (e.subscribe_published(), e.controls().clone())
}

pub(crate) async fn run_logged(e: Engine, sub: Sub, b: Bound, s: impl Future<Output = ()>) {
    let res = run_sub(e, sub, b, s).await;
    let _ = res.inspect_err(|err| tracing::error!("{err}"));
}

/// Bind the sockets and publish the engine's events until its event channel
/// closes (for an unregistered `Engine::spawn`) or the future is dropped.
pub async fn serve(engine: Engine, cfg: KvZmqConfig) {
    if let Ok(bound) = bind(&cfg).await.inspect_err(|e| tracing::error!("{e}")) {
        let res = run_on(engine, cfg, bound).await;
        let _ = res.inspect_err(|e| tracing::error!("{e}"));
    }
}

/// Publish on already-bound sockets (for example from [`bind_ephemeral`]).
pub async fn run_on(engine: Engine, cfg: KvZmqConfig, bound: BoundPublisher) -> io::Result<()> {
    run_until(engine, cfg, bound, std::future::pending()).await
}

/// Publish on already-bound sockets until `shutdown` resolves or the engine closes,
/// then synchronously close both sockets.
pub async fn run_until(
    engine: Engine,
    cfg: KvZmqConfig,
    bound: BoundPublisher,
    shutdown: impl Future<Output = ()>,
) -> io::Result<()> {
    let sub = subscribe(&engine);
    run_sub(engine, sub, (cfg, bound), shutdown).await
}

async fn run_sub(
    engine: Engine,
    sub: Sub,
    (cfg, mut bound): Bound,
    shutdown: impl Future<Output = ()>,
) -> io::Result<()> {
    let (on, bs, gs) = (engine.kv_enabled(), engine.block_size(), engine.kv_groups());
    if let Err(e) = check_compat(on, bs, gs, cfg.wire) {
        bound.close().await;
        return Err(e);
    }
    let endpoint = bound.endpoint();
    tracing::info!(
        "kv-events publisher {} on {endpoint} ({:?} wire, replay {}, topic {:?})",
        engine.name(),
        cfg.wire,
        bound.replay_endpoint().unwrap_or("off"),
        cfg.topic
    );
    // Release this handle so an unregistered engine (`Engine::spawn`) closes `events` once its
    // caller drops it; a fleet engine never closes, so `shutdown` is what ends a rank's loop.
    drop(engine);
    tokio::select! {
        biased;
        () = shutdown => {}
        () = run(sub, cfg, &mut bound.publisher, &mut bound.replay) => {}
    }
    // Synchronously unbind TCP listeners so immediate fixed-port restarts do not race.
    bound.close().await;
    Ok(())
}

async fn run(
    (mut events, ctrl): Sub,
    cfg: KvZmqConfig,
    publisher: &mut PubSocket,
    replay: &mut Option<RouterSocket>,
) {
    let mut state = Publisher::new(
        cfg.topic.into_bytes(),
        cfg.buffer_steps,
        cfg.dp_rank,
        cfg.wire,
    );
    let (mut generation, start_seq) = crate::engine::locked(&ctrl).generation;
    (state.ctrl, state.seq) = (ctrl, start_seq);
    // A restart keeps the cache, so a publisher that starts after one is no engine startup.
    let clear = cfg.wire == Wire::Sglang && generation == 0;
    if let Some(message) = clear.then(|| state.publish(&startup_cleared())).flatten() {
        // SGLang's scheduler clears its cache at startup and says so.
        if let Err(e) = publisher.send(message).await {
            tracing::warn!("kv-events publish failed: {e}");
        }
    }
    'outer: loop {
        tokio::select! {
            item = events.next() => {
                let Some(item) = item else { break };
                forward(&mut state, &mut generation, publisher, &item).await;
            }
            request = recv_replay(replay) => {
                let Ok(request) = request else { continue };
                let Some(router) = replay.as_mut() else { continue };
                'replies: for reply in state.replay(&request, &mut generation) {
                    let mut send = std::pin::pin!(router.send(reply));
                    #[cfg(test)]
                    let mut send = std::pin::pin!(bind::replay_stall::watch(cfg.port, send.as_mut()));
                    loop {
                        tokio::select! {
                            ev = events.next() => {
                                let Some(item) = ev else { break 'outer };
                                forward(&mut state, &mut generation, publisher, &item).await;
                            }
                            res = &mut send => {
                                let Err(e) = res else { break };
                                tracing::warn!("kv-events replay send failed: {e}");
                                break 'replies;
                            }
                        }
                    }
                }
            }
        }
    }
}

async fn forward(
    state: &mut Publisher,
    generation: &mut u64,
    publisher: &mut PubSocket,
    item: &Published,
) {
    state.sync(false, generation);
    if item.generation < *generation {
        return;
    }
    for msg in state.released(item) {
        let res = publisher.send(msg).await;
        let _ = res.inspect_err(|e| tracing::warn!("kv-events publish failed: {e}"));
    }
}

/// The next replay request, or never when replay is off.
async fn recv_replay(replay: &mut Option<RouterSocket>) -> Result<ZmqMessage, ZmqError> {
    match replay {
        Some(router) => router.recv().await,
        None => std::future::pending().await,
    }
}

struct Publisher {
    topic: Vec<u8>,
    seq: u64,
    ctrl: std::sync::Arc<std::sync::Mutex<crate::engine::ControlState>>,
    /// `(last engine batch, its seq since restart)`.
    last: (u64, Option<u64>),
    /// The second of a swapped pair takes no sequence and no buffer place until the first follows,
    /// so no replay holds the second without the first.
    ahead: Option<(u64, Vec<u8>, (bool, bool))>,
    buffer: VecDeque<(u64, Vec<u8>)>,
    buffer_steps: usize,
    dp_rank: Option<i32>,
    wire: Wire,
}

impl Publisher {
    fn new(topic: Vec<u8>, buffer_steps: usize, dp_rank: Option<i32>, wire: Wire) -> Self {
        Self {
            topic,
            seq: 0,
            ctrl: Default::default(),
            last: (0, None),
            ahead: None,
            buffer: VecDeque::new(),
            buffer_steps: buffer_steps.max(1),
            dp_rank,
            wire,
        }
    }

    #[cfg(test)]
    fn next_seq(&self) -> u64 {
        self.seq
    }

    /// Encode `batch`, assign it the next sequence, keep it for replay and
    /// return the PUB message.
    fn publish(&mut self, batch: &common::KvEventBatch) -> Option<ZmqMessage> {
        self.keep(encode_batch(batch, self.dp_rank, self.wire, &[]), false)
    }

    /// Give `payload` the next sequence and keep it for replay unless `unreplayable`; `None` once
    /// only [`END_SEQ`] is left.
    fn keep(&mut self, payload: Vec<u8>, unreplayable: bool) -> Option<ZmqMessage> {
        let seq = self.seq;
        (self.seq, self.last.1) = (seq.checked_add(1)?, Some(seq));
        if unreplayable {
            return Some(frame(&self.topic, seq, payload));
        }
        self.buffer.push_back((seq, payload.clone()));
        while self.buffer.len() > self.buffer_steps {
            self.buffer.pop_front();
        }
        Some(frame(&self.topic, seq, payload))
    }

    /// [`Self::keep`], the message going to `live` unless a drop hook lost
    /// the batch.
    fn keep_into(&mut self, p: Vec<u8>, (lost, unrep): (bool, bool), live: &mut Vec<ZmqMessage>) {
        let message = self.keep(p, unrep);
        if !lost {
            live.extend(message);
        }
    }

    /// The PUB messages to send for a batch as the engine released it, in
    /// the order they go out. This publisher numbers what it is handed, so a
    /// batch a sequence hook released out of its turn takes the sequence of
    /// its turn in the engine's order, and the wire shows the fault the hook
    /// names. A copy repeats its original's sequence, kept once, or takes one if none came.
    /// The second of a swapped pair, handed over first, waits here: when the
    /// first follows, both are numbered and kept in the engine's order, and
    /// then the second goes out first. A batch a drop hook lost is numbered
    /// and kept, not sent.
    fn released(&mut self, item: &Published) -> Vec<ZmqMessage> {
        let payload = encode_batch(&item.batch, self.dp_rank, self.wire, &item.spans);
        let mut live = Vec::with_capacity(2);
        // Read before a stray second of a pair takes a sequence of its own.
        let b = item.batch.sequence_number;
        let original = self.last.1.filter(|_| self.last.0 == b);
        (self.last.0, self.last.1) = (b, original);
        match (item.place, self.ahead.take()) {
            (Place::Behind, Some((n, second, second_lost))) if b.checked_add(1) == Some(n) => {
                let first = self.keep(payload, item.unreplayable);
                self.keep_into(second, second_lost, &mut live);
                if !item.dropped {
                    live.extend(first);
                }
            }
            (place, stray) => {
                if let Some((_, second, second_lost)) = stray {
                    self.keep_into(second, second_lost, &mut live);
                }
                let f = (item.dropped, item.unreplayable);
                match (place, original) {
                    (Place::Ahead, _) => self.ahead = Some((b, payload, f)),
                    (Place::Again, Some(seq)) => live.push(frame(&self.topic, seq, payload)),
                    _ => self.keep_into(payload, f, &mut live),
                }
            }
        }
        live
    }

    /// Applies a restart recorded after `gen` and returns the replay page cap, or `None` when
    /// `replay` and a replay-drop hook takes the request; all read under one lock.
    fn sync(&mut self, replay: bool, gen: &mut u64) -> Option<Option<usize>> {
        let mut c = crate::engine::locked(&self.ctrl);
        if replay && crate::engine::take_armed(&mut c.replay) {
            return None;
        }
        if c.generation.0 <= *gen {
            return Some(c.cap);
        }
        (*gen, self.seq, self.last.1) = (c.generation.0, c.generation.1, None);
        self.ahead = None;
        self.buffer.clear();
        Some(c.cap)
    }

    /// Replies to a replay request as vLLM frames them (see the module doc);
    /// a request without an 8-byte start sequence gets no reply.
    fn replay(&mut self, request: &ZmqMessage, generation: &mut u64) -> Vec<ZmqMessage> {
        let frames: Vec<Vec<u8>> = request.iter().map(|f| f.to_vec()).collect();
        let Some((start, routing)) = frames.split_last() else {
            return Vec::new();
        };
        if start.len() != 8 || routing.is_empty() {
            return Vec::new();
        }
        let start = u64::from_be_bytes([
            start[0], start[1], start[2], start[3], start[4], start[5], start[6], start[7],
        ]);
        let Some(cap) = self.sync(true, generation) else {
            return Vec::new();
        };
        let first = self.buffer.partition_point(|(seq, _)| *seq < start);
        let mut replies = Vec::new();
        for (seq, payload) in self.buffer.range(first..).take(cap.unwrap_or(usize::MAX)) {
            let mut message = routed(routing);
            if self.wire == Wire::Vllm {
                message.push_back(self.topic.clone().into());
            }
            message.push_back(seq.to_be_bytes().to_vec().into());
            message.push_back(payload.clone().into());
            replies.push(message);
        }
        if first + replies.len() != self.buffer.len() {
            return replies;
        }
        let mut end = routed(routing);
        if self.wire == Wire::Vllm {
            end.push_back(Vec::new().into());
        }
        end.push_back(END_SEQ.to_vec().into());
        end.push_back(Vec::new().into());
        replies.push(end);
        replies
    }
}

/// A reply's routing prefix (the request's frames before the start sequence:
/// the peer identity and the empty delimiter).
fn routed(routing: &[Vec<u8>]) -> ZmqMessage {
    let mut message = ZmqMessage::from(routing[0].clone());
    for frame in &routing[1..] {
        message.push_back(frame.clone().into());
    }
    message
}

/// A PUB message: `[topic, sequence (u64 big-endian), payload]`.
fn frame(topic: &[u8], seq: u64, payload: Vec<u8>) -> ZmqMessage {
    let mut message = ZmqMessage::from(topic.to_vec());
    message.push_back(seq.to_be_bytes().to_vec().into());
    message.push_back(payload.into());
    message
}

fn startup_cleared() -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number: 0,
        timestamp: 0.0,
        events: vec![common::KvCacheEvent {
            event_id: 0,
            data: Some(common::kv_cache_event::Data::Cleared(
                common::KvCacheCleared::default(),
            )),
        }],
        dp_rank: None,
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

pub fn encode_batch(
    batch: &common::KvEventBatch,
    dp_rank: Option<i32>,
    wire: Wire,
    spans: &[(usize, Vec<u32>)],
) -> Vec<u8> {
    // The array head counts the events written, and SGLang's wire has one remove per block.
    let events = batch
        .events
        .iter()
        .map(|event| match (&event.data, wire) {
            (Some(common::kv_cache_event::Data::Removed(removed)), Wire::Sglang) => {
                removed.block_hashes.len()
            }
            (Some(_), _) => 1,
            (None, _) => 0,
        })
        .sum();
    let ts = if batch.timestamp > 0.0 {
        batch.timestamp
    } else {
        unix_seconds()
    };
    let mut buf = Vec::new();
    msgpack::array_head(&mut buf, 3);
    msgpack::float(&mut buf, ts);
    msgpack::array_head(&mut buf, events);
    let ordered = spans.is_sorted_by_key(|(at, _)| *at);
    let mut cursor = spans.iter().peekable();
    for (index, event) in batch.events.iter().enumerate() {
        match (&event.data, wire) {
            (Some(common::kv_cache_event::Data::Stored(stored)), Wire::Vllm) => {
                let span = if ordered {
                    loop {
                        match cursor.peek().map(|(at, _)| at.cmp(&index)) {
                            Some(Ordering::Less) => {
                                cursor.next();
                            }
                            Some(Ordering::Equal) => break cursor.next(),
                            _ => break None,
                        }
                    }
                } else {
                    spans.iter().find(|(at, _)| *at == index)
                };
                write_stored(&mut buf, stored, span.map(|(_, span)| span.as_slice()));
            }
            (Some(common::kv_cache_event::Data::Stored(stored)), Wire::Sglang) => {
                write_sglang_stored(&mut buf, stored);
            }
            (Some(common::kv_cache_event::Data::Removed(removed)), Wire::Vllm) => {
                write_removed(&mut buf, removed);
            }
            (Some(common::kv_cache_event::Data::Removed(removed)), Wire::Sglang) => {
                for hash in &removed.block_hashes {
                    write_sglang_removed(&mut buf, *hash);
                }
            }
            (Some(common::kv_cache_event::Data::Cleared(_)), _) => write_cleared(&mut buf),
            (None, _) => {}
        }
    }
    match (wire, dp_rank) {
        (Wire::Vllm, rank) => msgpack::int(&mut buf, i64::from(rank.unwrap_or(0))),
        (Wire::Sglang, Some(rank)) => msgpack::int(&mut buf, i64::from(rank)),
        (Wire::Sglang, None) => msgpack::nil(&mut buf),
    }
    buf
}

mod msgpack {
    pub(super) fn array_head(buf: &mut Vec<u8>, len: usize) {
        head(buf, len, [0x90, 0xdc, 0xdd]);
    }

    pub(super) fn map_head(buf: &mut Vec<u8>, len: usize) {
        head(buf, len, [0x80, 0xde, 0xdf]);
    }

    fn head(buf: &mut Vec<u8>, len: usize, [fixed, wide16, wide32]: [u8; 3]) {
        let len = len as u32;
        if len < 16 {
            buf.push(fixed | len as u8);
        } else if let Ok(len) = u16::try_from(len) {
            buf.push(wide16);
            buf.extend_from_slice(&len.to_be_bytes());
        } else {
            buf.push(wide32);
            buf.extend_from_slice(&len.to_be_bytes());
        }
    }

    pub(super) fn string(buf: &mut Vec<u8>, text: &str) {
        let len = text.len() as u32;
        if len < 32 {
            buf.push(0xa0 | len as u8);
        } else if let Ok(len) = u8::try_from(len) {
            buf.extend_from_slice(&[0xd9, len]);
        } else if let Ok(len) = u16::try_from(len) {
            buf.push(0xda);
            buf.extend_from_slice(&len.to_be_bytes());
        } else {
            buf.push(0xdb);
            buf.extend_from_slice(&len.to_be_bytes());
        }
        buf.extend_from_slice(text.as_bytes());
    }

    pub(super) fn bin(buf: &mut Vec<u8>, bytes: &[u8]) {
        let len = bytes.len() as u32;
        if let Ok(len) = u8::try_from(len) {
            buf.extend_from_slice(&[0xc4, len]);
        } else if let Ok(len) = u16::try_from(len) {
            buf.push(0xc5);
            buf.extend_from_slice(&len.to_be_bytes());
        } else {
            buf.push(0xc6);
            buf.extend_from_slice(&len.to_be_bytes());
        }
        buf.extend_from_slice(bytes);
    }

    pub(super) fn uint(buf: &mut Vec<u8>, n: u64) {
        if n < 128 {
            buf.push(n as u8);
        } else if let Ok(n) = u8::try_from(n) {
            buf.extend_from_slice(&[0xcc, n]);
        } else if let Ok(n) = u16::try_from(n) {
            buf.push(0xcd);
            buf.extend_from_slice(&n.to_be_bytes());
        } else if let Ok(n) = u32::try_from(n) {
            buf.push(0xce);
            buf.extend_from_slice(&n.to_be_bytes());
        } else {
            buf.push(0xcf);
            buf.extend_from_slice(&n.to_be_bytes());
        }
    }

    pub(super) fn int(buf: &mut Vec<u8>, n: i64) {
        if let Ok(n) = u64::try_from(n) {
            uint(buf, n);
        } else if n >= -32 {
            buf.push(n as u8);
        } else if let Ok(n) = i8::try_from(n) {
            buf.extend_from_slice(&[0xd0, n as u8]);
        } else if let Ok(n) = i16::try_from(n) {
            buf.push(0xd1);
            buf.extend_from_slice(&n.to_be_bytes());
        } else if let Ok(n) = i32::try_from(n) {
            buf.push(0xd2);
            buf.extend_from_slice(&n.to_be_bytes());
        } else {
            buf.push(0xd3);
            buf.extend_from_slice(&n.to_be_bytes());
        }
    }

    pub(super) fn nil(buf: &mut Vec<u8>) {
        buf.push(0xc0);
    }

    pub(super) fn float(buf: &mut Vec<u8>, x: f64) {
        buf.push(0xcb);
        buf.extend_from_slice(&x.to_be_bytes());
    }
}

fn write_hash(buf: &mut Vec<u8>, hash: i64) {
    // vLLM's int form is the unsigned low 64 bits; the proto carries the same
    // bits as a signed value.
    msgpack::uint(buf, hash as u64);
}

fn write_tokens(buf: &mut Vec<u8>, blocks: &[common::KvBlock]) {
    msgpack::array_head(buf, blocks.iter().map(|b| b.token_ids.len()).sum());
    for token in blocks.iter().flat_map(|b| &b.token_ids) {
        msgpack::uint(buf, u64::from(*token));
    }
}

fn block_size(stored: &common::KvBlocksStored) -> i64 {
    stored.blocks.first().map_or(0, |b| i64::from(b.block_size))
}

fn block_keys(block: &common::KvBlock) -> impl Iterator<Item = &ExtraKey> {
    block
        .extra_keys
        .iter()
        .filter_map(|k| k.key.as_ref())
        .filter(|key| !matches!(key, ExtraKey::Text(text) if text.is_empty()))
}

fn write_extra_key(buf: &mut Vec<u8>, key: &ExtraKey) {
    match key {
        ExtraKey::Text(text) => msgpack::string(buf, text),
        ExtraKey::Blob(blob) => msgpack::bin(buf, blob),
        ExtraKey::Number(number) => msgpack::int(buf, *number),
        ExtraKey::Multimodal(media) => {
            msgpack::array_head(buf, 2);
            msgpack::string(buf, &media.identifier);
            msgpack::int(buf, media.offset);
        }
    }
}

fn write_lora_id(buf: &mut Vec<u8>, stored: &common::KvBlocksStored) {
    msgpack::string(buf, "lora_id");
    match stored.blocks.first().and_then(|block| block.lora_id) {
        Some(id) => msgpack::int(buf, id),
        None => msgpack::nil(buf),
    }
}

fn write_medium(buf: &mut Vec<u8>, medium: Option<&str>) {
    msgpack::string(buf, "medium");
    msgpack::string(buf, medium.unwrap_or("GPU"));
}

fn write_stored(buf: &mut Vec<u8>, stored: &common::KvBlocksStored, span: Option<&[u32]>) {
    // vLLM omits optional fields (extra_keys, window) unless set.
    let window = stored.kv_cache_spec_sliding_window;
    let has_extra_keys = stored
        .blocks
        .iter()
        .any(|block| block_keys(block).next().is_some());
    msgpack::map_head(
        buf,
        10 + usize::from(has_extra_keys) + usize::from(window.is_some()),
    );
    msgpack::string(buf, "type");
    msgpack::string(buf, "BlockStored");
    msgpack::string(buf, "block_hashes");
    msgpack::array_head(buf, stored.blocks.len());
    for block in &stored.blocks {
        write_hash(buf, block.block_hash);
    }
    msgpack::string(buf, "parent_block_hash");
    match stored.parent_block_hash {
        Some(hash) => write_hash(buf, hash),
        None => msgpack::nil(buf),
    }
    msgpack::string(buf, "token_ids");
    match span {
        Some(span) => {
            msgpack::array_head(buf, span.len());
            for token in span {
                msgpack::uint(buf, u64::from(*token));
            }
        }
        None => write_tokens(buf, &stored.blocks),
    }
    msgpack::string(buf, "block_size");
    msgpack::int(buf, block_size(stored));
    write_lora_id(buf, stored);
    write_medium(buf, stored.medium.as_deref());
    msgpack::string(buf, "lora_name");
    match &stored.lora_name {
        Some(name) => msgpack::string(buf, name),
        None => msgpack::nil(buf),
    }
    if has_extra_keys {
        msgpack::string(buf, "extra_keys");
        msgpack::array_head(buf, stored.blocks.len());
        for block in &stored.blocks {
            let count = block_keys(block).count();
            if count == 0 {
                msgpack::nil(buf);
            } else {
                msgpack::array_head(buf, count);
                for key in block_keys(block) {
                    write_extra_key(buf, key);
                }
            }
        }
    }
    msgpack::string(buf, "group_idx");
    msgpack::uint(buf, u64::from(stored.group_idx.unwrap_or(0)));
    msgpack::string(buf, "kv_cache_spec_kind");
    msgpack::string(
        buf,
        stored
            .kv_cache_spec_kind
            .as_deref()
            .unwrap_or("full_attention"),
    );
    if let Some(window) = window {
        msgpack::string(buf, "kv_cache_spec_sliding_window");
        msgpack::uint(buf, u64::from(window));
    }
}

fn write_removed(buf: &mut Vec<u8>, removed: &common::KvBlocksRemoved) {
    msgpack::map_head(buf, 4);
    msgpack::string(buf, "type");
    msgpack::string(buf, "BlockRemoved");
    msgpack::string(buf, "block_hashes");
    msgpack::array_head(buf, removed.block_hashes.len());
    for hash in &removed.block_hashes {
        write_hash(buf, *hash);
    }
    write_medium(buf, removed.medium.as_deref());
    msgpack::string(buf, "group_idx");
    msgpack::uint(buf, u64::from(removed.group_idx.unwrap_or(0)));
}

fn write_sglang_stored(buf: &mut Vec<u8>, stored: &common::KvBlocksStored) {
    let salt = stored.cache_salt.as_deref().filter(|s| !s.is_empty());
    msgpack::map_head(buf, 6 + usize::from(salt.is_some()));
    msgpack::string(buf, "type");
    msgpack::string(buf, "BlockStored");
    msgpack::string(buf, "block_hashes");
    msgpack::array_head(buf, stored.blocks.len());
    for block in &stored.blocks {
        msgpack::int(buf, block.block_hash);
    }
    msgpack::string(buf, "parent_block_hash");
    match stored.parent_block_hash {
        Some(hash) => msgpack::int(buf, hash),
        None => msgpack::nil(buf),
    }
    msgpack::string(buf, "token_ids");
    write_tokens(buf, &stored.blocks);
    msgpack::string(buf, "block_size");
    msgpack::int(buf, block_size(stored));
    write_lora_id(buf, stored);
    if let Some(salt) = salt {
        msgpack::string(buf, "cache_salt");
        msgpack::string(buf, salt);
    }
}

fn write_sglang_removed(buf: &mut Vec<u8>, hash: i64) {
    msgpack::map_head(buf, 2);
    msgpack::string(buf, "type");
    msgpack::string(buf, "BlockRemoved");
    msgpack::string(buf, "block_hashes");
    msgpack::array_head(buf, 1);
    msgpack::int(buf, hash);
}

fn write_cleared(buf: &mut Vec<u8>) {
    msgpack::map_head(buf, 1);
    msgpack::string(buf, "type");
    msgpack::string(buf, "AllBlocksCleared");
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use engine_servicer::kv_wire::{Normalizer, WireBatch};
    use rmpv::Value;

    type RelayedStore = (Option<u32>, Vec<(i64, usize)>);
    use tokio::{sync::mpsc, time::timeout};
    use zeromq::{prelude::Socket, DealerSocket, SubSocket};

    use super::*;
    use crate::engine::{EngineParams, GenEvent, NewRequest};

    fn stored(
        hashes: &[i64],
        parent: Option<i64>,
        tokens_per_block: &[&[u32]],
    ) -> common::KvCacheEvent {
        common::KvCacheEvent {
            event_id: 1,
            data: Some(common::kv_cache_event::Data::Stored(
                common::KvBlocksStored {
                    blocks: hashes
                        .iter()
                        .zip(tokens_per_block)
                        .map(|(hash, tokens)| common::KvBlock {
                            block_hash: *hash,
                            token_ids: tokens.to_vec(),
                            block_size: tokens.len() as i32,
                            ..Default::default()
                        })
                        .collect(),
                    parent_block_hash: parent,
                    ..Default::default()
                },
            )),
        }
    }

    fn removed(hashes: &[i64]) -> common::KvCacheEvent {
        common::KvCacheEvent {
            event_id: 2,
            data: Some(common::kv_cache_event::Data::Removed(
                common::KvBlocksRemoved {
                    block_hashes: hashes.to_vec(),
                    ..Default::default()
                },
            )),
        }
    }

    fn cleared() -> common::KvCacheEvent {
        common::KvCacheEvent {
            event_id: 3,
            data: Some(common::kv_cache_event::Data::Cleared(
                common::KvCacheCleared::default(),
            )),
        }
    }

    fn sample_batch() -> common::KvEventBatch {
        common::KvEventBatch {
            sequence_number: 9,
            timestamp: 0.0,
            events: vec![
                stored(&[11, -2], Some(10), &[&[1, 2, 3, 4], &[5, 6, 7, 8]]),
                removed(&[11]),
                cleared(),
            ],
            dp_rank: Some(0),
            snapshot: None,
            load: None,
            publisher_incarnation: 0,
            replayed: false,
        }
    }

    fn keys(map: &Value) -> Vec<String> {
        match map {
            Value::Map(entries) => entries
                .iter()
                .map(|(k, _)| k.as_str().expect("string key").to_string())
                .collect(),
            other => panic!("not a map: {other:?}"),
        }
    }

    fn field<'a>(map: &'a Value, name: &str) -> &'a Value {
        match map {
            Value::Map(entries) => entries
                .iter()
                .find(|(k, _)| k.as_str() == Some(name))
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("no field {name}")),
            other => panic!("not a map: {other:?}"),
        }
    }

    #[test]
    fn encodes_vllm_event_batches_field_for_field() {
        let payload = encode_batch(&sample_batch(), Some(3), Wire::Vllm, &[]);
        let value = rmpv::decode::read_value(&mut payload.as_slice()).expect("msgpack");
        let Value::Array(batch) = value else {
            panic!("batch is array-like");
        };
        assert_eq!(batch.len(), 3, "[ts, events, data_parallel_rank]");
        assert!(batch[0].as_f64().is_some_and(|ts| ts > 1.7e9));
        let mut stamped = sample_batch();
        stamped.timestamp = 1_700_000_000.25;
        let again = encode_batch(&stamped, Some(3), Wire::Vllm, &[]);
        let Value::Array(again) = rmpv::decode::read_value(&mut again.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        assert_eq!(
            again[0].as_f64(),
            Some(1_700_000_000.25),
            "the batch's creation time is the ts"
        );
        assert_eq!(batch[2].as_i64(), Some(3));
        let events = batch[1].as_array().expect("events");
        assert_eq!(events.len(), 3);

        assert_eq!(
            keys(&events[0]),
            [
                "type",
                "block_hashes",
                "parent_block_hash",
                "token_ids",
                "block_size",
                "lora_id",
                "medium",
                "lora_name",
                "group_idx",
                "kv_cache_spec_kind"
            ]
        );
        assert_eq!(field(&events[0], "type").as_str(), Some("BlockStored"));
        let hashes = field(&events[0], "block_hashes")
            .as_array()
            .expect("hashes");
        assert_eq!(hashes[0].as_u64(), Some(11));
        assert_eq!(
            hashes[1].as_u64(),
            Some(u64::MAX - 1),
            "a negative proto hash is the same bits as vLLM's unsigned int"
        );
        assert_eq!(field(&events[0], "parent_block_hash").as_u64(), Some(10));
        assert_eq!(
            field(&events[0], "token_ids").as_array().map(Vec::len),
            Some(8),
            "token ids of every block, in order"
        );
        assert_eq!(field(&events[0], "block_size").as_i64(), Some(4));
        assert!(field(&events[0], "lora_id").is_nil());
        assert_eq!(field(&events[0], "medium").as_str(), Some("GPU"));
        assert!(field(&events[0], "lora_name").is_nil());
        assert_eq!(field(&events[0], "group_idx").as_i64(), Some(0));
        assert_eq!(
            field(&events[0], "kv_cache_spec_kind").as_str(),
            Some("full_attention")
        );

        assert_eq!(
            keys(&events[1]),
            ["type", "block_hashes", "medium", "group_idx"]
        );
        assert_eq!(field(&events[1], "type").as_str(), Some("BlockRemoved"));
        assert_eq!(keys(&events[2]), ["type"]);
        assert_eq!(field(&events[2], "type").as_str(), Some("AllBlocksCleared"));
    }

    #[test]
    fn a_sparse_group_store_carries_the_step_span_and_its_retained_hashes() {
        let mut batch = sample_batch();
        let retained = match &mut batch.events[0].data {
            Some(common::kv_cache_event::Data::Stored(stored)) => {
                stored.group_idx = Some(1);
                stored.kv_cache_spec_kind = Some("sliding_window".to_string());
                stored.kv_cache_spec_sliding_window = Some(8);
                stored.blocks.len()
            }
            _ => panic!("the sample batch starts with a store"),
        };
        let span: Vec<u32> = (100..124).collect();
        let payload = encode_batch(&batch, None, Wire::Vllm, &[(0, span.clone())]);
        let Value::Array(root) =
            rmpv::decode::read_value(&mut payload.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let events = root[1].as_array().expect("events");
        let hashes = field(&events[0], "block_hashes")
            .as_array()
            .expect("hashes")
            .len();
        assert_eq!(hashes, retained, "the hashes are the retained blocks'");
        let tokens: Vec<u64> = field(&events[0], "token_ids")
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| t.as_u64().expect("token"))
            .collect();
        assert_eq!(
            tokens,
            span.iter().map(|t| u64::from(*t)).collect::<Vec<_>>(),
            "the token span is the step's whole range, wider than the hashes"
        );
        assert_eq!(
            field(&events[0], "kv_cache_spec_sliding_window").as_i64(),
            Some(8)
        );
    }

    #[test]
    fn each_span_goes_to_the_store_of_its_event() {
        let sample = sample_batch();
        let store = sample.events[0].clone();
        let mut batch = sample_batch();
        batch.events = vec![
            store.clone(),
            sample.events[1].clone(),
            store.clone(),
            store.clone(),
            store,
        ];
        let tokens = |payload: &[u8], at: usize| -> Vec<u64> {
            let Value::Array(root) = rmpv::decode::read_value(&mut &payload[..]).expect("msgpack")
            else {
                panic!("array");
            };
            field(&root[1].as_array().expect("events")[at], "token_ids")
                .as_array()
                .expect("tokens")
                .iter()
                .map(|t| t.as_u64().expect("token"))
                .collect()
        };
        let plain = encode_batch(&batch, None, Wire::Vllm, &[]);
        let spanned = encode_batch(
            &batch,
            None,
            Wire::Vllm,
            &[(2, vec![200, 201]), (4, vec![400])],
        );
        assert_eq!(tokens(&spanned, 2), [200, 201]);
        assert_eq!(tokens(&spanned, 4), [400]);
        let unordered = encode_batch(
            &batch,
            None,
            Wire::Vllm,
            &[(4, vec![400]), (2, vec![200, 201])],
        );
        assert_eq!(tokens(&unordered, 2), [200, 201], "in any order");
        assert_eq!(tokens(&unordered, 4), [400], "in any order");
        for at in [0, 3] {
            assert_eq!(
                tokens(&spanned, at),
                tokens(&plain, at),
                "the store at {at} carries its own blocks"
            );
        }
    }

    #[test]
    fn a_window_group_store_carries_its_group_kind_and_window_on_the_wire() {
        let mut batch = sample_batch();
        if let Some(common::kv_cache_event::Data::Stored(stored)) = &mut batch.events[0].data {
            stored.group_idx = Some(2);
            stored.kv_cache_spec_kind = Some("sliding_window".to_string());
            stored.kv_cache_spec_sliding_window = Some(1024);
        }
        if let Some(common::kv_cache_event::Data::Removed(removed)) = &mut batch.events[1].data {
            removed.group_idx = Some(2);
        }
        let payload = encode_batch(&batch, None, Wire::Vllm, &[]);
        let Value::Array(root) =
            rmpv::decode::read_value(&mut payload.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let events = root[1].as_array().expect("events");
        assert_eq!(
            keys(&events[0]).last().map(String::as_str),
            Some("kv_cache_spec_sliding_window"),
            "the window field follows the kind, as vLLM's field order has it"
        );
        assert_eq!(field(&events[0], "group_idx").as_i64(), Some(2));
        assert_eq!(
            field(&events[0], "kv_cache_spec_kind").as_str(),
            Some("sliding_window")
        );
        assert_eq!(
            field(&events[0], "kv_cache_spec_sliding_window").as_i64(),
            Some(1024)
        );
        assert_eq!(field(&events[1], "group_idx").as_i64(), Some(2));
    }

    #[test]
    fn the_relay_normalizes_the_payload_back_into_the_proto() {
        let payload = encode_batch(&sample_batch(), None, Wire::Vllm, &[]);
        let wire: WireBatch = rmp_serde::from_slice(&payload).expect("the relay decodes it");
        assert_eq!(
            wire.dp_rank,
            Some(0),
            "the vLLM wire writes rank 0 for `None`"
        );
        let mut event_id = 0;
        let relayed = Normalizer::new().normalize_batch(wire, 7, &mut event_id);
        assert_eq!(relayed.sequence_number, 7);
        let kinds: Vec<&str> = relayed
            .events
            .iter()
            .map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Stored(_)) => "stored",
                Some(common::kv_cache_event::Data::Removed(_)) => "removed",
                Some(common::kv_cache_event::Data::Cleared(_)) => "cleared",
                None => "none",
            })
            .collect();
        assert_eq!(kinds, ["stored", "removed", "cleared"]);
        let Some(common::kv_cache_event::Data::Stored(stored)) = &relayed.events[0].data else {
            panic!("the first relayed event is the stored batch")
        };
        assert_eq!(
            stored
                .blocks
                .iter()
                .map(|b| b.block_hash)
                .collect::<Vec<_>>(),
            [11, -2],
            "hashes round-trip to the proto's signed identity"
        );
        assert_eq!(stored.parent_block_hash, Some(10));
        assert_eq!(stored.blocks[1].token_ids, [5, 6, 7, 8]);
        let Some(common::kv_cache_event::Data::Removed(removed)) = &relayed.events[1].data else {
            panic!("the second relayed event is the removal")
        };
        assert_eq!(removed.block_hashes, [11]);
    }

    #[test]
    fn unsalted_wire_bytes_match_pinned_main_encoding() {
        const PINNED_VLLM_PLAIN: &[u8] = &[
            147, 203, 65, 217, 84, 252, 64, 16, 0, 0, 147, 138, 164, 116, 121, 112, 101, 171, 66,
            108, 111, 99, 107, 83, 116, 111, 114, 101, 100, 172, 98, 108, 111, 99, 107, 95, 104,
            97, 115, 104, 101, 115, 146, 11, 207, 255, 255, 255, 255, 255, 255, 255, 254, 177, 112,
            97, 114, 101, 110, 116, 95, 98, 108, 111, 99, 107, 95, 104, 97, 115, 104, 10, 169, 116,
            111, 107, 101, 110, 95, 105, 100, 115, 152, 1, 2, 3, 4, 5, 6, 7, 8, 170, 98, 108, 111,
            99, 107, 95, 115, 105, 122, 101, 4, 167, 108, 111, 114, 97, 95, 105, 100, 192, 166,
            109, 101, 100, 105, 117, 109, 163, 71, 80, 85, 169, 108, 111, 114, 97, 95, 110, 97,
            109, 101, 192, 169, 103, 114, 111, 117, 112, 95, 105, 100, 120, 0, 178, 107, 118, 95,
            99, 97, 99, 104, 101, 95, 115, 112, 101, 99, 95, 107, 105, 110, 100, 174, 102, 117,
            108, 108, 95, 97, 116, 116, 101, 110, 116, 105, 111, 110, 132, 164, 116, 121, 112, 101,
            172, 66, 108, 111, 99, 107, 82, 101, 109, 111, 118, 101, 100, 172, 98, 108, 111, 99,
            107, 95, 104, 97, 115, 104, 101, 115, 145, 11, 166, 109, 101, 100, 105, 117, 109, 163,
            71, 80, 85, 169, 103, 114, 111, 117, 112, 95, 105, 100, 120, 0, 129, 164, 116, 121,
            112, 101, 176, 65, 108, 108, 66, 108, 111, 99, 107, 115, 67, 108, 101, 97, 114, 101,
            100, 3,
        ];
        const PINNED_VLLM_WINDOW: &[u8] = &[
            147, 203, 65, 217, 84, 252, 64, 16, 0, 0, 147, 139, 164, 116, 121, 112, 101, 171, 66,
            108, 111, 99, 107, 83, 116, 111, 114, 101, 100, 172, 98, 108, 111, 99, 107, 95, 104,
            97, 115, 104, 101, 115, 146, 11, 207, 255, 255, 255, 255, 255, 255, 255, 254, 177, 112,
            97, 114, 101, 110, 116, 95, 98, 108, 111, 99, 107, 95, 104, 97, 115, 104, 10, 169, 116,
            111, 107, 101, 110, 95, 105, 100, 115, 152, 1, 2, 3, 4, 5, 6, 7, 8, 170, 98, 108, 111,
            99, 107, 95, 115, 105, 122, 101, 4, 167, 108, 111, 114, 97, 95, 105, 100, 192, 166,
            109, 101, 100, 105, 117, 109, 163, 71, 80, 85, 169, 108, 111, 114, 97, 95, 110, 97,
            109, 101, 192, 169, 103, 114, 111, 117, 112, 95, 105, 100, 120, 1, 178, 107, 118, 95,
            99, 97, 99, 104, 101, 95, 115, 112, 101, 99, 95, 107, 105, 110, 100, 174, 115, 108,
            105, 100, 105, 110, 103, 95, 119, 105, 110, 100, 111, 119, 188, 107, 118, 95, 99, 97,
            99, 104, 101, 95, 115, 112, 101, 99, 95, 115, 108, 105, 100, 105, 110, 103, 95, 119,
            105, 110, 100, 111, 119, 8, 132, 164, 116, 121, 112, 101, 172, 66, 108, 111, 99, 107,
            82, 101, 109, 111, 118, 101, 100, 172, 98, 108, 111, 99, 107, 95, 104, 97, 115, 104,
            101, 115, 145, 11, 166, 109, 101, 100, 105, 117, 109, 163, 71, 80, 85, 169, 103, 114,
            111, 117, 112, 95, 105, 100, 120, 0, 129, 164, 116, 121, 112, 101, 176, 65, 108, 108,
            66, 108, 111, 99, 107, 115, 67, 108, 101, 97, 114, 101, 100, 3,
        ];
        const PINNED_SGLANG_PLAIN: &[u8] = &[
            147, 203, 65, 217, 84, 252, 64, 16, 0, 0, 147, 134, 164, 116, 121, 112, 101, 171, 66,
            108, 111, 99, 107, 83, 116, 111, 114, 101, 100, 172, 98, 108, 111, 99, 107, 95, 104,
            97, 115, 104, 101, 115, 146, 11, 254, 177, 112, 97, 114, 101, 110, 116, 95, 98, 108,
            111, 99, 107, 95, 104, 97, 115, 104, 10, 169, 116, 111, 107, 101, 110, 95, 105, 100,
            115, 152, 1, 2, 3, 4, 5, 6, 7, 8, 170, 98, 108, 111, 99, 107, 95, 115, 105, 122, 101,
            4, 167, 108, 111, 114, 97, 95, 105, 100, 192, 130, 164, 116, 121, 112, 101, 172, 66,
            108, 111, 99, 107, 82, 101, 109, 111, 118, 101, 100, 172, 98, 108, 111, 99, 107, 95,
            104, 97, 115, 104, 101, 115, 145, 11, 129, 164, 116, 121, 112, 101, 176, 65, 108, 108,
            66, 108, 111, 99, 107, 115, 67, 108, 101, 97, 114, 101, 100, 192,
        ];

        for salt in [None, Some(String::new())] {
            let mut plain = sample_batch();
            plain.timestamp = 1_700_000_000.25;
            if let Some(common::kv_cache_event::Data::Stored(s)) = &mut plain.events[0].data {
                s.cache_salt = salt.clone();
            }
            assert_eq!(
                encode_batch(&plain, Some(3), Wire::Vllm, &[]),
                PINNED_VLLM_PLAIN,
                "vLLM plain salt={salt:?}"
            );
            assert_eq!(
                encode_batch(&plain, None, Wire::Sglang, &[]),
                PINNED_SGLANG_PLAIN,
                "SGLang plain salt={salt:?}"
            );
            let mut windowed = plain;
            if let Some(common::kv_cache_event::Data::Stored(s)) = &mut windowed.events[0].data {
                s.group_idx = Some(1);
                s.kv_cache_spec_kind = Some("sliding_window".to_string());
                s.kv_cache_spec_sliding_window = Some(8);
            }
            assert_eq!(
                encode_batch(&windowed, Some(3), Wire::Vllm, &[]),
                PINNED_VLLM_WINDOW,
                "vLLM window salt={salt:?}"
            );
        }

        let mut root_none = sample_batch();
        root_none.timestamp = 1_700_000_000.25;
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut root_none.events[0].data {
            s.parent_block_hash = None;
            s.cache_salt = None;
        }
        let mut root_empty = root_none.clone();
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut root_empty.events[0].data {
            s.cache_salt = Some(String::new());
        }
        assert_eq!(
            encode_batch(&root_empty, Some(3), Wire::Vllm, &[]),
            encode_batch(&root_none, Some(3), Wire::Vllm, &[]),
            "vLLM root store with empty salt equals unsalted root store"
        );
        assert_eq!(
            encode_batch(&root_empty, None, Wire::Sglang, &[]),
            encode_batch(&root_none, None, Wire::Sglang, &[]),
            "SGLang root store with empty salt equals unsalted root store"
        );
    }

    #[test]
    fn vllm_wire_encodes_cache_salt_in_extra_keys_and_relays_through_normalizer() {
        use common::kv_block_extra_key::Key;

        let text_key = |s: &str| common::KvBlockExtraKey {
            key: Some(Key::Text(s.to_string())),
        };
        let mut batch = sample_batch();
        batch.timestamp = 1_700_000_000.25;
        batch.events.truncate(1);
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut batch.events[0].data {
            s.parent_block_hash = None;
            s.cache_salt = Some("tenant-a".to_string());
            s.blocks[0].extra_keys = vec![text_key("tenant-a")];
        }
        let payload = encode_batch(&batch, Some(0), Wire::Vllm, &[]);
        let Value::Array(root) =
            rmpv::decode::read_value(&mut payload.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let events = root[1].as_array().expect("events");
        assert_eq!(
            keys(&events[0]),
            [
                "type",
                "block_hashes",
                "parent_block_hash",
                "token_ids",
                "block_size",
                "lora_id",
                "medium",
                "lora_name",
                "extra_keys",
                "group_idx",
                "kv_cache_spec_kind",
            ]
        );
        let extra = field(&events[0], "extra_keys")
            .as_array()
            .expect("extra_keys");
        assert_eq!(extra.len(), 2, "one extra_keys slot per block");
        let first_items = extra[0].as_array().expect("block 0 key list");
        assert_eq!(first_items.len(), 1);
        assert_eq!(first_items[0].as_str(), Some("tenant-a"));
        assert!(
            extra[1].is_nil(),
            "vLLM names cache_salt on block 0 only; later slots are nil"
        );

        let mut windowed = batch.clone();
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut windowed.events[0].data {
            s.kv_cache_spec_kind = Some("sliding_window".to_string());
            s.kv_cache_spec_sliding_window = Some(8);
        }
        let win_payload = encode_batch(&windowed, Some(0), Wire::Vllm, &[]);
        let Value::Array(win_root) =
            rmpv::decode::read_value(&mut win_payload.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let win_ev = &win_root[1].as_array().expect("events")[0];
        assert_eq!(
            keys(win_ev),
            [
                "type",
                "block_hashes",
                "parent_block_hash",
                "token_ids",
                "block_size",
                "lora_id",
                "medium",
                "lora_name",
                "extra_keys",
                "group_idx",
                "kv_cache_spec_kind",
                "kv_cache_spec_sliding_window",
            ]
        );
        let win_extra = field(win_ev, "extra_keys").as_array().expect("extra_keys");
        assert_eq!(
            win_extra,
            &[Value::Array(vec![Value::from("tenant-a")]), Value::Nil]
        );

        let mut child_with_salt =
            stored(&[20, 22], Some(-2), &[&[9, 10, 11, 12], &[13, 14, 15, 16]]);
        let child_plain_bytes = encode_batch(
            &common::KvEventBatch {
                events: vec![child_with_salt.clone()],
                ..batch.clone()
            },
            Some(0),
            Wire::Vllm,
            &[],
        );
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut child_with_salt.data {
            s.cache_salt = Some("tenant-a".to_string());
        }
        let child_salted_bytes = encode_batch(
            &common::KvEventBatch {
                events: vec![child_with_salt.clone()],
                ..batch.clone()
            },
            Some(0),
            Wire::Vllm,
            &[],
        );
        assert_eq!(
            child_salted_bytes, child_plain_bytes,
            "a child store without block extra_keys omits extra_keys on the vLLM wire"
        );

        let child_inherited = stored(&[21], Some(22), &[&[17, 18, 19, 20]]);
        let mut chain_batch = batch.clone();
        chain_batch.events.push(child_with_salt);
        chain_batch.events.push(child_inherited);

        let chain_payload = encode_batch(&chain_batch, Some(0), Wire::Vllm, &[]);
        let wire: WireBatch = rmp_serde::from_slice(&chain_payload).expect("relay decodes");
        let mut relay = Normalizer::new();
        let mut event_id = 0;
        let relayed = relay.normalize_batch(wire, 1, &mut event_id);
        assert_eq!(relay.counts().dropped, [0; 9]);
        assert_eq!(relayed.events.len(), 3);
        for (idx, ev) in relayed.events.iter().enumerate() {
            let Some(common::kv_cache_event::Data::Stored(s)) = &ev.data else {
                panic!("event {idx} is stored");
            };
            assert_eq!(s.cache_salt.as_deref(), Some("tenant-a"), "event {idx}");
            assert_eq!(s.lora_name, None, "event {idx}");
            for (b_idx, block) in s.blocks.iter().enumerate() {
                if idx == 0 && b_idx == 0 {
                    assert_eq!(block.extra_keys, vec![text_key("tenant-a")]);
                } else {
                    assert!(
                        block.extra_keys.is_empty(),
                        "event {idx} block {b_idx} must carry no extra_keys"
                    );
                }
            }
        }

        let child_wire: WireBatch =
            rmp_serde::from_slice(&child_salted_bytes).expect("child decodes");
        let mut cold_relay = Normalizer::new();
        let mut cold_eid = 0;
        let cold_norm = cold_relay.normalize_batch(child_wire, 1, &mut cold_eid);
        let Some(common::kv_cache_event::Data::Stored(cold_child)) = &cold_norm.events[0].data
        else {
            panic!("cold child stored");
        };
        assert_eq!(
            cold_child.cache_salt, None,
            "a relay that never saw the root forwards child stores without a salt"
        );

        let mut root_no_block_keys = batch.clone();
        if let Some(common::kv_cache_event::Data::Stored(s)) =
            &mut root_no_block_keys.events[0].data
        {
            s.blocks[0].extra_keys.clear();
        }
        let no_keys_bytes = encode_batch(&root_no_block_keys, Some(0), Wire::Vllm, &[]);
        let Value::Array(nk_root) =
            rmpv::decode::read_value(&mut no_keys_bytes.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let nk_keys = keys(&nk_root[1].as_array().expect("events")[0]);
        assert!(
            !nk_keys.iter().any(|k| k == "extra_keys"),
            "write_stored reads block extra_keys, not event cache_salt: {nk_keys:?}"
        );

        let mut sparse_root_dropped_b0 = batch.clone();
        sparse_root_dropped_b0.events = vec![stored(&[30], None, &[&[5, 6, 7, 8]])];
        if let Some(common::kv_cache_event::Data::Stored(s)) =
            &mut sparse_root_dropped_b0.events[0].data
        {
            s.group_idx = Some(1);
            s.kv_cache_spec_kind = Some("sliding_window".to_string());
            s.kv_cache_spec_sliding_window = Some(4);
            s.cache_salt = Some("tenant-a".to_string());
        }
        let sparse_bytes = encode_batch(
            &sparse_root_dropped_b0,
            Some(0),
            Wire::Vllm,
            &[(0, vec![1, 2, 3, 4, 5, 6, 7, 8])],
        );
        let Value::Array(sp_root) =
            rmpv::decode::read_value(&mut sparse_bytes.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let sp_keys = keys(&sp_root[1].as_array().expect("events")[0]);
        assert!(
            !sp_keys.iter().any(|k| k == "extra_keys"),
            "a sparse root store without block 0 omits extra_keys: {sp_keys:?}"
        );
        let sp_wire: WireBatch = rmp_serde::from_slice(&sparse_bytes).expect("sparse decodes");
        let mut sp_relay = Normalizer::new();
        let mut sp_eid = 0;
        let sp_norm = sp_relay.normalize_batch(sp_wire, 1, &mut sp_eid);
        let Some(common::kv_cache_event::Data::Stored(sp_stored)) = &sp_norm.events[0].data else {
            panic!("sparse stored");
        };
        assert_eq!(
            sp_stored.cache_salt, None,
            "a sparse root store without block 0 relays without a salt"
        );

        let long_salt = "s".repeat(128);
        let non_ascii = "tenant-αβγ-🔑";
        let mm_salt = format!("mm:{}", "ab".repeat(32));
        for salt in [long_salt.as_str(), non_ascii, mm_salt.as_str()] {
            let mut b = batch.clone();
            if let Some(common::kv_cache_event::Data::Stored(s)) = &mut b.events[0].data {
                s.cache_salt = Some(salt.to_string());
                s.blocks[0].extra_keys = vec![text_key(salt)];
            }
            let raw = encode_batch(&b, Some(0), Wire::Vllm, &[]);
            let w: WireBatch = rmp_serde::from_slice(&raw).expect("decodes");
            let mut r = Normalizer::new();
            let mut eid = 0;
            let norm = r.normalize_batch(w, 1, &mut eid);
            let Some(common::kv_cache_event::Data::Stored(s)) = &norm.events[0].data else {
                panic!("stored");
            };
            assert_eq!(s.cache_salt.as_deref(), Some(salt));
            assert_eq!(s.blocks[0].extra_keys, vec![text_key(salt)]);
        }

        let mut root_plain = batch.clone();
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut root_plain.events[0].data {
            s.cache_salt = None;
            s.blocks[0].extra_keys.clear();
        }
        let plain = encode_batch(&root_plain, Some(3), Wire::Vllm, &[]);
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut root_plain.events[0].data {
            s.cache_salt = Some(String::new());
            s.blocks[0].extra_keys = vec![text_key(""), common::KvBlockExtraKey { key: None }];
        }
        assert_eq!(
            encode_batch(&root_plain, Some(3), Wire::Vllm, &[]),
            plain,
            "empty text and unset extra keys write byte-identical unsalted vLLM wire"
        );
    }

    #[tokio::test]
    async fn engine_salted_events_relay_stores_parent_links_and_removals_over_vllm_wire() {
        let params = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 24,
            ..EngineParams::default()
        };
        let engine = Engine::spawn(params);
        let mut kv = engine.subscribe_kv(0);

        async fn run_one(
            engine: &Engine,
            id: &str,
            prompt: Vec<u32>,
            max_new: u32,
            salt: Option<&str>,
        ) {
            let (tx, mut rx) = mpsc::unbounded_channel();
            engine.submit_salted(
                NewRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: prompt,
                    max_new,
                    choice: 0,
                    events: tx,
                },
                salt.map(str::to_string),
            );
            while let Some(ev) = timeout(Duration::from_secs(10), rx.recv())
                .await
                .expect("engine completes")
            {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
        }

        let p8: Vec<u32> = (0..8).collect();
        let p12: Vec<u32> = (0..12).collect();
        run_one(&engine, "r1", p8, 1, Some("tenant-a")).await;
        run_one(&engine, "r2", p12.clone(), 5, Some("tenant-a")).await;
        run_one(&engine, "r3", (200..224).collect(), 1, Some("tenant-b")).await;
        run_one(&engine, "r4", p12, 1, None).await;

        let target = u64::try_from(engine.load().num_kv_batches).unwrap_or(0);
        let mut relay = Normalizer::new();
        let mut event_id = 0;
        let mut raw_batches = Vec::new();
        let mut stored_out = Vec::new();
        let mut removed_hashes = Vec::new();
        let mut seen = 0;
        while seen < target {
            let batch = timeout(Duration::from_secs(10), kv.next())
                .await
                .expect("batch arrives")
                .expect("open")
                .expect("ok");
            seen = batch.sequence_number;
            let bytes = encode_batch(&batch, Some(0), Wire::Vllm, &[]);
            raw_batches.push((batch.sequence_number, bytes.clone()));
            let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
            let norm = relay.normalize_batch(wire, batch.sequence_number, &mut event_id);
            for ev in norm.events {
                match ev.data {
                    Some(common::kv_cache_event::Data::Stored(s)) => stored_out.push(s),
                    Some(common::kv_cache_event::Data::Removed(r)) => {
                        removed_hashes.extend(r.block_hashes);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(relay.counts().dropped, [0; 9]);
        assert_eq!(
            stored_out.len(),
            5,
            "root, partial-hit prompt, decode, b, plain"
        );
        assert_eq!(stored_out[0].cache_salt.as_deref(), Some("tenant-a"));
        assert_eq!(stored_out[0].blocks[0].extra_keys.len(), 1);
        assert!(stored_out[0].blocks[1].extra_keys.is_empty());
        assert_eq!(
            stored_out[1].cache_salt.as_deref(),
            Some("tenant-a"),
            "partial-hit child prompt store inherits salt"
        );
        assert!(stored_out[1].blocks[0].extra_keys.is_empty());
        assert_eq!(
            stored_out[1].parent_block_hash,
            Some(stored_out[0].blocks[1].block_hash)
        );
        assert_eq!(
            stored_out[2].cache_salt.as_deref(),
            Some("tenant-a"),
            "decode store inherits salt"
        );
        assert!(stored_out[2].blocks[0].extra_keys.is_empty());
        assert_eq!(
            stored_out[2].parent_block_hash,
            Some(stored_out[1].blocks[0].block_hash)
        );
        assert_eq!(stored_out[3].cache_salt.as_deref(), Some("tenant-b"));
        assert_eq!(stored_out[3].parent_block_hash, None);
        assert_eq!(stored_out[4].cache_salt, None);
        assert_eq!(stored_out[4].parent_block_hash, None);
        let a_hashes: Vec<i64> = stored_out[0..3]
            .iter()
            .flat_map(|s| s.blocks.iter().map(|b| b.block_hash))
            .collect();
        assert!(
            a_hashes.iter().any(|h| removed_hashes.contains(h)),
            "removals carry the salted block hashes: removed={removed_hashes:?} a={a_hashes:?}"
        );

        let mut cold_relay = Normalizer::new();
        let mut cold_eid = 0;
        let child_wire: WireBatch =
            rmp_serde::from_slice(&raw_batches[1].1).expect("child batch decodes");
        let cold_norm = cold_relay.normalize_batch(child_wire, raw_batches[1].0, &mut cold_eid);
        let Some(common::kv_cache_event::Data::Stored(cold_s)) = &cold_norm.events[0].data else {
            panic!("child stored");
        };
        assert_eq!(
            cold_s.cache_salt, None,
            "a relay that skipped the root forwards the engine's child store with no salt"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn vllm_relay_inherits_salts_across_preemption_and_three_concurrent_salts() {
        use crate::engine::{SchedKind, TimingModel};

        let slow = TimingModel::Linear {
            prefill_tps: 1_000.0,
            decode_base_ms: 5.0,
            decode_per_req_ms: 0.0,
        };

        for (tag, kv_blocks, r1_max, r2_max, want_roots) in [
            ("surviving-prefix", 7u64, 9u32, 12u32, 1usize),
            ("evicted-root", 7u64, 20u32, 12u32, 2usize),
        ] {
            let engine = Engine::spawn(EngineParams {
                block_size: 4,
                kv_capacity_tokens: kv_blocks * 4,
                max_running: 4,
                max_batched_tokens: 64,
                reserve_full_isl: false,
                timing: slow.clone(),
                ..EngineParams::default()
            });
            let mut kv = engine.subscribe_kv(0);
            let (tx1, mut rx1) = mpsc::unbounded_channel();
            let (tx2, mut rx2) = mpsc::unbounded_channel();
            engine.submit_salted(
                NewRequest {
                    request_id: format!("{tag}-plain"),
                    prompt_token_ids: (100..108).collect(),
                    max_new: r1_max,
                    choice: 0,
                    events: tx1,
                },
                None,
            );
            engine.submit_salted(
                NewRequest {
                    request_id: format!("{tag}-salted"),
                    prompt_token_ids: (200..208).collect(),
                    max_new: r2_max,
                    choice: 0,
                    events: tx2,
                },
                Some("pre-salt".to_string()),
            );

            let mut r2_preempted = false;
            let mut r2_tokens: Vec<u32> = (200..208).collect();
            while let Some(ev) = timeout(Duration::from_secs(60), rx1.recv())
                .await
                .expect("r1 completes")
            {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
            while let Some(ev) = timeout(Duration::from_secs(60), rx2.recv())
                .await
                .expect("r2 completes")
            {
                match ev {
                    GenEvent::Token {
                        token_id,
                        scheduling,
                        ..
                    } => {
                        r2_tokens.push(token_id);
                        r2_preempted |= scheduling.iter().any(|e| e.kind == SchedKind::Preempted);
                    }
                    GenEvent::Done { scheduling, .. } => {
                        r2_preempted |= scheduling.iter().any(|e| e.kind == SchedKind::Preempted);
                        break;
                    }
                }
            }
            assert!(r2_preempted, "{tag}: salted request must be preempted");

            let target = u64::try_from(engine.load().num_kv_batches).unwrap_or(0);
            let mut relay = Normalizer::new();
            let mut event_id = 0;
            let mut seen = 0;
            let mut salted_stores = 0usize;
            let mut salted_roots = 0usize;
            while seen < target {
                let batch = timeout(Duration::from_secs(60), kv.next())
                    .await
                    .expect("batch")
                    .expect("open")
                    .expect("ok");
                seen = batch.sequence_number;
                let bytes = encode_batch(&batch, Some(0), Wire::Vllm, &[]);
                let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
                let norm = relay.normalize_batch(wire, batch.sequence_number, &mut event_id);
                for ev in norm.events {
                    if let Some(common::kv_cache_event::Data::Stored(s)) = ev.data {
                        let is_r2 = s
                            .blocks
                            .iter()
                            .all(|b| r2_tokens.windows(4).any(|w| w == b.token_ids.as_slice()));
                        if is_r2 {
                            assert_eq!(
                                s.cache_salt.as_deref(),
                                Some("pre-salt"),
                                "{tag}: relayed store lost pre-salt"
                            );
                            if s.parent_block_hash.is_none() {
                                salted_roots += 1;
                            }
                            salted_stores += 1;
                        } else {
                            assert_eq!(
                                s.cache_salt, None,
                                "{tag}: plain request must stay unsalted"
                            );
                        }
                    }
                }
            }
            assert_eq!(relay.counts().dropped, [0; 9], "{tag}");
            assert_eq!(salted_roots, want_roots, "{tag}: root store count");
            assert!(
                salted_stores >= 3,
                "{tag}: saw {salted_stores} salted stores"
            );
        }

        let conc = Engine::spawn(EngineParams {
            block_size: 4,
            kv_capacity_tokens: 256,
            max_running: 4,
            max_batched_tokens: 64,
            timing: slow,
            ..EngineParams::default()
        });
        let mut kv = conc.subscribe_kv(0);
        let mut rxs = Vec::new();
        for (id, base, salt) in [
            ("c-a", 1_000u32, Some("salt-a")),
            ("c-b", 2_000u32, Some("salt-b")),
            ("c-p", 3_000u32, None),
        ] {
            let (tx, rx) = mpsc::unbounded_channel();
            conc.submit_salted(
                NewRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: (base..base + 9).collect(),
                    max_new: 4,
                    choice: 0,
                    events: tx,
                },
                salt.map(str::to_string),
            );
            rxs.push(rx);
        }
        for rx in &mut rxs {
            while let Some(ev) = timeout(Duration::from_secs(60), rx.recv())
                .await
                .expect("concurrent completes")
            {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
        }
        let target = u64::try_from(conc.load().num_kv_batches).unwrap_or(0);
        let mut relay = Normalizer::new();
        let mut event_id = 0;
        let mut seen = 0;
        let mut counts = [0usize; 3];
        while seen < target {
            let batch = timeout(Duration::from_secs(60), kv.next())
                .await
                .expect("batch")
                .expect("open")
                .expect("ok");
            seen = batch.sequence_number;
            let bytes = encode_batch(&batch, Some(0), Wire::Vllm, &[]);
            let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
            let norm = relay.normalize_batch(wire, batch.sequence_number, &mut event_id);
            for ev in norm.events {
                if let Some(common::kv_cache_event::Data::Stored(s)) = ev.data {
                    let first = s.blocks[0].token_ids[0];
                    let (slot, want) = if (1_000..1_009).contains(&first) {
                        (0, Some("salt-a"))
                    } else if (2_000..2_009).contains(&first) {
                        (1, Some("salt-b"))
                    } else {
                        (2, None)
                    };
                    assert_eq!(s.cache_salt.as_deref(), want, "first={first}");
                    counts[slot] += 1;
                }
            }
        }
        assert_eq!(relay.counts().dropped, [0; 9]);
        assert_eq!(counts, [2, 2, 2], "prompt and decode store per request");
    }

    #[tokio::test(start_paused = true)]
    async fn vllm_window_group_store_carries_salt_only_when_block_zero_is_retained() {
        use common::kv_block_extra_key::Key;

        let engine = Engine::spawn(EngineParams {
            block_size: 4,
            kv_cache_groups: vec![KvCacheGroup {
                kind: "sliding_window".to_string(),
                sliding_window: 4,
            }],
            ..EngineParams::default()
        });
        let mut published = engine.subscribe_published();

        async fn run_one(engine: &Engine, id: &str, prompt: Vec<u32>, max_new: u32, salt: &str) {
            let (tx, mut rx) = mpsc::unbounded_channel();
            engine.submit_salted(
                NewRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: prompt,
                    max_new,
                    choice: 0,
                    events: tx,
                },
                Some(salt.to_string()),
            );
            while let Some(ev) = timeout(Duration::from_secs(60), rx.recv())
                .await
                .expect("completes")
            {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
        }

        run_one(&engine, "win-keep-b0", (1..=8).collect(), 1, "tenant-a").await;
        let item1 = timeout(Duration::from_secs(60), published.next())
            .await
            .expect("published 1")
            .expect("open");
        assert!(
            item1.spans.is_empty(),
            "(1..=8) keeps all prompt blocks densely"
        );
        let Some(common::kv_cache_event::Data::Stored(eng1)) = &item1.batch.events[0].data else {
            panic!("stored 1");
        };
        assert_eq!(eng1.blocks.len(), 2);
        assert_eq!(
            eng1.blocks[0].extra_keys,
            vec![common::KvBlockExtraKey {
                key: Some(Key::Text("tenant-a".to_string())),
            }]
        );
        assert!(eng1.blocks[1].extra_keys.is_empty());
        let bytes1 = encode_batch(&item1.batch, Some(0), Wire::Vllm, &item1.spans);
        let Value::Array(root1) =
            rmpv::decode::read_value(&mut bytes1.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let ev1 = &root1[1].as_array().expect("events")[0];
        assert_eq!(
            field(ev1, "extra_keys"),
            &Value::Array(vec![
                Value::Array(vec![Value::from("tenant-a")]),
                Value::Nil
            ]),
            "store keeping block 0 writes extra_keys on block 0 only"
        );
        let wire1: WireBatch = rmp_serde::from_slice(&bytes1).expect("decodes");
        let mut relay1 = Normalizer::new();
        let mut eid1 = 0;
        let norm1 = relay1.normalize_batch(wire1, 1, &mut eid1);
        assert_eq!(relay1.counts().dropped, [0; 9]);
        let Some(common::kv_cache_event::Data::Stored(rel1)) = &norm1.events[0].data else {
            panic!("relayed 1");
        };
        assert_eq!(rel1.cache_salt, eng1.cache_salt);
        assert_eq!(rel1.cache_salt.as_deref(), Some("tenant-a"));
        assert_eq!(rel1.blocks.len(), eng1.blocks.len());
        assert_eq!(rel1.blocks[0].extra_keys, eng1.blocks[0].extra_keys);
        assert!(rel1.blocks[1].extra_keys.is_empty());
        for (eng_b, rel_b) in eng1.blocks.iter().zip(&rel1.blocks) {
            assert_eq!(rel_b.block_hash, eng_b.block_hash);
            assert_eq!(rel_b.token_ids, eng_b.token_ids);
        }

        run_one(&engine, "win-drop-b0", (101..=112).collect(), 1, "tenant-b").await;
        let item2 = timeout(Duration::from_secs(60), published.next())
            .await
            .expect("published 2")
            .expect("open");
        assert!(!item2.spans.is_empty(), "(101..=112) carries a span");
        let Some(common::kv_cache_event::Data::Stored(eng2)) = &item2.batch.events[0].data else {
            panic!("stored 2");
        };
        assert_eq!(eng2.blocks.len(), 2);
        assert!(eng2.blocks.iter().all(|b| b.extra_keys.is_empty()));
        let bytes2 = encode_batch(&item2.batch, Some(0), Wire::Vllm, &item2.spans);
        let Value::Array(root2) =
            rmpv::decode::read_value(&mut bytes2.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let ev2_keys = keys(&root2[1].as_array().expect("events")[0]);
        assert!(
            !ev2_keys.iter().any(|k| k == "extra_keys"),
            "sparse store dropping block 0 omits extra_keys: {ev2_keys:?}"
        );
        let wire2: WireBatch = rmp_serde::from_slice(&bytes2).expect("decodes");
        let mut relay2 = Normalizer::new();
        let mut eid2 = 0;
        let norm2 = relay2.normalize_batch(wire2, 2, &mut eid2);
        assert_eq!(relay2.counts().dropped, [0; 9]);
        let Some(common::kv_cache_event::Data::Stored(rel2)) = &norm2.events[0].data else {
            panic!("relayed 2");
        };
        assert_eq!(rel2.cache_salt, None);
        assert_eq!(rel2.blocks.len(), eng2.blocks.len());
        assert!(rel2.blocks.iter().all(|b| b.extra_keys.is_empty()));
        for (eng_b, rel_b) in eng2.blocks.iter().zip(&rel2.blocks) {
            assert_eq!(rel_b.block_hash, eng_b.block_hash);
            assert_eq!(rel_b.token_ids, eng_b.token_ids);
        }

        let full_engine = Engine::spawn(EngineParams {
            block_size: 4,
            ..EngineParams::default()
        });
        let mut full_pub = full_engine.subscribe_published();
        run_one(&full_engine, "short-decode-b0", vec![9, 10], 3, "short-s").await;
        let item3 = timeout(Duration::from_secs(60), full_pub.next())
            .await
            .expect("published 3")
            .expect("open");
        let Some(common::kv_cache_event::Data::Stored(eng3)) = &item3.batch.events[0].data else {
            panic!("stored 3");
        };
        let bytes3 = encode_batch(&item3.batch, Some(0), Wire::Vllm, &item3.spans);
        let wire3: WireBatch = rmp_serde::from_slice(&bytes3).expect("decodes");
        let mut relay3 = Normalizer::new();
        let mut eid3 = 0;
        let norm3 = relay3.normalize_batch(wire3, 1, &mut eid3);
        assert_eq!(relay3.counts().dropped, [0; 9]);
        let Some(common::kv_cache_event::Data::Stored(rel3)) = &norm3.events[0].data else {
            panic!("relayed 3");
        };
        assert_eq!(rel3.cache_salt, eng3.cache_salt);
        assert_eq!(rel3.cache_salt.as_deref(), Some("short-s"));
        assert_eq!(rel3.blocks[0].extra_keys, eng3.blocks[0].extra_keys);
    }

    #[test]
    fn vllm_sparse_group_stores_align_with_relay_tail_rule() {
        let grp = |kind: &str, sliding_window| KvCacheGroup {
            kind: kind.to_string(),
            sliding_window,
        };
        fn pairs(s: &common::KvBlocksStored) -> Vec<(u64, &[u32])> {
            s.blocks
                .iter()
                .map(|b| (b.block_hash as u64, b.token_ids.as_slice()))
                .collect()
        }
        let check_case = |name: &str,
                          groups: &[KvCacheGroup],
                          p_len: u32,
                          max_new: u32,
                          salt: Option<&str>,
                          chunk: u32,
                          failures: &mut Vec<String>| {
            let p = EngineParams {
                block_size: 4,
                max_batched_tokens: chunk,
                kv_cache_groups: groups.to_vec(),
                ..EngineParams::default()
            };
            let batches = crate::engine::step_batches_for_test(
                &p,
                (1..=p_len).collect(),
                max_new,
                salt.map(str::to_string),
            );
            let ctx = format!("{name} P={p_len} max_new={max_new} salt={salt:?} chunk={chunk}");
            let (mut relay, mut eid, mut stores) = (Normalizer::new(), 0_u64, 0_usize);
            for (seq, (batch, spans)) in batches.iter().enumerate() {
                let bytes = encode_batch(batch, Some(0), Wire::Vllm, spans);
                let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
                let norm = relay.normalize_batch(wire, seq as u64 + 1, &mut eid);
                if relay.counts().dropped != [0; 9] || norm.events.len() != batch.events.len() {
                    failures.push(format!(
                        "{ctx} seq={seq}: dropped={:?} events={}/{}",
                        relay.counts().dropped,
                        norm.events.len(),
                        batch.events.len()
                    ));
                    continue;
                }
                for (eng_ev, rel_ev) in batch.events.iter().zip(&norm.events) {
                    let (
                        Some(common::kv_cache_event::Data::Stored(eng)),
                        Some(common::kv_cache_event::Data::Stored(rel)),
                    ) = (&eng_ev.data, &rel_ev.data)
                    else {
                        continue;
                    };
                    stores += 1;
                    if pairs(rel) != pairs(eng) {
                        failures.push(format!(
                            "{ctx} group={:?}: got {:?}, want {:?}",
                            eng.group_idx,
                            pairs(rel),
                            pairs(eng)
                        ));
                    }
                }
            }
            if stores == 0 {
                failures.push(format!("{ctx}: no stores emitted"));
            }
        };

        let configs = [
            ("window4", vec![grp("sliding_window", 4)]),
            ("window8", vec![grp("sliding_window", 8)]),
            ("window_mla4", vec![grp("sliding_window_mla", 4)]),
            (
                "window4_mamba",
                vec![grp("sliding_window", 4), grp("mamba", 0)],
            ),
        ];
        let mut failures = Vec::new();
        for (name, groups) in &configs {
            for p_len in 5..=20 {
                for max_new in [0, 1] {
                    for salt in [None, Some("tenant-a")] {
                        for chunk in [8192, 6, 10] {
                            check_case(name, groups, p_len, max_new, salt, chunk, &mut failures);
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} mismatches (first 10):\n{}",
            failures.len(),
            failures
                .iter()
                .take(10)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    type RelayedWindowStore = (Option<i64>, Vec<(u64, Vec<u32>)>);

    fn relay_window_only_sequence(
        p: &EngineParams,
        requests: &[(&str, Vec<u32>, u32)],
        check_parents: bool,
    ) -> (Vec<u32>, Vec<Vec<RelayedWindowStore>>) {
        use std::collections::BTreeSet;
        let out = crate::engine::step_sequence_for_test(p, requests);
        let mut relay = Normalizer::new();
        let mut published: BTreeSet<(Option<u32>, i64)> = BTreeSet::new();
        let (mut seq, mut eid) = (0u64, 0u64);
        let mut cached = Vec::with_capacity(out.len());
        let mut relayed_per_req = Vec::with_capacity(out.len());
        for ((id, _, _), (c, batches)) in requests.iter().zip(out) {
            cached.push(c);
            let mut req_stores = Vec::new();
            for (batch, spans) in &batches {
                seq += 1;
                let bytes = encode_batch(batch, Some(0), Wire::Vllm, spans);
                let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
                let norm = relay.normalize_batch(wire, seq, &mut eid);
                assert_eq!(relay.counts().dropped, [0; 9], "{id}: relay dropped");
                assert_eq!(norm.events.len(), batch.events.len(), "{id}: event count");
                for (eng_ev, rel_ev) in batch.events.iter().zip(&norm.events) {
                    match (&eng_ev.data, &rel_ev.data) {
                        (
                            Some(common::kv_cache_event::Data::Stored(eng)),
                            Some(common::kv_cache_event::Data::Stored(rel)),
                        ) => {
                            if check_parents {
                                if let Some(parent) = rel.parent_block_hash {
                                    assert!(
                                        published.contains(&(rel.group_idx, parent)),
                                        "{id}: unpublished parent {parent:#x} in {:?}",
                                        rel.group_idx
                                    );
                                }
                            }
                            let got: Vec<(u64, Vec<u32>)> = rel
                                .blocks
                                .iter()
                                .map(|b| (b.block_hash as u64, b.token_ids.clone()))
                                .collect();
                            let want: Vec<(u64, Vec<u32>)> = eng
                                .blocks
                                .iter()
                                .map(|b| (b.block_hash as u64, b.token_ids.clone()))
                                .collect();
                            assert_eq!(got, want, "{id}: relay tail pairing");
                            for b in &rel.blocks {
                                assert!(
                                    published.insert((rel.group_idx, b.block_hash)),
                                    "{id}: duplicate relayed store {:#x}",
                                    b.block_hash
                                );
                            }
                            req_stores.push((rel.parent_block_hash, got));
                        }
                        (_, Some(common::kv_cache_event::Data::Removed(rel))) => {
                            for &h in &rel.block_hashes {
                                assert!(published.remove(&(rel.group_idx, h)));
                            }
                        }
                        _ => {}
                    }
                }
            }
            relayed_per_req.push(req_stores);
        }
        (cached, relayed_per_req)
    }

    #[test]
    fn vllm_window_only_decode_then_extend_relays_with_published_parents() {
        let decode_out = vec![201, 202, 203, 204];
        let p1: Vec<u32> = (1..=8).collect();
        let p2: Vec<u32> = (1..=8)
            .chain(decode_out.iter().copied())
            .chain(50..=53)
            .collect();
        let p3: Vec<u32> = p2.iter().copied().chain([99]).collect();
        let keys = Engine::block_keys(&p2, 4);
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![KvCacheGroup {
                kind: "sliding_window".to_string(),
                sliding_window: 4,
            }],
            output_prefix: decode_out,
            ..EngineParams::default()
        };
        let (cached, stores) =
            relay_window_only_sequence(&p, &[("r1", p1, 4), ("r2", p2, 0), ("r3", p3, 0)], true);
        assert_eq!(cached, vec![0, 8, 16]);
        assert_eq!(
            stores[0],
            vec![(
                None,
                vec![(keys[0], vec![1, 2, 3, 4]), (keys[1], vec![5, 6, 7, 8])]
            )]
        );
        assert_eq!(
            stores[1],
            vec![(
                Some(keys[1] as i64),
                vec![
                    (keys[2], vec![201, 202, 203, 204]),
                    (keys[3], vec![50, 51, 52, 53]),
                ]
            )]
        );
        assert!(stores[2].is_empty());
    }

    #[test]
    fn vllm_wire_relays_decode_blocks_one_pass_later_and_omits_last_token_block() {
        let out = vec![201, 202, 203, 204, 205, 206];
        let p1: Vec<u32> = (10..16).collect();
        let p2: Vec<u32> = p1
            .iter()
            .copied()
            .chain(out.iter().copied())
            .chain([301])
            .collect();
        let keys = Engine::block_keys(&p2, 4);
        let params = EngineParams {
            block_size: 4,
            output_prefix: out,
            ..EngineParams::default()
        };
        let seq_passes =
            crate::engine::step_passes_for_test(&params, &[("t1", p1, 6), ("t2", p2, 0)]);
        assert_eq!(seq_passes[0].0, 0);
        assert_eq!(seq_passes[1].0, 8, "turn 2 misses t1's last-token block k2");

        let (mut relay, mut seq, mut eid) = (Normalizer::new(), 0u64, 0u64);
        let mut published: std::collections::BTreeSet<(Option<u32>, i64)> =
            std::collections::BTreeSet::new();
        let mut relay_passes =
            |passes: &[Option<(common::KvEventBatch, crate::engine::StepSpans)>]| {
                passes
                    .iter()
                    .map(|slot| {
                        let Some((batch, spans)) = slot else {
                            return Vec::new();
                        };
                        seq += 1;
                        let bytes = encode_batch(batch, Some(0), Wire::Vllm, spans);
                        let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
                        let norm = relay.normalize_batch(wire, seq, &mut eid);
                        assert_eq!(relay.counts().dropped, [0; 9]);
                        let mut out_stores = Vec::new();
                        for ev in norm.events {
                            if let Some(common::kv_cache_event::Data::Stored(s)) = ev.data {
                                if let Some(parent) = s.parent_block_hash {
                                    assert!(published.contains(&(s.group_idx, parent)));
                                }
                                let blocks: Vec<(u64, Vec<u32>)> = s
                                    .blocks
                                    .iter()
                                    .map(|b| {
                                        assert!(published.insert((s.group_idx, b.block_hash)));
                                        (b.block_hash as u64, b.token_ids.clone())
                                    })
                                    .collect();
                                out_stores.push((s.parent_block_hash, blocks));
                            }
                        }
                        out_stores
                    })
                    .collect::<Vec<_>>()
            };

        let t1_relayed = relay_passes(&seq_passes[0].1);
        assert_eq!(
            t1_relayed,
            vec![
                vec![(None, vec![(keys[0], vec![10, 11, 12, 13])])],
                vec![],
                vec![(
                    Some(keys[0] as i64),
                    vec![(keys[1], vec![14, 15, 201, 202])]
                )],
                vec![],
                vec![],
                vec![],
            ],
            "k1 relayed on pass 3 (one pass after token 202) and last-token k2 never relayed"
        );
        let t2_relayed = relay_passes(&seq_passes[1].1);
        assert_eq!(
            t2_relayed,
            vec![vec![(
                Some(keys[1] as i64),
                vec![(keys[2], vec![203, 204, 205, 206])]
            )]]
        );
    }

    #[test]
    fn vllm_window_only_chunked_store_keeps_its_unretained_predecessor() {
        let p = EngineParams {
            block_size: 4,
            max_batched_tokens: 8,
            kv_cache_groups: vec![KvCacheGroup {
                kind: "sliding_window".to_string(),
                sliding_window: 4,
            }],
            ..EngineParams::default()
        };
        let p_chunk: Vec<u32> = (601..=616).collect();
        let k_chunk = Engine::block_keys(&p_chunk, 4);
        let (_, c_stores) = relay_window_only_sequence(&p, &[("chunk", p_chunk, 0)], false);
        assert_eq!(
            c_stores[0],
            vec![(
                Some(k_chunk[1] as i64),
                vec![
                    (k_chunk[2], vec![609, 610, 611, 612]),
                    (k_chunk[3], vec![613, 614, 615, 616]),
                ]
            )],
            "chunked window-only store keeps sequence predecessor k1 as vLLM cache_full_blocks does"
        );
    }

    #[test]
    fn vllm_window_mamba_chunked_salted_store_keeps_parent_and_inherits_salt() {
        let p = EngineParams {
            block_size: 4,
            max_batched_tokens: 4,
            kv_cache_groups: vec![
                KvCacheGroup {
                    kind: "sliding_window".to_string(),
                    sliding_window: 8,
                },
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
            ],
            ..EngineParams::default()
        };
        let batches = crate::engine::step_batches_for_test(
            &p,
            (701..=712).collect(),
            0,
            Some("tenant-s".to_string()),
        );
        let (mut relay, mut eid) = (Normalizer::new(), 0u64);
        let mut relayed = Vec::new();
        for (seq, (batch, spans)) in batches.iter().enumerate() {
            let bytes = encode_batch(batch, Some(0), Wire::Vllm, spans);
            let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
            let norm = relay.normalize_batch(wire, seq as u64 + 1, &mut eid);
            assert_eq!(relay.counts().dropped, [0; 9]);
            for ev in norm.events {
                if let Some(common::kv_cache_event::Data::Stored(s)) = ev.data {
                    relayed.push((
                        s.group_idx,
                        s.parent_block_hash,
                        s.cache_salt,
                        s.blocks
                            .iter()
                            .map(|b| (b.block_hash, b.token_ids.clone()))
                            .collect::<Vec<_>>(),
                    ));
                }
            }
        }
        assert_eq!(relayed.len(), 5, "b0(g0), b1(g0,g1), b2(g0,g1)");
        let h0 = relayed[0].3[0].0;
        let h1 = relayed[1].3[0].0;
        let h2 = relayed[3].3[0].0;
        assert_ne!(h0, h1);
        assert_ne!(h1, h2);
        let want_groups = [Some(0), Some(0), Some(1), Some(0), Some(1)];
        let want_parents = [None, Some(h0), Some(h0), Some(h1), Some(h1)];
        let want_hashes = [h0, h1, h1, h2, h2];
        let want_tokens: &[&[u32]] = &[
            &[701, 702, 703, 704],
            &[705, 706, 707, 708],
            &[705, 706, 707, 708],
            &[709, 710, 711, 712],
            &[709, 710, 711, 712],
        ];
        for (i, ((group, parent, salt, blocks), (((&wg, &wp), &wh), &wt))) in relayed
            .iter()
            .zip(
                want_groups
                    .iter()
                    .zip(&want_parents)
                    .zip(&want_hashes)
                    .zip(want_tokens),
            )
            .enumerate()
        {
            assert_eq!(*group, wg, "store {i} group");
            assert_eq!(*parent, wp, "store {i} parent");
            assert_eq!(salt.as_deref(), Some("tenant-s"), "store {i} salt");
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].0, wh, "store {i} hash");
            assert_eq!(blocks[0].1.as_slice(), wt, "store {i} tokens");
        }
    }

    #[test]
    fn vllm_mamba_on_free_decode_store_encodes_dense_block_and_relays_on_group_lane() {
        let out: Vec<u32> = (201..=209).collect();
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
            ],
            output_prefix: out.clone(),
            ..EngineParams::default()
        };
        let full_seq: Vec<u32> = (1..=8).chain(out.iter().copied()).collect();
        let keys = Engine::block_keys(&full_seq, 4);
        let decode_events = |mut bytes: &[u8]| -> Vec<Value> {
            let Value::Array(root) = rmpv::decode::read_value(&mut bytes).expect("msgpack") else {
                panic!("batch array");
            };
            root[1].as_array().expect("events").clone()
        };
        let batches = crate::engine::step_batches_for_test(&p, (1..=8).collect(), 9, None);
        let (mut relay, mut eid) = (Normalizer::new(), 0u64);
        let mut raw_mamba_fin = None;
        let mut relayed_mamba_fin = None;
        for (seq, (batch, spans)) in batches.iter().enumerate() {
            let bytes = encode_batch(batch, Some(0), Wire::Vllm, spans);
            if seq + 1 == batches.len() {
                assert!(spans.is_empty(), "finish batch with mamba store is dense");
                raw_mamba_fin = decode_events(&bytes)
                    .into_iter()
                    .find(|ev| field(ev, "group_idx").as_u64() == Some(1));
            }
            let wire: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
            let norm = relay.normalize_batch(wire, seq as u64 + 1, &mut eid);
            assert_eq!(relay.counts().dropped, [0; 9]);
            if seq + 1 == batches.len() {
                relayed_mamba_fin = norm.events.into_iter().find_map(|ev| match ev.data {
                    Some(common::kv_cache_event::Data::Stored(s)) if s.group_idx == Some(1) => {
                        Some(s)
                    }
                    _ => None,
                });
            }
        }
        let raw_ev = raw_mamba_fin.expect("raw finish mamba store");
        let raw_keys: Vec<&str> = raw_ev
            .as_map()
            .expect("map")
            .iter()
            .filter_map(|(k, _)| k.as_str())
            .collect();
        assert!(!raw_keys.contains(&"kv_cache_spec_sliding_window"));
        assert!(!raw_keys.contains(&"extra_keys"));
        assert_eq!(field(&raw_ev, "kv_cache_spec_kind").as_str(), Some("mamba"));
        assert_eq!(field(&raw_ev, "block_size").as_u64(), Some(4));
        assert_eq!(field(&raw_ev, "parent_block_hash").as_u64(), Some(keys[2]));
        assert_eq!(
            field(&raw_ev, "block_hashes")
                .as_array()
                .expect("hashes")
                .iter()
                .map(|v| v.as_u64().expect("u64"))
                .collect::<Vec<_>>(),
            vec![keys[3]]
        );
        assert_eq!(
            field(&raw_ev, "token_ids")
                .as_array()
                .expect("tokens")
                .iter()
                .map(|v| v.as_u64().expect("u64"))
                .collect::<Vec<_>>(),
            vec![205, 206, 207, 208]
        );
        let rel = relayed_mamba_fin.expect("relayed mamba store");
        assert_eq!(rel.kv_cache_spec_kind.as_deref(), Some("mamba"));
        assert_eq!(rel.kv_cache_spec_sliding_window, None);
        assert_eq!(rel.parent_block_hash, Some(keys[2] as i64));
        assert_eq!(rel.blocks.len(), 1);
        assert_eq!(rel.blocks[0].block_hash, keys[3] as i64);
        assert!(
            rel.blocks[0].token_ids.is_empty(),
            "Lane::Group hashes only"
        );

        let short_batches =
            crate::engine::step_batches_for_test(&p, vec![1, 2], 3, Some("tenant-m".to_string()));
        assert_eq!(short_batches.len(), 1);
        let bytes_s = encode_batch(
            &short_batches[0].0,
            Some(0),
            Wire::Vllm,
            &short_batches[0].1,
        );
        let mamba_s = decode_events(&bytes_s)
            .into_iter()
            .find(|ev| field(ev, "group_idx").as_u64() == Some(1))
            .expect("short mamba store");
        assert!(field(&mamba_s, "parent_block_hash").is_nil());
        assert_eq!(
            field(&mamba_s, "extra_keys"),
            &Value::Array(vec![Value::Array(vec![Value::from("tenant-m")])])
        );
        let mut relay_s = Normalizer::new();
        let norm_s = relay_s.normalize_batch(
            rmp_serde::from_slice::<WireBatch>(&bytes_s).expect("decodes"),
            1,
            &mut 0,
        );
        assert_eq!(relay_s.counts().dropped, [0; 9]);
        let rel_main = norm_s
            .events
            .iter()
            .find_map(|ev| match &ev.data {
                Some(common::kv_cache_event::Data::Stored(s)) if s.group_idx == Some(0) => Some(s),
                _ => None,
            })
            .expect("relayed short main");
        assert_eq!(rel_main.cache_salt.as_deref(), Some("tenant-m"));
        let rel_s = norm_s
            .events
            .iter()
            .find_map(|ev| match &ev.data {
                Some(common::kv_cache_event::Data::Stored(s)) if s.group_idx == Some(1) => Some(s),
                _ => None,
            })
            .expect("relayed short mamba");
        assert_eq!(rel_s.kv_cache_spec_kind.as_deref(), Some("mamba"));
        assert_eq!(rel_s.parent_block_hash, None);
        assert_eq!(rel_s.blocks.len(), 1);
        assert_eq!(rel_s.blocks[0].block_hash, rel_main.blocks[0].block_hash);
        assert!(rel_s.blocks[0].token_ids.is_empty());
    }

    #[test]
    fn vllm_sparse_store_splits_around_already_held_middle_block() {
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![KvCacheGroup {
                kind: "sliding_window".to_string(),
                sliding_window: 8,
            }],
            ..EngineParams::default()
        };
        let r1_a: Vec<u32> = (1..=8).chain(201..=208).collect();
        let r2_a: Vec<u32> = (1..=8).chain(301..=304).collect();
        let r3_a: Vec<u32> = r2_a.iter().copied().chain([305]).collect();
        let ka = Engine::block_keys(&r2_a, 4);
        let (cached_a, stores_a) = relay_window_only_sequence(
            &p,
            &[("r1a", r1_a, 0), ("r2a", r2_a, 0), ("r3a", r3_a, 0)],
            true,
        );
        assert_eq!(cached_a[1], 0);
        assert_eq!(cached_a[2], 12);
        assert_eq!(
            stores_a[1],
            vec![
                (None, vec![(ka[0], vec![1, 2, 3, 4])]),
                (Some(ka[1] as i64), vec![(ka[2], vec![301, 302, 303, 304])]),
            ]
        );

        let r1_b: Vec<u32> = (11..=22).chain(401..=408).collect();
        let r2_b: Vec<u32> = (11..=22).chain(501..=504).collect();
        let r3_b: Vec<u32> = r2_b.iter().copied().chain([505]).collect();
        let kb = Engine::block_keys(&r2_b, 4);
        let (cached_b, stores_b) = relay_window_only_sequence(
            &p,
            &[("r1b", r1_b, 0), ("r2b", r2_b, 0), ("r3b", r3_b, 0)],
            true,
        );
        assert_eq!(cached_b[2], 16);
        assert_eq!(
            stores_b[1],
            vec![
                (None, vec![(kb[1], vec![15, 16, 17, 18])]),
                (Some(kb[2] as i64), vec![(kb[3], vec![501, 502, 503, 504])]),
            ]
        );
    }

    #[test]
    fn the_relay_forwards_every_group_of_a_hybrid_batch_the_sparse_ones_hashes_only() {
        let mut batch = sample_batch();
        batch.events.clear();
        let mut full = stored(&[11, -2], Some(10), &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
        let mut window = stored(&[-2], Some(10), &[&[5, 6, 7, 8]]);
        let mut state = stored(&[-2], Some(10), &[&[5, 6, 7, 8]]);
        for (event, group, kind, window_tokens) in [
            (&mut full, 0, "full_attention", None),
            (&mut window, 1, "sliding_window", Some(8)),
            (&mut state, 2, "mamba", None),
        ] {
            if let Some(common::kv_cache_event::Data::Stored(stored)) = &mut event.data {
                stored.group_idx = Some(group);
                stored.kv_cache_spec_kind = Some(kind.to_string());
                stored.kv_cache_spec_sliding_window = window_tokens;
            }
        }
        batch.events.push(window);
        batch.events.push(state);
        batch.events.push(full);
        for group in 0..3u32 {
            let mut gone = removed(&[-2]);
            if let Some(common::kv_cache_event::Data::Removed(removed)) = &mut gone.data {
                removed.group_idx = Some(group);
            }
            batch.events.push(gone);
        }
        let payload = encode_batch(&batch, None, Wire::Vllm, &[]);
        let wire: WireBatch = rmp_serde::from_slice(&payload).expect("the relay decodes it");
        let mut relay = Normalizer::new();
        let mut event_id = 0;
        let relayed = relay.normalize_batch(wire, 3, &mut event_id);
        let stores: Vec<RelayedStore> = relayed
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Stored(stored)) => Some((
                    stored.group_idx,
                    stored
                        .blocks
                        .iter()
                        .map(|block| (block.block_hash, block.token_ids.len()))
                        .collect(),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            stores,
            [
                (Some(1), vec![(-2, 0)]),
                (Some(2), vec![(-2, 0)]),
                (Some(0), vec![(11, 4), (-2, 4)]),
            ],
            "every group's store is forwarded; the sparse ones carry hashes, no tokens"
        );
        let removed_groups: Vec<Option<u32>> = relayed
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Removed(removed)) => Some(removed.group_idx),
                _ => None,
            })
            .collect();
        assert_eq!(
            removed_groups,
            [Some(0), Some(1), Some(2)],
            "and every removal"
        );
        let counts = relay.counts();
        assert_eq!((counts.group_stores, counts.group_removals), (2, 2));
        assert_eq!((counts.forwarded_stored, counts.forwarded_removed), (3, 3));
        assert_eq!(
            counts.duplicate_stores, 0,
            "a group lane's store is not a second copy on the main lane"
        );
        assert_eq!(counts.dropped, [0; 9], "{:?}", counts.dropped);
    }

    #[test]
    fn sglang_wire_encodes_signed_hashes_without_group_or_spec_fields() {
        let payload = encode_batch(&sample_batch(), None, Wire::Sglang, &[]);
        let value = rmpv::decode::read_value(&mut payload.as_slice()).expect("msgpack");
        let Value::Array(batch) = value else {
            panic!("batch is array-like");
        };
        assert_eq!(batch.len(), 3, "[ts, events, attn_dp_rank]");
        assert!(batch[2].is_nil(), "attn_dp_rank is nil for a single rank");
        let events = batch[1].as_array().expect("events");
        assert_eq!(events.len(), 3, "stored, one remove per block, cleared");
        assert_eq!(
            keys(&events[0]),
            [
                "type",
                "block_hashes",
                "parent_block_hash",
                "token_ids",
                "block_size",
                "lora_id"
            ]
        );
        let hashes = field(&events[0], "block_hashes")
            .as_array()
            .expect("hashes");
        assert_eq!(hashes[0].as_i64(), Some(11));
        assert_eq!(hashes[1].as_i64(), Some(-2), "signed, as SGLang's int64");
        assert_eq!(field(&events[0], "parent_block_hash").as_i64(), Some(10));
        assert_eq!(keys(&events[1]), ["type", "block_hashes"]);
        assert_eq!(field(&events[1], "type").as_str(), Some("BlockRemoved"));
        assert_eq!(keys(&events[2]), ["type"]);
    }

    #[test]
    fn a_zmq_rank_of_several_names_its_rank_on_the_sglang_wire() {
        use crate::config::Config;

        let slot = |grpc_count: u16, zmq_count: u16, index: u32, rank: i32| {
            let cfg = Config {
                realistic: true,
                kv_events_zmq_base_port: Some(19_000),
                kv_events_wire: Wire::Sglang,
                grpc_count,
                zmq_count,
                ..Config::default()
            };
            let kv = cfg.kv_zmq_for(index, rank).expect("a publisher");
            let mut publisher =
                Publisher::new(kv.topic.into_bytes(), kv.buffer_steps, kv.dp_rank, kv.wire);
            let payload = publisher
                .publish(&sample_batch())
                .expect("a sequence")
                .into_vec()
                .pop()
                .expect("the payload frame");
            let mut bytes: &[u8] = payload.as_ref();
            let Value::Array(batch) = rmpv::decode::read_value(&mut bytes).expect("msgpack") else {
                panic!("batch is array-like");
            };
            batch[2].clone()
        };
        assert_eq!(slot(0, 2, 0, 0), Value::from(0), "rank 0 of two ZMQ ranks");
        assert_eq!(slot(0, 2, 1, 1), Value::from(1), "rank 1 of two ZMQ ranks");
        assert_eq!(
            slot(0, 1, 0, 3),
            Value::from(3),
            "a lone ZMQ rank past rank 0"
        );
        assert!(slot(0, 1, 0, 0).is_nil(), "a lone ZMQ rank 0 runs one rank");
        assert!(
            slot(1, 2, 0, 0).is_nil(),
            "a gRPC worker beside them runs one rank"
        );
    }

    #[test]
    fn the_relay_normalizes_the_sglang_payload_too() {
        let payload = encode_batch(&sample_batch(), None, Wire::Sglang, &[]);
        let wire: WireBatch = rmp_serde::from_slice(&payload).expect("the relay decodes it");
        assert_eq!(wire.dp_rank, None);
        let mut event_id = 0;
        let relayed = Normalizer::new().normalize_batch(wire, 3, &mut event_id);
        let Some(common::kv_cache_event::Data::Stored(stored)) = &relayed.events[0].data else {
            panic!("first event is the store");
        };
        assert_eq!(
            stored
                .blocks
                .iter()
                .map(|b| b.block_hash)
                .collect::<Vec<_>>(),
            [11, -2]
        );
        assert_eq!(stored.parent_block_hash, Some(10));
        let Some(common::kv_cache_event::Data::Removed(removed)) = &relayed.events[1].data else {
            panic!("second event is the remove");
        };
        assert_eq!(removed.block_hashes, [11]);
        assert!(matches!(
            relayed.events[2].data,
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
    }

    #[test]
    fn sglang_wire_encodes_cache_salt_and_relays_through_normalizer() {
        let mut batch = sample_batch();
        batch.events.truncate(1);
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut batch.events[0].data {
            s.parent_block_hash = None;
            s.cache_salt = Some("tenant-a".to_string());
        }
        let mut child = stored(&[20], Some(-2), &[&[9, 10, 11, 12]]);
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut child.data {
            s.cache_salt = Some("tenant-a".to_string());
        }
        batch.events.push(child);
        batch.events.push(removed(&[11]));

        let payload = encode_batch(&batch, None, Wire::Sglang, &[]);
        let Value::Array(root) =
            rmpv::decode::read_value(&mut payload.as_slice()).expect("msgpack")
        else {
            panic!("array");
        };
        let events = root[1].as_array().expect("events");
        assert_eq!(
            keys(&events[0]),
            [
                "type",
                "block_hashes",
                "parent_block_hash",
                "token_ids",
                "block_size",
                "lora_id",
                "cache_salt",
            ]
        );
        assert_eq!(field(&events[0], "cache_salt").as_str(), Some("tenant-a"));

        let wire: WireBatch = rmp_serde::from_slice(&payload).expect("relay decodes");
        let mut relay = Normalizer::new();
        let mut event_id = 0;
        let relayed = relay.normalize_batch(wire, 1, &mut event_id);
        assert_eq!(relay.counts().dropped, [0; 9]);
        for idx in [0, 1] {
            let Some(common::kv_cache_event::Data::Stored(s)) = &relayed.events[idx].data else {
                panic!("event {idx} is stored");
            };
            assert_eq!(s.cache_salt.as_deref(), Some("tenant-a"));
            assert_eq!(s.lora_name, None);
            assert!(s.blocks.iter().all(|b| b.extra_keys.is_empty()));
        }
        let Some(common::kv_cache_event::Data::Removed(r)) = &relayed.events[2].data else {
            panic!("third event is removal");
        };
        assert_eq!(r.block_hashes, [11]);

        let long_salt = "s".repeat(128);
        let non_ascii = "tenant-αβγ-🔑";
        let mm_salt = format!("mm:{}", "ab".repeat(32));
        for salt in [long_salt.as_str(), non_ascii, mm_salt.as_str()] {
            let mut b = sample_batch();
            b.events.truncate(1);
            if let Some(common::kv_cache_event::Data::Stored(s)) = &mut b.events[0].data {
                s.cache_salt = Some(salt.to_string());
            }
            let raw = encode_batch(&b, None, Wire::Sglang, &[]);
            let w: WireBatch = rmp_serde::from_slice(&raw).expect("decodes");
            let mut r = Normalizer::new();
            let mut eid = 0;
            let norm = r.normalize_batch(w, 1, &mut eid);
            let Some(common::kv_cache_event::Data::Stored(s)) = &norm.events[0].data else {
                panic!("stored");
            };
            assert_eq!(s.cache_salt.as_deref(), Some(salt));
        }

        let mut empty_salt = sample_batch();
        empty_salt.timestamp = 1_700_000_000.25;
        let plain = encode_batch(&empty_salt, None, Wire::Sglang, &[]);
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut empty_salt.events[0].data {
            s.cache_salt = Some(String::new());
        }
        assert_eq!(
            encode_batch(&empty_salt, None, Wire::Sglang, &[]),
            plain,
            "empty cache_salt writes byte-identical unsalted SGLang wire"
        );
    }

    #[test]
    fn sglang_replay_frames_carry_no_topic() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 10, None, Wire::Sglang);
        publisher.publish(&startup_cleared());
        publisher.publish(&sample_batch());
        let mut request = ZmqMessage::from(b"peer".to_vec());
        request.push_back(Vec::new().into());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        let mut generation = 0;
        let replies = publisher.replay(&request, &mut generation);
        assert_eq!(replies.len(), 3, "two batches and the end marker");
        assert_eq!(replies[0].len(), 4, "[peer, empty, seq, payload]");
        assert_eq!(
            replies[0].get(2).map(|f| f.as_ref()),
            Some(&0u64.to_be_bytes()[..])
        );
        let first: WireBatch =
            rmp_serde::from_slice(replies[0].get(3).expect("payload")).expect("decodes");
        assert_eq!(first.events.len(), 1, "the startup clear comes first");
        let end = replies.last().expect("end");
        assert_eq!(end.len(), 4, "[peer, empty, END, empty]");
        assert_eq!(end.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));
        assert!(end.get(3).is_some_and(|f| f.is_empty()));
    }

    #[tokio::test]
    async fn sglang_publisher_starts_with_all_blocks_cleared() {
        let engine = Engine::spawn(EngineParams::default());
        let bound = bind_ephemeral(true).await.expect("ephemeral bind");
        let replay_endpoint = bound
            .replay_endpoint()
            .expect("replay endpoint")
            .to_string();
        let cfg = KvZmqConfig {
            buffer_steps: 100,
            wire: Wire::Sglang,
            ..KvZmqConfig::default()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher ends with the engine when the test drops it"
        )]
        let _publisher = tokio::spawn(run_on(engine.clone(), cfg, bound));
        let mut dealer = DealerSocket::new();
        dealer
            .connect(&replay_endpoint)
            .await
            .expect("dealer connects");
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        // The publisher binds before the startup batch is buffered; ask until
        // the replay has it.
        let mut first = None;
        for _ in 0..50 {
            dealer.send(request.clone()).await.expect("replay request");
            let reply = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .expect("replay answers")
                .expect("reply");
            assert_eq!(reply.len(), 3, "[empty, seq, payload] on the SGLang wire");
            if reply.get(1).map(|f| f.as_ref()) == Some(&END_SEQ[..]) {
                tokio::time::sleep(Duration::from_millis(20)).await;
                continue;
            }
            first = Some(reply);
            break;
        }
        let first = first.expect("the startup batch is replayable");
        assert_eq!(
            first.get(1).map(|f| f.as_ref()),
            Some(&0u64.to_be_bytes()[..])
        );
        let batch: WireBatch =
            rmp_serde::from_slice(first.get(2).expect("payload")).expect("decodes");
        assert_eq!(batch.events.len(), 1);
        let mut event_id = 0;
        let relayed = Normalizer::new().normalize_batch(batch, 0, &mut event_id);
        assert!(matches!(
            relayed.events[0].data,
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
        let _ = timeout(Duration::from_secs(1), dealer.recv()).await;
    }

    #[tokio::test]
    async fn a_subscriber_gets_live_frames_and_can_replay_what_it_missed() {
        let engine = Engine::spawn(EngineParams::default());
        let bound = bind_ephemeral(true).await.expect("ephemeral bind");
        let endpoint = bound.endpoint().to_string();
        let replay_endpoint = bound
            .replay_endpoint()
            .expect("replay endpoint")
            .to_string();
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 100,
            ..KvZmqConfig::default()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher ends with the engine when the test drops it"
        )]
        let _publisher = tokio::spawn(run_on(engine.clone(), cfg, bound));

        let mut sub = SubSocket::new();
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&endpoint).await.expect("connect");

        let mut receivers = Vec::new();
        let mut first = None;
        for i in 0..200 {
            let (tx, rx) = mpsc::unbounded_channel::<GenEvent>();
            receivers.push(rx);
            engine.submit(NewRequest {
                request_id: format!("r{i}"),
                prompt_token_ids: (0..64).map(|t| t + i * 64).collect(),
                max_new: 1,
                choice: 0,
                events: tx,
            });
            if let Ok(Ok(message)) = timeout(Duration::from_millis(50), sub.recv()).await {
                first = Some(message);
                break;
            }
        }
        let first = first.expect("a live frame arrived");
        assert_eq!(first.len(), 3);
        assert_eq!(first.get(0).map(|t| t.as_ref()), Some(&b"kv"[..]));
        let live_seq = u64::from_be_bytes(
            first
                .get(1)
                .expect("seq")
                .as_ref()
                .try_into()
                .expect("8 bytes"),
        );
        let wire: WireBatch =
            rmp_serde::from_slice(first.get(2).expect("payload")).expect("decodes");
        assert!(!wire.events.is_empty());

        // Everything the subscriber missed is in the replay buffer, from 0.
        let mut dealer = DealerSocket::new();
        dealer
            .connect(&replay_endpoint)
            .await
            .expect("dealer connects");
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(request).await.expect("replay request");
        let mut replayed = Vec::new();
        loop {
            let reply = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .expect("replay answers")
                .expect("reply");
            assert_eq!(reply.len(), 4, "[empty, topic, seq, payload]");
            let seq = reply.get(2).expect("seq");
            if seq.as_ref() == END_SEQ {
                break;
            }
            replayed.push(u64::from_be_bytes(
                seq.as_ref().try_into().expect("8 bytes"),
            ));
            let _: WireBatch =
                rmp_serde::from_slice(reply.get(3).expect("payload")).expect("decodes");
        }
        assert_eq!(replayed[0], 0, "replay starts at the requested sequence");
        assert!(replayed.windows(2).all(|w| w[1] == w[0] + 1), "contiguous");
        assert!(
            replayed.contains(&live_seq),
            "the live frame is in the buffer too"
        );
        engine.restart_publisher().await.expect("applied");
        let mut restarted = None;
        for i in 200..400 {
            let (tx, rx) = mpsc::unbounded_channel::<GenEvent>();
            receivers.push(rx);
            engine.submit(NewRequest {
                request_id: format!("r{i}"),
                prompt_token_ids: (0..64).map(|t| t + i * 64).collect(),
                max_new: 1,
                choice: 0,
                events: tx,
            });
            if let Ok(Ok(message)) = timeout(Duration::from_millis(50), sub.recv()).await {
                let seq = u64::from_be_bytes(
                    message
                        .get(1)
                        .expect("seq")
                        .as_ref()
                        .try_into()
                        .expect("8 bytes"),
                );
                // Sequence 0 was consumed live (or missed) before the restart;
                // seeing it again means the publisher started over.
                if seq == 0 {
                    restarted = Some(seq);
                    break;
                }
            }
        }
        assert_eq!(restarted, Some(0), "the sequence restarted from 0");
        drop(receivers);
    }

    #[test]
    fn the_payload_is_the_bytes_rmpv_writes_for_its_value_tree() {
        let sample = sample_batch();
        let store = sample.events[0].clone();
        let mut repeated = sample_batch();
        repeated.events = vec![
            store.clone(),
            sample.events[1].clone(),
            store.clone(),
            store.clone(),
            store,
        ];
        let widths = [
            0,
            127,
            128,
            255,
            256,
            65_535,
            65_536,
            4_294_967_295,
            4_294_967_296,
            i64::MAX,
            -1,
            -32,
            -33,
            -128,
            -129,
            -32_768,
            -32_769,
            -2_147_483_648,
            -2_147_483_649,
            i64::MIN,
        ];
        let tokens: Vec<u32> = [0, 127, 128, 255, 256, 65_535, 65_536, u32::MAX]
            .into_iter()
            .cycle()
            .take(16)
            .collect();
        let mut groups = sample_batch();
        groups.events.clear();
        for (group, kind, window) in [
            (0, "full_attention".to_string(), None),
            (1, "sliding_window".to_string(), Some(8)),
            (2, "w".repeat(40), Some(1_024)),
            (3, "w".repeat(300), Some(70_000)),
            (65_536, "w".repeat(70_000), None),
        ] {
            let blocks = vec![tokens.as_slice(); widths.len()];
            let parent = (group > 0).then_some(i64::MIN);
            let mut event = stored(&widths, parent, &blocks);
            if let Some(common::kv_cache_event::Data::Stored(stored)) = &mut event.data {
                stored.group_idx = Some(group);
                stored.kv_cache_spec_kind = Some(kind);
                stored.kv_cache_spec_sliding_window = window;
            }
            groups.events.push(event);
            let mut gone = removed(&widths);
            if let Some(common::kv_cache_event::Data::Removed(removed)) = &mut gone.data {
                removed.group_idx = Some(group);
            }
            groups.events.push(gone);
        }
        groups.events.push(removed(&vec![-2; 70_000]));
        let mut salted = sample_batch();
        salted.events.clear();
        for (group, kind, window, parent, salt) in [
            (
                0,
                "full_attention".to_string(),
                None,
                None,
                Some("tenant-a".to_string()),
            ),
            (
                1,
                "sliding_window".to_string(),
                Some(8),
                None,
                Some("tenant-a".to_string()),
            ),
            (
                2,
                "full_attention".to_string(),
                None,
                None,
                Some("s".repeat(40)),
            ),
            (
                3,
                "sliding_window".to_string(),
                Some(1_024),
                None,
                Some("s".repeat(128)),
            ),
            (
                4,
                "full_attention".to_string(),
                None,
                Some(i64::MIN),
                Some("tenant-a".to_string()),
            ),
            (
                5,
                "full_attention".to_string(),
                None,
                None,
                Some(String::new()),
            ),
            (
                6,
                "sliding_window".to_string(),
                Some(8),
                None,
                Some(String::new()),
            ),
        ] {
            let blocks = vec![tokens.as_slice(); widths.len()];
            let mut event = stored(&widths, parent, &blocks);
            if let Some(common::kv_cache_event::Data::Stored(stored)) = &mut event.data {
                stored.group_idx = Some(group);
                stored.kv_cache_spec_kind = Some(kind);
                stored.kv_cache_spec_sliding_window = window;
                if parent.is_none() {
                    if let Some(text) = &salt {
                        stored.blocks[0].extra_keys = vec![common::KvBlockExtraKey {
                            key: Some(common::kv_block_extra_key::Key::Text(text.clone())),
                        }];
                    }
                }
                stored.cache_salt = salt;
            }
            salted.events.push(event);
        }
        let mut empty_blocks = stored(&[], None, &[]);
        if let Some(common::kv_cache_event::Data::Stored(s)) = &mut empty_blocks.data {
            s.cache_salt = Some("tenant-a".to_string());
        }
        salted.events.push(empty_blocks);
        let long_span: Vec<u32> = (0..70_000).collect();
        let shapes = [
            (sample, vec![]),
            (startup_cleared(), vec![]),
            (repeated.clone(), vec![(2, vec![200, 201]), (4, vec![400])]),
            (repeated, vec![(4, vec![400]), (2, vec![200, 201])]),
            (groups.clone(), vec![]),
            (groups, vec![(0, (100..124).collect()), (2, long_span)]),
            (salted.clone(), vec![]),
            (salted, vec![(0, (100..124).collect())]),
        ];
        for (mut batch, spans) in shapes {
            if batch.timestamp <= 0.0 {
                batch.timestamp = 1_764_806_400.25;
            }
            for wire in [Wire::Vllm, Wire::Sglang] {
                for rank in [None, Some(0), Some(3), Some(300), Some(-1)] {
                    assert_eq!(
                        encode_batch(&batch, rank, wire, &spans),
                        value_form::encode(&batch, rank, wire, &spans),
                        "{wire:?} rank {rank:?} spans {}",
                        spans.len()
                    );
                }
            }
        }
    }

    mod value_form {
        use super::*;

        pub(super) fn encode(
            batch: &common::KvEventBatch,
            dp_rank: Option<i32>,
            wire: Wire,
            spans: &[(usize, Vec<u32>)],
        ) -> Vec<u8> {
            let mut events: Vec<Value> = Vec::new();
            let ordered = spans.is_sorted_by_key(|(at, _)| *at);
            let mut cursor = spans.iter().peekable();
            for (index, event) in batch.events.iter().enumerate() {
                match (&event.data, wire) {
                    (Some(common::kv_cache_event::Data::Stored(stored)), Wire::Vllm) => {
                        let span = if ordered {
                            loop {
                                match cursor.peek().map(|(at, _)| at.cmp(&index)) {
                                    Some(Ordering::Less) => {
                                        cursor.next();
                                    }
                                    Some(Ordering::Equal) => break cursor.next(),
                                    _ => break None,
                                }
                            }
                        } else {
                            spans.iter().find(|(at, _)| *at == index)
                        };
                        events.push(stored_map(stored, span.map(|(_, span)| span.as_slice())));
                    }
                    (Some(common::kv_cache_event::Data::Stored(stored)), Wire::Sglang) => {
                        events.push(sglang_stored_map(stored));
                    }
                    (Some(common::kv_cache_event::Data::Removed(removed)), Wire::Vllm) => {
                        events.push(removed_map(removed));
                    }
                    (Some(common::kv_cache_event::Data::Removed(removed)), Wire::Sglang) => {
                        events.extend(removed.block_hashes.iter().map(|h| sglang_removed_map(*h)));
                    }
                    (Some(common::kv_cache_event::Data::Cleared(_)), _) => {
                        events.push(cleared_map());
                    }
                    (None, _) => {}
                }
            }
            let rank = match (wire, dp_rank) {
                (Wire::Vllm, rank) => Value::from(rank.unwrap_or(0)),
                (Wire::Sglang, Some(rank)) => Value::from(rank),
                (Wire::Sglang, None) => Value::Nil,
            };
            let ts = if batch.timestamp > 0.0 {
                batch.timestamp
            } else {
                unix_seconds()
            };
            let value = Value::Array(vec![Value::F64(ts), Value::Array(events), rank]);
            let mut buf = Vec::new();
            let _ = rmpv::encode::write_value(&mut buf, &value);
            buf
        }

        fn key(name: &str) -> Value {
            Value::String(name.into())
        }

        fn hash_value(hash: i64) -> Value {
            Value::from(hash as u64)
        }

        fn stored_map(stored: &common::KvBlocksStored, span: Option<&[u32]>) -> Value {
            let block_size = stored
                .blocks
                .first()
                .map(|b| i64::from(b.block_size))
                .unwrap_or(0);
            let token_ids: Vec<Value> = match span {
                Some(span) => span.iter().map(|t| Value::from(*t)).collect(),
                None => stored
                    .blocks
                    .iter()
                    .flat_map(|b| b.token_ids.iter().map(|t| Value::from(*t)))
                    .collect(),
            };
            let mut entries = vec![
                (key("type"), Value::String("BlockStored".into())),
                (
                    key("block_hashes"),
                    Value::Array(
                        stored
                            .blocks
                            .iter()
                            .map(|b| hash_value(b.block_hash))
                            .collect(),
                    ),
                ),
                (
                    key("parent_block_hash"),
                    stored
                        .parent_block_hash
                        .map(hash_value)
                        .unwrap_or(Value::Nil),
                ),
                (key("token_ids"), Value::Array(token_ids)),
                (key("block_size"), Value::from(block_size)),
                (key("lora_id"), Value::Nil),
                (key("medium"), Value::String("GPU".into())),
                (key("lora_name"), Value::Nil),
            ];
            let per_block: Vec<Vec<&str>> = stored
                .blocks
                .iter()
                .map(|block| {
                    block_keys(block)
                        .map(|key| match key {
                            ExtraKey::Text(text) => text.as_str(),
                            other => panic!("the reference writes text keys alone: {other:?}"),
                        })
                        .collect()
                })
                .collect();
            if per_block.iter().any(|keys| !keys.is_empty()) {
                entries.push((
                    key("extra_keys"),
                    Value::Array(
                        per_block
                            .into_iter()
                            .map(|keys| {
                                if keys.is_empty() {
                                    Value::Nil
                                } else {
                                    Value::Array(
                                        keys.into_iter()
                                            .map(|text| Value::String(text.into()))
                                            .collect(),
                                    )
                                }
                            })
                            .collect(),
                    ),
                ));
            }
            entries.extend([
                (key("group_idx"), Value::from(stored.group_idx.unwrap_or(0))),
                (
                    key("kv_cache_spec_kind"),
                    Value::String(
                        stored
                            .kv_cache_spec_kind
                            .clone()
                            .unwrap_or_else(|| "full_attention".to_string())
                            .into(),
                    ),
                ),
            ]);
            if let Some(window) = stored.kv_cache_spec_sliding_window {
                entries.push((key("kv_cache_spec_sliding_window"), Value::from(window)));
            }
            Value::Map(entries)
        }

        fn removed_map(removed: &common::KvBlocksRemoved) -> Value {
            Value::Map(vec![
                (key("type"), Value::String("BlockRemoved".into())),
                (
                    key("block_hashes"),
                    Value::Array(
                        removed
                            .block_hashes
                            .iter()
                            .map(|h| hash_value(*h))
                            .collect(),
                    ),
                ),
                (key("medium"), Value::String("GPU".into())),
                (
                    key("group_idx"),
                    Value::from(removed.group_idx.unwrap_or(0)),
                ),
            ])
        }

        fn sglang_stored_map(stored: &common::KvBlocksStored) -> Value {
            let block_size = stored
                .blocks
                .first()
                .map(|b| i64::from(b.block_size))
                .unwrap_or(0);
            let token_ids: Vec<Value> = stored
                .blocks
                .iter()
                .flat_map(|b| b.token_ids.iter().map(|t| Value::from(*t)))
                .collect();
            let mut entries = vec![
                (key("type"), Value::String("BlockStored".into())),
                (
                    key("block_hashes"),
                    Value::Array(
                        stored
                            .blocks
                            .iter()
                            .map(|b| Value::from(b.block_hash))
                            .collect(),
                    ),
                ),
                (
                    key("parent_block_hash"),
                    stored
                        .parent_block_hash
                        .map(Value::from)
                        .unwrap_or(Value::Nil),
                ),
                (key("token_ids"), Value::Array(token_ids)),
                (key("block_size"), Value::from(block_size)),
                (key("lora_id"), Value::Nil),
            ];
            if let Some(salt) = stored.cache_salt.as_deref().filter(|s| !s.is_empty()) {
                entries.push((key("cache_salt"), Value::String(salt.into())));
            }
            Value::Map(entries)
        }

        fn sglang_removed_map(hash: i64) -> Value {
            Value::Map(vec![
                (key("type"), Value::String("BlockRemoved".into())),
                (key("block_hashes"), Value::Array(vec![Value::from(hash)])),
            ])
        }

        fn cleared_map() -> Value {
            Value::Map(vec![(
                key("type"),
                Value::String("AllBlocksCleared".into()),
            )])
        }
    }
}

#[cfg(test)]
mod endpoint_tests {
    use zeromq::{prelude::Socket, PubSocket};

    use super::tcp_endpoint;

    #[test]
    fn an_ipv6_host_is_bracketed() {
        assert_eq!(tcp_endpoint("::1", 5557), "tcp://[::1]:5557");
        assert_eq!(tcp_endpoint("fd00::1", 5558), "tcp://[fd00::1]:5558");
    }

    #[test]
    fn ipv4_hosts_names_and_the_wildcard_pass_through() {
        assert_eq!(tcp_endpoint("127.0.0.1", 5557), "tcp://127.0.0.1:5557");
        assert_eq!(tcp_endpoint("localhost", 5557), "tcp://localhost:5557");
        assert_eq!(tcp_endpoint("*", 5557), "tcp://*:5557");
    }

    #[tokio::test]
    async fn the_publisher_binds_an_ipv6_host() {
        if std::net::TcpListener::bind("[::1]:0").is_err() {
            return;
        }
        let mut publisher = PubSocket::new();
        let bound = publisher.bind(&tcp_endpoint("::1", 0)).await.unwrap();
        assert_eq!(
            bound.to_string().split("]:").next(),
            Some("tcp://[::1"),
            "{bound}"
        );
    }
}

#[cfg(test)]
mod fault_tests {
    use std::{
        sync::{
            atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
            Arc,
        },
        thread::JoinHandle,
        time::Duration,
    };

    use bytes::Bytes;
    use futures::StreamExt;
    use tokio::{
        sync::{mpsc, oneshot},
        time::timeout,
    };
    use zeromq::{
        prelude::{Socket, SocketRecv, SocketSend},
        DealerSocket, SubSocket, ZmqMessage,
    };

    use super::*;
    use crate::engine::{
        locked, Armed, Engine, EngineParams, FaultStatus, GenEvent, NewRequest, TimingModel,
    };

    fn sample_batch() -> common::KvEventBatch {
        common::KvEventBatch {
            sequence_number: 1,
            timestamp: 1.0,
            dp_rank: Some(0),
            events: vec![common::KvCacheEvent {
                event_id: 1,
                data: Some(common::kv_cache_event::Data::Stored(
                    common::KvBlocksStored {
                        blocks: vec![common::KvBlock {
                            block_hash: 42,
                            token_ids: vec![1, 2, 3, 4],
                            block_size: 4,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                )),
            }],
            ..Default::default()
        }
    }

    fn fast_engine() -> Engine {
        Engine::spawn(EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 1024,
            prefix_cache: true,
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        })
    }

    async fn run_request(engine: &Engine, id: &str, base_tok: u32) {
        let (tx, mut rx) = mpsc::unbounded_channel();
        engine.submit(NewRequest {
            request_id: id.to_string(),
            prompt_token_ids: (base_tok..base_tok + 64).collect(),
            max_new: 1,
            choice: 0,
            events: tx,
        });
        let (mut tokens, mut reason) = (0usize, None);
        timeout(Duration::from_secs(5), async {
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenEvent::Token { .. } => tokens += 1,
                    GenEvent::Done { finish_reason, .. } => {
                        reason = Some(finish_reason);
                        break;
                    }
                }
            }
        })
        .await
        .expect("request finishes");
        assert_eq!((tokens, reason), (1, Some("length")), "request {id}");
    }

    fn seq_of(message: &ZmqMessage, frame: usize) -> u64 {
        let seq = message.get(frame).expect("seq");
        u64::from_be_bytes(seq.as_ref().try_into().expect("8 bytes"))
    }

    fn sent(messages: &[ZmqMessage]) -> Vec<u64> {
        messages.iter().map(|m| seq_of(m, 1)).collect()
    }

    fn replay_request(start: u64) -> ZmqMessage {
        let mut request = ZmqMessage::from(b"peer".to_vec());
        request.push_back(Vec::new().into());
        request.push_back(start.to_be_bytes().to_vec().into());
        request
    }

    fn sync_restart(publisher: &mut Publisher, generation: &mut u64, start_seq: u64) {
        let next = *generation + 1;
        locked(&publisher.ctrl).generation = (next, start_seq);
        publisher.sync(false, generation);
        assert_eq!(*generation, next);
    }

    fn replies(publisher: &mut Publisher, start: u64, page_cap: Option<usize>) -> Vec<ZmqMessage> {
        let mut generation = {
            let mut c = locked(&publisher.ctrl);
            c.cap = page_cap;
            c.generation.0
        };
        publisher.replay(&replay_request(start), &mut generation)
    }

    fn replayed(
        publisher: &mut Publisher,
        start: u64,
        page_cap: Option<usize>,
    ) -> (Vec<u64>, bool) {
        let replies = replies(publisher, start, page_cap);
        let seq_frame = if publisher.wire == Wire::Vllm { 3 } else { 2 };
        let mut seqs = Vec::new();
        let mut has_end = false;
        for reply in replies {
            let raw = reply.get(seq_frame).expect("seq");
            if raw.as_ref() == END_SEQ {
                has_end = true;
            } else {
                seqs.push(u64::from_be_bytes(
                    raw.as_ref().try_into().expect("8 bytes"),
                ));
            }
        }
        (seqs, has_end)
    }

    fn published_item(
        at: f64,
        place: Place,
        dropped: bool,
        unreplayable: bool,
        generation: u64,
    ) -> Published {
        Published {
            batch: Arc::new(common::KvEventBatch {
                sequence_number: at as u64,
                timestamp: at,
                ..sample_batch()
            }),
            spans: Vec::new(),
            dropped,
            unreplayable,
            generation,
            place,
        }
    }

    fn numbered(engine_seq: u64, place: Place) -> Published {
        let mut item = published_item(1.0, place, false, false, 0);
        Arc::make_mut(&mut item.batch).sequence_number = engine_seq;
        item
    }

    async fn dealer_replay(dealer: &mut DealerSocket, start: u64) -> Vec<u64> {
        let batches = dealer_batches(dealer, start, 4).await;
        batches.into_iter().map(|(seq, _)| seq).collect()
    }

    async fn dealer_batches(
        dealer: &mut DealerSocket,
        start: u64,
        reply_frames: usize,
    ) -> Vec<(u64, Bytes)> {
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(start.to_be_bytes().to_vec().into());
        dealer.send(req).await.expect("send replay req");
        let mut batches = Vec::new();
        loop {
            let reply = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .expect("replay reply")
                .expect("reply ok");
            assert_eq!(reply.len(), reply_frames);
            let raw = reply.get(reply_frames - 2).expect("seq");
            if raw.as_ref() == END_SEQ {
                break;
            }
            let payload = reply.get(reply_frames - 1).expect("payload").clone();
            batches.push((seq_of(&reply, reply_frames - 2), payload));
        }
        batches
    }

    fn is_clear(payload: &Bytes) -> bool {
        let name = b"AllBlocksCleared";
        payload.windows(name.len()).any(|bytes| bytes == name)
    }

    async fn wait_sub_ready(
        engine: &Engine,
        sub: &mut SubSocket,
        dealer: &mut DealerSocket,
    ) -> u64 {
        let mut submitted = 0u64;
        for i in 0..200u32 {
            run_request(engine, &format!("warm-{i}"), i * 64).await;
            submitted += 1;
            if let Ok(Ok(msg)) = timeout(Duration::from_millis(50), sub.recv()).await {
                let mut last_seen = seq_of(&msg, 1);
                let target = submitted - 1;
                timeout(Duration::from_secs(5), async {
                    while dealer_replay(dealer, 0).await.last() < Some(&target) {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("warmup buffered");
                while last_seen < target {
                    let extra = timeout(Duration::from_secs(2), sub.recv())
                        .await
                        .expect("drain sub")
                        .expect("sub ok");
                    last_seen = seq_of(&extra, 1);
                }
                return last_seen;
            }
        }
        panic!("SUB socket did not receive warmup frame");
    }

    #[test]
    fn replay_answers_from_the_start_sequence_and_ends_with_the_marker() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 3, None, Wire::Vllm);
        for _ in 0..5 {
            let message = publisher.publish(&sample_batch()).expect("a sequence");
            assert_eq!(message.len(), 3);
            assert_eq!(message.get(0).map(|t| t.as_ref()), Some(&b"kv"[..]));
        }
        assert_eq!(publisher.next_seq(), 5);

        let kept = replies(&mut publisher, 1, None);
        // The buffer keeps the last three (2, 3, 4); 1 is gone.
        let seqs: Vec<u64> = kept[..kept.len() - 1]
            .iter()
            .map(|m| {
                assert_eq!(m.len(), 5, "[peer, empty, topic, seq, payload]");
                assert_eq!(m.get(2).map(|t| t.as_ref()), Some(&b"kv"[..]));
                seq_of(m, 3)
            })
            .collect();
        assert_eq!(seqs, [2, 3, 4]);
        let end = kept.last().expect("end marker");
        assert_eq!(end.len(), 5, "[peer, empty, empty, END, empty]");
        assert_eq!(end.get(0).map(|t| t.as_ref()), Some(&b"peer"[..]));
        assert!(end.get(2).is_some_and(|f| f.is_empty()));
        assert_eq!(end.get(3).map(|t| t.as_ref()), Some(&END_SEQ[..]));
        assert!(end.get(4).is_some_and(|f| f.is_empty()));

        assert_eq!(
            replies(&mut publisher, 99, None).len(),
            1,
            "only the end marker"
        );

        let mut gen = 0;
        sync_restart(&mut publisher, &mut gen, 0);
        assert_eq!(publisher.next_seq(), 0);
        assert_eq!(
            replies(&mut publisher, 1, None).len(),
            1,
            "the buffer is gone after a restart"
        );
    }

    #[test]
    fn a_replay_request_needs_a_routing_frame_and_an_eight_byte_start() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 4, None, Wire::Vllm);
        locked(&publisher.ctrl).replay.pending = 1;
        let mut gen = 0;

        let unrouted = ZmqMessage::from(7u64.to_be_bytes().to_vec());
        assert!(publisher.replay(&unrouted, &mut gen).is_empty());
        for len in [0, 4, 7, 9] {
            let mut bad = ZmqMessage::from(b"peer".to_vec());
            bad.push_back(vec![1; len].into());
            assert!(publisher.replay(&bad, &mut gen).is_empty(), "{len} bytes");
        }
        assert_eq!(
            locked(&publisher.ctrl).replay,
            Armed {
                pending: 1,
                taken: 0
            },
            "malformed requests must not consume armed replay drops"
        );
        // Valid request consumes the armed drop silently, next one gets the end marker.
        assert!(publisher.replay(&replay_request(7), &mut gen).is_empty());
        assert_eq!(
            locked(&publisher.ctrl).replay,
            Armed {
                pending: 0,
                taken: 1
            }
        );
        assert_eq!(publisher.replay(&replay_request(7), &mut gen).len(), 1);
    }

    #[test]
    fn replay_answers_the_kept_batches_in_order_from_any_start() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 4, None, Wire::Vllm);
        let seq_of_bytes =
            |frame: &Bytes| u64::from_be_bytes(frame.as_ref().try_into().expect("8 bytes"));
        let sent: Vec<(u64, Vec<u8>)> = (0..7u8)
            .map(|i| {
                let message = publisher.keep(vec![i; 3], false).expect("a sequence");
                let seq = seq_of_bytes(message.get(1).expect("seq"));
                (seq, message.get(2).expect("payload").to_vec())
            })
            .collect();
        let mut replayed = |start: u64| -> Vec<(u64, Vec<u8>)> {
            let replies = replies(&mut publisher, start, None);
            replies[..replies.len() - 1]
                .iter()
                .map(|m| {
                    let seq = seq_of_bytes(m.get(3).expect("seq"));
                    (seq, m.get(4).expect("payload").to_vec())
                })
                .collect()
        };
        assert_eq!(replayed(0), sent[3..]);
        assert_eq!(replayed(5), sent[5..]);
        assert!(
            replayed(7).is_empty(),
            "a caught-up peer reads the end marker alone"
        );
    }

    #[test]
    fn a_copy_repeats_its_sequence_and_a_swapped_pair_keeps_its_turns() {
        fn replayed_payloads(publisher: &mut Publisher) -> Vec<(u64, Vec<u8>)> {
            let replies = replies(publisher, 0, None);
            replies[..replies.len() - 1]
                .iter()
                .map(|m| (seq_of(m, 3), m.get(4).expect("payload").to_vec()))
                .collect()
        }
        fn kept(times: &[f64]) -> Vec<(u64, Vec<u8>)> {
            times
                .iter()
                .zip(0..)
                .map(|(at, seq)| {
                    let batch = common::KvEventBatch {
                        timestamp: *at,
                        ..sample_batch()
                    };
                    (seq, encode_batch(&batch, None, Wire::Vllm, &[]))
                })
                .collect()
        }

        let mut publisher = Publisher::new(b"kv".to_vec(), 8, None, Wire::Vllm);
        let once = publisher.released(&published_item(1.0, Place::InTurn, false, false, 0));
        let again = publisher.released(&published_item(1.0, Place::Again, false, false, 0));
        assert_eq!((sent(&once), sent(&again)), (vec![0], vec![0]));
        assert_eq!(replayed_payloads(&mut publisher), kept(&[1.0]));

        let ahead = publisher.released(&published_item(3.0, Place::Ahead, false, false, 0));
        assert!(ahead.is_empty());
        assert_eq!(replayed_payloads(&mut publisher), kept(&[1.0]));
        let pair = publisher.released(&published_item(2.0, Place::Behind, false, false, 0));
        assert_eq!(sent(&pair), [2, 1]);
        assert_eq!(replayed_payloads(&mut publisher), kept(&[1.0, 2.0, 3.0]));

        assert!(publisher
            .released(&published_item(5.0, Place::Ahead, true, false, 0))
            .is_empty());
        let first_alone = publisher.released(&published_item(4.0, Place::Behind, false, false, 0));
        assert_eq!(sent(&first_alone), [3]);
        assert!(publisher
            .released(&published_item(6.0, Place::Ahead, false, false, 0))
            .is_empty());
        let in_turn = publisher.released(&published_item(7.0, Place::InTurn, false, false, 0));
        assert_eq!(sent(&in_turn), [5, 6]);
        assert_eq!(publisher.next_seq(), 7);
        assert_eq!(
            replayed_payloads(&mut publisher),
            kept(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        );
    }

    #[test]
    fn stray_ahead_followed_by_unpaired_behind_flushes_in_order() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 8, None, Wire::Vllm);
        let p2 = encode_batch(
            &common::KvEventBatch {
                sequence_number: 2,
                timestamp: 2.0,
                ..sample_batch()
            },
            None,
            Wire::Vllm,
            &[],
        );
        let p3 = encode_batch(
            &common::KvEventBatch {
                sequence_number: 3,
                timestamp: 3.0,
                ..sample_batch()
            },
            None,
            Wire::Vllm,
            &[],
        );
        assert!(publisher
            .released(&published_item(2.0, Place::Ahead, false, false, 0))
            .is_empty());
        let flushed = publisher.released(&published_item(3.0, Place::Behind, false, false, 0));
        assert_eq!(sent(&flushed), [0, 1]);
        assert_eq!(flushed[0].get(2).expect("p2").as_ref(), p2.as_slice());
        assert_eq!(flushed[1].get(2).expect("p3").as_ref(), p3.as_slice());
        let kept = replies(&mut publisher, 0, None);
        let replayed: Vec<(u64, Vec<u8>)> = kept[..kept.len() - 1]
            .iter()
            .map(|m| (seq_of(m, 3), m.get(4).expect("payload").to_vec()))
            .collect();
        assert_eq!(replayed, vec![(0, p2), (1, p3)]);
    }

    #[tokio::test]
    #[should_panic(expected = "request stopped-req")]
    async fn run_request_panics_when_engine_channel_closes() {
        let engine = fast_engine();
        engine.stop_for_test();
        timeout(Duration::from_secs(2), async {
            while engine.is_live() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("engine stops");
        run_request(&engine, "stopped-req", 1_000).await;
    }

    #[tokio::test]
    #[should_panic(expected = "request aborted-req")]
    async fn run_request_panics_when_request_is_aborted() {
        let engine = fast_engine();
        engine.pause();
        let req = run_request(&engine, "aborted-req", 1_000);
        tokio::pin!(req);
        tokio::select! {
            () = &mut req => unreachable!("paused request cannot finish before abort"),
            () = async {
                while engine.in_flight() == 0 {
                    tokio::task::yield_now().await;
                }
                engine.abort("aborted-req".to_string());
                engine.resume();
                std::future::pending::<()>().await;
            } => {}
        }
    }

    #[test]
    fn a_copy_whose_original_never_came_is_numbered_as_the_original() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
        let mut gen = 0;
        publisher.released(&numbered(1, Place::InTurn));
        sync_restart(&mut publisher, &mut gen, 50);
        let orphan = publisher.released(&numbered(1, Place::Again));
        assert_eq!(sent(&orphan), [50]);
        assert_eq!(replayed(&mut publisher, 0, None), (vec![50], true));

        assert_eq!(sent(&publisher.released(&numbered(2, Place::InTurn))), [51]);
        assert_eq!(sent(&publisher.released(&numbered(2, Place::Again))), [51]);
        let same_generation = publisher.released(&numbered(4, Place::Again));
        assert_eq!(sent(&same_generation), [52]);

        assert!(publisher.released(&numbered(6, Place::Ahead)).is_empty());
        let behind_a_stray = publisher.released(&numbered(7, Place::Again));
        assert_eq!(sent(&behind_a_stray), [53, 54]);
        assert_eq!(
            replayed(&mut publisher, 0, None),
            (vec![50, 51, 52, 53, 54], true)
        );
    }

    #[test]
    fn a_spent_sequence_never_reaches_the_end_marker() {
        let last = u64::MAX - 1;
        let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
        let mut gen = 0;
        sync_restart(&mut publisher, &mut gen, last);
        assert_eq!(
            sent(&publisher.released(&numbered(1, Place::InTurn))),
            [last]
        );
        assert_eq!(
            sent(&publisher.released(&numbered(1, Place::Again))),
            [last]
        );
        for place in [Place::InTurn, Place::Again, Place::Ahead, Place::Behind] {
            let spent = publisher.released(&numbered(2, place));
            assert!(spent.is_empty(), "{place:?}");
        }
        assert!(publisher.publish(&sample_batch()).is_none());
        assert_eq!(publisher.next_seq(), u64::MAX);
        assert_eq!(replayed(&mut publisher, 0, None), (vec![last], true));

        sync_restart(&mut publisher, &mut gen, 3);
        assert_eq!(sent(&publisher.released(&numbered(1, Place::InTurn))), [3]);
    }

    #[test]
    fn unreplayable_drop_advances_seq_without_buffering_and_handles_swap_ahead() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
        let m0 = publisher.released(&published_item(1.0, Place::InTurn, false, false, 0));
        assert_eq!(sent(&m0), [0]);

        let m1 = publisher.released(&published_item(2.0, Place::InTurn, true, true, 0));
        assert!(m1.is_empty());
        assert_eq!(publisher.next_seq(), 2);

        let m2 = publisher.released(&published_item(3.0, Place::InTurn, true, false, 0));
        assert!(m2.is_empty());
        assert_eq!(publisher.next_seq(), 3);

        assert!(publisher
            .released(&published_item(5.0, Place::Ahead, true, true, 0))
            .is_empty());
        let pair = publisher.released(&published_item(4.0, Place::Behind, false, false, 0));
        assert_eq!(sent(&pair), [3]);

        assert!(publisher
            .released(&published_item(7.0, Place::Ahead, false, false, 0))
            .is_empty());
        let behind_unrep = publisher.released(&published_item(6.0, Place::Behind, true, true, 0));
        assert_eq!(sent(&behind_unrep), [6]);

        assert!(publisher
            .released(&published_item(8.0, Place::Ahead, true, true, 0))
            .is_empty());
        let after_stray = publisher.released(&published_item(9.0, Place::InTurn, false, false, 0));
        assert_eq!(sent(&after_stray), [8]);

        assert_eq!(publisher.next_seq(), 9);
        assert_eq!(
            replayed(&mut publisher, 0, None),
            (vec![0, 2, 3, 6, 8], true)
        );
    }

    #[test]
    fn replay_page_cap_omits_end_marker_only_when_more_batches_remain() {
        for wire in [Wire::Vllm, Wire::Sglang] {
            let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, wire);
            for _ in 0..5 {
                publisher.publish(&sample_batch());
            }
            assert_eq!(
                replayed(&mut publisher, 0, None),
                (vec![0, 1, 2, 3, 4], true)
            );
            assert_eq!(replayed(&mut publisher, 0, Some(2)), (vec![0, 1], false));
            assert_eq!(replayed(&mut publisher, 2, Some(2)), (vec![2, 3], false));
            assert_eq!(replayed(&mut publisher, 3, Some(2)), (vec![3, 4], true));
            assert_eq!(replayed(&mut publisher, 4, Some(2)), (vec![4], true));
            assert_eq!(replayed(&mut publisher, 5, Some(2)), (vec![], true));
            assert_eq!(
                replayed(&mut publisher, 0, Some(5)),
                (vec![0, 1, 2, 3, 4], true)
            );
            assert_eq!(
                replayed(&mut publisher, 0, Some(8)),
                (vec![0, 1, 2, 3, 4], true)
            );
        }
    }

    #[test]
    fn sync_sets_counter_clears_held_ahead_and_buffer_on_generation_bump() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
        let mut gen = 0;
        publisher.publish(&sample_batch());
        assert!(publisher
            .released(&published_item(2.0, Place::Ahead, false, false, 0))
            .is_empty());
        sync_restart(&mut publisher, &mut gen, 50);
        assert_eq!(publisher.next_seq(), 50);
        assert_eq!(replayed(&mut publisher, 0, None), (vec![], true));
        let next = publisher.released(&published_item(3.0, Place::InTurn, false, false, 1));
        assert_eq!(sent(&next), [50]);

        let kept = publisher.replay(&replay_request(0), &mut gen);
        assert_eq!(kept.len(), 2);
        assert_eq!(gen, 1);
        assert_eq!(publisher.next_seq(), 51);
        assert_eq!(replayed(&mut publisher, 0, None), (vec![50], true));

        assert!(publisher
            .released(&published_item(4.0, Place::Ahead, false, false, 1))
            .is_empty());
        locked(&publisher.ctrl).generation = (2, 70);
        let after = publisher.replay(&replay_request(0), &mut gen);
        assert_eq!(after.len(), 1);
        assert_eq!(gen, 2);
        assert_eq!(publisher.next_seq(), 70);
        let fresh = publisher.released(&published_item(5.0, Place::InTurn, false, false, 2));
        assert_eq!(sent(&fresh), [70]);
    }

    #[tokio::test]
    async fn engine_unreplayable_drop_and_precedence_over_replayable_drop() {
        let engine = fast_engine();
        let mut stream = engine.subscribe_kv(0);

        run_request(&engine, "r0", 1_000).await;
        let b1 = timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("b1")
            .expect("stream open")
            .expect("ok");
        assert_eq!(b1.sequence_number, 1);

        engine.fault_drop_unreplayable(2);
        engine.fault_drop(1);
        let armed = engine.fault_status();
        assert_eq!(armed.drop_unreplayable_pending, 2);
        assert_eq!(armed.drop_pending, 1);
        assert_eq!(armed.dropped_unreplayable_total, 0);

        run_request(&engine, "r1", 2_000).await;
        run_request(&engine, "r2", 3_000).await;
        run_request(&engine, "r3", 4_000).await;
        run_request(&engine, "r4", 5_000).await;

        let b5 = timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("b5")
            .expect("stream open")
            .expect("ok");
        assert_eq!(b5.sequence_number, 5);

        let after = engine.fault_status();
        assert_eq!(after.drop_unreplayable_pending, 0);
        assert_eq!(after.drop_pending, 0);
        assert_eq!(after.dropped_unreplayable_total, 2);
        assert_eq!(after.dropped_total, 3);

        let mut replay = engine.subscribe_kv(0);
        let mut seen = Vec::new();
        for _ in 0..3 {
            let batch = timeout(Duration::from_secs(2), replay.next())
                .await
                .expect("replayed batch")
                .expect("open")
                .expect("ok");
            seen.push(batch.sequence_number);
        }
        assert_eq!(seen, vec![1, 4, 5]);

        engine.restart_publisher().await.expect("applied");
        engine.fault_drop_unreplayable(1);
        run_request(&engine, "r5", 6_000).await;
        assert_eq!(engine.fault_status().dropped_unreplayable_total, 3);
        let mut between = engine.subscribe_kv(0);
        run_request(&engine, "r6", 7_000).await;
        let mut joined = Vec::new();
        for _ in 0..2 {
            let batch = timeout(Duration::from_secs(2), between.next())
                .await
                .expect("the restart notice, then the live batch")
                .expect("open")
                .expect("ok");
            joined.push((batch.sequence_number, batch.publisher_incarnation));
        }
        let incarnation = joined[1].1;
        assert_ne!(incarnation, b1.publisher_incarnation);
        assert_eq!(joined, [(0, incarnation), (2, incarnation)]);

        let mut resumed = engine.subscribe_kv(0);
        let post = timeout(Duration::from_secs(2), resumed.next())
            .await
            .expect("post restart batch")
            .expect("open")
            .expect("ok");
        assert_eq!(post.sequence_number, 2);
    }

    #[tokio::test]
    async fn dropped_total_is_the_sum_of_replayable_and_unreplayable_drops() {
        let engine = fast_engine();
        let (mut requests, mut replayable, mut unreplayable) = (0, 0, 0);
        for (drops, unreplayable_drops) in [(2, 0), (0, 3), (1, 2)] {
            engine.fault_drop(drops);
            engine.fault_drop_unreplayable(unreplayable_drops);
            for _ in 0..=drops + unreplayable_drops {
                run_request(&engine, &format!("drop-{requests}"), requests * 64).await;
                requests += 1;
            }
            replayable += u64::from(drops);
            unreplayable += u64::from(unreplayable_drops);
            let status = engine.fault_status();
            assert_eq!(status.dropped_unreplayable_total, unreplayable);
            assert_eq!(status.dropped_total, replayable + unreplayable);
        }
    }

    /// Reads the fault status on its own thread until it is stopped or, where the test panics, dropped.
    struct StatusReader {
        stop: Arc<AtomicBool>,
        /// The newest count read.
        seen: Arc<AtomicU64>,
        thread: Option<JoinHandle<Reads>>,
    }

    #[derive(Debug, Default, PartialEq)]
    struct Reads {
        increases: u64,
        /// Reads whose values do not belong to one moment.
        torn: u64,
    }

    impl StatusReader {
        /// `check` gives a status's count and whether its values belong to one moment.
        fn start(
            engine: Engine,
            check: impl Fn(&FaultStatus) -> (u64, bool) + Send + 'static,
        ) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let seen = Arc::new(AtomicU64::new(0));
            let (stopped, newest) = (Arc::clone(&stop), Arc::clone(&seen));
            let thread = std::thread::spawn(move || {
                let (mut read, mut last) = (Reads::default(), 0);
                while !stopped.load(Ordering::Relaxed) {
                    let (count, whole) = check(&engine.fault_status());
                    read.torn += u64::from(!whole);
                    read.increases += u64::from(count > last);
                    last = count;
                    newest.store(count, Ordering::Relaxed);
                }
                read
            });
            Self {
                stop,
                seen,
                thread: Some(thread),
            }
        }

        async fn until_seen(&self, count: u64) {
            timeout(Duration::from_secs(5), async {
                while self.seen.load(Ordering::Relaxed) < count {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{count} is read within 5 s"));
        }

        fn stop(&mut self) -> Option<std::thread::Result<Reads>> {
            self.stop.store(true, Ordering::Relaxed);
            self.thread.take().map(JoinHandle::join)
        }
    }

    impl Drop for StatusReader {
        fn drop(&mut self) {
            let _ = self.stop();
        }
    }

    #[tokio::test]
    async fn every_read_beside_the_engine_sees_drop_counters_that_add_up() {
        const DROPS: u32 = 2_000;
        let engine = fast_engine();
        engine.fault_drop_unreplayable(DROPS);
        let mut reader = StatusReader::start(engine.clone(), |status| {
            let all = status.dropped_total;
            let pending = u64::from(status.drop_unreplayable_pending);
            let adds_up = all + pending == u64::from(DROPS);
            (all, adds_up && all == status.dropped_unreplayable_total)
        });
        for i in 0..DROPS {
            run_request(&engine, &format!("drop-{i}"), i * 64).await;
            reader.until_seen(u64::from(i) + 1).await;
        }
        let read = reader.stop().expect("not yet stopped").expect("no panic");
        let every_drop = Reads {
            increases: u64::from(DROPS),
            torn: 0,
        };
        assert_eq!(read, every_drop);
    }

    #[tokio::test]
    async fn every_read_beside_restarts_sees_one_generation_a_restart() {
        const RESTARTS: u64 = 2_000;
        let engine = fast_engine();
        let mut reader = StatusReader::start(engine.clone(), |status| {
            (status.restarts, status.restarts == status.generation)
        });
        for restart in 1..=RESTARTS {
            engine.restart_publisher().await.expect("applied");
            reader.until_seen(restart).await;
        }
        let read = reader.stop().expect("not yet stopped").expect("no panic");
        let every_restart = Reads {
            increases: RESTARTS,
            torn: 0,
        };
        assert_eq!(read, every_restart);
    }

    /// Set by a thread that panics, for the one that waits on it.
    struct AbortOnPanic<'a>(&'a AtomicBool);

    impl Drop for AbortOnPanic<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.store(true, Ordering::Release);
            }
        }
    }

    #[tokio::test]
    async fn a_replay_request_reads_the_controls_of_one_moment() {
        const ROUNDS: usize = 10_000;
        let engine = fast_engine();
        let controls = engine.controls().clone();
        let written = AtomicUsize::new(0);
        let met = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let peer_lives = || assert!(!aborted.load(Ordering::Acquire), "the peer panicked");
        let torn = std::thread::scope(|scope| {
            scope.spawn(|| {
                let _abort = AbortOnPanic(&aborted);
                for round in 1..=ROUNDS {
                    locked(&controls).generation = (round as u64, 0);
                    engine.fault_replay_drop(1);
                    engine.fault_replay_page_cap(Some(round));
                    written.store(round, Ordering::Release);
                    while met.load(Ordering::Acquire) < round {
                        peer_lives();
                        std::thread::yield_now();
                    }
                }
            });
            let _abort = AbortOnPanic(&aborted);
            // The cap is set last: a request that reads it has the generation, and one before it took
            // the drop.
            let mut publisher = Publisher::new(b"kv".to_vec(), 4, None, Wire::Vllm);
            publisher.ctrl = Arc::clone(&controls);
            let mut synced = 0;
            let mut torn = 0;
            for round in 1..=ROUNDS {
                let (mut dropped, mut generation, mut tries) = (false, None, 0);
                // Once the round is written, one request takes the drop and the next reads the cap.
                while generation.is_none() && tries < 2 {
                    peer_lives();
                    tries += usize::from(written.load(Ordering::Acquire) == round);
                    match publisher.sync(true, &mut synced) {
                        None => dropped = true,
                        Some(Some(cap)) if cap == round => {
                            generation = Some(synced);
                        }
                        Some(_) => std::thread::yield_now(),
                    }
                }
                torn += usize::from(!dropped || generation != Some(round as u64));
                met.store(round, Ordering::Release);
            }
            torn
        });
        assert_eq!(torn, 0, "of {ROUNDS} rounds");
        assert_eq!(engine.fault_status().replay_dropped_total, ROUNDS as u64);
    }

    #[tokio::test]
    async fn engine_restart_publisher_at_and_idle_zmq_replay_sees_empty_buffer() {
        let engine = fast_engine();
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 32,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let pub_ep = bound.endpoint().to_string();
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
        let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

        let mut sub = SubSocket::new();
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&pub_ep).await.expect("connect sub");
        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect dealer");
        let _warm = wait_sub_ready(&engine, &mut sub, &mut dealer).await;

        let pre = dealer_replay(&mut dealer, 0).await;
        assert!(!pre.is_empty());

        engine.restart_publisher_at(50).await.expect("applied");
        let status = engine.fault_status();
        assert_eq!((status.generation, status.restarts), (1, 1));
        assert_eq!(dealer_replay(&mut dealer, 0).await, Vec::<u64>::new());

        let mut grpc_stream = engine.subscribe_kv(0);
        let notice = timeout(Duration::from_secs(2), grpc_stream.next())
            .await
            .expect("notice")
            .expect("open")
            .expect("ok");
        assert_eq!(notice.sequence_number, 0);

        run_request(&engine, "post-50", 90_000).await;
        let grpc_post = timeout(Duration::from_secs(5), grpc_stream.next())
            .await
            .expect("grpc post")
            .expect("open")
            .expect("ok");
        assert_eq!(grpc_post.sequence_number, 50);

        let msg = timeout(Duration::from_secs(5), sub.recv())
            .await
            .expect("zmq post")
            .expect("ok");
        assert_eq!(seq_of(&msg, 1), 50);
        assert_eq!(dealer_replay(&mut dealer, 0).await, vec![50]);

        engine.restart_publisher_at(100).await.expect("applied");
        assert_eq!(engine.fault_status().generation, 2);
        run_request(&engine, "post-100", 100_000).await;
        let msg2 = timeout(Duration::from_secs(5), sub.recv())
            .await
            .expect("zmq post 100")
            .expect("ok");
        assert_eq!(seq_of(&msg2, 1), 100);
        assert_eq!(dealer_replay(&mut dealer, 0).await, vec![100]);

        engine.restart_publisher().await.expect("applied");
        assert_eq!(engine.fault_status().generation, 3);
        assert_eq!(dealer_replay(&mut dealer, 0).await, Vec::<u64>::new());

        let last = u64::MAX - 1;
        engine.restart_publisher_at(last).await.expect("applied");
        for i in 0..3u32 {
            run_request(&engine, &format!("last-{i}"), 110_000 + i * 64).await;
        }
        let msg3 = timeout(Duration::from_secs(5), sub.recv())
            .await
            .expect("zmq post last")
            .expect("ok");
        assert_eq!(seq_of(&msg3, 1), last);
        assert_eq!(dealer_replay(&mut dealer, 0).await, vec![last]);

        engine.restart_publisher_at(7).await.expect("applied");
        run_request(&engine, "post-7", 120_000).await;
        let msg4 = timeout(Duration::from_secs(5), sub.recv())
            .await
            .expect("zmq post 7")
            .expect("ok");
        assert_eq!(seq_of(&msg4, 1), 7);
        assert_eq!(dealer_replay(&mut dealer, 0).await, vec![7]);

        let _ = stop_tx.send(());
        task.await.expect("join").expect("clean exit");
    }

    #[tokio::test]
    async fn kv_publisher_guard_clears_replay_on_idle_restart() {
        let engine = fast_engine();
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 16,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let guard = KvPublisherGuard::spawn(vec![(engine.clone(), (cfg, bound))]);

        run_request(&engine, "before-restart", 12_000).await;
        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect");
        let pre = timeout(Duration::from_secs(5), async {
            loop {
                let s = dealer_replay(&mut dealer, 0).await;
                if !s.is_empty() {
                    break s;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("batch buffered");
        assert_eq!(pre, vec![0]);

        engine.restart_publisher().await.expect("applied");
        assert_eq!(dealer_replay(&mut dealer, 0).await, Vec::<u64>::new());
        guard.stop().await;
    }

    #[tokio::test]
    async fn restart_publisher_at_before_kv_zmq_start_sets_initial_seq() {
        let engine = fast_engine();
        engine.restart_publisher_at(50).await.expect("applied");

        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 16,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
        let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

        run_request(&engine, "first", 10_000).await;
        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect");
        let seqs = timeout(Duration::from_secs(5), async {
            loop {
                let s = dealer_replay(&mut dealer, 0).await;
                if !s.is_empty() {
                    break s;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("batch buffered");
        assert_eq!(seqs, vec![50]);

        let _ = stop_tx.send(());
        task.await.expect("join").expect("clean exit");
    }

    #[tokio::test]
    async fn an_sglang_publisher_that_subscribes_after_a_restart_sends_no_clear() {
        for start_seq in [50, u64::MAX - 1] {
            let engine = fast_engine();
            let applied = engine.restart_publisher_at(start_seq).await;
            applied.expect("applied");
            let cfg = KvZmqConfig {
                topic: "kv".to_string(),
                buffer_steps: 16,
                wire: Wire::Sglang,
                ..KvZmqConfig::default()
            };
            let bound = bind_ephemeral(true).await.expect("bind");
            let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
            let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
                let _ = stop_rx.await;
            }));

            run_request(&engine, "first", 10_000).await;
            let mut dealer = DealerSocket::new();
            dealer.connect(&rep_ep).await.expect("connect");
            let replayed = timeout(Duration::from_secs(5), async {
                loop {
                    let replayed = dealer_batches(&mut dealer, 0, 3).await;
                    if replayed.iter().any(|(_, payload)| !is_clear(payload)) {
                        break replayed;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("the first batch is buffered");
            let kept: Vec<_> = replayed
                .iter()
                .map(|(seq, payload)| (*seq, is_clear(payload)))
                .collect();
            assert_eq!(kept, [(start_seq, false)], "the first batch and no clear");

            let _ = stop_tx.send(());
            task.await.expect("join").expect("clean exit");
        }
    }

    #[tokio::test]
    async fn an_sglang_publisher_clears_at_startup_but_not_after_a_restart_before_its_first_poll() {
        for (restart_at, first_batch, cleared_at) in [(Some(50), 50, vec![]), (None, 1, vec![0])] {
            let engine = fast_engine();
            let cfg = KvZmqConfig {
                topic: "kv".to_string(),
                buffer_steps: 256,
                wire: Wire::Sglang,
                ..KvZmqConfig::default()
            };
            let bound = bind_ephemeral(true).await.expect("bind");
            let pub_ep = bound.endpoint().to_string();
            let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
            let events = subscribe(&engine);
            if let Some(start_seq) = restart_at {
                let applied = engine.restart_publisher_at(start_seq).await;
                applied.expect("applied");
            }
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
            let task = tokio::spawn(run_sub(engine.clone(), events, (cfg, bound), async move {
                let _ = stop_rx.await;
            }));

            let mut sub = SubSocket::new();
            sub.subscribe("kv").await.expect("subscribe");
            sub.connect(&pub_ep).await.expect("connect sub");
            let mut dealer = DealerSocket::new();
            dealer.connect(&rep_ep).await.expect("connect dealer");
            let mut submitted = 0;
            let live = loop {
                assert!(submitted < 200, "no batch read live");
                let base_tok = submitted as u32 * 64;
                run_request(&engine, &format!("live-{submitted}"), base_tok).await;
                submitted += 1;
                if let Ok(message) = timeout(Duration::from_millis(50), sub.recv()).await {
                    break message.expect("sub ok");
                }
            };

            let batches = first_batch..first_batch + submitted;
            let replayed = timeout(Duration::from_secs(5), async {
                loop {
                    let replayed = dealer_batches(&mut dealer, 0, 3).await;
                    if replayed
                        .last()
                        .is_some_and(|(seq, _)| seq + 1 >= batches.end)
                    {
                        break replayed;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("batches buffered");
            let (cleared, stored): (Vec<_>, Vec<_>) =
                replayed.iter().partition(|(_, payload)| is_clear(payload));
            let seqs =
                |kept: Vec<&(u64, Bytes)>| kept.iter().map(|(seq, _)| *seq).collect::<Vec<_>>();
            assert_eq!(seqs(cleared), cleared_at, "restart at {restart_at:?}");
            assert_eq!(seqs(stored), batches.clone().collect::<Vec<_>>());
            assert!(batches.contains(&seq_of(&live, 1)), "live as replayed");

            let _ = stop_tx.send(());
            task.await.expect("join").expect("clean exit");
        }
    }

    #[tokio::test]
    async fn delayed_pre_restart_batch_is_discarded_by_zmq_publisher() {
        let engine = fast_engine();
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 16,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let pub_ep = bound.endpoint().to_string();
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
        let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

        let mut sub = SubSocket::new();
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&pub_ep).await.expect("connect");
        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect");
        let _warm = wait_sub_ready(&engine, &mut sub, &mut dealer).await;

        engine.fault_delay_ms(120);
        run_request(&engine, "stale-gen0", 50_000).await;
        engine.restart_publisher_at(50).await.expect("applied");
        engine.fault_delay_ms(0);
        run_request(&engine, "fresh-gen1", 60_000).await;

        let first_after = timeout(Duration::from_secs(5), sub.recv())
            .await
            .expect("fresh frame")
            .expect("ok");
        assert_eq!(seq_of(&first_after, 1), 50);

        assert_eq!(dealer_replay(&mut dealer, 0).await, vec![50]);

        let _ = stop_tx.send(());
        task.await.expect("join").expect("clean exit");
    }

    #[tokio::test]
    async fn live_zmq_replay_page_cap_and_replay_drop_controls() {
        let engine = fast_engine();
        assert_eq!(engine.fault_status().replay_page_cap, None);
        assert_eq!(engine.fault_status().replay_drop_pending, 0);
        assert_eq!(engine.fault_status().replay_dropped_total, 0);

        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 32,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
        let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

        for i in 0..5u32 {
            run_request(&engine, &format!("b{i}"), 70_000 + i * 64).await;
        }

        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect");
        timeout(Duration::from_secs(5), async {
            loop {
                if dealer_replay(&mut dealer, 0).await.len() == 5 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("5 batches buffered");

        engine.fault_replay_drop(2);
        assert_eq!(engine.fault_status().replay_drop_pending, 2);
        for _ in 0..2 {
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(0u64.to_be_bytes().to_vec().into());
            dealer.send(req).await.expect("send dropped req");
        }
        assert_eq!(
            dealer_replay(&mut dealer, 3).await,
            vec![3, 4],
            "the ROUTER, which answers in order, dropped both requests from 0"
        );
        let after_drop = engine.fault_status();
        assert_eq!(after_drop.replay_drop_pending, 0);
        assert_eq!(after_drop.replay_dropped_total, 2);

        engine.fault_replay_drop(1);
        let from_the_first = 0u64.to_be_bytes().to_vec();
        for start in [vec![1; 4], Vec::new(), vec![1; 9], from_the_first] {
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(start.into());
            dealer.send(req).await.expect("send req");
        }
        assert_eq!(
            dealer_replay(&mut dealer, 3).await,
            vec![3, 4],
            "the drop took the well-formed request from 0, not a malformed one"
        );
        let after_malformed = engine.fault_status();
        assert_eq!(after_malformed.replay_drop_pending, 0);
        assert_eq!(after_malformed.replay_dropped_total, 3);

        engine.fault_replay_page_cap(Some(2));
        assert_eq!(engine.fault_status().replay_page_cap, Some(2));
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req).await.expect("send page 1");
        let p1_a = timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("p1_a")
            .expect("ok");
        let p1_b = timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("p1_b")
            .expect("ok");
        assert_eq!((seq_of(&p1_a, 2), seq_of(&p1_b, 2)), (0, 1));
        assert_eq!(
            dealer_replay(&mut dealer, 3).await,
            vec![3, 4],
            "the capped page ended without a third batch or the marker"
        );

        engine.fault_replay_page_cap(None);
        assert_eq!(engine.fault_status().replay_page_cap, None);
        engine.fault_replay_page_cap(Some(1));
        engine.fault_replay_page_cap(Some(0));
        assert_eq!(engine.fault_status().replay_page_cap, None);
        assert_eq!(dealer_replay(&mut dealer, 0).await, vec![0, 1, 2, 3, 4]);

        let _ = stop_tx.send(());
        task.await.expect("join").expect("clean exit");
    }

    #[tokio::test]
    async fn drop_unregistered_engine_still_exits_kv_zmq_run_until() {
        let engine = fast_engine();
        let cfg = KvZmqConfig::default();
        let bound = bind_ephemeral(true).await.expect("bind");
        #[expect(clippy::disallowed_methods, reason = "test joins task on drop")]
        let task = tokio::spawn(run_until(
            engine.clone(),
            cfg,
            bound,
            std::future::pending(),
        ));
        drop(engine);
        timeout(Duration::from_secs(5), task)
            .await
            .expect("kv_zmq exits when engine drops")
            .expect("join ok")
            .expect("clean ok");
    }
}
