//! A ZMQ KV-event publisher fed by a simulated engine, on either engine's
//! wire, so the servicers' relays (Rust and Python) can be exercised end to
//! end without a GPU.
//!
//! Common to both (`ZmqEventPublisher` in vLLM's `distributed/kv_events.py`
//! and SGLang's `disaggregation/kv_events.py`):
//!
//! - one PUB socket per worker; one multipart message per pass:
//!   `[topic, sequence as u64 big-endian, msgpack payload]`, the sequence
//!   counting from 0 per publisher;
//! - the payload is the array-like `EventBatch` `[ts, events, rank]` with
//!   tagged-map events (`type`);
//! - optional replay on a ROUTER socket at the next port: a request's last
//!   frame is the start sequence (8 bytes big-endian); the reply is every
//!   buffered batch from it, then an END marker with the sequence slot set to
//!   eight 0xff bytes ((-1) signed); the last `buffer_steps` batches are kept.
//!
//! vLLM wire (`Wire::Vllm`): events in vLLM's field order with its
//! `omit_defaults`: a `BlockStored` carries `block_hashes`,
//! `parent_block_hash`, `token_ids`, `block_size`, `lora_id`, `medium`,
//! `lora_name` (required, nil when unset) and then `group_idx`,
//! `kv_cache_spec_kind` and, for a window group, `kv_cache_spec_sliding_window`
//! (a sparse group's store carries the step's whole token span while its
//! hashes name only the blocks the group retains, as the engine's
//! `cache_full_blocks` writes a masked group)
//! (a hybrid engine publishes one store per cache group, see
//! `crate::engine::KvCacheGroup`); a `BlockRemoved` carries `block_hashes`,
//! `medium`, `group_idx`; hashes are unsigned 64-bit integers; replay replies are
//! `[routing…, topic, seq, payload]` and `[routing…, b"", END, b""]`.
//!
//! SGLang wire (`Wire::Sglang`): hashes are signed 64-bit integers (SGLang
//! takes the first eight digest bytes signed); a `BlockStored` carries
//! `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, `lora_id`
//! and nothing else (no medium, group or spec fields), one per radix node
//! (here: per contiguous run of blocks a request completed); a `BlockRemoved`
//! carries one node's hashes (here: one per evicted block); the batch's third
//! slot (`attn_dp_rank`) names the rank of a ZMQ rank past rank 0 or of one
//! of several ZMQ ranks of the process, as SGLang names it under attention
//! DP, and is nil otherwise (a gRPC worker; a ZMQ rank 0 alone in its
//! process, also as rank 0 of a group split over processes, which the
//! process cannot tell from an engine of one rank); the publisher starts
//! with an `AllBlocksCleared` batch, as the scheduler does; replay replies
//! are `[routing…, seq, payload]` and `[routing…, END, b""]`.

use std::{cmp::Ordering, collections::VecDeque, time::Duration};

use futures::StreamExt;
use omq_tokio::{Message, Options, Socket, SocketType};
use smg_grpc_client::common_proto as common;
use tokio::task::JoinSet;

use crate::engine::{unix_seconds, Engine, Place, Published};

/// The engines' end-of-replay marker: `(-1).to_bytes(8, "big", signed=True)`.
const END_SEQ: [u8; 8] = [0xff; 8];

/// Which engine's publisher to imitate.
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
#[derive(Clone, Debug)]
pub(crate) struct KvZmqConfig {
    pub(crate) host: String,
    /// PUB port; the replay ROUTER, when enabled, binds `port + 1`.
    pub(crate) port: u16,
    pub(crate) replay: bool,
    pub(crate) topic: String,
    pub(crate) buffer_steps: usize,
    /// The rank a ZMQ rank advertises (its engine index) where its process
    /// shows an engine of several ranks (a rank past rank 0, or one of
    /// several ZMQ ranks of the process); `None` otherwise: a gRPC worker,
    /// and a ZMQ rank 0 alone in its process, also as rank 0 of a group split
    /// over processes, which the process cannot tell from an engine of one
    /// rank. The vLLM wire's `data_parallel_rank` slot carries it, 0 for
    /// `None`; the SGLang wire's `attn_dp_rank` slot carries it, nil for
    /// `None`.
    pub(crate) dp_rank: Option<i32>,
    pub(crate) wire: Wire,
}

/// The `tcp://` endpoint of `host:port` as ZMQ spells it: an IPv6 literal in
/// brackets (`tcp://[::1]:5557`), an IPv4 address, a name or `*` as they are.
fn tcp_endpoint(host: &str, port: u16) -> String {
    if host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("tcp://[{host}]:{port}")
    } else {
        format!("tcp://{host}:{port}")
    }
}

/// The replay ROUTER's options. A replay hands over every batch it retains,
/// so a send waits while the client's queue is full instead of dropping the
/// reply, and a send to a client that has gone fails.
fn replay_options() -> Options {
    Options::default().router_mandatory(true)
}

/// How many replays go out at once, and how long one may take. A request
/// past the limit is dropped unanswered before the batches it asks for are
/// copied; a replay past its deadline stops.
#[derive(Clone, Copy, Debug)]
struct ReplayLimits {
    replays: usize,
    deadline: Duration,
}

impl Default for ReplayLimits {
    fn default() -> Self {
        Self {
            replays: 8,
            deadline: Duration::from_secs(30),
        }
    }
}

/// Bind the sockets and publish the engine's events until its event channel
/// closes.
pub(crate) async fn serve(engine: Engine, cfg: KvZmqConfig) {
    let publisher = Socket::new(SocketType::Pub, Options::default());
    let endpoint = tcp_endpoint(&cfg.host, cfg.port);
    if let Err(e) = publisher.bind(&endpoint).await {
        tracing::error!("kv-events publisher failed to bind {endpoint}: {e}");
        return;
    }
    let mut replay = None;
    if cfg.replay {
        let router = Socket::new(SocketType::Router, replay_options());
        let replay_endpoint = tcp_endpoint(&cfg.host, cfg.port.saturating_add(1));
        if let Err(e) = router.bind(&replay_endpoint).await {
            tracing::error!("kv-events replay failed to bind {replay_endpoint}: {e}");
            return;
        }
        replay = Some(router);
    }
    tracing::info!(
        "kv-events publisher {} on {endpoint} ({:?} wire, replay {}, topic {:?})",
        engine.name(),
        cfg.wire,
        if cfg.replay { "on" } else { "off" },
        cfg.topic
    );
    run(engine, cfg, publisher, replay, ReplayLimits::default()).await;
}

/// Publish on already-bound sockets (tests bind port 0 and read it back).
async fn run(
    engine: Engine,
    cfg: KvZmqConfig,
    publisher: Socket,
    replay: Option<Socket>,
    limits: ReplayLimits,
) {
    let mut events = engine.subscribe_published();
    let mut state = Publisher::new(
        cfg.topic.into_bytes(),
        cfg.buffer_steps,
        cfg.dp_rank,
        cfg.wire,
    );
    let mut generation = engine.fault_status().generation;
    // Replays still going out end with the publisher.
    let mut replays = JoinSet::new();
    if cfg.wire == Wire::Sglang {
        // SGLang's scheduler clears its cache at startup and says so.
        let message = state.publish(&startup_cleared(), &[]);
        if let Err(e) = publisher.send(message).await {
            tracing::warn!("kv-events publish failed: {e}");
        }
    }
    loop {
        tokio::select! {
            item = events.next() => {
                let Some(item) = item else { break };
                if item.generation != generation {
                    // The engine's publisher restarted: so does this one.
                    generation = item.generation;
                    state.restart();
                }
                // A batch lost on the wire is not among them; replay still
                // has it.
                for message in state.released(&item) {
                    if let Err(e) = publisher.send(message).await {
                        tracing::warn!("kv-events publish failed: {e}");
                    }
                }
            }
            request = recv_replay(replay.as_ref()) => {
                let Ok(request) = request else { continue };
                let Some(router) = replay.as_ref() else { continue };
                // The replay holds the batches retained now and goes out on
                // a task of its own: a client that does not read holds up
                // its own replay, not live publication or other replays,
                // and only until the deadline. Past the limit a request is
                // dropped before its copy is made.
                while replays.try_join_next().is_some() {}
                if replays.len() >= limits.replays {
                    tracing::warn!(
                        "kv-events replay request dropped: {} replays are going out",
                        replays.len()
                    );
                    continue;
                }
                replays.spawn(send_replay(
                    router.clone(),
                    state.replay(&request),
                    limits.deadline,
                ));
            }
            Some(_) = replays.join_next(), if !replays.is_empty() => {}
        }
    }
}

/// Send one replay's replies in order, until a send fails or `deadline`
/// passes.
async fn send_replay(router: Socket, replies: Vec<Message>, deadline: Duration) {
    let sends = async {
        for reply in replies {
            router.send(reply).await?;
        }
        Ok::<(), omq_tokio::Error>(())
    };
    match tokio::time::timeout(deadline, sends).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::warn!("kv-events replay send failed: {e}"),
        Err(_elapsed) => tracing::warn!("kv-events replay stopped at its {deadline:?} deadline"),
    }
}

/// The next replay request, or never when replay is off.
async fn recv_replay(replay: Option<&Socket>) -> Result<Message, omq_tokio::Error> {
    match replay {
        Some(router) => router.recv().await,
        None => std::future::pending().await,
    }
}

/// The publisher's own state: sequence counter and replay buffer.
struct Publisher {
    topic: Vec<u8>,
    seq: u64,
    /// The second of a swapped pair, handed over first, and whether a drop
    /// hook lost it. It takes no sequence and no place in the buffer until
    /// the first follows, so no replay holds the second without the first.
    ahead: Option<(Vec<u8>, bool)>,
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
            ahead: None,
            buffer: VecDeque::new(),
            buffer_steps: buffer_steps.max(1),
            dp_rank,
            wire,
        }
    }

    /// The next sequence number to be published.
    #[cfg(test)]
    fn next_seq(&self) -> u64 {
        self.seq
    }

    /// Encode `batch`, assign it the next sequence, keep it for replay and
    /// return the PUB message.
    fn publish(&mut self, batch: &common::KvEventBatch, spans: &[(usize, Vec<u32>)]) -> Message {
        let payload = encode_batch(batch, self.dp_rank, self.wire, spans);
        self.keep(payload)
    }

    /// Give `payload` the next sequence and keep it for replay: its PUB
    /// message.
    fn keep(&mut self, payload: Vec<u8>) -> Message {
        let seq = self.seq;
        self.seq += 1;
        self.buffer.push_back((seq, payload.clone()));
        while self.buffer.len() > self.buffer_steps {
            self.buffer.pop_front();
        }
        frame(&self.topic, seq, payload)
    }

    /// [`Self::keep`], the message going to `live` unless a drop hook lost
    /// the batch.
    fn keep_into(&mut self, payload: Vec<u8>, lost: bool, live: &mut Vec<Message>) {
        let message = self.keep(payload);
        if !lost {
            live.push(message);
        }
    }

    /// The PUB messages to send for a batch as the engine released it, in
    /// the order they go out. This publisher numbers what it is handed, so a
    /// batch a sequence hook released out of its turn takes the sequence of
    /// its turn in the engine's order, and the wire shows the fault the hook
    /// names. A copy repeats the last sequence, and the buffer keeps one.
    /// The second of a swapped pair, handed over first, waits here: when the
    /// first follows, both are numbered and kept in the engine's order, and
    /// then the second goes out first. A batch a drop hook lost is numbered
    /// and kept, not sent.
    fn released(&mut self, item: &Published) -> Vec<Message> {
        let payload = encode_batch(&item.batch, self.dp_rank, self.wire, &item.spans);
        let mut live = Vec::with_capacity(2);
        match (item.place, self.ahead.take()) {
            (Place::Behind, Some((second, second_lost))) => {
                let first = self.keep(payload);
                self.keep_into(second, second_lost, &mut live);
                if !item.dropped {
                    live.push(first);
                }
            }
            (place, stray) => {
                // A second whose first never came goes out in its turn.
                if let Some((second, second_lost)) = stray {
                    self.keep_into(second, second_lost, &mut live);
                }
                match place {
                    Place::Ahead => self.ahead = Some((payload, item.dropped)),
                    Place::Again if self.seq > 0 => {
                        live.push(frame(&self.topic, self.seq - 1, payload));
                    }
                    _ => self.keep_into(payload, item.dropped, &mut live),
                }
            }
        }
        live
    }

    /// A publisher restart: the sequence starts over and the buffer is gone.
    fn restart(&mut self) {
        self.seq = 0;
        self.ahead = None;
        self.buffer.clear();
    }

    /// Replies to a replay request as vLLM frames them (see the module doc);
    /// a request without an 8-byte start sequence gets no reply.
    fn replay(&self, request: &Message) -> Vec<Message> {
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
        let first = self.buffer.partition_point(|(seq, _)| *seq < start);
        let mut replies = Vec::new();
        for (seq, payload) in self.buffer.range(first..) {
            let mut frames = routing.to_vec();
            if self.wire == Wire::Vllm {
                frames.push(self.topic.clone());
            }
            frames.push(seq.to_be_bytes().to_vec());
            frames.push(payload.clone());
            replies.push(Message::multipart(frames));
        }
        let mut end = routing.to_vec();
        if self.wire == Wire::Vllm {
            end.push(Vec::new());
        }
        end.push(END_SEQ.to_vec());
        end.push(Vec::new());
        replies.push(Message::multipart(end));
        replies
    }
}

/// A PUB message: `[topic, sequence (u64 big-endian), payload]`.
fn frame(topic: &[u8], seq: u64, payload: Vec<u8>) -> Message {
    Message::multipart([topic.to_vec(), seq.to_be_bytes().to_vec(), payload])
}

/// The batch SGLang's scheduler publishes first: a lone `AllBlocksCleared`.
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
    }
}

/// The engine's `EventBatch` for a proto batch: `[ts, events, rank]`, the
/// rank being `data_parallel_rank` on the vLLM wire (0 for `None`, an engine
/// of one rank) and `attn_dp_rank` on SGLang's (nil for `None`), written
/// straight into the payload as MessagePack.
pub fn encode_batch(
    batch: &common::KvEventBatch,
    dp_rank: Option<i32>,
    wire: Wire,
    spans: &[(usize, Vec<u32>)],
) -> Vec<u8> {
    // The array head carries the count of the events ahead of them: SGLang's
    // wire has one remove per block.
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
    // The batch's own creation time, as the engines' `ts`; a batch without one
    // (the startup clear) is stamped now.
    let ts = if batch.timestamp > 0.0 {
        batch.timestamp
    } else {
        unix_seconds()
    };
    let mut buf = Vec::new();
    msgpack::array_head(&mut buf, 3);
    msgpack::float(&mut buf, ts);
    msgpack::array_head(&mut buf, events);
    // The engine hands the spans over in the order of their stores: a cursor
    // then passes each span once; any other order keeps the search.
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
                // One remove per node; a node here is one evicted block.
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

/// MessagePack in the forms rmpv's `write_value` takes: the shortest head
/// for a length and the shortest form for an integer.
mod msgpack {
    pub(super) fn array_head(buf: &mut Vec<u8>, len: usize) {
        head(buf, len, [0x90, 0xdc, 0xdd]);
    }

    pub(super) fn map_head(buf: &mut Vec<u8>, len: usize) {
        head(buf, len, [0x80, 0xde, 0xdf]);
    }

    /// The fixed marker holds a length below 16; then 16 and 32 bits follow
    /// their own markers. Like rmpv, it takes the length as a u32 first.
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
            // A negative fixint is its own byte, 0xe0 to 0xff.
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

/// The blocks' own tokens in order.
fn write_tokens(buf: &mut Vec<u8>, blocks: &[common::KvBlock]) {
    msgpack::array_head(buf, blocks.iter().map(|b| b.token_ids.len()).sum());
    for token in blocks.iter().flat_map(|b| &b.token_ids) {
        msgpack::uint(buf, u64::from(*token));
    }
}

fn block_size(stored: &common::KvBlocksStored) -> i64 {
    stored.blocks.first().map_or(0, |b| i64::from(b.block_size))
}

/// A store as vLLM's `BlockStored`: the block_size of the first block and,
/// for a sparse cache-group store, `span`, the step's whole token range, as
/// the engine writes it under a block mask; otherwise `token_ids` is the
/// blocks' own tokens in order.
fn write_stored(buf: &mut Vec<u8>, stored: &common::KvBlocksStored, span: Option<&[u32]>) {
    // vLLM omits the window field unless the group has one.
    let window = stored.kv_cache_spec_sliding_window;
    msgpack::map_head(buf, if window.is_some() { 11 } else { 10 });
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
    msgpack::string(buf, "lora_id");
    msgpack::nil(buf);
    msgpack::string(buf, "medium");
    msgpack::string(buf, "GPU");
    msgpack::string(buf, "lora_name");
    msgpack::nil(buf);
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
    msgpack::string(buf, "medium");
    msgpack::string(buf, "GPU");
    msgpack::string(buf, "group_idx");
    msgpack::uint(buf, u64::from(removed.group_idx.unwrap_or(0)));
}

/// `BlockStored` as SGLang encodes it: signed hashes, no medium, group or
/// spec fields (SGLang omits its optional fields when unset).
fn write_sglang_stored(buf: &mut Vec<u8>, stored: &common::KvBlocksStored) {
    msgpack::map_head(buf, 6);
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
    msgpack::string(buf, "lora_id");
    msgpack::nil(buf);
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

    /// A relayed store as the hybrid-batch test reads it: the group and the (hash, token count) of every block.
    type RelayedStore = (Option<u32>, Vec<(i64, usize)>);
    use tokio::{sync::mpsc, time::timeout};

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

    /// A sparse group's store on the wire: the step's whole token span, the
    /// retained hashes only, as the engine writes a masked group.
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

    /// Each span goes to the store of its own event, past the events that
    /// carry none (a remove, the store of a full group), in any order.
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

    /// What the relay makes of a hybrid engine's batch: the main group's
    /// store and removal go through whole, every other group's event goes
    /// through on its own lane (a store with its hashes and no tokens), and
    /// nothing is stored twice under the shared hash on the main lane.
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
        // The relay's answer does not depend on the order within the batch:
        // the window groups' stores go first here.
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
        assert!(counts.dropped.is_empty(), "{:?}", counts.dropped);
    }

    #[test]
    fn replay_answers_from_the_start_sequence_and_ends_with_the_marker() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 3, None, Wire::Vllm);
        for _ in 0..5 {
            let message = publisher.publish(&sample_batch(), &[]);
            assert_eq!(message.len(), 3);
            assert_eq!(message.get(0), Some(&b"kv"[..]));
        }
        assert_eq!(publisher.next_seq(), 5);

        let request =
            Message::multipart([b"peer".to_vec(), Vec::new(), 1u64.to_be_bytes().to_vec()]);
        let replies = publisher.replay(&request);
        // The buffer keeps the last three (2, 3, 4); 1 is gone.
        let seqs: Vec<u64> = replies[..replies.len() - 1]
            .iter()
            .map(|m| {
                assert_eq!(m.len(), 5, "[peer, empty, topic, seq, payload]");
                assert_eq!(m.get(2), Some(&b"kv"[..]));
                let seq = m.get(3).expect("seq");
                u64::from_be_bytes(seq.try_into().expect("8 bytes"))
            })
            .collect();
        assert_eq!(seqs, [2, 3, 4]);
        let end = replies.last().expect("end marker");
        assert_eq!(end.len(), 5, "[peer, empty, empty, END, empty]");
        assert_eq!(end.get(0), Some(&b"peer"[..]));
        assert!(end.get(2).is_some_and(|f| f.is_empty()));
        assert_eq!(end.get(3), Some(&END_SEQ[..]));
        assert!(end.get(4).is_some_and(|f| f.is_empty()));

        let late = Message::multipart([b"peer".to_vec(), Vec::new(), 99u64.to_be_bytes().to_vec()]);
        assert_eq!(publisher.replay(&late).len(), 1, "only the end marker");

        let bad = Message::multipart([b"peer".to_vec(), vec![1, 2, 3, 4]]);
        assert!(
            publisher.replay(&bad).is_empty(),
            "a malformed request is ignored"
        );

        publisher.restart();
        assert_eq!(publisher.next_seq(), 0);
        assert_eq!(
            publisher.replay(&request).len(),
            1,
            "the buffer is gone after a restart"
        );
    }

    /// A replay answers the kept batches from the asked sequence in the order
    /// they were kept, each with the payload its PUB message carried: from a
    /// sequence the buffer no longer holds, from one inside it, and from the
    /// next one (a caught-up peer reads the end marker alone).
    #[test]
    fn replay_answers_the_kept_batches_in_order_from_any_start() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 4, None, Wire::Vllm);
        let seq_of = |frame: &[u8]| u64::from_be_bytes(frame.try_into().expect("8 bytes"));
        let sent: Vec<(u64, Vec<u8>)> = (0..7u8)
            .map(|i| {
                let message = publisher.keep(vec![i; 3]);
                let seq = seq_of(message.get(1).expect("seq"));
                (seq, message.get(2).expect("payload").to_vec())
            })
            .collect();
        let replayed = |start: u64| -> Vec<(u64, Vec<u8>)> {
            let request =
                Message::multipart([b"peer".to_vec(), Vec::new(), start.to_be_bytes().to_vec()]);
            let replies = publisher.replay(&request);
            replies[..replies.len() - 1]
                .iter()
                .map(|m| {
                    let seq = seq_of(m.get(3).expect("seq"));
                    (seq, m.get(4).expect("payload").to_vec())
                })
                .collect()
        };
        // The buffer keeps the last four batches, 3 to 6.
        assert_eq!(replayed(0), sent[3..]);
        assert_eq!(replayed(5), sent[5..]);
        assert!(
            replayed(7).is_empty(),
            "a caught-up peer reads the end marker alone"
        );
    }

    /// A sequence hook's batches keep the sequence of their turn in the
    /// engine's order. A copy repeats its sequence and replays once. The
    /// second of a swapped pair waits for the first, so no replay between
    /// the two holds it alone; then the second goes out first and both
    /// replay in order. A second a drop hook lost is kept and not sent.
    #[test]
    fn a_copy_repeats_its_sequence_and_a_swapped_pair_keeps_its_turns() {
        fn seq_of(message: &Message, frame: usize) -> u64 {
            let seq = message.get(frame).expect("seq");
            u64::from_be_bytes(seq.try_into().expect("8 bytes"))
        }
        /// The sequences of the messages that went out, in their order.
        fn sent(messages: &[Message]) -> Vec<u64> {
            messages.iter().map(|m| seq_of(m, 1)).collect()
        }
        /// What a replay from the start answers: each sequence and payload.
        fn replayed(publisher: &Publisher) -> Vec<(u64, Vec<u8>)> {
            let request =
                Message::multipart([b"peer".to_vec(), Vec::new(), 0u64.to_be_bytes().to_vec()]);
            let replies = publisher.replay(&request);
            replies[..replies.len() - 1]
                .iter()
                .map(|m| (seq_of(m, 3), m.get(4).expect("payload").to_vec()))
                .collect()
        }
        /// A batch of the time `at`: the payload carries the time, which
        /// tells the batches apart.
        fn batch(at: f64) -> common::KvEventBatch {
            common::KvEventBatch {
                timestamp: at,
                ..sample_batch()
            }
        }
        fn item(at: f64, place: Place, dropped: bool) -> Published {
            Published {
                batch: std::sync::Arc::new(batch(at)),
                spans: Vec::new(),
                dropped,
                generation: 0,
                place,
            }
        }
        /// The buffer that holds the batches of `times`, in that order.
        fn kept(times: &[f64]) -> Vec<(u64, Vec<u8>)> {
            times
                .iter()
                .zip(0..)
                .map(|(at, seq)| (seq, encode_batch(&batch(*at), None, Wire::Vllm, &[])))
                .collect()
        }

        let mut publisher = Publisher::new(b"kv".to_vec(), 8, None, Wire::Vllm);
        let once = publisher.released(&item(1.0, Place::InTurn, false));
        let again = publisher.released(&item(1.0, Place::Again, false));
        assert_eq!((sent(&once), sent(&again)), (vec![0], vec![0]));
        assert_eq!(replayed(&publisher), kept(&[1.0]), "the copy is kept once");

        // The engine's second and third batches as a pair. The third is
        // handed over first and waits: a replay between the two holds
        // neither.
        let ahead = publisher.released(&item(3.0, Place::Ahead, false));
        assert!(ahead.is_empty());
        assert_eq!(replayed(&publisher), kept(&[1.0]));
        let pair = publisher.released(&item(2.0, Place::Behind, false));
        assert_eq!(sent(&pair), [2, 1], "the second goes out first");
        assert_eq!(replayed(&publisher), kept(&[1.0, 2.0, 3.0]));

        // A pair whose second a drop hook lost: both kept, the first sent.
        assert!(publisher
            .released(&item(5.0, Place::Ahead, true))
            .is_empty());
        let first_alone = publisher.released(&item(4.0, Place::Behind, false));
        assert_eq!(sent(&first_alone), [3]);
        // A second whose first never comes goes out in its turn.
        assert!(publisher
            .released(&item(6.0, Place::Ahead, false))
            .is_empty());
        let in_turn = publisher.released(&item(7.0, Place::InTurn, false));
        assert_eq!(sent(&in_turn), [5, 6]);
        assert_eq!(publisher.next_seq(), 7);
        assert_eq!(
            replayed(&publisher),
            kept(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            "one entry a sequence, in the engine's order"
        );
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

        // The `attn_dp_rank` slot of the first batch the publisher of worker
        // `index` sends, in a process of `grpc_count` gRPC workers and
        // `zmq_count` ZMQ ranks.
        let slot = |grpc_count: u16, zmq_count: u16, index: u16, rank: i32| {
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
                .publish(&sample_batch(), &[])
                .iter()
                .last()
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
    fn sglang_replay_frames_carry_no_topic() {
        let mut publisher = Publisher::new(b"kv".to_vec(), 10, None, Wire::Sglang);
        publisher.publish(&startup_cleared(), &[]);
        publisher.publish(&sample_batch(), &[]);
        let request =
            Message::multipart([b"peer".to_vec(), Vec::new(), 0u64.to_be_bytes().to_vec()]);
        let replies = publisher.replay(&request);
        assert_eq!(replies.len(), 3, "two batches and the end marker");
        assert_eq!(replies[0].len(), 4, "[peer, empty, seq, payload]");
        assert_eq!(replies[0].get(2), Some(&0u64.to_be_bytes()[..]));
        let first: WireBatch =
            rmp_serde::from_slice(replies[0].get(3).expect("payload")).expect("decodes");
        assert_eq!(first.events.len(), 1, "the startup clear comes first");
        let end = replies.last().expect("end");
        assert_eq!(end.len(), 4, "[peer, empty, END, empty]");
        assert_eq!(end.get(2), Some(&END_SEQ[..]));
        assert!(end.get(3).is_some_and(|f| f.is_empty()));
    }

    #[tokio::test]
    async fn sglang_publisher_starts_with_all_blocks_cleared() {
        let engine = Engine::spawn(EngineParams::default());
        let pub_socket = Socket::new(SocketType::Pub, Options::default());
        pub_socket
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("pub binds");
        let router = Socket::new(SocketType::Router, replay_options());
        let replay_endpoint = router
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("router binds")
            .to_string();
        let cfg = KvZmqConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            replay: true,
            topic: String::new(),
            buffer_steps: 100,
            dp_rank: None,
            wire: Wire::Sglang,
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher ends with the engine when the test drops it"
        )]
        let _publisher = tokio::spawn(run(
            engine.clone(),
            cfg,
            pub_socket,
            Some(router),
            ReplayLimits::default(),
        ));
        let dealer = Socket::new(SocketType::Dealer, Options::default());
        dealer
            .connect(&replay_endpoint)
            .await
            .expect("dealer connects");
        let request = Message::multipart([Vec::new(), 0u64.to_be_bytes().to_vec()]);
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
            if reply.get(1) == Some(&END_SEQ[..]) {
                tokio::time::sleep(Duration::from_millis(20)).await;
                continue;
            }
            first = Some(reply);
            break;
        }
        let first = first.expect("the startup batch is replayable");
        assert_eq!(first.get(1), Some(&0u64.to_be_bytes()[..]));
        let batch: WireBatch =
            rmp_serde::from_slice(first.get(2).expect("payload")).expect("decodes");
        assert_eq!(batch.events.len(), 1);
        let mut event_id = 0;
        let relayed = Normalizer::new().normalize_batch(batch, 0, &mut event_id);
        assert!(matches!(
            relayed.events[0].data,
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
        // Drain the end marker so the dealer is left clean.
        let _ = timeout(Duration::from_secs(1), dealer.recv()).await;
    }

    /// A replay hands over every batch it retains: its ROUTER waits while a
    /// slow client's queue is full instead of dropping what does not fit.
    #[tokio::test]
    async fn the_replay_router_waits_for_a_slow_client() {
        // More than the router's send queue and the client's receive queue
        // hold together.
        const REPLIES: u64 = 5_000;
        let endpoint = "inproc://kv-replay-slow-client";
        let router = Socket::new(SocketType::Router, replay_options());
        router.bind(endpoint).await.expect("router binds");
        let dealer = Socket::new(SocketType::Dealer, Options::default());
        dealer.connect(endpoint).await.expect("dealer connects");
        dealer
            .send(Message::multipart([
                Vec::new(),
                0u64.to_be_bytes().to_vec(),
            ]))
            .await
            .expect("replay request");
        let request = timeout(Duration::from_secs(5), router.recv())
            .await
            .expect("the request arrives")
            .expect("request");
        let peer = request.get(0).expect("peer").to_vec();
        #[expect(clippy::disallowed_methods, reason = "the test awaits the sender")]
        let mut sender = tokio::spawn(async move {
            for seq in 0..REPLIES {
                let reply =
                    Message::multipart([peer.clone(), Vec::new(), seq.to_be_bytes().to_vec()]);
                router.send(reply).await.expect("reply queued");
            }
            router
        });
        assert!(
            timeout(Duration::from_millis(100), &mut sender)
                .await
                .is_err(),
            "the router waits for the client instead of dropping replies"
        );
        for seq in 0..REPLIES {
            let reply = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .expect("every reply arrives")
                .expect("reply");
            assert_eq!(reply.get(1), Some(&seq.to_be_bytes()[..]));
        }
        let _router = sender.await.expect("the sender finishes");
    }

    /// Submit passes to `engine` until `sub` reads a live frame; `None` if
    /// none arrives within 200 passes.
    async fn next_live(
        engine: &Engine,
        sub: &Socket,
        receivers: &mut Vec<mpsc::UnboundedReceiver<GenEvent>>,
    ) -> Option<Message> {
        for _ in 0..200 {
            let i = receivers.len() as u32;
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
                return Some(message);
            }
        }
        None
    }

    /// The sequences of a replay `dealer` reads up to the end marker, on the
    /// vLLM wire.
    async fn replayed_sequences(dealer: &Socket) -> Vec<u64> {
        let mut sequences = Vec::new();
        loop {
            let reply = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .expect("the replay goes on")
                .expect("reply");
            let seq = reply.get(2).expect("seq");
            if seq == END_SEQ {
                return sequences;
            }
            sequences.push(u64::from_be_bytes(seq.try_into().expect("8 bytes")));
        }
    }

    /// A replay goes out on its own: a client that asked for one and does not
    /// read holds up neither live publication nor another client's replay,
    /// and it still gets every reply once it reads.
    #[tokio::test]
    async fn a_stalled_replay_client_holds_up_neither_live_events_nor_other_replays() {
        let engine = Engine::spawn(EngineParams::default());
        let pub_socket = Socket::new(SocketType::Pub, Options::default());
        let endpoint = pub_socket
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("pub binds")
            .to_string();
        // Small queues, so a replay of a few dozen batches fills them.
        let replay_endpoint = "inproc://kv-replay-stalled-client";
        let router = Socket::new(SocketType::Router, replay_options().send_hwm(4));
        router.bind(replay_endpoint).await.expect("router binds");
        let cfg = KvZmqConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            replay: true,
            topic: "kv".to_string(),
            buffer_steps: 1_000,
            dp_rank: None,
            wire: Wire::Vllm,
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher ends with the engine when the test drops it"
        )]
        let _publisher = tokio::spawn(run(
            engine.clone(),
            cfg,
            pub_socket,
            Some(router),
            ReplayLimits::default(),
        ));
        let sub = Socket::new(SocketType::Sub, Options::default());
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&endpoint).await.expect("connect");
        let mut receivers = Vec::new();
        for _ in 0..64 {
            next_live(&engine, &sub, &mut receivers)
                .await
                .expect("a live frame");
        }

        // The stalled client takes the first reply, so its replay is under
        // way, then reads nothing more.
        let request = Message::multipart([Vec::new(), 0u64.to_be_bytes().to_vec()]);
        let stalled = Socket::new(SocketType::Dealer, Options::default().recv_hwm(4));
        stalled
            .connect(replay_endpoint)
            .await
            .expect("dealer connects");
        stalled.send(request.clone()).await.expect("replay request");
        let first = timeout(Duration::from_secs(5), stalled.recv())
            .await
            .expect("the replay starts")
            .expect("reply");
        assert_eq!(first.get(2), Some(&0u64.to_be_bytes()[..]));

        for _ in 0..16 {
            assert!(
                next_live(&engine, &sub, &mut receivers).await.is_some(),
                "live publication goes on"
            );
        }
        let other = Socket::new(SocketType::Dealer, Options::default());
        other
            .connect(replay_endpoint)
            .await
            .expect("dealer connects");
        other.send(request).await.expect("replay request");
        let replayed = replayed_sequences(&other).await;
        assert!(replayed.len() >= 80, "{} batches", replayed.len());
        assert!(replayed.iter().copied().eq(0..replayed.len() as u64));

        let rest = replayed_sequences(&stalled).await;
        assert!(rest.len() >= 63, "{} batches", rest.len());
        assert!(rest.iter().copied().eq(1..=rest.len() as u64));
        drop(receivers);
    }

    /// Replays are bounded. Past the limit a request is dropped unanswered,
    /// a stalled replay stops at its deadline and frees its place, and live
    /// publication goes on throughout.
    #[tokio::test]
    async fn replays_past_the_limit_are_dropped_and_a_stalled_one_stops_at_its_deadline() {
        let limits = ReplayLimits {
            replays: 1,
            deadline: Duration::from_secs(1),
        };
        let engine = Engine::spawn(EngineParams::default());
        let pub_socket = Socket::new(SocketType::Pub, Options::default());
        let endpoint = pub_socket
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("pub binds")
            .to_string();
        // Small queues, so a replay of a few dozen batches fills them.
        let replay_endpoint = "inproc://kv-replay-limits";
        let router = Socket::new(SocketType::Router, replay_options().send_hwm(4));
        router.bind(replay_endpoint).await.expect("router binds");
        let cfg = KvZmqConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            replay: true,
            topic: "kv".to_string(),
            buffer_steps: 1_000,
            dp_rank: None,
            wire: Wire::Vllm,
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher ends with the engine when the test drops it"
        )]
        let _publisher = tokio::spawn(run(engine.clone(), cfg, pub_socket, Some(router), limits));
        let sub = Socket::new(SocketType::Sub, Options::default());
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&endpoint).await.expect("connect");
        let mut receivers = Vec::new();
        for _ in 0..64 {
            next_live(&engine, &sub, &mut receivers)
                .await
                .expect("a live frame");
        }
        let request = Message::multipart([Vec::new(), 0u64.to_be_bytes().to_vec()]);
        let client = || async {
            let dealer = Socket::new(SocketType::Dealer, Options::default().recv_hwm(4));
            dealer
                .connect(replay_endpoint)
                .await
                .expect("dealer connects");
            dealer
        };

        // The stalled client's replay takes the only place, then waits.
        let stalled = client().await;
        stalled.send(request.clone()).await.expect("replay request");
        let first = timeout(Duration::from_secs(5), stalled.recv())
            .await
            .expect("the replay starts")
            .expect("reply");
        assert_eq!(first.get(2), Some(&0u64.to_be_bytes()[..]));
        let dropped = client().await;
        dropped.send(request.clone()).await.expect("replay request");
        for _ in 0..4 {
            assert!(
                next_live(&engine, &sub, &mut receivers).await.is_some(),
                "live publication goes on"
            );
        }

        // Once the stalled replay stops, a request gets a whole replay.
        let answered = timeout(Duration::from_secs(10), async {
            loop {
                let dealer = client().await;
                dealer.send(request.clone()).await.expect("replay request");
                if let Ok(Ok(reply)) = timeout(Duration::from_millis(100), dealer.recv()).await {
                    assert_eq!(reply.get(2), Some(&0u64.to_be_bytes()[..]));
                    return dealer;
                }
            }
        })
        .await
        .expect("the stalled replay frees its place");
        let rest = replayed_sequences(&answered).await;
        assert!(rest.len() >= 67, "{} batches", rest.len());
        assert!(rest.iter().copied().eq(1..=rest.len() as u64));

        // The stalled client gets what was queued for it, without the end
        // marker; the dropped request stays unanswered.
        let mut cut = 0;
        while let Ok(reply) = timeout(Duration::from_millis(200), stalled.recv()).await {
            assert_ne!(reply.expect("reply").get(2), Some(&END_SEQ[..]));
            cut += 1;
        }
        assert!(cut < rest.len(), "{cut} replies after the deadline");
        assert!(timeout(Duration::from_millis(100), dropped.recv())
            .await
            .is_err());
        drop(receivers);
    }

    #[tokio::test]
    async fn a_subscriber_gets_live_frames_and_can_replay_what_it_missed() {
        let engine = Engine::spawn(EngineParams::default());
        let pub_socket = Socket::new(SocketType::Pub, Options::default());
        let endpoint = pub_socket
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("pub binds")
            .to_string();
        let router = Socket::new(SocketType::Router, replay_options());
        let replay_endpoint = router
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("router binds")
            .to_string();
        let cfg = KvZmqConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            replay: true,
            topic: "kv".to_string(),
            buffer_steps: 100,
            dp_rank: None,
            wire: Wire::Vllm,
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the publisher ends with the engine when the test drops it"
        )]
        let _publisher = tokio::spawn(run(
            engine.clone(),
            cfg,
            pub_socket,
            Some(router),
            ReplayLimits::default(),
        ));

        let sub = Socket::new(SocketType::Sub, Options::default());
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&endpoint).await.expect("connect");

        // The subscription reaches the publisher a moment after the connect;
        // keep the engine producing passes until a frame comes through.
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
        assert_eq!(first.get(0), Some(&b"kv"[..]));
        let live_seq = u64::from_be_bytes(first.get(1).expect("seq").try_into().expect("8 bytes"));
        let wire: WireBatch =
            rmp_serde::from_slice(first.get(2).expect("payload")).expect("decodes");
        assert!(!wire.events.is_empty());

        // Everything the subscriber missed is in the replay buffer, from 0.
        let dealer = Socket::new(SocketType::Dealer, Options::default());
        dealer
            .connect(&replay_endpoint)
            .await
            .expect("dealer connects");
        let request = Message::multipart([Vec::new(), 0u64.to_be_bytes().to_vec()]);
        dealer.send(request).await.expect("replay request");
        let mut replayed = Vec::new();
        loop {
            let reply = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .expect("replay answers")
                .expect("reply");
            assert_eq!(reply.len(), 4, "[empty, topic, seq, payload]");
            let seq = reply.get(2).expect("seq");
            if seq == END_SEQ {
                break;
            }
            replayed.push(u64::from_be_bytes(seq.try_into().expect("8 bytes")));
            let _: WireBatch =
                rmp_serde::from_slice(reply.get(3).expect("payload")).expect("decodes");
        }
        assert_eq!(replayed[0], 0, "replay starts at the requested sequence");
        assert!(replayed.windows(2).all(|w| w[1] == w[0] + 1), "contiguous");
        assert!(
            replayed.contains(&live_seq),
            "the live frame is in the buffer too"
        );
        // A publisher restart starts the ZMQ sequence over as well.
        engine.restart_publisher().await;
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
                let seq =
                    u64::from_be_bytes(message.get(1).expect("seq").try_into().expect("8 bytes"));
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

    /// Every shape the cases above encode, and one store wide enough for
    /// each longer head and every integer width, reads on both wires byte
    /// for byte as its `Value` tree written by rmpv.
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
            // The first store of a cold request has no parent.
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
        let long_span: Vec<u32> = (0..70_000).collect();
        let shapes = [
            (sample, vec![]),
            (startup_cleared(), vec![]),
            (repeated.clone(), vec![(2, vec![200, 201]), (4, vec![400])]),
            (repeated, vec![(4, vec![400]), (2, vec![200, 201])]),
            (groups.clone(), vec![]),
            (groups, vec![(0, (100..124).collect()), (2, long_span)]),
        ];
        for (mut batch, spans) in shapes {
            // A batch without a time is stamped now, which two calls cannot share.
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

    /// The batch as a `Value` tree written by rmpv: the reference the payload
    /// is held to.
    mod value_form {
        use super::*;

        /// The engine's `EventBatch` for a proto batch: `[ts, events, rank]`, the
        /// rank being `data_parallel_rank` on the vLLM wire (0 for `None`) and
        /// `attn_dp_rank` on SGLang's (nil for `None`).
        pub(super) fn encode(
            batch: &common::KvEventBatch,
            dp_rank: Option<i32>,
            wire: Wire,
            spans: &[(usize, Vec<u32>)],
        ) -> Vec<u8> {
            let mut events: Vec<Value> = Vec::new();
            // The engine hands the spans over in the order of their stores: a cursor
            // then passes each span once; any other order keeps the search.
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
                        // One remove per node; a node here is one evicted block.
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
            // The batch's own creation time, as the engines' `ts`; a batch without one
            // (the startup clear) is stamped now.
            let ts = if batch.timestamp > 0.0 {
                batch.timestamp
            } else {
                unix_seconds()
            };
            let value = Value::Array(vec![Value::F64(ts), Value::Array(events), rank]);
            let mut buf = Vec::new();
            // Writing into a Vec cannot fail.
            let _ = rmpv::encode::write_value(&mut buf, &value);
            buf
        }

        fn key(name: &str) -> Value {
            Value::String(name.into())
        }

        fn hash_value(hash: i64) -> Value {
            // vLLM's int form is the unsigned low 64 bits; the proto carries the same
            // bits as a signed value.
            Value::from(hash as u64)
        }

        /// A store as vLLM's `BlockStored`: the block_size of the first block and,
        /// for a sparse cache-group store, `span`, the step's whole token range, as
        /// the engine writes it under a block mask; otherwise `token_ids` is the
        /// blocks' own tokens in order.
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
            ];
            // vLLM omits the window field unless the group has one.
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

        /// `BlockStored` as SGLang encodes it: signed hashes, no medium, group or
        /// spec fields (SGLang omits its optional fields when unset).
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
            Value::Map(vec![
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
            ])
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
    use omq_tokio::{Options, Socket, SocketType};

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
        // Nothing to assert on a host without an IPv6 loopback.
        if std::net::TcpListener::bind("[::1]:0").is_err() {
            return;
        }
        let publisher = Socket::new(SocketType::Pub, Options::default());
        let bound = publisher.bind(&tcp_endpoint("::1", 0)).await.unwrap();
        assert_eq!(
            bound.to_string().split("]:").next(),
            Some("tcp://[::1"),
            "{bound}"
        );
    }
}
