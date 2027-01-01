use std::{future::Future, io};

use bytes::Bytes;
use futures::StreamExt;
use tokio::sync::{mpsc, oneshot};
use zeromq::ZmqMessage;

use super::{check_compat, startup_cleared, subscribe, KvZmqConfig, Publisher, Wire};
use crate::engine::{locked, Engine, Published};

/// Asks for the buffered batches from sequence `from` on, framed as a DEALER socket receives them.
/// A replay-drop fault drops `reply` unanswered.
pub struct ReplayRequest {
    pub from: u64,
    pub reply: oneshot::Sender<Vec<Vec<Bytes>>>,
}

/// Publish as [`run_on`](super::run_on) does, over channels: `cfg`'s host and ports go unused.
///
/// Batches published after this call returns, even before the first poll, are delivered while at
/// most `kv_broadcast_capacity` (default 1,024) are unread. Past that buffer the oldest are skipped
/// as in `run_on`. The future ends once the engine closes or the `live` receiver is dropped.
pub fn run_frames(
    engine: Engine,
    cfg: KvZmqConfig,
    live: mpsc::UnboundedSender<Vec<Bytes>>,
    mut replay: mpsc::UnboundedReceiver<ReplayRequest>,
) -> io::Result<impl Future<Output = ()> + Send> {
    let (on, bs, gs) = (engine.kv_enabled(), engine.block_size(), engine.kv_groups());
    check_compat(on, bs, gs, cfg.wire)?;
    let (mut events, ctrl) = subscribe(&engine);
    // `events` closes only once every handle of an unregistered engine is gone.
    drop(engine);
    let mut state = Publisher::new(
        cfg.topic.into_bytes(),
        cfg.buffer_steps,
        cfg.dp_rank,
        cfg.wire,
    );
    Ok(async move {
        let (mut generation, start_seq) = locked(&ctrl).generation;
        (state.ctrl, state.seq) = (ctrl, start_seq);
        if cfg.wire == Wire::Sglang && generation == 0 {
            if let Some(message) = state.publish(&startup_cleared()) {
                if live.send(message.into_vec()).is_err() {
                    return;
                }
            }
        }
        loop {
            tokio::select! {
                // Batches go before requests, so a page holds every kept batch published before it.
                biased;
                () = live.closed() => return,
                item = events.next() => {
                    let Some(item) = item else { return };
                    if !publish_batch(&mut state, &mut generation, &live, &item) {
                        return;
                    }
                }
                Some(request) = replay.recv() => {
                    answer_replay(&mut state, &mut generation, request);
                }
            }
        }
    })
}

fn publish_batch(
    state: &mut Publisher,
    generation: &mut u64,
    live: &mpsc::UnboundedSender<Vec<Bytes>>,
    item: &Published,
) -> bool {
    state.sync(false, generation);
    if item.generation < *generation {
        return true;
    }
    for message in state.released(item) {
        if live.send(message.into_vec()).is_err() {
            return false;
        }
    }
    true
}

fn answer_replay(state: &mut Publisher, generation: &mut u64, request: ReplayRequest) {
    let mut message = ZmqMessage::from(Bytes::new());
    message.push_back(request.from.to_be_bytes().to_vec().into());
    let page = state.replay(&message, generation);
    if !page.is_empty() {
        let _ = request
            .reply
            .send(page.into_iter().map(ZmqMessage::into_vec).collect());
    }
}

#[cfg(test)]
#[path = "frames_tests.rs"]
mod tests;
