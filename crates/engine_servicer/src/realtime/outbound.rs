//! Bounded outbound `ServerFrame` stream and queue with late sequence-number assignment.
//!
//! `seq` is assigned only when a frame enters a reserved channel slot (or `terminal_tail` on exit),
//! so discarding queued `Partial`/`Final` frames for a cancelled utterance never creates a gap.

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use futures::Stream;
use parking_lot::Mutex;
use smg_grpc_client::realtime_proto::{server_frame, ServerFrame};
use tokio::sync::{
    mpsc::{self, error::TrySendError, OwnedPermit, Receiver, Sender},
    oneshot,
};
use tonic::Status;

use crate::requests::CancelReason;

type TerminalTail = Arc<Mutex<VecDeque<Result<ServerFrame, Status>>>>;

/// Outbound response stream returned by `RealtimeService::session`.
///
/// Dropping this stream signals the driver task immediately so client cancellation (`RST_STREAM`)
/// aborts active backend work and releases the session slot even when the queue is full.
pub struct RealtimeSessionStream {
    rx: Receiver<Result<ServerFrame, Status>>,
    terminal_tail: TerminalTail,
    rx_closed: bool,
    disconnect_tx: Option<oneshot::Sender<()>>,
}

impl Drop for RealtimeSessionStream {
    fn drop(&mut self) {
        if let Some(tx) = self.disconnect_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Stream for RealtimeSessionStream {
    type Item = Result<ServerFrame, Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if !self.rx_closed {
            match self.rx.poll_recv(cx) {
                Poll::Ready(Some(item)) => return Poll::Ready(Some(item)),
                Poll::Ready(None) => self.rx_closed = true,
                Poll::Pending => return Poll::Pending,
            }
        }
        Poll::Ready(self.terminal_tail.lock().pop_front())
    }
}

enum QueuedItem {
    Payload {
        payload: server_frame::Payload,
        data_generation: Option<u64>,
        counts_against_limit: bool,
    },
    Status(Status),
}

impl QueuedItem {
    const fn counts_against_limit(&self) -> bool {
        match self {
            Self::Payload {
                counts_against_limit,
                ..
            } => *counts_against_limit,
            Self::Status(_) => false,
        }
    }
}

pub(super) enum PushOutcome {
    Ok,
    PeerClosed,
    Overflow,
    SeqOverflow,
}

pub(super) struct OutboundQueue {
    tx: Sender<Result<ServerFrame, Status>>,
    terminal_tail: TerminalTail,
    pending: VecDeque<QueuedItem>,
    max_pending: usize,
    next_seq: Option<u64>,
    peer_closed: bool,
    terminal_slack_used: usize,
    max_terminal_slack: usize,
    terminal_queued: bool,
    terminal_emitted: bool,
}

impl Drop for OutboundQueue {
    fn drop(&mut self) {
        // Runs before `tx` drops, so buffered terminal frames are visible before `rx` sees EOF.
        self.move_pending_to_tail();
    }
}

impl OutboundQueue {
    pub(super) fn pair(
        capacity: usize,
        control_capacity: usize,
        max_terminal_slack: usize,
    ) -> (Self, RealtimeSessionStream, oneshot::Receiver<()>) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let (disconnect_tx, disconnect_rx) = oneshot::channel();
        let terminal_tail = Arc::new(Mutex::new(VecDeque::new()));
        let queue = Self {
            tx,
            terminal_tail: Arc::clone(&terminal_tail),
            pending: VecDeque::new(),
            max_pending: control_capacity.saturating_add(1),
            next_seq: Some(1),
            peer_closed: false,
            terminal_slack_used: 0,
            max_terminal_slack,
            terminal_queued: false,
            terminal_emitted: false,
        };
        let stream = RealtimeSessionStream {
            rx,
            terminal_tail,
            rx_closed: false,
            disconnect_tx: Some(disconnect_tx),
        };
        (queue, stream, disconnect_rx)
    }

    pub(super) fn is_tx_closed(&self) -> bool {
        self.tx.is_closed()
    }

    fn counted_pending(&self) -> usize {
        self.pending
            .iter()
            .filter(|item| item.counts_against_limit())
            .count()
    }

    pub(super) fn control_room(&self) -> usize {
        self.max_pending.saturating_sub(self.counted_pending())
    }

    pub(super) const fn is_peer_closed(&self) -> bool {
        self.peer_closed
    }

    pub(super) fn tx_capacity(&self) -> usize {
        self.tx.capacity()
    }

    pub(super) fn reserve_owned(
        &self,
    ) -> impl Future<Output = Result<OwnedPermit<Result<ServerFrame, Status>>, mpsc::error::SendError<()>>>
    {
        self.tx.clone().reserve_owned()
    }

    pub(super) fn mark_peer_closed(&mut self) {
        self.peer_closed = true;
        self.pending.clear();
    }

    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    fn has_pending_data(&self) -> bool {
        self.pending.iter().any(|item| {
            matches!(
                item,
                QueuedItem::Payload {
                    data_generation: Some(_),
                    ..
                }
            )
        })
    }

    pub(super) fn can_accept_backend_event(&self, tx_capacity: usize) -> bool {
        !self.peer_closed
            && !self.has_pending_data()
            && self.pending.len().saturating_add(2) < self.max_pending
            && tx_capacity > 0
    }

    pub(super) fn push_control(&mut self, payload: server_frame::Payload) -> PushOutcome {
        self.push_payload(payload, None, true)
    }

    /// Queue a terminal-exit frame (recovered terminal or deferred failed-commit error) into
    /// bounded slack so closing does not overflow the live control queue.
    pub(super) fn push_terminal_slack(&mut self, payload: server_frame::Payload) -> PushOutcome {
        if self.peer_closed {
            return PushOutcome::PeerClosed;
        }
        if self.terminal_queued || self.terminal_slack_used >= self.max_terminal_slack {
            return PushOutcome::Overflow;
        }
        self.terminal_slack_used += 1;
        self.push_payload(payload, None, false)
    }

    pub(super) fn push_data(
        &mut self,
        payload: server_frame::Payload,
        generation: u64,
    ) -> PushOutcome {
        self.push_payload(payload, Some(generation), true)
    }

    fn push_payload(
        &mut self,
        payload: server_frame::Payload,
        data_generation: Option<u64>,
        counts_against_limit: bool,
    ) -> PushOutcome {
        if self.peer_closed {
            return PushOutcome::PeerClosed;
        }
        if self.terminal_emitted || self.terminal_queued {
            return PushOutcome::SeqOverflow;
        }
        if !self.pending.is_empty() {
            let outcome = self.try_flush_pending();
            if !matches!(outcome, PushOutcome::Ok) {
                return outcome;
            }
        }
        if self.pending.is_empty() {
            match self.tx.try_reserve() {
                Ok(permit) => {
                    let (outcome, item) = encode_payload(&mut self.next_seq, payload);
                    permit.send(item);
                    if matches!(outcome, PushOutcome::SeqOverflow) {
                        (self.terminal_emitted, self.terminal_queued) = (true, true);
                    }
                    return outcome;
                }
                Err(TrySendError::Closed(())) => {
                    self.peer_closed = true;
                    return PushOutcome::PeerClosed;
                }
                Err(TrySendError::Full(())) => {}
            }
        }
        if counts_against_limit && self.counted_pending() >= self.max_pending {
            return PushOutcome::Overflow;
        }
        self.pending.push_back(QueuedItem::Payload {
            payload,
            data_generation,
            counts_against_limit,
        });
        PushOutcome::Ok
    }

    pub(super) fn discard_generation(&mut self, generation: u64) {
        self.pending.retain(|item| {
            !matches!(
                item,
                QueuedItem::Payload {
                    data_generation: Some(gen),
                    ..
                } if *gen == generation
            )
        });
    }

    fn discard_all_data(&mut self) {
        self.pending.retain(|item| {
            !matches!(
                item,
                QueuedItem::Payload {
                    data_generation: Some(_),
                    ..
                }
            )
        });
    }

    pub(super) fn try_flush_pending(&mut self) -> PushOutcome {
        if self.peer_closed {
            return PushOutcome::PeerClosed;
        }
        while !self.pending.is_empty() {
            match self.tx.try_reserve() {
                Ok(permit) => {
                    let Some(item) = self.pending.pop_front() else {
                        break;
                    };
                    let is_status = matches!(item, QueuedItem::Status(_));
                    let outcome = Self::send_item(&mut self.next_seq, permit, item);
                    if is_status || !matches!(outcome, PushOutcome::Ok) {
                        (self.terminal_emitted, self.terminal_queued) = (true, true);
                        self.pending.clear();
                        return outcome;
                    }
                }
                Err(TrySendError::Closed(())) => {
                    self.peer_closed = true;
                    return PushOutcome::PeerClosed;
                }
                Err(TrySendError::Full(())) => break,
            }
        }
        PushOutcome::Ok
    }

    pub(super) fn flush_one_owned(
        &mut self,
        permit: Result<OwnedPermit<Result<ServerFrame, Status>>, mpsc::error::SendError<()>>,
    ) -> PushOutcome {
        let Ok(permit) = permit else {
            self.peer_closed = true;
            return PushOutcome::PeerClosed;
        };
        let Some(item) = self.pending.pop_front() else {
            return PushOutcome::Ok;
        };
        match item {
            QueuedItem::Payload { payload, .. } => {
                let (outcome, encoded) = encode_payload(&mut self.next_seq, payload);
                permit.send(encoded);
                if matches!(outcome, PushOutcome::SeqOverflow) {
                    (self.terminal_emitted, self.terminal_queued) = (true, true);
                    self.pending.clear();
                }
                outcome
            }
            QueuedItem::Status(status) => {
                permit.send(Err(status));
                self.terminal_emitted = true;
                self.pending.clear();
                PushOutcome::Ok
            }
        }
    }

    fn send_item(
        next_seq: &mut Option<u64>,
        permit: mpsc::Permit<'_, Result<ServerFrame, Status>>,
        item: QueuedItem,
    ) -> PushOutcome {
        match item {
            QueuedItem::Payload { payload, .. } => {
                let (outcome, encoded) = encode_payload(next_seq, payload);
                permit.send(encoded);
                outcome
            }
            QueuedItem::Status(status) => {
                permit.send(Err(status));
                PushOutcome::Ok
            }
        }
    }

    pub(super) fn queue_terminal_payloads(
        &mut self,
        payloads: &[server_frame::Payload],
        discard_data: bool,
    ) {
        if self.peer_closed
            || self.terminal_queued
            || !matches!(self.try_flush_pending(), PushOutcome::Ok)
        {
            return;
        }
        self.terminal_queued = true;
        if discard_data {
            self.discard_all_data();
        }
        // Append the terminal pair into reserved slack (at most 2 frames) without evicting controls.
        for payload in payloads {
            if self.pending.is_empty() {
                match self.tx.try_reserve() {
                    Ok(permit) => {
                        let (outcome, item) = encode_payload(&mut self.next_seq, payload.clone());
                        permit.send(item);
                        if !matches!(outcome, PushOutcome::Ok) {
                            self.terminal_emitted = true;
                            break;
                        }
                        continue;
                    }
                    Err(TrySendError::Closed(())) => {
                        self.peer_closed = true;
                        break;
                    }
                    Err(TrySendError::Full(())) => {}
                }
            }
            self.pending.push_back(QueuedItem::Payload {
                payload: payload.clone(),
                data_generation: None,
                counts_against_limit: false,
            });
        }
    }

    pub(super) fn queue_terminal_status(&mut self, status: Status) {
        if self.peer_closed
            || self.terminal_queued
            || !matches!(self.try_flush_pending(), PushOutcome::Ok)
        {
            return;
        }
        self.terminal_queued = true;
        self.discard_all_data();
        if self.pending.is_empty() {
            match self.tx.try_reserve() {
                Ok(permit) => {
                    permit.send(Err(status));
                    self.terminal_emitted = true;
                    return;
                }
                Err(TrySendError::Closed(())) => {
                    self.peer_closed = true;
                    return;
                }
                Err(TrySendError::Full(())) => {}
            }
        }
        self.pending.push_back(QueuedItem::Status(status));
    }

    fn move_pending_to_tail(&mut self) {
        if self.terminal_emitted {
            self.pending.clear();
            return;
        }
        if self.peer_closed || self.pending.is_empty() {
            return;
        }
        let mut tail = self.terminal_tail.lock();
        while let Some(item) = self.pending.pop_front() {
            match item {
                QueuedItem::Payload { payload, .. } => {
                    let (outcome, encoded) = encode_payload(&mut self.next_seq, payload);
                    tail.push_back(encoded);
                    if !matches!(outcome, PushOutcome::Ok) {
                        (self.terminal_emitted, self.terminal_queued) = (true, true);
                        self.pending.clear();
                        break;
                    }
                }
                QueuedItem::Status(status) => {
                    tail.push_back(Err(status));
                    self.terminal_emitted = true;
                    self.pending.clear();
                    break;
                }
            }
        }
    }

    pub(super) async fn flush_terminal(
        &mut self,
        disconnect_rx: &mut oneshot::Receiver<()>,
        mut cancel_rx: Option<&mut oneshot::Receiver<CancelReason>>,
        timeout: Duration,
    ) {
        if self.peer_closed
            || self.pending.is_empty()
            || !matches!(self.try_flush_pending(), PushOutcome::Ok)
            || self.pending.is_empty()
        {
            return;
        }
        if timeout.is_zero() {
            self.move_pending_to_tail();
            return;
        }
        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);
        while !self.pending.is_empty() {
            let reserve = self.tx.clone().reserve_owned();
            tokio::select! {
                biased;
                _ = &mut *disconnect_rx => {
                    self.mark_peer_closed();
                    return;
                }
                () = async {
                    match cancel_rx.as_deref_mut() {
                        Some(rx) => {
                            let _ = rx.await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    self.move_pending_to_tail();
                    return;
                }
                () = &mut deadline => {
                    self.move_pending_to_tail();
                    return;
                }
                permit = reserve => {
                    if !matches!(self.flush_one_owned(permit), PushOutcome::Ok) {
                        return;
                    }
                }
            }
        }
    }
}

fn encode_payload(
    next_seq: &mut Option<u64>,
    payload: server_frame::Payload,
) -> (PushOutcome, Result<ServerFrame, Status>) {
    let Some(seq) = *next_seq else {
        return (
            PushOutcome::SeqOverflow,
            Err(Status::out_of_range("server sequence counter overflow")),
        );
    };
    *next_seq = seq.checked_add(1);
    (
        PushOutcome::Ok,
        Ok(ServerFrame {
            seq,
            payload: Some(payload),
        }),
    )
}

#[cfg(test)]
#[path = "../../tests/unit/realtime/outbound/tests.rs"]
mod tests;
