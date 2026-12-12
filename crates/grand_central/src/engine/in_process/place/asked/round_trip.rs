//! A frame owns its wait. Resuming a kept wait sends no second frame.

use std::{
    ops::Deref,
    time::{Duration, Instant},
};

use crate::{
    engine::{decision::Decision, decision_engine::DecisionEngine},
    service::{
        client::{wire, DecisionUnavailable, Link},
        proto,
    },
    tracking::{
        decision_guard::{DecodeAnswer, KeptAsk},
        lease::LeaseId,
        DecisionGuard,
    },
};

pub(super) type Frame = ((proto::DecideRequest, usize), Instant);
pub(super) type Answer<G> = Result<
    (Box<G>, Option<proto::EncodePlaced>),
    (Option<DecisionUnavailable>, Option<Box<KeptAsk>>),
>;

// An encode answer is checked against the items stated again at placement.
pub(super) fn remember(
    beside: &mut Option<proto::EncodePlaced>,
) -> impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread> + '_ {
    move |told: Option<&proto::EncodePlaced>, _: &Decision| {
        *beside = told.cloned();
        Ok(())
    }
}

pub(super) fn answer<G>(
    held: Result<G, DecisionUnavailable>,
    beside: Option<proto::EncodePlaced>,
    kept: Option<Box<KeptAsk>>,
) -> Answer<G> {
    match held {
        Ok(guard) => Ok((Box::new(guard), beside)),
        Err(cause) => Err((Some(cause), kept)),
    }
}

pub(super) struct Wait {
    queued: bool,
    cancelled: Option<(Instant, fn(Instant))>,
}

impl Wait {
    pub(super) fn new(cancelled: Option<(Instant, fn(Instant))>) -> Self {
        Self {
            queued: false,
            cancelled,
        }
    }

    fn finish<T>(mut self, answer: T) -> (T, bool) {
        self.cancelled = None;
        (answer, self.queued)
    }

    pub(super) async fn answered<D: Deref<Target: DecisionEngine>>(
        mut self,
        link: &Link,
        (request, made): Frame,
        wait: Duration,
    ) -> (Answer<DecisionGuard<D>>, bool) {
        let mut beside = None;
        let held = DecisionGuard::answered(
            link,
            request,
            made,
            wait,
            &mut self.queued,
            remember(&mut beside),
        )
        .await;
        self.finish(answer(held, beside, None))
    }

    pub(super) async fn keeping<D: Deref<Target: DecisionEngine>>(
        mut self,
        link: &Link,
        (request, made): Frame,
        waits: (Duration, Duration),
    ) -> (Answer<DecisionGuard<D>>, bool) {
        let (mut beside, mut kept) = (None, None);
        let held = DecisionGuard::answered_keeping(
            link,
            request,
            made,
            waits,
            &mut self.queued,
            remember(&mut beside),
            &mut kept,
        )
        .await;
        self.finish(answer(held, beside, kept))
    }

    pub(super) async fn decode(
        mut self,
        link: &Link,
        (request, made): Frame,
        lease: LeaseId,
        wait: Duration,
    ) -> (DecodeAnswer, bool) {
        let answer = DecodeAnswer::of(link, request, lease, made, wait, &mut self.queued).await;
        self.finish(answer)
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        if let (true, Some((since, report))) = (self.queued, self.cancelled) {
            report(since);
        }
    }
}
