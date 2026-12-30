//! The encode dispatch of an SGLang language-side worker (`--language-only`), done from the
//! servicer process; a failure after the request went out reaches the scheduler as
//! `EncoderDispatchErrorReq`.

use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
};

pub use engine_zmq_client::protocol::sglang::request::EncoderDispatchErrorReq;
use engine_zmq_client::{codec::encode_msgpack, connector::SglangClient, EngineId};
use tracing::{debug, warn};

/// A `Send` boxed future, the shape a dispatcher's calls take.
pub type EncodeFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// Callable from any thread; a failure reported before the request went out, or for a request that
/// never did, is logged and dropped.
pub type EncodeDispatchErrorSink = Arc<dyn Fn(EncoderDispatchErrorReq) + Send + Sync>;

/// The media references one request names for the encoders, one list per modality, each in prompt
/// order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodeMediaRefs {
    pub image_urls: Vec<String>,
    pub video_urls: Vec<String>,
    pub audio_urls: Vec<String>,
}

impl EncodeMediaRefs {
    pub fn is_empty(&self) -> bool {
        self.image_urls.is_empty() && self.video_urls.is_empty() && self.audio_urls.is_empty()
    }

    /// Whether a video or an audio reference is named: what the encoders' gRPC transport does not
    /// take.
    pub fn names_video_or_audio(&self) -> bool {
        !self.video_urls.is_empty() || !self.audio_urls.is_empty()
    }
}

/// The encoders' gRPC service takes images only; the engine's receiver fails the rest after the
/// request went out, so the caller refuses them before the dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeTransport {
    Http,
    Grpc,
}

impl EncodeTransport {
    /// Whether this transport takes `media` as named: images on either, video and audio over HTTP
    /// only.
    pub fn takes(self, media: &EncodeMediaRefs) -> bool {
        match self {
            Self::Http => true,
            Self::Grpc => !media.names_video_or_audio(),
        }
    }
}

/// rid is the fan-out's `{rid}-{i}` for `n > 1`: every choice is its own scheduler request and
/// needs its own embeddings.
pub struct EncodeDispatchRequest {
    pub rid: String,
    pub media: EncodeMediaRefs,
    pub on_error: EncodeDispatchErrorSink,
}

/// What the dispatcher did, as the engine's frontend records it on the request; the caller runs
/// `sent` once the request is on the wire or never will be.
pub struct EncodeDispatchOutcome {
    pub need_wait_for_mm_inputs: bool,
    pub num_items_assigned: Option<BTreeMap<u32, Vec<u32>>>,
    pub encoder_urls: Option<Vec<String>>,
    pub sent: Option<EncodeRelease>,
}

/// The engine's receiver waits on this release without a timeout before it reports a failed encode,
/// so a handler dropped while pending must still release.
pub struct EncodeRelease {
    release: Option<Box<dyn FnOnce() -> EncodeFuture<()> + Send>>,
    runtime: tokio::runtime::Handle,
}

impl EncodeRelease {
    /// A release that runs on `runtime` if it is dropped before [`Self::run`].
    pub fn new(
        release: Box<dyn FnOnce() -> EncodeFuture<()> + Send>,
        runtime: tokio::runtime::Handle,
    ) -> Self {
        Self {
            release: Some(release),
            runtime,
        }
    }

    /// Run the release on the caller's task and wait for it to finish.
    pub async fn run(mut self) {
        if let Some(release) = self.release.take() {
            release().await;
        }
    }
}

impl Drop for EncodeRelease {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            self.runtime.spawn(release());
        }
    }
}

/// The dispatcher the lifecycle owner supplies for a language-side worker: one call per scheduler
/// request carrying media references, before the request is submitted.
pub trait SglangEncodeDispatcher: Send + Sync + 'static {
    /// The transport the dispatcher's receiver runs, fixed at its start.
    fn transport(&self) -> EncodeTransport;

    fn dispatch(
        &self,
        request: EncodeDispatchRequest,
    ) -> EncodeFuture<Result<EncodeDispatchOutcome, String>>;
}

pub(crate) struct EncodeNotice {
    rank: Mutex<Option<u32>>,
    client: Arc<SglangClient>,
    runtime: tokio::runtime::Handle,
}

impl EncodeNotice {
    pub(crate) fn new(client: Arc<SglangClient>) -> Arc<Self> {
        Arc::new(Self {
            rank: Mutex::new(None),
            client,
            runtime: tokio::runtime::Handle::current(),
        })
    }

    pub(crate) fn sent_to(&self, rank: u32) {
        *self
            .rank
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(rank);
    }

    pub(crate) fn sink(self: &Arc<Self>) -> EncodeDispatchErrorSink {
        let notice = Arc::clone(self);
        Arc::new(move |error| notice.deliver(error))
    }

    fn deliver(&self, error: EncoderDispatchErrorReq) {
        let rank = *self
            .rank
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(rank) = rank else {
            warn!(
                rid = %error.rid,
                error_bytes = error.error_msg.len(),
                "encode dispatch failed for a request that never reached the scheduler; dropped"
            );
            debug!(rid = %error.rid, error = %error.error_msg, "encode dispatch failure text");
            return;
        };
        let payload = match encode_msgpack(&error) {
            Ok(payload) => payload,
            Err(encode_error) => {
                warn!(rid = %error.rid, %encode_error, "encode dispatch notice could not be encoded");
                return;
            }
        };
        let client = Arc::clone(&self.client);
        let rid = error.rid.clone();
        // Called from the dispatcher's own thread: the send runs on the servicer's runtime.
        self.runtime.spawn(async move {
            if let Err(send_error) = client
                .notify(&EngineId::from_engine_index(rank), payload)
                .await
            {
                warn!(rid, rank, %send_error, "encode dispatch notice could not reach the scheduler");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use tokio::sync::oneshot;

    use super::*;

    fn release_signalling(tx: oneshot::Sender<()>) -> EncodeRelease {
        EncodeRelease::new(
            Box::new(move || {
                Box::pin(async move {
                    let _ = tx.send(());
                })
            }),
            tokio::runtime::Handle::current(),
        )
    }

    #[tokio::test]
    async fn a_release_run_by_the_handler_runs_there() {
        let (tx, rx) = oneshot::channel();
        release_signalling(tx).run().await;
        assert!(rx.await.is_ok(), "the release ran");
    }

    #[tokio::test]
    async fn a_release_dropped_unrun_runs_on_the_runtime() {
        let (tx, rx) = oneshot::channel();
        drop(release_signalling(tx));
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("the dropped release ran within the timeout")
            .expect("the release sent its signal");
    }

    #[tokio::test]
    async fn a_handler_cancelled_during_its_dispatch_still_releases() {
        let (tx, rx) = oneshot::channel();
        let (started_tx, started_rx) = oneshot::channel();
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let runtime = tokio::runtime::Handle::current();
        #[expect(
            clippy::disallowed_methods,
            reason = "the handler is cancelled by the test"
        )]
        let handler = tokio::spawn(async move {
            let outcome = tokio::task::spawn_blocking(move || {
                let _ = started_tx.send(());
                gate_rx.recv().ok();
                EncodeDispatchOutcome {
                    need_wait_for_mm_inputs: true,
                    num_items_assigned: None,
                    encoder_urls: None,
                    sent: Some(EncodeRelease::new(
                        Box::new(move || {
                            Box::pin(async move {
                                let _ = tx.send(());
                            })
                        }),
                        runtime,
                    )),
                }
            })
            .await
            .expect("the dispatch ran");
            if let Some(sent) = outcome.sent {
                sent.run().await;
            }
        });
        started_rx
            .await
            .expect("the dispatch started before the handler was cancelled");
        handler.abort();
        let _ = handler.await;
        gate_tx
            .send(())
            .expect("the blocking dispatch is still waiting");
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("the release ran after the handler was cancelled")
            .expect("the release sent its signal");
    }
}
