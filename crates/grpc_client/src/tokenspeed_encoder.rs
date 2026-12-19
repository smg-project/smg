//! gRPC client for the TokenSpeed EPD encode service.
//!
//! The gateway calls `encode()` to hand a vision-tower-only worker the
//! preprocessed multimodal tensors for one request; the worker runs the tower
//! and ships the embedding to the paired prefill worker over Mooncake (keyed by
//! `bootstrap_room`). The response only confirms the request was accepted — the
//! embedding transfer happens out of band.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use smg_worker::worker::EngineDial;
use tonic::Request;
use tracing::{debug, warn};

use crate::{
    channel::{checked_key, tls_dial_changes, Channel, Shared, DEFAULT_CONNECT_TIMEOUT},
    BoxedTraceInjector, NoopTraceInjector,
};

/// Process-global cache of channels, keyed by encode-worker endpoint.
///
/// The EPD encode stage dispatches one `Encode` RPC per image per request, so
/// without pooling every call paid a fresh TCP + HTTP/2 (+ TLS) handshake on the
/// request's critical path. A [`Channel`] is cheap to clone and multiplexes
/// concurrent RPCs over a single HTTP/2 connection, so we reuse one channel per
/// endpoint — the same connection reuse the prefill/decode sides already get from
/// their cached per-worker client.
/// A single body is large; several concurrent images to the SAME worker would
/// head-of-line-block on one HTTP/2 connection's write buffer + flow-control
/// credit. So hold a small POOL of independent connections per endpoint and
/// round-robin RPCs across them (independent sockets = independent windows).
///
/// Each connection retains its key, so a key change replaces the pool.
/// The same address and key can serve callers with different live policies.
fn channel_cache() -> &'static Mutex<HashMap<String, Pool>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Pool>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// One endpoint's connections, with the key and the process's dial they
/// were made under.
///
/// The cache is the process's and outlives the host that filled it. A
/// connection keeps the dial it was made with: a pool made under an earlier
/// dial, or before the process required TLS, is not handed out.
struct Pool {
    /// [`tls_dial_changes`] as it stood before the connections were made.
    dial: u64,
    api_key: Option<Arc<str>>,
    channels: Vec<Arc<Shared>>,
}

/// How many independent HTTP/2 connections to keep per encode endpoint.
const ENCODE_CONNS_PER_ENDPOINT: usize = 4;

/// Round-robin cursor over an endpoint's connection pool.
static ENCODE_CONN_CURSOR: AtomicUsize = AtomicUsize::new(0);

#[expect(
    clippy::allow_attributes,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]
pub mod tokenspeed_encoder_proto {
    #![allow(clippy::all, clippy::absolute_paths, unused_qualifications)]
    tonic::include_proto!("tokenspeed.grpc.encoder");
}

/// gRPC client for the TokenSpeed encode worker.
#[derive(Clone)]
pub struct TokenSpeedEncoderClient {
    client: tokenspeed_encoder_proto::token_speed_encoder_client::TokenSpeedEncoderClient<Channel>,
    trace_injector: BoxedTraceInjector,
}

impl TokenSpeedEncoderClient {
    /// A client over a channel of `endpoint`'s cached pool (see `channel_cache`).
    /// A new endpoint's pool is built under the cache lock, of channels that
    /// dial on their first call: built with the lock released, every request
    /// of a burst dialled a pool of its own and dropped it.
    ///
    /// A pool made under another dial of the process is made again here:
    /// the cache outlives the host that set the dial (see `Pool`).
    ///
    /// The pool's channels are bound to no model here. A caller that knows
    /// its worker's models uses [`Self::connect_cached_for`].
    pub async fn connect_cached(
        endpoint: &str,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::connect_cached_with(endpoint, &EngineDial::default()).await
    }

    /// [`Self::connect_cached`] over a pool whose every call sends the
    /// worker's API key of `dial`.
    #[expect(
        clippy::unused_async,
        reason = "a published signature: the body no longer waits"
    )]
    pub async fn connect_cached_with(
        endpoint: &str,
        dial: &EngineDial,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::pooled(endpoint, None, dial)
    }

    /// [`Self::connect_cached_with`] for a worker of `models`: the pool's
    /// channels are bound to them ([`Channel::bind_models`]), as the
    /// worker's engine client is. Under TLS an encoder whose certificate
    /// names another model is then refused at the dial, before a request's
    /// images reach it. A pool bound to other models, or to none, is bound
    /// again here: the worker at an address may come to serve another model.
    pub fn connect_cached_for(
        endpoint: &str,
        models: &[&str],
        dial: &EngineDial,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::pooled(endpoint, Some(models), dial)
    }

    fn pooled(
        endpoint: &str,
        models: Option<&[&str]>,
        dial: &EngineDial,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let key = checked_key(dial)?;
        let channel = |shared: &Arc<Shared>| Channel::from_shared(Arc::clone(shared), dial);
        // Round-robin, so concurrent images spread across the pool's sockets.
        let pick = |pool: &[Arc<Shared>]| {
            channel(&pool[ENCODE_CONN_CURSOR.fetch_add(1, Ordering::Relaxed) % pool.len()])
        };
        // A pool is bound whole, under the cache lock: its first channel
        // says what all of them are bound to.
        let bind = |pool: &[Arc<Shared>]| {
            let Some(models) = models else {
                return;
            };
            let bound = channel(&pool[0])
                .bound_models()
                .is_some_and(|bound| bound.iter().map(String::as_str).eq(models.iter().copied()));
            if !bound {
                for shared in pool {
                    channel(shared).bind_models(models.iter().copied());
                }
            }
        };
        // Read before any channel is made (`tls_dial_changes`).
        let made_under = tls_dial_changes();
        let mut cache = channel_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pool) = cache.get(endpoint) {
            let same_dial = pool.dial == made_under;
            if same_dial && pool.api_key.as_ref() == key {
                bind(&pool.channels);
                return Ok(Self::from_channel(pick(&pool.channels)));
            }
            if !same_dial {
                // Made under another dial of the process: its connections
                // close once the calls in flight on them end.
                cache.remove(endpoint);
            }
        }
        let channels = (0..ENCODE_CONNS_PER_ENDPOINT)
            .map(|_| Shared::unconnected(endpoint, DEFAULT_CONNECT_TIMEOUT, key.map(Arc::as_ref)))
            .collect::<Result<Vec<_>, _>>()?;
        bind(&channels);
        let picked = pick(&channels);
        debug!(
            "pooling {ENCODE_CONNS_PER_ENDPOINT} connections to the TokenSpeed encoder at {}, each dialled on its first call",
            picked.peer()
        );
        let client = Self::from_channel(picked);
        let pool = Pool {
            dial: made_under,
            api_key: key.cloned(),
            channels,
        };
        cache.insert(endpoint.to_string(), pool);
        Ok(client)
    }

    /// Drops `endpoint`'s cached pool, for a worker that left: its
    /// connections close once the calls in flight on them end. Nothing else
    /// removes an entry, so a pool outlived its worker until the process
    /// ended.
    pub fn forget_cached(endpoint: &str) {
        channel_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(endpoint);
    }

    fn from_channel(channel: Channel) -> Self {
        Self {
            client:
                tokenspeed_encoder_proto::token_speed_encoder_client::TokenSpeedEncoderClient::new(
                    channel,
                ),
            trace_injector: Arc::new(NoopTraceInjector),
        }
    }

    /// Trigger the vision tower on a request's multimodal inputs. Returns once
    /// the worker has accepted (enqueued) the request; the embedding then ships
    /// to the prefill peer asynchronously over Mooncake.
    pub async fn encode(
        &self,
        req: tokenspeed_encoder_proto::EncodeRequest,
    ) -> Result<tokenspeed_encoder_proto::EncodeResponse, tonic::Status> {
        let mut client = self.client.clone();
        let mut request = Request::new(req);

        if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
            warn!("Failed to inject trace context: {}", e);
        }

        let response = client.encode(request).await?;
        Ok(response.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_malformed_key_neither_uses_nor_replaces_an_encoder_pool() {
        let endpoint = "grpc://encoder-invalid-key:50051";
        for existing in [None, Some(""), Some("working")] {
            if let Some(key) = existing {
                TokenSpeedEncoderClient::connect_cached_with(
                    endpoint,
                    &EngineDial::for_key(Some(key)),
                )
                .await
                .expect("initial pool");
            }
            let dial = EngineDial::for_key(Some("made-up-key "));
            let refused = TokenSpeedEncoderClient::connect_cached_with(endpoint, &dial)
                .await
                .err()
                .expect("invalid header");
            assert!(!refused.to_string().contains("made-up"));
            let cache = channel_cache().lock().expect("encoder pools");
            let held = cache
                .get(endpoint)
                .map(|pool| pool.api_key.as_deref().unwrap_or_default());
            assert_eq!(held, existing);
        }
        TokenSpeedEncoderClient::forget_cached(endpoint);
    }

    #[tokio::test]
    async fn the_pool_shares_the_workers_key_until_it_changes() {
        let endpoint = "grpc://encoder-key-test:50051";
        let mut previous = None;
        for (key, reuse) in [
            (Some("first"), false),
            (Some("first"), true),
            (Some("second"), false),
            (None, false),
            (Some(""), true),
        ] {
            let dial = EngineDial::for_key(key);
            TokenSpeedEncoderClient::connect_cached_with(endpoint, &dial)
                .await
                .expect("an unconnected pool");
            let pool = {
                let cache = channel_cache().lock().expect("encoder pools");
                let pool = cache.get(endpoint).expect("a cached pool");
                if !reuse {
                    assert_eq!(
                        pool.api_key.as_deref().map(str::as_ptr),
                        dial.api_key().map(str::as_ptr)
                    );
                }
                Arc::clone(&pool.channels[0])
            };
            assert_eq!(
                previous.as_ref().is_some_and(|old| Arc::ptr_eq(old, &pool)),
                reuse
            );
            previous = Some(pool);
        }
        TokenSpeedEncoderClient::forget_cached(endpoint);
    }
}
