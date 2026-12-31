//! Mesh-propagated per-worker cache invalidation generations (`cache_gen:{worker_url}`).

use std::{collections::VecDeque, fmt, sync::Arc, time::Duration};

use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use smg_mesh::CrdtNamespace;
use smg_worker::registry::event::WorkerEvent;
use tokio::sync::broadcast::error::RecvError;
use tracing::warn;

use crate::routers::common::snapshot::WorkerRegistry;

pub(crate) const CACHE_GEN_PREFIX: &str = "cache_gen:";
pub type CacheGen = (u64, u64);
const RETIRED_CAP: usize = 4096;
const RECONCILE_INTERVAL: Duration = Duration::from_secs(30);
type PurgeFn = Arc<dyn Fn(&[String]) + Send + Sync>;

#[derive(Default)]
struct State {
    gens: FxHashMap<String, (CacheGen, u64)>,
    retired: VecDeque<(String, u64)>,
    seq: u64,
}

/// Per-worker monotonic `(epoch, writer_hash)` generation propagating flushes and removals.
pub struct WorkerCacheGen {
    ns: Arc<CrdtNamespace>,
    writer: u64,
    workers: Arc<WorkerRegistry>,
    on_purge: PurgeFn,
    purge_gate: RwLock<()>,
    state: Mutex<State>,
}

impl fmt::Debug for WorkerCacheGen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WorkerCacheGen({:?})", self.ns.prefix())
    }
}

fn decode(bytes: &[u8]) -> Option<CacheGen> {
    let v = u128::from_be_bytes(bytes.try_into().ok()?);
    Some(((v >> 64) as u64, v as u64))
}

impl WorkerCacheGen {
    pub fn new(
        ns: Arc<CrdtNamespace>,
        node: &str,
        workers: Arc<WorkerRegistry>,
        on_purge: PurgeFn,
    ) -> Arc<Self> {
        assert_eq!(ns.prefix(), CACHE_GEN_PREFIX);
        assert!(!node.is_empty(), "node_name must not be empty");
        let hash = blake3::hash(node.as_bytes());
        let writer = u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap_or([0; 8]));
        let (purge_gate, state) = (RwLock::new(()), Mutex::default());
        Arc::new(Self {
            ns,
            writer,
            workers,
            on_purge,
            purge_gate,
            state,
        })
    }

    fn put(&self, url: &str, (e, w): CacheGen) {
        let val = ((u128::from(e) << 64) | u128::from(w)).to_be_bytes();
        self.ns.put(&format!("{CACHE_GEN_PREFIX}{url}"), val.into());
    }

    fn record(&self, st: &mut State, url: &str, g: CacheGen, retire: bool) {
        st.seq += 1;
        st.gens.insert(url.to_owned(), (g, st.seq));
        if !retire {
            return;
        }
        st.retired.push_back((url.to_owned(), st.seq));
        while st.retired.len() > RETIRED_CAP {
            if let Some((old, at)) = st.retired.pop_front() {
                if self.workers.get_by_url(&old).is_none()
                    && st.gens.get(&old).is_some_and(|(_, s)| *s == at)
                {
                    st.gens.remove(&old);
                }
            }
        }
    }

    pub fn flush(&self, urls: &[String]) {
        self.bump(urls, false);
    }

    fn bump(&self, urls: &[String], retire: bool) {
        let mut out = Vec::with_capacity(urls.len());
        {
            let _write = self.purge_gate.write();
            (self.on_purge)(urls);
            let mut st = self.state.lock();
            for url in urls {
                let cur = st.gens.get(url).map_or(0, |((e, _), _)| *e);
                let raw = self.ns.get(&format!("{CACHE_GEN_PREFIX}{url}"));
                let stored = raw.as_deref().and_then(decode).map_or(0, |g| g.0);
                let next = (cur.max(stored).saturating_add(1), self.writer);
                self.record(&mut st, url, next, retire);
                out.push((url, next));
            }
        }
        out.into_iter().for_each(|(u, g)| self.put(u, g));
    }

    pub fn apply_remote(&self, url: &str, remote: CacheGen) -> bool {
        let republish = {
            let _write = self.purge_gate.write();
            let cur = self.state.lock().gens.get(url).map_or((0, 0), |(g, _)| *g);
            if remote == cur {
                return false;
            }
            let repub = remote.0 < cur.0 || (remote.0 == cur.0 && cur.1 == self.writer);
            let bumped = (cur.0.saturating_add(1), self.writer);
            let next = if repub { bumped } else { remote };
            (self.on_purge)(&[url.to_owned()]);
            let retire = self.workers.get_by_url(url).is_none();
            self.record(&mut self.state.lock(), url, next, retire);
            repub.then_some(next)
        };
        republish.into_iter().for_each(|g| self.put(url, g));
        true
    }

    fn sync_all(&self) {
        for key in self.ns.keys("") {
            if let (Some(url), Some(b)) = (key.strip_prefix(CACHE_GEN_PREFIX), self.ns.get(&key)) {
                if let Some(g) = decode(&b) {
                    self.apply_remote(url, g);
                }
            }
        }
    }

    pub fn start(self: &Arc<Self>) {
        let (mut sub, mut ev) = (self.ns.subscribe(""), self.workers.subscribe_events());
        self.sync_all();
        let weak = Arc::downgrade(self);
        #[expect(clippy::disallowed_methods, reason = "exits on drop")]
        tokio::spawn(async move {
            let mut reconcile = tokio::time::interval(RECONCILE_INTERVAL);
            reconcile.tick().await;
            loop {
                tokio::select! {
                    msg = sub.receiver.recv() => match msg {
                        Some((k, Some(f))) => if let (Some(t), Some(u), Some(g)) = (
                            weak.upgrade(),
                            k.strip_prefix(CACHE_GEN_PREFIX),
                            f.first().and_then(|b| decode(b)),
                        ) { t.apply_remote(u, g); }
                        Some(_) => {}
                        None => break,
                    },
                    res = ev.recv() => match res {
                        Ok(WorkerEvent::Removed { worker: w, .. }) => if let Some(t) = weak.upgrade() { t.bump(&[w.url().to_owned()], true); }
                        Ok(WorkerEvent::Replaced { old, new, .. }) if old.url() != new.url() => if let Some(t) = weak.upgrade() { t.bump(&[old.url().to_owned()], true); }
                        Err(RecvError::Lagged(n)) => warn!(lagged = n, "cache_gen lagged"),
                        Err(RecvError::Closed) => break,
                        Ok(_) => {}
                    },
                    _ = reconcile.tick() => if let Some(t) = weak.upgrade() { t.sync_all(); } else { break },
                }
            }
        });
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mesh/adapters/cache_gen/tests.rs"]
mod tests;
