//! EPD RDMA pixel transport (see the crate docs). On the inline path, serializing the large
//! pixel buffer burns gateway CPU and starves the encode worker's GPU; this transport removes
//! that bottleneck.
//!
//! One host-DRAM arena is registered with NIXL once at [`RdmaExporter::new`] and divided into
//! fixed slots. Per image the hot path only leases a free slot, frames the pixels as
//! `[gen u64][pixels][gen u64]` and ships the descriptor documented on [`RdmaExporter::export`].
//! There is no per-image register_memory and no growing agent metadata.
//!
//! The worker fetches the gateway's fixed metadata once, then READs slot offsets into its own
//! pre-registered landing pool. The transfer notif is tagged with the slot key; the reaper
//! consumes it to free the slot (a TTL sweep is the lost-notif net).

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use nixl_sys::{
    Agent, AgentConfig, Backend, MemType, MemoryRegion, NixlDescriptor, NixlError, NotificationMap,
    OptArgs, RegistrationHandle,
};
use parking_lot::Mutex;
use tracing::debug;

use crate::{slot_pool::SlotPool, RdmaConfig, DESCRIPTOR_MAGIC, GEN_BYTES};

/// Reaper poll interval.
const REAPER_TICK: Duration = Duration::from_millis(20);

/// Failure constructing a [`RdmaExporter`].
#[derive(Debug)]
pub enum RdmaError {
    /// NIXL agent init or arena registration failed.
    Nixl(NixlError),
    /// The reaper thread could not be spawned. Without it leased slots are never reclaimed and
    /// the pool exhausts, so the gateway must fall back to inline.
    Reaper(std::io::Error),
}

impl std::fmt::Display for RdmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RdmaError::Nixl(e) => write!(f, "RDMA exporter init failed: {e:?}"),
            RdmaError::Reaper(e) => write!(f, "RDMA reaper thread spawn failed: {e}"),
        }
    }
}

impl std::error::Error for RdmaError {}

impl From<NixlError> for RdmaError {
    fn from(e: NixlError) -> Self {
        RdmaError::Nixl(e)
    }
}

/// NIXL descriptor over the pre-registered arena (host DRAM). Registered once; the backing
/// allocation is leaked for the process lifetime, so `base` is stable.
#[derive(Debug)]
struct ArenaRegion {
    base: usize,
    size: usize,
}

impl MemoryRegion for ArenaRegion {
    #[expect(
        unsafe_code,
        reason = "NIXL MemoryRegion trait method is unsafe; body only reinterprets the stored base address as a pointer"
    )]
    unsafe fn as_ptr(&self) -> *const u8 {
        self.base as *const u8
    }
    fn size(&self) -> usize {
        self.size
    }
}

impl NixlDescriptor for ArenaRegion {
    fn mem_type(&self) -> MemType {
        MemType::Dram
    }
    fn device_id(&self) -> u64 {
        0
    }
}

/// The [`SlotPool`] plus the NIXL registration that keeps its memory pinned for the worker's READ.
struct SlotArena {
    pool: SlotPool,
    /// Held so the registration lives as long as the arena.
    _handle: RegistrationHandle,
}

/// Gateway NIXL agent (one per exporter). Only init (register the arena) and the reaper (drain
/// notifs) touch it; the hot path is agent-free, so a coarse Mutex does not contend with it.
struct GatewayRdma {
    agent: Agent,
    // Passed explicitly to register_memory (OptArgs) so the arena gets a UCX/rc rkey:
    // register_memory(None) is fine for TCP (copy) but makes a one-sided rc READ hang.
    backend: Backend,
}

/// State shared by the hot path and the detached reaper, which keeps it alive via the `Arc`.
struct ExporterInner {
    cfg: RdmaConfig,
    agent: Mutex<GatewayRdma>,
    arena: SlotArena,
}

/// Stages pixel buffers in a pre-registered NIXL arena for the worker's one-sided RDMA READ.
/// Construct once per process via [`RdmaExporter::new`].
pub struct RdmaExporter {
    inner: Arc<ExporterInner>,
}

impl RdmaExporter {
    /// Build the NIXL agent (UCX backend), register the slot arena, and spawn the reaper.
    /// Returns `Err` if NIXL init, arena registration or the reaper spawn fails (the gateway
    /// then leaves callers on the inline path).
    pub fn new(cfg: RdmaConfig) -> Result<Self, RdmaError> {
        let gw = init_agent(&cfg)?;
        let agent = Mutex::new(gw);
        let arena = build_arena(&agent, &cfg)?;
        let inner = Arc::new(ExporterInner { cfg, agent, arena });
        spawn_reaper(Arc::clone(&inner)).map_err(RdmaError::Reaper)?;
        debug!(
            slots = inner.cfg.pool_slots,
            slot_bytes = inner.cfg.slot_bytes,
            ttl_s = inner.cfg.slot_ttl.as_secs(),
            "EPD RDMA: gateway NIXL agent + UCX backend up, pixel arena registered"
        );
        Ok(RdmaExporter { inner })
    }

    /// Stage `bytes` (one image's serialized pixel buffer) in an arena slot keyed by `slot_key`
    /// and return the wire descriptor:
    /// `[magic 8B][slot_addr u64 LE][gen u64 LE][slot_key i64 LE][port u16 LE][ip utf8]`.
    /// The worker connects to the listener (ip:port), READs `nbytes + FRAME_OVERHEAD` from
    /// `slot_addr` and re-checks the stamps against `gen`. The slot is freed on the worker's
    /// free-notif or the TTL. On failure (no listener IP, oversized image, or no free slot)
    /// returns `Err(bytes)` so the caller re-attaches them inline.
    pub fn export(&self, slot_key: i64, bytes: Vec<u8>) -> Result<Vec<u8>, Vec<u8>> {
        self.export_slice(slot_key, &bytes).ok_or(bytes)
    }

    /// Stage an immutable byte slice in the slot arena.
    pub fn export_slice(&self, slot_key: i64, bytes: &[u8]) -> Option<Vec<u8>> {
        let inner = &self.inner;
        if inner.cfg.listen_ip.is_empty() {
            // Without a listener IP the cross-node metadata exchange cannot happen.
            return None;
        }
        // An oversized tensor or an exhausted pool leaves the payload inline.
        let (slot, addr, gen) =
            inner
                .arena
                .pool
                .lease_and_write(slot_key, bytes, Instant::now())?;

        let ip = inner.cfg.listen_ip.as_bytes();
        let port = inner.cfg.listen_port;
        let mut descriptor =
            Vec::with_capacity(DESCRIPTOR_MAGIC.len() + 8 + GEN_BYTES + 8 + 2 + ip.len());
        descriptor.extend_from_slice(DESCRIPTOR_MAGIC);
        descriptor.extend_from_slice(&addr.to_le_bytes());
        descriptor.extend_from_slice(&gen.to_le_bytes());
        descriptor.extend_from_slice(&slot_key.to_le_bytes());
        descriptor.extend_from_slice(&port.to_le_bytes());
        descriptor.extend_from_slice(ip);
        debug!(
            slot_key,
            addr, slot, "EPD RDMA: staged pixel slot (listener {}:{})", inner.cfg.listen_ip, port
        );
        Some(descriptor)
    }
}

fn init_agent(cfg: &RdmaConfig) -> Result<GatewayRdma, NixlError> {
    // A listen thread on a fixed port lets the encode worker (initiator) do the bidirectional
    // metadata exchange with this gateway (target); without it the worker's connect hits an
    // ephemeral port and is refused cross-node. enable_prog_thread (default) keeps the UCX
    // worker progressing so one-sided READs complete without our intervention.
    let agent_cfg = AgentConfig {
        enable_listen_thread: true,
        listen_port: i32::from(cfg.listen_port),
        ..Default::default()
    };
    let agent = Agent::new_configured(&cfg.agent_name, &agent_cfg)?;
    let (_mems, params) = agent.get_plugin_params("UCX")?;
    let backend = agent.create_backend("UCX", &params)?;
    Ok(GatewayRdma { agent, backend })
}

fn build_arena(agent: &Mutex<GatewayRdma>, cfg: &RdmaConfig) -> Result<SlotArena, NixlError> {
    let total = cfg.pool_slots.saturating_mul(cfg.slot_bytes);
    // Leaked for the process lifetime: `base` must stay registered and stable, and the agent never
    // shuts down. Holding it as raw memory (not a typed Box) is what makes the per-slot copy
    // through `base` sound.
    let boxed = vec![0u8; total].into_boxed_slice();
    let base = Box::into_raw(boxed) as *mut u8 as usize;
    let region = ArenaRegion { base, size: total };
    let register = || -> Result<RegistrationHandle, NixlError> {
        let guard = agent.lock();
        // Bind to the UCX backend for an rc rkey; without it the worker's READ hangs over rc.
        let mut opt = OptArgs::new()?;
        opt.add_backend(&guard.backend)?;
        guard.agent.register_memory(&region, Some(&opt))
    };
    match register() {
        Ok(handle) => Ok(SlotArena {
            pool: SlotPool::new(base, cfg.slot_bytes, cfg.pool_slots),
            _handle: handle,
        }),
        Err(e) => {
            // Reclaim the arena rather than hold up to `pool_slots * slot_bytes` (2 GiB by
            // default) for the process lifetime while the gateway runs inline.
            // SAFETY: `base`/`total` are exactly the pointer+length produced by the
            // `Box::into_raw` above and nothing else references the buffer yet
            // (registration failed, no slot leased), so reconstructing and dropping
            // the Box is sound.
            #[expect(
                unsafe_code,
                reason = "free the arena leaked via Box::into_raw when NIXL registration fails"
            )]
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    base as *mut u8,
                    total,
                )));
            }
            Err(e)
        }
    }
}

/// Background reaper: drains free-notifs (tag = slot key) to free the leased slot, plus a TTL
/// sweep so a lost notif cannot leak a slot. Runs for the process lifetime. Returns the spawn
/// error so [`RdmaExporter::new`] fails rather than run with a dead reaper.
fn spawn_reaper(inner: Arc<ExporterInner>) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("epd-rdma-reaper".into())
        .spawn(move || loop {
            std::thread::sleep(REAPER_TICK);
            if let Ok(mut notifs) = NotificationMap::new() {
                {
                    let guard = inner.agent.lock();
                    let _ = guard.agent.get_notifications(&mut notifs, None);
                }
                if let Ok(map) = notifs.take_notifs() {
                    for (_agent, tags) in map {
                        for tag in tags {
                            if let Ok(key) = tag.parse::<i64>() {
                                inner.arena.pool.free_slot_key(key);
                            }
                        }
                    }
                }
            }
            // TTL sweep for slots whose READ-notif never arrived. The gateway derives `slot_ttl`
            // to exceed the worker's max hold, so this does not race a live READ.
            let _ = inner
                .arena
                .pool
                .reap_stale(Instant::now(), inner.cfg.slot_ttl);
        })?;
    Ok(())
}
