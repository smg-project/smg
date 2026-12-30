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

const REAPER_TICK: Duration = Duration::from_millis(20);

/// Failure constructing a [`RdmaExporter`].
#[derive(Debug)]
pub enum RdmaError {
    Nixl(NixlError),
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

/// Registered once; the backing allocation is leaked for the process lifetime, so `base` is stable.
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

struct SlotArena {
    pool: SlotPool,
    _handle: RegistrationHandle,
}

/// Only init and the reaper lock this; the hot path (`export_slice`) must stay agent-free.
struct GatewayRdma {
    agent: Agent,
    // Passed explicitly to register_memory (OptArgs) so the arena gets a UCX/rc rkey:
    // register_memory(None) is fine for TCP (copy) but makes a one-sided rc READ hang.
    backend: Backend,
}

struct ExporterInner {
    cfg: RdmaConfig,
    agent: Mutex<GatewayRdma>,
    arena: SlotArena,
}

/// Construct once per process: each one leaks its arena and spawns a reaper that never exits.
pub struct RdmaExporter {
    inner: Arc<ExporterInner>,
}

impl RdmaExporter {
    /// Build the NIXL agent (UCX backend), register the slot arena, and spawn the reaper.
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

    /// Descriptor: `[magic 8B][slot_addr u64 LE][gen u64 LE][slot_key i64 LE][port u16 LE][ip
    /// utf8]`; on failure returns `Err(bytes)` so the caller sends them inline.
    pub fn export(&self, slot_key: i64, bytes: Vec<u8>) -> Result<Vec<u8>, Vec<u8>> {
        self.export_slice(slot_key, &bytes).ok_or(bytes)
    }

    /// Copies `bytes` into a free arena slot and returns its descriptor; `None` when no listen IP
    /// is set, no slot is free, or the bytes do not fit a slot.
    pub fn export_slice(&self, slot_key: i64, bytes: &[u8]) -> Option<Vec<u8>> {
        let inner = &self.inner;
        if inner.cfg.listen_ip.is_empty() {
            return None;
        }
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
    // The listen thread on a fixed port lets the worker do the metadata exchange; without it the
    // worker's connect hits an ephemeral port and is refused cross-node.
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
    // Leaked as raw memory, never a live Box: the per-slot copies through `base` rely on it.
    let boxed = vec![0u8; total].into_boxed_slice();
    let base = Box::into_raw(boxed) as *mut u8 as usize;
    let region = ArenaRegion { base, size: total };
    let register = || -> Result<RegistrationHandle, NixlError> {
        let guard = agent.lock();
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
            // SAFETY: `base`/`total` are exactly the pointer+length from `Box::into_raw` above and
            // nothing references the buffer yet (registration failed, no slot leased), so dropping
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
