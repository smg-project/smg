//! WASM-based storage hook bridge.
//!
//! Wraps a compiled WASM component that exports the `storage-hook` world
//! into a [`StorageHook`] implementation, allowing WASM guests to intercept
//! storage operations with custom before/after logic.

use std::{
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::Duration,
};

use async_trait::async_trait;
use serde_json::Value;
use smg_data_connector::{
    context::RequestContext,
    hooks::{BeforeHookResult, ExtraColumns, HookError, StorageHook, StorageOperation},
};
use wasmtime::{
    component::{
        types::{ComponentItem, Type},
        wit_parser::{Resolve, TypeDefKind},
        Component, Linker, ResourceTable,
    },
    Config, Engine, ResourceLimiter, Store, StoreLimitsBuilder,
};
use wasmtime_wasi::{WasiCtx, WasiCtxView, WasiView};

use crate::storage_spec::{
    smg::storage::storage_hook_types::{
        BeforeResult as WitBeforeResult, ContextEntry, ExtraColumn, Operation as WitOperation,
    },
    StorageHook as StorageHookBindings, StorageHookPre,
};

/// How often the hook's engine epoch advances: the unit a call's execution
/// budget is counted in.
const EPOCH_INTERVAL_MS: u64 = 100;

/// Execution budget of one `before()`/`after()` call, counted from the moment
/// its store is created, so instantiation is included.
const CALL_BUDGET_MS: u64 = 5_000;

/// The interface the bindings of `storage_spec` are generated from.
const INTERFACE: &str = include_str!("interface/storage/storage-hooks.wit");

/// The export of a guest's `before` hook.
const BEFORE_EXPORT: &str = "smg:storage/storage-hook-before";

/// WASI state for storage hook WASM execution.
struct StorageHookWasiState {
    ctx: WasiCtx,
    table: ResourceTable,
    limits: CallLimits,
}

impl WasiView for StorageHookWasiState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.ctx,
            table: &mut self.table,
        }
    }
}

type StoreLimits = wasmtime::StoreLimits;

/// The limits of one call's store, answered as its [`StoreLimits`] answer
/// them, and whether a growth of the guest's memory failed under them: a
/// call that fails after that could not hold what it was handed.
struct CallLimits {
    limits: StoreLimits,
    memory_refused: bool,
}

impl ResourceLimiter for CallLimits {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        let grows = self.limits.memory_growing(current, desired, maximum);
        if !matches!(grows, Ok(true)) {
            self.memory_refused = true;
        }
        grows
    }

    fn memory_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.memory_refused = true;
        self.limits.memory_grow_failed(error)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        self.limits.table_growing(current, desired, maximum)
    }

    fn table_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.limits.table_grow_failed(error)
    }

    fn instances(&self) -> usize {
        self.limits.instances()
    }

    fn tables(&self) -> usize {
        self.limits.tables()
    }

    fn memories(&self) -> usize {
        self.limits.memories()
    }
}

/// A [`StorageHook`] backed by a WASM component.
///
/// Compiles the WASM component once at construction. Each `before()`/`after()`
/// call instantiates the component in a fresh store, calls the export, and
/// converts the result back to Rust types.
///
/// Every call has the same execution budget of `CALL_BUDGET_MS` (5 s, to
/// within one epoch tick), measured from its own start: neither a slow call nor
/// the number of calls in flight shortens it. A call still running when its
/// budget is spent traps with an interrupt and fails with
/// [`HookError::Internal`].
///
/// A `before()` call on a batch of items (`CreateItems`) that fails because
/// the guest's memory could not grow under its limit answers a rejection,
/// so the hooked wrapper refuses the batch before the store is called.
pub struct WasmStorageHook {
    engine: Engine,
    /// The component linked against the hook's imports, with the exports a
    /// call uses resolved: built once in `new` and instantiated by every
    /// call. `Err` holds why the component does not link; every call fails
    /// with it.
    linked: Result<StorageHookPre<StorageHookWasiState>, String>,
    _epoch_ticker: EpochTicker,
}

impl WasmStorageHook {
    /// Compile a WASM component from bytes and prepare it for execution.
    ///
    /// The bytes must be a valid WASM component (not a core module).
    /// Use `wasm-tools component new` to wrap a core module if needed.
    ///
    /// The component is linked here, once; a call instantiates the result.
    /// A component that compiles but does not link (an import the hook does
    /// not provide, a hook export it lacks) is still accepted: every call
    /// fails with the reason. A component built against another version of
    /// the storage hook interface (its `before` takes an `operation` enum
    /// with other cases) is refused, and the error says to rebuild it: every
    /// call of it would fail the type check of its exports.
    ///
    /// Also starts the thread that advances the engine's epoch every
    /// `EPOCH_INTERVAL_MS` for as long as the hook lives; dropping the hook
    /// stops it.
    pub fn new(wasm_bytes: &[u8]) -> Result<Self, String> {
        let mut config = Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);

        let engine = Engine::new(&config).map_err(|e| format!("engine creation failed: {e}"))?;
        let component = Component::new(&engine, wasm_bytes)
            .map_err(|e| format!("component compilation failed: {e}"))?;
        check_interface(&engine, &component)?;

        let mut linker = Linker::<StorageHookWasiState>::new(&engine);
        wasmtime_wasi::p2::add_to_linker_async(&mut linker)
            .map_err(|e| format!("WASI linker setup failed: {e}"))?;

        let linked = link(&linker, &component);

        let epoch_ticker = EpochTicker::start(engine.clone())
            .map_err(|e| format!("epoch ticker spawn failed: {e}"))?;

        Ok(Self {
            engine,
            linked,
            _epoch_ticker: epoch_ticker,
        })
    }

    /// Create a fresh WASM store with default WASI context, memory limits and
    /// the execution budget of one call.
    fn new_store(&self) -> Store<StorageHookWasiState> {
        let mut builder = WasiCtx::builder();
        let limits = StoreLimitsBuilder::new()
            .memory_size(10 * 1024 * 1024) // 10 MB
            .trap_on_grow_failure(true)
            .build();

        let mut store = Store::new(
            &self.engine,
            StorageHookWasiState {
                ctx: builder.build(),
                table: ResourceTable::new(),
                limits: CallLimits {
                    limits,
                    memory_refused: false,
                },
            },
        );
        store.limiter(|state| &mut state.limits);
        store.set_epoch_deadline(deadline_ticks(CALL_BUDGET_MS, EPOCH_INTERVAL_MS));
        store
    }

    /// Instantiate the component in a fresh store for one call: the store's
    /// epoch deadline is that call's execution budget.
    async fn instantiate(
        &self,
    ) -> Result<(Store<StorageHookWasiState>, StorageHookBindings), HookError> {
        let linked = self
            .linked
            .as_ref()
            .map_err(|e| HookError::Internal(format!("WASM instantiation failed: {e}")))?;
        let mut store = self.new_store();
        let bindings = linked
            .instantiate_async(&mut store)
            .await
            .map_err(|e| HookError::Internal(format!("WASM instantiation failed: {e}")))?;
        Ok((store, bindings))
    }
}

#[cfg(test)]
thread_local! {
    /// How many components this thread has linked: a test reads it around
    /// its own calls.
    static LINK_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Link `component` against the hook's imports and resolve the exports a call
/// uses, so that a call only instantiates. The error is kept as text: the
/// hook tells it at every call.
fn link(
    linker: &Linker<StorageHookWasiState>,
    component: &Component,
) -> Result<StorageHookPre<StorageHookWasiState>, String> {
    #[cfg(test)]
    LINK_PASSES.with(|passes| passes.set(passes.get() + 1));

    linker
        .instantiate_pre(component)
        .and_then(StorageHookPre::new)
        .map_err(|e| e.to_string())
}

/// Refuses a component whose `before` takes an `operation` enum with other
/// cases than this interface's: one built against another version of the
/// interface. Linking looks its exports up by name alone, so such a component
/// links, and the type check of every call's instantiation fails. A component
/// without that export is left to `link`.
fn check_interface(engine: &Engine, component: &Component) -> Result<(), String> {
    let Some(theirs) = guest_operations(engine, component) else {
        return Ok(());
    };
    let ours = interface_operations()?;
    if theirs == ours {
        return Ok(());
    }
    Err(format!(
        "the component was built against another version of the storage hook interface \
         (its `operation` enum names {} operations, this one {}): rebuild it against this \
         version's `storage-hooks.wit`",
        theirs.len(),
        ours.len()
    ))
}

/// The cases of the `operation` enum the component's `before` export takes,
/// in order; `None` where it has no such export.
fn guest_operations(engine: &Engine, component: &Component) -> Option<Vec<String>> {
    let component = component.component_type();
    let ComponentItem::ComponentInstance(before) = component.get_export(engine, BEFORE_EXPORT)?.ty
    else {
        return None;
    };
    let ComponentItem::ComponentFunc(before) = before.get_export(engine, "before")?.ty else {
        return None;
    };
    let (_, Type::Enum(operation)) = before.params().next()? else {
        return None;
    };
    Some(operation.names().map(str::to_string).collect())
}

/// The cases of the `operation` enum of [`INTERFACE`], in order.
fn interface_operations() -> Result<Vec<String>, String> {
    let mut resolve = Resolve::new();
    let package = resolve
        .push_str("storage-hooks.wit", INTERFACE)
        .map_err(|e| format!("the storage hook interface does not parse: {e}"))?;
    let operation = resolve.packages[package]
        .interfaces
        .get("storage-hook-types")
        .and_then(|types| resolve.interfaces[*types].types.get("operation"))
        .map(|operation| &resolve.types[*operation].kind);
    let Some(TypeDefKind::Enum(operation)) = operation else {
        return Err("the storage hook interface has no `operation` enum".to_string());
    };
    Ok(operation
        .cases
        .iter()
        .map(|case| case.name.clone())
        .collect())
}

/// The epoch deadline, in ticks of `interval_ms`, that gives a store
/// `budget_ms` of execution time.
///
/// A deadline counts from the engine's epoch at the moment it is set, and all
/// the hook's stores share that epoch; counting the whole budget in ticks of a
/// steady clock is what keeps each call's budget its own. Never less than one
/// tick: a deadline of zero has already passed.
fn deadline_ticks(budget_ms: u64, interval_ms: u64) -> u64 {
    (budget_ms / interval_ms).max(1)
}

/// Advances an engine's epoch every `EPOCH_INTERVAL_MS` until dropped.
///
/// A plain thread rather than a task: hook calls run guest code on the
/// caller's async workers, and a guest that never yields holds its worker
/// until the interrupt fires, so the clock behind that interrupt must not
/// need a worker itself.
struct EpochTicker {
    stop: mpsc::Sender<()>,
    thread: Option<thread::JoinHandle<()>>,
}

impl EpochTicker {
    fn start(engine: Engine) -> std::io::Result<Self> {
        let (stop, stopped) = mpsc::channel();
        let interval = Duration::from_millis(EPOCH_INTERVAL_MS);
        let thread = thread::Builder::new()
            .name("smg-hook-epoch".to_string())
            .spawn(move || {
                // Times out once per interval; anything else is the stop.
                while let Err(RecvTimeoutError::Timeout) = stopped.recv_timeout(interval) {
                    engine.increment_epoch();
                }
            })?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for EpochTicker {
    fn drop(&mut self) {
        // The thread only ever waits in `recv_timeout`, which returns as soon
        // as the stop arrives, so the join is immediate and no tick lands
        // after the hook is gone.
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

// ── Type conversions ─────────────────────────────────────────────────────

fn to_wit_operation(op: StorageOperation) -> WitOperation {
    match op {
        StorageOperation::CreateConversation => WitOperation::CreateConversation,
        StorageOperation::GetConversation => WitOperation::GetConversation,
        StorageOperation::UpdateConversation => WitOperation::UpdateConversation,
        StorageOperation::DeleteConversation => WitOperation::DeleteConversation,
        StorageOperation::CreateItem => WitOperation::CreateItem,
        StorageOperation::CreateItems => WitOperation::CreateItems,
        StorageOperation::LinkItem => WitOperation::LinkItem,
        StorageOperation::LinkItems => WitOperation::LinkItems,
        StorageOperation::ListItems => WitOperation::ListItems,
        StorageOperation::GetItem => WitOperation::GetItem,
        StorageOperation::IsItemLinked => WitOperation::IsItemLinked,
        StorageOperation::DeleteItem => WitOperation::DeleteItem,
        StorageOperation::StoreResponse => WitOperation::StoreResponse,
        StorageOperation::GetResponse => WitOperation::GetResponse,
        StorageOperation::DeleteResponse => WitOperation::DeleteResponse,
        StorageOperation::GetResponseChain => WitOperation::GetResponseChain,
        StorageOperation::ListIdentifierResponses => WitOperation::ListIdentifierResponses,
        StorageOperation::DeleteIdentifierResponses => WitOperation::DeleteIdentifierResponses,
    }
}

fn to_wit_context(ctx: Option<&RequestContext>) -> Vec<ContextEntry> {
    match ctx {
        Some(rc) => rc
            .data()
            .iter()
            .map(|(k, v)| ContextEntry {
                key: k.clone(),
                value: v.clone(),
            })
            .collect(),
        None => Vec::new(),
    }
}

fn to_wit_extra_columns(extra: &ExtraColumns) -> Vec<ExtraColumn> {
    extra
        .iter()
        .map(|(name, value)| ExtraColumn {
            name: name.clone(),
            value: value_to_string(value),
        })
        .collect()
}

fn from_wit_extra_columns(cols: Vec<ExtraColumn>) -> ExtraColumns {
    cols.into_iter()
        .map(|ec| (ec.name, Value::String(ec.value)))
        .collect()
}

fn value_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

// ── StorageHook implementation ───────────────────────────────────────────

#[async_trait]
impl StorageHook for WasmStorageHook {
    async fn before(
        &self,
        operation: StorageOperation,
        context: Option<&RequestContext>,
        payload: &Value,
    ) -> Result<BeforeHookResult, HookError> {
        let (mut store, bindings) = self.instantiate().await?;

        let wit_op = to_wit_operation(operation);
        let wit_ctx = to_wit_context(context);
        let payload_str = payload.to_string();

        let result = match bindings
            .smg_storage_storage_hook_before()
            .call_before(&mut store, wit_op, &wit_ctx, &payload_str)
            .await
        {
            Ok(result) => result,
            // A batch the guest's memory could not hold is refused.
            Err(_)
                if operation == StorageOperation::CreateItems
                    && store.data().limits.memory_refused =>
            {
                return Ok(BeforeHookResult::Reject(format!(
                    "the storage hook's memory cannot hold a batch of {} bytes: create its \
                     items in smaller batches",
                    payload_str.len()
                )));
            }
            Err(e) => {
                return Err(HookError::Internal(format!(
                    "WASM before() call failed: {e}"
                )))
            }
        };

        match result {
            WitBeforeResult::DoContinue(extra_cols) => Ok(BeforeHookResult::Continue(
                from_wit_extra_columns(extra_cols),
            )),
            WitBeforeResult::Reject(reason) => Ok(BeforeHookResult::Reject(reason)),
        }
    }

    async fn after(
        &self,
        operation: StorageOperation,
        context: Option<&RequestContext>,
        payload: &Value,
        result: &Value,
        extra: &ExtraColumns,
    ) -> Result<ExtraColumns, HookError> {
        let (mut store, bindings) = self.instantiate().await?;

        let wit_op = to_wit_operation(operation);
        let wit_ctx = to_wit_context(context);
        let payload_str = payload.to_string();
        let result_str = result.to_string();
        let wit_extra = to_wit_extra_columns(extra);

        let updated = bindings
            .smg_storage_storage_hook_after()
            .call_after(
                &mut store,
                wit_op,
                &wit_ctx,
                &payload_str,
                &result_str,
                &wit_extra,
            )
            .await
            .map_err(|e| HookError::Internal(format!("WASM after() call failed: {e}")))?;

        Ok(from_wit_extra_columns(updated))
    }
}

#[cfg(test)]
#[path = "../tests/unit/storage_hook/tests.rs"]
mod tests;
