use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_data_connector::{
    create_storage, ConversationItemId, ConversationItemStorageError, HistoryBackend,
    NewConversationItem, StorageFactoryConfig,
};
use wasmtime::{Instance, Module, Trap, TypedFunc};

use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The hook compiles any component; the epoch tests drive its engine and
/// stores directly.
const EMPTY_COMPONENT: &[u8] = b"(component)";

/// A core module whose `spin` export loops `n` times. Every iteration
/// checks the epoch, so a call traps once its store's deadline has passed.
const SPIN_WAT: &str = r#"
        (module
            (func (export "spin") (param $n i32)
                (loop $again
                    (br_if $again
                        (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))))
    "#;

fn spinner<T: 'static>(
    store: &mut Store<T>,
    module: &Module,
) -> wasmtime::Result<TypedFunc<i32, ()>> {
    Instance::new(&mut *store, module, &[])?.get_typed_func(&mut *store, "spin")
}

#[test]
fn deadline_ticks_counts_the_budget_in_whole_ticks() {
    assert_eq!(deadline_ticks(CALL_BUDGET_MS, EPOCH_INTERVAL_MS), 50);
    assert_eq!(deadline_ticks(5_099, 100), 50);
    // A budget shorter than a tick still gets one tick.
    assert_eq!(deadline_ticks(50, 100), 1);
}

/// Every store of the hook counts its deadline on the one epoch of the
/// hook's engine, so ticks are shared: a tick that lands right after a
/// call's store is created must not use up that call's budget.
#[test]
fn a_store_keeps_its_budget_when_the_epoch_ticks() -> TestResult {
    let hook = WasmStorageHook::new(EMPTY_COMPONENT)?;
    let module = Module::new(&hook.engine, SPIN_WAT)?;

    let mut store = hook.new_store();
    hook.engine.increment_epoch();
    let outcome = spinner(&mut store, &module)?.call(&mut store, 1_000);
    assert!(outcome.is_ok(), "one tick ended the call: {outcome:?}");
    Ok(())
}

#[test]
fn a_store_runs_out_once_its_budget_has_ticked_by() -> TestResult {
    let hook = WasmStorageHook::new(EMPTY_COMPONENT)?;
    let module = Module::new(&hook.engine, SPIN_WAT)?;

    let mut store = hook.new_store();
    for _ in 0..deadline_ticks(CALL_BUDGET_MS, EPOCH_INTERVAL_MS) {
        hook.engine.increment_epoch();
    }
    let trap = spinner(&mut store, &module)?
        .call(&mut store, 1_000)
        .expect_err("a call past its budget must be interrupted");
    assert_eq!(trap.downcast_ref::<Trap>(), Some(&Trap::Interrupt));
    Ok(())
}

#[test]
fn the_hook_ticks_its_engine_until_it_is_dropped() -> TestResult {
    let hook = WasmStorageHook::new(EMPTY_COMPONENT)?;
    let engine = hook.engine.clone();
    let module = Module::new(&engine, SPIN_WAT)?;

    // While the hook lives, its engine's epoch advances with no call
    // driving it: a store one tick from its deadline runs out.
    let mut store = Store::new(&engine, ());
    store.set_epoch_deadline(1);
    let spin = spinner(&mut store, &module)?;
    let started = Instant::now();
    let trap = loop {
        match spin.call(&mut store, 1_000) {
            Err(trap) => break trap,
            Ok(()) => {
                assert!(
                    started.elapsed() < Duration::from_secs(5),
                    "the hook's engine did not tick within 5 s"
                );
                thread::sleep(Duration::from_millis(10));
            }
        }
    };
    assert_eq!(trap.downcast_ref::<Trap>(), Some(&Trap::Interrupt));

    // Once the hook is dropped, the epoch stands still.
    drop(hook);
    let mut store = Store::new(&engine, ());
    store.set_epoch_deadline(1);
    thread::sleep(Duration::from_millis(500));
    let outcome = spinner(&mut store, &module)?.call(&mut store, 1_000);
    assert!(
        outcome.is_ok(),
        "the epoch ticked after the drop: {outcome:?}"
    );
    Ok(())
}

#[test]
fn operation_conversion_round_trips() {
    let ops = [
        StorageOperation::CreateConversation,
        StorageOperation::GetConversation,
        StorageOperation::UpdateConversation,
        StorageOperation::DeleteConversation,
        StorageOperation::CreateItem,
        StorageOperation::CreateItems,
        StorageOperation::LinkItem,
        StorageOperation::LinkItems,
        StorageOperation::ListItems,
        StorageOperation::GetItem,
        StorageOperation::IsItemLinked,
        StorageOperation::DeleteItem,
        StorageOperation::StoreResponse,
        StorageOperation::GetResponse,
        StorageOperation::DeleteResponse,
        StorageOperation::GetResponseChain,
        StorageOperation::ListIdentifierResponses,
        StorageOperation::DeleteIdentifierResponses,
    ];
    // Verify all variants convert without panic
    for op in ops {
        let _ = to_wit_operation(op);
    }
}

#[test]
fn context_conversion_none_returns_empty() {
    let entries = to_wit_context(None);
    assert!(entries.is_empty());
}

#[test]
fn context_conversion_preserves_entries() {
    let mut data = HashMap::new();
    data.insert("tenant_id".to_string(), "abc".to_string());
    data.insert("user".to_string(), "bob".to_string());
    let ctx = RequestContext::with_data(data);
    let entries = to_wit_context(Some(&ctx));
    assert_eq!(entries.len(), 2);
    let map: HashMap<_, _> = entries
        .iter()
        .map(|e| (e.key.as_str(), e.value.as_str()))
        .collect();
    assert_eq!(map["tenant_id"], "abc");
    assert_eq!(map["user"], "bob");
}

#[test]
fn extra_columns_round_trip() {
    let mut extra = ExtraColumns::new();
    extra.insert("col_a".to_string(), Value::String("val_a".to_string()));
    extra.insert("col_b".to_string(), Value::Number(42.into()));

    let wit = to_wit_extra_columns(&extra);
    assert_eq!(wit.len(), 2);

    let back = from_wit_extra_columns(wit);
    assert_eq!(back.len(), 2);
    assert_eq!(back["col_a"], Value::String("val_a".to_string()));
    // Numeric values become their string representation
    assert_eq!(back["col_b"], Value::String("42".to_string()));
}

#[test]
fn invalid_wasm_bytes_returns_error() {
    let result = WasmStorageHook::new(b"not a valid wasm component");
    assert!(result.is_err());
    let err = result.err().unwrap();
    assert!(err.contains("component compilation failed"), "got: {err}");
}

/// A component that links and runs: it exports the hook's two interfaces and
/// answers every call with nothing (`before` continues with no extra column,
/// `after` returns none). Both functions return address 0, which stays zero:
/// `cabi_realloc` hands out the memory behind the first kibibyte, and grows
/// the memory to hold what it hands out, as a guest's allocator does.
const QUIET_GUEST: &[u8] = br#"
    (component
        (core module $guest
            (memory (export "memory") 1)
            (global $next (mut i32) (i32.const 1024))
            (func (export "cabi_realloc")
                (param i32 i32) (param $align i32) (param $size i32) (result i32)
                (local $at i32)
                (local.set $at
                    (i32.and
                        (i32.add (global.get $next) (i32.sub (local.get $align) (i32.const 1)))
                        (i32.sub (i32.const 0) (local.get $align))))
                (global.set $next (i32.add (local.get $at) (local.get $size)))
                (if (i32.gt_u (global.get $next) (i32.shl (memory.size) (i32.const 16)))
                    (then
                        (drop (memory.grow
                            (i32.sub
                                (i32.shr_u (i32.add (global.get $next) (i32.const 0xffff))
                                    (i32.const 16))
                                (memory.size))))))
                (local.get $at))
            (func (export "before") (param i32 i32 i32 i32 i32) (result i32)
                (i32.const 0))
            (func (export "after") (param i32 i32 i32 i32 i32 i32 i32 i32 i32) (result i32)
                (i32.const 0)))
        (core instance $instance (instantiate $guest))

        (component $types
            (type $context_entry (record (field "key" string) (field "value" string)))
            (export "context-entry" (type $context_entry))
            (type $operation (enum
                "create-conversation" "get-conversation" "update-conversation"
                "delete-conversation" "create-item" "create-items" "link-item" "link-items"
                "list-items" "get-item" "is-item-linked" "delete-item" "store-response"
                "get-response" "delete-response" "get-response-chain"
                "list-identifier-responses" "delete-identifier-responses"))
            (export "operation" (type $operation))
            (type $extra_column (record (field "name" string) (field "value" string)))
            (export $extra_column_named "extra-column" (type $extra_column))
            (type $before_result
                (variant (case "do-continue" (list $extra_column_named)) (case "reject" string)))
            (export "before-result" (type $before_result)))
        (instance $types_instance (instantiate $types))
        (export $shared "smg:storage/storage-hook-types" (instance $types_instance))
        (alias export $shared "context-entry" (type $context_entry))
        (alias export $shared "operation" (type $operation))
        (alias export $shared "extra-column" (type $extra_column))
        (alias export $shared "before-result" (type $before_result))

        (type $before_type (func
            (param "op" $operation) (param "context" (list $context_entry))
            (param "payload" string)
            (result $before_result)))
        (func $before (type $before_type)
            (canon lift (core func $instance "before")
                (memory (core memory $instance "memory"))
                (realloc (core func $instance "cabi_realloc"))))
        (instance $before_instance (export "before" (func $before)))
        (export "smg:storage/storage-hook-before" (instance $before_instance))

        (type $after_type (func
            (param "op" $operation) (param "context" (list $context_entry))
            (param "payload" string) (param "result-json" string)
            (param "extra" (list $extra_column))
            (result (list $extra_column))))
        (func $after (type $after_type)
            (canon lift (core func $instance "after")
                (memory (core memory $instance "memory"))
                (realloc (core func $instance "cabi_realloc"))))
        (instance $after_instance (export "after" (func $after)))
        (export "smg:storage/storage-hook-after" (instance $after_instance)))
"#;

#[tokio::test]
async fn a_hook_links_its_component_once_for_any_number_of_calls() -> TestResult {
    let linked_at_first = LINK_PASSES.get();
    let hook = WasmStorageHook::new(QUIET_GUEST)?;
    let no_columns = ExtraColumns::default();

    for _ in 0..3 {
        let before = hook
            .before(StorageOperation::StoreResponse, None, &Value::Null)
            .await;
        assert!(
            matches!(before, Ok(BeforeHookResult::Continue(ref columns)) if columns.is_empty())
        );
        let after = hook
            .after(
                StorageOperation::StoreResponse,
                None,
                &Value::Null,
                &Value::Null,
                &no_columns,
            )
            .await;
        assert!(matches!(after, Ok(ref columns) if columns.is_empty()));
    }

    // The one pass is that of `new`: none of the six calls linked again.
    assert_eq!(LINK_PASSES.get() - linked_at_first, 1);
    Ok(())
}

/// A guest built against the interface before `create-items` (the quiet
/// guest with the 17 operations it had then) links by its export names, but
/// no call of it could pass the type check: it is refused at once, and the
/// error says to rebuild it.
#[test]
fn a_guest_of_another_interface_version_is_refused_at_load() -> TestResult {
    let earlier = std::str::from_utf8(QUIET_GUEST)?.replace(" \"create-items\"", "");
    let refused = WasmStorageHook::new(earlier.as_bytes())
        .err()
        .ok_or("a guest of the earlier interface was accepted")?;
    assert!(
        refused.contains("names 17 operations, this one 18") && refused.contains("rebuild it"),
        "{refused}"
    );
    Ok(())
}

/// A batch of items the guest's memory cannot hold is refused; the same
/// payload as one item is not.
#[tokio::test]
async fn a_batch_the_guest_cannot_hold_is_refused() -> TestResult {
    let hook = WasmStorageHook::new(QUIET_GUEST)?;
    let past_the_limit = Value::String("x".repeat(11 * 1024 * 1024));

    let batch = hook
        .before(StorageOperation::CreateItems, None, &past_the_limit)
        .await;
    assert!(
        matches!(batch, Ok(BeforeHookResult::Reject(ref reason)) if reason.contains("smaller batches")),
        "{batch:?}"
    );
    let item = hook
        .before(StorageOperation::CreateItem, None, &past_the_limit)
        .await;
    assert!(matches!(item, Err(HookError::Internal(_))), "{item:?}");
    Ok(())
}

/// Through the storage the gateway builds: a batch whose items the guest takes
/// one by one, but not together, writes none of them; each created alone is
/// written, and a batch the guest can hold goes through.
#[tokio::test]
async fn a_batch_the_guest_cannot_hold_writes_none_of_its_items() -> TestResult {
    let hook: Arc<dyn StorageHook> = Arc::new(WasmStorageHook::new(QUIET_GUEST)?);
    let items = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Memory,
        oracle: None,
        postgres: None,
        redis: None,
        memory: None,
        hook: Some(hook),
    })
    .await?
    .conversation_item_storage;
    // About 4 MB an item: one fits the guest's 10 MiB, three do not.
    let item = |n: usize, bytes: usize| NewConversationItem {
        id: Some(ConversationItemId::from(format!("msg_{n}"))),
        response_id: None,
        item_type: "message".to_string(),
        role: Some("user".to_string()),
        content: Value::String("x".repeat(bytes)),
        status: Some("completed".to_string()),
        tenant: None,
    };

    let refused = items
        .create_items((0..3).map(|n| item(n, 4_000_000)).collect())
        .await
        .err();
    assert_eq!(
        items.stored_record_count(),
        Some(0),
        "the store was not called"
    );
    assert!(
        matches!(refused, Some(ConversationItemStorageError::Rejected(ref reason)) if reason.contains("smaller batches")),
        "{refused:?}"
    );

    for n in 0..3 {
        items.create_item(item(n, 4_000_000)).await?;
    }
    items.create_items(vec![item(3, 16)]).await?;
    assert_eq!(items.stored_record_count(), Some(4));
    Ok(())
}

#[tokio::test]
async fn a_component_that_does_not_link_fails_every_call_with_the_reason() -> TestResult {
    // `new` takes a component with no hook export: the epoch tests rely on it.
    let hook = WasmStorageHook::new(EMPTY_COMPONENT)?;

    // The reason, in the words of the bindings' own one-step instantiation.
    let component = Component::new(&hook.engine, EMPTY_COMPONENT).map_err(|e| e.to_string())?;
    let mut linker = Linker::<StorageHookWasiState>::new(&hook.engine);
    wasmtime_wasi::p2::add_to_linker_async(&mut linker).map_err(|e| e.to_string())?;
    let mut store = hook.new_store();
    let reason = match StorageHookBindings::instantiate_async(&mut store, &component, &linker).await
    {
        Ok(_) => return Err("a component with no hook export linked".into()),
        Err(e) => format!("WASM instantiation failed: {e}"),
    };

    let no_columns = ExtraColumns::default();
    for _ in 0..2 {
        let before = hook
            .before(StorageOperation::GetResponse, None, &Value::Null)
            .await;
        assert!(matches!(before, Err(HookError::Internal(ref told)) if *told == reason));
        let after = hook
            .after(
                StorageOperation::GetResponse,
                None,
                &Value::Null,
                &Value::Null,
                &no_columns,
            )
            .await;
        assert!(matches!(after, Err(HookError::Internal(ref told)) if *told == reason));
    }
    Ok(())
}
