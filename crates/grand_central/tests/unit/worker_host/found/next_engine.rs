use smg_worker::{
    identity::builder::BasicWorkerBuilder,
    worker::{RuntimeType, WorkerSpec},
};

use super::{facts, stated, URL};

/// Another engine that answers at a found worker's address is read for its
/// own runtime, labels and block size. The standing row's go with the engine
/// that stated them.
#[test]
fn a_next_engine_at_the_address_states_its_own_runtime_labels_and_block_size() {
    let mut first = WorkerSpec::new(URL.to_owned());
    first.runtime_type = RuntimeType::Sglang;
    first.kv_block_size = Some(16);
    first.labels.insert("tier".to_owned(), "first".to_owned());
    let standing = facts(&<BasicWorkerBuilder>::from_spec(first).build(), None);
    let mut next = WorkerSpec::new(URL.to_owned());
    next.runtime_type = RuntimeType::Vllm;
    next.labels.insert("zone".to_owned(), "next".to_owned());
    let next = <BasicWorkerBuilder>::from_spec(next).build();

    let written = stated(&next, Some(&standing), None);

    assert_eq!(written.engine_kind, RuntimeType::Vllm.as_str());
    assert_eq!(written.kv_block_size, None);
    assert_eq!(written.labels.get("tier"), None);
    assert_eq!(written.labels.get("zone").map(String::as_str), Some("next"));
}
