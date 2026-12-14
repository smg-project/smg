//! The worker host's test helpers that the stock controller's cases read.

use super::KvTables;
pub(crate) use super::{
    found::tests::{processing, PREPARED},
    membership_writer::tests::{
        check_encode, check_event_signal, check_expectations, check_guard, check_health_scope,
        check_maker, check_one_row, check_provider, check_rank_rows, check_references,
        check_vision, check_window, FindOne, HolderDoor, Rows, StoreDoor,
    },
    objects::tests::{
        lay_standing, on_let_go, stand, stored_chain, stored_state_group, JournaledReplica,
    },
};

/// Writes `size` as `model`'s block size of record in `tables`, as a
/// registration writes it. With no size it drops the size of record, as the
/// end of the model's last events subscription does.
pub(crate) fn block_size_of_record(tables: &KvTables, model: &str, size: Option<u32>) {
    match size {
        Some(size) => tables.set_block_size(model, size),
        None => tables.forget_block_size(model),
    }
}
