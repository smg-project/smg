use std::{sync::Arc, time::Instant};

use smg_worker::identity::basic::Worker;

use super::{found::facts, membership_writer::RowRevision, object::row_status};
use crate::{
    engine::{demands::DemandFacts, view::WireModes},
    store::{
        encoding::EncodeOffer, pairing::PairingDescriptor, HealthPolicy, HttpVersion, Overload,
        Reachability, Registrant, Signals, WorkerFacts, WorkerRow,
    },
};

/// Keep registered models even though the object holds cards: a gateway can refresh cards without
/// writing the row, so [`Self::row`] and [`Self::row_before`] can differ.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RowRemainder {
    pub standing: RowRevision,
    pub maker: Registrant,
    pub admitted_at: Instant,
    pub incarnation: u64,
    pub names_engine: bool,
    pub dp_rank: u16,
    /// The object cannot distinguish an unstated width from one.
    pub dp_size: u16,
    pub wire_modes: WireModes,
    pub engine_kind: String,
    /// Policy times are in milliseconds; objects use whole seconds.
    pub health: HealthPolicy,
    pub overload: Overload,
    /// Without the row, an explicit window equal to the object's default reads back as absent.
    pub drain_settle_secs: Option<u32>,
    pub zone: Option<String>,
    pub pairing: Option<Arc<PairingDescriptor>>,
    pub encode: EncodeOffer,
    pub vision: bool,
    /// The engine's admission window. The object reads its own from a label.
    pub max_running: Option<u32>,
    /// The object's priority is unsigned.
    pub priority: i32,
    pub reachable_from: Reachability,
    pub signals: Signals,
    pub demand_facts: DemandFacts<()>,
    pub http_version: HttpVersion,
    /// The controller's runtime and transport number on followed rows, zero otherwise.
    pub wire_number: u32,
    pub models: Box<[String]>,
}

impl RowRemainder {
    /// Destructure exhaustively so each new fact requires a choice of where to keep it.
    pub(super) fn of(row: &WorkerRow) -> Self {
        let WorkerRow {
            id,
            facts,
            status: _,
            overloaded: _,
            revision,
            admitted_at,
            maker,
        } = row;
        let WorkerFacts {
            key: _,
            engine,
            incarnation,
            role: _,
            wire_modes,
            engine_kind,
            models,
            dp_rank,
            dp_size,
            labels: _,
            zone,
            pairing,
            encode,
            vision,
            max_running,
            kv_block_size: _,
            bootstrap_port: _,
            priority,
            reachable_from,
            signals,
            health,
            overload,
            drain_settle_secs,
            demand_facts,
            http_version,
            wire_number,
        } = facts;
        Self {
            standing: RowRevision {
                row: *id,
                revision: *revision,
            },
            maker: maker.clone(),
            admitted_at: *admitted_at,
            incarnation: *incarnation,
            names_engine: !engine.is_empty(),
            dp_rank: *dp_rank,
            dp_size: *dp_size,
            wire_modes: *wire_modes,
            engine_kind: engine_kind.clone(),
            health: *health,
            overload: *overload,
            drain_settle_secs: *drain_settle_secs,
            zone: zone.clone(),
            pairing: pairing.clone(),
            encode: encode.clone(),
            vision: *vision,
            max_running: *max_running,
            priority: *priority,
            reachable_from: *reachable_from,
            signals: *signals,
            demand_facts: *demand_facts,
            http_version: *http_version,
            wire_number: *wire_number,
            models: models.as_slice().into(),
        }
    }

    pub(super) fn row(&self, worker: &dyn Worker) -> WorkerRow {
        let Self {
            standing,
            maker,
            admitted_at,
            incarnation,
            names_engine,
            dp_rank,
            dp_size,
            wire_modes,
            engine_kind,
            health,
            overload,
            drain_settle_secs,
            zone,
            pairing,
            encode,
            vision,
            max_running,
            priority,
            reachable_from,
            signals,
            demand_facts,
            http_version,
            wire_number,
            models: _,
        } = self;
        let held = facts(worker, None);
        WorkerRow {
            id: standing.row,
            facts: WorkerFacts {
                key: held.key,
                engine: if *names_engine {
                    held.engine
                } else {
                    String::new()
                },
                incarnation: *incarnation,
                role: held.role,
                wire_modes: *wire_modes,
                engine_kind: engine_kind.clone(),
                models: held.models,
                dp_rank: *dp_rank,
                dp_size: *dp_size,
                labels: held.labels,
                zone: zone.clone(),
                pairing: pairing.clone(),
                encode: encode.clone(),
                vision: *vision,
                max_running: *max_running,
                kv_block_size: held.kv_block_size,
                bootstrap_port: held.bootstrap_port,
                priority: *priority,
                reachable_from: *reachable_from,
                signals: *signals,
                health: *health,
                overload: *overload,
                drain_settle_secs: *drain_settle_secs,
                demand_facts: *demand_facts,
                http_version: *http_version,
                wire_number: *wire_number,
            },
            status: row_status(worker.status()),
            overloaded: worker.is_overloaded(),
            revision: standing.revision,
            admitted_at: *admitted_at,
            maker: maker.clone(),
        }
    }

    /// The row a write hands the store as before: its registered models, not a card refresh's.
    pub(super) fn row_before(&self, worker: &dyn Worker) -> WorkerRow {
        let mut row = self.row(worker);
        row.facts.models = self.models.to_vec();
        row
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/remainder/tests.rs"]
mod tests;
