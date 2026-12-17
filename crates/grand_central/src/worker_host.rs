//! A replica's worker objects: one object of the worker crate for every row
//! of the membership store that stands, and none beside.
//!
//! The store is the truth of who the workers are. What reads a worker's
//! signals (its loads, its cache events, its health) is the worker crate's
//! and works over that crate's object and registry. This module is the
//! projection between the two. Every writer of a row writes through
//! [`Objects`], which writes the registry:
//! a row arrives and its object is built, a row's
//! facts change and its object is replaced under the same id, a row goes and
//! its object is dropped. A leader and a standby run the same path over the
//! same rows.
//!
//! # The one table
//!
//! [`object()`] reads the table from row to object and [`facts()`] reads it
//! back. Each fact of the row lands in one field of the object, or is not
//! carried:
//!
//! | The row's fact | The object's field |
//! |---|---|
//! | `key` | `url` |
//! | `engine` | `dp_base_url`, the address the object dials, where the row names an engine that is not its key |
//! | `incarnation` | not carried: it is part of the row's id, which the holder keeps beside the object |
//! | `role` | `worker_type`, one to one |
//! | `wire_modes` | `connection_mode`: gRPC where the set holds it, else HTTP, else the host-local wire; an empty set is HTTP |
//! | `engine_kind` | `runtime_type`, as the worker crate parses the name; unspecified where it knows none |
//! | `models` | `models`, one card an id, completed from `labels` as a registration completes one: a `num_labels` count makes at most 4,096 class labels over a row's cards, and a card carries the host's aliases for its model where the host handed them ([`Objects::with_model_aliases`]); no id is the wildcard |
//! | `dp_rank`, `dp_size` | `dp_size` where the width is above one, and `dp_rank` with it unless the row is the engine whole: under its engine's own address at rank 0; else neither |
//! | `labels` | `labels`, less a `kv_connector` label that names a KV connector and a `kv_engine_id` label that names a KV transfer engine id: each is the object's field of the name, as a registration takes it, and [`facts()`] writes the label back. An empty one stays a label. [`facts()`] lays the spec's `pairing_protocol` and its `constrained_decoding` under the labels of those names too, each over a label of the name |
//! | `kv_block_size` | `kv_block_size` |
//! | `bootstrap_port` | `bootstrap_port` |
//! | `health` | the health checks: the two thresholds, the interval and the timeout in whole seconds, the checks off where the policy's probes are |
//! | `drain_settle_secs` | the checks' drain window, where the row states one; else the object's default |
//! | `http_version` | the object's HTTP client and its `http2` word, under a holder whose host handed it clients built for HTTP/2 upstreams ([`Objects::with_http_clients`]): the prior-knowledge client where the row states HTTP/2 on a clear-text URL, else the client of HTTP/1.1. [`facts()`] keeps the standing row's: the object holds the version its own host dials by. A controller's own door states what its registration's probes found |
//! | `signals`, `reachable_from` | not carried: the object has no field for them, and a collector reads them of the row by the id the holder keeps. A host that is no gateway has the object of a row one gateway alone reaches built with its checks off ([`Objects::with_host_local_unchecked`]) |
//! | `zone`, `priority` | not carried: a decision's facts, read of the store's rows and never of an object |
//! | `max_running` | `running_window`, saturated to `u16::MAX` where no window label names a count; `facts()` keeps the standing row's |
//! | `encode` | not carried to the object: a decision's fact, read of the store's rows. [`facts()`] takes an encoder's and a prefill's of the worker's own parts, as a gateway's own selection reads a worker: the form of its runtime, the role its labels state on a connector, whether it takes an item's references, and under a prepared input its contract. The standing row has no word in it. A worker of another role keeps the standing row's |
//! | `vision` | not carried to the object: a decision's fact, which the holder keeps beside the object and lends with each list (`Objects::lent`). [`facts()`] takes it of the worker's `supports_vision` label, as a gateway's own selection reads that label: no images where the label says `false`, images for any other value and for no label. The standing row has no word in it |
//! | `demand_facts` | not carried to the object: a decision's facts, which the holder keeps beside the object and lends with each list (`Objects::lent`). [`facts()`] keeps the standing row's number of the worker's runtime and its way to decide a constraint. It takes whether the worker processes media by reference, and whether by its registering host's own pipeline, of the worker crate's rule over the worker's runtime, its wire and its `mm_processor` label, as a gateway's own selection reads them: the standing row has no word in either. The block's context window goes a third way. A worker on the gRPC wire whose cards each state a window above zero states the widest over the standing row's, and a replacement by id states the worker's alone ([`Over::Replaced`]). The cards of the object a holder builds of a row state the window its labels name, where they name one: that window is not the row's, which the row keeps |
//! | `pairing` | not carried to the object: a decision's fact, read of the store's rows. The object derives its own at its build ([`pairing_descriptor`] reads it). [`facts()`] keeps the standing row's, and so does the controller's door, whose log carries none. A row that states none pairs by its object's own, so [`facts()`] lays the pairing facts a worker's spec holds among the row's labels. Every row pairs by the prepared-input contract its object states, whatever its descriptor states |
//! | `overload` | not carried to the object by a holder built with no thresholds: nothing judges its workers. Under a host whose own load monitor judges it ([`Objects::with_overload_thresholds`]), the object's thresholds: the row's own, each over the host's default for its signal, the usage as a ratio. A row of the external runtime takes no default, and no row takes one while the host's document switches it off ([`Objects::state_overload_switch`]). [`facts()`] states the thresholds of the object's own registration over the standing row's. A replacement by id states them whole: one it leaves out is cleared ([`Over::Replaced`]) |
//!
//! No fact of a row lands in the other fields of a worker's spec, and a
//! row's object holds each at the worker crate's default: `provider`,
//! `priority`, `cost`, `kv_role`, `pairing_protocol`,
//! `constrained_decoding`, `max_connection_attempts`,
//! `load_monitor_interval_secs`, `multimodal_tensor_transport`,
//! `multimodal_shm_min_bytes`, `zmq_handshake_address`, and the spec's own
//! partial overrides `health`, `http_pool` and `resilience`. A value a row
//! states as a label of such a field's name stays a label, for what reads
//! the label. `bootstrap_host` is no fact of a row either: the worker crate
//! derives it at the object's build, from its address where its wire
//! carries a host.
//!
//! One of these facts can move behind an object's build: the KV transfer
//! engine id in force on it, which a host's health loop reads again of an
//! engine that came back. [`facts()`] reads the id in force. On a replica
//! that leads, [`HealthAdapter`] has the row written again where the id
//! left the one the object was built with, ahead of the status the same
//! probe gives, and the object laid in its place is built with it. The
//! engine's own word stands over a label an operator wrote. A registration
//! that stays in the row's life and states no such label keeps the row's.
//! Each door states it, as it states a row's stream and its life: the
//! host's own, and a served controller's registration call.
//!
//! A new object starts at its row's status. A replacement takes the
//! standing object's running state, including its status. From there an
//! object's status leads its row's: a host writes a status on the object,
//! by its connect signal and its drain ([`Objects::connect_row`],
//! [`Objects::drain_row`]) and by its health driver ([`HealthAdapter`]),
//! and the store is told. A status written into the store's table alone
//! does not move the object.
//! The id and the revision stand beside the object in the
//! holder ([`RowRevision`]), with every fact of the row the object does not
//! hold as stated: inside the crate the two together state the row
//! (`Objects::row_of`). No credential and no connector is a row's fact. A
//! host hands the holder its connector ([`Objects::with_connector`]). An
//! object takes one key alone: the worker key a controller is started
//! with, on the rows its own discovery made. A host can hand the holder
//! its own HTTP clients too ([`Objects::with_http_clients`]): each object
//! that dials over HTTP takes its client there, and a client certificate
//! the host built them with reaches every such worker. A host can hand the
//! holder its own breaker settings as well
//! ([`Objects::with_circuit_breaker`]): each object is built with them, and
//! on the worker crate's default where the host hands none.
//!
//! # The adapters
//!
//! [`HealthAdapter`] hands a probe's outcome to the registry's own health
//! machine, which moves the object, and tells the store the status that
//! stands on it. A connect signal is written the same way: the object's
//! status leads its row's. The host
//! supplies the [`Lead`] and the term the adapter writes under.
//!
//! [`load_monitor`] is the worker crate's own load monitor over the
//! holder's registry, with no adapter under it. It publishes the workers'
//! reports as its snapshot, which an engine that decides over its host's
//! lists reads, and writes the overload verdict on the objects. A host
//! runs it where its decisions read the snapshot, and writes no load to
//! the store then.
//!
//! [`KvAdapter`] decodes the worker's KV events for the index of the KV
//! tables the host handed the holder ([`KvTables`],
//! [`Objects::with_kv_tables`]), and [`KvHost`] gives each subscription
//! its row. The holder makes a row's lane in the tables where it states
//! the row, and retires it where the row leaves. Every replica
//! runs the adapter over its own streams. The adapter keeps what a row's
//! stream showed of its cache groups, as the gateway's index does. A row
//! above rank 0 of a data-parallel worker gets no feed yet ([`SkipReason`]).
//! The module `kv` names the decode's limits.
//!
//! The stock controller lends its engine the tables' indexes through the
//! engine's own traits: the index the streams write, with no second copy
//! (the module `kv_read`). A worker's number there is its row's place in
//! its model's index, found from the worker's address through the registry
//! and the holder's record beside the object.
//!
//! # The door
//!
//! The host hands out a [`MembershipWriter`] door. The crate holds one: the
//! controller's, for a replica that may lead. It holds none over a store
//! alone.
//!
//! [`registration_into_store`] writes the created workers' rows, and hands
//! each built worker to the door with its write.
//! [`removal_from_store`] marks the selected rows draining, waits for the
//! workers to settle and removes their rows. The steps write the store
//! through the door. [`Objects`] remains the registry's one writer.
//!
//! # What the module does not hold
//!
//! It builds no registry and no engine. The host builds the registry and
//! hands it in, and writes its rows through [`Objects`].
//! [`KvFeed::run`], its follow of the cache events, is a future the host
//! drives. The collector under it starts a task for each worker it streams
//! and ends them at the stop. It names nothing of the controller.

mod found;
mod health;
mod kv;
mod kv_cursor;
mod kv_feed;
#[cfg(feature = "controller")]
mod kv_read;
mod kv_tables;
mod lead;
mod loads;
mod members;
mod membership_writer;
mod object;
mod objects;
#[cfg(feature = "in-process")]
pub(crate) mod reach;
mod remainder;
#[cfg(feature = "controller")]
mod sent_trees;
pub(crate) mod steps;

pub use found::{facts, pairing_descriptor};
#[cfg(feature = "controller")]
pub(crate) use found::{stated, takes_images, unstated_end};
pub use health::HealthAdapter;
pub use kv::{KvAdapter, KvHost, SkipReason};
pub use kv_feed::KvFeed;
#[cfg(feature = "controller")]
pub(crate) use kv_read::EventIndexes;
pub use kv_tables::KvTables;
pub use lead::{Lead, SoleLead};
pub use loads::load_monitor;
#[cfg(feature = "controller")]
pub(crate) use loads::monitor_with_writer;
pub use members::Members;
#[cfg(feature = "in-process")]
pub use members::{EncodeColumns, OpenAdmission};
#[cfg(feature = "controller")]
pub(crate) use membership_writer::{
    asks_events_under, awaits_connect, drain, keep_engine_id, lay, lay_one, lay_ready, stating,
    take, Ready, Stated, Turn,
};
pub use membership_writer::{
    MembershipWriteOutcome, MembershipWriteRefused, MembershipWriter, Over, Precondition, Remover,
    RowRevision,
};
pub use object::object;
#[cfg(feature = "controller")]
pub(crate) use object::{dial_address, runtime, wire_number};
#[cfg(feature = "follower")]
pub(crate) use objects::HeldRows;
pub use objects::Objects;
#[cfg(feature = "controller")]
pub(crate) use objects::RowLent;
#[cfg(feature = "controller")]
pub(crate) use sent_trees::SentTrees;
pub use steps::{
    registrant_of, registration_into_store, removal_from_store, remover_of, RegistrantError,
    DRAIN_WORKERS_IN_STORE_STEP, REMOVE_WORKERS_FROM_STORE_STEP, WRITE_WORKERS_TO_STORE_STEP,
};

/// The provider name used by the host's own discovery source.
pub const DISCOVERY: &str = "discovery";

#[cfg(all(test, feature = "controller"))]
#[path = "../tests/unit/worker_host/tests.rs"]
pub(crate) mod tests;
