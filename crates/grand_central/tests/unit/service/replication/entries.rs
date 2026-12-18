//! Every public entry of the store, and how a standby comes to hold what the entry writes:
//! the list behind the replication rule that a write is journaled or stands here with what
//! rebuilds it. The test checks the list against the two files that declare the entries, so
//! a new entry with no row fails instead of a standby silently lacking it.

/// How a standby comes to hold what an entry writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryReplication {
    /// The store tells its journal: a standby applies the leader's event.
    Journaled,
    /// Never journaled: a standby rebuilds it itself, from the source named.
    Rebuilt(&'static str),
    /// A write no journal carries yet: a promoted standby starts without it until the
    /// named item journals it.
    NotYet(&'static str),
    /// Writes nothing a standby must hold.
    Read,
}

use EntryReplication::{Journaled, NotYet, Read, Rebuilt};

const HELLO: &str = "a gateway's own fact: it returns in the gateway's hello";
const DISPATCHED: &str = "a new leader reads dispatched leases from the engines' in-flight \
                          snapshots and rebuilds credits from its own tally";
const LEASES: &str = "no journal entry carries an issue or a lease's end yet";

/// The list: `(entry, fate)`, in the order of the store's files.
const ENTRIES: &[(&str, EntryReplication)] = &[
    // A generation's apply is the one write among the first entries.
    ("new", Read),
    ("journaled", Read),
    ("followed", Read),
    // The terms this replica's own takes started: never a leader's.
    ("led", Read),
    (
        "restore_from",
        Rebuilt("the journal starts again: a reader re-syncs from this store's own snapshot"),
    ),
    (
        "watch_from",
        Rebuilt("a follower takes the worker rows from a watch snapshot"),
    ),
    // Doors for a followed write, one per kind of leader event: each is the standby's side
    // of a journaled write. A membership event has two, one that is handed the row before.
    ("follow", Journaled),
    ("follow_handed", Journaled),
    ("follow_term", Journaled),
    // The generation's number is journaled, one of the watched kinds. Its document is held
    // by its door: whoever sends the event joins the two, and a standby applies the document
    // through its own door under the leader's number.
    ("apply", Journaled),
    ("follow_generation", Journaled),
    ("follow_generation_place", Journaled),
    ("snapshot", Read),
    ("with_snapshot", Read),
    ("deciding", Read),
    ("micros", Read),
    ("stats", Read),
    ("publications", Read),
    ("epoch", Read),
    // A count is of the replica's own worker object: no journal names it.
    (
        "counted_by",
        Rebuilt("each replica's holder answers for its own worker objects"),
    ),
    ("gateway_veto", Rebuilt(HELLO)),
    ("gateway_veto_noted", Rebuilt(HELLO)),
    ("vetoed", Read),
    // The deciders a store is built for: a setting of the process.
    ("with_decision_slots", Read),
    ("decision_slots", Read),
    ("term", Read),
    // The term is told to the journal: every later position is under it.
    ("set_term", Journaled),
    ("issue", NotYet(LEASES)),
    ("issue_pair", NotYet(LEASES)),
    ("issue_decode", NotYet(LEASES)),
    ("dispatched", Rebuilt(DISPATCHED)),
    ("completed", NotYet(LEASES)),
    ("released", NotYet(LEASES)),
    ("get", Read),
    ("sides", Read),
    ("expire", NotYet(LEASES)),
    ("restore", Rebuilt(HELLO)),
    ("drop_gateways", NotYet(LEASES)),
    ("live", Read),
    // The entries of the file of the leases' turns: a count, and a decider's place at its file.
    ("lifecycle_faults", Read),
    ("at_work", Read),
    // A hand's frame says a lease's dispatch, completion or release: no journal carries
    // the last two.
    ("hand_back", NotYet(LEASES)),
    ("hand", NotYet(LEASES)),
];

/// The store's own files: its tables', then its leases' turns'.
const STORE: [&str; 2] = [
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/store/memory.rs")),
    include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/store/memory/turn.rs"
    )),
];

/// The public entries of the store type's own blocks in `text`, in order.
fn declared(text: &str) -> Vec<&str> {
    let mut inside = false;
    let mut entries = Vec::new();
    for line in text.lines() {
        if line == "impl MemoryStore {" {
            inside = true;
        } else if line.starts_with('}') {
            inside = false;
        } else if inside {
            let name = line
                .strip_prefix("    pub fn ")
                .and_then(|rest| rest.split(['(', '<']).next());
            entries.extend(name);
        }
    }
    entries
}

#[test]
fn every_entry_of_the_store_stands_on_the_list_once_in_its_order() {
    let listed: Vec<&str> = ENTRIES.iter().map(|(entry, _)| *entry).collect();
    let declared: Vec<&str> = STORE.iter().flat_map(|text| declared(text)).collect();
    assert_eq!(listed, declared, "the list and the store differ");
}

#[test]
fn a_fate_that_names_a_source_names_one() {
    for (entry, fate) in ENTRIES {
        if let Rebuilt(source) | NotYet(source) = fate {
            assert!(!source.is_empty(), "{entry}");
        }
    }
}
