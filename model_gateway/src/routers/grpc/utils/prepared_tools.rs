//! The template value of a request's tools, prepared once per distinct tool
//! set and shared by every request that carries the same tools.
//!
//! A request's typed tools reached the template as JSON values converted for
//! every request, and the render converted those into its own values again:
//! with four schemas, about two fifths of the allocation calls of a
//! tool-calling request, spent on trees that are the same from one request of
//! an application to the next (the tool set is the application's, the
//! messages are the turn's). The table here keeps the prepared value by a key
//! walked from the typed tools ([`write_key`]); a hit compares the key's
//! bytes, so a request reads with a value made of tools equal to its own.
//!
//! A kept set also keeps the constraints of the forced calls asked over it
//! ([`ForcedCalls`]): the tag of a forced call is a function of the tools and
//! of a few parts of the request and of its model's workers
//! ([`ForcedCallKey`]), so the preparation hands a request the constraints of
//! its set with the value ([`prepare_tools_with_calls`]), and the request
//! reads the tag a request of the same tools and parts built before it. The
//! constraints are charged to the same two weight bounds as the sets and give
//! way before a set does: where a new set does not fit, they go first, and
//! the table starts over only where it would with no constraint kept.

use std::{
    cell::RefCell,
    collections::HashMap,
    io,
    sync::{Arc, LazyLock, Weak},
};

use llm_tokenizer::chat_template::PreparedTools;
use openai_protocol::common::{Function, Tool};
use parking_lot::RwLock;
use serde_json::{Map, Value};
use symphony::{grammar::GrammarStart, Format};

use super::TagVocabulary;

/// How many distinct tool sets are kept before the table starts over: an
/// application's tool sets come to a handful, a gateway serving many
/// applications at once keeps their last distinct sets up to this, and a
/// stream of requests with ever-different tools cannot grow the table without
/// bound.
const PREPARED_TOOLS_KEPT: usize = 64;

/// The largest tool set looked up, by its key's bytes (about its serialized
/// size, [`write_key`]): a set above it is prepared for its request alone,
/// before any key is hashed or kept. What an entry keeps is larger than its
/// key (the JSON values, the render's values of the same content and the
/// `tojson` texts the tools come to keep), so the kept side is bounded by
/// weight below, not by this.
const PREPARED_TOOLS_MAX_KEY_BYTES: usize = 64 * 1024;

/// The most a kept set may weigh ([`set_weight`]): a heavier one is prepared
/// for its request alone. The constraints a set keeps for its forced calls
/// count against the same bound ([`ForcedCalls`]): one that would lift the
/// set over it is built for its request alone. The weight charges the plain
/// form; a checkpoint whose renderer reads the tools key-sorted keeps the
/// sorted form beside it from its first render (`PreparedTools::key_sorted`),
/// uncharged, so such a set weighs up to about twice this.
const PREPARED_TOOLS_MAX_SET_WEIGHT: usize = 1024 * 1024;

/// The weight the kept sets may sum to before the table starts over, so a
/// run of distinct sets cannot keep more than about this alive after their
/// requests have finished, whatever their shape (about twice this where the
/// sets are of checkpoints that read their tools key-sorted, which keep the
/// sorted form beside the charged one). The constraints the sets keep for
/// their forced calls are part of the sum, and the first to go: a new set
/// that does not fit takes their room before the table starts over
/// ([`Kept::take_calls`]).
const PREPARED_TOOLS_KEPT_WEIGHT: usize = 16 * 1024 * 1024;

/// The kept values by the tools' key bytes, each with the constraints of its
/// forced calls, and the weight they sum to.
static PREPARED_TOOLS: LazyLock<RwLock<Kept>> = LazyLock::new(|| RwLock::new(Kept::default()));

struct Kept {
    sets: HashMap<Vec<u8>, Entry>,
    weight: usize,
    /// How many times the table started over. A set kept before the last
    /// start is no longer charged here, so its constraints keep nothing more
    /// ([`ForcedCalls::keep`]).
    generation: u64,
}

impl Default for Kept {
    /// An empty table with room for every set it may hold, at its first use
    /// and at every start over: a map without room grows as it fills, and
    /// each growth hashes every kept key again under the write lock, while
    /// every request with tools waits at its read.
    fn default() -> Self {
        Self {
            sets: HashMap::with_capacity(PREPARED_TOOLS_KEPT),
            weight: 0,
            generation: 0,
        }
    }
}

impl Kept {
    /// Takes every kept constraint out of the table and gives its weight
    /// back. A new set that does not fit asks this before the table starts
    /// over, so the table holds every set it would hold with no constraint
    /// kept, and no request prepares its tools again on their account. The
    /// constraints come back for the caller to free behind the lock.
    fn take_calls(&mut self) -> Vec<(ForcedCallKey, KeptCall)> {
        let mut taken = Vec::new();
        for entry in self.sets.values() {
            taken.append(&mut entry.calls.calls.write());
        }
        self.weight -= taken.iter().map(|(_, call)| call.weight()).sum::<usize>();
        taken
    }
}

/// A kept set: the value the template reads, and the constraints of the
/// forced calls requests asked over the set.
struct Entry {
    prepared: Arc<PreparedTools>,
    calls: Arc<ForcedCalls>,
}

/// How many constraints of a forced call one kept set keeps before the oldest
/// goes: an application forces its calls one way or two (one call or several,
/// thinking on or off), and the workers of a model seldom change where they
/// start a grammar.
const FORCED_CALLS_KEPT: usize = 4;

/// What a kept constraint charges beside its text: its key and its place in
/// the set's list.
const FORCED_CALL_WEIGHT: usize = 96;

/// Everything the constraint of a forced call is built from beside the tools
/// themselves, which are the key of the set that keeps it: a request reads a
/// kept constraint only where every part here is its own, since a part left
/// out would hand it the grammar of another request.
pub(crate) struct ForcedCallKey {
    /// The table that reads the response, by identity: held weakly, so the
    /// address of a table that is gone cannot come back as another's.
    pub(crate) table: Weak<Format>,
    /// The table is the response template's own.
    pub(crate) compiled: bool,
    /// One call at most.
    pub(crate) one_call: bool,
    /// The prompt leaves the model inside its thought.
    pub(crate) reasoning_open: bool,
    /// The thought is open by the request's thinking switch alone, and the model opens it.
    pub(crate) model_opens_thought: bool,
    /// The prompt closed the thought itself.
    pub(crate) thought_closed: bool,
    /// Where the model's workers start the grammar together.
    pub(crate) start: GrammarStart,
    /// The vocabulary their grammar compilers take together.
    pub(crate) vocabulary: TagVocabulary,
    /// The prompt continues the assistant's message.
    pub(crate) continues: bool,
    /// The prompt opened the answer itself and the tag starts inside it.
    pub(crate) answer_opened: bool,
}

impl ForcedCallKey {
    fn is(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.table, &other.table)
            && self.compiled == other.compiled
            && self.one_call == other.one_call
            && self.reasoning_open == other.reasoning_open
            && self.model_opens_thought == other.model_opens_thought
            && self.thought_closed == other.thought_closed
            && self.start == other.start
            && self.vocabulary == other.vocabulary
            && self.continues == other.continues
            && self.answer_opened == other.answer_opened
    }
}

/// The constraint of a forced call as a set keeps it: the text of the
/// structural tag the request carries, and whether it opens with free text.
#[derive(Clone)]
pub(crate) struct KeptCall {
    pub(crate) text: Arc<str>,
    pub(crate) opens_with_free_text: bool,
}

impl KeptCall {
    fn weight(&self) -> usize {
        FORCED_CALL_WEIGHT + self.text.len()
    }
}

/// The constraints of the forced calls asked over one kept set, at most
/// [`FORCED_CALLS_KEPT`], each charged to the table's two weight bounds as the
/// set itself is: the table keeps no more with them than it may keep without.
pub(crate) struct ForcedCalls {
    /// The table's generation the set was kept under.
    generation: u64,
    /// What the set weighs without its constraints ([`set_weight`]).
    set_weight: usize,
    calls: RwLock<Vec<(ForcedCallKey, KeptCall)>>,
}

impl ForcedCalls {
    /// The constraint kept under `key`, where a request built from the same
    /// parts came before.
    pub(crate) fn get(&self, key: &ForcedCallKey) -> Option<KeptCall> {
        self.calls
            .read()
            .iter()
            .find(|(kept, _)| kept.is(key))
            .map(|(_, call)| call.clone())
    }

    /// Keeps `call` under `key` for the requests that follow, in the place of
    /// the oldest where the set holds [`FORCED_CALLS_KEPT`] already. Nothing
    /// is kept where the text would lift the set or the table over its
    /// weight bound, or where the table started over since the set was kept
    /// (the set is then held by its last requests alone).
    ///
    /// A form that is never kept asks this on every request, so the answer
    /// is read first under the read locks every request shares (the table's,
    /// then the set's): only a keep takes the write locks, and what leaves
    /// the set, or `call` itself where nothing is kept, is freed behind them.
    pub(crate) fn keep(&self, key: ForcedCallKey, call: KeptCall) {
        {
            let table = PREPARED_TOOLS.read();
            let room = self.room(&table, &self.calls.read(), &key, call.weight());
            if room.is_none() {
                return;
            }
        }
        // Bound to a name, so the write lock ends with this statement and
        // what left is freed after it.
        let left = self.keep_in(&mut PREPARED_TOOLS.write(), key, call);
        drop(left);
    }

    /// [`Self::keep`] in `table`, the kept table under its write lock, asked
    /// again there since the table may have moved behind the read: what left
    /// the set, for the caller to free behind the locks (the oldest
    /// constraint where the set was full, `call` itself where nothing is
    /// kept).
    fn keep_in(
        &self,
        table: &mut Kept,
        key: ForcedCallKey,
        call: KeptCall,
    ) -> Option<(ForcedCallKey, KeptCall)> {
        let mut calls = self.calls.write();
        let weight = call.weight();
        let Some(oldest) = self.room(table, &calls, &key, weight) else {
            return Some((key, call));
        };
        let left = (oldest > 0).then(|| calls.remove(0));
        table.weight = table.weight - oldest + weight;
        calls.push((key, call));
        left
    }

    /// Whether one more constraint of `weight` is kept under `key` beside
    /// `calls`, the set's own, in `table`: the weight the oldest gives back
    /// where it is (nothing where the set holds fewer than
    /// [`FORCED_CALLS_KEPT`]); `None` where the table started over since the
    /// set was kept, the key is kept already, or a weight bound refuses.
    fn room(
        &self,
        table: &Kept,
        calls: &[(ForcedCallKey, KeptCall)],
        key: &ForcedCallKey,
        weight: usize,
    ) -> Option<usize> {
        if table.generation != self.generation || calls.iter().any(|(kept, _)| kept.is(key)) {
            return None;
        }
        let held: usize = calls.iter().map(|(_, kept)| kept.weight()).sum();
        let oldest = match calls.first() {
            Some((_, oldest)) if calls.len() >= FORCED_CALLS_KEPT => oldest.weight(),
            _ => 0,
        };
        let fits = self.set_weight + held - oldest + weight <= PREPARED_TOOLS_MAX_SET_WEIGHT
            && table.weight - oldest + weight <= PREPARED_TOOLS_KEPT_WEIGHT;
        fits.then_some(oldest)
    }

    /// Where each kept constraint starts the grammar, and its text, oldest first.
    #[cfg(test)]
    pub(crate) fn kept(&self) -> Vec<(GrammarStart, Arc<str>)> {
        self.calls
            .read()
            .iter()
            .map(|(key, call)| (key.start, Arc::clone(&call.text)))
            .collect()
    }
}

/// The constraints of the forced calls kept for `tools`, where the table
/// keeps the set, as the tests ask it: this walks the tools and only reads,
/// while a request is handed the constraints of its set by the preparation
/// that found or kept it ([`prepare_tools_with_calls`]), so a tool list no
/// template rendered (a named function's own tool, where the prompt declares
/// them all) has none and its constraint is built for its request alone.
#[cfg(test)]
pub(crate) fn forced_calls(tools: &[Tool]) -> Option<Arc<ForcedCalls>> {
    KEY.with(|key| {
        let mut key = key.borrow_mut();
        key.clear();
        write_key(&mut key, tools).ok()?;
        if key.len() > PREPARED_TOOLS_MAX_KEY_BYTES {
            *key = Vec::new();
            return None;
        }
        PREPARED_TOOLS
            .read()
            .sets
            .get(key.as_slice())
            .map(|kept| Arc::clone(&kept.calls))
    })
}

/// What an entry costs kept: its key, the values ([`kept_weight`]) and the
/// `tojson` texts its tools keep as the renders go, up to
/// [`PreparedTools::KEPT_TOJSON_TEXTS_PER_TOOL`] per tool, charged at that cap
/// as the tool's share of the set's compact text each ([`serialized_len`]:
/// the key is shorter than that text; an `indent` form runs about twice it,
/// and the values' term dominates, so the table's bound stays close whatever
/// the template asks of the filter).
fn set_weight(key_len: usize, values: &[Value]) -> usize {
    let texts = serialized_len(values) * PreparedTools::KEPT_TOJSON_TEXTS_PER_TOOL;
    key_len + texts + kept_weight(values)
}

/// The length of the values' compact JSON text, counted and not written. It
/// runs for a set that was not kept yet, never for one that is found.
fn serialized_len(values: &[Value]) -> usize {
    struct Count(usize);
    impl io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    // JSON values always serialize and the counter takes every write, so
    // the count is whole either way.
    let _ = serde_json::to_writer(&mut count, values);
    count.0
}

/// What a set's values cost kept, estimated from its JSON values: the bytes
/// of its strings and keys plus a fixed cost per value and per map entry,
/// counted twice for the render's values made of the same content; the
/// entry's key bytes are added by the caller. The estimate
/// follows the content's shape (a long enum of small numbers weighs its
/// elements, not its bytes), which the serialized length does not.
fn kept_weight(tools: &[Value]) -> usize {
    const VALUE: usize = 96;
    const ENTRY: usize = 48;
    fn walk(value: &Value) -> usize {
        match value {
            Value::Null | Value::Bool(_) | Value::Number(_) => VALUE,
            Value::String(text) => VALUE + text.len(),
            Value::Array(items) => VALUE + items.iter().map(walk).sum::<usize>(),
            Value::Object(map) => {
                VALUE
                    + map
                        .iter()
                        .map(|(key, item)| ENTRY + key.len() + walk(item))
                        .sum::<usize>()
            }
        }
    }
    2 * tools.iter().map(walk).sum::<usize>()
}

thread_local! {
    /// The key of a request's tools ([`write_key`]): one buffer per thread,
    /// reused, so a hit allocates nothing.
    static KEY: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The bytes that say what comes next in a key. A number stands in a key as
/// its JSON text, which begins with a digit or a minus sign, as none of these
/// does, and holds no `END`.
const ABSENT: u8 = 0;
const END: u8 = 0;
const PRESENT: u8 = 1;
const NULL: u8 = 2;
const FALSE: u8 = 3;
const TRUE: u8 = 4;
const STRING: u8 = 5;
const ARRAY: u8 = 6;
const OBJECT: u8 = 7;

/// The table's key of a request's tools: the typed tools walked into bytes,
/// in the request's order, a text behind its length, a value behind its tag,
/// an array up to its end mark. The bytes read back one way only, so two tool
/// sets share a key exactly when they are equal in every field and in order:
/// when they serialize to the same bytes and prepare to the same value. A
/// request with tools pays the walk on every lookup, at a fraction of the
/// serialization it stands for (a string is copied whole, where a JSON writer
/// reads its every byte for an escape). The key of a set within the size
/// bound is no longer than the set serialized, so what the key bound admitted
/// by the serialized bytes it still admits. The weight bounds can charge a
/// tool with no schema a little more than the serialized bytes did: its kept
/// texts hold the `null` schema ([`tool_value`]), 18 bytes a text that the
/// tool serialized does not, and [`set_weight`] counts them.
fn write_key(key: &mut Vec<u8>, tools: &[Tool]) -> Result<(), serde_json::Error> {
    for tool in tools {
        // Taken apart whole: a field added to either record does not build
        // here until the key reads it.
        let Tool {
            tool_type,
            function:
                Function {
                    name,
                    description,
                    parameters,
                    strict,
                    extra,
                },
        } = tool;
        key_text(key, tool_type);
        key_text(key, name);
        match description {
            Some(description) => {
                key.push(PRESENT);
                key_text(key, description);
            }
            None => key.push(ABSENT),
        }
        match parameters {
            Some(schema) => key_value(key, schema)?,
            None => key.push(ABSENT),
        }
        key.push(match strict {
            Some(true) => TRUE,
            Some(false) => FALSE,
            None => ABSENT,
        });
        key_map(key, extra)?;
    }
    Ok(())
}

fn key_value(key: &mut Vec<u8>, value: &Value) -> Result<(), serde_json::Error> {
    match value {
        Value::Null => key.push(NULL),
        Value::Bool(flag) => key.push(if *flag { TRUE } else { FALSE }),
        Value::Number(number) => {
            // As it serializes, so two numbers share a key exactly when
            // they share a text.
            serde_json::to_writer(&mut *key, number)?;
            key.push(END);
        }
        Value::String(text) => {
            key.push(STRING);
            key_text(key, text);
        }
        Value::Array(items) => {
            key.push(ARRAY);
            for item in items {
                key_value(key, item)?;
            }
            key.push(END);
        }
        Value::Object(fields) => {
            key.push(OBJECT);
            key_map(key, fields)?;
        }
    }
    Ok(())
}

fn key_map(key: &mut Vec<u8>, fields: &Map<String, Value>) -> Result<(), serde_json::Error> {
    key_len(key, fields.len());
    for (name, value) in fields {
        key_text(key, name);
        key_value(key, value)?;
    }
    Ok(())
}

fn key_text(key: &mut Vec<u8>, text: &str) {
    key_len(key, text.len());
    key.extend_from_slice(text.as_bytes());
}

/// A length seven bits to a byte, the low ones first, the last byte alone
/// under 128: one byte for most names and two for most descriptions, where
/// the serialized form spends two quotes and a separator.
fn key_len(key: &mut Vec<u8>, len: usize) {
    let mut rest = len;
    loop {
        let [low, ..] = rest.to_le_bytes();
        if rest < 0x80 {
            key.push(low);
            return;
        }
        key.push(low | 0x80);
        rest >>= 7;
    }
}

/// The tools of a request prepared for the template: the value kept when a
/// request with the same tools came before, else made now and kept. With it,
/// the constraints of the forced calls kept for that set ([`ForcedCalls`]),
/// which the request's own forced call reads and adds to; none for a set
/// over a bound, which is prepared for its request alone.
pub(crate) fn prepare_tools_with_calls(
    tools: &[Tool],
) -> Result<(Arc<PreparedTools>, Option<Arc<ForcedCalls>>), String> {
    KEY.with(|key| {
        let mut key = key.borrow_mut();
        key.clear();
        write_key(&mut key, tools).map_err(|e| format!("Failed to serialize tools: {e}"))?;
        if key.len() > PREPARED_TOOLS_MAX_KEY_BYTES {
            // Not kept; the buffer goes back to empty so a worker thread
            // holds at most the cap of it.
            *key = Vec::new();
            return Ok((Arc::new(PreparedTools::new(tool_values(tools)?)), None));
        }
        if let Some(kept) = PREPARED_TOOLS.read().sets.get(key.as_slice()) {
            return Ok((Arc::clone(&kept.prepared), Some(Arc::clone(&kept.calls))));
        }
        let values = tool_values(tools)?;
        let weight = set_weight(key.len(), &values);
        let prepared = Arc::new(PreparedTools::new(values));
        if weight > PREPARED_TOOLS_MAX_SET_WEIGHT {
            return Ok((prepared, None));
        }
        let owned_key = key.clone();
        let (calls, dropped) = {
            let mut kept = PREPARED_TOOLS.write();
            // Another request may have kept the same set between the read
            // and the write: theirs is the one every request shares from
            // here on.
            if let Some(kept) = kept.sets.get(key.as_slice()) {
                return Ok((Arc::clone(&kept.prepared), Some(Arc::clone(&kept.calls))));
            }
            // The constraints give way before the sets do: the table then
            // starts over exactly where it would with no constraint kept.
            let constraints = if kept.weight + weight > PREPARED_TOOLS_KEPT_WEIGHT {
                kept.take_calls()
            } else {
                Vec::new()
            };
            let full = kept.sets.len() >= PREPARED_TOOLS_KEPT
                || kept.weight + weight > PREPARED_TOOLS_KEPT_WEIGHT;
            let restart = full.then(|| {
                let generation = kept.generation + 1;
                let dropped = std::mem::take(&mut *kept);
                kept.generation = generation;
                dropped
            });
            kept.weight += weight;
            let calls = Arc::new(ForcedCalls {
                generation: kept.generation,
                set_weight: weight,
                calls: RwLock::new(Vec::new()),
            });
            kept.sets.insert(
                owned_key,
                Entry {
                    prepared: Arc::clone(&prepared),
                    calls: Arc::clone(&calls),
                },
            );
            (calls, (constraints, restart))
        };
        // A restart's trees and the constraints that gave way are freed
        // here, after the lock, not under it.
        drop(dropped);
        Ok((prepared, Some(calls)))
    })
}

/// [`prepare_tools_with_calls`]'s value alone, as the tests ask it.
#[cfg(test)]
pub(crate) fn prepare_tools(tools: &[Tool]) -> Result<Arc<PreparedTools>, String> {
    prepare_tools_with_calls(tools).map(|(prepared, _)| prepared)
}

/// The tools as the JSON values the template reads, one per tool.
fn tool_values(tools: &[Tool]) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(tool_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("Failed to serialize tools: {e}"))
}

/// One tool as the template reads it: its serialized form, with the schema
/// the client did not give handed on as `null`. A serialized function leaves
/// an absent schema out, as any optional field the client left out; the
/// engine's own template reads the declaration with `"parameters": null`, in
/// the place of the schema (after the description, before `strict` and any
/// further field), and renders the tool so.
fn tool_value(tool: &Tool) -> Result<Value, serde_json::Error> {
    let mut value = serde_json::to_value(tool)?;
    if tool.function.parameters.is_none() {
        if let Some(function) = value.get_mut("function").and_then(Value::as_object_mut) {
            let fields = std::mem::take(function);
            let has_description = fields.contains_key("description");
            for (key, field) in fields {
                let schema_follows = key == "description" || (key == "name" && !has_description);
                function.insert(key, field);
                if schema_follows {
                    function.insert("parameters".to_string(), Value::Null);
                }
            }
        }
    }
    Ok(value)
}

/// The table is one per process: the tests that read its state, here and
/// where a constraint is kept with a set, run one at a time.
#[cfg(test)]
pub(crate) static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/prepared_tools/tests.rs"]
mod tests;
