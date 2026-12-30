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

const PREPARED_TOOLS_KEPT: usize = 64;

const PREPARED_TOOLS_MAX_KEY_BYTES: usize = 64 * 1024;

const PREPARED_TOOLS_MAX_SET_WEIGHT: usize = 1024 * 1024;

const PREPARED_TOOLS_KEPT_WEIGHT: usize = 16 * 1024 * 1024;

static PREPARED_TOOLS: LazyLock<RwLock<Kept>> = LazyLock::new(|| RwLock::new(Kept::default()));

struct Kept {
    sets: HashMap<Vec<u8>, Entry>,
    weight: usize,
    generation: u64,
}

impl Default for Kept {
    /// Created with full capacity: each growth rehashes every kept key under the write lock while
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
    /// The constraints come back for the caller to free behind the lock.
    fn take_calls(&mut self) -> Vec<(ForcedCallKey, KeptCall)> {
        let mut taken = Vec::new();
        for entry in self.sets.values() {
            taken.append(&mut entry.calls.calls.write());
        }
        self.weight -= taken.iter().map(|(_, call)| call.weight()).sum::<usize>();
        taken
    }
}

struct Entry {
    prepared: Arc<PreparedTools>,
    calls: Arc<ForcedCalls>,
}

const FORCED_CALLS_KEPT: usize = 4;

const FORCED_CALL_WEIGHT: usize = 96;

/// A request reads a kept constraint only where every part here is its own; a part left out would
/// hand it another request's grammar.
pub(crate) struct ForcedCallKey {
    /// Held weakly, so the address of a table that is gone cannot come back as another's.
    pub(crate) table: Weak<Format>,
    pub(crate) compiled: bool,
    pub(crate) one_call: bool,
    /// The prompt leaves the model inside its thought.
    pub(crate) reasoning_open: bool,
    /// The thought is open but the prompt wrote no opener: the model writes it.
    pub(crate) model_opens_thought: bool,
    /// The prompt closed the thought itself.
    pub(crate) thought_closed: bool,
    /// Where the model's workers start the grammar together.
    pub(crate) start: GrammarStart,
    pub(crate) backend: openai_protocol::worker::TagBackend,
    pub(crate) vocabulary: TagVocabulary,
    pub(crate) continues: bool,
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
            && self.backend == other.backend
            && self.vocabulary == other.vocabulary
            && self.continues == other.continues
            && self.answer_opened == other.answer_opened
    }
}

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

pub(crate) struct ForcedCalls {
    generation: u64,
    set_weight: usize,
    calls: RwLock<Vec<(ForcedCallKey, KeptCall)>>,
}

impl ForcedCalls {
    pub(crate) fn get(&self, key: &ForcedCallKey) -> Option<KeptCall> {
        self.calls
            .read()
            .iter()
            .find(|(kept, _)| kept.is(key))
            .map(|(_, call)| call.clone())
    }

    /// Takes the table's lock before the set's, as every path here does.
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

    /// Asked again under the write lock, since the table may have moved behind the read.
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

    #[cfg(test)]
    pub(crate) fn kept(&self) -> Vec<(GrammarStart, Arc<str>)> {
        self.calls
            .read()
            .iter()
            .map(|(key, call)| (key.start, Arc::clone(&call.text)))
            .collect()
    }
}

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

fn set_weight(key_len: usize, values: &[Value]) -> usize {
    let texts = serialized_len(values) * PreparedTools::KEPT_TOJSON_TEXTS_PER_TOOL;
    key_len + texts + kept_weight(values)
}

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
    let _ = serde_json::to_writer(&mut count, values);
    count.0
}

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
    static KEY: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A number stands in a key as its JSON text, which begins with a digit or a minus sign, as none of
/// these tags does, and holds no `END`.
const ABSENT: u8 = 0;
const END: u8 = 0;
const PRESENT: u8 = 1;
const NULL: u8 = 2;
const FALSE: u8 = 3;
const TRUE: u8 = 4;
const STRING: u8 = 5;
const ARRAY: u8 = 6;
const OBJECT: u8 = 7;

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

pub(crate) fn prepare_tools_with_calls(
    tools: &[Tool],
) -> Result<(Arc<PreparedTools>, Option<Arc<ForcedCalls>>), String> {
    KEY.with(|key| {
        let mut key = key.borrow_mut();
        key.clear();
        write_key(&mut key, tools).map_err(|e| format!("Failed to serialize tools: {e}"))?;
        if key.len() > PREPARED_TOOLS_MAX_KEY_BYTES {
            // The buffer goes back to empty so a worker thread holds at most the cap of it.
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
            // Another request may have kept the same set between the read and the write: theirs is
            // the one every request shares from here on.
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

#[cfg(test)]
pub(crate) fn prepare_tools(tools: &[Tool]) -> Result<Arc<PreparedTools>, String> {
    prepare_tools_with_calls(tools).map(|(prepared, _)| prepared)
}

fn tool_values(tools: &[Tool]) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(tool_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("Failed to serialize tools: {e}"))
}

/// The engine's own template reads an absent schema as `"parameters": null` in the schema's place:
/// after the description, or after the name where there is none.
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

#[cfg(test)]
pub(crate) static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/prepared_tools/tests.rs"]
mod tests;
