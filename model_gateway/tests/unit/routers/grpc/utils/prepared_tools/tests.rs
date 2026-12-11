use std::sync::mpsc;

use serde_json::json;

use super::*;

fn tool(name: &str, description: &str) -> Tool {
    serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        }
    }))
    .unwrap()
}

#[test]
fn a_tool_set_is_prepared_once_and_shared_by_the_next_request_with_the_same_tools() {
    let _serial = SERIAL.lock().unwrap();
    let tools = [
        tool("prepared_once_a", "the first"),
        tool("prepared_once_b", "the second"),
    ];
    let first = prepare_tools(&tools).unwrap();
    assert_eq!(
        first.tools(),
        tools
            .iter()
            .map(|tool| serde_json::to_value(tool).unwrap())
            .collect::<Vec<_>>(),
        "the prepared values are the request's tools as JSON values"
    );
    let equal = [tools[0].clone(), tools[1].clone()];
    assert!(
        Arc::ptr_eq(&first, &prepare_tools(&equal).unwrap()),
        "equal tools share the one kept value"
    );
    let other = [tool("prepared_once_a", "another description")];
    let third = prepare_tools(&other).unwrap();
    assert!(
        !Arc::ptr_eq(&first, &third),
        "other tools are another value"
    );
    assert_eq!(third.tools(), [serde_json::to_value(&other[0]).unwrap()]);
    let reordered = [tools[1].clone(), tools[0].clone()];
    assert!(
        !Arc::ptr_eq(&first, &prepare_tools(&reordered).unwrap()),
        "the same tools in another order render differently and are another value"
    );
}

#[test]
fn the_table_starts_over_at_its_bound_and_keeps_no_oversize_set() {
    let _serial = SERIAL.lock().unwrap();
    let first_tools = [tool("bound_first", "kept until the bound")];
    let first = prepare_tools(&first_tools).unwrap();
    for i in 0..PREPARED_TOOLS_KEPT {
        prepare_tools(&[tool(&format!("bound_{i}"), "one of many")]).unwrap();
    }
    assert!(
        PREPARED_TOOLS.read().sets.len() <= PREPARED_TOOLS_KEPT,
        "the table never holds more than its bound"
    );
    assert!(
        !Arc::ptr_eq(&first, &prepare_tools(&first_tools).unwrap()),
        "a set the restart dropped is prepared again"
    );
    let oversize = [tool("oversize", &"x".repeat(PREPARED_TOOLS_MAX_KEY_BYTES))];
    let once = prepare_tools(&oversize).unwrap();
    let twice = prepare_tools(&oversize).unwrap();
    assert!(
        !Arc::ptr_eq(&once, &twice),
        "a set above the size bound is prepared for its request alone"
    );
    assert_eq!(once.tools(), twice.tools());
    KEY.with(|key| {
        assert!(
            key.borrow().capacity() <= PREPARED_TOOLS_MAX_KEY_BYTES,
            "the buffer is dropped back after an oversize set"
        );
    });
}

#[test]
fn the_table_starts_over_when_the_kept_sets_would_exceed_their_weight() {
    let _serial = SERIAL.lock().unwrap();
    let first_tools = [tool("weight_first", "kept until the budget")];
    let first = prepare_tools(&first_tools).unwrap();
    // A set of many small values: light on the wire, heavy kept. Under the
    // per-set cap, so a run of them fills the table's weight long before
    // its count.
    let enum_tool = |name: &str| -> Tool {
        serde_json::from_value(json!({"type": "function", "function": {"name": name,
            "parameters": {"type": "object", "properties": {"code": {"type": "integer", "enum": (0..4000).collect::<Vec<_>>()}}}}}))
        .unwrap()
    };
    let one = [enum_tool("weight_probe")];
    let probe = tool_values(&one).unwrap();
    let weight = set_weight(key_of(&one).len(), &probe);
    assert!(weight < PREPARED_TOOLS_MAX_SET_WEIGHT, "{weight}");
    let sets = PREPARED_TOOLS_KEPT_WEIGHT / weight + 2;
    assert!(
        sets < PREPARED_TOOLS_KEPT,
        "{sets} sets of {weight} fill the weight before the count"
    );
    for i in 0..sets {
        prepare_tools(&[enum_tool(&format!("weight_{i}"))]).unwrap();
    }
    let kept = PREPARED_TOOLS.read();
    assert!(
        kept.weight <= PREPARED_TOOLS_KEPT_WEIGHT,
        "the kept sets stay within their weight ({})",
        kept.weight
    );
    drop(kept);
    assert!(
        !Arc::ptr_eq(&first, &prepare_tools(&first_tools).unwrap()),
        "a set the weight's restart dropped is prepared again"
    );
    // Heavy kept, light on the wire: 12,000 one-digit numbers serialize to
    // about 24 KiB and their key is no longer, under the key cap, and they
    // weigh past the per-set cap.
    let heavy = [serde_json::from_value::<Tool>(json!({"type": "function", "function": {"name": "heavy",
        "parameters": {"type": "object", "properties": {"code": {"type": "integer", "enum": (0..12000).map(|i| i % 10).collect::<Vec<_>>()}}}}})).unwrap()];
    let heavy_key = key_of(&heavy).len();
    let heavy_weight = set_weight(heavy_key, &tool_values(&heavy).unwrap());
    assert!(
        heavy_key <= PREPARED_TOOLS_MAX_KEY_BYTES && heavy_weight > PREPARED_TOOLS_MAX_SET_WEIGHT,
        "{heavy_key} bytes, {heavy_weight} weight"
    );
    assert!(
        !Arc::ptr_eq(
            &prepare_tools(&heavy).unwrap(),
            &prepare_tools(&heavy).unwrap()
        ),
        "a set above the weight cap is prepared for its request alone"
    );
}

fn declared(function: Value) -> Tool {
    serde_json::from_value(json!({"type": "function", "function": function})).unwrap()
}

/// A tool declared without a schema (the field absent or `null`) reaches
/// the template with `"parameters": null` in the schema's place, as the
/// engine's own template reads the declaration; a client's own `{}`
/// stays `{}`. The kept sets tell the two apart: the key of a schema-less
/// tool marks the schema absent, the key of a `{}` tool carries it.
#[test]
fn a_tool_without_a_schema_reaches_the_template_with_a_null_schema_in_its_place() {
    let _serial = SERIAL.lock().unwrap();
    let without = [
        declared(json!({"name": "schema_less_absent", "description": "no schema given"})),
        declared(json!({"name": "schema_less_null", "parameters": null, "strict": false})),
    ];
    let prepared = prepare_tools(&without).unwrap();
    assert_eq!(
        prepared.tools(),
        [
            json!({"type": "function", "function": {
                "name": "schema_less_absent", "description": "no schema given", "parameters": null}}),
            json!({"type": "function", "function": {
                "name": "schema_less_null", "parameters": null, "strict": false}}),
        ],
        "the schema's place is after the description, or after the name, before the rest"
    );
    let keys: Vec<Vec<&str>> = prepared
        .tools()
        .iter()
        .map(|tool| {
            tool["function"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect()
        })
        .collect();
    assert_eq!(
        keys,
        [
            vec!["name", "description", "parameters"],
            vec!["name", "parameters", "strict"]
        ]
    );

    assert!(
        Arc::ptr_eq(
            &prepare_tools(&without[..1]).unwrap(),
            &prepare_tools(&without[..1]).unwrap()
        ),
        "a schema-less set is kept and shared like any other"
    );
    let with_empty = [declared(json!({"name": "schema_less_absent",
        "description": "no schema given", "parameters": {}}))];
    let empty = prepare_tools(&with_empty).unwrap();
    assert_eq!(
        empty.tools()[0]["function"]["parameters"],
        json!({}),
        "a client's own empty schema renders as it was given"
    );
    assert!(
        !Arc::ptr_eq(&prepare_tools(&without[..1]).unwrap(), &empty),
        "a schema-less tool and the same tool with an empty schema are kept apart"
    );
}

/// A key beside a tool's `function` reaches the template, as a key beside a
/// function's schema does: the template reads the tools as the client sent
/// them.
#[test]
fn a_key_beside_a_tools_function_reaches_the_template() {
    let _serial = SERIAL.lock().unwrap();
    let tool: Tool = serde_json::from_value(json!({
        "type": "function", "function": {"name": "f", "parameters": {}}, "custom_tool": 1
    }))
    .unwrap();
    let prepared = prepare_tools(&[tool]).unwrap();
    assert_eq!(prepared.tools()[0]["custom_tool"], json!(1));
}

fn key_of(tools: &[Tool]) -> Vec<u8> {
    let mut key = Vec::new();
    write_key(&mut key, tools).unwrap();
    key
}

/// The table charges the `tojson` texts a kept set comes to hold by the
/// length of its values' compact JSON text, which is longer than its key, not
/// by the key's. The charge is an estimate: a text of the filter's default
/// form carries a space behind each separator and runs a little longer.
#[test]
fn a_kept_set_is_charged_its_tojson_texts_by_their_compact_length() {
    let tools = [tool("charged_probe", "")];
    let values = tool_values(&tools).unwrap();
    let text = serde_json::to_vec(&values).unwrap().len();
    let key = key_of(&tools).len();
    assert!(
        key < text,
        "the key ({key}) is shorter than the text ({text})"
    );
    assert_eq!(
        set_weight(key, &values),
        key + text * PreparedTools::KEPT_TOJSON_TEXTS_PER_TOOL + kept_weight(&values)
    );
}

/// A tool with no schema keeps its `tojson` texts with the `null` schema in
/// them, 18 bytes a text that the tool serialized does not hold. The table
/// charges those bytes, so such a tool can weigh a little more than it did
/// when its serialized bytes were the key and the charge.
#[test]
fn a_tool_without_a_schema_is_charged_the_null_schema_its_texts_hold() {
    let tools = [declared(json!({"name": "charged_bare"}))];
    let values = tool_values(&tools).unwrap();
    let serialized = serde_json::to_vec(&tools).unwrap().len();
    let text = serde_json::to_vec(&values).unwrap().len();
    assert_eq!(text, serialized + r#","parameters":null"#.len());
    let by_serialized_bytes =
        serialized * (1 + PreparedTools::KEPT_TOJSON_TEXTS_PER_TOOL) + kept_weight(&values);
    let weight = set_weight(key_of(&tools).len(), &values);
    assert!(
        weight > by_serialized_bytes,
        "{weight} charged, {by_serialized_bytes} by the serialized bytes"
    );
}

/// The key stands for the serialized tools: two sets share a key exactly
/// when they serialize to the same bytes. Each function below differs from
/// every other in one field, one value, one order or the place of one
/// boundary; a set is one of them, or two in a row, or one tool that differs
/// in its type or in a key beside its function.
#[test]
fn two_tool_sets_share_a_key_exactly_when_they_serialize_alike() {
    let functions = [
        json!({"name": "a"}),
        json!({"name": "b"}),
        json!({"name": "a", "description": ""}),
        json!({"name": "a", "description": "d"}),
        json!({"name": "ad", "description": ""}),
        json!({"name": "a", "strict": false}),
        json!({"name": "a", "strict": true}),
        json!({"name": "a", "description": "d", "strict": true}),
        json!({"name": "a", "parameters": {}}),
        json!({"name": "a", "parameters": {}, "strict": false}),
        json!({"name": "a", "parameters": []}),
        json!({"name": "a", "parameters": ""}),
        json!({"name": "a", "parameters": false}),
        json!({"name": "a", "parameters": true}),
        json!({"name": "a", "parameters": 0}),
        json!({"name": "a", "parameters": "0"}),
        json!({"name": "a", "parameters": 0.0}),
        json!({"name": "a", "parameters": -0.0}),
        json!({"name": "a", "parameters": -1}),
        json!({"name": "a", "parameters": 1}),
        json!({"name": "a", "parameters": 1.5}),
        json!({"name": "a", "parameters": [1]}),
        json!({"name": "a", "parameters": [1, 2]}),
        json!({"name": "a", "parameters": [12]}),
        json!({"name": "a", "parameters": [[1], [2]]}),
        json!({"name": "a", "parameters": [[1, 2]]}),
        json!({"name": "a", "parameters": [[1], 2]}),
        json!({"name": "a", "parameters": [[], []]}),
        json!({"name": "a", "parameters": [[[]]]}),
        json!({"name": "a", "parameters": [null]}),
        json!({"name": "a", "parameters": [false]}),
        json!({"name": "a", "parameters": ["ab", "c"]}),
        json!({"name": "a", "parameters": ["a", "bc"]}),
        json!({"name": "a", "parameters": ["abc"]}),
        json!({"name": "a", "parameters": {"x": 1, "y": 2}}),
        json!({"name": "a", "parameters": {"y": 2, "x": 1}}),
        json!({"name": "a", "parameters": {"x": {"y": 2}}}),
        json!({"name": "a", "parameters": {"x": 1}}),
        json!({"name": "a", "parameters": {"x": null}}),
        json!({"name": "a", "parameters": {"x": "null"}}),
        json!({"name": "a", "parameters": {"x": []}}),
        json!({"name": "a", "parameters": {"x": {}}}),
        json!({"name": "a", "response": {"x": 1}}),
        json!({"name": "a", "response": null}),
        json!({"name": "a", "response": 1, "result": 2}),
        json!({"name": "a", "result": 2, "response": 1}),
        json!({"name": "a", "description": "x".repeat(127)}),
        json!({"name": "a", "description": "x".repeat(128)}),
        json!({"name": "a", "description": "x".repeat(16_384)}),
    ];
    let mut sets: Vec<Vec<Tool>> = vec![Vec::new()];
    sets.extend(
        functions
            .iter()
            .map(|function| vec![declared(function.clone())]),
    );
    let (a, b) = (
        declared(functions[0].clone()),
        declared(functions[1].clone()),
    );
    sets.extend([
        vec![a.clone(), b.clone()],
        vec![b.clone(), a.clone()],
        vec![a.clone(), a],
        vec![b.clone(), b],
    ]);
    sets.extend(
        [
            json!({"type": "custom", "function": {"name": "a"}}),
            json!({"type": "function", "function": {"name": "a"}, "x": 1}),
            json!({"type": "function", "function": {"name": "a"}, "x": 2}),
            json!({"type": "function", "function": {"name": "a", "x": 1}}),
            json!({"type": "function", "function": {"name": "a", "x": 1}, "x": 1}),
        ]
        .map(|tool| vec![serde_json::from_value(tool).unwrap()]),
    );

    let texts: Vec<Vec<u8>> = sets
        .iter()
        .map(|set| serde_json::to_vec(set).unwrap())
        .collect();
    let keys: Vec<Vec<u8>> = sets.iter().map(|set| key_of(set.as_slice())).collect();
    for (i, text) in texts.iter().enumerate() {
        for (j, other) in texts.iter().enumerate() {
            assert_eq!(
                text == other,
                i == j,
                "the list holds no set twice: {i} and {j}"
            );
            assert_eq!(
                keys[i] == keys[j],
                i == j,
                "the keys of {} and {}",
                String::from_utf8_lossy(text),
                String::from_utf8_lossy(other)
            );
        }
    }

    // Read from another text of the same tools, the key is the same: a
    // schema given as `null` is a schema not given.
    let absent = [declared(json!({"name": "a"}))];
    let null = [declared(json!({"name": "a", "parameters": null}))];
    assert_eq!(
        serde_json::to_vec(&absent).unwrap(),
        serde_json::to_vec(&null).unwrap()
    );
    assert_eq!(key_of(&absent), key_of(&null));
    assert_eq!(key_of(&absent), keys[1], "and it is the key of the list's");
}

/// The table's bounds were set by the serialized bytes and read the key: a
/// key is no longer than its set serialized, whatever the set is made of
/// (many numbers, arrays in arrays, many fields, texts at the lengths where
/// a length takes one more byte), so a set the key bound admitted it still
/// admits. (The weight is another matter for a tool with no schema, which is
/// charged the `null` schema its texts hold: the test of that name above.)
#[test]
fn a_key_is_no_longer_than_its_tools_serialized() {
    let many_fields: Map<String, Value> = (0..300).map(|i| (format!("k{i}"), json!(i))).collect();
    let shapes = [
        json!({"name": "n"}),
        json!({"name": "n", "parameters": {"enum": (0..12_000).map(|i| i % 10).collect::<Vec<_>>()}}),
        json!({"name": "n", "parameters": (0..200).map(|_| vec![0; 128]).collect::<Vec<_>>()}),
        json!({"name": "n", "parameters": (0..200).map(|_| json!([])).collect::<Vec<_>>()}),
        json!({"name": "n", "parameters": many_fields}),
        json!({"name": "n", "parameters": ["x".repeat(127), "x".repeat(128), "x".repeat(16_383)]}),
        json!({"name": "n".repeat(200), "description": "d".repeat(20_000),
            "parameters": {("k".repeat(130)): "v".repeat(16_384)}}),
    ];
    for shape in shapes {
        let set = [declared(shape)];
        let (key, text) = (key_of(&set), serde_json::to_vec(&set).unwrap());
        assert!(
            text.len() <= PREPARED_TOOLS_MAX_KEY_BYTES && key.len() <= text.len(),
            "{} key bytes for {} serialized",
            key.len(),
            text.len()
        );
    }
}

/// A forced call's constraint is charged to the two weight bounds the table has for its sets,
/// with its key: one byte over the set's bound or over the table's and nothing is kept or
/// charged, a text that reaches a bound exactly is kept; the oldest of
/// [`FORCED_CALLS_KEPT`] goes for the next and gives its weight back; one key keeps one
/// constraint; and a set of a table that started over since keeps nothing more.
#[test]
fn a_kept_constraint_is_charged_to_its_sets_bound_and_to_the_tables() {
    let key = |parts: u8| ForcedCallKey {
        table: Weak::new(),
        compiled: false,
        one_call: parts & 1 != 0,
        reasoning_open: parts & 2 != 0,
        thought_closed: parts & 4 != 0,
        start: GrammarStart::Unknown,
        vocabulary: TagVocabulary::Current,
        continues: false,
        answer_opened: false,
    };
    let call = |len: usize| KeptCall {
        text: Arc::from("x".repeat(len)),
        opens_with_free_text: false,
    };
    let set = |generation: u64| ForcedCalls {
        generation,
        set_weight: 1_000,
        calls: RwLock::new(Vec::new()),
    };
    let lens = |calls: &ForcedCalls| -> Vec<usize> {
        calls
            .calls
            .read()
            .iter()
            .map(|(_, kept)| kept.text.len())
            .collect()
    };
    let table_of = |weight: usize| Kept {
        weight,
        ..Kept::default()
    };

    // The set's bound, in a table with room.
    let mut table = table_of(1_000);
    let calls = set(0);
    let room = PREPARED_TOOLS_MAX_SET_WEIGHT - 1_000 - FORCED_CALL_WEIGHT;
    calls.keep_in(&mut table, key(0), call(room + 1));
    assert!(lens(&calls).is_empty(), "over the set's bound by one byte");
    assert_eq!(table.weight, 1_000, "what is not kept is not charged");
    calls.keep_in(&mut table, key(0), call(room));
    assert_eq!(lens(&calls), [room], "a text that reaches the set's bound");
    assert_eq!(table.weight, PREPARED_TOOLS_MAX_SET_WEIGHT);
    calls.keep_in(&mut table, key(1), call(0));
    assert_eq!(lens(&calls), [room], "the set is at its bound");
    assert_eq!(table.weight, PREPARED_TOOLS_MAX_SET_WEIGHT);

    // The table's bound, for a set with room.
    let full = PREPARED_TOOLS_KEPT_WEIGHT - FORCED_CALL_WEIGHT - 10;
    let mut table = table_of(full);
    let calls = set(0);
    calls.keep_in(&mut table, key(0), call(11));
    assert!(
        lens(&calls).is_empty(),
        "over the table's bound by one byte"
    );
    assert_eq!(table.weight, full);
    calls.keep_in(&mut table, key(0), call(10));
    assert_eq!(lens(&calls), [10], "a text that reaches the table's bound");
    assert_eq!(table.weight, PREPARED_TOOLS_KEPT_WEIGHT);

    // The oldest goes for the fifth and gives its weight back; a key keeps one constraint.
    let mut table = table_of(1_000);
    let calls = set(0);
    for parts in 0..5 {
        calls.keep_in(&mut table, key(parts), call(100 + usize::from(parts)));
    }
    assert_eq!(lens(&calls), [101, 102, 103, 104]);
    let charged = 1_000 + FORCED_CALLS_KEPT * FORCED_CALL_WEIGHT + 101 + 102 + 103 + 104;
    assert_eq!(table.weight, charged);
    calls.keep_in(&mut table, key(4), call(999));
    assert_eq!(
        lens(&calls),
        [101, 102, 103, 104],
        "one key, one constraint"
    );
    assert_eq!(table.weight, charged);

    // A table that started over since the set was kept no longer charges the set.
    let mut later = Kept {
        generation: 1,
        ..Kept::default()
    };
    let calls = set(0);
    calls.keep_in(&mut later, key(0), call(10));
    assert!(
        lens(&calls).is_empty(),
        "a set of the table before keeps nothing"
    );
    assert_eq!(later.weight, 0);
}

/// The key of a kept constraint, by whether it forces one call.
fn forced(one_call: bool) -> ForcedCallKey {
    ForcedCallKey {
        table: Weak::new(),
        compiled: false,
        one_call,
        reasoning_open: false,
        thought_closed: false,
        start: GrammarStart::Unknown,
        vocabulary: TagVocabulary::Current,
        continues: false,
        answer_opened: false,
    }
}

/// A constraint whose text is `len` bytes.
fn constraint(len: usize) -> KeptCall {
    KeptCall {
        text: Arc::from("x".repeat(len)),
        opens_with_free_text: false,
    }
}

/// What `tools` weigh kept, without a constraint.
fn weight_of(tools: &[Tool]) -> usize {
    set_weight(key_of(tools).len(), &tool_values(tools).unwrap())
}

/// Starts the table over through its count bound, as requests do: new sets
/// until one stands alone.
fn start_over(tag: &str) {
    let before = PREPARED_TOOLS.read().generation;
    for i in 0..=PREPARED_TOOLS_KEPT {
        prepare_tools(&[tool(&format!("{tag}_{i}"), "fills the table")]).unwrap();
        let table = PREPARED_TOOLS.read();
        if table.generation != before || table.sets.len() == 1 {
            return;
        }
    }
    panic!("the table did not start over within its count bound");
}

/// A keep that keeps nothing takes no write lock, since a form that is never
/// kept asks it on every request: beside a reader of the table, a text the
/// set's bound refuses, a set of the table before and a key kept already all
/// come back, where a write lock would wait for the reader to go.
#[test]
fn a_keep_that_keeps_nothing_waits_for_no_reader_of_the_table() {
    let _serial = SERIAL.lock().unwrap();
    let returns_beside_a_reader = |calls: &Arc<ForcedCalls>, len: usize| {
        // A writer of a test outside this lock may queue behind the reader
        // and hold the keep back with it: three tries tell that apart from a
        // keep that waits for the reader itself, which fails them all.
        (0..3).any(|_| {
            let reader = PREPARED_TOOLS.read();
            let (done, waits) = mpsc::channel();
            let kept = Arc::clone(calls);
            let keep = std::thread::spawn(move || {
                kept.keep(forced(false), constraint(len));
                done.send(()).ok();
            });
            let returned = waits
                .recv_timeout(std::time::Duration::from_secs(2))
                .is_ok();
            drop(reader);
            keep.join().unwrap();
            returned
        })
    };

    let (_, before) =
        prepare_tools_with_calls(&[tool("lock_before", "kept by the table before")]).unwrap();
    let before = before.expect("kept");
    start_over("lock_fill");
    let (_, calls) =
        prepare_tools_with_calls(&[tool("lock_set", "kept by the table that stands")]).unwrap();
    let calls = calls.expect("kept");

    assert!(
        returns_beside_a_reader(&calls, PREPARED_TOOLS_MAX_SET_WEIGHT),
        "a text the set's bound refuses"
    );
    assert!(
        returns_beside_a_reader(&before, 8),
        "a set of the table before"
    );
    assert!(calls.kept().is_empty() && before.kept().is_empty());
    calls.keep(forced(false), constraint(8));
    assert_eq!(calls.kept().len(), 1, "a keep that fits still keeps");
    assert!(returns_beside_a_reader(&calls, 8), "a key kept already");
    assert_eq!(calls.kept().len(), 1);
}

/// The kept constraints give way before the table starts over: a new set
/// that fits only without them takes their room, and the table keeps every
/// set it held, as a table with no constraint kept does; it starts over only
/// where the sets alone leave no room.
#[test]
fn the_kept_constraints_give_way_before_the_table_starts_over() {
    let _serial = SERIAL.lock().unwrap();
    start_over("edge_fill");
    let first_tools = [tool("edge_first", "kept while the sets fit")];
    let (first, calls) = prepare_tools_with_calls(&first_tools).unwrap();
    let calls = calls.expect("kept");
    calls.keep(forced(false), constraint(1_000));
    assert_eq!(calls.kept().len(), 1);
    let generation = PREPARED_TOOLS.read().generation;

    // The table one byte short of room for the next set, the constraint in
    // the sum: without the constraint the set fits.
    let next_tools = [tool("edge_next", "fits where the constraint stood")];
    let next = weight_of(&next_tools);
    let full = PREPARED_TOOLS_KEPT_WEIGHT - next + 1;
    PREPARED_TOOLS.write().weight = full;
    prepare_tools(&next_tools).unwrap();
    assert!(calls.kept().is_empty(), "the constraint went first");
    {
        let table = PREPARED_TOOLS.read();
        assert_eq!(table.generation, generation, "the table did not start over");
        assert_eq!(
            table.weight,
            full - (FORCED_CALL_WEIGHT + 1_000) + next,
            "the constraint gave its weight back and the set is charged"
        );
    }
    assert!(
        Arc::ptr_eq(&first, &prepare_tools(&first_tools).unwrap()),
        "a set the table held is the one its next request reads"
    );

    // No constraint is left to give way: the sets alone leave no room.
    PREPARED_TOOLS.write().weight = PREPARED_TOOLS_KEPT_WEIGHT;
    prepare_tools(&[tool("edge_last", "starts the table over")]).unwrap();
    assert_ne!(PREPARED_TOOLS.read().generation, generation);
    assert!(
        !Arc::ptr_eq(&first, &prepare_tools(&first_tools).unwrap()),
        "the table started over"
    );
}

/// What the preparation hands the constraints of a set it keeps: the set's
/// own weight, so a text one byte over the set's bound is refused and one
/// that reaches it is kept; and the table's generation, stepped where the
/// table starts over, so a set of the table before keeps nothing more and
/// charges the table that stands nothing. The next request of the same tools
/// is handed those very constraints, so it reads what the first kept.
#[test]
fn a_kept_sets_constraints_are_handed_its_weight_and_the_tables_generation() {
    let _serial = SERIAL.lock().unwrap();
    start_over("handed_fill");
    let tools = [tool("handed_set", "kept with its own weight")];
    let (_, calls) = prepare_tools_with_calls(&tools).unwrap();
    let calls = calls.expect("kept");
    let (_, again) = prepare_tools_with_calls(&tools).unwrap();
    assert!(
        Arc::ptr_eq(&calls, &again.expect("handed")),
        "the next request of a kept set is handed the very constraints of the first"
    );
    let (_, before) =
        prepare_tools_with_calls(&[tool("handed_before", "kept by the table before")]).unwrap();
    let before = before.expect("kept");
    let room = PREPARED_TOOLS_MAX_SET_WEIGHT - weight_of(&tools) - FORCED_CALL_WEIGHT;
    calls.keep(forced(false), constraint(room + 1));
    assert!(
        calls.kept().is_empty(),
        "one byte over the set's bound, by the set's own weight"
    );
    calls.keep(forced(false), constraint(room));
    assert_eq!(calls.kept().len(), 1, "a text that reaches the set's bound");

    start_over("handed_next");
    let charged = PREPARED_TOOLS.read().weight;
    before.keep(forced(false), constraint(8));
    assert!(
        before.kept().is_empty(),
        "a set of the table before keeps nothing more"
    );
    assert_eq!(
        PREPARED_TOOLS.read().weight,
        charged,
        "and charges the table that stands nothing"
    );
}

/// The table has room for its bound from the first set it keeps to the start
/// over, and behind it: a map that grows as it fills hashes every kept key
/// again under the write lock, while every request with tools waits at its
/// read.
#[test]
fn the_table_has_room_for_its_bound_and_never_grows() {
    let _serial = SERIAL.lock().unwrap();
    start_over("room_first");
    let (room, generation) = {
        let table = PREPARED_TOOLS.read();
        (table.sets.capacity(), table.generation)
    };
    assert!(
        room >= PREPARED_TOOLS_KEPT,
        "a table that started over has room for {PREPARED_TOOLS_KEPT} sets, not {room}"
    );
    for i in 0..2 * PREPARED_TOOLS_KEPT {
        prepare_tools(&[tool(&format!("room_{i}"), "one of many")]).unwrap();
        let table = PREPARED_TOOLS.read();
        assert_eq!(
            table.sets.capacity(),
            room,
            "the table grew at set {i}, with {} kept",
            table.sets.len()
        );
    }
    assert!(
        PREPARED_TOOLS.read().generation > generation,
        "the sets crossed a start over"
    );
}
