//! The committed `policyspec.schema.json` is generated from the spec types.
//! The tests hold the artifact to the generated schema and check its
//! document shapes. `SMG_POLICY_SCHEMA_WRITE=1` writes the generated
//! schema to the file.

use std::{collections::BTreeSet, fs, path::Path};

use serde_json::Value;
use smg_grand_central::{
    document::{
        PolicySpec, PrioritySpec, SpecError, API_VERSION, MAX_ADMISSIONS, MAX_BLOCK_HASHES,
        MAX_ENGINES, MAX_HEADERS, MAX_LABELS, MAX_SIGNALS, MAX_ZONES,
    },
    stages::StageRegistry,
};

/// A signal's name as a sum writes it: `signal.` before a name of the
/// signal names' own pattern.
const SIGNAL_TERM: &str = r"^signal\.[a-z][a-z0-9_]{0,62}$";

fn schema_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("policyspec.schema.json")
}

#[test]
fn the_committed_schema_matches_the_spec_types() {
    let generated = PolicySpec::schema_json().expect("the schema serializes");
    let path = schema_path();
    if std::env::var_os("SMG_POLICY_SCHEMA_WRITE").is_some() {
        // Written whole beside the file, then moved over it: the cases of
        // this program that read the committed file take the old file or
        // the new one, never one half written.
        let whole = path.with_extension("json.tmp");
        fs::write(&whole, &generated).expect("the schema's folder is writable");
        fs::rename(&whole, &path).expect("the schema file is replaced whole");
        return;
    }
    let committed = fs::read_to_string(&path).unwrap_or_default();
    assert!(
        committed == generated,
        "{} does not match the spec types: run \
         `SMG_POLICY_SCHEMA_WRITE=1 cargo test -p smg-grand-central --test document schema::` \
         and commit the file",
        path.display()
    );
}

/// A load limit's `limit` takes `load.max_running` and a number from 1e-12 to 1e12; the capacity of
/// `has-room` takes no `load.max_running`.
#[test]
fn the_committed_schema_admits_the_running_window_as_a_load_limits_limit() {
    let committed = fs::read_to_string(schema_path()).expect("the committed schema");
    let schema: Value = serde_json::from_str(&committed).expect("a JSON schema");
    let defs = &schema["$defs"];
    let load_limit = &defs["AdmissionLoadLimit"];
    assert_eq!(
        load_limit["properties"]["limit"]["anyOf"],
        serde_json::json!([
            { "$ref": "#/$defs/Capacity", "minimum": 1e-12, "maximum": 1e12 },
            { "const": "load.max_running" }
        ])
    );
    assert_eq!(
        load_limit["required"],
        serde_json::json!(["limit", "metrics"])
    );
    let capacity = defs["Capacity"].to_string();
    assert!(!capacity.contains("load.max_running"), "{capacity}");
}

#[test]
fn the_committed_schema_admits_least_cost_with_terms_and_a_margin() {
    let committed = fs::read_to_string(schema_path()).expect("the committed schema");
    let schema: Value = serde_json::from_str(&committed).expect("a JSON schema");
    let defs = &schema["$defs"];
    let entries = defs["ScoreStage"]["oneOf"]
        .as_array()
        .expect("the scorer entries");
    let entry = entries
        .iter()
        .find(|entry| entry["properties"].get("least-cost").is_some())
        .expect("the least-cost entry");
    assert_eq!(entry["required"], serde_json::json!(["least-cost"]));
    assert_eq!(
        entry["properties"]["least-cost"]["$ref"],
        "#/$defs/LeastCostParams"
    );
    let params = &defs["LeastCostParams"];
    assert_eq!(params["required"], serde_json::json!(["terms"]));
    let terms = &params["properties"]["terms"];
    // A name is one of the closed list, or a declared signal's behind the
    // family's name.
    assert_eq!(
        terms["propertyNames"]["anyOf"],
        serde_json::json!([
            { "enum": [
                "candidate.in_flight",
                "load.active_kv_permille",
                "load.kv_usage_permille",
                "load.queued",
                "load.resident_tokens",
                "load.running",
                "load.waiting_uncached_tokens",
                "sent.requests",
                "sent.tokens",
            ] },
            { "pattern": SIGNAL_TERM }
        ])
    );
    let coefficient = &terms["additionalProperties"];
    assert_eq!(coefficient["type"], "number");
    assert_eq!(coefficient["minimum"], -1e15);
    assert_eq!(coefficient["maximum"], 1e15);
    assert_eq!(coefficient["not"]["const"], 0);
    let margin = &params["properties"]["margin"]["anyOf"];
    assert_eq!(margin[0]["type"], "number");
    assert_eq!(margin[0]["minimum"], 0);
    assert_eq!(margin[1]["$ref"], "#/$defs/CostMargin");
    assert_eq!(defs["CostMargin"]["properties"]["absolute"]["default"], 0.0);
    assert_eq!(defs["CostMargin"]["properties"]["relative"]["default"], 0.0);
    assert_eq!(
        params["properties"]["unreported"]["anyOf"][0]["$ref"],
        "#/$defs/Unreported"
    );
    let unreported = &defs["Unreported"]["oneOf"];
    assert_eq!(unreported[1]["const"], "missing-as-zero");
    let over_least = &unreported[0]["properties"]["over-least"];
    assert_eq!(over_least["required"], serde_json::json!(["request_cost"]));
    assert_eq!(over_least["properties"]["request_cost"]["type"], "number");
    // Its parameters have no default: the stock scorers a document names
    // bare, the open string's examples, leave it out.
    let bare = defs["ScoreSpec"]["anyOf"][0]["examples"]
        .as_array()
        .expect("the stock names");
    assert!(!bare.iter().any(|name| name == "least-cost"), "{bare:?}");
}

/// A stage's name is open in both forms for a scorer and a picker, as for
/// a filter: the schema cannot know a host's catalog, and the validator
/// refuses an unknown name by its path. A map is a stock stage with its
/// typed parameters, or one key that is no stock typed name's.
#[test]
fn the_committed_schema_admits_a_scorer_and_a_picker_by_any_name() {
    let committed = fs::read_to_string(schema_path()).expect("the committed schema");
    let schema: Value = serde_json::from_str(&committed).expect("a JSON schema");
    let defs = &schema["$defs"];
    let scorers: Vec<&str> = StageRegistry::builtin().scorers().collect();
    // The open string lists the stock names a document writes bare, and
    // enforces none.
    let bare: Vec<&str> = scorers
        .iter()
        .copied()
        .filter(|name| !matches!(*name, "resident-work" | "least-cost"))
        .collect();
    let pickers: Vec<&str> = StageRegistry::builtin()
        .pickers()
        .filter(|name| *name != "best-with-temperature")
        .collect();
    assert_eq!(
        defs["ScoreSpec"]["anyOf"],
        serde_json::json!([
            { "type": "string", "examples": bare },
            { "$ref": "#/$defs/ScoreStage" },
            {
                "type": "object",
                "minProperties": 1,
                "maxProperties": 1,
                "propertyNames": { "not": { "enum": scorers } },
                "additionalProperties": { "type": "object" }
            }
        ])
    );
    assert_eq!(
        defs["PickSpec"]["anyOf"],
        serde_json::json!([
            { "type": "string", "examples": pickers },
            { "$ref": "#/$defs/PickStage" },
            {
                "type": "object",
                "minProperties": 1,
                "maxProperties": 1,
                "propertyNames": { "not": { "enum": ["best", "best-with-temperature"] } },
                "additionalProperties": { "type": "object" }
            }
        ])
    );
}

#[test]
fn the_committed_schema_admits_a_filter_by_its_name_and_by_its_name_with_parameters() {
    let committed = fs::read_to_string(schema_path()).expect("the committed schema");
    let schema: Value = serde_json::from_str(&committed).expect("a JSON schema");
    let defs = &schema["$defs"];
    assert_eq!(
        defs["ProfileSpec"]["properties"]["filter"]["items"]["$ref"],
        "#/$defs/FilterSpec"
    );
    // A bare name is any string: a host adds names, and the stock ones
    // are listed as examples. A built-in with parameters has a schema of
    // its own. A host's name with parameters is one key, no built-in's
    // with parameters, mapped to a map.
    let filters: Vec<&str> = StageRegistry::builtin().filters().collect();
    assert_eq!(
        filters,
        [
            "healthy",
            "not-overloaded",
            "has-capacity",
            "has-room",
            "not-tried"
        ]
    );
    assert_eq!(
        defs["FilterSpec"]["anyOf"],
        serde_json::json!([
            { "type": "string", "examples": filters },
            { "$ref": "#/$defs/FilterStage" },
            {
                "type": "object",
                "minProperties": 1,
                "maxProperties": 1,
                "propertyNames": { "not": { "enum": ["has-room", "has-capacity"] } },
                "additionalProperties": { "type": "object" }
            }
        ])
    );
    // The rule of `has-room`: its two required parts, no other key, and
    // the names it may sum. The word that left the rule names no value: its
    // schema is null alone.
    let rule = &defs["HasRoomParams"];
    assert_eq!(
        rule["required"],
        serde_json::json!(["used", "capacity_per_worker"])
    );
    assert_eq!(rule["additionalProperties"], false);
    assert_eq!(rule["properties"]["capacity"]["type"], "null");
    assert_eq!(
        rule["properties"]["capacity_per_worker"]["$ref"],
        "#/$defs/Capacity"
    );
    let names = &rule["properties"]["used"]["propertyNames"]["anyOf"];
    let listed = names[0]["enum"]
        .as_array()
        .expect("the names the rule may sum");
    for name in [
        "load.resident_tokens",
        "request.max_output_tokens",
        "request.prompt_tokens",
        "sent.tokens",
    ] {
        assert!(listed.iter().any(|listed| listed == name), "{name}");
    }
    // A signal's name is summed too, and a signal may hold the capacity.
    assert_eq!(names[1]["pattern"], SIGNAL_TERM);
    assert_eq!(defs["Capacity"]["anyOf"][1]["pattern"], SIGNAL_TERM);
}

/// Every object schema under `root` either lists its properties and refuses
/// the rest, or is a map (`additionalProperties` a schema), never open.
fn objects_are_closed(value: &Value, at: &str, open: &mut Vec<String>) {
    if let Some(map) = value.as_object() {
        let closed = map.get("type").and_then(Value::as_str) != Some("object")
            || !map.contains_key("properties")
            || map.get("additionalProperties") == Some(&Value::Bool(false));
        if !closed {
            open.push(at.to_string());
        }
        for (key, child) in map {
            objects_are_closed(child, &format!("{at}/{key}"), open);
        }
    } else if let Some(items) = value.as_array() {
        for (i, child) in items.iter().enumerate() {
            objects_are_closed(child, &format!("{at}/{i}"), open);
        }
    }
}

#[test]
fn the_schema_names_every_section_and_refuses_unknown_properties() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    let root = schema.as_object().expect("an object schema");
    let properties: BTreeSet<&str> = root["properties"]
        .as_object()
        .expect("root properties")
        .keys()
        .map(String::as_str)
        .collect();
    let expected: BTreeSet<&str> = [
        "apiVersion",
        "generation",
        "view",
        "index",
        "signals",
        "plugins",
        "profiles",
        "sessions",
        "admissions",
        "tenants",
        "plans",
        "bindings",
        "explain",
    ]
    .into_iter()
    .collect();
    assert_eq!(properties, expected);
    assert_eq!(root["additionalProperties"], Value::Bool(false));
    assert!(!properties.contains("kind"));
    let required: Vec<&str> = root["required"]
        .as_array()
        .expect("required")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(required, ["apiVersion", "profiles"]);

    let mut open = Vec::new();
    objects_are_closed(&schema, "", &mut open);
    assert!(open.is_empty(), "open object schemas: {open:?}");

    let defs = schema["$defs"].as_object().expect("$defs");
    for name in [
        "ViewSpec",
        "PrioritySpec",
        "IndexSpec",
        "PlansSpec",
        "ProfileSpec",
        "ScoreSpec",
        "ScoreStage",
        "PickSpec",
        "BindingSpec",
        "ProfileNames",
        "Match",
        "OverloadSpec",
        "SessionsSpec",
        "CanarySpec",
        "NamedPlugin",
        "Admission",
        "AdmissionLoadLimit",
        "AdmissionScheduler",
        "AdmissionQueue",
        "AdmissionRateLimit",
        "RateLimitBy",
        "TenantRateLimit",
        "TenantSpec",
    ] {
        assert!(defs.contains_key(name), "{name} missing from $defs");
    }
    assert_eq!(
        defs["ViewSpec"]["properties"]["max_block_hashes"]["default"],
        4_096
    );
    assert_eq!(
        defs["SessionsSpec"]["properties"]["ttl_s"]["default"],
        14_400
    );
    // The stock names a document writes bare are the open string's
    // examples, listed and not enforced: the catalog minus the stages
    // whose parameters have no default.
    let bare = |def: &str| -> Vec<String> {
        let names = defs[def]["anyOf"][0]["examples"].as_array();
        let names = names.expect("the stock names").iter();
        names
            .map(|name| name.as_str().expect("a name").to_string())
            .collect()
    };
    // Read from the stock catalog, the one the validator resolves a name in.
    // The catalog's pickers are a table of its own, so a picker in one and
    // not in the other fails here. Its scorers are the list the schema
    // reads, so the literals are what pins a published spelling.
    let stock = StageRegistry::builtin();
    let scorers: Vec<&str> = stock
        .scorers()
        .filter(|name| !matches!(*name, "resident-work" | "least-cost"))
        .collect();
    assert_eq!(bare("ScoreSpec"), scorers);
    assert_eq!(
        scorers,
        [
            "least-load",
            "least-requests",
            "fewest-sessions",
            "session-affinity",
            "prefix-affinity",
            "kv-pressure",
            "warmup-slice",
            "bucket",
            "consistent-hash",
        ]
    );
    let pickers: Vec<&str> = stock
        .pickers()
        .filter(|name| *name != "best-with-temperature")
        .collect();
    assert_eq!(bare("PickSpec"), pickers);
    assert_eq!(
        pickers,
        [
            "best",
            "round-robin",
            "random",
            "power-of-two",
            "count-first",
            "power-of-two-count-first",
            "passthrough",
            "manual",
        ]
    );
    // The ranges the validator enforces are the schema's too, so an editor
    // refuses on shape what apply would refuse.
    let field = |def: &str, name: &str| defs[def]["properties"][name].clone();
    assert_eq!(field("CanarySpec", "percent")["maximum"], 100);
    assert_eq!(field("CanarySpec", "percent")["minimum"], 1);
    assert_eq!(field("SessionsSpec", "inflight_cap")["minimum"], 1);
    // A binding's overload block names no number: either field is left out
    // or null.
    assert_eq!(field("OverloadSpec", "waiting_requests")["type"], "null");
    assert_eq!(field("OverloadSpec", "token_usage")["type"], "null");
    assert_eq!(field("Weight", "weight")["exclusiveMinimum"], 0);
    assert_eq!(field("PrefixAffinityParams", "threshold")["maximum"], 1.0);
    assert_eq!(field("BucketParams", "rel_threshold")["minimum"], 1.0);
    assert_eq!(field("IndexSpec", "ttl_s")["minimum"], 1);
    assert_eq!(field("ViewSpec", "block_size")["minimum"], 1);
    assert_eq!(field("ViewSpec", "boundaries")["items"]["minimum"], 1);
    assert_eq!(field("ViewSpec", "headers")["maxItems"], MAX_HEADERS);
    assert_eq!(field("PrioritySpec", "values")["maxProperties"], 64);
    assert_eq!(field("ViewSpec", "labels")["maxItems"], MAX_LABELS);
    assert_eq!(field("ViewSpec", "zones")["maxItems"], MAX_ZONES);
    assert_eq!(field("ViewSpec", "runtimes")["maxItems"], MAX_ENGINES);
    assert_eq!(field("ViewSpec", "engines")["maxItems"], MAX_ENGINES);
    assert_eq!(
        field("ViewSpec", "max_block_hashes")["maximum"],
        MAX_BLOCK_HASHES
    );
    assert_eq!(field("SignalSpec", "max_age_ms")["minimum"], 1);
    assert_eq!(field("SignalSpec", "max_age_ms")["maximum"], 3_599_999);
    // A unit's length and its alphabet, as the validator takes them.
    assert_eq!(field("SignalSpec", "unit")["minLength"], 1);
    assert_eq!(field("SignalSpec", "unit")["maxLength"], 31);
    assert_eq!(field("SignalSpec", "unit")["pattern"], "^[!-~]*$");
    // A signal's name and the count of signals, as the validator takes them.
    let signals = &root["properties"]["signals"];
    assert_eq!(signals["maxProperties"], MAX_SIGNALS);
    assert_eq!(
        signals["propertyNames"]["pattern"],
        "^[a-z][a-z0-9_]{0,62}$"
    );
    // The count of profiles, as the validator takes it.
    let profiles = &root["properties"]["profiles"];
    assert_eq!(profiles["minProperties"], 1);
    assert_eq!(profiles["maxProperties"], u16::MAX);
    // A map of profiles by side names one side at least, and no key but
    // a side's name, as the validator takes it.
    let by_side = &defs["ProfileNames"]["anyOf"][1];
    assert_eq!(by_side["minProperties"], 1);
    assert_eq!(
        by_side["propertyNames"]["enum"],
        serde_json::json!(["prefill", "decode", "encode"])
    );
    // An admission's name and the count of admissions: a name is written
    // as a signal's.
    let admissions = &root["properties"]["admissions"];
    assert_eq!(admissions["maxProperties"], MAX_ADMISSIONS);
    assert_eq!(
        admissions["propertyNames"]["pattern"],
        "^[a-z][a-z0-9_]{0,62}$"
    );
    // The ids of `tenants`: 65,536 at the most beside the key `"*"`, each
    // of one character or more. Both bands of an entry are optional.
    let tenants = &root["properties"]["tenants"];
    assert_eq!(tenants["maxProperties"], 65_537);
    assert_eq!(tenants["propertyNames"]["minLength"], 1);
    assert_eq!(defs["TenantSpec"].get("required"), None);
    assert_eq!(field("TenantSpec", "max_priority")["format"], "int32");
    assert_eq!(field("TenantSpec", "priority")["format"], "int32");
    // The ranges of an admission's fields, of a load limit's, of a
    // scheduler's, of a queue's and of a rate limit's. Keys the validator
    // refuses whenever left out stand in `required`; conditional rules stay
    // with the validator.
    assert_eq!(defs["Admission"].get("required"), None);
    assert_eq!(
        defs["AdmissionScheduler"]["required"],
        serde_json::json!(["retry_after_s", "queues"])
    );
    assert_eq!(
        defs["AdmissionQueue"]["required"],
        serde_json::json!(["size", "timeout_ms"])
    );
    assert_eq!(defs["AdmissionRateLimit"].get("required"), None);
    assert_eq!(
        defs["BindingSpec"]["required"],
        serde_json::json!(["profile"])
    );
    let load_limits = field("Admission", "load_limits");
    let roles = serde_json::json!(["single", "prefill", "decode", "encode"]);
    assert_eq!(load_limits["propertyNames"]["enum"], roles);
    assert_eq!(load_limits["additionalProperties"]["minItems"], 1);
    assert_eq!(load_limits["additionalProperties"]["maxItems"], 6);
    assert_eq!(field("Admission", "rate_limits")["maxItems"], 4);
    let limit = &defs["AdmissionRateLimit"];
    let fields = &limit["properties"];
    assert_eq!(fields["shared"]["type"], "boolean");
    assert_eq!(fields["shared"]["default"], false);
    assert_eq!(fields["by"]["$ref"], "#/$defs/RateLimitBy");
    assert_eq!(fields["by"]["deprecated"], true);
    assert_eq!(
        limit["not"],
        serde_json::json!({ "required": ["shared", "by"] })
    );
    let amount = &defs["RateLimitAmount"];
    assert_eq!(amount["type"], serde_json::json!(["integer", "null"]));
    assert_eq!(amount["format"], "uint32");
    assert_eq!(amount["minimum"], 1);
    let count = "#/$defs/RateLimitAmount";
    assert_eq!(fields["requests_per_minute"]["$ref"], count);
    assert_eq!(fields["tokens_per_minute"]["$ref"], count);
    for kind in ["uncached", "cached", "output", "input"] {
        let word = format!("{kind}_tokens_per_minute");
        assert_eq!(fields[&word]["$ref"], count, "{word}");
    }
    // A limit's named tenants: 65,536 ids at the most and none of them `"*"`, each with one
    // of the limit's six amounts at least and no other word.
    let named = &fields["tenants"];
    assert_eq!(named["maxProperties"], 65_536);
    let ids = serde_json::json!({ "minLength": 1, "not": { "const": "*" } });
    assert_eq!(named["propertyNames"], ids);
    assert_eq!(
        named["additionalProperties"]["$ref"],
        "#/$defs/TenantRateLimit"
    );
    let entry = &defs["TenantRateLimit"];
    assert_eq!(entry["minProperties"], 1);
    let amounts: BTreeSet<&str> = entry["properties"]
        .as_object()
        .expect("an entry's amounts")
        .keys()
        .map(String::as_str)
        .collect();
    let stated = fields.as_object().expect("a limit's fields").keys();
    let stated: BTreeSet<&str> = stated
        .map(String::as_str)
        .filter(|word| word.ends_with("_per_minute"))
        .collect();
    assert_eq!(amounts, stated, "an entry takes each amount of a limit");
    for word in amounts {
        assert_eq!(entry["properties"][word]["$ref"], count, "{word}");
    }
    assert_eq!(field("AdmissionQueue", "timeout_ms")["minimum"], 1);
    assert_eq!(field("AdmissionQueue", "timeout_ms")["maximum"], 3_599_999);
    assert_eq!(field("AdmissionQueue", "size")["minimum"], 1);
    assert_eq!(field("AdmissionScheduler", "size")["minimum"], 1);
    assert_eq!(field("AdmissionScheduler", "queues")["minItems"], 1);
    assert_eq!(field("AdmissionScheduler", "queues")["maxItems"], 8);
    // A queue's priority is one whole number, or left out: no map.
    assert_eq!(
        field("AdmissionQueue", "priority")["type"],
        serde_json::json!(["integer", "null"])
    );
    // A word that left the layout names no value: its schema is null alone.
    let left = [
        "mode",
        "priority",
        "queue_size",
        "queue_timeout_ms",
        "retry_after_s",
        "bands",
    ];
    for word in left {
        assert_eq!(field("Admission", word)["type"], "null", "{word}");
    }
    // A share is a number above 0, at most 1, or the word `auto`.
    let share = field("Admission", "share");
    let share = share["anyOf"].as_array().expect("a share's two forms");
    assert_eq!(share[0]["type"], "number");
    assert_eq!(share[0]["exclusiveMinimum"], 0);
    assert_eq!(share[0]["maximum"], 1);
    assert_eq!(share[1]["const"], "auto");
    assert_eq!(field("AdmissionLoadLimit", "metrics")["minItems"], 1);
    let multiplier = field("LoadLimitMetric", "multiplier");
    assert_eq!(multiplier["exclusiveMinimum"], 0);
    assert_eq!(multiplier["maximum"], 1e15);
    // A percent is a whole number: its bounds, and a multiple of 1.
    let headroom = field("AdmissionLoadLimit", "headroom_percent");
    assert_eq!(headroom["minimum"], 0);
    assert_eq!(headroom["maximum"], 99);
    assert_eq!(headroom["multipleOf"], 1);
    let reopen = field("AdmissionLoadLimit", "reopen_at_percent");
    assert_eq!(reopen["minimum"], 1);
    assert_eq!(reopen["maximum"], 100);
    assert_eq!(reopen["multipleOf"], 1);
    assert_eq!(
        field("BindingSpec", "admission")["type"],
        serde_json::json!(["string", "null"])
    );
}

/// A property of one of the schema's definitions.
fn property<'a>(schema: &'a Value, def: &str, name: &str) -> &'a Value {
    &schema["$defs"][def]["properties"][name]
}

/// A header name's characters, as the validator takes them.
const HEADER_NAME: &str = "^[a-z0-9!#$%&'*+.^_`|~-]+$";

/// A model glob's forms, as the validator takes them.
const MODEL_GLOB: &str = r"^(\*[^*]*|[^*]+\*?)$";

/// A label selector's forms, as the validator takes them: a key without
/// `=`, or that key, an `=` and one or more characters of any kind.
const LABEL_SELECTOR: &str = r"^[^=]+(=[\s\S]+)?$";

// The rules the validator holds on one key are the schema's too, so an
// editor refuses on shape what apply would refuse.

#[test]
fn the_schema_states_the_api_version() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    assert_eq!(schema["properties"]["apiVersion"]["const"], API_VERSION);
}

#[test]
fn the_schema_states_a_header_name_wherever_a_document_writes_one() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    for (def, list) in [("ViewSpec", "headers"), ("SessionsSpec", "headers")] {
        assert_eq!(
            property(&schema, def, list)["items"]["pattern"],
            HEADER_NAME,
            "{def}.{list}"
        );
    }
    for (def, name) in [
        ("HeaderMatch", "name"),
        ("KeySourceSpec", "header"),
        ("PrioritySpec", "header"),
    ] {
        assert_eq!(
            property(&schema, def, name)["pattern"],
            HEADER_NAME,
            "{def}.{name}"
        );
    }
    // A spec that names `view.routing_key` leaves the sticky header out, so
    // the same characters are taken there with none at all.
    assert_eq!(
        property(&schema, "SessionsSpec", "sticky_header")["pattern"],
        "^[a-z0-9!#$%&'*+.^_`|~-]*$"
    );
}

#[test]
fn the_schema_refuses_an_empty_name() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    for list in ["zones", "runtimes", "engines"] {
        assert_eq!(
            property(&schema, "ViewSpec", list)["items"]["minLength"],
            1,
            "{list}"
        );
    }
    // A label selector is `key` or `key=value` with no empty side.
    assert_eq!(
        property(&schema, "ViewSpec", "labels")["items"]["pattern"],
        LABEL_SELECTOR
    );
    assert_eq!(property(&schema, "Match", "tenant")["minLength"], 1);
}

#[test]
fn the_schema_refuses_a_name_listed_twice() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    for (def, list) in [
        ("ViewSpec", "headers"),
        ("ViewSpec", "labels"),
        ("ViewSpec", "zones"),
        ("ViewSpec", "runtimes"),
        ("ViewSpec", "engines"),
        ("SessionsSpec", "headers"),
        ("RoutingKeySpec", "sources"),
        ("BindingSpec", "labels"),
        ("HeaderMatch", "values"),
        ("CanarySpec", "tenants"),
    ] {
        assert_eq!(
            property(&schema, def, list)["uniqueItems"],
            true,
            "{def}.{list}"
        );
    }
}

/// The view's runtime list has two keys in the schema: `runtimes`, and the
/// key's first name `engines`, the same list marked as deprecated. A view
/// that writes both is no document: the schema says so, as the reader does.
#[test]
fn the_schema_lists_the_runtime_lists_first_key_as_deprecated() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    let named = property(&schema, "ViewSpec", "runtimes");
    let first = property(&schema, "ViewSpec", "engines");
    assert_eq!(first["deprecated"], true);
    assert!(named.get("deprecated").is_none());
    for bound in ["type", "items", "maxItems", "uniqueItems"] {
        assert_eq!(first[bound], named[bound], "{bound}");
    }
    assert_ne!(first["description"], named["description"]);
    assert_eq!(
        schema["$defs"]["ViewSpec"]["not"],
        serde_json::json!({ "required": ["runtimes", "engines"] })
    );
}

#[test]
fn the_schema_states_the_forms_of_a_model_glob() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    assert_eq!(property(&schema, "Match", "model")["pattern"], MODEL_GLOB);
    assert_eq!(
        schema["properties"]["index"]["propertyNames"]["pattern"],
        MODEL_GLOB
    );
}

// A pattern of the schema and the check validation runs on the same field
// say one rule. Each test below reads its pattern from the schema and
// holds it against `PolicySpec::validate` over a small closed set of
// names, so a change of one side alone that moves an answer on that set
// fails here.

/// A document of one profile with the sections of `rest` beside it.
fn document_with(rest: Value) -> serde_json::Result<PolicySpec> {
    let mut document = serde_json::json!({
        "apiVersion": API_VERSION,
        "profiles": { "p": { "pick": "random" } },
    });
    if let (Some(document), Value::Object(rest)) = (document.as_object_mut(), rest) {
        document.extend(rest);
    }
    serde_json::from_value(document)
}

/// Whether validation takes `document`; a refusal must be the one
/// `refusal` knows.
fn validates(document: &PolicySpec, refusal: impl Fn(&SpecError) -> bool) -> bool {
    match document.validate() {
        Ok(_) => true,
        Err(error) => {
            assert!(refusal(&error), "another refusal: {error:?}");
            false
        }
    }
}

/// Every string of at most five characters over `letters`, the empty one
/// first.
fn strings_over(letters: [char; 2]) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut last = all.clone();
    for _ in 0..5 {
        let mut longer = Vec::with_capacity(last.len() * 2);
        for shorter in &last {
            for letter in letters {
                longer.push(format!("{shorter}{letter}"));
            }
        }
        all.extend(longer.iter().cloned());
        last = longer;
    }
    all
}

/// The bytes a character class holds: `x-y` is a range, any other
/// character is itself. The class of a header name escapes nothing.
fn class_bytes(class: &str) -> BTreeSet<u8> {
    let mut held = BTreeSet::new();
    let mut rest = class.as_bytes();
    loop {
        match rest {
            [low, b'-', high, tail @ ..] => {
                held.extend(*low..=*high);
                rest = tail;
            }
            [one, tail @ ..] => {
                held.insert(*one);
                rest = tail;
            }
            [] => return held,
        }
    }
}

#[test]
fn the_header_pattern_and_validation_take_the_same_names() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    let pattern = property(&schema, "ViewSpec", "headers")["items"]["pattern"]
        .as_str()
        .expect("a pattern");
    assert_eq!(pattern, HEADER_NAME);
    let class = pattern
        .strip_prefix("^[")
        .and_then(|rest| rest.strip_suffix("]+$"))
        .expect("one or more characters of one class");
    let held = class_bytes(class);
    // The empty name and one past ASCII beside the 128 one-byte names: the
    // `+` refuses the first, the class the second.
    let names = (0..=127_u8)
        .map(|byte| char::from(byte).to_string())
        .chain([String::new(), "\u{e9}".to_owned()]);
    for name in names {
        let document = document_with(serde_json::json!({ "view": { "headers": [name] } }))
            .expect("a policy document");
        let taken = validates(
            &document,
            |error| matches!(error, SpecError::BadField { path, .. } if path == "view.headers[0]"),
        );
        let in_pattern = !name.is_empty() && name.bytes().all(|byte| held.contains(&byte));
        assert_eq!(taken, in_pattern, "the name {name:?}");
    }
}

/// The two forms `MODEL_GLOB` states: a star before a run without a star,
/// or a run of one or more characters without a star and at most one star
/// behind it.
fn in_a_glob_form(model: &str) -> bool {
    let plain = |part: &str| !part.contains('*');
    match model.strip_prefix('*') {
        Some(rest) => plain(rest),
        None => {
            let run = model.strip_suffix('*').unwrap_or(model);
            !run.is_empty() && plain(run)
        }
    }
}

#[test]
fn the_model_glob_pattern_and_validation_take_the_same_names() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    assert_eq!(property(&schema, "Match", "model")["pattern"], MODEL_GLOB);
    for model in strings_over(['a', '*']) {
        let document = document_with(serde_json::json!({
            "bindings": [{ "match": { "model": model }, "profile": "p" }],
        }))
        .expect("a policy document");
        let taken = validates(&document, |error| {
            matches!(error, SpecError::BadModelGlob { index: 0, .. })
        });
        assert_eq!(taken, in_a_glob_form(&model), "the model {model:?}");
    }
}

/// The forms `LABEL_SELECTOR` states.
fn in_a_selector_form(label: &str) -> bool {
    match label.split_once('=') {
        Some((key, value)) => !key.is_empty() && !value.is_empty(),
        None => !label.is_empty(),
    }
}

#[test]
fn the_label_pattern_and_validation_take_the_same_selectors() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    assert_eq!(
        property(&schema, "ViewSpec", "labels")["items"]["pattern"],
        LABEL_SELECTOR
    );
    for label in strings_over(['k', '=']) {
        let document = document_with(serde_json::json!({ "view": { "labels": [label] } }))
            .expect("a policy document");
        let taken = validates(
            &document,
            |error| matches!(error, SpecError::BadField { path, .. } if path == "view.labels[0]"),
        );
        assert_eq!(taken, in_a_selector_form(&label), "the label {label:?}");
    }
}

/// Whether `property`'s JSON schema admits a `null` value, following local
/// `#/$defs/` references and returning an error on unresolved references.
fn admits_null(property: &Value, defs: &Value) -> Result<bool, String> {
    fn check<'a>(
        property: &'a Value,
        defs: &'a Value,
        seen: &mut BTreeSet<&'a str>,
    ) -> Result<bool, String> {
        if let Some(reference) = property.get("$ref") {
            let target = reference
                .as_str()
                .and_then(|s| s.strip_prefix("#/$defs/"))
                .ok_or_else(|| format!("unsupported $ref: {reference}"))?;
            let resolved = defs
                .get(target)
                .ok_or_else(|| format!("unresolved $ref: {reference}"))?;
            if seen.insert(target) {
                let nullable = check(resolved, defs, seen);
                seen.remove(target);
                if nullable? {
                    return Ok(true);
                }
            }
        }
        let by_type = match property.get("type") {
            Some(Value::String(kind)) => kind == "null",
            Some(Value::Array(kinds)) => kinds.iter().any(|entry| entry == "null"),
            _ => false,
        };
        if by_type {
            return Ok(true);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = property.get(key).and_then(Value::as_array) {
                for branch in branches {
                    if check(branch, defs, seen)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
    check(property, defs, &mut BTreeSet::new())
}

/// Whether `object` supplies every key listed in `definition["required"]`,
/// with a non-null value unless the property's schema admits `null`.
fn satisfies_required(defs: &Value, definition: &Value, object: &Value) -> Result<bool, String> {
    let Some(map) = object.as_object() else {
        return Ok(false);
    };
    let Some(required) = definition.get("required").and_then(Value::as_array) else {
        return Ok(true);
    };
    let properties = &definition["properties"];
    for key in required.iter().filter_map(Value::as_str) {
        let Some(value) = map.get(key) else {
            return Ok(false);
        };
        if value.is_null() && !admits_null(&properties[key], defs)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn held_document(scheduler: Value) -> serde_json::Result<PolicySpec> {
    document_with(serde_json::json!({
        "admissions": {
            "held": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [{ "name": "sent.requests" }]
                    }]
                },
                "scheduler": scheduler
            }
        }
    }))
}

#[test]
fn the_schema_requires_the_keys_the_validator_refuses_when_missing() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    let defs = &schema["$defs"];

    let binding_def = &defs["BindingSpec"];
    let valid_binding = serde_json::json!({ "profile": "p" });
    assert_eq!(
        satisfies_required(defs, binding_def, &valid_binding),
        Ok(true)
    );
    assert!(
        document_with(serde_json::json!({ "bindings": [valid_binding] }))
            .expect("a policy document")
            .validate()
            .is_ok()
    );

    for (label, binding) in [
        ("missing profile", serde_json::json!({})),
        ("null profile", serde_json::json!({ "profile": null })),
    ] {
        assert_eq!(
            satisfies_required(defs, binding_def, &binding),
            Ok(false),
            "{label}"
        );
        let document =
            document_with(serde_json::json!({ "bindings": [binding] })).expect("a policy document");
        assert!(
            !validates(&document, |error| matches!(
                error,
                SpecError::NoProfile { index: 0 }
            )),
            "{label}"
        );
    }

    let mut nullable_defs = defs.clone();
    nullable_defs["ProfileNames"]["anyOf"]
        .as_array_mut()
        .expect("ProfileNames has anyOf")
        .push(serde_json::json!({ "type": "null" }));
    assert_eq!(
        satisfies_required(
            &nullable_defs,
            binding_def,
            &serde_json::json!({ "profile": null })
        ),
        Ok(true)
    );
    assert!(admits_null(&serde_json::json!({ "$ref": "#/$defs/Missing" }), defs).is_err());

    let pair_without_profile = serde_json::json!({ "plan": "pd-pair" });
    assert_eq!(
        satisfies_required(defs, binding_def, &pair_without_profile),
        Ok(false)
    );
    let pair_doc = document_with(serde_json::json!({ "bindings": [pair_without_profile] }))
        .expect("a policy document");
    assert!(!validates(&pair_doc, |error| matches!(
        error,
        SpecError::SideUnnamed {
            index: 0,
            plan: "pd-pair",
            side: "prefill",
        }
    )));

    let scheduler_def = &defs["AdmissionScheduler"];
    let queue_def = &defs["AdmissionQueue"];
    let valid_queue = serde_json::json!({ "size": 8, "timeout_ms": 1000 });
    let valid_scheduler = serde_json::json!({
        "retry_after_s": { "min": 1, "max": 2 },
        "queues": [valid_queue],
    });
    assert_eq!(
        satisfies_required(defs, scheduler_def, &valid_scheduler),
        Ok(true)
    );
    assert_eq!(satisfies_required(defs, queue_def, &valid_queue), Ok(true));
    assert!(held_document(valid_scheduler)
        .expect("a policy document")
        .validate()
        .is_ok());

    for (label, scheduler, expected_path) in [
        (
            "missing retry_after_s",
            serde_json::json!({ "queues": [{ "size": 8, "timeout_ms": 1000 }] }),
            "admissions.held.scheduler.retry_after_s",
        ),
        (
            "null retry_after_s",
            serde_json::json!({
                "retry_after_s": null,
                "queues": [{ "size": 8, "timeout_ms": 1000 }],
            }),
            "admissions.held.scheduler.retry_after_s",
        ),
        (
            "missing queues",
            serde_json::json!({ "retry_after_s": { "min": 1, "max": 2 } }),
            "admissions.held.scheduler.queues",
        ),
    ] {
        assert_eq!(
            satisfies_required(defs, scheduler_def, &scheduler),
            Ok(false),
            "{label}"
        );
        let document = held_document(scheduler).expect("a policy document");
        assert!(
            !validates(&document, |error| matches!(
                error,
                SpecError::BadField { path, .. } if path == expected_path
            )),
            "{label}"
        );
    }

    for (label, queue, expected_path) in [
        (
            "missing size",
            serde_json::json!({ "timeout_ms": 1000 }),
            "admissions.held.scheduler.queues[0].size",
        ),
        (
            "null size",
            serde_json::json!({ "size": null, "timeout_ms": 1000 }),
            "admissions.held.scheduler.queues[0].size",
        ),
        (
            "missing timeout_ms",
            serde_json::json!({ "size": 8 }),
            "admissions.held.scheduler.queues[0].timeout_ms",
        ),
        (
            "null timeout_ms",
            serde_json::json!({ "size": 8, "timeout_ms": null }),
            "admissions.held.scheduler.queues[0].timeout_ms",
        ),
    ] {
        assert_eq!(
            satisfies_required(defs, queue_def, &queue),
            Ok(false),
            "{label}"
        );
        let document = held_document(serde_json::json!({
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [queue],
        }))
        .expect("a policy document");
        assert!(
            !validates(&document, |error| matches!(
                error,
                SpecError::BadField { path, .. } if path == expected_path
            )),
            "{label}"
        );
    }
}

#[test]
fn the_schema_describes_tenant_ids_and_priorities() {
    let schema = serde_json::to_value(PolicySpec::schema()).expect("a JSON value");
    let tenant_fields = [
        ("Match.tenant", property(&schema, "Match", "tenant")),
        ("tenants", &schema["properties"]["tenants"]),
    ];
    for (name, field) in tenant_fields {
        let description = field["description"]
            .as_str()
            .unwrap_or_else(|| panic!("{name} has no description"));
        for form in ["auth:<id>", "header:<value>", "ip:<address>", "anonymous"] {
            assert!(
                description.contains(form),
                "{name} description omits {form}: {description}"
            );
        }
    }

    let stock = PrioritySpec::default();
    let priority_fields = [
        ("Match.priority", property(&schema, "Match", "priority")),
        (
            "AdmissionQueue.priority",
            property(&schema, "AdmissionQueue", "priority"),
        ),
    ];
    for (name, field) in priority_fields {
        let description = field["description"]
            .as_str()
            .unwrap_or_else(|| panic!("{name} has no description"))
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        for phrase in [
            "`view.priority.header` and `view.priority.values` unwritten",
            &format!("`{}`", stock.header),
        ] {
            assert!(
                description.contains(phrase),
                "{name} description omits {phrase}: {description}"
            );
        }
        for (value, priority) in &stock.values {
            let pair = format!("`{value}` to {priority}");
            assert!(
                description.contains(&pair),
                "{name} description omits {pair}: {description}"
            );
        }
    }
}
