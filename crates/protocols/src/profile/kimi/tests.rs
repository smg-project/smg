use serde_json::json;

use super::*;

/// Steps per value of a schema a test walk runs on, so a walk that expands
/// shared schemas for every combination of branches runs out.
const WORK_PER_VALUE: usize = 32;

/// Reads a schema on what its values buy, at most the request's work.
fn read(schema: &Value) -> SchemaGraph<'_> {
    let demand = WORK_PER_VALUE * values_in(schema).count();
    let mut graph = SchemaGraph::new(Resources::new(schema));
    graph.read(demand.min(WORK_PER_REQUEST));
    graph
}

#[test]
fn work_is_reserved_before_it_starts() {
    let root = json!({});
    let mut graph = read(&root);
    graph.left = 3;
    assert!(graph.spend(2).is_ok());
    assert_eq!(graph.left, 1);
    assert!(graph.spend(2).is_err());
    assert_eq!(graph.left, 1);
    assert!(graph.spend(1).is_ok());
    assert_eq!(graph.left, 0);
}

#[test]
fn an_unfinished_walk_keeps_a_proven_cycle() {
    let branch = json!({"anyOf": [{}, {}]});
    let fields: Map<String, Value> = (0..48).map(|i| (format!("key{i}"), json!({}))).collect();
    let choices = [
        json!({"type": "object", "allOf": vec![branch; 12]}),
        json!({"type": "array", "prefixItems": vec![json!({}); 48],
               "allOf": vec![json!({"contains": {"type": "string"}}); 32]}),
        json!({"type": "object", "minProperties": 1, "properties": fields,
               "allOf": vec![json!({"additionalProperties": {"type": "string"}}); 32]}),
    ];
    for other in ["a", "z"] {
        let cases = [
            (vec![], "#", false),
            (vec![], "#/properties/next", false),
            (vec!["next"], "#", true),
            (vec!["next", other], "#", true),
            (vec![other, "next"], "#", true),
            (vec!["next", other], "#/properties/next", true),
        ];
        for (required, target, endless) in cases {
            let child = json!({
                "type": "object", "required": ["child"],
                "properties": {"child": {"$ref": target}}
            });
            for next in [
                &child,
                &json!({"type": "object", "required": ["x"], "properties": {"x": child}}),
            ] {
                for properties in choices.iter().flat_map(|expensive| {
                    [
                        json!({"next": next, (other): expensive}),
                        json!({(other): expensive, "next": next}),
                    ]
                }) {
                    let schema = json!({
                        "type": "object", "required": required,
                        "properties": properties
                    });
                    let mut graph = read(&schema);
                    assert!(graph.stopped, "{required:?}, {other}");
                    assert_eq!(graph.has_endless_schema(), endless, "{schema}");
                }
            }
        }
    }
}

#[test]
fn kind_bounds_distinguish_possible_and_guaranteed_matches() {
    let scalars = json!({"type": ["string", "number", "boolean", "null"]});
    for (schema, possible, guaranteed) in [
        (json!(true), ANY, ANY),
        (json!(false), 0, 0),
        (json!({"description": "any"}), ANY, ANY),
        (json!({"type": "array"}), ARRAY, ARRAY),
        (
            json!({"type": ["object", "array"]}),
            OBJECT_OR_ARRAY,
            OBJECT_OR_ARRAY,
        ),
        (json!({"type": "object", "required": ["a"]}), OBJECT, 0),
        (json!({"required": ["a"]}), ANY, ANY & !OBJECT),
        (json!({"items": false}), ANY, ANY & !ARRAY),
        (
            json!({"type": ["array", "string"], "minLength": 1}),
            ARRAY | STRING,
            ARRAY,
        ),
        (json!({"type": "kind"}), ANY, 0),
        (json!({"type": ["object", "kind"]}), ANY, 0),
        (json!({"format": "date"}), ANY, 0),
        (json!({"const": "x", "enum": ["y"]}), 0, 0),
        (json!({"const": "x", "enum": ["y", "x"]}), STRING, 0),
        (json!({"const": 1, "enum": [1.0]}), INTEGER, 0),
        (json!({"const": 1.5, "enum": [1.6]}), 0, 0),
        (json!({"const": 1.5, "enum": [1]}), 0, 0),
        (json!({"const": [1], "enum": [[2]]}), 0, 0),
        (
            json!({"const": {"a": [1.0], "b": 2}, "enum": [{"b": 2.0, "a": [1]}]}),
            OBJECT,
            0,
        ),
        (
            json!({"$schema": "http://json-schema.org/draft-04/schema#",
                   "const": "x", "enum": ["y"]}),
            STRING,
            0,
        ),
        (json!({"const": null, "enum": ["x", null]}), NULL, NULL),
        (json!({"enum": [true, false]}), BOOLEAN, BOOLEAN),
        (
            json!({"oneOf": [true, scalars]}),
            OBJECT_OR_ARRAY,
            OBJECT_OR_ARRAY,
        ),
        (
            json!({"oneOf": [{"type": ["object", "array"]}, {"type": "array"}]}),
            OBJECT,
            OBJECT,
        ),
    ] {
        let bounds = read(&schema).bounds_of(&schema).kinds;
        assert_eq!(
            (bounds.possible, bounds.guaranteed),
            (possible, guaranteed),
            "{schema}"
        );
    }
}

#[test]
fn equal_nested_literals_share_each_child_after_number_normalization() {
    let mut left = json!({"a": [1], "b": 2.0});
    let mut right = json!({"b": 2, "a": [1.0]});
    for depth in 0..48 {
        let schema = json!({"const": left, "enum": [right]});
        let graph = read(&schema);
        assert!(!graph.stopped);
        assert_eq!(graph.literals.len(), depth + 4);
        assert_eq!(graph.bounds_of(&schema).kinds.possible, kind_of(&left));
        left = json!([left]);
        right = json!([right]);
    }
}

#[test]
fn scalar_choices_need_no_branch_nodes() {
    let constants: Vec<Value> = (0..1_000)
        .map(|at| json!({"const": format!("c{at}")}))
        .collect();
    for key in ["anyOf", "oneOf"] {
        for recursive in [false, true] {
            let mut schema = json!({"type": "object", "required": ["code"],
                                    "properties": {"code": {(key): constants}}});
            if recursive {
                schema["required"] = json!(["code", "next"]);
                schema["properties"]["next"] = json!({"$ref": "#"});
            }
            let mut graph = read(&schema);
            assert!(!graph.stopped, "{key}");
            assert_eq!(graph.nodes.len(), 2, "{key}");
            assert_eq!(graph.has_endless_schema(), recursive, "{key}");
        }
    }
    let strings: Vec<_> = (1..=100)
        .map(|min| json!({"type": "string", "minLength": min}))
        .collect();
    for counted in [
        json!({"type": "null"}),
        json!({"type": "object", "required": ["done"]}),
    ] {
        let schema = json!({"type": "array", "minItems": 1, "items": {"anyOf": strings},
                            "contains": counted, "minContains": 0, "maxContains": 0});
        let mut graph = read(&schema);
        assert!(!graph.stopped);
        assert_eq!(graph.nodes.len(), 2, "{counted}");
        assert!(!graph.has_endless_schema());
    }
}

#[test]
fn shared_enum_values_are_counted_once_even_when_their_reference_repeats() {
    let codes: Vec<_> = (0..256).collect();
    for keyword in ["anyOf", "oneOf", "allOf"] {
        let mut branches = vec![json!({"$ref": "#/$defs/Code"}); codes.len()];
        if keyword == "oneOf" {
            branches.push(json!({"type": "string"}));
        }
        for (required, endless) in [(json!(["code"]), false), (json!(["next", "code"]), true)] {
            let schema = json!({"type": "object", "required": required,
                "properties": {"code": {(keyword): branches}, "next": {"$ref": "#"}},
                "$defs": {"Code": {"enum": codes}}});
            let mut graph = read(&schema);
            assert!(!graph.stopped, "{keyword}");
            assert_eq!(graph.has_endless_schema(), endless, "{keyword}");
        }
    }
}

#[test]
fn one_of_compares_shared_and_inline_branches_once() {
    let names: Vec<_> = (0..512).map(|i| format!("key{i}")).collect();
    let exit = json!({"type": "object", "required": names, "description": "shared"});
    for copies in [1, 512] {
        let mut branches = vec![json!({"$ref": "#/$defs/Exit"}); copies];
        branches.extend([
            json!({"$ref": "#"}),
            json!({"type": "object", "required": names}),
        ]);
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": {"oneOf": branches}}, "$defs": {"Exit": exit}});
        let mut graph = read(&schema);
        assert!(!graph.stopped);
        assert!(graph.has_endless_schema());
    }
}

#[test]
fn each_trigger_in_a_property_dependency_cycle_expands_once() {
    let count = 4_000;
    let mut rules: Map<String, Value> = (1..count)
        .map(|i| (format!("key{i}"), json!([format!("key{}", i - 1)])))
        .collect();
    let start = format!("key{}", count - 1);
    for (end, endless) in [(json!([start]), false), (json!([start, "next"]), true)] {
        rules.insert("key0".to_owned(), end);
        let schema = json!({"type": "object", "required": [start], "dependentRequired": rules,
                            "properties": {"next": {"$ref": "#"}}});
        let mut graph = read(&schema);
        assert!(!graph.stopped);
        assert_eq!(graph.has_endless_schema(), endless);
    }
}

#[test]
fn a_branch_does_not_rescan_the_list_that_selected_it() {
    let mut branches: Vec<_> = (0..512)
        .map(|tag| json!({"required": ["next", "tag"], "properties": {"tag": {"const": tag}}}))
        .collect();
    let mut first = std::mem::replace(&mut branches[0], json!({"$ref": "#/$defs/First"}));
    for (required, endless) in [(json!(["next", "tag"]), true), (json!(["tag"]), false)] {
        first["required"] = required;
        for key in ["anyOf", "oneOf"] {
            let schema = json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                                (key): branches, "$defs": {"First": first}});
            let mut graph = read(&schema);
            assert!(!graph.stopped, "{key}");
            assert_eq!(graph.has_endless_schema(), endless, "{key}");
        }
    }
}

#[test]
fn an_all_of_merge_needs_no_more_than_its_branches_give() {
    let branch = json!({"required": ["x", "x"], "properties": {"x": {}}});
    for (names, branches) in [(2, 3), (25_000, 4_000)] {
        let schema = json!({"type": "object", "required": vec!["x"; names],
                            "allOf": vec![&branch; branches]});
        let graph = read(&schema);
        assert!(!graph.stopped);
        assert_eq!(graph.nodes[0].needs.len(), 1);
    }
}

#[test]
fn relative_references_share_the_cost_of_resolving_the_same_path() {
    let root = format!("https://example.org/{}/node.json", "a".repeat(8_192));
    for shared in [true, false] {
        let fields: Map<String, Value> = (0..512)
            .map(|i| {
                let name = format!("field{i}");
                let path = if shared { "node.json" } else { name.as_str() };
                let reference = json!({"$ref": path});
                (name, reference)
            })
            .collect();
        let schema = json!({"$id": root, "type": "object", "properties": fields,
                            "required": ["field0"]});
        let mut graph = read(&schema);
        assert_eq!(graph.stopped, !shared);
        assert_eq!(graph.has_endless_schema(), shared);
    }
}

#[test]
fn a_dependent_schema_costs_its_trigger_length_on_every_read() {
    let spent = |trigger: &str| {
        let branches: Vec<Value> = (0..20)
            .map(|at| json!({"required": [format!("k{at}")]}))
            .collect();
        let schema = json!({"type": "object", "anyOf": branches, "dependentSchemas": {
            (trigger): {"properties": {(trigger): {}, "other": {}}}}});
        let mut graph = SchemaGraph::new(Resources::new(&schema));
        graph.read(WORK_PER_REQUEST)
    };
    let long = "a".repeat(100 * BYTES_PER_STEP);
    assert!(spent(&long) >= spent("a") + 20 * 100);
}

/// A reference costs its bytes, so a walk read again pays for it again.
#[test]
fn a_reference_costs_its_length() {
    let spent = |name: &str| {
        let schema = json!({"type": "object", "required": ["next"],
                            "properties": {"next": {"$ref": format!("#/$defs/{name}")}},
                            "$defs": {(name): {"$ref": "#"}}});
        let mut graph = SchemaGraph::new(Resources::new(&schema));
        let used = graph.read(WORK_PER_REQUEST);
        assert!(graph.has_endless_schema());
        used
    };
    let long = "a".repeat(100 * BYTES_PER_STEP);
    assert!(spent(&long) >= spent("a") + 100);
}

#[test]
fn disjoint_match_counts_force_the_tail_before_expanding_choices() {
    for (size, endless) in [(2, true), (3, false)] {
        let schema = json!({"type": "array", "prefixItems": vec![json!({}); size],
            "items": {"$ref": "#"}, "contains": {"type": "array"},
            "allOf": [{"contains": {"type": "null"}}, {"contains": {"type": "string"}}]});
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{size}");
        assert_eq!(graph.has_endless_schema(), endless);
    }
    let clauses: Vec<_> = ["array", "null", "string", "boolean", "number", "object"]
        .into_iter()
        .map(|kind| json!({"contains": {"type": kind}, "minContains": 2}))
        .collect();
    for (size, endless) in [(11, true), (12, false)] {
        let schema = json!({"type": "array", "prefixItems": vec![json!({}); size],
            "items": {"$ref": "#"}, "allOf": clauses});
        let mut graph = read(&schema);
        assert_eq!(graph.nodes[0].needs.contains(&0), endless);
        assert_eq!(graph.has_endless_schema(), endless);
    }
    let repeated: Vec<_> = ["array", "object", "null", "string", "integer", "boolean"]
        .into_iter()
        .map(|kind| json!({"contains": {"type": kind}}))
        .chain([
            json!({"contains": {"const": false}}),
            json!({"contains": {"const": true}}),
        ])
        .cycle()
        .take(256)
        .collect();
    let schema = json!({"type": "array", "prefixItems": vec![json!({}); 6],
                        "items": {"$ref": "#"}, "allOf": repeated});
    let mut graph = read(&schema);
    assert!(graph.nodes[0].needs.contains(&0));
    assert!(graph.has_endless_schema());
}

#[test]
fn independent_matches_survive_a_wide_array_choice() {
    let clauses: Vec<_> = (0..64).map(|i| json!({"contains": {"const": i}})).collect();
    for recursive in [true, false] {
        let mut schema = json!({"type": "array", "allOf": clauses});
        if recursive {
            schema["contains"] = json!({"$ref": "#"});
        }
        let mut graph = read(&schema);
        assert!(!graph.stopped);
        assert_eq!(graph.has_endless_schema(), recursive);
    }
    for bound in [3, 50_001] {
        let schema = json!({"type": "array", "maxItems": bound,
            "contains": {"$ref": "#"}, "minContains": bound - 1,
            "allOf": [{"contains": {"type": "array"}, "minContains": bound - 1}]});
        assert!(read(&schema).has_endless_schema());
    }
}

#[test]
fn an_array_read_with_no_schema_object_is_unconstrained() {
    for schema in [
        json!({"type": "array", "contains": {"type": "array"}}),
        json!({"type": "array", "items": true, "contains": {"type": "array"}}),
        json!({"type": "array", "contains": {"type": ["object", "array"]}}),
        json!({"type": "object", "properties": {"next": {"$ref": "#"},
               "xs": {"type": "array", "contains": {"type": "array"}}}}),
    ] {
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{schema}");
        assert!(!graph.has_endless_schema(), "{schema}");
    }
}

#[test]
fn a_large_minimum_needs_only_one_node_for_interchangeable_children() {
    for schema in [
        json!({"type": "object", "minProperties": u64::MAX, "additionalProperties": {"$ref": "#"}}),
        json!({"type": "object", "minProperties": u64::MAX,
               "patternProperties": {"^x": {"$ref": "#"}}, "additionalProperties": false}),
        json!({"type": "array", "minContains": u64::MAX, "contains": {"$ref": "#"}}),
        json!({"type": "array", "minItems": u64::MAX, "items": {"$ref": "#"}}),
    ] {
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{schema}");
        assert_eq!(graph.nodes.len(), 1, "{schema}");
        assert!(graph.has_endless_schema(), "{schema}");
    }
}

#[test]
fn array_match_limits_do_not_expand_interchangeable_positions() {
    for (max, endless) in [(0, true), (1, true), (u64::MAX, false)] {
        let schema = json!({"type": "array", "minItems": u64::MAX,
            "items": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
            "contains": {"type": "null"}, "minContains": 0, "maxContains": max});
        let mut graph = read(&schema);
        assert!(!graph.stopped);
        assert_eq!(graph.has_endless_schema(), endless, "{max}");
    }
    for maximum in [100_000, 100_001, u64::MAX] {
        for (kind, endless) in [("array", true), ("null", false)] {
            let schema = json!({"type": "array", "maxItems": 100_000,
                "items": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                "contains": {"type": kind}, "minContains": 50_000, "maxContains": maximum,
                "allOf": [{"contains": {"type": "null"}, "minContains": 50_000}]});
            let mut graph = read(&schema);
            assert!(!graph.stopped, "{kind}, {maximum}");
            assert_eq!(graph.has_endless_schema(), endless, "{kind}, {maximum}");
        }
    }
}

#[test]
fn names_with_the_same_additional_properties_share_one_requirement() {
    let names: Vec<_> = (0..1_000).map(|index| format!("key{index}")).collect();
    let branch = json!({"additionalProperties": {"$ref": "#"}});
    let schema = json!({"type": "object", "required": names, "allOf": vec![branch; 1_000]});
    let mut graph = read(&schema);
    assert!(!graph.stopped);
    assert_eq!(graph.nodes[0].needs, [0]);
    assert!(graph.has_endless_schema());
}

#[test]
fn kind_intersection_and_shared_type_lists_fit_the_work_budget() {
    const MANY: usize = 20_000;
    let kinds: Vec<String> = (0..MANY).map(|at| format!("kind{at}")).collect();
    let to_root: Map<String, Value> = (0..MANY)
        .map(|at| (format!("p{at}"), json!({"$ref": "#"})))
        .collect();
    for (shape, schema, endless) in [
        (
            "two allOf branches that name the same many kinds",
            json!({"allOf": [{"type": kinds}, {"type": kinds}]}),
            false,
        ),
        (
            "references to a schema whose type is a long list",
            json!({"type": vec!["object"; MANY], "properties": to_root, "required": ["p0"]}),
            true,
        ),
    ] {
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{shape}");
        assert_eq!(graph.has_endless_schema(), endless, "{shape}");
    }
}

/// Each of 3,000 positions would have to read all 3,000 `items` schemas.
#[test]
fn a_walk_that_outgrows_its_parameters_stops_proving_only_its_cycles() {
    const MANY: usize = 3_000;
    let schema = json!({
        "type": "array", "minItems": MANY, "prefixItems": vec![json!({}); MANY],
        "allOf": vec![json!({"items": {}}); MANY]
    });
    let mut graph = read(&schema);
    assert!(graph.stopped);
    assert!(!graph.has_endless_schema());
    let mut prefix = vec![json!({}); MANY];
    prefix[0] = json!({"$ref": "#"});
    let cycle = json!({
        "type": "array", "minItems": 1, "prefixItems": prefix,
        "allOf": vec![json!({"items": {}}); MANY]
    });
    let mut graph = read(&cycle);
    assert!(graph.stopped);
    assert!(graph.has_endless_schema());
    let plain = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    assert!(!read(&plain).stopped);
    let verdicts = [&schema, &cycle, &plain].map(|tool| judge(tool, &mut WORK_PER_REQUEST.clone()));
    assert_eq!(
        verdicts,
        [Verdict::Finite, Verdict::Endless, Verdict::Finite]
    );
}

/// A finite schema that outgrows what its values buy is served: one whose
/// references close no cycle is not walked, and one with a cycle runs on the
/// request's work.
#[test]
fn a_finite_schema_outgrowing_what_its_values_buy_is_served() {
    let groups = vec![json!({"anyOf": [{}, {}]}); 12];
    let plain = json!({"type": "object", "allOf": groups});
    let referencing = json!({"type": "object", "allOf": groups,
                             "properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": {}}});
    let recursive = json!({"type": "object", "allOf": groups[..4],
                           "properties": {"a": {"$ref": "#"}}});
    for schema in [plain, referencing, recursive] {
        assert!(read(&schema).stopped, "{schema}");
        let verdict = judge(&schema, &mut WORK_PER_REQUEST.clone());
        assert_eq!(verdict, Verdict::Finite, "{schema}");
    }
}

#[test]
fn only_a_schema_object_of_the_root_resource_holds_a_reference() {
    let draft7 = "http://json-schema.org/draft-07/schema#";
    for (schema, holds) in [
        (
            json!({"examples": [{"$ref": "#"}], "const": {"$ref": "#"}}),
            false,
        ),
        (json!({"properties": {"$ref": {"type": "string"}}}), false),
        (
            json!({"$defs": {"A": {"$id": "urn:a", "$ref": "#"}}}),
            false,
        ),
        (json!({"anyOf": [{}, {"items": {"$ref": "#"}}]}), true),
        (
            json!({"$schema": draft7, "definitions": {"A": {"$ref": "#"}}}),
            true,
        ),
    ] {
        assert_eq!(holds_a_reference(&schema), holds, "{schema}");
    }
}

/// Lists with one possible branch each are needed together, not subset by subset.
#[test]
fn single_branch_lists_are_needed_by_one_child() {
    let forced = vec![json!({"anyOf": [{}, false]}); 20];
    for (schema, endless) in [
        (json!({"type": "object", "allOf": forced}), false),
        (
            json!({"type": "object", "minProperties": 1, "properties": {"next": {"$ref": "#"}},
                   "additionalProperties": false, "allOf": forced}),
            true,
        ),
    ] {
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{schema}");
        assert_eq!(graph.has_endless_schema(), endless, "{schema}");
    }
}

/// An annotation on a reference does not change its target's constraints.
#[test]
fn a_definition_many_properties_point_at_is_read_once() {
    const MANY: usize = 1_000;
    let big: Map<String, Value> = (0..50)
        .map(|at| (format!("field{at}"), json!({"type": "string"})))
        .collect();
    let to_big: Map<String, Value> = (0..MANY)
        .map(|at| {
            (
                format!("p{at}"),
                json!({"$ref": "#/$defs/Big", "description": "d"}),
            )
        })
        .collect();
    let schema = json!({"type": "object", "properties": to_big,
                        "$defs": {"Big": {"type": "object", "properties": big}}});
    let graph = read(&schema);
    assert!(!graph.stopped);
    assert!(graph.nodes.len() < 200, "{} nodes", graph.nodes.len());
}

/// Reading the shared definition once per branch would take 5,000² steps.
#[test]
fn a_definition_many_branches_point_at_is_read_once() {
    const MANY: usize = 5_000;
    let branch = json!({"properties": {"x": {"$ref": "#/$defs/Shared", "type": "object"}}});
    let schema = json!({"type": "object", "allOf": vec![branch; MANY],
                        "$defs": {"Shared": {"allOf": vec![json!({}); MANY]}}});
    assert!(!read(&schema).stopped);
}

/// Inert data buys a tool no more than the request's work.
#[test]
fn padding_buys_a_tool_no_more_than_the_requests_work() {
    let letters: Map<String, Value> = ('a'..='z').map(|c| (c.to_string(), json!({}))).collect();
    let padded = json!({"type": "object", "minProperties": 1, "patternProperties": letters,
                        "examples": vec![0; WORK_PER_REQUEST]});
    let mut graph = read(&padded);
    assert!(graph.stopped);
    assert!(!graph.has_endless_schema());
}

/// Work that spends the budget runs only after the requirements it could hide.
#[test]
fn a_cycle_outlasts_a_choice_that_spends_the_work() {
    let digits: Map<String, Value> = (0..10).map(|d| (d.to_string(), json!({}))).collect();
    let nullable = json!({"anyOf": [{"$ref": "#"}, {"type": "null"}]});
    let one_of_each_kind = json!([{}, [], "s", false, null, 1, 1.5, true]);
    let every_kind_set: Vec<_> = (1..256_usize)
        .map(|set| {
            let members = (0..8).filter(|bit| set & (1 << bit) != 0);
            json!({"enum": members.map(|bit| &one_of_each_kind[bit]).collect::<Vec<_>>()})
        })
        .collect();
    let constants: Vec<_> = (0..300)
        .map(|i| json!({"contains": {"const": i}}))
        .collect();
    let strings: Map<String, Value> = (0..2_000)
        .map(|i| (format!("s{i}"), json!({"type": "string"})))
        .collect();
    let mut served = Vec::new();
    for (shape, schema) in [
        (
            "a required array child behind the counts of many match clauses",
            json!({"type": "array", "minItems": 1,
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#"}},
                   "allOf": vec![json!({"items": {}, "contains": {"type": "array"}}); 32]}),
        ),
        (
            "a required sibling behind match clauses counted over every kind of prefix",
            json!({"type": "object", "required": ["arr", "chain"], "properties": {
                       "arr": {"type": "array", "prefixItems": every_kind_set,
                               "allOf": constants},
                       "chain": {"type": "object", "required": ["next"],
                                 "properties": {"next": {"$ref": "#/properties/chain"}}}}}),
        ),
        (
            "a size minimum only a recursive name meets, beside twelve choices",
            json!({"type": "object", "minProperties": 1,
                   "properties": {"next": {"$ref": "#"}}, "additionalProperties": false,
                   "allOf": vec![json!({"anyOf": [{}, {}]}); 12]}),
        ),
        (
            "a cycle only choices prove, beside a size minimum over many names and rules",
            json!({"type": "object", "required": ["big", "loop"], "properties": {
                       "big": {"type": "object", "minProperties": 1, "properties": strings,
                               "allOf": vec![json!({"additionalProperties": {"type": "string"}}); 100]},
                       "loop": {"type": "object",
                                "anyOf": [{"required": ["l"]}, {"required": ["r"]}],
                                "properties": {"l": {"$ref": "#/properties/loop"},
                                               "r": {"$ref": "#/properties/loop"}}}}}),
        ),
        (
            "branches that each require a recursive name beside names ten patterns multiply",
            json!({"type": "object", "oneOf": [true, {"const": {}}],
                   "additionalProperties": {"$ref": "#"}, "patternProperties": digits.clone(),
                   "anyOf": [{"required": ["next"]}, {"required": ["other"]}]}),
        ),
        (
            "names that ten patterns multiply",
            json!({"type": "object", "minProperties": 2, "required": ["next"], "properties": {
                       "next": {"type": "array", "minItems": 1, "items": {"$ref": "#"}}},
                   "patternProperties": digits}),
        ),
        (
            "a thousand positions that a bounded match would expand",
            json!({"type": "array", "items": nullable, "contains": {"type": "null"},
                   "minContains": 0, "maxContains": 1,
                   "allOf": [{"contains": {"type": ["array", "null"]}, "minContains": 1_000}]}),
        ),
    ] {
        let mut graph = read(&schema);
        assert!(graph.stopped, "the work suffices for {shape}");
        if !graph.has_endless_schema() {
            served.push(shape);
        }
    }
    assert!(served.is_empty(), "served: {served:?}");
}

/// Costly or forbidden work beside a mandatory cycle does not hide it.
#[test]
fn a_mandatory_cycle_is_found_beside_costly_work() {
    let twelve_choices = json!({"type": "object", "allOf": vec![json!({"anyOf": [{}, {}]}); 12]});
    let sorted_clauses = json!({"type": "array",
                                "allOf": vec![json!({"items": {}, "contains": {}}); 32]});
    let names: Map<String, Value> = (0..200).map(|i| (format!("p{i}"), json!({}))).collect();
    let partners: Map<String, Value> = (0..200)
        .map(|i| (format!("p{i}"), json!([format!("p{}", i ^ 1)])))
        .collect();
    let recursive_pairs: Map<String, Value> = (0..400)
        .map(|i| (format!("p{i}"), json!({"$ref": "#"})))
        .collect();
    let recursive_partners: Map<String, Value> = (0..400)
        .map(|i| (format!("p{i}"), json!([format!("p{}", i ^ 1)])))
        .collect();
    let mut served = Vec::new();
    for (shape, schema) in [
        (
            "a size minimum that recursive names meet, in pairs that require each other",
            json!({"type": "object", "minProperties": 398, "maxProperties": 399,
                   "properties": recursive_pairs, "dependentRequired": recursive_partners,
                   "additionalProperties": false}),
        ),
        (
            "a recursive prefix the only match, beside many sibling choices",
            json!({"type": "array", "prefixItems": [{"anyOf": [{"$ref": "#"}, {"type": "null"}]}],
                   "items": {"type": "null"}, "contains": {"type": "array"},
                   "allOf": vec![json!({"anyOf": [{}, {}]}); 32]}),
        ),
        (
            "a tail that must match the root, behind a prefix of costly match clauses",
            json!({"type": "array", "prefixItems": [sorted_clauses],
                   "contains": {"$ref": "#"}, "minContains": 2}),
        ),
        (
            "a sole recursive name beside a costly name the object forbids",
            json!({"type": "object", "minProperties": 1,
                   "properties": {"next": {"$ref": "#"}}, "additionalProperties": false,
                   "allOf": [{"properties": {"blocked": twelve_choices}}]}),
        ),
        (
            "an odd size that pairs of names reach only with a recursive extra name",
            json!({"type": "object", "minProperties": 169, "maxProperties": 169,
                   "properties": names, "dependentRequired": partners,
                   "additionalProperties": {"$ref": "#"}}),
        ),
    ] {
        if judge(&schema, &mut WORK_PER_REQUEST.clone()) != Verdict::Endless {
            served.push(shape);
        }
    }
    assert!(served.is_empty(), "served: {served:?}");
}

/// A position every placement holds declares its schema, however the
/// clauses that force it are written.
#[test]
fn a_position_every_placement_holds_declares_its_schema() {
    let link = json!({"type": "object", "properties": {"tail": {"$ref": "#/$defs/Link"}},
                      "required": ["tail"]});
    let one_null = |clause: Value| {
        json!({"type": "array", "minItems": 2, "maxItems": 2,
               "items": {"type": ["object", "null"],
                         "properties": {"link": {"$ref": "#/$defs/Link"}}},
               "contains": {"type": "null"}, "maxContains": 1,
               "allOf": [clause], "$defs": {"Link": link}})
    };
    let mut served = Vec::new();
    for (shape, schema) in [
        ("one clause", one_null(json!({}))),
        (
            "the clause twice",
            one_null(json!({"contains": {"type": "null"}, "maxContains": 1})),
        ),
        (
            "the clause written two ways",
            one_null(json!({"contains": {"const": null}, "maxContains": 1})),
        ),
        (
            "one schema at both positions",
            json!({"type": "array", "minItems": 2, "maxItems": 2,
                   "prefixItems": [{"$ref": "#/$defs/Item"}, {"$ref": "#/$defs/Item"}],
                   "contains": {"type": "null"}, "maxContains": 1,
                   "$defs": {"Link": link, "Item": {"type": ["object", "null"],
                             "properties": {"link": {"$ref": "#/$defs/Link"}}}}}),
        ),
    ] {
        if judge(&schema, &mut WORK_PER_REQUEST.clone()) != Verdict::Endless {
            served.push(shape);
        }
    }
    assert!(served.is_empty(), "served: {served:?}");
}

/// Before 2019-09 an identifier of a plain-name fragment is an anchor.
#[test]
fn a_plain_fragment_identifier_names_a_schema_before_2019() {
    for (dialect, key, endless) in [
        ("http://json-schema.org/draft-04/schema#", "id", true),
        ("http://json-schema.org/draft-07/schema#", "$id", true),
        ("https://json-schema.org/draft/2020-12/schema", "$id", false),
    ] {
        let node = json!({(key): "#Node", "type": "object", "required": ["next"],
                          "properties": {"next": {"$ref": "#Node"}}});
        let schema = json!({"$schema": dialect, "type": "object", "required": ["child"],
                            "properties": {"child": node}});
        let verdict = judge(&schema, &mut WORK_PER_REQUEST.clone());
        assert_eq!(verdict == Verdict::Endless, endless, "{dialect}");
    }
}

/// Comparing the two names would read a megabyte at every branch.
#[test]
fn long_required_names_under_many_branches_are_ordered_without_reading_them() {
    let long = |last: char| format!("{}{last}", "n".repeat(1 << 20));
    for (second, endless) in [(json!({}), false), (json!({"$ref": "#"}), true)] {
        let schema = json!({"type": "object", "required": [long('a'), long('b')],
                            "properties": {(long('b')): second},
                            "anyOf": vec![json!({}); 2_000]});
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{endless}");
        assert_eq!(graph.has_endless_schema(), endless);
    }
}

/// A literal ruled out of an object or array leaves the empty one no exit.
#[test]
fn a_ruled_out_empty_container_needs_one_entry() {
    for (kind, child, empty, other) in [
        (
            "object",
            "additionalProperties",
            json!({}),
            json!({"next": {}}),
        ),
        ("array", "items", json!([]), json!([[]])),
    ] {
        for (literal, endless) in [(empty, true), (other, false)] {
            let schema = json!({"type": kind, "oneOf": [true, {"const": literal}],
                                (child): {"$ref": "#"}});
            assert_eq!(read(&schema).has_endless_schema(), endless, "{schema}");
        }
    }
}

/// A missed size cap needs a larger container, and a missed property schema
/// needs that property, with a value that misses its schema.
#[test]
fn a_settled_miss_asks_more_of_a_container() {
    let lists = json!({"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Loop"}});
    let maps = json!({"type": "object", "required": ["x"],
                      "properties": {"x": {"$ref": "#/$defs/Loop"}}});
    let list_item = json!({"type": "array", "items": {"$ref": "#/$defs/Loop"}});
    let map_item = json!({"type": "object", "additionalProperties": {"$ref": "#/$defs/Loop"}});
    let full_map_item = json!({"type": "object", "maxProperties": 1, "required": ["x"],
                               "properties": {"x": {}, "y": {"$ref": "#/$defs/Loop"}},
                               "additionalProperties": {"$ref": "#/$defs/Loop"}});
    let boxed_item = json!({"type": "object", "properties": {"v": list_item}});
    let paired_map_item = json!({"type": "object", "maxProperties": 2, "required": ["x"],
                                 "properties": {"x": {}, "y": {"$ref": "#/$defs/Loop"}},
                                 "dependentRequired": {"y": ["z"]},
                                 "additionalProperties": {"$ref": "#/$defs/Loop"}});
    let chosen_item = json!({"type": "object", "properties": {"v": list_item},
                             "anyOf": [{"$ref": "#/contains"},
                                       {"properties": {"v": {"maxItems": 0}}}]});
    let forced_item = json!({"type": "array", "items": list_item,
                             "anyOf": [{"$ref": "#/contains"},
                                       {"contains": {"const": []},
                                        "minContains": 0, "maxContains": 0}]});
    let one_entry_item = json!({"type": "array", "prefixItems": [{}],
                                "items": {"$ref": "#/$defs/Loop"},
                                "contains": {}, "maxContains": 1});
    for (item, endless_loop, missed, endless) in [
        (&one_entry_item, &lists, json!({"const": []}), false),
        (
            &boxed_item,
            &lists,
            json!({"type": "object", "properties": {"v": {"maxItems": 1}}}),
            true,
        ),
        (
            &boxed_item,
            &lists,
            json!({"type": "object", "properties": {"v": {"minItems": 1}}}),
            false,
        ),
        (
            &boxed_item,
            &lists,
            json!({"properties": {"v": {"maxItems": 1}, "w": {"maxItems": 1}}}),
            false,
        ),
        (
            &list_item,
            &lists,
            json!({"type": "array", "maxItems": 0}),
            true,
        ),
        (&list_item, &lists, json!({"maxItems": 1}), true),
        (&list_item, &lists, json!({"const": []}), true),
        (&list_item, &lists, json!({"enum": [[], null]}), true),
        (&list_item, &lists, json!({"enum": [[0], null]}), false),
        (&map_item, &maps, json!({"const": {}}), true),
        (&forced_item, &lists, json!({"maxItems": 0}), true),
        (
            &list_item,
            &lists,
            json!({"$id": "urn:example:cap", "type": "object", "maxItems": 0}),
            false,
        ),
        (
            &full_map_item,
            &maps,
            json!({"type": "object", "maxProperties": 0}),
            false,
        ),
        (
            &list_item,
            &lists,
            json!({"type": "array", "minItems": 1}),
            false,
        ),
        (
            &map_item,
            &maps,
            json!({"type": "object", "maxProperties": 0}),
            true,
        ),
        (
            &map_item,
            &maps,
            json!({"type": "object", "minProperties": 1}),
            false,
        ),
        (
            &paired_map_item,
            &maps,
            json!({"properties": {"x": false}}),
            false,
        ),
        (
            &chosen_item,
            &lists,
            json!({"properties": {"v": false}}),
            false,
        ),
    ] {
        let schema = json!({"type": "array", "minItems": 1, "items": item,
                            "contains": missed, "minContains": 0, "maxContains": 0,
                            "$defs": {"Loop": endless_loop}});
        assert_eq!(read(&schema).has_endless_schema(), endless, "{schema}");
    }
}

/// A clause every position must match waits for every size cap, in any order.
#[test]
fn a_contains_clause_meets_every_size_cap_of_its_array() {
    let item = json!({"type": "object", "properties": {"v": {
        "type": "array", "items": {"$ref": "#/$defs/Loop"}}}});
    let one_item = json!({"contains": true, "maxContains": 1});
    let empty_v = json!({"contains": {"properties": {"v": {"maxItems": 0}}}});
    let lists = json!({"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Loop"}});
    for clauses in [[&one_item, &empty_v], [&empty_v, &one_item]] {
        let schema = json!({"type": "array", "minItems": 1, "items": item,
                            "contains": {"properties": {"v": false}},
                            "minContains": 0, "maxContains": 0, "allOf": clauses,
                            "$defs": {"Loop": lists}});
        assert!(!read(&schema).has_endless_schema(), "{schema}");
    }
}

/// A clause only as many positions can hold as it asks joins each of them.
#[test]
fn a_clause_holds_at_every_position_that_must_hold_it() {
    let lists = json!({"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Loop"}});
    let list_item = json!({"type": "array", "items": {"$ref": "#/$defs/Loop"}});
    let cases = [
        (
            "every position meets a clause, beside one clause to place",
            json!({"type": "array", "maxItems": 200, "contains": {"maxLength": 3},
                   "minContains": 200, "allOf": [{"contains": {"type": "string"}}]}),
            false,
        ),
        (
            "every position meets a size cap that leaves its items empty",
            json!({"type": "array", "maxItems": 2, "items": list_item,
                   "contains": {"maxItems": 0}, "minContains": 2,
                   "allOf": [{"contains": {"type": "array"}}], "$defs": {"Loop": lists}}),
            false,
        ),
        (
            "every position meets each of sixteen clauses",
            json!({"type": "array", "maxItems": 2, "contains": {"type": "array"},
                   "allOf": vec![json!({"contains": {"items": {"$ref": "#"}},
                                        "minContains": 2}); 16]}),
            false,
        ),
        (
            "every position must be an array, so the prefix declares its items",
            json!({"type": "array", "maxItems": 2,
                   "prefixItems": [{"items": {"$ref": "#/$defs/Loop"}}],
                   "contains": {"type": "array"}, "minContains": 2,
                   "allOf": [{"contains": {"maxItems": 1}}], "$defs": {"Loop": lists}}),
            true,
        ),
        (
            "the one prefix position that can hold an empty array",
            json!({"type": "array", "maxItems": 2,
                   "prefixItems": [list_item, {"type": "null"}],
                   "contains": {"type": "array", "maxItems": 0}, "$defs": {"Loop": lists}}),
            false,
        ),
        (
            "the one prefix array whose size allows an empty array",
            json!({"type": "array", "maxItems": 2,
                   "prefixItems": [list_item, {"type": "array", "minItems": 1}],
                   "contains": {"type": "array", "maxItems": 0}, "$defs": {"Loop": lists}}),
            false,
        ),
        (
            "the one prefix position that can hold a nonempty array",
            json!({"type": "array", "maxItems": 2,
                   "prefixItems": [list_item, {"type": "null"}],
                   "contains": {"type": "array", "minItems": 1}, "$defs": {"Loop": lists}}),
            true,
        ),
    ];
    for (case, schema, endless) in cases {
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{case}");
        assert_eq!(graph.has_endless_schema(), endless, "{case}");
    }
}

/// The cycle check reads every schema that applies, in any order, and no
/// definition a reference does not reach.
#[test]
fn a_reference_cycle_is_judged_alike_in_any_order_of_definitions() {
    let root = format!("https://example.org/{}/node.json", "a".repeat(8_192));
    let relative: Vec<_> = (0..2_049)
        .map(|i| json!({"$ref": format!("r{i}")}))
        .collect();
    for (applied, verdict) in [(false, Verdict::Finite), (true, Verdict::Unchecked)] {
        let verdicts = [true, false].map(|cycle_first| {
            let mut all_of = relative.clone();
            let at = if cycle_first { 0 } else { all_of.len() };
            all_of.insert(at, json!({"$ref": "#"}));
            let mut schema =
                json!({"$id": root, "type": "object", "$defs": {"U": {"allOf": all_of}}});
            if applied {
                schema["allOf"] = json!([{"$ref": "#/$defs/U"}]);
            }
            judge(&schema, &mut WORK_PER_REQUEST.clone())
        });
        assert_eq!(verdicts, [verdict; 2], "applied: {applied}");
    }
}

/// Siblings a dialect ignores beside `$ref` give the cycle check no edge.
#[test]
fn ignored_reference_siblings_add_no_work_to_the_cycle_check() {
    let root = format!("https://example.org/{}/node.json", "a".repeat(8_192));
    let mut ignored: Vec<_> = (0..2_049)
        .map(|i| json!({"$ref": format!("r{i}")}))
        .collect();
    ignored.push(json!({"$ref": "#"}));
    let schema = json!({"$schema": "http://json-schema.org/draft-07/schema#", "$id": root,
                        "type": "object",
                        "properties": {"next": {"$ref": "#", "allOf": ignored}}});
    assert_eq!(
        judge(&schema, &mut WORK_PER_REQUEST.clone()),
        Verdict::Finite
    );
}

/// A cycle is refused in any order of tools, also beside tools that spend the
/// request's work, and a tool the work cannot check is refused as unchecked.
#[test]
fn a_request_is_refused_alike_in_any_order_of_its_tools() {
    let heavy = json!({"type": "object", "allOf": vec![json!({}); 43_689]});
    let idle = json!({"type": "object", "examples": vec![json!({}); 4_096]});
    let fields: Map<String, Value> = (0..32).map(|i| (format!("p{i}"), json!({}))).collect();
    let alias = json!({"additionalProperties": {"$ref": "#/properties/p0"}});
    let optional = json!({"type": "object", "properties": fields, "allOf": vec![alias; 64]});
    let finished = json!({"type": "object", "allOf": vec![json!({}); 43_686]});
    let cycle = |padding| {
        json!({"type": "object", "required": ["next"], "properties": {"next": {"$ref": "#"}},
               "allOf": vec![json!({}); padding]})
    };
    let contains = json!({"type": "array", "contains": {"$ref": "#"}});
    let either = json!({"type": ["object", "array"], "required": ["next"], "minItems": 1,
                        "properties": {"next": {"$ref": "#"}}, "items": {"$ref": "#"},
                        "allOf": vec![json!({}); 20_000]});
    let idle_either =
        |examples| json!({"type": ["object", "array"], "examples": vec![json!({}); examples]});
    let small_either = json!({"type": ["object", "array"], "required": ["next"], "minItems": 1,
                              "properties": {"next": {"$ref": "#"}}, "items": {"$ref": "#"},
                              "allOf": vec![json!({}); 8_000]});
    let wide_either = json!({"type": ["object", "array"], "allOf": vec![json!({}); 6_000]});
    let names = |count: usize, examples| {
        let names: Vec<_> = (0..count).map(|i| format!("n{i}")).collect();
        json!({"type": "object", "required": names, "examples": vec![json!({}); examples]})
    };
    let idle_object = json!({"type": "object", "examples": vec![json!({}); 25_000]});
    let needs_wide_either = json!({"type": "object", "required": ["x"],
                                   "properties": {"x": wide_either},
                                   "allOf": vec![json!({}); 22_000]});
    let mut seven = vec![cycle(6_000); 6];
    seven.push(json!({"type": "object", "examples": vec![json!({}); 7_000]}));
    for (others, cycle) in [
        (seven, cycle(6_000)),
        (vec![heavy], cycle(0)),
        (vec![idle], cycle(22_000)),
        (vec![optional], cycle(42_500)),
        (vec![finished], contains),
        (vec![idle_either(19_000)], either.clone()),
        (vec![idle_either(21_000)], either),
        (vec![idle_either(30_000), needs_wide_either], small_either),
        (vec![names(10_000, 0)], cycle(22_000)),
        (vec![names(8_000, 16_000), idle_object], cycle(23_000)),
    ] {
        for at in 0..=others.len() {
            let mut tools: Vec<_> = others.iter().collect();
            tools.insert(at, &cycle);
            let tools: Vec<_> = tools
                .iter()
                .enumerate()
                .map(|(i, parameters)| {
                    json!({"type": "function", "function": {
                    "name": format!("tool{i}"), "strict": true, "parameters": parameters}})
                })
                .collect();
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "kimi-k3", "tools": tools,
                "messages": [{"role": "user", "content": "hi"}]}))
            .unwrap();
            assert!(
                validate_strict_tool_schemas(&request).is_err(),
                "served the cycle at tools[{at}]"
            );
        }
    }
}

/// A walk that runs out declares nothing, so a finite schema is refused unchecked.
#[test]
fn a_walk_that_runs_out_declares_nothing() {
    let item = json!({"type": "object", "minProperties": 1, "properties": {"x": {"$ref": "#/items"}},
                      "allOf": [{"additionalProperties": false}]});
    let finite = json!({"type": "array", "contains": {"type": "null"}, "minContains": 0,
                        "maxContains": 1, "items": item, "allOf": vec![json!({}); 43_685]});
    assert_eq!(
        judge(&finite, &mut WORK_PER_REQUEST.clone()),
        Verdict::Unchecked
    );
}

/// Each match clause alone bounds the tail before any clauses combine: its
/// hits, and the misses its maximum leaves, that the prefix cannot supply.
#[test]
fn each_match_clause_bounds_the_tail_before_clauses_combine() {
    let recursive_or =
        |kind: &str| json!({"type": ["array", kind], "minItems": 1, "items": {"$ref": "#"}});
    let constants: Vec<_> = (0..11)
        .map(|at| json!({"contains": {"const": at}}))
        .collect();
    let capped = |kind: &str, maximum: u64| json!({"contains": {"type": kind}, "minContains": 0, "maxContains": maximum});
    let cases = [
        (
            "a recursive match beside eleven constant matches",
            json!({"type": "array", "contains": {"$ref": "#"}, "maxContains": 1,
                   "allOf": constants.clone()}),
            true,
        ),
        (
            "eleven constant matches",
            json!({"type": "array", "allOf": constants}),
            false,
        ),
        (
            "booleans capped below the size",
            json!({"type": "array", "minItems": 6, "maxItems": 6,
                   "items": recursive_or("boolean"), "contains": {"type": "boolean"},
                   "minContains": 0, "maxContains": 5,
                   "allOf": [{"contains": {"const": true}}]}),
            true,
        ),
        (
            "booleans capped at the size",
            json!({"type": "array", "minItems": 6, "maxItems": 6,
                   "items": recursive_or("boolean"), "contains": {"type": "boolean"},
                   "minContains": 0, "maxContains": 6,
                   "allOf": [{"contains": {"const": true}}]}),
            false,
        ),
        (
            "nulls capped below the size, one of them in the prefix",
            json!({"type": "array", "minItems": 12, "prefixItems": [{"const": null}],
                   "items": recursive_or("null"),
                   "contains": {"type": "array"}, "minContains": 0, "maxContains": 9,
                   "allOf": [capped("null", 11)]}),
            true,
        ),
        (
            "nulls capped at the size, one of them in the prefix",
            json!({"type": "array", "minItems": 12, "prefixItems": [{"const": null}],
                   "items": recursive_or("null"),
                   "contains": {"type": "array"}, "minContains": 0, "maxContains": 9,
                   "allOf": [capped("null", 12)]}),
            false,
        ),
        (
            "a position that misses one clause, which another clause leaves empty",
            json!({"type": "array", "minItems": 2, "maxItems": 2,
                   "items": {"$ref": "#/$defs/NullOrList"},
                   "contains": {"type": "null"}, "maxContains": 1,
                   "allOf": [{"items": {"items": {"$ref": "#/$defs/FlagOrList"}},
                              "contains": {"type": "array", "maxItems": 0}}],
                   "$defs": {
                       "NullOrList": {"type": ["null", "array"],
                                      "items": {"$ref": "#/$defs/NullOrList"}},
                       "FlagOrList": {"type": ["boolean", "array"], "minItems": 1,
                                      "items": {"$ref": "#/$defs/FlagOrList"}}}}),
            false,
        ),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .filter(|(_, schema, endless)| read(schema).has_endless_schema() != *endless)
        .map(|(shape, ..)| *shape)
        .collect();
    assert!(wrong.is_empty(), "judged wrongly: {wrong:?}");
}

/// Each link of a `$ref` chain is followed once, however many schemas reach it.
#[test]
fn a_reference_chain_many_schemas_share_is_followed_once() {
    let chain = |at: usize| json!({"$ref": format!("#/$defs/Link{at}")});
    const LINKS: usize = 10_000;
    let mut links: Map<String, Value> = (0..LINKS - 1)
        .map(|at| (format!("Link{at}"), chain(at + 1)))
        .collect();
    links.insert(format!("Link{}", LINKS - 1), json!({"type": "object"}));
    let mut aliases = json!({"type": "object", "$defs": links, "allOf": (0..LINKS)
        .map(|at| json!({"properties": {"x": chain(at)}})).collect::<Vec<_>>()});
    let mut map = aliases.clone();
    map["minProperties"] = json!(2);
    map["additionalProperties"] = json!({"$ref": "#"});
    let mut graph = read(&aliases);
    assert!(!graph.stopped);
    assert!(!graph.has_endless_schema());
    let mut cycles = vec![map];
    aliases["properties"] = json!({"next": {"$ref": "#"}});
    for required in [["next", "x"], ["x", "next"]] {
        aliases["required"] = json!(required);
        cycles.push(aliases.clone());
    }
    let mut properties: Map<String, Value> = (0..200)
        .map(|i| {
            (
                format!("p{i}"),
                json!({"$ref": format!("#/properties/p{}", i + 1)}),
            )
        })
        .collect();
    properties.insert("p199".to_owned(), json!({}));
    for name in ["l", "r"] {
        properties.insert(name.to_owned(), json!({"$ref": "#"}));
    }
    let schema = json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                        "properties": properties,
                        "anyOf": [{"required": ["l"]}, {"required": ["r"]}]});
    let mut graph = read(&schema);
    assert!(!graph.stopped);
    assert!(graph.has_endless_schema());
    for cycle in &cycles {
        assert!(read(cycle).has_endless_schema());
    }
}

/// Running out refuses, so a finite schema's walk must neither start on data
/// nor read what a forced limit or an exclusion rules out.
#[test]
fn finite_schemas_are_served_on_the_work_they_need() {
    let lists = json!({
        "NullOrList": {"type": ["null", "array"], "items": {"$ref": "#/$defs/NullOrList"}},
        "FlagOrList": {"type": ["boolean", "array"], "minItems": 1,
                       "items": {"$ref": "#/$defs/FlagOrList"}}});
    let mut item_rules = vec![
        json!({"items": {"$ref": "#/$defs/NullOrList"}}),
        json!({"items": {"$ref": "#/$defs/FlagOrList"}}),
    ];
    item_rules.extend(vec![json!({"anyOf": [{"maxItems": 0}, false]}); 8]);
    let endless_list = json!({"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Loop"}});
    let choices = vec![json!({"anyOf": [{}, {}]}); 12];
    let twice_negated_roots = vec![json!({"not": {"not": {"$ref": "#"}}}); 512];
    let empty_or_three = vec![json!({"anyOf": [{"minProperties": 3}, {"maxProperties": 0}]}); 16];
    let held_literals: Vec<_> = std::iter::once(json!({"x": 0}))
        .chain((0..512).map(|number| json!(number)))
        .collect();
    let negated_caps: Vec<_> = (0..300)
        .map(|cap| json!({"not": {"maxProperties": cap}}))
        .collect();
    let alias_ring: Map<String, Value> = (0..256)
        .map(|at| {
            (
                format!("r{at}"),
                json!({"$ref": format!("#/$defs/r{}", (at + 1) % 256)}),
            )
        })
        .collect();
    let null_at_most_once =
        json!({"contains": {"type": "null"}, "minContains": 0, "maxContains": 1});
    let one_name_each: Vec<_> = (0..150)
        .map(|i| json!({"required": [format!("k{i}")]}))
        .collect();
    let literals: Vec<_> = std::iter::once(json!([]))
        .chain((0..512).map(|i| json!(i)))
        .collect();
    let mut pairs: Map<String, Value> = (0..600).map(|i| (format!("p{i}"), json!({}))).collect();
    let partners: Map<String, Value> = (0..600)
        .map(|i| (format!("p{i}"), json!([format!("p{}", i ^ 1)])))
        .collect();
    pairs.insert("next".to_owned(), json!({"$ref": "#"}));
    let mut ring: Map<String, Value> = (0..600).map(|i| (format!("r{i}"), json!({}))).collect();
    let ring_order: Map<String, Value> = (0..600)
        .map(|i| (format!("r{i}"), json!([format!("r{}", (i + 1) % 600)])))
        .collect();
    ring.insert("next".to_owned(), json!({"$ref": "#"}));
    let mut exact_pairs: Map<String, Value> =
        (0..602).map(|i| (format!("p{i}"), json!({}))).collect();
    exact_pairs.insert("p601".to_owned(), json!({"$ref": "#"}));
    let exact_partners: Map<String, Value> = (0..602)
        .map(|i| (format!("p{i}"), json!([format!("p{}", i ^ 1)])))
        .collect();
    let either: Vec<_> = (0..7)
        .map(|i| {
            json!({"anyOf": [{"required": [format!("a{i}")]},
                                  {"required": [format!("b{i}")]}]})
        })
        .collect();
    let mut names: Map<String, Value> = (0..7)
        .flat_map(|i| [format!("a{i}"), format!("b{i}")])
        .map(|name| (name, json!({"type": "string"})))
        .collect();
    names.insert("meta".to_owned(), json!({"$ref": "#/$defs/Meta"}));
    let spare_pairs: Map<String, Value> = (0..604).map(|i| (format!("p{i}"), json!({}))).collect();
    let spare_partners: Map<String, Value> = (0..604)
        .map(|i| (format!("p{i}"), json!([format!("p{}", i ^ 1)])))
        .collect();
    let cases = [
        (
            "an exact size that any 300 of 302 pairs of names fill",
            json!({"type": "object", "minProperties": 600, "maxProperties": 600,
                   "properties": spare_pairs, "dependentRequired": spare_partners,
                   "additionalProperties": {"$ref": "#"}}),
        ),
        (
            "one literal miss many positions share",
            json!({"type": "array", "minItems": 512,
                   "prefixItems": vec![json!({"type": "array"}); 512], "items": {"$ref": "#"},
                   "contains": {"enum": literals}, "minContains": 0, "maxContains": 0}),
        ),
        (
            "a size range that pairs of names fit, beside an optional recursive name",
            json!({"type": "object", "minProperties": 1, "maxProperties": 500,
                   "properties": pairs, "dependentRequired": partners,
                   "additionalProperties": false}),
        ),
        (
            "a ring of names longer than the size limit, beside an optional recursive name",
            json!({"type": "object", "maxProperties": 8, "properties": ring.clone(),
                   "dependentRequired": ring_order.clone()}),
        ),
        (
            "a ring of names one longer than the size limit",
            json!({"type": "object", "maxProperties": 599, "properties": ring,
                   "dependentRequired": ring_order}),
        ),
        (
            "an exact size that pairs of finite names fill without the recursive pair",
            json!({"type": "object", "minProperties": 600, "maxProperties": 600,
                   "properties": exact_pairs, "dependentRequired": exact_partners,
                   "additionalProperties": false}),
        ),
        (
            "seven choices of names beside a reference that closes no cycle",
            json!({"type": "object", "properties": names, "allOf": either,
                   "$defs": {"Meta": {"properties": {"note": {"type": "string"}}}}}),
        ),
        (
            "a reference only in example data",
            json!({"type": "object", "allOf": vec![json!({"anyOf": [{}, {}]}); 12],
                   "examples": [{"$ref": "#"}]}),
        ),
        (
            "one forced alias many times",
            json!({"type": "object", "$defs": {"A": {"properties": {"next": {"$ref": "#"}}}},
                   "allOf": vec![json!({"anyOf": [{"$ref": "#/$defs/A"}, false]}); 9_000]}),
        ),
        (
            "items a forced limit leaves out",
            json!({"type": "array", "allOf": item_rules, "$defs": lists}),
        ),
        (
            "a needed position an exclusion leaves empty",
            json!({"type": "array", "minItems": 2, "maxItems": 2,
                   "items": {"$ref": "#/$defs/NullOrList"},
                   "contains": {"type": "null"}, "maxContains": 1,
                   "allOf": [{"items": {"items": {"$ref": "#/$defs/FlagOrList"}},
                              "contains": {"type": "null"}, "maxContains": 1},
                             {"contains": {"type": "array", "minItems": 1},
                              "minContains": 0, "maxContains": 0}],
                   "$defs": lists}),
        ),
        (
            "a position a later clause leaves empty, below a clause every position meets",
            json!({"type": "array", "prefixItems": [{"type": "array"}, {"type": "null"}],
                   "contains": {"items": {"$ref": "#/$defs/Loop"}}, "minContains": 2,
                   "allOf": [{"contains": true, "maxContains": 2},
                             {"contains": {"type": "array", "maxItems": 0}}],
                   "$defs": {"Loop": endless_list}}),
        ),
        (
            "a clause every position meets by its kind alone",
            json!({"type": "array", "contains": {"type": "object", "allOf": choices},
                   "items": {"type": "object", "properties": {"next": {"$ref": "#"}}},
                   "allOf": [{"contains": true, "maxContains": 1}]}),
        ),
        (
            "an optional cycle beside a oneOf of many required names",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "oneOf": one_name_each}),
        ),
        (
            "a double negation whose properties no annotation evaluates",
            json!({"type": "object", "unevaluatedProperties": false,
                   "not": {"not": {"properties": {"next": {"$ref": "#/$defs/Loop"}}}},
                   "$defs": {"Loop": endless_list}}),
        ),
        (
            "a forced double negation whose properties no annotation evaluates",
            json!({"type": "object", "unevaluatedProperties": false,
                   "anyOf": [false, {"not": {"not": {"properties": {"next": {"$ref": "#/$defs/Loop"}}}}}],
                   "$defs": {"Loop": endless_list}}),
        ),
        (
            "a forced double negation of a reference no annotation evaluates",
            json!({"type": "object", "unevaluatedProperties": false,
                   "anyOf": [false, {"not": {"not": {"$ref": "#/$defs/Named"}}}],
                   "$defs": {"Loop": endless_list,
                             "Named": {"properties": {"next": {"$ref": "#/$defs/Loop"}}}}}),
        ),
        (
            "a double negation whose items no annotation evaluates",
            json!({"type": "array", "unevaluatedItems": false,
                   "not": {"not": {"prefixItems": [{"$ref": "#/$defs/Loop"}]}},
                   "$defs": {"Loop": endless_list}}),
        ),
        (
            "a size cap twice negated across an embedded resource",
            json!({"type": "array", "not": {"$id": "urn:example:cap", "not": {"maxItems": 0}},
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
        ),
        (
            "choices every value meets, twice negated beside an optional cycle",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "not": {"not": {"allOf": choices}}}),
        ),
        (
            "many positions that each twice negate the root",
            json!({"type": "array", "prefixItems": twice_negated_roots}),
        ),
        (
            "an optional cycle beside a oneOf of many negated size caps",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "oneOf": negated_caps}),
        ),
        (
            "choices whose one fitting branch the size its oneOf siblings leave forces",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "oneOf": [{"minProperties": 1}, {"minProperties": 2}, {"minProperties": 3},
                             {"allOf": empty_or_three}]}),
        ),
        (
            "choices a twice negated size cap of the value forces",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "not": {"not": {"maxProperties": 0}}, "allOf": empty_or_three}),
        ),
        (
            "choices the value's own size cap forces",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "maxProperties": 0, "allOf": empty_or_three}),
        ),
        (
            "many references to one enum a dependent schema holds",
            json!({"type": "object", "required": ["x"], "not": {"maxProperties": 0},
                   "properties": {"next": {"$ref": "#"}},
                   "dependentSchemas": {"x": {"allOf": vec![json!({"$ref": "#/$defs/Held"}); 512]}},
                   "$defs": {"Held": {"enum": held_literals}}}),
        ),
        (
            "many positions that miss a clause reached through a reference ring",
            json!({"type": "array", "prefixItems": vec![json!({"type": "object"}); 512],
                   "contains": {"$ref": "#/$defs/r0"}, "minContains": 0, "maxContains": 0,
                   "$defs": alias_ring}),
        ),
        (
            "many positions beside many bounded clauses of one kind",
            json!({"type": "array", "prefixItems": vec![json!({}); 512], "items": {"$ref": "#"},
                   "allOf": vec![null_at_most_once; 512]}),
        ),
    ];
    let refused: Vec<_> = cases
        .iter()
        .filter(|(_, schema)| judge(schema, &mut WORK_PER_REQUEST.clone()) != Verdict::Finite)
        .map(|(shape, _)| *shape)
        .collect();
    assert!(refused.is_empty(), "refused: {refused:?}");
}

/// A miss its kinds do not settle declares nothing optional below it, and a
/// miss that keeps a needed property full needs its items.
#[test]
fn a_miss_its_kinds_do_not_settle_declares_nothing_below_it() {
    let boxes = |rules: &[Value]| {
        json!({"type": "array", "minItems": 2, "maxItems": 2,
               "items": {"$ref": "#/$defs/Box"},
               "contains": {"type": "null"}, "maxContains": 1, "allOf": rules,
               "$defs": {
                   "NullOrList": {"type": ["null", "array"], "items": {"$ref": "#/$defs/NullOrList"}},
                   "FlagOrList": {"type": ["boolean", "array"], "minItems": 1,
                                  "items": {"$ref": "#/$defs/FlagOrList"}},
                   "Box": {"type": ["null", "object"], "required": ["v"],
                           "properties": {"v": {"type": "array",
                                                "items": {"$ref": "#/$defs/NullOrList"}}}}}})
    };
    let mut rules = vec![
        json!({"items": {"properties": {"v": {"items": {"$ref": "#/$defs/FlagOrList"}}}},
               "contains": {"type": "null"}, "maxContains": 1}),
    ];
    let reachable = judge(&boxes(&rules), &mut WORK_PER_REQUEST.clone());
    assert_eq!(reachable, Verdict::Endless);
    rules.push(
        json!({"contains": {"type": "object", "properties": {"v": {"minItems": 1}}},
               "minContains": 0, "maxContains": 0}),
    );
    let kept_empty = judge(&boxes(&rules), &mut WORK_PER_REQUEST.clone());
    assert_eq!(kept_empty, Verdict::Finite);
    rules[1] = json!({"contains": {"type": "object", "properties": {"v": {"maxItems": 1}}},
                      "minContains": 0, "maxContains": 0});
    let kept_full = judge(&boxes(&rules), &mut WORK_PER_REQUEST.clone());
    assert_eq!(kept_full, Verdict::Endless);
}

/// Only an `unevaluated*` keyword where a schema stands reads annotations,
/// in an embedded resource as in the root.
#[test]
fn annotations_are_read_only_from_a_schema_position() {
    let in_literal = json!({"$defs": {"Unused": {"$id": "urn:unused",
                                                 "const": {"unevaluatedItems": false}}}});
    assert!(!Resources::new(&in_literal).annotations_read);
    let in_schema = json!({"$defs": {"Used": {"$id": "urn:used",
                                              "items": {"unevaluatedItems": false}}}});
    assert!(Resources::new(&in_schema).annotations_read);
}

/// A rule the walk does not read may narrow a value the object must hold.
#[test]
fn an_unread_rule_on_a_held_value_declares_nothing_optional() {
    let list_item = json!({"type": "array", "items": {"$ref": "#/$defs/Loop"}});
    let lists = json!({"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Loop"}});
    let empty_x = json!({"properties": {"x": {"maxItems": 0}}});
    let held_x = |rules: Value| {
        let mut schema = json!({"type": "object", "additionalProperties": false,
                                "required": ["x"], "properties": {"x": list_item, "y": {}},
                                "$defs": {"Loop": lists}});
        if let (Some(schema), Value::Object(rules)) = (schema.as_object_mut(), rules) {
            schema.extend(rules);
        }
        schema
    };
    for (rules, endless) in [
        (json!({}), true),
        (
            json!({"patternProperties": {"^x+$": {"maxItems": 0}}}),
            false,
        ),
        (
            json!({"patternProperties": {"^x+$": {"minItems": 1}}}),
            true,
        ),
        (
            json!({"dependentSchemas": {"x": {"patternProperties": {"^x+$": {"maxItems": 0}}}}}),
            false,
        ),
        (
            json!({"minProperties": 2, "dependentSchemas": {"y": empty_x}}),
            false,
        ),
        (
            json!({"minProperties": 2, "dependentSchemas": {"y": {"properties": {"x": {"minItems": 1}}}}}),
            true,
        ),
        (
            json!({"minProperties": 2, "dependentSchemas": {"x": {"dependentSchemas": {"y": empty_x}}}}),
            false,
        ),
        (
            json!({"minProperties": 1, "dependentSchemas": {"y": empty_x}}),
            true,
        ),
        (
            json!({"allOf": [{"patternProperties": {"^z+$": true},
                              "additionalProperties": {"maxItems": 0}}]}),
            false,
        ),
        (
            json!({"propertyNames": {"type": "string"},
                   "patternProperties": {"^x+$": {"minItems": 1}}}),
            true,
        ),
        (
            json!({"allOf": [{"patternProperties": {"^x$": true, "^x+$": {"minItems": 1}},
                              "additionalProperties": {"maxItems": 0}}]}),
            true,
        ),
        (
            json!({"required": ["x", "z"], "additionalProperties": {"maxItems": 0},
                   "patternProperties": {"^x+$": {"minItems": 1}}}),
            true,
        ),
        (
            json!({"required": ["x", "z"], "additionalProperties": {"maxItems": 0},
                   "patternProperties": {"^x+$": {"minItems": 1}},
                   "allOf": [{"properties": {"z": true}}]}),
            true,
        ),
        (
            json!({"required": ["x", "z"], "additionalProperties": {"maxItems": 0},
                   "patternProperties": {"^x+$": {"minItems": 1}},
                   "allOf": [{"properties": {"z": {"type": "string"}}}]}),
            true,
        ),
        (
            json!({"required": ["x", "z"], "patternProperties": {"^x+$": {"minItems": 1}}}),
            false,
        ),
        (
            json!({"anyOf": [{"patternProperties": {"^x+$": {"maxItems": 0}}},
                             {"patternProperties": {"^x+$": {"items": false}}}]}),
            false,
        ),
    ] {
        let schema = held_x(rules);
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{schema}");
        assert_eq!(graph.has_endless_schema(), endless, "{schema}");
    }
    let ruled_out_boxes = [
        json!({"propertyNames": false}),
        json!({"required": ["x", "z"], "patternProperties": {"^x+$": true},
               "additionalProperties": {"type": "integer"},
               "allOf": [{"properties": {"z": {"type": "string"}}}]}),
    ];
    for rules in ruled_out_boxes {
        let mut held = held_x(rules);
        let defs = held
            .as_object_mut()
            .and_then(|schema| schema.remove("$defs"));
        let boxed = json!({"type": "object", "properties": {"box": held}, "$defs": defs});
        let mut graph = read(&boxed);
        assert!(!graph.stopped, "{boxed}");
        assert!(!graph.has_endless_schema(), "{boxed}");
    }
}

/// A negation keeps a declaration unsettled only where it may drop what an
/// `unevaluated*` keyword reads, and a conditional the walk does not read
/// settles none.
#[test]
fn only_what_the_walk_cannot_read_unsettles_a_declaration() {
    let link = json!({"type": "object", "properties": {"tail": {"$ref": "#/$defs/Link"}},
                      "required": ["tail"]});
    let head = |rules: Value| {
        let mut schema = json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                                "$defs": {"Link": link}});
        if let (Some(schema), Value::Object(rules)) = (schema.as_object_mut(), rules) {
            schema.extend(rules);
        }
        schema
    };
    let lists = json!({"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Loop"}});
    let twice_negated_loop =
        json!({"not": {"not": {"properties": {"next": {"$ref": "#/$defs/Loop"}}}}});
    let node = json!({"type": "object", "unevaluatedProperties": false,
                      "anyOf": [false, twice_negated_loop]});
    let rows = [
        (
            "a twice negated true beside an unevaluated reader",
            head(json!({"minProperties": 1, "unevaluatedProperties": false,
                        "allOf": [{"not": {"not": true}}]})),
            Verdict::Endless,
        ),
        (
            "a twice negated true beside a conjunct that forbids every name",
            head(json!({"allOf": [{"not": {"not": true}}, {"unevaluatedProperties": false}]})),
            Verdict::Finite,
        ),
        (
            "a conjunct forbidding the names it does not evaluate",
            head(json!({"allOf": [{"unevaluatedProperties": false}]})),
            Verdict::Finite,
        ),
        (
            "an unevaluated reader beside the declaration",
            head(json!({"unevaluatedProperties": false})),
            Verdict::Endless,
        ),
        (
            "an unevaluated reader whose own branch may evaluate the name",
            head(json!({"allOf": [{"unevaluatedProperties": false,
                                   "anyOf": [{"properties": {"head": true}}]}]})),
            Verdict::Endless,
        ),
        (
            "an unevaluated reader in a draft that does not define it",
            head(json!({"$schema": "http://json-schema.org/draft-07/schema#",
                        "allOf": [{"unevaluatedProperties": false}]})),
            Verdict::Endless,
        ),
        (
            "a conditional that always holds and requires the endless name",
            head(json!({"if": true, "then": {"required": ["head"]}})),
            Verdict::Endless,
        ),
        (
            "a conditional that never holds and requires the endless name",
            head(json!({"if": false, "else": {"required": ["head"]}})),
            Verdict::Endless,
        ),
        (
            "a conditional in a draft that does not define it",
            json!({"$schema": "http://json-schema.org/draft-06/schema#", "type": "array",
                   "minItems": 1, "items": {"$ref": "#"}, "if": true, "then": {"maxItems": 0}}),
            Verdict::Endless,
        ),
        (
            "a constant conditional whose branch holds a choice",
            head(json!({"if": true, "then": {"anyOf": [false, {"maxProperties": 0}]}})),
            Verdict::Finite,
        ),
        (
            "a conjunct whose constant conditional evaluates no name",
            head(json!({"allOf": [{"if": true, "then": {"type": "object"},
                                   "unevaluatedProperties": false}]})),
            Verdict::Finite,
        ),
        (
            "a branch whose unevaluated reader asks nothing",
            head(json!({"anyOf": [{}, {"unevaluatedProperties": {}}]})),
            Verdict::Endless,
        ),
        (
            "a twice negated assertion that applies no subschema, beside a title",
            head(json!({"minProperties": 1, "unevaluatedProperties": false,
                        "allOf": [{"not": {"title": "t", "not": {"minLength": 0}}}]})),
            Verdict::Endless,
        ),
        (
            "a required self-reference negated twice beside a title",
            json!({"type": "object", "required": ["x"],
                   "properties": {"x": {"not": {"title": "t", "not": {"$ref": "#"}}},
                                  "y": {"$ref": "#/aux"}},
                   "aux": {"unevaluatedItems": false}}),
            Verdict::Endless,
        ),
        (
            "a conditional that caps the object",
            head(json!({"if": true, "then": {"maxProperties": 0}})),
            Verdict::Finite,
        ),
        (
            "the same conditional twice negated",
            head(json!({"allOf": [{"not": {"not": {"if": true, "then": {"maxProperties": 0}}}}]})),
            Verdict::Finite,
        ),
        (
            "a second name only an endless property gives, beside an empty fallback",
            json!({"type": "object", "required": ["a"], "minProperties": 2,
                   "propertyNames": {"enum": ["a", "next"]}, "properties": {"next": {"$ref": "#"}},
                   "dependentSchemas": {"a": {"additionalProperties": {}}}}),
            Verdict::Endless,
        ),
        (
            "a size cap twice negated in a draft-04 embedded resource",
            json!({"$schema": "http://json-schema.org/draft-04/schema#", "type": "array",
                   "not": {"not": {"id": "urn:example:cap", "maxItems": 0}},
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            Verdict::Finite,
        ),
        (
            "a required name twice negated under a draft-04 fragment identifier",
            json!({"$schema": "http://json-schema.org/draft-04/schema#", "type": "object",
                   "properties": {"next": {"$ref": "#"}},
                   "not": {"not": {"id": "#must", "required": ["next"]}}}),
            Verdict::Endless,
        ),
        (
            "two equal branches beside a draft-06 conditional it ignores",
            json!({"$schema": "http://json-schema.org/draft-06/schema#", "required": ["next"],
                   "properties": {"next": {"$ref": "#"}},
                   "oneOf": [{"type": "object"},
                             {"type": "string", "minLength": 1, "if": {}},
                             {"type": "string", "minLength": 1, "if": {"title": "t"}}]}),
            Verdict::Endless,
        ),
        (
            "an optional object requiring a name its literal propertyNames leaves out",
            json!({"type": "object", "properties": {"box": {
                "type": "object", "required": ["a"], "minProperties": 2,
                "propertyNames": {"const": "next"},
                "properties": {"next": {"$ref": "#/properties/box"}}}}}),
            Verdict::Finite,
        ),
        (
            "an unevaluated reader a pointer outside the definitions reaches",
            json!({"type": "object", "properties": {"n": {"$ref": "#/components/schemas/Node"}},
                   "components": {"schemas": {"Node": node}}, "$defs": {"Loop": lists}}),
            Verdict::Finite,
        ),
    ];
    let wrong: Vec<_> = rows
        .iter()
        .filter(|(_, schema, verdict)| judge(schema, &mut WORK_PER_REQUEST.clone()) != *verdict)
        .map(|(shape, _, _)| *shape)
        .collect();
    assert!(wrong.is_empty(), "wrong: {wrong:?}");
}

/// Each required name reads each unread pattern once.
#[test]
fn a_required_name_reads_each_unread_pattern_once() {
    let names: Vec<String> = (0..512).map(|index| format!("p{index}")).collect();
    let patterns: Keywords = (0..256)
        .map(|index| (format!("^q{index}+$"), json!({"$ref": "#"})))
        .collect();
    let schema = json!({"type": "object", "required": names, "patternProperties": patterns});
    assert_eq!(
        judge(&schema, &mut WORK_PER_REQUEST.clone()),
        Verdict::Finite
    );
}

/// Each finite alone, two such tools outgrow the request's work together.
#[test]
fn the_strict_tools_of_a_request_share_its_work() {
    let open = json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                      "allOf": vec![json!({}); 22_000]});
    let mut left = WORK_PER_REQUEST;
    assert_eq!(judge(&open, &mut left), Verdict::Finite);
    assert!(2 * (WORK_PER_REQUEST - left) > WORK_PER_REQUEST);
    assert_eq!(judge(&open, &mut left), Verdict::Unchecked);
    let tool = json!({"type": "function",
                      "function": {"name": "open", "strict": true, "parameters": open}});
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3", "tools": [tool, tool],
        "messages": [{"role": "user", "content": "hi"}]}))
    .unwrap();
    let error = validate_strict_tool_schemas(&request).unwrap_err();
    let message = error.message.unwrap_or_default();
    assert!(
        message.contains("(tools[1].function.parameters)"),
        "{message}"
    );
}

/// A value that takes a `oneOf` branch misses its siblings, an array ends
/// before a position no value holds, and a name a fitting closure holds fits.
#[test]
fn exits_positions_and_optional_names_are_judged_by_what_a_value_can_hold() {
    let link = json!({"type": "object", "properties": {"tail": {"$ref": "#/$defs/Link"}},
                      "required": ["tail"]});
    for (schema, endless) in [
        (
            json!({"type": "object", "oneOf": [true, {"maxProperties": 0}],
                   "additionalProperties": {"$ref": "#"}}),
            true,
        ),
        (
            json!({"not": {"not": {"type": "object"}}, "required": ["next"],
                   "properties": {"next": {"$ref": "#"}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                   "properties": {"next": {}},
                   "dependentSchemas": {"next": {"properties": {"next": {"$ref": "#"}}}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                   "properties": {"next": {}},
                   "dependentSchemas": {"next": {"additionalProperties": {"$ref": "#"}}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                   "properties": {"next": {}},
                   "dependentSchemas": {"next": {"patternProperties": {"^next$": {"$ref": "#"}}}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                   "properties": {"next": {}},
                   "dependentSchemas": {"next": {"properties": {"next": {}},
                                                 "additionalProperties": {"$ref": "#"}}}}),
            false,
        ),
        (
            json!({"type": "object", "minProperties": 2, "maxProperties": 2,
                   "additionalProperties": false,
                   "properties": {"a": {}, "b": {}, "x": {"$ref": "#/$defs/Link"},
                                  "y": {"type": "object", "required": ["z"],
                                        "properties": {"z": false}}},
                   "dependentRequired": {"a": ["b"], "b": ["a"]}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "oneOf": [true, {"maxProperties": 0}, {"maxProperties": 0}],
                   "additionalProperties": {"$ref": "#"}}),
            true,
        ),
        (
            json!({"type": "object", "oneOf": [true, {"minProperties": 0, "maxProperties": 0}],
                   "additionalProperties": {"$ref": "#"}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["xs"],
                   "properties": {"xs": {"type": "array", "items": {"$ref": "#"}}},
                   "allOf": [{"properties": {"xs": {"oneOf": [{"$ref": "#/properties/xs"},
                                                              {"maxItems": 0}]}}}]}),
            true,
        ),
        (
            json!({"type": "object", "oneOf": [true, {"allOf": [{"allOf": [{"maxProperties": 0}]}]}],
                   "additionalProperties": {"$ref": "#"}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [{"$ref": "#"}, {"required": ["a", "b"]},
                                                     {"required": ["b", "a"]}]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [{"$ref": "#"},
                                                     {"$ref": "#/$defs/X", "required": ["tag"]},
                                                     {"$ref": "#/$defs/X"}, {"$ref": "#/$defs/X"}]}},
                   "$defs": {"X": {"required": ["a", "b"]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [{"$ref": "#/$defs/X"}, {"$ref": "#/$defs/X"},
                                                     {"$ref": "#"},
                                                     {"$ref": "#/$defs/X", "required": ["tag"]}]}},
                   "$defs": {"X": {"required": ["a", "b"]}}}),
            true,
        ),
        (
            json!({"type": "object", "additionalProperties": {"$ref": "#"},
                   "oneOf": [true, {"properties": {}, "additionalProperties": false}]}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [
                       {"$ref": "#"},
                       {"allOf": [{"type": "string"}, {"minLength": 1}]},
                       {"allOf": [{"minLength": 1}, {"type": "string"}, {"minLength": 1}]}]}}}),
            true,
        ),
        (
            json!({"type": "array", "prefixItems": [false],
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            false,
        ),
        (
            json!({"type": "array",
                   "prefixItems": [{"type": "array", "minItems": 1, "items": false}],
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            false,
        ),
        (
            json!({"type": "object", "additionalProperties": {"$ref": "#"},
                   "oneOf": [true, {"additionalProperties": false}]}),
            true,
        ),
        (
            json!({"type": "array", "items": {"$ref": "#"}, "oneOf": [true, {"items": false}]}),
            true,
        ),
        (
            json!({"type": "object", "required": ["n"],
                   "properties": {"n": {"oneOf": [
                       {"$ref": "#"},
                       {"oneOf": [{"type": "null"}, {"type": "string", "minLength": 1}]},
                       {"oneOf": [{"type": "string", "minLength": 1}, {"type": "null"}]}]}}}),
            true,
        ),
        (
            json!({"type": "object", "maxProperties": 4,
                   "properties": {"a": {}, "b": {}, "c": {}, "d": {"$ref": "#/$defs/Link"},
                                  "e": {}},
                   "dependentRequired": {"a": ["b"], "b": ["c"], "c": ["d"], "d": ["e"]},
                   "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}, "y": {}},
                   "dependentRequired": {"x": ["y"]}, "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}, "y": {}},
                   "dependentRequired": {"x": ["y"], "y": ["x"]}, "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "maxProperties": 3,
                   "properties": {"x": {"$ref": "#/$defs/Link"}, "y": {}, "z": {}},
                   "dependentRequired": {"x": ["y"], "y": ["z"], "z": ["x"]},
                   "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}, "y": false},
                   "dependentRequired": {"x": ["y"]}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "maxProperties": 1,
                   "properties": {"x": {"$ref": "#/$defs/Link"}, "y": {}},
                   "dependentRequired": {"x": ["y"]}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "maxProperties": 1,
                   "properties": {"a": {}, "b": {}, "x": {"$ref": "#/$defs/Link"}},
                   "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}},
                   "dependentRequired": {"x": ["y"]}, "additionalProperties": false,
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "string"}, {"type": "string"}],
                   "contains": {"type": "string"}, "maxContains": 1,
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            false,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "string"}],
                   "contains": {"type": "string"}, "maxContains": 1,
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            true,
        ),
        (
            json!({"type": "array",
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}},
                   "anyOf": [{"maxItems": 0}, {"items": false}]}),
            false,
        ),
        (
            json!({"type": "object", "minProperties": 1, "maxProperties": 2,
                   "additionalProperties": false,
                   "properties": {"a": {}, "b": {"type": "object", "required": ["tail"],
                                  "properties": {"tail": {"$ref": "#/properties/b"}}}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 2, "maxProperties": 2,
                   "additionalProperties": false,
                   "properties": {"a": {}, "c": {}, "b": {"type": "object", "required": ["tail"],
                                  "properties": {"tail": {"$ref": "#/properties/b"}}}}}),
            true,
        ),
        (
            json!({"type": "object", "additionalProperties": false,
                   "properties": {"a": {}, "c": {}, "b": {"type": "object", "required": ["tail"],
                                  "properties": {"tail": {"$ref": "#/properties/b"}}}},
                   "anyOf": [{}, {"anyOf": [{}, {"minProperties": 2, "maxProperties": 2}]}]}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 2, "maxProperties": 2,
                   "additionalProperties": false, "dependentSchemas": {"b": {"maxProperties": 1}},
                   "properties": {"a": {}, "c": {}, "b": {"type": "object", "required": ["tail"],
                                  "properties": {"tail": {"$ref": "#/properties/b"}}}}}),
            false,
        ),
        (
            json!({"type": "object", "$defs": {"Link": link},
                   "dependentSchemas": {"head": {"propertyNames": false,
                                                 "properties": {"head": {"$ref": "#/$defs/Link"}}}}}),
            false,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}},
                   "dependentRequired": {"x": ["y"]}, "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}},
                   "oneOf": [true, {"required": ["x"]}], "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Link"}},
                   "not": {"required": ["x"]}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "maxProperties": 1,
                   "properties": {"x": {"$ref": "#/$defs/Link"}},
                   "anyOf": [{"anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
                             {"anyOf": [{"required": ["c"]}, {"required": ["d"]}]}],
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["next"], "properties": {"next": {
                       "anyOf": [{"$ref": "#"}, {"type": "null"}], "not": {"type": "null"}}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["a"], "dependentRequired": {"a": ["tag"]},
                   "dependentSchemas": {"tag": {"required": ["next"]}},
                   "properties": {"next": {"$ref": "#"}}}),
            true,
        ),
        (
            json!({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                   "required": ["tag"], "dependencies": {"tag": {"required": ["next"]}},
                   "properties": {"next": {"$ref": "#"}}}),
            true,
        ),
        (
            json!({"type": "object", "dependentSchemas": {"tag": {"required": ["next"]}},
                   "properties": {"next": {"$ref": "#"}}}),
            false,
        ),
        (
            json!({"type": "object", "maxProperties": 1, "required": ["a"],
                   "properties": {"a": {}, "x": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "maxProperties": 2, "required": ["a"],
                   "properties": {"a": {}, "x": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["xs"],
                   "properties": {"xs": {"type": "array", "items": {"$ref": "#/$defs/Link"}}},
                   "anyOf": [{"properties": {"xs": {"maxItems": 0}}},
                             {"properties": {"xs": {"items": false}}}],
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["xs"],
                   "properties": {"xs": {"type": "array", "items": {"$ref": "#/$defs/Link"}}},
                   "anyOf": [{"anyOf": [{"properties": {"xs": {"maxItems": 0}}},
                                        {"properties": {"xs": {"items": false}}}]},
                             {"anyOf": [{"properties": {"xs": {"maxItems": 0}}},
                                        {"properties": {"xs": {"items": false}}}]}],
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "array", "oneOf": [true, {"minItems": 1}],
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["next"],
            "properties": {"next": {"oneOf": [
                {"$ref": "#"},
                {"type": "string", "minLength": 1},
                {"type": ["string"], "minLength": 1},
            ]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [{"$ref": "#"},
                                                     {"type": "string", "minLength": 1},
                                                     {"allOf": [{"type": "string", "minLength": 1}]}]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [{"$ref": "#"},
                                                     {"type": "string", "minLength": 1},
                                                     {"anyOf": [{"type": "string", "minLength": 1}]}]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"oneOf": [{"$ref": "#"},
                                                     {"type": "string", "minLength": 1},
                                                     {"oneOf": [{"type": "string", "minLength": 1}]}]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"anyOf": [{"$ref": "#"},
                                                     {"type": "string", "minLength": 1}],
                                           "not": {"type": "string", "minLength": 1}}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"anyOf": [{"$ref": "#"},
                                                     {"type": "string", "minLength": 1}],
                                           "allOf": [{"not": {"type": "string", "minLength": 1}}]}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"anyOf": [{"$ref": "#"},
                                                     {"type": "string", "minLength": 1}],
                                           "not": {"type": "string", "maxLength": 0}}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["a"],
                   "properties": {"a": {}, "x": {"$ref": "#/$defs/Link"}},
                   "oneOf": [true, {"required": ["a", "x"]}], "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "array", "minItems": 1,
                   "items": {"type": "array", "items": {"$ref": "#"}},
                   "contains": {"enum": [[], [1]]}, "minContains": 0, "maxContains": 0}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "anyOf": [{}, {}], "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "not": {"minProperties": 2},
                   "anyOf": [{}, {"anyOf": [{}, {"minProperties": 3}]}], "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                   "properties": {"xs": {"type": "array", "items": {"$ref": "#/$defs/Link"}}},
                   "anyOf": [{"properties": {"xs": {"maxItems": 0}}},
                             {"properties": {"xs": {"items": false}}}],
                   "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "patternProperties": {"^x+$": false},
                   "properties": {"x": {"type": "array", "minItems": 1,
                                        "items": {"$ref": "#/properties/x"}}}}),
            false,
        ),
        (
            json!({"type": "object", "patternProperties": {"^x+$": false},
                   "properties": {"a": {}}, "dependentRequired": {"a": ["x"]},
                   "$defs": {"X": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/X"}}},
                   "allOf": [{"properties": {"x": {"$ref": "#/$defs/X"}}}]}),
            false,
        ),
        (
            json!({"type": "array", "required": ["x"],
                   "dependentSchemas": {"x": {"minItems": 1, "items": {"$ref": "#"}}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["tag"],
                   "properties": {"tag": {}, "next": {"$ref": "#"}},
                   "dependentSchemas": {"tag": {"anyOf": [{"required": ["next"]}, false]}}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "dependentSchemas": {"head": false}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"anyOf": [{"$ref": "#"}, {"const": "end"}],
                                           "not": {"const": "end"}}}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"anyOf": [{"$ref": "#"}, {"const": {"a": "end"}}],
                                           "not": {"properties": {"a": {"not": {"const": "end"}}}}}}}),
            false,
        ),
        (
            json!({"type": "array", "contains": {"type": "array"}, "items": {"$ref": "#"},
                   "prefixItems": [{"not": {"anyOf": [{"type": "array"}, {"const": 0}]}}]}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": false,
                   "properties": {"next": {}}, "dependentSchemas": {"next": {"$ref": "#/$defs/Next"}},
                   "$defs": {"Next": {"properties": {"next": {"$ref": "#"}}}}}),
            true,
        ),
        (
            json!({"type": "object", "propertyNames": false,
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "object", "minProperties": 1, "propertyNames": {"const": "head"},
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 1, "propertyNames": {"enum": ["head", "tail"]},
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link}}),
            false,
        ),
        (
            json!({"type": "array", "not": {"not": {"minItems": 1}},
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            true,
        ),
        (
            json!({"type": "array", "minItems": 1,
                   "prefixItems": [{"not": {"not": {"$ref": "#"}}}]}),
            true,
        ),
        (
            json!({"type": "array", "minItems": 1, "unevaluatedItems": false,
                   "prefixItems": [{"not": {"not": {"$ref": "#"}}}]}),
            true,
        ),
        (
            json!({"type": "array", "not": {"not": {"maxItems": 0}},
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            false,
        ),
        (
            json!({"type": "array", "not": {"not": {"minItems": 1, "maxItems": 1}},
                   "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/items"}}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "not": {"not": {"required": ["next"]}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 2, "maxProperties": 2,
                   "additionalProperties": false,
                   "dependentSchemas": {"a": {"maxProperties": 1}, "b": {"maxProperties": 2}},
                   "properties": {"a": {}, "c": {}, "b": {"type": "object", "required": ["tail"],
                                  "properties": {"tail": {"$ref": "#/properties/b"}}}}}),
            true,
        ),
        (
            json!({"type": "object", "minProperties": 2, "maxProperties": 2,
                   "additionalProperties": false, "anyOf": [{}, {}],
                   "dependentSchemas": {"b": {"properties": {"a": false, "c": false}}},
                   "properties": {"a": {}, "c": {}, "b": {"type": "object", "required": ["tail"],
                                  "properties": {"tail": {"$ref": "#/properties/b"}}}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["x"],
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link},
                   "dependentSchemas": {"x": {"not": {"not": {"const": {"x": 0}}}}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["x"],
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link},
                   "dependentSchemas": {"x": {"const": {"x": 0}}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["x"],
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "required": ["x"],
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "$defs": {"Link": link},
                   "dependentSchemas": {"x": {"properties": {"other": {}}}}}),
            true,
        ),
        (
            json!({"type": "object", "additionalProperties": false,
                   "not": {"properties": {"r": {"type": "string"}}},
                   "dependentSchemas": {"a": {"maxProperties": 1}, "b": {"maxProperties": 2},
                                        "r": {"minProperties": 2, "maxProperties": 2}},
                   "properties": {"r": {}, "a": {}, "b": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
            true,
        ),
        (
            json!({"type": "object", "additionalProperties": false,
                   "not": {"properties": {"r": {"type": "string"}}},
                   "dependentSchemas": {"r": {"minProperties": 2, "maxProperties": 2},
                                        "a": {"maxProperties": 1}, "b": {"maxProperties": 2}},
                   "properties": {"r": {}, "a": {}, "b": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
            true,
        ),
    ] {
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{schema}");
        assert_eq!(graph.has_endless_schema(), endless, "{schema}");
    }
}

#[test]
fn negations_of_one_enum_share_its_values_on_the_budget() {
    const COPIES: usize = 1_000;
    let numbers: Vec<Value> = (0..COPIES).map(|value| json!(value)).collect();
    let mut with_an_object = numbers.clone();
    with_an_object[0] = json!({"tag": 0});
    for values in [numbers, with_an_object] {
        let negation = json!({"not": {"$ref": "#/$defs/Values"}});
        let schema = json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                            "allOf": vec![negation; COPIES], "$defs": {"Values": {"enum": values}}});
        let mut graph = read(&schema);
        assert!(!graph.stopped, "{schema}");
        assert!(!graph.has_endless_schema(), "{schema}");
    }
}

#[test]
fn optional_declarations_read_each_shared_branch_once_on_the_budget() {
    const FIELDS: usize = 1_000;
    let mut properties = Map::new();
    for index in 0..FIELDS {
        properties.insert(format!("p{index}"), json!({}));
    }
    properties.insert("next".into(), json!({"$ref": "#"}));
    let choice = json!({"anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]});
    let schema = json!({"type": "object", "properties": properties,
                        "allOf": vec![choice; FIELDS],
                        "$defs": {"A": {"required": ["p0"]}, "B": {"required": ["p1"]}}});
    let mut graph = read(&schema);
    assert!(!graph.stopped);
    let before = graph.left;
    assert!(!graph.has_endless_schema());
    let spent = before - graph.left;
    assert!((1..=8 * FIELDS).contains(&spent), "{spent}");
}

#[test]
fn a_list_many_values_read_is_scanned_once_on_the_budget() {
    const COPIES: usize = 512;
    let wrapper = json!({"$ref": "#/$defs/A", "maxItems": 0});
    let mut sizes = vec![json!({})];
    sizes.extend((1..=COPIES).map(|least| json!({"minItems": least})));
    let schema = json!({"type": "array", "minItems": COPIES, "prefixItems": vec![wrapper; COPIES],
                        "$defs": {"A": {"type": "array", "items": {"$ref": "#"}, "anyOf": sizes,
                                        "oneOf": [false, {"$ref": "#/$defs/A/anyOf/0"}]}}});
    let mut graph = read(&schema);
    assert!(!graph.stopped);
    assert!(!graph.has_endless_schema());
}

#[test]
fn a_chain_of_names_each_needing_the_last_settles_on_the_budget() {
    const FIELDS: usize = 512;
    let mut properties = Map::new();
    properties.insert(
        "p0".into(),
        json!({"type": "object", "properties": {"next": {"$ref": "#"}}}),
    );
    for at in 1..FIELDS {
        let previous = format!("#/properties/p{}", at - 1);
        let link = json!({"type": "object", "additionalProperties": false, "minProperties": 1,
                          "properties": {"v": {"$ref": previous}}});
        properties.insert(format!("p{at}"), link);
    }
    let schema = json!({"type": "object", "additionalProperties": false,
                        "minProperties": FIELDS, "properties": properties});
    let verdict = judge(&schema, &mut WORK_PER_REQUEST.clone());
    assert_eq!(verdict, Verdict::Finite);
}

/// Required names no rule declares share one read of the rules, also
/// beside a `propertyNames` rule.
#[test]
fn required_names_without_a_schema_read_the_rules_once() {
    let required: Vec<String> = (0..512).map(|at| format!("p{at}")).collect();
    let schema = json!({"type": "object", "required": required,
                        "properties": {"next": {"$ref": "#"}},
                        "allOf": vec![json!({"propertyNames": {"minLength": 1}}); 512]});
    let verdict = judge(&schema, &mut WORK_PER_REQUEST.clone());
    assert_eq!(verdict, Verdict::Finite);
}

/// A literal `propertyNames` binds only in its own resource, costs its whole
/// list once, and lists meet at the cost of the shortest.
#[test]
fn a_literal_list_of_names_is_read_once_in_its_own_resource() {
    let open = |rules: Value| {
        let mut schema = json!({"type": "object", "minProperties": 1,
                                "properties": {"x": {}, "next": {"$ref": "#"}}});
        if let (Some(schema), Value::Object(rules)) = (schema.as_object_mut(), rules) {
            schema.extend(rules);
        }
        schema
    };
    let other_dialect = json!({"$id": "urn:names", "const": "next",
                               "$schema": "http://json-schema.org/draft-04/schema#"});
    let mut integers: Vec<Value> = (0..65_536).map(Value::from).collect();
    integers.push(json!("x"));
    let names: Vec<Value> = (0..512).map(|at| json!(format!("x{at}"))).collect();
    let names: Vec<Value> = names.into_iter().chain([json!("x")]).collect();
    let mut long_first = vec![json!({"propertyNames": {"enum": names}})];
    long_first.extend(std::iter::repeat_n(
        json!({"propertyNames": {"const": "x"}}),
        512,
    ));
    let mut long_last = long_first[1..].to_vec();
    long_last.push(long_first[0].clone());
    let rows = [
        (json!({"propertyNames": other_dialect}), 0),
        (
            json!({"propertyNames": {"enum": integers}, "anyOf": vec![json!({}); 512]}),
            65_537,
        ),
        (json!({"allOf": long_first}), 0),
        (json!({"allOf": long_last}), 0),
        (
            json!({"allOf": vec![json!({"propertyNames": {"const": "x"}}); 256],
                   "anyOf": vec![json!({}); 80]}),
            0,
        ),
    ];
    for (row, (rules, least_work)) in rows.into_iter().enumerate() {
        let mut left = WORK_PER_REQUEST;
        assert_eq!(judge(&open(rules), &mut left), Verdict::Finite, "row {row}");
        assert!(WORK_PER_REQUEST - left >= least_work, "row {row}");
    }
}
