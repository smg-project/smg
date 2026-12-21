use openai_protocol::{
    common::GenerationRequest,
    systemone::{
        SystemOneAnswer, SystemOneContent, SystemOneQuestion, SystemOneRequest, SystemOneResponse,
        SystemOneUsage,
    },
    validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

fn request(state: Value) -> Value {
    json!({
        "model": "jev-latest",
        "state": state,
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}}
    })
}

#[test]
fn round_trips_native_questions_and_extensions_without_injecting_defaults() {
    let raw = json!({
        "model": "jev-latest",
        "state": {"ticket": "Connection failed", "active": false, "attempts": 0},
        "questions": {
            "urgency": {"type": "noul", "instructions": null, "criteria": {
                "true": {"condition": "Needs attention", "enabled": true},
                "false": null, "native_criterion": false
            }, "native_question": null},
            "department": {"type": "choice", "criteria": {
                "technical": null, "billing": "Payment issue", "sales": ["Pricing", null, false]
            }, "native_question": true},
            "frustration": {"type": "score", "instructions": {"task": "Rate frustration"},
                "criteria": ["Calm", {"tone": "Frustrated", "enabled": false}, ["Angry", 3]]}
        },
        "chat_template_kwargs": {"enable_thinking": false},
        "native_false": false, "native_true": true, "native_null": null,
        "native_default": 0, "native_empty": [], "stream": false
    });
    let mut parsed: SystemOneRequest = serde_json::from_value(raw.clone()).unwrap();
    parsed.normalize();
    parsed.validate().unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
    assert_eq!(parsed.get_model(), Some("jev-latest"));
    assert!(!parsed.is_stream());
    assert_eq!(
        parsed.extract_text_for_routing(),
        r#"{"ticket":"Connection failed","active":false,"attempts":0}"#
    );
    assert!(matches!(
        parsed.questions["urgency"],
        SystemOneQuestion::Noul { .. }
    ));
    assert!(matches!(
        parsed.questions["department"],
        SystemOneQuestion::Choice { .. }
    ));
    assert!(matches!(
        parsed.questions["frustration"],
        SystemOneQuestion::Score { .. }
    ));
}

#[test]
fn preserves_question_and_choice_order_used_for_native_label_assignment() {
    let raw = r#"{"model":"jev-latest","state":"text","questions":{"zulu":{"type":"choice","criteria":{"z":null,"a":null,"m":null}},"alpha":{"type":"noul","instructions":"True?"}}}"#;
    let parsed: SystemOneRequest = serde_json::from_str(raw).unwrap();
    let serialized = serde_json::to_value(parsed).unwrap();
    let questions = serialized["questions"].as_object().unwrap();
    assert_eq!(
        questions.keys().map(String::as_str).collect::<Vec<_>>(),
        ["zulu", "alpha"]
    );
    let criteria = questions["zulu"]["criteria"].as_object().unwrap();
    assert_eq!(
        criteria.keys().map(String::as_str).collect::<Vec<_>>(),
        ["z", "a", "m"]
    );
}

#[test]
fn distinguishes_optional_fields_from_explicit_nulls() {
    for question in [
        json!({"type": "noul"}),
        json!({"type": "noul", "instructions": null, "criteria": null}),
        json!({"type": "noul", "criteria": {}}),
        json!({"type": "noul", "criteria": {"true": null}}),
        json!({"type": "noul", "criteria": {"false": "No"}}),
        json!({"type": "choice", "instructions": null, "criteria": {"true": null}}),
        json!({"type": "score", "instructions": null, "criteria": ["Low"]}),
    ] {
        let mut raw = request(json!("text"));
        raw["questions"] = json!({"question": question});
        let parsed: SystemOneRequest = serde_json::from_value(raw.clone()).unwrap();
        parsed.validate().unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), raw);
    }
}

#[test]
fn accepts_structured_state_and_routes_on_its_content() {
    for (state, expected) in [
        (json!("Customer message"), "Customer message"),
        (json!({"ticket": "help"}), r#"{"ticket":"help"}"#),
        (
            json!([{"role": "user", "content": "help"}, false]),
            r#"[{"role":"user","content":"help"},false]"#,
        ),
    ] {
        let parsed: SystemOneRequest = serde_json::from_value(request(state)).unwrap();
        assert_eq!(parsed.extract_text_for_routing(), expected);
    }
}

#[test]
fn rejects_missing_model_and_invalid_native_shapes() {
    let mut missing_model = request(json!("text"));
    missing_model.as_object_mut().unwrap().remove("model");
    assert!(serde_json::from_value::<SystemOneRequest>(missing_model).is_err());
    for field in ["model", "state", "questions"] {
        let mut raw = request(json!("text"));
        raw[field] = Value::Null;
        assert!(
            serde_json::from_value::<SystemOneRequest>(raw).is_err(),
            "accepted null {field}"
        );
    }
    for state in [json!(true), json!(1)] {
        assert!(serde_json::from_value::<SystemOneRequest>(request(state)).is_err());
    }
    for question in [
        json!({"type": "predicate", "instructions": "True?"}),
        json!({"type": "noul", "instructions": false}),
        json!({"type": "noul", "criteria": {"true": false}}),
        json!({"type": "choice", "criteria": ["A", "B"]}),
        json!({"type": "choice", "criteria": {"A": true}}),
        json!({"type": "choice"}),
        json!({"type": "score", "criteria": {"0": "Low"}}),
        json!({"type": "score", "criteria": [null]}),
        json!({"type": "score"}),
    ] {
        let mut raw = request(json!("text"));
        raw["questions"] = json!({"question": question});
        assert!(
            serde_json::from_value::<SystemOneRequest>(raw.clone()).is_err(),
            "accepted {raw}"
        );
    }
    let mut raw = request(json!("text"));
    raw["questions"] = json!([{"type": "noul", "instructions": "True?"}]);
    assert!(serde_json::from_value::<SystemOneRequest>(raw).is_err());
}

#[test]
fn validates_documented_nonempty_questions_and_score_criteria() {
    for questions in [
        json!({}),
        json!({"score": {"type": "score", "criteria": []}}),
    ] {
        let mut raw = request(json!("text"));
        raw["questions"] = questions;
        assert!(serde_json::from_value::<SystemOneRequest>(raw)
            .unwrap()
            .validate()
            .is_err());
    }
}

#[test]
fn leaves_engine_specific_limits_to_the_backend() {
    let mut raw = request(json!("text"));
    raw["questions"] = json!({"score": {"type": "score", "criteria": vec!["level"; 11]}});
    serde_json::from_value::<SystemOneRequest>(raw)
        .unwrap()
        .validate()
        .unwrap();
}

#[test]
fn response_round_trips_named_answers_and_backend_extensions() {
    let raw = json!({
        "model": "jev-1.13.0",
        "answers": {
            "department": {"type": "choice", "choice": "technical", "confidence": 0.78,
                "probabilities": {"technical": 0.85, "sales": 0.0, "billing": 0.15}, "x_label_mass": 0.9},
            "frustration": {"type": "score", "score": 1.0, "confidence": 1.0,
                "legend": {"0": "Calm", "1": {"tone": "Frustrated"}, "2": ["Angry"]},
                "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0}, "native_answer": false},
            "is_urgent": {"type": "noul", "noul": 1.0, "native_answer": null}
        },
        "usage": {"input_tokens": 392, "output_tokens": 0, "native_usage": true},
        "native_response": null
    });
    let parsed: SystemOneResponse = serde_json::from_value(raw.clone()).unwrap();
    assert!(matches!(
        parsed.answers["is_urgent"],
        SystemOneAnswer::Noul { noul: 1.0, .. }
    ));
    assert_eq!(serde_json::to_value(parsed).unwrap(), raw);
    assert!(
        serde_json::from_value::<SystemOneAnswer>(json!({"type": "choice", "choice": true,
        "confidence": 1.0, "probabilities": {"true": 1.0}}))
        .is_err()
    );
}

#[test]
fn generated_schema_exposes_named_maps_and_optional_nullable_instructions() {
    let request = serde_json::to_value(schemars::schema_for!(SystemOneRequest)).unwrap();
    assert_eq!(request["properties"]["questions"]["type"], "object");
    assert_eq!(request["properties"]["questions"]["minProperties"], 1);
    for field in ["model", "state", "questions"] {
        assert!(request["required"]
            .as_array()
            .unwrap()
            .contains(&json!(field)));
    }
    let questions = serde_json::to_value(schemars::schema_for!(SystemOneQuestion)).unwrap();
    for variant in questions["oneOf"].as_array().unwrap() {
        assert!(!variant["required"]
            .as_array()
            .unwrap()
            .contains(&json!("instructions")));
        assert!(variant["properties"]["instructions"]["anyOf"]
            .as_array()
            .unwrap()
            .iter()
            .any(|schema| schema["type"] == "null"));
        match variant["properties"]["type"]["const"].as_str().unwrap() {
            "choice" => assert_eq!(variant["properties"]["criteria"]["type"], "object"),
            "score" => {
                assert_eq!(variant["properties"]["criteria"]["type"], "array");
                assert_eq!(variant["properties"]["criteria"]["minItems"], 1);
            }
            "noul" => {}
            other => panic!("unexpected question type {other}"),
        }
    }
    let response = serde_json::to_value(schemars::schema_for!(SystemOneResponse)).unwrap();
    assert_eq!(response["properties"]["answers"]["type"], "object");
}

#[test]
fn response_answer_and_usage_direct_serialize_preserve_wire_order_extensions_and_json_paths() {
    use indexmap::IndexMap;
    use serde_json::Map;

    fn assert_all_json_paths<T: serde::Serialize + serde::de::DeserializeOwned>(
        value: &T,
        expected_compact: &str,
    ) {
        let compact = serde_json::to_string(value).unwrap();
        assert_eq!(compact, expected_compact);
        assert_eq!(serde_json::to_vec(value).unwrap(), compact.as_bytes());
        let expected_val: Value = serde_json::from_str(expected_compact).unwrap();
        let pretty = serde_json::to_string_pretty(value).unwrap();
        assert_eq!(pretty, serde_json::to_string_pretty(&expected_val).unwrap());
        assert_eq!(serde_json::to_value(value).unwrap(), expected_val);
        let round_trip: T = serde_json::from_str(&compact).unwrap();
        assert_eq!(serde_json::to_string(&round_trip).unwrap(), compact);
    }

    let plain_usage = SystemOneUsage {
        input_tokens: 0,
        output_tokens: 0,
        other: Map::new(),
    };
    assert_all_json_paths(&plain_usage, r#"{"input_tokens":0,"output_tokens":0}"#);

    let mut ext_usage_other = Map::new();
    ext_usage_other.insert("z_flag".to_string(), json!(true));
    ext_usage_other.insert("a_null".to_string(), Value::Null);
    let ext_usage = SystemOneUsage {
        input_tokens: 392,
        output_tokens: 17,
        other: ext_usage_other,
    };
    assert_all_json_paths(
        &ext_usage,
        r#"{"input_tokens":392,"output_tokens":17,"z_flag":true,"a_null":null}"#,
    );

    let noul_plain = SystemOneAnswer::Noul {
        noul: 0.75,
        other: Map::new(),
    };
    assert_all_json_paths(&noul_plain, r#"{"type":"noul","noul":0.75}"#);

    let mut noul_other = Map::new();
    noul_other.insert("z_ext".to_string(), json!(false));
    noul_other.insert("a_ext".to_string(), json!([1, "x"]));
    let noul_ext = SystemOneAnswer::Noul {
        noul: 1.0,
        other: noul_other,
    };
    assert_all_json_paths(
        &noul_ext,
        r#"{"type":"noul","noul":1.0,"z_ext":false,"a_ext":[1,"x"]}"#,
    );

    let mut choice_probs = IndexMap::new();
    choice_probs.insert("z_opt".to_string(), 0.25);
    choice_probs.insert("a_opt".to_string(), 0.75);
    let mut choice_other = Map::new();
    choice_other.insert("x_mass".to_string(), json!(0.5));
    let choice = SystemOneAnswer::Choice {
        choice: "tech\"nical\n".to_string(),
        confidence: 0.75,
        probabilities: choice_probs,
        other: choice_other,
    };
    assert_all_json_paths(
        &choice,
        r#"{"type":"choice","choice":"tech\"nical\n","confidence":0.75,"probabilities":{"z_opt":0.25,"a_opt":0.75},"x_mass":0.5}"#,
    );

    let mut legend = IndexMap::new();
    legend.insert("2".to_string(), SystemOneContent::Text("Calm".to_string()));
    let mut obj = Map::new();
    obj.insert("tone".to_string(), json!("Warm"));
    legend.insert("0".to_string(), SystemOneContent::Object(obj));
    legend.insert(
        "1".to_string(),
        SystemOneContent::Array(vec![json!("Mid"), json!(1)]),
    );
    let mut score_probs = IndexMap::new();
    score_probs.insert("2".to_string(), 0.25);
    score_probs.insert("0".to_string(), 0.75);
    let mut score_other = Map::new();
    score_other.insert("native".to_string(), Value::Null);
    let score = SystemOneAnswer::Score {
        score: 1.5,
        confidence: 0.5,
        legend,
        probabilities: score_probs,
        other: score_other,
    };
    assert_all_json_paths(
        &score,
        r#"{"type":"score","score":1.5,"confidence":0.5,"legend":{"2":"Calm","0":{"tone":"Warm"},"1":["Mid",1]},"probabilities":{"2":0.25,"0":0.75},"native":null}"#,
    );

    let empty_resp = SystemOneResponse {
        model: "jev".to_string(),
        answers: IndexMap::new(),
        usage: plain_usage,
        other: Map::new(),
    };
    assert_all_json_paths(
        &empty_resp,
        r#"{"model":"jev","answers":{},"usage":{"input_tokens":0,"output_tokens":0}}"#,
    );

    let mut answers = IndexMap::new();
    answers.insert("z_score".to_string(), score);
    answers.insert("a_choice".to_string(), choice);
    answers.insert("m_noul".to_string(), noul_ext);
    let mut resp_other = Map::new();
    resp_other.insert("z_resp".to_string(), json!({"nested": true}));
    resp_other.insert("a_resp".to_string(), Value::Null);
    let full_resp = SystemOneResponse {
        model: "jev-\"1.13\"".to_string(),
        answers,
        usage: ext_usage,
        other: resp_other,
    };
    assert_all_json_paths(
        &full_resp,
        r#"{"model":"jev-\"1.13\"","answers":{"z_score":{"type":"score","score":1.5,"confidence":0.5,"legend":{"2":"Calm","0":{"tone":"Warm"},"1":["Mid",1]},"probabilities":{"2":0.25,"0":0.75},"native":null},"a_choice":{"type":"choice","choice":"tech\"nical\n","confidence":0.75,"probabilities":{"z_opt":0.25,"a_opt":0.75},"x_mass":0.5},"m_noul":{"type":"noul","noul":1.0,"z_ext":false,"a_ext":[1,"x"]}},"usage":{"input_tokens":392,"output_tokens":17,"z_flag":true,"a_null":null},"z_resp":{"nested":true},"a_resp":null}"#,
    );
}

#[test]
fn response_answer_and_usage_preserve_serde_map_events_and_exact_lengths() {
    use std::fmt;

    use indexmap::IndexMap;
    use serde::{
        ser::{self, SerializeMap, SerializeSeq, SerializeStruct, Serializer},
        Serialize,
    };
    use serde_json::Map;

    #[derive(Debug, PartialEq)]
    enum Ev {
        MapStart(Option<usize>),
        Key,
        Val,
        MapEnd,
        SeqStart(Option<usize>),
        SeqEnd,
        Str(String),
        U64(u64),
        F64(u64),
        Bool(bool),
        Unit,
    }

    #[derive(Debug)]
    struct RecErr(String);
    impl fmt::Display for RecErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for RecErr {}
    impl ser::Error for RecErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct Rec(Vec<Ev>);

    struct MapRec<'a> {
        rec: &'a mut Rec,
        hint: Option<usize>,
        seen: usize,
    }
    impl SerializeMap for MapRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
            self.seen += 1;
            self.rec.0.push(Ev::Key);
            k.serialize(&mut *self.rec)
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            self.rec.0.push(Ev::Val);
            v.serialize(&mut *self.rec)
        }
        fn end(self) -> Result<(), RecErr> {
            if let Some(expected) = self.hint {
                assert_eq!(self.seen, expected, "map len hint mismatch");
            }
            self.rec.0.push(Ev::MapEnd);
            Ok(())
        }
    }

    struct SeqRec<'a>(&'a mut Rec);
    impl SerializeSeq for SeqRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut *self.0)
        }
        fn end(self) -> Result<(), RecErr> {
            self.0 .0.push(Ev::SeqEnd);
            Ok(())
        }
    }

    struct Unsupported;
    impl ser::SerializeTuple for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl ser::SerializeTupleStruct for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl ser::SerializeTupleVariant for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl SerializeStruct for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }
    impl ser::SerializeStructVariant for Unsupported {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn end(self) -> Result<(), RecErr> {
            Ok(())
        }
    }

    impl<'a> Serializer for &'a mut Rec {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = SeqRec<'a>;
        type SerializeTuple = Unsupported;
        type SerializeTupleStruct = Unsupported;
        type SerializeTupleVariant = Unsupported;
        type SerializeMap = MapRec<'a>;
        type SerializeStruct = Unsupported;
        type SerializeStructVariant = Unsupported;

        fn serialize_bool(self, v: bool) -> Result<(), RecErr> {
            self.0.push(Ev::Bool(v));
            Ok(())
        }
        fn serialize_i8(self, _: i8) -> Result<(), RecErr> {
            Err(RecErr("unexpected i8".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<(), RecErr> {
            Err(RecErr("unexpected i16".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<(), RecErr> {
            Err(RecErr("unexpected i32".into()))
        }
        fn serialize_i64(self, _: i64) -> Result<(), RecErr> {
            Err(RecErr("unexpected i64".into()))
        }
        fn serialize_u8(self, _: u8) -> Result<(), RecErr> {
            Err(RecErr("unexpected u8".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<(), RecErr> {
            Err(RecErr("unexpected u16".into()))
        }
        fn serialize_u32(self, _: u32) -> Result<(), RecErr> {
            Err(RecErr("unexpected u32".into()))
        }
        fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
            self.0.push(Ev::U64(v));
            Ok(())
        }
        fn serialize_f32(self, _: f32) -> Result<(), RecErr> {
            Err(RecErr("unexpected f32".into()))
        }
        fn serialize_f64(self, v: f64) -> Result<(), RecErr> {
            self.0.push(Ev::F64(v.to_bits()));
            Ok(())
        }
        fn serialize_char(self, _: char) -> Result<(), RecErr> {
            Err(RecErr("unexpected char".into()))
        }
        fn serialize_str(self, v: &str) -> Result<(), RecErr> {
            self.0.push(Ev::Str(v.to_string()));
            Ok(())
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), RecErr> {
            Err(RecErr("unexpected bytes".into()))
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            Err(RecErr("unexpected none".into()))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unexpected some".into()))
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            self.0.push(Ev::Unit);
            Ok(())
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecErr> {
            Err(RecErr("unexpected unit_struct".into()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), RecErr> {
            Err(RecErr("unexpected unit_variant".into()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            v.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            v.serialize(self)
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<SeqRec<'a>, RecErr> {
            self.0.push(Ev::SeqStart(len));
            Ok(SeqRec(self))
        }
        fn serialize_tuple(self, _: usize) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<MapRec<'a>, RecErr> {
            self.0.push(Ev::MapStart(len));
            Ok(MapRec {
                rec: self,
                hint: len,
                seen: 0,
            })
        }
        fn serialize_struct(self, _: &'static str, _: usize) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Unsupported, RecErr> {
            Err(RecErr("unsupported".into()))
        }
    }

    fn record<T: Serialize>(v: &T) -> Vec<Ev> {
        let mut rec = Rec(Vec::new());
        v.serialize(&mut rec).unwrap();
        rec.0
    }

    let mut u_other = Map::new();
    u_other.insert("ext".to_string(), json!(true));
    let usage = SystemOneUsage {
        input_tokens: 10,
        output_tokens: 2,
        other: u_other,
    };
    assert_eq!(
        record(&usage),
        vec![
            Ev::MapStart(Some(3)),
            Ev::Key,
            Ev::Str("input_tokens".into()),
            Ev::Val,
            Ev::U64(10),
            Ev::Key,
            Ev::Str("output_tokens".into()),
            Ev::Val,
            Ev::U64(2),
            Ev::Key,
            Ev::Str("ext".into()),
            Ev::Val,
            Ev::Bool(true),
            Ev::MapEnd,
        ]
    );

    let noul = SystemOneAnswer::Noul {
        noul: 0.5,
        other: Map::new(),
    };
    assert_eq!(
        record(&noul),
        vec![
            Ev::MapStart(Some(2)),
            Ev::Key,
            Ev::Str("type".into()),
            Ev::Val,
            Ev::Str("noul".into()),
            Ev::Key,
            Ev::Str("noul".into()),
            Ev::Val,
            Ev::F64(0.5_f64.to_bits()),
            Ev::MapEnd,
        ]
    );

    let mut probs = IndexMap::new();
    probs.insert("yes".to_string(), 0.75);
    let mut c_other = Map::new();
    c_other.insert("k".to_string(), Value::Null);
    let choice = SystemOneAnswer::Choice {
        choice: "yes".into(),
        confidence: 0.75,
        probabilities: probs.clone(),
        other: c_other,
    };
    assert_eq!(
        record(&choice),
        vec![
            Ev::MapStart(Some(5)),
            Ev::Key,
            Ev::Str("type".into()),
            Ev::Val,
            Ev::Str("choice".into()),
            Ev::Key,
            Ev::Str("choice".into()),
            Ev::Val,
            Ev::Str("yes".into()),
            Ev::Key,
            Ev::Str("confidence".into()),
            Ev::Val,
            Ev::F64(0.75_f64.to_bits()),
            Ev::Key,
            Ev::Str("probabilities".into()),
            Ev::Val,
            Ev::MapStart(Some(1)),
            Ev::Key,
            Ev::Str("yes".into()),
            Ev::Val,
            Ev::F64(0.75_f64.to_bits()),
            Ev::MapEnd,
            Ev::Key,
            Ev::Str("k".into()),
            Ev::Val,
            Ev::Unit,
            Ev::MapEnd,
        ]
    );

    let mut legend = IndexMap::new();
    legend.insert("0".to_string(), SystemOneContent::Text("low".into()));
    let score = SystemOneAnswer::Score {
        score: 1.0,
        confidence: 0.5,
        legend,
        probabilities: probs,
        other: Map::new(),
    };
    assert_eq!(
        record(&score),
        vec![
            Ev::MapStart(Some(5)),
            Ev::Key,
            Ev::Str("type".into()),
            Ev::Val,
            Ev::Str("score".into()),
            Ev::Key,
            Ev::Str("score".into()),
            Ev::Val,
            Ev::F64(1.0_f64.to_bits()),
            Ev::Key,
            Ev::Str("confidence".into()),
            Ev::Val,
            Ev::F64(0.5_f64.to_bits()),
            Ev::Key,
            Ev::Str("legend".into()),
            Ev::Val,
            Ev::MapStart(Some(1)),
            Ev::Key,
            Ev::Str("0".into()),
            Ev::Val,
            Ev::Str("low".into()),
            Ev::MapEnd,
            Ev::Key,
            Ev::Str("probabilities".into()),
            Ev::Val,
            Ev::MapStart(Some(1)),
            Ev::Key,
            Ev::Str("yes".into()),
            Ev::Val,
            Ev::F64(0.75_f64.to_bits()),
            Ev::MapEnd,
            Ev::MapEnd,
        ]
    );

    let mut answers = IndexMap::new();
    answers.insert("q".to_string(), noul);
    let mut r_other = Map::new();
    r_other.insert("flag".to_string(), json!(false));
    let resp = SystemOneResponse {
        model: "m".into(),
        answers,
        usage: SystemOneUsage {
            input_tokens: 1,
            output_tokens: 2,
            other: Map::new(),
        },
        other: r_other,
    };
    assert_eq!(
        record(&resp),
        vec![
            Ev::MapStart(Some(4)),
            Ev::Key,
            Ev::Str("model".into()),
            Ev::Val,
            Ev::Str("m".into()),
            Ev::Key,
            Ev::Str("answers".into()),
            Ev::Val,
            Ev::MapStart(Some(1)),
            Ev::Key,
            Ev::Str("q".into()),
            Ev::Val,
            Ev::MapStart(Some(2)),
            Ev::Key,
            Ev::Str("type".into()),
            Ev::Val,
            Ev::Str("noul".into()),
            Ev::Key,
            Ev::Str("noul".into()),
            Ev::Val,
            Ev::F64(0.5_f64.to_bits()),
            Ev::MapEnd,
            Ev::MapEnd,
            Ev::Key,
            Ev::Str("usage".into()),
            Ev::Val,
            Ev::MapStart(Some(2)),
            Ev::Key,
            Ev::Str("input_tokens".into()),
            Ev::Val,
            Ev::U64(1),
            Ev::Key,
            Ev::Str("output_tokens".into()),
            Ev::Val,
            Ev::U64(2),
            Ev::MapEnd,
            Ev::Key,
            Ev::Str("flag".into()),
            Ev::Val,
            Ev::Bool(false),
            Ev::MapEnd,
        ]
    );
}

#[test]
fn direct_deserializer_handles_tag_order_duplicates_escapes_and_all_paths() {
    for valid in [
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":"hi","x":1,"type":"noul","y":2}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":null,"criteria":null,"type":"noul"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"\u0074ype":"noul","\u0069nstructions":{"k":1},"x":1,"x":2}}}"#,
        r#"{"model":"m","state":{"a":1},"questions":{"q":{"criteria":{"z":null,"a":"x"},"type":"choice","instructions":null}}}"#,
        r#"{"model":"m","state":[1,"x"],"questions":{"q":{"criteria":["lo",{"hi":1}],"type":"score"}},"k":1,"k":2}"#,
    ] {
        let from_str: SystemOneRequest = serde_json::from_str(valid).unwrap();
        let from_slice: SystemOneRequest = serde_json::from_slice(valid.as_bytes()).unwrap();
        let val: Value = serde_json::from_str(valid).unwrap();
        let from_val: SystemOneRequest = serde_json::from_value(val).unwrap();
        assert_eq!(
            serde_json::to_string(&from_str).unwrap(),
            serde_json::to_string(&from_slice).unwrap(),
            "{valid}"
        );
        assert_eq!(
            serde_json::to_string(&from_str).unwrap(),
            serde_json::to_string(&from_val).unwrap(),
            "{valid}"
        );
        #[cfg(feature = "axum")]
        {
            use axum::{body::Body, extract::FromRequest, http::Request};
            use openai_protocol::validated::ValidatedJson;
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let req = Request::builder()
                .header("content-type", "application/json")
                .body(Body::from(valid))
                .unwrap();
            let ValidatedJson(from_vj) = rt
                .block_on(ValidatedJson::<SystemOneRequest>::from_request(req, &()))
                .unwrap();
            assert_eq!(
                serde_json::to_string(&from_str).unwrap(),
                serde_json::to_string(&from_vj).unwrap(),
                "ValidatedJson wire order {valid}"
            );
        }
    }

    for invalid in [
        r#"{"model":"m","model":"n","state":"s","questions":{"q":{"type":"noul"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"type":"noul","type":"noul"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"type":"noul","type":"score","criteria":["a"]}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":null,"type":"noul","instructions":"hi"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"criteria":null,"type":"noul","criteria":{}}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":"hi"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"type":123}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":"hi","type":"bogus"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":"hi","type":"choice"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":"hi","type":"score"}}}"#,
        r#"{"model":"m","state":null,"questions":{"q":{"type":"noul"}}}"#,
        r#"{"model":"m","state":true,"questions":{"q":{"type":"noul"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"criteria":123,"type":"choice"}}}"#,
        r#"{"model":"m","state":"s","questions":{"q":{"instructions":123,"type":"bogus"}}}"#,
    ] {
        assert!(
            serde_json::from_str::<SystemOneRequest>(invalid).is_err(),
            "str accepted {invalid}"
        );
        assert!(
            serde_json::from_slice::<SystemOneRequest>(invalid.as_bytes()).is_err(),
            "slice accepted {invalid}"
        );
        #[cfg(feature = "axum")]
        {
            use axum::{body::Body, extract::FromRequest, http::Request};
            use openai_protocol::validated::ValidatedJson;
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let req = Request::builder()
                .header("content-type", "application/json")
                .body(Body::from(invalid))
                .unwrap();
            assert!(
                rt.block_on(ValidatedJson::<SystemOneRequest>::from_request(req, &()))
                    .is_err(),
                "ValidatedJson accepted {invalid}"
            );
        }
    }
}

#[test]
fn validation_collects_multiple_empty_score_criteria_in_insertion_order() {
    let req: SystemOneRequest = serde_json::from_value(json!({
        "model": "m",
        "state": "s",
        "questions": {
            "ok_first": {"type": "noul"},
            "second_bad": {"type": "score", "criteria": []},
            "ok_mid": {"type": "score", "criteria": ["c1"]},
            "last_bad": {"type": "score", "criteria": []}
        }
    }))
    .unwrap();
    let errs = req.validate().unwrap_err();
    let q_errs = &errs.field_errors()["questions"];
    assert_eq!(q_errs.len(), 2);
    assert_eq!(
        q_errs[0].message.as_deref(),
        Some("question \"second_bad\" requires at least one score criterion")
    );
    assert_eq!(
        q_errs[1].message.as_deref(),
        Some("question \"last_bad\" requires at least one score criterion")
    );
}
