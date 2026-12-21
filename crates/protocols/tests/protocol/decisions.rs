use openai_protocol::{
    common::GenerationRequest,
    decisions::{
        DecisionAnswer, DecisionChoice, DecisionQuestion, DecisionResponse, DecisionValue,
        DecisionsRequest,
    },
    validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

fn request(input: Value) -> Value {
    json!({
        "model": "decision-model",
        "input": input,
        "questions": [{"type": "predicate", "instructions": "Is this positive?"}]
    })
}

#[test]
fn request_round_trips_all_question_types_and_native_extensions() {
    let raw = json!({
        "model": "decision-model",
        "input": [{"role": "user", "type": "message", "native_message": 1,
            "content": [
                {"type": "input_text", "text": "Review this", "native_text": true},
                {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "original", "native_image": {"x": 1}},
                {"type": "input_text", "text": "carefully"}
            ]}],
        "questions": [
            {"type": "predicate", "instructions": "Is it positive?", "native_question": false},
            {"type": "choice", "instructions": "Choose", "name": "same", "choices": [
                {"value": true, "description": "boolean", "native_choice": "keep"},
                {"value": "true"}
            ]},
            {"type": "score", "instructions": "Score", "name": "same", "levels": [
                {"label": "low", "description": "Low quality", "native_level": [1]},
                {"label": "high"}
            ]}
        ],
        "safety_identifier": "opaque-user",
        "native_request": {"feature": true}
    });
    let mut parsed: DecisionsRequest = serde_json::from_value(raw.clone()).unwrap();
    parsed.normalize();
    parsed.validate().unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
    assert_eq!(parsed.get_model(), Some("decision-model"));
    assert!(!parsed.is_stream());
    assert_eq!(parsed.extract_text_for_routing(), "Review this carefully");
    assert_eq!(parsed.questions[0].name(), None);
    assert_eq!(parsed.questions[1].name(), Some("same"));
    assert_eq!(parsed.questions[2].instructions(), "Score");
    let DecisionQuestion::Choice { choices, .. } = &parsed.questions[1] else {
        panic!("expected choice question");
    };
    assert_eq!(choices[0].value, DecisionValue::Boolean(true));
    assert_eq!(choices[1].value, DecisionValue::String("true".into()));
    assert_ne!(choices[0].value, choices[1].value);
}

#[test]
fn response_round_trips_nullable_names_typed_choices_and_complete_usage() {
    let raw = json!({
        "model": "decision-model",
        "answers": [
            {"type": "predicate", "name": null, "probability": 0.8},
            {"type": "choice", "name": "same", "choice": true, "confidence": 0.7,
                "probabilities": [{"value": true, "probability": 0.7}, {"value": "true", "probability": 0.3}]},
            {"type": "score", "name": "same", "score": 0.25, "confidence": 0.75,
                "probabilities": [{"value": 0, "label": "low", "probability": 0.75}, {"value": 1, "label": "high", "probability": 0.25}]},
            {"type": "refusal", "name": null}
        ],
        "usage": {"input_tokens": 9, "output_tokens": 0, "total_tokens": 9,
            "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 3},
            "output_tokens_details": {"reasoning_tokens": 0}}
    });
    let parsed: DecisionResponse = serde_json::from_value(raw.clone()).unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
    assert!(matches!(
        &parsed.answers[0],
        DecisionAnswer::Predicate { name: None, .. }
    ));
    assert!(matches!(
        &parsed.answers[1],
        DecisionAnswer::Choice {
            choice: DecisionValue::Boolean(true),
            ..
        }
    ));
    assert!(matches!(
        &parsed.answers[3],
        DecisionAnswer::Refusal { name: None }
    ));
    assert_eq!(parsed.usage.input_tokens_details.cache_write_tokens, 3);
}

#[test]
fn routing_text_preserves_message_and_part_order_without_images() {
    for (input, want) in [
        (json!("A text input"), "A text input"),
        (
            json!([
                {"role": "user", "content": "first"},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "second"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
                    {"type": "input_text", "text": "third"}
                ]}
            ]),
            "first second third",
        ),
    ] {
        let parsed: DecisionsRequest = serde_json::from_value(request(input)).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.extract_text_for_routing(), want);
    }
}

#[test]
fn rejects_unsupported_input_roles_parts_and_discriminators() {
    for input in [
        json!([{"role": "assistant", "content": "hello"}]),
        json!([{"role": "system", "content": "hello"}]),
        json!([{"role": "developer", "content": "hello"}]),
        json!([{"role": "user", "type": "item_reference", "content": "hello"}]),
        json!([{"role": "user", "type": null, "content": "hello"}]),
        json!([{"role": "user", "content": [{"type": "input_audio", "data": "AA=="}]}]),
        json!([{"role": "user", "content": [{"type": "input_file", "file_id": "file-1"}]}]),
        json!([{"role": "user", "content": [{"type": "input_text"}]}]),
        json!(42),
        json!(null),
    ] {
        assert!(
            serde_json::from_value::<DecisionsRequest>(request(input.clone())).is_err(),
            "accepted {input}"
        );
    }
}

#[test]
fn rejects_non_string_boolean_choice_values_and_null_request_names() {
    for value in [json!(1), json!(null), json!([]), json!({})] {
        let raw =
            json!({"type": "choice", "instructions": "Choose", "choices": [{"value": value}]});
        assert!(serde_json::from_value::<DecisionQuestion>(raw).is_err());
    }
    for raw in [
        json!({"type": "predicate", "instructions": "test", "name": null}),
        json!({"type": "choice", "instructions": "test", "name": null, "choices": []}),
        json!({"type": "score", "instructions": "test", "name": null, "levels": []}),
        json!({"type": "unknown", "instructions": "test"}),
    ] {
        assert!(
            serde_json::from_value::<DecisionQuestion>(raw.clone()).is_err(),
            "accepted {raw}"
        );
    }
}

#[test]
fn validates_data_urls_and_request_wide_image_limit() {
    for url in [
        "https://example.com/image.png",
        "file-1",
        "data:image/png,raw",
        "data:text/plain;base64,AA==",
    ] {
        let parsed: DecisionsRequest =
            serde_json::from_value(request(json!([{"role": "user", "content": [
                {"type": "input_image", "image_url": url}
            ]}])))
            .unwrap();
        assert!(parsed.validate().is_err(), "accepted {url}");
    }
    for (count, valid) in [(128, true), (129, false)] {
        let images =
            vec![json!({"type": "input_image", "image_url": "data:image/png;base64,AA=="}); count];
        let midpoint = count / 2;
        let parsed: DecisionsRequest = serde_json::from_value(request(json!([
            {"role": "user", "content": &images[..midpoint]},
            {"role": "user", "content": &images[midpoint..]}
        ])))
        .unwrap();
        assert_eq!(parsed.validate().is_ok(), valid, "image count {count}");
    }
}

#[test]
fn the_questions_of_a_request_are_bounded_as_a_batch_of_prompts() {
    let question = json!({"type": "predicate", "instructions": "Is this positive?"});
    let mut raw = request(json!("text"));
    raw["questions"] = json!(vec![question.clone(); 2_048]);
    let parsed: DecisionsRequest = serde_json::from_value(raw.clone()).unwrap();
    parsed.validate().unwrap();

    raw["questions"] = json!(vec![question; 2_049]);
    let parsed: DecisionsRequest = serde_json::from_value(raw).unwrap();
    let errors = parsed.validate().expect_err("2,049 questions are refused");
    let error = &errors.field_errors()["questions"][0];
    assert_eq!(error.code, "array_above_max_length");
    let message = error.message.as_deref().unwrap_or_default();
    assert!(
        message.contains("'questions'") && message.contains("maximum length 2048"),
        "{message}"
    );
}

#[test]
fn accepts_all_image_details_and_nullable_safety_identifier() {
    for detail in [
        json!("low"),
        json!("high"),
        json!("auto"),
        json!("original"),
        json!(null),
    ] {
        let mut raw = request(json!([{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/jpeg;base64,AA==", "detail": detail}
        ]}]));
        raw["safety_identifier"] = Value::Null;
        let parsed: DecisionsRequest = serde_json::from_value(raw).unwrap();
        parsed.validate().unwrap();
    }
    let raw = request(json!([{"role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "medium"}
    ]}]));
    assert!(serde_json::from_value::<DecisionsRequest>(raw).is_err());
}

#[test]
fn validates_safety_identifier_by_character_count() {
    for (count, valid) in [(128, true), (129, false)] {
        let mut raw = request(json!("text"));
        raw["safety_identifier"] = json!("é".repeat(count));
        let parsed: DecisionsRequest = serde_json::from_value(raw).unwrap();
        assert_eq!(parsed.validate().is_ok(), valid);
    }
}

#[test]
fn preserves_openai_empty_strings_and_does_not_apply_backend_option_limits() {
    let raw = json!({"model": "", "input": "", "questions": [
        {"type": "predicate", "instructions": "", "name": ""},
        {"type": "choice", "instructions": "", "choices": (0..27).map(|i| json!({"value": i.to_string()})).collect::<Vec<_>>()},
        {"type": "score", "instructions": "", "levels": (0..11).map(|i| json!({"label": i.to_string()})).collect::<Vec<_>>()}
    ]});
    let parsed: DecisionsRequest = serde_json::from_value(raw.clone()).unwrap();
    parsed.validate().unwrap();
    assert_eq!(serde_json::to_value(parsed).unwrap(), raw);
}

#[test]
fn required_fields_are_not_silently_defaulted() {
    let complete = request(json!("text"));
    for field in ["model", "input", "questions"] {
        let mut raw = complete.clone();
        raw.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<DecisionsRequest>(raw).is_err());
    }
    let usage = json!({"input_tokens": 1, "output_tokens": 0, "total_tokens": 1,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0}});
    for field in [
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "input_tokens_details",
        "output_tokens_details",
    ] {
        let mut raw_usage = usage.clone();
        raw_usage.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<DecisionResponse>(
            json!({"model": "m", "answers": [], "usage": raw_usage})
        )
        .is_err());
    }
    for field in ["cached_tokens", "cache_write_tokens"] {
        let mut raw_usage = usage.clone();
        raw_usage["input_tokens_details"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(serde_json::from_value::<DecisionResponse>(
            json!({"model": "m", "answers": [], "usage": raw_usage})
        )
        .is_err());
    }
}

#[test]
fn answer_names_must_be_present_even_when_null() {
    for mut raw in [
        json!({"type": "predicate", "name": null, "probability": 0.5}),
        json!({"type": "choice", "name": null, "choice": "yes", "confidence": 0.5, "probabilities": []}),
        json!({"type": "score", "name": null, "score": 0.5, "confidence": 0.5, "probabilities": []}),
        json!({"type": "refusal", "name": null}),
    ] {
        serde_json::from_value::<DecisionAnswer>(raw.clone()).unwrap();
        raw.as_object_mut().unwrap().remove("name");
        assert!(
            serde_json::from_value::<DecisionAnswer>(raw.clone()).is_err(),
            "accepted missing name in {raw}"
        );
    }
}

#[test]
fn validates_documented_text_field_maxima() {
    let maximum = "x".repeat(1_048_576);
    let too_long = format!("{maximum}x");
    let mut raw = request(json!("text"));
    raw["model"] = json!(maximum);
    let parsed: DecisionsRequest = serde_json::from_value(raw.clone()).unwrap();
    parsed.validate().unwrap();
    raw["model"] = json!(too_long);
    assert!(serde_json::from_value::<DecisionsRequest>(raw)
        .unwrap()
        .validate()
        .is_err());
    for question in [
        json!({"type": "predicate", "instructions": too_long}),
        json!({"type": "predicate", "instructions": "test", "name": too_long}),
        json!({"type": "choice", "instructions": "test", "choices": [{"value": true, "description": too_long}]}),
        json!({"type": "score", "instructions": "test", "levels": [{"label": too_long}]}),
        json!({"type": "score", "instructions": "test", "levels": [{"label": "ok", "description": too_long}]}),
    ] {
        let mut raw = request(json!("text"));
        raw["questions"] = json!([question]);
        assert!(serde_json::from_value::<DecisionsRequest>(raw)
            .unwrap()
            .validate()
            .is_err());
    }
    let mut raw = request(
        json!([{"role": "user", "content": [{"type": "input_text", "text": "x".repeat(10_485_761)}]}]),
    );
    assert!(serde_json::from_value::<DecisionsRequest>(raw.clone())
        .unwrap()
        .validate()
        .is_err());
    raw["input"][0]["content"][0]["text"] = json!("x".repeat(10_485_760));
    serde_json::from_value::<DecisionsRequest>(raw)
        .unwrap()
        .validate()
        .unwrap();
}

#[test]
fn validates_the_input_text_maximum_in_every_text_form() {
    let maximum = "x".repeat(10_485_760);
    let too_long = format!("{maximum}x");
    for (text, valid) in [(&maximum, true), (&too_long, false)] {
        for input in [json!(text), json!([{"role": "user", "content": text}])] {
            let parsed: DecisionsRequest = serde_json::from_value(request(input)).unwrap();
            assert_eq!(parsed.validate().is_ok(), valid);
        }
    }
}

#[test]
fn json_schema_distinguishes_optional_non_null_fields_from_required_nullable_names() {
    let choice = serde_json::to_value(schemars::schema_for!(DecisionChoice)).unwrap();
    assert_eq!(choice["properties"]["description"]["type"], json!("string"));
    assert!(!choice["required"]
        .as_array()
        .unwrap()
        .contains(&json!("description")));
    let questions = serde_json::to_value(schemars::schema_for!(DecisionQuestion)).unwrap();
    for variant in questions["oneOf"].as_array().unwrap() {
        assert_eq!(variant["properties"]["name"]["type"], json!("string"));
        assert!(!variant["required"]
            .as_array()
            .unwrap()
            .contains(&json!("name")));
    }
    let answers = serde_json::to_value(schemars::schema_for!(DecisionAnswer)).unwrap();
    for variant in answers["oneOf"].as_array().unwrap() {
        assert_eq!(
            variant["properties"]["name"]["type"],
            json!(["string", "null"])
        );
        assert!(variant["required"]
            .as_array()
            .unwrap()
            .contains(&json!("name")));
    }
}

#[test]
fn direct_deserializer_handles_tag_order_duplicates_escapes_and_all_paths() {
    for valid in [
        r#"{"model":"m","input":"hi","questions":[{"instructions":"q","x":1,"type":"predicate","y":2}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"choices":[1,2],"x":3,"type":"predicate","instructions":"q"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"\u0074ype":"predicate","\u0069nstructions":"q","choices":[1,2]}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"choices":[{"value":true}],"name":"c","type":"choice","instructions":"pick"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"levels":[{"label":"hi"}],"type":"score","instructions":"rate","x":1,"x":2}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"q"}],"k":1,"k":2}"#,
    ] {
        let from_str: DecisionsRequest = serde_json::from_str(valid).unwrap();
        let from_slice: DecisionsRequest = serde_json::from_slice(valid.as_bytes()).unwrap();
        let val: Value = serde_json::from_str(valid).unwrap();
        let from_val: DecisionsRequest = serde_json::from_value(val).unwrap();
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
                .block_on(ValidatedJson::<DecisionsRequest>::from_request(req, &()))
                .unwrap();
            assert_eq!(
                serde_json::to_string(&from_str).unwrap(),
                serde_json::to_string(&from_vj).unwrap(),
                "ValidatedJson wire order {valid}"
            );
        }
    }

    for invalid in [
        r#"{"model":"m","model":"n","input":"hi","questions":[{"type":"predicate","instructions":"q"}]}"#,
        r#"{"model":"m","safety_identifier":null,"safety_identifier":"s","input":"hi","questions":[{"type":"predicate","instructions":"q"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":"predicate","type":"predicate","instructions":"q"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":"predicate","type":"score","instructions":"q"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"instructions":"a","type":"predicate","instructions":"b"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"instructions":"a","name":null,"type":"predicate"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"instructions":"a"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":123,"instructions":"a"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"instructions":"a","type":"bogus"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":"choice","instructions":"pick"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":"score","instructions":"rate"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":123}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"choices":"bad","instructions":"pick","type":"choice"}]}"#,
        r#"{"model":"m","input":[{"bad":1}],"questions":[{"type":"predicate","instructions":"q"}]}"#,
        r#"{"model":"m","input":"hi","questions":[{"instructions":123,"type":"bogus"}]}"#,
    ] {
        assert!(
            serde_json::from_str::<DecisionsRequest>(invalid).is_err(),
            "str accepted {invalid}"
        );
        assert!(
            serde_json::from_slice::<DecisionsRequest>(invalid.as_bytes()).is_err(),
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
                rt.block_on(ValidatedJson::<DecisionsRequest>::from_request(req, &()))
                    .is_err(),
                "ValidatedJson accepted {invalid}"
            );
        }
    }
}

#[test]
fn validation_counts_unicode_scalars_and_collects_multi_field_errors() {
    for (id, ok) in [
        ("é".repeat(128), true),
        ("é".repeat(129), false),
        ("😀".repeat(128), true),
        ("😀".repeat(129), false),
    ] {
        let req: DecisionsRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "ok",
            "safety_identifier": id,
            "questions": [{"type": "predicate", "instructions": "q"}]
        }))
        .unwrap();
        assert_eq!(req.validate().is_ok(), ok);
    }

    let mut multi: DecisionsRequest = serde_json::from_value(json!({
        "model": "m",
        "safety_identifier": "x".repeat(129),
        "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "bad"}]}],
        "questions": [{"type": "predicate", "instructions": "q"}]
    }))
    .unwrap();
    multi.model = "m".repeat(1_048_577);
    let errs = multi.validate().unwrap_err();
    let fields = errs.field_errors();
    assert_eq!(fields["model"][0].code, "length");
    assert_eq!(fields["safety_identifier"][0].code, "length");
    assert_eq!(fields["input"][0].code, "invalid_image_url");
    assert!(!fields.contains_key("questions"));
}
