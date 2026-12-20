//! The embeddings types against the public API's shape.

use openai_protocol::{
    classify::ClassifyRequest,
    embedding::{EmbeddingRequest, EmbeddingResponse},
};
use serde_json::{json, Value};
use validator::{Validate, ValidateArgs};

/// The public API's embeddings usage has `prompt_tokens` and `total_tokens`
/// only. An answer written that way parses, with no completion tokens, and its
/// usage is written back with `completion_tokens: 0`, as the gateway writes
/// its own.
#[test]
fn an_embeddings_usage_without_completion_tokens_parses() {
    let answer: EmbeddingResponse = serde_json::from_value(json!({
        "object": "list",
        "data": [{"object": "embedding", "embedding": [0.5, -0.25], "index": 0}],
        "model": "m",
        "usage": {"prompt_tokens": 3, "total_tokens": 3}
    }))
    .expect("the public API's embeddings answer parses");
    assert_eq!(answer.usage.completion_tokens, 0);
    assert_eq!(
        serde_json::to_value(&answer.usage).unwrap(),
        json!({"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}),
        "a usage is written as before"
    );
}

#[test]
fn embedding_request_custom_deserialize_and_validate_cover_all_fields_and_errors() {
    let full = r#"{
        "z_ext": 1,
        "a_ext": "keep",
        "z_ext": 2,
        "rid": "rid-1",
        "dimensions": 128,
        "user": "u-1",
        "encoding_format": "base64",
        "input": ["alpha", "beta"],
        "model": "emb-m"
    }"#;
    let req: EmbeddingRequest = serde_json::from_str(full).expect("full embedding request parses");
    assert_eq!(req.model, "emb-m");
    assert_eq!(req.input, json!(["alpha", "beta"]));
    assert_eq!(req.encoding_format.as_deref(), Some("base64"));
    assert_eq!(req.user.as_deref(), Some("u-1"));
    assert_eq!(req.dimensions, Some(128));
    assert_eq!(req.rid.as_deref(), Some("rid-1"));
    let keys: Vec<&str> = req.other.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["z_ext", "a_ext"]);
    assert_eq!(req.other["z_ext"], json!(2));
    assert_eq!(req.other["a_ext"], json!("keep"));
    assert!(req.validate().is_ok());
    assert!(req.validate_with_args(()).is_ok());

    let from_val: EmbeddingRequest =
        serde_json::from_value(serde_json::from_str::<Value>(full).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_string(&from_val).unwrap(),
        serde_json::to_string(&req).unwrap()
    );

    let nulls: EmbeddingRequest = serde_json::from_str(
        r#"{"\u006dodel":"m","\u0069nput":"hi","encoding_format":null,"user":null,"dimensions":null,"rid":null}"#,
    )
    .expect("null optionals and escaped keys parse");
    assert_eq!(nulls.model, "m");
    assert_eq!(nulls.input, json!("hi"));
    assert_eq!(nulls.encoding_format, None);
    assert_eq!(nulls.user, None);
    assert_eq!(nulls.dimensions, None);
    assert_eq!(nulls.rid, None);
    assert!(nulls.other.is_empty());
    assert!(nulls.validate().is_ok());
    assert!(nulls.validate_with_args(()).is_ok());

    for input_json in [
        r#""hello""#,
        r#"["a","b"]"#,
        "[1,2,3]",
        "[[1,2],[3]]",
        r#"[{"text":"a"}]"#,
    ] {
        let body = format!(r#"{{"model":"m","input":{input_json}}}"#);
        let parsed: EmbeddingRequest = serde_json::from_str(&body).unwrap();
        assert!(parsed.validate().is_ok(), "{body}");
        assert!(parsed.validate_with_args(()).is_ok(), "{body}");
    }

    let both_bad: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"m","input":"","dimensions":0}"#).unwrap();
    let errs = both_bad
        .validate()
        .expect_err("empty input and dims 0 fail");
    let errs_args = both_bad
        .validate_with_args(())
        .expect_err("validate_with_args matches validate");
    assert_eq!(errs.field_errors(), errs_args.field_errors());
    let fields = errs.field_errors();
    assert_eq!(fields["input"][0].code.as_ref(), "empty_input");
    assert_eq!(fields["input"][0].params["value"], json!(""));
    assert_eq!(fields["dimensions"][0].code.as_ref(), "range");
    assert_eq!(fields["dimensions"][0].params["min"], json!(1));
    assert_eq!(fields["dimensions"][0].params["value"], json!(0));

    for (body, expected) in [
        ("{}", "missing field `model`"),
        (r#"{"model":"m"}"#, "missing field `input`"),
        (r#"{"user":"u","model":"m"}"#, "missing field `input`"),
        (r#"{"user":"u"}"#, "missing field `model`"),
        (r#"["m","hi"]"#, "expected struct EmbeddingRequest"),
        ("123", "expected struct EmbeddingRequest"),
        (
            r#"{"model":"m","model":"m2","input":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","user":"u","model":"m2","input":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","input":"a","input":"b"}"#,
            "duplicate field `input`",
        ),
        (
            r#"{"model":"m","input":null,"user":"u","input":"b"}"#,
            "duplicate field `input`",
        ),
        (
            r#"{"model":"m","input":"hi","encoding_format":null,"encoding_format":"float"}"#,
            "duplicate field `encoding_format`",
        ),
        (
            r#"{"model":"m","input":"hi","encoding_format":null,"user":"u","encoding_format":"float"}"#,
            "duplicate field `encoding_format`",
        ),
        (
            r#"{"model":"m","input":"hi","dimensions":null,"dimensions":4}"#,
            "duplicate field `dimensions`",
        ),
        (
            r#"{"model":"m","input":"hi","user":null,"user":"u"}"#,
            "duplicate field `user`",
        ),
        (
            r#"{"model":"m","input":"hi","rid":null,"rid":"r"}"#,
            "duplicate field `rid`",
        ),
    ] {
        let err = serde_json::from_str::<EmbeddingRequest>(body)
            .expect_err(body)
            .to_string();
        assert!(err.contains(expected), "{body}: {err}");
    }
}

#[test]
fn classify_request_custom_deserialize_and_validate_cover_all_fields_and_errors() {
    let full = r#"{
        "z_ext": true,
        "a_ext": 7,
        "z_ext": false,
        "priority": -3,
        "rid": "r-9",
        "user": "u-9",
        "input": ["good", "bad"],
        "model": "cls-m"
    }"#;
    let req: ClassifyRequest = serde_json::from_str(full).expect("full classify request parses");
    assert_eq!(req.model, "cls-m");
    assert_eq!(req.input, json!(["good", "bad"]));
    assert_eq!(req.user.as_deref(), Some("u-9"));
    assert_eq!(req.rid.as_deref(), Some("r-9"));
    assert_eq!(req.priority, Some(-3));
    let keys: Vec<&str> = req.other.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["z_ext", "a_ext"]);
    assert_eq!(req.other["z_ext"], json!(false));
    assert_eq!(req.other["a_ext"], json!(7));
    assert!(req.validate().is_ok());
    assert!(req.validate_with_args(()).is_ok());

    let from_val: ClassifyRequest =
        serde_json::from_value(serde_json::from_str::<Value>(full).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_string(&from_val).unwrap(),
        serde_json::to_string(&req).unwrap()
    );

    let bad: ClassifyRequest =
        serde_json::from_str(r#"{"model":"m","input":[{"text":"a"}]}"#).unwrap();
    let errs = bad
        .validate()
        .expect_err("object array refused on classify");
    let errs_args = bad
        .validate_with_args(())
        .expect_err("validate_with_args matches validate");
    assert_eq!(errs.field_errors(), errs_args.field_errors());
    assert_eq!(
        errs.field_errors()["input"][0].code.as_ref(),
        "invalid_type"
    );
    assert_eq!(
        errs.field_errors()["input"][0].params["value"],
        json!([{"text": "a"}])
    );

    for (body, expected) in [
        ("{}", "missing field `model`"),
        (r#"{"model":"m"}"#, "missing field `input`"),
        (r#"{"priority":1,"model":"m"}"#, "missing field `input`"),
        (r#"["m","hi"]"#, "expected struct ClassifyRequest"),
        (
            r#"{"model":"m","priority":1,"model":"m2","input":"hi"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","input":"a","priority":1,"input":"b"}"#,
            "duplicate field `input`",
        ),
        (
            r#"{"model":"m","input":"hi","user":null,"user":"u"}"#,
            "duplicate field `user`",
        ),
        (
            r#"{"model":"m","input":"hi","rid":null,"rid":"r"}"#,
            "duplicate field `rid`",
        ),
        (
            r#"{"model":"m","input":"hi","priority":null,"priority":2}"#,
            "duplicate field `priority`",
        ),
    ] {
        let err = serde_json::from_str::<ClassifyRequest>(body)
            .expect_err(body)
            .to_string();
        assert!(err.contains(expected), "{body}: {err}");
    }
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn embedding_and_classify_validated_json_preserve_error_envelopes() {
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    async fn extract_err<T>(body: &'static str) -> (StatusCode, Value)
    where
        T: serde::de::DeserializeOwned
            + Validate
            + openai_protocol::validated::Normalizable
            + Send
            + 'static,
    {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = ValidatedJson::<T>::from_request(req, &())
            .await
            .err()
            .expect("request should be refused");
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    let (status, err) =
        extract_err::<EmbeddingRequest>(r#"{"model":"m","input":"hi","dimensions":0}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "dimensions");
    assert_eq!(err["error"]["code"], "integer_below_min_value");

    let (status, err) =
        extract_err::<EmbeddingRequest>(r#"{"model":"m","input":"hi","dimensions":"bad"}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "dimensions");
    assert_eq!(err["error"]["code"], "invalid_type");

    let (status, err) = extract_err::<ClassifyRequest>(r#"{"model":"m","input":""}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "input");
    assert_eq!(err["error"]["code"], "empty_input");

    let (status, err) =
        extract_err::<ClassifyRequest>(r#"{"model":"m","input":"hi","priority":"bad"}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["param"], "priority");
    assert_eq!(err["error"]["code"], "invalid_type");
}
