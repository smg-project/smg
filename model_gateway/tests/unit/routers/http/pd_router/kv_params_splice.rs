//! The decode side of a connector handoff takes the params the prefill
//! returned as its last field by a splice. For a side the router serialized,
//! as it came out of the request or rewritten with the canonical model, the
//! splice writes the bytes a parse, an insert and a write of that side make.

use bytes::Bytes;
use serde_json::{json, value::RawValue, Value};

use super::{PDRouter, RawBody};

fn params() -> Box<RawValue> {
    RawValue::from_string(
        r#"{"do_remote_prefill":true,"remote_block_ids":[1,2,3],"remote_host":"10.0.0.2","remote_port":5600}"#
            .to_owned(),
    )
    .unwrap()
}

fn parsed_inserted_written(side: &[u8]) -> Vec<u8> {
    let mut body = RawBody::parse(side).unwrap();
    body.insert("kv_transfer_params", params());
    body.to_bytes(Some(side.len())).unwrap()
}

/// The two sides an attempt hands down: the body as serialized, and the
/// body written again where the model rewrite changed it.
fn sides(body: &Value) -> [Vec<u8>; 2] {
    let serialized = serde_json::to_vec(body).unwrap();
    let mut rewritten = RawBody::parse(&serialized).unwrap();
    rewritten.set_model(RawValue::from_string(r#""canonical""#.to_owned()).unwrap());
    let rewritten = rewritten.to_bytes(None).unwrap();
    [serialized, rewritten]
}

#[test]
fn the_spliced_params_read_as_the_parsed_side_writes_them() {
    let bodies = [
        json!({}),
        json!({"model": "m"}),
        json!({
            "model": "m",
            "messages": [{"role": "user", "content": "a \"quoted\"\nline \u{e9} \u{1}"}],
            "stream": true,
            "n": 1
        }),
        json!({
            "text": "x",
            "sampling_params": {"max_new_tokens": 1, "stop": ["\n"]},
            "rid": "r-1",
            "a key \"with\" escapes\t": [1.5, null, false]
        }),
    ];
    for body in &bodies {
        for side in sides(body) {
            assert_eq!(
                PDRouter::append_kv_transfer_params(&side, &params()),
                parsed_inserted_written(&side),
                "side {}",
                String::from_utf8_lossy(&side)
            );
        }
    }
}

/// A side that states the params already, or that holds a byte behind its
/// closing brace, is parsed instead: the field goes out once, as a parse, an
/// insert and a write of that side make it.
#[test]
fn a_side_the_splice_does_not_fit_is_parsed_and_written() {
    let stated = serde_json::to_vec(&json!({
        "model": "m",
        "kv_transfer_params": {"remote_host": "client-chosen"},
        "stream": true
    }))
    .unwrap();
    let trailed = b"{\"model\":\"m\",\"stream\":true}\n".to_vec();
    for (side, holds_kv_params) in [(stated, true), (trailed, false)] {
        let out = PDRouter::decode_side_with_params(
            Bytes::from(side.clone()),
            Some(params()),
            holds_kv_params,
        )
        .unwrap();
        assert_eq!(
            out.as_ref(),
            parsed_inserted_written(&side).as_slice(),
            "side {}",
            String::from_utf8_lossy(&side)
        );
    }
}
