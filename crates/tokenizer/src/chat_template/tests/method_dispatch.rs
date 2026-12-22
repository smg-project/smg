//! Differential and direct-dispatch tests for `OwnedMap` and `OwnedMessage`
//! `Object::call_method` fast paths.

use serde_json::json;

use super::*;

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn eval_result_eq(
    got: std::result::Result<Value, MinijinjaError>,
    want: std::result::Result<Value, MinijinjaError>,
    ctx: &str,
) {
    match (got, want) {
        (Ok(a), Ok(b)) => {
            assert_eq!(a.kind(), b.kind(), "kind mismatch: {ctx}");
            assert_eq!(a.is_safe(), b.is_safe(), "is_safe mismatch: {ctx}");
            if matches!(a.kind(), ValueKind::Iterable | ValueKind::Seq) {
                let va: Vec<Value> = a.try_iter().unwrap().collect();
                let vb: Vec<Value> = b.try_iter().unwrap().collect();
                assert_eq!(va.len(), vb.len(), "iter len mismatch: {ctx}");
                for (x, y) in va.iter().zip(vb.iter()) {
                    assert_eq!(x, y, "iter elem mismatch: {ctx}");
                    assert_eq!(x.is_safe(), y.is_safe(), "iter elem is_safe: {ctx}");
                }
            } else {
                assert_eq!(a, b, "value mismatch: {ctx}");
            }
        }
        (Err(a), Err(b)) => {
            assert_eq!(a.kind(), b.kind(), "err kind mismatch: {ctx}");
            assert_eq!(a.to_string(), b.to_string(), "err msg mismatch: {ctx}");
        }
        (a, b) => panic!("ok/err mismatch ({ctx}): got={a:?} want={b:?}"),
    }
}

#[test]
fn owned_map_and_message_call_method_matches_pycompat_over_10k_calls_each() {
    let env = Environment::new();
    let state = env.empty_state();

    let small_json = json!({
        "role": "assistant",
        "content": "hello",
        "extra": null,
        "count": 3,
        "nested": {"type": "text", "text": "body"},
    });
    let mut wide_map = serde_json::Map::new();
    wide_map.insert("role".into(), json!("user"));
    wide_map.insert("content".into(), json!("wide_body"));
    for k in 0..8 {
        wide_map.insert(format!("k{k}"), json!(k));
    }
    let wide_json = serde_json::Value::Object(wide_map);

    let carriers = [
        (
            "InlineOwnedMessage",
            OwnedMessage::value(small_json.clone(), WideOwnedMessage::Lazy),
        ),
        (
            "BoxedOwnedMessage",
            OwnedMessage::value(wide_json.clone(), WideOwnedMessage::Lazy),
        ),
        ("OwnedMap", json_to_value(&small_json)),
        ("WideOwnedMap", json_to_value(&wide_json)),
        (
            "EmptyOwnedMessage",
            OwnedMessage::value(json!({}), WideOwnedMessage::Lazy),
        ),
        ("EmptyOwnedMap", json_to_value(&json!({}))),
    ];

    const KEYS: &[&str] = &[
        "role", "content", "extra", "count", "nested", "k0", "k7", "missing", "",
    ];
    let gen_arg = |rng: &mut u64| -> Value {
        match next_u64(rng) % 10 {
            0..=4 => Value::from(KEYS[(next_u64(rng) as usize) % KEYS.len()]),
            5 => Value::from(()),
            6 => Value::UNDEFINED,
            7 => Value::from(42),
            8 => Value::from(Kwargs::from_iter([("default", Value::from("d"))])),
            _ => Value::from("fallback"),
        }
    };

    let mut rng = 0x1F2E_3D4C_5B6A_7988u64;
    for method in ["get", "items", "keys", "values", "no_such_method"] {
        for i in 0..10_000usize {
            let (tag, value) = &carriers[(next_u64(&mut rng) as usize) % carriers.len()];
            let argc = match next_u64(&mut rng) % 10 {
                0..=1 => 0,
                2..=5 => 1,
                6..=8 => 2,
                _ => 3,
            };
            let args: Vec<Value> = (0..argc).map(|_| gen_arg(&mut rng)).collect();
            let direct = value
                .as_object()
                .unwrap()
                .call_method(&state, method, &args);
            let got = match direct {
                Err(err) if err.kind() == ErrorKind::UnknownMethod => {
                    python_method_callback(&state, value, method, &args)
                }
                other => other,
            };
            let want =
                minijinja_contrib::pycompat::unknown_method_callback(&state, value, method, &args);
            eval_result_eq(got, want, &format!("{tag}.{method}#{i} args={args:?}"));
        }
    }
}

#[test]
fn owned_maps_answer_direct_methods_without_unknown_method_callback() {
    let mut env = Environment::new();
    env.add_template(
        "get_only",
        "{{ m.get('role') }}|{{ m.get('missing', 'd') }}|{{ m.get('missing', undef) is none }}\
         |{{ m.get('missing', none) is none }}|{{ m.get('missing') is none }}\
         |{{ m.get('extra', 'd') is none }}|{{ m.get(123, 'num') }}",
    )
    .unwrap();
    env.add_template(
        "map_items",
        "{% for k, v in m.items() %}{{ k }}={{ v }};{% endfor %}",
    )
    .unwrap();
    let get_tmpl = env.get_template("get_only").unwrap();
    let items_tmpl = env.get_template("map_items").unwrap();

    let small = json!({"role": "user", "content": "hi", "extra": null});
    let mut wide = serde_json::Map::new();
    wide.insert("role".into(), json!("user"));
    wide.insert("extra".into(), json!(null));
    for k in 0..8 {
        wide.insert(format!("k{k}"), json!(k));
    }
    let wide_val = serde_json::Value::Object(wide);

    for obj in [
        OwnedMessage::value(small.clone(), WideOwnedMessage::Lazy),
        OwnedMessage::value(wide_val.clone(), WideOwnedMessage::Lazy),
        json_to_value(&small),
        json_to_value(&wide_val),
    ] {
        let out = get_tmpl.render(minijinja::context!(m => obj)).unwrap();
        assert_eq!(out, "user|d|True|True|True|True|num");
    }

    let items_out = items_tmpl
        .render(minijinja::context!(m => json_to_value(&small)))
        .unwrap();
    assert_eq!(items_out, "role=user;content=hi;extra=None;");

    // Wrong arity, kwargs, and unknown methods raise exact ErrorKind directly without callback.
    let state = env.empty_state();
    for obj in [
        OwnedMessage::value(small.clone(), WideOwnedMessage::Lazy),
        OwnedMessage::value(wide_val.clone(), WideOwnedMessage::Lazy),
        json_to_value(&small),
    ] {
        let o = obj.as_object().unwrap();
        assert_eq!(
            o.call_method(&state, "get", &[]).unwrap_err().kind(),
            ErrorKind::MissingArgument
        );
        assert_eq!(
            o.call_method(
                &state,
                "get",
                &[Value::from("a"), Value::from("b"), Value::from("c")]
            )
            .unwrap_err()
            .kind(),
            ErrorKind::TooManyArguments
        );
        assert_eq!(
            o.call_method(&state, "no_such_method", &[])
                .unwrap_err()
                .kind(),
            ErrorKind::UnknownMethod
        );
    }
    let owned_map = json_to_value(&small);
    assert_eq!(
        owned_map
            .as_object()
            .unwrap()
            .call_method(&state, "items", &[Value::from(1)])
            .unwrap_err()
            .kind(),
        ErrorKind::TooManyArguments
    );
}

#[test]
fn non_dispatched_and_unknown_methods_match_raw_pycompat() {
    let tmpl_src = "{% for m in messages %}\
        {{ m.get('role') }}|{{ m.keys() | list | join(',') }}|{{ m.values() | list | length }}\
        |{{ m.items() | list | length }}|{{ m.nested.items() | list | length }}\
        |{{ m.content.upper() }}|{{ m.content.startswith('a') }}|{{ m.content.endswith('2') }}\
        |{{ [1, 2, 1].count(1) }}\
        {% endfor %}";
    let mut fast_env = Environment::new();
    fast_env.add_template("t", tmpl_src).unwrap();
    fast_env.set_unknown_method_callback(python_method_callback);

    let mut raw_env = Environment::new();
    raw_env.add_template("t", tmpl_src).unwrap();
    raw_env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

    let msgs = vec![OwnedMessage::value(
        json!({"role": "user", "content": "abca\nline2", "nested": {"x": 1, "y": 2}}),
        WideOwnedMessage::Lazy,
    )];
    let ctx = minijinja::context!(messages => msgs);
    assert_eq!(
        fast_env.get_template("t").unwrap().render(&ctx).unwrap(),
        raw_env.get_template("t").unwrap().render(&ctx).unwrap(),
    );

    for bad in ["{{ 'abc'.no_such_method() }}", "{{ m.no_such_method() }}"] {
        let mut fe = Environment::new();
        fe.add_template("bad", bad).unwrap();
        fe.set_unknown_method_callback(python_method_callback);
        let mut re = Environment::new();
        re.add_template("bad", bad).unwrap();
        re.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        let m = OwnedMessage::value(json!({"role": "user"}), WideOwnedMessage::Lazy);
        let ea = fe
            .get_template("bad")
            .unwrap()
            .render(minijinja::context!(m => m.clone()))
            .unwrap_err();
        let eb = re
            .get_template("bad")
            .unwrap()
            .render(minijinja::context!(m => m))
            .unwrap_err();
        assert_eq!(ea.kind(), eb.kind());
        assert_eq!(ea.to_string(), eb.to_string());
    }
}
