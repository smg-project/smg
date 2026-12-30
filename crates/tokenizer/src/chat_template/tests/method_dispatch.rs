//! Differential and direct-dispatch tests for `PreparedMap`, `OwnedMap`, and
//! `OwnedMessage` `Object::call_method` fast paths.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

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
                if a.kind() == ValueKind::Seq {
                    assert_eq!(a, b, "seq equality mismatch: {ctx}");
                    assert_eq!(
                        a.get_item(&Value::from(1)).unwrap(),
                        b.get_item(&Value::from(1)).unwrap(),
                        "index 1 mismatch: {ctx}"
                    );
                }
                assert_eq!(a.len(), b.len(), "len mismatch: {ctx}");
                assert_eq!(
                    a.get_item(&Value::from(0)).unwrap(),
                    b.get_item(&Value::from(0)).unwrap(),
                    "index 0 mismatch: {ctx}"
                );
                let va1: Vec<Value> = a.try_iter().unwrap().collect();
                let va2: Vec<Value> = a.try_iter().unwrap().collect();
                let vb: Vec<Value> = b.try_iter().unwrap().collect();
                assert_eq!(va1.len(), vb.len(), "iter len mismatch: {ctx}");
                assert_eq!(va2.len(), va1.len(), "second iter len mismatch: {ctx}");
                for (idx, ((x1, x2), y)) in va1.iter().zip(va2.iter()).zip(vb.iter()).enumerate() {
                    eval_result_eq(Ok(x1.clone()), Ok(y.clone()), &format!("{ctx}[{idx}]"));
                    eval_result_eq(
                        Ok(x2.clone()),
                        Ok(y.clone()),
                        &format!("{ctx} second[{idx}]"),
                    );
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

fn make_n_key_json(n: usize) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    if n >= 1 {
        map.insert("role".into(), json!("user"));
    }
    if n >= 2 {
        map.insert("extra".into(), json!(null));
    }
    for k in 2..n {
        map.insert(format!("k{k}"), json!(k));
    }
    serde_json::Value::Object(map)
}

#[test]
fn owned_map_and_message_call_method_matches_pycompat_over_10k_calls_each() {
    let env = Environment::new();
    let state = env.empty_state();

    let one_key = json!({"role": "assistant"});
    let two_key = json!({"role": "assistant", "extra": null});
    let two_static = json!({"role": "assistant", "content": "hi"});
    let three_key = json!({"role": "assistant", "content": "hi", "extra": null});
    let five_key = make_n_key_json(OWNED_MESSAGE_INLINE_MAX + 1);
    let map_16 = make_n_key_json(OWNED_MAP_LINEAR_MAX);
    let map_17 = make_n_key_json(OWNED_MAP_LINEAR_MAX + 1);

    let msg_0 = OwnedMessage::value(json!({}), WideOwnedMessage::Lazy);
    let msg_1 = OwnedMessage::value(one_key.clone(), WideOwnedMessage::Lazy);
    let msg_2 = OwnedMessage::value(two_key.clone(), WideOwnedMessage::Lazy);
    let msg_pair = OwnedMessage::value(two_static.clone(), WideOwnedMessage::Lazy);
    let msg_3 = OwnedMessage::value(three_key.clone(), WideOwnedMessage::Lazy);
    let msg_5 = OwnedMessage::value(five_key.clone(), WideOwnedMessage::Lazy);
    let msg_17_hashed = OwnedMessage::value(map_17.clone(), WideOwnedMessage::Hashed);
    let owned_map_0 = json_to_value(&json!({}));
    let owned_map_3 = json_to_value(&three_key);
    let owned_map_16 = json_to_value(&map_16);
    let val_map_17 = json_to_value(&map_17);
    let prep = PreparedTools::new(vec![three_key.clone()]);
    let prep_map = prep.value.try_iter().unwrap().next().unwrap();

    // Verify exact carrier representations at every inline/boxed and linear/hashed boundary.
    assert!(msg_0
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());
    assert!(msg_1
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());
    assert!(msg_2
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());
    assert!(msg_pair
        .downcast_object_ref::<OwnedMap>()
        .is_some_and(OwnedMap::is_static_pair));
    assert!(msg_3
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());
    assert!(msg_5
        .downcast_object_ref::<OwnedMessage<Box<[OnceLock<Value>]>>>()
        .is_some());
    assert!(msg_17_hashed
        .downcast_object_ref::<OwnedMessage<Box<[OnceLock<Value>]>>>()
        .is_none());
    assert!(owned_map_16.downcast_object_ref::<OwnedMap>().is_some());
    assert!(val_map_17.downcast_object_ref::<OwnedMap>().is_none());
    assert!(prep_map.downcast_object_ref::<PreparedMap>().is_some());

    // (label, value, direct_get, direct_items, direct_keys_values)
    let carriers: [(&str, Value, bool, bool, bool); 12] = [
        ("InlineMsg0", msg_0, true, false, false),
        ("InlineMsg1", msg_1, true, false, false),
        ("InlineMsg2", msg_2, true, false, false),
        ("StaticPairMsg", msg_pair, true, true, false),
        ("InlineMsg3", msg_3, true, false, false),
        ("BoxedMsg5", msg_5, true, false, false),
        ("HashedMsg17", msg_17_hashed, false, false, false),
        ("OwnedMap0", owned_map_0, true, true, false),
        ("OwnedMap3", owned_map_3, true, true, false),
        ("OwnedMap16", owned_map_16, true, true, false),
        ("ValueMap17", val_map_17, false, false, false),
        ("PreparedMap", prep_map, true, true, true),
    ];

    const KEYS: &[&str] = &[
        "role", "content", "extra", "k2", "k15", "k16", "missing", "",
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
            let (tag, value, dir_get, dir_items, dir_kv) =
                &carriers[(next_u64(&mut rng) as usize) % carriers.len()];
            let argc = match next_u64(&mut rng) % 10 {
                0..=1 => 0,
                2..=5 => 1,
                6..=8 => 2,
                _ => 3,
            };
            let args: Vec<Value> = (0..argc).map(|_| gen_arg(&mut rng)).collect();
            let expect_direct = match method {
                "get" => *dir_get,
                "items" => *dir_items && (!*dir_kv || args.is_empty()),
                "keys" | "values" => *dir_kv && args.is_empty(),
                _ => false,
            };
            let direct = value
                .as_object()
                .unwrap()
                .call_method(&state, method, &args);
            let is_unknown = matches!(&direct, Err(e) if e.kind() == ErrorKind::UnknownMethod);
            assert_eq!(
                !is_unknown, expect_direct,
                "dispatch expectation mismatch for {tag}.{method}#{i} args={args:?}"
            );
            let got = if is_unknown {
                python_method_callback(&state, value, method, &args)
            } else {
                direct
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
        "{% set it = m.items() %}{{ it | length }}|{{ it[0] is undefined }}|\
         {% for p in it %}{{ loop.length }}:{{ p | length }}:{{ p[0] }}={{ p[1] }}:{{ p | tojson }};{% endfor %}|\
         {% for k, v in it %}{{ k }}={{ v }};{% endfor %}",
    )
    .unwrap();
    let get_tmpl = env.get_template("get_only").unwrap();
    let items_tmpl = env.get_template("map_items").unwrap();

    let one_key = json!({"role": "user"});
    let two_key = json!({"role": "user", "extra": null});
    let three_key = json!({"role": "user", "content": "hi", "extra": null});
    let map_16 = make_n_key_json(OWNED_MAP_LINEAR_MAX);

    let msg_1 = OwnedMessage::value(one_key, WideOwnedMessage::Lazy);
    let msg_2 = OwnedMessage::value(two_key, WideOwnedMessage::Lazy);
    let msg_3 = OwnedMessage::value(three_key.clone(), WideOwnedMessage::Lazy);
    let msg_16 = OwnedMessage::value(map_16.clone(), WideOwnedMessage::Lazy);
    let prep = PreparedTools::new(vec![three_key.clone()]);
    let prep_map = prep.value.try_iter().unwrap().next().unwrap();

    assert!(msg_1
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());
    assert!(msg_2
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());

    // 1-key inline message lacks `"extra"`, so check its exact output separately.
    assert_eq!(
        get_tmpl
            .render(minijinja::context!(m => msg_1.clone()))
            .unwrap(),
        "user|d|True|True|True|False|num",
        "InlineMsg1"
    );

    for (label, obj) in [
        ("InlineMsg2", msg_2.clone()),
        ("BoxedMsg3", msg_3.clone()),
        ("BoxedMsg16", msg_16.clone()),
        ("OwnedMap3", json_to_value(&three_key)),
        ("OwnedMap16", json_to_value(&map_16)),
        ("PreparedMap", prep_map.clone()),
    ] {
        let out = get_tmpl.render(minijinja::context!(m => obj)).unwrap();
        assert_eq!(out, "user|d|True|True|True|True|num", "{label}");
    }

    let items_out = items_tmpl
        .render(minijinja::context!(m => json_to_value(&three_key)))
        .unwrap();
    let mut py_env = Environment::new();
    py_env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    py_env
        .add_template(
            "map_items",
            "{% set it = m.items() %}{{ it | length }}|{{ it[0] is undefined }}|\
             {% for p in it %}{{ loop.length }}:{{ p | length }}:{{ p[0] }}={{ p[1] }}:{{ p | tojson }};{% endfor %}|\
             {% for k, v in it %}{{ k }}={{ v }};{% endfor %}",
        )
        .unwrap();
    let py_items_out = py_env
        .get_template("map_items")
        .unwrap()
        .render(minijinja::context!(m => Value::from_serialize(&three_key)))
        .unwrap();
    assert_eq!(
        items_out, py_items_out,
        "OwnedMap3 items repeatability, len, loop.length, tojson, and pair indexing vs pycompat"
    );
    assert!(
        items_out.ends_with(
            "|3:2:role=user:[\"role\",\"user\"];3:2:content=hi:[\"content\",\"hi\"];3:2:extra=None:[\"extra\",null];|role=user;content=hi;extra=None;"
        ),
        "OwnedMap3 items body: {items_out}"
    );

    // Direct arity/kwargs/unknown-method parity without any unknown-method callback.
    let state = env.empty_state();
    let kw = Value::from(Kwargs::from_iter([("default", Value::from("d"))]));
    for (label, obj) in [
        ("InlineMsg1", msg_1),
        ("InlineMsg2", msg_2),
        ("BoxedMsg3", msg_3),
        ("BoxedMsg16", msg_16),
        ("OwnedMap3", json_to_value(&three_key)),
        ("PreparedMap", prep_map),
    ] {
        let o = obj.as_object().unwrap();
        let e0 = o.call_method(&state, "get", &[]).unwrap_err();
        assert_eq!(e0.kind(), ErrorKind::MissingArgument, "{label} get()");
        assert!(e0.detail().is_none(), "{label} get() detail");

        let e3 = o
            .call_method(
                &state,
                "get",
                &[Value::from("a"), Value::from("b"), Value::from("c")],
            )
            .unwrap_err();
        assert_eq!(e3.kind(), ErrorKind::TooManyArguments, "{label} get(3)");
        assert!(e3.detail().is_none(), "{label} get(3) detail");

        let e_kw3 = o
            .call_method(
                &state,
                "get",
                &[Value::from("a"), Value::from("b"), kw.clone()],
            )
            .unwrap_err();
        assert_eq!(
            e_kw3.kind(),
            ErrorKind::TooManyArguments,
            "{label} get(2+kw)"
        );

        // 1-arg and 2-arg kwargs match pycompat (`Ok(none)` and `Ok(kw)`).
        let r_kw1 = o
            .call_method(&state, "get", std::slice::from_ref(&kw))
            .unwrap();
        assert!(r_kw1.is_none(), "{label} get(kw)");
        let r_kw2 = o
            .call_method(&state, "get", &[Value::from("missing"), kw.clone()])
            .unwrap();
        assert_eq!(r_kw2, kw, "{label} get(missing, kw)");

        let eu = o.call_method(&state, "no_such_method", &[]).unwrap_err();
        assert_eq!(eu.kind(), ErrorKind::UnknownMethod, "{label} unknown");
        assert!(eu.detail().is_none(), "{label} unknown detail");

        if label != "PreparedMap" {
            for non_direct in ["keys", "values"] {
                let ek = o.call_method(&state, non_direct, &[]).unwrap_err();
                assert_eq!(ek.kind(), ErrorKind::UnknownMethod, "{label}.{non_direct}");
                assert!(ek.detail().is_none(), "{label}.{non_direct} detail");
            }
        }
        if label.contains("Msg") {
            let ei = o.call_method(&state, "items", &[]).unwrap_err();
            assert_eq!(ei.kind(), ErrorKind::UnknownMethod, "{label}.items");
            assert!(ei.detail().is_none(), "{label}.items detail");
        }
    }

    let owned_map = json_to_value(&three_key);
    for (alabel, bad_args) in [("pos", vec![Value::from(1)]), ("kw", vec![kw])] {
        let ei = owned_map
            .as_object()
            .unwrap()
            .call_method(&state, "items", &bad_args)
            .unwrap_err();
        assert_eq!(
            ei.kind(),
            ErrorKind::TooManyArguments,
            "OwnedMap.items({alabel})"
        );
        assert!(ei.detail().is_none(), "OwnedMap.items({alabel}) detail");
    }
}

#[test]
fn non_dispatched_and_unknown_methods_match_raw_pycompat() {
    let tmpl_src = "{% for m in messages %}\
        {{ m.get('role') }}|{{ m.keys() | list | tojson }}|{{ m.values() | list | tojson }}\
        |{{ m.items() | list | tojson }}|{{ m.nested.get('x') }}|{{ m.nested.items() | list | tojson }}\
        |{{ m.nested.keys() | list | tojson }}|{{ m.nested.values() | list | tojson }}\
        |{{ m.content.upper() }}|{{ m.content.startswith('a') }}|{{ m.content.endswith('2') }}\
        |{{ [1, 2, 1].count(1) }}\
        {% endfor %}";

    let fast_cb_calls = Arc::new(AtomicUsize::new(0));
    let raw_cb_calls = Arc::new(AtomicUsize::new(0));

    let mut fast_env = Environment::new();
    fast_env.add_template("t", tmpl_src).unwrap();
    let f_cnt = Arc::clone(&fast_cb_calls);
    fast_env.set_unknown_method_callback(move |state, value, method, args| {
        f_cnt.fetch_add(1, Ordering::Relaxed);
        python_method_callback(state, value, method, args)
    });

    let mut raw_env = Environment::new();
    raw_env.add_template("t", tmpl_src).unwrap();
    let r_cnt = Arc::clone(&raw_cb_calls);
    raw_env.set_unknown_method_callback(move |state, value, method, args| {
        r_cnt.fetch_add(1, Ordering::Relaxed);
        minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
    });

    let raw_msgs = vec![json!({
        "role": "user",
        "content": "abca\nline2",
        "nested": {"x": 1, "y": 2}
    })];
    let fast_msgs: Vec<Value> = raw_msgs
        .iter()
        .cloned()
        .map(|m| OwnedMessage::value(m, WideOwnedMessage::Lazy))
        .collect();
    let raw_serialized = Value::from_serialize(&raw_msgs);

    let fast_out = fast_env
        .get_template("t")
        .unwrap()
        .render(minijinja::context!(messages => fast_msgs))
        .unwrap();
    let raw_out = raw_env
        .get_template("t")
        .unwrap()
        .render(minijinja::context!(messages => raw_serialized))
        .unwrap();
    assert_eq!(fast_out, raw_out);
    // 12 method calls total; 3 (`m.get`, `m.nested.get`, `m.nested.items`) bypass the callback.
    assert_eq!(raw_cb_calls.load(Ordering::Relaxed), 12);
    assert_eq!(fast_cb_calls.load(Ordering::Relaxed), 9);

    // End-to-end ChatTemplateState::apply owned vs. borrowed across 1/2/3/16/17-key messages.
    let state = ChatTemplateState::new(Some(
        "{% for m in messages %}{{ m.get('role') }}:{{ m.get('extra', 'none') }}:{{ m.get('k16', 'no16') }}|{% endfor %}".to_owned(),
    ))
    .unwrap();
    let mixed_msgs = vec![
        json!({"role": "user"}),
        json!({"role": "assistant", "extra": null}),
        json!({"role": "user", "content": "hi", "extra": "v"}),
        make_n_key_json(OWNED_MAP_LINEAR_MAX),
        make_n_key_json(OWNED_MAP_LINEAR_MAX + 1),
    ];
    let borrowed = state
        .apply(&mixed_msgs, ChatTemplateParams::default())
        .unwrap();
    let owned_lazy = state
        .apply_messages(
            Cow::Owned(mixed_msgs.clone()),
            ChatTemplateParams::default(),
            WideOwnedMessage::Lazy,
        )
        .unwrap()
        .0;
    let owned_hashed = state
        .apply_messages(
            Cow::Owned(mixed_msgs),
            ChatTemplateParams::default(),
            WideOwnedMessage::Hashed,
        )
        .unwrap()
        .0;
    assert_eq!(owned_lazy, borrowed);
    assert_eq!(owned_hashed, borrowed);

    for bad in ["{{ 'abc'.no_such_method() }}", "{{ m.no_such_method() }}"] {
        let mut fe = Environment::new();
        fe.add_template("bad", bad).unwrap();
        fe.set_unknown_method_callback(python_method_callback);
        let mut re = Environment::new();
        re.add_template("bad", bad).unwrap();
        re.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        let m_json = json!({"role": "user"});
        let m_fast = OwnedMessage::value(m_json.clone(), WideOwnedMessage::Lazy);
        let m_raw = Value::from_serialize(&m_json);
        let ea = fe
            .get_template("bad")
            .unwrap()
            .render(minijinja::context!(m => m_fast))
            .unwrap_err();
        let eb = re
            .get_template("bad")
            .unwrap()
            .render(minijinja::context!(m => m_raw))
            .unwrap_err();
        assert_eq!(ea.kind(), eb.kind(), "{bad}");
        assert_eq!(ea.to_string(), eb.to_string(), "{bad}");
    }
}
