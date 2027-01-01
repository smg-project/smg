use serde_json::{json, Value};

use super::{coerce, coerce_argument};
use crate::{error::Taint, py};

fn reference_coerce_boolean(raw: &str) -> Value {
    match py::strip(raw).to_lowercase().as_str() {
        "true" | "1" => Value::Bool(true),
        "false" | "0" => Value::Bool(false),
        _ => Value::String(raw.to_owned()),
    }
}

#[test]
fn coerce_boolean_matches_lowercase_parity_across_cases_whitespace_and_non_ascii() {
    let bool_only = vec!["boolean".to_owned()];
    let inputs = [
        "true",
        "TRUE",
        "True",
        "tRuE",
        "  TrUe \t\n",
        "\u{00A0}True\u{2003}",
        "1",
        " 1 ",
        "\u{00A0}1\n",
        "false",
        "FALSE",
        "False",
        "fAlSe",
        "  FaLsE \r\n",
        "\u{2003}FALSE\u{00A0}",
        "0",
        " 0 ",
        "\t0\u{00A0}",
        "",
        "   ",
        "yes",
        "no",
        "2",
        "-1",
        "01",
        "+1",
        "truee",
        "fal",
        "ſtrue",
        "falſe",
        "K",
        "TRUE!",
        "真",
    ];
    for raw in inputs {
        let mut taint: Taint = None;
        let actual = coerce(raw, &bool_only, &mut taint).expect("boolean coercion never errors");
        assert_eq!(actual, reference_coerce_boolean(raw), "raw={raw:?}");
        assert_eq!(taint, None, "raw={raw:?}");
    }

    let bool_then_int = vec!["boolean".to_owned(), "integer".to_owned()];
    let mut taint = None;
    assert_eq!(
        coerce("1", &bool_then_int, &mut taint).unwrap(),
        json!(true)
    );
    assert_eq!(coerce("2", &bool_then_int, &mut taint).unwrap(), json!(2));

    let int_then_bool = vec!["integer".to_owned(), "boolean".to_owned()];
    assert_eq!(coerce("1", &int_then_bool, &mut taint).unwrap(), json!(1));
    assert_eq!(
        coerce("TRUE", &int_then_bool, &mut taint).unwrap(),
        json!(true)
    );

    let bool_then_null = vec!["boolean".to_owned(), "null".to_owned()];
    assert_eq!(
        coerce("False", &bool_then_null, &mut taint).unwrap(),
        json!(false)
    );
    assert_eq!(
        coerce("null", &bool_then_null, &mut taint).unwrap(),
        Value::Null
    );

    let bool_then_num = vec!["boolean".to_owned(), "number".to_owned()];
    assert_eq!(
        coerce("1.5", &bool_then_num, &mut taint).unwrap(),
        json!(1.5)
    );
}

#[test]
fn coerce_argument_handles_scalar_and_array_booleans() {
    let bool_only = vec!["boolean".to_owned()];
    let mut taint: Taint = None;

    let mut scalar = json!("  TrUe ");
    coerce_argument(&mut scalar, &bool_only, &mut taint).unwrap();
    assert_eq!(scalar, json!(true));

    let mut zero = json!(" 0 ");
    coerce_argument(&mut zero, &bool_only, &mut taint).unwrap();
    assert_eq!(zero, json!(false));

    let mut non_bool = json!("yes");
    coerce_argument(&mut non_bool, &bool_only, &mut taint).unwrap();
    assert_eq!(non_bool, json!("yes"));

    let mut items = json!(["True", "0", "FALSE", "1", "maybe"]);
    coerce_argument(&mut items, &bool_only, &mut taint).unwrap();
    assert_eq!(items, json!([true, false, false, true, "maybe"]));

    let array_and_bool = vec!["array".to_owned(), "boolean".to_owned()];
    let mut keep_array = json!(["True", "0"]);
    coerce_argument(&mut keep_array, &array_and_bool, &mut taint).unwrap();
    assert_eq!(keep_array, json!(["True", "0"]));
    assert_eq!(taint, None);
}
