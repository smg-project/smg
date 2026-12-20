use std::sync::Arc;

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::{AppliedSpec, BindingSpec, PolicySpec, MANUAL_SESSION_HEADER},
    engine::{
        in_process::{
            lists::PublishedList,
            request::{HeaderRead, PlaceRequest},
            InProcess, WorkerLists,
        },
        view::Phase,
    },
};

fn padded(len: usize, shift: usize, salt: u8) -> Vec<u8> {
    let mut buf = vec![salt; shift];
    buf.extend((0..len).map(|i| b'a' + (i % 26) as u8));
    buf.push(!salt);
    buf
}

#[test]
fn every_length_up_to_64_matches_slice_equality() {
    for len in 0..=64_usize {
        for shift in 0..8_usize {
            let first = padded(len, shift, 0x11);
            let mut second = padded(len, shift, 0xee);
            let range = shift..shift + len;
            let a = &first[range.clone()];
            assert!(bytes_eq(a, &second[range.clone()]), "eq {len}@{shift}");
            assert!(
                outlined_bytes(a, &second[range.clone()]),
                "outline eq {len}@{shift}"
            );
            let a_str = std::str::from_utf8(a).expect("ascii");
            let b_str = std::str::from_utf8(&second[range.clone()]).expect("ascii");
            assert!(eq(a_str, b_str));
            assert!(outlined(a_str, b_str));

            for at in 0..len {
                for flipped in [a[at] ^ 0x01, a[at] ^ 0x80, 0x00, 0xff] {
                    if flipped == a[at] {
                        continue;
                    }
                    second[shift + at] = flipped;
                    let b = &second[range.clone()];
                    assert!(!bytes_eq(a, b), "ne {len}@{shift} idx {at}");
                    assert!(!bytes_eq(b, a), "ne rev {len}@{shift} idx {at}");
                    assert!(!outlined_bytes(a, b), "outline ne {len}@{shift} idx {at}");
                    assert!(
                        !outlined_bytes(b, a),
                        "outline ne rev {len}@{shift} idx {at}"
                    );
                }
                second[shift + at] = a[at];
            }
        }
        let a: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
        for other_len in [0, len.saturating_sub(1), len + 1, 64] {
            if other_len == len {
                continue;
            }
            let b: Vec<u8> = (0..other_len).map(|i| b'a' + (i % 26) as u8).collect();
            assert!(!bytes_eq(&a, &b), "len {len} vs {other_len}");
            assert!(!outlined_bytes(&a, &b), "outline {len} vs {other_len}");
        }
    }
}

#[test]
fn utf8_and_case_sensitivity() {
    let cases = [
        ("a", "A"),
        ("ab", "aB"),
        ("abcd", "Abcd"),
        ("bench-model", "Bench-model"),
        ("bench-model", "bench-Model"),
        ("x-smg-routing-key", "X-smg-routing-key"),
        ("x-smg-routing-key", "x-smg-routing-keY"),
        (
            "meta-llama/Llama-3.1-8B-Instruct-long",
            "meta-llama/Llama-3.1-8B-instruct-long",
        ),
        ("é", "è"),
        ("αβγδεζηθ", "αβγδεζηι"),
        ("🚀model-name", "🚀model-namf"),
        ("model-🚀-padding-17bytes", "model-🛸-padding-17bytes"),
        (
            "utf8-longer-than-thirty-two-bytes-αβγδεζηθ",
            "utf8-longer-than-thirty-two-bytes-αβγδεζηι",
        ),
    ];
    for (a, b) in cases {
        assert!(eq(a, a), "self eq {a}");
        assert!(outlined(a, a), "outline self eq {a}");
        assert!(!eq(a, b), "ne {a} vs {b}");
        assert!(!eq(b, a), "ne rev {b} vs {a}");
        assert!(!outlined(a, b), "outline ne {a} vs {b}");
        assert!(!outlined(b, a), "outline ne rev {b} vs {a}");
    }
}

fn two_model_engine(first: &str, second: &str) -> &'static InProcess {
    let mut doc = PolicySpec::preset("round_robin").expect("round_robin preset");
    let pass = PolicySpec::preset("passthrough").expect("passthrough preset");
    doc.profiles
        .insert("second".to_owned(), pass.profiles["passthrough"].clone());
    doc.bindings[0].matcher.model = first.to_owned();
    let mut other = BindingSpec::default();
    other.matcher.model = second.to_owned();
    other.profile = Some("second".into());
    doc.bindings.push(other);
    let spec = AppliedSpec::validate(&doc).expect("valid two-model spec");
    Box::leak(Box::new(InProcess::new(spec)))
}

#[test]
fn another_model_takes_its_own_path_on_the_same_list() {
    let pool: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|i| ready_worker(&format!("http://w{i}:8000"), "m"))
        .collect();
    let pairs = [
        ("a", "b"),
        ("ab", "ac"),
        ("abc", "axc"),
        ("m-04", "m-05"),
        ("model-7", "modxl-7"),
        ("model-08", "modxl-08"),
        ("bench-model", "bench-modex"),
        ("bench-model", "bexch-model"),
        ("model-len-16-aaa", "model-len-16-aab"),
        ("model-len-17-aaaa", "model-len-17-aaab"),
        ("model-len-17-aaaa", "model-lxn-17-aaaa"),
        (
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.1-8B-Instrucx",
        ),
        (
            "longer-than-thirty-two-bytes-model-a",
            "longer-than-thirty-two-bytes-model-b",
        ),
        ("bench-model", "bench-model-2"),
    ];
    for (first, second) in pairs {
        let engine = two_model_engine(first, second);
        let list = PublishedList::new(Arc::clone(&pool));
        let lent = list.lent();
        let req_a = PlaceRequest::of(first, WorkerLists::Single(lent));
        let placed_a = engine.place(&req_a).expect("first model places");
        assert_eq!(placed_a.profile, "round_robin", "{first} vs {second}");

        let req_b = PlaceRequest::of(second, WorkerLists::Single(lent));
        let placed_b = engine.place(&req_b).expect("second model places");
        assert_eq!(placed_b.profile, "second", "{first} vs {second}");
        assert_eq!(
            engine
                .in_force()
                .spec
                .engine()
                .binding_position(second, Phase::Single),
            Some(1)
        );
    }
}

#[test]
fn header_slice_lookup_matches_exact_name_only() {
    let headers = [(MANUAL_SESSION_HEADER, "val-1"), ("x-short", "val-2")];
    assert_eq!(headers.header(MANUAL_SESSION_HEADER), Some(&b"val-1"[..]));
    assert_eq!(headers.header("x-short"), Some(&b"val-2"[..]));
    assert_eq!(headers.header("X-smg-routing-key"), None);
    assert_eq!(headers.header("x-smg-routing-kez"), None);
    assert_eq!(headers.header("x-smg-routing-key-extra"), None);
    assert_eq!(headers.header("x-shor"), None);
}
