use super::{Abi, PluginSpec};

#[test]
fn the_abi_range_is_one_major_from_the_floor_to_the_supported_minor() {
    assert!(Abi::V1_3.accepted());
    assert!(!Abi { major: 2, minor: 2 }.accepted());
    assert!(!Abi { major: 1, minor: 0 }.accepted());
    assert!(!Abi::V1_1.accepted());
    assert!(!Abi::V1_2.accepted());
    assert_eq!(Abi::accepted_range(), "1.3");
    assert!(!Abi {
        major: 1,
        minor: Abi::SUPPORTED_MINOR + 1
    }
    .accepted());
    assert_eq!(Abi::parse("1.3.0"), Some(Abi::V1_3));
    assert_eq!(Abi::parse("1.2.0"), Some(Abi::V1_2));
    assert_eq!(Abi::parse("1.1"), Some(Abi::V1_1));
    assert_eq!(Abi::parse("one"), None);
    assert_eq!(Abi::V1_3.to_string(), "1.3");
}

#[test]
fn abi_parse_accepts_major_minor_patch_and_build_metadata_and_rejects_prerelease_or_malformed() {
    for (input, expected) in [
        ("1.3", Abi::V1_3),
        ("1.3.0", Abi::V1_3),
        ("1.3.42", Abi::V1_3),
        ("1.3.4294967295", Abi::V1_3),
        ("1.3.0+build", Abi::V1_3),
        ("1.3.0+build.1-abc", Abi::V1_3),
        ("1.3.0+001", Abi::V1_3),
        ("0.0", Abi::of(0, 0)),
        ("0.0.0", Abi::of(0, 0)),
    ] {
        assert_eq!(Abi::parse(input), Some(expected), "valid {input:?}");
    }

    for invalid in [
        "",
        "1",
        "1.",
        ".1.3",
        "1.3.",
        "1.3.junk",
        "1.3.0.1",
        "1.3.0-alpha",
        "1.3.0-rc.1",
        "1.3.0-rc.1+build",
        "1.3.0+",
        "1.3+build",
        "1.3.0+a..b",
        "1.3.0+.a",
        "1.3.0+a.",
        "1.3.0+bad meta",
        "1.3.0+a+b",
        "1.3.-1",
        "+1.3.0",
        "1.+3.0",
        "1.3.+0",
        "1.3.4294967296",
        "1.3 ",
        " 1.3",
    ] {
        assert_eq!(Abi::parse(invalid), None, "invalid {invalid:?}");
    }
}

#[test]
fn the_frame_budget_is_the_plugins_clamped_to_the_decisions() {
    let mut spec = PluginSpec::new("p", Vec::new());
    spec.fuel_per_micro = 10;
    assert_eq!(spec.fuel_for(500), 5_000);
    assert_eq!(spec.frame_micros(500), 500);
    spec.budget_micros = 200;
    assert_eq!(spec.fuel_for(500), 2_000);
    assert_eq!(spec.fuel_for(100), 1_000);
    assert_eq!(spec.frame_micros(100), 100);
    assert_eq!(spec.fuel_for(0), 0);
}
