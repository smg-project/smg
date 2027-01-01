use super::*;
use crate::pyre::{Memo, Pattern, Role};

fn read_escape(src: &str, in_set: bool, ignore_space: bool) -> (Read<Escaped>, usize) {
    let mut reader = Reader::new(src, DOTALL);
    reader.ignore_space = ignore_space;
    let out = reader.escape(in_set);
    (out, reader.pos)
}

#[test]
fn hex_escape_decodes_valid_rejects_bad_and_preserves_cursor() {
    let valid = [
        ("x00", 0x00, 3),
        ("x41z", 0x41, 3),
        ("x7f", 0x7f, 3),
        ("xff", 0xff, 3),
        ("u00e9!", 0x00e9, 5),
        ("u00aB", 0x00ab, 5),
        ("ud800", 0xd800, 5),
        ("uffff", 0xffff, 5),
        ("U0001f600tail", 0x0001_f600, 9),
        ("U0010ffff", 0x0010_ffff, 9),
    ];
    for in_set in [false, true] {
        for (src, expected, end_pos) in valid {
            let (out, pos) = read_escape(src, in_set, false);
            assert!(
                matches!(out, Ok(Escaped::Char(v)) if v == expected),
                "src={src:?} in_set={in_set}"
            );
            assert_eq!(pos, end_pos, "src={src:?} in_set={in_set}");
        }
    }

    let (out, pos) = read_escape("x 4 1z", false, true);
    assert!(matches!(out, Ok(Escaped::Char(0x41))));
    assert_eq!(pos, 5);

    let errors = [
        ("x", "incomplete escape \\x"),
        ("x4", "incomplete escape \\x4"),
        ("x4G", "incomplete escape \\x4"),
        ("x4é", "incomplete escape \\x4"),
        ("u12", "incomplete escape \\u12"),
        ("u12g4", "incomplete escape \\u12"),
        ("U0001f6", "incomplete escape \\U0001f6"),
        ("U0001f6z0", "incomplete escape \\U0001f6"),
        ("U00110000", "bad hex escape \\U00110000"),
        ("U0011aBcD", "bad hex escape \\U0011aBcD"),
        ("Uffffffff", "bad hex escape \\Uffffffff"),
        ("UFFFFFFFF", "bad hex escape \\UFFFFFFFF"),
    ];
    for (src, msg) in errors {
        let (out, _) = read_escape(src, false, false);
        assert_eq!(
            out.err(),
            Some(ReadError::Syntax(msg.to_owned())),
            "src={src:?}"
        );
    }
}

#[test]
fn octal_and_numeric_escapes_preserve_values_backrefs_errors_and_cursor() {
    let outside_chars = [
        ("0", 0, 1),
        ("0a", 0, 1),
        ("08", 0, 1),
        ("07", 7, 2),
        ("078", 7, 2),
        ("012", 0o12, 3),
        ("0123", 0o12, 3),
        ("077", 0o77, 3),
        ("101", 0o101, 3),
        ("1234", 0o123, 3),
        ("377", 0o377, 3),
        ("400", 0o400, 3),
        ("777", 0o777, 3),
    ];
    for (src, expected, end_pos) in outside_chars {
        let (out, pos) = read_escape(src, false, false);
        assert!(
            matches!(out, Ok(Escaped::Char(v)) if v == expected),
            "src={src:?}"
        );
        assert_eq!(pos, end_pos, "src={src:?}");
    }

    let (out, pos) = read_escape("1 2 3x", false, true);
    assert!(matches!(out, Ok(Escaped::Char(0o123))));
    assert_eq!(pos, 5);
    let (out, pos) = read_escape("0 1 2x", false, true);
    assert!(matches!(out, Ok(Escaped::Char(0o12))));
    assert_eq!(pos, 5);

    let inside_set_chars = [
        ("0", 0, 1),
        ("1", 1, 1),
        ("1a", 1, 1),
        ("12", 0o12, 2),
        ("128", 0o12, 2),
        ("1234", 0o123, 3),
        ("377", 0o377, 3),
        ("777", 0o777, 3),
    ];
    for (src, expected, end_pos) in inside_set_chars {
        let (out, pos) = read_escape(src, true, false);
        assert!(
            matches!(out, Ok(Escaped::Char(v)) if v == expected),
            "in_set src={src:?}"
        );
        assert_eq!(pos, end_pos, "in_set src={src:?}");
    }

    for (src, msg) in [
        ("8", "bad escape \\8"),
        ("9", "bad escape \\9"),
        ("812", "bad escape \\8"),
    ] {
        let (out, _) = read_escape(src, true, false);
        assert_eq!(
            out.err(),
            Some(ReadError::Syntax(msg.to_owned())),
            "in_set src={src:?}"
        );
    }

    for (src, expected_ref, end_pos) in [
        ("1a", "1", 1),
        ("9z", "9", 1),
        ("12a", "12", 2),
        ("128", "12", 2),
        ("180", "18", 2),
        ("810", "81", 2),
        ("99", "99", 2),
    ] {
        let mut reader = Reader::new(src, DOTALL);
        let out = reader.escape(false);
        assert!(matches!(out, Ok(Escaped::Node(Node::Backref(0)))), "{src}");
        assert_eq!(reader.pos, end_pos, "{src}");
        assert_eq!(reader.references[0].1, expected_ref, "{src}");
    }

    assert!(Regex::parse(r"(a)\1").is_ok());
    assert!(Regex::parse(r"(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)\12").is_ok());
    assert_eq!(
        Regex::parse(r"(a\1)").err(),
        Some(ReadError::Syntax(
            "cannot refer to an open group".to_owned()
        ))
    );
    assert_eq!(
        Regex::parse(r"((((((((((((a\12))))))))))))").err(),
        Some(ReadError::Syntax(
            "cannot refer to an open group".to_owned()
        ))
    );

    let pattern = Pattern::new(r"\x41\u00e9\U0001f600\0\07\101\377[\123]", Role::Delimiter)
        .expect("compiled");
    let hay = "Aé😀\0\x07A\u{ff}S";
    let found = pattern.search(hay, 0, &mut Memo::default()).expect("match");
    assert_eq!((found.start, found.end), (0, hay.len()));
}
