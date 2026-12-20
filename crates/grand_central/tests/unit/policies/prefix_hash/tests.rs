use super::*;

fn stated<'a>(
    rule: HeadRule<'_>,
    tokens: Option<&'a [u32]>,
    text: Option<&'a str>,
) -> Vec<Head<'a>> {
    let mut heads = Vec::new();
    rule.heads(tokens, text, |head| heads.push(head));
    heads
}

/// A prompt is cut where the gateway's own policy cuts it
/// (`model_gateway/src/policies/prefix_hash.rs`); a text is measured at four characters a token.
#[test]
fn a_prompt_has_the_heads_the_gateways_own_policy_cuts() {
    let rule = HeadRule {
        depth: 128,
        boundaries: &[64, 256],
    };
    let ids: Vec<u32> = (0..300).collect();
    let tokens = |len: usize| Head::Tokens(&ids[..len]);
    assert_eq!(stated(rule, Some(&ids), None), [tokens(64), tokens(256)]);
    let at_the_last = stated(rule, Some(&ids[..256]), None);
    assert_eq!(at_the_last, [tokens(64), tokens(256)]);
    assert_eq!(stated(rule, Some(&ids[..255]), None), [tokens(64)]);
    assert_eq!(stated(rule, Some(&ids[..63]), None), [tokens(63)]);
    let deep = HeadRule {
        depth: 128,
        boundaries: &[256],
    };
    assert_eq!(stated(deep, Some(&ids[..200]), None), [tokens(128)]);

    let rule = HeadRule {
        depth: 3,
        boundaries: &[2, 4],
    };
    let text = "abcdefghijklmnopq";
    let cut = |len: usize| Head::Text(&text[..len]);
    assert_eq!(stated(rule, None, Some(text)), [cut(8), cut(16)]);
    assert_eq!(stated(rule, None, Some(&text[..16])), [cut(8), cut(16)]);
    assert_eq!(stated(rule, None, Some(&text[..15])), [cut(8)]);
    assert_eq!(stated(rule, None, Some(&text[..7])), [cut(7)]);
    let unbounded = HeadRule {
        depth: 3,
        boundaries: &[],
    };
    assert_eq!(stated(unbounded, None, Some(text)), [cut(12)]);
    let wide = "\u{e9}".repeat(14);
    let twelve = [Head::Text(&wide[..24])];
    assert_eq!(stated(unbounded, None, Some(&wide)), twelve);
    let unordered = HeadRule {
        depth: 1,
        boundaries: &[2, 1, 3],
    };
    let cuts = [cut(8), cut(8), cut(12)];
    assert_eq!(stated(unordered, None, Some(&text[..16])), cuts);
    let wide = "\u{e9}".repeat(9);
    assert_eq!(stated(rule, None, Some(&wide)), [Head::Text(&wide[..16])]);

    assert_eq!(
        stated(rule, Some(&ids[..5]), Some(text)),
        [tokens(2), tokens(4)]
    );
    assert_eq!(stated(rule, Some(&[]), Some(&text[..7])), [cut(7)]);
    assert!(stated(rule, Some(&[]), Some("")).is_empty());
    assert!(stated(rule, None, None).is_empty());
}

#[test]
fn a_heads_debug_form_says_its_size_alone() {
    assert_eq!(format!("{:?}", Head::Text("a client's words")), "Text(16)");
    assert_eq!(format!("{:?}", Head::Tokens(&[7, 8, 9])), "Tokens(3)");
}
