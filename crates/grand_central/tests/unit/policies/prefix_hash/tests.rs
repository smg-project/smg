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

#[test]
fn cuts_alike_implies_equal_heads_across_tokens_ascii_and_multibyte_text() {
    let rules = [
        HeadRule::new(0, &[]),
        HeadRule::new(1, &[]),
        HeadRule::new(2, &[]),
        HeadRule::new(4, &[]),
        HeadRule::new(2, &[1]),
        HeadRule::new(4, &[1]),
        HeadRule::new(2, &[2, 4]),
        HeadRule::new(4, &[2, 4]),
        HeadRule::new(256, &[]),
        HeadRule::new(512, &[]),
        HeadRule::new(256, &[256]),
        HeadRule::new(512, &[256]),
        HeadRule::new(256, &[320]),
        HeadRule::new(512, &[320]),
        HeadRule::new(256, &[320, 384]),
        HeadRule::new(512, &[320, 384]),
    ];

    let max_ids: Vec<u32> = (0..400).collect();
    let ascii = "a".repeat(1600);
    let two_byte = "\u{e9}".repeat(800);
    let three_byte = "\u{4e2d}".repeat(550);
    let four_byte = "\u{1f980}".repeat(1285);
    // 1,536 bytes (wire size 384) with 1,100 chars: misses boundary 320 (1,280 chars)
    // and cuts differently at depths 256 (1,024 chars) vs 512 (2,048 chars).
    let mixed = format!("{}{}", "a".repeat(664), "\u{e9}".repeat(436));
    assert_eq!(mixed.len(), 1536);
    assert_eq!(mixed.chars().count(), 1100);

    let mut cases = Vec::new();
    for len in [0, 1, 2, 3, 4, 5, 8, 255, 256, 257, 320, 384] {
        cases.push((Some(&max_ids[..len]), None, len as u32, HashKind::Token));
    }
    cases.push((Some(&[][..]), Some(ascii.as_str()), 0, HashKind::Token));
    for bytes in [
        0, 1, 2, 3, 4, 7, 8, 12, 15, 16, 17, 1023, 1024, 1027, 1280, 1536,
    ] {
        let slice = &ascii[..bytes];
        let size = (slice.len() as u32) / TEXT_BYTES_PER_TOKEN;
        cases.push((None, Some(slice), size, HashKind::Text));
    }
    for (source, unit, counts) in [
        (&two_byte, 2usize, &[1usize, 2, 4, 8, 16, 512, 768][..]),
        (&three_byte, 3, &[1, 2, 4, 8, 16, 342, 512]),
        (&four_byte, 4, &[1, 2, 4, 8, 16, 256, 320, 1279, 1280]),
    ] {
        for &count in counts {
            let slice = &source[..count * unit];
            let size = (slice.len() as u32) / TEXT_BYTES_PER_TOKEN;
            cases.push((None, Some(slice), size, HashKind::Text));
        }
    }
    cases.push((
        None,
        Some(mixed.as_str()),
        (mixed.len() as u32) / TEXT_BYTES_PER_TOKEN,
        HashKind::Text,
    ));

    for (tokens, text, size, kind) in cases {
        let all_heads: Vec<Vec<Head<'_>>> = rules
            .iter()
            .map(|&rule| stated(rule, tokens, text))
            .collect();
        for (i, &a) in rules.iter().enumerate() {
            for (j, &b) in rules.iter().enumerate() {
                let positions = all_heads[i].len();
                if a.cuts_alike(b, size, kind, positions) {
                    assert_eq!(
                        all_heads[i], all_heads[j],
                        "cuts_alike({a:?}, {b:?}, size={size}, kind={kind:?}, pos={positions}) promised equal heads"
                    );
                }
            }
        }
    }

    let r256 = HeadRule::new(256, &[]);
    let r512 = HeadRule::new(512, &[]);
    assert!(r256.cuts_alike(r512, 0, HashKind::Text, 1), "2-byte text");
    assert!(
        !HeadRule::new(0, &[]).cuts_alike(r512, 0, HashKind::Text, 1),
        "zero depth cuts text differently"
    );
    assert!(
        !r256.cuts_alike(r512, 0, HashKind::Token, 1),
        "zero-count token frame may hide text fallback"
    );
    assert!(
        r256.cuts_alike(r512, 256, HashKind::Token, 1),
        "len == shallow"
    );
    assert!(
        !r256.cuts_alike(r512, 257, HashKind::Token, 1),
        "len > shallow"
    );
    assert!(
        r256.cuts_alike(r512, 255, HashKind::Text, 1),
        "text < shallow"
    );
    assert!(
        !r256.cuts_alike(r512, 256, HashKind::Text, 1),
        "text == shallow may hold 1027 chars"
    );

    let b256_a = HeadRule::new(256, &[256]);
    let b256_b = HeadRule::new(512, &[256]);
    assert!(
        b256_a.cuts_alike(b256_b, 320, HashKind::Text, 1),
        "bounded text with first <= shallow always cuts alike"
    );

    let b320_a = HeadRule::new(256, &[320]);
    let b320_b = HeadRule::new(512, &[320]);
    assert!(
        !b320_a.cuts_alike(b320_b, 320, HashKind::Text, 1),
        "bounded text below 4x boundary drops"
    );
    assert!(
        !b320_a.cuts_alike(b320_b, 1279, HashKind::Text, 1),
        "bounded text at 1279 tokens can hold 1279 4-byte chars and miss 320"
    );
    assert!(
        b320_a.cuts_alike(b320_b, 1280, HashKind::Text, 1),
        "bounded text at 1280 tokens always reaches 320"
    );

    let multi_a = HeadRule::new(256, &[320, 384]);
    let multi_b = HeadRule::new(512, &[320, 384]);
    assert!(
        multi_a.cuts_alike(multi_b, 384, HashKind::Text, 2),
        "multiple stated positions prove boundary heads were emitted"
    );
    assert!(
        !multi_a.cuts_alike(multi_b, 384, HashKind::Text, 1),
        "single stated position could be a depth fallback"
    );
    assert!(
        !r256.cuts_alike(r512, 10, HashKind::Token, 0),
        "zero stated positions never claims differing rules match"
    );
}
