use crate::error::MediaConnectorError;

fn strip_data_scheme(url: &str) -> Option<&str> {
    url.get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .map(|_| &url[5..])
}

fn base64_decoded_len(encoded_len: usize) -> usize {
    (encoded_len / 4) * 3 + (encoded_len % 4) * 3 / 4
}

/// Mirrors the servicer's `data_url_payload_bytes`, which enforces the same cap, but counts UTF-8
/// bytes where it counts code points; the two agree on base64 and percent-encoded payloads.
pub fn data_url_payload_bytes(url: &str) -> Option<usize> {
    let rest = strip_data_scheme(url)?;
    let (header, payload) = rest.split_once(',').unwrap_or((rest, ""));
    let base64 = header
        .as_bytes()
        .windows(7)
        .any(|window| window.eq_ignore_ascii_case(b";base64"));
    Some(if base64 {
        base64_decoded_len(payload.len())
    } else {
        payload.len()
    })
}

/// The header must end in `;base64`; parameters may precede the marker (RFC 2397), and only the
/// header's tail is read.
pub fn data_url_payload(data_url: &str) -> Result<&str, MediaConnectorError> {
    let rest = strip_data_scheme(data_url)
        .ok_or_else(|| MediaConnectorError::DataUrl("missing data: scheme".into()))?;
    let (metadata, data) = rest
        .split_once(',')
        .ok_or_else(|| MediaConnectorError::DataUrl("missing comma in data url".into()))?;
    if !metadata
        .as_bytes()
        .last_chunk::<7>()
        .is_some_and(|tail| tail.eq_ignore_ascii_case(b";base64"))
    {
        return Err(MediaConnectorError::DataUrl(
            "only base64 encoded data URLs are supported".into(),
        ));
    }
    base64_payload(data)
}

/// An empty payload is refused because it decodes to no bytes, which no decoder takes.
pub fn base64_payload(data: &str) -> Result<&str, MediaConnectorError> {
    let data = data.trim();
    if data.is_empty() {
        return Err(MediaConnectorError::DataUrl("empty payload".into()));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::{base64_decoded_len, base64_payload, data_url_payload, data_url_payload_bytes};

    #[test]
    fn the_payload_rules_are_the_readers() {
        assert_eq!(
            data_url_payload("data:image/png;base64,AAAA").unwrap(),
            "AAAA"
        );
        assert_eq!(
            data_url_payload("data:image/png;base64, AAAA ").unwrap(),
            "AAAA"
        );
        for url in [
            "data:image/png;charset=x;base64,AAAA",
            "data:image/png;charset=x;name=a.png;base64,AAAA",
        ] {
            assert_eq!(data_url_payload(url).unwrap(), "AAAA", "{url}");
        }
        for (url, why) in [
            ("data:image/png;base64", "missing comma in data url"),
            (
                "data:image/png,%89PNG%0D%0A",
                "only base64 encoded data URLs are supported",
            ),
            (
                "data:image/png;base64;charset=x,AAAA",
                "only base64 encoded data URLs are supported",
            ),
            ("data:image/png;base64,", "empty payload"),
            ("data:image/png;base64,   ", "empty payload"),
        ] {
            let error = data_url_payload(url).expect_err(url);
            assert_eq!(
                error.to_string(),
                format!("data URL parse error: {why}"),
                "{url}"
            );
        }
        assert_eq!(base64_payload(" AQ== ").unwrap(), "AQ==");
        assert!(base64_payload(" ").is_err());
    }

    #[test]
    fn data_url_payload_accepts_case_insensitive_scheme_and_base64_and_rejects_non_data_urls() {
        for url in [
            "DATA:image/png;BASE64,AAAA",
            "Data:image/png;Base64,AAAA",
            "data:image/png;BASE64,AAAA",
            "data:;BASE64,AAAA",
            "data:image/png;charset=utf-8;Base64, AAAA ",
            "data:text/plain;name=caf\u{e9};BASE64,AAAA",
        ] {
            assert_eq!(data_url_payload(url).unwrap(), "AAAA", "{url}");
        }

        for url in [
            "https://example.com/;base64,AAAA",
            "http://example.com/image;BASE64,AAAA",
            "image/png;base64,AAAA",
            "dat\u{e9}:image/png;base64,AAAA",
            "data",
            "",
        ] {
            let error = data_url_payload(url).expect_err(url);
            assert_eq!(
                error.to_string(),
                "data URL parse error: missing data: scheme",
                "{url}"
            );
        }
    }

    #[test]
    fn sizes_base64_and_plain_payloads() {
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64,AAAAAAAA"),
            Some(6)
        );
        assert_eq!(data_url_payload_bytes("data:text/plain,hello"), Some(5));
        assert_eq!(data_url_payload_bytes("data:,"), Some(0));
        assert_eq!(data_url_payload_bytes("data:text/plain,\u{e9}"), Some(2));
        assert_eq!(
            data_url_payload_bytes("data:text/plain;charset=utf-8,%C3%A9"),
            Some(6)
        );
    }

    #[test]
    fn other_urls_are_not_sized() {
        assert_eq!(data_url_payload_bytes("https://example.com/x.png"), None);
        assert_eq!(data_url_payload_bytes("/local/path.png"), None);
        assert_eq!(data_url_payload_bytes("data"), None);
        assert_eq!(data_url_payload_bytes("dat\u{e9}:x,y"), None);
    }

    #[test]
    fn the_scheme_case_does_not_matter() {
        assert_eq!(
            data_url_payload_bytes("DATA:image/png;base64,AAAAAAAA"),
            Some(6)
        );
        assert_eq!(data_url_payload_bytes("Data:text/plain,hello"), Some(5));
        assert_eq!(
            data_url_payload_bytes("data:image/png;BASE64,AAAAAAAA"),
            Some(6)
        );
    }

    #[test]
    fn a_missing_comma_is_an_empty_payload() {
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64AAAAAAAA"),
            Some(0)
        );
        assert_eq!(data_url_payload_bytes("data:"), Some(0));
    }

    #[test]
    fn base64_padding_is_counted() {
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64,AAAA"),
            Some(3)
        );
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64,AAA="),
            Some(3)
        );
        assert_eq!(
            data_url_payload_bytes("data:image/png;base64,AA=="),
            Some(3)
        );
    }

    #[test]
    fn base64_decoded_len_matches_exact_ratio_without_overflow() {
        for (len, expected) in [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 2),
            (4, 3),
            (5, 3),
            (6, 4),
            (7, 5),
            (8, 6),
        ] {
            assert_eq!(base64_decoded_len(len), expected, "len={len}");
        }
        for len in [usize::MAX / 3 + 1, usize::MAX - 1, usize::MAX] {
            let expected = ((len as u128 * 3) / 4) as usize;
            assert_eq!(base64_decoded_len(len), expected, "len={len}");
        }
    }
}
