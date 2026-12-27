use super::HeaderRead;
use crate::document::spec::MANUAL_SESSION_HEADER;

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
