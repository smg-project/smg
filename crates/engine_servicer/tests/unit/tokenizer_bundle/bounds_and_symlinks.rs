use std::io;

use smg_grpc_client::tokenizer_bundle::{
    MAX_STREAM_BUNDLE_SIZE, MAX_UNCOMPRESSED_SIZE, MAX_ZIP_ENTRIES,
};

use super::*;

#[test]
fn build_enforces_max_zip_entries_boundary() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..MAX_ZIP_ENTRIES {
        fs::write(dir.path().join(format!("t{i:03}.jinja")), "x").unwrap();
    }
    let at_cap = TokenizerBundle::build(dir.path()).unwrap();
    let archive = ZipArchive::new(Cursor::new(at_cap.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), MAX_ZIP_ENTRIES);

    fs::write(dir.path().join("overflow.jinja"), "x").unwrap();
    let err = TokenizerBundle::build(dir.path()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[cfg(unix)]
#[test]
fn symlinks_are_skipped_by_selection_and_bundle_build() {
    use std::os::unix::fs::symlink;

    let outside = tempfile::tempdir().unwrap();
    let secret = outside.path().join("secret.txt");
    fs::write(&secret, "secret-outside-data").unwrap();
    fs::write(outside.path().join("chat_template.jinja"), "outside-compat").unwrap();

    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("vocab.json"), "{}").unwrap();
    symlink(&secret, dir.path().join("extra.jinja")).unwrap();
    symlink(&secret, dir.path().join("tokenizer.json")).unwrap();
    symlink(outside.path(), dir.path().join("tokenizer-compat")).unwrap();
    symlink(
        outside.path().join("missing"),
        dir.path().join("dangling.model"),
    )
    .unwrap();

    let selected: Vec<String> = select_files(dir.path())
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(selected, vec!["vocab.json"]);

    let bundle = TokenizerBundle::build(dir.path()).unwrap();
    let mut archive = ZipArchive::new(Cursor::new(bundle.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), 1);
    assert_eq!(archive.by_index(0).unwrap().name().unwrap(), "vocab.json");
}

#[test]
fn build_enforces_uncompressed_byte_cap_across_entries() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), [b'a'; 2]).unwrap();
    fs::write(dir.path().join("vocab.json"), [b'b'; 98]).unwrap();
    fs::write(dir.path().join("merges.txt"), []).unwrap();

    let exact = TokenizerBundle::build_with_limits(
        dir.path(),
        (MAX_ZIP_ENTRIES, 100, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap();
    let archive = ZipArchive::new(Cursor::new(exact.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), 3);

    let err = TokenizerBundle::build_with_limits(
        dir.path(),
        (MAX_ZIP_ENTRIES, 99, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    // Oversized file fails cleanly without reading past the remaining budget + 1 byte.
    let huge_dir = tempfile::tempdir().unwrap();
    fs::write(
        huge_dir.path().join("tokenizer.json"),
        vec![0x5Au8; 256 * 1024],
    )
    .unwrap();
    let err = TokenizerBundle::build_with_limits(
        huge_dir.path(),
        (MAX_ZIP_ENTRIES, 128, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn build_enforces_compressed_bundle_cap_without_exceeding_limit() {
    let dir = tempfile::tempdir().unwrap();
    // Deterministic pseudo-random bytes so DEFLATE cannot collapse the payload below the cap.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let payload: Vec<u8> = (0..4096)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        })
        .collect();
    fs::write(dir.path().join("tokenizer.json"), &payload).unwrap();

    let baseline = TokenizerBundle::build_with_limits(
        dir.path(),
        (
            MAX_ZIP_ENTRIES,
            MAX_UNCOMPRESSED_SIZE,
            MAX_STREAM_BUNDLE_SIZE,
        ),
    )
    .unwrap();
    let exact_len = baseline.zip.len();
    assert!(exact_len > 2048);

    // Exact compressed length succeeds and produces an identical archive.
    let at_cap = TokenizerBundle::build_with_limits(
        dir.path(),
        (MAX_ZIP_ENTRIES, MAX_UNCOMPRESSED_SIZE, exact_len),
    )
    .unwrap();
    assert_eq!(at_cap.zip.len(), exact_len);
    assert_eq!(at_cap.sha256, baseline.sha256);

    // One byte below (trips during central directory finish) and mid-stream cap both fail.
    for tight in [exact_len - 1, 512] {
        let err = TokenizerBundle::build_with_limits(
            dir.path(),
            (MAX_ZIP_ENTRIES, MAX_UNCOMPRESSED_SIZE, tight),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "tight={tight}");
    }
}
