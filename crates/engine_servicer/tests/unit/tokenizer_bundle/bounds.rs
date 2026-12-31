use std::io::{self, Read};

use smg_grpc_client::tokenizer_bundle::{
    MAX_STREAM_BUNDLE_SIZE, MAX_UNCOMPRESSED_SIZE, MAX_ZIP_ENTRIES,
};

use super::*;

fn limits(entries: usize, uncompressed: u64, compressed: usize) -> Limits {
    Limits {
        entries,
        uncompressed,
        compressed,
    }
}

#[test]
fn build_enforces_max_zip_entries_boundary_and_ignores_unrelated_files() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..MAX_ZIP_ENTRIES {
        fs::write(dir.path().join(format!("t{i:03}.jinja")), "x").unwrap();
    }
    // Unrelated files (for example weight shards) must not count against the entry cap.
    for i in 0..100 {
        fs::write(dir.path().join(format!("model-{i:05}.safetensors")), "w").unwrap();
    }
    let at_cap = TokenizerBundle::build(dir.path()).unwrap();
    let archive = ZipArchive::new(Cursor::new(at_cap.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), MAX_ZIP_ENTRIES);

    fs::write(dir.path().join("overflow.jinja"), "x").unwrap();
    let err = TokenizerBundle::build(dir.path()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let msg = err.to_string();
    assert!(msg.contains(&MAX_ZIP_ENTRIES.to_string()), "{msg}");
    assert!(msg.contains(&dir.path().display().to_string()), "{msg}");

    // Canonical + suffix mix at a small limit verifies both canonical overflow and extra_limit.
    let mixed = tempfile::tempdir().unwrap();
    fs::write(mixed.path().join("tokenizer.json"), "{}").unwrap();
    fs::write(mixed.path().join("vocab.json"), "{}").unwrap();
    let canonical_at_cap = TokenizerBundle::build_with_limits(
        mixed.path(),
        limits(2, MAX_UNCOMPRESSED_SIZE, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap();
    assert_eq!(
        ZipArchive::new(Cursor::new(canonical_at_cap.zip.as_slice()))
            .unwrap()
            .len(),
        2
    );
    let canonical_over = TokenizerBundle::build_with_limits(
        mixed.path(),
        limits(1, MAX_UNCOMPRESSED_SIZE, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap_err();
    assert_eq!(canonical_over.kind(), io::ErrorKind::InvalidData);
    assert!(canonical_over.to_string().contains("2 > 1 tokenizer files"));

    fs::write(mixed.path().join("a.jinja"), "a").unwrap();
    let mixed_at_cap = TokenizerBundle::build_with_limits(
        mixed.path(),
        limits(3, MAX_UNCOMPRESSED_SIZE, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap();
    assert_eq!(
        ZipArchive::new(Cursor::new(mixed_at_cap.zip.as_slice()))
            .unwrap()
            .len(),
        3
    );
    fs::write(mixed.path().join("b.jinja"), "b").unwrap();
    let mixed_over = TokenizerBundle::build_with_limits(
        mixed.path(),
        limits(3, MAX_UNCOMPRESSED_SIZE, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap_err();
    assert_eq!(mixed_over.kind(), io::ErrorKind::InvalidData);
    assert!(mixed_over.to_string().contains("> 3 tokenizer files"));
}

#[cfg(unix)]
#[test]
fn huggingface_hub_snapshot_symlinks_are_bundled_while_dangling_and_dir_links_are_skipped() {
    use std::os::unix::fs::symlink;

    let repo = tempfile::tempdir().unwrap();
    let blobs = repo.path().join("blobs");
    let snapshot = repo.path().join("snapshots").join("rev1");
    let compat_target = repo.path().join("compat_target");
    let sub_dir = repo.path().join("some_dir");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir_all(&compat_target).unwrap();
    fs::create_dir_all(&sub_dir).unwrap();

    fs::write(blobs.join("hash_tok"), r#"{"version":"1.0"}"#).unwrap();
    fs::write(blobs.join("hash_jinja"), "{{ bos_token }}").unwrap();
    fs::write(blobs.join("hash_compat"), "{{ compat }}").unwrap();
    symlink(
        "../blobs/hash_compat",
        compat_target.join("chat_template.jinja"),
    )
    .unwrap();

    symlink("../../blobs/hash_tok", snapshot.join("tokenizer.json")).unwrap();
    symlink("../../blobs/hash_jinja", snapshot.join("extra.jinja")).unwrap();
    symlink("../../compat_target", snapshot.join("tokenizer-compat")).unwrap();
    symlink("../../blobs/missing", snapshot.join("dangling.model")).unwrap();
    symlink("../../some_dir", snapshot.join("dir_link.jinja")).unwrap();
    fs::write(snapshot.join("model.safetensors"), "weights").unwrap();

    let selected: Vec<String> = select_files(&snapshot)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        selected,
        vec![
            "tokenizer.json",
            "tokenizer-compat/chat_template.jinja",
            "extra.jinja",
        ]
    );

    let bundle = TokenizerBundle::build(&snapshot).unwrap();
    let mut archive = ZipArchive::new(Cursor::new(bundle.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), 3);
    for (name, expected) in [
        ("tokenizer.json", r#"{"version":"1.0"}"#),
        ("tokenizer-compat/chat_template.jinja", "{{ compat }}"),
        ("extra.jinja", "{{ bos_token }}"),
    ] {
        let mut entry = archive.by_name(name).unwrap();
        let mut got = String::new();
        entry.read_to_string(&mut got).unwrap();
        assert_eq!(got, expected, "entry {name}");
    }
}

#[test]
fn build_enforces_uncompressed_byte_cap_across_entries() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), [b'a'; 2]).unwrap();
    fs::write(dir.path().join("vocab.json"), [b'b'; 98]).unwrap();
    fs::write(dir.path().join("merges.txt"), []).unwrap();

    let exact = TokenizerBundle::build_with_limits(
        dir.path(),
        limits(MAX_ZIP_ENTRIES, 100, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap();
    let archive = ZipArchive::new(Cursor::new(exact.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), 3);

    let err = TokenizerBundle::build_with_limits(
        dir.path(),
        limits(MAX_ZIP_ENTRIES, 99, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let msg = err.to_string();
    assert!(msg.contains("vocab.json"), "{msg}");
    assert!(msg.contains("99"), "{msg}");

    let huge_dir = tempfile::tempdir().unwrap();
    fs::write(
        huge_dir.path().join("tokenizer.json"),
        vec![0x5Au8; 256 * 1024],
    )
    .unwrap();
    let err = TokenizerBundle::build_with_limits(
        huge_dir.path(),
        limits(MAX_ZIP_ENTRIES, 128, MAX_STREAM_BUNDLE_SIZE),
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let msg = err.to_string();
    assert!(msg.contains("tokenizer.json"), "{msg}");
    assert!(msg.contains("128"), "{msg}");
}

#[test]
fn build_enforces_compressed_bundle_cap_without_exceeding_limit() {
    let dir = tempfile::tempdir().unwrap();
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

    let baseline = TokenizerBundle::build(dir.path()).unwrap();
    let exact_len = baseline.zip.len();
    assert!(exact_len > 2048);

    // Exact compressed length succeeds and extracts identical payload bytes (timestamp-independent).
    let at_cap = TokenizerBundle::build_with_limits(
        dir.path(),
        limits(MAX_ZIP_ENTRIES, MAX_UNCOMPRESSED_SIZE, exact_len),
    )
    .unwrap();
    assert_eq!(at_cap.zip.len(), exact_len);
    let mut archive = ZipArchive::new(Cursor::new(at_cap.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), 1);
    let mut extracted = Vec::new();
    archive
        .by_name("tokenizer.json")
        .unwrap()
        .read_to_end(&mut extracted)
        .unwrap();
    assert_eq!(extracted, payload);

    // One byte below (trips during central directory finish) and mid-stream cap both fail.
    for tight in [exact_len - 1, 512] {
        let err = TokenizerBundle::build_with_limits(
            dir.path(),
            limits(MAX_ZIP_ENTRIES, MAX_UNCOMPRESSED_SIZE, tight),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "tight={tight}");
        let msg = err.to_string();
        assert!(msg.contains(&tight.to_string()), "{msg}");
    }
}
