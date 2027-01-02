use std::io::Read;

use zip::ZipArchive;

use super::*;

mod bounds;

fn select_files(dir: &Path) -> Vec<(String, PathBuf)> {
    select_files_capped(dir, usize::MAX).unwrap_or_default()
}

fn touch(dir: &Path, name: &str) {
    fs::write(dir.join(name), name).unwrap();
}

#[test]
fn selection_matches_the_python_builder() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "tokenizer.model",
        "tekken.json",
        "image_preprocessing.json",
        "zeta.jinja",
        "alpha.jinja",
        "cl100k.tiktoken",
        "extra.model",
        "model.safetensors",
        "README.md",
        ".gitattributes",
        "tokenizer.json.bak",
    ] {
        touch(dir.path(), name);
    }
    fs::create_dir(dir.path().join("original")).unwrap();
    touch(dir.path(), "original/tokenizer.model");
    fs::create_dir(dir.path().join("dir.jinja")).unwrap();

    let selected = select_files(dir.path());
    let names: Vec<&str> = selected.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "tekken.json",
            "image_preprocessing.json",
            "cl100k.tiktoken",
            "alpha.jinja",
            "zeta.jinja",
            "extra.model",
        ]
    );
    for (name, path) in &selected {
        assert_eq!(path, &dir.path().join(name));
    }
}

#[test]
fn selection_includes_tokenizer_compat_chat_template() {
    let dir = tempfile::tempdir().unwrap();
    touch(dir.path(), "tiktoken.model");
    fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    touch(dir.path(), "tokenizer-compat/chat_template.jinja");
    touch(dir.path(), "tokenizer-compat/tokenizer.json");

    let bundle = TokenizerBundle::build(dir.path()).unwrap();
    let mut archive = ZipArchive::new(Cursor::new(bundle.zip.as_slice())).unwrap();
    let names: Vec<String> = (0..archive.len())
        .map(|i| archive.by_index(i).unwrap().name().unwrap().into_owned())
        .collect();
    assert_eq!(
        names,
        ["tiktoken.model", "tokenizer-compat/chat_template.jinja"]
    );
}

#[cfg(unix)]
#[test]
fn root_chat_template_is_selected_by_name_even_when_dir_is_not_listable() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    touch(dir.path(), "tiktoken.model");
    touch(dir.path(), "chat_template.jinja");
    fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    touch(dir.path(), "tokenizer-compat/chat_template.jinja");

    let before = fs::metadata(dir.path()).unwrap().permissions();
    fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o311)).unwrap();
    let names: Vec<String> = select_files(dir.path())
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    fs::set_permissions(dir.path(), before).unwrap();

    assert_eq!(
        names,
        [
            "tiktoken.model",
            "chat_template.jinja",
            "tokenizer-compat/chat_template.jinja",
        ]
    );
}

#[test]
fn an_empty_or_missing_directory_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    assert!(select_files(dir.path()).is_empty());
    assert!(select_files(&missing).is_empty());
    for path in [dir.path(), missing.as_path()] {
        let error = TokenizerBundle::build(path).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(
            error.to_string(),
            format!("No tokenizer files found in {}", path.display())
        );
    }
}

#[test]
fn chunks_carry_the_fingerprint_on_the_last_frame_only() {
    let bundle = TokenizerBundle {
        zip: vec![7; 2 * CHUNK_SIZE + 5],
        sha256: "abc".to_string(),
    };
    let chunks: Vec<GetTokenizerChunk> = bundle.into_chunks().collect();
    assert_eq!(chunks.len(), 3);
    for chunk in &chunks[..2] {
        assert_eq!(chunk.data.len(), CHUNK_SIZE);
        assert!(chunk.sha256.is_empty());
    }
    assert_eq!(chunks[2].data, vec![7; 5]);
    assert_eq!(chunks[2].sha256, "abc");

    let exact = TokenizerBundle {
        zip: vec![1; CHUNK_SIZE],
        sha256: "def".to_string(),
    };
    let chunks: Vec<GetTokenizerChunk> = exact.into_chunks().collect();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].data.len(), CHUNK_SIZE);
    assert_eq!(chunks[0].sha256, "def");
}

#[test]
fn bundle_is_a_deflate_zip_of_the_selection() {
    let dir = tempfile::tempdir().unwrap();
    touch(dir.path(), "tokenizer.json");
    touch(dir.path(), "chat_template.jinja");
    touch(dir.path(), "model.safetensors");
    let bundle = TokenizerBundle::build(dir.path()).unwrap();
    assert_eq!(bundle.sha256, hex_lower(&Sha256::digest(&bundle.zip)));
    let mut archive = ZipArchive::new(Cursor::new(bundle.zip.as_slice())).unwrap();
    assert_eq!(archive.len(), 2);
    for (index, name) in ["tokenizer.json", "chat_template.jinja"]
        .into_iter()
        .enumerate()
    {
        let mut entry = archive.by_index(index).unwrap();
        assert_eq!(entry.name().unwrap(), name);
        assert!(entry.is_file());
        assert_eq!(entry.compression(), CompressionMethod::Deflated);
        let mut content = String::new();
        entry.read_to_string(&mut content).unwrap();
        assert_eq!(content, name);
    }
}
