use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::Context;

mod grafana_dashboard_test;
mod marker_tokens_test;
mod metrics_aggregator_test;
mod metrics_catalogue_test;
mod published_series_test;

#[expect(clippy::expect_used, reason = "test helper")]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("the integration test crate lives two levels under the workspace root")
        .to_path_buf()
}

#[expect(clippy::expect_used, reason = "test helper")]
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .with_context(|| dir.display().to_string())
        .expect("read source directory");
    for entry in entries {
        let entry = entry
            .with_context(|| dir.display().to_string())
            .expect("read source directory entry");
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name();
            if name != "target" && !name.to_string_lossy().starts_with('.') {
                rust_files(&path, out);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}
