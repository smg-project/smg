#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

use std::{
    path::{Path, PathBuf},
    process::Command,
};

fn bin_entry_point(manifest_dir: &Path, bin_name: &str) -> Result<PathBuf, String> {
    let manifest = manifest_dir.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|e| format!("read {}: {e}", manifest.display()))?;
    let doc: toml::Value =
        toml::from_str(&text).map_err(|e| format!("parse {}: {e}", manifest.display()))?;
    let rel = doc
        .get("bin")
        .and_then(toml::Value::as_array)
        .and_then(|bins| {
            bins.iter()
                .find(|b| b.get("name").and_then(toml::Value::as_str) == Some(bin_name))
        })
        .and_then(|b| b.get("path"))
        .and_then(toml::Value::as_str)
        .ok_or_else(|| format!("[[bin]] {bin_name} with path in {}", manifest.display()))?;
    manifest_dir
        .join(rel)
        .canonicalize()
        .map_err(|e| format!("canonicalize {rel} from {}: {e}", manifest.display()))
}

fn jemalloc_stats(malloc_conf: &str) -> Result<String, String> {
    let output = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .arg("--version")
        .env("_RJEM_MALLOC_CONF", malloc_conf)
        .output()
        .map_err(|e| format!("run the SMG executable: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "SMG executable failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stderr).into_owned())
}

fn opt_section(stats: &str) -> Option<&str> {
    let start = stats.find("\"opt\":{")?;
    let end = start + stats[start..].find('}')?;
    Some(&stats[start..end])
}

fn option_number(opt: &str, name: &str) -> Option<u64> {
    let key = format!("\"{name}\":");
    let start = opt.find(&key)? + key.len();
    let digits: String = opt[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

#[test]
fn smg_binary_uses_global_jemalloc() {
    let integ_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let gateway_dir = integ_dir.parent().expect("model_gateway directory");
    assert_eq!(
        bin_entry_point(integ_dir, "smg-test-gateway").expect("smg-test-gateway entry point"),
        bin_entry_point(gateway_dir, "smg").expect("smg entry point"),
        "smg-test-gateway and the shipped smg binary must share the same entry point"
    );
    let stats = jemalloc_stats("stats_print:true,stats_print_opts:J")
        .expect("jemalloc statistics from the SMG executable");
    assert!(
        !stats.contains("warning: this process does not run on the stock allocator"),
        "SMG executable does not run on its allocator: {stats}"
    );
    assert!(
        stats.contains("\"jemalloc\""),
        "SMG executable did not emit jemalloc statistics: {stats}"
    );

    #[cfg(all(target_arch = "aarch64", target_env = "gnu"))]
    assert!(
        stats.contains("\"page\":65536"),
        "aarch64 SMG executable was not built for 64 KiB page compatibility: {stats}"
    );
}

#[test]
fn smg_binary_applies_the_server_malloc_conf() {
    // jemalloc skips a misspelled entry with a warning on stderr and runs on, so each one is read
    // back here.
    let stats = jemalloc_stats("stats_print:true,stats_print_opts:J")
        .expect("jemalloc statistics from the SMG executable");
    let opt = opt_section(&stats).expect("an \"opt\" section in the jemalloc statistics");
    for expected in [
        // jemalloc does not compile background-thread support for Mach-O.
        #[cfg(not(target_vendor = "apple"))]
        "\"background_thread\":true",
        "\"dirty_decay_ms\":10000",
        "\"muzzy_decay_ms\":0",
        "\"narenas\":16",
    ] {
        assert!(
            opt.contains(expected),
            "jemalloc did not take the executable's malloc_conf ({expected} missing): {opt}"
        );
    }
    assert_eq!(
        option_number(opt, "oversize_threshold"),
        Some(32 << 20),
        "jemalloc did not take the executable's oversize_threshold: {opt}"
    );
}

#[test]
fn environment_overrides_the_server_malloc_conf_entry_by_entry() {
    let stats = jemalloc_stats(
        "stats_print:true,stats_print_opts:J,background_thread:false,dirty_decay_ms:2000",
    )
    .expect("jemalloc statistics from the SMG executable");
    let opt = opt_section(&stats).expect("an \"opt\" section in the jemalloc statistics");
    for expected in [
        #[cfg(not(target_vendor = "apple"))]
        "\"background_thread\":false",
        "\"dirty_decay_ms\":2000",
        "\"muzzy_decay_ms\":0",
    ] {
        assert!(
            opt.contains(expected),
            "_RJEM_MALLOC_CONF did not override the executable's malloc_conf ({expected} missing): {opt}"
        );
    }
}
