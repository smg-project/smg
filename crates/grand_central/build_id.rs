use std::{
    fs,
    hash::{DefaultHasher, Hasher},
    io,
    path::Path,
};

pub(crate) const PROTOS: [&str; 2] = [
    "contracts/policy_plugin.proto",
    "contracts/grand_central.proto",
];

pub(crate) fn inputs() -> impl Iterator<Item = &'static str> {
    PROTOS
        .into_iter()
        .chain(["build.rs", "build_id.rs", "contracts/smg-policy.wit"])
}

// The gateway and controller may be built separately from source trees without .git.
pub(crate) fn source_id(root: &Path) -> io::Result<u64> {
    let mut sources: Vec<_> = inputs().map(|file| root.join(file)).collect();
    let mut dirs = vec![root.join("src")];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                dirs.push(entry.path());
            } else if entry.path().extension().is_some_and(|ext| ext == "rs") {
                sources.push(entry.path());
            }
        }
    }
    sources.sort_unstable();
    let mut build = DefaultHasher::new();
    for source in sources {
        let bytes = fs::read(source)?;
        build.write(&(bytes.len() as u64).to_be_bytes());
        build.write(&bytes);
    }
    Ok(build.finish())
}
