//! A Kubernetes mounted volume hands over a new set of files by one rename of its link `..data`. So
//! a reader takes `..data` once and reads every file in the directory it names: a key then always
//! fits its certificate, and two lists are always of one set.

use std::{
    collections::{BTreeSet, HashMap},
    fs, io,
    path::{Path, PathBuf},
};

const DATA_LINK: &str = "..data";

/// A read fails when the directory it took from `..data` is removed under it, which takes two
/// changes in a row.
const READ_ATTEMPTS: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerTlsFiles {
    /// In PEM: this side's certificate first, then the intermediates.
    pub cert_chain: PathBuf,
    pub private_key: PathBuf,
    /// In PEM. At least one file.
    pub roots: Vec<PathBuf>,
    /// The serial numbers no peer may have, one a line in lowercase hexadecimal; zeros at the front
    /// of a serial do not count.
    pub deny_list: Option<PathBuf>,
    /// The serial numbers a peer must have, in the same form. A file with no line admits nobody.
    pub allow_list: Option<PathBuf>,
}

impl PeerTlsFiles {
    pub(crate) fn directories(&self) -> BTreeSet<PathBuf> {
        [&self.cert_chain, &self.private_key]
            .into_iter()
            .chain(&self.roots)
            .chain(&self.deny_list)
            .chain(&self.allow_list)
            .map(|path| {
                // A volume hands over a new set in the directory that holds its `..data`, wherever
                // below it the file is.
                in_volume(path)
                    .map_or_else(|| directory_of(path), |(volume, _)| volume)
                    .to_path_buf()
            })
            .collect()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct RawSet {
    pub(crate) cert_chain: Vec<u8>,
    pub(crate) private_key: Vec<u8>,
    pub(crate) roots: Vec<Vec<u8>>,
    pub(crate) deny_list: Option<Vec<u8>>,
    pub(crate) allow_list: Option<Vec<u8>>,
}

/// `Err` names the file that did not read.
pub(crate) fn read(files: &PeerTlsFiles) -> Result<RawSet, String> {
    let mut failure = String::new();
    for _ in 0..READ_ATTEMPTS {
        match read_once(files) {
            Ok(set) => return Ok(set),
            Err(reason) => failure = reason,
        }
    }
    Err(failure)
}

fn read_once(files: &PeerTlsFiles) -> Result<RawSet, String> {
    let mut sets: HashMap<PathBuf, PathBuf> = HashMap::new();
    let mut read = |path: &Path| -> Result<Vec<u8>, String> {
        read_in_set(path, &mut sets).map_err(|e| format!("{}: {e}", path.display()))
    };
    Ok(RawSet {
        cert_chain: read(&files.cert_chain)?,
        private_key: read(&files.private_key)?,
        roots: files
            .roots
            .iter()
            .map(|path| read(path))
            .collect::<Result<_, _>>()?,
        deny_list: files.deny_list.as_deref().map(&mut read).transpose()?,
        allow_list: files.allow_list.as_deref().map(&mut read).transpose()?,
    })
}

fn read_in_set(path: &Path, sets: &mut HashMap<PathBuf, PathBuf>) -> io::Result<Vec<u8>> {
    let Some((volume, inside)) = in_volume(path) else {
        return fs::read(path);
    };
    let set = match sets.get(volume) {
        Some(set) => set,
        None => {
            let named = fs::read_link(volume.join(DATA_LINK))?;
            sets.entry(volume.to_path_buf())
                .or_insert_with(|| volume.join(named))
        }
    };
    fs::read(set.join(inside))
}

/// The directory that holds the volume's `..data`, and the file's path inside the directory
/// `..data` names; `None` for a file of no such volume.
fn in_volume(path: &Path) -> Option<(&Path, PathBuf)> {
    path.ancestors().find_map(|link| {
        let target = fs::read_link(link).ok()?;
        let inside = target.strip_prefix(DATA_LINK).ok()?;
        let below = path.strip_prefix(link).ok()?;
        // Joining an empty path would end the file's name in a separator.
        let inside = if below.as_os_str().is_empty() {
            inside.to_path_buf()
        } else {
            inside.join(below)
        };
        Some((directory_of(link), inside))
    })
}

fn directory_of(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

#[cfg(test)]
#[path = "../tests/unit/files/tests.rs"]
mod tests;
