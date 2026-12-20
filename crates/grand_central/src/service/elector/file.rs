//! Network filesystems may ignore advisory locks between hosts. Hold the exclusive `<path>.lock`
//! from comparison through directory sync.

use std::{
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use super::{ConditionalWriteOutcome, ElectError, LeaseBackend, LeaseRecord};

#[derive(Debug)]
pub struct FileLease {
    path: PathBuf,
    lock: PathBuf,
    tmp: PathBuf,
    durable_term: Option<u64>,
}

impl FileLease {
    /// A lease kept in the file at `path`, whose directory must exist.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let lock = with_suffix(&path, ".lock");
        let tmp = with_suffix(&path, ".tmp");
        Self {
            path,
            lock,
            tmp,
            durable_term: None,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn io(&self, source: io::Error) -> ElectError {
        ElectError::Io {
            place: self.place(),
            source,
        }
    }

    fn read_record(&self, empty_is_free: bool) -> Result<Option<LeaseRecord>, ElectError> {
        let bytes = match fs::read(&self.path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                #[cfg(test)]
                tests::before_missing_dir_check();
                match self.read_missing(err)? {
                    Some(bytes) => bytes,
                    None => return Ok(None),
                }
            }
            Err(err) => return Err(self.io(err)),
        };
        // An empty lease is free. An empty term file has lost the bound we need.
        if empty_is_free && bytes.iter().all(u8::is_ascii_whitespace) {
            return Ok(None);
        }
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|err| ElectError::Malformed {
                place: self.place(),
                detail: err.to_string(),
            })
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos"),
        any(feature = "operator", feature = "wasm")
    ))]
    fn read_missing(&self, original: io::Error) -> Result<Option<Vec<u8>>, ElectError> {
        use io::Read;
        use rustix::fs::{Mode, OFlags};

        let Some(name) = self.path.file_name() else {
            return Err(self.io(original));
        };
        #[cfg(target_os = "linux")]
        let dir_flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC;
        #[cfg(target_os = "macos")]
        let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
        let dir = rustix::io::retry_on_intr(|| {
            rustix::fs::open(directory_of(&self.path), dir_flags, Mode::empty())
        })
        .map_err(|err| self.io(err.into()))?;
        let opened = match rustix::io::retry_on_intr(|| {
            rustix::fs::openat(&dir, name, OFlags::RDONLY | OFlags::CLOEXEC, Mode::empty())
        }) {
            Ok(fd) => fd,
            Err(err) => {
                let err: io::Error = err.into();
                return if err.kind() == io::ErrorKind::NotFound {
                    Ok(None)
                } else {
                    Err(self.io(err))
                };
            }
        };
        let mut bytes = Vec::new();
        File::from(opened)
            .read_to_end(&mut bytes)
            .map_err(|err| self.io(err))?;
        Ok(Some(bytes))
    }

    #[cfg(not(all(
        any(target_os = "linux", target_os = "macos"),
        any(feature = "operator", feature = "wasm")
    )))]
    fn read_missing(&self, original: io::Error) -> Result<Option<Vec<u8>>, ElectError> {
        match fs::metadata(directory_of(&self.path)) {
            Ok(meta) if meta.is_dir() => match fs::read(&self.path) {
                Ok(bytes) => Ok(Some(bytes)),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(err) => Err(self.io(err)),
            },
            Ok(_) => Err(self.io(original)),
            Err(dir_err) => Err(self.io(dir_err)),
        }
    }

    pub(super) fn read_term(&self) -> Result<LeaseRecord, ElectError> {
        match LeaseRecord::checked(self.read_record(false)?)? {
            None => Ok(LeaseRecord::default()),
            Some(record) if record.term != 0 && record == saved_term(&record) => Ok(record),
            _ => Err(ElectError::Malformed {
                place: self.place(),
                detail: "expected the last issued term".to_owned(),
            }),
        }
    }
}

fn saved_term(record: &LeaseRecord) -> LeaseRecord {
    LeaseRecord {
        renewed_at_micros: record.renewed_at_micros,
        ..LeaseRecord::term_only(record.term)
    }
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path
        .file_name()
        .map(OsStr::to_os_string)
        .unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

enum WriteKind<'a> {
    Lease,
    Term,
    Refresh {
        issued: &'a mut FileLease,
        last: &'a LeaseRecord,
    },
}

impl FileLease {
    fn sync_directory(&self) -> Result<(), ElectError> {
        #[cfg(not(test))]
        let sync = File::sync_all;
        #[cfg(test)]
        let sync = tests::sync_directory;
        File::open(directory_of(&self.path))
            .and_then(|dir| sync(&dir))
            .map_err(|err| self.io(err))
    }

    fn replace(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
        kind: WriteKind<'_>,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        // Truncating the lock file rewrites its inode and can stall renewals on a busy disk.
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.lock)
            .map_err(|err| self.io(err))?;
        lock.lock().map_err(|err| self.io(err))?;
        if self.read_record(!matches!(kind, WriteKind::Term))?.as_ref() != expected {
            return Ok(ConditionalWriteOutcome::Moved);
        }
        let refresh = matches!(kind, WriteKind::Refresh { .. });
        let renewal = expected.is_some_and(|old| {
            old.term == record.term
                && old.holder == record.holder
                && old.acquired_at_micros == record.acquired_at_micros
        });
        // A retry can see its own unsynced rename. Confirm it under the lock
        // before moving the timestamp, or a failed sync can keep standbys waiting.
        if renewal && !refresh && self.durable_term != Some(record.term) {
            self.sync_directory()?;
        }
        let tmp = File::create(&self.tmp).map_err(|err| self.io(err))?;
        let written = self.write_and_rename(tmp, expected, record, kind);
        if !matches!(written, Ok(ConditionalWriteOutcome::Done)) {
            // The lock still keeps the next writer from reusing this path.
            let _ = fs::remove_file(&self.tmp);
            return written;
        }
        // A refresh saved the term in the other file before the rename.
        let synced = self.sync_directory();
        if !refresh && !renewal {
            self.durable_term = None;
            synced?;
        }
        self.durable_term = Some(record.term);
        Ok(ConditionalWriteOutcome::Done)
    }

    fn write_and_rename(
        &self,
        mut tmp: File,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
        kind: WriteKind<'_>,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let mut line = serde_json::to_vec(record).map_err(|err| ElectError::Malformed {
            place: self.place(),
            detail: err.to_string(),
        })?;
        line.push(b'\n');
        tmp.write_all(&line).map_err(|err| self.io(err))?;
        tmp.sync_all().map_err(|err| self.io(err))?;
        drop(tmp);
        if let WriteKind::Refresh { issued, last } = kind {
            issued.save_term(last, record)?;
            if self.read_record(true)?.as_ref() != expected {
                return Ok(ConditionalWriteOutcome::Moved);
            }
        }
        fs::rename(&self.tmp, &self.path).map_err(|err| self.io(err))?;
        Ok(ConditionalWriteOutcome::Done)
    }

    pub(super) fn refresh(
        &mut self,
        expected: Option<&LeaseRecord>,
        next: &LeaseRecord,
        issued: &mut Self,
        last: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let outcome = self.replace(expected, next, WriteKind::Refresh { issued, last })?;
        if outcome == ConditionalWriteOutcome::Done && issued.read_term()? != saved_term(next) {
            return Err(issued.changed());
        }
        Ok(outcome)
    }

    pub(super) fn save_term(
        &mut self,
        last: &LeaseRecord,
        next: &LeaseRecord,
    ) -> Result<(), ElectError> {
        let expected = (last.term != 0).then_some(last);
        let record = saved_term(next);
        let saved = self.replace(expected, &record, WriteKind::Term)?;
        if saved == ConditionalWriteOutcome::Moved || self.read_term()? != record {
            return Err(self.changed());
        }
        Ok(())
    }

    fn changed(&self) -> ElectError {
        self.io(io::Error::other(
            "the saved term or renewal changed during the write",
        ))
    }
}

impl LeaseBackend for FileLease {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.read_record(true)
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.replace(expected, record, WriteKind::Lease)
    }

    fn place(&self) -> String {
        self.path.display().to_string()
    }
}

fn directory_of(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/elector/file/tests.rs"]
mod tests;
