//! The lease file (design 10.1): one JSON line at a path on a local
//! filesystem, rewritten whole at every renewal. The compare-and-swap is a
//! read under an exclusive advisory lock on the lock file beside it
//! (`<path>.lock`, held for one write), a write of `<path>.tmp` synced to
//! the disk, a rename over the path and a sync of the directory: a reader
//! without the lock (an operator, a candidate's `read`) sees the old record
//! or the new one, never a torn or empty file, and a host crash leaves one
//! of the two as well, so the term survives the host. A deleted or emptied
//! file is waited out by a replica that saw its record held, for that
//! record's duration, and taken above the highest term that replica saw. A
//! take of a file that holds no record leads one renew deadline later: a
//! holder still alive has fenced itself by then. Controllers save the term
//! and last renewal in `<path>.term` so a restore cannot repeat an id or
//! hide a renewal from a standby that saw the restored record earlier.
//! Local filesystems only: the lock is the standard library's advisory lock,
//! which a network filesystem need not honour between hosts.

use std::{
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use super::{ConditionalWriteOutcome, ElectError, LeaseBackend, LeaseRecord};

/// The lease at a path; see the module documentation.
#[derive(Debug)]
pub struct FileLease {
    path: PathBuf,
    lock: PathBuf,
    tmp: PathBuf,
    durable_term: Option<u64>,
}

impl FileLease {
    /// The lease at `path`, with `<path>.lock` and `<path>.tmp` beside it.
    /// Nothing is opened until the first call; the directory must exist.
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
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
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
        // Opened, never truncated: a truncate rewrites the lock file's inode
        // at every write of the lease, and on a disk under load that waits
        // for the filesystem where an open of a file that exists does not.
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.lock)
            .map_err(|err| self.io(err))?;
        // Released when `lock` drops, on every path out of here.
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

/// The directory a lease path lives in: the working directory for a bare
/// file name.
fn directory_of(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/elector/file/tests.rs"]
mod tests;
