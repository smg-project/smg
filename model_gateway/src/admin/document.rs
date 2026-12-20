//! A typed document held in force, read without a lock and replaced by one writer at a time; the
//! ETag is the quoted SHA-256 of the document as JSON.

use std::sync::Arc;

use arc_swap::ArcSwap;
use chrono::{DateTime, Utc};
use parking_lot::{Mutex, MutexGuard};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub const STARTUP_PRINCIPAL: &str = "startup";

#[derive(Debug, Clone, Serialize)]
pub struct Applied<T> {
    pub document: T,
    /// 1 for the document the start read, one more per application.
    pub revision: u64,
    pub etag: String,
    pub applied_at: DateTime<Utc>,
    pub principal: String,
}

pub struct AdminDocument<T> {
    live: ArcSwap<Applied<T>>,
    /// One writer at a time: the check of the ETag read, the application to
    /// the component the document drives and the swap happen in one turn.
    writer: Mutex<()>,
}

impl<T: Serialize> AdminDocument<T> {
    pub fn from_startup(document: T) -> Result<Self, serde_json::Error> {
        let etag = etag(&document)?;
        Ok(Self {
            live: ArcSwap::from_pointee(Applied {
                document,
                revision: 1,
                etag,
                applied_at: Utc::now(),
                principal: STARTUP_PRINCIPAL.to_string(),
            }),
            writer: Mutex::new(()),
        })
    }

    pub fn load(&self) -> Arc<Applied<T>> {
        self.live.load_full()
    }

    pub fn write(&self) -> Writer<'_, T> {
        Writer {
            holder: self,
            _turn: self.writer.lock(),
        }
    }
}

pub struct Writer<'a, T> {
    holder: &'a AdminDocument<T>,
    _turn: MutexGuard<'a, ()>,
}

impl<T: Serialize> Writer<'_, T> {
    pub fn live(&self) -> Arc<Applied<T>> {
        self.holder.load()
    }

    /// The caller computes `etag` with [`etag`].
    pub fn apply(&self, document: T, etag: String, principal: &str) -> Arc<Applied<T>> {
        let applied = Arc::new(Applied {
            document,
            revision: self.live().revision + 1,
            etag,
            applied_at: Utc::now(),
            principal: principal.to_string(),
        });
        self.holder.live.store(Arc::clone(&applied));
        applied
    }
}

pub fn etag<T: Serialize>(document: &T) -> Result<String, serde_json::Error> {
    let digest = Sha256::digest(serde_json::to_vec(document)?);
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(format!("\"{hex}\""))
}

#[cfg(test)]
#[path = "../../tests/unit/admin/document/tests.rs"]
mod tests;
