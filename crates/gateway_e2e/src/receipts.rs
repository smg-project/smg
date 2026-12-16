//! Per-request IDs sent by the harness and worker receipts read per ID.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

/// The HTTP header carrying each request's harness-assigned or explicit ID.
pub const REQUEST_ID_HEADER: &str = "x-request-id";
const MAX_SLUG_BYTES: usize = 32;
const UUID_LEN: usize = 36;

/// One request sent by a script step, with the ID it carried.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sent {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_id: Option<String>,
    pub send: String,
    pub number: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub open: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rid: Option<String>,
}

/// One generation-request arrival recorded by a mock worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Receipt {
    pub worker: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    pub seq: u64,
    pub arrived_unix_ns: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_request_id: Option<String>,
}

/// Every request the script sent and every worker receipt indexed by request ID.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Receipts {
    #[serde(skip)]
    next: u64,
    #[serde(skip)]
    reserved: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sent: Vec<Sent>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_id: BTreeMap<String, Vec<Receipt>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmatched: Vec<Receipt>,
}

impl Receipts {
    /// Reserves an explicit ID so generated IDs will not collide with it.
    pub fn reserve(&mut self, id: impl Into<String>) {
        self.reserved.insert(id.into());
    }

    /// Registers one request and returns its ID (explicit if given, else generated).
    pub fn issue(
        &mut self,
        send: &str,
        number: u32,
        to: Option<&str>,
        open: bool,
        explicit_id: Option<&str>,
        rid: Option<&str>,
    ) -> String {
        let id = match explicit_id {
            Some(id) => {
                self.next += 1;
                id.to_string()
            }
            None => loop {
                self.next += 1;
                let candidate = generated_id(self.next, send);
                if !self.reserved.contains(&candidate) {
                    break candidate;
                }
            },
        };
        self.reserved.insert(id.clone());
        if let Some(rid) = rid {
            self.reserved.insert(rid.to_string());
        }
        self.sent.push(Sent {
            id: id.clone(),
            sent_id: None,
            send: send.to_string(),
            number,
            to: to.map(str::to_string),
            open,
            rid: rid.map(str::to_string),
        });
        id
    }

    /// Updates a sent request's ID when the gateway echoed a different one,
    /// preserving the original wire header in `sent_id` for HTTP worker receipts.
    pub fn rebind(&mut self, send: &str, number: u32, echoed_id: &str) {
        if let Some(entry) = self
            .sent
            .iter_mut()
            .find(|entry| entry.send == send && entry.number == number)
        {
            if entry.id != echoed_id {
                entry.sent_id.get_or_insert_with(|| entry.id.clone());
                entry.id = echoed_id.to_string();
                self.reserved.insert(entry.id.clone());
            }
        }
    }

    /// Indexes worker receipts against `sent` IDs, ordered by arrival time per ID.
    pub fn ingest(&mut self, receipts: impl IntoIterator<Item = Receipt>) {
        self.by_id.clear();
        self.unmatched.clear();
        let known: BTreeSet<&str> = self.sent.iter().map(|entry| entry.id.as_str()).collect();
        let unique_sent_ids = unique_map(self.sent.iter().filter_map(|entry| {
            entry
                .sent_id
                .as_deref()
                .map(|sent_id| (sent_id, entry.id.as_str()))
        }));
        let unique_rids = unique_map(self.sent.iter().filter_map(|entry| {
            entry
                .rid
                .as_deref()
                .filter(|rid| !rid.is_empty())
                .map(|rid| (rid, entry.id.as_str()))
        }));

        for receipt in receipts {
            match resolve(&receipt, &known, &unique_sent_ids, &unique_rids) {
                Some(id) => self.by_id.entry(id).or_default().push(receipt),
                None => self.unmatched.push(receipt),
            }
        }
        for group in self.by_id.values_mut() {
            group.sort_by_key(|receipt| (receipt.arrived_unix_ns, receipt.seq));
        }
        self.unmatched
            .sort_by_key(|receipt| (receipt.arrived_unix_ns, receipt.seq));
    }

    /// Worker receipts recorded for `id`, in arrival order.
    pub fn of(&self, id: &str) -> &[Receipt] {
        self.by_id.get(id).map_or(&[], Vec::as_slice)
    }

    /// Number of worker arrivals recorded for `id`.
    pub fn attempts(&self, id: &str) -> usize {
        self.of(id).len()
    }

    /// Worker names that received `id`, in arrival order.
    pub fn workers_of(&self, id: &str) -> Vec<&str> {
        self.of(id)
            .iter()
            .map(|receipt| receipt.worker.as_str())
            .collect()
    }

    /// Every request of `send` paired with its worker receipts.
    pub fn of_send<'a>(&'a self, send: &'a str) -> impl Iterator<Item = (&'a Sent, &'a [Receipt])> {
        self.sent
            .iter()
            .filter(move |entry| entry.send == send)
            .map(|entry| (entry, self.of(&entry.id)))
    }

    /// Every request sent to a gateway (excluding direct `send.to` worker requests).
    pub fn gateway_sent(&self) -> impl Iterator<Item = &Sent> {
        self.sent.iter().filter(|entry| entry.to.is_none())
    }

    /// Total worker receipts recorded across matched and unmatched entries.
    pub fn total_received(&self) -> usize {
        let matched: usize = self.by_id.values().map(Vec::len).sum();
        matched + self.unmatched.len()
    }
}

fn generated_id(seq: u64, send: &str) -> String {
    let slug: String = send
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(MAX_SLUG_BYTES)
        .collect();
    if slug.is_empty() {
        format!("e2e-{seq}")
    } else {
        format!("e2e-{seq}-{slug}")
    }
}

fn unique_map<'a>(pairs: impl Iterator<Item = (&'a str, &'a str)>) -> HashMap<&'a str, &'a str> {
    let mut seen: HashMap<&'a str, Option<&'a str>> = HashMap::new();
    for (key, value) in pairs {
        seen.entry(key)
            .and_modify(|slot| *slot = None)
            .or_insert(Some(value));
    }
    seen.into_iter()
        .filter_map(|(key, value)| value.map(|value| (key, value)))
        .collect()
}

fn resolve(
    receipt: &Receipt,
    known: &BTreeSet<&str>,
    unique_sent_ids: &HashMap<&str, &str>,
    unique_rids: &HashMap<&str, &str>,
) -> Option<String> {
    if let Some(id) = receipt.x_request_id.as_deref() {
        if known.contains(id) {
            return Some(id.to_string());
        }
        if let Some(current) = unique_sent_ids.get(id) {
            return Some((*current).to_string());
        }
    }
    if receipt.request_id.is_empty() {
        return None;
    }
    resolve_wire_id(&receipt.request_id, known, unique_rids)
}

fn match_candidate(
    candidate: &str,
    known: &BTreeSet<&str>,
    unique_rids: &HashMap<&str, &str>,
) -> Option<String> {
    if known.contains(candidate) {
        return Some(candidate.to_string());
    }
    unique_rids.get(candidate).map(|id| (*id).to_string())
}

// gRPC routers append `-{uuid}` (and pair/encode/batch suffixes) to inbound IDs.
fn resolve_wire_id(
    wire: &str,
    known: &BTreeSet<&str>,
    unique_rids: &HashMap<&str, &str>,
) -> Option<String> {
    let mut current = wire;
    if let Some(found) = match_candidate(current, known, unique_rids) {
        return Some(found);
    }
    if let Some(stripped) = current
        .strip_suffix("-prefill")
        .or_else(|| current.strip_suffix("-decode"))
    {
        current = stripped;
        if let Some(found) = match_candidate(current, known, unique_rids) {
            return Some(found);
        }
    }
    if let Some(before_sub) = strip_digits_suffix(current) {
        if let Some(base) = strip_uuid_suffix(before_sub) {
            if let Some(found) = match_candidate(base, known, unique_rids) {
                return Some(found);
            }
        }
    }
    if let Some(base) = strip_uuid_suffix(current) {
        current = base;
        if let Some(found) = match_candidate(current, known, unique_rids) {
            return Some(found);
        }
    }
    if let Some(before_encode) = current.strip_suffix("-encode") {
        if let Some(found) = match_candidate(before_encode, known, unique_rids) {
            return Some(found);
        }
        if let Some(base) = strip_uuid_suffix(before_encode) {
            if let Some(found) = match_candidate(base, known, unique_rids) {
                return Some(found);
            }
        }
    }
    if let Some(before_batch) = strip_batch_suffix(current) {
        if let Some(found) = match_candidate(before_batch, known, unique_rids) {
            return Some(found);
        }
    }
    None
}

fn strip_uuid_suffix(text: &str) -> Option<&str> {
    let prefix_len = text.len().checked_sub(UUID_LEN + 1)?;
    let (base, tail) = text.split_at_checked(prefix_len)?;
    let uuid = tail.strip_prefix('-')?;
    is_uuid(uuid).then_some(base)
}

fn is_uuid(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != UUID_LEN {
        return false;
    }
    bytes.iter().enumerate().all(|(index, byte)| match index {
        8 | 13 | 18 | 23 => *byte == b'-',
        _ => byte.is_ascii_hexdigit(),
    })
}

fn strip_digits_suffix(text: &str) -> Option<&str> {
    let (base, digits) = text.rsplit_once('-')?;
    (!digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())).then_some(base)
}

fn strip_batch_suffix(text: &str) -> Option<&str> {
    let (base, sub) = text.rsplit_once("-p")?;
    (!sub.is_empty() && sub.bytes().all(|byte| byte.is_ascii_digit())).then_some(base)
}

#[cfg(test)]
#[path = "../tests/unit/receipts/tests.rs"]
mod tests;
