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
    pub echoed_id: Option<String>,
    pub send: String,
    pub number: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub open: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rid: Option<String>,
}

impl Sent {
    /// The gateway's effective request ID: echoed if different, else the sent ID.
    pub fn effective_id(&self) -> &str {
        self.echoed_id.as_deref().unwrap_or(&self.id)
    }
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ambiguous: BTreeMap<String, String>,
}

impl Receipts {
    /// Reserves an explicit ID and its derived wire base prefixes so generated IDs will not collide.
    pub fn reserve(&mut self, id: impl Into<String>) {
        let id = id.into();
        for base in derived_bases(&id) {
            self.reserved.insert(base.to_string());
        }
        self.reserved.insert(id);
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
                self.reserve(id);
                id.to_string()
            }
            None => loop {
                self.next += 1;
                let candidate = generated_id(self.next, send);
                if !self.reserved.contains(&candidate)
                    && derived_bases(&candidate)
                        .iter()
                        .all(|base| !self.reserved.contains(*base))
                {
                    self.reserved.insert(candidate.clone());
                    break candidate;
                }
            },
        };
        if let Some(rid) = rid {
            self.reserve(rid);
        }
        self.sent.push(Sent {
            id: id.clone(),
            echoed_id: None,
            send: send.to_string(),
            number,
            to: to.map(str::to_string),
            open,
            rid: rid.map(str::to_string),
        });
        id
    }

    /// Records the gateway-echoed `x-request-id` when it differs from the sent ID,
    /// keeping `Sent.id` stable as the per-request key.
    pub fn rebind(&mut self, send: &str, number: u32, echoed_id: &str) {
        if let Some(entry) = self
            .sent
            .iter_mut()
            .find(|entry| entry.send == send && entry.number == number)
        {
            if entry.id != echoed_id {
                entry.echoed_id = Some(echoed_id.to_string());
                self.reserve(echoed_id);
            }
        }
    }

    /// Indexes worker receipts against `sent` IDs, ordered by arrival time per ID.
    pub fn ingest(&mut self, receipts: impl IntoIterator<Item = Receipt>) {
        self.by_id.clear();
        self.unmatched.clear();
        self.ambiguous.clear();

        let mut http_owners: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut wire_owners: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, entry) in self.sent.iter().enumerate() {
            add_owner(&mut http_owners, entry.id.as_str(), idx);
            add_owner(&mut wire_owners, entry.id.as_str(), idx);
            if let Some(echoed) = entry.echoed_id.as_deref() {
                add_owner(&mut http_owners, echoed, idx);
                add_owner(&mut wire_owners, echoed, idx);
            }
            if let Some(rid) = entry.rid.as_deref().filter(|rid| !rid.is_empty()) {
                add_owner(&mut wire_owners, rid, idx);
            }
        }

        for entry in &self.sent {
            for key in [Some(entry.id.as_str()), entry.echoed_id.as_deref()]
                .into_iter()
                .flatten()
            {
                if http_owners.get(key).is_some_and(|owners| owners.len() > 1) {
                    self.ambiguous.entry(entry.id.clone()).or_insert_with(|| {
                        format!("effective request id `{key}` is shared by multiple requests")
                    });
                }
            }
        }

        for receipt in receipts {
            match resolve(&receipt, &http_owners, &wire_owners) {
                Resolved::Matched(idx) => {
                    let id = self.sent[idx].id.clone();
                    self.by_id.entry(id).or_default().push(receipt);
                }
                Resolved::Ambiguous(indices, wire) => {
                    let ids: Vec<&str> = indices
                        .iter()
                        .map(|&idx| self.sent[idx].id.as_str())
                        .collect();
                    let note = format!(
                        "receipt `{wire}` matches multiple requests ({})",
                        ids.join(", ")
                    );
                    for &idx in &indices {
                        self.ambiguous
                            .entry(self.sent[idx].id.clone())
                            .or_insert_with(|| note.clone());
                    }
                    self.unmatched.push(receipt);
                }
                Resolved::Unmatched => self.unmatched.push(receipt),
            }
        }
        for group in self.by_id.values_mut() {
            group.sort_by_key(|receipt| (receipt.arrived_unix_ns, receipt.seq));
        }
        self.unmatched
            .sort_by_key(|receipt| (receipt.arrived_unix_ns, receipt.seq));
    }

    /// Reason why `id`'s receipts cannot be unambiguously attributed, if any.
    pub fn ambiguity(&self, id: &str) -> Option<String> {
        if let Some(reason) = self.ambiguous.get(id) {
            return Some(reason.clone());
        }
        let mut own = None;
        for (idx, entry) in self.sent.iter().enumerate() {
            if entry.id == id {
                if own.is_some() {
                    return Some(format!(
                        "effective request id `{id}` is shared by multiple requests"
                    ));
                }
                own = Some((idx, entry));
            }
        }
        let (my_idx, entry) = own?;
        for key in [Some(entry.id.as_str()), entry.echoed_id.as_deref()]
            .into_iter()
            .flatten()
        {
            let shared = self.sent.iter().enumerate().any(|(idx, other)| {
                idx != my_idx && (other.id == key || other.echoed_id.as_deref() == Some(key))
            });
            if shared {
                return Some(format!(
                    "effective request id `{key}` is shared by multiple requests"
                ));
            }
        }
        None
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

fn add_owner<'a>(map: &mut HashMap<&'a str, Vec<usize>>, key: &'a str, idx: usize) {
    let owners = map.entry(key).or_default();
    if !owners.contains(&idx) {
        owners.push(idx);
    }
}

enum Resolved<'a> {
    Matched(usize),
    Ambiguous(Vec<usize>, &'a str),
    Unmatched,
}

fn resolve<'a>(
    receipt: &'a Receipt,
    http_owners: &HashMap<&str, Vec<usize>>,
    wire_owners: &HashMap<&str, Vec<usize>>,
) -> Resolved<'a> {
    if let Some(id) = receipt.x_request_id.as_deref() {
        if let Some(owners) = http_owners.get(id) {
            return match owners.as_slice() {
                [one] => Resolved::Matched(*one),
                many => Resolved::Ambiguous(many.to_vec(), id),
            };
        }
    }
    if receipt.request_id.is_empty() {
        return Resolved::Unmatched;
    }
    resolve_wire_id(&receipt.request_id, wire_owners)
}

// gRPC routers append `-{uuid}` (and pair/encode/batch suffixes) to inbound IDs.
fn resolve_wire_id<'a>(wire: &'a str, wire_owners: &HashMap<&str, Vec<usize>>) -> Resolved<'a> {
    let mut matched = Vec::new();
    for candidate in std::iter::once(wire).chain(derived_bases(wire)) {
        if let Some(owners) = wire_owners.get(candidate) {
            for &idx in owners {
                if !matched.contains(&idx) {
                    matched.push(idx);
                }
            }
        }
    }
    match matched.as_slice() {
        [] => Resolved::Unmatched,
        [one] => Resolved::Matched(*one),
        _ => {
            matched.sort_unstable();
            Resolved::Ambiguous(matched, wire)
        }
    }
}

/// Strictly shorter base IDs that SMG's gRPC routers can derive `text` from
/// by appending pair, sub-request, UUID, encode, or batch suffixes.
pub(crate) fn derived_bases<'a>(text: &'a str) -> Vec<&'a str> {
    let mut bases = Vec::new();
    let mut push = |candidate: &'a str| {
        if !candidate.is_empty() && candidate != text && !bases.contains(&candidate) {
            bases.push(candidate);
        }
    };
    let mut current = text;
    if let Some(stripped) = current
        .strip_suffix("-prefill")
        .or_else(|| current.strip_suffix("-decode"))
    {
        push(stripped);
        current = stripped;
    }
    if let Some(before_sub) = strip_digits_suffix(current) {
        if let Some(base) = strip_uuid_suffix(before_sub) {
            push(base);
            if let Some(before_batch) = strip_batch_suffix(base) {
                push(before_batch);
            }
        }
    }
    if let Some(base) = strip_uuid_suffix(current) {
        push(base);
        current = base;
    }
    if let Some(before_encode) = current.strip_suffix("-encode") {
        push(before_encode);
        if let Some(base) = strip_uuid_suffix(before_encode) {
            push(base);
            if let Some(before_batch) = strip_batch_suffix(base) {
                push(before_batch);
            }
        } else if let Some(before_batch) = strip_batch_suffix(before_encode) {
            push(before_batch);
        }
    }
    if let Some(before_batch) = strip_batch_suffix(current) {
        push(before_batch);
    }
    bases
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
