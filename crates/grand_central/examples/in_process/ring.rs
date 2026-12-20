use smg_grand_central::{engine::WorkerId, policies::consistent_hashing::LentRing};

#[derive(Debug)]
struct Node {
    at: u64,
    address: Box<str>,
    id: WorkerId,
}

#[derive(Debug)]
pub struct Ring(Box<[Node]>);

/// 64-bit FNV-1a gives the same position across processes. The final mix spreads
/// keys that differ only in their last bytes.
fn place(text: &str) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let hash = text.bytes().fold(OFFSET, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(PRIME)
    });
    let hash = (hash ^ (hash >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    let hash = (hash ^ (hash >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^ (hash >> 33)
}

impl Ring {
    pub fn of<'a>(addresses: impl Iterator<Item = &'a str>) -> Self {
        let node = |address: &str| Node {
            at: place(address),
            address: address.into(),
            id: WorkerId::from_address(address),
        };
        let mut nodes: Vec<Node> = addresses.map(node).collect();
        nodes.sort_unstable_by(|one, other| {
            let (one, other) = ((one.at, &one.address), (other.at, &other.address));
            one.cmp(&other)
        });
        Self(nodes.into())
    }

    fn from(&self, position: u64) -> impl Iterator<Item = &Node> {
        let start = self.0.partition_point(|node| node.at < position);
        let (before, behind) = self.0.split_at(start);
        behind.iter().chain(before)
    }

    /// The ring's addresses in walk order from `value`'s position; the first, if any, owns `value`.
    pub fn walked(&self, value: &str) -> impl Iterator<Item = &str> {
        self.from(place(value)).map(|node| &*node.address)
    }
}

impl LentRing for Ring {
    fn position(&self, key: &str) -> u64 {
        place(key)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let _ = self.from(position).any(|node| take(&node.address));
    }

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        let _ = self.from(position).any(|node| take(node.id));
    }
}
