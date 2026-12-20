//! Test fixtures shared across the crate's unit tests.

use std::{
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    time::Duration,
};

use async_trait::async_trait;
use chrono::{DateTime, Utc};

use crate::{
    core::{
        ConversationId, ConversationItem, ConversationItemId, ConversationItemResult,
        ConversationItemStorage, ListParams, NewConversationItem,
    },
    memory::MemoryConversationItemStorage,
};

pub(crate) struct NeverSaysEnded(pub(crate) MemoryConversationItemStorage);

#[async_trait]
impl ConversationItemStorage for NeverSaysEnded {
    async fn create_item(
        &self,
        item: NewConversationItem,
    ) -> ConversationItemResult<ConversationItem> {
        self.0.create_item(item).await
    }

    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()> {
        self.0.link_item(conversation_id, item_id, added_at).await
    }

    async fn list_items(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<Vec<ConversationItem>> {
        self.0.list_items(conversation_id, params).await
    }

    async fn list_page(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<(Vec<ConversationItem>, bool)> {
        Ok((self.0.list_items(conversation_id, params).await?, false))
    }

    async fn get_item(
        &self,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<Option<ConversationItem>> {
        self.0.get_item(item_id).await
    }

    async fn is_item_linked(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<bool> {
        self.0.is_item_linked(conversation_id, item_id).await
    }

    async fn delete_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<()> {
        self.0.delete_item(conversation_id, item_id).await
    }
}

pub(crate) async fn a_conversation_of(
    store: &dyn ConversationItemStorage,
    rows: usize,
) -> (ConversationId, Vec<ConversationItemId>) {
    let conversation_id = ConversationId::from("conv_pages");
    let mut ids = Vec::new();
    let mut added_at = DateTime::UNIX_EPOCH;
    for _ in 0..rows {
        let item = store
            .create_item(NewConversationItem {
                id: None,
                response_id: None,
                item_type: "message".to_string(),
                role: Some("user".to_string()),
                content: serde_json::json!([]),
                status: Some("completed".to_string()),
                tenant: None,
            })
            .await
            .unwrap();
        added_at += chrono::TimeDelta::seconds(1);
        store
            .link_item(&conversation_id, &item.id, added_at)
            .await
            .unwrap();
        ids.push(item.id);
    }
    (conversation_id, ids)
}

/// Refuses connections on a port no other test is given: it holds a connection, not a listener.
#[must_use = "the address is refused only while this value lives"]
pub(crate) struct RefusedAddress {
    _connection: (TcpStream, TcpStream),
    addr: SocketAddr,
}

impl RefusedAddress {
    pub(crate) fn reserve() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback port of the system's choice");
        let addr = listener.local_addr().expect("the bound address");
        let dialed = TcpStream::connect(addr).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        drop(listener);
        // A child process forked before the drop answers until its exec.
        while TcpStream::connect(addr).is_ok() {
            std::thread::sleep(Duration::from_millis(1));
        }
        Self {
            _connection: (dialed, accepted),
            addr,
        }
    }

    pub(crate) fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub(crate) fn port(&self) -> u16 {
        self.addr.port()
    }
}

#[cfg(test)]
mod tests {
    use std::{io::ErrorKind, net::TcpStream};

    use tokio::net::TcpSocket;

    use super::RefusedAddress;

    #[test]
    fn the_held_port_is_one_a_listener_may_bind_beside() {
        let refused = RefusedAddress::reserve();
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket.set_reuseaddr(true).expect("address reuse");
        socket.bind(refused.addr()).expect(
            "only a port a bind owns takes this: a dial never picks such a port as its own source",
        );
    }

    #[test]
    fn the_address_refuses_connections_and_keeps_its_port() {
        let refused = RefusedAddress::reserve();
        let error = TcpStream::connect(refused.addr()).expect_err("nothing answers there");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
        let taken = TcpSocket::new_v4()
            .expect("a TCP socket")
            .bind(refused.addr())
            .expect_err("the port is held");
        assert_eq!(taken.kind(), ErrorKind::AddrInUse, "{taken}");
        assert_eq!(refused.addr().port(), refused.port());
    }
}
