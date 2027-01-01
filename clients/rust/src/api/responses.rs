use std::fmt::Write as _;

use openai_protocol::responses::{ResponsesRequest, ResponsesResponse};

use crate::{transport::Transport, SmgError};

/// Responses API (`/v1/responses`).
pub struct Responses {
    transport: Transport,
}

impl Responses {
    pub(crate) fn new(transport: Transport) -> Self {
        Self { transport }
    }

    pub async fn create(&self, request: &ResponsesRequest) -> Result<ResponsesResponse, SmgError> {
        let resp = self.transport.post("/v1/responses", request).await?;
        let body = resp.text().await.map_err(SmgError::Connection)?;
        serde_json::from_str(&body).map_err(SmgError::from)
    }

    /// Retrieve an existing response by ID.
    pub async fn get(&self, response_id: &str) -> Result<ResponsesResponse, SmgError> {
        let resp = self.transport.get(&response_path(response_id, "")?).await?;
        let body = resp.text().await.map_err(SmgError::Connection)?;
        serde_json::from_str(&body).map_err(SmgError::from)
    }

    /// Delete a response by ID.
    pub async fn delete(&self, response_id: &str) -> Result<(), SmgError> {
        self.transport
            .delete(&response_path(response_id, "")?)
            .await?;
        Ok(())
    }

    /// Cancel an in-progress response.
    pub async fn cancel(&self, response_id: &str) -> Result<ResponsesResponse, SmgError> {
        let resp = self
            .transport
            .post(
                &response_path(response_id, "/cancel")?,
                &serde_json::json!({}),
            )
            .await?;
        let body = resp.text().await.map_err(SmgError::Connection)?;
        serde_json::from_str(&body).map_err(SmgError::from)
    }

    /// List input items for a response: the first page with the route's defaults (a page of 20, the
    /// newest item first).
    pub async fn list_input_items(&self, response_id: &str) -> Result<serde_json::Value, SmgError> {
        self.list_input_items_page(response_id, &InputItemsQuery::default())
            .await
    }

    /// The next page is the same call with `after` set to this page's `last_id`.
    pub async fn list_input_items_page(
        &self,
        response_id: &str,
        query: &InputItemsQuery,
    ) -> Result<serde_json::Value, SmgError> {
        let resp = self
            .transport
            .get_with_query(&response_path(response_id, "/input_items")?, &query.pairs())
            .await?;
        let body = resp.text().await.map_err(SmgError::Connection)?;
        serde_json::from_str(&body).map_err(SmgError::from)
    }
}

fn response_path(response_id: &str, suffix: &str) -> Result<String, SmgError> {
    if matches!(response_id, "" | "." | "..") {
        return Err(SmgError::Stream(format!(
            "invalid response_id: {response_id:?}"
        )));
    }
    let mut path = String::from("/v1/responses/");
    for byte in response_id.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            path.push(char::from(byte));
        } else {
            let _ = write!(path, "%{byte:02X}");
        }
    }
    path.push_str(suffix);
    Ok(path)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputItemsOrder {
    Asc,
    Desc,
}

impl InputItemsOrder {
    fn as_str(self) -> &'static str {
        match self {
            Self::Asc => "asc",
            Self::Desc => "desc",
        }
    }
}

/// A field left `None` or empty sends nothing and the route applies its default (a page of 20, the
/// newest first, from the first item).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputItemsQuery {
    /// The page size, 1 to 100.
    pub limit: Option<u32>,
    pub order: Option<InputItemsOrder>,
    pub after: Option<String>,
    pub include: Vec<String>,
}

impl InputItemsQuery {
    fn pairs(&self) -> Vec<(&'static str, String)> {
        let mut pairs = Vec::with_capacity(3 + self.include.len());
        if let Some(limit) = self.limit {
            pairs.push(("limit", limit.to_string()));
        }
        if let Some(order) = self.order {
            pairs.push(("order", order.as_str().to_string()));
        }
        if let Some(after) = &self.after {
            pairs.push(("after", after.clone()));
        }
        pairs.extend(self.include.iter().map(|field| ("include", field.clone())));
        pairs
    }
}

#[cfg(test)]
#[path = "../../tests/unit/api/responses/tests.rs"]
mod tests;
