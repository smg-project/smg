use serde::Deserialize;

use crate::written::{key_written, Written};

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gateway {
    #[serde(default)]
    pub args: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controller {
    pub replicas: Vec<String>,
    #[serde(default, deserialize_with = "key_written")]
    pub copies: Written<bool>,
    #[serde(default, deserialize_with = "key_written")]
    pub dial: Written<String>,
}
