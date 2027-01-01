//! The formats: how each model family writes reasoning and tool calls, each a `Format` table the
//! `Engine` runs.

use crate::shape::{Layout, Message};

pub mod beam;
pub mod command;
pub mod deepseek_v3;
pub mod deepseek_v3_1;
pub mod deepseek_v3_2;
pub mod deepseek_v4;
pub mod deepseek_v4_1;
pub mod dots3;
pub mod ergo;
pub mod forced;
pub mod function_gemma;
pub mod gemma4;
pub mod glm;
pub mod glm4;
pub mod gpt_oss;
pub mod hy4;
pub mod hy_v3;
pub mod inkling;
pub mod inkling2;
pub mod iquest;
pub mod json;
pub mod k2_horizon;
pub mod kimi_k2;
pub mod kimi_k3;
pub mod lfm2_5;
pub mod ling;
pub mod llama4;
pub mod llama_nemotron;
pub mod longcat;
pub mod minicpm5;
pub mod minimax_m2;
pub mod minimax_m3;
pub mod mistral;
pub mod mistral_v13;
pub mod muse_spark;
pub mod olmo3;
pub mod plain;
pub mod qwen2_5;
pub mod qwen3;
pub mod registry;
pub mod ripple;
pub mod sarashina;
pub mod seed_oss;
pub mod step5;
pub mod steptml;
pub mod xlam;
pub mod zaya;

pub use beam::beam;
pub use command::command;
pub use deepseek_v3::deepseek_v3;
pub use deepseek_v3_1::deepseek_v3_1;
pub use deepseek_v3_2::deepseek_v3_2;
pub use deepseek_v4::deepseek_v4;
pub use deepseek_v4_1::deepseek_v4_1;
pub use dots3::dots3;
pub use ergo::ergo;
pub use forced::forced;
pub use function_gemma::function_gemma;
pub use gemma4::gemma4;
pub use glm::glm;
pub use glm4::glm4;
pub use gpt_oss::gpt_oss;
pub use hy4::hy4;
pub use hy_v3::hy_v3;
pub use inkling::inkling;
pub use inkling2::inkling2;
pub use iquest::iquest;
pub use json::json;
pub use k2_horizon::k2_horizon;
pub use kimi_k2::{kimi, kimi_k2};
pub use kimi_k3::kimi_k3;
pub use lfm2_5::{lfm2_5, lfm2_5_quoted, lfm2_5_single_quoted};
pub use ling::ling;
pub use llama4::llama4;
pub use llama_nemotron::llama_nemotron;
pub use longcat::longcat;
pub use minicpm5::minicpm5;
pub use minimax_m2::minimax_m2;
pub use minimax_m3::minimax_m3;
pub use mistral::mistral;
pub use mistral_v13::mistral_v13;
pub use muse_spark::muse_spark;
pub use olmo3::olmo3;
pub use plain::plain;
pub use qwen2_5::qwen2_5;
pub use qwen3::qwen3;
pub use registry::{for_model, for_model_shared, groups, table_for, table_for_card, Table};
pub use ripple::ripple;
pub use sarashina::sarashina;
pub use seed_oss::seed_oss;
pub use step5::step5;
pub use steptml::steptml;
pub use xlam::xlam;
pub use zaya::zaya;

/// The structural tags write `after`, so a forced call written where the close left the engine
/// begins as the template does there; parsing does not read it.
fn thought_layout(close: &str, after: &str, between: &str) -> Layout {
    Layout {
        thought: Some(Message {
            before: "".into(),
            after: after.into(),
            stops: false,
            close: Some(close.into()),
        }),
        ..calls_layout(between)
    }
}

/// The tag of a required turn that may hold several calls takes the calls with `between` after each
/// (and optional trigger-free words on closed one-call-a-block tables), or a block holding `between`
/// between its calls with no trailing text; parsing does not read it.
fn calls_layout(between: &str) -> Layout {
    Layout {
        between_calls: Some(between.into()),
        ..Layout::default()
    }
}
