use std::fmt::Write as _;

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ChatTemplate {
    Llama3,
    ChatMl,
    Generic,
}

impl ChatTemplate {
    pub fn detect(arch: &str, name: Option<&str>, embedded_template: Option<&str>) -> Self {
        if let Some(tpl) = embedded_template {
            if tpl.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if tpl.contains("<|im_start|>") {
                return Self::ChatMl;
            }
        }
        if let Some(n) = name {
            let nl = n.to_ascii_lowercase();
            if nl.contains("smollm") || nl.contains("qwen") {
                return Self::ChatMl;
            }
        }
        Self::detect_from_arch(arch)
    }

    pub fn detect_from_arch(arch: &str) -> Self {
        let lower = arch.to_ascii_lowercase();
        if lower.contains("llama") {
            Self::Llama3
        } else if lower.contains("qwen") {
            Self::ChatMl
        } else {
            Self::Generic
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Llama3 => "llama3",
            Self::ChatMl => "chatml",
            Self::Generic => "generic",
        }
    }

    pub fn format_single_turn(self, system: &str, user: &str) -> String {
        let history = [
            ChatMessage {
                role: ChatRole::System,
                content: system.to_string(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: user.to_string(),
            },
        ];
        self.format_multi_turn(&history)
    }

    pub fn format_multi_turn(self, messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        match self {
            Self::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    let _ = write!(
                        out,
                        "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
                        msg.content
                    );
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            Self::ChatMl => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    let _ = write!(out, "<|im_start|>{role}\n{}<|im_end|>\n", msg.content);
                }
                out.push_str("<|im_start|>assistant\n");
            }
            Self::Generic => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "System",
                        ChatRole::User => "User",
                        ChatRole::Assistant => "Assistant",
                    };
                    let _ = write!(out, "{role}: {}\n\n", msg.content);
                }
                out.push_str("Assistant: ");
            }
        }
        out
    }
}
