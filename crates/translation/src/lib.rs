//! Translation provider trait and local-first / cloud OpenAI-compatible HTTP adapter.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use game_translator_common::{TranslationRequest, TranslationResult};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Error)]
pub enum TranslationError {
    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("provider returned status {status}: {message}")]
    ApiStatus { status: u16, message: String },
    #[error("invalid provider response: {0}")]
    InvalidResponse(String),
}

/// Trait implemented by local and cloud translation backends.
pub trait TranslationProvider: Send + Sync {
    fn id(&self) -> &str;
    fn options_fingerprint(&self) -> String;
    fn translate<'a>(
        &'a self,
        req: &'a TranslationRequest,
    ) -> BoxFuture<'a, Result<TranslationResult, TranslationError>>;
}

/// Configuration for local (e.g. Ollama) or cloud OpenAI-compatible `/v1/chat/completions` endpoints.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleConfig {
    pub provider_id: String,
    pub base_url: String,
    pub model: String,
    /// Optional API key (required for cloud providers; omitted for local Ollama/llama.cpp).
    pub api_key: Option<String>,
    pub timeout_ms: u64,
}

impl OpenAiCompatibleConfig {
    /// Default local Ollama configuration (`http://127.0.0.1:11434/v1`).
    pub fn local_ollama(model: impl Into<String>) -> Self {
        Self {
            provider_id: "local-ollama".to_string(),
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            model: model.into(),
            api_key: None,
            timeout_ms: 20_000,
        }
    }
}

/// Translation provider speaking the OpenAI Chat Completions API (local or cloud).
pub struct OpenAiCompatibleProvider {
    config: OpenAiCompatibleConfig,
    client: reqwest::Client,
}

impl OpenAiCompatibleProvider {
    pub fn new(config: OpenAiCompatibleConfig) -> Result<Self, TranslationError> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms.max(500)))
            .build()?;
        Ok(Self { config, client })
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    max_tokens: u32,
    messages: [ChatMessage<'a>; 2],
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

impl TranslationProvider for OpenAiCompatibleProvider {
    fn id(&self) -> &str {
        &self.config.provider_id
    }

    fn options_fingerprint(&self) -> String {
        format!("{}@{}#v4", self.config.base_url, self.config.model)
    }

    fn translate<'a>(
        &'a self,
        req: &'a TranslationRequest,
    ) -> BoxFuture<'a, Result<TranslationResult, TranslationError>> {
        Box::pin(async move {
            let start = Instant::now();
            let url = format!(
                "{}/chat/completions",
                self.config.base_url.trim_end_matches('/')
            );
            let src_name = language_name(&req.source_lang);
            let dst_name = language_name(&req.target_lang);
            let system_prompt = format!(
                "You are a professional game/UI translator. Translate from {src_name} to {dst_name}. If the input text has missing spaces between words, infer the word boundaries and output properly spaced {dst_name}. Output ONLY pure {dst_name}. Never output Chinese, Japanese, or {src_name} words (except proper nouns/names). No explanations or quotes."
            );
            let user_prompt = format!(
                "Translate the following text into pure {dst_name}:\n{}",
                req.source_text
            );
            let body = ChatRequest {
                model: &self.config.model,
                temperature: 0.1,
                max_tokens: 128,
                messages: [
                    ChatMessage {
                        role: "system",
                        content: &system_prompt,
                    },
                    ChatMessage {
                        role: "user",
                        content: &user_prompt,
                    },
                ],
            };

            let mut http_req = self.client.post(&url).json(&body);
            if let Some(key) = &self.config.api_key {
                http_req = http_req.bearer_auth(key);
            }

            let resp = http_req.send().await?;
            let status = resp.status();
            if !status.is_success() {
                let message = resp.text().await.unwrap_or_default();
                return Err(TranslationError::ApiStatus {
                    status: status.as_u16(),
                    message,
                });
            }

            let parsed: ChatResponse = resp.json().await?;
            let translated = parsed
                .choices
                .into_iter()
                .next()
                .map(|c| c.message.content.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| TranslationError::InvalidResponse("empty choices".to_string()))?;

            Ok(TranslationResult {
                session_id: req.session_id,
                seq: req.seq,
                source_text: req.source_text.clone(),
                translated_text: translated,
                source_lang: req.source_lang.clone(),
                target_lang: req.target_lang.clone(),
                provider_id: self.config.provider_id.clone(),
                from_cache: false,
                elapsed_ms: start.elapsed().as_millis() as u64,
            })
        })
    }
}

/// Maps common ISO language codes to full English names for clearer LLM instructions.
fn language_name(code: &str) -> &str {
    match code.trim().to_ascii_lowercase().as_str() {
        "en" => "English",
        "id" | "in" => "Indonesian",
        "ja" | "jp" => "Japanese",
        "ko" | "kr" => "Korean",
        "zh" | "zh-cn" | "zh-hans" => "Simplified Chinese",
        "zh-tw" | "zh-hant" => "Traditional Chinese",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "pt" => "Portuguese",
        "ru" => "Russian",
        "th" => "Thai",
        "vi" => "Vietnamese",
        _ => code,
    }
}

/// Offline passthrough provider for testing the pipeline without an LLM/API server.
pub struct EchoTranslationProvider;

impl TranslationProvider for EchoTranslationProvider {
    fn id(&self) -> &str {
        "echo"
    }

    fn options_fingerprint(&self) -> String {
        "echo".to_string()
    }

    fn translate<'a>(
        &'a self,
        req: &'a TranslationRequest,
    ) -> BoxFuture<'a, Result<TranslationResult, TranslationError>> {
        Box::pin(async move {
            Ok(TranslationResult {
                session_id: req.session_id,
                seq: req.seq,
                source_text: req.source_text.clone(),
                translated_text: format!("[{}] {}", req.target_lang, req.source_text),
                source_lang: req.source_lang.clone(),
                target_lang: req.target_lang.clone(),
                provider_id: "echo".to_string(),
                from_cache: false,
                elapsed_ms: 0,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use game_translator_common::{FrameSeq, SessionId};

    use super::*;

    #[tokio::test]
    async fn echo_provider_formats_translation() {
        let provider = EchoTranslationProvider;
        let req = TranslationRequest {
            session_id: SessionId(1),
            seq: FrameSeq(2),
            source_text: "Start Game".to_string(),
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
        };
        let res = provider.translate(&req).await.expect("echo should succeed");
        assert_eq!(res.translated_text, "[id] Start Game");
        assert_eq!(res.provider_id, "echo");
    }
}
