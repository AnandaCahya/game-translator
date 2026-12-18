//! Terminology storage and matching utilities.

use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GlossaryError {
    #[error("glossary I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("glossary JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GlossaryEntry {
    pub source_term: String,
    pub target_term: String,
    #[serde(default)]
    pub case_sensitive: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Glossary {
    pub entries: Vec<GlossaryEntry>,
}

impl Glossary {
    pub fn load(path: &Path) -> Result<Self, GlossaryError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn save(&self, path: &Path) -> Result<(), GlossaryError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Returns a direct replacement if the trimmed text matches an entry's `source_term`.
    pub fn exact_match(&self, text: &str) -> Option<&str> {
        let trimmed = text.trim();
        for entry in &self.entries {
            let src = entry.source_term.trim();
            if src.is_empty() {
                continue;
            }
            let matched = if entry.case_sensitive {
                trimmed == src
            } else {
                trimmed.eq_ignore_ascii_case(src)
            };
            if matched {
                return Some(entry.target_term.as_str());
            }
        }
        None
    }

    /// Replaces any remaining `source_term` occurrences inside translated text.
    pub fn apply_terms(&self, translated: &str) -> String {
        let mut out = translated.to_string();
        for entry in &self.entries {
            let src = entry.source_term.trim();
            if src.is_empty() || src == entry.target_term {
                continue;
            }
            if entry.case_sensitive {
                out = out.replace(src, &entry.target_term);
            } else {
                out = replace_ascii_case_insensitive(&out, src, &entry.target_term);
            }
        }
        out
    }
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    if lower_hay.len() != haystack.len() || lower_needle.is_empty() {
        return haystack.replace(needle, replacement);
    }
    let mut out = String::with_capacity(haystack.len());
    let mut pos = 0;
    while let Some(found) = lower_hay[pos..].find(&lower_needle) {
        let start = pos + found;
        out.push_str(&haystack[pos..start]);
        out.push_str(replacement);
        pos = start + lower_needle.len();
    }
    out.push_str(&haystack[pos..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_and_apply_terms_respect_case_flag() {
        let g = Glossary {
            entries: vec![
                GlossaryEntry {
                    source_term: "HP".to_string(),
                    target_term: "Nyawa".to_string(),
                    case_sensitive: true,
                },
                GlossaryEntry {
                    source_term: "game over".to_string(),
                    target_term: "Permainan Selesai".to_string(),
                    case_sensitive: false,
                },
            ],
        };

        assert_eq!(g.exact_match("  GAME OVER "), Some("Permainan Selesai"));
        assert_eq!(g.exact_match("hp"), None);
        assert_eq!(g.exact_match("HP"), Some("Nyawa"));
        assert_eq!(
            g.apply_terms("Sisa HP: 50, hp rendah"),
            "Sisa Nyawa: 50, hp rendah"
        );
    }
}
