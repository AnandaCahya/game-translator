//! SQLite translation cache keyed by normalized text, languages, provider, and options.

use std::path::Path;
use std::sync::Mutex;

use game_translator_common::normalize_text;
use rusqlite::{Connection, OptionalExtension, params};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("cache lock poisoned")]
    LockPoisoned,
}

/// Composite key for translation cache lookups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey<'a> {
    pub source_text: &'a str,
    pub source_lang: &'a str,
    pub target_lang: &'a str,
    pub provider_id: &'a str,
    pub options_fingerprint: &'a str,
}

/// Persistent SQLite translation cache.
pub struct TranslationCache {
    conn: Mutex<Connection>,
}

impl TranslationCache {
    /// Opens or creates a SQLite cache database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CacheError> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(path)?;
        Self::init(conn)
    }

    /// Creates an in-memory cache (useful for tests).
    pub fn open_in_memory() -> Result<Self, CacheError> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self, CacheError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS translation_cache (
                normalized_source TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                options_fingerprint TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                updated_at INTEGER NOT NULL DEFAULT (unixepoch()),
                PRIMARY KEY (normalized_source, source_lang, target_lang, provider_id, options_fingerprint)
            );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Looks up a cached translation, normalizing `key.source_text`.
    pub fn get(&self, key: &CacheKey<'_>) -> Result<Option<String>, CacheError> {
        let normalized = normalize_text(key.source_text);
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        let result = conn
            .query_row(
                "SELECT translated_text FROM translation_cache
                 WHERE normalized_source = ?1
                   AND source_lang = ?2
                   AND target_lang = ?3
                   AND provider_id = ?4
                   AND options_fingerprint = ?5",
                params![
                    normalized,
                    key.source_lang,
                    key.target_lang,
                    key.provider_id,
                    key.options_fingerprint
                ],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(result)
    }

    /// Inserts or updates a cached translation.
    pub fn put(&self, key: &CacheKey<'_>, translated_text: &str) -> Result<(), CacheError> {
        let normalized = normalize_text(key.source_text);
        let conn = self.conn.lock().map_err(|_| CacheError::LockPoisoned)?;
        conn.execute(
            "INSERT INTO translation_cache (
                normalized_source, source_lang, target_lang, provider_id, options_fingerprint, translated_text, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, unixepoch())
             ON CONFLICT(normalized_source, source_lang, target_lang, provider_id, options_fingerprint)
             DO UPDATE SET translated_text = excluded.translated_text, updated_at = unixepoch()",
            params![
                normalized,
                key.source_lang,
                key.target_lang,
                key.provider_id,
                key.options_fingerprint,
                translated_text
            ],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_and_normalizes_keys() {
        let cache = TranslationCache::open_in_memory().expect("in-memory cache");
        let put_key = CacheKey {
            source_text: "  Hello\n world ",
            source_lang: "en",
            target_lang: "id",
            provider_id: "local-ollama",
            options_fingerprint: "qwen2.5:3b",
        };
        cache.put(&put_key, "Halo dunia").expect("put");

        let hit_key = CacheKey {
            source_text: "Hello world",
            ..put_key
        };
        assert_eq!(cache.get(&hit_key).expect("get"), Some("Halo dunia".into()));

        let miss_key = CacheKey {
            target_lang: "ja",
            ..hit_key
        };
        assert_eq!(cache.get(&miss_key).expect("miss"), None);
    }
}
