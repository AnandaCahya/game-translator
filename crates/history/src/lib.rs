//! Translation history persistence, search, and export.

use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HistoryError {
    #[error("history I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("history SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("history lock poisoned")]
    LockPoisoned,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryEntry {
    pub id: i64,
    pub timestamp_ms: u64,
    pub source_lang: String,
    pub target_lang: String,
    pub source_text: String,
    pub translated_text: String,
    pub provider_id: String,
}

#[derive(Debug, Clone)]
pub struct NewHistoryEntry<'a> {
    pub source_lang: &'a str,
    pub target_lang: &'a str,
    pub source_text: &'a str,
    pub translated_text: &'a str,
    pub provider_id: &'a str,
}

pub struct TranslationHistory {
    conn: Mutex<Connection>,
}

impl TranslationHistory {
    pub fn open(path: &Path) -> Result<Self, HistoryError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Self, HistoryError> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self, HistoryError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS translation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ms INTEGER NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                provider_id TEXT NOT NULL
            );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn record(&self, entry: &NewHistoryEntry<'_>) -> Result<(), HistoryError> {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        conn.execute(
            "INSERT INTO translation_history
             (timestamp_ms, source_lang, target_lang, source_text, translated_text, provider_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                now_ms,
                entry.source_lang,
                entry.target_lang,
                entry.source_text,
                entry.translated_text,
                entry.provider_id,
            ],
        )?;
        Ok(())
    }

    pub fn recent(
        &self,
        limit: usize,
        search: Option<&str>,
    ) -> Result<Vec<HistoryEntry>, HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        let limit_i64 = limit.clamp(1, 500) as i64;
        let query = search.map(str::trim).filter(|s| !s.is_empty());

        let mut entries = Vec::new();
        if let Some(q) = query {
            let pattern = format!("%{q}%");
            let mut stmt = conn.prepare(
                "SELECT id, timestamp_ms, source_lang, target_lang, source_text, translated_text, provider_id
                 FROM translation_history
                 WHERE source_text LIKE ?1 OR translated_text LIKE ?1
                 ORDER BY id DESC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![pattern, limit_i64], map_row)?;
            for row in rows {
                entries.push(row?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, timestamp_ms, source_lang, target_lang, source_text, translated_text, provider_id
                 FROM translation_history
                 ORDER BY id DESC
                 LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit_i64], map_row)?;
            for row in rows {
                entries.push(row?);
            }
        }
        Ok(entries)
    }

    pub fn clear(&self) -> Result<(), HistoryError> {
        let conn = self.conn.lock().map_err(|_| HistoryError::LockPoisoned)?;
        conn.execute("DELETE FROM translation_history", [])?;
        Ok(())
    }

    pub fn export_tsv(entries: &[HistoryEntry]) -> String {
        let mut out = String::from(
            "timestamp_ms\tsource_lang\ttarget_lang\tprovider\tsource_text\ttranslated_text\n",
        );
        for e in entries {
            let src = e.source_text.replace(['\t', '\n', '\r'], " ");
            let dst = e.translated_text.replace(['\t', '\n', '\r'], " ");
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\n",
                e.timestamp_ms, e.source_lang, e.target_lang, e.provider_id, src, dst
            ));
        }
        out
    }
}

fn map_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<HistoryEntry> {
    Ok(HistoryEntry {
        id: row.get(0)?,
        timestamp_ms: row.get::<_, i64>(1)?.max(0) as u64,
        source_lang: row.get(2)?,
        target_lang: row.get(3)?,
        source_text: row.get(4)?,
        translated_text: row.get(5)?,
        provider_id: row.get(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_searches_exports_and_clears_history() {
        let history = TranslationHistory::open_in_memory().expect("open history");
        history
            .record(&NewHistoryEntry {
                source_lang: "en",
                target_lang: "id",
                source_text: "New Game",
                translated_text: "Permainan Baru",
                provider_id: "echo",
            })
            .expect("record 1");
        history
            .record(&NewHistoryEntry {
                source_lang: "en",
                target_lang: "id",
                source_text: "Options",
                translated_text: "Pengaturan",
                provider_id: "echo",
            })
            .expect("record 2");

        let all = history.recent(10, None).expect("recent all");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].source_text, "Options");

        let filtered = history.recent(10, Some("Permainan")).expect("search");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].source_text, "New Game");

        let tsv = TranslationHistory::export_tsv(&all);
        assert!(tsv.contains("Options\tPengaturan"));

        history.clear().expect("clear");
        assert!(history.recent(10, None).expect("empty").is_empty());
    }
}
