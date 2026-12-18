import { type KeyboardEvent, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

interface ScreenRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface WindowInfo {
  id: number;
  title: string;
  process_name: string;
  bounds: ScreenRect;
  dpi_scale: number;
}

interface SessionStatus {
  running: boolean;
  hidden: boolean;
  window: WindowInfo | null;
}

interface Profile {
  name: string;
  sourceLang: string;
  targetLang: string;
  targetFps: number;
  translationBaseUrl: string;
  translationModel: string;
  optimal: boolean;
  useStubOcr: boolean;
  useEchoTranslation: boolean;
  windowQuery: string;
  retranslateHotkey?: string;
  toggleHideHotkey?: string;
}

interface ProfilesStore {
  activeProfile: string;
  profiles: Profile[];
}

interface GlossaryEntry {
  sourceTerm: string;
  targetTerm: string;
  caseSensitive: boolean;
}

interface HistoryEntry {
  id: number;
  timestampMs: number;
  sourceLang: string;
  targetLang: string;
  sourceText: string;
  translatedText: string;
  providerId: string;
}

type Tab = "dashboard" | "glossary" | "history";

export default function App() {
  const [tab, setTab] = useState<Tab>("dashboard");
  const [windows, setWindows] = useState<WindowInfo[]>([]);
  const [selectedWindowId, setSelectedWindowId] = useState<number>(0);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [activeProfileName, setActiveProfileName] = useState("Default");
  const [profileNameInput, setProfileNameInput] = useState("Default");
  const [sourceLang, setSourceLang] = useState("en");
  const [targetLang, setTargetLang] = useState("id");
  const [targetFps, setTargetFps] = useState(4);
  const [baseUrl, setBaseUrl] = useState("http://127.0.0.1:11434/v1");
  const [model, setModel] = useState("qwen2.5:3b");
  const [optimal, setOptimal] = useState(false);
  const [useStubOcr, setUseStubOcr] = useState(false);
  const [useEchoTranslation, setUseEchoTranslation] = useState(false);
  const [retranslateHotkey, setRetranslateHotkey] = useState("Ctrl+Shift+R");
  const [toggleHideHotkey, setToggleHideHotkey] = useState("Ctrl+Shift+H");
  const [status, setStatus] = useState<SessionStatus>({
    running: false,
    hidden: false,
    window: null,
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [glossary, setGlossary] = useState<GlossaryEntry[]>([]);
  const [newSourceTerm, setNewSourceTerm] = useState("");
  const [newTargetTerm, setNewTargetTerm] = useState("");
  const [newCaseSensitive, setNewCaseSensitive] = useState(false);

  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historySearch, setHistorySearch] = useState("");
  const [historyNotice, setHistoryNotice] = useState<string | null>(null);

  function applyProfile(p: Profile, windowList: WindowInfo[]) {
    setActiveProfileName(p.name);
    setProfileNameInput(p.name);
    setSourceLang(p.sourceLang);
    setTargetLang(p.targetLang);
    setTargetFps(p.targetFps);
    setBaseUrl(p.translationBaseUrl);
    setModel(p.translationModel);
    setOptimal(p.optimal);
    setUseStubOcr(p.useStubOcr);
    setUseEchoTranslation(p.useEchoTranslation);
    setRetranslateHotkey(p.retranslateHotkey || "Ctrl+Shift+R");
    setToggleHideHotkey(p.toggleHideHotkey || "Ctrl+Shift+H");

    if (p.windowQuery && windowList.length > 0) {
      const q = p.windowQuery.toLowerCase();
      const matched = windowList.find(
        (w) => w.title.toLowerCase().includes(q) || w.process_name.toLowerCase().includes(q),
      );
      if (matched) {
        setSelectedWindowId(matched.id);
      }
    }
  }

  async function refreshWindows(windowQuery?: string) {
    setError(null);
    try {
      const list = await invoke<WindowInfo[]>("list_windows");
      setWindows(list);
      if (windowQuery) {
        const q = windowQuery.toLowerCase();
        const matched = list.find(
          (w) => w.title.toLowerCase().includes(q) || w.process_name.toLowerCase().includes(q),
        );
        if (matched) {
          setSelectedWindowId(matched.id);
          return list;
        }
      }
      if (list.length > 0 && !list.some((w) => w.id === selectedWindowId)) {
        setSelectedWindowId(list[0].id);
      }
      return list;
    } catch (err) {
      setError(String(err));
      return [];
    }
  }

  async function refreshHistory(query = historySearch) {
    try {
      const rows = await invoke<HistoryEntry[]>("list_history", {
        search: query.trim() || null,
        limit: 100,
      });
      setHistory(rows);
    } catch (err) {
      setError(String(err));
    }
  }

  async function initDashboard() {
    const [list, s, store, loadedGlossary] = await Promise.all([
      refreshWindows(),
      invoke<SessionStatus>("get_status").catch(() => ({
        running: false,
        hidden: false,
        window: null,
      })),
      invoke<ProfilesStore>("load_profiles").catch(() => null),
      invoke<{ entries: GlossaryEntry[] }>("load_glossary").catch(() => ({ entries: [] })),
    ]);
    setStatus(s);
    setGlossary(loadedGlossary.entries);
    if (store && store.profiles.length > 0) {
      setProfiles(store.profiles);
      const active =
        store.profiles.find((p) => p.name === store.activeProfile) ?? store.profiles[0];
      applyProfile(active, list);
    }
    void refreshHistory("");
  }

  useEffect(() => {
    void initDashboard();
    const unlistenPromise = listen<boolean>("overlay-visibility", (event) => {
      setStatus((prev) => ({ ...prev, hidden: event.payload }));
    });
    return () => {
      void unlistenPromise.then((unlisten) => unlisten());
    };
  }, []);

  async function persistProfiles(nextProfiles: Profile[], nextActive: string) {
    setError(null);
    try {
      const saved = await invoke<ProfilesStore>("save_profiles", {
        store: { activeProfile: nextActive, profiles: nextProfiles },
      });
      setProfiles(saved.profiles);
      setActiveProfileName(saved.activeProfile);
      setProfileNameInput(saved.activeProfile);
    } catch (err) {
      setError(String(err));
    }
  }

  function currentFormAsProfile(name: string): Profile {
    const selectedWin = windows.find((w) => w.id === selectedWindowId);
    return {
      name: name.trim(),
      sourceLang,
      targetLang,
      targetFps: Number(targetFps),
      translationBaseUrl: baseUrl,
      translationModel: model,
      optimal,
      useStubOcr,
      useEchoTranslation,
      windowQuery: selectedWin ? selectedWin.title : "",
      retranslateHotkey,
      toggleHideHotkey,
    };
  }

  async function handleSelectProfile(name: string) {
    const found = profiles.find((p) => p.name === name);
    if (!found) return;
    applyProfile(found, windows);
    await persistProfiles(profiles, found.name);
  }

  async function handleSaveProfile() {
    const name = profileNameInput.trim();
    if (!name) {
      setError("Profile name cannot be empty.");
      return;
    }
    const updated = currentFormAsProfile(name);
    const exists = profiles.some((p) => p.name === name);
    const next = exists
      ? profiles.map((p) => (p.name === name ? updated : p))
      : [...profiles, updated];
    await persistProfiles(next, name);
  }

  async function handleDeleteProfile() {
    if (profiles.length <= 1) return;
    const next = profiles.filter((p) => p.name !== activeProfileName);
    const nextActive = next[0];
    applyProfile(nextActive, windows);
    await persistProfiles(next, nextActive.name);
  }

  async function handleStart() {
    setBusy(true);
    setError(null);
    try {
      const s = await invoke<SessionStatus>("start_translation", {
        req: {
          windowId: selectedWindowId,
          sourceLang,
          targetLang,
          targetFps: Number(targetFps),
          translationBaseUrl: baseUrl,
          translationModel: model,
          optimal,
          useStubOcr,
          useEchoTranslation,
          retranslateHotkey,
          toggleHideHotkey,
        },
      });
      setStatus(s);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleRetranslate() {
    setError(null);
    try {
      await invoke("retranslate_now");
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleToggleHide() {
    setError(null);
    try {
      const s = await invoke<SessionStatus>("toggle_overlay_visibility");
      setStatus(s);
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleApplyHotkeys() {
    setError(null);
    try {
      await invoke("update_hotkeys", { retranslateHotkey, toggleHideHotkey });
    } catch (err) {
      setError(String(err));
    }
  }

  function formatHotkeyEvent(e: KeyboardEvent<HTMLInputElement>): string | null {
    if (["Control", "Shift", "Alt", "Meta"].includes(e.key)) {
      return null;
    }
    const parts: string[] = [];
    if (e.ctrlKey) parts.push("Ctrl");
    if (e.altKey) parts.push("Alt");
    if (e.shiftKey) parts.push("Shift");
    if (e.metaKey) parts.push("Win");

    let key = e.key.length === 1 ? e.key.toUpperCase() : e.key;
    if (key === " ") key = "Space";
    parts.push(key);
    return parts.join("+");
  }

  async function handleStop() {
    setBusy(true);
    setError(null);
    try {
      const s = await invoke<SessionStatus>("stop_translation");
      setStatus(s);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  async function saveGlossaryEntries(next: GlossaryEntry[]) {
    setError(null);
    try {
      const saved = await invoke<{ entries: GlossaryEntry[] }>("save_glossary", {
        glossary: { entries: next },
      });
      setGlossary(saved.entries);
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleAddGlossary() {
    const src = newSourceTerm.trim();
    const dst = newTargetTerm.trim();
    if (!src || !dst) {
      setError("Source term and target term cannot be empty.");
      return;
    }
    const next = [...glossary, { sourceTerm: src, targetTerm: dst, caseSensitive: newCaseSensitive }];
    setNewSourceTerm("");
    setNewTargetTerm("");
    setNewCaseSensitive(false);
    await saveGlossaryEntries(next);
  }

  async function handleClearHistory() {
    setError(null);
    try {
      await invoke("clear_history");
      setHistory([]);
      setHistoryNotice("History cleared.");
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleCopyTsv() {
    setError(null);
    try {
      const tsv = await invoke<string>("export_history_tsv", {
        search: historySearch.trim() || null,
      });
      await navigator.clipboard.writeText(tsv);
      setHistoryNotice(`Copied ${history.length} rows as TSV.`);
    } catch (err) {
      setError(String(err));
    }
  }

  return (
    <main className="container">
      <header className="header">
        <div>
          <h1>Game Translator</h1>
          <p className="subtitle">Non-invasive screen capture, OCR &amp; overlay</p>
        </div>
        <span className={`badge ${status.running ? "running" : "idle"}`}>
          {status.running ? "Running" : "Stopped"}
        </span>
      </header>

      <nav className="tabs">
        {(["dashboard", "glossary", "history"] as const).map((t) => (
          <button
            key={t}
            type="button"
            className={`tab ${tab === t ? "active" : ""}`}
            onClick={() => {
              setTab(t);
              if (t === "history") void refreshHistory();
            }}
          >
            {t[0].toUpperCase() + t.slice(1)}
          </button>
        ))}
      </nav>

      {error && <div className="alert">{error}</div>}

      {tab === "dashboard" && (
        <>
          <section className="card">
            <div className="profile-row">
              <label className="grow">
                Profile
                <select
                  value={activeProfileName}
                  onChange={(e) => void handleSelectProfile(e.target.value)}
                  disabled={status.running || busy}
                >
                  {profiles.map((p) => (
                    <option key={p.name} value={p.name}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="grow">
                Save As
                <input
                  type="text"
                  value={profileNameInput}
                  onChange={(e) => setProfileNameInput(e.target.value)}
                  disabled={busy}
                />
              </label>
              <div className="profile-buttons">
                <button
                  type="button"
                  className="secondary"
                  onClick={handleSaveProfile}
                  disabled={busy}
                >
                  Save
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={handleDeleteProfile}
                  disabled={busy || status.running || profiles.length <= 1}
                >
                  Delete
                </button>
              </div>
            </div>
          </section>

          <section className="card">
            <div className="row-between">
              <label htmlFor="window-select">Target Window</label>
              <button
                type="button"
                className="secondary"
                onClick={() => void refreshWindows()}
                disabled={busy}
              >
                Refresh
              </button>
            </div>
            <select
              id="window-select"
              value={selectedWindowId}
              onChange={(e) => setSelectedWindowId(Number(e.target.value))}
              disabled={status.running || busy}
            >
              {windows.length === 0 && <option value={0}>No capturable windows found</option>}
              {windows.map((w) => (
                <option key={w.id} value={w.id}>
                  [{w.process_name}] {w.title} ({w.bounds.width}x{w.bounds.height})
                </option>
              ))}
            </select>
          </section>

          <section className="card grid">
            <label>
              Source Language
              <input
                type="text"
                value={sourceLang}
                onChange={(e) => setSourceLang(e.target.value)}
                disabled={status.running || busy}
              />
            </label>
            <label>
              Target Language
              <input
                type="text"
                value={targetLang}
                onChange={(e) => setTargetLang(e.target.value)}
                disabled={status.running || busy}
              />
            </label>
            <label>
              Capture FPS (1–60)
              <input
                type="number"
                min={1}
                max={60}
                value={targetFps}
                onChange={(e) => setTargetFps(Number(e.target.value))}
                disabled={status.running || busy}
              />
            </label>
            <label>
              Translation Model
              <input
                type="text"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                disabled={status.running || busy || useEchoTranslation}
              />
            </label>
            <label className="span-2">
              OpenAI-Compatible Base URL
              <input
                type="url"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                disabled={status.running || busy || useEchoTranslation}
              />
            </label>
          </section>

          <section className="card toggles">
            <label className="checkbox">
              <input
                type="checkbox"
                checked={optimal}
                onChange={(e) => setOptimal(e.target.checked)}
                disabled={status.running || busy}
              />
              Optimal mode (wait for stable text, reuse unchanged positions)
            </label>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={useStubOcr}
                onChange={(e) => setUseStubOcr(e.target.checked)}
                disabled={status.running || busy}
              />
              Use stub OCR (for testing without ONNX models)
            </label>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={useEchoTranslation}
                onChange={(e) => setUseEchoTranslation(e.target.checked)}
                disabled={status.running || busy}
              />
              Use echo translator (for testing without Ollama/API)
            </label>
          </section>

          <section className="card">
            <div className="row-between">
              <strong>Keybinds (supports 3-key combos, e.g. Ctrl+Shift+R)</strong>
              <button type="button" className="secondary" onClick={handleApplyHotkeys}>
                Apply Keybinds
              </button>
            </div>
            <div className="grid">
              <label>
                Retranslate Keybind
                <input
                  type="text"
                  value={retranslateHotkey}
                  onChange={(e) => setRetranslateHotkey(e.target.value)}
                  onKeyDown={(e) => {
                    const combo = formatHotkeyEvent(e);
                    if (combo) {
                      e.preventDefault();
                      setRetranslateHotkey(combo);
                    }
                  }}
                  placeholder="Press keys or type Ctrl+Shift+R"
                />
              </label>
              <label>
                Hide / Show Keybind
                <input
                  type="text"
                  value={toggleHideHotkey}
                  onChange={(e) => setToggleHideHotkey(e.target.value)}
                  onKeyDown={(e) => {
                    const combo = formatHotkeyEvent(e);
                    if (combo) {
                      e.preventDefault();
                      setToggleHideHotkey(combo);
                    }
                  }}
                  placeholder="Press keys or type Ctrl+Shift+H"
                />
              </label>
            </div>
          </section>

          <footer className="actions">
            {!status.running ? (
              <button
                type="button"
                className="primary"
                onClick={handleStart}
                disabled={busy || selectedWindowId === 0}
              >
                {busy ? "Starting..." : "Start Overlay"}
              </button>
            ) : (
              <>
                <button type="button" className="danger" onClick={handleStop} disabled={busy}>
                  {busy ? "Stopping..." : "Stop Overlay"}
                </button>
                <button type="button" className="secondary" onClick={handleRetranslate}>
                  Retranslate ({retranslateHotkey})
                </button>
                <button type="button" className="secondary" onClick={handleToggleHide}>
                  {status.hidden ? "Show Translation" : "Hide Translation"} ({toggleHideHotkey})
                </button>
              </>
            )}
            {status.running && status.window && (
              <span className="active-info">
                Capturing: <strong>{status.window.title}</strong>
              </span>
            )}
          </footer>
        </>
      )}

      {tab === "glossary" && (
        <section className="card">
          <div className="profile-row">
            <label className="grow">
              Source Term
              <input
                type="text"
                value={newSourceTerm}
                onChange={(e) => setNewSourceTerm(e.target.value)}
                placeholder="e.g. HP"
              />
            </label>
            <label className="grow">
              Target Term
              <input
                type="text"
                value={newTargetTerm}
                onChange={(e) => setNewTargetTerm(e.target.value)}
                placeholder="e.g. Nyawa"
              />
            </label>
            <button type="button" className="primary" onClick={handleAddGlossary}>
              Add
            </button>
          </div>
          <label className="checkbox">
            <input
              type="checkbox"
              checked={newCaseSensitive}
              onChange={(e) => setNewCaseSensitive(e.target.checked)}
            />
            Case sensitive
          </label>
          <div className="list">
            {glossary.length === 0 && <p className="subtitle">No glossary terms yet.</p>}
            {glossary.map((entry, idx) => (
              <div key={`${entry.sourceTerm}-${idx}`} className="list-item">
                <span>
                  <strong>{entry.sourceTerm}</strong> → {entry.targetTerm}
                  {entry.caseSensitive ? " (case)" : ""}
                </span>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => void saveGlossaryEntries(glossary.filter((_, i) => i !== idx))}
                >
                  Remove
                </button>
              </div>
            ))}
          </div>
        </section>
      )}

      {tab === "history" && (
        <section className="card">
          <div className="profile-row">
            <input
              type="search"
              className="grow"
              placeholder="Search history..."
              value={historySearch}
              onChange={(e) => {
                setHistorySearch(e.target.value);
                void refreshHistory(e.target.value);
              }}
            />
            <button type="button" className="secondary" onClick={() => void refreshHistory()}>
              Refresh
            </button>
            <button type="button" className="secondary" onClick={handleCopyTsv}>
              Copy TSV
            </button>
            <button type="button" className="secondary" onClick={handleClearHistory}>
              Clear
            </button>
          </div>
          {historyNotice && <p className="subtitle">{historyNotice}</p>}
          <div className="list">
            {history.length === 0 && <p className="subtitle">No translation history yet.</p>}
            {history.map((item) => (
              <div key={item.id} className="history-item">
                <div className="subtitle">
                  {item.sourceLang} → {item.targetLang} · {item.providerId}
                </div>
                <div>{item.sourceText}</div>
                <div className="translated">{item.translatedText}</div>
              </div>
            ))}
          </div>
        </section>
      )}
    </main>
  );
}
