import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { askStream } from "./api/client";
import type { Role } from "./api/types";
import { AnswerCard } from "./components/AnswerCard";
import { Composer } from "./components/Composer";
import { DocumentDrawer } from "./components/DocumentDrawer";
import { Header, ROLE_LABEL } from "./components/Header";
import { SampleChips, type Sample } from "./components/SampleChips";
import { SourcesPanel, type Highlight } from "./components/SourcesPanel";
import { useHeightVar, useMediaQuery, useTheme } from "./hooks/hooks";
import { citedIds } from "./lib/citations";
import { isRunning, threadReducer, type Turn } from "./state/thread";

export const WIDE_QUERY = "(min-width: 1024px)";

export function App() {
  const [role, setRole] = useState<Role>("all");
  const [theme, setTheme] = useTheme();
  const [turns, dispatch] = useReducer(threadReducer, []);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [highlight, setHighlight] = useState<Highlight | null>(null);
  const [openSources, setOpenSources] = useState<Set<number>>(new Set());
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const wide = useMediaQuery(WIDE_QUERY);
  const nextId = useRef(1);
  const clicks = useRef(0);
  const dock = useRef<HTMLDivElement>(null);
  useHeightVar(dock, "--dock-h");     // scroll-padding-bottom: nothing is scrolled under the dock

  const busy = turns.some(isRunning);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 6000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const run = useCallback((id: number, question: string, asRole: Role) => {
    setSelectedId(id);
    setAnnouncement("");
    void askStream(question, asRole, {
      onSources: (sources) => dispatch({ type: "sources", id, sources }),
      onToken: (text) => dispatch({ type: "token", id, text }),
      onDone: (done) => {
        dispatch({ type: "done", id, done });
        // Announce the finished answer once (not token by token).
        setAnnouncement(done.reason ? "Nothing relevant was found." : `Answer: ${done.answer}`);
      },
      onError: (error) => {
        dispatch({ type: "error", id, error });
        setAnnouncement(error.message);
      },
    });
  }, []);

  const ask = useCallback((question: string, asRole: Role) => {
    const id = nextId.current++;
    dispatch({ type: "start", id, question, role: asRole });
    run(id, question, asRole);
  }, [run]);

  function changeRole(next: Role) {
    if (next === role) return;
    setRole(next);
    setNotice(`Switched to ${ROLE_LABEL[next]}.`);
  }

  function pick(sample: Sample) {
    const asRole = sample.role ?? role;
    changeRole(asRole);            // visible: the header toggle moves and a notice appears
    ask(sample.question, asRole);
  }

  function cite(turnId: number, sourceId: string) {
    setSelectedId(turnId);
    setOpenSources((s) => new Set(s).add(turnId));
    setHighlight({ turnId, sourceId, n: ++clicks.current });
  }

  function toggleSources(turnId: number) {
    setOpenSources((s) => {
      const next = new Set(s);
      if (next.has(turnId)) next.delete(turnId); else next.add(turnId);
      return next;
    });
  }

  const retry = (turn: Turn) => {
    dispatch({ type: "restart", id: turn.id });
    run(turn.id, turn.question, turn.role);
  };

  const selected = turns.find((t) => t.id === selectedId) ?? turns[turns.length - 1] ?? null;

  return (
    <>
      <a className="skip-link" href="#question">Skip to the question box</a>
      <Header role={role} onRole={changeRole} theme={theme} onTheme={setTheme}
              onOpenDocuments={() => setDrawerOpen(true)} notice={notice} />

      <div className="layout">
        <main className="conversation" aria-label="Conversation">
          <p className="thread-note">
            Each question is answered on its own: earlier questions are not sent with it.
            This conversation stays in this tab only and is cleared when you reload.
          </p>

          {turns.length === 0 && (
            <section className="welcome">
              <h2>Ask a question about Nexora's policies</h2>
              <p className="muted">Every answer cites the passages it was built from. If the
                documents don't cover a question, the assistant says so instead of guessing.</p>
              <SampleChips onPick={pick} disabled={busy} />
            </section>
          )}

          <div className="thread">
            {turns.map((t) => (
              <AnswerCard key={t.id} turn={t} wide={wide} selected={selected?.id === t.id}
                          highlight={highlight} sourcesOpen={openSources.has(t.id)}
                          onToggleSources={() => toggleSources(t.id)} onCite={cite}
                          onRetry={retry} onBrowse={() => setDrawerOpen(true)}
                          onSelect={setSelectedId} />
            ))}
          </div>

          <div className="composer-dock" ref={dock}>
            {turns.length > 0 && <SampleChips onPick={pick} disabled={busy} compact />}
            <Composer busy={busy} onAsk={(q) => ask(q, role)} />
          </div>
        </main>

        {wide && (
          <aside className="sources-aside" aria-label="Sources">
            {selected && selected.sources.length > 0 ? (
              <>
                <p className="aside-for muted small">For: <span>{selected.question}</span></p>
                <SourcesPanel turnId={selected.id} sources={selected.sources}
                              cited={citedIds(selected.text)} highlight={highlight}
                              heading={selected.question} collapsible={false} open
                              onToggle={() => undefined} />
              </>
            ) : (
              <div className="aside-empty">
                <h2 className="sources-heading">Sources</h2>
                <p className="muted">
                  {selected && isRunning(selected) ? "Searching documents…"
                    : selected ? "No passages were relevant enough to show."
                    : "The passages behind each answer appear here, numbered S1, S2… Click a citation in an answer to jump to its source."}
                </p>
              </div>
            )}
          </aside>
        )}
      </div>

      <div className="visually-hidden" aria-live="polite">{announcement}</div>
      <DocumentDrawer open={drawerOpen} role={role} onClose={() => setDrawerOpen(false)} />
    </>
  );
}
