import { useEffect, useRef } from "react";
import { citedIds } from "../lib/citations";
import { isRunning, type Turn } from "../state/thread";
import { AnswerActions } from "./AnswerActions";
import { AnswerText } from "./AnswerText";
import { ROLE_LABEL } from "./Header";
import { HowMade } from "./HowMade";
import { AlertIcon } from "./Icons";
import { SourcesPanel, type Highlight } from "./SourcesPanel";
import { ErrorCard, NotFoundCard } from "./StateCards";

interface Props {
  turn: Turn;
  wide: boolean;                 // desktop: sources are shown beside the thread instead
  selected: boolean;
  highlight: Highlight | null;
  sourcesOpen: boolean;
  onToggleSources(): void;
  onCite(turnId: number, sourceId: string): void;
  onRetry(turn: Turn): void;
  onBrowse(): void;
  onSelect(turnId: number): void;
}

const STATUS: Record<string, string> = {
  searching: "Searching documents",
  writing: "Writing answer",
};

export function AnswerCard({ turn, wide, selected, highlight, sourcesOpen, onToggleSources,
                             onCite, onRetry, onBrowse, onSelect }: Props) {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    ref.current?.scrollIntoView?.({ block: "start", behavior: "smooth" });
  }, []);

  const running = isRunning(turn);
  const done = turn.done;
  const notFound = done?.reason ?? null;
  const showText = turn.text !== "" && notFound === null;
  const cited = citedIds(turn.text);
  const ungrounded = done !== null && notFound === null && !done.grounded;
  const headingId = `turn-${turn.id}-q`;

  return (
    <article ref={ref} className={selected && wide ? "turn is-selected" : "turn"}
             aria-labelledby={headingId} onFocus={() => onSelect(turn.id)}>
      <header className="turn-question">
        <h2 id={headingId}>{turn.question}</h2>
        <span className={turn.role === "hr" ? "tag tag-hr" : "tag"}>asked as {ROLE_LABEL[turn.role]}</span>
      </header>

      <div className="turn-body">
        <p className="status-line" role="status" aria-live="polite">
          {running && <><span className="spinner" aria-hidden="true" />{STATUS[turn.phase]}</>}
        </p>

        {showText && (
          <AnswerText text={turn.text} sources={turn.sources} streaming={running}
                      onCite={(id) => onCite(turn.id, id)} />
        )}

        {ungrounded && (
          <p className="badge-warning">
            <AlertIcon /> No valid citations: check this answer against the documents.
          </p>
        )}

        {notFound !== null && (
          <NotFoundCard byGate={notFound === "below_threshold"} role={turn.role} onBrowse={onBrowse} />
        )}

        {turn.error && <ErrorCard error={turn.error} onRetry={() => onRetry(turn)} />}

        {done && notFound === null && <AnswerActions answer={done.answer} runId={done.run_id} />}
        {done && <HowMade done={done} />}
      </div>

      {!wide && turn.sources.length > 0 && (
        <SourcesPanel turnId={turn.id} sources={turn.sources} cited={cited} highlight={highlight}
                      heading={turn.question} collapsible open={sourcesOpen}
                      onToggle={onToggleSources} />
      )}
    </article>
  );
}
