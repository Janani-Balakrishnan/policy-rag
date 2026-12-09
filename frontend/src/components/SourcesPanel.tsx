import { useEffect, useRef, useState } from "react";
import type { Source } from "../api/types";

export interface Highlight {
  turnId: number;
  sourceId: string;
  n: number;              // bumped on every click, so clicking the same citation re-scrolls
}

interface Props {
  turnId: number;
  sources: Source[];
  cited: string[];
  highlight: Highlight | null;
  heading: string;
  /** Inline under the answer (mobile): collapsible. Beside it (desktop): always open. */
  collapsible: boolean;
  open: boolean;
  onToggle(): void;
}

export const sourceDomId = (turnId: number, sourceId: string) => `source-${turnId}-${sourceId}`;

export function SourcesPanel({ turnId, sources, cited, highlight, heading, collapsible, open,
                               onToggle }: Props) {
  const listId = `sources-list-${turnId}`;
  const showList = !collapsible || open;
  return (
    <section className={collapsible ? "sources sources-inline" : "sources"}
             aria-label={`Sources for: ${heading}`}>
      {collapsible ? (
        <button type="button" className="sources-toggle" aria-expanded={open}
                aria-controls={listId} onClick={onToggle}>
          Sources ({sources.length}) <span aria-hidden="true">{open ? "▴" : "▾"}</span>
        </button>
      ) : (
        <h2 className="sources-heading">Sources <span className="count">{sources.length}</span></h2>
      )}
      {showList && (
        <ol className="source-list" id={listId}>
          {sources.map((s) => (
            <SourceCard key={s.id} source={s} turnId={turnId} cited={cited.includes(s.id)}
                        highlight={highlight !== null && highlight.turnId === turnId &&
                                   highlight.sourceId === s.id ? highlight.n : 0} />
          ))}
        </ol>
      )}
    </section>
  );
}

const CLAMP_CHARS = 240;

function SourceCard({ source, turnId, cited, highlight }: {
  source: Source; turnId: number; cited: boolean; highlight: number;
}) {
  const [expanded, setExpanded] = useState(false);
  const ref = useRef<HTMLLIElement>(null);
  const textId = `${sourceDomId(turnId, source.id)}-text`;
  const long = source.text.length > CLAMP_CHARS;

  useEffect(() => {
    if (!highlight || !ref.current) return;
    const reduce = typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    ref.current.scrollIntoView?.({ behavior: reduce ? "auto" : "smooth", block: "nearest" });
    ref.current.focus({ preventScroll: true });
  }, [highlight]);

  return (
    <li ref={ref} id={sourceDomId(turnId, source.id)} tabIndex={-1}
        className={["source-card", highlight ? "is-highlighted" : "", cited ? "is-cited" : ""]
          .filter(Boolean).join(" ")}>
      <div className="source-head">
        <span className="source-id">{source.id}</span>
        <span className="source-file">{source.filename}</span>
        <span className="source-page">page {source.page}</span>
        {cited && <span className="tag">cited</span>}
      </div>
      <p id={textId} className={long && !expanded ? "source-text is-clamped" : "source-text"}>
        {source.text}
      </p>
      {long && (
        <button type="button" className="link-button" aria-expanded={expanded}
                aria-controls={textId} onClick={() => setExpanded((e) => !e)}>
          {expanded ? "Show less" : "Show more"}
        </button>
      )}
    </li>
  );
}
