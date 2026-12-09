import { Fragment } from "react";
import type { Source } from "../api/types";
import { splitCitations } from "../lib/citations";

interface Props {
  text: string;
  sources: Source[];
  streaming: boolean;
  onCite(sourceId: string): void;
}

// Light clean-up of model markdown for display: "**bold**" -> "bold", "* item" -> "• item".
// Still plain text: nothing is ever parsed as HTML.
export function tidy(text: string): string {
  return text.replace(/\*\*(.+?)\*\*/g, "$1").replace(/^(\s*)[*-] /gm, "$1• ");
}

/** The answer as React text nodes, with each [S1] turned into a button. */
export function AnswerText({ text, sources, streaming, onCite }: Props) {
  const byId = new Map(sources.map((s) => [s.id, s]));
  return (
    <div className="answer-text" aria-busy={streaming}>
      {splitCitations(text).map((seg, i) =>
        seg.kind === "text" ? (
          <Fragment key={i}>{tidy(seg.text)}</Fragment>
        ) : (
          <span key={i} className="cite-group">
            {seg.ids.map((id) => {
              const source = byId.get(id);
              if (!source) {
                return (
                  <span key={id} className="cite cite-invalid"
                        title="This id was not one of the sources sent to the model">
                    {id}
                  </span>
                );
              }
              return (
                <button key={id} type="button" className="cite" onClick={() => onCite(id)}
                        aria-label={`${id}: ${source.filename}, page ${source.page}`}>
                  {id}
                </button>
              );
            })}
          </span>
        ),
      )}
      {streaming && <span className="cursor" aria-hidden="true" />}
    </div>
  );
}
