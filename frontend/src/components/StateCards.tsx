import type { TurnError } from "../api/client";
import type { Role } from "../api/types";
import { useCountdown } from "../hooks/hooks";
import { AlertIcon, SearchIcon } from "./Icons";

/** Not found. `byGate`: no passage passed the relevance check, so the LLM was never called.
 *  Otherwise the model read the passages and said the answer isn't in them. */
export function NotFoundCard({ byGate, role, onBrowse }: {
  byGate: boolean; role: Role; onBrowse(): void;
}) {
  return (
    <div className="state-card state-not-found">
      <div className="state-title"><SearchIcon /><h3>Nothing relevant found</h3></div>
      {byGate ? (
        <p>No passage in the documents you can read was close enough to this question,
          so <strong>the language model was not called</strong>. That is on purpose: the
          assistant says "not found" instead of guessing.</p>
      ) : (
        <p>The closest passages were sent to the language model, and it found
          <strong> no answer in them</strong>. Rather than guess, the assistant says so.</p>
      )}
      <ul className="suggestions">
        <li>Rephrase with the words a policy would use (for example "annual leave" rather than "vacation").</li>
        {role === "all" && <li>Some documents are HR-only. If you work in HR, switch the role to HR.</li>}
        <li>Check which documents exist: <button type="button" className="link-button" onClick={onBrowse}>browse the document library</button>.</li>
      </ul>
    </div>
  );
}

const ERROR_TITLE: Record<TurnError["kind"], string> = {
  busy: "The model is busy",
  interrupted: "Answer interrupted",
  empty_embedding: "Search could not run",
  failed: "Something went wrong",
  bad_request: "Request not accepted",
  network: "Connection problem",
};

const ERROR_HELP: Partial<Record<TurnError["kind"], string>> = {
  busy: "Too many requests are reaching the language model right now. Nothing is wrong with your question.",
  empty_embedding: "The embedding service returned an empty vector for this question, so nothing was searched. Rephrasing usually helps.",
  interrupted: "Part of the answer arrived before the stream stopped. It is kept above, but may be incomplete.",
};

/** Every error state: busy (with a Retry-After countdown), interrupted, 502, network... */
export function ErrorCard({ error, onRetry }: { error: TurnError; onRetry(): void }) {
  const wait = useCountdown(error.kind === "busy" ? error.retryAfter : null);
  const canRetry = error.kind !== "bad_request";
  return (
    <div className={`state-card state-error state-${error.kind}`} role="alert">
      <div className="state-title"><AlertIcon /><h3>{ERROR_TITLE[error.kind]}</h3></div>
      <p>{error.message}</p>
      {ERROR_HELP[error.kind] && <p className="muted">{ERROR_HELP[error.kind]}</p>}
      {canRetry && (
        <div className="state-actions">
          <button type="button" className="button" onClick={onRetry} disabled={wait > 0}>
            {wait > 0 ? `Retry in ${wait} s` : "Retry"}
          </button>
          {wait > 0 && <span className="muted countdown">The server asked us to wait {wait} s.</span>}
        </div>
      )}
    </div>
  );
}
