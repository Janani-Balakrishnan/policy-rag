import type { DoneEvent } from "../api/types";
import { describeGate, describeStatus, parseAttempts, stageRows } from "../lib/attempts";

/** "How this answer was made": everything here comes from the done event. */
export function HowMade({ done }: { done: DoneEvent }) {
  const attempts = parseAttempts(done.llm_calls);
  const rows = stageRows(done.timings_ms);
  return (
    <details className="how-made">
      <summary>How this answer was made</summary>
      <dl className="how-grid">
        <dt>Relevance gate</dt>
        <dd>{describeGate(done.gate)}</dd>

        <dt>Model</dt>
        <dd>{done.model ?? "Not called"}</dd>

        <dt>Model calls</dt>
        <dd>
          {attempts.length === 0 ? "None" : (
            <ol className="attempts" aria-label="Model calls in order">
              {attempts.map((a, i) => (
                <li key={i} className={a.ok ? "attempt is-ok" : "attempt is-failed"}>
                  <span className="attempt-label">{a.label}</span>
                  <span className="attempt-status">{describeStatus(a)}</span>
                  {a.ms !== null && <span className="attempt-ms">{formatMs(a.ms)}</span>}
                </li>
              ))}
            </ol>
          )}
        </dd>
      </dl>

      {rows.length > 0 && (
        <table className="timings">
          <caption>Time per stage</caption>
          <thead>
            <tr><th scope="col">Stage</th><th scope="col">Time</th><th scope="col"><span className="visually-hidden">Bar</span></th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key}>
                <th scope="row">{r.label}</th>
                <td className="num">{formatMs(r.ms)}</td>
                <td className="bar-cell">
                  {/* SVG attributes, not inline styles: allowed by the CSP. */}
                  <svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <rect className="bar-track" x="0" y="0" width="100" height="8" rx="2" />
                    <rect className="bar" x="0" y="0" width={Math.max(1, r.fraction * 100)} height="8" rx="2" />
                  </svg>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="muted small">First token and full answer are measured from the start of the
        model call; the search stages run before it.</p>
    </details>
  );
}

export function formatMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}
