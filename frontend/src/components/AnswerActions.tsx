import { useState } from "react";
import { sendFeedback } from "../api/client";
import { CopyIcon, ThumbDownIcon, ThumbUpIcon } from "./Icons";

/** Copy the answer; thumbs up/down only for traced answers (run_id present). */
export function AnswerActions({ answer, runId }: { answer: string; runId: string | null }) {
  const [copyState, setCopyState] = useState<"" | "Copied" | "Copy failed">("");
  const [vote, setVote] = useState<0 | 1 | null>(null);
  const [voteState, setVoteState] = useState<"" | "Thanks for the feedback." | "Feedback could not be sent.">("");

  async function copy() {
    try {
      await navigator.clipboard.writeText(answer);
      setCopyState("Copied");
    } catch {
      setCopyState("Copy failed");
    }
  }

  async function rate(score: 0 | 1) {
    if (!runId || vote !== null) return;
    setVote(score);
    const ok = await sendFeedback(runId, score);
    setVoteState(ok ? "Thanks for the feedback." : "Feedback could not be sent.");
    if (!ok) setVote(null);
  }

  return (
    <div className="answer-actions">
      <button type="button" className="ghost-button" onClick={copy}>
        <CopyIcon /><span>Copy answer</span>
      </button>
      {runId && (
        <div className="feedback" role="group" aria-label="Was this answer helpful?">
          <span className="muted small">Helpful?</span>
          <button type="button" className="ghost-button icon-only" aria-label="Helpful"
                  aria-pressed={vote === 1} disabled={vote !== null} onClick={() => rate(1)}>
            <ThumbUpIcon />
          </button>
          <button type="button" className="ghost-button icon-only" aria-label="Not helpful"
                  aria-pressed={vote === 0} disabled={vote !== null} onClick={() => rate(0)}>
            <ThumbDownIcon />
          </button>
        </div>
      )}
      <span className="muted small" role="status">{copyState || voteState}</span>
    </div>
  );
}
