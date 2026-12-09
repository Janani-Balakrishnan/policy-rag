import { useState, type FormEvent, type KeyboardEvent } from "react";
import { SendIcon } from "./Icons";

export const MAX_QUESTION = 500;

/** The question box. Enter sends, Shift+Enter adds a new line. */
export function Composer({ onAsk, busy }: { onAsk(question: string): void; busy: boolean }) {
  const [text, setText] = useState("");

  function submit(e?: FormEvent) {
    e?.preventDefault();
    const question = text.trim();
    if (!question || busy) return;
    onAsk(question);
    setText("");
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <label htmlFor="question" className="visually-hidden">Your question</label>
      <textarea id="question" rows={1} value={text} maxLength={MAX_QUESTION}
                placeholder="Ask about leave, insurance, laptops, salaries…"
                aria-describedby="composer-hint"
                onChange={(e) => setText(e.target.value)} onKeyDown={onKeyDown} />
      <button type="submit" className="button send" disabled={busy || !text.trim()}>
        <SendIcon /><span>{busy ? "Answering…" : "Ask"}</span>
      </button>
      <p id="composer-hint" className="muted small composer-hint">
        Enter to send, Shift+Enter for a new line.
      </p>
    </form>
  );
}
