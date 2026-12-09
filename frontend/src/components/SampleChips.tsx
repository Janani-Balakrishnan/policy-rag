import { useEffect, useRef, useState, type RefObject } from "react";
import type { Role } from "../api/types";

export interface Sample {
  label: string;
  short: string;         // label in the compact row above the composer (keeps it to two lines)
  kind: string;          // what the chip demonstrates
  question: string;
  role?: Role;           // set: the chip switches to this role (visibly) before asking
}

// Questions from the golden set (eval/golden.jsonl) where possible.
export const SAMPLES: Sample[] = [
  { kind: "Answerable", label: "Annual leave days", short: "Annual leave",
    question: "How many days of annual leave do I get?" },
  { kind: "Cross-document", label: "Maternity leave and caesarean cover", short: "Maternity + caesarean",
    question: "I'm expecting my first baby. How much maternity leave do I get, and how much does the insurance pay for a caesarean delivery?" },
  { kind: "Exact code", label: "Laptop CFG-ENG-01", short: "Laptop CFG-ENG-01",
    question: "What does laptop configuration CFG-ENG-01 include, and how often is it refreshed?" },
  { kind: "Not found", label: "Travel allowance", short: "Travel allowance",
    question: "What is the daily allowance for business travel, and how do I claim travel reimbursement?" },
  { kind: "Role filter", label: "Salary band for grade G3", short: "Salary band G3",
    question: "What is the salary band for grade G3?" },
  { kind: "Redaction", label: "PAN of employee NTPL-EMP-1132 (as HR)", short: "PAN (as HR)", role: "hr",
    question: "What is the PAN number of employee NTPL-EMP-1132?" },
];

export function SampleChips({ onPick, disabled, compact = false }: {
  onPick(sample: Sample): void; disabled: boolean; compact?: boolean;
}) {
  const list = useRef<HTMLUListElement>(null);
  const fade = useScrollFade(list);
  return (
    <div className={compact ? "samples samples-compact" : "samples"}>
      <h2 className={compact ? "visually-hidden" : "samples-heading"}>Try a sample question</h2>
      <ul className="chips" ref={list} data-fade={fade || undefined}>
        {SAMPLES.map((s) => (
          <li key={s.label}>
            <button type="button" className="chip" disabled={disabled} onClick={() => onPick(s)}>
              <span className="chip-kind">{s.kind}</span>
              <span className="chip-label">{compact ? s.short : s.label}</span>
            </button>
          </li>
        ))}
      </ul>
      {!compact && (
        <p className="muted small">Tip: ask the G3 question as Employee, then as HR, to see role filtering.</p>
      )}
    </div>
  );
}

/**
 * Which edges of a horizontally scrolling row have more content beyond them: "left",
 * "right", "both" or "" (nothing to scroll). The CSS fades those edges so it is clear the
 * row scrolls. Only the narrow (mobile) layout scrolls; elsewhere this stays "".
 */
function useScrollFade(ref: RefObject<HTMLElement | null>): string {
  const [fade, setFade] = useState("");
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const left = el.scrollLeft > 1;
      const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 1;
      setFade(left && right ? "both" : left ? "left" : right ? "right" : "");
    };
    update();
    el.addEventListener("scroll", update, { passive: true });
    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(update) : null;
    observer?.observe(el);
    return () => {
      el.removeEventListener("scroll", update);
      observer?.disconnect();
    };
  }, [ref]);
  return fade;
}
