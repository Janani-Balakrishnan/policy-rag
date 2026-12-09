// The chat thread: a list of turns, one per question. Held in memory only (lost on
// reload), and each question is sent on its own: earlier turns are never sent to the API.
import type { TurnError } from "../api/client";
import type { DoneEvent, Role, Source } from "../api/types";

export type Phase = "searching" | "writing" | "done" | "error";

export interface Turn {
  id: number;
  question: string;
  role: Role;              // the role this question was asked as
  phase: Phase;
  sources: Source[];
  text: string;            // streamed so far; replaced by the final answer on `done`
  done: DoneEvent | null;
  error: TurnError | null;
}

export type Action =
  | { type: "start"; id: number; question: string; role: Role }
  | { type: "restart"; id: number }
  | { type: "sources"; id: number; sources: Source[] }
  | { type: "token"; id: number; text: string }
  | { type: "done"; id: number; done: DoneEvent }
  | { type: "error"; id: number; error: TurnError };

const fresh = { phase: "searching" as Phase, sources: [], text: "", done: null, error: null };

export function threadReducer(turns: Turn[], action: Action): Turn[] {
  if (action.type === "start") {
    return [...turns, { id: action.id, question: action.question, role: action.role, ...fresh }];
  }
  return turns.map((t) => (t.id === action.id ? updateTurn(t, action) : t));
}

function updateTurn(t: Turn, action: Exclude<Action, { type: "start" }>): Turn {
  switch (action.type) {
    case "restart":
      return { ...t, ...fresh };
    case "sources":
      return { ...t, sources: action.sources, phase: "writing" };
    case "token":
      return { ...t, text: t.text + action.text, phase: "writing" };
    case "done":
      return { ...t, text: action.done.answer, done: action.done, phase: "done" };
    case "error":
      return { ...t, error: action.error, phase: "error" };
  }
}

export const isRunning = (t: Turn) => t.phase === "searching" || t.phase === "writing";
