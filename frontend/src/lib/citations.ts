// Turns answer text into plain-text pieces and citation pieces, so the UI can render
// "[S1]" as a button. Nothing here produces HTML: the answer is untrusted text and is only
// ever rendered as React text nodes.
//
// Same rule as the server (app/prompting.py): "[S1]", "[s1]", "[S1, S2]", "[S1; S3]".

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "cite"; ids: string[]; raw: string };

const CITATION = /\[\s*[Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*\s*\]/g;

export function splitCitations(answer: string): Segment[] {
  const out: Segment[] = [];
  let last = 0;
  for (const m of answer.matchAll(CITATION)) {
    const start = m.index ?? 0;
    if (start > last) out.push({ kind: "text", text: answer.slice(last, start) });
    const ids = m[0].slice(1, -1).split(/[,;]/).map((s) => s.trim().toUpperCase());
    out.push({ kind: "cite", ids, raw: m[0] });
    last = start + m[0].length;
  }
  if (last < answer.length) out.push({ kind: "text", text: answer.slice(last) });
  return out;
}

/** Cited ids in first-mention order, no repeats (the same order the server reports). */
export function citedIds(answer: string): string[] {
  const seen: string[] = [];
  for (const seg of splitCitations(answer)) {
    if (seg.kind === "cite") for (const id of seg.ids) if (!seen.includes(id)) seen.push(id);
  }
  return seen;
}
