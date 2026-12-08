"""
Step 5 evaluation CLI. Runs on the host against the compose database (127.0.0.1).

    python -m eval.run retrieval      stage B: retrieval quality per mode, no LLM

Reads .env for the database login and GEMINI_API_KEY (needed only for query embeddings,
which are cached in eval/cache/). Never prints either.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).parent / "results"
CANDIDATE_COUNTS = (10, 15, 20)


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """KEY=VALUE lines into os.environ, without overriding variables already set.
    Must run before app modules are imported: they read their settings at import."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def database_url() -> str:
    """EVAL_DATABASE_URL, or the compose database on localhost built from POSTGRES_*.
    (DATABASE_URL in .env, if any, may point at the in-network host "db".)"""
    if os.getenv("EVAL_DATABASE_URL"):
        return os.environ["EVAL_DATABASE_URL"]
    user, password = os.environ["POSTGRES_USER"], os.environ["POSTGRES_PASSWORD"]
    name, port = os.environ["POSTGRES_DB"], os.getenv("POSTGRES_PORT", "5432")
    return (f"postgresql+asyncpg://{quote(user, safe='')}:{quote(password, safe='')}"
            f"@127.0.0.1:{port}/{name}")


def md_table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    def cell(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- stage B: retrieval
def query_embeddings(questions) -> Dict[str, List[float]]:
    """question text -> vector. Cached on disk; all missing ones in ONE batched request."""
    from app import db, embedding_rules, main
    from eval.cache import DiskCache, cache_key

    rules = embedding_rules.current()
    cache = DiskCache("embeddings")

    def key(text):
        return cache_key(kind="query", model=embedding_rules.EMBED_MODEL, dim=db.EMBED_DIM,
                         text=rules.query(text))

    texts = sorted({q.question for q in questions})
    vectors = {t: cache.get(key(t)) for t in texts}
    missing = [t for t, v in vectors.items() if v is None]
    print(f"query embeddings: {len(texts) - len(missing)} cached, {len(missing)} to embed "
          f"({1 if missing else 0} request to {embedding_rules.EMBED_MODEL})")
    if missing:
        fresh = main.embed([rules.query(t) for t in missing], "RETRIEVAL_QUERY")
        for text, vector in zip(missing, fresh, strict=True):
            vectors[text] = [float(x) for x in vector]
            cache.put(key(text), vectors[text])
    return vectors


async def retrieval_stage() -> None:
    import numpy as np
    from sqlalchemy import select

    from app import db, rerank, retrieval, roles
    from eval import golden, metrics

    questions = golden.load()
    vectors = query_embeddings(questions)

    print(f"rerank threads={rerank.THREADS} batch={rerank.BATCH_SIZE}; warming up the model")
    rerank.rerank("warm up", ["first", "second"])

    engine = db.make_engine(database_url())
    sessions = db.make_sessionmaker(engine)
    per_question = []
    try:
        async with sessions() as session:
            document_tags = dict((await session.execute(
                select(db.Document.filename, db.Document.allowed_roles))).all())
            for q in questions:
                tags = roles.tags_for(q.role)
                vector = np.array(vectors[q.question], dtype=np.float32)

                start = time.perf_counter()
                vector_hits = await db.vector_search(session, vector, retrieval.SEARCH_K, tags)
                vector_ms = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                keyword_hits = await db.keyword_search(
                    session, retrieval.keyword_query(q.question), retrieval.SEARCH_K, tags)
                keyword_ms = (time.perf_counter() - start) * 1000

                def pages(items, score):
                    return [{"filename": h.filename, "page": h.page, "chunk_id": h.chunk_id,
                             "score": round(score(h), 4)} for h in items]

                # vector: cosine similarity; keyword: ts_rank_cd; hybrid: RRF score.
                modes = {"vector": pages(vector_hits, lambda h: h.score),
                         "keyword": pages(keyword_hits, lambda h: h.score),
                         "hybrid": pages(retrieval.rrf(vector_hits, keyword_hits,
                                                       limit=max(CANDIDATE_COUNTS)),
                                         lambda c: c.rrf_score)}
                rerank_ms, rerank_scores = {}, {}
                for n in CANDIDATE_COUNTS:
                    candidates = retrieval.rrf(vector_hits, keyword_hits, limit=n)
                    start = time.perf_counter()
                    scores = rerank.rerank(q.question, [c.content for c in candidates])
                    rerank_ms[n] = (time.perf_counter() - start) * 1000
                    ranked = sorted(zip(candidates, scores), key=lambda cs: -cs[1])
                    modes[f"rerank@{n}"] = [
                        {"filename": c.filename, "page": c.page, "chunk_id": c.chunk_id,
                         "score": round(float(s), 4)} for c, s in ranked]
                per_question.append({"id": q.id, "role": q.role, "answerable": q.answerable,
                                     "type": q.type, "modes": modes,
                                     "timings_ms": {"vector": vector_ms, "keyword": keyword_ms,
                                                    **{f"rerank@{n}": ms
                                                       for n, ms in rerank_ms.items()}}})
    finally:
        await engine.dispose()

    report_retrieval(questions, per_question, document_tags)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "retrieval.json"
    # Filenames, pages, chunk ids and scores only: no chunk text, no keys.
    out.write_text(json.dumps({"rerank_threads": rerank.THREADS, "questions": per_question},
                              indent=1), encoding="utf-8")
    print(f"\nper-question results: {out.relative_to(ROOT)}")


def report_retrieval(questions, per_question, document_tags) -> None:
    from app import roles
    from eval import metrics

    by_id = {q.id: q for q in questions}
    mode_names = list(per_question[0]["modes"])

    def ranked(row, mode):
        return [(h["filename"], h["page"]) for h in row["modes"][mode]]

    summaries = {}
    for mode in mode_names:
        rows = [(by_id[r["id"]], metrics.score_question(by_id[r["id"]], ranked(r, mode)))
                for r in per_question if r["answerable"]]
        summaries[mode] = metrics.summarise(rows)

    n = summaries[mode_names[0]]["overall"]["n"]
    print(f"\n## Retrieval, {n} answerable questions (hit@{metrics.K}, recall@{metrics.K}, "
          f"MRR@{metrics.MRR_DEPTH})\n")
    print(md_table(["mode", f"hit@{metrics.K}", f"recall@{metrics.K}", "MRR"],
                   [[m, s["overall"]["hit"], s["overall"]["recall"], s["overall"]["rr"]]
                    for m, s in summaries.items()]))

    types = [t for t in ("single", "cross_doc", "code", "role", "paraphrase")
             if t in summaries[mode_names[0]]]
    print(f"\n## Per type: hit / recall / MRR\n")
    header = ["mode"] + [f"{t} (n={summaries[mode_names[0]][t]['n']})" for t in types]
    print(md_table(header, [[m] + [f"{s[t]['hit']:.2f} / {s[t]['recall']:.2f} / {s[t]['rr']:.2f}"
                                   for t in types] for m, s in summaries.items()]))

    print("\n## RERANK_CANDIDATES: quality vs rerank latency (all 32 questions timed)\n")
    rows = []
    for c in CANDIDATE_COUNTS:
        times = [r["timings_ms"][f"rerank@{c}"] for r in per_question]
        s = summaries[f"rerank@{c}"]["overall"]
        rows.append([c, s["hit"], s["recall"], s["rr"], f"{statistics.median(times):.0f}",
                     f"{metrics.percentile(times, 95):.0f}"])
    print(md_table(["candidates", f"hit@{metrics.K}", f"recall@{metrics.K}", "MRR",
                    "rerank ms p50", "rerank ms p95"], rows))
    for stage in ("vector", "keyword"):
        times = [r["timings_ms"][stage] for r in per_question]
        print(f"{stage} search ms: p50 {statistics.median(times):.0f}, "
              f"p95 {metrics.percentile(times, 95):.0f}")

    leaks = sum(metrics.leaked([h["filename"] for h in hits], roles.tags_for(r["role"]),
                               document_tags)
                for r in per_question for hits in r["modes"].values())
    checked = sum(len(hits) for r in per_question for hits in r["modes"].values())
    print(f"\nrole leakage: {leaks} of {checked} returned chunks (all modes, all 32 questions)")

    print("\n## Misses at rerank@20 (no expected page in the top 5)\n")
    for r in per_question:
        q = by_id[r["id"]]
        if q.answerable and not metrics.hit_at_k(ranked(r, "rerank@20"), q.expected_pages):
            top = ", ".join(f"{f.split('_', 1)[1][:14]} p{p}" for f, p in ranked(r, "rerank@20")[:5])
            print(f"- {q.id} ({q.type}): top 5 = {top}")


# ---------------------------------------------------------------- stage C: calibration
CALIBRATION_MODE = "rerank@15"          # = RERANK_CANDIDATES


def calibration_stage() -> None:
    import math

    from eval import calibrate as cal
    from eval import golden

    questions = golden.load()
    saved = json.loads((RESULTS_DIR / "retrieval.json").read_text(encoding="utf-8"))
    cases = cal.cases_from_results(questions, saved["questions"], CALIBRATION_MODE)
    by_id = {c.id: c for c in cases}
    n_ans = sum(c.answerable for c in cases)
    n_un = len(cases) - n_ans

    def num(v):
        return f"{v:.2f}" if math.isfinite(v) else "absent"

    print(f"## Distributions ({CALIBRATION_MODE}, top {cal.TOP_K} kept)\n")
    print(f"Answerable ({n_ans}): best rerank score of an expected page in the top "
          f"{cal.TOP_K}, and the best vector similarity. Sorted by rerank score.\n")
    rows = sorted((c for c in cases if c.answerable), key=lambda c: c.best_correct_rerank())
    print(md_table(["id", "type", "best correct rerank", "top rerank", "top vector sim"],
                   [[c.id, c.type, num(c.best_correct_rerank()), num(c.rerank_top),
                     num(c.vector_top)] for c in rows]))
    print(f"\nUnanswerable ({n_un}): top rerank score and top vector similarity.\n")
    rows = sorted((c for c in cases if not c.answerable), key=lambda c: -c.rerank_top)
    print(md_table(["id", "type", "top rerank", "top vector sim"],
                   [[c.id, c.type, num(c.rerank_top), num(c.vector_top)] for c in rows]))

    def rate(ids, n):
        lo, hi = cal.wilson(len(ids), n)
        return f"{len(ids)}/{n} = {len(ids) / n:.0%} [{lo:.0%}–{hi:.0%}]"

    def fails(e, gate):
        parts = [f"{i}({cal.outcome(by_id[i], cal.context(by_id[i], gate, e.t_rerank, e.t_vector)).reason})"
                 for i in e.false_not_found]
        return (", ".join(parts) or "–"), (", ".join(e.false_answer) or "–")

    chosen = {}
    for gate in cal.GATES:
        evaluations = cal.sweep(cases, gate)
        print(f"\n## Gate {gate}\n")
        if gate == "either":
            table = [(e, f"rerank ≥ {e.t_rerank:.2f} or vector ≥ {e.t_vector:.3f}")
                     for e in cal.pareto(evaluations)]
            print("Pareto front over all (T_rerank, T_vector) pairs: the lowest false-answer "
                  "count reachable for each false-not-found count.\n")
        else:
            key = (lambda e: e.t_rerank) if gate == "rerank" else (lambda e: e.t_vector)
            fmt = "{:.2f}" if gate == "rerank" else "{:.3f}"
            table = [(e, f"{fmt.format(lo)} … {fmt.format(hi)}" if lo != hi else fmt.format(lo))
                     for lo, hi, e in cal.change_points(evaluations, key)]
        rows = []
        for e, label in table:
            fnf_ids, fa_ids = fails(e, gate)
            rows.append([label, rate(e.false_not_found, n_ans), rate(e.false_answer, n_un),
                         fnf_ids, fa_ids])
        print(md_table(["threshold", "false not-found [95% Wilson]",
                        "false answer [95% Wilson]", "false not-found ids (reason)",
                        "false answer ids"], rows))
        best = cal.choose(evaluations)
        chosen[gate] = best
        if best is None:
            print(f"\nNo threshold keeps false not-found ≤ {cal.MAX_FALSE_NOT_FOUND:.0%}.")
            continue
        print(f"\n**Chosen by the rule:** T_rerank={num(best.t_rerank)}, "
              f"T_vector={best.t_vector:.3f}" if math.isfinite(best.t_vector) else
              f"\n**Chosen by the rule:** T_rerank={num(best.t_rerank)}", end="")
        print(f" → false not-found {rate(best.false_not_found, n_ans)}, "
              f"false answer {rate(best.false_answer, n_un)}")

    current = cal.evaluate(cases, "rerank", 0.0, math.inf)
    print(f"\nFor reference, the current setting (rerank gate, T=0.0): false not-found "
          f"{rate(current.false_not_found, n_ans)} {list(current.false_not_found)}, "
          f"false answer {rate(current.false_answer, n_un)} {list(current.false_answer)}")

    print("\n## Cross-document questions at each gate's chosen thresholds\n")
    rows = []
    for c in (c for c in cases if c.type == "cross_doc"):
        row = [c.id]
        for gate in cal.GATES:
            e = chosen[gate]
            if e is None:
                row.append("n/a")
                continue
            o = cal.outcome(c, cal.context(c, gate, e.t_rerank, e.t_vector))
            row.append(("answered" if o.ok else f"FAIL ({o.reason})") +
                       f", documents in context {o.documents_covered}")
        rows.append(row)
    print(md_table(["id"] + list(cal.GATES), rows))

    out = RESULTS_DIR / "calibration.json"
    out.write_text(json.dumps({
        "mode": CALIBRATION_MODE, "top_k": cal.TOP_K,
        "chosen": {g: None if e is None else {
            "t_rerank": e.t_rerank if math.isfinite(e.t_rerank) else None,
            "t_vector": e.t_vector if math.isfinite(e.t_vector) else None,
            "false_not_found": list(e.false_not_found), "false_answer": list(e.false_answer)}
            for g, e in chosen.items()}}, indent=1), encoding="utf-8")
    print(f"\nsaved: {out.relative_to(ROOT)}")


# ---------------------------------------------------------------- experiment: per-document cap
CAPS = (None, 3, 2)


def cap_experiment() -> None:
    """MAX_CHUNKS_PER_DOC in the final top k: none vs 3 vs 2. No API calls: the saved
    15-candidate reranked lists are reordered, then scored and gated (gate c, current
    thresholds)."""
    import dataclasses

    from eval import calibrate as cal
    from eval import golden, metrics

    t_rerank = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.0"))
    t_vector = float(os.getenv("RAG_MIN_VECTOR_SIMILARITY", "0.674"))
    questions = golden.load()
    by_id = {q.id: q for q in questions}
    saved = json.loads((RESULTS_DIR / "retrieval.json").read_text(encoding="utf-8"))
    base = cal.cases_from_results(questions, saved["questions"], CALIBRATION_MODE)
    n_ans = sum(c.answerable for c in base)

    def label(cap):
        return "no cap" if cap is None else f"cap {cap}"

    capped = {cap: [dataclasses.replace(c, reranked=tuple(metrics.cap_per_document(
        c.reranked, cap, filename=lambda item: item[0][0]))) for c in base] for cap in CAPS}

    summary_rows, per_type_rows, gate_rows = [], [], []
    types = ("single", "cross_doc", "code", "role", "paraphrase")
    for cap, cases in capped.items():
        scored = [(by_id[c.id], metrics.score_question(by_id[c.id], [p for p, _ in c.reranked]))
                  for c in cases if c.answerable]
        s = metrics.summarise(scored)
        summary_rows.append([label(cap), s["overall"]["hit"], s["overall"]["recall"],
                             s["overall"]["rr"]])
        per_type_rows.append([label(cap)] + [f"{s[t]['hit']:.2f} / {s[t]['recall']:.2f} / "
                                             f"{s[t]['rr']:.2f}" for t in types])
        e = cal.evaluate(cases, "either", t_rerank, t_vector)
        reasons = [f"{i}({cal.outcome(c, cal.context(c, 'either', t_rerank, t_vector)).reason})"
                   for i in e.false_not_found for c in cases if c.id == i]
        coverage = ", ".join(
            f"{c.id} {cal.outcome(c, cal.context(c, 'either', t_rerank, t_vector)).documents_covered}"
            for c in cases if c.type == "cross_doc")
        gate_rows.append([label(cap), f"{len(e.false_not_found)}/{n_ans}",
                          ", ".join(reasons) or "–",
                          f"{len(e.false_answer)}/{len(cases) - n_ans}", coverage])

    print(f"## Per-document cap on the final top {metrics.K} ({CALIBRATION_MODE})\n")
    print(md_table(["", f"hit@{metrics.K}", f"recall@{metrics.K}", "MRR"], summary_rows))
    print("\nPer type: hit / recall / MRR\n")
    print(md_table([""] + list(types), per_type_rows))
    print(f"\n## Gate (c) at T_rerank={t_rerank}, T_vector={t_vector}\n")
    print(md_table(["", "false not-found", "ids (reason)", "false answer",
                    "cross_doc documents in context"], gate_rows))

    for qid in ("g19",):
        q = by_id[qid]
        print(f"\n## {qid}: {q.question}\nexpected documents: "
              f"{', '.join(q.expected_documents)}\n")
        for cap, cases in capped.items():
            c = next(c for c in cases if c.id == qid)
            top = ", ".join(f"{f.split('_', 1)[1].split('_')[0]} p{p} ({s:.1f})"
                            + ("*" if (f, p) in c.expected else "")
                            for (f, p), s in c.reranked[:metrics.K])
            print(f"- {label(cap)}: {top}")
        print("  (* = expected page)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("retrieval", help="stage B: retrieval metrics, no LLM")
    sub.add_parser("calibrate", help="stage C: not-found gate thresholds, no LLM")
    sub.add_parser("cap-experiment", help="per-document cap in the top k, no API calls")
    args = parser.parse_args(argv)
    # Windows consoles default to cp1252, which cannot print ₹, → or –.
    sys.stdout.reconfigure(encoding="utf-8")
    if args.stage in ("calibrate", "cap-experiment"):
        sys.path.insert(0, str(ROOT))
        calibration_stage() if args.stage == "calibrate" else cap_experiment()
        return

    load_dotenv()
    # The API container runs the reranker with 2 threads (docker-compose.yml): measure the same.
    os.environ.setdefault("RERANK_THREADS", "2")
    sys.path.insert(0, str(ROOT))
    if args.stage == "retrieval":
        asyncio.run(retrieval_stage())


if __name__ == "__main__":
    main()
