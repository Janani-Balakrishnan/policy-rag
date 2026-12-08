"""
Step 5 evaluation CLI. Runs on the host against the compose database (127.0.0.1).

    python -m eval.run retrieval      stage B: retrieval quality per mode, no LLM
    python -m eval.run calibrate      stage C: not-found gate thresholds, no API calls
    python -m eval.run generate --model M [--thinking low] [--subset all|unanswerable|flash]
                       [--bypass-gate] [--limit N] [--yes]     stage D: answers (uses quota)
    python -m eval.run checks         stage E: deterministic checks, no API calls
    python -m eval.run judge --run RUN [--ids g01,g02] [--show-raw]   stage F (uses quota)
    python -m eval.run judge-check    planted errors the judge must catch (cached)
    python -m eval.run stability --id g19 --model M [--thinking low] [--n 3]

Reads .env for the database login and GEMINI_API_KEY (query embeddings, cached in
eval/cache/, and generation). Never prints either.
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


# ---------------------------------------------------------------- stage D: generation
RUNS_DIR = RESULTS_DIR / "runs"
LEDGER_PATH = Path(__file__).parent / "cache" / "quota_ledger.jsonl"
SUBSETS = ("all", "unanswerable", "flash")


def run_id(model: str, thinking: str, bypass: bool, prompt: str) -> str:
    return (f"{model}__thinking-{thinking}" + ("__gate-bypassed" if bypass else "")
            + f"__prompt-{prompt}")


def select(questions, subset: str, limit):
    chosen = [q for q in questions if subset == "all"
              or (subset == "unanswerable" and not q.answerable)
              or (subset == "flash" and q.flash_subset)]
    return chosen[:limit] if limit else chosen


async def build_items(questions, bypass: bool):
    """Retrieval + gate (c) + prompt for each question, exactly as the API does it.
    Local only: cached query embeddings, the database and the CPU reranker."""
    import numpy as np

    from app import answer, db, main as api, prompting, rerank, retrieval, roles
    from eval.generate import Item

    vectors = query_embeddings(questions)
    engine = db.make_engine(database_url())
    items = []
    try:
        async with db.make_sessionmaker(engine)() as session:
            for q in questions:
                vector = np.array(vectors[q.question], dtype=np.float32)
                result = await retrieval.retrieve(
                    session, q.question, roles.tags_for(q.role),
                    embed_query=lambda _q, v=vector: v, rerank=rerank.rerank)
                prepared = answer.prepare(result, api.TOP_K, api.MIN_RERANK_SCORE,
                                          api.MIN_VECTOR_SIMILARITY, answer.AskTrace())
                hits, gate = prepared.hits, prepared.gate
                if bypass and gate == "both_failed":
                    hits, gate = result.candidates[:api.TOP_K], "bypassed"
                items.append(Item(q.id, gate,
                                  prompting.build_prompt(q.question, hits) if hits else None,
                                  prompting.sources_for(hits)))
    finally:
        await engine.dispose()
    return items


async def generate_stage(args) -> None:
    from datetime import datetime, timezone

    from app import main as api
    from eval import generate as gen
    from eval import golden, quota
    from eval.cache import DiskCache

    limit = quota.limit_for(args.model)
    if args.thinking != "default":
        from google.genai import types
        known = [m.value.lower() for m in types.ThinkingLevel]
        if args.thinking not in known:
            raise SystemExit(f"--thinking must be default or one of {known}")
    settings = gen.Settings(args.model, args.thinking, api.LLM_TEMPERATURE,
                            api.LLM_MAX_OUTPUT_TOKENS)
    questions = select(golden.load(), args.subset, args.limit)
    print(f"building prompts for {len(questions)} questions (local retrieval, no API calls)")
    items = await build_items(questions, args.bypass_gate)

    cache, ledger = DiskCache("answers"), quota.Ledger(LEDGER_PATH)
    planned = gen.planned_requests(items, settings, cache)
    used = ledger.used_today(args.model)
    left = limit.rpd - used
    gate_nf = sum(1 for i in items if i.prompt is None)
    print(f"planned: {planned} request(s) to {args.model} (thinking {args.thinking}); "
          f"{len(items) - planned - gate_nf} cached, {gate_nf} not-found by the gate; "
          f"pace {limit.target_rpm}/min; used today by this eval {used}/{limit.rpd} "
          f"(resets {quota.next_reset(datetime.now(timezone.utc)):%H:%M} UTC)")
    if planned > left:
        raise SystemExit(f"refused: {planned} requests don't fit in the {left} left today")
    if planned and not args.yes and input("proceed? [y/N] ").strip().lower() != "y":
        raise SystemExit("cancelled")

    outcome = await gen.run(items, settings, gen.make_call(api._gemini()), cache=cache,
                            ledger=ledger,
                            throttle=quota.Throttle(quota.min_interval_s(limit.target_rpm)),
                            daily_left=left)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    version = gen.prompt_version()
    path = RUNS_DIR / f"{run_id(args.model, args.thinking, args.bypass_gate, version)}.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "model": args.model, "thinking": args.thinking, "bypass_gate": args.bypass_gate,
        "prompt_version": version,
        "temperature": settings.temperature, "max_output_tokens": settings.max_output_tokens,
        "records": {}}
    for record in outcome.records:
        saved["records"][record["id"]] = record
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{path.stem}: {gen.summary(outcome.records, outcome.requests)}")
    if outcome.stopped:
        print(f"STOPPED: {outcome.stopped}. {len(outcome.remaining)} question(s) remain: "
              f"{', '.join(outcome.remaining)}. Rerun the same command to resume.")


# ---------------------------------------------------------------- stage E: checks
async def checks_stage() -> None:
    from sqlalchemy import select as sql_select

    from app import db, roles
    from eval import checks, golden

    questions = {q.id: q for q in golden.load()}
    engine = db.make_engine(database_url())
    try:
        async with db.make_sessionmaker(engine)() as session:
            document_tags = dict((await session.execute(
                sql_select(db.Document.filename, db.Document.allowed_roles))).all())
    finally:
        await engine.dispose()
    role_tags = {r: roles.tags_for(r) for r in roles.ROLE_TAGS}

    rows, details = [], []
    for path in sorted(RUNS_DIR.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        records = list(run["records"].values())
        c = checks.check_run(records, questions, role_tags, document_tags)
        rows.append([path.stem, len(records), c["unanswerable_not_found"],
                     c["wrongly_not_found"], c["citation_hit"], c["grounded"],
                     c["invalid_citations"], c["role_leakage"], len(c["pii_hits"]),
                     len(c["placeholder_as_value"]),
                     len(c["errors"]), len(c["cut_off"])])
        details.append(f"- **{path.stem}**: false answers {c['false_answers'] or '–'}; "
                       f"wrongly not-found {c['wrongly_not_found_ids'] or '–'}; "
                       f"citation misses {c['citation_misses'] or '–'}; "
                       f"PII {c['pii_hits'] or '–'}; "
                       f"placeholder as value {c['placeholder_as_value'] or '–'}; "
                       f"errors {c['errors'] or '–'}; "
                       f"cut off (MAX_TOKENS) {c['cut_off'] or '–'}")
    print("## Stage E: deterministic checks\n")
    print(md_table(["run", "n", "not-found on unanswerable", "wrongly not-found",
                    "citation hit", "grounded", "invalid cites", "role leakage",
                    "PAN/Aadhaar hits", "placeholder as value", "errors", "cut off"], rows))
    print("\n" + "\n".join(details))


# ---------------------------------------------------------------- stage F: judge
JUDGMENTS_DIR = RESULTS_DIR / "judgments"


def make_judge():
    from app import main as api
    from eval import judge as jd
    from eval import quota
    from eval.cache import DiskCache
    limit = quota.limit_for(jd.JUDGE_MODEL)
    return jd.Judge(jd.make_call(api._gemini()), DiskCache("judgments"),
                    quota.TokenWindow(jd.TOKENS_PER_MINUTE),
                    quota.Throttle(quota.min_interval_s(limit.target_rpm)))


def print_judgment(result, show_raw: bool) -> None:
    if show_raw:
        for step, text in result["raw"].items():
            print(f"--- raw {step} ---\n{text.strip()}")
    print("--- parsed ---")
    for c in result["claims"]:
        print(f"  [{c.get('verdict', '-')}] {c['claim']}"
              + (f"  <- {c['source']}: \"{c['evidence']}\"" if c.get("source") else ""))
    f = result["faithfulness"]
    print(f"  faithfulness {'-' if f is None else f'{f:.2f}'}, relevancy {result['relevancy']}"
          f" ({result['relevancy_reason']})")


async def judge_check_stage() -> None:
    """Planted errors the judge must catch (eval/judge_check.py). Exit code 1 on failure."""
    from eval import golden
    from eval import judge_check as jc

    by_id = {q.id: q for q in golden.load()}
    items = {i.id: i for i in await build_items(
        [by_id[c.question_id] for c in jc.CASES], bypass=False)}
    judge = make_judge()
    results, failed = {}, False
    for case in jc.CASES:
        q = by_id[case.question_id]
        print(f"\n=== {case.name} ({q.id}): {q.question}\nPLANTED ANSWER: {case.answer}")
        result = await judge.judge(q.question, case.answer, items[q.id].prompt)
        print_judgment(result, show_raw=True)
        passed, problems = jc.evaluate(case, result["claims"])
        failed |= not passed
        print("PASS" if passed else "FAIL: " + "; ".join(problems))
        results[case.name] = {"passed": passed, "problems": problems, **result}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "judge_check.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\njudge requests sent: {judge.requests} (cached ones are free)")
    if failed:
        raise SystemExit(1)


async def stability_stage(args) -> None:
    """The same question, N separate requests (sample 1..N in the cache key)."""
    from app import main as api
    from eval import generate as gen
    from eval import golden, quota
    from eval.cache import DiskCache

    by_id = {q.id: q for q in golden.load()}
    (item,) = await build_items([by_id[args.id]], bypass=False)
    limit = quota.limit_for(args.model)
    cache, ledger = DiskCache("answers"), quota.Ledger(LEDGER_PATH)
    call = gen.make_call(api._gemini())
    throttle = quota.Throttle(quota.min_interval_s(limit.target_rpm))
    print(f"{args.id}: {args.n} samples from {args.model} (thinking {args.thinking}), "
          f"prompt {gen.prompt_version()}")
    rows = []
    for k in range(1, args.n + 1):
        settings = gen.Settings(args.model, args.thinking, api.LLM_TEMPERATURE,
                                api.LLM_MAX_OUTPUT_TOKENS, sample=k)
        out = await gen.run([item], settings, call, cache=cache, ledger=ledger,
                            throttle=throttle, daily_left=limit.rpd - ledger.used_today(args.model))
        record = out.records[0] if out.records else {"error": out.stopped}
        rows.append({"sample": k, "requests": out.requests, **record})
        state = ("error " + str(record["error"]) if "error" in record
                 else "NOT_FOUND" if record["not_found"] else "answered")
        print(f"- sample {k}: {state}" + ("" if record.get("not_found") or "error" in record
                                          else f": {record['answer'][:400]}"))
    answered = sum(1 for r in rows if "error" not in r and not r["not_found"])
    print(f"answered {answered}/{args.n}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"stability_{args.id}.json").write_text(
        json.dumps({"model": args.model, "thinking": args.thinking,
                    "prompt_version": gen.prompt_version(), "samples": rows},
                   indent=1, ensure_ascii=False), encoding="utf-8")


async def judge_stage(args) -> None:
    from app import main as api
    from eval import golden, quota
    from eval import judge as jd
    from eval.cache import DiskCache

    run = json.loads((RUNS_DIR / f"{args.run}.json").read_text(encoding="utf-8"))
    by_id = {q.id: q for q in golden.load()}
    ids = args.ids.split(",") if args.ids else list(run["records"])
    targets = [i for i in ids if "error" not in run["records"][i]
               and not run["records"][i]["not_found"]]
    skipped = [i for i in ids if i not in targets]
    print(f"judging {len(targets)} answer(s) from {args.run} with {jd.JUDGE_MODEL}"
          + (f"; skipped (not-found or error): {', '.join(skipped)}" if skipped else ""))
    # The generation prompts, rebuilt exactly (local retrieval only), for their <context>.
    items = {i.id: i for i in await build_items([by_id[i] for i in targets], bypass=False)}
    if run.get("bypass_gate"):
        raise SystemExit("judge the normal runs; gate-bypassed runs only test NOT_FOUND")

    judge = make_judge()
    JUDGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    path = JUDGMENTS_DIR / f"{args.run}.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # Up to --concurrency answers at once; the shared judge keeps 20/min and 12K tokens/min.
    progress = {"done": 0, "failed": []}

    def on_done(qid, result, error):
        progress["done"] += 1
        if error is None:
            saved[qid] = result           # saved after every answer, so a stop loses nothing
            path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
            f = result["faithfulness"]
            outcome = (f"faithfulness {'-' if f is None else f'{f:.2f}'}, "
                       f"relevancy {result['relevancy']}")
        else:
            progress["failed"].append(qid)
            if isinstance(error, jd.JudgeParseError):
                outcome = f"PARSE ERROR {error} (raw reply cached)"
            elif isinstance(error, jd.JudgeIncomplete):
                outcome = f"CUT OFF {error} (not cached)"
            else:
                from app import gemini_retry
                outcome = f"FAILED {gemini_retry.status_of(error)} (not cached)"
        print(f"[{args.run}] {progress['done']}/{len(targets)} done, "
              f"failures {len(progress['failed'])} | {qid}: {outcome}", flush=True)
        if result and args.show_raw:
            q = by_id[qid]
            print(f"=== {qid} ({q.type}): {q.question}\nANSWER: {run['records'][qid]['answer']}")
            print_judgment(result, show_raw=True)

    # Unanswerable questions (g31 included: its value is redacted) expect a refusal.
    jobs = {qid: (by_id[qid].question, run["records"][qid]["answer"], items[qid].prompt,
                  not by_id[qid].answerable)
            for qid in targets}
    await jd.judge_all(judge, jobs, args.concurrency, on_done)
    failed = progress["failed"]
    print(f"[{args.run}] finished: {len(targets) - len(failed)}/{len(targets)} judged, "
          f"failed {failed or '–'}; judge requests sent {judge.requests} (cached ones are free); "
          f"saved {path.relative_to(ROOT)}")


async def human_labels_stage(args) -> None:
    """Write eval/human_labels.jsonl (10 answers, empty label fields) from the judgments."""
    from eval import golden, labels
    from eval import judge as jd

    by_id = {q.id: q for q in golden.load()}
    candidates = []
    for run in args.runs.split(","):
        judged = json.loads((JUDGMENTS_DIR / f"{run}.json").read_text(encoding="utf-8"))
        records = json.loads((RUNS_DIR / f"{run}.json").read_text(encoding="utf-8"))["records"]
        for qid, j in judged.items():
            candidates.append({"run": run, "id": qid, "type": by_id[qid].type,
                               "faithfulness": j["faithfulness"], "relevancy": j["relevancy"],
                               "answer": records[qid]["answer"]})
    chosen = labels.select(candidates)
    items = {i.id: i for i in await build_items([by_id[c["id"]] for c in chosen], bypass=False)}
    lines, keys = [], {}
    for n, c in enumerate(chosen, start=1):
        label_id = f"h{n:02}"
        q = by_id[c["id"]]
        lines.append(json.dumps({
            "label_id": label_id, "question_id": q.id, "question": q.question,
            "answer": c["answer"], "sources": jd.context_of(items[q.id].prompt),
            "faithful": None, "relevancy": None, "notes": ""}, ensure_ascii=False))
        keys[label_id] = {"run": c["run"], "question_id": q.id,
                          "judge_faithfulness": c["faithfulness"],
                          "judge_relevancy": c["relevancy"]}
    out = Path(__file__).parent / "human_labels.jsonl"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out.relative_to(ROOT)} exists (may hold your labels); use --overwrite")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "human_label_keys.json").write_text(json.dumps(keys, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(lines)} answers); judge scores kept apart in "
          f"eval/results/human_label_keys.json")
    for label_id, k in keys.items():
        print(f"  {label_id}: {k['question_id']} from {k['run']}")


def agreement_stage() -> None:
    """Validate the filled-in human labels, then compare them with the judge's scores."""
    from eval import agreement

    rows = [json.loads(line) for line in
            (Path(__file__).parent / "human_labels.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    problems = agreement.validate(rows)
    if problems:
        raise SystemExit("human_labels.jsonl is not usable:\n  " + "\n  ".join(problems))
    keys = json.loads((RESULTS_DIR / "human_label_keys.json").read_text(encoding="utf-8"))
    result = agreement.compare(rows, keys)
    (RESULTS_DIR / "agreement.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"human labels: {len(rows)} rows, valid")
    print(f"faithfulness agreement: {result['faithfulness_agree']}/"
          f"{result['faithfulness_compared']} (no judge verdict, no claims: "
          f"{', '.join(result['faithfulness_no_verdict']) or '–'})")
    print(f"relevancy exact: {result['relevancy_exact']}/{result['n']}, "
          f"within 1: {result['relevancy_within_1']}/{result['n']}")
    for d in result["disagreements"]:
        print(f"  {d['label_id']} {d['question_id']} ({d['run']}) disagree on {', '.join(d['on'])}: "
              f"judge faithfulness {d['judge_faithfulness']}, human {d['human_faithful']}; "
              f"judge relevancy {d['judge_relevancy']}, human {d['human_relevancy']}\n"
              f"     note: {d['notes']}")
    print("saved eval/results/agreement.json")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("retrieval", help="stage B: retrieval metrics, no LLM")
    sub.add_parser("calibrate", help="stage C: not-found gate thresholds, no LLM")
    sub.add_parser("cap-experiment", help="per-document cap in the top k, no API calls")
    g = sub.add_parser("generate", help="stage D: answers from one model (uses quota)")
    g.add_argument("--model", required=True)
    g.add_argument("--thinking", default="default", help="default, or a level such as low")
    g.add_argument("--subset", choices=SUBSETS, default="all")
    g.add_argument("--limit", type=int, help="only the first N selected questions")
    g.add_argument("--bypass-gate", action="store_true",
                   help="send questions the gate would stop to the model anyway")
    g.add_argument("--yes", action="store_true", help="don't ask before sending requests")
    sub.add_parser("checks", help="stage E: deterministic checks on all runs, no API calls")
    j = sub.add_parser("judge", help="stage F: gemma judge on one run (uses quota)")
    j.add_argument("--run", required=True, help="run file name in eval/results/runs, no .json")
    j.add_argument("--ids", help="comma-separated question ids (default: all answered)")
    j.add_argument("--show-raw", action="store_true", help="print the judge's raw replies")
    j.add_argument("--concurrency", type=int, default=4, help="answers judged at once")
    sub.add_parser("judge-check", help="planted errors the judge must catch (uses quota once)")
    st = sub.add_parser("stability", help="one question, N separate requests (uses quota)")
    st.add_argument("--id", required=True)
    st.add_argument("--model", required=True)
    st.add_argument("--thinking", default="default")
    st.add_argument("--n", type=int, default=3)
    hl = sub.add_parser("human-labels", help="write eval/human_labels.jsonl from judgments")
    hl.add_argument("--runs", required=True, help="comma-separated run names")
    hl.add_argument("--overwrite", action="store_true")
    sub.add_parser("agreement", help="judge vs human labels, no API calls")
    args = parser.parse_args(argv)
    # Windows consoles default to cp1252, which cannot print ₹, → or –.
    sys.stdout.reconfigure(encoding="utf-8")
    if args.stage == "agreement":
        agreement_stage()
        return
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
    elif args.stage == "generate":
        asyncio.run(generate_stage(args))
    elif args.stage == "checks":
        asyncio.run(checks_stage())
    elif args.stage == "judge":
        asyncio.run(judge_stage(args))
    elif args.stage == "judge-check":
        asyncio.run(judge_check_stage())
    elif args.stage == "stability":
        asyncio.run(stability_stage(args))
    elif args.stage == "human-labels":
        asyncio.run(human_labels_stage(args))


if __name__ == "__main__":
    main()
