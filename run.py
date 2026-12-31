#!/usr/bin/env python
"""Single CLI.
  python run.py ingest [--scan-only] [--force] [--only TEXT] [--metadata]   PDFs -> manifest -> Docling JSON + Markdown
  python run.py index [--chunkers fixed table]                              chunks_fixed / chunks_section / chunks_table
  python run.py ask "question" --run M1|M2|M3|R1..R6 [--json]
  python run.py run --run M3 --questions benchmark/q.jsonl [--split test]
  python run.py grid --questions benchmark/dev.jsonl                        DEV split only: 18 runs + query splitting
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Callable, Optional

from src.chunking.chunk import CHUNKERS, load_corpus
from src.config import load_config, require_llm_model
from src.indexing.index import Index, build_indexes
from src.pipeline import Pipeline, render_answer, run_specs, score
from src.retrieval.hybrid import RunSpec

METRICS = ("recall@5", "mrr", "ndcg@5", "context_tokens")


@dataclass
class Context:
    cfg: dict
    embed: Callable
    count: Callable
    llm: Callable           # () -> chat callable; built lazily so retrieval-only commands need no API key


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def make_context(cfg):
    from src.indexing.embed import BGEEmbedder, CachedEmbedder, token_counter
    from src.llm import build_llm
    e = cfg["embedding"]
    embed = CachedEmbedder(BGEEmbedder(e["model"], e["batch_size"], e.get("max_seq_length", 1024)), e["model"],
                           Path(cfg["paths"]["cache"]) / "embeddings.sqlite")
    return Context(cfg, embed, token_counter(e["model"]), lambda: (require_llm_model(cfg), build_llm(cfg))[1])


def write_meta(cfg, path, **extra):
    meta = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": cfg["embedding"]["model"], "llm_model": cfg["llm"].get("model"),
            "temperature": cfg["llm"].get("temperature", 0), "chunk_tokens": cfg["chunk_tokens"],
            "overlap_tokens": cfg.get("overlap_tokens"), "context_tokens": cfg["context_tokens"],
            "candidates": cfg["candidates"], "rrf_k": cfg["rrf_k"], "table_context_header": cfg.get("table_context_header"),
            "winners": cfg["winners"], **extra}
    Path(path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ ingest
def cmd_ingest(ctx, args):
    from src.parsing.ingest import read_manifest, scan_raw, write_manifest
    paths = ctx.cfg["paths"]
    docs = scan_raw(paths["raw"])
    if not docs:
        sys.exit(f"No PDF found in {paths['raw']}")
    old = {d.doc_id: d for d in read_manifest(paths["manifest"])}
    bad = [d.file_path for d in docs if not d.name_ok]
    for d in docs:
        if d.doc_id in old and old[d.doc_id].sha256 == d.sha256:
            d.parse = old[d.doc_id].parse                  # same file: keep its recorded parse
    if not args.scan_only:
        from src.parsing.parse import parse_document
        for d in docs:
            if args.only and args.only not in d.doc_id:
                continue
            t = time.time()
            d.parse = parse_document(d, ctx.cfg, force=args.force)
            flag = "  WARN: " + "; ".join(d.parse.warnings) if d.parse.warnings else ""
            print(f"{d.doc_id}: {d.parse.n_pages} pages, {d.parse.n_tables} tables, {d.parse.chars:,} chars, "
                  f"{time.time() - t:.0f}s{flag}")
    write_manifest(docs, paths["manifest"])
    scopes = {s: sum(d.scope == s for d in docs) for s in ("consolidated", "separate", "unknown")}
    print(f"{len(docs)} PDFs -> {paths['manifest']}   scope: {scopes}")
    if bad:
        print(f"WARNING: {len(bad)} file names do not follow TICKER_YEAR_TYPE_CONDITION: {bad[:3]} ...")
    if args.metadata:
        from src.parsing.metadata import check_against_manifest, extract_metadata, save_for_review
        from src.text_utils import load_companies
        llm, companies = ctx.llm(), load_companies(paths["companies"])
        for d in docs:
            md = Path(paths["markdown"]) / f"{d.doc_id}.md"
            if not md.exists() or (args.only and args.only not in d.doc_id):
                continue
            meta = extract_metadata(md.read_text(encoding="utf-8"), d, paths["metadata"], llm, companies)
            save_for_review(meta, d, paths["metadata"])
            for w in check_against_manifest(meta, d):
                print(f"{d.doc_id}: {w}")


# ------------------------------------------------------------------ index
def cmd_index(ctx, args):
    cfg = ctx.cfg
    reports = load_corpus(cfg["paths"]["docling_json"])
    multipage = sum(bool(r.warnings) for r in reports)
    if multipage:
        print(f"note: {multipage} reports have tables spanning several PDF pages (page recall may be generous)")
    t = time.time()
    sizes = build_indexes(reports, cfg, ctx.embed, ctx.count, tuple(args.chunkers or CHUNKERS))
    print(f"chunks: {sizes}  seconds: {time.time() - t:.0f}")
    hits = getattr(ctx.embed, "hits", None)
    if hits is not None:
        print(f"embedding cache: {ctx.embed.hits} reused, {ctx.embed.misses} computed")
    from src.retrieval.query_parser import QueryParser
    from src.text_utils import load_aliases
    problems = QueryParser(Index(cfg["paths"]["index"], (args.chunkers or CHUNKERS)[0]).reports,
                           load_aliases(cfg["paths"]["companies"])).problems
    if any(problems.values()):
        print("alias check (companies.csv vs corpus):", problems)


# ------------------------------------------------------------------ ask / run
def cmd_ask(ctx, args):
    pipe = Pipeline(ctx.cfg, run_specs(ctx.cfg)[args.run], ctx.embed, ctx.count, ctx.llm())
    rec = pipe.answer(args.question)
    print(json.dumps(rec, ensure_ascii=False, indent=2) if args.json else render_answer(rec))
    return rec


def cmd_run(ctx, args):
    questions = read_jsonl(args.questions)
    if args.split:
        questions = [q for q in questions if q.get("split") == args.split]
    if not questions:
        sys.exit("No questions to run (check --split)")
    pipe = Pipeline(ctx.cfg, run_specs(ctx.cfg)[args.run], ctx.embed, ctx.count, ctx.llm())
    out = Path(args.out or Path(ctx.cfg["paths"]["results"]) / f"{args.run}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for q in questions:
            row = {"id": q["id"], "run": args.run, **pipe.answer(q["question"])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(q["id"], row["answer"]["status"], row["context_tokens"])
    write_meta(ctx.cfg, out.with_suffix(".meta.json"), run=args.run, n_questions=len(questions), split=args.split,
               questions_sha256=hashlib.sha256(Path(args.questions).read_bytes()).hexdigest())
    return out


# ------------------------------------------------------------------ grid (dev only)
def evaluate(pipe, questions):
    """Mean retrieval metrics and one row per question (for paired tests later)."""
    per = []
    for q in questions:
        hits, _, tokens, parsed = pipe.retrieve(q["question"])           # only the text: no label leakage
        sc = score([h.chunk for h in hits], q["gold"])
        per.append({"id": q["id"], **sc, "context_tokens": tokens,
                    "parsed_tickers": " ".join(parsed["tickers"]), "parsed_years": " ".join(map(str, parsed["years"]))})
    return {m: round(sum(r[m] for r in per) / len(per), 4) for m in METRICS}, per


def cmd_grid(ctx, args):
    cfg = ctx.cfg
    questions = [q for q in read_jsonl(args.questions) if q.get("gold")]
    if not questions:
        sys.exit("No questions with gold pages")
    not_dev = sorted({q.get("split", "<missing>") for q in questions if q.get("split") != "dev"})
    if not_dev and not args.allow_any_split:
        sys.exit(f"grid chooses the winners, so it may run on the DEV split only. Found splits: {not_dev}. "
                 f'Mark dev questions with "split": "dev" (or pass --allow-any-split if you know why).')
    indexes = {c: Index(cfg["paths"]["index"], c) for c in CHUNKERS}
    llm = ctx.llm() if args.llm_fallback else None
    per_rows = []

    def one(spec):
        pipe = Pipeline(cfg, spec, ctx.embed, ctx.count, llm, indexes[spec.chunker])
        mean, per = evaluate(pipe, questions)
        per_rows.extend({**asdict(spec), **r} for r in per)
        return {**asdict(spec), **mean}

    def key(r):                      # selection rule: recall@5, then nDCG, then MRR
        return r["recall@5"], r["ndcg@5"], r["mrr"]

    rows = [one(RunSpec(c, r, f)) for c, r, f in product(CHUNKERS, ("dense", "bm25", "hybrid"), (False, True))]
    best = max(rows, key=key)
    rows.append(one(replace(RunSpec(best["chunker"], best["retriever"], best["filter"]), split=True)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((out, rows), (out.with_name(out.stem + "_per_question.csv"), per_rows)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write_meta(cfg, out.with_suffix(".meta.json"), command="grid", n_questions=len(questions),
               questions_sha256=hashlib.sha256(Path(args.questions).read_bytes()).hexdigest())
    print("best without splitting:", best)
    print("same with splitting:   ", rows[-1])
    print(f"copy into config.yaml (dev winners):\nwinners:\n  chunker: {best['chunker']}\n  retriever: {best['retriever']}")
    print("written to", out, "and", out.with_name(out.stem + "_per_question.csv"))
    return rows


# ------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--scan-only", action="store_true", help="only write the manifest, do not parse")
    i.add_argument("--force", action="store_true", help="re-parse even if the Docling JSON exists")
    i.add_argument("--only", help="process only doc_ids containing this text")
    i.add_argument("--metadata", action="store_true", help="also extract metadata with the LLM")
    x = sub.add_parser("index")
    x.add_argument("--chunkers", nargs="+", choices=CHUNKERS)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--run", default="M2")
    a.add_argument("--json", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--run", default="M1")
    r.add_argument("--questions", required=True)
    r.add_argument("--split", choices=("dev", "test"))
    r.add_argument("--out")
    g = sub.add_parser("grid")
    g.add_argument("--questions", required=True)
    g.add_argument("--out", default="results/grid.csv")
    g.add_argument("--llm-fallback", action="store_true")
    g.add_argument("--allow-any-split", action="store_true")
    return ap


def main(argv=None, ctx: Optional[Context] = None):
    args = build_parser().parse_args(argv)
    ctx = ctx or make_context(load_config(args.config))
    return {"ingest": cmd_ingest, "index": cmd_index, "ask": cmd_ask, "run": cmd_run, "grid": cmd_grid}[args.cmd](ctx, args)


if __name__ == "__main__":
    main()
