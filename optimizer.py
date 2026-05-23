#!/usr/bin/env python3
"""
llm-context-optimizer: Given a codebase directory and a natural language query,
uses TF-IDF to find and rank the most relevant source files and functions,
then produces a trimmed context block ready to paste into an LLM prompt.
"""

import ast
import os
import sys
import re
import math
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


# ─── Text extraction ─────────────────────────────────────────────────────────

def extract_text_from_python(path: Path) -> Tuple[str, List[dict]]:
    """
    Returns (file_text, list_of_chunks) where each chunk has:
      {label, text, start_line, end_line, path}
    file_text is the full source; chunks are top-level defs.
    """
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "", []

    chunks = []
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        # Treat whole file as one chunk
        return source, [{"label": str(path), "text": source,
                         "start_line": 1, "end_line": source.count("\n") + 1,
                         "path": str(path)}]

    lines = source.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Only top-level and class-level (depth ≤ 1) to keep chunks meaningful
            pass

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno - 1
            end = node.end_lineno if hasattr(node, "end_lineno") else node.lineno
            chunk_lines = lines[start:end]
            chunk_text = "\n".join(chunk_lines)
            # Also include docstring explicitly for ranking
            doc = ast.get_docstring(node) or ""
            label = f"{path}::{node.name}"
            chunks.append({
                "label": label,
                "text": chunk_text + "\n" + doc,
                "start_line": start + 1,
                "end_line": end,
                "path": str(path),
                "name": node.name,
                "kind": "class" if isinstance(node, ast.ClassDef) else "function",
            })

    if not chunks:
        chunks = [{"label": str(path), "text": source,
                   "start_line": 1, "end_line": source.count("\n") + 1,
                   "path": str(path), "name": path.stem, "kind": "module"}]

    return source, chunks


def collect_chunks(root: Path, extensions: List[str]) -> List[dict]:
    """Walk root and extract text chunks from all matching files."""
    all_chunks = []
    for ext in extensions:
        for fpath in root.rglob(f"*{ext}"):
            if any(p in fpath.parts for p in ("__pycache__", ".git", "node_modules", ".venv", "venv")):
                continue
            _, chunks = extract_text_from_python(fpath)
            all_chunks.extend(chunks)
    return all_chunks


# ─── TF-IDF ──────────────────────────────────────────────────────────────────

def tokenize(text: str) -> List[str]:
    """Lowercase, remove punctuation, split, remove very short tokens."""
    # Split camelCase before lowercasing
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9_\s]", " ", text)
    text = re.sub(r"_", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1]


def build_tfidf(chunks: List[dict]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """
    Returns (tf_per_doc, idf) where:
      tf_per_doc[chunk_label][term] = tf score
      idf[term] = idf score
    """
    n = len(chunks)
    tf_per_doc: Dict[str, Dict[str, float]] = {}
    df: Dict[str, int] = defaultdict(int)

    for chunk in chunks:
        tokens = tokenize(chunk["text"])
        if not tokens:
            tf_per_doc[chunk["label"]] = {}
            continue
        freq: Dict[str, int] = defaultdict(int)
        for t in tokens:
            freq[t] += 1
        max_freq = max(freq.values())
        tf = {t: 0.5 + 0.5 * c / max_freq for t, c in freq.items()}
        tf_per_doc[chunk["label"]] = tf
        for t in freq:
            df[t] += 1

    idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
    return tf_per_doc, idf


def score_chunk(query_tokens: List[str], tf: Dict[str, float], idf: Dict[str, float]) -> float:
    """Cosine-like TF-IDF score of a chunk against the query."""
    score = 0.0
    for t in query_tokens:
        if t in tf and t in idf:
            score += tf[t] * idf[t]
    return score


def rank_chunks(query: str, chunks: List[dict], tf_per_doc: Dict, idf: Dict,
                top_n: int = 10) -> List[Tuple[float, dict]]:
    query_tokens = tokenize(query)
    scored = []
    for chunk in chunks:
        s = score_chunk(query_tokens, tf_per_doc.get(chunk["label"], {}), idf)
        if s > 0:
            scored.append((s, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_n]


# ─── Output formatting ───────────────────────────────────────────────────────

def format_context_block(ranked: List[Tuple[float, dict]], query: str,
                          max_chars: int = 8000) -> str:
    """Build a context block ready to paste into an LLM prompt."""
    lines = [
        f"# Context for: {query}",
        f"# Top {len(ranked)} most relevant code sections (ranked by TF-IDF relevance)",
        "",
    ]
    total_chars = sum(len(l) for l in lines)

    for i, (score, chunk) in enumerate(ranked, 1):
        header = (f"## [{i}] {chunk['label']}  "
                  f"(score={score:.3f}, lines {chunk.get('start_line','?')}-{chunk.get('end_line','?')})")
        body = chunk["text"]
        # Trim very long chunks
        if len(body) > 2000:
            body = body[:2000] + "\n... [truncated]"
        section = f"\n{header}\n```python\n{body}\n```\n"
        if total_chars + len(section) > max_chars:
            lines.append(f"\n## [{i}+] Additional matches omitted (context limit reached)")
            break
        lines.append(section)
        total_chars += len(section)

    return "\n".join(lines)


def print_ranked_table(ranked: List[Tuple[float, dict]]):
    """Print a compact ranked table to stdout."""
    print(f"\n{'Rank':<5} {'Score':>7}  {'Kind':<10}  Label")
    print("─" * 70)
    for i, (score, chunk) in enumerate(ranked, 1):
        kind = chunk.get("kind", "?")
        label = chunk["label"]
        if len(label) > 55:
            label = "..." + label[-52:]
        print(f"  {i:<4} {score:>7.4f}  {kind:<10}  {label}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Find the most relevant code for an LLM query using TF-IDF"
    )
    parser.add_argument("root", nargs="?", default=".", help="Codebase root directory")
    parser.add_argument("query", nargs="?", default="", help="Natural language query")
    parser.add_argument("--top", type=int, default=8, help="Number of top chunks to return")
    parser.add_argument("--max-chars", type=int, default=8000, help="Max chars in context block")
    parser.add_argument("--export", metavar="FILE", help="Export context block to file")
    parser.add_argument("--json", metavar="FILE", help="Export ranked results as JSON")
    parser.add_argument("--ext", default=".py", help="Comma-separated file extensions (default: .py)")
    args = parser.parse_args()

    if not args.query:
        parser.print_help()
        sys.exit(1)

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"Error: {root} is not a directory", file=sys.stderr)
        sys.exit(1)

    extensions = [e.strip() for e in args.ext.split(",")]
    print(f"\nScanning {root} for {extensions} files...")
    chunks = collect_chunks(root, extensions)
    if not chunks:
        print("No source files found.")
        sys.exit(0)

    print(f"Indexed {len(chunks)} code chunks.")
    print(f"Query: \"{args.query}\"\n")

    tf_per_doc, idf = build_tfidf(chunks)
    ranked = rank_chunks(args.query, chunks, tf_per_doc, idf, top_n=args.top)

    if not ranked:
        print("No matching chunks found for this query.")
        sys.exit(0)

    print_ranked_table(ranked)

    context = format_context_block(ranked, args.query, max_chars=args.max_chars)

    if args.export:
        Path(args.export).write_text(context, encoding="utf-8")
        print(f"\nContext block exported -> {args.export}")
    else:
        print(f"\n{'─'*70}")
        print(context)

    if args.json:
        out = [{"rank": i+1, "score": s, "label": c["label"],
                "path": c["path"], "lines": f"{c.get('start_line','?')}-{c.get('end_line','?')}"}
               for i, (s, c) in enumerate(ranked)]
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"JSON results exported -> {args.json}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
