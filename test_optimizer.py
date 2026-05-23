"""Tests for llm-context-optimizer."""
import unittest
import tempfile
import json
from pathlib import Path
import sys
sys.path.insert(0, "/tmp/llm-context-optimizer")

from optimizer import (
    tokenize, build_tfidf, score_chunk, rank_chunks,
    collect_chunks, extract_text_from_python, format_context_block
)


class TestTokenize(unittest.TestCase):

    def test_lowercases(self):
        self.assertEqual(tokenize("Hello World"), ["hello", "world"])

    def test_splits_camel_case(self):
        tokens = tokenize("parseFile")
        self.assertIn("parse", tokens)
        self.assertIn("file", tokens)

    def test_splits_snake_case(self):
        tokens = tokenize("build_graph")
        self.assertIn("build", tokens)
        self.assertIn("graph", tokens)

    def test_removes_short_tokens(self):
        tokens = tokenize("a b go do it")
        # single-char and two-char tokens may be filtered
        self.assertNotIn("a", tokens)

    def test_handles_empty(self):
        self.assertEqual(tokenize(""), [])


class TestTFIDF(unittest.TestCase):

    def _make_chunks(self, texts):
        return [{"label": f"doc{i}", "text": t} for i, t in enumerate(texts)]

    def test_idf_common_term_lower(self):
        chunks = self._make_chunks(["dog cat", "dog bird", "fish whale"])
        tf, idf = build_tfidf(chunks)
        # "dog" appears in 2/3 docs, "fish" in 1/3 — fish should have higher IDF
        self.assertGreater(idf.get("fish", 0), idf.get("dog", 0))

    def test_score_relevant_chunk_higher(self):
        chunks = self._make_chunks([
            "authentication login password user session token",
            "database query sql table join select",
        ])
        tf, idf = build_tfidf(chunks)
        query_tokens = tokenize("user authentication session")
        s0 = score_chunk(query_tokens, tf["doc0"], idf)
        s1 = score_chunk(query_tokens, tf["doc1"], idf)
        self.assertGreater(s0, s1)

    def test_rank_chunks_returns_top_n(self):
        chunks = self._make_chunks([
            "http server request response handler",
            "database connection pool query",
            "user authentication jwt token",
            "file parser ast node visitor",
        ])
        tf, idf = build_tfidf(chunks)
        ranked = rank_chunks("parse file ast", chunks, tf, idf, top_n=2)
        self.assertLessEqual(len(ranked), 2)
        self.assertGreater(ranked[0][0], 0)

    def test_rank_returns_empty_for_no_match(self):
        chunks = self._make_chunks(["completely unrelated content here"])
        tf, idf = build_tfidf(chunks)
        ranked = rank_chunks("xyzzy frobnicator quux", chunks, tf, idf)
        self.assertEqual(ranked, [])


class TestExtractText(unittest.TestCase):

    def test_extracts_functions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "mod.py"
            p.write_text("def authenticate(user, pwd):\n    \"\"\"Check credentials.\"\"\"\n    pass\n")
            _, chunks = extract_text_from_python(p)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]["name"], "authenticate")
            self.assertIn("authenticate", chunks[0]["text"])

    def test_extracts_classes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "mod.py"
            p.write_text("class Database:\n    def connect(self): pass\n")
            _, chunks = extract_text_from_python(p)
            kinds = {c["kind"] for c in chunks}
            self.assertIn("class", kinds)

    def test_handles_syntax_error_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad.py"
            p.write_text("def broken(\n    # unterminated")
            _, chunks = extract_text_from_python(p)
            # Should return at least one chunk (whole file)
            self.assertGreaterEqual(len(chunks), 1)


class TestCollectAndRank(unittest.TestCase):

    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "auth.py").write_text(
                "def login(user, password):\n    \"\"\"Authenticate user with password.\"\"\"\n    pass\n"
            )
            (Path(tmpdir) / "db.py").write_text(
                "def connect(host, port):\n    \"\"\"Connect to database.\"\"\"\n    pass\n"
            )
            chunks = collect_chunks(Path(tmpdir), [".py"])
            tf, idf = build_tfidf(chunks)
            ranked = rank_chunks("user login authentication password", chunks, tf, idf, top_n=5)
            # The login/auth chunk should rank above db connection
            self.assertGreater(len(ranked), 0)
            top_label = ranked[0][1]["label"]
            self.assertIn("auth", top_label.lower())


class TestFormatContextBlock(unittest.TestCase):

    def test_format_includes_query(self):
        ranked = [(0.5, {"label": "mod::func", "text": "def func(): pass",
                         "start_line": 1, "end_line": 1, "kind": "function"})]
        block = format_context_block(ranked, "find the function")
        self.assertIn("find the function", block)
        self.assertIn("mod::func", block)

    def test_format_truncates_long_chunk(self):
        long_text = "x = 1\n" * 500  # 3000+ chars
        ranked = [(0.9, {"label": "big::chunk", "text": long_text,
                         "start_line": 1, "end_line": 500, "kind": "function"})]
        block = format_context_block(ranked, "some query")
        self.assertIn("truncated", block)


if __name__ == "__main__":
    unittest.main()
