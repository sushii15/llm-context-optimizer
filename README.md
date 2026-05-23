# llm-context-optimizer

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)]()
[![No API Keys](https://img.shields.io/badge/API%20Keys-None%20Required-orange)]()

> **Stop pasting the wrong code into ChatGPT.** Give `llm-context-optimizer` a codebase and a natural language question — it finds and ranks the most relevant functions and files using TF-IDF, then produces a trimmed, paste-ready context block for your LLM of choice.

---

## The problem

LLMs have limited context windows. When you ask "how does authentication work?", you need to paste the *right* 2–3 functions — not your entire `src/` folder. Finding them manually is slow and error-prone. `llm-context-optimizer` does it in milliseconds, no API keys needed.

---

## Features

- **Zero external dependencies** — pure Python stdlib only (`ast`, `re`, `math`, `json`)
- **AST-aware chunking** — splits files into function- and class-level chunks for fine-grained ranking
- **TF-IDF ranking** — battle-tested information retrieval, not heuristics or magic
- **CamelCase + snake_case tokenization** — understands code naming conventions
- **Context block output** — formatted for direct pasting into LLM prompts
- **JSON export** — pipe results into other tools
- **Configurable** — control chunk count, max characters, file extensions

---

## Installation

```bash
git clone https://github.com/sushii15/llm-context-optimizer.git
cd llm-context-optimizer
# No pip install required — zero dependencies!
```

---

## Usage

```bash
# Basic: find most relevant code for a query
python optimizer.py /path/to/your/project "how does user authentication work"

# Export the context block to a file
python optimizer.py ./src "database connection pooling" --export context.txt

# Show top 15 results (default: 8)
python optimizer.py . "error handling middleware" --top 15

# Export JSON results for downstream tooling
python optimizer.py . "async task queue" --json results.json

# Scan JS/TS files too
python optimizer.py . "React state management" --ext .py,.js,.ts
```

### Example Output

```
Scanning /home/user/myapp for ['.py'] files...
Indexed 63 code chunks.
Query: "user authentication jwt token"

Rank   Score  Kind        Label
──────────────────────────────────────────────────────────────────────
  1   1.8432  function    src/auth.py::verify_jwt_token
  2   1.5210  function    src/auth.py::login_user
  3   1.1033  class       src/models.py::UserSession
  4   0.8754  function    src/middleware.py::require_auth
  5   0.4201  function    src/utils.py::hash_password

──────────────────────────────────────────────────────────────────────
# Context for: user authentication jwt token
# Top 5 most relevant code sections (ranked by TF-IDF relevance)

## [1] src/auth.py::verify_jwt_token  (score=1.843, lines 42-67)
def verify_jwt_token(token: str) -> Optional[User]:
    """Verify a JWT token and return the associated user."""
    ...
```

---

## How it works

1. **AST Parse** — splits each `.py` file into function/class-level chunks with docstrings
2. **TF-IDF Index** — builds term frequency and inverse document frequency tables across all chunks
3. **Query Tokenization** — handles camelCase, snake_case, and natural language
4. **Cosine-style Scoring** — ranks chunks by how well their tokens match the query
5. **Context Assembly** — formats top-N chunks into a paste-ready block with line numbers

---

## Running Tests

```bash
python -m pytest test_optimizer.py -v
# or
python test_optimizer.py
```

---

## Contributing

1. Fork the repo
2. Create a branch: `git checkout -b feature/my-improvement`
3. Commit: `git commit -m 'feat: add X'`
4. Open a Pull Request

Ideas welcome: support for more languages (JS/TS via regex, Go, Rust), embedding-based ranking (with optional sentence-transformers), VSCode extension, or `git blame` weighting.

---

## License

MIT License — Copyright (c) 2026 sushii15
