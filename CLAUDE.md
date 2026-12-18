# Desperado coach – notes for Claude
- Python 3.12, FastAPI, pydantic v2, httpx, python-chess, Stockfish. Tests: pytest + pytest-asyncio (auto mode).
- Run tests with: python -m pytest -q   (Windows blocks the pip/pytest .exe shims, always use python -m)
- Layout: app/main.py (settings + API), models.py, desperado.py (signing + callbacks), jobs.py (queue + worker),
  analysis.py (Stockfish, stats, awards), commentary.py (template comments), report.py (builds the report).
- Style: write like a person. No empty __init__.py files. Don't split code into many tiny modules; add a new file
  only when it has one clear job. Docstrings 1–3 lines, comments explain why, not what. Factual wording.
- Facts come from code (Stockfish + stats). The LLM may only phrase facts, never invent or judge moves itself.
- Privacy: only pseudonymised players (P1..P4), stats and FENs may be sent to an LLM provider. Never real names.
- Secrets live in .env only. Never print, log, commit or hard-code API keys. .env must stay in .gitignore.
- Every change needs tests. Tests must not call real LLM APIs or the network; use fakes.
- Templates are the fallback: if the LLM is off, rate-limited (429), times out, or fails validation, the match
  still gets a full report.
