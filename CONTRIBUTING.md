# Contributing

## Setup

```bash
python3 -m venv .venv       # Python 3.11 or newer; on Windows: py -3.12 -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
git config core.hooksPath .githooks   # runs the data guard before every commit
python -m pytest -q
```

CI sets `DIFF_NO_SKIPS=1`, which turns every skipped test into a failure, so a check that did not run cannot pass. Set it locally to see the same.

## Rules

- Write the test first. Every function gets a test that fails before the code is written. Maths is checked against a closed form, a brute-force calculation or PyTorch in float64.
- One issue per PR. The PR says `Closes #n` only when it finishes the issue.
- Keep data out of git. Downloaded datasets, checkpoints and run outputs live in `data/`, `models/` and `results/` (ignored). The guard allows only the browser demo's weights in `web/weights/` (up to 8 MB per file).
- Keep PyTorch out of `src/`. It appears in `tests/` and `experiments/` only, as the reference the engine is measured against.
- Make experiments reproduce. Every number in `REPORT.md` comes from `python -m experiments.<name>` and fits a laptop CPU. Report seeds and what was held equal.
