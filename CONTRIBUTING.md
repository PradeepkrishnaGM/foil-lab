# Contributing to Foil-Lab

Bug reports, benchmark cases and fixes are welcome. Please open an issue before a large change so
we can agree on the approach first.

## Set up

```bash
git clone https://github.com/PradeepkrishnaGM/foil-lab
cd foil-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
```

## Tests

```bash
python -m pytest tests/ -q -m "not slow"     # fast suite, under a minute; CI runs this
python -m pytest tests/ -q                   # everything (about 30 minutes)
python -m pytest tests/test_notebook.py -q   # notebook time limit; run it on its own
```

- Mark a test `slow` if it takes more than about 2 seconds. The fast suite must stay under 60 s.
- Tests marked `xfoil` need `/usr/bin/xfoil` and `xvfb-run` and are skipped without them. The
  committed XFOIL reference polars let every other test run without XFOIL.
- A change to the solver must keep the golden-value tests unchanged, or explain in the pull request
  why the values change and show the benchmark before and after
  (`python -m foil_lab.benchmark --help`, results in `VALIDATION.md`).

## Rules for code

- **XFOIL is GPL.** Foil-Lab uses it only as an external program for the benchmark. Do not read,
  copy, translate or port XFOIL source code into this project. Implement methods from published
  papers and textbooks and cite them in the docstring (see `docs/methods.md`).
- Do not commit third-party airfoil coordinates or wind-tunnel data. Data is downloaded on demand
  into a cache outside the repository.
- Tunable numbers belong in the parameters module (`foil_lab.params`), with a documented default.
- Public functions need type hints and docstrings. No `plt.show()` in library code.
- Report accuracy as measured. Do not widen a tolerance or mark a test as expected-failure to make
  it pass.

## Pull requests

Keep each pull request to one change, describe what it fixes and how you checked it, and make sure
the fast suite passes. By contributing you agree that your work is released under the MIT licence.
