"""Residual line search on the flap cases that fail at Re 6e6 (v2.3 study, DECISIONS.md v2.3).

Wraps :func:`foil_lab.viscous.step_scale` while :func:`main` runs: after the admissibility limits,
the step is halved (at most four times) until the largest residual falls. Runs the benchmark sweep
of one case and prints, per angle, convergence with the line search and in the v2.2 benchmark rows
(``benchmark_output/v22_flaps``, generated output, not in git) and the change in Cl. The solver
itself is not changed. About 10 minutes per case.

Print with ``python -m tests.diagnostics.flap_line_search NACA2412_F10 6e6``.
"""

from __future__ import annotations

import csv
import sys
import time
import warnings

import numpy as np

from foil_lab import viscous as V
from foil_lab.benchmark.sections import canonical
from foil_lab.benchmark.viscous_run import _sweeps

HALVINGS = 4


def _with_line_search(orig):
    def scaled(x, dx, st, reynolds, prm):
        om, why = orig(x, dx, st, reynolds, prm)
        r0 = float(np.max(np.abs(V.residual(x, st, reynolds, prm))))
        for _ in range(HALVINGS):
            try:
                r1 = float(np.max(np.abs(V.residual(x + om * dx, st, reynolds, prm))))
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                r1 = np.inf
            if np.isfinite(r1) and r1 < r0:
                return om, why
            om *= 0.5
            why = "line search"
        return om, why
    return scaled


def main(name: str, reynolds: float) -> None:
    up, down = _sweeps()
    res: dict = {}
    orig = V.step_scale
    V.step_scale = _with_line_search(orig)
    t = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            V.sweep(canonical(name).coords, up + down, reynolds,
                    on_result=lambda a, r, s, w, e: res.__setitem__(a, r))
    finally:
        V.step_scale = orig
    path = f"benchmark_output/v22_flaps/ours/{name}_Re{int(reynolds)}.csv"
    old = {float(r["alpha"]): r for r in csv.DictReader(open(path))}
    print(name, reynolds, f"{time.time() - t:.0f} s")
    for a in sorted(res):
        r, o = res[a], old[a]
        ok = r is not None and r.converged
        d = f"dCl {r.cl - float(o['cl']):+.1e}" if ok and o["converged"] == "1" else ""
        print(f"{a:5.1f}  line search {int(ok)}  v2.2 {o['converged']}  {d}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
