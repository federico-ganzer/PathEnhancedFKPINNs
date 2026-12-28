"""Tables for the level-weight runs (configs/manufactured/level_weights.yaml). Numbers only.

    uv run python scripts/level_weights.py [--tol 1e-2] [--root results]

1. Steps until rel_l2_T <= tol at two evaluations in a row, per seed, and the paired ratio to B.
2. Whole-loss Gauss-Newton spectrum at steps 0, 1000 and the end: lambda_1/lambda_10, lambda_1/lambda_20,
   eigenvalue counts and kappa per cutoff (geometric mean over seeds; counts: mean).
3. Error coefficients of sin(pi x) and sin(4 pi x) at t = T against step, from the snapshots.
4. Wrapped B against the saved prelim B (paths not wrapped), same seeds and steps.
Unfinished runs are listed and left out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pathenhancedfkpinn.config import ROOT
from pathenhancedfkpinn.metrics import steps_to_tol

ARMS = ("P", "Astar", "Astarx45", "B", "Bx16", "Bw2", "Bw3", "E", "Ex5", "D")
SHOW = (0, 250, 500, 1000, 1500, 2000, 3000, 5000, 7500, 10000)


def records(run: Path) -> list[dict]:
    return [json.loads(ln) for ln in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln]


def load(root: Path, name: str) -> dict[int, Path]:
    """{seed: run dir} of the finished runs of one configuration folder."""
    out = {}
    for d in sorted((root / name).glob("seed*")):
        f = d / "final.json"
        if f.exists() and json.loads(f.read_text())["status"] == "done":
            out[int(d.name[4:])] = d
        else:
            print(f"[not finished] {d}")
    return out


def eval_curve(run: Path) -> tuple[list[int], list[float]]:
    ev = [r for r in records(run) if r.get("event") == "eval"]
    return [r["step"] for r in ev], [r["rel_l2_T"] for r in ev]


def mode_coef(run: Path, step: int, k: int) -> float | None:
    """Coefficient of sin(k pi x) in (u_theta - u*)(x, T) on the box [-1, 1], from the snapshot grid."""
    f = run / "snapshots" / f"step{step}.npz"
    if not f.exists():
        return None
    g = np.load(run / "snapshots" / "grid.npz")
    e = np.load(f)["d0"][-1] - g["exact_d0"][-1]
    return float(np.trapezoid(e * np.sin(k * np.pi * g["x"]), g["x"]))


def gmean(v) -> float:
    v = [x for x in v if x is not None]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tol", type=float, default=1e-2)
    ap.add_argument("--root", default=str(ROOT / "results"))
    ap.add_argument("--name", default="manufactured-level_weights")
    a = ap.parse_args(argv)
    root = Path(a.root)
    runs = {arm: load(root, f"{a.name}__{arm}/default") for arm in ARMS}
    runs = {arm: r for arm, r in runs.items() if r}
    if not runs:
        print(f"no finished runs under {root}/{a.name}__*")
        return 1

    steps = {arm: {s: steps_to_tol(*eval_curve(d), a.tol) for s, d in r.items()} for arm, r in runs.items()}
    print(f"\nSteps to rel_l2_T <= {a.tol:g} at two evaluations in a row ('-': not reached)")
    print(f"{'arm':10s} {'per seed':30s} {'arm / B, paired':30s} final rel_l2_T (geo mean)")
    for arm, r in runs.items():
        per = " ".join(f"{s}:{'-' if v is None else v}" for s, v in steps[arm].items())
        base = steps.get("B", {})
        ratio = " ".join(f"{s}:{v / base[s]:.2f}" for s, v in steps[arm].items() if v is not None and base.get(s))
        print(f"{arm:10s} {per:30s} {ratio or '-':30s} {gmean([eval_curve(d)[1][-1] for d in r.values()]):.2e}")

    print("\nWhole-loss Gauss-Newton spectrum (geometric mean over seeds; counts: mean)")
    for arm, r in runs.items():
        by_step: dict[int, list[dict]] = {}
        for d in r.values():
            for rec in records(d):
                if rec.get("event") == "kappa":
                    by_step.setdefault(rec["step"], []).append(rec)
        for step, recs in sorted(by_step.items()):
            keys = [k for k in recs[0] if k.startswith("full_")]
            val = {k: np.mean([x[k] for x in recs]) if "rank" in k else gmean([x[k] for x in recs]) for k in keys}
            print(f"{arm:10s} step {step:6d}  " + "  ".join(f"{k[5:]} {v:.3g}" for k, v in val.items()))

    for k, exact in ((1, 1.0), (4, 0.1)):
        print(f"\nError coefficient of sin({k} pi x) at t = T, mean |.| over seeds (coefficient in u*: {exact})")
        print(f"{'arm':10s} " + " ".join(f"{s:>8d}" for s in SHOW))
        for arm, r in runs.items():
            row = []
            for s in SHOW:
                v = [c for c in (mode_coef(d, s, k) for d in r.values()) if c is not None]
                row.append(f"{np.mean(np.abs(v)):8.1e}" if v else f"{'':>8s}")
            print(f"{arm:10s} " + " ".join(row))

    old = root / "manufactured-prelim__B" / "N2_M500"
    if "B" in runs and old.exists():
        print("\nB: wrapped / not wrapped, rel_l2_T per seed at the same step")
        prelim = load(old.parent, old.name)
        for s in sorted(set(runs["B"]) & set(prelim)):
            new, ref = dict(zip(*eval_curve(runs["B"][s]))), dict(zip(*eval_curve(prelim[s])))
            common = [t for t in sorted(set(new) & set(ref)) if t]
            print(f"seed {s}: " + "  ".join(f"{t}: {new[t]:.1e}/{ref[t]:.1e}" for t in common))
    return 0


if __name__ == "__main__":
    sys.exit(main())
