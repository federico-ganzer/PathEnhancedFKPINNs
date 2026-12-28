"""Reweighted signature levels (arm B, arm_opts.level_weights), wrapped paths, early stop on the full
learning-rate schedule, whole-loss Gauss-Newton spectrum, steps-to-tolerance."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pathenhancedfkpinn import fkdata, metrics
from pathenhancedfkpinn.config import resolve
from pathenhancedfkpinn.diagnostics.gn_spectrum import gn_spectrum, gn_spectrum_sum, spectrum_summary
from pathenhancedfkpinn.keys import derive
from pathenhancedfkpinn.losses import pinn
from pathenhancedfkpinn.nets import FieldNet, apply_fn, split
from pathenhancedfkpinn.precision import tree_f64
from pathenhancedfkpinn.problems import make_problem
from pathenhancedfkpinn.signature.words import word_tables
from pathenhancedfkpinn.train import (
    build_arm_data, build_full_spectrum, build_kappa, build_points, build_problem, make_data_term, train,
)  # fmt: skip

LAYERS = ["configs/base.yaml", "configs/manufactured/prelim.yaml"]
TINY = ["data.n_coll=200", "data.n_ic=16", "data.n_bc=16", "data.M=16", "data.dt=0.05", "data.path_block=16",
        "batch.B_x=3", "batch.M_prime=8", "net.width=8", "net.depth=1", "eval.n_eval=16", "eval.every=1",
        "log.every=1", "kappa.steps=[]", "energies.n_points=0"]  # fmt: skip


def _setup(overrides, seed=0):
    cfg = resolve(LAYERS, TINY + overrides)
    problem = build_problem(cfg)
    pts = build_points(problem, cfg, seed)
    lo, hi = problem.lohi_with_time()
    params, static = split(FieldNet.create(problem.d, True, lo, hi, width=8, depth=1, key=derive(seed, "init")))
    u = apply_fn(static)
    return cfg, problem, pts, params, u, build_arm_data(problem, cfg, pts, seed)


def _term(overrides):
    cfg, problem, pts, params, u, ad = _setup(overrides)
    val, logs = make_data_term(problem, cfg, ad, u)(params, jax.random.PRNGKey(1), {"pts": pts, "arm": ad.arrays})
    return float(val), {k: float(v) for k, v in logs.items()}


# --- level weights --------------------------------------------------------------------------------


def test_level_weights_scale_each_level():
    base, lv = _term(["arm=B"])
    ones, lv1 = _term(["arm=B", "arm_opts.level_weights=[1,1,1]"])
    assert ones == base and lv1 == lv
    val, lvw = _term(["arm=B", "arm_opts.level_weights=[1,7.9,41.6]"])
    assert lvw == lv  # per-level logs stay unweighted
    np.testing.assert_allclose(val, lv["level0"] + 7.9 * lv["level1"] + 41.6 * lv["level2"], rtol=1e-12)


def test_level_weights_n3_top_level_only():
    val, lv = _term(["arm=B", "arm_opts.N=3", "arm_opts.level_weights=[1,0,0,55]"])
    np.testing.assert_allclose(val, lv["level0"] + 55 * lv["level3"], rtol=1e-12)


@pytest.mark.parametrize("bad", [["arm=B", "arm_opts.level_weights=[1,2]"],  # N = 2 needs 3
                                 ["arm=B", "arm_opts.level_weights=[1,-1,1]"],
                                 ["arm=E", "arm_opts.level_weights=[1,1,1]"],
                                 ["arm=D", "arm_opts.level_weights=[1,1,1]"]])  # fmt: skip
def test_level_weights_rejected(bad):
    with pytest.raises(ValueError, match="level_weights"):
        _term(bad)


def test_ones_train_exactly_like_b(tmp_path):
    def losses(name, extra):
        train(resolve(LAYERS, TINY + ["arm=B", "optim.steps=3"] + extra), tmp_path / name, smoke=True, resume=False)
        rows = [json.loads(ln) for ln in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        return [r["loss"] for r in rows if "loss" in r]

    assert losses("b", []) == losses("ones", ["arm_opts.level_weights=[1,1,1]"])


def test_level_weights_enter_the_kappa_rows():
    K = ["kappa.steps=[0]", "kappa.n_c=4", "kappa.M=8", "kappa.slices=[1.0]"]
    c = np.array([1.0, 7.9, 41.6])
    out = []
    for lw in ([], ["arm_opts.level_weights=[1,7.9,41.6]"]):
        cfg, problem, pts, params, u, ad = _setup(["arm=B"] + K + lw)
        (spec,) = build_kappa(problem, cfg, ad, u, 0).values()
        out.append(np.asarray(spec.fn(tree_f64(params), *[a[0] for a in spec.args])))
        level = ad.meta["level"]
    np.testing.assert_allclose(out[1], np.sqrt(c[level]) * out[0], rtol=1e-12)


def test_level_energies_match_closed_form():
    """Error sin(k pi x), constant in time, averaged over x and t ~ U(0, T): level n carries
    mean_r P(Poisson(2 lam (T - r)) >= n) times the point loss, lam = nu (k pi)^2. Paths wrapped."""
    from scipy.stats import poisson

    k, nu = 2, 0.05
    p = make_problem("manufactured", nu=nu, k=4, eps=0.1, T=1.0)
    n_t = 16
    t = jnp.repeat((jnp.arange(n_t) + 0.5) / n_t, 4)
    x = jnp.tile(0.9 + jnp.arange(4) / (4.0 * k), n_t)[:, None]  # four phases over half a period: mean sin^2 = 1/2
    x = p.wrap(x)
    tables = word_tables(1, 2, 2)
    ev = metrics.eval_paths(p, x, t, tables, seed=0, M=2000, dt=5e-3, wrap=True)
    assert float(jnp.abs(ev["X"]).max()) <= 1.0

    def u(params, y, tau):
        return p.exact(y, tau) + jnp.sin(k * jnp.pi * y[0])

    E = np.asarray(metrics.word_energies(u, None, ev, p.sigma()))
    level = np.concatenate([[0], tables.level])
    r = (np.arange(2000) + 0.5) / 2000
    mu = 2 * nu * (k * np.pi) ** 2 * (1 - r)
    np.testing.assert_allclose(E[0], 0.5, rtol=0.02)
    for n in (1, 2):
        np.testing.assert_allclose(E[level == n].sum() / E[0], poisson.sf(n - 1, mu).mean(), atol=0.06)


# --- wrapped paths --------------------------------------------------------------------------------


def test_wrap_changes_only_the_model_side():
    p = make_problem("manufactured", nu=0.05, k=4, eps=0.1, T=1.0)
    x, t = jnp.asarray([[0.95], [-0.9], [0.1]]), jnp.asarray([1.0, 0.7, 0.4])
    kw = dict(seed=0, M=64, dt=1e-2, tables=word_tables(1, 2, 2))
    a, b = fkdata.precompute(p, x, t, **kw), fkdata.precompute(p, x, t, wrap=True, **kw)
    for name in ("Y", "ybar", "Phi", "norms", "dW", "s"):
        # equal up to round-off: XLA may order the payoff sum differently in the two programs
        np.testing.assert_allclose(np.asarray(getattr(b, name)), np.asarray(getattr(a, name)), rtol=1e-13, atol=1e-14)
    Xa, Xb = np.asarray(a.X), np.asarray(b.X)
    assert np.abs(Xa).max() > 1.0 and np.abs(Xb).max() <= 1.0  # some paths leave the box unwrapped
    shift = (Xa - Xb) / 2.0
    np.testing.assert_allclose(shift, np.round(shift), atol=1e-12)
    inside = np.abs(Xa) < 1.0
    np.testing.assert_allclose(Xb[inside], Xa[inside], atol=1e-15)

    # model payoff of the exact solution: same on wrapped paths
    from pathenhancedfkpinn.payoff.model import model_payoff

    def u(params, y, tau):
        return p.exact(y, tau)

    pay = [model_payoff(u, None, x[0], t[0], d.X[0], d.dW[0], d.s[0], p.sigma()) for d in (a, b)]
    np.testing.assert_allclose(np.asarray(pay[1]), np.asarray(pay[0]), atol=1e-10)


def test_wrap_needs_a_period():
    with pytest.raises(ValueError, match="period"):
        make_problem("ou", d=1).wrap(jnp.zeros((3, 1)))
    with pytest.raises(ValueError, match="period"):
        make_problem("manufactured", k=2.5).wrap(jnp.zeros((3, 1)))


def test_wrap_config_reaches_training_paths():
    *_, ad = _setup(["arm=B", "data.wrap_paths=true"])
    *_, ad0 = _setup(["arm=B"])
    assert float(jnp.abs(ad.arrays["X"]).max()) <= 1.0 < float(jnp.abs(ad0.arrays["X"]).max())


# --- early stop -----------------------------------------------------------------------------------


def test_stop_step_is_a_prefix_of_the_full_run(tmp_path):
    def run(name, extra):
        cfg = resolve(LAYERS, TINY + ["arm=D", "optim.steps=6"] + extra)
        final = train(cfg, tmp_path / name, smoke=True, resume=False)
        rows = [json.loads(ln) for ln in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
        tr = [(r["step"], r["loss"], r["lr"]) for r in rows if "loss" in r]
        return final, tr, [(r["step"], r["rel_l2_T"]) for r in rows if r.get("event") == "eval"]

    full, tr, ev = run("full", [])
    stop, tr3, ev3 = run("stop", ["optim.stop_step=3"])
    assert full["steps_done"] == 6 and stop["steps_done"] == 3 and stop["status"] == "done"
    assert tr3 == tr[:3] and ev3 == ev[:3]


# --- whole-loss spectrum --------------------------------------------------------------------------

FULL = ["kappa.steps=[0,final]", "kappa.n_c=4", "kappa.M=8", "kappa.slices=[1.0]", "kappa.full.n_fk=4",
        "kappa.full.n_res=7", "kappa.full.n_bc=5", "kappa.full.n_ic=6"]  # fmt: skip


def _shared_rows(problem, pts, u, w, p):
    """sqrt(weight / n) x residual, boundary and initial values at the first 7, 5 and 6 points."""
    r = pinn.residuals(problem, u, p, pts["x_res"][:7], pts["t_res"][:7])
    ub = jax.vmap(lambda x, t: u(p, x, t))(pts["x_bc"][:5], pts["t_bc"][:5])
    ui = jax.vmap(lambda x: u(p, x, jnp.zeros(())))(pts["x_ic"][:6])
    return [jnp.sqrt(w["res"] / 7) * r, jnp.sqrt(w["bc"] / 5) * ub, jnp.sqrt(w["bc"] / 6) * ui]


def _close(got, want):
    """Equal to 1e-8 lambda_1: the network casts its inputs to float32, so derivatives in x and t carry
    float32 round-off that depends on the order of operations."""
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8 * want[0])


def test_full_spectrum_point_arm_matches_dense():
    cfg, problem, pts, params, u, ad = _setup(["arm=Astar", "weights.data=450"] + FULL)

    def whole(p):
        uf = jax.vmap(lambda x, t: u(p, x, t))(pts["x_fk"][:4], pts["t_fk"][:4])
        return jnp.concatenate(_shared_rows(problem, pts, u, cfg["weights"], p) + [jnp.sqrt(450 / 4) * uf])

    got = gn_spectrum_sum(build_full_spectrum(problem, cfg, pts, ad, u), params)
    _close(got, gn_spectrum(whole, params))


def test_full_spectrum_path_arm_matches_dense():
    from pathenhancedfkpinn.payoff.model import model_payoff

    c = np.array([1.0, 7.9, 41.6])
    cfg, problem, pts, params, u, ad = _setup(["arm=B", "arm_opts.level_weights=[1,7.9,41.6]"] + FULL)
    arr, cw = ad.arrays, jnp.asarray(c[ad.meta["level"]])

    def whole(p):
        rows = _shared_rows(problem, pts, u, cfg["weights"], p)
        for i in range(4):
            Yth = model_payoff(u, p, pts["x_fk"][i], pts["t_fk"][i], arr["X"][i], arr["dW"][i], arr["s"][i],
                               problem.sigma())  # fmt: skip
            beta = jnp.mean(Yth[:, None] * arr["Phi"][i], axis=0) / arr["norms"][i]
            rows.append(jnp.sqrt(cfg["weights"]["data"] * cw * arr["norms"][i] / 4) * beta)
        return jnp.concatenate(rows)

    got = gn_spectrum_sum(build_full_spectrum(problem, cfg, pts, ad, u), params)
    _close(got, gn_spectrum(whole, params))


@pytest.mark.parametrize("arm", ["P", "Astar", "D", "B", "E"])
def test_full_spectrum_logged(arm, tmp_path):
    steps = [0, 2] if arm == "P" else [2]  # P has no data-term kappa: check both hooks there
    extra = [f"arm={arm}", "optim.steps=2"] + ([] if arm == "P" else ["kappa.steps=[final]"])
    train(resolve(LAYERS, TINY + FULL + extra), tmp_path, smoke=True, resume=False)
    rows = [json.loads(ln) for ln in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    recs = [r for r in rows if r.get("event") == "kappa"]
    assert [r["step"] for r in recs] == steps
    for r in recs:
        assert {"full_kappa_c0.01", "full_kappa_c0.0001", "full_rank_c0.01", "full_ratio10", "full_ratio20"} <= set(r)
        ev = np.load(tmp_path / "kappa" / f"step{r['step']}.npz")["full"]
        assert np.all(np.diff(ev) <= 0) and np.isclose(r["full_ratio10"], ev[0] / ev[9])


def test_spectrum_summary():
    ev = np.logspace(0, -29, 30)
    s = spectrum_summary(ev, cutoffs=[1e-2, 1e-4], ratios=[10, 40])
    assert s["rank_c0.01"] == 2 and s["rank_c0.0001"] == 4  # strictly above the cutoff
    np.testing.assert_allclose(s["ratio10"], 1e9)
    assert s["ratio40"] is None  # fewer than 40 eigenvalues


# --- steps to tolerance ---------------------------------------------------------------------------


def test_steps_to_tol():
    f = metrics.steps_to_tol
    assert f([0, 250, 500, 750], [1.0, 0.5, 0.009, 0.008], 1e-2) == 500
    assert f([0, 250, 500, 750, 1000], [1.0, 0.009, 0.02, 0.01, 0.009], 1e-2) == 750  # one dip does not count
    assert f([0, 250, 500], [1.0, 0.5, 0.009], 1e-2) is None  # needs two evaluations in a row
    assert f([0, 250], [1.0, 0.5], 1e-2) is None


# --- divergence guard -----------------------------------------------------------------------------


def test_negative_initial_loss_does_not_halt(tmp_path):
    """Arm B's data term is a U-statistic and can be negative; the guard (loss > 1e3 x initial) must
    not read that as divergence."""
    cfg = resolve(LAYERS, TINY + ["arm=B", "arm_opts.N=3", "arm_opts.level_weights=[1,0,0,3000]", "optim.steps=3"])
    for seed in range(6):
        cfg["seed"] = seed
        final = train(cfg, tmp_path / str(seed), smoke=True, resume=False)
        rows = [json.loads(ln) for ln in (tmp_path / str(seed) / "metrics.jsonl").read_text().splitlines()]
        first = next(r["loss"] for r in rows if "loss" in r)
        if first < 0:
            assert final["status"] == "done", final["reason"]
            return
    pytest.fail("no seed started with a negative loss: the test does not exercise the guard")
