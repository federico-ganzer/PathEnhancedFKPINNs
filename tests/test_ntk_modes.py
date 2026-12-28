"""Data-term operator spectrum: k_eff of known directions, Parseval weights, end-to-end on a network."""

import numpy as np

from pathenhancedfkpinn.diagnostics.ntk_modes import level_jacobians, operator_spectrum, parseval, resolved_count
from pathenhancedfkpinn.keys import derive
from pathenhancedfkpinn.nets import FieldNet, apply_fn, split


def test_k_eff_of_sine_features():
    # a "network" whose parameter directions are sin(k pi x), k = 1, 3, 7: J_n = d^n/dx^n of those
    x = np.linspace(-1.0, 1.0, 401)
    ks = np.array([1.0, 3.0, 7.0])
    J0 = np.sin(np.pi * ks[None, :] * x[:, None]) * np.array([1.0, 0.1, 0.01])
    J1 = np.pi * ks * np.cos(np.pi * ks[None, :] * x[:, None]) * np.array([1.0, 0.1, 0.01])
    r = operator_spectrum([J0, J1], np.array([1.0, 0.0]))
    np.testing.assert_allclose(np.sort(r["k_eff"][:3]), ks, rtol=1e-2)
    assert resolved_count(r["ev"], r["k_eff"], 3.5) == 2 and resolved_count(r["ev"], r["k_eff"], 8) == 3


def test_parseval():
    np.testing.assert_allclose(parseval(0.1, 2), [1.0, 0.1, 0.005])


def test_network_spectrum_runs():
    net = FieldNet.create(1, True, [-1.0, 0.0], [1.0, 1.0], width=8, depth=2, key=derive(0, "test", 1))
    params, static = split(net)
    Js = level_jacobians(apply_fn(static), params, np.linspace(-1.0, 1.0, 33), 1.0, 2)
    assert [J.shape for J in Js] == [Js[0].shape] * 3 and Js[0].dtype == np.float64
    r = operator_spectrum(Js, parseval(0.1, 2), r_max=20)
    assert np.all(np.diff(r["ev"]) <= 0) and np.all(r["k_eff"] >= 0)
