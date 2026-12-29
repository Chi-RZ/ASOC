"""ASOC against the exact statevector.

At a bond large enough to hold the boundaries exactly, the value is exact. At a small
bond, RTM keeps the overlap equal at every cut after convergence."""
import numpy as np
import pytest
import torch

from asoc import grow_init, pair, sweep_mpos
from asoc.models.chain import chain_network, chain_reference
from asoc.models.quantinuum import digital_network, digital_reference
from asoc.models.tfim2d import tfim_network, tfim_reference
from asoc.models.xy import DIAMOND_97, diagonal_snake, diamond, step_layers, xy_network, xy_reference

# Exact decompositions in double precision, for the checks to rounding.
EXACT = dict(first="sdc", store=None, gram=False, rfill=None)


def test_chain_exact_bond():
    kw = dict(L=8, J=-1.0, hx=1.05, hz=-0.5, dt=0.05, n=10)
    mpos, B0, TK, _ = chain_network(**kw)
    val, info = sweep_mpos(mpos, B0, TK, chi=256, sweeps=2, **EXACT)
    assert abs(val.real - chain_reference(**kw)) < 1e-10
    assert abs(info["p1"].real - chain_reference(**kw)) < 1e-10


@pytest.mark.parametrize("opts", [{}, EXACT, dict(EXACT, cholqr=False),
                                  dict(first="sdc", gram=False, rfill=None)])
def test_chain_small_bond(opts):
    kw = dict(L=10, J=-1.0, hx=1.05, hz=-0.5, dt=0.05, n=30)
    mpos, B0, TK, _ = chain_network(**kw)
    val, info = sweep_mpos(mpos, B0, TK, chi=16, sweeps=8, **opts)
    assert abs(val.real - chain_reference(**kw)) < 2e-3
    cuts = info["cuts"][-1]
    assert np.ptp(cuts.real) < 1e-6              # self-consistent: equal overlap at every cut


def test_tfim2d_grow_exact_bond():
    h, J, dt, obs = 3.04438, 1.0, 0.04, (1, 1)
    exact = tfim_reference(Lx=3, Ly=3, h=h, J=J, dt=dt, n=4, obs_site=obs)
    prev = None
    for n in (2, 4):
        mpos, B0, TK, _ = tfim_network(Lx=3, Ly=3, h=h, J=J, dt=dt, n=n, obs_site=obs, cap=2)
        init = None
        if prev is not None:
            init = grow_init(mpos, B0, prev["B"], prev["T"], len(mpos) - len(prev["B"]) + 1, 64,
                             store=None, gram=False, rfill=None)
        val, prev = sweep_mpos(mpos, B0, TK, chi=64, sweeps=2, init=init, **EXACT)
        assert abs(val.real - exact[n]) < 1e-10


def test_torus_exact_bond():
    kw = dict(Lx=3, Ly=3, h=2.0, J=1.0, dt=0.25, n=2, theta=np.pi / 18)
    mpos, B0, TK, _ = digital_network(**kw)
    val, _ = sweep_mpos(mpos, B0, TK, chi=128, sweeps=2, **EXACT)
    assert abs(val.real - digital_reference(**kw)[-1]) < 1e-10


def test_xy_exact_bond():
    kw = dict(umin=0, umax=4, vmax=1, n=3)                       # 7 sites
    exact = xy_reference(**kw)[-1]
    mpos, B0, TK, _ = xy_network(**kw)
    val, _ = sweep_mpos(mpos, B0, TK, chi=64, sweeps=2, **EXACT)
    assert abs(val.real - exact) < 1e-10
    mpos, B0, TK, _ = xy_network(**kw, cap=2)                    # the packing does not change the circuit
    val, _ = sweep_mpos(mpos, B0, TK, chi=64, sweeps=2, **EXACT)
    assert abs(val.real - exact) < 1e-10


def test_xy_97_layers():
    sites = diamond(**DIAMOND_97)
    assert len(sites) == 97
    assert len(step_layers(sites, diagonal_snake(sites), 0.1)) == 30


def test_single_precision_storage_and_forward_value():
    kw = dict(L=8, J=-1.0, hx=1.05, hz=-0.5, dt=0.05, n=10)
    mpos, B0, TK, _ = chain_network(**kw)
    val, info = sweep_mpos(mpos, B0, TK, chi=256, sweeps=3)      # default: float32 storage
    assert info["B"][1][0][0].dtype == torch.float32 and info["T"][0][0][0].dtype == torch.float32
    assert abs(val.real - chain_reference(**kw)) < 1e-6
    assert val == complex(info["cuts"][1][-1])     # the final cut of the forward half-sweep, not of the last
    val, info = sweep_mpos(mpos, B0, TK, chi=256, sweeps=1)      # no forward half-sweep: where the backward one ends
    assert val == complex(info["cuts"][0][0])


def _product(vectors):
    """Return the product-state MPS (sites, log scale) with one local vector per site."""
    return [torch.tensor(v, dtype=torch.float64).reshape(1, -1, 1) for v in vectors], 0.0


def test_pair_product_states():
    a = [[1.0, 2.0, 0.0, 0.5], [0.3, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    b = [[0.5, 1.0, 3.0, 2.0], [2.0, 4.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0]]
    assert abs(pair(_product(a), _product(b)) - np.prod([np.dot(x, y) for x, y in zip(a, b)])) < 1e-12
    # orthogonal on the middle site: the overlap is exactly zero
    a[1], b[1] = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    assert pair(_product(a), _product(b)) == 0


def test_bad_init_and_growth_raise():
    kw = dict(L=6, J=-1.0, hx=1.05, hz=-0.5, dt=0.05)
    mpos, B0, TK, _ = chain_network(**kw, n=2)
    _, info = sweep_mpos(mpos, B0, TK, chi=8, sweeps=2)
    longer, B0, TK, _ = chain_network(**kw, n=4)
    with pytest.raises(ValueError):
        sweep_mpos(longer, B0, TK, chi=8, sweeps=2, init=info["B"])        # too few messages
    with pytest.raises(ValueError):
        grow_init(longer, B0, info["B"], info["T"], 1, 8)                 # shift does not fit
