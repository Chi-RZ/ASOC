"""The U(1) blocks against the exact statevector and against the code without blocks."""
import numpy as np
import pytest
import torch

from asoc import sweep_mpos
from asoc.models.xy import xy_network, xy_network_u1, xy_reference
from asoc.u1 import BlockMPS, Store, grow_init_u1, pair, sweep_mpos_u1
from asoc.u1.compress import canonical_for
from asoc.u1.storage import pack, unpack

SEVEN = dict(umin=0, umax=4, vmax=1)                # 7 sites
TEN = dict(umin=1, umax=4, vmax=2)                  # 10 sites


def test_exact_bond_and_growth():
    # The largest rank is 4^3 = 64. The zip sees more directions than that before it has
    # reached the end of the chain, and bond 128 keeps them too.
    exact = xy_reference(**SEVEN, n=4)
    short, B0, TK, _ = xy_network_u1(**SEVEN, n=2)
    longer = xy_network_u1(**SEVEN, n=4)[0]
    shift = len(longer) - len(short)
    kw = dict(chi=128, sweeps=2, store=Store(64), exact=True)
    val, info = sweep_mpos_u1(short, B0, TK, keep_top=shift, **kw)
    assert abs(val - exact[2]) < 1e-10
    assert np.ptp(info["cuts"][-1]) < 1e-10         # the same overlap at every cut
    init = grow_init_u1(longer, info, 128, exact=True)
    val, _ = sweep_mpos_u1(longer, B0, TK, init=init, **kw)
    assert abs(val - exact[4]) < 1e-10


def test_default_options_at_an_exact_bond():
    mpos, B0, TK, _ = xy_network_u1(**SEVEN, n=3)
    val, info = sweep_mpos_u1(mpos, B0, TK, chi=64, sweeps=4)
    assert abs(val - xy_reference(**SEVEN, n=3)[-1]) < 1e-5
    assert max(b.max() for b in info["bonds"]) <= 64


def test_truncated_bond_agrees_with_the_code_without_blocks():
    """At a truncated bond both codes have a similar error. They are not equal, since the blocks
    restrict the kept states to a definite charge."""
    exact, chi = xy_reference(**TEN, n=4)[-1], 32
    mpos, B0, TK, _ = xy_network(**TEN, n=4)
    dense, _ = sweep_mpos(mpos, B0, TK, chi=chi, sweeps=4)
    mpos, B0, TK, _ = xy_network_u1(**TEN, n=4)
    val, info = sweep_mpos_u1(mpos, B0, TK, chi=chi, sweeps=4)
    assert max(b.max() for b in info["bonds"]) <= chi
    assert abs(val - exact) < 1e-3 and abs(dense.real - exact) < 1e-3


def _random(dims, seed=0):
    g, mps = torch.Generator().manual_seed(seed), BlockMPS(dims, [])
    dtype = {(0, 1): torch.float64}                 # the other blocks are complex
    sites = [{k: torch.randn(mps.shape(j, *k), generator=g, dtype=dtype.get(k, torch.complex128))
              for k in mps.keys(j)} for j in range(len(mps))]
    return BlockMPS(dims, sites)


DIMS = [(1,), (2, 1), (3, 3, 1), (5, 3, 1), (2, 1), (1,)]


def test_canonical_forms_keep_the_message():
    a, b = (_random(DIMS), 0.0), (_random(DIMS, 1), 0.0)
    for reverse in (False, True):
        assert abs(pair(canonical_for(a, reverse), b) / pair(a, b) - 1) < 1e-12


@pytest.mark.parametrize("bits, error", [(64, 0), (32, 1e-7), (16, 2e-5), (12, 3e-4)])
def test_rounded_storage(bits, error):
    a = _random(DIMS)
    b = unpack(pack(a, bits), "cpu")
    assert b.dims == a.dims
    assert float((a.flat - b.flat).abs().max()) <= error * float(a.flat.abs().max())


def test_storage_in_files_changes_nothing(tmp_path):
    mpos, B0, TK, _ = xy_network_u1(**SEVEN, n=1)
    kw = dict(chi=16, sweeps=4)
    here, _ = sweep_mpos_u1(mpos, B0, TK, store=Store(16), **kw)
    store = Store(16, directory=tmp_path, ram_gb=1e-5)      # room for a few messages, the rest in files
    files, info = sweep_mpos_u1(mpos, B0, TK, store=store, **kw)
    assert store.count > 0 and files == here
    assert sum(m is not None for m in info["B"] + info["T"]) == len(mpos) + 2     # one family and T_K
    del info
    assert not list(store.dir.glob("*.pt"))


def test_bad_arguments():
    mpos, B0, TK, _ = xy_network_u1(**SEVEN, n=1)
    with pytest.raises(ValueError):
        sweep_mpos_u1(mpos, B0, TK, chi=8, sweeps=3)
    _, info = sweep_mpos_u1(mpos, B0, TK, chi=8, sweeps=2)
    with pytest.raises(ValueError):
        grow_init_u1(xy_network_u1(**SEVEN, n=2)[0], info, 8)       # nothing was kept for the growth
