"""ASOC on the 4x4 square-lattice TFIM, grown in time, against the exact statevector.

The Hamiltonian is H = -J sum Z_i Z_j - h sum X_i at the critical field h = 3.04438 J.
The circuit uses second-order Trotter steps of J dt = 0.04 from the all-+x state, and
the value is <X> at a central site. The MPS follow a column snake. Each step's ZZ
gates are grouped into MPO layers with at most two gate lines over any MPS bond
(``cap``).

The first time converges from scratch. Every later time inserts the new layers
between the two boundaries of the previous one (``grow_init``). It then sweeps until
the mean over cuts of two consecutive forward sweeps moves less than ``tol``.

    python examples/asoc_tfim2d.py                # chi 64, Jt up to 0.96
    python examples/asoc_tfim2d.py --device cuda --chi 128
"""
import argparse
import time

from asoc import grow_init, sweep_mpos
from asoc.models.tfim2d import tfim_network, tfim_reference

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=4)
p.add_argument("--chi", type=int, default=64)
p.add_argument("--steps", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24],
               help="Trotter steps of each target time")
p.add_argument("--tol", type=float, default=1e-3)
p.add_argument("--max-halves", type=int, default=12)
p.add_argument("--device", default="cpu")
a = p.parse_args()

h, J, dt = 3.04438, 1.0, 0.04
obs = (a.L // 2, a.L // 2)
exact = tfim_reference(Lx=a.L, Ly=a.L, h=h, J=J, dt=dt, n=max(a.steps), obs_site=obs)
opts = dict(chi=a.chi, tol=a.tol, min_halves=4)       # the other options default to the paper's runs
print(f"{a.L}x{a.L} TFIM h={h} chi={a.chi} device={a.device}")
print(f"{'Jt':>5} {'layers':>6} {'halves':>6} {'ASOC':>12} {'exact':>12} {'error':>9} {'time':>7}")
prev = None
for n in a.steps:
    mpos, B0, TK, _ = tfim_network(Lx=a.L, Ly=a.L, h=h, J=J, dt=dt, n=n, obs_site=obs, cap=2,
                                 device=a.device)
    t0 = time.perf_counter()
    if prev is None:
        val, info = sweep_mpos(mpos, B0, TK, sweeps=a.max_halves, **opts)
    else:
        K_old = len(prev["B"]) - 1
        init = grow_init(mpos, B0, prev["B"], prev["T"], len(mpos) - K_old, a.chi)
        val, info = sweep_mpos(mpos, B0, TK, sweeps=a.max_halves, init=init, **opts)
    prev = info
    ex = exact[n]
    print(f"{n * J * dt:5.2f} {len(mpos):6d} {len(info['cuts']):6d} {val.real:+12.8f} {ex:+12.8f} "
          f"{abs(val.real - ex):9.2e} {time.perf_counter() - t0:6.1f}s")
