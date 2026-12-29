"""ASOC for the magnon protocol on a small XY diamond, against the exact statevector.

The value is G(t) = sum_j f_j (<Z_j(t)>_+ - <Z_j(t)>_-) of the lowest magnon mode, the
quantity of the paper's 97-qubit figure, here on 10 sites. One folded network holds
the state preparation, the difference of the two kicks and the evolution.

    python examples/asoc_xy.py                    # chi 32, 10 sites, Jt up to 1.0
    python examples/asoc_xy.py --device cuda --chi 128
"""
import argparse
import math
import time

from asoc import grow_init, sweep_mpos
from asoc.models.xy import xy_network, xy_reference

p = argparse.ArgumentParser()
p.add_argument("--lattice", type=int, nargs=3, default=[1, 4, 2], metavar=("UMIN", "UMAX", "VMAX"),
               help="sites with UMIN <= x + y <= UMAX, |y - x| <= VMAX (97 qubits: 6 18 7, without the exact values)")
p.add_argument("--chi", type=int, default=32)
p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8], help="evolution steps of each target time")
p.add_argument("--tol", type=float, default=1e-3)
p.add_argument("--max-halves", type=int, default=12)
p.add_argument("--device", default="cpu")
a = p.parse_args()

lat = dict(zip(("umin", "umax", "vmax"), a.lattice))
opts = dict(chi=a.chi, tol=a.tol, min_halves=4)
prev = exact = None
for n in a.steps:
    mpos, B0, TK, order = xy_network(**lat, n=n, device=a.device)
    if prev is None:
        exact = xy_reference(**lat, n=max(a.steps)) if len(order) <= 20 else None
        print(f"{len(order)} sites, chi={a.chi} device={a.device}")
        print(f"{'Jt':>5} {'layers':>6} {'halves':>6} {'ASOC':>12} {'exact':>12} {'time':>7}")
    t0 = time.perf_counter()
    init = None if prev is None else grow_init(mpos, B0, prev["B"], prev["T"], len(mpos) - len(prev["B"]) + 1,
                                               a.chi)
    val, prev = sweep_mpos(mpos, B0, TK, sweeps=a.max_halves, init=init, **opts)
    ex = "" if exact is None else f"{exact[n]:+12.8f}"
    print(f"{0.04 * math.pi * n:5.2f} {len(mpos):6d} {len(prev['cuts']):6d} {val.real:+12.8f} {ex:>12} "
          f"{time.perf_counter() - t0:6.1f}s")
