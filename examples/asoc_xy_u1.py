"""ASOC in U(1) blocks for the magnon protocol of asoc_xy.py, the code of the paper's 97-qubit runs.

The network, the bond dimension and the value G(t) are those of asoc_xy.py. The blocks pay off
on a GPU at bond dimensions of about 1000 and more. On the small default lattice, which has
exact values, the run is only a check.

    python examples/asoc_xy_u1.py                   # chi 32, 10 sites, Jt up to 1.0
    python examples/asoc_xy_u1.py --device cuda --lattice 6 18 7 --chi 2048 --steps 4 8 16 32 64 112 \\
        --bits 16 --directory /local/disk --ram-gb 200     # 97 qubits to Jt = 14, about 1.7 TiB of messages
"""
import argparse
import math
import time

from asoc.models.xy import xy_network_u1, xy_reference
from asoc.u1 import Store, grow_init_u1, sweep_mpos_u1

p = argparse.ArgumentParser()
p.add_argument("--lattice", type=int, nargs=3, default=[1, 4, 2], metavar=("UMIN", "UMAX", "VMAX"),
               help="sites with UMIN <= x + y <= UMAX, |y - x| <= VMAX (97 qubits: 6 18 7, without the exact values)")
p.add_argument("--chi", type=int, default=32)
p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8],
               help="evolution steps of each target time, each at most twice the one before")
p.add_argument("--tol", type=float, default=1e-3)
p.add_argument("--max-halves", type=int, default=12)
p.add_argument("--bits", type=int, default=32, choices=[12, 16, 32, 64], help="precision of the stored messages")
p.add_argument("--directory", help="fast local disk for the messages that exceed --ram-gb")
p.add_argument("--ram-gb", type=float, default=64.0)
p.add_argument("--device", default="cpu")
a = p.parse_args()

lat = dict(zip(("umin", "umax", "vmax"), a.lattice))
store = Store(a.bits, offload=a.device != "cpu", directory=a.directory, ram_gb=a.ram_gb)
info = exact = None
for i, n in enumerate(a.steps):
    mpos, B0, TK, order = xy_network_u1(**lat, n=n, device=a.device)
    if info is None:
        exact = xy_reference(**lat, n=max(a.steps)) if len(order) <= 20 else None
        per_step = (len(mpos) - len(xy_network_u1(**lat, n=0)[0])) // n
        print(f"{len(order)} sites, chi={a.chi} device={a.device} bits={a.bits}")
        print(f"{'Jt':>5} {'layers':>6} {'halves':>6} {'ASOC':>12} {'exact':>12} {'time':>7}")
    t0 = time.perf_counter()
    init = None if info is None else grow_init_u1(mpos, info, a.chi)
    added = (a.steps[i + 1] - n) * per_step if i + 1 < len(a.steps) else 0      # layers of the next growth
    val, info = sweep_mpos_u1(mpos, B0, TK, chi=a.chi, sweeps=a.max_halves, init=init, tol=a.tol,
                              keep_top=added, store=store)
    ex = "" if exact is None else f"{exact[n]:+12.8f}"
    print(f"{0.04 * math.pi * n:5.2f} {len(mpos):6d} {len(info['ends']):6d} {val:+12.8f} {ex:>12} "
          f"{time.perf_counter() - t0:6.1f}s", flush=True)
