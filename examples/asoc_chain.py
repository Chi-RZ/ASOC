"""ASOC on a small mixed-field Ising chain, against the exact statevector.

The Hamiltonian is H = J sum Z_x Z_{x+1} + hx sum X_x + hz sum Z_x, with the parameters
of the paper's chain: J = -1, hx = 1.05, hz = -0.5, dt = 0.05. The initial state is
all-+x, and the value is <X_c(T)> at the centre. Each Strang step is one folded MPO
layer in the real Pauli basis. The state rho_k and the observable O_k are MPS of bond
at most chi.

The script prints the first pass (SDC alone) and ASOC next to the exact value. As in
the paper, the sweeps stop when the mean over all cuts moves less than ``tol`` between
two successive forward sweeps (4 to 12 half-sweeps).

    python examples/asoc_chain.py                 # L = 12, T = 3, CPU
    python examples/asoc_chain.py --device cuda
"""
import argparse
import time

from asoc import sweep_mpos
from asoc.models.chain import chain_network, chain_reference

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=12)
p.add_argument("--T", type=float, default=3.0)
p.add_argument("--dt", type=float, default=0.05)
p.add_argument("--chi", type=int, nargs="+", default=[16, 32, 64])
p.add_argument("--tol", type=float, default=1e-3)
p.add_argument("--max-halves", type=int, default=12)
p.add_argument("--device", default="cpu")
a = p.parse_args()

J, hx, hz = -1.0, 1.05, -0.5
n = int(round(a.T / a.dt))
exact = chain_reference(L=a.L, J=J, hx=hx, hz=hz, dt=a.dt, n=n)
mpos, B0, TK, _ = chain_network(L=a.L, J=J, hx=hx, hz=hz, dt=a.dt, n=n, device=a.device)
print(f"L={a.L} T={a.T} ({n} layers) device={a.device}: exact <X_c(T)> = {exact:+.8f}")
print(f"{'chi':>5} {'SDC only':>12} {'ASOC':>12} {'|ASOC-exact|':>13} {'halves':>6} {'time':>7}")
for chi in a.chi:
    t0 = time.perf_counter()
    val, info = sweep_mpos(mpos, B0, TK, chi=chi, sweeps=a.max_halves, tol=a.tol, min_halves=4)
    print(f"{chi:5d} {info['p1'].real:+12.8f} {val.real:+12.8f} {abs(val.real - exact):13.2e} "
          f"{len(info['cuts']):6d} {time.perf_counter() - t0:6.1f}s")
