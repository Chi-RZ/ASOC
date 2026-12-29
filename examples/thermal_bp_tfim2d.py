"""Thermal-weighted L2BP against ordinary L2BP on the 4x4 TFIM.

The exact statevector is the reference. The Hamiltonian is H = -J sum Z_i Z_j - h sum X_i
with h = 3.04438 J. The initial state is all-+x, whose energy per site is -h. The
script runs in four steps.

1. Build rho(tau) ~ exp(-tau H) by imaginary-time L2BP steps and match its energy per
   site to -h. This fixes beta.
2. Take rho_beta^{1/4}.
3. Evolve O = X_c backward, O <- U^dag O U, compressing every step to bond D in two
   ways: by ordinary L2BP (Frobenius norm of the discarded operator) and by
   thermal-weighted L2BP (the norm weighted by rho_beta^{1/4} on both sides).
4. Read <+x|O(t)|+x> by exact contraction.

    python examples/thermal_bp_tfim2d.py                 # D = 4, Jt up to 0.8, CPU
    python examples/thermal_bp_tfim2d.py --device cuda
"""
import argparse
import time

import numpy as np

from asoc.models.tfim2d import tfim_reference
from thermal_bp import evolve_operator, expect_product, match_beta, thermal_weight
from thermal_bp.trotter import single_site_pepo

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=4)
p.add_argument("--D", type=int, default=4)
p.add_argument("--D-rho", type=int, default=8)
p.add_argument("--dtau", type=float, default=0.005)
p.add_argument("--steps", type=int, default=20)
p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
a = p.parse_args()

L, h, J, dt = a.L, 3.04438, 1.0, 0.04
red = {"method": "svd"} if a.device == "cuda" else None

# Steps 1 and 2: beta where the energy per site of rho(tau) ~ exp(-tau H) reaches -h,
# that of |+x>. Then rho_beta^{1/4}.
beta = match_beta(L, L, h, J, -h, D_rho=a.D_rho, dtau=a.dtau)
rho_q = thermal_weight(L, L, h, J, beta, D_rho=a.D_rho, dtau=a.dtau)
print(f"{L}x{L} TFIM h={h}: energy per site -h = {-h:.5f} at beta J = {beta:.4f}; "
      f"rho^(1/4) bond {rho_q.max_bond()}")

# Steps 3 and 4: the operator evolution, ordinary and thermal-weighted, and its readout
exact = tfim_reference(Lx=L, Ly=L, h=h, J=J, dt=dt, n=a.steps, obs_site=(L // 2, L // 2))
plus = [[np.array([1.0, 1.0]) / np.sqrt(2)] * L for _ in range(L)]
vals = {}
for name, weight in (("L2BP", None), ("thermal", rho_q)):
    t0 = time.perf_counter()
    O = single_site_pepo(L, L, op="x", site=(L // 2, L // 2))
    vals[name] = [expect_product(Ot, plus)
                  for Ot in evolve_operator(O, L, L, h, J, dt, a.steps, D=a.D, cutoff=1e-10,
                                            rho_quarter=weight, device=a.device, reduce_opts=red)]
    print(f"  {name:8s} D={a.D} {a.steps} steps on {a.device}: {time.perf_counter() - t0:.1f}s")
print(f"{'Jt':>5} {'exact':>11} {'L2BP':>11} {'thermal':>11} {'err L2BP':>9} {'err therm':>9}")
for s in range(a.steps):
    e, o, t = exact[s + 1], vals["L2BP"][s].real, vals["thermal"][s].real
    print(f"{(s + 1) * dt:5.2f} {e:+11.6f} {o:+11.6f} {t:+11.6f} {abs(o - e):9.2e} {abs(t - e):9.2e}")
