"""Scalars of a PEPO density operator: its trace and its energy.

They serve the beta matching of the thermal weight (``evolve.thermal_weight``).

* ``pepo_trace`` gives Tr(rho), exactly or by boundary contraction.
* ``pepo_expect_ham_env`` gives Tr(H rho) from reused plaquette environments, so that
  E(beta) = Tr(H rho) / Tr(rho).
"""
from __future__ import annotations

import numpy as np
import quimb.tensor as qtn

from .bp_compress import OPTIMIZE


def _pepo_trace_network(pepo):
    """Return a copy of ``pepo`` with every site's (bra, ket) legs closed by the identity.

    The result is a scalar network whose contraction is Tr(pepo). It keeps the bonds
    and site tags of ``pepo``."""
    delta = np.eye(2, dtype=complex)
    tn = pepo.copy()
    for i in range(pepo.Lx):
        for j in range(pepo.Ly):
            v = qtn.Tensor(delta, inds=(pepo.lower_ind(i, j), pepo.upper_ind(i, j)))
            tid = next(iter(tn._get_tids_from_tags(pepo.site_tag(i, j), "any")))
            tn.tensor_map[tid] = qtn.tensor_contract(tn.tensor_map[tid], v)
    return tn


def pepo_expect_ham_env(pepo, ham, max_bond=None, mode="mps"):
    """Return Tr(H O) from plaquette environments of the trace network.

    The boundary bond is ``max_bond`` (None: exact), and ``mode`` is "mps" or "src".
    All 1x2 and 2x1 environments are computed in two boundary sweeps. Each is closed on
    the two open sites of a bond into the reduced operator O_red, and the result is
    sum Tr(H_ij O_red)."""
    T = _pepo_trace_network(pepo)
    wheres = list(ham.terms)
    have_h = any(w[0][0] == w[1][0] for w in wheres)
    have_v = any(w[0][1] == w[1][1] for w in wheres)
    # quimb's 'src' needs a max_bond. The exact path takes 'mps' (cutoff 0).
    eff_mode = "mps" if (max_bond is None and mode == "src") else mode
    env_opts = dict(max_bond=max_bond, cutoff=0.0, method=eff_mode)
    envs = {}
    if have_h:
        envs.update(T.compute_plaquette_environments(x_bsz=1, y_bsz=2, **env_opts))
    if have_v:
        envs.update(T.compute_plaquette_environments(x_bsz=2, y_bsz=1, **env_opts))

    tr_HO = 0.0
    for where, H_ij in ham.terms.items():
        (i1, j1), (i2, j2) = where
        if i1 == i2:                       # horizontal bond: 1x2 plaquette
            key = ((i1, min(j1, j2)), (1, 2))
        else:                              # vertical bond: 2x1 plaquette
            key = ((min(i1, i2), j1), (2, 1))
        env = envs[key]
        sa, sb = (i1, j1), (i2, j2)
        plaq = qtn.TensorNetwork(
            [pepo[pepo.site_tag(*sa)].copy(), pepo[pepo.site_tag(*sb)].copy()]
        )
        out_inds = (pepo.lower_ind(*sa), pepo.upper_ind(*sa),
                    pepo.lower_ind(*sb), pepo.upper_ind(*sb))
        red = (plaq | env).contract(optimize=OPTIMIZE, output_inds=out_inds)
        o2 = np.asarray(red.data, dtype=complex).reshape(2, 2, 2, 2)
        o_red = o2.transpose(0, 2, 1, 3).reshape(4, 4)
        H_flat = np.asarray(H_ij, dtype=complex).reshape(4, 4)
        tr_HO += np.real(np.trace(H_flat @ o_red))
    return tr_HO


def pepo_trace(pepo, max_bond=None, mode="mps"):
    """Return Tr(pepo), exactly (``max_bond`` None) or by ``contract_boundary``.

    The boundary contraction uses bond ``max_bond`` and ``mode``."""
    tn = _pepo_trace_network(pepo)
    if max_bond is None:
        out = tn.contract(optimize=OPTIMIZE)
    else:
        out = tn.contract_boundary(max_bond=max_bond, cutoff=0.0, mode=mode)
    arr = out.data if hasattr(out, "data") else out
    return complex(np.asarray(arr).reshape(()))
