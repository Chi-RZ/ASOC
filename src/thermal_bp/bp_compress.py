"""Per-tensor L2BP projector compression of a PEPO.

``compress_projector_bp`` covers ordinary L2BP and the thermal-weighted variant, which
uses the rho_beta^{1/4} Wightman sandwich. It works in five steps.

  1. Bring ``tn`` to the simple-update gauge (``gauge_all_simple_``).
  2. Build the context network: ``tn`` itself for ordinary L2BP, or the three-layer
     network ``(rho^{1/4})^dag . tn . rho^{1/4}`` for the thermal variant.
  3. Tag every tensor uniquely and run L2BP on the context, with one BP message per
     layer on every bond.
  4. For each inter-site edge of ``tn``, build the site-level squared environment
     from the BP messages, compute the reduced factors and oblique projectors, and
     insert them into ``tn``. In the thermal case only the bonds of ``tn`` itself are
     compressed, and the rho layers act as environment.
  5. Contract each site.
"""
from __future__ import annotations

import math

import autoray as ar
import quimb.tensor as qtn
import quimb.tensor.decomp as decomp
from autoray import do
from quimb.tensor.decomp import compute_oblique_projectors
from quimb.tensor.tensor_core import (
    Tensor,
    TensorNetwork,
    bonds,
    ensure_dict,
    rand_uuid,
    tags_to_oset,
)
from quimb.tensor.tnag.compress import create_lazy_edge_map

__all__ = ["compress_projector_bp"]

OPTIMIZE = "auto-hq"          # contraction-path optimizer of every site contraction
BP_ITERATIONS, BP_TOL = 100, 5e-6
_BP_TAG = "__bp_tid_"         # prefix of the per-tensor BP tags


def _build_site_bp_env(bp, site_tn, bix, site_bp_tags, *, contract_opts):
    """Return the (dm, dm) squared environment of a site on its bonds ``bix``.

    The layout is (bra, ket), as in ``L2BP.compress``. The environment is the
    contraction of ket (x) bra (x) the incoming BP messages on every other external
    bond."""
    bix_set = set(bix)
    external_messages = []
    external_bond_inds = set()
    for bp_tag in site_bp_tags:
        for neighbor_tag in bp.neighbors[bp_tag]:
            if neighbor_tag in site_bp_tags:
                continue                          # a bond inside the site
            edge_inds = bp.edges[tuple(sorted((bp_tag, neighbor_tag)))]
            if all(ix in bix_set for ix in edge_inds):
                continue                          # the bonds being compressed
            external_messages.append(bp.messages[neighbor_tag, bp_tag])
            external_bond_inds.update(ix for ix in edge_inds if ix not in bix_set)

    # In the bra, bix becomes "_env_bra" (output) and the external bonds become
    # "_l2bp*" (joined to the messages). The rest contracts with the ket.
    ket = site_tn.copy()
    bra = ket.conj()
    remapper = {}
    for ix in bra.ind_map:
        if ix in bix_set:
            remapper[ix] = ix + "_env_bra"
        elif ix in external_bond_inds:
            remapper[ix] = ix + "_l2bp*"
    bra.reindex_(remapper)

    output_inds = tuple(ix + "_env_bra" for ix in bix) + tuple(bix)

    env_tn = TensorNetwork((ket, *external_messages, bra), virtual=True)
    result = env_tn.contract(
        all, output_inds=output_inds, drop_tags=True, **contract_opts,
    )

    dm = math.prod(site_tn.ind_size(ix) for ix in bix)
    return ar.reshape(result.data, (dm, dm))


def _run_per_tensor_l2bp(context_tn: TensorNetwork, bp_info: dict | None):
    """Tag every tensor of ``context_tn`` in place and run per-tensor L2BP.

    There is one message per tensor. If ``bp_info`` is a dict, it receives what
    ``L2BP.run`` records."""
    from quimb.tensor.belief_propagation.l2bp import L2BP

    per_tensor_tags = []
    for tid in context_tn.tensor_map:
        tag = f"{_BP_TAG}{tid}__"
        context_tn.tensor_map[tid].add_tag(tag)
        per_tensor_tags.append(tag)

    bp = L2BP(context_tn, site_tags=per_tensor_tags)
    bp.run(max_iterations=BP_ITERATIONS, tol=BP_TOL, diis=False, info=bp_info)
    return bp


def _insert_compressor_bp_per_bond(
    bp,
    context_tn: TensorNetwork,
    taga: str,
    tagb: str,
    tn_target: TensorNetwork,
    *,
    bond_ind: str,
    contract_opts: dict,
    reduce_opts: dict,
    compress_opts: dict,
    bix_filter: set | None = None,
) -> None:
    """Insert one projector pair on the edge (``taga``, ``tagb``) of ``tn_target``.

    The projectors come from the sites' BP environments in ``context_tn``.
    ``bix_filter`` is the set of bonds that may be compressed. In the thermal case
    these are the bonds of ``tn`` itself, and the rho-layer bonds stay environment.
    None allows every connecting bond."""
    ltn = context_tn.select(taga, which="any", virtual=False)
    rtn = context_tn.select(tagb, which="any", virtual=False)

    all_connecting = bonds(ltn, rtn)
    if bix_filter is None:
        bix = tuple(all_connecting)
    else:
        bix = tuple(ix for ix in all_connecting if ix in bix_filter)
    bix_sizes = [ltn.ind_size(ix) for ix in bix]
    dm = math.prod(bix_sizes)

    bix_set = set(bix)                            # outer sizes besides the bond
    dl = math.prod(ltn.ind_size(ix) for ix in ltn.outer_inds() if ix not in bix_set)
    dr = math.prod(rtn.ind_size(ix) for ix in rtn.outer_inds() if ix not in bix_set)

    l_bp_tags = {tag for T in ltn for tag in T.tags if tag.startswith(_BP_TAG)}
    r_bp_tags = {tag for T in rtn for tag in T.tags if tag.startswith(_BP_TAG)}
    ml = _build_site_bp_env(bp, ltn, bix, l_bp_tags, contract_opts=contract_opts)
    mr = _build_site_bp_env(bp, rtn, bix, r_bp_tags, contract_opts=contract_opts)

    # reduced factors as in L2BP.compress: ml with right=True, mr^T with right=False
    Rl = decomp.squared_op_to_reduced_factor(ml, dl, dm, right=True, **reduce_opts)
    Rr = decomp.squared_op_to_reduced_factor(mr.T, dm, dr, right=False, **reduce_opts)

    Pl, Pr = compute_oblique_projectors(Rl, Rr, **compress_opts)

    Pl = do("reshape", Pl, (*bix_sizes, -1))
    Pr = do("reshape", Pr, (-1, *bix_sizes))

    ltn_t = tn_target.select(taga, which="any")
    rtn_t = tn_target.select(tagb, which="any")

    new_lix = [rand_uuid() for _ in bix]
    new_rix = [rand_uuid() for _ in bix]

    ltn_t.reindex_(dict(zip(bix, new_lix)))
    rtn_t.reindex_(dict(zip(bix, new_rix)))

    tn_target |= Tensor(Pl, inds=new_lix + [bond_ind], tags=tags_to_oset(taga))
    tn_target |= Tensor(Pr, inds=[bond_ind] + new_rix, tags=tags_to_oset(tagb))


def _build_three_layer_rho_tn(rho_quarter: qtn.PEPO, tn: qtn.PEPO) -> TensorNetwork:
    """Return the uncontracted three-layer network (rho^{1/4})^dag . tn . rho^{1/4}.

    quimb's P.apply(Q) is P . Q, joining the bra of P to the ket of Q."""
    all_sites = [(i, j) for i in range(rho_quarter.Lx) for j in range(rho_quarter.Ly)]
    rho_dagger = rho_quarter.H.partial_transpose(all_sites)
    return rho_dagger.apply(tn.apply(rho_quarter, contract=False), contract=False)

def compress_projector_bp(tn: qtn.PEPO, max_bond: int, cutoff: float = 1e-12, *,
                          rho_quarter: qtn.PEPO = None, reduce_opts=None,
                          bp_info=None) -> qtn.PEPO:
    """Compress the bonds of ``tn`` to ``max_bond`` by L2BP projectors.

    With ``rho_quarter`` None this is ordinary L2BP. The BP environment is that of
    ``tn`` itself, which measures the Frobenius norm of the discarded part.

    Given ``rho_quarter``, the thermal PEPO at beta/4 used on both sides, this is
    thermal-weighted L2BP. The BP environment is that of the sandwich
    ``(rho^{1/4})^dag . tn . rho^{1/4}``, which measures the norm
    ||rho^{1/4} Delta O rho^{1/4}||_F. Only the bonds of ``tn`` itself are compressed.

    Options:

    - ``cutoff`` (default 1e-12): the relative discarded squared weight of each
      projector (quimb's default ``cutoff_mode``).
    - ``reduce_opts`` (default None): passed to quimb's
      ``squared_op_to_reduced_factor``, e.g. {"method": "svd"} on a GPU.
    - ``bp_info`` (default None): if a dict, it receives L2BP's ``converged``,
      ``iterations`` and ``max_mdiff``.

    Returns a new network. ``tn`` is not modified.
    """
    contract_opts = {"optimize": OPTIMIZE}
    reduce_opts = ensure_dict(reduce_opts)
    compress_opts = {"max_bond": max_bond, "cutoff": cutoff}

    tn = tn.copy()
    site_tags = tn.site_tags
    edges, _ = create_lazy_edge_map(tn, site_tags)

    gauges = {}                                   # 1. simple-update gauge
    tn.gauge_all_simple_(gauges=gauges)
    tn.gauge_simple_insert(gauges)

    if rho_quarter is None:                       # 2. context network
        context_tn, bix_filter = tn.copy(), None
    else:
        bix_filter = set(tn.inner_inds())         # tn's own bonds, before stacking
        context_tn = _build_three_layer_rho_tn(rho_quarter, tn)

    bp = _run_per_tensor_l2bp(context_tn, bp_info)  # 3. L2BP on the context

    for taga, tagb in edges:                      # 4. one projector pair per edge
        _insert_compressor_bp_per_bond(
            bp, context_tn, taga, tagb, tn, bond_ind=rand_uuid(),
            contract_opts=contract_opts, reduce_opts=reduce_opts,
            compress_opts=compress_opts, bix_filter=bix_filter)

    for st in site_tags:                          # 5. contract per site
        tn.contract_(st, **contract_opts)
    return tn
