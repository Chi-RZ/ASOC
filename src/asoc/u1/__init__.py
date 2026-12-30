"""ASOC in blocks of the U(1) charge, for circuits that conserve the particle number.

This is the code of the paper's 97-qubit XY runs. The algorithm is that of ``asoc``. The
MPS and MPO tensors are written in the basis |a><b| of each folded leg, where they are block
sparse under the charge n_ket - n_bra, and only one half of the blocks is stored because
the other half follows from Hermiticity.

    blocks    BlockMPS, BlockMPO, the overlap of two messages (pair)
    compress  RTM compression and SDC, block by block
    storage   Store: messages in 64, 32, 16 or 12 bits, on the GPU, in host memory or in files
    sweep     sweep_mpos_u1, grow_init_u1

``asoc.models.xy.xy_network_u1`` builds the network of the magnon protocol.
"""
from .blocks import BlockMPO, BlockMPS, pair  # noqa: F401
from .storage import Store  # noqa: F401
from .sweep import grow_init_u1, sweep_mpos_u1  # noqa: F401
