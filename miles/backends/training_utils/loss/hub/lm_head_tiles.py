"""Log-probs of an output layer's logits, scored a tile of rows at a time so the ``[T, V]`` logits never exist.

``--log-probs-backend fused_lm_head`` hands the loss the output layer's input and the layer itself (``project``).
``tiled_lm_head_log_probs_and_entropy`` projects one tile of the scored rows at a time under activation
checkpointing: only the tile's row indices are kept, and the backward replays the tile's forward, then
backpropagates through ``project``, so the output layer computes its own gradients. The largest buffer is one
tile of logits.

The per-tile op is the caller's: ``fused_log_probs.fused_lm_head_log_probs_and_entropy`` runs the Triton op;
``torch_lm_head_log_probs_and_entropy`` runs the torch log-softmax, for devices without the Triton kernels.
"""

from collections.abc import Callable

import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from miles.backends.training_utils.loss.hub.math_utils import calculate_log_probs_and_entropy

# (one tile's [n, V] logits, its [n] targets) -> ([n] log-probs, [n] entropies or None)
TileOp = Callable[[Tensor, Tensor], tuple[Tensor, Tensor | None]]


def tiled_lm_head_log_probs_and_entropy(
    hidden: Tensor,
    project: Callable[[Tensor], Tensor],
    rows: Tensor,
    targets: Tensor,
    *,
    tile_rows: int,
    tile_op: TileOp,
    with_entropy: bool,
) -> tuple[Tensor, Tensor | None]:
    """``tile_op`` on ``project(hidden[rows])``, ``tile_rows`` rows at a time under activation checkpointing.

    ``hidden`` is ``[N, H]``; ``rows`` index it and ``targets`` are their target tokens. Returns ``[R]`` log-probs
    (and entropies) in the order of ``rows``.
    """

    def tile_log_probs(hidden: Tensor, row_tile: Tensor, target_tile: Tensor) -> tuple[Tensor, Tensor | None]:
        return tile_op(project(hidden.index_select(0, row_tile)), target_tile)

    # an empty selection still splits into one empty tile, so a rank that scores nothing stays in the graph
    tiles = [
        checkpoint(tile_log_probs, hidden, row_tile, target_tile, use_reentrant=False)
        for row_tile, target_tile in zip(rows.split(tile_rows), targets.split(tile_rows), strict=True)
    ]
    log_probs = torch.cat([log_probs for log_probs, _ in tiles])
    return log_probs, (torch.cat([entropy for _, entropy in tiles]) if with_entropy else None)


def torch_lm_head_log_probs_and_entropy(
    hidden: Tensor,
    project: Callable[[Tensor], Tensor],
    rows: Tensor,
    targets: Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    temperature: float = 1.0,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    tile_rows: int,
) -> tuple[Tensor, Tensor | None]:
    """``tiled_lm_head_log_probs_and_entropy`` with the torch log-softmax of ``--log-probs-backend torch`` per tile.

    ``project`` returns this rank's ``[n, V / TP]`` logits of the unpadded vocabulary, as the torch backend's
    logits are.
    """

    def tile_op(logits: Tensor, tile_targets: Tensor) -> tuple[Tensor, Tensor | None]:
        log_probs, entropy = calculate_log_probs_and_entropy(
            logits,
            tile_targets,
            tp_group,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            temperature=temperature,
        )
        return log_probs.reshape(-1), (entropy.reshape(-1) if with_entropy else None)

    return tiled_lm_head_log_probs_and_entropy(
        hidden, project, rows, targets, tile_rows=tile_rows, tile_op=tile_op, with_entropy=with_entropy
    )
