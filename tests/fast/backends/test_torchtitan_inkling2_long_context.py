"""Inkling2 on rows longer than about 16k tokens: the output layer and loss scored a tile of rows at a time
(``--log-probs-backend fused_lm_head``), and activation checkpointing (``--gradient-checkpointing``).

Both must leave the loss and every gradient as they were. FlexAttention has no CPU backward, so the gradient tests
run the tiny model with an eager attention of the same math (``inkling2_tiny.eager_relative_attention``).
"""

import copy

import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-cpu", labels=[])

pytest.importorskip("torchtitan")

from tests.fast.backends.inkling2_tiny import as_trained, eager_relative_attention, random_model  # noqa: E402
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state  # noqa: E402
from torchtitan.distributed.activation_remat import FullActivationRematConfig  # noqa: E402

from miles.backends.torchtitan_utils.loss import ModelLMHead, RLLossAdapter  # noqa: E402
from miles.backends.torchtitan_utils.models.inkling2 import layers  # noqa: E402
from miles.backends.training_utils.loss.hub.lm_head_tiles import torch_lm_head_log_probs_and_entropy  # noqa: E402
from miles.backends.training_utils.loss.hub.losses import sft_loss_function  # noqa: E402
from miles.backends.training_utils.loss.hub.math_utils import calculate_log_probs_and_entropy  # noqa: E402

# two packed documents: prompts of 9 and 6 tokens, responses of 16 and 9
_TOTAL_LENGTHS = [25, 15]
_RESPONSE_LENGTHS = [16, 9]


@pytest.fixture(scope="module", autouse=True)
def one_rank_group(tmp_path_factory):
    """The torch log-softmax all-reduces over the tensor-parallel group, here a 1-rank gloo world."""
    store = dist.FileStore(str(tmp_path_factory.mktemp("dist") / "store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(layers, "relative_attention", eager_relative_attention)
    _, model = random_model(tmp_path)
    return as_trained(model).train()


def _inputs():
    torch.manual_seed(1)
    tokens = torch.randint(0, 120, (sum(_TOTAL_LENGTHS),))
    positions = torch.cat([torch.arange(length) for length in _TOTAL_LENGTHS])
    batch = {
        "unconcat_tokens": list(tokens.split(_TOTAL_LENGTHS)),
        "total_lengths": _TOTAL_LENGTHS,
        "response_lengths": _RESPONSE_LENGTHS,
    }
    return tokens, positions, batch


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}


def _sft_step(model, args, *, lm_head_in_loss: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One SFT forward-backward through the torchtitan loss adapter, as TitanTrainer runs it."""
    tokens, positions, batch = _inputs()
    adapter = RLLossAdapter(RLLossAdapter.Config())
    if lm_head_in_loss:
        model._skip_lm_head = True
        adapter.set_lm_head(ModelLMHead(model))
    adapter.arm(
        [batch],
        lambda pred, batch: sft_loss_function(args, batch, pred, sum_of_sample_mean=torch.sum),
        is_training=True,
    )
    model.zero_grad()
    loss, _ = adapter(model(tokens, positions), torch.zeros(1, dtype=torch.long))
    loss.backward()
    return loss.detach(), _grads(model)


@pytest.mark.parametrize("tile_rows", [1, 7, 4096])
def test_the_tiled_output_layer_gives_the_full_logits_loss_and_gradients(model, tile_rows):
    make_parallel_state()
    full_loss, full_grads = _sft_step(
        copy.deepcopy(model), make_args(loss_type="sft_loss", true_on_policy_mode=False), lm_head_in_loss=False
    )
    tiled_args = make_args(
        loss_type="sft_loss",
        true_on_policy_mode=False,
        log_probs_backend="fused_lm_head",
        log_probs_chunk_size=tile_rows,
    )
    tiled_loss, tiled_grads = _sft_step(model, tiled_args, lm_head_in_loss=True)

    torch.testing.assert_close(tiled_loss, full_loss, rtol=1e-6, atol=1e-6)
    num_tiles = -(-sum(_RESPONSE_LENGTHS) // tile_rows)
    assert tiled_grads.keys() == full_grads.keys()
    assert "lm_head.weight" in tiled_grads
    for name, grad in full_grads.items():
        # the bf16 output layer sums one bf16-rounded weight gradient per tile, so it may drift by a rounding step
        # (2^-8 of the largest entry) per tile; every other gradient is exact
        atol = grad.float().abs().max().item() * 2**-8 * num_tiles if name == "lm_head.weight" else 0.0
        torch.testing.assert_close(tiled_grads[name], grad, rtol=0, atol=atol, msg=lambda m, name=name: f"{name}: {m}")


def test_the_model_returns_hidden_states_once_the_loss_owns_the_output_layer(model):
    tokens, positions, _ = _inputs()
    with torch.no_grad():
        logits = model(tokens, positions)
        model._skip_lm_head = True
        hidden = model(tokens, positions)
    assert hidden.shape == (tokens.numel(), model.lm_head.weight.shape[1])
    torch.testing.assert_close(ModelLMHead(model).project(hidden), logits, rtol=0, atol=0)


@pytest.mark.parametrize("with_entropy", [False, True])
def test_torch_tiles_match_the_full_log_softmax_including_entropy_and_an_empty_selection(with_entropy):
    torch.manual_seed(0)
    hidden = torch.randn(30, 16, requires_grad=True)
    weight = torch.randn(50, 16, requires_grad=True)
    project = lambda rows_hidden: 30.0 * torch.tanh(rows_hidden @ weight.t() / 30.0)  # noqa: E731
    rows = torch.tensor([3, 4, 5, 9, 10, 11, 12, 20, 29])
    targets = torch.randint(0, 50, rows.shape)

    expected = calculate_log_probs_and_entropy(
        project(hidden)[rows], targets, dist.group.WORLD, with_entropy=with_entropy, temperature=0.7
    )
    expected_total = expected[0].reshape(-1).sum() + (expected[1].sum() if with_entropy else 0)
    expected_grads = torch.autograd.grad(expected_total, (hidden, weight))

    log_probs, entropy = torch_lm_head_log_probs_and_entropy(
        hidden,
        project,
        rows,
        targets,
        tp_group=dist.group.WORLD,
        temperature=0.7,
        with_entropy=with_entropy,
        tile_rows=4,
    )
    torch.testing.assert_close(log_probs, expected[0].reshape(-1))
    if with_entropy:
        torch.testing.assert_close(entropy, expected[1].reshape(-1))
    total = log_probs.sum() + (entropy.sum() if with_entropy else 0)
    for grad, expected_grad in zip(torch.autograd.grad(total, (hidden, weight)), expected_grads, strict=True):
        torch.testing.assert_close(grad, expected_grad)

    empty, _ = torch_lm_head_log_probs_and_entropy(
        hidden, project, rows[:0], targets[:0], tp_group=dist.group.WORLD, with_entropy=with_entropy, tile_rows=4
    )
    assert empty.shape == (0,)


def _remat_off(model):
    model.activation_checkpoint = False
    return model


def _torch_remat(model):
    # what build_trainer_config and the engine do under --gradient-checkpointing
    model.activation_checkpoint = False
    FullActivationRematConfig().apply(model)
    return model


@pytest.mark.parametrize("checkpointing", ["in_model", "torch_remat"])
def test_activation_checkpointing_gives_the_same_gradients(model, checkpointing):
    tokens, positions, _ = _inputs()

    def grads(model):
        model.zero_grad()
        model(tokens, positions).float().square().mean().backward()
        return _grads(model)

    expected = grads(_remat_off(copy.deepcopy(model)))
    checkpointed = grads(model if checkpointing == "in_model" else _torch_remat(model))

    assert checkpointed.keys() == expected.keys()
    for name, grad in expected.items():
        torch.testing.assert_close(checkpointed[name], grad, rtol=0, atol=0, msg=lambda m, name=name: f"{name}: {m}")


def test_a_block_returns_a_flat_tuple_of_tensors(model):
    """torch_remat refuses any other output; a block-closing layer also returns the block it closed."""
    tokens, positions, _ = _inputs()
    docs = layers.PackedDocs.build(positions, n_floor=16, alpha=0.1)
    partial = model.embed_norm(model.tok_embeddings(tokens))
    blocks = []
    for layer in list(model.layers.values())[:3]:
        out = layer(blocks, partial, docs)
        assert isinstance(out, tuple) and all(isinstance(t, torch.Tensor) for t in out)
        assert len(out) == (2 if layer.is_block_boundary else 1)
        partial, blocks = out[0], [*blocks, *out[1:]]
