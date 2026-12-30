import copy

import pytest
import torch
from lighttuning import inside
from lighttuning.networks import ResEncL
from lighttuning.ways import LowRank, choose


def test_a_change_is_measured_where_it_was_made():
    start = ResEncL()
    tuned = choose(copy.deepcopy(start), "cnn_norm_and_bias")
    with torch.no_grad():
        for name, p in tuned.named_parameters():
            if name.startswith("stages.5.") and name.endswith("norm.weight"):
                p.mul_(3.0)                                                                    # the scales of stage 6 grow by 200%
    got = inside.change(start, tuned)
    assert {kind for _, kind in got} == {"scales", "biases"}                                   # light tuning leaves the weights alone
    assert got["stage 6", "scales"] == pytest.approx(2.0) and got["stem", "scales"] == 0.0
    assert torch.allclose(inside.scales(tuned, "stage 6"), 3 * inside.scales(start, "stage 6")) and len(inside.scales(start)) == 32


def test_a_low_rank_update_is_compared_with_its_layer():
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.proj = torch.nn.Linear(6, 4, bias=False)
    start = torch.nn.Module()
    start.blocks = torch.nn.ModuleList([block])
    tuned = copy.deepcopy(start)
    layer = tuned.blocks[0].attn.proj = LowRank(tuned.blocks[0].attn.proj, 2)
    assert inside.change(start, tuned) == {("block 1", ""): 0.0}
    with torch.no_grad():
        layer.up.normal_()
    want = (2 * layer.up @ layer.down).norm() / layer.base.weight.norm()
    assert inside.change(start, tuned)["block 1", ""] == pytest.approx(want.item(), rel=1e-5)
